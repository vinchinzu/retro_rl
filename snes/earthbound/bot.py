"""EarthBound (SNES) route Composer: boot, menus, overworld skills, and route runner.

All gameplay uses read-only WRAM observations and legal SNES controller input
only. Zero RAM writes and zero save-state loads during continuous power-on runs.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from retro_harness.env import GameSpec, read_state_bytes, write_state_bytes
from retro_harness.snes import buttons

from snes.earthbound.battle import BattleController, equipped_item_id, steer_menu_button
from snes.earthbound.nav import DIR_TO_BUTTON, Navigator, dir_buttons, steer_towards, unscramble_mushroom
from snes.earthbound.ram import (
    ADDR_GIVE_TARGET_SLOT,
    ADDR_PENDING_INTERACTIONS,
    ADDR_PLAYER_MOVEMENT_FLAGS,
    ADDR_PSI_TELEPORT_DESTINATION,
    ADDR_RESPAWN_X,
    ADDR_RESPAWN_Y,
    ENEMY_CAPTAIN_STRONG,
    ENEMY_FRANK,
    ENEMY_FRANKYSTEIN_MK2,
    ENEMY_STARMAN_JR,
    ENEMY_TITANIC_ANT,
    ENEMY_ZOMBIE_DOG,
    FLG_FLYINGMAN_3,
    FLG_KEY_TABIGOYA,
    FLG_POLA,
    FLG_POWR_GIAN,
    FLG_TLPT_THRK,
    FLG_TLPT_TWSN,
    FLG_WIN_CARPAINTER,
    FLG_WIN_FRANK,
    FLG_WIN_GIAN_BOSS,
    FLG_WIN_GIEGU,
    FOOD_HEAL_PRIORITY,
    ITEM_CRACKED_BAT,
    ITEM_CROISSANT,
    ITEM_HAMBURGER,
    ITEM_MAGIC_PUDDING,
    ITEM_SOUND_STONE,
    PSI_HEALING_BETA,
    PSI_LIFEUP_ALPHA,
    PSI_LIFEUP_BETA,
    PSI_TELEPORT_ALPHA,
    PSI_TELEPORT_BETA,
    TELEPORT_DEST_IDS,
    WIN_ALLY_SELECT_WINDOWS,
    WIN_CARRIED_MONEY,
    WIN_EQUIP_MENU,
    WIN_EQUIP_MENU_ITEMLIST,
    WIN_EQUIP_MENU_STATS,
    WIN_FILE_SELECT_FLAVOUR_CHOICE,
    WIN_FILE_SELECT_MAIN,
    WIN_FILE_SELECT_MENU,
    WIN_FILE_SELECT_MUSIC_MODE,
    WIN_FILE_SELECT_NAMING_KEYBOARD,
    WIN_FILE_SELECT_NAMING_NAME_BOX,
    WIN_FILE_SELECT_TEXT_SPEED,
    WIN_GIVE_TARGET,
    WIN_INVENTORY,
    WIN_INVENTORY_MENU,
    WIN_NONE,
    WIN_OVERWORLD_MENU,
    WIN_PHONE_TELEPORT_DEST,
    WIN_SHOP_ITEMS,
    WIN_TARGET_PROMPT_HDR,
    WIN_TEXT_STANDARD,
    CompletionTracker,
    PartyMember,
    Snapshot,
    active_battle_char_id,
    event_flag,
    observe,
    read_entities,
    read_menu_state,
    read_wram,
    u16,
    window_open,
)
from snes.earthbound.route import (
    ENDGAME_OOB_ROUTE,
    GIANT_STEP_ROUTE,
    M7_COMPLETE_ROUTE,
    ONETT_COMPLETE_ROUTE,
    ONETT_MAIN_ROUTE,
    OPENING_ROUTE,
    POLICE_TWOSON_ROUTE,
    PROLOGUE_ROUTE,
    THREED_COMPLETE_ROUTE,
    TWOSON_THREED_ROUTE,
    WINTERS_JEFF_ROUTE,
)

GAME_DIR = Path(__file__).resolve().parent
GAME = GameSpec("EarthBound-Snes", GAME_DIR)
ROM_PATH = GAME_DIR / "roms" / "EarthBound.sfc"

ROUTES: dict[str, list[dict[str, Any]]] = {
    "opening": OPENING_ROUTE,
    "prologue": PROLOGUE_ROUTE,
    "onett_main": ONETT_MAIN_ROUTE,
    "giant_step": GIANT_STEP_ROUTE,
    "police_twoson": POLICE_TWOSON_ROUTE,
    "onett": ONETT_COMPLETE_ROUTE,
    "twoson_threed": TWOSON_THREED_ROUTE,
    "to_threed": THREED_COMPLETE_ROUTE,
    "winters_jeff": WINTERS_JEFF_ROUTE,
    "endgame_oob": ENDGAME_OOB_ROUTE,
    "m7": M7_COMPLETE_ROUTE,
}

_WIGGLE_DIRS: tuple[tuple[str, ...], ...] = (("UP",), ("RIGHT",), ("DOWN",), ("LEFT",))
_THREED_DRUG_BOX = (8000, 9540, 8220, 9760)

# Never replayed after a timeout: each owns its own reload/death/idle sequence.
_NO_RETRY_KINDS = frozenset({"boot", "gameover_reload", "death_warp", "poison_stairs", "wait_credits", "hold"})
_SELF_WIPE_KINDS = frozenset({"gameover_reload", "death_warp", "poison_stairs"})
# Goal keys that record a one-time achievement (may be cleared or consumed again later).
_ACHIEVED_GOALS = frozenset({"flag", "flag_clear", "item", "char_id", "enemy_defeated", "equipped_weapon", "party_min", "pajama"})
MAX_STEP_RETRIES, MAX_WIPES_NO_GAIN, MAX_WIPES_PER_RUN = 2, 6, 40


def _save_png(rgb: np.ndarray, path: Path) -> None:
    import pygame

    path.parent.mkdir(parents=True, exist_ok=True)
    pygame.image.save(pygame.surfarray.make_surface(rgb.swapaxes(0, 1)), str(path))


@dataclass
class _Pulser:
    """Rising-edge hold/cooldown timer for EarthBound's 30 Hz menus."""

    hold: tuple[str, ...] = ()
    hold_rem: int = 0
    cool: int = 0

    def active(self) -> tuple[str, ...] | None:
        if self.hold_rem > 0:
            self.hold_rem -= 1
            return self.hold
        if self.cool > 0:
            self.cool -= 1
            return ()
        return None

    def press(self, btn: tuple[str, ...], *, hold: int = 2, cool: int = 7) -> tuple[str, ...]:
        self.hold = btn
        self.hold_rem = max(0, hold - 1)
        self.cool = cool
        return btn


class _WipeContinue:
    """After a party wipe: advance the text and answer the in-game Continue prompt "Yes"."""

    def __init__(self) -> None:
        self.p = _Pulser()
        self.saw_choice, self.confirmed, self.settle = False, False, 0

    def held(self, r: Any) -> tuple[str, ...] | None:
        """Buttons for this frame, or None once the leader is revived and standing at the respawn point."""
        s = r.snap
        leader = next((m for m in s.party if s.party_ids and m.char_id == s.party_ids[0]), s.party[0] if s.party else None)
        rx, ry = u16(r.ram, ADDR_RESPAWN_X), u16(r.ram, ADDR_RESPAWN_Y)
        if (
            self.confirmed and s.controllable and leader and leader.hp > 0
            and leader.afflictions[0] == 0 and math.hypot(s.leader_x - rx, s.leader_y - ry) <= 32.0
        ):
            return None
        if (held := self.p.active()) is not None:
            return held
        if s.focus_window == WIN_TEXT_STANDARD:
            ms = read_menu_state(r.ram, WIN_TEXT_STANDARD)
            if ms and len(ms.options) >= 2:
                if not self.saw_choice:
                    self.saw_choice, self.settle = True, 0
                self.settle += 1
                if self.settle >= 12:
                    opt = next((o for o in ms.options if o.userdata == 1), ms.options[0])
                    btn = steer_menu_button(ms, opt)
                    if btn == ("A",):
                        self.confirmed, self.saw_choice = True, False
                    return self.p.press(btn, cool=14)
                return ()
            self.saw_choice = False
            return self.p.press(("A",), cool=6)
        if s.focus_window != WIN_NONE or s.text_waiting or s.blinking_triangle or u16(r.ram, ADDR_PENDING_INTERACTIONS) != 0:
            self.saw_choice = False
            return self.p.press(("A",), cool=6)
        if s.mode == "battle":
            return r.battle.action(r.ram, s, r.frame)
        return ("A",) if not self.confirmed and r.frame % 15 < 2 else ()


class _Watchdog:
    """No-progress breaker: nothing observable changed for `limit` frames -> press B, then replan."""

    def __init__(self, limit: int = 1500) -> None:
        self.limit, self.sig, self.since, self.left = limit, None, 0, 0

    def filter(self, r: Any, held: tuple[str, ...], *, waiting: bool = False) -> tuple[str, ...]:
        s = r.snap
        sig = (
            s.leader_x, s.leader_y, s.mode, s.focus_window,
            tuple(m.hp for m in s.party), tuple((b.hp, b.consciousness) for b in s.battlers),
        )
        if waiting or sig != self.sig:
            self.sig, self.since = sig, r.frame
        elif not self.left and r.frame - self.since >= self.limit:
            self.left, self.since = 40, r.frame
        if waiting or not self.left:
            return held
        self.left -= 1
        if not self.left:
            r.nav.reset()
        return ("B",) if self.left % 10 >= 8 else ()


@dataclass
class _Approach:
    """Progress memory for one interaction target (see `_approach_and_interact`)."""

    key: Any
    pos: tuple[int, int] = (-9999, -9999)
    since: int = 0
    last: int = -9999
    presses: int = 0
    level: int = 0
    faces: tuple[int, ...] = ()
    back: tuple[str, ...] = ()
    back_until: int = 0
    wait_until: int = 0


@dataclass
class StepOutcome:
    step_id: str
    passed: bool
    reason: str
    frames: int
    x: int
    y: int
    mode: str


class EarthBoundRunner:
    """Clean controller-only Composer over the reference stable-retro SNES core."""

    def __init__(self, *, state: str | None = None, output: Path | None = None, record_tape: bool = True):
        if not ROM_PATH.is_file():
            raise FileNotFoundError(f"Missing ROM at {ROM_PATH}; run snes/earthbound/scripts/setup_rom.py first")
        self.rom = ROM_PATH.read_bytes()
        self.nav = Navigator(self.rom)
        self.battle = BattleController()
        self.output = output or (GAME_DIR / "recordings" / "run_latest")
        self.output.mkdir(parents=True, exist_ok=True)
        self.env = GAME.make_env(render_mode="rgb_array")
        obs = self.env.reset()[0]
        self.state_loads = 0
        self.start_state = state
        if state:
            path = GAME.state_path(state)
            if not path.is_file():
                self.env.close()
                raise FileNotFoundError(f"Missing start pin: {path}")
            self.env.em.set_state(read_state_bytes(path))
            self.env.data.update_ram()
            self.state_loads = 1
        self.obs = obs
        self.ram = read_wram(self.env)
        self.snap = observe(self.ram)
        self.frame = 0
        self.record_tape = record_tape
        self.tape: list[np.ndarray] = []
        self.tracker = CompletionTracker()
        self.battles_won = 0
        self.party_wiped = False
        self.enemies_seen: set[int] = set()
        self.enemies_defeated: set[int] = set()
        self._battle_enemies: set[int] = set()
        self._in_battle = False
        self._recovering = False
        self._appr: _Approach | None = None

    def close(self) -> None:
        self.env.close()

    def _fail(self, sid: str, reason: str, start_f: int) -> StepOutcome:
        s = self.snap
        self.screenshot(f"fail_{sid}.png")
        return StepOutcome(sid, False, reason, self.frame - start_f, s.leader_x, s.leader_y, s.mode)

    def _ok(self, sid: str, reason: str, start_f: int) -> StepOutcome:
        s = self.snap
        return StepOutcome(sid, True, reason, self.frame - start_f, s.leader_x, s.leader_y, s.mode)

    def tick(self, held: tuple[str, ...] = ()) -> Snapshot:
        if self.snap.controllable and self.snap.focus_window == WIN_NONE:
            held = unscramble_mushroom(self.ram, held)
        act = np.asarray(buttons(*held), dtype=np.int8)
        self.obs, _, _, _, _ = self.env.step(act)
        if self.record_tape:
            self.tape.append(act)
        self.frame += 1
        self.ram = read_wram(self.env)
        self.snap = observe(self.ram)
        if self.frame > 120 and self.snap.piracy_flag != 0 and 1 <= self.snap.party_count <= 6:
            raise RuntimeError(f"Anti-piracy flag triggered (PIRACY_FLAG={self.snap.piracy_flag}) at frame {self.frame}")
        if self.frame > 120 and self.snap.party and 1 <= self.snap.party_count <= 6:
            p_cids = {cid for cid in self.snap.party_ids[: self.snap.party_count] if cid in (1, 2, 3, 4)}
            active_m = [m for m in self.snap.party if m.char_id in p_cids]
            if active_m and all(m.afflictions[0] in (1, 2) for m in active_m):
                self.party_wiped = True
        if self.frame > 120 and self.snap.mode == "battle":
            self._in_battle = True
            for b in self.snap.battlers:
                if b.is_enemy and b.enemy_id:
                    self.enemies_seen.add(b.enemy_id)
                    self._battle_enemies.add(b.enemy_id)
        elif self._in_battle and self.snap.mode == "overworld" and not self._recovering:
            self._in_battle = False
            self.battles_won += 1
            self.enemies_defeated.update(self._battle_enemies)
            self._battle_enemies.clear()
            self.battle.on_battle_end()
        self.tracker.update(self.snap, self.frame)
        return self.snap

    def save_pin(self, name: str) -> Path:
        path = GAME.state_path(name)
        write_state_bytes(path, self.env.em.get_state())
        return path

    def screenshot(self, filename: str = "screen.png") -> Path:
        path = self.output / filename
        _save_png(self.obs, path)
        return path

    def plan_global_path(self, target_x: int, target_y: int, **kwargs: Any) -> list[tuple[int, int]] | None:
        return self.nav.plan_global_path(self.ram, self.snap, target_x, target_y, **kwargs)

    # ---- Shared menu & overworld helpers ----

    def _pick_overworld_menu(self, userdata: int, *, fallback: tuple[str, ...] = ("A",)) -> tuple[str, ...]:
        ms = read_menu_state(self.ram, WIN_OVERWORLD_MENU)
        opt = next((o for o in ms.options if o.userdata == userdata), None) if ms else None
        return steer_menu_button(ms, opt) if (ms and opt) else fallback

    def _pick_ally_window(self, char_id: int) -> tuple[str, ...]:
        ms = read_menu_state(self.ram, self.snap.focus_window)
        if not ms or not ms.options or ms.active is None:
            return ()
        opt = next((o for o in ms.options if o.userdata == char_id), None)
        if opt is None:
            if char_id in self.snap.party_ids[: self.snap.party_count]:
                return ()
            opt = ms.options[0]
        return steer_menu_button(ms, opt)

    def _drive_inventory(
        self,
        member: PartyMember | None,
        target_idx: int | None,
        inv_frames: int,
        picked_char: bool,
        pulser: _Pulser,
        *,
        settle_frames: int = 28,
    ) -> tuple[tuple[str, ...], bool]:
        """Handle multi-party character selection and item selection inside WIN_INVENTORY."""
        s = self.snap
        ms = read_menu_state(self.ram, WIN_INVENTORY)
        playable_n = sum(1 for cid in s.party_ids[: s.party_count] if cid in (1, 2, 3, 4))
        if playable_n >= 2 and member is not None and active_battle_char_id(s) != member.char_id:
            picked_char = False
        if playable_n >= 2 and not picked_char:
            need_f = max(settle_frames, 12 + len(member.items) * 2) if member is not None else settle_frames
            if inv_frames >= need_f and member is not None:
                if active_battle_char_id(s) != member.char_id:
                    return pulser.press(("RIGHT",), cool=20), False
                if ms is not None and len(ms.options) >= len(member.items):
                    return pulser.press(("A",), cool=14), True
            return (), False
        if (
            ms
            and ms.options
            and member is not None
            and len(ms.options) >= len(member.items)
            and window_open(self.ram, WIN_TARGET_PROMPT_HDR)
        ):
            opt = ms.options[target_idx] if (target_idx is not None and 0 <= target_idx < len(ms.options)) else None
            return pulser.press(steer_menu_button(ms, opt) if opt is not None else ("B",), cool=7), picked_char
        return (), picked_char

    def _goal_met(self, goal: dict[str, Any]) -> bool:
        s = self.snap
        if "flag" in goal and not event_flag(self.ram, int(goal["flag"])):
            return False
        if "flag_clear" in goal and event_flag(self.ram, int(goal["flag_clear"])):
            return False
        if "pajama" in goal and (s.pajama_flag != 0) != bool(goal["pajama"]):
            return False
        if "party_min" in goal and s.party_count < int(goal["party_min"]):
            return False
        if "item" in goal:
            want_iid = int(goal["item"])
            want_cid = goal.get("char_id")
            if want_cid is not None:
                if not any(want_iid in m.items for m in s.party if m.char_id == int(want_cid)):
                    return False
            elif not any(want_iid in m.items for m in s.party):
                return False
        if "equipped_weapon" in goal and equipped_item_id(s, 0, 0) != int(goal["equipped_weapon"]):
            return False
        if "enemy_defeated" in goal and int(goal["enemy_defeated"]) not in self.enemies_defeated:
            return False
        if "near" in goal:
            nx, ny, tol = goal["near"]
            if math.hypot(s.leader_x - nx, s.leader_y - ny) > tol:
                return False
        if "box" in goal:
            x0, y0, x1, y1 = goal["box"]
            if not (x0 <= s.leader_x <= x1 and y0 <= s.leader_y <= y1):
                return False
        if goal.get("hp_full") or goal.get("pp_full"):
            want_cid = int(goal.get("char_id", s.party_ids[0] if s.party_ids else 1))
            tgt_m = next((m for m in s.party if m.char_id == want_cid), s.party[0] if s.party else None)
            if goal.get("hp_full") and (tgt_m is None or tgt_m.hp_target < tgt_m.max_hp):
                return False
            if goal.get("pp_full") and (tgt_m is None or tgt_m.pp_target < tgt_m.max_pp):
                return False
        if goal.get("not_mushroom") and s.party and s.party[0].afflictions[1] != 0:
            return False
        if goal.get("paula_alive") and not any(m.char_id == 2 and m.hp > 0 and m.afflictions[0] != 1 for m in s.party):
            return False
        if goal.get("require_control") and not s.controllable:
            return False
        return True

    def _approach_and_interact(
        self,
        tx: int,
        ty: int,
        *,
        npc_id: int | None,
        interact_r: float,
        face: int | None,
        button: str,
        wp: tuple[int, int] | None,
        avoid_enemies: bool = False,
        force_replan: bool = False,
        align_tol: int = 4,
    ) -> tuple[tuple[str, ...], tuple[int, int] | None]:
        s = self.snap
        ent_x, ent_y, found = tx, ty, False
        if npc_id is not None:
            ent = next((e for e in read_entities(self.ram) if e.npc_id == int(npc_id)), None)
            if ent is not None:
                ent_x, ent_y, found = ent.x, ent.y, True
        pos = (s.leader_x, s.leader_y)
        key = int(npc_id) if npc_id is not None else (tx, ty)
        a = self._appr
        if a is None or a.key != key or self.frame - a.last > 600:
            a = self._appr = _Approach(key)
        if self.frame - a.last > 90:  # back from a long window or battle: not a stall (short wiggles count)
            a.pos, a.since = pos, self.frame
        a.last = self.frame
        if self.frame < a.back_until:
            return a.back, None
        if self.frame < a.wait_until:  # give a wandering NPC time to clear
            return (), None
        if face is None and a.faces and a.level >= 2:  # earlier presses hit nothing: try another side
            face, align_tol = a.faces[(a.level // 2 - 1) % 4], 4
        stand_off = 12
        if getattr(s, "walking_style", 0) == 10:  # Lost Underworld miniature sprites have a narrower talk hitbox
            align_tol, stand_off = min(align_tol, 1), 8
        aligned, stand = True, None
        if face == 0:
            stand = (ent_x, ty if ty > ent_y else ent_y + stand_off)
            aligned = abs(s.leader_x - ent_x) <= align_tol and s.leader_y > ent_y
        elif face == 4:
            stand = (ent_x, ty if ty < ent_y else ent_y - stand_off)
            aligned = abs(s.leader_x - ent_x) <= align_tol and s.leader_y < ent_y
        elif face == 2:
            stand = (tx if tx < ent_x else ent_x - stand_off, ent_y)
            aligned = abs(s.leader_y - ent_y) <= align_tol and s.leader_x < ent_x
        elif face == 6:
            stand = (tx if tx > ent_x else ent_x + stand_off, ent_y)
            aligned = abs(s.leader_y - ent_y) <= align_tol and s.leader_x > ent_x
        if not aligned or math.hypot(s.leader_x - ent_x, s.leader_y - ent_y) > interact_r:
            if math.hypot(pos[0] - a.pos[0], pos[1] - a.pos[1]) >= 12.0:
                a.pos, a.since = pos, self.frame
            stall = self.frame - a.since
            if stall >= 240:
                self._escalate_approach(a, face, ent_x, ent_y, pressing=False)
                return a.back, None
            # Aim at the stand point, not the NPC: the NPC may be behind a desk or counter. With no live
            # NPC, `to` is itself the spot to reach, so once lined up head straight for it.
            if stand and aligned and not (found and math.hypot(stand[0] - ent_x, stand[1] - ent_y) <= interact_r):
                stand = None
            gap = math.hypot(stand[0] - pos[0], stand[1] - pos[1]) if stand else 0.0
            aim_x, aim_y = stand if stand and gap > 3 else (ent_x, ent_y)
            dz = 0.5 if align_tol <= 1 else 2.0
            if (aligned or align_tol <= 1) and stand and gap <= 16:
                if gap > dz:
                    return dir_buttons(aim_x - s.leader_x, aim_y - s.leader_y, deadzone=dz), wp
            if self.frame - self.nav.wp_frame >= 6 or force_replan or wp is None:
                wp = self.nav.plan_waypoint(
                    self.ram,
                    s,
                    self.frame,
                    int(aim_x),
                    int(aim_y),
                    ignore_npc_id=int(npc_id) if npc_id is not None else None,
                    force_replan=force_replan or stall in (90, 150),
                    avoid_enemies=avoid_enemies,
                    avoid_npcs=stall >= 90,
                )
                self.nav.wp_frame = self.frame
            aim = wp if wp is not None else (int(aim_x), int(aim_y))
            return dir_buttons(aim[0] - s.leader_x, aim[1] - s.leader_y, deadzone=dz), wp
        a.pos, a.since = pos, self.frame
        dx, dy = ent_x - s.leader_x, ent_y - s.leader_y
        want_dir = int(face) if face is not None else ((2 if dx > 0 else 6) if abs(dx) >= abs(dy) else (4 if dy > 0 else 0))
        if s.leader_dir != want_dir:
            return (DIR_TO_BUTTON[want_dir] if self.frame % 8 < 2 else ()), wp
        if self.frame % 12 == 0:
            a.presses += 1
            if a.presses > 5:  # five presses in range and still here: they are not reaching anyone
                self._escalate_approach(a, face, ent_x, ent_y, pressing=True)
        return (((button,) if self.frame % 12 < 2 else ()), wp)

    def _escalate_approach(self, a: _Approach, face: int | None, ent_x: int, ent_y: int, *, pressing: bool) -> None:
        """Change something. Dead presses: step closer, then try other sides. Blocked: back off, wait, return.

        Back-offs stay tiny: indoors a long one walks out through the door behind.
        """
        s = self.snap
        dx, dy = ent_x - s.leader_x, ent_y - s.leader_y
        a.level += 1
        a.presses, a.pos, a.since = 0, (s.leader_x, s.leader_y), self.frame
        if face is None and not a.faces:
            h, v = (2 if dx >= 0 else 6), (4 if dy >= 0 else 0)
            first, second = (h, v) if abs(dx) >= abs(dy) else (v, h)
            a.faces = (first, second, (first + 4) % 8, (second + 4) % 8)
        if pressing and a.level % 2:  # lean into the NPC; collision stops us at talking distance
            a.back, a.back_until = dir_buttons(dx, dy), self.frame + 12
            return
        if pressing and a.faces:  # next side is picked up by the caller
            return
        away = {0: "DOWN", 4: "UP", 2: "LEFT", 6: "RIGHT"}.get(face) or (dir_buttons(-dx, -dy) or ("DOWN",))[0]
        sides = ("LEFT", "RIGHT") if away in ("UP", "DOWN") else ("UP", "DOWN")
        a.back = ((away,), (away, sides[0]), (away, sides[1]))[a.level % 3]
        a.back_until = self.frame + 16
        a.wait_until = a.back_until + 60 * min(a.level, 3)

    # ---- Run survival: wipe Continue and post-timeout unstick ----

    def _continue_after_wipe(self, timeout: int = 24000) -> bool:
        """Take the legal in-game Continue after a wipe. A lost battle is not counted as won."""
        cont = _WipeContinue()
        self._recovering = True
        try:
            for _ in range(timeout):
                held = cont.held(self)
                if held is None:
                    self.party_wiped = False
                    return True
                self.tick(held)
            return False
        finally:
            self._recovering, self._in_battle = False, False
            self._battle_enemies.clear()
            self.battle.on_battle_end()
            self.nav.reset()

    def _unstick(
        self, away_from: list[int] | None = None, attempt: int = 1, *, battle_cap: int = 18000, menu_cap: int = 2400
    ) -> None:
        """Between retries: finish any battle, close menus/dialogue, back away from the target, forget paths."""
        battle_f = menu_f = 0
        while not self.party_wiped:
            s = self.snap
            if s.mode == "battle" and battle_f < battle_cap:
                battle_f += 1
                self.tick(self.battle.action(self.ram, s, self.frame))
                continue
            if (s.controllable and s.focus_window == WIN_NONE) or menu_f >= menu_cap:
                break
            btn = ("A",) if menu_f >= 600 and menu_f % 20 >= 10 else ("B",)
            self.tick(btn if menu_f % 10 < 2 else ())
            menu_f += 1
        s = self.snap
        moves = [(d, 12) for d in _WIGGLE_DIRS]
        if away_from is not None:
            away = dir_buttons(s.leader_x - away_from[0], s.leader_y - away_from[1]) or ("DOWN",)
            side = ("LEFT", "RIGHT")[attempt % 2] if away[0] in ("UP", "DOWN") else ("UP", "DOWN")[attempt % 2]
            moves = [(away[:1], 12), ((away[0], side), 12)]
        for direction, n in moves:
            for _ in range(n):
                if self.party_wiped or not self.snap.controllable:
                    break
                self.tick(direction)
        for _ in range(90 if away_from is not None else 4):
            self.tick(())
        self.nav.reset()

    # ---- Step skills ----

    def boot_new_game(self, max_frames: int = 7500) -> StepOutcome:
        """Cold power-on -> File Select Slot 1 -> Fast text -> default names -> awake in bedroom."""
        start_f = self.frame
        naming_cooldown = 0
        press_phase = 0
        text_speed_frames = 0
        text_speed_moved_up = False
        for _ in range(max_frames):
            s = self.snap
            if s.controllable and s.leader_x > 0 and s.leader_y > 0 and s.pajama_flag != 0:
                return self._ok("boot_new_game", "bedroom_awake", start_f)
            held: tuple[str, ...] = ()
            if naming_cooldown > 0:
                naming_cooldown -= 1
            elif s.mode == "title_or_intro":
                if self.frame > 40 and self.frame % 12 < 2:
                    held = ("A",)
            elif s.focus_window == WIN_FILE_SELECT_MAIN:
                if self.frame % 12 < 2:
                    held = ("A",)
            elif s.focus_window == WIN_FILE_SELECT_TEXT_SPEED:
                text_speed_frames += 1
                if text_speed_frames >= 8:
                    if not text_speed_moved_up:
                        held, text_speed_moved_up, naming_cooldown = ("UP",), True, 8
                    elif self.frame % 12 < 2:
                        held = ("A",)
            elif s.focus_window in (WIN_FILE_SELECT_MUSIC_MODE, WIN_FILE_SELECT_FLAVOUR_CHOICE, 0x24):
                if self.frame % 12 < 2:
                    held = ("A",)
            elif s.focus_window in (WIN_FILE_SELECT_NAMING_KEYBOARD, WIN_FILE_SELECT_NAMING_NAME_BOX):
                if press_phase == 0:
                    held, press_phase, naming_cooldown = ("UP",), 1, 4
                elif press_phase == 1:
                    held, press_phase, naming_cooldown = ("A",), 2, 8
                else:
                    held, press_phase, naming_cooldown = ("START",), 0, 16
            elif s.focus_window != WIN_NONE:
                if self.frame % 10 < 2:
                    held = ("A",)
            elif (s.text_waiting or s.blinking_triangle) and self.frame % 8 < 2:
                held = ("A",)
            self.tick(held)
        return self._fail("boot_new_game", "timeout", start_f)

    def _equip_slot(self, step: dict[str, Any]) -> StepOutcome:
        sid = str(step.get("id", "equip"))
        slot, char_id, want_item = int(step.get("slot", 0)), int(step.get("char_id", 1)), int(step.get("item_id", 0))
        start_f = self.frame
        for _ in range(6):
            self.tick(())
        p = _Pulser()
        ctrl_streak, fw_frames, last_fw, picked_char = 0, 0, WIN_NONE, False
        self.party_wiped = False
        for _ in range(max(1500, int(step.get("timeout", 600)))):
            s = self.snap
            if self.party_wiped:
                return self._fail(sid, "party_wiped", start_f)
            if s.focus_window != last_fw:
                last_fw, fw_frames = s.focus_window, 0
                if s.focus_window in (WIN_NONE, WIN_OVERWORLD_MENU):
                    picked_char = False
            else:
                fw_frames += 1
            member = next((m for m in s.party if m.char_id == char_id), s.party[0] if s.party else None)
            if want_item and member is not None:
                inv_slot = member.equipment[slot] if slot < len(member.equipment) else 0
                equipped = (member.items[inv_slot - 1] if 1 <= inv_slot <= len(member.items) else 0) == want_item
            else:
                equipped = bool(member) and member.equipment[slot] != 0
            if equipped and s.controllable:
                ctrl_streak += 1
                if ctrl_streak >= 8:
                    return self._ok(sid, "equipped", start_f)
            else:
                ctrl_streak = 0
            if s.mode == "battle":
                held = self.battle.action(self.ram, s, self.frame)
            elif (held := p.active()) is None:
                held = ()
                if equipped:
                    if s.focus_window != WIN_NONE:
                        held = p.press(("A",) if s.focus_window == WIN_TEXT_STANDARD else ("B",), cool=8)
                    elif not s.controllable and (s.text_waiting or s.blinking_triangle or u16(self.ram, ADDR_PENDING_INTERACTIONS) != 0):
                        held = p.press(("A",), cool=6)
                elif s.focus_window == WIN_NONE:
                    if s.controllable:
                        held = p.press(("A",), cool=8)
                    elif s.text_waiting or s.blinking_triangle or u16(self.ram, ADDR_PENDING_INTERACTIONS) != 0:
                        held = p.press(("A",), cool=6)
                elif s.focus_window == WIN_TEXT_STANDARD:
                    held = p.press(("A",), cool=6)
                elif s.focus_window == WIN_OVERWORLD_MENU:
                    held = p.press(self._pick_overworld_menu(4), cool=7)
                elif s.focus_window in WIN_ALLY_SELECT_WINDOWS:
                    held = p.press(self._pick_ally_window(char_id), cool=7)
                elif s.focus_window == WIN_EQUIP_MENU_STATS:
                    if fw_frames >= 18:
                        if active_battle_char_id(s) != char_id:
                            held = p.press(("RIGHT",), cool=18)
                        else:
                            picked_char = True
                            held = p.press(("A",), cool=14)
                elif s.focus_window == WIN_EQUIP_MENU:
                    playable_n = sum(1 for cid in s.party_ids[: s.party_count] if cid in (1, 2, 3, 4))
                    if playable_n >= 2 and not picked_char:
                        if fw_frames >= 24:
                            if active_battle_char_id(s) != char_id:
                                held = p.press(("RIGHT",), cool=18)
                            else:
                                picked_char = True
                                held = p.press(("A",), cool=14)
                    elif fw_frames >= 18:
                        ms = read_menu_state(self.ram, WIN_EQUIP_MENU)
                        if ms and len(ms.options) >= 4 and ms.cursor_x <= 2:
                            btn = ("DOWN",) if ms.cursor_y < slot else (("UP",) if ms.cursor_y > slot else ("A",))
                            held = p.press(btn, cool=8)
                elif s.focus_window == WIN_EQUIP_MENU_ITEMLIST and fw_frames >= 12:
                    ms = read_menu_state(self.ram, WIN_EQUIP_MENU_ITEMLIST)
                    if ms and ms.options and ms.cursor_x <= 2:
                        want_inv = (member.items.index(want_item) + 1) if (want_item and member is not None and want_item in member.items) else 0
                        opt = next((o for o in ms.options if o.userdata == want_inv), ms.options[0]) if want_inv else ms.options[0]
                        btn = ("DOWN",) if ms.cursor_y < opt.text_y else (("UP",) if ms.cursor_y > opt.text_y else ("A",))
                        held = p.press(btn, cool=8)
            self.tick(held)
        return self._fail(sid, "timeout", start_f)

    def _heal_step(self, step: dict[str, Any]) -> StepOutcome:
        sid = str(step.get("id", "heal"))
        min_ratio = float(step.get("min_hp_ratio", 0.85))
        char_id = int(step.get("char_id", 1))
        start_f = self.frame
        p, picked_char, inv_frames = _Pulser(), False, 0
        watch = _Watchdog()
        for _ in range(max(1800, int(step.get("timeout", 600)))):
            s = self.snap
            if self.party_wiped:
                return self._fail(sid, "party_wiped", start_f)
            picked_char, inv_frames = (False, 0) if s.focus_window != WIN_INVENTORY else (picked_char, inv_frames + 1)
            ness = next((m for m in s.party if m.char_id == char_id), s.party[0] if s.party else None)
            need_cure = bool(
                step.get("cure", True)
                and ness and char_id == 1 and ness.level >= 24 and ness.pp >= 8
                and (ness.afflictions[0] in (4, 5) or ness.afflictions[2] == 2 or ness.afflictions[3] == 1)
            )
            food_id = next((fid for fid in FOOD_HEAL_PRIORITY if ness and fid in ness.items), 0)
            need_pp_pudding = bool(
                ness and char_id == 1 and ITEM_MAGIC_PUDDING in ness.items
                and (
                    (ness.pp < 8 and not food_id and (need_cure or ness.hp_target < int(ness.max_hp * min_ratio)))
                    or (step.get("min_pp") and ness.pp_target < int(step["min_pp"]))
                )
            )
            if need_pp_pudding:
                food_id = ITEM_MAGIC_PUDDING
            playable_n = sum(1 for cid in s.party_ids[: s.party_count] if cid in (1, 2, 3, 4))
            prefer_food = need_pp_pudding or bool(
                not need_cure
                and playable_n <= 1
                and ness
                and char_id == 1
                and food_id in (ITEM_CROISSANT, ITEM_HAMBURGER)
                and (
                    (10 <= ness.level < 20 and (ness.max_hp - ness.hp_target <= 65 or ness.pp < max(25, int(ness.max_pp * 0.80))))
                    or (8 <= ness.level < 10 and ness.items.count(ITEM_HAMBURGER) >= 3 and ness.pp < ness.max_pp)
                )
            )
            use_psi = (not need_pp_pudding) and (need_cure or bool(ness and char_id == 1 and ness.level >= 2 and ness.pp >= 5 and not prefer_food))
            need = need_pp_pudding or need_cure or bool(ness and (use_psi or food_id) and ness.hp_target < int(ness.max_hp * min_ratio))
            want_psi_id = PSI_HEALING_BETA if need_cure else (PSI_LIFEUP_BETA if (ness and ness.level >= 20 and ness.pp >= 8) else PSI_LIFEUP_ALPHA)
            if not need and s.controllable:
                return self._ok(sid, "healed", start_f)
            if s.mode == "battle":
                held = self.battle.action(self.ram, s, self.frame)
            elif (held := p.active()) is None:
                held = ()
                if not need:
                    if s.focus_window != WIN_NONE:
                        held = p.press(("A",) if s.focus_window == WIN_TEXT_STANDARD else ("B",), cool=7)
                    elif not s.controllable and (s.text_waiting or s.blinking_triangle or u16(self.ram, ADDR_PENDING_INTERACTIONS) != 0):
                        held = p.press(("A",), cool=6)
                elif s.focus_window == WIN_NONE:
                    if s.controllable:
                        held = p.press(("A",), cool=8)
                    elif s.text_waiting or s.blinking_triangle or u16(self.ram, ADDR_PENDING_INTERACTIONS) != 0:
                        held = p.press(("A",), cool=6)
                elif s.focus_window == WIN_OVERWORLD_MENU:
                    held = p.press(self._pick_overworld_menu(3 if use_psi else 2, fallback=("B",)), cool=7)
                elif s.focus_window in WIN_ALLY_SELECT_WINDOWS:
                    held = p.press(self._pick_ally_window(char_id), cool=7)
                elif s.focus_window == WIN_INVENTORY:
                    idx = ness.items.index(food_id) if (ness is not None and food_id in ness.items) else None
                    held, picked_char = self._drive_inventory(ness, idx, inv_frames, picked_char, p)
                elif s.focus_window == WIN_INVENTORY_MENU:
                    ms = read_menu_state(self.ram, WIN_INVENTORY_MENU)
                    opt = next((o for o in ms.options if o.userdata == 1), None) if ms else None
                    held = p.press(steer_menu_button(ms, opt) if (ms and opt) else ("A",), cool=8)
                elif s.focus_window == WIN_TEXT_STANDARD:
                    if window_open(self.ram, WIN_TARGET_PROMPT_HDR):
                        held = p.press(("RIGHT",), cool=16) if active_battle_char_id(s) != 1 else p.press(("A",), cool=14)
                    else:
                        ms = read_menu_state(self.ram, WIN_TEXT_STANDARD)
                        if ms and ms.options:
                            opt = next((o for o in ms.options if o.userdata == want_psi_id), None)
                            if opt is None:
                                row0 = [o for o in ms.options if o.text_y == 0]
                                opt = min(row0, key=lambda o: o.text_x) if row0 else ms.options[0]
                            held = p.press(steer_menu_button(ms, opt), cool=7)
                        else:
                            held = p.press(("A",), cool=7)
                else:
                    held = p.press(("A",), cool=7)
            self.tick(watch.filter(self, held))
        return self._fail(sid, "timeout", start_f)

    def _use_item_step(self, step: dict[str, Any], *, reload_map: bool = False) -> StepOutcome:
        sid = str(step.get("id", "reload_map" if reload_map else "use_item"))
        item_id = ITEM_SOUND_STONE if reload_map else int(step["item_id"])
        target, face, goal = step.get("to"), step.get("face"), step.get("goal", {})
        allow_wipe = bool(step.get("allow_wipe", False))
        start_f = self.frame
        p = _Pulser()
        used, saw_non_ctrl, picked_char, inv_frames = False, False, False, 0
        wp: tuple[int, int] | None = None
        self.battle.flee_trash = False
        self.party_wiped = False
        for _ in range(int(step.get("timeout", 1800 if reload_map else 1200))):
            s = self.snap
            if self.party_wiped and not allow_wipe:
                return self._fail(sid, "party_wiped", start_f)
            if reload_map:
                if used and not s.controllable:
                    saw_non_ctrl = True
                if used and saw_non_ctrl and s.controllable:
                    return self._ok(sid, "reloaded_map", start_f)
            else:
                if goal and self._goal_met(goal):
                    return self._ok(sid, "goal_met", start_f)
                if not goal and used and s.controllable:
                    return self._ok(sid, "used", start_f)
            picked_char, inv_frames = (False, 0) if s.focus_window != WIN_INVENTORY else (picked_char, inv_frames + 1)
            if s.mode == "battle":
                held = self.battle.action(self.ram, s, self.frame)
            elif (held := p.active()) is None:
                held = ()
                if reload_map and used:
                    held = ("B",) if self.frame % 8 < 2 else ()
                elif s.focus_window == WIN_NONE:
                    if not s.controllable:
                        held = ("A",) if (s.text_waiting or s.blinking_triangle or u16(self.ram, ADDR_PENDING_INTERACTIONS) != 0) and self.frame % 6 < 2 else ()
                    elif target is not None and math.hypot(s.leader_x - target[0], s.leader_y - target[1]) > 3.0:
                        dist_t = math.hypot(s.leader_x - target[0], s.leader_y - target[1])
                        if dist_t <= 24.0 or not step.get("astar", True):
                            aim = (int(target[0]), int(target[1]))
                        else:
                            if self.frame - self.nav.wp_frame >= 6 or wp is None:
                                wp = self.nav.plan_waypoint(self.ram, s, self.frame, int(target[0]), int(target[1]))
                                self.nav.wp_frame = self.frame
                            aim = wp if wp is not None else (int(target[0]), int(target[1]))
                        held = dir_buttons(aim[0] - s.leader_x, aim[1] - s.leader_y)
                    elif face is not None and s.leader_dir != int(face):
                        if self.frame % 8 < 2:
                            held = DIR_TO_BUTTON[int(face)]
                    else:
                        held = p.press(("A",), cool=8)
                elif s.focus_window == WIN_OVERWORLD_MENU:
                    held = p.press(self._pick_overworld_menu(2), cool=7)
                elif s.focus_window in WIN_ALLY_SELECT_WINDOWS:
                    holder = next((m for m in s.party if item_id in m.items), s.party[0] if s.party else None)
                    held = p.press(self._pick_ally_window(holder.char_id if holder else 1), cool=7)
                elif s.focus_window == WIN_INVENTORY:
                    member = next((m for m in s.party if item_id in m.items), s.party[0] if s.party else None)
                    idx = member.items.index(item_id) if (member and item_id in member.items) else None
                    held, picked_char = self._drive_inventory(member, idx, inv_frames, picked_char, p)
                elif s.focus_window == WIN_INVENTORY_MENU:
                    ms = read_menu_state(self.ram, WIN_INVENTORY_MENU)
                    opt = next((o for o in ms.options if o.userdata == 1), None) if ms else None
                    btn = steer_menu_button(ms, opt) if (ms and opt) else ("A",)
                    if btn == ("A",):
                        used = True
                    held = p.press(btn, cool=10 if reload_map else 8)
                else:
                    held = p.press(("A",), cool=6)
            self.tick(held)
        return self._fail(sid, "timeout", start_f)

    def _atm_step(self, step: dict[str, Any]) -> StepOutcome:
        sid = str(step.get("id", "atm"))
        start_f = self.frame
        need = max(0, int(step.get("min_cash", 80)) - self.snap.cash)
        withdraw_amt = (min(self.snap.bank, ((need + 9) // 10) * 10) // 10) * 10
        if withdraw_amt < 10:
            return self._ok(sid, "already_funded", start_f)
        target_cash = self.snap.cash + withdraw_amt
        # NUM_SELECT_PROMPT reads UP from PAD_HELD, so use 1-frame holds with 5f cooldown
        digits_seq: list[tuple[tuple[str, ...], int, int]] = []
        rem, place = withdraw_amt, 0
        while rem > 0:
            d = rem % 10
            if d > 0:
                while place > 0:
                    digits_seq.append((("LEFT",), 2, 6))
                    place -= 1
                digits_seq.extend((("UP",), 1, 5) for _ in range(d))
            rem //= 10
            place += 1
        digits_seq.append((("A",), 2, 12))

        npc_id, tx, ty = step.get("npc_id"), int(step["to"][0]), int(step["to"][1])
        interact_r, face, button = float(step.get("interact_radius", 20.0)), step.get("face", 0), str(step.get("button", "L"))
        p, wp = _Pulser(), None
        picked_withdraw, num_idx, num_settle, withdrew = False, 0, 0, False
        for _ in range(int(step.get("timeout", 2400))):
            s = self.snap
            if s.cash >= target_cash:
                withdrew = True
            if withdrew and s.controllable:
                return self._ok(sid, f"withdrew_{withdraw_amt}", start_f)
            if (held := p.active()) is None:
                held = ()
                if s.focus_window == WIN_NONE:
                    if s.controllable:
                        held, wp = self._approach_and_interact(tx, ty, npc_id=npc_id, interact_r=interact_r, face=face, button=button, wp=wp)
                    elif (s.text_waiting or s.blinking_triangle or u16(self.ram, ADDR_PENDING_INTERACTIONS) != 0) and self.frame % 6 < 2:
                        held = ("A",)
                elif s.focus_window == WIN_OVERWORLD_MENU:
                    held = p.press(("A",) if button == "A" else ("B",), cool=8)
                elif s.focus_window == WIN_TEXT_STANDARD:
                    ms = read_menu_state(self.ram, WIN_TEXT_STANDARD)
                    if withdrew:
                        held = p.press(("A",), cool=6)
                    elif ms and ms.options and not picked_withdraw:
                        btn = steer_menu_button(ms, min(ms.options, key=lambda o: (o.text_y, o.text_x)))
                        if btn == ("A",):
                            picked_withdraw, num_settle = True, 0
                        held = p.press(btn, cool=10)
                    elif picked_withdraw and window_open(self.ram, WIN_CARRIED_MONEY) and not s.text_waiting and not s.blinking_triangle:
                        num_settle += 1
                        if num_settle >= 14 and num_idx < len(digits_seq):
                            btn, h_len, c_len = digits_seq[num_idx]
                            num_idx += 1
                            held = p.press(btn, hold=h_len, cool=c_len)
                        elif num_idx >= len(digits_seq):
                            held = p.press(("A",), cool=10)
                    else:
                        held = p.press(("A",), cool=6)
                else:
                    held = p.press(("A",), cool=6)
            self.tick(held)
        return self._fail(sid, "timeout", start_f)

    def _shop_step(self, step: dict[str, Any]) -> StepOutcome:
        sid = str(step.get("id", "shop"))
        buy_list = [int(i) for i in step.get("buy", ())]
        buy_up_to = {int(k): int(v) for k, v in step.get("buy_up_to", {}).items()}
        want_equip, want_sell_old = bool(step.get("equip", True)), bool(step.get("sell_old", True))
        require_all, buyer_cid = bool(step.get("require_all", False)), int(step.get("buyer_char_id", 1))
        start_f = self.frame

        def _next_needed() -> int | None:
            buyer = next((m for m in self.snap.party if m.char_id == buyer_cid), self.snap.party[0] if self.snap.party else None)
            if buyer is None or len(buyer.items) >= 14:
                return None
            for iid in buy_list:
                if iid not in buyer.items:
                    return iid
            for iid, qty in buy_up_to.items():
                if buyer.items.count(iid) < qty:
                    return iid
            return None

        if _next_needed() is None:
            return self._ok(sid, "already_owned", start_f)

        npc_id, tx, ty = step.get("npc_id"), int(step["to"][0]), int(step["to"][1])
        interact_r, face, button = float(step.get("interact_radius", 24.0)), step.get("face", 0), str(step.get("button", "A"))
        p, wp = _Pulser(), None
        ever_opened, done_shop, in_choice = False, False, False
        yesno_stage, choice_settle, shop_settle, last_cash = 0, 0, 0, self.snap.cash
        bought_last, pending_buy, left_list, ctrl_streak = False, False, False, 0
        watch = _Watchdog()

        for _ in range(int(step.get("timeout", 3000))):
            s = self.snap
            if s.cash < last_cash:
                bought_last, pending_buy, left_list, yesno_stage = want_equip, False, False, 0
            last_cash = s.cash
            if (done_shop or (ever_opened and _next_needed() is None)) and s.controllable:
                ctrl_streak += 1
                if ctrl_streak >= 8:
                    return self._fail(sid, "short_inventory", start_f) if (require_all and _next_needed() is not None) else self._ok(sid, "shopped", start_f)
            else:
                ctrl_streak = 0
            if s.focus_window != WIN_SHOP_ITEMS:
                shop_settle = 0
            if (held := p.active()) is None:
                held = ()
                if s.focus_window == WIN_NONE:
                    if s.controllable:
                        held, wp = self._approach_and_interact(tx, ty, npc_id=npc_id, interact_r=interact_r, face=face, button=button, wp=wp)
                    elif (s.text_waiting or s.blinking_triangle or u16(self.ram, ADDR_PENDING_INTERACTIONS) != 0) and self.frame % 6 < 2:
                        held = ("A",)
                elif s.focus_window == WIN_OVERWORLD_MENU:
                    held = p.press(("A",) if button == "A" else ("B",), cool=8)
                elif s.focus_window in WIN_ALLY_SELECT_WINDOWS:
                    held = p.press(self._pick_ally_window(buyer_cid), cool=8)
                elif s.focus_window == WIN_SHOP_ITEMS:
                    ever_opened, in_choice, bought_last = True, False, False
                    shop_settle += 1
                    if pending_buy and left_list:
                        done_shop, pending_buy, left_list = True, False, False
                    want_id = _next_needed()
                    if done_shop or want_id is None:
                        done_shop = True
                        held = p.press(("B",), cool=10)
                    else:
                        ms = read_menu_state(self.ram, WIN_SHOP_ITEMS)
                        opt = next((o for o in ms.options if o.userdata == want_id), None) if ms else None
                        if opt is None:
                            if shop_settle < 16:
                                held = ()
                            else:
                                done_shop = True
                                held = p.press(("B",), cool=10)
                        else:
                            btn = steer_menu_button(ms, opt)
                            if btn == ("A",):
                                pending_buy, left_list = True, False
                            held = p.press(btn, cool=10)
                elif s.focus_window == WIN_TEXT_STANDARD:
                    if pending_buy:
                        left_list = True
                    ms = read_menu_state(self.ram, WIN_TEXT_STANDARD)
                    if ms and len(ms.options) >= 2:
                        if not in_choice:
                            in_choice, choice_settle = True, 0
                        choice_settle += 1
                        if choice_settle >= 8:
                            if any("buy" in o.label.lower() for o in ms.options):
                                if done_shop or _next_needed() is None:
                                    held = p.press(("B",), cool=10)
                                else:
                                    tgt = next((o for o in ms.options if "buy" in o.label.lower()), ms.options[0])
                                    held = p.press(steer_menu_button(ms, tgt), cool=10)
                            else:
                                yes_opt = min(ms.options, key=lambda o: (o.text_y, o.text_x))
                                no_opt = max(ms.options, key=lambda o: (o.text_y, o.text_x))
                                if bought_last and yesno_stage == 0:
                                    btn = steer_menu_button(ms, yes_opt if want_equip else no_opt)
                                    if btn == ("A",):
                                        yesno_stage, in_choice = 1, False
                                elif bought_last and yesno_stage == 1 and want_equip:
                                    btn = steer_menu_button(ms, yes_opt if want_sell_old else no_opt)
                                    if btn == ("A",):
                                        yesno_stage, bought_last, in_choice = 2, False, False
                                else:
                                    more = (not done_shop) and (_next_needed() is not None)
                                    btn = steer_menu_button(ms, yes_opt if more else no_opt)
                                    if btn == ("A",):
                                        in_choice = False
                                        if not more:
                                            done_shop = True
                                held = p.press(btn, cool=10)
                    else:
                        in_choice = False
                        held = p.press(("A",), cool=6)
                else:
                    held = p.press(("A",), cool=6)
            self.tick(watch.filter(self, held))
        return self._fail(sid, "timeout", start_f)

    def _grind_step(self, step: dict[str, Any]) -> StepOutcome:
        sid = str(step.get("id", "grind"))
        min_level, char_slot, min_money = int(step.get("min_level", 6)), int(step.get("char_slot", 0)), int(step.get("min_money", 0))
        patrol: list[list[int]] = list(step.get("patrol", ()))
        heal_pos, min_pp = step.get("heal_pos"), int(step.get("min_pp", 0))
        refill_steps: list[dict[str, Any]] = list(step.get("refill_steps", ()))
        start_f = self.frame
        p_idx, wp, stuck, chase_ban_until = 0, None, 0, -1
        last_pos = anchor_pos = (self.snap.leader_x, self.snap.leader_y)
        anchor_f = self.frame
        self.battle.flee_trash = False
        self.party_wiped = False
        timeout, soft_after = int(step.get("timeout", 18000)), int(step.get("soft_after", 0))
        refill_ban_until = heal_ban_until = -1
        advances = 0
        while True:
            s = self.snap
            if self.party_wiped:
                return self._fail(sid, "party_wiped", start_f)
            m = s.party[char_slot] if char_slot < len(s.party) else None
            elapsed = self.frame - start_f
            leveled = bool(m and m.level >= min_level)
            if leveled and s.controllable:
                if (s.cash + s.bank) >= min_money:
                    return self._ok(sid, f"lv{m.level}", start_f)
                if soft_after and elapsed >= soft_after and s.focus_window == WIN_NONE:
                    return self._ok(sid, "soft_money", start_f)
                if elapsed >= timeout:
                    return self._ok(sid, "soft_timeout", start_f)
            # Leveled but mid-battle/dialogue at the deadline: allow a bounded grace to get control back.
            if elapsed >= timeout + (3600 if leveled else 0):
                break
            held: tuple[str, ...] = ()
            if s.mode == "battle":
                held, stuck, anchor_pos, anchor_f = self.battle.action(self.ram, s, self.frame), 0, (s.leader_x, s.leader_y), self.frame
            elif s.focus_window != WIN_NONE:
                btn = ("B",) if s.focus_window == WIN_OVERWORLD_MENU else ("A",)
                held = btn if self.frame % 6 < 2 else ()
            elif not s.controllable:
                if (s.text_waiting or s.blinking_triangle or u16(self.ram, ADDR_PENDING_INTERACTIONS) != 0) and self.frame % 4 < 2:
                    held = ("A",)
            elif s.controllable and patrol:
                need_fm = bool(
                    step.get("need_flying_man")
                    and m
                    and m.level < 30
                    and not any(cid > 4 for cid in s.party_ids[: s.party_count])
                    and not event_flag(self.ram, FLG_FLYINGMAN_3)
                )
                can_refill_cash = (not step.get("refill_min_cash")) or s.cash >= int(step["refill_min_cash"])
                need_mushroom_refill = bool(step.get("refill_on_mushroom") and m and m.afflictions[1] != 0)
                grind_box = step.get("box")
                out_of_box = bool(grind_box and not (grind_box[0] <= s.leader_x <= grind_box[2] and grind_box[1] <= s.leader_y <= grind_box[3]))
                if self.frame >= refill_ban_until and ((out_of_box or (min_pp > 0 and m and m.pp_target < min(min_pp, int(m.max_pp * 0.50)) and can_refill_cash) or need_mushroom_refill or need_fm) and (heal_pos or refill_steps)):
                    refill_f = self.frame
                    if refill_steps:
                        for rstep in refill_steps:
                            rout = self.play_step(rstep)
                            if rout.frames > 0 or not rout.passed:
                                print(f"    [refill:{rout.step_id:18s}] {'OK' if rout.passed else 'FAIL'} ({rout.reason}, {rout.frames}f, pos=({rout.x},{rout.y}))", flush=True)
                            if self.party_wiped:
                                return self._fail(sid, "party_wiped", start_f)
                            if not rout.passed and "only_if_box" not in rstep:
                                continue
                    else:
                        hx, hy = int(heal_pos[0]), int(heal_pos[1])
                        pre = self.play_step({
                            "id": f"{sid}_spring_pre", "kind": "walk", "to": [hx, hy + 18],
                            "tol": 4, "avoid_enemies": False, "flee_trash": True, "timeout": 4000,
                        })
                        if pre.passed:
                            self.play_step({
                                "id": f"{sid}_spring", "kind": "walk", "to": [hx, hy],
                                "astar": False, "flee_trash": True, "wait_at_target": True,
                                "goal": {"pp_full": True, "require_control": True}, "timeout": 4500,
                            })
                    self.battle.flee_trash = False
                    wp, p_idx, stuck, anchor_pos, anchor_f = None, 0, 0, (self.snap.leader_x, self.snap.leader_y), self.frame
                    self.nav.reset()
                    if self.frame == refill_f:  # every refill step skipped: do not re-enter without ticking
                        refill_ban_until = self.frame + 600
                    continue
                has_heal = bool(m and ((m.level >= 2 and m.pp >= 5) or any(f in m.items for f in FOOD_HEAL_PRIORITY)))
                if m and has_heal and m.hp_target < int(m.max_hp * 0.70) and self.frame >= heal_ban_until:
                    heal_f = self.frame
                    self._heal_step({"id": f"{sid}_heal", "min_hp_ratio": 0.85, "timeout": 300})
                    if self.frame == heal_f:  # nothing usable: patrol on instead of spinning here
                        heal_ban_until = self.frame + 600
                    continue
                if math.hypot(s.leader_x - anchor_pos[0], s.leader_y - anchor_pos[1]) >= 14.0:
                    anchor_pos, anchor_f = (s.leader_x, s.leader_y), self.frame
                anchor_stuck = self.frame - anchor_f
                if stuck >= 18 or anchor_stuck >= 90:
                    chase_ban_until = self.frame + 180
                    if anchor_stuck >= 90:
                        p_idx, wp = (p_idx + 1) % len(patrol), None
                        anchor_pos, anchor_f = (s.leader_x, s.leader_y), self.frame
                enemies_ow = (
                    [
                        e for e in read_entities(self.ram)
                        if e.slot < 23 and e.enemy_id not in (0, 0xFFFF)
                        and math.hypot(e.x - s.leader_x, e.y - s.leader_y) < 120.0
                        and any(math.hypot(e.x - px, e.y - py) < 180.0 for px, py in patrol)
                    ]
                    if self.frame >= chase_ban_until else []
                )
                if enemies_ow:
                    nearest = min(enemies_ow, key=lambda e: math.hypot(e.x - s.leader_x, e.y - s.leader_y))
                    tx, ty = nearest.x, nearest.y
                else:
                    tx, ty = int(patrol[p_idx][0]), int(patrol[p_idx][1])
                    if math.hypot(s.leader_x - tx, s.leader_y - ty) <= 24.0:
                        p_idx = (p_idx + 1) % len(patrol)
                        wp = None
                        advances += 1
                        if advances > len(patrol):  # every point within reach: keep the clock running
                            self.tick(())
                        continue
                advances = 0
                stuck, last_pos = (stuck + 1, last_pos) if (s.leader_x, s.leader_y) == last_pos else (0, (s.leader_x, s.leader_y))
                if self.frame - self.nav.wp_frame >= 10 or stuck in (8, 24) or wp is None:
                    wp = self.nav.plan_waypoint(self.ram, s, self.frame, tx, ty, force_replan=(stuck in (8, 24)), avoid_enemies=False)
                    self.nav.wp_frame = self.frame
                if stuck > 24:
                    held = (("DOWN",), ("LEFT",), ("UP",), ("RIGHT",))[(self.frame // 10) % 4]
                else:
                    aim = wp if wp is not None else (tx, ty)
                    held = steer_towards(self.ram, s, int(aim[0]), int(aim[1]))
            self.tick(held)
        return self._fail(sid, "timeout", start_f)

    def _drop_items_step(self, step: dict[str, Any]) -> StepOutcome:
        sid = str(step.get("id", "drop"))
        drop_ids = {int(i) for i in step.get("items", ())}
        keep_ids = {int(i) for i in step.get("keep_ids", ())}
        keep_n = int(step.get("keep", 0))
        max_items = int(step.get("max_items", 0))
        start_f = self.frame
        p, picked_char, inv_frames = _Pulser(), False, 0

        def _next_idx() -> int | None:
            ness = self.snap.party[0] if self.snap.party else None
            if ness is None:
                return None
            if max_items and len(ness.items) <= max_items:
                return None
            if keep_ids:
                eq_slots = {eq - 1 for eq in ness.equipment if 1 <= eq <= len(ness.items)}
                for idx, iid in enumerate(ness.items):
                    if idx not in eq_slots and iid not in keep_ids:
                        return idx
                return None
            seen = 0
            for idx, iid in enumerate(ness.items):
                if iid in drop_ids:
                    seen += 1
                    if seen > keep_n:
                        return idx
            return None

        for _ in range(int(step.get("timeout", 1800))):
            s = self.snap
            target_idx = _next_idx()
            if target_idx is None and s.controllable:
                return self._ok(sid, "dropped", start_f)
            picked_char, inv_frames = (False, 0) if s.focus_window != WIN_INVENTORY else (picked_char, inv_frames + 1)
            if (held := p.active()) is None:
                held = ()
                if target_idx is None:
                    if s.focus_window != WIN_NONE:
                        held = p.press(("A",) if s.focus_window == WIN_TEXT_STANDARD else ("B",), cool=7)
                    elif not s.controllable and (s.text_waiting or s.blinking_triangle or u16(self.ram, ADDR_PENDING_INTERACTIONS) != 0):
                        held = p.press(("A",), cool=6)
                elif s.focus_window == WIN_NONE:
                    if s.controllable:
                        held = p.press(("A",), cool=8)
                    elif s.text_waiting or s.blinking_triangle or u16(self.ram, ADDR_PENDING_INTERACTIONS) != 0:
                        held = p.press(("A",), cool=6)
                elif s.focus_window == WIN_OVERWORLD_MENU:
                    held = p.press(self._pick_overworld_menu(2), cool=7)
                elif s.focus_window in WIN_ALLY_SELECT_WINDOWS:
                    held = p.press(self._pick_ally_window(1), cool=7)
                elif s.focus_window == WIN_INVENTORY:
                    ness = s.party[0] if s.party else None
                    held, picked_char = self._drive_inventory(
                        ness, target_idx, inv_frames, picked_char, p, settle_frames=int(step.get("inv_settle", 28))
                    )
                elif s.focus_window == WIN_INVENTORY_MENU:
                    ms = read_menu_state(self.ram, WIN_INVENTORY_MENU)
                    opt = next((o for o in ms.options if o.userdata == 3), None) if ms else None  # 3 = Drop
                    held = p.press(steer_menu_button(ms, opt) if (ms and opt) else ("B",), cool=8)
                else:
                    held = p.press(("A",), cool=6)
            self.tick(held)
        return self._fail(sid, "timeout", start_f)

    def _give_item_to_step(self, step: dict[str, Any]) -> StepOutcome:
        sid = str(step.get("id", "give_to"))
        item_id, to_cid = int(step["item_id"]), int(step.get("to_char_id", 1))
        keep_ids = {int(i) for i in step.get("keep", ())}
        allow_dup = bool(step.get("allow_dup", False))
        start_f = self.frame
        dest = next((m for m in self.snap.party if m.char_id == to_cid), None)
        init_qty = dest.items.count(item_id) if dest is not None else 0
        other_holder = next((m for m in self.snap.party if m.char_id != to_cid and item_id in m.items), None)
        if dest is None or (not allow_dup and item_id in dest.items) or other_holder is None:
            return self._ok(sid, "already_held" if (dest is not None and item_id in dest.items) else "not_held", start_f)
        if len(dest.items) >= 14:
            eq_ids = {dest.items[eq - 1] for eq in dest.equipment if 1 <= eq <= len(dest.items)}
            drop_cand = next((iid for iid in reversed(dest.items) if iid not in keep_ids and iid not in eq_ids), 0)
            if drop_cand:
                dr = self._drop_items_step({"id": f"{sid}_drop", "items": [drop_cand], "keep": max(0, dest.items.count(drop_cand) - 1), "timeout": 1200})
                if not dr.passed:
                    return StepOutcome(sid, False, f"drop_failed:{dr.reason}", self.frame - start_f, dr.x, dr.y, dr.mode)
            elif allow_dup:
                return self._ok(sid, "dest_full", start_f)

        p, picked_char, inv_frames, give_frames, ctrl_streak = _Pulser(), False, 0, 0, 0
        for _ in range(int(step.get("timeout", 1800))):
            s = self.snap
            dest = next((m for m in s.party if m.char_id == to_cid), None)
            holder = next((m for m in s.party if (m.char_id != to_cid if allow_dup else True) and item_id in m.items), None)
            done = bool(dest is not None and (dest.items.count(item_id) > init_qty if allow_dup else item_id in dest.items))
            if done and s.controllable:
                ctrl_streak += 1
                if ctrl_streak >= 8:
                    return self._ok(sid, "transferred", start_f)
            else:
                ctrl_streak = 0
            picked_char, inv_frames = (False, 0) if s.focus_window != WIN_INVENTORY else (picked_char, inv_frames + 1)
            give_frames = 0 if s.focus_window != WIN_GIVE_TARGET else give_frames + 1
            if s.mode == "battle":
                held = self.battle.action(self.ram, s, self.frame)
            elif (held := p.active()) is None:
                held = ()
                if done or holder is None:
                    if s.focus_window != WIN_NONE:
                        held = p.press(("A",) if s.focus_window == WIN_TEXT_STANDARD else ("B",), cool=7)
                    elif not s.controllable and (s.text_waiting or s.blinking_triangle or u16(self.ram, ADDR_PENDING_INTERACTIONS) != 0):
                        held = p.press(("A",), cool=6)
                elif s.focus_window == WIN_NONE:
                    if s.controllable:
                        held = p.press(("A",), cool=8)
                    elif s.text_waiting or s.blinking_triangle or u16(self.ram, ADDR_PENDING_INTERACTIONS) != 0:
                        held = p.press(("A",), cool=6)
                elif s.focus_window == WIN_OVERWORLD_MENU:
                    held = p.press(self._pick_overworld_menu(2), cool=7)
                elif s.focus_window == WIN_INVENTORY:
                    idx = holder.items.index(item_id) if item_id in holder.items else None
                    held, picked_char = self._drive_inventory(holder, idx, inv_frames, picked_char, p)
                elif s.focus_window == WIN_INVENTORY_MENU:
                    ms = read_menu_state(self.ram, WIN_INVENTORY_MENU)
                    opt = next((o for o in ms.options if o.userdata == 2), None) if ms else None  # 2 = Give
                    held = p.press(steer_menu_button(ms, opt) if (ms and opt) else ("B",), cool=8)
                elif s.focus_window == WIN_GIVE_TARGET:
                    if give_frames >= 16:
                        slot = int(self.ram[ADDR_GIVE_TARGET_SLOT])
                        cur_cid = s.party_ids[slot] if 0 <= slot < len(s.party_ids) else -1
                        held = p.press(("A",) if cur_cid == to_cid else ("RIGHT",), cool=14)
                elif s.focus_window in WIN_ALLY_SELECT_WINDOWS:
                    held = p.press(self._pick_ally_window(to_cid), cool=8)
                else:
                    held = p.press(("A",), cool=6)
            self.tick(held)
        return self._fail(sid, "timeout", start_f)

    def _phone_save_step(self, step: dict[str, Any]) -> StepOutcome:
        sid = str(step.get("id", "phone_save"))
        tx, ty, npc_id = int(step["to"][0]), int(step["to"][1]), step.get("npc_id")
        face, button, interact_r = step.get("face", 0), str(step.get("button", "L")), float(step.get("interact_radius", 22.0))
        start_f = self.frame
        p, wp, choices_done, in_choice, settle = _Pulser(), None, 0, False, 0
        for _ in range(int(step.get("timeout", 2400))):
            s = self.snap
            if choices_done >= 2 and s.controllable:
                return self._ok(sid, "saved_slot1", start_f)
            if (held := p.active()) is None:
                held = ()
                if s.focus_window == WIN_NONE:
                    if s.controllable:
                        held, wp = self._approach_and_interact(
                            tx, ty, npc_id=int(npc_id) if npc_id is not None else None,
                            interact_r=interact_r, face=face, button=button, wp=wp,
                        )
                    elif (s.text_waiting or s.blinking_triangle or u16(self.ram, ADDR_PENDING_INTERACTIONS) != 0) and self.frame % 6 < 2:
                        held = ("A",)
                elif s.focus_window == WIN_OVERWORLD_MENU:
                    held = p.press(("A",) if button == "A" else ("B",), cool=8)
                elif s.focus_window == WIN_EQUIP_MENU_ITEMLIST:
                    ms = read_menu_state(self.ram, WIN_EQUIP_MENU_ITEMLIST)
                    if ms and ms.options:
                        opt = next((o for o in ms.options if o.userdata == 1), ms.options[0])
                        held = p.press(steer_menu_button(ms, opt), cool=10)
                elif s.focus_window == WIN_TEXT_STANDARD:
                    ms = read_menu_state(self.ram, WIN_TEXT_STANDARD)
                    if ms and len(ms.options) >= 2:
                        if not in_choice:
                            in_choice, settle = True, 0
                        settle += 1
                        if settle >= 8:
                            opt = next((o for o in ms.options if o.userdata == 1), ms.options[0])
                            btn = steer_menu_button(ms, opt)
                            if btn == ("A",):
                                choices_done += 1
                                in_choice = False
                            held = p.press(btn, cool=16)
                    else:
                        in_choice = False
                        held = p.press(("A",), cool=5)
                else:
                    held = p.press(("A",), cool=6)
            self.tick(held)
        return self._fail(sid, "timeout", start_f)

    def _gameover_reload_slot1(self, step: dict[str, Any]) -> StepOutcome:
        sid = str(step.get("id", "reload_slot1"))
        start_f = self.frame
        p = _Pulser()
        saw_fs_menu, ctrl_streak, in_choice, settle, fs_settle, last_fw = False, 0, False, 0, 0, WIN_NONE
        self._recovering = True
        try:
            for _ in range(int(step.get("timeout", 4000))):
                s = self.snap
                if saw_fs_menu and s.controllable and s.focus_window == WIN_NONE:
                    ctrl_streak += 1
                    if ctrl_streak >= 8:
                        self.party_wiped = False
                        return self._ok(sid, f"reloaded_mv{u16(self.ram, ADDR_PLAYER_MOVEMENT_FLAGS)}", start_f)
                else:
                    ctrl_streak = 0
                last_fw, fs_settle = (s.focus_window, 0) if s.focus_window != last_fw else (last_fw, fs_settle + 1)
                if (held := p.active()) is None:
                    held = ()
                    if s.mode == "title_or_intro":
                        held = ("A",) if self.frame % 12 < 2 else ()
                    elif s.focus_window == WIN_FILE_SELECT_MAIN and fs_settle >= 8:
                        ms = read_menu_state(self.ram, WIN_FILE_SELECT_MAIN)
                        opt = next((o for o in ms.options if o.userdata == 257), ms.options[0]) if (ms and ms.options) else None
                        held = p.press(steer_menu_button(ms, opt) if (ms and opt) else ("A",), cool=14)
                    elif s.focus_window == WIN_FILE_SELECT_MENU and fs_settle >= 8:
                        ms = read_menu_state(self.ram, WIN_FILE_SELECT_MENU)
                        opt = next((o for o in ms.options if o.userdata == 1), ms.options[0]) if (ms and ms.options) else None
                        btn = steer_menu_button(ms, opt) if (ms and opt) else ("A",)
                        if btn == ("A",):
                            saw_fs_menu = True
                        held = p.press(btn, cool=14)
                    elif s.focus_window == WIN_TEXT_STANDARD:
                        ms = read_menu_state(self.ram, WIN_TEXT_STANDARD)
                        if ms and len(ms.options) >= 2:
                            if not in_choice:
                                in_choice, settle = True, 0
                            settle += 1
                            if settle >= 8:
                                opt = next((o for o in ms.options if o.userdata == 2), ms.options[-1])
                                btn = steer_menu_button(ms, opt)
                                if btn == ("A",):
                                    in_choice = False
                                held = p.press(btn, cool=16)
                        else:
                            in_choice = False
                            held = p.press(("A",), cool=5)
                    elif s.focus_window != WIN_NONE or s.text_waiting or s.blinking_triangle:
                        held = p.press(("A",), cool=6)
                    elif not saw_fs_menu and self.frame % 15 < 2:
                        held = ("A",)
                self.tick(held)
            return self._fail(sid, "timeout", start_f)
        finally:
            self._recovering, self._in_battle = False, False
            self._battle_enemies.clear()
            self.battle.on_battle_end()
            self.nav.reset()

    def _cast_tp_alpha(self, dest_id: int = 1) -> bool:
        """Channel PSI Teleport alpha to freeze overworld enemies while sprinting."""
        for _ in range(180):
            if u16(self.ram, ADDR_PSI_TELEPORT_DESTINATION) != 0:
                return True
            s = self.snap
            if s.mode == "battle":
                return False
            btn: tuple[str, ...] = ()
            if s.focus_window == WIN_NONE and s.controllable:
                btn = ("A",)
            elif s.focus_window == WIN_OVERWORLD_MENU:
                btn = self._pick_overworld_menu(3, fallback=("B",))
            elif s.focus_window == WIN_TEXT_STANDARD:
                if window_open(self.ram, WIN_TARGET_PROMPT_HDR):
                    btn = ("A",) if active_battle_char_id(s) == 1 else ("RIGHT",)
                else:
                    ms = read_menu_state(self.ram, WIN_TEXT_STANDARD)
                    opt = next((o for o in ms.options if o.userdata == PSI_TELEPORT_ALPHA), None) if (ms and ms.options) else None
                    btn = steer_menu_button(ms, opt) if (ms and opt) else ("B",)
            elif s.focus_window == WIN_PHONE_TELEPORT_DEST:
                ms = read_menu_state(self.ram, WIN_PHONE_TELEPORT_DEST)
                opt = next((o for o in ms.options if o.userdata == dest_id), None) if (ms and ms.options) else None
                btn = steer_menu_button(ms, opt) if (ms and opt) else ("B",)
            if btn:
                self.tick(btn)
                self.tick(btn)
            for _ in range(7):
                if u16(self.ram, ADDR_PSI_TELEPORT_DESTINATION) != 0:
                    return True
                self.tick(())
        return False

    def _teleport_beta_step(self, step: dict[str, Any]) -> StepOutcome:
        sid = str(step.get("id", "teleport_beta"))
        dest = step["dest"]
        dest_id = TELEPORT_DEST_IDS[dest.lower()] if isinstance(dest, str) else int(dest)
        start_f = self.frame
        p, started_tp = _Pulser(), False
        start_pos = (self.snap.leader_x, self.snap.leader_y)
        self.party_wiped = False
        for _ in range(int(step.get("timeout", 2400))):
            s = self.snap
            if self.party_wiped:
                return self._fail(sid, "party_wiped", start_f)
            tp_dest = u16(self.ram, ADDR_PSI_TELEPORT_DESTINATION)
            if tp_dest != 0:
                started_tp = True
            if started_tp and tp_dest == 0 and s.controllable:
                if math.hypot(s.leader_x - start_pos[0], s.leader_y - start_pos[1]) > 128.0:
                    return self._ok(sid, f"teleported_{dest}", start_f)
                started_tp = False
            if s.mode == "battle":
                held = self.battle.action(self.ram, s, self.frame)
            elif tp_dest != 0:
                held = ()
            elif (held := p.active()) is None:
                held = ()
                if s.focus_window == WIN_NONE:
                    if s.controllable:
                        held = p.press(("A",), cool=8)
                    elif (s.text_waiting or s.blinking_triangle or u16(self.ram, ADDR_PENDING_INTERACTIONS) != 0) and self.frame % 6 < 2:
                        held = ("A",)
                elif s.focus_window == WIN_OVERWORLD_MENU:
                    held = p.press(self._pick_overworld_menu(3, fallback=("B",)), cool=7)
                elif s.focus_window == WIN_TEXT_STANDARD:
                    if window_open(self.ram, WIN_TARGET_PROMPT_HDR):
                        held = p.press(("RIGHT",), cool=16) if active_battle_char_id(s) != 1 else p.press(("A",), cool=14)
                    else:
                        ms = read_menu_state(self.ram, WIN_TEXT_STANDARD)
                        if ms and ms.options:
                            opt = next((o for o in ms.options if o.userdata == PSI_TELEPORT_BETA), None)
                            held = p.press(steer_menu_button(ms, opt) if opt else ("B",), cool=7)
                        else:
                            held = p.press(("A",), cool=6)
                elif s.focus_window == WIN_PHONE_TELEPORT_DEST:
                    ms = read_menu_state(self.ram, WIN_PHONE_TELEPORT_DEST)
                    opt = next((o for o in ms.options if o.userdata == dest_id), None) if (ms and ms.options) else None
                    held = p.press(steer_menu_button(ms, opt) if (ms and opt) else ("B",), cool=8)
                else:
                    held = p.press(("A",), cool=6)
            self.tick(held)
        return self._fail(sid, "timeout", start_f)

    def _poison_stairs_step(self, step: dict[str, Any]) -> StepOutcome:
        """Get poisoned by Zombie Dog in west south-Threed (avoiding Boogey Tent), die on DOOR_ENTRY_285 stairs."""
        sid = str(step.get("id", "poison_stairs"))
        start_f = self.frame
        # Stay strictly west of Boogey Tent (npc=533 at 5408,9656)
        patrol = [[5260, 9440], [5220, 9560], [5220, 9720], [5310, 9640]]
        p_idx, wp, stuck, stairs_dir = 0, None, 0, -1
        last_pos = anchor_pos = (self.snap.leader_x, self.snap.leader_y)
        anchor_f = self.frame
        banned_slots: dict[int, int] = {}
        chasing_slot: int | None = None
        self.battle.want_poison = True
        self.party_wiped = False
        try:
            for _ in range(int(step.get("timeout", 72000))):
                s = self.snap
                in_tunnel = 6400 <= s.leader_x <= 6720 and 9520 <= s.leader_y <= 9760
                p_cids = {cid for cid in s.party_ids[: s.party_count] if cid in (1, 2, 3, 4)}
                alive_m = [m for m in s.party if m.char_id in p_cids and m.hp > 0 and m.afflictions[0] not in (1, 2)]
                poisoned = bool(alive_m) and all(m.afflictions[0] in (4, 5) for m in alive_m)
                mv_flags = u16(self.ram, ADDR_PLAYER_MOVEMENT_FLAGS)

                if self.party_wiped:
                    out = self._gameover_reload_slot1({"id": f"{sid}_reload", "timeout": 4000})
                    if out.passed and u16(self.ram, ADDR_PLAYER_MOVEMENT_FLAGS) == 3:
                        return self._ok(sid, "ghosted_mv3", start_f)
                    if not out.passed:
                        return StepOutcome(sid, False, f"reload_failed_mv{u16(self.ram, ADDR_PLAYER_MOVEMENT_FLAGS)}", self.frame - start_f, out.x, out.y, out.mode)
                    wp, p_idx, stuck, chasing_slot = None, 0, 0, None
                    anchor_pos, anchor_f = (self.snap.leader_x, self.snap.leader_y), self.frame
                    banned_slots.clear()
                    continue

                held: tuple[str, ...] = ()
                in_drug = _THREED_DRUG_BOX[0] <= s.leader_x <= _THREED_DRUG_BOX[2] and _THREED_DRUG_BOX[1] <= s.leader_y <= _THREED_DRUG_BOX[3]
                if s.mode == "battle":
                    held = self.battle.action(self.ram, s, self.frame)
                    stuck, anchor_pos, anchor_f, chasing_slot = 0, (s.leader_x, s.leader_y), self.frame, None
                elif s.focus_window != WIN_NONE or s.text_waiting or s.blinking_triangle or u16(self.ram, ADDR_PENDING_INTERACTIONS) != 0:
                    held = (("B",) if (in_drug and s.focus_window == WIN_OVERWORLD_MENU) else ("A",)) if self.frame % 6 < 2 else ()
                elif s.controllable:
                    if in_drug:
                        stuck, last_pos = (stuck + 1, last_pos) if (s.leader_x, s.leader_y) == last_pos else (0, (s.leader_x, s.leader_y))
                        if self.frame - self.nav.wp_frame >= 8 or stuck in (8, 24) or wp is None:
                            wp = self.nav.plan_waypoint(self.ram, s, self.frame, 8176, 9704, force_replan=(stuck in (8, 24)))
                            self.nav.wp_frame = self.frame
                        aim = wp if wp is not None else (8176, 9704)
                        held = dir_buttons(aim[0] - s.leader_x, aim[1] - s.leader_y)
                    elif in_tunnel:
                        if mv_flags == 3:
                            if s.leader_x >= 6524:
                                stairs_dir = -1
                            elif s.leader_x <= 6496:
                                stairs_dir = 1
                            held = ("LEFT", "DOWN") if stairs_dir < 0 else ("RIGHT", "UP")
                        elif s.leader_y < 9640:
                            held = ("DOWN",)
                        elif s.leader_x < 6500:
                            held = ("RIGHT", "UP")
                        elif s.leader_x > 6548:
                            held = ("LEFT", "UP") if s.leader_y > 9644 else ("LEFT",)
                        else:
                            held = ("LEFT", "DOWN")
                    elif poisoned:
                        ness = s.party[0] if s.party else None
                        # Heal to ~50% HP (~60 HP) only if below 38 HP so stair drain stays fast (~750f)
                        if ness and ness.hp_target < 38 and ((ness.level >= 2 and ness.pp >= 5) or any(f in ness.items for f in FOOD_HEAL_PRIORITY)):
                            heal_f = self.frame
                            self._heal_step({"id": f"{sid}_heal", "min_hp_ratio": 0.50, "cure": False, "timeout": 300})
                            if self.frame != heal_f:
                                continue
                        stuck, last_pos = (stuck + 1, last_pos) if (s.leader_x, s.leader_y) == last_pos else (0, (s.leader_x, s.leader_y))
                        if self.frame - self.nav.wp_frame >= 8 or stuck in (8, 24) or wp is None:
                            wp = self.nav.plan_waypoint(self.ram, s, self.frame, 6016, 8560, force_replan=(stuck in (8, 24)), avoid_enemies=True)
                            self.nav.wp_frame = self.frame
                        held = (("DOWN",), ("LEFT",), ("UP",), ("RIGHT",))[(self.frame // 10) % 4] if stuck > 24 else dir_buttons((wp or (6016, 8560))[0] - s.leader_x, (wp or (6016, 8560))[1] - s.leader_y)
                    else:
                        if math.hypot(s.leader_x - anchor_pos[0], s.leader_y - anchor_pos[1]) >= 12.0:
                            anchor_pos, anchor_f = (s.leader_x, s.leader_y), self.frame
                        anchor_stuck = self.frame - anchor_f
                        dogs = [
                            e for e in read_entities(self.ram)
                            if e.slot < 23 and e.enemy_id == ENEMY_ZOMBIE_DOG
                            and self.frame >= banned_slots.get(e.slot, 0)
                            and 5080 <= e.x <= 5340 and 9440 <= e.y <= 9820
                            and math.hypot(e.x - s.leader_x, e.y - s.leader_y) < 180.0
                        ]
                        if dogs and s.leader_y >= 9420:
                            nearest = min(dogs, key=lambda e: math.hypot(e.x - s.leader_x, e.y - s.leader_y))
                            if chasing_slot != nearest.slot:
                                chasing_slot, anchor_pos, anchor_f, anchor_stuck = nearest.slot, (s.leader_x, s.leader_y), self.frame, 0
                            if anchor_stuck > 90:
                                banned_slots[nearest.slot] = self.frame + 600
                                chasing_slot, wp = None, None
                                p_idx = (p_idx + 1) % len(patrol)
                                anchor_pos, anchor_f = (s.leader_x, s.leader_y), self.frame
                                continue
                            tx, ty = nearest.x, nearest.y
                        else:
                            chasing_slot = None
                            tx, ty = patrol[p_idx][0], patrol[p_idx][1]
                            if math.hypot(s.leader_x - tx, s.leader_y - ty) <= 24.0 or anchor_stuck > 120:
                                p_idx, wp = (p_idx + 1) % len(patrol), None
                                anchor_pos, anchor_f = (s.leader_x, s.leader_y), self.frame
                                continue
                        stuck, last_pos = (stuck + 1, last_pos) if (s.leader_x, s.leader_y) == last_pos else (0, (s.leader_x, s.leader_y))
                        if self.frame - self.nav.wp_frame >= 8 or stuck in (8, 24) or wp is None:
                            wp = self.nav.plan_waypoint(self.ram, s, self.frame, tx, ty, force_replan=(stuck in (8, 24)))
                            self.nav.wp_frame = self.frame
                        if stuck > 24 or anchor_stuck > 60:
                            held = (("DOWN",), ("LEFT",), ("UP",), ("RIGHT",))[(self.frame // 10) % 4]
                        else:
                            aim = wp if wp is not None else (tx, ty)
                            held = dir_buttons(aim[0] - s.leader_x, aim[1] - s.leader_y)
                self.tick(held)
        finally:
            self.battle.want_poison = False
        return self._fail(sid, "timeout", start_f)

    def _death_warp_step(self, step: dict[str, Any]) -> StepOutcome:
        sid = str(step.get("id", "death_warp"))
        patrol = [list(pt) for pt in step.get("patrol", [[2856, 2600], [2720, 2720], [2570, 3020], [2800, 3184]])]
        start_f = self.frame
        cont, p_idx, wp, stuck = _WipeContinue(), 0, None, 0
        last_pos = anchor_pos = (self.snap.leader_x, self.snap.leader_y)
        anchor_f = self.frame
        self.battle.want_wipe = True
        self.party_wiped = False
        try:
            for _ in range(int(step.get("timeout", 24000))):
                s = self.snap
                if self.party_wiped:
                    held = cont.held(self)
                    if held is None:
                        self.party_wiped = False
                        return self._ok(sid, "death_warped", start_f)
                    self.tick(held)
                    continue

                held = ()
                if s.mode == "battle":
                    held, stuck, anchor_pos, anchor_f = self.battle.action(self.ram, s, self.frame), 0, (s.leader_x, s.leader_y), self.frame
                elif s.focus_window != WIN_NONE or s.text_waiting or s.blinking_triangle or u16(self.ram, ADDR_PENDING_INTERACTIONS) != 0:
                    in_drug = _THREED_DRUG_BOX[0] <= s.leader_x <= _THREED_DRUG_BOX[2] and _THREED_DRUG_BOX[1] <= s.leader_y <= _THREED_DRUG_BOX[3]
                    held = (("B",) if in_drug else ("A",)) if self.frame % 6 < 2 else ()
                elif s.controllable:
                    if math.hypot(s.leader_x - anchor_pos[0], s.leader_y - anchor_pos[1]) >= 12.0:
                        anchor_pos, anchor_f = (s.leader_x, s.leader_y), self.frame
                    anchor_stuck = self.frame - anchor_f
                    enemies = [
                        e for e in read_entities(self.ram)
                        if e.slot < 23 and e.enemy_id not in (0, 0xFFFF) and math.hypot(e.x - s.leader_x, e.y - s.leader_y) < 320.0
                    ]
                    if enemies and anchor_stuck <= 180:
                        nearest = min(enemies, key=lambda e: math.hypot(e.x - s.leader_x, e.y - s.leader_y))
                        tx, ty = nearest.x, nearest.y
                    else:
                        tx, ty = patrol[p_idx][0], patrol[p_idx][1]
                        if math.hypot(s.leader_x - tx, s.leader_y - ty) <= 28.0 or anchor_stuck > 180:
                            p_idx, wp, anchor_pos, anchor_f = (p_idx + 1) % len(patrol), None, (s.leader_x, s.leader_y), self.frame
                            continue
                    stuck, last_pos = (stuck + 1, last_pos) if (s.leader_x, s.leader_y) == last_pos else (0, (s.leader_x, s.leader_y))
                    if self.frame - self.nav.wp_frame >= 8 or stuck in (8, 24) or wp is None:
                        wp = self.nav.plan_waypoint(self.ram, s, self.frame, tx, ty, force_replan=(stuck in (8, 24)))
                        self.nav.wp_frame = self.frame
                    held = (("DOWN",), ("LEFT",), ("UP",), ("RIGHT",))[(self.frame // 10) % 4] if stuck > 24 else dir_buttons((wp or (tx, ty))[0] - s.leader_x, (wp or (tx, ty))[1] - s.leader_y)
                self.tick(held)
        finally:
            self.battle.want_wipe = False
        return self._fail(sid, "timeout", start_f)

    def _wait_credits_step(self, step: dict[str, Any]) -> StepOutcome:
        sid = str(step.get("id", "wait_credits"))
        start_f = self.frame
        for _ in range(int(step.get("timeout", 30000))):
            if self.tracker.game_complete:
                return self._ok(sid, "credits_verified", start_f)
            s = self.snap
            held = ("A",) if (s.focus_window != WIN_NONE or s.text_waiting or s.blinking_triangle) and self.frame % 6 < 2 else ()
            self.tick(held)
        return self._fail(sid, "timeout", start_f)

    # ---- Primary Composer step dispatcher ----

    def play_step(self, step: dict[str, Any]) -> StepOutcome:
        """Execute one route step."""
        sid = str(step.get("id", step["kind"]))
        if step.get("only_if_mushroom") and (not self.snap.party or self.snap.party[0].afflictions[1] == 0):
            return self._ok(sid, "skipped_clean", self.frame)
        if step.get("only_if_paula_dead") and not any(m.char_id == 2 and (m.hp == 0 or m.afflictions[0] == 1) for m in self.snap.party):
            return self._ok(sid, "paula_alive", self.frame)
        if "only_if_box" in step:
            bx0, by0, bx1, by1 = step["only_if_box"]
            if not (bx0 <= self.snap.leader_x <= bx1 and by0 <= self.snap.leader_y <= by1):
                return self._ok(sid, "skipped_box", self.frame)
        if "only_if_flag" in step and not event_flag(self.ram, int(step["only_if_flag"])):
            return self._ok(sid, "skipped_flag", self.frame)
        if "only_if_flag_clear" in step and event_flag(self.ram, int(step["only_if_flag_clear"])):
            return self._ok(sid, "skipped_flag_set", self.frame)
        if "only_if_no_item" in step and any(int(step["only_if_no_item"]) in m.items for m in self.snap.party):
            return self._ok(sid, "skipped_has_item", self.frame)
        if "only_if_cash" in step and self.snap.cash < int(step["only_if_cash"]):
            return self._ok(sid, "skipped_cash", self.frame)

        kind = step["kind"]
        if kind == "boot":
            return self.boot_new_game(max_frames=int(step.get("timeout", 7500)))
        if kind == "reload_map":
            return self._use_item_step(step, reload_map=True)
        handler = {
            "equip": self._equip_slot,
            "heal": self._heal_step,
            "use_item": self._use_item_step,
            "drop": self._drop_items_step,
            "give_to": self._give_item_to_step,
            "atm": self._atm_step,
            "shop": self._shop_step,
            "grind": self._grind_step,
            "phone_save": self._phone_save_step,
            "gameover_reload": self._gameover_reload_slot1,
            "teleport_beta": self._teleport_beta_step,
            "poison_stairs": self._poison_stairs_step,
            "death_warp": self._death_warp_step,
            "wait_credits": self._wait_credits_step,
        }.get(kind)
        if handler is not None:
            return handler(step)

        start_f = self.frame
        goal = step.get("goal", {})
        target, target_npc = step.get("to"), step.get("npc_id")
        use_astar = bool(step.get("astar", True))
        avoid_enemies, avoid_npcs = bool(step.get("avoid_enemies", False)), bool(step.get("avoid_npcs", False))
        flee_trash = bool(step.get("flee_trash", avoid_enemies))
        talk_btn, give_item = str(step.get("button", "L")), step.get("give_item")
        choice_downs = int(step.get("choice_down", 0))
        choices_seq = [int(c) for c in step.get("choices", ())]
        allow_wipe = bool(step.get("allow_wipe", False))
        wait_at_target = bool(step.get("wait_at_target", False))
        tp_freeze, tp_dest_id = bool(step.get("tp_freeze", False)), int(step.get("tp_dest", 1))

        p = _Pulser()
        choices_sent = menu_count = choice_frames = choice_moves = stuck_frames = 0
        in_choice_menu = saw_dialogue = False
        last_pos = anchor_pos = (self.snap.leader_x, self.snap.leader_y)
        anchor_f, last_tp_f = self.frame, -999
        last_tp_pos = (-9999, -9999)
        wp: tuple[int, int] | None = None
        self.nav.reset()
        self.battle.flee_trash = flee_trash
        self.party_wiped = False
        watch = _Watchdog()

        step_timeout = int(step.get("timeout", 2400))
        if kind == "walk":
            step_timeout = max(1200, step_timeout)
        for _ in range(step_timeout):
            s = self.snap
            if self.party_wiped and not allow_wipe:
                return self._fail(sid, "party_wiped", start_f)
            if goal and self._goal_met(goal):
                return self._ok(sid, "goal_met", start_f)
            if kind == "talk" and not goal and saw_dialogue and s.controllable:
                return self._ok(sid, "talked", start_f)
            tp_active = u16(self.ram, ADDR_PSI_TELEPORT_DESTINATION) != 0
            if (
                tp_freeze and target is not None and s.controllable and s.focus_window == WIN_NONE
                and not tp_active
                and (self.frame - last_tp_f > 160 or (self.frame - last_tp_f > 35 and math.hypot(s.leader_x - last_tp_pos[0], s.leader_y - last_tp_pos[1]) >= 20.0))
                and math.hypot(s.leader_x - int(target[0]), s.leader_y - int(target[1])) > 64.0
                and s.party and s.party[0].pp >= 12 and s.party[0].afflictions[0] not in (1, 2, 3)
                and any(e.slot < 23 and e.enemy_id not in (0, 0xFFFF) and math.hypot(e.x - s.leader_x, e.y - s.leader_y) < 168.0 for e in read_entities(self.ram))
            ):
                self._cast_tp_alpha(tp_dest_id)
                last_tp_f, last_tp_pos = self.frame, (self.snap.leader_x, self.snap.leader_y)
                continue

            held: tuple[str, ...] = ()
            if s.mode == "battle":
                held = self.battle.action(self.ram, s, self.frame)
                stuck_frames, anchor_pos, anchor_f = 0, (s.leader_x, s.leader_y), self.frame
            elif s.focus_window != WIN_NONE:
                if s.focus_window != WIN_OVERWORLD_MENU:
                    saw_dialogue = True
                is_choice = s.focus_window == WIN_TEXT_STANDARD and s.window_option >= 0 and s.window_option_count >= 1
                if (active_btn := p.active()) is not None:
                    held = active_btn
                elif s.focus_window in WIN_ALLY_SELECT_WINDOWS and "target_char_id" in step:
                    if btn := self._pick_ally_window(int(step["target_char_id"])):
                        held = p.press(btn, cool=8)
                elif (
                    "target_char_id" in step
                    and s.focus_window == WIN_TEXT_STANDARD
                    and not is_choice
                    and 0 <= s.battle_char_id < s.party_count
                    and not s.text_waiting
                    and not s.blinking_triangle
                ):
                    held = p.press(
                        ("A",) if active_battle_char_id(s) == int(step["target_char_id"]) else ("RIGHT",),
                        cool=12,
                    )
                elif s.focus_window == WIN_INVENTORY and give_item is not None:
                    ms = read_menu_state(self.ram, WIN_INVENTORY)
                    member = s.party[0] if s.party else None
                    if member is not None and (not ms or len(ms.options) < len(member.items)):
                        held = ()
                    else:
                        opt = None
                        if ms and ms.options and member is not None:
                            want_ids = list(give_item) if isinstance(give_item, (list, tuple)) else [int(give_item)]
                            for wid in want_ids:
                                if wid in member.items and (idx := member.items.index(wid)) < len(ms.options):
                                    opt = ms.options[idx]
                                    break
                        held = p.press(steer_menu_button(ms, opt) if (ms and opt) else ("B",), cool=8)
                elif choices_seq and is_choice:
                    if not in_choice_menu:
                        in_choice_menu, menu_count, choice_frames, choice_moves = True, menu_count + 1, 0, 0
                    choice_frames += 1
                    want_opt = choices_seq[menu_count - 1] if menu_count <= len(choices_seq) else 0
                    if choice_frames >= 8:
                        if choice_moves < want_opt:
                            held = p.press(("RIGHT",), cool=8)
                            choice_moves += 1
                        else:
                            held = p.press(("A",), cool=12)
                else:
                    in_choice_menu, choice_frames, choice_moves = False, 0, 0
                    if choice_downs > choices_sent and is_choice:
                        held = p.press(("DOWN",), cool=10)
                        choices_sent += 1
                    elif s.focus_window == WIN_OVERWORLD_MENU:
                        btn = self._pick_overworld_menu(int(step.get("menu_ud", 1))) if (kind == "talk" and talk_btn == "A") else ("B",)
                        held = p.press(btn, cool=10)
                    elif kind == "walk" and s.focus_window in WIN_ALLY_SELECT_WINDOWS:
                        held = p.press(("B",), cool=10)
                    elif self.frame % 4 < 2:
                        held = ("A",)
                stuck_frames, anchor_pos, anchor_f = 0, (s.leader_x, s.leader_y), self.frame
            elif not s.controllable:
                if (s.text_waiting or s.blinking_triangle or u16(self.ram, ADDR_PENDING_INTERACTIONS) != 0) and self.frame % 4 < 2:
                    held = ("A",)
                stuck_frames, anchor_pos, anchor_f = 0, (s.leader_x, s.leader_y), self.frame
            elif kind == "wait":
                held = ()
            elif kind == "hold":
                held = tuple(step.get("buttons", ()))
            elif kind == "talk":
                tx, ty = target if target is not None else (s.leader_x, s.leader_y)
                if target_npc is not None and step.get("track_npc"):
                    ent = next((e for e in read_entities(self.ram) if e.npc_id == int(target_npc)), None)
                    if ent is not None:
                        tx, ty = ent.x, ent.y
                if math.hypot(s.leader_x - int(tx), s.leader_y - int(ty)) > float(step.get("interact_radius", 20.0)) + 2.0:
                    stuck_frames, last_pos = (stuck_frames + 1, last_pos) if math.hypot(s.leader_x - last_pos[0], s.leader_y - last_pos[1]) <= 3.0 else (0, (s.leader_x, s.leader_y))
                else:
                    stuck_frames, last_pos = 0, (s.leader_x, s.leader_y)
                if stuck_frames > 24 and not tp_active:
                    held = _WIGGLE_DIRS[(self.frame // 14) % 4]
                else:
                    held, wp = self._approach_and_interact(
                        int(tx), int(ty), npc_id=int(target_npc) if target_npc is not None else None,
                        interact_r=float(step.get("interact_radius", 20.0)), face=step.get("face"), button=talk_btn,
                        wp=wp, avoid_enemies=avoid_enemies, force_replan=(stuck_frames in (6, 12, 20, 48)),
                        align_tol=2 if step.get("track_npc") else 4,
                    )
            elif kind == "walk":
                tx, ty = int(target[0]), int(target[1])
                if not goal and math.hypot(s.leader_x - tx, s.leader_y - ty) <= float(step.get("tol", 10.0)):
                    return self._ok(sid, "arrived", start_f)
                if wait_at_target and abs(s.leader_x - tx) <= 2 and (ty - 8) <= s.leader_y <= (ty + 1):
                    stuck_frames, anchor_pos, anchor_f, held = 0, (s.leader_x, s.leader_y), self.frame, ()
                else:
                    if math.hypot(s.leader_x - anchor_pos[0], s.leader_y - anchor_pos[1]) >= 12.0:
                        anchor_pos, anchor_f = (s.leader_x, s.leader_y), self.frame
                    anchor_stuck = self.frame - anchor_f
                    stuck_frames, last_pos = (stuck_frames + 1, last_pos) if math.hypot(s.leader_x - last_pos[0], s.leader_y - last_pos[1]) <= 3.0 else (0, (s.leader_x, s.leader_y))
                    replan_now = stuck_frames in (6, 12, 20, 48) or anchor_stuck in (45, 90, 150) or (avoid_npcs and stuck_frames >= 6)
                    if use_astar and (((not avoid_npcs or stuck_frames < 6) and self.frame - self.nav.wp_frame >= 8) or replan_now or wp is None):
                        wp = self.nav.plan_waypoint(
                            self.ram, s, self.frame, tx, ty,
                            force_replan=replan_now, avoid_enemies=avoid_enemies, avoid_npcs=(avoid_npcs or anchor_stuck >= 45),
                        )
                        self.nav.wp_frame = self.frame
                    if (stuck_frames > 24 or anchor_stuck > 120) and not tp_active:
                        held = _WIGGLE_DIRS[(self.frame // 14) % 4]
                        if anchor_stuck > 160:
                            anchor_pos, anchor_f = (s.leader_x, s.leader_y), self.frame
                    else:
                        aim = wp if wp is not None else (tx, ty)
                        held = steer_towards(self.ram, s, int(aim[0]), int(aim[1]))
            waiting = kind in ("wait", "hold") or tp_active or (
                wait_at_target and target is not None and abs(s.leader_x - int(target[0])) <= 2
                and int(target[1]) - 8 <= s.leader_y <= int(target[1]) + 1
            )
            self.tick(watch.filter(self, held, waiting=waiting))
        return self._fail(sid, "timeout", start_f)


def _replay_step(step: dict[str, Any]) -> dict[str, Any] | None:
    """A step that already passed, met again after a wipe rewind: redo only the movement; None = skip."""
    if step["kind"] == "grind":
        return None
    goal = step.get("goal")
    if not goal or goal.get("hp_full") or goal.get("pp_full") or not (_ACHIEVED_GOALS & goal.keys()):
        return step
    rest = {k: v for k, v in goal.items() if k not in _ACHIEVED_GOALS}
    if not ({"box", "near", "not_mushroom", "paula_alive"} & rest.keys()):
        if step["kind"] != "walk":
            return None
        # Its trigger may sit short of `to` (the flag fired on the way there): arriving nearby is enough.
        return {**step, "goal": {}, "tol": max(64.0, float(step.get("tol", 10.0)))}
    return {**step, "goal": rest}


def play_route(
    runner: Any,
    route: list[dict[str, Any]],
    log: dict[str, Any],
    *,
    start_step: str | None = None,
    stop_step: str | None = None,
    skip_boot: bool = False,
    save_pins: bool = False,
    delay_at: dict[str, int] | None = None,
) -> bool:
    """Play route steps, surviving timeouts (retry) and party wipes (Continue + rewind).

    Appends to ``log["steps"]`` / ``log["wipe_recoveries"]`` and counts ``log["retries"]``.
    A wipe rewinds to the latest step at or before the failed one whose ``wipe_resume``
    box holds the respawn point.
    """
    i = 0
    if start_step is not None:
        i = next((j for j, st in enumerate(route) if str(st.get("id", st["kind"])) == start_step), len(route))
    attempt, wipes, delays = 1, {}, dict(delay_at or {})
    passed: set[int] = set(range(i)) if start_step is not None else set()  # done before the start pin
    while i < len(route):
        step, kind = route[i], route[i]["kind"]
        sid = str(step.get("id", kind))
        if skip_boot and kind == "boot":
            i += 1
            continue
        for _ in range(delays.pop(sid, 0)):  # idle once, before the step's first attempt
            runner.tick()
        if i in passed:
            replay = _replay_step(step)
            if replay is None:
                if sid == stop_step:
                    return True
                i += 1
                continue
            step = replay
        out = runner.play_step(step)
        log["steps"].append({
            "id": out.step_id, "passed": out.passed, "reason": out.reason,
            "frames": out.frames, "total_frames": runner.frame,
            "pos": [out.x, out.y], "mode": out.mode, "attempt": attempt,
        })
        ness_m = runner.snap.party[0] if runner.snap.party else None
        hp_str = f"Lv{ness_m.level} {ness_m.hp}/{ness_m.max_hp}HP {ness_m.pp}/{ness_m.max_pp}PP ${runner.snap.cash}/${runner.snap.bank}" if ness_m else ""
        print(
            f"  [{out.step_id:20s}] {'OK' if out.passed else 'FAIL'} "
            f"({out.reason}, {out.frames}f, total={runner.frame}f, pos=({out.x},{out.y}) {hp_str})",
            flush=True,
        )
        if out.passed:
            if not out.reason.startswith("skipped_") and out.reason != "paula_alive":
                passed.add(i)
            if step.get("reloads_older_save"):
                passed.difference_update(range(i + 1, len(route)))
            if save_pins and step.get("pin"):
                runner.save_pin(str(step["pin"]))
        else:
            wipe_ok = kind not in _SELF_WIPE_KINDS and not step.get("allow_wipe")
            wiped = wipe_ok and (out.reason == "party_wiped" or runner.party_wiped)
            retries = 1 if i in passed else MAX_STEP_RETRIES  # a replayed step already did its job once
            if not wiped and out.reason == "timeout" and kind not in _NO_RETRY_KINDS and attempt <= retries:
                runner._unstick(step.get("to"), attempt)
                wiped = wipe_ok and runner.party_wiped
                if not wiped:
                    attempt += 1
                    log["retries"] += 1
                    print(f"    retry {sid} (attempt {attempt})", flush=True)
                    continue
            if wiped:
                anchor = _recover_wipe(runner, route, i, max(passed | {i}), sid, wipes, log, passed)
                if anchor is None:
                    return False
                i, attempt = anchor, 1
                continue
            can_skip_replay = i in passed and not (step.get("goal") or {}).get("box") and kind not in _NO_RETRY_KINDS
            if not ((step.get("optional") or can_skip_replay) and out.reason == "timeout"):
                return False
            print(f"    optional step {sid} given up; continuing", flush=True)
        if stop_step is not None and sid == stop_step:
            return True
        i, attempt = i + 1, 1
    return True


def _recover_wipe(
    runner: Any, route: list[dict[str, Any]], i: int, furthest: int, sid: str,
    wipes: dict[int, tuple[tuple[int, int, int], int]], log: dict[str, Any],
    passed: set[int] | None = None,
) -> int | None:
    """Continue after a wipe; return the route index to resume from, or None to give up.

    ``wipes[anchor]`` holds the best (levels, cash+bank, furthest step) seen at its wipes and how
    many wipes in a row beat none of them: fights won between wipes keep their XP and bank money.
    """
    if len(log["wipe_recoveries"]) >= MAX_WIPES_PER_RUN:
        print(f"    wipe recovery cap ({MAX_WIPES_PER_RUN}) reached at {sid}", flush=True)
        return None
    wipe_f, s = runner.frame, runner.snap
    now = (sum(m.level for m in s.party), s.cash + s.bank, furthest)  # before Continue halves the cash
    in_magicant = (
        (5000 <= s.leader_x <= 6250 and 3550 <= s.leader_y <= 4800)
        or (100 <= s.leader_x <= 1200 and 8700 <= s.leader_y <= 9900)
    )
    party_ids = getattr(s, "party_ids", ())
    party_count = getattr(s, "party_count", len(party_ids))
    has_flying_man = any(cid > 4 for cid in party_ids[:party_count])
    anchor = None
    if in_magicant and has_flying_man and hasattr(runner, "_gameover_reload_slot1"):
        # Pressing Continue in Magicant keeps a living Flying Man in the party, which
        # one-shots Threed Zombie Dogs and deadlocks StairsGlitchMagicant. Reload Slot 1
        # (SaveThreedSlot1Magicant) via Game Over -> No -> File Select instead.
        out = runner._gameover_reload_slot1({"id": f"{sid}_reload_slot1", "timeout": 6000})
        if not out.passed:
            print(f"    wipe at {sid}: Slot-1 reload did not complete", flush=True)
            return None
        x, y = runner.snap.leader_x, runner.snap.leader_y
        anchor = next((j for j in range(i, -1, -1) if route[j].get("id") == "ExitThreedDrugstoreMagicant"), None)
        if anchor is not None and passed is not None:
            passed.difference_update(range(anchor, len(route)))
    else:
        if not runner._continue_after_wipe():
            print(f"    wipe at {sid}: Continue did not complete", flush=True)
            return None
        x, y = runner.snap.leader_x, runner.snap.leader_y
        for j in range(i, -1, -1):
            box = route[j].get("wipe_resume")
            if box and box[0] <= x <= box[2] and box[1] <= y <= box[3]:
                anchor = j
                break
    if anchor is not None:
        best, streak = wipes.get(anchor, ((-1, -1, -1), 0))
        streak = 0 if any(n > b for n, b in zip(now, best)) else streak + 1
        wipes[anchor] = (tuple(map(max, now, best)), streak)
        if streak >= MAX_WIPES_NO_GAIN:
            print(f"    {streak} wipes in a row with no progress from this anchor: giving up", flush=True)
            anchor = None
    resumed = None if anchor is None else str(route[anchor].get("id", route[anchor]["kind"]))
    log["wipe_recoveries"].append({"step": sid, "frame": wipe_f, "respawn": [x, y], "resumed": resumed})
    print(f"    wipe at {sid} (frame {wipe_f}): respawned at ({x},{y}), resume={resumed}", flush=True)
    return anchor


def run_route(
    route: list[dict[str, Any]] = OPENING_ROUTE,
    *,
    state: str | None = None,
    start_step: str | None = None,
    stop_step: str | None = None,
    save_pins: bool = True,
    output: Path | None = None,
    boot_delay: int = 0,
    delay_at: dict[str, int] | None = None,
) -> dict[str, Any]:
    t0 = time.monotonic()
    runner = EarthBoundRunner(state=state, output=output)
    log: dict[str, Any] = {"boot_delay": boot_delay, "delay_at": dict(delay_at or {}), "retries": 0, "wipe_recoveries": [], "steps": []}
    all_ok = False
    try:
        for _ in range(boot_delay):
            runner.tick()
        all_ok = play_route(
            runner, route, log, start_step=start_step, stop_step=stop_step,
            skip_boot=state is not None, save_pins=save_pins, delay_at=delay_at,
        )
    except BaseException as exc:
        log["error"] = repr(exc)
        raise
    finally:
        try:
            report = _write_report(runner, log, ok=all_ok, state=state, wall_s=time.monotonic() - t0)
        finally:
            runner.close()
    return report


def _write_report(runner: Any, log: dict[str, Any], *, ok: bool, state: str | None, wall_s: float) -> dict[str, Any]:
    """Save final.png, tape.npz and report.json (also on the way out of an exception)."""
    with contextlib.suppress(Exception):
        runner.screenshot("final.png")
    ram_sha = hashlib.sha256(runner.ram).hexdigest()
    tape_sha = None
    if runner.tape:
        arr = np.stack(runner.tape)
        tape_sha = hashlib.sha256(arr.tobytes()).hexdigest()
        np.savez_compressed(runner.output / "tape.npz", actions=arr)

    ness = runner.snap.party[0] if runner.snap.party else None
    report = {
        "ok": ok,
        "start_state": state,
        "state_loads": runner.state_loads,
        "ram_writes": 0,
        "frames": runner.frame,
        "wall_s": round(wall_s, 2),
        "pos": [runner.snap.leader_x, runner.snap.leader_y],
        "mode": runner.snap.mode,
        "controllable": runner.snap.controllable,
        "text_speed": runner.snap.text_speed,
        "piracy_flag": runner.snap.piracy_flag,
        "pajama_flag": runner.snap.pajama_flag,
        "onett_daybreak": runner.snap.onett_daybreak,
        "win_frank": event_flag(runner.ram, FLG_WIN_FRANK),
        "has_key_to_shack": event_flag(runner.ram, FLG_KEY_TABIGOYA),
        "win_titanic_ant": event_flag(runner.ram, FLG_WIN_GIAN_BOSS),
        "giant_step_melody": event_flag(runner.ram, FLG_POWR_GIAN),
        "onett_gate_open": runner.snap.onett_gate_open,
        "reached_twoson": event_flag(runner.ram, FLG_TLPT_TWSN),
        "win_carpainter": event_flag(runner.ram, FLG_WIN_CARPAINTER),
        "paula_joined": event_flag(runner.ram, FLG_POLA),
        "reached_threed": event_flag(runner.ram, FLG_TLPT_THRK),
        "cracked_bat_equipped": equipped_item_id(runner.snap, 0, 0) == ITEM_CRACKED_BAT,
        "equipped_weapon": equipped_item_id(runner.snap, 0, 0),
        "has_sound_stone": bool(ness and ITEM_SOUND_STONE in ness.items),
        "ness_level": ness.level if ness else 0,
        "ness_hp": [ness.hp, ness.max_hp] if ness else [0, 0],
        "ness_pp": [ness.pp, ness.max_pp] if ness else [0, 0],
        "bank": runner.snap.bank,
        "cash": runner.snap.cash,
        "battles_won": runner.battles_won,
        "enemies_seen": sorted(runner.enemies_seen),
        "enemies_defeated": sorted(runner.enemies_defeated),
        "starman_jr_defeated": ENEMY_STARMAN_JR in runner.enemies_defeated,
        "frank_defeated": ENEMY_FRANK in runner.enemies_defeated,
        "frankystein_defeated": ENEMY_FRANKYSTEIN_MK2 in runner.enemies_defeated,
        "titanic_ant_defeated": ENEMY_TITANIC_ANT in runner.enemies_defeated,
        "captain_strong_defeated": ENEMY_CAPTAIN_STRONG in runner.enemies_defeated,
        "win_giygas": event_flag(runner.ram, FLG_WIN_GIEGU),
        "giygas_phase": runner.snap.giygas_phase,
        "bg3_y": runner.snap.bg3_y,
        "game_complete": runner.tracker.game_complete,
        "tape_sha256": tape_sha,
        "final_ram_sha256": ram_sha,
        **log,
    }
    (runner.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="EarthBound (SNES) clean route runner")
    parser.add_argument("--route", choices=sorted(ROUTES), default="opening", help="Named route to run")
    parser.add_argument("--state", help="Optional development start pin (practice only)")
    parser.add_argument("--start-step", help="Start from a specific step ID")
    parser.add_argument("--stop-step", help="Stop after a specific step ID")
    parser.add_argument("--no-pins", action="store_true", help="Do not overwrite checkpoint pins")
    parser.add_argument("--out", type=Path, help="Output directory for report/tape/screenshots")
    parser.add_argument("--boot-delay", type=int, default=0, help="Idle N frames first (rolls another timeline)")
    parser.add_argument("--delay-at", action="append", default=[], metavar="STEP_ID:N", help="Idle N frames before STEP_ID (repeatable)")
    args = parser.parse_args(argv)
    delay_at = {sid: int(n) for sid, _, n in (item.rpartition(":") for item in args.delay_at)}
    if unknown := set(delay_at) - {str(st.get("id", st["kind"])) for st in ROUTES[args.route]}:
        parser.error(f"--delay-at: unknown step(s) {sorted(unknown)} in route {args.route}")
    report = run_route(
        ROUTES[args.route],
        state=args.state,
        start_step=args.start_step,
        stop_step=args.stop_step,
        save_pins=not args.no_pins,
        output=args.out,
        boot_delay=args.boot_delay,
        delay_at=delay_at,
    )
    print(f"Summary: ok={report['ok']} frames={report['frames']} wall={report['wall_s']}s pos={report['pos']}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
