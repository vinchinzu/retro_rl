"""Clean reusable execution micro-skills and GoalStep dispatcher for ALTTP Rando.

Modeled on ``super_metroid.maprando.skills``. Strictly Clean (zero RAM writes,
zero state loads, automatic opposing-D-pad sanitization) and strictly read-only
on ``snes/alttp/``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from alttp.routes.runtime import SNES_BUTTON_COUNT, chord
from alttp_rando.combat_adapter import drink_potion_if_low, fight_boss
from alttp_rando.reactive_nav import (
    advance_dialogue,
    enter_ow_door,
    exit_indoor_south,
    ow_tables_for_rom,
    plan_ow_screen_hops,
    walk_indoor_to,
    walk_ow_hops,
    walk_ow_to,
)

# SNES-12 button indices: B, Y, SELECT, START, UP, DOWN, LEFT, RIGHT, A, X, L, R
_IDX_UP, _IDX_DOWN, _IDX_LEFT, _IDX_RIGHT = 4, 5, 6, 7

# HUD Y-item slot codes ($0202)
ITEM_BOW, ITEM_BOOMERANG, ITEM_HOOKSHOT, ITEM_BOMBS = 0x01, 0x02, 0x03, 0x04
ITEM_POWDER, ITEM_FIRE_ROD, ITEM_ICE_ROD = 0x05, 0x06, 0x07
ITEM_BOMBOS, ITEM_ETHER, ITEM_QUAKE, ITEM_LAMP, ITEM_HAMMER = 0x08, 0x09, 0x0A, 0x0B, 0x0C
ITEM_FLUTE, ITEM_NET, ITEM_BOOK, ITEM_BOTTLE = 0x0D, 0x0E, 0x0F, 0x10
ITEM_SOMARIA, ITEM_BYRNA, ITEM_CAPE, ITEM_MIRROR = 0x11, 0x12, 0x13, 0x14

_CHEST_COUNT_ADDR = 0x0496
_CHEST_LOC_ADDR = 0x06E0
_ROOM_LIVE_BITS = 0x0402
_SANC_TO_KAK_HOPS = ((0x12, (1560, 1416), "L"), (0x11, (1048, 1144), "L"), (0x18, (776, 1516), "D"))


@dataclass(frozen=True)
class SkillResult:
    """Uniform outcome returned by ``execute_goal_step``."""

    ok: bool
    frames: int
    hp_start: int
    hp_end: int
    checks_gained: tuple[str, ...] = ()
    items_gained: tuple[str, ...] = ()
    reason: str = ""
    end_region: str = ""


def sanitize_snes12(action: Sequence[int] | np.ndarray) -> np.ndarray:
    """Return a clean ``(12,)`` ``uint8`` SNES-12 vector with zero opposing D-pad."""
    arr = np.asarray(action, dtype=np.uint8).reshape(SNES_BUTTON_COUNT).copy()
    arr[arr != 0] = 1
    if arr[_IDX_UP] and arr[_IDX_DOWN]:
        arr[_IDX_UP] = 0
        arr[_IDX_DOWN] = 0
    if arr[_IDX_LEFT] and arr[_IDX_RIGHT]:
        arr[_IDX_LEFT] = 0
        arr[_IDX_RIGHT] = 0
    return arr


def _u16(wram: bytes | bytearray, addr: int) -> int:
    return int(wram[addr]) | (int(wram[addr + 1]) << 8)


def _extract_wram(env: Any) -> bytes:
    """Read 128 KiB ``$7E/$7F`` WRAM safely across FastEnv, LiveGuardEnv, and RetroEnv (incl. 32 KiB SRAM)."""
    cur = env
    for _ in range(4):
        wram_attr = getattr(cur, "wram", None)
        if wram_attr is not None:
            raw = wram_attr() if callable(wram_attr) else wram_attr
            buf = bytes(raw)
            if len(buf) >= 0x20000:
                return buf[-0x20000:] if len(buf) > 0x20000 else buf
        blocks = getattr(getattr(getattr(cur, "data", None), "memory", None), "blocks", None)
        if blocks is not None and 0x7E0000 in blocks:
            return bytes(blocks[0x7E0000])
        nxt = getattr(cur, "env", None) or getattr(cur, "_env", None) or getattr(cur, "unwrapped", None)
        if nxt is None or nxt is cur:
            break
        cur = nxt
    ram = np.asarray(env.get_ram(), dtype=np.uint8)
    if ram.shape[0] > 0x20000:
        return bytes(ram[-0x20000:])
    return bytes(ram)


def _fallback_perception(wram: bytes, frame: int) -> Any:
    from types import SimpleNamespace

    sw = int(wram[0xF359])
    inv = SimpleNamespace(
        sword=0 if sw == 0xFF else sw, lamp=int(wram[0xF34A]), bombs=int(wram[0xF343]),
        boots=int(wram[0xF355]), gloves=int(wram[0xF354]), flippers=int(wram[0xF356]),
        mirror=int(wram[0xF353]), flute=int(wram[0xF34C]), hammer=int(wram[0xF34B]),
        hookshot=int(wram[0xF342]), bow=int(wram[0xF340]), fire_rod=int(wram[0xF345]),
        ice_rod=int(wram[0xF346]), somaria=int(wram[0xF350]),
        hp=int(wram[0xF36D]), max_hp=int(wram[0xF36C]),
    )
    return SimpleNamespace(
        frame=frame, game_mode=int(wram[0x10]), submodule=int(wram[0x11]),
        indoors=bool(wram[0x1B]), dark_world=bool(wram[0x0FFF]) or bool(wram[0xF3CA]),
        room_id=_u16(wram, 0xA0), screen_id=int(wram[0x8A]), dungeon_id=int(wram[0x040C]),
        link_x=_u16(wram, 0x22), link_y=_u16(wram, 0x20),
        hp=int(wram[0xF36D]), max_hp=int(wram[0xF36C]),
        inventory=inv, collected_checks=frozenset(), current_region="",
    )


class RandoSession:
    """Clean SNES-12 session recording actions with read-only WRAM access."""

    def __init__(
        self,
        env: Any,
        *,
        rom_bytes: bytes | None = None,
        on_step: Callable[[np.ndarray], None] | None = None,
    ) -> None:
        self.env = env
        self.rom_bytes = rom_bytes
        self.on_step = on_step
        self.actions: list[np.ndarray] = []
        self.frame_count: int = 0
        self.ow_tables = ow_tables_for_rom(rom_bytes) if rom_bytes is not None else None

    def read_wram(self) -> bytes:
        return _extract_wram(self.env)

    def wram(self) -> bytes:
        return self.read_wram()

    def room(self) -> int:
        return _u16(self.read_wram(), 0xA0)

    def xy(self) -> tuple[int, int]:
        w = self.read_wram()
        return _u16(w, 0x22), _u16(w, 0x20)

    def hp(self) -> int:
        return int(self.read_wram()[0xF36D])

    def magic(self) -> int:
        return int(self.read_wram()[0xF36E])

    def perception(self, frame: int | None = None) -> Any:
        w = self.read_wram()
        fr = self.frame_count if frame is None else int(frame)
        try:
            from alttp_rando.state import read_perception

            return read_perception(w, frame=fr)
        except Exception:
            return _fallback_perception(w, fr)

    def step(
        self,
        action: str | Sequence[int] | np.ndarray,
        n: int = 1,
        *,
        reason: str = "",
    ) -> bytes:
        del reason
        raw = chord(action) if isinstance(action, str) else action
        row = sanitize_snes12(raw)
        for _ in range(max(1, int(n)) if isinstance(n, int) else 1):
            self.env.step(row)
            self.actions.append(row.copy())
            self.frame_count += 1
            if self.on_step is not None:
                self.on_step(row)
        return self.read_wram()

    def step_actions(self, actions: Sequence[Sequence[int]] | np.ndarray, *, reason: str = "") -> bytes:
        for row in np.asarray(actions, dtype=np.uint8):
            self.step(row, reason=reason)
        return self.read_wram()

    def to_action_array(self) -> np.ndarray:
        if not self.actions:
            return np.zeros((0, SNES_BUTTON_COUNT), dtype=np.uint8)
        return np.stack(self.actions, axis=0).astype(np.uint8, copy=True)

    def recorded_actions(self) -> np.ndarray:
        return self.to_action_array()

    def wait_settled(self, max_f: int = 300) -> None:
        for _ in range(max_f):
            w = self.read_wram()
            if int(w[0x10]) in (0x07, 0x09) and int(w[0x11]) == 0 and int(w[0x5D]) == 0:
                return
            self.step("-")

    def equip(self, item_id: int) -> bool:
        return equip_y_item(self, item_id)


# ---------------------------------------------------------------------------
# Deterministic micro-skills (0 RAM writes, 0 state loads)
# ---------------------------------------------------------------------------


def equip_y_item(session: RandoSession, item_id: int) -> bool:
    """Open START item menu, cycle cursor to ``item_id`` (``$0202``), and close."""
    if int(session.read_wram()[0x0202]) == item_id:
        return True
    opened = False
    for _ in range(10):
        session.step("ST", 2)
        for _ in range(45):
            w = session.step("-")
            if int(w[0x10]) == 0x0E and int(w[0x11]) == 1:
                opened = True
                break
        if opened:
            break
    if not opened:
        return False
    session.step("-", 6)
    for _ in range(26):
        if int(session.read_wram()[0x0202]) == item_id:
            break
        session.step("R", 2)
        session.step("-", 4)
    for _ in range(4):
        session.step("ST", 2)
        for _ in range(55):
            w = session.step("-")
            if int(w[0x10]) in (0x07, 0x09) and int(w[0x11]) == 0:
                return int(w[0x0202]) == item_id
    return int(session.read_wram()[0x0202]) == item_id


def _closed_room_chests(wram: bytes) -> list[tuple[int, int, int, int]]:
    """Return unopened chests ``[(index, col, row, layer)]`` from live WRAM."""
    if not bool(wram[0x1B]):
        return []
    count = _u16(wram, _CHEST_COUNT_ADDR) // 2
    bits = _u16(wram, _ROOM_LIVE_BITS)
    out: list[tuple[int, int, int, int]] = []
    for idx in range(min(count, 8)):
        if bits & (0x0100 << idx):
            continue
        loc = _u16(wram, _CHEST_LOC_ADDR + 2 * idx)
        if loc == 0:
            continue
        tile = (loc & 0x7FFF) >> 1
        layer = tile >> 12
        tile &= 0xFFF
        out.append((idx, tile & 63, tile >> 6, layer))
    return out


def _press_a_chest(session: RandoSession, face: str = "U") -> bool:
    """Face ``face``, press A, and advance hold-up / ALTTPR text until settled."""
    w0 = session.read_wram()
    rm = _u16(w0, 0xA0)
    live0, save0 = _u16(w0, _ROOM_LIVE_BITS), _u16(w0, 0xF000 + 2 * rm)
    session.step(face, 6)
    session.step("A", 3)
    for k in range(380):
        w = session.read_wram()
        mode, sub, hp = int(w[0x10]), int(w[0x11]), int(w[0xF36D])
        if mode == 0x12 or hp <= 0:
            return False
        if mode == 0x0E and sub == 2:
            session.step("A" if k % 4 == 0 else "-")
        elif mode == 0x07 and sub == 0 and int(w[0x5D]) == 0 and int(w[0xF372]) == 0 and k >= 35:
            break
        else:
            session.step("-")
    w1 = session.read_wram()
    return _u16(w1, _ROOM_LIVE_BITS) != live0 or _u16(w1, 0xF000 + 2 * rm) != save0


def open_chest_at(
    session: RandoSession,
    cx: int,
    cy: int,
    *,
    face: str = "U",
    use_astar: bool = True,
    max_frames: int = 360,
) -> bool:
    """Walk to ``(cx, cy)``, face ``face``, press A, and advance ALTTPR item text."""
    for _ in range(2):
        nav = walk_indoor_to(session, cx, cy, use_astar=use_astar, tol=2, max_frames=max_frames, reason="chest_walk")
        if not nav.ok:
            return False
        if _press_a_chest(session, face=face):
            return True
    return False


def open_visible_chests(session: RandoSession, *, max_chests: int = 8) -> int:
    """Open every reachable unopened chest on Link's current layer in the room."""
    opened = 0
    for _ in range(max_chests):
        w = session.read_wram()
        if not bool(w[0x1B]):
            break
        rm = _u16(w, 0xA0)
        ox, oy = (rm & 0xF) * 512, (rm >> 4) * 512
        layer = int(w[0xEE]) & 1
        chests = [c for c in _closed_room_chests(w) if c[3] == layer]
        if not chests:
            break
        progressed = False
        for _idx, col, row, _clayer in chests:
            if open_chest_at(session, ox + col * 8, oy + (row + 1) * 8, face="U"):
                opened += 1
                progressed = True
                break
        if not progressed:
            break
    return opened


def save_and_quit(
    session: RandoSession,
    spawn_choice: int = 0,
    *,
    exit_door: bool = True,
) -> bool:
    """SELECT -> Save & Quit -> resume at ``spawn_choice`` (0=House, 1=Sanctuary, 2=DM)."""
    session.wait_settled(120)
    session.step("-", 6)
    ready = False
    for _ in range(5):
        session.step("SE", 2)
        saw_cnt = False
        for k in range(100):
            w = session.step("-")
            if int(w[0x10]) == 0x0E and int(w[0x11]) == 0x0B:
                cnt = int(w[0x1CE9])
                if cnt > 0:
                    saw_cnt = True
                if int(w[0x1CD4]) == 3 and cnt == 0 and (saw_cnt or k >= 45):
                    ready = True
                    break
        if ready:
            break
    if not ready:
        return False
    for _ in range(4):
        if int(session.read_wram()[0x1CE8]) == 1:
            break
        session.step("D", 2)
        session.step("-", 12)
    for _ in range(4):
        session.step("A", 2)
        session.step("-", 8)
        w = session.read_wram()
        if int(w[0x10]) != 0x0E or int(w[0x11]) != 0x0B:
            break

    starts = file_presses = moved = spawn_frames = 0
    confirmed = spawn_saw_cnt = False
    prev: tuple[int, ...] | None = None
    idle_streak = 0
    for f in range(1600):
        w = session.step("-")
        mode, sub = int(w[0x10]), int(w[0x11])
        now = (mode, sub, _u16(w, 0xA0), _u16(w, 0x22), _u16(w, 0x20), int(w[0x1CE8]))
        idle_streak = (idle_streak + 1) if now == prev else 0
        prev = now
        if mode in (0x00, 0x14) and idle_streak == 12 and starts < 8:
            session.step("ST", 2)
            starts += 1
            idle_streak = 0
        elif mode == 0x01 and idle_streak == 16 and file_presses < 6:
            session.step("A", 2)
            file_presses += 1
            idle_streak = 0
        elif mode == 0x1B and not confirmed:
            spawn_frames += 1
            cnt = int(w[0x1CE9])
            if cnt > 0:
                spawn_saw_cnt = True
            if int(w[0x1CD4]) == 3 and cnt == 0 and (spawn_saw_cnt or spawn_frames >= 25):
                if moved < spawn_choice:
                    session.step("D", 2)
                    session.step("-", 10)
                    moved += 1
                    continue
                session.step("-", 4)
                session.step("A", 2)
                confirmed = True
                idle_streak = 0
        if f > 80 and mode in (0x07, 0x09) and sub == 0 and int(w[0x5D]) == 0:
            if exit_door and bool(w[0x1B]):
                rm = _u16(w, 0xA0)
                if rm == 0x0104:
                    walk_indoor_to(session, 2424, 8656, use_astar=False, tol=2)
                    exit_indoor_south(session, 2424, 0x2C, min_y=2808)
                elif rm == 0x0012:
                    walk_indoor_to(session, 1272, 950, use_astar=False, tol=4)
                    if exit_indoor_south(session, 1272, 0x13).ok:
                        session.step("D", 28)
            return True
    return False


def use_mirror(session: RandoSession, *, want_screen: int | None = None) -> bool:
    """Equip Magic Mirror and warp from Dark World to Light World."""
    if int(session.read_wram()[0xF353]) < 2 or not equip_y_item(session, ITEM_MIRROR):
        return False
    session.step("Y", 4)
    for _ in range(360):
        w = session.step("-")
        if int(w[0x10]) == 0x12 or int(w[0xF36D]) <= 0:
            return False
        if not bool(w[0xF3CA]) and int(w[0x10]) in (0x07, 0x09) and int(w[0x11]) == 0:
            if want_screen is None or int(w[0x8A]) == want_screen:
                return True
    return False


def use_flute(session: RandoSession, spot_index: int) -> bool:
    """Call Flute Bird ($F34C==3) on Light World overworld and warp to ``spot_index`` (1..8)."""
    w = session.read_wram()
    if int(w[0xF34C]) < 3 or bool(w[0x1B]) or bool(w[0xF3CA]) or not equip_y_item(session, ITEM_FLUTE):
        return False
    session.step("Y", 4)
    for _ in range(240):
        w = session.step("-")
        if int(w[0x10]) == 0x0E and int(w[0x11]) == 0x0A:
            break
    else:
        return False
    session.step("-", 12)
    for _ in range(max(0, int(spot_index) - 1)):
        session.step("D", 2)
        session.step("-", 6)
    session.step("A", 3)
    for _ in range(360):
        w = session.step("-")
        if int(w[0x10]) == 0x09 and int(w[0x11]) == 0 and int(w[0x5D]) == 0:
            return True
    return False


def bomb_wall(session: RandoSession, direction: str) -> bool:
    """Equip bombs, place one facing ``direction``, step back, wait for blast."""
    b0 = int(session.read_wram()[0xF343])
    if b0 <= 0 or not equip_y_item(session, ITEM_BOMBS):
        return False
    opp = {"U": "D", "D": "U", "L": "R", "R": "L"}.get(direction.upper(), "D")
    session.step(direction.upper(), 6)
    session.step("Y", 3)
    session.step(opp, 24)
    session.step("-", 145)
    return int(session.read_wram()[0xF343]) < b0


def lift_and_throw(session: RandoSession, direction: str) -> None:
    session.step(direction.upper(), 4)
    session.step("A", 4)
    session.step("-", 22)
    session.step("A", 4)
    session.step("-", 8)


def dash_bonk(session: RandoSession, direction: str) -> bool:
    if (int(session.read_wram()[0xF379]) & 0x04) == 0:
        return False
    d = direction.upper()
    session.step(d, 4)
    session.step(f"{d}+A", 60)
    session.step("-", 36)
    return True


def hit_crystal_switch(session: RandoSession) -> bool:
    w = session.read_wram()
    before = int(w[0xC172])
    btn = "B" if (0 < int(w[0xF359]) < 0xFF) else "Y"
    for _ in range(6):
        session.step(btn, 4)
        session.step("-", 8)
        if int(session.read_wram()[0xC172]) != before:
            return True
    return False


def cast_medallion(session: RandoSession, medallion_item_id: int) -> bool:
    if not equip_y_item(session, medallion_item_id):
        return False
    session.step("Y", 4)
    for _ in range(360):
        w = session.step("-")
        if int(w[0x10]) in (0x07, 0x09) and int(w[0x11]) == 0 and int(w[0x5D]) == 0:
            return True
    return False


def heal_at_links_house(session: RandoSession, *, min_hp: int = 24) -> bool:
    if session.hp() >= min_hp:
        return True
    if not _travel_to_lw_screen(session, 0x2C) or not enter_ow_door(session, (2232, 2816), 0x0104).ok:
        return False
    walk_indoor_to(session, 2424, 8588, use_astar=False, tol=2)
    walk_indoor_to(session, 2344, 8588, use_astar=False, tol=2)
    for _ in range(3):
        lift_and_throw(session, "U")
        session.step("U", 12)
    walk_indoor_to(session, 2424, 8656, use_astar=False, tol=2)
    exit_indoor_south(session, 2424, 0x2C, min_y=2808)
    return session.hp() >= min_hp


# ---------------------------------------------------------------------------
# Phase 1 Light World Check Handlers (ROM-verified coordinates)
# ---------------------------------------------------------------------------


def _ensure_lw_outdoors(session: RandoSession) -> bool:
    w = session.read_wram()
    if not bool(w[0x1B]):
        if bool(w[0xF3CA]):
            return use_mirror(session) or save_and_quit(session, 0, exit_door=True)
        return True
    rm = _u16(w, 0xA0)
    if rm == 0x0104:
        walk_indoor_to(session, 2424, 8656, use_astar=False, tol=2)
        return exit_indoor_south(session, 2424, 0x2C, min_y=2808).ok
    if rm == 0x0012:
        # Step south/east of Priest if near Sanctuary chest before walking to door.
        if session.xy()[1] < 640:
            walk_indoor_to(session, 1224, 600, use_astar=False, tol=3, max_frames=160)
            walk_indoor_to(session, 1224, 640, use_astar=False, tol=3, max_frames=160)
            walk_indoor_to(session, 1272, 640, use_astar=False, tol=3, max_frames=160)
        walk_indoor_to(session, 1272, 950, use_astar=False, tol=4)
        ok = exit_indoor_south(session, 1272, 0x13).ok
        if ok:
            session.step("D", 28)
        return ok
    return save_and_quit(session, 0, exit_door=True)


def _travel_to_lw_screen(session: RandoSession, target_screen: int) -> bool:
    """Navigate cleanly to ``target_screen`` using S&Q fast-travel when shorter/safer."""
    w = session.read_wram()
    if not bool(w[0x1B]) and not bool(w[0xF3CA]) and int(w[0x8A]) == target_screen:
        return True
    north_west = {0x13, 0x12, 0x11, 0x18, 0x10, 0x00}
    if target_screen in north_west:
        cur_nw = (not bool(w[0x1B])) and (not bool(w[0xF3CA])) and int(w[0x8A]) in north_west
        if not cur_nw:
            if not save_and_quit(session, 1, exit_door=True):
                return False
        if int(session.read_wram()[0x8A]) == target_screen:
            return True
        if int(session.read_wram()[0x8A]) == 0x13:
            if not walk_ow_hops(session, _SANC_TO_KAK_HOPS).ok:
                return False
            if target_screen == 0x18:
                return True
    elif not _ensure_lw_outdoors(session):
        return False
    cur = int(session.read_wram()[0x8A])
    if cur == target_screen:
        return True
    hops = plan_ow_screen_hops(cur, target_screen)
    if hops is None:
        if not save_and_quit(session, 0, exit_door=True):
            return False
        hops = plan_ow_screen_hops(int(session.read_wram()[0x8A]), target_screen)
    return hops is not None and walk_ow_hops(session, hops).ok


def _walk_pts(session: RandoSession, pts: Sequence[tuple[int, int]], *, tol: int = 2, max_frames: int = 220) -> None:
    for x, y in pts:
        walk_indoor_to(session, x, y, use_astar=False, tol=tol, max_frames=max_frames)


def _check_links_house(session: RandoSession) -> bool:
    w = session.read_wram()
    if not (bool(w[0x1B]) and _u16(w, 0xA0) == 0x0104):
        if not _travel_to_lw_screen(session, 0x2C) or not enter_ow_door(session, (2232, 2811), 0x0104).ok:
            return False
    return open_visible_chests(session) > 0 or open_chest_at(session, 2496, 8632, face="U", use_astar=False)


def _check_sanctuary(session: RandoSession) -> bool:
    w = session.read_wram()
    if not (bool(w[0x1B]) and _u16(w, 0xA0) == 0x0012) and not save_and_quit(session, 1, exit_door=False):
        return False
    _walk_pts(session, ((1272, 640), (1224, 640), (1224, 600), (1248, 600)), tol=2, max_frames=200)
    return _press_a_chest(session, face="U")


def _enter_secret_passage(session: RandoSession) -> bool:
    w = session.read_wram()
    if bool(w[0x1B]) and (_u16(w, 0xA0) & 0xFF) == 0x55:
        return True
    if not _travel_to_lw_screen(session, 0x1B) or not walk_ow_to(session, (2430, 1704), tol=6, max_frames=2400).ok:
        return False
    for _ in range(3):
        session.step("U", 3); session.step("A", 4); session.step("-", 22); session.step("U", 56)
        w = session.read_wram()
        if bool(w[0x1B]) and (_u16(w, 0xA0) & 0xFF) == 0x55:
            session.wait_settled(180)
            return True
    return False


def _check_secret_passage(session: RandoSession) -> bool:
    return _enter_secret_passage(session) and open_visible_chests(session) > 0


def _check_links_uncle(session: RandoSession) -> bool:
    if not _enter_secret_passage(session):
        return False
    walk_indoor_to(session, 2816, 2680, tol=8, max_frames=480)
    for _ in range(20):
        if int(session.read_wram()[0x10]) == 0x0E:
            advance_dialogue(session, max_frames=600)
            return True
        session.step("L", 4); session.step("A", 2)
    return bool(session.read_wram()[0xF3C6] & 0x01)


def _check_kakariko_tavern(session: RandoSession) -> bool:
    if not _travel_to_lw_screen(session, 0x18) or not walk_ow_to(session, (648, 2272), tol=6, max_frames=2000).ok:
        return False
    if not enter_ow_door(session, (648, 2312), 0x0103, push_dir="D", tol=4, max_frames=400).ok:
        return False
    _walk_pts(session, ((1632, 8272), (1600, 8336)), tol=1, max_frames=180)
    lift_and_throw(session, "L")
    walk_indoor_to(session, 1592, 8336, use_astar=False, tol=1, max_frames=120)
    ok = _press_a_chest(session, face="U")
    _walk_pts(session, ((1616, 8284), (1656, 8220)), tol=3, max_frames=180)
    for _ in range(180):
        w = session.read_wram()
        if not bool(w[0x1B]) and int(w[0x10]) == 9 and int(w[0x11]) == 0:
            break
        session.step("U" if bool(w[0x1B]) else "-")
    return ok


def _check_chicken_house(session: RandoSession) -> bool:
    if int(session.read_wram()[0xF343]) <= 0 or not _travel_to_lw_screen(session, 0x18):
        return False
    if not enter_ow_door(session, (392, 2200), 0x0108, tol=6, max_frames=1200).ok:
        return False
    walk_indoor_to(session, 4216, 8536, use_astar=False, tol=4, max_frames=300)
    bomb_wall(session, "U")
    walk_indoor_to(session, 4216, 8420, use_astar=False, tol=4, max_frames=300)
    ok = open_visible_chests(session) > 0
    walk_indoor_to(session, 4216, 8656, use_astar=False, tol=3, max_frames=240)
    exit_indoor_south(session, 4216, 0x18)
    return ok


def _check_blinds_hideout(session: RandoSession) -> bool:
    if not _travel_to_lw_screen(session, 0x18) or not enter_ow_door(session, (520, 1712), 0x0119, tol=6, max_frames=2000).ok:
        return False
    _walk_pts(session, ((4856, 9024), (4808, 9024)), tol=3)
    for _ in range(220):
        w = session.read_wram(); rm = _u16(w, 0xA0)
        if rm == 0x011D and int(w[0x10]) == 7 and int(w[0x11]) == 0 and _u16(w, 0x20) >= 9012:
            break
        session.step("U" if rm == 0x0119 else ("D" if rm == 0x011D else "-"))
    opened = 0
    _walk_pts(session, ((6864, 9012), (6864, 9104)), tol=1, max_frames=200)
    session.step("D", 6); session.step("R", 44)
    for x, y, do_open in ((6876, 9112, True), (6876, 9144, False), (6852, 9144, True), (6958, 9144, True), (6944, 9125, False), (6932, 9112, True)):
        walk_indoor_to(session, x, y, use_astar=False, tol=2, max_frames=220)
        if do_open and _press_a_chest(session, face="U"):
            opened += 1
    if int(session.read_wram()[0xF343]) > 0:
        _walk_pts(session, ((6960, 9008), (6912, 8865)), tol=4, max_frames=300)
        if bomb_wall(session, "U"):
            walk_indoor_to(session, 6912, 8777, use_astar=False, tol=2, max_frames=240)
            opened += int(_press_a_chest(session, face="U"))
    _walk_pts(session, ((6960, 9112), (6960, 9008), (6856, 8997)), tol=3)
    for _ in range(180):
        w = session.read_wram()
        if _u16(w, 0xA0) == 0x0119 and int(w[0x10]) == 7 and int(w[0x11]) == 0:
            break
        session.step("U" if _u16(w, 0xA0) == 0x011D else "-")
    _walk_pts(session, ((4856, 9024), (4856, 9164)), tol=3)
    exit_indoor_south(session, 4856, 0x18, min_y=1698)
    return opened > 0


def _check_kakariko_well(session: RandoSession) -> bool:
    if not _travel_to_lw_screen(session, 0x18) or not walk_ow_to(session, (120, 1656), tol=8, max_frames=2200).ok:
        return False
    walk_ow_to(session, (88, 1662), tol=3, max_frames=400)
    for _ in range(90):
        if session.xy()[1] >= 1705 or bool(session.read_wram()[0x1B]):
            break
        session.step("D")
    for _ in range(260):
        w = session.read_wram()
        if bool(w[0x1B]) and _u16(w, 0xA0) == 0x002F and int(w[0x10]) == 7 and int(w[0x11]) == 0:
            break
        session.step("-")
    if _u16(session.read_wram(), 0xA0) != 0x002F:
        return False
    opened = 0
    walk_indoor_to(session, 7800, 1416, use_astar=False, tol=1, max_frames=180)
    opened += int(_press_a_chest(session, face="U"))
    _walk_pts(session, ((7768, 1405), (7768, 1337)), tol=2, max_frames=180)
    lift_and_throw(session, "R")
    walk_indoor_to(session, 7800, 1337, use_astar=False, tol=2, max_frames=160)
    for cx in (7840, 7872, 7904):
        walk_indoor_to(session, cx, 1344, use_astar=False, tol=1, max_frames=200)
        opened += int(_press_a_chest(session, face="U"))
    if int(session.read_wram()[0xF343]) > 0:
        _walk_pts(session, ((7808, 1337), (7808, 1179)), tol=4, max_frames=300)
        if bomb_wall(session, "U"):
            walk_indoor_to(session, 7808, 1096, use_astar=False, tol=2, max_frames=240)
            opened += int(_press_a_chest(session, face="U"))
        walk_indoor_to(session, 7808, 1344, use_astar=False, tol=4, max_frames=260)
    _walk_pts(session, ((7904, 1360), (8056, 1381), (8056, 1524)), tol=4, max_frames=300)
    exit_indoor_south(session, 8056, 0x18)
    return opened > 0


def _check_sahasrahla_hut(session: RandoSession) -> bool:
    w = session.read_wram()
    if not (int(w[0xF343]) > 0 or bool(w[0xF379] & 0x04)):
        return False
    if not _travel_to_lw_screen(session, 0x1E) or not enter_ow_door(session, (3312, 1848), 0x0105, tol=6, max_frames=1600).ok:
        return False
    _walk_pts(session, ((2680, 8600), (2704, 8564), (2704, 8504)), tol=2)
    lift_and_throw(session, "L")
    walk_indoor_to(session, 2684, 8504, use_astar=False, tol=2)
    if bool(session.read_wram()[0xF379] & 0x04):
        dash_bonk(session, "U")
    else:
        bomb_wall(session, "U")
    for _ in range(180):
        w = session.read_wram()
        if int(w[0x10]) == 7 and int(w[0x11]) == 0 and _u16(w, 0x20) <= 8372:
            break
        session.step("U" if (int(w[0x10]) == 7 and int(w[0x11]) == 0) else "-")
    opened = sum(1 for cx in (2652, 2680, 2708) if open_chest_at(session, cx, 8368, face="U", use_astar=False))
    save_and_quit(session, 0, exit_door=True)
    return opened > 0


def _check_floodgate_and_sunken(session: RandoSession) -> bool:
    if not _travel_to_lw_screen(session, 0x3B) or not enter_ow_door(session, (1912, 3818), 0x010B, tol=6, max_frames=1200).ok:
        return False
    _walk_pts(session, ((5880, 8600), (5864, 8593), (5880, 8570)), tol=2, max_frames=200)
    opened = _press_a_chest(session, face="U")
    _walk_pts(session, ((5880, 8464), (5880, 8390), (5920, 8390), (5920, 8252)), tol=3, max_frames=240)
    session.step("U", 4); session.step("A", 4); session.step("D+A", 36)
    _walk_pts(session, ((5880, 8480), (5880, 8656)), tol=3, max_frames=240)
    exit_indoor_south(session, 5880, 0x3B, min_y=3814)
    if bool(session.read_wram()[0xF280 + 0x3B] & 0x20):
        walk_ow_to(session, (1870, 3815), tol=6, max_frames=400)
        advance_dialogue(session, max_frames=240)
        return True
    return opened


def _check_lost_woods_hideout(session: RandoSession) -> bool:
    if not _travel_to_lw_screen(session, 0x00) or not walk_ow_to(session, (768, 520), tol=8, max_frames=2000).ok:
        return False
    for _ in range(180):
        w = session.read_wram()
        if bool(w[0x1B]) and _u16(w, 0xA0) == 0x00E1 and int(w[0x10]) == 7 and int(w[0x11]) == 0:
            break
        session.step("U" if not bool(w[0x1B]) else "-")
    if _u16(session.read_wram(), 0xA0) != 0x00E1:
        return False
    walk_indoor_to(session, 865, 7355, use_astar=False, tol=4, max_frames=200)
    advance_dialogue(session, max_frames=240)
    _walk_pts(session, ((845, 7416), (702, 7416), (632, 7554), (632, 7650)), tol=6, max_frames=200)
    exit_indoor_south(session, 632, 0x00)
    return True


def _check_mushroom(session: RandoSession) -> bool:
    if not _travel_to_lw_screen(session, 0x00) or not walk_ow_to(session, (490, 342), tol=6, max_frames=2000).ok:
        return False
    session.step("A", 4)
    advance_dialogue(session, max_frames=240)
    return bool(session.read_wram()[0xF280 + 0x00] & 0x40)


def _check_aginahs_cave(session: RandoSession) -> bool:
    if int(session.read_wram()[0xF343]) <= 0 or not _travel_to_lw_screen(session, 0x30):
        return False
    if not enter_ow_door(session, (808, 3440), 0x010A, tol=6, max_frames=1800).ok:
        return False
    ok = open_visible_chests(session) > 0
    save_and_quit(session, 0, exit_door=True)
    return ok


CHECK_HANDLERS: dict[str, Callable[[RandoSession], bool]] = {
    "Link's House": _check_links_house,
    "Sanctuary": _check_sanctuary,
    "Secret Passage": _check_secret_passage,
    "Link's Uncle": _check_links_uncle,
    "Kakariko Tavern": _check_kakariko_tavern,
    "Chicken House": _check_chicken_house,
    "Blind's Hideout - Top": _check_blinds_hideout,
    "Blind's Hideout - Left": _check_blinds_hideout,
    "Blind's Hideout - Right": _check_blinds_hideout,
    "Blind's Hideout - Far Left": _check_blinds_hideout,
    "Blind's Hideout - Far Right": _check_blinds_hideout,
    "Kakariko Well - Top": _check_kakariko_well,
    "Kakariko Well - Left": _check_kakariko_well,
    "Kakariko Well - Middle": _check_kakariko_well,
    "Kakariko Well - Right": _check_kakariko_well,
    "Kakariko Well - Bottom": _check_kakariko_well,
    "Sahasrahla's Hut - Left": _check_sahasrahla_hut,
    "Sahasrahla's Hut - Middle": _check_sahasrahla_hut,
    "Sahasrahla's Hut - Right": _check_sahasrahla_hut,
    "Floodgate Chest": _check_floodgate_and_sunken,
    "Sunken Treasure": _check_floodgate_and_sunken,
    "Lost Woods Hideout": _check_lost_woods_hideout,
    "Mushroom": _check_mushroom,
    "Aginah's Cave": _check_aginahs_cave,
}


def supported_checks() -> frozenset[str]:
    """Return official ALTTPR location names with live executable bindings."""
    return frozenset(CHECK_HANDLERS.keys())


def _inv_diff(before: Any, after: Any) -> tuple[str, ...]:
    gained: list[str] = []
    for name in (
        "sword", "shield", "armor", "bow", "silver_arrows", "boomerang",
        "hookshot", "bombs", "mushroom", "powder", "fire_rod", "ice_rod",
        "bombos", "ether", "quake", "lamp", "hammer", "shovel", "flute",
        "net", "book", "somaria", "byrna", "cape", "mirror", "boots",
        "gloves", "flippers", "moon_pearl", "pendants", "crystals",
    ):
        v0, v1 = getattr(before, name, 0), getattr(after, name, 0)
        if isinstance(v0, bool) or isinstance(v1, bool):
            if bool(v1) and not bool(v0):
                gained.append(name)
        elif int(v1) > int(v0):
            gained.append(name)
    return tuple(gained)


_REGION_TO_SCREEN: dict[str, int] = {
    "light_world_central": 0x2C,
    "hyrule_castle_courtyard": 0x1B,
    "sanctuary": 0x13,
    "kakariko": 0x18,
    "kakariko_south": 0x29,
    "lost_woods": 0x00,
    "eastern_overworld": 0x1E,
    "south_light_world": 0x3B,
    "lake_hylia": 0x35,
    "desert_overworld": 0x30,
}


def execute_goal_step(session: RandoSession, step: Any, perception: Any = None) -> SkillResult:
    """Execute one planner ``GoalStep`` cleanly and report WRAM-observed diffs."""
    f0 = session.frame_count
    p0 = perception if perception is not None else session.perception()
    hp0 = int(getattr(p0, "hp", session.hp()))
    checks0 = frozenset(getattr(p0, "collected_checks", ()))
    inv0 = getattr(p0, "inventory", None)

    kind = str(getattr(step, "kind", "")).strip().lower()
    target_loc = getattr(step, "target_location", None)
    screen_id = getattr(step, "screen_id", None)
    to_region = str(getattr(step, "to_region", "") or "").strip().lower()
    ok, reason = False, ""

    try:
        if kind == "collect_check":
            handler = CHECK_HANDLERS.get(str(target_loc or ""))
            if handler is None:
                ok, reason = False, f"unsupported check {target_loc!r}"
            else:
                ok = bool(handler(session))
                reason = "collected" if ok else f"failed check {target_loc!r}"
        elif kind == "travel":
            tgt_scr = int(screen_id) if screen_id is not None else _REGION_TO_SCREEN.get(to_region)
            if to_region == "links_house":
                ok = _travel_to_lw_screen(session, 0x2C) and enter_ow_door(session, (2232, 2811), 0x0104).ok
                reason = "links_house" if ok else "failed travel links_house"
            elif to_region == "sanctuary":
                ok = save_and_quit(session, 1, exit_door=False)
                reason = "sanctuary" if ok else "failed travel sanctuary"
            elif tgt_scr is not None:
                ok = _travel_to_lw_screen(session, tgt_scr)
                reason = f"screen 0x{tgt_scr:02X}" if ok else f"failed travel 0x{tgt_scr:02X}"
            else:
                ok = _ensure_lw_outdoors(session)
                reason = "outdoors" if ok else "travel failed"
        elif kind == "save_quit":
            choice = 1 if "sanctuary" in str(getattr(step, "to_region", "")).lower() else 0
            ok = save_and_quit(session, choice, exit_door=True)
            reason = f"save_quit choice={choice}" if ok else "save_quit failed"
        elif kind == "refill":
            if drink_potion_if_low(session):
                ok, reason = True, "drank potion"
            else:
                ok = heal_at_links_house(session)
                reason = "healed at Link's House" if ok else "refill failed"
        elif kind in ("dungeon_clear", "beat_ganon"):
            res = fight_boss(session, "ganon" if kind == "beat_ganon" else str(target_loc or ""))
            ok, reason = res.ok, res.reason
        else:
            ok, reason = False, f"unknown step kind {kind!r}"
    except Exception as exc:
        ok, reason = False, f"{type(exc).__name__}: {exc}"

    p1 = session.perception()
    hp1 = int(getattr(p1, "hp", session.hp()))
    checks1 = frozenset(getattr(p1, "collected_checks", ()))
    inv1 = getattr(p1, "inventory", None)
    checks_gained = tuple(sorted(checks1 - checks0))
    items_gained = _inv_diff(inv0, inv1) if (inv0 is not None and inv1 is not None) else ()
    if kind == "collect_check" and target_loc and str(target_loc) in checks_gained:
        ok = True
    return SkillResult(
        ok=ok,
        frames=session.frame_count - f0,
        hp_start=hp0,
        hp_end=hp1,
        checks_gained=checks_gained,
        items_gained=items_gained,
        reason=reason,
        end_region=str(getattr(p1, "current_region", "")),
    )


__all__ = [
    "CHECK_HANDLERS", "RandoSession", "SkillResult",
    "bomb_wall", "cast_medallion", "dash_bonk", "equip_y_item",
    "execute_goal_step", "heal_at_links_house", "hit_crystal_switch",
    "lift_and_throw", "open_chest_at", "open_visible_chests",
    "sanitize_snes12", "save_and_quit", "supported_checks",
    "use_flute", "use_mirror",
]
