"""Reusable side-scroll navigation, combat, spell casting, and beam search.

Provides:
- ``wait_sidescroll_ready`` / ``wait_overworld_ready`` transition idle helpers
- ``dismiss_dialogue`` / ``handle_levelup`` menu handlers
- ``cast_spell`` (START -> select spell -> START -> SELECT)
- ``walk_sidescroll`` closed-loop room walker (walk/jump/combat/elevator/exit)
- ``solve_sidescroll_beam`` thin wrapper around ``policy_beam_search(jobs=1)``
"""

from __future__ import annotations

import os
from typing import Any, Callable, Sequence

import numpy as np

from retro_harness.search import NesFastFactory, SearchResult, chord, policy_beam_search

from zelda_ii.checkpoints import ROM_PATH, TapeRecorder
from zelda_ii.ram import (
    ADDR_ACTIVE_SPELLS,
    ADDR_AREA,
    ADDR_DIALOGUE,
    ADDR_ENGINE_MODE,
    ADDR_HEALTH,
    ADDR_KEYS,
    ADDR_MAGIC,
    ADDR_PAGE,
    ADDR_PAUSE_MENU,
    ADDR_PLAYER_X,
    ADDR_PLAYER_Y,
    ADDR_SPELL_CURSOR,
    ADDR_WORLD,
    MODE_OVERWORLD,
    MODE_SIDESCROLL,
    TRANSITION_MODES,
    read_entities,
    read_snapshot,
)


# Non-hostile entity types (never swing at these as enemies)
ENTITY_KEY = 1
ENTITY_DOOR = 2
ENTITY_ELEVATOR = 19
NON_HOSTILE_ENTITY_TYPES = frozenset({ENTITY_KEY, ENTITY_DOOR, ENTITY_ELEVATOR})


def is_hostile_entity(e) -> bool:
    """True if entity slot is a damageable enemy (hp > 0 and not a prop/pickup)."""
    return 0 < e.hp < 240 and e.entity_type not in NON_HOSTILE_ENTITY_TYPES


def find_elevator_x(ram: bytes | np.ndarray) -> int | None:
    """Return world_x of the first elevator entity (type 19) in the current room."""
    for e in read_entities(ram):
        if e.entity_type == ENTITY_ELEVATOR:
            return e.world_x
    return None


def wait_transition(rec: TapeRecorder, max_frames: int = 300) -> bool:
    """Idle through room/area/mode transitions until play resumes."""
    for _ in range(max_frames):
        s = read_snapshot(rec.read_ram())
        if s.dead:
            return False
        if s.overworld:
            return True
        if s.side_scroll and s.player_y > 0 and not s.in_transition:
            return True
        rec.idle(1)
    return False


def close_pause_menu(rec: TapeRecorder, max_attempts: int = 4) -> None:
    """Close the START pause/spell menu if open ($0766 != 0)."""
    for _ in range(max_attempts):
        if rec.read_ram()[ADDR_PAUSE_MENU] == 0:
            return
        rec.step_chord("ST", 2)
        rec.idle(12)


def dismiss_dialogue(rec: TapeRecorder, max_frames: int = 900) -> None:
    """Read and advance an open NPC dialogue box until closed (also closes spell popup)."""
    for f in range(max_frames):
        ram = rec.read_ram()
        if ram[ADDR_PAUSE_MENU] != 0:
            close_pause_menu(rec)
            return
        s = read_snapshot(ram)
        if not s.in_dialogue:
            if f > 20:
                # Give 20 frames in case Wise Man auto-opens spell menu right after text
                rec.idle(20)
                close_pause_menu(rec)
                return
            rec.idle(1)
            continue
        if f > 20 and f % 20 == 0:
            rec.step_chord("B", 2)
        elif f > 20 and f % 20 == 10:
            rec.step_chord("A", 2)
        else:
            rec.idle(1)


def cast_spell(
    rec: TapeRecorder,
    spell_idx: int,
    *,
    max_attempts: int = 2,
) -> bool:
    """Open START menu, select ``spell_idx`` (0..7), close START, press SELECT.

    Spell indices: 0=Shield, 1=Jump, 2=Life, 3=Fairy, 4=Fire, 5=Reflect,
    6=Spell, 7=Thunder.
    """
    bit = 1 << spell_idx
    ram = rec.read_ram()
    if spell_idx in (0, 1, 3, 4, 5) and (ram[ADDR_ACTIVE_SPELLS] & bit):
        return True
    snap = read_snapshot(ram)
    if not (snap.spells_mask & bit):
        return False

    for _ in range(max_attempts):
        # 1. Open pause/spell menu
        rec.step_chord("ST", 2)
        rec.idle(12)

        # 2. Move cursor ($0749) to spell_idx
        for _ in range(12):
            if int(rec.read_ram()[ADDR_SPELL_CURSOR]) == spell_idx:
                break
            rec.step_chord("D", 2)
            rec.idle(8)

        # 3. Close menu
        rec.step_chord("ST", 2)
        rec.idle(12)

        # 4. Cast with SELECT
        magic_before = int(rec.read_ram()[ADDR_MAGIC])
        rec.step_chord("SE", 3)
        rec.idle(25)
        ram_after = rec.read_ram()
        if (ram_after[ADDR_ACTIVE_SPELLS] & bit) or int(ram_after[ADDR_MAGIC]) < magic_before:
            return True
    return False


def walk_to_x(
    rec: TapeRecorder,
    target_x: int,
    *,
    tol: int = 8,
    max_frames: int = 1200,
    jump_obstacles: bool = True,
    fight: bool = False,
    stop_on_area_change: bool = True,
) -> bool:
    """Walk Link horizontally to ``target_x`` (world_x = page*256 + px)."""
    start_snap = read_snapshot(rec.read_ram())
    start_area = start_snap.area
    last_wx = start_snap.world_x
    stuck = 0
    jump_cd = 0
    swing_cd = 0

    for _ in range(max_frames):
        ram = rec.read_ram()
        s = read_snapshot(ram)
        if s.dead:
            return False
        if s.overworld:
            return stop_on_area_change
        if s.in_transition or not s.side_scroll or s.player_y == 0:
            rec.idle(1)
            continue
        if stop_on_area_change and s.area != start_area:
            return True
        if s.in_dialogue:
            if rec.frames % 24 == 0:
                rec.step_chord("B", 2)
            else:
                rec.idle(1)
            continue

        dx = target_x - s.world_x
        if abs(dx) <= tol:
            rec.idle(2)
            return True

        direction = "R" if dx > 0 else "L"
        if abs(s.world_x - last_wx) <= 1:
            stuck += 1
        else:
            stuck = 0
            last_wx = s.world_x

        if jump_cd > 0:
            jump_cd -= 1
        if swing_cd > 0:
            swing_cd -= 1

        if fight and swing_cd == 0:
            ents = read_entities(ram)
            for e in ents:
                if not is_hostile_entity(e):
                    continue
                edx = e.world_x - s.world_x
                if (
                    (direction == "R" and 0 < edx < 38)
                    or (direction == "L" and -38 < edx < 0)
                ) and abs(e.y - s.player_y) < 36:
                    # Crouch-stab low enemies or normal slash
                    if e.y > s.player_y + 6:
                        rec.step_chord("D+B", 1)
                    else:
                        rec.step_chord(f"{direction}+B", 1)
                    swing_cd = 10
                    break
            else:
                pass
            if swing_cd == 10:
                continue

        if jump_obstacles and stuck > 14 and s.grounded and jump_cd == 0:
            rec.step_chord(f"{direction}+A", 1)
            jump_cd = 26
            stuck = 0
        elif jump_cd > 12 and not s.grounded:
            rec.step_chord(f"{direction}+A", 1)
        else:
            rec.step_chord(direction, 1)

    return False


def walk_until_exit(
    rec: TapeRecorder,
    direction: str,
    *,
    max_frames: int = 1800,
    jump_obstacles: bool = True,
    fight: bool = False,
) -> bool:
    """Walk ``direction`` ('L' or 'R') until area changes or overworld resumes."""
    d = "R" if direction.upper().startswith("R") else "L"
    start_snap = read_snapshot(rec.read_ram())
    start_area = start_snap.area
    last_wx = start_snap.world_x
    stuck = 0
    jump_cd = 0
    swing_cd = 0

    for _ in range(max_frames):
        ram = rec.read_ram()
        s = read_snapshot(ram)
        if s.dead:
            return False
        if s.overworld:
            rec.idle(6)
            return True
        if s.in_transition or not s.side_scroll or s.player_y == 0:
            rec.idle(1)
            continue
        if s.area != start_area:
            return True
        if s.in_dialogue:
            if rec.frames % 24 == 0:
                rec.step_chord("B", 2)
            else:
                rec.idle(1)
            continue

        if abs(s.world_x - last_wx) <= 1:
            stuck += 1
        else:
            stuck = 0
            last_wx = s.world_x

        if jump_cd > 0:
            jump_cd -= 1
        if swing_cd > 0:
            swing_cd -= 1

        if fight and swing_cd == 0:
            ents = read_entities(ram)
            hit_enemy = False
            for e in ents:
                if not is_hostile_entity(e):
                    continue
                edx = e.world_x - s.world_x
                if (
                    (d == "R" and 0 < edx < 40) or (d == "L" and -40 < edx < 0)
                ) and abs(e.y - s.player_y) < 36:
                    if e.y > s.player_y + 6:
                        rec.step_chord("D+B", 1)
                    else:
                        rec.step_chord(f"{d}+B", 1)
                    swing_cd = 10
                    hit_enemy = True
                    break
            if hit_enemy:
                continue

        if jump_obstacles and stuck > 8:
            # If we have Handy Glove ($0786), try smashing breakable brick blocks (high + low)!
            if ram[0x0786] != 0 and swing_cd == 0 and stuck <= 28:
                if (stuck // 6) % 2 == 0:
                    rec.step_chord(f"{d}+B", 2)
                else:
                    rec.step_chord("D+B", 2)
                swing_cd = 8
                continue
            if stuck > 14 and s.grounded and jump_cd == 0:
                rec.step_chord(f"{d}+A", 1)
                jump_cd = 26
                stuck = 0
                continue
        if jump_cd > 12 and not s.grounded:
            rec.step_chord(f"{d}+A", 1)
        else:
            rec.step_chord(d, 1)

    return False


def enter_door(
    rec: TapeRecorder,
    door_x: int,
    *,
    tol: int = 4,
    max_frames: int = 300,
) -> bool:
    """Align Link at ``door_x`` and press UP until area changes."""
    if not walk_to_x(rec, door_x, tol=tol, max_frames=max_frames):
        return False
    start_area = read_snapshot(rec.read_ram()).area
    for f in range(max_frames):
        s = read_snapshot(rec.read_ram())
        if s.dead:
            return False
        if s.in_transition:
            rec.idle(1)
            continue
        if s.side_scroll and s.player_y > 0 and s.area != start_area:
            return True
        if abs(s.world_x - door_x) > tol:
            rec.step_chord("R" if s.world_x < door_x else "L", 1)
        elif f % 2 == 0:
            rec.step_chord("U", 1)
        else:
            rec.idle(1)
    return False


def ride_elevator(
    rec: TapeRecorder,
    elev_x: int | None,
    direction: str,
    *,
    floors: int = 1,
    land_y: int = 160,
    max_frames: int = 600,
) -> bool:
    """Walk onto elevator (auto-detected if ``elev_x`` is None) and ride ``floors`` floors.

    After transitioning to the destination room, continues holding ``U`` or ``D``
    until Link reaches ``land_y`` (default 160) or vertical movement stops.
    """
    d = "U" if direction.upper().startswith("U") else "D"
    if elev_x is None:
        elev_x = find_elevator_x(rec.read_ram())
    if elev_x is None:
        return False
    cur_x = read_snapshot(rec.read_ram()).world_x
    walk_dir = "R" if cur_x <= elev_x else "L"
    if not smart_walk(rec, walk_dir, target_x=elev_x, tol=8, max_hp_loss=24, beam_wall_s=15.0):
        return False

    for floor_i in range(floors):
        start_area = read_snapshot(rec.read_ram()).area
        for _ in range(max_frames):
            s = read_snapshot(rec.read_ram())
            if s.dead:
                return False
            if s.in_transition or not s.side_scroll or s.player_y == 0:
                rec.idle(1)
                continue
            if s.area != start_area:
                wait_transition(rec)
                break
            cur_ex = find_elevator_x(rec.read_ram()) or elev_x
            if abs(s.world_x - cur_ex) > 8:
                rec.step_chord("R" if s.world_x < cur_ex else "L", 1)
            else:
                rec.step_chord(d, 1)
        else:
            return False

        # On intermediate floors, keep riding straight through; on final floor, land at land_y
        if floor_i == floors - 1:
            last_y = -1
            still = 0
            entered_shaft = False
            for step_i in range(720):
                ram = rec.read_ram()
                s = read_snapshot(ram)
                if s.dead:
                    return False
                if s.in_transition or not s.side_scroll or s.player_y == 0:
                    rec.idle(1)
                    continue
                if d == "D":
                    if s.player_y < 100:
                        entered_shaft = True
                    if entered_shaft and s.player_y >= land_y:
                        rec.idle(4)
                        return True
                else:
                    if s.player_y > 140:
                        entered_shaft = True
                    if entered_shaft and s.player_y <= land_y:
                        rec.idle(4)
                        return True

                # Dodge Bubbles / enemies crossing the elevator shaft
                if entered_shaft and 28 <= s.player_y <= 156:
                    danger = False
                    retreat = False
                    for e in read_entities(ram):
                        if not is_hostile_entity(e):
                            continue
                        if abs(e.world_x - s.world_x) < 42:
                            dy = e.y - s.player_y
                            if d == "D" and -8 <= dy <= 52:
                                danger = True
                                if dy < 32 and s.player_y > 36:
                                    retreat = True
                            elif d == "U" and -52 <= dy <= 8:
                                danger = True
                                if dy > -32 and s.player_y < 148:
                                    retreat = True
                    if danger:
                        still = 0
                        if retreat:
                            rec.step_chord("U" if d == "D" else "D", 1)
                        else:
                            rec.idle(1)
                        continue

                if entered_shaft and s.player_y == last_y:
                    still += 1
                    if still >= 24:
                        rec.idle(4)
                        return True
                else:
                    still = 0
                    last_y = s.player_y
                rec.step_chord(d, 1)
            return True
    return True


# Default beam dedup addresses for side-scroll combat/platforming
SIDESCROLL_DEDUP_ADDRS: tuple[int, ...] = (
    ADDR_ENGINE_MODE,
    ADDR_WORLD,
    ADDR_AREA,
    ADDR_PAGE,
    ADDR_PLAYER_X,
    ADDR_PLAYER_Y,
    ADDR_HEALTH,
    ADDR_MAGIC,
    ADDR_KEYS,
)

# Compact legal NES chord palettes (no L+R, no U+D)
COMBAT_RIGHT_CHORDS: tuple[str, ...] = (
    "R",
    "R+B/R/R/R",
    "R+A",
    "R+A+B/R+A/R+A/R+A",
    "R+D",
    "D+B/D/D/D",
    "A",
    "L",
    "L+B/L/L/L",
    "-",
)

COMBAT_LEFT_CHORDS: tuple[str, ...] = (
    "L",
    "L+B/L/L/L",
    "L+A",
    "L+A+B/L+A/L+A/L+A",
    "L+D",
    "D+B/D/D/D",
    "A",
    "R",
    "R+B/R/R/R",
    "-",
)


def _walk_policy_right(ram: bytes | memoryview, frame: int, _ctx: Any) -> str:
    s = read_snapshot(ram)
    if s.in_transition or not s.side_scroll or s.player_y == 0:
        return "-"
    for e in read_entities(ram):
        if is_hostile_entity(e) and 0 < (e.world_x - s.world_x) < 36 and abs(e.y - s.player_y) < 32:
            if frame % 4 == 0:
                return "D+B" if e.y > s.player_y + 6 else "R+B"
            return "R"
    return "R"


def _walk_policy_left(ram: bytes | memoryview, frame: int, _ctx: Any) -> str:
    s = read_snapshot(ram)
    if s.in_transition or not s.side_scroll or s.player_y == 0:
        return "-"
    for e in read_entities(ram):
        if is_hostile_entity(e) and -36 < (e.world_x - s.world_x) < 0 and abs(e.y - s.player_y) < 32:
            if frame % 4 == 0:
                return "D+B" if e.y > s.player_y + 6 else "L+B"
            return "L"
    return "L"


def _eval_walk_exit(ram: bytes, frame: int, ctx: dict[str, Any]) -> tuple[float, Any, bool, bool]:
    s = read_snapshot(ram)
    start_area = ctx["start_area"]
    start_lives = ctx["start_lives"]
    direction = ctx["direction"]
    target_x = ctx.get("target_x")
    min_hp = ctx.get("min_hp", 1)

    if s.dead or s.lives < start_lives or s.engine_mode in (1, 2, 3, 4) or (s.side_scroll and s.health < min_hp):
        return -1000.0, ("dead",), False, True
    if s.overworld:
        return 5000.0 + s.health * 4.0, ("ow",), True, False
    if s.area != start_area:
        return 5000.0 + s.health * 4.0 - frame * 0.1, ("exit", s.area), True, False
    if target_x is not None and s.side_scroll and s.player_y > 0 and abs(s.world_x - target_x) <= ctx.get("tol", 12):
        return 5000.0 + s.health * 4.0 - frame * 0.1, ("target",), True, False

    if s.in_transition or not s.side_scroll or s.player_y == 0:
        if target_x is None and frame >= 4 and s.engine_mode not in (1, 2, 3, 4, MODE_SIDESCROLL):
            return 5000.0 + s.health * 4.0 - frame * 0.1, ("trans_exit", s.engine_mode), True, False
        return 2500.0 + s.health * 4.0, ("trans", s.engine_mode), False, False

    prog = float(s.world_x) if direction == "R" else float(2048 - s.world_x)
    score = prog + s.health * 3.0 - frame * 0.05
    bucket = (s.area, s.world_x // 24, s.player_y // 32)
    return score, bucket, False, False


def beam_walk(
    rec: TapeRecorder,
    direction: str,
    *,
    target_x: int | None = None,
    tol: int = 12,
    min_hp: int = 1,
    chunk: int = 8,
    width: int = 10,
    max_steps: int = 240,
    max_wall_s: float = 25.0,
    stall_steps: int = 40,
) -> bool:
    """Use 1-core ``policy_beam_search`` to cross a hazardous room or reach ``target_x``."""
    d = "R" if direction.upper().startswith("R") else "L"
    s0 = read_snapshot(rec.read_ram())
    ctx = {
        "start_area": s0.area,
        "start_lives": s0.lives,
        "direction": d,
        "target_x": target_x,
        "tol": tol,
        "min_hp": min_hp,
    }
    policy_fn = _walk_policy_right if d == "R" else _walk_policy_left
    chords = COMBAT_RIGHT_CHORDS if d == "R" else COMBAT_LEFT_CHORDS
    res = solve_sidescroll_beam(
        rec,
        policy_fn,
        _eval_walk_exit,
        chords,
        chunk=chunk,
        width=width,
        max_steps=max_steps,
        max_wall_s=max_wall_s,
        stall_steps=stall_steps,
        user_ctx=ctx,
    )
    if res.found:
        wait_transition(rec)
        return True
    return False


def smart_walk(
    rec: TapeRecorder,
    direction: str,
    *,
    target_x: int | None = None,
    tol: int = 12,
    max_hp_loss: int = 24,
    max_frames: int = 1200,
    beam_wall_s: float = 20.0,
) -> bool:
    """Try fast reactive walk first; if it fails or loses too much HP, rewind and run beam."""
    snap0 = read_snapshot(rec.read_ram())
    saved_state = rec.get_state()
    saved_chunks = list(rec._chunks)
    saved_buf = list(rec._buf)

    if target_x is None:
        ok = walk_until_exit(rec, direction, max_frames=max_frames, jump_obstacles=True, fight=True)
    else:
        ok = walk_to_x(rec, target_x, tol=tol, max_frames=max_frames, jump_obstacles=True, fight=True)
    if ok:
        wait_transition(rec)
        snap1 = read_snapshot(rec.read_ram())
        if not snap1.dead and snap1.lives >= snap0.lives and (snap0.health - snap1.health) <= max_hp_loss:
            return True

    # Rewind and solve cleanly with 1-core policy_beam_search!
    rec.set_state(saved_state)
    rec._chunks = saved_chunks
    rec._buf = saved_buf
    min_hp = max(1, snap0.health - max_hp_loss)
    ok_beam = beam_walk(
        rec,
        direction,
        target_x=target_x,
        tol=tol,
        min_hp=min_hp,
        max_wall_s=beam_wall_s,
    )
    if ok_beam:
        return True
    # Retry beam allowing more HP loss if tight room
    rec.set_state(saved_state)
    rec._chunks = saved_chunks
    rec._buf = saved_buf
    return beam_walk(
        rec,
        direction,
        target_x=target_x,
        tol=tol,
        min_hp=1,
        max_wall_s=beam_wall_s,
    )


def _eval_pickup(ram: bytes, frame: int, ctx: dict[str, Any]) -> tuple[float, Any, bool, bool]:
    s = read_snapshot(ram)
    if s.dead or s.lives < ctx["start_lives"] or s.engine_mode in (1, 2, 3, 4) or (s.side_scroll and s.health < ctx.get("min_hp", 1)):
        return -1000.0, ("dead",), False, True
    if int(ram[ctx["ram_addr"]]) >= ctx["target_val"]:
        return 10000.0 + s.health * 5.0 - frame * 0.1, ("got",), True, False
    if s.area != ctx["start_area"]:
        return -500.0, ("wrong_area",), False, True
    if s.in_transition or not s.side_scroll or s.player_y == 0:
        return 100.0, ("trans",), False, False
    d = ctx["direction"]
    tx = ctx.get("target_x")
    if tx is not None:
        prog = 2048.0 - abs(s.world_x - tx)
    else:
        prog = float(s.world_x) if d == "R" else float(2048 - s.world_x)
    score = prog + s.health * 4.0 - frame * 0.05
    bucket = (s.world_x // 24, s.player_y // 24, s.health // 16)
    return score, bucket, False, False


def collect_pickup(
    rec: TapeRecorder,
    direction: str,
    *,
    ram_addr: int,
    min_value: int | None = None,
    max_frames: int = 1200,
    jump_on_approach: bool = True,
    max_hp_loss: int = 0,
    beam_wall_s: float = 20.0,
) -> bool:
    """Safely walk ``direction`` and pick up key/item at ``ram_addr`` (reactive + beam fallback)."""
    d = "R" if direction.upper().startswith("R") else "L"
    ram0 = rec.read_ram()
    snap0 = read_snapshot(ram0)
    start_val = int(ram0[ram_addr])
    target_val = (start_val + 1) if min_value is None else min_value
    if start_val >= target_val:
        return True

    saved_state = rec.get_state()
    saved_chunks = list(rec._chunks)
    saved_buf = list(rec._buf)

    # Fast reactive attempt
    last_wx = -1
    stuck = 0
    jump_cd = 0
    swing_cd = 0
    for _ in range(max_frames):
        ram = rec.read_ram()
        if int(ram[ram_addr]) >= target_val:
            s_now = read_snapshot(ram)
            if not s_now.dead and s_now.lives >= snap0.lives and (snap0.health - s_now.health) <= max_hp_loss:
                rec.idle(6)
                return True
            break
        s = read_snapshot(ram)
        if s.dead or s.lives < snap0.lives:
            break
        if s.in_transition or not s.side_scroll or s.player_y == 0:
            rec.idle(1)
            continue
        if s.in_dialogue:
            if rec.frames % 24 == 0:
                rec.step_chord("B", 2)
            else:
                rec.idle(1)
            continue

        if abs(s.world_x - last_wx) <= 1:
            stuck += 1
        else:
            stuck = 0
            last_wx = s.world_x

        if jump_cd > 0:
            jump_cd -= 1
        if swing_cd > 0:
            swing_cd -= 1

        if swing_cd == 0:
            hit = False
            for e in read_entities(ram):
                if e.entity_type in (ENTITY_ELEVATOR, ENTITY_DOOR):
                    continue
                edx = e.world_x - s.world_x
                in_range = (d == "R" and 0 <= edx < 38) or (d == "L" and -38 < edx <= 0)
                if in_range and abs(e.y - s.player_y) < 36:
                    if is_hostile_entity(e):
                        rec.step_chord("D+B" if e.y > s.player_y + 6 else f"{d}+B", 1)
                    else:
                        rec.step_chord(f"{d}+B", 2)
                    swing_cd = 10
                    hit = True
                    break
            if hit:
                continue

        if stuck > 12:
            opp = "L" if d == "R" else "R"
            rec.step_chord(opp, 6)
            rec.step_chord(f"{d}+B", 2)
            rec.idle(6)
            stuck = 0
        elif jump_on_approach and stuck > 6 and s.grounded and jump_cd == 0:
            rec.step_chord(f"{d}+A", 1)
            jump_cd = 26
        elif jump_cd > 12 and not s.grounded:
            rec.step_chord(f"{d}+A", 1)
        else:
            rec.step_chord(d, 1)

    # Beam fallback (1 core)
    # Try to locate pickup X if visible
    pickup_x = None
    for e in read_entities(ram0):
        if e.entity_type == ENTITY_KEY and ram_addr == ADDR_KEYS:
            pickup_x = e.world_x
            break

    policy_fn = _walk_policy_right if d == "R" else _walk_policy_left
    chords = COMBAT_RIGHT_CHORDS if d == "R" else COMBAT_LEFT_CHORDS
    for allowed_loss in (max_hp_loss, max(max_hp_loss, 32), 255):
        rec.set_state(saved_state)
        rec._chunks = list(saved_chunks)
        rec._buf = list(saved_buf)
        ctx = {
            "start_area": snap0.area,
            "start_lives": snap0.lives,
            "ram_addr": ram_addr,
            "target_val": target_val,
            "direction": d,
            "target_x": pickup_x,
            "min_hp": max(1, snap0.health - allowed_loss),
        }
        res = solve_sidescroll_beam(
            rec,
            policy_fn,
            _eval_pickup,
            chords,
            chunk=8,
            width=10,
            max_steps=160,
            max_wall_s=beam_wall_s,
            stall_steps=40,
            user_ctx=ctx,
            dedup_addrs=SIDESCROLL_DEDUP_ADDRS + (ram_addr,),
        )
        if res.found:
            rec.idle(6)
            return True
    return False


BOSS_CHORDS: tuple[str, ...] = (
    "R+A+B/R+A/R+A/R+A",
    "L+A+B/L+A/L+A/L+A",
    "R+B/R/R/R",
    "L+B/L/L/L",
    "D+B/D/D/D",
    "R+A",
    "L+A",
    "R",
    "L",
    "A+D/A+D/A+D/A+D",
    "-",
)


def _boss_policy(ram: bytes | memoryview, frame: int, ctx: dict[str, Any]) -> str:
    s = read_snapshot(ram)
    if s.in_transition or not s.side_scroll or s.player_y == 0:
        return "-"
    boss_type = ctx.get("boss_type")
    target = None
    for e in read_entities(ram):
        if boss_type is not None:
            if e.entity_type == boss_type and is_hostile_entity(e):
                target = e
                break
        elif is_hostile_entity(e) and e.hp >= 16:
            target = e
            break
    if target is None:
        return "R"
    dx = target.world_x - s.world_x
    if abs(dx) > 48:
        return "R" if dx > 0 else "L"
    if ctx.get("style") == "crouch_stab":
        return "D+B" if frame % 6 == 0 else "D"
    if ctx.get("style") == "pogo":
        if s.grounded:
            return ("R+A" if dx > 0 else "L+A")
        return "D"
    # Default: jump-slash toward boss head
    d = "R" if dx >= 0 else "L"
    if s.grounded and frame % 20 < 4:
        return f"{d}+A"
    if not s.grounded and frame % 4 == 0:
        return f"{d}+B"
    return f"{d}+B" if frame % 8 == 0 else ("L" if dx > 0 else "R")


def _eval_boss(ram: bytes, frame: int, ctx: dict[str, Any]) -> tuple[float, Any, bool, bool]:
    s = read_snapshot(ram)
    if s.dead or s.lives < ctx["start_lives"]:
        return -5000.0, ("dead",), False, True
    if s.area != ctx["start_area"]:
        return 10000.0 + s.health * 10.0, ("cleared_area",), True, False
    if s.in_transition or not s.side_scroll or s.player_y == 0:
        return 2000.0, ("trans",), False, False

    boss_type = ctx.get("boss_type")
    boss_hp = 0
    boss_x = s.world_x + 40
    found_boss = False
    for e in read_entities(ram):
        if boss_type is not None:
            if e.entity_type == boss_type and is_hostile_entity(e):
                boss_hp += e.hp
                boss_x = e.world_x
                found_boss = True
        elif is_hostile_entity(e) and e.hp >= 16:
            boss_hp += e.hp
            boss_x = e.world_x
            found_boss = True

    if not found_boss and frame >= 24:
        return 10000.0 + s.health * 10.0 - frame * 0.1, ("boss_dead",), True, False

    dmg_done = max(0, ctx["start_boss_hp"] - boss_hp)
    dist = abs(boss_x - s.world_x)
    score = dmg_done * 150.0 + s.health * 8.0 - abs(dist - 36) * 0.3 - frame * 0.05
    bucket = (boss_hp, s.health // 16, s.world_x // 24)
    return score, bucket, False, False


def solve_boss(
    rec: TapeRecorder,
    *,
    boss_type: int | None = None,
    style: str = "jump_slash",
    chords: Sequence[str] = BOSS_CHORDS,
    chunk: int = 8,
    width: int = 12,
    max_steps: int = 320,
    max_wall_s: float = 35.0,
    stall_steps: int = 60,
) -> bool:
    """Defeat the active boss in the current room via 1-core ``policy_beam_search``."""
    # Walk right briefly if boss hasn't spawned on screen yet
    for _ in range(180):
        ram = rec.read_ram()
        ents = read_entities(ram)
        bosses = [
            e for e in ents
            if (e.entity_type == boss_type if boss_type is not None else e.hp >= 16)
            and is_hostile_entity(e)
        ]
        if bosses:
            break
        rec.step_chord("R", 1)

    ram = rec.read_ram()
    s0 = read_snapshot(ram)
    bosses = [
        e for e in read_entities(ram)
        if (e.entity_type == boss_type if boss_type is not None else e.hp >= 16)
        and is_hostile_entity(e)
    ]
    if not bosses:
        return True
    ctx = {
        "start_area": s0.area,
        "start_lives": s0.lives,
        "boss_type": boss_type if boss_type is not None else bosses[0].entity_type,
        "start_boss_hp": sum(e.hp for e in bosses),
        "style": style,
    }
    res = solve_sidescroll_beam(
        rec, _boss_policy, _eval_boss, chords,
        chunk=chunk, width=width, max_steps=max_steps,
        max_wall_s=max_wall_s, stall_steps=stall_steps, user_ctx=ctx,
        dedup_addrs=(ADDR_AREA, ADDR_PAGE, ADDR_PLAYER_X, ADDR_PLAYER_Y, ADDR_HEALTH,
                     0x00C2, 0x00C3, 0x00C4, 0x00C5, 0x00C6, 0x00C7),
    )
    return bool(res.found)


def solve_sidescroll_beam(
    rec: TapeRecorder,
    policy_fn: Callable[[bytes | memoryview, int, Any], np.ndarray | int | str],
    eval_fn: Callable[[bytes, int, Any], tuple[float, Any, bool, bool]],
    override_chords: Sequence[str] = COMBAT_RIGHT_CHORDS,
    *,
    chunk: int = 8,
    width: int = 10,
    max_steps: int = 120,
    max_wall_s: float = 25.0,
    stall_steps: int = 40,
    user_ctx: Any = None,
    early_check_every: int = 2,
    dedup_addrs: Sequence[int] | None = SIDESCROLL_DEDUP_ADDRS,
) -> SearchResult:
    """Run budgeted ``policy_beam_search`` from ``rec``'s current state."""
    factory = NesFastFactory(rom_path=str(ROM_PATH))
    n_jobs = max(1, min(2, int(os.environ.get("RETRO_MAX_JOBS", "2"))))
    res = policy_beam_search(
        rec.get_state(), factory, policy_fn, eval_fn, override_chords,
        system="nes", chunk=chunk, width=width, max_steps=max_steps, jobs=n_jobs,
        user_ctx=user_ctx, early_check_every=early_check_every, stop_on_first=True,
        max_per_bucket=2, max_wall_s=max_wall_s, stall_steps=stall_steps, log_every=20,
        dedup=True, dedup_addrs=dedup_addrs, dedup_scope="layer",
    )
    if res.actions is not None and len(res.actions) > 0 and res.found:
        rec.step_actions(res.actions)
    return res
