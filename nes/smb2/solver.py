"""Parallel beam-search solver for Super Mario Bros. 2 (NES, USA).

Uses ``retro_harness.search.beam_search`` with ``NesFastFactory``
(``fceumm_fast_libretro.so``) and hardware-accelerated ``dedup_addrs`` to
synthesize pure 9-button NES controller tapes from cold power-on (0 RAM writes,
0 mid-run state loads during final replay).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("PYGLET_HEADLESS", "1")

import numpy as np
import stable_retro as retro

from retro_harness.env import add_custom_integrations, make_env
from retro_harness.fastcore.nes import make_nes_env
from retro_harness.search import (
    NesFastFactory,
    SearchResult,
    beam_search,
    chord,
)
from smb2.paths import GAME, GAME_DIR, ROM_PATH
from smb2.ram import (
    ADDR_AREA_INITIALIZED,
    ADDR_BG_CHR1,
    ADDR_BOSS_BEATEN,
    ADDR_CARRIED_INDEX,
    ADDR_CHARACTER,
    ADDR_CROUCH_JUMP_TIMER,
    ADDR_CRYSTAL_HAWKMOUTH,
    ADDR_CUR_AREA,
    ADDR_CUR_PAGE,
    ADDR_DOOR_ANIM_TIMER,
    ADDR_ENEMY_HP,
    ADDR_ENEMY_STATE,
    ADDR_FLOAT_TIMER,
    ADDR_GAME_MODE,
    ADDR_HAWKMOUTH_CLOSING,
    ADDR_HEARTS,
    ADDR_HOLDING_ITEM,
    ADDR_IN_ROCKET,
    ADDR_IN_SUBSPACE_OR_JAR,
    ADDR_INVULN,
    ADDR_IS_HORIZONTAL,
    ADDR_JUMP_PHYSICS,
    ADDR_KEY_USED,
    ADDR_LEVEL,
    ADDR_LIVES,
    ADDR_MILESTONE,
    ADDR_MUSIC2,
    ADDR_NUM_PAGES,
    ADDR_OBJ_TYPE,
    ADDR_OBJ_X_HI,
    ADDR_OBJ_X_LO,
    ADDR_OBJ_Y_HI,
    ADDR_OBJ_Y_LO,
    ADDR_PLAYER_DIR,
    ADDR_PLAYER_IN_AIR,
    ADDR_PLAYER_LOCK,
    ADDR_PLAYER_STATE,
    ADDR_PLAYER_X,
    ADDR_PLAYER_X_PAGE,
    ADDR_PLAYER_Y,
    ADDR_PLAYER_Y_PAGE,
    ADDR_RIDING_CARPET,
    ADDR_SLOT_COINS,
    ADDR_STACK100,
    ADDR_SUBSPACE_DOOR_TIMER,
    ADDR_SUBSPACE_TIMER,
    ADDR_WORLD,
    ADDR_X_SPEED,
    CHAR_LUIGI,
    CHAR_MARIO,
    CHAR_PRINCESS,
    CHAR_TOAD,
    DECODED_LEVEL_OFFSET,
    ENTITY_SLOTS,
    GMODE_BONUS_CHANCE,
    GMODE_GAME_OVER,
    GMODE_INGAME,
    GMODE_WARP,
    LEVEL_NAMES,
    OBJ_BIRDO,
    OBJ_CRYSTAL,
    OBJ_HAWKMOUTH_BOSS,
    OBJ_HAWKMOUTH_LEFT,
    OBJ_HAWKMOUTH_RIGHT,
    OBJ_KEY,
    OBJ_POTION,
    OBJ_SUBSPACE_DOOR,
    OBJ_TRYCLYDE,
    OBJ_WART,
    PSTATE_CLIMB_TRANS,
    PSTATE_DOWN_JAR,
    PSTATE_DYING,
    PSTATE_EXIT_JAR,
    PSTATE_HAWKMOUTH,
    STACK100_GAMEPLAY,
    STACK100_MENU,
    STACK100_TRANSITION,
    find_boss_hp,
    is_ending,
    is_gameplay,
    read_abs_x,
    read_abs_y,
    read_entities,
    read_hp_hearts,
)

# --- NES SMB2 Chord Palettes ---
# Holding B sprints; rising-edge B plucks/lifts/throws; holding A floats (Princess).
RIGHT_CHORDS: tuple[str, ...] = (
    "R+B",
    "R+A+B",
    "R+A",
    "R",
    "R+B/R/R/R",
    "R+A/R/R/R",
    "U",
    "D",
    "L+B",
    "L+A+B",
    "A",
    "-",
)

LEFT_CHORDS: tuple[str, ...] = (
    "L+B",
    "L+A+B",
    "L+A",
    "L",
    "L+B/L/L/L",
    "L+A/L/L/L",
    "U",
    "D",
    "R+B",
    "R+A+B",
    "A",
    "-",
)

VERTICAL_CHORDS: tuple[str, ...] = (
    "U",
    "U+R",
    "U+L",
    "D",
    "D+R",
    "D+L",
    "R+B",
    "R+A+B",
    "R+A",
    "L+B",
    "L+A+B",
    "L+A",
    "A",
    "B/-",
)

INTERACT_CHORDS: tuple[str, ...] = (
    "R+B/R/R/R",
    "L+B/L/L/L",
    "R+B",
    "L+B",
    "R+A+B",
    "L+A+B",
    "R+A",
    "L+A",
    "B/-",
    "U",
    "D",
    "D+B/D/D/D",
    "A",
    "-",
)

BOSS_CHORDS: tuple[str, ...] = (
    "R+B/R/R",
    "L+B/L/L",
    "R+A+B/R+A/R+A",
    "L+A+B/L+A/L+A",
    "B/-/-",
    "A+B/A/A",
    "R+A",
    "L+A",
    "R",
    "L",
    "A",
    "-",
)

# Deduplication addresses for hardware-accelerated lh_hash_addrs
DEDUP_ADDRS_AREA: tuple[int, ...] = (
    ADDR_PLAYER_X_PAGE,
    ADDR_PLAYER_X,
    ADDR_PLAYER_Y_PAGE,
    ADDR_PLAYER_Y,
    ADDR_X_SPEED,
    ADDR_JUMP_PHYSICS,
    ADDR_PLAYER_STATE,
    0x0082,  # PlayerStateTimer
    *range(0x0086, 0x008F),  # ObjectTimer1 (all 9 slots: bomb fuse etc.)
    *range(0x00A8, 0x00B1),  # ObjectBeingCarriedTimer (all 9 slots: lifting anim)
    0x00CA,  # ScreenYHi
    0x00CB,  # ScreenYLo
    0x00FC,  # PPUScrollYMirror
    0x00FD,  # PPUScrollXMirror
    ADDR_PLAYER_LOCK,
    ADDR_AREA_INITIALIZED,
    ADDR_HOLDING_ITEM,
    ADDR_CARRIED_INDEX,
    ADDR_HEARTS,
    ADDR_CUR_AREA,
    ADDR_IN_SUBSPACE_OR_JAR,
    ADDR_KEY_USED,
    ADDR_IN_ROCKET,
    ADDR_RIDING_CARPET,
    ADDR_CRYSTAL_HAWKMOUTH,
    ADDR_SUBSPACE_DOOR_TIMER,
    ADDR_SUBSPACE_TIMER,
    ADDR_CROUCH_JUMP_TIMER,
    ADDR_DOOR_ANIM_TIMER,
    0x04DF,  # QuicksandDepth
)

DEDUP_ADDRS_BOSS: tuple[int, ...] = (
    ADDR_PLAYER_X_PAGE,
    ADDR_PLAYER_X,
    ADDR_PLAYER_Y_PAGE,
    ADDR_PLAYER_Y,
    ADDR_PLAYER_STATE,
    *range(0x00A8, 0x00B1),
    ADDR_HOLDING_ITEM,
    ADDR_CARRIED_INDEX,
    ADDR_HEARTS,
    ADDR_CRYSTAL_HAWKMOUTH,
    ADDR_BOSS_BEATEN,
    *range(ADDR_ENEMY_STATE, ADDR_ENEMY_STATE + ENTITY_SLOTS),
    *range(ADDR_ENEMY_HP, ADDR_ENEMY_HP + ENTITY_SLOTS),
    *range(ADDR_OBJ_X_LO, ADDR_OBJ_X_LO + ENTITY_SLOTS),
)

INTERESTING_TILES: dict[int, str] = {
    0x07: "CHAIN",
    0x46: "ROCKET_GRASS",
    0x49: "POTION_GRASS",
    0x4B: "POW_GRASS",
    0x4F: "DOOR_TOP",
    0x50: "DOOR_LOCK",
    0x51: "DOOR_BOT",
    0x52: "LIGHT_DOOR",
    0x56: "END_DOOR",
    0x6C: "POW_BLK",
    0x6F: "JAR_PTR",
    0x73: "JAR_GEN",
    0x74: "WARP_JAR",
    0x80: "LADDER",
    0x83: "DARK_DOOR",
    0x8A: "QUICKSAND_S",
    0x8B: "QUICKSAND_F",
    0x93: "DIG_SAND",
    0x9D: "BOMB_BRICK",
    0xC1: "VINE_TOP",
    0xC2: "VINE",
}


def make_smb2_factory() -> NesFastFactory:
    """Create a picklable NesFastFactory for SuperMarioBros2-Nes."""
    return NesFastFactory(GAME, game_dir=GAME_DIR)


def make_smb2_fast_env(*, render: bool = False) -> Any:
    """Create a single in-process fceumm_fast environment."""
    return make_nes_env(str(ROM_PATH), render=render, audio=False)


def make_smb2_env(*, state: Any = None, render_mode: str | None = None) -> Any:
    """Create a single stable-retro environment for final parity / screenshots."""
    add_custom_integrations(GAME_DIR)
    st = retro.State.NONE if state is None else state
    return make_env(game=GAME, state=st, game_dir=GAME_DIR, render_mode=render_mode)


def snap_ram(ram: bytes | np.ndarray) -> dict[str, Any]:
    """Return a compact dictionary of verified RAM fields."""
    lvl = int(ram[ADDR_LEVEL])
    boss_slot, boss_hp = find_boss_hp(ram)
    held_type = (
        int(ram[ADDR_OBJ_TYPE + int(ram[ADDR_CARRIED_INDEX])])
        if int(ram[ADDR_HOLDING_ITEM]) and int(ram[ADDR_CARRIED_INDEX]) < ENTITY_SLOTS
        else 0
    )
    return {
        "world": int(ram[ADDR_WORLD]) + 1,
        "level": lvl,
        "stage_name": LEVEL_NAMES.get(lvl, f"L{lvl}"),
        "area": int(ram[ADDR_CUR_AREA]),
        "horiz": int(ram[ADDR_IS_HORIZONTAL]),
        "pages": int(ram[ADDR_NUM_PAGES]) + 1,
        "x": read_abs_x(ram),
        "y": read_abs_y(ram),
        "x_page": int(ram[ADDR_PLAYER_X_PAGE]),
        "y_page": int(ram[ADDR_PLAYER_Y_PAGE]),
        "pstate": int(ram[ADDR_PLAYER_STATE]),
        "mode": int(ram[ADDR_GAME_MODE]),
        "s100": int(ram[ADDR_STACK100]),
        "char": int(ram[ADDR_CHARACTER]),
        "hp": read_hp_hearts(ram),
        "lives": int(ram[ADDR_LIVES]),
        "holding": int(ram[ADDR_HOLDING_ITEM]),
        "held_type": held_type,
        "subspace": int(ram[ADDR_IN_SUBSPACE_OR_JAR]),
        "key_used": int(ram[ADDR_KEY_USED]),
        "crystal_hawk": int(ram[ADDR_CRYSTAL_HAWKMOUTH]),
        "hawk_closing": int(ram[ADDR_HAWKMOUTH_CLOSING]),
        "boss_beaten": int(ram[ADDR_BOSS_BEATEN]),
        "boss_slot": boss_slot,
        "boss_hp": boss_hp,
        "milestone": int(ram[ADDR_MILESTONE]),
        "music2": int(ram[ADDR_MUSIC2]),
        "bg_chr1": int(ram[ADDR_BG_CHR1]),
    }


def inspect_area(ram: bytes | np.ndarray) -> str:
    """Decode `$6000` tilemap and active entities for the current area."""
    info = snap_ram(ram)
    lines = [
        f"=== {info['stage_name']} (L={info['level']}) area={info['area']} "
        f"horiz={info['horiz']} pages={info['pages']} pos=({info['x']},{info['y']}) "
        f"char={info['char']} hp={info['hp']} lives={info['lives']} ==="
    ]
    if len(ram) >= DECODED_LEVEL_OFFSET + 0x100:
        horiz = info["horiz"]
        npages = min(info["pages"], 12)
        seen_cols: set[tuple[int, int, str]] = set()
        for p in range(npages):
            base = DECODED_LEVEL_OFFSET + p * 0xF0
            if base + 0xF0 > len(ram):
                break
            for r in range(15):
                for c in range(16):
                    t = int(ram[base + r * 16 + c])
                    name = INTERESTING_TILES.get(t)
                    if name is None:
                        continue
                    x = (p * 256 + c * 16) if horiz else (c * 16)
                    y = (r * 16) if horiz else (p * 240 + r * 16)
                    # Collapse vertical ladders/vines/quicksand into concise entries
                    if name in ("LADDER", "VINE", "QUICKSAND_S", "QUICKSAND_F", "DIG_SAND", "BOMB_BRICK"):
                        key = (p, c, name)
                        if key in seen_cols:
                            continue
                        seen_cols.add(key)
                    lines.append(f"  tile {name:<13} p={p} r={r:2d} c={c:2d} -> ({x:4d}, {y:4d})")
    ents = read_entities(ram)
    if ents:
        lines.append("  entities:")
        for e in ents:
            lines.append(
                f"    slot={e.slot} type=0x{e.obj_type:02x} st={e.state} hp={e.hp} pos=({e.x},{e.y})"
            )
    return "\n".join(lines)


def build_boot_tape(character: int = CHAR_PRINCESS) -> tuple[np.ndarray, bytes, dict[str, Any]]:
    """Cold power-on -> Title -> Character Select -> first controllable 1-1 frame."""
    env = make_smb2_fast_env()
    try:
        env.reset()
        rows: list[np.ndarray] = []

        def push(btn: str, count: int) -> None:
            a = chord(btn, system="nes")
            for _ in range(count):
                env.step(a)
                rows.append(a)

        # Wait on title screen then press START
        push("-", 20)
        push("START", 4)
        push("-", 20)

        # Select desired character on Character Select screen
        for _ in range(8):
            ram = env.read_ram()
            if int(ram[ADDR_CHARACTER]) == character:
                break
            push("R", 2)
            push("-", 8)
        else:
            raise RuntimeError(f"Could not select character {character}")

        # Confirm character with A and wait for controllable 1-1 sky spawn
        push("A", 4)
        idle = chord("-", system="nes")
        for _ in range(400):
            env.step(idle)
            rows.append(idle)
            ram = env.read_ram()
            if (
                is_gameplay(ram)
                and int(ram[ADDR_PLAYER_LOCK]) == 0
                and int(ram[ADDR_JUMP_PHYSICS]) != 0
            ):
                break
        else:
            raise RuntimeError("Cold boot did not reach controllable 1-1")

        ram = env.read_ram()
        state_bytes = env.em.get_state()
        info = snap_ram(ram)
        info["frames"] = len(rows)
        return np.stack(rows).astype(np.int8), state_bytes, info
    finally:
        env.close()


def advance_area_transition(
    env: Any,
    start_state: bytes,
    *,
    max_frames: int = 400,
) -> tuple[np.ndarray, bytes, dict[str, Any]]:
    """Step idle through door/jar/vine/rocket area transitions until active gameplay."""
    if env.em.set_state(start_state) is False:
        raise RuntimeError("advance_area_transition: set_state failed")
    idle = chord("-", system="nes")
    rows: list[np.ndarray] = []
    for _ in range(max_frames):
        ram = env.read_ram()
        pstate = int(ram[ADDR_PLAYER_STATE])
        if (
            is_gameplay(ram)
            and int(ram[ADDR_AREA_INITIALIZED]) != 0
            and int(ram[ADDR_PLAYER_LOCK]) == 0
            and int(ram[ADDR_DOOR_ANIM_TIMER]) == 0
            and pstate not in (PSTATE_CLIMB_TRANS, PSTATE_DOWN_JAR, PSTATE_EXIT_JAR, PSTATE_HAWKMOUTH)
            and int(ram[ADDR_IN_ROCKET]) == 0
        ):
            break
        env.step(idle)
        rows.append(idle)
    ram = env.read_ram()
    actions = np.stack(rows).astype(np.int8) if rows else np.zeros((0, 9), dtype=np.int8)
    return actions, env.em.get_state(), snap_ram(ram)


def advance_between_stages(
    env: Any,
    start_state: bytes,
    *,
    next_char: int = CHAR_PRINCESS,
    expected_level: int | None = None,
    max_frames: int = 1800,
) -> tuple[np.ndarray, bytes, dict[str, Any]]:
    """Step from Hawkmouth entry or Warp Jar through Bonus Chance & Character Select to next stage."""
    if env.em.set_state(start_state) is False:
        raise RuntimeError("advance_between_stages: set_state failed")
    ram0 = env.read_ram()
    start_level = int(ram0[ADDR_LEVEL])
    idle = chord("-", system="nes")
    btn_a = chord("A", system="nes")
    btn_r = chord("R", system="nes")
    rows: list[np.ndarray] = []

    def step_one(a: np.ndarray) -> bytes:
        env.step(a)
        rows.append(a)
        return env.read_ram()

    saw_char_select = False
    char_confirmed = False
    frames_in_menu = 0
    bonus_press_cd = 0

    for _ in range(max_frames):
        ram = env.read_ram()
        lvl = int(ram[ADDR_LEVEL])
        mode = int(ram[ADDR_GAME_MODE])
        s100 = int(ram[ADDR_STACK100])

        # Done when we are in active gameplay on the new level!
        level_ok = (lvl == expected_level) if expected_level is not None else (lvl != start_level)
        if (
            char_confirmed
            and level_ok
            and is_gameplay(ram)
            and int(ram[ADDR_AREA_INITIALIZED]) != 0
            and int(ram[ADDR_PLAYER_LOCK]) == 0
            and int(ram[ADDR_PLAYER_STATE]) == 0
        ):
            break

        # Handle Bonus Chance if we happen to hold coins
        if mode == GMODE_BONUS_CHANCE:
            if bonus_press_cd > 0:
                bonus_press_cd -= 1
                step_one(idle)
            else:
                step_one(btn_a)
                step_one(btn_a)
                bonus_press_cd = 25
            continue

        # Detect Character Select screen:
        # After level increments (or warp finishes), Stack100 == 0x40 and GameMode == 0
        if level_ok and s100 == STACK100_MENU and mode == GMODE_INGAME and not char_confirmed:
            frames_in_menu += 1
            if frames_in_menu < 20:
                step_one(idle)
                continue
            saw_char_select = True
            if int(ram[ADDR_CHARACTER]) != next_char:
                step_one(btn_r)
                step_one(btn_r)
                for _ in range(8):
                    step_one(idle)
                continue
            # Confirm character!
            for _ in range(4):
                step_one(btn_a)
            char_confirmed = True
            continue

        # Also handle Warp screen (GameMode == 4) where level jumps directly to target world!
        if mode == GMODE_WARP:
            step_one(idle)
            continue

        step_one(idle)
    else:
        raise RuntimeError(
            f"advance_between_stages timed out after {max_frames} frames: {snap_ram(env.read_ram())}"
        )

    ram = env.read_ram()
    actions = np.stack(rows).astype(np.int8) if rows else np.zeros((0, 9), dtype=np.int8)
    return actions, env.em.get_state(), snap_ram(ram)


def eval_area(
    ram: bytes, frame: int, ctx: dict[str, Any]
) -> tuple[float, Any, bool, bool]:
    """General SMB2 area traversal / door / jar / warp / waypoint evaluator."""
    start_level: int = ctx["start_level"]
    start_area: int = ctx["start_area"]
    start_lives: int = ctx["start_lives"]
    goal_type: str = ctx.get("goal_type", "area_change")

    lvl = ram[ADDR_LEVEL]
    area = ram[ADDR_CUR_AREA]
    pstate = ram[ADDR_PLAYER_STATE]
    mode = ram[ADDR_GAME_MODE]
    lives = ram[ADDR_LIVES]
    hp = read_hp_hearts(ram)
    x = read_abs_x(ram)
    y = read_abs_y(ram)
    holding = ram[ADDR_HOLDING_ITEM]
    carried_idx = ram[ADDR_CARRIED_INDEX]
    held_type = ram[ADDR_OBJ_TYPE + carried_idx] if (holding and carried_idx < ENTITY_SLOTS) else 0
    subspace = ram[ADDR_IN_SUBSPACE_OR_JAR]
    sub_door_timer = ram[ADDR_SUBSPACE_DOOR_TIMER]
    key_used = ram[ADDR_KEY_USED]
    in_rocket = ram[ADDR_IN_ROCKET]
    riding_carpet = ram[ADDR_RIDING_CARPET]
    hawk_closing = ram[ADDR_HAWKMOUTH_CLOSING]
    crystal_hawk = ram[ADDR_CRYSTAL_HAWKMOUTH]
    invuln = ram[ADDR_INVULN]
    crouch_t = ram[ADDR_CROUCH_JUMP_TIMER]
    coins = ram[ADDR_SLOT_COINS]

    # Death / Game Over pruning
    if pstate == PSTATE_DYING or mode == GMODE_GAME_OVER or lives < start_lives or lives == 0 or hp == 0:
        return -1e9, None, False, True

    min_hp: int = ctx.get("min_hp", 1)
    if hp < min_hp:
        return -1e9, None, False, True
    max_x = ctx.get("max_x")
    if max_x is not None and x > max_x:
        return -1e9, None, False, True
    max_y = ctx.get("max_y")
    if max_y is not None and y > max_y:
        return -1e9, None, False, True

    # Optional forbidden areas (prevent looping back through entry door/jar)
    forbid_areas = ctx.get("forbid_areas", ())
    if area in forbid_areas and lvl == start_level:
        return -1e9, None, False, True

    # Optional pit / bounds pruning
    max_y = ctx.get("max_y")
    if max_y is not None and area == start_area and y > max_y:
        return -1e9, None, False, True
    min_x = ctx.get("min_x")
    if min_x is not None and area == start_area and x < min_x:
        return -1e9, None, False, True

    # --- Goal checks ---
    if goal_type == "warp":
        # Goal: Warp Zone triggered! (GameMode == 4 or World/Level jumped!)
        want_level = ctx.get("goal_level")
        hit = (
            mode == GMODE_WARP
            or (want_level is not None and lvl == want_level)
            or (want_level is None and lvl != start_level)
        )
        if hit:
            return 500000.0 + hp * 500.0 - frame * 0.5, None, True, False

    elif goal_type == "hawkmouth_clear":
        # Goal: Hawkmouth eats player or level advances (used for 4-1 with no Birdo)
        if pstate == PSTATE_HAWKMOUTH or hawk_closing != 0 or lvl != start_level:
            return 500000.0 + hp * 500.0 - frame * 0.5, None, True, False

    elif goal_type == "end_door":
        # Goal: EndOfLevelDoor entered after World Boss (Tryclyde / Wart)
        if (
            lvl != start_level
            or area != start_area
            or ram[ADDR_STACK100] in (STACK100_TRANSITION, STACK100_MENU)
            or mode == GMODE_BONUS_CHANCE
            or ram[ADDR_MILESTONE] >= 2
        ):
            return 500000.0 + hp * 500.0 - frame * 0.5, None, True, False

    elif goal_type == "area_change":
        want_area = ctx.get("goal_area")
        want_subspace = ctx.get("goal_subspace")
        req_holding = ctx.get("req_holding")
        req_held_type = ctx.get("req_held_type")
        req_key_used = ctx.get("req_key_used", False)

        ok_area = (area == want_area) if want_area is not None else (area != start_area)
        ok_sub = True if want_subspace is None else (subspace == want_subspace)
        ok_hold = True if req_holding is None else (bool(holding) == bool(req_holding))
        ok_htype = True if req_held_type is None else (held_type == req_held_type)
        ok_key = (not req_key_used) or (key_used != 0)

        if lvl == start_level and ok_area and ok_sub and ok_hold and ok_htype and ok_key:
            return 300000.0 + hp * 500.0 - frame * 0.5, None, True, False

    elif goal_type == "enter_subspace":
        if lvl == start_level and subspace == 2:
            return 300000.0 + hp * 500.0 - frame * 0.5, None, True, False

    elif goal_type == "enter_jar":
        gx = ctx.get("goal_x")
        tol_x = ctx.get("tol_x", 24)
        ok_x = True if gx is None else (abs(x - gx) <= tol_x)
        if lvl == start_level and ok_x and (pstate == PSTATE_DOWN_JAR or subspace == 1 or area != start_area):
            return 300000.0 + hp * 500.0 - frame * 0.5, None, True, False

    elif goal_type == "rocket":
        has_rocket = any(
            ram[ADDR_ENEMY_STATE + i] == 1 and ram[ADDR_OBJ_TYPE + i] == 0x38
            for i in range(ENTITY_SLOTS)
        )
        if lvl == start_level and (in_rocket != 0 or area != start_area or has_rocket):
            return 300000.0 + hp * 500.0 - frame * 0.5, None, True, False

    elif goal_type == "tile_set":
        offsets, val = ctx["goal_tile"]
        if lvl == start_level and area == start_area and any(o < len(ram) and ram[o] == val for o in offsets):
            return 300000.0 + hp * 500.0 - frame * 0.5, None, True, False

    elif goal_type == "waypoint":
        gx = ctx.get("goal_x")
        gy = ctx.get("goal_y")
        tol_x = ctx.get("tol_x", 20)
        tol_y = ctx.get("tol_y", 24)
        dir_x = ctx.get("goal_x_dir", 0)  # +1: >=, -1: <=, 0: abs
        dir_y = ctx.get("goal_y_dir", 0)  # +1: >=, -1: <=, 0: abs
        req_holding = ctx.get("req_holding")
        req_held_type = ctx.get("req_held_type")
        req_subspace = ctx.get("req_subspace")
        req_sub_door = ctx.get("req_sub_door", False)
        req_carpet = ctx.get("req_carpet", False)
        req_key_used = ctx.get("req_key_used", False)

        ok_x = True
        if gx is not None:
            ok_x = (x >= gx) if dir_x > 0 else ((x <= gx) if dir_x < 0 else (abs(x - gx) <= tol_x))
        ok_y = True
        if gy is not None:
            ok_y = (y >= gy) if dir_y > 0 else ((y <= gy) if dir_y < 0 else (abs(y - gy) <= tol_y))
        ok_hold = True if req_holding is None else (bool(holding) == bool(req_holding))
        ok_htype = True if req_held_type is None else (held_type == req_held_type)
        ok_sub = True if req_subspace is None else (subspace == req_subspace)
        ok_sdoor = (not req_sub_door) or (sub_door_timer > 0)
        ok_carp = (not req_carpet) or (riding_carpet != 0)
        ok_key = (not req_key_used) or (key_used != 0)

        if (
            lvl == start_level
            and area == start_area
            and ok_x
            and ok_y
            and ok_hold
            and ok_htype
            and ok_sub
            and ok_sdoor
            and ok_carp
            and ok_key
        ):
            return 200000.0 + hp * 500.0 - frame * 0.5, None, True, False
        if (area != start_area or lvl != start_level) and not ctx.get("allow_area_exit", False):
            return -1e9, None, False, True

    # --- Progress Shaping ---
    tx = ctx.get("target_x", ctx.get("goal_x"))
    ty = ctx.get("target_y", ctx.get("goal_y"))
    x_weight = float(ctx.get("x_weight", 6.0))
    y_weight = float(ctx.get("y_weight", 4.0))
    dir_x_bias = float(ctx.get("dir_x", 1.0))

    if tx is not None:
        prog_x = -abs(x - tx) * x_weight
    else:
        prog_x = x * x_weight * dir_x_bias

    if ty is not None:
        prog_y = -abs(y - ty) * y_weight
    else:
        prog_y = 0.0

    bonus = 0.0
    if ctx.get("bonus_holding_type") is not None and holding and held_type == ctx["bonus_holding_type"]:
        bonus += float(ctx.get("holding_bonus", 4000.0))
    elif ctx.get("bonus_holding", False) and holding:
        bonus += float(ctx.get("holding_bonus", 1500.0))

    if ctx.get("bonus_subspace_door", False):
        for i in range(ENTITY_SLOTS):
            if ram[ADDR_ENEMY_STATE + i] == 1 and ram[ADDR_OBJ_TYPE + i] == OBJ_SUBSPACE_DOOR:
                dx = ram[ADDR_OBJ_X_HI + i] * 256 + ram[ADDR_OBJ_X_LO + i]
                eyp = ram[ADDR_OBJ_Y_HI + i]
                if eyp >= 128:
                    eyp -= 256
                dy = eyp * 256 + ram[ADDR_OBJ_Y_LO + i]
                bonus += 12000.0 - (abs(x - dx) * 14.0 + abs(y - dy) * 8.0)
                break

    if ctx.get("bonus_subspace", False) and subspace == 2:
        bonus += 20000.0

    if ctx.get("bonus_key_used", False) and key_used != 0:
        bonus += 15000.0

    if ctx.get("bonus_carpet", False) and riding_carpet != 0:
        bonus += 5000.0

    if ctx.get("bonus_ride_bird", False):
        best_bd = 9999
        for i in range(ENTITY_SLOTS):
            if ram[ADDR_ENEMY_STATE + i] == 1 and ram[ADDR_OBJ_TYPE + i] in (0x0A, 0x0B, 0x0C):
                bx = ram[ADDR_OBJ_X_HI + i] * 256 + ram[ADDR_OBJ_X_LO + i]
                eyp = ram[ADDR_OBJ_Y_HI + i]
                if eyp >= 128:
                    eyp -= 256
                by = eyp * 256 + ram[ADDR_OBJ_Y_LO + i]
                if y <= by - 16 and abs(x - bx) < 40:
                    d = abs(x - bx) + abs((y + 32) - by)
                    if d < best_bd:
                        best_bd = d
        if best_bd < 9000:
            bonus += 2500.0 - best_bd * 20.0

    if ctx.get("bonus_crouch_charge", False) and crouch_t > 0:
        bonus += min(crouch_t, 60) * 15.0

    if ctx.get("bonus_crystal", False) and crystal_hawk > 0:
        bonus += 25000.0

    tile_cleared = 0
    tile_check = ctx.get("bonus_tile_cleared")
    if tile_check is not None:
        t_off, t_orig = tile_check
        if t_off < len(ram) and ram[t_off] != t_orig:
            bonus += 35000.0
            tile_cleared = 1

    # Slight penalty for collecting coins (avoids Bonus Chance delay!)
    coin_pen = -coins * 150.0 if ctx.get("avoid_coins", True) else 0.0
    hit_pen = -120.0 if invuln > 0 else 0.0

    # Horizontal pit-fall guard: prevent doomed falling states (y > 208) from
    # dominating the beam frontier over safe platform/jump states!
    pit_pen = 0.0
    if ram[ADDR_IS_HORIZONTAL] == 1 and not ctx.get("allow_low_y", False):
        if y > 224:
            pit_pen = -8000.0
        elif y > 204:
            pit_pen = -(y - 204) * 120.0

    score = (
        prog_x
        + prog_y
        + bonus
        + hp * float(ctx.get("hp_weight", 400.0))
        + coin_pen
        + hit_pen
        + pit_pen
        - frame * float(ctx.get("frame_weight", 0.3))
    )
    bx = x // int(ctx.get("bucket_x", 16))
    by = y // int(ctx.get("bucket_y", 20))
    bucket = (area, subspace, bx, by, holding, held_type if holding else 0, key_used, tile_cleared)
    return score, bucket, False, False


def eval_boss(
    ram: bytes, frame: int, ctx: dict[str, Any]
) -> tuple[float, Any, bool, bool]:
    """Evaluator for SMB2 bosses (Birdo, Tryclyde, Hawkmouth Boss, Wart) + Crystal + Exit."""
    start_level: int = ctx["start_level"]
    start_area: int = ctx["start_area"]
    start_lives: int = ctx["start_lives"]
    boss_types: tuple[int, ...] = ctx.get("boss_types", (OBJ_BIRDO,))
    start_boss_hp: int = ctx.get("start_boss_hp", 3)
    goal_mode: str = ctx.get("boss_goal", "hawkmouth")  # "hawkmouth", "boss_dead", "wart_door", "key_pickup"

    lvl = ram[ADDR_LEVEL]
    area = ram[ADDR_CUR_AREA]
    pstate = ram[ADDR_PLAYER_STATE]
    mode = ram[ADDR_GAME_MODE]
    lives = ram[ADDR_LIVES]
    hp = read_hp_hearts(ram)
    x = read_abs_x(ram)
    y = read_abs_y(ram)
    holding = ram[ADDR_HOLDING_ITEM]
    carried_idx = ram[ADDR_CARRIED_INDEX]
    held_type = ram[ADDR_OBJ_TYPE + carried_idx] if (holding and carried_idx < ENTITY_SLOTS) else 0
    crystal_hawk = ram[ADDR_CRYSTAL_HAWKMOUTH]
    hawk_closing = ram[ADDR_HAWKMOUTH_CLOSING]
    boss_beaten = ram[ADDR_BOSS_BEATEN]
    invuln = ram[ADDR_INVULN]
    milestone = ram[ADDR_MILESTONE]

    # Death / Game Over pruning
    if pstate == PSTATE_DYING or mode == GMODE_GAME_OVER or lives < start_lives or lives == 0 or hp == 0:
        return -1e9, None, False, True

    min_hp: int = ctx.get("min_hp", 1)
    if hp < min_hp:
        return -1e9, None, False, True
    max_x = ctx.get("max_x")
    if max_x is not None and x > max_x:
        return -1e9, None, False, True
    max_y = ctx.get("max_y")
    if max_y is not None and y > max_y:
        return -1e9, None, False, True

    # Locate boss, crystal, key, hawkmouth, and throwable items
    boss_slot: int | None = None
    boss_hp = 0
    boss_x = 0
    boss_y = 0
    boss_alive = False
    crystal_pos: tuple[int, int] | None = None
    key_pos: tuple[int, int] | None = None
    hawk_pos: tuple[int, int] | None = None
    nearest_ammo_dist = 9999

    ammo_types: tuple[int, ...] = ctx.get("ammo_types", (0x1E, 0x39, 0x34, 0x32, 0x33))  # Egg, MushBlock, VegWart, Veg
    for i in range(ENTITY_SLOTS):
        st = ram[ADDR_ENEMY_STATE + i]
        if st == 0:
            continue
        ot = ram[ADDR_OBJ_TYPE + i]
        ex = ram[ADDR_OBJ_X_HI + i] * 256 + ram[ADDR_OBJ_X_LO + i]
        ey = ram[ADDR_OBJ_Y_HI + i] * 256 + ram[ADDR_OBJ_Y_LO + i]
        if ot in boss_types:
            if st == 1:
                boss_slot = i
                boss_hp = ram[ADDR_ENEMY_HP + i]
                boss_x, boss_y = ex, ey
                boss_alive = True
        elif ot == OBJ_CRYSTAL and st == 1:
            crystal_pos = (ex, ey)
        elif ot == OBJ_KEY and st == 1:
            key_pos = (ex, ey)
        elif ot in (OBJ_HAWKMOUTH_LEFT, OBJ_HAWKMOUTH_RIGHT) and st == 1:
            hawk_pos = (ex, ey)
        elif ot in ammo_types and st == 1:
            d = abs(x - ex) + abs(y - ey)
            if d < nearest_ammo_dist:
                nearest_ammo_dist = d

    # --- Goal Checks ---
    if goal_mode == "hawkmouth":
        want_area = ctx.get("goal_area")
        if (
            pstate == PSTATE_HAWKMOUTH
            or hawk_closing != 0
            or lvl != start_level
            or (want_area is not None and area == want_area)
        ):
            return 500000.0 + hp * 500.0 - frame * 0.5, None, True, False
    elif goal_mode == "boss_dead":
        if (not boss_alive and frame > 20) or boss_beaten != 0 or crystal_hawk > 0:
            # Make sure boss actually spawned and died (or area changed)
            if ctx.get("boss_spawned_at_start", True) or crystal_pos is not None or key_pos is not None or boss_beaten != 0:
                return 400000.0 + hp * 500.0 - frame * 0.5, None, True, False
    elif goal_mode == "stage_clear":
        if lvl != start_level or mode == GMODE_BONUS_CHANCE or ram[ADDR_STACK100] == STACK100_MENU:
            return 600000.0 + hp * 500.0 - frame * 0.5, None, True, False
    elif goal_mode == "boss_beaten":
        gmx = ctx.get("goal_max_x")
        if (boss_beaten != 0 and (gmx is None or x <= gmx)) or lvl != start_level:
            return 500000.0 + hp * 500.0 - frame * 0.5, None, True, False
    elif goal_mode == "crystal":
        if crystal_hawk > 0:
            return 400000.0 + hp * 500.0 - frame * 0.5, None, True, False
    elif goal_mode == "key_pickup":
        if holding and held_type == OBJ_KEY:
            return 400000.0 + hp * 500.0 - frame * 0.5, None, True, False
    elif goal_mode == "wart_door":
        if milestone >= 2 or area != start_area or (boss_beaten != 0 and x >= int(ctx.get("door_x", 220))):
            return 600000.0 + hp * 500.0 - frame * 0.5, None, True, False

    # Prevent accidentally leaving boss area backwards
    if area != start_area and lvl == start_level:
        return -1e9, None, False, True

    # --- Scoring ---
    # Phase 1: Boss still alive -> damage boss!
    if boss_alive:
        dmg = max(0, start_boss_hp - boss_hp)
        score = 50000.0 + dmg * 30000.0 + hp * 800.0
        if holding and held_type in ammo_types:
            score += 4500.0
            # Face & approach boss at throwing distance & matching height!
            ideal_dist = int(ctx.get("throw_dist", 64))
            score -= abs(abs(x - boss_x) - ideal_dist) * 8.0 + abs(y - boss_y) * 6.0
            # Bonus if facing boss
            pdir = ram[ADDR_PLAYER_DIR]
            facing_boss = (pdir == 1 and boss_x >= x) or (pdir == 0 and boss_x <= x)
            if facing_boss:
                score += 600.0
        else:
            # Move toward ammo (egg/block/veggie) or Mushroom Block tiles (0x69) or safe wait zone
            if nearest_ammo_dist < 9000:
                score -= nearest_ammo_dist * 5.0
            elif ctx.get("use_mushroom_blocks", False) and len(ram) >= DECODED_LEVEL_OFFSET + 0xF0:
                best_md = 9999
                npages = min(int(ram[ADDR_NUM_PAGES]) + 1, 12)
                for p in range(npages):
                    base = DECODED_LEVEL_OFFSET + p * 0xF0
                    if base + 0xF0 > len(ram):
                        break
                    for r in range(15):
                        row_off = base + r * 16
                        for c in range(16):
                            if ram[row_off + c] == 0x69:
                                mx = p * 256 + c * 16
                                my = r * 16 - 32
                                md = abs(x - mx) + abs(y - my)
                                if md < best_md:
                                    best_md = md
                if best_md < 9000:
                    score -= best_md * 8.0
            elif ctx.get("wait_x") is not None:
                score -= abs(x - int(ctx["wait_x"])) * 3.0
        if invuln > 0:
            score -= 200.0
        score -= frame * 0.4
        bucket = (boss_hp, hp, x // 16, y // 20, holding, held_type if holding else 0)
        return score, bucket, False, False

    # Phase 2: Boss not yet spawned (need to walk right to engage) OR Boss already defeated!
    engage_x = ctx.get("engage_x")
    if engage_x is not None and x < engage_x and crystal_pos is None and crystal_hawk == 0 and boss_beaten == 0:
        score = x * 10.0 + hp * 500.0 - frame * 0.4
        return score, (99, x // 16, y // 20, 0, 0), False, False

    # Boss defeated!
    score = 200000.0 + hp * 800.0 - frame * 0.5
    if goal_mode == "stage_clear":
        if boss_beaten != 0:
            score += 120000.0 + hp * 2000.0
        bucket = (0, boss_beaten != 0, hp, x // 16, y // 20)
        return score, bucket, False, False
    if goal_mode == "wart_door":
        tx = int(ctx.get("door_x", 224))
        ty = int(ctx.get("door_y", 176))
        score += 50000.0 - abs(x - tx) * 15.0 - abs(y - ty) * 10.0
    elif goal_mode == "key_pickup" and key_pos is not None:
        score += 40000.0 - abs(x - key_pos[0]) * 15.0 - abs(y - key_pos[1]) * 15.0
    elif crystal_hawk > 0:
        # Crystal collected -> head straight into Hawkmouth!
        default_hx = (int(ram[ADDR_NUM_PAGES]) + 1) * 256 - 32
        hx, hy = hawk_pos if hawk_pos is not None else (int(ctx.get("hawk_x", default_hx)), int(ctx.get("hawk_y", 128)))
        score += 80000.0 + min(crystal_hawk, 48) * 100.0 - abs(x - hx) * 18.0 - abs(y - hy) * 10.0
    elif crystal_pos is not None:
        score += 40000.0 - abs(x - crystal_pos[0]) * 18.0 - abs(y - crystal_pos[1]) * 18.0
    elif goal_mode == "boss_beaten":
        safe_x = int(ctx.get("safe_x", 360))
        score += 40000.0 - abs(x - safe_x) * 15.0
    else:
        # Walk right toward Hawkmouth
        score += x * 6.0

    bucket = (0, crystal_hawk > 0, x // 16, y // 20, holding)
    return score, bucket, False, False


def run_segment(
    start_state: bytes,
    factory: NesFastFactory,
    *,
    ctx: dict[str, Any],
    chords: Sequence[str] = RIGHT_CHORDS,
    eval_fn: Any = eval_area,
    dedup_addrs: Sequence[int] | None = DEDUP_ADDRS_AREA,
    chunk: int = 8,
    width: int = 12,
    max_steps: int = 220,
    jobs: int = 0,
    early_check_every: int = 2,
    max_per_bucket: int = 2,
    max_wall_s: float = 30.0,
    stall_steps: int = 45,
    log_every: int = 20,
) -> SearchResult:
    """Run parallel beam_search with dedup_addrs for one SMB2 segment."""
    return beam_search(
        start_state,
        factory,
        eval_fn,
        chords,
        system="nes",
        chunk=chunk,
        width=width,
        max_steps=max_steps,
        jobs=jobs,
        user_ctx=ctx,
        early_check_every=early_check_every,
        stop_on_first=True,
        max_per_bucket=max_per_bucket,
        max_wall_s=max_wall_s,
        stall_steps=stall_steps,
        log_every=log_every,
        dedup_addrs=dedup_addrs,
    )


def save_checkpoint(
    seg_dir: Path,
    name: str,
    actions: np.ndarray,
    state_bytes: bytes,
    info: dict[str, Any],
) -> None:
    """Persist a verified segment tape + end state + metadata."""
    seg_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(seg_dir / f"{name}.npz", actions=actions.astype(np.int8))
    (seg_dir / f"{name}.state").write_bytes(state_bytes)
    (seg_dir / f"{name}.json").write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf-8"
    )


def load_checkpoint(seg_dir: Path, name: str) -> tuple[np.ndarray, bytes, dict[str, Any]]:
    """Load a previously saved segment tape + end state + metadata."""
    actions = np.load(seg_dir / f"{name}.npz")["actions"].astype(np.int8)
    state_bytes = (seg_dir / f"{name}.state").read_bytes()
    info = json.loads((seg_dir / f"{name}.json").read_text(encoding="utf-8"))
    return actions, state_bytes, info


def replay_from_power_on(
    actions: np.ndarray,
    *,
    capture_frames: Sequence[int] = (),
) -> tuple[dict[str, Any], str, dict[int, np.ndarray]]:
    """Replay an entire action tape from cold power-on (retro.State.NONE) with 0 state loads."""
    env = make_smb2_env(state=None, render_mode="rgb_array" if capture_frames else None)
    capture_set = set(capture_frames)
    captured: dict[int, np.ndarray] = {}
    try:
        env.reset()
        arr = np.asarray(actions, dtype=np.int8)
        for i in range(len(arr)):
            obs, _, _, _, _ = env.step(arr[i])
            if i in capture_set:
                captured[i] = obs.copy()
        env.data.update_ram()
        ram = env.get_ram()
        ram_sha = hashlib.sha256(ram.tobytes()).hexdigest()
        return snap_ram(ram), ram_sha, captured
    finally:
        env.close()
