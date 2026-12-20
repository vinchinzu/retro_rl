"""Parallel beam-search solver for Mega Man 2 (NES) — Clean Bronze M7.

Uses ``retro_harness.search.beam_search`` with ``NesFastFactory``
(``fceumm_fast_libretro.so`` + flat ``!FNRAW01`` snapshots + ``dedup_addrs``)
to synthesize a single continuous pure 9-button NES controller tape from cold
power-on (0 RAM writes, 0 mid-run state loads) to the legitimate ending/credits.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("PYGLET_HEADLESS", "1")

import numpy as np

from mega_man_2.paths import GAME, GAME_DIR, RECORDINGS_DIR
from retro_harness.fastcore.nes import make_nes_env
from retro_harness.search import (
    NesFastFactory,
    SearchResult,
    beam_search,
    chord,
)

# ---------------------------------------------------------------------------
# Verified WRAM addresses (Mega Man II US, 0x0000-0x07FF)
# ---------------------------------------------------------------------------
ADDR_CAMERA_STATE = 0x001B     # 0 idle, 1 horiz scroll, 2 freeze/door, 0x80 vert
ADDR_CAMERA_X = 0x001F         # fine horizontal scroll
ADDR_CAMERA_SCREEN = 0x0020    # current room/screen index in stage
ADDR_CAMERA_Y = 0x0022         # fine vertical scroll
ADDR_PRG_BANK = 0x0029         # 14 in-stage gameplay, 13 pause menu
ADDR_STAGE = 0x002A            # stage select cursor (menu) / stage ID (0..13 in-stage)
ADDR_STATUS = 0x002C           # Mega Man pose SM (1 = dying)
ADDR_TILE_FEET = 0x0032        # 0 air, 1 solid, 2 ladder, 3 death/spikes, 5 conveyor
ADDR_IS_SHOOTING = 0x003D
ADDR_INVULN = 0x004B           # damage invulnerability frames
ADDR_WEAPONS = 0x009A          # bitmask unlocked weapons
ADDR_ITEMS = 0x009B            # bitmask unlocked items (1=Item1, 2=Item2, 4=Item3)
ADDR_AMMO_BASE = 0x009C        # 0x9C..0xA3 weapons (8), 0xA4..0xA6 items (3)
ADDR_AMMO_HEAT = 0x009C
ADDR_AMMO_AIR = 0x009D
ADDR_AMMO_WOOD = 0x009E
ADDR_AMMO_BUBBLE = 0x009F
ADDR_AMMO_QUICK = 0x00A0
ADDR_AMMO_FLASH = 0x00A1
ADDR_AMMO_METAL = 0x00A2
ADDR_AMMO_CRASH = 0x00A3
ADDR_AMMO_ITEM1 = 0x00A4
ADDR_AMMO_ITEM2 = 0x00A5
ADDR_AMMO_ITEM3 = 0x00A6
ADDR_E_TANKS = 0x00A7
ADDR_LIVES = 0x00A8
ADDR_WEAPON = 0x00A9           # active weapon ID (0=Buster, 1..8 weapons, 9..11 items)
ADDR_BOSS_AI = 0x00B1          # boss AI phase / room active
ADDR_BOSS_TYPE = 0x00B3
ADDR_DIFFICULTY = 0x00CB       # 0 = NORMAL, 1 = DIFFICULT

# Object slots (0 = Mega Man, 1 = Boss in boss chambers)
ADDR_OBJ_TYPE = 0x0400
ADDR_OBJ_FLAGS = 0x0420        # bit7 (0x80) = exists, bit6 (0x40) = right
ADDR_OBJ_SCREEN = 0x0440       # object screen ID (0x0440 = Mega Man screen)
ADDR_OBJ_X = 0x0460            # object screen-relative X (0x0460 = Mega Man X)
ADDR_OBJ_Y = 0x04A0            # object screen-relative Y (0x04A0 = Mega Man Y)
ADDR_PLAYER_FLAGS = 0x0420
ADDR_PLAYER_SCREEN = 0x0440
ADDR_PLAYER_X = 0x0460
ADDR_PLAYER_Y = 0x04A0
ADDR_BOSS_FLAGS = 0x0421
ADDR_BOSS_X = 0x0461
ADDR_BOSS_Y = 0x04A1

ADDR_PLAYER_HP = 0x06C0        # 0..28
ADDR_BOSS_HP = 0x06C1          # 0..28

# Stage IDs (ADDR_STAGE during play)
STAGE_HEAT = 0
STAGE_AIR = 1
STAGE_WOOD = 2
STAGE_BUBBLE = 3
STAGE_QUICK = 4
STAGE_FLASH = 5
STAGE_METAL = 6
STAGE_CRASH = 7
STAGE_WILY1 = 8
STAGE_WILY2 = 9
STAGE_WILY3 = 10
STAGE_WILY4 = 11
STAGE_WILY5 = 12
STAGE_WILY6 = 13

# Stage Select cursors (ADDR_STAGE on menu)
CURSOR_WILY = 0
CURSOR_BUBBLE = 1
CURSOR_AIR = 2
CURSOR_QUICK = 3
CURSOR_WOOD = 4
CURSOR_CRASH = 5
CURSOR_FLASH = 6
CURSOR_METAL = 7
CURSOR_HEAT = 8

# Active weapon IDs (ADDR_WEAPON = 0x00A9)
WEAP_BUSTER = 0
WEAP_HEAT = 1
WEAP_AIR = 2
WEAP_WOOD = 3
WEAP_BUBBLE = 4
WEAP_QUICK = 5
WEAP_FLASH = 6
WEAP_METAL = 7
WEAP_CRASH = 8
WEAP_ITEM1 = 9
WEAP_ITEM2 = 10
WEAP_ITEM3 = 11

# Default WRAM addresses for beam_search state deduplication
DEFAULT_DEDUP_ADDRS: tuple[int, ...] = (
    ADDR_CAMERA_STATE,
    ADDR_CAMERA_SCREEN,
    ADDR_CAMERA_X,
    ADDR_CAMERA_Y,
    ADDR_PLAYER_SCREEN,
    ADDR_PLAYER_X,
    ADDR_PLAYER_Y,
    ADDR_PLAYER_HP,
    ADDR_BOSS_HP,
    ADDR_WEAPON,
    ADDR_STATUS,
    ADDR_LIVES,
)

BOSS_DEDUP_ADDRS: tuple[int, ...] = (
    ADDR_PLAYER_X,
    ADDR_PLAYER_Y,
    ADDR_PLAYER_HP,
    ADDR_BOSS_HP,
    ADDR_BOSS_X,
    ADDR_BOSS_Y,
    ADDR_INVULN,
    ADDR_WEAPON,
    ADDR_AMMO_METAL,
    ADDR_AMMO_CRASH,
    ADDR_AMMO_BUBBLE,
    ADDR_AMMO_QUICK,
)

# ---------------------------------------------------------------------------
# NES Mega Man 2 Chord Palettes
# ---------------------------------------------------------------------------
# Note: Both A (jump) and B (shoot) require rising edges for repeat jumps/shots!
RIGHT_CHORDS: tuple[str, ...] = (
    "R",
    "R+A",
    "R+A/R+A/R/R",
    "R+B/R/R",
    "R+A+B/R+A/R+A",
    "R+U+B/R/R",
    "R+U",
    "A",
    "L",
    "L+A",
    "D",
    "-",
)

LEFT_CHORDS: tuple[str, ...] = (
    "L",
    "L+A",
    "L+A/L+A/L/L",
    "L+B/L/L",
    "L+A+B/L+A/L+A",
    "L+U+B/L/L",
    "L+U",
    "A",
    "R",
    "R+A",
    "D",
    "-",
)

LADDER_UP_CHORDS: tuple[str, ...] = (
    "U",
    "U+A",
    "U+R",
    "U+L",
    "R",
    "L",
    "R+A",
    "L+A",
    "R+B/R/R",
    "L+B/L/L",
    "R+A+B/R+A/R+A",
    "L+A+B/L+A/L+A",
    "-",
)

LADDER_DOWN_CHORDS: tuple[str, ...] = (
    "D",
    "D+R",
    "D+L",
    "R",
    "L",
    "R+A",
    "L+A",
    "R+B/R/R",
    "L+B/L/L",
    "R+D+B/R/R",
    "L+D+B/L/L",
    "-",
)

ITEM_CHORDS: tuple[str, ...] = (
    "R",
    "R+A",
    "R+B/R/R/R/R/R",
    "B/-/-/-/-/-",
    "R+A+B/R+A/R+A/R+A",
    "A",
    "L",
    "L+A",
    "L+B/L/L/L/L/L",
    "U",
    "D",
    "-",
)

BOSS_CHORDS: tuple[str, ...] = (
    "R+B/R/R",
    "L+B/L/L",
    "R+A+B/R+A/R+A",
    "L+A+B/L+A/L+A",
    "A+B/A/A",
    "B/-/-",
    "R+A",
    "L+A",
    "R",
    "L",
    "A",
    "-",
)

METAL_BOSS_CHORDS: tuple[str, ...] = (
    "R+B/R/R",
    "L+B/L/L",
    "R+U+B/R/R",
    "L+U+B/L/L",
    "R+D+B/R/R",
    "L+D+B/L/L",
    "R+A+B/R+A/R+A",
    "L+A+B/L+A/L+A",
    "U+B/-/-",
    "R+A",
    "L+A",
    "R",
    "L",
    "-",
)

ROM_PATH = GAME_DIR / "custom_integrations" / GAME / "rom.nes"
SEGMENTS_DIR = RECORDINGS_DIR / "segments"


def make_mm2_factory() -> NesFastFactory:
    """Create a picklable NesFastFactory for MegaMan2-Nes."""
    return NesFastFactory(GAME, game_dir=GAME_DIR)


def make_mm2_env(*, render: bool = False) -> Any:
    """Create a single fastcore NES env for Mega Man 2 (bit-exact with stable-retro)."""
    return make_nes_env(ROM_PATH, render=render, audio=False)


def _btn_mask(btn: str) -> tuple[np.ndarray, int]:
    row = chord(btn, system="nes")
    mask = int(sum((1 << i) for i, v in enumerate(row) if v))
    return row, mask


def snap_ram(ram: bytes | np.ndarray) -> dict[str, int]:
    """Return a compact dictionary of verified RAM fields."""
    pscr = int(ram[ADDR_PLAYER_SCREEN])
    sx = int(ram[ADDR_PLAYER_X])
    return {
        "stage": int(ram[ADDR_STAGE]),
        "scr": int(ram[ADDR_CAMERA_SCREEN]),
        "cam_x": int(ram[ADDR_CAMERA_X]),
        "cam_y": int(ram[ADDR_CAMERA_Y]),
        "cam_st": int(ram[ADDR_CAMERA_STATE]),
        "pscr": pscr,
        "sx": sx,
        "sy": int(ram[ADDR_PLAYER_Y]),
        "wx": pscr * 256 + sx,
        "hp": int(ram[ADDR_PLAYER_HP]),
        "boss_hp": int(ram[ADDR_BOSS_HP]),
        "lives": int(ram[ADDR_LIVES]),
        "weapons": int(ram[ADDR_WEAPONS]),
        "items": int(ram[ADDR_ITEMS]),
        "weap": int(ram[ADDR_WEAPON]),
        "invuln": int(ram[ADDR_INVULN]),
        "tile": int(ram[ADDR_TILE_FEET]),
        "status": int(ram[ADDR_STATUS]),
        "fl": int(ram[ADDR_PLAYER_FLAGS]),
        "b_fl": int(ram[ADDR_BOSS_FLAGS]),
        "bx": int(ram[ADDR_BOSS_X]),
        "by": int(ram[ADDR_BOSS_Y]),
        "boss_ai": int(ram[ADDR_BOSS_AI]),
        "bank": int(ram[ADDR_PRG_BANK]),
        "diff": int(ram[ADDR_DIFFICULTY]),
        "ammo_h": int(ram[ADDR_AMMO_HEAT]),
        "ammo_a": int(ram[ADDR_AMMO_AIR]),
        "ammo_w": int(ram[ADDR_AMMO_WOOD]),
        "ammo_b": int(ram[ADDR_AMMO_BUBBLE]),
        "ammo_q": int(ram[ADDR_AMMO_QUICK]),
        "ammo_f": int(ram[ADDR_AMMO_FLASH]),
        "ammo_m": int(ram[ADDR_AMMO_METAL]),
        "ammo_c": int(ram[ADDR_AMMO_CRASH]),
        "ammo_i1": int(ram[ADDR_AMMO_ITEM1]),
        "ammo_i2": int(ram[ADDR_AMMO_ITEM2]),
        "ammo_i3": int(ram[ADDR_AMMO_ITEM3]),
    }


def _step_btns(
    env: Any, rows: list[np.ndarray], btn: str, count: int
) -> None:
    row, mask = _btn_mask(btn)
    for _ in range(count):
        env.em.step_mask(mask)
        rows.append(row)


def build_boot_to_stage_select(env: Any | None = None) -> tuple[np.ndarray, bytes, dict[str, int]]:
    """Cold power-on -> NORMAL -> START -> Stage Select (cursor on Wily=0)."""
    owned = env is None
    if owned:
        env = make_mm2_env(render=False)
    try:
        env.reset()
        rows: list[np.ndarray] = []
        _step_btns(env, rows, "-", 200)
        _step_btns(env, rows, "START", 4)   # skip copyright to title (NORMAL)
        _step_btns(env, rows, "-", 30)
        _step_btns(env, rows, "START", 4)   # confirm NORMAL
        _step_btns(env, rows, "-", 160)     # beam-up -> START/PASSWORD
        _step_btns(env, rows, "START", 4)   # confirm START -> Stage Select
        _step_btns(env, rows, "-", 60)
        ram = env.read_ram()
        if int(ram[ADDR_DIFFICULTY]) != 0:
            raise RuntimeError(f"Expected NORMAL difficulty (0), got {ram[ADDR_DIFFICULTY]}")
        info = snap_ram(ram)
        info["frames"] = len(rows)
        return np.stack(rows).astype(np.int8), env.em.get_state(), info
    finally:
        if owned:
            env.close()


# Cursor navigation paths from Wily center (cursor 0) on Stage Select:
# 1 Bubble   2 Air     3 Quick
# 8 Heat     0 Wily    4 Wood
# 7 Metal    6 Flash   5 Crash
STAGE_SELECT_PATHS: dict[int, tuple[str, ...]] = {
    CURSOR_WILY: (),
    CURSOR_BUBBLE: ("UP", "LEFT"),
    CURSOR_AIR: ("UP",),
    CURSOR_QUICK: ("UP", "RIGHT"),
    CURSOR_WOOD: ("RIGHT",),
    CURSOR_CRASH: ("DOWN", "RIGHT"),
    CURSOR_FLASH: ("DOWN",),
    CURSOR_METAL: ("LEFT", "DOWN"),
    CURSOR_HEAT: ("LEFT",),
}


def select_stage_from_menu(
    env: Any,
    start_state: bytes,
    target_cursor: int,
    *,
    expected_stage: int,
) -> tuple[np.ndarray, bytes, dict[str, int]]:
    """From Stage Select (cursor on Wily=0), select a Robot Master and wait until landed."""
    env.em.set_state(start_state)
    rows: list[np.ndarray] = []
    # Navigate cursor
    for btn in STAGE_SELECT_PATHS[target_cursor]:
        _step_btns(env, rows, btn, 2)
        _step_btns(env, rows, "-", 8)
    ram = env.read_ram()
    if int(ram[ADDR_STAGE]) != target_cursor:
        raise RuntimeError(
            f"Stage select cursor mismatch: expected {target_cursor}, got {ram[ADDR_STAGE]}"
        )
    _step_btns(env, rows, "START", 4)

    # Wait until Mega Man has beamed in and is controllable
    idle_row, idle_mask = _btn_mask("-")
    landed = False
    for f in range(950):
        env.em.step_mask(idle_mask)
        rows.append(idle_row)
        ram = env.read_ram()
        if (
            int(ram[ADDR_STAGE]) == expected_stage
            and (int(ram[ADDR_PLAYER_FLAGS]) & 0x80) != 0
            and int(ram[ADDR_PLAYER_HP]) == 28
            and (f % 2 == 0)
            and is_controllable_now(env)
        ):
            landed = True
            break
    if not landed:
        raise RuntimeError(
            f"Failed to land in stage {expected_stage}: {snap_ram(env.read_ram())}"
        )
    info = snap_ram(env.read_ram())
    info["frames"] = len(rows)
    return np.stack(rows).astype(np.int8), env.em.get_state(), info


def advance_post_robot_master(
    env: Any,
    start_state: bytes,
    *,
    expect_wily_cutscene: bool = False,
    max_frames: int = 3600,
) -> tuple[np.ndarray, bytes, dict[str, int]]:
    """After Robot Master HP hits 0: wait victory fanfare -> Weapon Get -> Password -> Stage Select.

    If ``expect_wily_cutscene=True`` (after the 8th Robot Master), continues
    through the Dr. Wily Castle map cutscene until Wily Stage 1 playable start.
    """
    env.em.set_state(start_state)
    rows: list[np.ndarray] = []
    start_weapons = int(env.read_ram()[ADDR_WEAPONS])

    # Phase 1: Wait for victory fanfare + teleport up until weapons bitmask increases
    idle_row, idle_mask = _btn_mask("-")
    got_weapon = False
    for _ in range(900):
        env.em.step_mask(idle_mask)
        rows.append(idle_row)
        ram = env.read_ram()
        if int(ram[ADDR_WEAPONS]) != start_weapons:
            got_weapon = True
            break

    # Phase 2: Wait idle through Weapon Get (+ optional Item Get), probing every 30f
    # whether DOWN -> START lands cleanly on Stage Select (or Wily 1 cutscene).
    for f in range(max_frames):
        env.em.step_mask(idle_mask)
        rows.append(idle_row)
        ram = env.read_ram()
        if expect_wily_cutscene:
            if (
                int(ram[ADDR_STAGE]) == STAGE_WILY1
                and (int(ram[ADDR_PLAYER_FLAGS]) & 0x80) != 0
                and int(ram[ADDR_PLAYER_HP]) == 28
                and (f % 2 == 0)
                and is_controllable_now(env)
            ):
                info = snap_ram(env.read_ram())
                info["frames"] = len(rows)
                info["got_weapon"] = int(got_weapon)
                return np.stack(rows).astype(np.int8), env.em.get_state(), info
            # After Heat Man + Item-1, press DOWN+START once PASSWORD/STAGE SELECT appears
            if f > 300 and (f % 45) == 0:
                saved = env.em.get_state()
                tmp: list[np.ndarray] = []
                _step_btns(env, tmp, "DOWN", 2)
                _step_btns(env, tmp, "-", 10)
                _step_btns(env, tmp, "START", 4)
                _step_btns(env, tmp, "-", 90)
                r2 = env.read_ram()
                # When entering Wily cutscene, stage becomes 0 or 8 and screen changes from Weapon Get
                entered = int(r2[ADDR_STAGE]) == 0 or int(r2[ADDR_STAGE]) == STAGE_WILY1
                if entered:
                    rows.extend(tmp)
                    continue
                env.em.set_state(saved)
        else:
            if f >= 180 and (f % 30) == 0:
                saved = env.em.get_state()
                tmp = []
                _step_btns(env, tmp, "DOWN", 2)
                _step_btns(env, tmp, "-", 10)
                _step_btns(env, tmp, "START", 4)
                _step_btns(env, tmp, "-", 70)
                r2 = env.read_ram()
                if int(r2[ADDR_STAGE]) == 0:
                    st_after = env.em.get_state()
                    _, lmask = _btn_mask("LEFT")
                    env.em.step_mask(lmask)
                    env.em.step_mask(lmask)
                    for _ in range(8):
                        env.em.step_mask(idle_mask)
                    test_stage = int(env.read_ram()[ADDR_STAGE])
                    if test_stage == CURSOR_HEAT:
                        env.em.set_state(st_after)
                        rows.extend(tmp)
                        info = snap_ram(env.read_ram())
                        info["frames"] = len(rows)
                        info["got_weapon"] = int(got_weapon)
                        return np.stack(rows).astype(np.int8), st_after, info
                env.em.set_state(saved)

    raise RuntimeError(
        f"advance_post_robot_master timed out (expect_wily={expect_wily_cutscene}): {snap_ram(env.read_ram())}"
    )


def advance_wily_transition(
    env: Any,
    start_state: bytes,
    *,
    expected_next_stage: int,
    max_frames: int = 2000,
) -> tuple[np.ndarray, bytes, dict[str, int]]:
    """After Wily boss HP hits 0: wait clear fanfare + Wily map -> next Wily stage landed."""
    env.em.set_state(start_state)
    rows: list[np.ndarray] = []
    idle_row, idle_mask = _btn_mask("-")
    for f in range(max_frames):
        # Gently pulse START only after map starts so we don't accidentally pause once landed
        ram = env.read_ram()
        if (
            int(ram[ADDR_STAGE]) == expected_next_stage
            and (int(ram[ADDR_PLAYER_FLAGS]) & 0x80) != 0
            and int(ram[ADDR_PLAYER_HP]) > 0
            and int(ram[ADDR_PLAYER_Y]) >= 32
            and int(ram[ADDR_TILE_FEET]) != 0
            and is_controllable_now(env)
        ):
            _step_btns(env, rows, "-", 2)
            info = snap_ram(env.read_ram())
            info["frames"] = len(rows)
            return np.stack(rows).astype(np.int8), env.em.get_state(), info
        env.em.step_mask(idle_mask)
        rows.append(idle_row)
    raise RuntimeError(
        f"advance_wily_transition timed out waiting for stage {expected_next_stage}: {snap_ram(env.read_ram())}"
    )


def is_controllable_now(env: Any) -> bool:
    """True if Mega Man responds to controller input right now (not in scroll/door/fill)."""
    ram0 = env.read_ram()
    if int(ram0[ADDR_CAMERA_STATE]) in (2, 0x80):
        return False
    if (int(ram0[ADDR_PLAYER_FLAGS]) & 0x80) == 0:
        return False
    saved = env.em.get_state()
    _, idle_m = _btn_mask("-")
    _, test_m = _btn_mask("L+A+B")
    env.em.step_mask(idle_m)
    env.em.step_mask(idle_m)
    r_idle = env.read_ram()
    sig_idle = (
        r_idle[ADDR_PLAYER_X],
        r_idle[ADDR_PLAYER_Y],
        r_idle[ADDR_STATUS],
        r_idle[ADDR_IS_SHOOTING],
        r_idle[ADDR_PLAYER_FLAGS],
    )
    env.em.set_state(saved)
    env.em.step_mask(test_m)
    env.em.step_mask(test_m)
    r_test = env.read_ram()
    sig_test = (
        r_test[ADDR_PLAYER_X],
        r_test[ADDR_PLAYER_Y],
        r_test[ADDR_STATUS],
        r_test[ADDR_IS_SHOOTING],
        r_test[ADDR_PLAYER_FLAGS],
    )
    env.em.set_state(saved)
    return sig_idle != sig_test


def wait_scroll(
    env: Any,
    start_state: bytes,
    *,
    max_frames: int = 420,
) -> tuple[np.ndarray, bytes, dict[str, int]]:
    """Step idle through vertical scrolls, boss shutter doors, and boss HP fill-up until controllable."""
    env.em.set_state(start_state)
    rows: list[np.ndarray] = []
    idle_row, idle_mask = _btn_mask("-")
    for f in range(max_frames):
        if f > 0 and (f % 2 == 0) and is_controllable_now(env):
            break
        env.em.step_mask(idle_mask)
        rows.append(idle_row)
    arr = np.stack(rows).astype(np.int8) if rows else np.zeros((0, 9), dtype=np.int8)
    info = snap_ram(env.read_ram())
    info["frames"] = len(rows)
    return arr, env.em.get_state(), info


def advance_to_boss_active(
    env: Any,
    start_state: bytes,
    *,
    max_frames: int = 400,
    walk_right_if_idle: bool = False,
) -> tuple[np.ndarray, bytes, dict[str, int]]:
    """Wait through boss door scroll & boss HP fill-up until boss HP == 28 and controllable."""
    env.em.set_state(start_state)
    rows: list[np.ndarray] = []
    saw_boss_fill = False
    for _ in range(max_frames):
        ram = env.read_ram()
        bhp = int(ram[ADDR_BOSS_HP])
        cam_st = int(ram[ADDR_CAMERA_STATE])
        if bhp > 0:
            saw_boss_fill = True
        if saw_boss_fill and bhp == 28 and cam_st == 0:
            # Verify Mega Man is unfrozen (one frame idle then check)
            _step_btns(env, rows, "-", 4)
            info = snap_ram(env.read_ram())
            info["frames"] = len(rows)
            return np.stack(rows).astype(np.int8), env.em.get_state(), info
        btn = "R" if (walk_right_if_idle and not saw_boss_fill and cam_st == 0) else "-"
        _step_btns(env, rows, btn, 1)
    info = snap_ram(env.read_ram())
    info["frames"] = len(rows)
    return np.stack(rows).astype(np.int8), env.em.get_state(), info


def switch_weapon(
    env: Any,
    start_state: bytes,
    target_weapon: int,
) -> tuple[np.ndarray, bytes, dict[str, int]]:
    """Open pause menu, navigate to ``target_weapon`` (``0x00A9``), close menu.

    Mega Man 2 pause menu has 2 pages (Page 1: P/H/A/W/B/Q/F + E; Page 2: M/C/1/2/3).
    UP/DOWN moves the cursor (including NEXT at the top); START either switches pages
    (when on NEXT, staying in bank 13) or equips the highlighted weapon and resumes
    gameplay (bank 14). We run a tiny BFS over (DOWN, UP, START) to find the exact
    shortest menu sequence regardless of which weapons are unlocked.
    """
    env.em.set_state(start_state)
    if int(env.read_ram()[ADDR_WEAPON]) == target_weapon:
        return np.zeros((0, 9), dtype=np.int8), start_state, snap_ram(env.read_ram())

    rows: list[np.ndarray] = []
    # Open pause menu (retry if Mega Man wasn't yet accepting START, e.g. hitstun or active Item-1)
    for _ in range(15):
        _step_btns(env, rows, "START", 2)
        _step_btns(env, rows, "-", 38)
        if int(env.read_ram()[ADDR_PRG_BANK]) == 13:
            break
    if int(env.read_ram()[ADDR_PRG_BANK]) != 13:
        raise RuntimeError(f"switch_weapon failed to open pause menu: {snap_ram(env.read_ram())}")
    menu_state = env.em.get_state()

    def _test_start(st: bytes) -> tuple[int, int, bytes]:
        env.em.set_state(st)
        tmp: list[np.ndarray] = []
        _step_btns(env, tmp, "START", 2)
        _step_btns(env, tmp, "-", 38)
        r = env.read_ram()
        return int(r[ADDR_PRG_BANK]), int(r[ADDR_WEAPON]), env.em.get_state()

    from collections import deque

    def _menu_sig(r: bytes) -> bytes:
        # Cursor position & page are reflected in $0000..$0007, stack $01E0..$01F0, and $0580..$0588
        return bytes(r[0x0000:0x0008]) + bytes(r[0x01E0:0x01F0]) + bytes(r[0x0580:0x0588]) + bytes([r[ADDR_WEAPON], r[ADDR_PRG_BANK]])

    # Check if already on target weapon
    b0, w0, _ = _test_start(menu_state)
    if b0 == 14 and w0 == target_weapon:
        env.em.set_state(menu_state)
        _step_btns(env, rows, "START", 2)
        _step_btns(env, rows, "-", 38)
        info = snap_ram(env.read_ram())
        info["frames"] = len(rows)
        return np.stack(rows).astype(np.int8), env.em.get_state(), info

    env.em.set_state(menu_state)
    seen = {_menu_sig(env.read_ram())}
    q: deque[tuple[bytes, tuple[str, ...]]] = deque([(menu_state, ())])
    while q:
        cur_st, path = q.popleft()
        if len(path) >= 12:
            continue
        for btn in ("DOWN", "UP", "START"):
            env.em.set_state(cur_st)
            tmp: list[np.ndarray] = []
            _step_btns(env, tmp, btn, 2)
            _step_btns(env, tmp, "-", 28 if btn == "START" else 10)
            r = env.read_ram()
            bank = int(r[ADDR_PRG_BANK])
            weap = int(r[ADDR_WEAPON])
            if bank == 14:
                if weap == target_weapon:
                    # Replay full exact path from menu_state
                    env.em.set_state(menu_state)
                    for b in path + (btn,):
                        _step_btns(env, rows, b, 2)
                        _step_btns(env, rows, "-", 38 if b == "START" else 10)
                    if int(env.read_ram()[ADDR_WEAPON]) != target_weapon:
                        raise RuntimeError("switch_weapon replay verification failed")
                    info = snap_ram(env.read_ram())
                    info["frames"] = len(rows)
                    return np.stack(rows).astype(np.int8), env.em.get_state(), info
                # Closed menu to wrong weapon; don't expand
                continue
            nxt_st = env.em.get_state()
            sig = _menu_sig(r)
            if sig in seen:
                continue
            seen.add(sig)
            q.append((nxt_st, path + (btn,)))

    raise RuntimeError(f"switch_weapon could not find weapon {target_weapon} in pause menu")


# ---------------------------------------------------------------------------
# Beam Search Evaluators
# ---------------------------------------------------------------------------
def eval_stage(
    ram: bytes, frame: int, ctx: dict[str, Any]
) -> tuple[float, Any, bool, bool]:
    """Generic stage traversal / screen / waypoint / ladder evaluator for MM2."""
    start_stage: int = ctx["start_stage"]
    start_lives: int = ctx["start_lives"]
    allow_deaths: int = ctx.get("allow_deaths", 0)

    stage = ram[ADDR_STAGE]
    scr = ram[ADDR_CAMERA_SCREEN]
    cam_x = ram[ADDR_CAMERA_X]
    cam_st = ram[ADDR_CAMERA_STATE]
    pscr = ram[ADDR_PLAYER_SCREEN]
    sx = ram[ADDR_PLAYER_X]
    sy = ram[ADDR_PLAYER_Y]
    wx = pscr * 256 + sx
    hp = ram[ADDR_PLAYER_HP]
    boss_hp = ram[ADDR_BOSS_HP]
    lives = ram[ADDR_LIVES]
    status = ram[ADDR_STATUS]
    fl = ram[ADDR_PLAYER_FLAGS]
    tile = ram[ADDR_TILE_FEET]
    invuln = ram[ADDR_INVULN]
    bank = ram[ADDR_PRG_BANK]

    # Prune accidental pause menu
    if bank == 13:
        return -1e9, None, False, True

    # Prune stage mismatch / game over
    if stage != start_stage or lives == 0 or lives > 20:
        return -1e9, None, False, True

    # Instant death detection!
    # In MM2, pit/spike/laser death immediately clears bit7 of PLAYER_FLAGS or sets status==1 or hp==0
    deaths = max(0, start_lives - lives)
    dead_now = hp == 0 or hp > 28 or status == 1 or ((fl & 0x80) == 0 and cam_st == 0)
    if allow_deaths == 0:
        if deaths > 0 or dead_now:
            return -1e9, None, False, True
    else:
        if deaths > allow_deaths or (deaths == allow_deaths and dead_now):
            return -1e9, None, False, True

    # Optional minimum HP / ammo guards
    min_hp: int = ctx.get("min_hp", 1)
    if hp < min_hp:
        return -1e9, None, False, True

    min_ammo: dict[int, int] | None = ctx.get("min_ammo")
    if min_ammo is not None:
        for addr, req in min_ammo.items():
            if ram[addr] < req:
                return -1e9, None, False, True

    # Forbid backtracking screens & wrong-way vertical scrolls
    forbid_screens = ctx.get("forbid_screens", ())
    if scr in forbid_screens:
        return -1e9, None, False, True
    if cam_st in (2, 0x80):
        if ctx.get("forbid_vscroll_up", False) and (sy < 32 or (tile == 2 and sy >= 236) or sy >= 240):
            return -1e9, None, False, True
        if ctx.get("forbid_vscroll_down", False) and (200 < sy < 236):
            return -1e9, None, False, True
        if ctx.get("min_sx_vscroll") is not None and sx < ctx["min_sx_vscroll"]:
            return -1e9, None, False, True
        if ctx.get("max_sx_vscroll") is not None and sx > ctx["max_sx_vscroll"]:
            return -1e9, None, False, True

    # Goal checks
    goal_type: str = ctx.get("goal_type", "screen")
    hit = False
    if goal_type == "screen":
        goal_scr: int = ctx["goal_scr"]
        goal_op: str = ctx.get("goal_op", ">=")
        if goal_op == ">=":
            hit = scr >= goal_scr and cam_st == 0
        elif goal_op == "==":
            hit = scr == goal_scr and cam_st == 0
        elif goal_op == "<=":
            hit = scr <= goal_scr and cam_st == 0
        if hit and ctx.get("require_grounded", False):
            hit = tile in (1, 5)
        if hit and ctx.get("min_sx") is not None:
            hit = sx >= ctx["min_sx"]
        if hit and ctx.get("max_sx") is not None:
            hit = sx <= ctx["max_sx"]
        if hit and ctx.get("min_sy") is not None:
            hit = sy >= ctx["min_sy"]
        if hit and ctx.get("max_sy") is not None:
            hit = sy <= ctx["max_sy"]
    elif goal_type == "boss_room":
        goal_scr = ctx.get("goal_scr", 999)
        if boss_hp > 0:
            hit = True
            if ctx.get("strict_tile", False):
                hit = tile in (1, 2, 5, 7)
            if hit and ctx.get("max_sy") is not None:
                hit = sy <= ctx["max_sy"]
        elif ctx.get("stop_on_vscroll", False) and cam_st in (2, 0x80):
            hit = True
        elif scr >= goal_scr and cam_st == 0:
            if ctx.get("strict_tile", False):
                grounded = tile in (1, 2, 5, 7)
            else:
                grounded = (tile in (1, 2, 5, 7)) or (status in (0, 3, 4, 5) and sy < 192)
            hit = grounded if ctx.get("require_grounded", True) else True
            if hit and ctx.get("max_sy") is not None:
                hit = sy <= ctx["max_sy"]
            if hit and ctx.get("min_sy") is not None:
                hit = sy >= ctx["min_sy"]
    elif goal_type == "wx":
        goal_wx: int = ctx["goal_wx"]
        dir_sign: int = ctx.get("dir_sign", 1)
        hit = (wx >= goal_wx) if dir_sign > 0 else (wx <= goal_wx)
        if hit and ctx.get("require_grounded", False):
            hit = (tile in (1, 2, 5, 7)) or (status in (0, 3, 4, 5) and sy < 192)
        if hit and ctx.get("max_sy") is not None:
            hit = sy <= ctx["max_sy"]
        if hit and ctx.get("min_sy") is not None:
            hit = sy >= ctx["min_sy"]
    elif goal_type == "waypoint":
        want_scr = ctx.get("goal_scr")
        gx = ctx.get("goal_x")
        gy = ctx.get("goal_y")
        tol_x = ctx.get("tol_x", 20)
        tol_y = ctx.get("tol_y", 20)
        ok_scr = True if want_scr is None else (scr == want_scr)
        ok_x = True if gx is None else (abs(sx - gx) <= tol_x)
        ok_y = True if gy is None else (abs(sy - gy) <= tol_y)
        ok_gnd = True if not ctx.get("require_grounded", False) else (tile in (1, 5))
        ok_lad = True if not ctx.get("require_ladder", False) else (tile == 2)
        hit = ok_scr and ok_x and ok_y and ok_gnd and ok_lad and cam_st == 0

    hp_weight: float = float(ctx.get("hp_weight", 35.0))
    if hit:
        ammo_bon = 0.0
        if ctx.get("preserve_ammo_addr") is not None:
            ammo_bon = ram[ctx["preserve_ammo_addr"]] * 40.0
        return (
            250000.0 + hp * max(hp_weight, 60.0) + ammo_bon - frame * 0.2,
            None,
            True,
            False,
        )

    # Progress shaping
    scr_weight: float = float(ctx.get("scr_weight", 2500.0))
    dir_x: float = float(ctx.get("dir_x", 1.0))
    dir_y: float = float(ctx.get("dir_y", 0.0))  # -1 = go UP (lower sy), +1 = go DOWN (higher sy)
    target_x: int | None = ctx.get("target_x")
    target_y: int | None = ctx.get("target_y")
    ladder_bonus: float = float(ctx.get("ladder_bonus", 0.0))
    cam_prog = scr * 256 + cam_x

    scr_dir: float = float(ctx.get("scr_dir", 1.0))
    if ctx.get("use_wx", True):
        prog = wx * 6.0 * dir_x + scr * scr_weight * scr_dir
    else:
        prog = scr * scr_weight * scr_dir
        if target_x is not None:
            prog += -abs(sx - target_x) * 8.0
        elif dir_x != 0.0:
            prog += sx * 6.0 * dir_x

    eff_sy = 0 if (sy >= 236 and cam_st == 0) else sy
    if target_y is not None:
        prog += -abs(eff_sy - target_y) * float(ctx.get("y_weight", 8.0))
    elif dir_y != 0.0:
        # dir_y < 0 means climb UP (reward smaller sy)
        prog += (-eff_sy if dir_y < 0 else eff_sy) * abs(dir_y) * 8.0

    # Extra camera progress nudge for horizontal scrolling
    if ctx.get("use_cam_prog", False):
        prog += cam_prog * 4.0 * dir_x

    if ladder_bonus != 0.0 and tile == 2:
        prog += ladder_bonus

    ammo_score = 0.0
    if ctx.get("preserve_ammo_addr") is not None:
        ammo_score = ram[ctx["preserve_ammo_addr"]] * float(ctx.get("ammo_weight", 25.0))

    pit_pen = -500.0 if (sy > 218 and dir_y < 0) else 0.0
    hit_pen = -80.0 if invuln > 0 else 0.0

    score = (
        prog
        + hp * hp_weight
        + ammo_score
        + pit_pen
        + hit_pen
        - deaths * 20000.0
        - frame * 0.1
    )
    bucket = (scr, sx // 16, sy // 16, 1 if tile == 2 else 0, hp // 8)
    return score, bucket, False, False


def eval_boss(
    ram: bytes, frame: int, ctx: dict[str, Any]
) -> tuple[float, Any, bool, bool]:
    """Generic boss fight evaluator for Mega Man 2 (Robot Masters + Wily bosses)."""
    start_stage: int = ctx["start_stage"]
    start_lives: int = ctx["start_lives"]
    start_boss_hp: int = ctx.get("start_boss_hp", 28)

    stage = ram[ADDR_STAGE]
    scr = ram[ADDR_CAMERA_SCREEN]
    sx = ram[ADDR_PLAYER_X]
    sy = ram[ADDR_PLAYER_Y]
    hp = ram[ADDR_PLAYER_HP]
    boss_hp = ram[ADDR_BOSS_HP]
    lives = ram[ADDR_LIVES]
    status = ram[ADDR_STATUS]
    fl = ram[ADDR_PLAYER_FLAGS]
    invuln = ram[ADDR_INVULN]
    bank = ram[ADDR_PRG_BANK]
    bx = ram[ADDR_BOSS_X]
    by = ram[ADDR_BOSS_Y]

    if bank == 13:
        return -1e9, None, False, True

    # Victory check FIRST (boss_hp hits goal_boss_hp while Mega Man is still alive!)
    goal_boss_hp: int = int(ctx.get("goal_boss_hp", 0))
    alive = 0 < hp <= 28 and lives >= start_lives and status != 1
    if boss_hp <= goal_boss_hp and alive and stage == start_stage:
        ammo_bon = 0.0
        if ctx.get("preserve_ammo_addr") is not None:
            ammo_bon = ram[ctx["preserve_ammo_addr"]] * 80.0
        return 400000.0 + hp * 200.0 + ammo_bon - frame * 0.5, None, True, False

    # Death / game over / wrong stage prune
    if (
        stage != start_stage
        or lives < start_lives
        or hp == 0
        or hp > 28
        or status == 1
        or (fl & 0x80) == 0
    ):
        return -1e9, None, False, True

    min_hp: int = ctx.get("min_hp", 1)
    if hp < min_hp:
        return -1e9, None, False, True

    # Optional ammo preservation guard (critical for Boobeam Trap Crash Bomber & Wily 5/6 Bubble Lead!)
    min_ammo: dict[int, int] | None = ctx.get("min_ammo")
    if min_ammo is not None:
        for addr, req in min_ammo.items():
            if ram[addr] < req:
                return -1e9, None, False, True

    # Damage dealt to boss is dominant!
    dmg = max(0, start_boss_hp - boss_hp)
    # Keep Mega Man away from screen corners / boss collision
    dist_pen = 0.0
    if 16 <= bx <= 240:
        ideal_dist = int(ctx.get("ideal_boss_dist", 80))
        d = abs(sx - bx)
        if d < 28:
            dist_pen -= (28 - d) * 15.0
        else:
            dist_pen -= abs(d - ideal_dist) * 1.0
    if sx < 28:
        dist_pen -= (28 - sx) * 6.0
    elif sx > 228:
        dist_pen -= (sx - 228) * 6.0

    ammo_score = 0.0
    if ctx.get("preserve_ammo_addr") is not None:
        ammo_score = ram[ctx["preserve_ammo_addr"]] * float(ctx.get("ammo_weight", 40.0))

    # Optional target position (e.g., Boobeam Trap turret targeting)
    pos_score = 0.0
    if ctx.get("target_x") is not None:
        pos_score -= abs(sx - ctx["target_x"]) * 6.0
    if ctx.get("target_y") is not None:
        pos_score -= abs(sy - ctx["target_y"]) * 6.0

    hp_weight: float = float(ctx.get("hp_weight", 60.0))
    score = (
        50000.0
        + dmg * 4500.0
        + hp * hp_weight
        + ammo_score
        + dist_pen
        + pos_score
        - (120.0 if invuln > 0 else 0.0)
        - frame * 0.3
    )
    bucket = (boss_hp, sx // 24, sy // 28, hp // 6)
    return score, bucket, False, False


def eval_boobeam(
    ram: bytes, frame: int, ctx: dict[str, Any]
) -> tuple[float, Any, bool, bool]:
    """Precision evaluator for Wily 4 Boobeam Trap (exact Crash Bomber budgeting)."""
    start_stage: int = ctx["start_stage"]
    start_lives: int = ctx["start_lives"]
    stage = ram[ADDR_STAGE]
    sx = ram[ADDR_PLAYER_X]
    sy = ram[ADDR_PLAYER_Y]
    hp = ram[ADDR_PLAYER_HP]
    boss_hp = ram[ADDR_BOSS_HP]
    lives = ram[ADDR_LIVES]
    status = ram[ADDR_STATUS]
    fl = ram[ADDR_PLAYER_FLAGS]
    invuln = ram[ADDR_INVULN]
    bank = ram[ADDR_PRG_BANK]
    ammo_c = ram[ADDR_AMMO_CRASH]

    if bank == 13:
        return -1e9, None, False, True

    alive = 0 < hp <= 28 and lives >= start_lives and status != 1 and (fl & 0x80) != 0
    if not alive or stage != start_stage:
        return -1e9, None, False, True

    min_hp: int = ctx.get("min_hp", 1)
    if hp < min_hp:
        return -1e9, None, False, True

    if ctx.get("max_sy") is not None and sy > ctx["max_sy"]:
        return -1e9, None, False, True

    min_c: int = ctx.get("min_crash_ammo", 0)
    if ammo_c < min_c:
        return -1e9, None, False, True

    min_ammo: dict[int, int] | None = ctx.get("min_ammo")
    if min_ammo is not None:
        for addr, req in min_ammo.items():
            if ram[addr] < req:
                return -1e9, None, False, True

    target_slot: int | None = ctx.get("target_slot")
    hit = False
    if target_slot is not None:
        slot_dead = (ram[ADDR_OBJ_FLAGS + target_slot] & 0x80) == 0
        if slot_dead or (ctx.get("is_final", False) and boss_hp == 0):
            ok_gnd = (not ctx.get("require_grounded", False)) or (ram[ADDR_TILE_FEET] in (1, 5))
            ok_blast = (not ctx.get("require_blast_done", False)) or ((ram[ADDR_OBJ_FLAGS + 2] & 0x80) == 0)
            if ok_gnd and ok_blast:
                hit = True
    else:
        gx = ctx["goal_x"]
        gy = ctx["goal_y"]
        tol_x = ctx.get("tol_x", 18)
        tol_y = ctx.get("tol_y", 22)
        ok_gnd = (not ctx.get("require_grounded", False)) or (ram[ADDR_TILE_FEET] in (1, 5))
        if abs(sx - gx) <= tol_x and abs(sy - gy) <= tol_y and ok_gnd:
            hit = True

    if hit:
        i1_bon = ram[ADDR_AMMO_ITEM1] * 80.0
        return 400000.0 + hp * 400.0 + ammo_c * 300.0 + i1_bon - frame * 0.5, None, True, False

    tx: int = ctx.get("target_x", ctx.get("goal_x", 128))
    ty: int = ctx.get("target_y", ctx.get("goal_y", 128))
    pos_score = -abs(sx - tx) * float(ctx.get("x_weight", 12.0)) - abs(sy - ty) * float(ctx.get("y_weight", 12.0))

    # Reward having fired the 1 allowed Crash Bomber shot (and reward active bomb proximity to target!)
    shot_bon = 0.0
    if target_slot is not None:
        start_c: int = ctx["start_crash_ammo"]
        if ammo_c == start_c - 4:
            shot_bon += 1200.0
            slot_x = ram[ADDR_OBJ_X + target_slot]
            slot_y = ram[ADDR_OBJ_Y + target_slot]
            # Check player projectile slots 2..8 for Crash Bomber close to target
            best_d = 999
            for pslot in range(2, 9):
                if ram[ADDR_OBJ_FLAGS + pslot] & 0x80:
                    d = abs(ram[ADDR_OBJ_X + pslot] - slot_x) + abs(ram[ADDR_OBJ_Y + pslot] - slot_y)
                    if d < best_d:
                        best_d = d
            if best_d < 999:
                shot_bon += max(0.0, 2200.0 - best_d * 18.0)

    item1_active = 0
    if target_slot is None:
        for pslot in range(2, 7):
            if (ram[ADDR_OBJ_FLAGS + pslot] & 0x80) and ram[ADDR_OBJ_TYPE + pslot] == 56:
                item1_active += 1
        if item1_active > 0:
            shot_bon += 800.0 * min(item1_active, 2)

    i1_score = ram[ADDR_AMMO_ITEM1] * float(ctx.get("i1_weight", 40.0))
    hp_weight = float(ctx.get("hp_weight", 120.0))
    score = (
        50000.0
        + pos_score
        + shot_bon
        + hp * hp_weight
        + i1_score
        - (200.0 if invuln > 0 else 0.0)
        - frame * 0.2
    )
    fired_flag = (
        (1 if ammo_c < ctx["start_crash_ammo"] else 0)
        if target_slot is not None
        else item1_active
    )
    bucket = (fired_flag, sx // 20, sy // 20, hp // 4)
    return score, bucket, False, False


def eval_wily5_pod(
    ram: bytes, frame: int, ctx: dict[str, Any]
) -> tuple[float, Any, bool, bool]:
    """Navigate Wily 5 teleporter hub (scr=24) into a specific pod (pod_x, pod_y)."""
    stage = ram[ADDR_STAGE]
    scr = ram[ADDR_CAMERA_SCREEN]
    sx = ram[ADDR_PLAYER_X]
    sy = ram[ADDR_PLAYER_Y]
    hp = ram[ADDR_PLAYER_HP]
    lives = ram[ADDR_LIVES]
    status = ram[ADDR_STATUS]
    fl = ram[ADDR_PLAYER_FLAGS]
    bank = ram[ADDR_PRG_BANK]

    if bank == 13 or stage != STAGE_WILY5 or lives < ctx["start_lives"] or hp == 0 or status == 1:
        return -1e9, None, False, True

    px: int = ctx["pod_x"]
    py: int = ctx["pod_y"]
    tol_x: int = ctx.get("tol_x", 22)
    tol_y: int = ctx.get("tol_y", 26)

    # status == 11 means Mega Man entered a teleporter pod and is beaming out!
    if status == 11 or scr not in (24, 40):
        if abs(sx - px) <= tol_x and abs(sy - py) <= tol_y:
            return 300000.0 - frame * 0.5, None, True, False
        # Accidentally touched a DIFFERENT teleporter pod -> prune!
        return -1e9, None, False, True

    if (fl & 0x80) == 0:
        return -1e9, None, False, True

    # Shaping: reward climbing up to target Y and approaching target X
    score = 50000.0 - abs(sx - px) * 10.0 - abs(sy - py) * 14.0 - frame * 0.2
    bucket = (sx // 16, sy // 16)
    return score, bucket, False, False


def advance_wily5_return_to_hub(
    env: Any,
    start_state: bytes,
    *,
    max_frames: int = 900,
) -> tuple[np.ndarray, bytes, dict[str, int]]:
    """After a Wily 5 Robot Master refight hits boss_hp==0: wait & grab health orb -> return to hub scr=24."""
    env.em.set_state(start_state)
    rows: list[np.ndarray] = []
    # Wait ~120f for explosion + large health capsule to spawn, then sweep toward center to pick it up if present,
    # then wait until back in hub scr=24 and controllable.
    for f in range(max_frames):
        ram = env.read_ram()
        scr = int(ram[ADDR_CAMERA_SCREEN])
        if (
            int(ram[ADDR_STAGE]) == STAGE_WILY5
            and scr in (24, 40)
            and int(ram[ADDR_STATUS]) != 11
            and (int(ram[ADDR_PLAYER_FLAGS]) & 0x80) != 0
            and int(ram[ADDR_PLAYER_HP]) > 0
            and (f % 2 == 0)
            and is_controllable_now(env)
        ):
            info = snap_ram(env.read_ram())
            info["frames"] = len(rows)
            return np.stack(rows).astype(np.int8), env.em.get_state(), info
        # In Wily 5 refights, Mega Man MUST touch the dropped Large Health Capsule to teleport back to scr=24!
        btn = "-"
        if scr == 25 and f >= 40 and int(ram[ADDR_STATUS]) != 11 and (int(ram[ADDR_PLAYER_FLAGS]) & 0x80):
            mmx = int(ram[ADDR_PLAYER_X])
            cap_x = None
            for i in range(16, 32):
                if ram[ADDR_OBJ_FLAGS + i] & 0x80:
                    cap_x = int(ram[ADDR_OBJ_X + i])
                    break
            if cap_x is None and (ram[ADDR_BOSS_FLAGS] & 0x80):
                cap_x = int(ram[ADDR_BOSS_X])
            if cap_x is None:
                # Sweep back and forth across arena center to catch any capsule
                cap_x = 200 if ((f // 90) % 2 == 0) else 56
            if cap_x > mmx + 4:
                btn = "R"
            elif cap_x < mmx - 4:
                btn = "L"
        _step_btns(env, rows, btn, 1)
    raise RuntimeError(f"advance_wily5_return_to_hub timed out: {snap_ram(env.read_ram())}")


def run_segment(
    start_state: bytes,
    factory: NesFastFactory,
    *,
    ctx: dict[str, Any],
    chords: Sequence[str] = RIGHT_CHORDS,
    eval_fn: Any = eval_stage,
    chunk: int = 8,
    width: int = 16,
    max_steps: int = 180,
    jobs: int = 2,
    early_check_every: int = 2,
    max_per_bucket: int = 2,
    log_every: int = 20,
    dedup_addrs: Sequence[int] | None = DEFAULT_DEDUP_ADDRS,
    dedup_scope: str = "global",
    stall_steps: int = 0,
    max_wall_s: float = 0.0,
) -> SearchResult:
    """Run parallel beam_search with dedup_addrs for one Mega Man 2 segment."""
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
        log_every=log_every,
        dedup_addrs=dedup_addrs,
        dedup_scope=dedup_scope,
        stall_steps=stall_steps,
        max_wall_s=max_wall_s,
    )


def save_checkpoint(
    name: str,
    actions: np.ndarray,
    state_bytes: bytes,
    info: dict[str, Any],
    *,
    seg_dir: Path = SEGMENTS_DIR,
) -> None:
    """Persist a verified segment tape + end state + metadata."""
    seg_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(seg_dir / f"{name}.npz", actions=actions.astype(np.int8))
    (seg_dir / f"{name}.state").write_bytes(state_bytes)
    (seg_dir / f"{name}.json").write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf-8"
    )


def load_checkpoint(
    name: str, *, seg_dir: Path = SEGMENTS_DIR
) -> tuple[np.ndarray, bytes, dict[str, int]]:
    """Load a previously saved segment tape + end state + metadata."""
    actions = np.load(seg_dir / f"{name}.npz")["actions"].astype(np.int8)
    state_bytes = (seg_dir / f"{name}.state").read_bytes()
    info = json.loads((seg_dir / f"{name}.json").read_text(encoding="utf-8"))
    return actions, state_bytes, info


def has_checkpoint(name: str, *, seg_dir: Path = SEGMENTS_DIR) -> bool:
    return (seg_dir / f"{name}.npz").is_file() and (seg_dir / f"{name}.state").is_file()


def replay_power_on(
    actions: np.ndarray,
    *,
    capture_frames: Sequence[int] = (),
) -> tuple[dict[str, int], str, dict[int, np.ndarray]]:
    """Replay a full action tape from cold power-on on fastcore (0 state loads)."""
    need_render = bool(capture_frames)
    env = make_mm2_env(render=need_render)
    capture_set = set(capture_frames)
    captured: dict[int, np.ndarray] = {}
    try:
        env.reset()
        arr = np.ascontiguousarray(actions, dtype=np.int8)
        masks = ((arr != 0) << np.arange(arr.shape[1])).sum(1)
        if not need_render:
            env.em.run_masks(masks, len(arr))
        else:
            for i, m in enumerate(masks.tolist()):
                env.em.step_mask(m)
                if i in capture_set:
                    captured[i] = env.render().copy()
        ram = env.read_ram()
        ram_sha = hashlib.sha256(ram).hexdigest()
        return snap_ram(ram), ram_sha, captured
    finally:
        env.close()
