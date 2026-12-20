"""Parallel fastcore beam-search solver for Metroid (NES).

Uses ``retro_harness.search.beam_search`` with ``NesFastFactory`` (the
``fceumm_fast_libretro.so`` search core) to synthesize pure 9-button NES
controller action tapes from cold power-on (0 RAM writes, 0 mid-run state
loads during final replay).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("PYGLET_HEADLESS", "1")

import numpy as np

from metroid.paths import GAME, GAME_DIR, ROMS_DIR
from metroid.ram import (
    ADDR_AREA,
    ADDR_ENGINE_MODE,
    ADDR_GAME_MODE,
    ADDR_HEALTH_HI,
    ADDR_HEALTH_LO,
    ADDR_IN_DOOR,
    ADDR_MAP_X,
    ADDR_MAP_Y,
    ADDR_MISSILES_ENABLED,
    ADDR_PAUSED,
    ADDR_SAMUS_DIR,
    ADDR_SAMUS_STATUS,
    ADDR_SAMUS_X,
    ADDR_SAMUS_Y,
    ADDR_TITLE_MODE,
    EQUIP_BOMBS,
    EQUIP_HIGH_JUMP,
    EQUIP_ICE_BEAM,
    EQUIP_LONG_BEAM,
    EQUIP_MORPH,
    EQUIP_SCREW_ATTACK,
    EQUIP_VARIA,
    EQUIP_WAVE_BEAM,
)
from retro_harness.fastcore.nes import make_nes_env
from retro_harness.search import NesFastFactory, SearchResult, beam_search, chord

# Extra verified system RAM addresses
ADDR_SCROLL_DIR = 0x0049
ADDR_MB_STATUS = 0x0098   # Mother Brain status (1=intact, 2=damaged, >=4/0=dying/dead)
ADDR_MB_HITS = 0x0099     # Mother Brain missile hit counter (0 -> 32 = defeated)
ADDR_SCROLL_Y = 0x00FC
ADDR_SCROLL_X = 0x00FD
ADDR_SAMUS_VY = 0x0308
ADDR_SAMUS_VX = 0x0309
ADDR_STATUE_STAGE = 0x0360
ADDR_ENEMY_BASE = 0x0400  # 6 enemy slots x 16 bytes ($0400..$045F)
ADDR_ENEMY_HP_OFF = 0x05  # $0405 + slot*16
ADDR_ZEBETITE_BASE = 0x0758  # 5 Zebetite slots x 8 bytes (+0 status 1=alive/3=dead, +3 hits 0..8)

# Concatenated read_ram() offsets for Cartridge WRAM ($6000-$7FFF at 0x0800..0x27FF)
WRAM_OFFSET = 0x0800 - 0x6000
OFF_ENERGY_TANKS = 0x6877 + WRAM_OFFSET  # 0x1077
OFF_EQUIPMENT = 0x6878 + WRAM_OFFSET     # 0x1078
OFF_MISSILES = 0x6879 + WRAM_OFFSET      # 0x1079
OFF_MISSILE_CAP = 0x687A + WRAM_OFFSET   # 0x107A
OFF_KRAID_STATUE = 0x687B + WRAM_OFFSET  # 0x107B (& 0x80 = Kraid defeated)
OFF_RIDLEY_STATUE = 0x687C + WRAM_OFFSET # 0x107C (& 0x80 = Ridley defeated)
OFF_GAME_BEATEN = 0x6883 + WRAM_OFFSET   # 0x1083 (> 0 after escape elevator)

# Area codes ($0074)
AREA_BRINSTAR = 0x10
AREA_NORFAIR = 0x11
AREA_KRAID = 0x12
AREA_TOURIAN = 0x13
AREA_RIDLEY = 0x14

ROM_PATH = ROMS_DIR / "Metroid.nes"

# Default dedup addresses for navigation beam search
DEFAULT_DEDUP_ADDRS: tuple[int, ...] = (
    ADDR_MAP_X,
    ADDR_MAP_Y,
    ADDR_SCROLL_DIR,
    ADDR_SCROLL_X,
    ADDR_SCROLL_Y,
    ADDR_SAMUS_X,
    ADDR_SAMUS_Y,
    ADDR_SAMUS_STATUS,
    ADDR_IN_DOOR,
    ADDR_AREA,
    0x03D0,  # projectile / bomb slot 0 status (9 = bomb)
    0x03D3,  # bomb slot 0 timer (prevents dedup while waiting for bomb detonation!)
    0x03E0,  # projectile / bomb slot 1 status
    0x03F0,  # projectile / bomb slot 2 status
    0x0600,  # door slot 0 status
    0x0601,  # door slot 0 hits
    0x0610,  # door slot 1 status
    0x0611,  # door slot 1 hits
    OFF_EQUIPMENT,
    OFF_MISSILE_CAP,
    OFF_ENERGY_TANKS,
    OFF_KRAID_STATUE,
    OFF_RIDLEY_STATUE,
)

# --- Chord palettes (NES 9-button layout) ---
LEFT_CHORDS: tuple[str, ...] = (
    "L",
    "L+A",
    "L+B/L/L/L",
    "L+A+B/L+A",
    "L+U+B/L+U/L/L",
    "A",
    "R",
    "R+A",
    "D",
    "U",
    "B/-",
    "-",
)

RIGHT_CHORDS: tuple[str, ...] = (
    "R",
    "R+A",
    "R+B/R/R/R",
    "R+A+B/R+A",
    "R+U+B/R+U/R/R",
    "A",
    "L",
    "L+A",
    "D",
    "U",
    "B/-",
    "-",
)

CLIMB_CHORDS: tuple[str, ...] = (
    "R+A",
    "L+A",
    "R/R+A/R+A/R+A/R+A/R+A/R+A/R+A",
    "L/L+A/L+A/L+A/L+A/L+A/L+A/L+A",
    "-/A/A/A/A/A/A/A",
    "A",
    "R",
    "L",
    "R+A+B/R+A",
    "L+A+B/L+A",
    "R+B/R/R",
    "L+B/L/L",
    "U+B/-",
    "U+A+B/U+A",
    "-",
)

ORANGE_CLIMB_CHORDS: tuple[str, ...] = (
    "U+B/U",
    "U+A+B/U+A",
    "U+A",
    "U+R+A+B/U+R+A",
    "U+L+A+B/U+L+A",
    "L+B/L/L",
    "R+B/R/R",
    "L+A+B/L+A",
    "R+A+B/R+A",
    "L+A",
    "R+A",
    "A",
    "L",
    "R",
    "-",
)

DESCEND_CHORDS: tuple[str, ...] = (
    "R",
    "L",
    "R+A",
    "L+A",
    "D",
    "U",
    "R+B/R/R",
    "L+B/L/L",
    "B/-",
    "-",
)

BOMB_CHORDS: tuple[str, ...] = (
    "D",
    "U",
    "B/-",
    "R",
    "L",
    "R+B/R/R",
    "L+B/L/L",
    "R+A",
    "L+A",
    "A",
    "-",
)

DOOR_MISSILE_CHORDS: tuple[str, ...] = (
    "R+B/R/R",
    "L+B/L/L",
    "R+A+B/R+A",
    "L+A+B/L+A",
    "B/-",
    "R",
    "L",
    "R+A",
    "L+A",
    "A",
    "-",
)

MB_CHORDS: tuple[str, ...] = (
    "B/B/-/-",
    "B/-",
    "L+B/L/L",
    "L+A+B/L+A",
    "R+B/R/R",
    "R+A+B/R+A",
    "L",
    "R",
    "L+A",
    "R+A",
    "A",
    "-",
)

MB_BOSS_CHORDS: tuple[str, ...] = (
    "A+B/A",
    "A+B/A/A",
    "B/-",
    "B/B/-/-",
    "L+B/L/L",
    "L+A+B/L+A",
    "R+B/R/R",
    "R+A+B/R+A",
    "A",
    "L",
    "R",
    "L+A",
    "R+A",
    "-",
)

ELEVATOR_CHORDS: tuple[str, ...] = (
    "D",
    "U",
    "R",
    "L",
    "R+A",
    "L+A",
    "-",
)

BOSS_CHORDS: tuple[str, ...] = (
    "L+B/L/L",
    "R+B/R/R",
    "L+A+B/L+A",
    "R+A+B/R+A",
    "B/-",
    "U+B/-",
    "D",
    "U",
    "L",
    "R",
    "L+A",
    "R+A",
    "A",
    "-",
)


def make_metroid_factory() -> NesFastFactory:
    """Create a picklable NesFastFactory for Metroid (NES)."""
    return NesFastFactory(rom_path=ROM_PATH)


def read_health(ram: bytes | np.ndarray) -> int:
    """Decode Samus's BCD health ($0107 hi, $0106 lo) into integer HP units.

    On the frame Samus dies, NES Metroid underflows $0107 to >= $80 (e.g. $99
    -> 998) before game_mode transitions to 4. Clamp any underflow/invalid BCD
    to 0 so beam search prunes fatal hits immediately instead of chasing 998 HP.
    """
    lo = int(ram[ADDR_HEALTH_LO])
    hi = int(ram[ADDR_HEALTH_HI])
    ones = (lo >> 4) & 0x0F
    tens = hi & 0x0F
    tanks = (hi >> 4) & 0x0F
    if hi >= 0x80 or tanks > 6 or tens > 9 or ones > 9:
        return 0
    return tanks * 100 + tens * 10 + ones


def world_x(ram: bytes | np.ndarray) -> int:
    """Continuous monotonic horizontal world coordinate across scrolling corridors.

    In NES Metroid, when scrolling right ($49 == 3) with scroll_x > 0, MapX ($50)
    already points to the right-hand screen while scroll_x is the left camera edge
    in the previous cell (MapX - 1). During door transitions ($56 != 0), MapX flips
    before SamusX wraps, so we return the entry edge of the new cell to prevent a
    255-pixel overshoot spike.
    """
    mx = int(ram[ADDR_MAP_X])
    sdir = int(ram[ADDR_SCROLL_DIR])
    if int(ram[ADDR_IN_DOOR]) != 0:
        return mx * 256 + (228 if sdir == 2 else 28)
    scx = int(ram[ADDR_SCROLL_X])
    sx = int(ram[ADDR_SAMUS_X])
    cam_cell_x = (mx - 1) if (sdir == 3 and scx > 0) else mx
    return cam_cell_x * 256 + scx + ((sx - scx) & 0xFF)


def world_y(ram: bytes | np.ndarray) -> int:
    """Continuous monotonic vertical world coordinate across scrolling shafts.

    Symmetrically, when scrolling down ($49 == 1) with scroll_y > 0, MapY ($4F)
    points to the lower screen while scroll_y is the top camera edge in (MapY - 1).
    """
    my = int(ram[ADDR_MAP_Y])
    scy = int(ram[ADDR_SCROLL_Y])
    sy = int(ram[ADDR_SAMUS_Y])
    sdir = int(ram[ADDR_SCROLL_DIR])
    cam_cell_y = (my - 1) if (sdir == 1 and scy > 0) else my
    return cam_cell_y * 240 + scy + ((sy - scy) % 240)


def snap_ram(ram: bytes | np.ndarray) -> dict[str, int]:
    """Return a compact dictionary of verified Metroid RAM + WRAM fields."""
    has_wram = len(ram) > OFF_GAME_BEATEN
    return {
        "engine": int(ram[ADDR_ENGINE_MODE]),
        "mode": int(ram[ADDR_GAME_MODE]),
        "title": int(ram[ADDR_TITLE_MODE]),
        "paused": int(ram[ADDR_PAUSED]),
        "area": int(ram[ADDR_AREA]),
        "mx": int(ram[ADDR_MAP_X]),
        "my": int(ram[ADDR_MAP_Y]),
        "sx": int(ram[ADDR_SAMUS_X]),
        "sy": int(ram[ADDR_SAMUS_Y]),
        "scx": int(ram[ADDR_SCROLL_X]),
        "scy": int(ram[ADDR_SCROLL_Y]),
        "wx": world_x(ram),
        "wy": world_y(ram),
        "st": int(ram[ADDR_SAMUS_STATUS]),
        "dir": int(ram[ADDR_SAMUS_DIR]),
        "door": int(ram[ADDR_IN_DOOR]),
        "hp": read_health(ram),
        "msel": int(ram[ADDR_MISSILES_ENABLED]),
        "tanks": int(ram[OFF_ENERGY_TANKS]) if has_wram else 0,
        "equip": int(ram[OFF_EQUIPMENT]) if has_wram else 0,
        "missiles": int(ram[OFF_MISSILES]) if has_wram else 0,
        "mcap": int(ram[OFF_MISSILE_CAP]) if has_wram else 0,
        "kraid": int(ram[OFF_KRAID_STATUE]) if has_wram else 0,
        "ridley": int(ram[OFF_RIDLEY_STATUE]) if has_wram else 0,
        "beaten": int(ram[OFF_GAME_BEATEN]) if has_wram else 0,
    }


def is_alive_playable(ram: bytes | np.ndarray) -> bool:
    """True when Samus is alive in active gameplay (mode 3, unpaused)."""
    if int(ram[ADDR_ENGINE_MODE]) != 0:
        return False
    if int(ram[ADDR_GAME_MODE]) != 3:
        return False
    if int(ram[ADDR_PAUSED]) != 0:
        return False
    return read_health(ram) > 0


def build_boot_tape() -> tuple[np.ndarray, bytes, dict[str, int]]:
    """Cold power-on boot from frame 0 to first controllable Brinstar (3,14) frame."""
    env = make_nes_env(ROM_PATH)
    try:
        idle = chord("-", system="nes")
        start = chord("START", system="nes")
        rows: list[np.ndarray] = []
        for f in range(1, 1000):
            act = start if (90 <= f < 94 or 150 <= f < 154) else idle
            env.step(act)
            rows.append(act)
            ram = env.read_ram()
            if (
                ram[ADDR_ENGINE_MODE] == 0
                and ram[ADDR_GAME_MODE] == 3
                and ram[ADDR_PAUSED] == 0
                and read_health(ram) > 0
                and ram[ADDR_MAP_X] == 3
                and ram[ADDR_MAP_Y] == 14
            ):
                break
        else:
            raise RuntimeError("Cold power-on boot did not reach Brinstar (3,14)")
        info = snap_ram(env.read_ram())
        info["frames"] = len(rows)
        return np.stack(rows).astype(np.int8), env.em.get_state(), info
    finally:
        env.close()


def settle_transitions(
    env: Any,
    start_state: bytes,
    *,
    max_frames: int = 800,
    stop_on_ending: bool = False,
) -> tuple[np.ndarray, bytes, dict[str, int]]:
    """Idle through door transitions, item fanfares (mode 9), or elevator rides."""
    if env.em.set_state(start_state) is False:
        raise RuntimeError("settle_transitions: set_state failed")
    idle = chord("-", system="nes")
    rows: list[np.ndarray] = []
    for _ in range(max_frames):
        ram = env.read_ram()
        eng = int(ram[ADDR_ENGINE_MODE])
        mode = int(ram[ADDR_GAME_MODE])
        door = int(ram[ADDR_IN_DOOR])
        st = int(ram[ADDR_SAMUS_STATUS])
        if stop_on_ending and (int(ram[OFF_GAME_BEATEN]) > 0 or mode == 7 or (eng == 1 and int(ram[ADDR_TITLE_MODE]) >= 0x1D)):
            break
        # Controllable when engine=0, mode=3, paused=0, in_door=0, and not in door/elevator/init (st != 5/9/0xFF)
        if eng == 0 and mode == 3 and int(ram[ADDR_PAUSED]) == 0 and door == 0 and st not in (5, 9, 0xFF):
            break
        env.step(idle)
        rows.append(idle)
    ram = env.read_ram()
    actions = np.stack(rows).astype(np.int8) if rows else np.zeros((0, 9), dtype=np.int8)
    return actions, env.em.get_state(), snap_ram(ram)


def set_weapon(
    env: Any,
    start_state: bytes,
    *,
    want_missiles: bool,
) -> tuple[np.ndarray, bytes, dict[str, int]]:
    """Deterministically toggle SELECT until weapon matches desired state."""
    if env.em.set_state(start_state) is False:
        raise RuntimeError("set_weapon: set_state failed")
    ram = env.read_ram()
    cur = bool(ram[ADDR_MISSILES_ENABLED])
    rows: list[np.ndarray] = []
    if cur != want_missiles and (not want_missiles or int(ram[OFF_MISSILES]) > 0):
        sel = chord("SELECT", system="nes")
        idle = chord("-", system="nes")
        for _ in range(10):
            env.step(sel)
            rows.append(sel)
            if bool(env.read_ram()[ADDR_MISSILES_ENABLED]) == want_missiles:
                break
        for _ in range(2):
            env.step(idle)
            rows.append(idle)
    actions = np.stack(rows).astype(np.int8) if rows else np.zeros((0, 9), dtype=np.int8)
    return actions, env.em.get_state(), snap_ram(env.read_ram())


def eval_nav(ram: bytes, frame: int, ctx: dict[str, Any]) -> tuple[float, Any, bool, bool]:
    """Universal Metroid navigation / pickup / door / elevator evaluator for beam_search."""
    eng = int(ram[ADDR_ENGINE_MODE])
    mode = int(ram[ADDR_GAME_MODE])
    paused = int(ram[ADDR_PAUSED])
    beaten = int(ram[OFF_GAME_BEATEN])

    # Ending / escape elevator complete!
    if ctx.get("target_game_beaten"):
        if beaten > 0 or mode == 7 or (eng == 1 and int(ram[ADDR_TITLE_MODE]) >= 0x1D):
            return 1e7 - frame, ("BEATEN",), True, False

    # Death / game over / accidental pause check
    hp = read_health(ram)
    if eng != 0 or paused != 0 or mode in (4, 6):
        return -1e9, None, False, True
    if mode not in (3, 9) and not ctx.get("allow_non_playing", False):
        # Elevator transitions may briefly enter another mode
        if not ctx.get("target_area"):
            return -1e9, None, False, True
    min_hp = int(ctx.get("min_hp", 1))
    if hp < min_hp or int(ram[ADDR_SAMUS_STATUS]) == 7:
        return -1e9, None, False, True

    mx = int(ram[ADDR_MAP_X])
    my = int(ram[ADDR_MAP_Y])
    sx = int(ram[ADDR_SAMUS_X])
    sy = int(ram[ADDR_SAMUS_Y])
    st = int(ram[ADDR_SAMUS_STATUS])
    door = int(ram[ADDR_IN_DOOR])
    area = int(ram[ADDR_AREA])
    equip = int(ram[OFF_EQUIPMENT])
    mcap = int(ram[OFF_MISSILE_CAP])
    missiles = int(ram[OFF_MISSILES])
    tanks = int(ram[OFF_ENERGY_TANKS])
    kraid = int(ram[OFF_KRAID_STATUE])
    ridley = int(ram[OFF_RIDLEY_STATUE])

    # Optional forbidden cells or bounds
    forbid = ctx.get("forbid_cells")
    if forbid and (mx, my) in forbid:
        return -1e9, None, False, True
    x_bounds = ctx.get("x_bounds")
    if x_bounds and not (x_bounds[0] <= mx <= x_bounds[1]):
        return -1e9, None, False, True
    y_bounds = ctx.get("y_bounds")
    if y_bounds and not (y_bounds[0] <= my <= y_bounds[1]):
        return -1e9, None, False, True
    if ctx.get("max_sy_prune") is not None and sy > int(ctx["max_sy_prune"]):
        return -1e9, None, False, True

    # --- Success predicates ---
    done = False
    if ctx.get("target_equip_bit") and (equip & int(ctx["target_equip_bit"])):
        done = True
    elif ctx.get("target_missile_cap_gt") is not None and mcap > int(ctx["target_missile_cap_gt"]):
        done = True
    elif ctx.get("target_tanks_gt") is not None and tanks > int(ctx["target_tanks_gt"]):
        done = True
    elif ctx.get("target_kraid_dead") and (kraid & 0x01):
        done = True
    elif ctx.get("target_ridley_dead") and (ridley & 0x02):
        done = True
    elif ctx.get("target_area") is not None and (
        area == int(ctx["target_area"])
        or (int(ctx["target_area"]) == AREA_BRINSTAR and area == 0x00)
    ):
        if not ctx.get("require_controllable", False) or (mode == 3 and door == 0 and st not in (5, 9, 0xFF)):
            done = True
    elif ctx.get("target_cell") is not None or ctx.get("target_cells") is not None:
        in_target = (
            (mx, my) == ctx["target_cell"]
            if ctx.get("target_cell") is not None
            else (mx, my) in ctx["target_cells"]
        )
        if in_target:
            ok = True
            if ctx.get("require_no_door", True) and door != 0:
                ok = False
            if ctx.get("min_sx") is not None and sx < int(ctx["min_sx"]):
                ok = False
            if ctx.get("max_sx") is not None and sx > int(ctx["max_sx"]):
                ok = False
            if ctx.get("min_sy") is not None and sy < int(ctx["min_sy"]):
                ok = False
            if ctx.get("max_sy") is not None and sy > int(ctx["max_sy"]):
                ok = False
            if ctx.get("min_wx") is not None and world_x(ram) < int(ctx["min_wx"]):
                ok = False
            if ctx.get("max_wx") is not None and world_x(ram) > int(ctx["max_wx"]):
                ok = False
            if ctx.get("min_wy") is not None and world_y(ram) < int(ctx["min_wy"]):
                ok = False
            if ctx.get("max_wy") is not None and world_y(ram) > int(ctx["max_wy"]):
                ok = False
            if ctx.get("require_status") is not None and st != int(ctx["require_status"]):
                ok = False
            if ctx.get("require_grounded") and not (st == 0 and int(ram[ADDR_SAMUS_VY]) == 0):
                ok = False
            if ok:
                done = True
    elif ctx.get("target_elevator_riding"):
        if st == 9 or (ctx.get("start_area") is not None and area != int(ctx["start_area"])):
            done = True
    elif ctx.get("target_hp_ge") is not None:
        if hp >= int(ctx["target_hp_ge"]) and door == 0:
            done = True
    elif ctx.get("target_missiles_ge") is not None:
        if missiles >= int(ctx["target_missiles_ge"]) and door == 0:
            done = True

    if done:
        hp_w = float(ctx.get("done_hp_weight", 20.0))
        return 1e6 + hp * hp_w + missiles * 5.0 - frame * 0.5, ("DONE",), True, False

    # --- Shaping score ---
    wx = world_x(ram)
    wy = world_y(ram)

    if "target_wx" in ctx:
        twx = int(ctx["target_wx"])
    elif ctx.get("target_cell") is not None:
        twx = ctx["target_cell"][0] * 256 + int(ctx.get("target_sx", 128))
    else:
        twx = wx

    if "target_wy" in ctx:
        twy = int(ctx["target_wy"])
    elif ctx.get("target_cell") is not None:
        twy = ctx["target_cell"][1] * 240 + int(ctx.get("target_sy", 120))
    else:
        twy = wy

    wx_w = float(ctx.get("weight_x", 10.0))
    wy_w = float(ctx.get("weight_y", 10.0))
    dist = abs(wx - twx) * wx_w + abs(wy - twy) * wy_w

    hp_w = float(ctx.get("hp_weight", 8.0))
    missile_w = float(ctx.get("missile_weight", 4.0))
    score = -dist + hp * hp_w + missiles * missile_w - frame * float(ctx.get("frame_penalty", 0.3))

    # Bonus for firing missiles at a red/yellow door (and permanent bonus once past the door horizontally!)
    crossed_red = False
    if ctx.get("door_hit_bonus", 0.0):
        shots_needed = int(ctx.get("door_shots", 5))
        dcell = ctx.get("door_fire_cell")
        if dcell is not None and mx != dcell[0]:
            crossed_red = True
            score += shots_needed * float(ctx["door_hit_bonus"]) + float(ctx.get("door_bonus", 0.0)) + (4000.0 if door == 0 else 1500.0)
        elif dcell is None or mx == dcell[0]:
            d_side = ctx.get("door_fire_side", "L")
            at_door_x = (sx <= 72) if d_side == "L" else (sx >= 184)
            if door != 0 or (at_door_x and abs(sy - 113) <= 28):
                spent = max(0, int(ctx.get("start_missiles", mcap)) - missiles)
                score += min(shots_needed, spent) * float(ctx["door_hit_bonus"])

    # Bonus for entering door transition (only before crossing red door, so no drop on exit!)
    if not crossed_red and door != 0 and ctx.get("door_bonus", 0.0):
        score += float(ctx["door_bonus"])

    # Optional per-cell waypoint bonuses (e.g. multi-room corridors / turns)
    cell_bonus = ctx.get("cell_bonus")
    if cell_bonus:
        score += float(cell_bonus.get((mx, my), 0.0))

    # Optional morph ball / bomb placement preference (for bombable floors & walls)
    if ctx.get("prefer_morph") and st == 3:
        score += float(ctx.get("prefer_morph"))
    bomb_active = int(ram[0x03D0] == 9 or ram[0x03E0] == 9 or ram[0x03F0] == 9)
    if ctx.get("bomb_bonus") and bomb_active:
        score += float(ctx["bomb_bonus"])

    # Optional grounded bonus (prevents mid-air jump apexes from starving platform landings in vertical shafts!)
    if ctx.get("grounded_bonus") and st == 0 and int(ram[ADDR_SAMUS_VY]) == 0:
        score += float(ctx["grounded_bonus"])

    # Optional weapon selection preference
    if ctx.get("prefer_missiles") and int(ram[ADDR_MISSILES_ENABLED]) != 0:
        score += float(ctx.get("prefer_missiles"))

    # Optional Zebetite barrier destruction shaping (5 slots at $0758 + i*8, +0 status 1=alive/3=dead, +3 hits 0..8)
    zeb_w = float(ctx.get("zebetite_bonus", 0.0))
    zeb_state = None
    if zeb_w > 0.0:
        z_hits = tuple(int(ram[0x0758 + i * 8 + 3]) for i in range(5))
        score += sum(z_hits) * zeb_w
        zeb_state = z_hits

    # Optional bonus for taking item pickup or riding elevator
    if (ctx.get("target_game_beaten") or ctx.get("target_area") is not None) and st == 9:
        score += 50000.0

    # Bucket for diversity across space + Samus state
    bx = wx // int(ctx.get("bucket_x", 16))
    by = wy // int(ctx.get("bucket_y", 16))
    if ctx.get("target_hp_ge") is not None:
        bucket = (mx, my, bx, by, hp // 5)
    elif ctx.get("target_missiles_ge") is not None:
        bucket = (mx, my, bx, by, missiles // 2)
    elif zeb_state is not None:
        bucket = (mx, my, bx, by, st, zeb_state)
    elif ctx.get("bucket_missiles") or ctx.get("door_hit_bonus"):
        bucket = (mx, my, bx, by, st, door != 0, missiles)
    elif ctx.get("bomb_bonus"):
        bucket = (mx, my, bx, by, st, bomb_active)
    else:
        bucket = (mx, my, bx, by, st, door != 0)
    return score, bucket, False, False


def eval_boss(ram: bytes, frame: int, ctx: dict[str, Any]) -> tuple[float, Any, bool, bool]:
    """Boss fight evaluator for Kraid ($687B & 0x80) and Ridley ($687C & 0x80)."""
    eng = int(ram[ADDR_ENGINE_MODE])
    mode = int(ram[ADDR_GAME_MODE])
    paused = int(ram[ADDR_PAUSED])
    if eng != 0 or paused != 0 or mode not in (3, 9):
        return -1e9, None, False, True

    hp = read_health(ram)
    if hp < int(ctx.get("min_hp", 1)) or int(ram[ADDR_SAMUS_STATUS]) == 7:
        return -1e9, None, False, True

    flag_off = int(ctx["boss_flag_off"])
    flag_mask = int(ctx.get("boss_flag_mask", 0x01))
    if int(ram[flag_off]) & flag_mask:
        missiles = int(ram[OFF_MISSILES])
        return 1e7 + hp * 40.0 + missiles * 10.0 - frame * 0.5, ("BOSS_DEAD",), True, False

    mx, my = int(ram[ADDR_MAP_X]), int(ram[ADDR_MAP_Y])
    if (mx, my) != ctx["boss_cell"] or int(ram[ADDR_IN_DOOR]) != 0:
        return -1e9, None, False, True

    boss_hp_addr = int(ctx.get("boss_hp_addr", 0x040B))
    max_boss_hp = int(ctx.get("max_boss_hp", 96))
    boss_hp = int(ram[boss_hp_addr])
    if boss_hp > max_boss_hp:
        boss_hp = 0

    sx, sy = int(ram[ADDR_SAMUS_X]), int(ram[ADDR_SAMUS_Y])
    lava_y = int(ctx.get("lava_y", 204))
    if ctx.get("prune_lava") and sy > lava_y:
        return -1e9, None, False, True
    bx, by = int(ram[0x0401]), int(ram[0x0400])
    ideal_y = int(ctx.get("ideal_y", 170))
    ideal_dist = int(ctx.get("ideal_dist", 44))
    dx = abs(sx - bx)
    dist_pen = abs(dx - ideal_dist) * float(ctx.get("boss_x_weight", 2.0)) + abs(sy - ideal_y) * 1.5
    if dx < 22:
        dist_pen += (22 - dx) * 20.0  # stay outside boss contact hitbox
    if sy > lava_y:
        dist_pen += 800.0  # avoid lava pits

    hp_w = float(ctx.get("hp_weight", 30.0))
    score = (max_boss_hp - boss_hp) * 1500.0 + hp * hp_w - dist_pen - frame * 0.5
    bucket = (boss_hp // 2, sx // 16, sy // 20, hp // 8)
    return score, bucket, False, False


def eval_mother_brain(ram: bytes, frame: int, ctx: dict[str, Any]) -> tuple[float, Any, bool, bool]:
    """Mother Brain boss evaluator using verified $0099 (hit counter 0..32) and $0098 (status)."""
    eng = int(ram[ADDR_ENGINE_MODE])
    mode = int(ram[ADDR_GAME_MODE])
    paused = int(ram[ADDR_PAUSED])
    if eng != 0 or paused != 0 or mode not in (3, 9):
        return -1e9, None, False, True

    hp = read_health(ram)
    st = int(ram[ADDR_SAMUS_STATUS])
    if hp < int(ctx.get("min_hp", 1)) or st == 7:
        return -1e9, None, False, True

    mx, my = int(ram[ADDR_MAP_X]), int(ram[ADDR_MAP_Y])
    if mx != 2 or my != 11 or int(ram[ADDR_IN_DOOR]) != 0:
        return -1e9, None, False, True

    mb_st = int(ram[ADDR_MB_STATUS])
    mb_hits = int(ram[ADDR_MB_HITS])
    missiles = int(ram[OFF_MISSILES])
    target_hits = int(ctx.get("target_mb_hits", 32))

    # Victory check: hit threshold reached OR Mother Brain exploding/dead (status >= 4 or 0 after hits)
    dead = (mb_st >= 4) or (mb_st == 0 and mb_hits >= 16)
    if (not ctx.get("require_mb_dead") and mb_hits >= target_hits) or dead:
        return 1e7 + hp * 50.0 + missiles * 30.0 - frame * 0.5, ("MB_DONE",), True, False

    sx, sy = int(ram[ADDR_SAMUS_X]), int(ram[ADDR_SAMUS_Y])
    wx = world_x(ram)
    if sx > 244 or sx < 48:
        return -1e9, None, False, True

    # Shaping: glass break (up to 6 shots before mb_hits > 0) + direct MB hits ($0099) + survival + ammo
    score = mb_hits * 1400.0 + mb_st * 600.0
    start_m = int(ctx.get("start_missiles", missiles))
    glass_shots = 0
    if mb_hits == 0:
        if sx <= 145 and sy <= 145:
            glass_shots = min(6, max(0, start_m - missiles))
            score += glass_shots * 450.0
    else:
        glass_shots = 6
        score += 6 * 450.0

    # Keep Samus near pedestal/blue platform at firing height and out of lava
    dist_pen = abs(sx - int(ctx.get("ideal_sx", 124))) * 3.0 + abs(sy - int(ctx.get("ideal_sy", 113))) * 4.0
    if sy > 155:
        dist_pen += 1200.0

    score += hp * float(ctx.get("hp_weight", 45.0)) + missiles * float(ctx.get("missile_weight", 120.0)) - dist_pen - frame * 0.4
    bucket = (mb_hits, mb_st, glass_shots, wx // 16, sy // 16, st)
    return score, bucket, False, False


def run_segment_search(
    start_state: bytes,
    factory: NesFastFactory,
    *,
    ctx: dict[str, Any],
    chords: Sequence[str] = RIGHT_CHORDS,
    eval_fn: Any = eval_nav,
    chunk: int = 6,
    width: int = 16,
    max_steps: int = 180,
    jobs: int = 2,
    early_check_every: int = 2,
    max_per_bucket: int = 2,
    stall_steps: int = 40,
    max_wall_s: float = 0.0,
    log_every: int = 25,
    dedup_addrs: Sequence[int] | None = DEFAULT_DEDUP_ADDRS,
    dedup_scope: str = "global",
) -> SearchResult:
    """Run parallel fastcore beam search for a single Metroid navigation/combat leg."""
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
        stall_steps=stall_steps,
        max_wall_s=max_wall_s,
        log_every=log_every,
        dedup_addrs=dedup_addrs,
        dedup_scope=dedup_scope,
    )


def climb_orange_column(
    env: Any,
    state_bytes: bytes,
    ctx: dict[str, Any],
) -> tuple[np.ndarray, bytes, dict[str, Any]]:
    """Pure controller-only policy to climb a vertical regenerating orange-block column.

    Aligns onto the column (e.g. ``target_sx=168`` in Kraid's x=12 shaft), shoots
    overhead blocks with ``U+B``, and times straight-up jumps with the regenerating
    block countdown table ($0500..$05F0, stride 16) until ``target_wy`` is reached.
    """
    env.em.set_state(state_bytes)
    target_sx = int(ctx.get("target_sx", 168))
    target_wy = int(ctx.get("target_wy", 5990))
    t_thr = int(ctx.get("t_thr", 5))
    j_len = int(ctx.get("j_len", 26))
    s_len = int(ctx.get("s_len", 16))
    s_mod = int(ctx.get("s_mod", 6))
    max_frames = int(ctx.get("max_frames", 4500))

    acts: list[np.ndarray] = []

    def step_c(name: str) -> bytes:
        a = chord(name)[:9]
        env.step(a)
        acts.append(a)
        return env.read_ram()

    # 1. Land grounded near target_sx
    ram = env.read_ram()
    for _ in range(80):
        r = snap_ram(ram)
        if r["st"] == 0 and ram[ADDR_SAMUS_VY] == 0:
            break
        if r["sx"] > target_sx:
            ram = step_c("L")
        elif r["sx"] < target_sx - 4:
            ram = step_c("R")
        else:
            ram = step_c("-")

    # 2. Clear initial headroom
    for f in range(24):
        ram = step_c("U+B" if f % s_mod == 0 else "U")

    # 3. Climb regenerating column until grounded at wy <= target_wy
    jump_left = 0
    shoot_left = 0
    last_wy = snap_ram(ram)["wy"]
    reached = False
    for _ in range(max_frames):
        r = snap_ram(ram)
        soon = False
        active = False
        for base in range(0x0500, 0x0600, 16):
            s = int(ram[base])
            if s in (3, 5):
                active = True
                if s == 5 or ram[base + 7] <= t_thr:
                    soon = True
        grounded = r["st"] in (0, 1, 4) and ram[ADDR_SAMUS_VY] == 0
        if grounded and r["wy"] < last_wy - 8:
            last_wy = r["wy"]
            if last_wy <= target_wy:
                reached = True
                break
            shoot_left = s_len

        if jump_left > 0:
            ram = step_c("U+A+B" if (jump_left % s_mod == 0) else "A")
            jump_left -= 1
        elif soon and grounded:
            ram = step_c("U+A+B")
            jump_left = j_len
        elif shoot_left > 0:
            ram = step_c("U+B" if (shoot_left % s_mod == 0) else "U")
            shoot_left -= 1
        elif grounded and not active:
            shoot_left = s_len
            ram = step_c("U+B")
        else:
            ram = step_c("-")

    if not reached:
        raise RuntimeError(
            f"climb_orange_column did not reach wy<={target_wy}; best={last_wy}, end={snap_ram(ram)}"
        )

    arr = np.asarray(acts, dtype=np.int8) if acts else np.zeros((0, 9), dtype=np.int8)
    return arr, env.em.get_state(), snap_ram(ram)


def open_ridley_left_door(
    env: Any,
    state_bytes: bytes,
    ctx: dict[str, Any],
) -> tuple[np.ndarray, bytes, dict[str, int]]:
    """Pure controller policy to open Ridley's 10-missile left purple door and bomb-jump through the 1-tile gap."""
    for pre_wait in (0, 20, 40, 60, 80, 100, 120):
        env.em.set_state(state_bytes)
        acts: list[np.ndarray] = []

        def step(tok: str, n: int = 1) -> None:
            a = chord(tok)[:9]
            for _ in range(n):
                env.step(a)
                acts.append(a)

        if pre_wait:
            step("-", pre_wait)
        # Walk left under the white pillar to the left door ledge
        step("L", 40)
        step("R", 6)
        step("L", 2)
        # Fire 10 missiles to unlock the purple (10-missile) door
        for _ in range(10):
            step("B", 1)
            step("-", 12)
        # Morph ball, lay a bomb to pop up into the 1-tile gap (y=112..127), and roll left into (16,29)
        step("D", 1)
        step("-", 1)
        step("B", 1)
        entered = False
        for f in range(120):
            step("L" if f >= 40 else "-", 1)
            ram = env.read_ram()
            if int(ram[ADDR_IN_DOOR]) != 0 or int(ram[ADDR_MAP_X]) != 17:
                entered = True
                break
        if not entered:
            continue

        # Settle door transition cleanly into (16,29) without walking into hazards
        for _ in range(160):
            ram = env.read_ram()
            if int(ram[ADDR_IN_DOOR]) == 0 and int(ram[ADDR_MAP_X]) == 16:
                break
            step("-", 1)

        ram = env.read_ram()
        if read_health(ram) > 0 and int(ram[ADDR_SAMUS_STATUS]) != 7 and int(ram[ADDR_MAP_X]) == 16:
            arr = np.asarray(acts, dtype=np.int8)
            return arr, env.em.get_state(), snap_ram(ram)

    raise RuntimeError(f"open_ridley_left_door failed to survive entry into (16,29): {snap_ram(env.read_ram())}")


def raise_and_cross_tourian_bridge(
    env: Any,
    state_bytes: bytes,
    ctx: dict[str, Any],
) -> tuple[np.ndarray, bytes, dict[str, int]]:
    """Pure controller policy: shoot Kraid+Ridley statues at (4,2), wait for bridge, roll across into (3,2)."""
    env.em.set_state(state_bytes)
    acts: list[np.ndarray] = []

    def step(tok: str, n: int = 1) -> None:
        a = chord(tok)[:9]
        for _ in range(n):
            env.step(a)
            acts.append(a)

    # Settle onto right ledge
    step("-", 25)
    # Jump straight up & fire beam to activate both Kraid ($687B & 0x80) and Ridley ($687C & 0x80) statues
    for _ in range(3):
        ram = env.read_ram()
        if (int(ram[OFF_KRAID_STATUE]) & 0x80) and (int(ram[OFF_RIDLEY_STATUE]) & 0x80):
            break
        for f in range(45):
            if f < 28:
                step("A+B" if f % 6 == 0 else "A", 1)
            else:
                step("-", 1)
    # Wait for the bridge blocks to finish extending across the pit
    step("-", 160)
    # Morph ball and roll left underneath the 1-tile bridge ceiling across the bridge!
    step("D", 1)
    for _ in range(180):
        step("L", 1)
        if int(env.read_ram()[ADDR_SAMUS_X]) <= 40:
            break
    # Unmorph, shoot the left blue door, and walk straight into (3,2) Tourian Elevator room!
    step("U", 3)
    step("-", 4)
    entered = False
    for f in range(120):
        step("L+B" if f % 8 == 0 else "L", 1)
        ram = env.read_ram()
        if int(ram[ADDR_IN_DOOR]) != 0 or int(ram[ADDR_MAP_X]) == 3:
            entered = True
            break
    if not entered:
        raise RuntimeError(f"raise_and_cross_tourian_bridge did not enter (3,2): {snap_ram(env.read_ram())}")
    for _ in range(160):
        ram = env.read_ram()
        if int(ram[ADDR_IN_DOOR]) == 0 and int(ram[ADDR_MAP_X]) == 3:
            break
        step("-", 1)
    ram = env.read_ram()
    return np.asarray(acts, dtype=np.int8), env.em.get_state(), snap_ram(ram)


def open_missile_door(
    env: Any,
    state_bytes: bytes,
    ctx: dict[str, Any],
) -> tuple[np.ndarray, bytes, dict[str, int]]:
    """Pure controller policy: face a blue (shots=0) or red/yellow door, fire N shots, and walk through."""
    side = str(ctx.get("side", "R")).upper()
    shots = int(ctx.get("shots", 10))
    target_mx = int(ctx["target_mx"])
    fire_gap = int(ctx.get("fire_gap", 12))
    walk_tok = "R" if side == "R" else "L"
    back_tok = "L" if side == "R" else "R"
    waits = tuple(ctx.get("pre_waits", (0, 25, 50, 75, 100, 125, 150)))

    last_ram: dict[str, int] = {}
    for pre_wait in waits:
        env.em.set_state(state_bytes)
        acts: list[np.ndarray] = []

        def step(tok: str, n: int = 1) -> None:
            a = chord(tok)[:9]
            for _ in range(n):
                env.step(a)
                acts.append(a)

        start_mx = int(env.read_ram()[ADDR_MAP_X])
        if pre_wait:
            step("-", pre_wait)
        if shots == 0:
            # Step back so arm cannon doesn't clip past a blue door bubble, face it, shoot beam!
            step(back_tok, 18)
            step(walk_tok, 4)
            step("B", 2)
            step("-", 6)
        else:
            # Walk close to the door and face it
            step(walk_tok, 14)
            step("-", 2)
            # Ensure missiles are selected
            if not bool(env.read_ram()[ADDR_MISSILES_ENABLED]):
                step("SELECT", 1)
                step("-", 2)
            # Fire required missiles, confirming each launch via missile counter decrement
            fired = 0
            for _ in range(shots * 4):
                if fired >= shots:
                    break
                m_before = int(env.read_ram()[OFF_MISSILES])
                step("B", 2)
                for _ in range(max(fire_gap, 16)):
                    step("-", 1)
                    if int(env.read_ram()[OFF_MISSILES]) < m_before:
                        fired += 1
                        step("-", 6)
                        break
        # Walk into the open door (fire an extra shot if door still closed after 40f)
        entered = False
        for f in range(180):
            if f > 0 and f % 40 == 0 and int(env.read_ram()[ADDR_IN_DOOR]) == 0:
                step("B", 2)
                step("-", 8)
            step(walk_tok, 1)
            ram = env.read_ram()
            if int(ram[ADDR_IN_DOOR]) != 0 or int(ram[ADDR_MAP_X]) != start_mx:
                entered = True
                break
        if not entered:
            last_ram = snap_ram(env.read_ram())
            continue
        # Hold walk_tok through the door transition until fully inside target_mx (door == 0)
        for _ in range(300):
            ram = env.read_ram()
            if int(ram[ADDR_IN_DOOR]) == 0 and int(ram[ADDR_MAP_X]) == target_mx:
                break
            step(walk_tok, 1)
        ram = env.read_ram()
        last_ram = snap_ram(ram)
        if int(ram[ADDR_MAP_X]) == target_mx and int(ram[ADDR_IN_DOOR]) == 0 and read_health(ram) > 0:
            return np.asarray(acts, dtype=np.int8), env.em.get_state(), last_ram

    raise RuntimeError(f"open_missile_door failed at mx={target_mx}: {last_ram}")


def enter_escape_shaft(
    env: Any,
    state_bytes: bytes,
    ctx: dict[str, Any],
) -> tuple[np.ndarray, bytes, dict[str, int]]:
    """Wait for Mother Brain explosion + Time Bomb banner, then jump-shoot left into Escape Shaft (1,11)."""
    env.em.set_state(state_bytes)
    acts: list[np.ndarray] = []

    def step(tok: str, n: int = 1) -> None:
        a = chord(tok)[:9]
        for _ in range(n):
            env.step(a)
            acts.append(a)

    # Wait for Mother Brain explosion ($0098 -> 6) and Time Bomb start ($0098 -> 0, escape door opens!)
    saw_6 = False
    for _ in range(600):
        st_mb = int(env.read_ram()[ADDR_MB_STATUS])
        if st_mb >= 6:
            saw_6 = True
        if saw_6 and st_mb == 0:
            break
        step("-", 1)
    # Walk left across the destroyed Mother Brain pedestal, shooting & hopping into the left blue door (sy=110)
    entered = False
    for f in range(300):
        tok = "L+A+B" if (f % 30 < 12) else ("L+B" if (f % 8 < 2) else "L")
        step(tok, 1)
        ram = env.read_ram()
        if int(ram[ADDR_IN_DOOR]) != 0 or int(ram[ADDR_MAP_X]) == 1:
            entered = True
            break
    if not entered:
        raise RuntimeError(f"enter_escape_shaft did not enter (1,11): {snap_ram(env.read_ram())}")
    for _ in range(300):
        ram = env.read_ram()
        if int(ram[ADDR_IN_DOOR]) == 0 and int(ram[ADDR_MAP_X]) == 1:
            break
        step("L", 1)
    ram = env.read_ram()
    return np.asarray(acts, dtype=np.int8), env.em.get_state(), snap_ram(ram)


def idle_ending_frames(
    env: Any,
    state_bytes: bytes,
    ctx: dict[str, Any],
) -> tuple[np.ndarray, bytes, dict[str, int]]:
    """Hold idle frames through the ending screen fade-in onto the visible mission-complete / credits frame."""
    env.em.set_state(state_bytes)
    n_frames = int(ctx.get("frames", 480))
    idle = chord("-")[:9]
    acts = np.zeros((n_frames, 9), dtype=np.int8)
    for i in range(n_frames):
        env.step(idle)
        acts[i] = idle
    return acts, env.em.get_state(), snap_ram(env.read_ram())


def save_checkpoint(
    seg_dir: Path,
    name: str,
    actions: np.ndarray,
    state_bytes: bytes,
    info: dict[str, Any],
) -> None:
    """Persist a verified segment action tape, end state, and RAM summary."""
    seg_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(seg_dir / f"{name}.npz", actions=actions.astype(np.int8))
    (seg_dir / f"{name}.state").write_bytes(state_bytes)
    (seg_dir / f"{name}.json").write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf-8"
    )


def load_checkpoint(seg_dir: Path, name: str) -> tuple[np.ndarray, bytes, dict[str, Any]]:
    """Load a previously saved segment checkpoint."""
    actions = np.load(seg_dir / f"{name}.npz")["actions"].astype(np.int8)
    state_bytes = (seg_dir / f"{name}.state").read_bytes()
    info = json.loads((seg_dir / f"{name}.json").read_text(encoding="utf-8"))
    return actions, state_bytes, info


def replay_from_power_on(
    actions: np.ndarray,
    *,
    capture_frames: Sequence[int] = (),
    render: bool = False,
) -> tuple[dict[str, int], str, dict[int, np.ndarray]]:
    """Replay a full action tape from cold power-on on make_nes_env with 0 state loads."""
    need_render = render or bool(capture_frames)
    env = make_nes_env(ROM_PATH, render=need_render, audio=False)
    capture_set = set(capture_frames)
    captured: dict[int, np.ndarray] = {}
    try:
        arr = np.asarray(actions, dtype=np.int8)
        for i in range(len(arr)):
            env.step(arr[i])
            if i in capture_set:
                rgb = env.render()
                if rgb is not None:
                    captured[i] = rgb.copy()
        ram = env.read_ram()
        ram_sha = hashlib.sha256(ram).hexdigest()
        return snap_ram(ram), ram_sha, captured
    finally:
        env.close()
