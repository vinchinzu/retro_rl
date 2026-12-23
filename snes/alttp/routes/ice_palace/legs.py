"""Ice Palace (Crystal 5 — Big Key + Blue Mail + Kholdstare) Clean NMG skills.

Clears Ice Palace from ``IN 0x000E`` through Big Key (``$F366 & 0x0040``),
Blue Mail (``$F35B >= 1``), Kholdstare (``0x00DE``), Heart Container, and
Crystal 5 (``$F37A & 0x04``) to Dark World Overworld ``0x75`` strictly via
SNES-12 inputs and read-only WRAM inspection (zero RAM writes, zero state
loads in replay, zero deaths, No Major Glitches, no Cane of Somaria required).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from alttp.dungeon.tilemap import read_room_tiles
from alttp.primitives import active_sprites
from alttp.routes.runtime import ControllerSession, make_alttp_env
from alttp.splice.assemble import guard_clean_replay, read_ram_summary

from .boss import (
    leg_15_be_switch_to_8e,
    leg_16_8e_loop_to_de,
    play_leg_17_kholdstare_to_ow75,
)
from .runner import (
    CRYSTAL_5_MASK,
    DEFAULT_JOBS,
    ICE_BIG_KEY_MASK,
    ITEM_BOMBS,
    ITEM_BOOMERANG,
    ITEM_FIRE_ROD,
    ITEM_HAMMER,
    ITEM_HOOKSHOT,
    RECORDING_DIR,
    START_STATE,
    _Runner,
    _commit_runner,
    _dir_chord,
    _steer_xy,
    _u16,
    ensure_dev_start_state,
    load_state_file,
    save_state_file,
)


def _leg_01_0e_to_1e(r: _Runner) -> str:
    """0x000E Entrance: melt Freezor, west ice room Blue Bari key, unlock stairs to 0x001E."""
    r.equip(ITEM_FIRE_ROD)
    r.walk_direct(7544, 344)
    r.walk_direct(7528, 344)
    for _ in range(4):
        r.step("U", 2)
        r.step("Y", 2)
        r.step("-", 26)
        if not [s for s in active_sprites(r.env) if int(s.sprite_type) == 0xA1]:
            break
    r.step("-", 20)
    r.walk_direct(7544, 412)
    r.walk_direct(7472, 412)
    r.walk_direct(7472, 376)
    for _ in range(180):
        if r.xy()[0] < 7330 and int(r.wram()[0x11]) == 0:
            break
        r.step("L")
    if not r.kill_sprites((0x24,), stop_when=lambda: int(r.wram()[0xF36F]) >= 1, max_f=550):
        raise TimeoutError("0x000E: failed to obtain Blue Bari small key")
    r.walk_direct(7288, 336, max_f=240, tol=4)
    if not r.wait_room(0x001E, "U", max_f=420, align_x=7288):
        raise TimeoutError(f"0x000E: failed to descend stairs to 0x001E (rm=0x{r.room():04X} xy={r.xy()} k={int(r.wram()[0xF36F])} hp={r.hp()})")
    return "freezor_key_0e_to_1e"


def _leg_02_1e_to_3e(r: _Runner) -> str:
    """0x001E B1: SW switch -> SE block -> 0x002E bounce -> 0x001F SW pot switch -> NE bomb drop to 0x003E."""
    # SW floor switch at (6,56) -> (7220, 956)
    r.walk_direct(7288, 956)
    r.walk_direct(7220, 956)
    r.step("-", 20)
    r.walk_direct(7288, 956)
    r.walk_direct(7288, 896)
    for _ in range(180):
        if r.xy()[0] > 7460 and int(r.wram()[0x11]) == 0:
            break
        r.step("R")
    # SE push block RIGHT -> 0x002E bounce -> push block UP -> step on (52,48) -> 0x001F SW
    r.walk_direct(7528, 896)
    r.step("R", 50)
    r.walk_direct(7544, 896)
    if not r.wait_room(0x002E, "D"):
        raise TimeoutError("0x001E: bounce south to 0x002E failed")
    if not r.wait_room(0x001E, "U"):
        raise TimeoutError("0x002E: return north to 0x001E failed")
    r.walk_direct(7544, 912)
    r.step("U", 60)
    r.walk_direct(7544, 888, tol=1)
    r.equip(ITEM_HOOKSHOT)
    if not r.wait_room(0x001F, "R"):
        raise TimeoutError("0x001E: east transition to 0x001F SW failed")
    r.step("-", 4)
    # 0x001F SW: step down to y=902, Hookshot directly to pot (14,50) with zero ice drift, lift & step on 0x23!
    for _ in range(40):
        if r.xy()[1] >= 902:
            break
        r.step("D")
    r.step("R", 2)
    r.step("Y", 2)
    r.step("-", 36)
    r.step("R", 2)
    r.step("A", 4)
    r.step("-", 22)
    r.step("R+A", 4)
    r.step("R", 8)
    for _ in range(160):
        g = read_room_tiles(r.env.get_ram(), 0)
        if int(g[48, 4]) == 0x83:
            break
        lx, ly = r.xy()
        r.step(_steer_xy(7792 - lx, 902 - ly, dead=2))
    if int(read_room_tiles(r.env.get_ram(), 0)[48, 4]) != 0x83:
        raise TimeoutError(f"0x001F SW: west shutter did not open (xy={r.xy()} hp={r.hp()})")
    r.walk_direct(7728, 888, max_f=220, tol=4)
    if not r.wait_room(0x001E, "L", align_y=888):
        raise TimeoutError("0x001F SW: failed to return west to 0x001E SE")
    # Enter 0x001E SE from east -> walk left over switch (52,48) & push block LEFT -> north to NE!
    r.step("L", 130)
    r.walk_direct(7544, 888, tol=2)
    for _ in range(200):
        if r.xy()[1] < 760 and int(r.wram()[0x11]) == 0:
            break
        r.step("U")
    # 0x001E NE: flip crystal switch (7584,656), drop bomb, walk north through cols 57..58 (x=7624) to north side!
    r.equip(ITEM_BOMBS)
    r.walk_direct(7584, 676)
    r.walk_direct(7584, 662)
    r.step("U", 2)
    r.step("B", 2)
    r.step("-", 22)
    if not r.drop_bomb():
        raise TimeoutError("0x001E NE: bomb 1 failed")
    # Walk right through cols 57..58 (x=7624) past lowered orange pegs, hold U to slide off 45-deg corner, then L & U!
    r.walk_direct(7624, 662, max_f=100, tol=2)
    r.walk_direct(7624, 612, max_f=120, tol=2)
    r.step("U", 28)
    r.step("L", 40)
    r.astar_walk(7544, 576, max_f=180, tol=4)
    r.wait_safe(180, stop_when=lambda: int(r.wram()[0xC172]) == 0)
    if int(r.wram()[0xC172]) != 0:
        raise TimeoutError("0x001E NE: bomb did not flip crystal switch back to 0")
    # Walk down through lowered blue pegs to cracked floor (47,15) = (7544, 632), bomb it, drop into 0x003E!
    r.astar_walk(7544, 628, max_f=140, tol=3)
    r.step("D", 2)
    if not r.drop_bomb():
        raise TimeoutError("0x001E NE: bomb 2 failed")
    r.walk_direct(7544, 576, max_f=100, tol=3)
    r.wait_safe(155, stop_when=lambda: int(read_room_tiles(r.env.get_ram(), 0)[15, 47]) == 0x20)
    r.walk_direct(7544, 636, max_f=120, tol=2)
    if not r.wait_room(0x003E, "D", max_f=600, align_x=7544):
        g = read_room_tiles(r.env.get_ram(), 0)
        raise TimeoutError(f"0x001E NE: failed to drop into 0x003E (rm=0x{r.room():04X} xy={r.xy()} tile={hex(int(g[15,47]))} hp={r.hp()})")
    return "b1_puzzle_bomb_drop_3e"


def _kill_stalfos_knight(r: _Runner, slot: int, safe_xy: tuple[int, int]) -> None:
    """Collapse Stalfos Knight (0x91) with Master Sword, bomb while ai==6, step to safe_xy."""
    bombed = False
    for _ in range(520):
        st = next((s for s in active_sprites(r.env) if int(s.slot) == slot and int(s.state) != 0), None)
        if st is None:
            return
        if r.hp() <= 0:
            raise TimeoutError(f"0x003E: died fighting Stalfos Knight slot {slot}")
        lx, ly = r.xy()
        sx, sy, ai = int(st.x), int(st.y), int(st.ai_state)
        dx, dy = sx - lx, sy - ly
        if ai == 6:
            if not bombed:
                r.walk_direct(sx, sy + 10, max_f=35, tol=6)
                if r.drop_bomb():
                    bombed = True
                    r.walk_direct(safe_xy[0], safe_xy[1], max_f=45, tol=6)
            else:
                r.step("-", 2)
        elif ai in (0, 1, 2, 4, 7):
            bombed = False
            if max(abs(dx), abs(dy)) < 22:
                r.step(_steer_xy(lx - sx, ly - sy, dead=0), 2)
            else:
                r.step("-", 2)
        else:
            bombed = False
            dist = max(abs(dx), abs(dy))
            if dist <= 28:
                d = _dir_chord(dx, dy)
                r.step(d, 2)
                r.step("B", 2)
                r.step("-", 12)
            else:
                # Approach to ~22px away without running into body
                tx = sx - (20 if dx > 0 else -20) if abs(dx) >= abs(dy) else sx
                ty = sy - (20 if dy > 0 else -20) if abs(dy) > abs(dx) else sy
                r.step(_steer_xy(tx - lx, ty - ly, dead=2), 2)
    raise TimeoutError(f"0x003E: timeout killing Stalfos Knight slot {slot}")


def _leg_03_3e_to_4e(r: _Runner) -> str:
    """0x003E B2: kill both Stalfos Knights -> south conveyor room -> Bari key -> unlock south door to 0x004E."""
    r.equip(ITEM_BOMBS)
    # Lift top pot (48,12) to exit north to Stalfos Knight slot 1 (7568, 1600)
    r.walk_direct(7552, 1642, max_f=60, tol=2)
    r.step("U", 4)
    r.step("A", 4)
    r.step("-", 22)
    r.step("A", 4)
    r.step("-", 10)
    r.walk_direct(7552, 1600, max_f=80, tol=3)
    _kill_stalfos_knight(r, 1, (7552, 1640))
    # Lift bottom pot (46,20) to exit south to Stalfos Knight slot 2 (7520, 1712)
    r.astar_walk(7536, 1680, max_f=140, tol=3)
    r.step("D", 4)
    r.step("A", 4)
    r.step("-", 22)
    r.step("A", 4)
    r.step("-", 10)
    r.walk_direct(7536, 1712, max_f=80, tol=3)
    _kill_stalfos_knight(r, 2, (7536, 1672))
    r.step("-", 25)
    # Enter 0x003E South conveyor room
    r.astar_walk(7544, 1740, max_f=120, tol=3)
    for _ in range(180):
        if r.xy()[1] > 1830 and int(r.wram()[0x11]) == 0:
            break
        r.step("D")
    # Navigate 0x003E South conveyor room along spike-free row 47-48 (body y+8..y+23 -> y=1904!):
    r.walk_direct(7600, 1844, max_f=100, tol=2)
    r.walk_direct(7600, 1904, max_f=100, tol=2)
    r.walk_direct(7464, 1904, max_f=160, tol=4)
    for _ in range(420):
        if int(r.wram()[0xF36F]) >= 1:
            break
        if r.hp() <= 0:
            raise TimeoutError(f"0x003E South: died fighting key Bari at xy={r.xy()}")
        sprs = active_sprites(r.env)
        key = next((s for s in sprs if int(s.sprite_type) == 0xE4), None)
        if key is not None:
            lx, ly = r.xy()
            dx, dy = int(key.x) - lx, int(key.y) - 4 - ly
            if max(abs(dx), abs(dy)) <= 16:
                r.step(_dir_chord(dx, dy), 2)
                r.step("B", 2)
            r.step(_steer_xy(dx, dy, dead=0), 4)
            continue
        kb = next((s for s in sprs if int(s.sprite_type) == 0x24 and int(s.hp) > 0 and int(r.wram()[0x0CBA + int(s.slot)]) == 1), None)
        if kb is None:
            r.step("-", 4)
            continue
        lx, ly = r.xy()
        dx, dy = int(kb.x) - lx, int(kb.y) - ly
        if max(abs(dx), abs(dy)) <= 26:
            if int(kb.ai_state) == 0:
                d = _dir_chord(dx, dy)
                r.step(d, 2)
                r.step("B", 2)
                r.step("-", 10)
            else:
                r.step(_steer_xy(lx - int(kb.x), 1904 - ly, dead=0), 4)
        else:
            # Stay on spike-free row y=1904 while approaching Bari horizontally
            ty = min(1912, max(1896, int(kb.y)))
            r.step(_steer_xy(dx, ty - ly, dead=4), 2)
    if int(r.wram()[0xF36F]) < 1:
        raise TimeoutError(f"0x003E South: failed to get Bari small key (xy={r.xy()} hp={r.hp()})")
    # Walk west along spike-free row 47-48 (y=1904) to col 8-9 (x=7236, clear of col 6 & col 12 spikes) -> 0x004E!
    r.walk_direct(7400, 1904, max_f=100, tol=2)
    r.astar_walk(7236, 1904, max_f=240, tol=2)
    r.astar_walk(7236, 1972, max_f=140, tol=2)
    r.walk_direct(7288, 1972, max_f=140, tol=4)
    if not r.wait_room(0x004E, "D", max_f=360, align_x=7288):
        raise TimeoutError(f"0x003E South: failed to unlock south door to 0x004E (rm=0x{r.room():04X} xy={r.xy()} k={int(r.wram()[0xF36F])} hp={r.hp()})")
    return "stalfos_conveyor_key_3e_to_4e"


def _leg_04_4e_to_6e(r: _Runner) -> str:
    """0x004E B2: lift pot (6,23) switch -> open east shutter -> NE stairs down to 0x006E."""
    # Navigate NW pit room cleanly along known solid tiles (zero pit falls, zero damage)
    r.walk_direct(7288, 2104, tol=2)
    r.walk_direct(7272, 2104, tol=2)
    r.walk_direct(7272, 2144, tol=2)
    r.walk_direct(7216, 2144, tol=2)
    # Lift pot (6,15) to clear west corridor
    r.step("D", 4)
    r.step("A", 4)
    r.step("-", 22)
    r.step("A", 4)
    r.step("-", 8)
    # Walk south to pot (6,23), lift to reveal switch 0x23, step on switch -> east shutter (27,16) opens!
    r.walk_direct(7216, 2208, tol=2)
    r.step("D", 4)
    r.step("A", 4)
    r.step("-", 22)
    r.step("A", 4)
    r.step("-", 8)
    # Step south past switch to safe SW corner (7216, 2248), wait for firebar ($0E83) to pass west -> retoggle ON!
    r.walk_direct(7216, 2248, tol=2)
    for _ in range(260):
        if int(r.wram()[0x0E83]) == 0x62:
            break
        r.step("-")
    r.walk_direct(7216, 2208, tol=1)
    r.walk_direct(7216, 2216, tol=1)
    r.walk_direct(7216, 2208, tol=1)
    if int(read_room_tiles(r.env.get_ram(), 0)[16, 27]) != 0x83:
        raise TimeoutError(f"0x004E NW: east shutter did not open (xy={r.xy()} hp={r.hp()})")
    # Walk east to heart pot (14,24), lift (+8 HP), wait outside firebar at y=2248 until SE is clear, cross east!
    r.walk_direct(7280, 2208, tol=1)
    r.walk_direct(7280, 2216, tol=2)
    r.step("D", 4)
    r.step("A", 4)
    r.step("-", 22)
    r.step("A", 4)
    r.step("-", 8)
    r.walk_direct(7280, 2240, tol=2)
    r.walk_direct(7336, 2240, tol=1)
    r.walk_direct(7336, 2204, tol=1)
    r.walk_direct(7344, 2204, tol=1)
    r.step("R", 4)
    r.step("A", 4)
    r.step("-", 22)
    r.step("A", 4)
    r.step("-", 8)
    r.walk_direct(7360, 2204, tol=2)
    r.walk_direct(7360, 2164, tol=2)
    for _ in range(180):
        if r.xy()[0] > 7460 and int(r.wram()[0x11]) == 0:
            break
        r.step("R")
    # 0x004E NE: walk east to stairs (55..56, 11..14) at x=7608 along north wall (y=2152) above slimes
    r.walk_direct(7608, 2152, max_f=220, tol=3)
    if not r.wait_room(0x006E, "U", max_f=360, align_x=7608):
        raise TimeoutError(f"0x004E NE: failed to take stairs to 0x006E (rm=0x{r.room():04X} xy={r.xy()} hp={r.hp()})")
    return "pot_switch_4e_to_6e"


def _leg_05_6e_to_5e(r: _Runner) -> str:
    """0x006E B3 Pengators: safe north-alcove spin-lure (0 magic!) -> open north shutter -> 0x005E."""
    for _ in range(50):
        if r.xy()[0] <= 7554:
            break
        r.step("L")
    r.walk_direct(7544, 3140, max_f=80, tol=4)
    for _ in range(16):
        w = r.wram()
        ps = [
            (i, int(w[0x0D10 + i]) | (int(w[0x0D30 + i]) << 8), int(w[0x0D00 + i]) | (int(w[0x0D20 + i]) << 8))
            for i in range(16)
            if int(w[0x0DD0 + i]) == 9 and int(w[0x0E20 + i]) == 0x99
        ]
        if not ps:
            break
        if int(w[0x10]) == 0x12 or r.hp() <= 0:
            raise TimeoutError("0x006E: died fighting Pengators")
        r.walk_direct(7544, 3136, max_f=50, tol=3)
        r.step("D", 1)
        r.step("B", 45)
        for _ in range(85):
            w = r.wram()
            ps = [
                (i, int(w[0x0D10 + i]) | (int(w[0x0D30 + i]) << 8), int(w[0x0D00 + i]) | (int(w[0x0D20 + i]) << 8))
                for i in range(16)
                if int(w[0x0DD0 + i]) == 9 and int(w[0x0E20 + i]) == 0x99
            ]
            if any((7520 <= p[1] <= 7568 and p[2] <= 3194) or p[2] <= 3182 for p in ps):
                break
            r.step("B", 2)
        for _ in range(28):
            w = r.wram()
            ps = [
                (i, int(w[0x0D10 + i]) | (int(w[0x0D30 + i]) << 8), int(w[0x0D00 + i]) | (int(w[0x0D20 + i]) << 8))
                for i in range(16)
                if int(w[0x0DD0 + i]) == 9 and int(w[0x0E20 + i]) == 0x99
            ]
            if r.xy()[1] >= 3156 or any(p[2] <= r.xy()[1] + 24 for p in ps):
                break
            r.step("D+B", 1)
        r.step("-", 12)
        r.step("U", 24)
    r.step("-", 25)
    if not r.wait_room(0x005E, "U", max_f=240, align_x=7544):
        raise TimeoutError(f"0x006E: failed to enter north shutter to 0x005E (rm=0x{r.room():04X} xy={r.xy()} hp={r.hp()})")
    return "pengator_spin_fast_6e_to_5e"


def _leg_06_5e_to_7e(r: _Runner) -> str:
    """0x005E B3: dodge SE spike block -> cross SW ice/firebar -> stairs down to 0x007E."""
    def sy2() -> int:
        w = r.wram()
        return int(w[0x0D02]) | (int(w[0x0D22]) << 8)

    for _ in range(280):
        if sy2() >= 2970:
            break
        r.step("-")
    for _ in range(280):
        if sy2() <= 2955:
            break
        r.step("-")
    r.walk_direct(7544, 2944, tol=2)
    r.walk_direct(7504, 2944, tol=2)
    for _ in range(180):
        if r.xy()[0] < 7350 and int(r.wram()[0x11]) == 0:
            break
        r.step("L")
    for _ in range(100):
        if r.xy()[1] >= 2992 or r.hp() <= 0:
            break
        r.step("D+L")
    r.walk_direct(7240, 3008, max_f=100, tol=4)
    for _ in range(260):
        if int(r.wram()[0x0E83]) == 0x20:
            break
        r.step("-")
    r.walk_direct(7272, 3004, max_f=100, tol=4)
    r.walk_direct(7272, 2916, max_f=120, tol=4)
    r.walk_direct(7232, 2916, max_f=120, tol=2)
    r.step("-", 25)
    for _ in range(12):
        lx, _ = r.xy()
        if 7231 <= lx <= 7233:
            break
        r.step("R" if lx < 7232 else "L", 3)
        r.step("-", 12)
    for _ in range(200):
        w = r.wram()
        if r.room() == 0x007E and int(w[0x10]) == 0x07 and int(w[0x11]) == 0 and int(w[0x5D]) == 0:
            break
        r.step("D" if r.room() == 0x005E else "-")
    if r.room() != 0x007E:
        raise TimeoutError(f"0x005E SW: failed to take stairs to 0x007E (rm=0x{r.room():04X} xy={r.xy()} hp={r.hp()})")
    return "ice_firebar_5e_to_7e"


def _leg_07_7e_to_af(r: _Runner) -> str:
    """0x007E -> 0x009E -> 0x009F (pot key + 2 hearts + switch) -> 0x00AF."""
    r.walk_direct(7296, 4013, tol=4)
    r.walk_direct(7344, 3964, tol=4)
    if not r.wait_room(0x009E, "U", max_f=360):
        raise TimeoutError("0x007E: failed to drop into 0x009E")
    for _ in range(180):
        if r.xy()[0] > 7450 and int(r.wram()[0x11]) == 0:
            break
        r.step("R")
    r.walk_direct(7464, 5044, tol=4)
    r.walk_direct(7600, 5044, tol=4)
    r.walk_direct(7600, 4984, tol=4)
    if not r.wait_room(0x009F, "R", max_f=240, align_y=4984):
        raise TimeoutError("0x009E SE: failed to enter 0x009F")
    r.walk_direct(7720, 4960, max_f=80, tol=3)
    r.lift_pot("U")
    r.walk_direct(7720, 4944, max_f=60, tol=3)
    r.lift_pot("U")
    r.walk_direct(7720, 4928, max_f=60, tol=3)
    r.lift_pot("U")
    r.walk_direct(7720, 4912, max_f=60, tol=3)
    for _ in range(120):
        if r.xy()[0] >= 7830:
            break
        r.step("R")
    r.step("D", 14)
    for _ in range(3):
        t = read_room_tiles(r.env.get_ram(), 0)
        if int(t[42, 20]) != 0x7D:
            break
        lx, _ = r.xy()
        if lx < 7838:
            r.step("R", 2)
        elif lx > 7842:
            r.step("L", 2)
        r.lift_pot("D")
    for _ in range(80):
        t = read_room_tiles(r.env.get_ram(), 0)
        if int(t[59, 15]) != 0xF1:
            break
        lx, ly = r.xy()
        r.step("D" if ly < 4932 else ("R" if lx < 7840 else "L"))
    r.walk_direct(7720, 4912, max_f=140, tol=4)
    r.walk_direct(7720, 5024, max_f=140, tol=3)
    r.lift_pot("D")
    r.walk_direct(7720, 5040, max_f=60, tol=3)
    r.lift_pot("D")
    r.walk_direct(7720, 5056, max_f=60, tol=3)
    r.step("-", 20)
    r.walk_direct(7800, 5066, max_f=140, tol=4)
    if not r.wait_room(0x00AF, "D", max_f=240, align_x=7800):
        raise TimeoutError(f"0x009F: failed to enter 0x00AF (rm=0x{r.room():04X} xy={r.xy()} hp={r.hp()})")
    return "drop_9e_key_hearts_9f_to_af"


def _leg_08_af_to_8e(r: _Runner) -> str:
    """0x00AF U-bridge -> 0x00AE (Iced T pot switch + KeyD5 chest) -> stairs up to 0x008E."""
    r.walk_direct(7824, 5184, max_f=100, tol=4)
    r.walk_direct(7824, 5276, max_f=120, tol=4)
    r.walk_direct(7744, 5276, max_f=140, tol=4)
    r.walk_direct(7724, 5240, max_f=100, tol=2)
    r.step("-", 18)
    if not r.wait_room(0x00AE, "L", max_f=240, align_y=5240):
        raise TimeoutError(f"0x00AF: failed to enter 0x00AE (rm=0x{r.room():04X} xy={r.xy()} hp={r.hp()})")
    r.walk_direct(7512, 5240, tol=3)
    r.walk_direct(7512, 5312, tol=3)
    r.walk_direct(7488, 5312, tol=2)
    r.lift_pot("L")
    r.walk_direct(7472, 5300, tol=2)
    r.step("-", 40)
    r.walk_direct(7488, 5304, tol=3)
    r.open_chest("U")
    r.walk_direct(7516, 5304, tol=3)
    r.walk_direct(7516, 5180, tol=3)
    r.walk_direct(7496, 5180, tol=3)
    if not r.wait_room(0x008E, "U", max_f=360, align_x=7496):
        raise TimeoutError(f"0x00AE: failed to climb to 0x008E (rm=0x{r.room():04X} xy={r.xy()} hp={r.hp()})")
    return "af_bridge_ae_key_to_8e"


def _leg_09_8e_to_7f(r: _Runner) -> str:
    """0x008E -> unlock N2 small key -> 0x007E SE/NE -> east door to 0x007F."""
    r.astar_walk(7544, 4164, max_f=420, tol=4)
    if not r.wait_room(0x007E, "U", max_f=240, align_x=7544):
        raise TimeoutError(f"0x008E: failed to unlock north door to 0x007E (rm=0x{r.room():04X} xy={r.xy()} hp={r.hp()})")
    r.walk_direct(7544, 3980, max_f=120, tol=4)
    r.astar_walk(7616, 3704, max_f=460, tol=4)
    r.step("-", 12)
    if not r.wait_room(0x007F, "R", max_f=360, align_y=3704):
        raise TimeoutError(f"0x007E NE: failed to enter 0x007F (rm=0x{r.room():04X} xy={r.xy()} hp={r.hp()})")
    return "unlock_8e_7e_to_7f"


def _leg_10_7f_to_5f(r: _Runner) -> str:
    """0x007F: Hookshot Baris & pit crossing -> bait SW spike traps -> stairs up to 0x005F."""
    r.equip(ITEM_HOOKSHOT)
    r.walk_direct(7732, 3696, max_f=60, tol=1)
    r.step("R", 1)
    for _ in range(5):
        w = r.wram()
        if int(w[0x0DD0]) == 0 and int(w[0x0DD1]) == 0:
            break
        r.step("Y", 2)
        r.step("-", 36)
    r.walk_direct(7766, 3696, max_f=60, tol=1)
    r.step("R", 1)
    r.step("Y", 2)
    r.step("-", 42)
    r.step("D+R", 30)
    r.walk_direct(7880, 3772, max_f=120, tol=3)
    r.walk_direct(7800, 3772, max_f=120, tol=3)
    for _ in range(180):
        if r.xy()[1] > 3890 and int(r.wram()[0x11]) == 0:
            break
        r.step("D")

    def sx(slot: int) -> int:
        w = r.wram()
        return int(w[0x0D10 + slot]) | (int(w[0x0D30 + slot]) << 8)

    for _ in range(180):
        if sx(4) >= 7845:
            break
        r.step("-")
    r.walk_direct(7800, 3948, max_f=100, tol=2)
    r.walk_direct(7800, 3926, max_f=60, tol=2)
    for _ in range(180):
        if sx(5) >= 7820:
            break
        r.step("-")
    r.walk_direct(7800, 3952, max_f=60, tol=2)
    r.walk_direct(7756, 3952, max_f=80, tol=2)
    r.walk_direct(7756, 3928, max_f=60, tol=2)
    r.walk_direct(7744, 3900, max_f=100, tol=3)
    if not r.wait_room(0x005F, "U", max_f=360, align_x=7744):
        raise TimeoutError(f"0x007F SW: failed to climb to 0x005F (rm=0x{r.room():04X} xy={r.xy()} hp={r.hp()})")
    return "hookshot_traps_7f_to_5f"


def _leg_11_5f_to_3f(r: _Runner) -> str:
    """0x005F Spike Room: Hookshot across spikes -> trigger KeyD5 chest switch -> stairs up to 0x003F."""
    r.step("D", 1)
    for _ in range(5):
        if int(r.wram()[0x0DD0]) == 0:
            break
        r.step("Y", 2)
        r.step("-", 34)
    r.walk_direct(7756, 2984, max_f=120, tol=2)
    for _ in range(5):
        if r.xy()[0] > 7830:
            break
        r.step("R", 1)
        r.step("Y", 2)
        r.step("-", 42)
    r.lift_pot("R")
    r.walk_direct(7856, 2984, max_f=60, tol=2)
    r.wait_safe(36)
    r.walk_direct(7856, 2880, max_f=140, tol=3)
    if not r.wait_room(0x003F, "U", max_f=360, align_x=7856):
        raise TimeoutError(f"0x005F: failed to climb to 0x003F (rm=0x{r.room():04X} xy={r.xy()} hp={r.hp()})")
    return "spike_hookshot_5f_to_3f"


def _leg_12_3f_to_1f_bigkey(r: _Runner) -> str:
    """0x003F (Hammer pegs + heavy rock key + heart + Stalfos + tongue switch) -> 0x001F SE Big Key."""
    r.equip(ITEM_HAMMER)
    r.walk_direct(7840, 1896, max_f=80, tol=1)
    r.step("L", 2)
    r.step("Y", 2)
    r.step("-", 18)
    r.walk_direct(7824, 1896, max_f=60, tol=1)
    for _ in range(100):
        if int(read_room_tiles(r.env.get_ram(), 0)[46, 16]) == 0:
            break
        r.step("L+A")
    r.step("-", 38)
    for _ in range(6):
        if int(r.wram()[0x0308]) == 0:
            break
        r.step("A", 4)
        r.step("-", 10)
    r.walk_direct(7792, 1896, max_f=80, tol=1)
    r.step("L", 2)
    r.step("Y", 2)
    r.step("-", 18)
    r.walk_direct(7744, 1896, max_f=100, tol=2)
    r.walk_direct(7744, 1966, max_f=120, tol=1)
    r.lift_pot("R")
    r.walk_direct(7760, 1966, max_f=60, tol=1)
    r.walk_direct(7744, 1966, max_f=60, tol=1)
    r.equip(ITEM_BOMBS)
    _kill_stalfos_knight(r, 3, (7744, 1966))
    r.walk_direct(7744, 1882, max_f=120, tol=2)
    r.step("U", 4)
    r.step("U+A", 14)
    for _ in range(90):
        if int(read_room_tiles(r.env.get_ram(), 0)[48, 27]) != 0xF8:
            break
        r.step("D+A", 1)
    r.step("-", 12)
    r.walk_direct(7744, 1896, max_f=60, tol=1)
    r.walk_direct(7856, 1896, max_f=180, tol=2)
    r.walk_direct(7856, 1916, max_f=60, tol=2)
    for _ in range(180):
        if r.xy()[0] > 7960 and int(r.wram()[0x11]) == 0:
            break
        r.step("R")
    r.walk_direct(7980, 1888, max_f=100, tol=2)
    r.walk_direct(8032, 1888, max_f=100, tol=2)
    if not r.wait_room(0x001F, "U", max_f=360, align_x=8032):
        raise TimeoutError(f"0x003F SE: failed to climb to 0x001F SE (rm=0x{r.room():04X} xy={r.xy()} hp={r.hp()})")
    r.walk_direct(8008, 815, max_f=60, tol=2)
    r.walk_direct(8008, 912, max_f=120, tol=2)
    r.walk_direct(8024, 912, max_f=60, tol=2)
    r.lift_pot("D")
    r.walk_direct(8024, 928, max_f=60, tol=2)
    r.lift_pot("D")
    r.walk_direct(8024, 954, max_f=80, tol=2)
    r.walk_direct(8040, 954, max_f=60, tol=2)
    r.open_chest("U")
    if (_u16(r.wram(), 0xF366) & ICE_BIG_KEY_MASK) != ICE_BIG_KEY_MASK:
        raise TimeoutError("0x001F SE: failed to obtain BigKeyD5")
    return "hammer_tongue_3f_to_1f_bigkey"


def _leg_13_1f_to_5e_return(r: _Runner) -> str:
    """0x001F SE -> 0x003F SE (tongue) -> 0x005F (Hookshot L + KeyD5 chest + unlock W2) -> 0x005E SE."""
    r.walk_direct(8024, 952, max_f=60, tol=2)
    r.walk_direct(8024, 904, max_f=100, tol=2)
    r.walk_direct(8008, 904, max_f=60, tol=2)
    r.walk_direct(8008, 815, max_f=140, tol=2)
    r.walk_direct(8032, 815, max_f=60, tol=2)
    if not r.wait_room(0x003F, "D", max_f=360, align_x=8032):
        raise TimeoutError("0x001F SE: failed to descend to 0x003F SE")
    r.walk_direct(7984, 1888, max_f=100, tol=2)
    r.walk_direct(7984, 1880, max_f=40, tol=2)
    r.step("U", 4)
    r.step("U+A", 14)
    for _ in range(90):
        if int(read_room_tiles(r.env.get_ram(), 0)[48, 35]) != 0xF0:
            break
        r.step("D+A", 1)
    r.step("-", 12)
    r.walk_direct(7980, 1916, max_f=80, tol=2)
    for _ in range(180):
        if r.xy()[0] < 7880 and int(r.wram()[0x11]) == 0:
            break
        r.step("L")
    r.walk_direct(7856, 1860, max_f=120, tol=3)
    if not r.wait_room(0x005F, "U", max_f=360, align_x=7856):
        raise TimeoutError("0x003F SW: failed to descend to 0x005F")
    r.equip(ITEM_HOOKSHOT)
    r.walk_direct(7856, 2904, max_f=80, tol=2)
    r.step("D", 1)
    for _ in range(4):
        if int(r.wram()[0x0DD1]) == 0:
            break
        r.step("Y", 2)
        r.step("-", 34)
    r.walk_direct(7856, 2968, max_f=100, tol=2)
    r.lift_pot("D")
    r.walk_direct(7856, 2984, max_f=60, tol=2)
    r.step("-", 40)
    r.walk_direct(7840, 2984, max_f=60, tol=2)
    for _ in range(5):
        if r.xy()[0] < 7780:
            break
        r.step("L", 1)
        r.step("Y", 2)
        r.step("-", 42)
    r.walk_direct(7744, 3004, max_f=80, tol=2)
    r.open_chest("U")
    r.walk_direct(7724, 2936, max_f=120, tol=2)
    r.step("L", 12)
    r.step("-", 20)
    if not r.wait_room(0x005E, "L", max_f=360, align_y=2936):
        raise TimeoutError(f"0x005F: failed to unlock W2 into 0x005E SE (rm=0x{r.room():04X} xy={r.xy()} hp={r.hp()})")
    return "return_1f_3f_5f_key_to_5e"


def _leg_14_5e_to_be_bluemail(r: _Runner) -> str:
    """0x005E -> 0x007E bomb cracked floor -> 0x009E Blue Mail Big Chest + Big Key Door -> 0x00BE."""
    def sy2() -> int:
        w = r.wram()
        return int(w[0x0D02]) | (int(w[0x0D22]) << 8)

    for _ in range(180):
        if sy2() >= 2970:
            break
        r.step("-")
    r.walk_direct(7504, 2944, max_f=140, tol=3)
    for _ in range(180):
        if r.xy()[0] < 7350 and int(r.wram()[0x11]) == 0:
            break
        r.step("L")
    for _ in range(100):
        if r.xy()[1] >= 2992 or r.hp() <= 0:
            break
        r.step("D+L")
    r.walk_direct(7240, 3008, max_f=100, tol=4)
    for _ in range(260):
        if int(r.wram()[0x0E83]) == 0x20:
            break
        r.step("-")
    r.walk_direct(7272, 3004, max_f=100, tol=4)
    r.walk_direct(7272, 2916, max_f=120, tol=4)
    r.walk_direct(7232, 2916, max_f=120, tol=2)
    r.step("-", 25)
    for _ in range(12):
        lx, _ = r.xy()
        if 7231 <= lx <= 7233:
            break
        r.step("R" if lx < 7232 else "L", 3)
        r.step("-", 12)
    for _ in range(200):
        w = r.wram()
        if r.room() == 0x007E and int(w[0x10]) == 0x07 and int(w[0x11]) == 0 and int(w[0x5D]) == 0:
            break
        r.step("D" if r.room() == 0x005E else "-")
    r.equip(ITEM_BOMBS)
    r.walk_direct(7208, 4013, tol=2)
    r.walk_direct(7208, 3960, tol=2)
    r.walk_direct(7224, 3960, tol=2)
    r.drop_bomb()
    r.walk_direct(7208, 3960, tol=2)
    r.walk_direct(7208, 4013, tol=2)
    r.step("-", 145)
    r.walk_direct(7208, 3960, tol=2)
    if not r.wait_room(0x009E, "R", max_f=360, align_y=3960):
        raise TimeoutError("0x007E SW: failed to drop into 0x009E Big Chest cage")
    r.walk_direct(7224, 4944, max_f=140, tol=2)
    r.open_chest("U")
    if int(r.wram()[0xF35B]) < 1:
        raise TimeoutError("0x009E SW: failed to obtain Blue Mail")
    r.walk_direct(7224, 4976, max_f=80, tol=1)
    r.walk_direct(7264, 4976, max_f=80, tol=1)
    r.step("R", 36)
    r.walk_direct(7280, 4976, max_f=40, tol=1)
    r.walk_direct(7280, 4912, max_f=120, tol=1)
    r.walk_direct(7304, 4912, max_f=60, tol=1)
    r.step("R", 36)
    r.walk_direct(7312, 4912, max_f=40, tol=1)
    r.walk_direct(7312, 4984, max_f=120, tol=2)
    for _ in range(180):
        if r.xy()[0] > 7450 and int(r.wram()[0x11]) == 0:
            break
        r.step("R")
    r.walk_direct(7464, 5044, max_f=120, tol=3)
    r.walk_direct(7600, 5044, max_f=140, tol=3)
    r.walk_direct(7600, 4920, max_f=140, tol=3)
    r.walk_direct(7544, 4920, max_f=100, tol=2)
    for _ in range(220):
        if r.xy()[1] < 4830 and int(r.wram()[0x11]) == 0:
            break
        r.step("U")
    r.walk_direct(7544, 4680, max_f=180, tol=4)
    if not r.wait_room(0x00BE, "U", max_f=360, align_x=7544):
        raise TimeoutError(f"0x009E NE: failed to enter 0x00BE (rm=0x{r.room():04X} xy={r.xy()} hp={r.hp()})")
    return "bluemail_bigkey_door_to_be"


@dataclass(frozen=True)
class IceLegSpec:
    name: str
    fn: Callable[[_Runner], str] | None = None
    session_fn: Callable[[Any], tuple[str, int]] | None = None


ICE_SPECS: tuple[IceLegSpec, ...] = (
    IceLegSpec("01_0e_to_1e", _leg_01_0e_to_1e),
    IceLegSpec("02_1e_to_3e", _leg_02_1e_to_3e),
    IceLegSpec("03_3e_to_4e", _leg_03_3e_to_4e),
    IceLegSpec("04_4e_to_6e", _leg_04_4e_to_6e),
    IceLegSpec("05_6e_to_5e", _leg_05_6e_to_5e),
    IceLegSpec("06_5e_to_7e", _leg_06_5e_to_7e),
    IceLegSpec("07_7e_to_af", _leg_07_7e_to_af),
    IceLegSpec("08_af_to_8e", _leg_08_af_to_8e),
    IceLegSpec("09_8e_to_7f", _leg_09_8e_to_7f),
    IceLegSpec("10_7f_to_5f", _leg_10_7f_to_5f),
    IceLegSpec("11_5f_to_3f", _leg_11_5f_to_3f),
    IceLegSpec("12_3f_to_1f_bigkey", _leg_12_3f_to_1f_bigkey),
    IceLegSpec("13_1f_to_5e_return", _leg_13_1f_to_5e_return),
    IceLegSpec("14_5e_to_be_bluemail", _leg_14_5e_to_be_bluemail),
    IceLegSpec("15_be_switch_to_8e", leg_15_be_switch_to_8e),
    IceLegSpec("16_8e_loop_to_de", leg_16_8e_loop_to_de),
    IceLegSpec("17_kholdstare_to_ow75", session_fn=play_leg_17_kholdstare_to_ow75),
)


def _run_spec(session: Any, spec: IceLegSpec, *, jobs: int = DEFAULT_JOBS) -> tuple[str, int]:
    _ = jobs
    if spec.session_fn is not None:
        return spec.session_fn(session)
    assert spec.fn is not None
    return _commit_runner(session, spec.fn, spec.name)


def _make_leg_fn(spec: IceLegSpec) -> Callable[[Any], None]:
    def _fn(session: Any, *, jobs: int = DEFAULT_JOBS) -> None:
        _run_spec(session, spec, jobs=jobs)
    _fn.__name__ = f"play_ice_{spec.name}"
    return _fn


ICE_LEGS: tuple[tuple[str, Callable[[Any], None]], ...] = tuple((s.name, _make_leg_fn(s)) for s in ICE_SPECS)


def play_ice_palace(session: Any, *, jobs: int = DEFAULT_JOBS) -> None:
    """Clear all Ice Palace legs continuously from ``0x000E`` to OW ``0x75``."""
    for spec in ICE_SPECS:
        _run_spec(session, spec, jobs=jobs)


def verify_ice_palace_replay(
    actions: np.ndarray,
    *,
    start_state: Path = START_STATE,
    save_final_state: Path | None = None,
) -> dict[str, Any]:
    """Replay full tape from ``start_state`` under ``guard_clean_replay``."""
    env = make_alttp_env("NONE")
    env.reset()
    env.em.set_state(load_state_file(start_state))
    counters, deaths, min_hp = {"state_loads": 0, "ram_writes": 0}, 0, 255
    restore = guard_clean_replay(env, counters)
    try:
        for row in np.asarray(actions, dtype=np.int8):
            env.step(row)
            ram = env.data.memory.blocks[0x7E0000]
            hp = int(ram[0xF36D])
            min_hp = min(min_hp, hp)
            if int(ram[0x10]) == 0x12 or hp <= 0:
                deaths += 1
        wram, summary = env.data.memory.blocks[0x7E0000], read_ram_summary(env.get_ram())
        summary.update({
            "dark_world": bool(wram[0xF3CA]),
            "armor": int(wram[0xF35B]),
            "big_key": _u16(wram, 0xF366),
            "crystals": int(wram[0xF37A]),
            "magic": int(wram[0xF36E]),
        })
        if save_final_state is not None:
            save_state_file(save_final_state, bytes(env.em.get_state()))
    finally:
        restore()
        env.close()
    checks = {
        "zero_state_loads": counters["state_loads"] == 0,
        "zero_ram_writes": counters["ram_writes"] == 0,
        "zero_deaths": deaths == 0,
        "outdoors": bool(summary["indoors"]) is False,
        "dark_world": bool(summary["dark_world"]) is True,
        "screen_0x75": int(summary["screen_id"]) == 0x75,
        "has_control": bool(summary["has_control"]) is True,
        "big_key": (int(summary["big_key"]) & ICE_BIG_KEY_MASK) == ICE_BIG_KEY_MASK,
        "blue_mail": int(summary["armor"]) >= 1,
        "crystal_5": (int(summary["crystals"]) & CRYSTAL_5_MASK) == CRYSTAL_5_MASK,
        "hp_gt_0": int(summary["hp"]) > 0,
    }
    return {
        "ok": all(checks.values()),
        "checks": checks,
        "frames": int(len(actions)),
        "min_hp": int(min_hp),
        "deaths": deaths,
        "counters": counters,
        "final": summary,
    }


def _run_cli() -> None:
    p = argparse.ArgumentParser(description="Build/run Ice Palace clean NMG legs")
    p.add_argument("--start-state", type=Path, default=START_STATE)
    p.add_argument("--out", "--out-dir", dest="out_dir", type=Path, default=RECORDING_DIR)
    p.add_argument("--start", type=int, default=1)
    p.add_argument("--end", type=int, default=len(ICE_SPECS))
    p.add_argument("--jobs", type=int, default=DEFAULT_JOBS)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--init-dev-state", action="store_true")
    args = p.parse_args()
    out_dir, start_state = Path(args.out_dir), Path(args.start_state)
    out_dir.mkdir(parents=True, exist_ok=True)
    if start_state == START_STATE or args.init_dev_state:
        ensure_dev_start_state(force=args.init_dev_state)
    jobs = max(1, min(int(args.jobs), DEFAULT_JOBS))

    if args.verify:
        full_acts = np.concatenate([np.load(out_dir / f"{spec.name}.npz")["actions"] for spec in ICE_SPECS], axis=0)
        np.savez_compressed(out_dir / "ice_palace_full.npz", actions=full_acts)
        res = verify_ice_palace_replay(full_acts, start_state=start_state, save_final_state=out_dir / "ice_palace_done_ow75.state")
        (out_dir / "summary.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print("VERIFY:", json.dumps(res, indent=2), flush=True)
        if not res["ok"]:
            raise SystemExit(1)
        return

    prog_path = out_dir / "progress.json"
    progress: dict[str, Any] = json.loads(prog_path.read_text(encoding="utf-8")) if prog_path.exists() else {"legs": {}}
    prev_state = start_state if args.start <= 1 else (out_dir / f"{ICE_SPECS[args.start - 2].name}.state")
    env = make_alttp_env("NONE")
    env.reset()
    env.em.set_state(load_state_file(prev_state))
    session = ControllerSession(env)
    try:
        for idx in range(args.start, args.end + 1):
            spec = ICE_SPECS[idx - 1]
            hp0, before = int(session.wram()[0xF36D]), session.frame_count
            print(f"[ice] leg {idx:02d}/{len(ICE_SPECS)} ({spec.name}) ...", flush=True)
            strat, _ = _run_spec(session, spec, jobs=jobs)
            acts = session.recorded_actions()[before:]
            np.savez_compressed(out_dir / f"{spec.name}.npz", actions=acts)
            save_state_file(out_dir / f"{spec.name}.state", bytes(env.em.get_state()))
            sm, wram = read_ram_summary(env.get_ram()), env.data.memory.blocks[0x7E0000]
            rec = {
                "leg": idx, "name": spec.name, "strategy": strat, "frames": int(len(acts)),
                "hp": f"{hp0}->{int(wram[0xF36D])}", "indoors": bool(sm["indoors"]),
                "room": f"0x{int(sm['room_id']):04X}", "screen": f"0x{int(sm['screen_id']):02X}",
                "xy": [_u16(wram, 0x22), _u16(wram, 0x20)], "keys": int(wram[0xF36F]),
                "big_key": f"0x{_u16(wram, 0xF366):04X}", "armor": int(wram[0xF35B]),
                "crystals": f"0x{int(wram[0xF37A]):02X}", "bombs": int(wram[0xF343]),
                "magic": int(wram[0xF36E]), "y_item": int(wram[0x0202]),
            }
            progress["legs"][spec.name] = rec
            prog_path.write_text(json.dumps(progress, indent=2) + "\n", encoding="utf-8")
            loc = f"IN {rec['room']}" if rec["indoors"] else f"OW {rec['screen']}"
            print(f"  OK {spec.name}: {strat} {rec['frames']}f hp={rec['hp']} {loc} xy={tuple(rec['xy'])} k={rec['keys']} bk={rec['big_key']} mail={rec['armor']} cry={rec['crystals']} b={rec['bombs']} mag={rec['magic']} y={rec['y_item']}", flush=True)
    finally:
        env.close()


__all__ = [
    "CRYSTAL_5_MASK", "DEFAULT_JOBS", "ICE_BIG_KEY_MASK", "ICE_LEGS", "ICE_SPECS",
    "RECORDING_DIR", "START_STATE", "ensure_dev_start_state", "load_state_file",
    "play_ice_palace", "save_state_file", "verify_ice_palace_replay",
]

if __name__ == "__main__":
    _run_cli()
