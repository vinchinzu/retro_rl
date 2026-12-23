"""Turtle Rock (Crystal 7 — Big Key + Mirror Shield + Trinexx) Clean NMG skills.

Clears Turtle Rock from ``IN 0x00D6`` through Big Key (``$F366 & 0x0008``),
Mirror Shield (``$F35A >= 3``), Trinexx (``0x00A4``), Heart Container, and
Crystal 7 (``$F37A & 0x08``) to Dark World Overworld ``0x47`` strictly via
SNES-12 inputs and read-only WRAM inspection (zero RAM writes, zero state
loads in replay, zero deaths, No Major Glitches).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from alttp.dungeon.tilemap import read_room_tiles
from alttp.paths import GAME_DIR
from alttp.primitives import active_sprites
from alttp.routes.runtime import ControllerSession, make_alttp_env
from alttp.routes.turtle_rock.runner import (
    CRYSTAL_7_MASK,
    ITEM_BOMBS,
    ITEM_BOW,
    ITEM_FIRE_ROD,
    ITEM_HAMMER,
    ITEM_HOOKSHOT,
    ITEM_ICE_ROD,
    ITEM_SOMARIA,
    TROCK_BIG_KEY_MASK,
    _Runner,
    _commit_runner,
    _dir_chord,
    _ride_pipe,
    _steer_xy,
    _u16,
    load_state_file,
    save_state_file,
)
from alttp.routes.turtle_rock.trinexx import play_trinexx_to_ow47
from alttp.splice.assemble import guard_clean_replay, read_ram_summary

RECORDING_DIR = GAME_DIR / "recordings" / "turtle_rock_c12_dev"
BASE_PIN_STATE = GAME_DIR / "custom_integrations" / "Zelda3-Snes" / "TurtleRockEntry.state"
START_STATE = RECORDING_DIR / "turtle_rock_dev_entry.state"
DEFAULT_JOBS = 4


def ensure_dev_start_state(*, force: bool = False) -> Path:
    """Create local dev entry state from ``TurtleRockEntry.state`` with post-Misery-Mire NMG gear."""
    if START_STATE.exists() and not force:
        return START_STATE
    env = make_alttp_env("NONE")
    try:
        env.reset()
        env.em.set_state(load_state_file(BASE_PIN_STATE))
        w = lambda a, v: env.data.memory.assign(0x7E0000 + a, "|u1", int(v) & 0xFF)
        for addr, val in (
            (0x0FFF, 1), (0xF3CA, 0x40), (0xF3C5, 3), (0xF3CC, 0), (0xF379, 0xFC),
            (0xF36C, 88), (0xF36D, 88), (0xF36E, 128), (0xF36F, 0), (0xF37B, 0),
            (0xF366, 0), (0xF367, 0), (0xF37A, 0),
            (0xF340, 2), (0xF341, 1), (0xF342, 1), (0xF343, 10), (0xF345, 1), (0xF346, 1),
            (0xF348, 1), (0xF349, 1), (0xF34A, 1), (0xF34B, 1), (0xF34C, 3), (0xF34E, 1),
            (0xF350, 1), (0xF351, 0), (0xF352, 0), (0xF353, 2), (0xF354, 2),
            (0xF355, 1), (0xF356, 1), (0xF357, 1), (0xF359, 2), (0xF35A, 1),
            (0xF35B, 1), (0xF377, 30),
        ):
            w(addr, val)
        save_state_file(START_STATE, bytes(env.em.get_state()))
    finally:
        env.close()
    return START_STATE


def _leg_01_d6_c6_c7_to_b7(r: _Runner) -> str:
    """0x00D6 Lobby Somaria rail -> 0x00C6 Hub -> 0x00C7 4-torch Fire Rod -> 0x00B7 Roller Room."""
    r.step("U", 30)
    r.equip(ITEM_SOMARIA)
    r.step("U", 55)
    r.step("A", 3); r.step("-", 24); r.step("A", 3); r.step("-", 10)
    r.path(((3440, 7016), (3440, 6960), (3448, 6936)), max_f=140, tol=2)
    r.step("U", 3); r.step("Y", 3); r.step("-", 12)
    for _ in range(420):
        r.step("U")
        if r.room() == 0x00C6 and int(r.wram()[0x11]) == 0 and int(r.wram()[0x5D]) == 0:
            break
    if r.room() != 0x00C6:
        raise TimeoutError(f"0x00D6: failed to ride Somaria rail to 0x00C6 (rm=0x{r.room():04X} xy={r.xy()})")
    r.path(((3400, 6592), (3400, 6560)), max_f=140, tol=2)
    r.step("U", 3); r.step("Y", 3); r.step("-", 10)
    for _ in range(40):
        r.step("U")
        if r.xy()[1] <= 6538:
            break
    for _ in range(360):
        lx, ly = r.xy()
        if ly > 6520 and lx < 3456:
            r.step("R")
        elif ly > 6306:
            r.step("U")
        else:
            break
    r.step("R", 80)
    r.walk_direct(3560, 6264, max_f=120, tol=2)
    if not r.wait_room(0x00C7, "R", max_f=180, align_y=6264):
        raise TimeoutError(f"0x00C6: failed to enter 0x00C7 NW (rm=0x{r.room():04X} xy={r.xy()})")
    r.walk_direct(3664, 6272, max_f=140, tol=2)
    r.step("R", 2); r.step("Y", 3); r.step("-", 14)
    r.equip(ITEM_FIRE_ROD)
    for _ in range(25):
        r.step("R")
        if r.xy()[0] >= 3692:
            break
    shot_bl = shot_br = shot_tr = shot_tl = False
    for f in range(1400):
        lx, ly = r.xy()
        if f < 40:
            cmd = "D"
        elif ly >= 6440 and lx >= 3900 and not shot_bl:
            cmd = "U"
        elif not shot_bl and 3742 <= lx <= 3754 and 6348 <= ly <= 6362:
            r.step("R", 2); r.step("Y", 2); shot_bl = True
            continue
        elif shot_bl and not shot_br and 3830 <= lx <= 3842 and 6348 <= ly <= 6362:
            r.step("R", 2); r.step("Y", 2); shot_br = True
            continue
        elif shot_br and not shot_tr and 3830 <= lx <= 3842 and 6272 <= ly <= 6288:
            r.step("R", 2); r.step("Y", 2); shot_tr = True
            continue
        elif shot_tr and not shot_tl and ly <= 6250 and 3774 <= lx <= 3790:
            r.step("D", 2); r.step("Y", 2); shot_tl = True
            continue
        elif shot_tl and abs(lx - 3692) <= 4 and abs(ly - 6270) <= 6:
            break
        else:
            cmd = "L" if (shot_tr and ly <= 6250) else "-"
        r.step(cmd)
    r.step("L", 35)
    r.path(((3656, 6196), (3704, 6196)), max_f=140, tol=2)
    if not r.wait_room(0x00B7, "U", max_f=180, align_x=3704):
        raise TimeoutError(f"0x00C7: failed to enter 0x00B7 Roller Room (rm=0x{r.room():04X} xy={r.xy()})")
    return "d6_c6_c7_4torches_to_b7"


def _leg_02_b7_key1_to_b6(r: _Runner) -> str:
    """0x00B7 Roller Room Key #1 -> 0x00C7 magic pot refill -> 0x00C6 NW locked door -> 0x00B6 SW."""
    def wait_spr(stype: int, axis: int, cond: Callable[[int, int], bool]) -> None:
        prev = None
        for _ in range(260):
            sp = [s for s in active_sprites(r.env) if int(s.sprite_type) == stype]
            if sp:
                v = int(sp[0].x) if axis == 0 else int(sp[0].y)
                if prev is not None and cond(v, prev):
                    return
                prev = v
            r.step("-")

    # 1. Dodge lower roller 0x5d via far-left lower pocket (3626, 5976)
    r.astar_walk(3704, 6048, max_f=140, tol=2)
    wait_spr(0x5D, 1, lambda y, py: y <= 5940)
    r.path(((3704, 5996), (3626, 5996), (3626, 5976)), max_f=140, tol=2)
    # 2. Cross to mid-left pocket (3626, 5888) then straight to upper-right safe pocket (3778, 5796)
    wait_spr(0x5D, 1, lambda y, py: y >= 5995)
    r.astar_walk(3626, 5888, max_f=180, tol=3)
    r.astar_walk(3778, 5796, max_f=220, tol=3)
    # 3. Follow behind 0x5f moving LEFT past x <= 3735 -> chest #2 (Small Key #1)
    wait_spr(0x5F, 0, lambda x, px: x < px and x <= 3735)
    r.path(((3692, 5796), (3692, 5740), (3728, 5740), (3728, 5724)), max_f=180, tol=2)
    r.step("U", 4); r.step("A", 3); r.step("-", 60); r.advance_dialogue()
    if int(r.wram()[0xF36F]) < 1:
        raise TimeoutError(f"0x00B7: failed to obtain Small Key #1 (xy={r.xy()} hp={r.hp()})")
    # 4. Return to upper-right safe pocket when 0x5f is far left (x <= 3662)
    r.path(((3728, 5740), (3692, 5740)), max_f=120, tol=2)
    wait_spr(0x5F, 0, lambda x, px: x <= 3662)
    r.path(((3692, 5796), (3778, 5796)), max_f=140, tol=2)
    # 5. Return to lower-left safe pocket (3626, 5984) -> exit south to 0x00C7
    wait_spr(0x5F, 0, lambda x, px: x < px and x <= 3745)
    r.astar_walk(3626, 5984, max_f=240, tol=3)
    wait_spr(0x5D, 1, lambda y, py: y <= 5935)
    r.path(((3626, 5996), (3704, 5996), (3704, 6088)), max_f=220, tol=3)
    if not r.wait_room(0x00C7, "D", max_f=180, align_x=3704):
        raise TimeoutError(f"0x00B7: failed to exit south to 0x00C7 (rm=0x{r.room():04X} xy={r.xy()} hp={r.hp()})")
    # Refill full magic from 0x00C7 NW pots at (3632, 6304) & (3632, 6320)
    r.astar_walk(3632, 6288, max_f=240, tol=2)
    r.step("D", 4); r.step("A", 3); r.step("-", 24); r.step("A", 3); r.step("-", 10)
    r.walk_direct(3632, 6304, max_f=90, tol=2)
    r.step("D", 4); r.step("A", 3); r.step("-", 24); r.step("A", 3); r.step("-", 10)
    r.step("-", 90)
    r.astar_walk(3616, 6264, max_f=240, tol=4)
    if not r.wait_room(0x00C6, "L", max_f=180, align_y=6264):
        raise TimeoutError(f"0x00C7: failed to return west to 0x00C6 (rm=0x{r.room():04X} xy={r.xy()})")
    # Ride Somaria platform from NE-east (49,21) -> U -> L to NW-north locked door (21,16)
    r.equip(ITEM_SOMARIA)
    for _ in range(4):
        r.astar_walk(3488, 6304, max_f=160, tol=2)
        r.step("L", 2); r.step("Y", 3); r.step("-", 12)
        for _ in range(35):
            r.step("L")
            if r.xy()[0] <= 3466:
                break
        if r.xy()[0] <= 3466:
            break
    for _ in range(420):
        lx, ly = r.xy()
        if ly > 6266:
            r.step("U")
        elif lx > 3244:
            r.step("L")
        else:
            break
    for _ in range(90):
        r.step("U")
        if r.xy()[1] <= 6212:
            break
    r.astar_walk(3192, 6192, max_f=160, tol=2)
    if not r.wait_room(0x00B6, "U", max_f=240, align_x=3192):
        raise TimeoutError(f"0x00C6: failed to unlock NW door to 0x00B6 SW (rm=0x{r.room():04X} xy={r.xy()} k={int(r.wram()[0xF36F])})")
    return "b7_key1_magic_to_b6"


def _leg_03_b6_pokey_chomps_to_15(r: _Runner) -> str:
    """0x00B6 SW Pokey Key #2 -> 0x00B6 NW Chain Chomps Key #3 -> stairs to B1 0x0015 Pipes."""
    # Kill key-holding Pokey (0xC7) from distance with Fire Rod (phase-searched for max HP & magic!)
    s0, n0, hp0 = r.env.em.get_state(), len(r.actions), r.hp()
    best_sc, best_st, best_tail = (-1, -1), None, None
    for wf in (0, 12, 24, 36, 48, 60):
        r.env.em.set_state(s0)
        del r.actions[n0:]
        if wf:
            r.step("-", wf)
        r.equip(ITEM_FIRE_ROD)
        for _ in range(420):
            w = r.wram()
            if int(w[0xF36F]) >= 1:
                break
            ks = [s for s in active_sprites(r.env) if int(s.sprite_type) == 0xE4 and int(w[0x0DD0 + s.slot]) == 9]
            if ks:
                r.walk_direct(int(ks[0].x), int(ks[0].y) - 6, max_f=30, tol=1)
                r.step("U", 4)
                continue
            en = [s for s in active_sprites(r.env) if int(s.sprite_type) in (0xC7, 0x8F) and int(w[0x0DD0 + s.slot]) == 9 and s.y >= 5900 and s.x <= 3320]
            if not en:
                r.step("-", 4)
                continue
            lx, ly = r.xy()
            pok = [s for s in en if int(w[0x0CBA + s.slot]) == 1] or [s for s in en if int(s.sprite_type) == 0xC7] or en
            t = pok[0]
            dx, dy = int(t.x) - lx, int(t.y) - ly
            if abs(dx) <= 12 and abs(dy) >= 24:
                r.step("U" if dy < 0 else "D", 1); r.step("Y", 2); r.step("-", 18)
            elif max(abs(dx), abs(dy)) <= 24:
                r.step(_dir_chord(dx, dy), 2); r.step("B", 2); r.step("-", 8)
            else:
                r.step(_steer_xy(int(t.x) - lx, 6088 - ly, dead=3), 2)
        if int(r.wram()[0xF36F]) >= 1 and r.hp() > 0:
            sc = (r.hp(), r.magic())
            if sc > best_sc:
                best_sc, best_st, best_tail = sc, r.env.em.get_state(), list(r.actions[n0:])
                if r.hp() >= hp0 and r.magic() >= 88:
                    break
    if best_st is None or best_tail is None:
        raise TimeoutError(f"0x00B6 SW: failed to get Pokey Key #2 (hp={r.hp()})")
    r.env.em.set_state(best_st)
    del r.actions[n0:]
    r.actions.extend(best_tail)
    r.astar_walk(3192, 5940, max_f=180, tol=2)
    r.cross_quad("U", 3192, 5830, max_f=180)
    # Phase-search Chain Chomp timing inside 0x00B6 NW (safe entrance threshold) to maximize surviving HP
    s0, n0 = r.env.em.get_state(), len(r.actions)
    best_hp, best_st, best_tail = -1, None, None
    for wf in (0, 15, 30, 45, 60, 75, 90, 105, 120):
        r.env.em.set_state(s0)
        del r.actions[n0:]
        if wf:
            r.step("-", wf)
        try:
            # 0x00B6 NW: Flip crystal switch 0->1 with Bow, push left wooden block RIGHT to spawn Key #3 chest, flip 1->0
            r.equip(ITEM_BOW)
            r.path(((3192, 5774), (3116, 5774)), max_f=100, tol=1)
            r.step("U", 2); r.step("Y", 3)
            r.walk_direct(3096, 5774, max_f=40, tol=2)
            for _ in range(40):
                if int(r.wram()[0xC172]) == 1:
                    break
                r.step("-")
            r.path(((3116, 5792), (3144, 5792)), max_f=90, tol=2)
            r.step("R", 55)
            if int(read_room_tiles(r.env.get_ram(), 0)[10, 15]) != 0x58:
                continue
            r.path(((3116, 5792), (3116, 5774)), max_f=90, tol=1)
            r.step("U", 2); r.step("Y", 3)
            r.walk_direct(3096, 5774, max_f=40, tol=2)
            for _ in range(40):
                if int(r.wram()[0xC172]) == 0:
                    break
                r.step("-")
            r.walk_direct(3096, 5720, max_f=90, tol=2)
            r.astar_walk(3192, 5724, max_f=140, tol=2)
            r.walk_direct(3192, 5724, max_f=60, tol=2)
            r.step("U", 4); r.step("A", 3); r.step("-", 60); r.advance_dialogue()
            if int(r.wram()[0xF36F]) < 1:
                continue
            r.path(((3168, 5724), (3168, 5684), (3192, 5684)), max_f=100, tol=2)
            for _ in range(360):
                r.step("U" if r.room() == 0x00B6 else "-")
                if r.room() == 0x0015 and int(r.wram()[0x11]) == 0 and int(r.wram()[0x5D]) == 0:
                    break
            if r.room() == 0x0015 and r.hp() > 0:
                if r.hp() > best_hp:
                    best_hp, best_st, best_tail = r.hp(), r.env.em.get_state(), list(r.actions[n0:])
                    if best_hp >= 60:
                        break
        except Exception:
            continue
    if best_st is None or best_tail is None:
        raise TimeoutError(f"0x00B6 NW: failed to descend stairs to 0x0015 across all Chomp phases")
    r.env.em.set_state(best_st)
    del r.actions[n0:]
    r.actions.extend(best_tail)
    return "b6_pokey_chomps_to_15"


def _leg_04_15_13_14_bigkey(r: _Runner) -> str:
    """0x0015 Pipes -> 0x0014 -> 0x0013 Pokey Key #4 -> 0x0014 Big Key Chest ($F366 & 0x0008)."""
    r.walk_direct(2712, 576, max_f=80, tol=2)
    for _ in range(120):
        af = [s for s in active_sprites(r.env) if s.slot == 6]
        if not af or abs(int(af[0].x) - 2712) > 36 or abs(int(af[0].y) - 640) > 36:
            break
        r.step("-")
    r.step("D", 70)
    r.astar_walk(2920, 640, max_f=240, tol=3)
    r.astar_walk(2920, 816, max_f=220, tol=3)
    r.astar_walk(2976, 896, max_f=220, tol=3)
    for _ in range(120):
        r.step("D")
        if int(r.wram()[0xEE]) == 0 and r.xy()[1] >= 944:
            break
    r.walk_direct(2960, 952, max_f=60, tol=2)
    prev, still = None, 0
    for f in range(600):
        r.step("L" if f < 30 else "-")
        cur = r.xy()
        if f > 40 and cur == prev:
            still += 1
            if still >= 8:
                break
        else:
            still = 0
        prev = cur
    r.walk_direct(2616, 632, max_f=90, tol=2)
    if not r.wait_room(0x0014, "L", max_f=180, align_y=632):
        raise TimeoutError(f"0x0015 NW: failed to enter 0x0014 NE (rm=0x{r.room():04X} xy={r.xy()})")
    _ride_pipe(r, 2492, 684, "D")
    r.walk_direct(2088, 632, max_f=90, tol=2)
    if not r.wait_room(0x0013, "L", max_f=180, align_y=632):
        raise TimeoutError(f"0x0014 NW: failed to enter 0x0013 NE (rm=0x{r.room():04X} xy={r.xy()})")
    r.path(((1864, 632), (1864, 756)), max_f=180, tol=2)
    if int(r.wram()[0xC172]) == 0:
        r.step("D", 2); r.step("B", 2); r.step("-", 25)
    r.walk_direct(1880, 756, max_f=60, tol=2)
    r.cross_quad("D", 1880, 848, max_f=160)
    # Kill Pokey (0xC7) for Small Key #4 with Fire Rod (stay south of 0x66 belt at y=808..823!)
    st_se, n_se = r.env.em.get_state(), len(r.actions)
    best_hp, best_st, best_tail = -1, None, None
    for wf in (0, 12, 24, 36, 48):
        r.env.em.set_state(st_se)
        del r.actions[n_se:]
        if wf:
            r.step("-", wf)
        r.equip(ITEM_FIRE_ROD)
        r.walk_direct(1880, 856, max_f=60, tol=2)
        for _ in range(520):
            w = r.wram()
            if int(w[0x10]) == 0x12 or r.hp() <= 0:
                break
            if int(w[0xF36F]) >= 1:
                break
            ks = [s for s in active_sprites(r.env) if int(s.sprite_type) == 0xE4 and int(w[0x0DD0 + s.slot]) == 9]
            if ks:
                # Also grab any dropped fairy/heart nearby!
                r.walk_direct(int(ks[0].x), int(ks[0].y) - 6, max_f=40, tol=1)
                r.step("U", 4)
                continue
            pok = [s for s in active_sprites(r.env) if int(s.sprite_type) == 0xC7 and int(w[0x0DD0 + s.slot]) == 9]
            if not pok:
                r.step("-", 4)
                continue
            t = pok[0]
            lx, ly = r.xy()
            dx, dy = int(t.x) - lx, int(t.y) - ly
            if r.magic() >= 16:
                if abs(dx) <= 12 and abs(dy) >= 24:
                    r.step("D" if dy > 0 else "U", 1); r.step("Y", 2); r.step("-", 20)
                elif abs(dy) <= 12 and abs(dx) >= 24:
                    r.step("R" if dx > 0 else "L", 1); r.step("Y", 2); r.step("-", 20)
                elif max(abs(dx), abs(dy)) < 28:
                    # Retreat away from Pokey while staying south of y=836
                    rx = -dx if abs(dx) >= abs(dy) else (1960 - lx)
                    ry = max(848, ly + (-dy if dy < 0 else 16)) - ly
                    r.step(_steer_xy(rx, ry, dead=2), 3)
                else:
                    # Line up on x=t.x while staying at y=856 (or y=912 if pokey is near y=856)
                    ty = 916 if abs(int(t.y) - 856) < 28 else 856
                    r.step(_steer_xy(int(t.x) - lx, ty - ly, dead=3), 2)
            else:
                r.equip(ITEM_HAMMER)
                if max(abs(dx), abs(dy)) <= 26:
                    r.step(_dir_chord(dx, dy), 1); r.step("Y", 2); r.step("-", 10)
                else:
                    r.step(_steer_xy(dx, dy, dead=3), 2)
        if int(r.wram()[0xF36F]) >= 1 and r.hp() > 0:
            # Grab any fairy/heart drop before leaving
            w = r.wram()
            heals = [s for s in active_sprites(r.env) if int(s.sprite_type) in (0xD8, 0xE3) and int(w[0x0DD0 + s.slot]) == 9]
            if heals:
                r.walk_direct(int(heals[0].x), int(heals[0].y) - 6, max_f=50, tol=2)
            if r.hp() > best_hp:
                best_hp, best_st, best_tail = r.hp(), r.env.em.get_state(), list(r.actions[n_se:])
                if best_hp >= 56:
                    break
    if best_st is None or best_tail is None:
        raise TimeoutError(f"0x0013 SE: failed to get Pokey Key #4 (hp={r.hp()})")
    r.env.em.set_state(best_st)
    del r.actions[n_se:]
    r.actions.extend(best_tail)
    if r.xy()[1] < 832:
        r.step("D", 35)
    r.astar_walk(1880, 848, max_f=140, tol=2)
    r.astar_walk(2000, 848, max_f=160, tol=2)
    r.astar_walk(2000, 888, max_f=120, tol=2)
    for _ in range(240):
        if r.room() == 0x0014 and int(r.wram()[0x11]) == 0:
            break
        if int(r.wram()[0x11]) != 0:
            r.step("-")
        else:
            ly = r.xy()[1]
            r.step(("U" if ly > 888 else "D") if abs(ly - 888) > 2 else "R")
    if r.room() != 0x0014:
        raise TimeoutError(f"0x0013 SE: failed to unlock door to 0x0014 SW-West (rm=0x{r.room():04X} xy={r.xy()})")
    _ride_pipe(r, 2144, 888, "R")
    r.astar_walk(2260, 720, max_f=120, tol=2)
    r.walk_direct(2260, 712, max_f=60, tol=2)
    r.step("U", 4); r.step("A", 3); r.step("-", 60); r.advance_dialogue()
    if (_u16(r.wram(), 0xF366) & TROCK_BIG_KEY_MASK) != TROCK_BIG_KEY_MASK:
        raise TimeoutError(f"0x0014: failed to obtain Big Key (bk=0x{_u16(r.wram(), 0xF366):04X} xy={r.xy()})")
    return "15_13_pokey_14_bigkey"


def _leg_05_14_magic_24_mirror_to_04(r: _Runner) -> str:
    """0x0015 Full Magic -> 0x0024 Pokeys -> 0x0023 bomb -> OW 0x45 -> 0x0024 Mirror Shield -> Big Key Door -> 0x0004."""
    _ride_pipe(r, 2292, 780, "D")
    r.astar_walk(2520, 888, max_f=120, tol=2)
    if not r.wait_room(0x0015, "R", max_f=180, align_y=888):
        raise TimeoutError(f"0x0014 SE: failed to enter 0x0015 SW (rm=0x{r.room():04X})")
    _ride_pipe(r, 2636, 916, "U")
    # Grab Full Magic decanter (0xE0) from center island pot
    r.walk_direct(2840, 704, max_f=80, tol=2)
    r.step("U", 4); r.step("A", 3); r.step("-", 22); r.step("A", 3); r.step("-", 10)
    r.walk_direct(2856, 704, max_f=60, tol=2)
    r.step("U", 4); r.step("A", 3); r.step("-", 22); r.step("A", 3); r.step("-", 10)
    r.walk_direct(2848, 688, max_f=60, tol=2)
    r.step("-", 90)
    # Jump east off center island -> SE stairs -> Pipe 0xB1 -> NW -> 0x0014 NE-Left -> 0x0024 NW
    r.walk_direct(2864, 720, max_f=60, tol=2)
    r.step("R", 35)
    r.astar_walk(2920, 816, max_f=220, tol=3)
    r.astar_walk(2976, 896, max_f=220, tol=3)
    for _ in range(120):
        r.step("D")
        if int(r.wram()[0xEE]) == 0 and r.xy()[1] >= 944:
            break
    r.walk_direct(2960, 952, max_f=60, tol=2)
    prev, still = None, 0
    for f in range(600):
        r.step("L" if f < 30 else "-")
        cur = r.xy()
        if f > 40 and cur == prev:
            still += 1
            if still >= 8:
                break
        else:
            still = 0
        prev = cur
    r.walk_direct(2616, 632, max_f=90, tol=2)
    if not r.wait_room(0x0014, "L", max_f=180, align_y=632):
        raise TimeoutError("0x0015 NW: failed to re-enter 0x0014 NE")
    _ride_pipe(r, 2448, 636, "D")
    r.astar_walk(2168, 992, max_f=140, tol=2)
    if not r.wait_room(0x0024, "D", max_f=180, align_x=2168):
        raise TimeoutError("0x0014 SW: failed to enter 0x0024 NW")
    # Kill the 2 Pokeys in 0x0024 NW with Fire Rod to open shutters
    r.equip(ITEM_FIRE_ROD)
    for _ in range(420):
        w = r.wram()
        if int(read_room_tiles(r.env.get_ram(), 0)[28, 15]) != 0xFA:
            break
        poks = [s for s in active_sprites(r.env) if int(s.sprite_type) == 0xC7 and int(w[0x0DD0 + s.slot]) == 9]
        if not poks:
            r.step("-", 4)
            continue
        lx, ly = r.xy()
        t = min(poks, key=lambda s: abs(int(s.x) - lx) + abs(int(s.y) - ly))
        dx, dy = int(t.x) - lx, int(t.y) - ly
        if abs(dx) <= 12 and abs(dy) >= 20:
            r.step("D" if dy > 0 else "U", 1); r.step("Y", 2); r.step("-", 18)
        else:
            r.step(_steer_xy(int(t.x) - lx, 1072 - ly, dead=3), 2)
    # 0x0024 SW -> 0x0023 -> bomb south wall -> OW 0x45 ledge -> 0x0024 SE Big Chest (Mirror Shield)
    r.astar_walk(2168, 1244, max_f=180, tol=3)
    r.cross_quad("D", 2168, 1344, max_f=160)
    r.astar_walk(2088, 1400, max_f=180, tol=3)
    if not r.wait_room(0x0023, "L", max_f=180, align_y=1400):
        raise TimeoutError("0x0024 SW: failed to enter 0x0023")
    r.walk_direct(1944, 1418, max_f=90, tol=2)
    r.step("D", 6); r.step("A", 3); r.step("-", 20); r.step("A", 3); r.step("-", 6)
    r.equip(ITEM_BOMBS)
    r.path(((1944, 1472), (1912, 1472)), max_f=100, tol=2)
    r.step("D", 2); r.step("Y", 3)
    r.walk_direct(1944, 1472, max_f=60, tol=2)
    r.step("-", 110)
    r.walk_direct(1912, 1472, max_f=60, tol=2)
    for _ in range(240):
        r.step("D")
        if int(r.wram()[0x1B]) == 0 and int(r.wram()[0x10]) == 0x09 and int(r.wram()[0x11]) == 0:
            break
    for _ in range(120):
        r.step("D")
        if r.xy()[1] >= 374:
            break
    for _ in range(180):
        r.step("R")
        if r.xy()[0] >= 3448:
            break
    for _ in range(120):
        r.step("U")
        if int(r.wram()[0x1B]) == 1 and int(r.wram()[0x10]) == 0x07 and int(r.wram()[0x11]) == 0:
            break
    if r.room() != 0x0024:
        raise TimeoutError(f"OW 0x45: failed to enter 0x0024 SE (in={r.wram()[0x1B]} rm=0x{r.room():04X} xy={r.xy()})")
    r.equip(ITEM_HOOKSHOT)
    r.walk_direct(2424, 1468, max_f=120, tol=2)
    r.step("U", 3); r.step("Y", 3); r.step("-", 55)
    r.step("U", 8); r.step("A", 3); r.step("-", 60); r.advance_dialogue()
    if int(r.wram()[0xF35A]) < 3:
        raise TimeoutError(f"0x0024 SE: failed to obtain Mirror Shield (sh={r.wram()[0xF35A]} xy={r.xy()})")
    # 0x0024 SE -> 0x0024 NE -> Big Key Door -> 0x0014 SE -> Pipe -> 0x0004 Crystaroller
    r.astar_walk(2424, 1320, max_f=180, tol=3)
    r.cross_quad("U", 2424, 1220, max_f=180)
    # 0x60 roller moves left from x=2473; wait 35f then walk up right side (y=1128 clears row 10 wall)
    r.step("-", 35)
    r.path(((2460, 1216), (2460, 1128), (2424, 1128), (2424, 1076)), max_f=140, tol=2)
    if not r.wait_room(0x0014, "U", max_f=240, align_x=2424):
        raise TimeoutError(f"0x0024 NE: failed to unlock Big Key Door (rm=0x{r.room():04X} xy={r.xy()} hp={r.hp()})")
    _ride_pipe(r, 2400, 952, "L")
    r.astar_walk(2168, 576, max_f=140, tol=2)
    if not r.wait_room(0x0004, "U", max_f=180, align_x=2168):
        raise TimeoutError(f"0x0014 NW: failed to enter 0x0004 Crystaroller (rm=0x{r.room():04X} xy={r.xy()})")
    return "magic_24_mirror_shield_to_04"


def _leg_06_04_crystaroller_to_b5(r: _Runner) -> str:
    """0x0004 SW bomb wall -> 0x0004 NW Crystaroller Key #5 -> unlock stairs to B2 0x00B5 Dark Maze."""
    def wait_roller(cond: Callable[[int, int], bool]) -> None:
        prev = None
        for _ in range(300):
            sp = [s for s in active_sprites(r.env) if int(s.sprite_type) == 0x5F and int(s.x) < 2300]
            if sp:
                x = int(sp[0].x)
                if prev is not None and cond(x, prev):
                    return
                prev = x
            r.step("-")

    # 1. Bomb north cracked wall in 0x0004 SW while dodging Pokey along east edge (phase-searched for max HP)
    s0, n0 = r.env.em.get_state(), len(r.actions)
    best_hp, best_st, best_tail = -1, None, None
    for wf in (0, 15, 30, 45, 60):
        r.env.em.set_state(s0)
        del r.actions[n0:]
        if wf:
            r.step("-", wf)
        r.equip(ITEM_BOMBS)
        r.path(((2232, 448), (2232, 316), (2168, 312)), max_f=140, tol=2)
        r.step("U", 2); r.step("Y", 3)
        r.path(((2232, 316), (2232, 440)), max_f=100, tol=2)
        for _ in range(125):
            w = r.wram()
            if int(read_room_tiles(r.env.get_ram(), 0)[37, 15]) != 0xF1:
                break
            poks = [s for s in active_sprites(r.env) if int(s.sprite_type) == 0xC7 and int(w[0x0DD0 + s.slot]) == 9]
            lx, ly = r.xy()
            if poks and abs(int(poks[0].x) - lx) <= 36 and abs(int(poks[0].y) - ly) <= 36:
                r.step(_steer_xy(2232 - lx, (448 if int(poks[0].y) < 380 else 360) - ly, dead=2))
            else:
                r.step("-")
        if int(read_room_tiles(r.env.get_ram(), 0)[37, 15]) != 0xF1 and r.hp() > best_hp:
            best_hp, best_st, best_tail = r.hp(), r.env.em.get_state(), list(r.actions[n0:])
            if best_hp >= 20:
                break
    if best_st is not None and best_tail is not None:
        r.env.em.set_state(best_st)
        del r.actions[n0:]
        r.actions.extend(best_tail)
    # 2. Enter 0x0004 NW Crystaroller
    r.astar_walk(2168, 312, max_f=120, tol=2)
    r.cross_quad("U", 2168, 200, max_f=160)
    r.equip(ITEM_BOW)
    r.walk_direct(2192, 192, max_f=60, tol=2)
    # 3. Flip crystal switch 0->1 -> sprint into safe chest alcove -> Key #5
    wait_roller(lambda x, px: x > px and x >= 2200)
    r.walk_direct(2192, 136, max_f=60, tol=2)
    r.step("U", 2); r.step("Y", 3)
    r.walk_direct(2096, 136, max_f=140, tol=2)
    r.step("U", 4); r.step("A", 3); r.step("-", 60); r.advance_dialogue()
    if int(r.wram()[0xF36F]) < 1:
        raise TimeoutError(f"0x0004 NW: failed to obtain Crystaroller Key #5 (xy={r.xy()} hp={r.hp()})")
    # 4. Flip crystal switch 1->0 -> sprint north -> unlock stairs down to B2 0x00B5 Dark Maze
    wait_roller(lambda x, px: x > px and x >= 2145)
    r.walk_direct(2192, 136, max_f=90, tol=2)
    r.step("U", 2); r.step("Y", 3)
    r.path(((2192, 80), (2168, 80), (2168, 52)), max_f=160, tol=2)
    for _ in range(360):
        r.step("U" if r.room() == 0x0004 else "-")
        if r.room() == 0x00B5 and int(r.wram()[0x11]) == 0 and int(r.wram()[0x5D]) == 0:
            break
    if r.room() != 0x00B5:
        raise TimeoutError(f"0x0004 NW: failed to unlock stairs to B2 0x00B5 (rm=0x{r.room():04X} xy={r.xy()} hp={r.hp()})")
    return "04_crystaroller_key5_to_b5"


def _leg_07_b5_dark_maze_to_c5(r: _Runner) -> str:
    """0x00B5 Dark Maze: Center switch -> Right-Mid 2 Hearts + Full Magic -> South door to 0x00C5 Eye Bridge."""
    ox, oy = 2560, 5632

    def follow_somaria(turns: list[tuple[int, int, str]], goal_rc: tuple[int, int], step_off: str) -> None:
        idx = 1
        for _ in range(1400):
            if r.hp() <= 0:
                raise TimeoutError(f"0x00B5: died on Somaria rail to {goal_rc} (idx={idx} xy={r.xy()})")
            lx, ly = r.xy()
            cmd = "-"
            if idx < len(turns):
                tr, tc, ncmd = turns[idx]
                tx, ty = ox + tc * 8 - 4, oy + tr * 8 - 12
                if abs(lx - tx) <= 10 and abs(ly - ty) <= 10:
                    cmd = ncmd
                if abs(lx - tx) <= 3 and abs(ly - ty) <= 3:
                    r.step(ncmd, 14)
                    idx += 1
                    continue
            gr, gc = goal_rc
            gx, gy = ox + gc * 8 - 4, oy + gr * 8 - 12
            if idx >= len(turns) and abs(lx - gx) <= 4 and abs(ly - gy) <= 4:
                r.step(step_off, 45)
                return
            r.step(cmd)
        raise TimeoutError(f"0x00B5: timeout on Somaria rail to {goal_rc} (idx={idx} xy={r.xy()})")

    # 1. Ride NW (14,15) -> Center (33,33), lift pot 0x71 & step on permanent floor switch 0x23
    r.equip(ITEM_SOMARIA)
    r.walk_direct(2680, 5704, max_f=60, tol=2)
    r.step("D", 2); r.step("Y", 3); r.step("-", 14)
    for _ in range(30):
        r.step("D")
        if r.xy()[1] >= 5734:
            break
    r.step("D", 10)
    follow_somaria([(14, 15, "D"), (18, 15, "R"), (18, 19, "D"), (24, 19, "D"), (27, 27, "D")], (33, 33), "R")
    r.walk_direct(2852, 5878, max_f=60, tol=2)
    r.step("R", 4); r.step("A", 3); r.step("-", 22); r.step("A", 3); r.step("-", 10)
    r.walk_direct(2864, 5878, max_f=50, tol=2)
    r.step("-", 15)
    if int(read_room_tiles(r.env.get_ram(), 0)[59, 15]) != 0x82:
        raise TimeoutError(f"0x00B5: failed to open south shutter via Center switch (xy={r.xy()})")
    # 2. Ride Center (33,33) -> Right-Mid (33,49) for 2 Hearts + Full Magic (128) (phase-searched for 0-damage rail!)
    s0, n0, hp0 = r.env.em.get_state(), len(r.actions), r.hp()
    best_hp, best_st, best_tail = -1, None, None
    for wf in (0, 15, 30, 45, 60, 75, 90):
        r.env.em.set_state(s0)
        del r.actions[n0:]
        if wf:
            r.step("-", wf)
        try:
            r.walk_direct(2848, 5884, max_f=60, tol=2)
            r.step("L", 2); r.step("Y", 3); r.step("-", 14)
            for _ in range(35):
                r.step("L")
                if r.xy()[0] <= 2824:
                    break
            r.step("L", 10)
            follow_somaria(
                [(33, 33, "L"), (27, 27, "R"), (24, 32, "R"), (24, 38, "R"), (24, 41, "R"), (24, 45, "D"), (27, 45, "D"), (30, 45, "D"), (33, 45, "R")],
                (33, 49), "R",
            )
            if r.hp() > best_hp:
                best_hp, best_st, best_tail = r.hp(), r.env.em.get_state(), list(r.actions[n0:])
                if best_hp >= hp0:
                    break
        except Exception:
            continue
    if best_st is None or best_tail is None:
        raise TimeoutError("0x00B5: failed riding Somaria rail to Right-Mid across all phases")
    r.env.em.set_state(best_st)
    del r.actions[n0:]
    r.actions.extend(best_tail)
    for py in (5862, 5878, 5894):
        r.walk_direct(2988, py, max_f=60, tol=2)
        r.walk_direct(2996, py, max_f=60, tol=2)
        r.step("R", 4); r.step("A", 3); r.step("-", 22); r.step("A", 3); r.step("-", 10)
        r.walk_direct(3008, py, max_f=50, tol=2)
        r.step("-", 15)
    # 3. Ride Right-Mid (33,49) -> South (51,15) -> enter 0x00C5 Laser Eye Bridge
    r.walk_direct(2976, 5884, max_f=80, tol=2)
    r.step("L", 2); r.step("Y", 3); r.step("-", 14)
    for _ in range(35):
        r.step("L")
        if r.xy()[0] <= 2952:
            break
    r.step("L", 10)
    follow_somaria([(33, 49, "L"), (33, 45, "D"), (41, 45, "L"), (41, 41, "D"), (44, 41, "L"), (44, 32, "L"), (44, 27, "L")], (51, 15), "D")
    r.walk_direct(2680, 6084, max_f=60, tol=2)
    if not r.wait_room(0x00C5, "D", max_f=220, align_x=2680):
        raise TimeoutError(f"0x00B5: failed to enter 0x00C5 Eye Bridge (rm=0x{r.room():04X} xy={r.xy()})")
    return "b5_dark_maze_refill_to_c5"


def _leg_08_c5_d5_key6_to_c4(r: _Runner) -> str:
    """0x00C5 Laser Bridge -> 0x00D5 Bottom-Left Key #6 (Mirror Shield moonwalk) -> unlock 0x00C4."""
    # 1. Cross 0x00C5 Laser Bridge south to 0x00D5 (phase-searched for 0-damage laser dodge)
    s0, n0, hp0 = r.env.em.get_state(), len(r.actions), r.hp()
    best_hp, best_st, best_tail = -1, None, None
    for wf in (0, 15, 30, 45, 60):
        r.env.em.set_state(s0)
        del r.actions[n0:]
        if wf:
            r.step("-", wf)
        r.walk_direct(2680, 6450, max_f=320, tol=2)
        r.step("D", 2); r.step("B", 2); r.step("-", 6)
        r.path(((2680, 6524), (2712, 6524), (2712, 6588), (2680, 6588)), max_f=240, tol=2)
        if r.wait_room(0x00D5, "D", max_f=180, align_x=2680) and r.hp() > best_hp:
            best_hp, best_st, best_tail = r.hp(), r.env.em.get_state(), list(r.actions[n0:])
            if best_hp >= hp0:
                break
    if best_st is None or best_tail is None:
        raise TimeoutError(f"0x00C5: failed to enter 0x00D5 Eye Bridge chests (rm=0x{r.room():04X} xy={r.xy()})")
    r.env.em.set_state(best_st)
    del r.actions[n0:]
    r.actions.extend(best_tail)
    # 2. Knock Hardhat Beetle 0x26 away & open Bottom-Left chest for Small Key #6
    r.walk_direct(2680, 6968, max_f=320, tol=2)
    r.step("L", 2); r.step("B", 2); r.step("-", 10)
    r.path(((2680, 6984), (2608, 6984), (2608, 6964)), max_f=200, tol=2)
    r.step("U", 4); r.step("A", 3); r.step("-", 60); r.advance_dialogue()
    if int(r.wram()[0xF36F]) < 1:
        raise TimeoutError(f"0x00D5: failed to obtain Eye Bridge Key #6 (xy={r.xy()} hp={r.hp()})")
    # 3. Moonwalk R+B (face D -> Mirror Shield blocks left laser!) back to main bridge -> north to 0x00C5
    r.walk_direct(2608, 6984, max_f=50, tol=1)
    r.step("D", 2); r.step("B", 2)
    for _ in range(110):
        lx, ly = r.xy()
        if lx >= 2680:
            break
        r.step("R+B" if abs(ly - 6984) <= 2 else ("U+B" if ly > 6984 else "D+B"))
    for _ in range(50):
        lx, ly = r.xy()
        if ly <= 6958:
            break
        r.step("U+B" if abs(lx - 2680) <= 2 else ("L+B" if lx > 2680 else "R+B"))
    r.step("-", 2)
    r.walk_direct(2680, 6700, max_f=320, tol=2)
    if not r.wait_room(0x00C5, "U", max_f=180, align_x=2680):
        raise TimeoutError(f"0x00D5: failed to return north to 0x00C5 (rm=0x{r.room():04X} xy={r.xy()})")
    # 4. Unlock 0x00C5 west Small Key Door to 0x00C4
    r.path(((2712, 6584), (2712, 6524), (2604, 6524)), max_f=220, tol=2)
    if not r.wait_room(0x00C4, "L", max_f=240, align_y=6520):
        raise TimeoutError(f"0x00C5: failed to unlock west door to 0x00C4 (rm=0x{r.room():04X} xy={r.xy()} k={int(r.wram()[0xF36F])})")
    return "c5_d5_key6_mirror_to_c4"


def _leg_09_c4_b4_to_a4_boss(r: _Runner) -> str:
    """0x00C4 3-flip Bow pyramid -> 0x00B4 Heart + Magic pots + Somaria rail -> Big Key Door -> 0x00A4 Trinexx."""
    # 1. 0x00C4 3-flip Bow solution (bypasses Pokey & west half; phase-searched for 0-damage start)
    s0, n0, hp0 = r.env.em.get_state(), len(r.actions), r.hp()
    best_hp, best_st, best_tail = -1, None, None
    for wf in (0, 15, 30, 45):
        r.env.em.set_state(s0)
        del r.actions[n0:]
        if wf:
            r.step("-", wf)
        r.equip(ITEM_BOW)
        r.astar_walk(2496, 6512, max_f=100, tol=2)
        r.step("D", 2); r.step("Y", 3)
        for _ in range(55):
            if int(r.wram()[0xC172]) == 1:
                break
            r.step("-")
        r.astar_walk(2368, 6376, max_f=360, tol=3)
        r.step("R", 2); r.step("Y", 3)
        for _ in range(55):
            if int(r.wram()[0xC172]) == 0:
                break
            r.step("-")
        r.astar_walk(2360, 6296, max_f=240, tol=2)
        r.step("L", 2); r.step("Y", 3)
        for _ in range(90):
            if int(r.wram()[0xC172]) == 1:
                break
            r.step("-")
        r.astar_walk(2296, 6196, max_f=320, tol=3)
        for _ in range(280):
            r.step("U" if r.room() == 0x00C4 else "-")
            if r.room() == 0x00B4 and int(r.wram()[0x11]) == 0 and int(r.wram()[0x5D]) == 0:
                break
        if r.room() == 0x00B4 and r.hp() > best_hp:
            best_hp, best_st, best_tail = r.hp(), r.env.em.get_state(), list(r.actions[n0:])
            if best_hp >= hp0:
                break
    if best_st is None or best_tail is None:
        raise TimeoutError(f"0x00C4: failed to enter 0x00B4 pre-boss room (rm=0x{r.room():04X} xy={r.xy()})")
    r.env.em.set_state(best_st)
    del r.actions[n0:]
    r.actions.extend(best_tail)
    # 2. Lift 0x00B4 entry pots for Heart + Full Magic (128)
    for tx in (2240, 2224):
        r.astar_walk(tx, 6064, max_f=120, tol=2)
        r.walk_direct(tx, 6064, max_f=50, tol=2)
        r.step("D", 4); r.step("A", 3); r.step("-", 22); r.step("A", 3); r.step("-", 10)
        r.walk_direct(tx, 6076, max_f=40, tol=2)
        r.step("-", 25)
    # 3. Ride straight vertical Somaria rail north -> unlock Big Key Door -> enter 0x00A4 Trinexx
    r.equip(ITEM_SOMARIA)
    r.astar_walk(2180, 6064, max_f=160, tol=2)
    r.walk_direct(2180, 6064, max_f=60, tol=2)
    r.step("U", 2); r.step("Y", 3); r.step("-", 14)
    for _ in range(420):
        r.step("U")
        if r.xy()[1] <= 5728:
            break
    r.astar_walk(2168, 5684, max_f=120, tol=2)
    for _ in range(260):
        r.step("U" if r.room() == 0x00B4 else "-")
        if r.room() == 0x00A4 and int(r.wram()[0x11]) == 0 and int(r.wram()[0x5D]) == 0:
            break
    if r.room() != 0x00A4:
        raise TimeoutError(f"0x00B4: failed to unlock Big Key Door to 0x00A4 Trinexx (rm=0x{r.room():04X} xy={r.xy()})")
    return "c4_b4_pots_somaria_to_a4"


def _leg_10_a4_trinexx_to_ow47(r: _Runner) -> str:
    """0x00A4 Trinexx (Fire Head -> Ice Head -> Worm) -> Heart Container -> Crystal 7 -> OW 0x47."""
    return play_trinexx_to_ow47(r)


@dataclass(frozen=True)
class TrockLegSpec:
    name: str
    fn: Callable[[_Runner], str]


TROCK_SPECS: tuple[TrockLegSpec, ...] = (
    TrockLegSpec("01_d6_c6_c7_to_b7", _leg_01_d6_c6_c7_to_b7),
    TrockLegSpec("02_b7_key1_to_b6", _leg_02_b7_key1_to_b6),
    TrockLegSpec("03_b6_pokey_chomps_to_15", _leg_03_b6_pokey_chomps_to_15),
    TrockLegSpec("04_15_13_14_bigkey", _leg_04_15_13_14_bigkey),
    TrockLegSpec("05_14_magic_24_mirror_to_04", _leg_05_14_magic_24_mirror_to_04),
    TrockLegSpec("06_04_crystaroller_to_b5", _leg_06_04_crystaroller_to_b5),
    TrockLegSpec("07_b5_dark_maze_to_c5", _leg_07_b5_dark_maze_to_c5),
    TrockLegSpec("08_c5_d5_key6_to_c4", _leg_08_c5_d5_key6_to_c4),
    TrockLegSpec("09_c4_b4_to_a4_boss", _leg_09_c4_b4_to_a4_boss),
    TrockLegSpec("10_a4_trinexx_to_ow47", _leg_10_a4_trinexx_to_ow47),
)


def _run_spec(session: Any, spec: TrockLegSpec, *, jobs: int = DEFAULT_JOBS) -> tuple[str, int]:
    _ = jobs
    if spec.name == "10_a4_trinexx_to_ow47":
        from alttp.routes.runtime import commit_runner
        return commit_runner(session, spec.fn, spec.name, waits=(0,))
    return _commit_runner(session, spec.fn, spec.name)


def _make_leg_fn(spec: TrockLegSpec) -> Callable[[Any], None]:
    def _fn(session: Any, *, jobs: int = DEFAULT_JOBS) -> None:
        _run_spec(session, spec, jobs=jobs)
    _fn.__name__ = f"play_trock_{spec.name}"
    return _fn


TROCK_LEGS: tuple[tuple[str, Callable[[Any], None]], ...] = tuple((s.name, _make_leg_fn(s)) for s in TROCK_SPECS)


def play_turtle_rock(session: Any, *, jobs: int = DEFAULT_JOBS) -> None:
    """Clear all Turtle Rock legs continuously from ``0x00D6`` to OW ``0x47``."""
    for spec in TROCK_SPECS:
        _run_spec(session, spec, jobs=jobs)


def verify_turtle_rock_replay(
    actions: np.ndarray, *, start_state: Path = START_STATE, save_final_state: Path | None = None,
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
            "dark_world": bool(wram[0xF3CA]), "mirror_shield": int(wram[0xF35A]),
            "big_key": _u16(wram, 0xF366), "crystals": int(wram[0xF37A]), "magic": int(wram[0xF36E]),
        })
        if save_final_state is not None:
            save_state_file(save_final_state, bytes(env.em.get_state()))
    finally:
        restore()
        env.close()
    checks = {
        "zero_state_loads": counters["state_loads"] == 0, "zero_ram_writes": counters["ram_writes"] == 0,
        "zero_deaths": deaths == 0, "outdoors": bool(summary["indoors"]) is False,
        "dark_world": bool(summary["dark_world"]) is True, "screen_0x47": int(summary["screen_id"]) == 0x47,
        "has_control": bool(summary["has_control"]) is True,
        "big_key": (int(summary["big_key"]) & TROCK_BIG_KEY_MASK) == TROCK_BIG_KEY_MASK,
        "mirror_shield_ge_3": int(summary["mirror_shield"]) >= 3,
        "crystal_7": (int(summary["crystals"]) & CRYSTAL_7_MASK) == CRYSTAL_7_MASK,
        "hp_gt_0": int(summary["hp"]) > 0,
    }
    return {
        "ok": all(checks.values()), "checks": checks, "frames": int(len(actions)),
        "min_hp": int(min_hp), "deaths": deaths, "counters": counters, "final": summary,
    }


def _run_cli() -> None:
    p = argparse.ArgumentParser(description="Build/run Turtle Rock clean NMG legs")
    p.add_argument("--start", type=int, default=1)
    p.add_argument("--end", type=int, default=len(TROCK_SPECS))
    p.add_argument("--jobs", type=int, default=DEFAULT_JOBS)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--init-dev-state", action="store_true")
    p.add_argument("--start-state", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=RECORDING_DIR)
    args = p.parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    start_state = args.start_state if args.start_state is not None else ensure_dev_start_state(force=args.init_dev_state)
    jobs = max(1, min(int(args.jobs), DEFAULT_JOBS))
    if args.verify:
        full_acts = np.concatenate([np.load(out_dir / f"{s.name}.npz")["actions"] for s in TROCK_SPECS], axis=0)
        np.savez_compressed(out_dir / "turtle_rock_full.npz", actions=full_acts)
        res = verify_turtle_rock_replay(full_acts, start_state=start_state, save_final_state=out_dir / "turtle_rock_done_ow47.state")
        (out_dir / "summary.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print("VERIFY:", json.dumps(res, indent=2), flush=True)
        if not res["ok"]:
            raise SystemExit(1)
        return
    prog_path = out_dir / "progress.json"
    progress: dict[str, Any] = json.loads(prog_path.read_text(encoding="utf-8")) if prog_path.exists() else {"legs": {}}
    prev_state = start_state if args.start <= 1 else (out_dir / f"{TROCK_SPECS[args.start - 2].name}.state")
    env = make_alttp_env("NONE")
    env.reset()
    env.em.set_state(load_state_file(prev_state))
    session = ControllerSession(env)
    try:
        for idx in range(args.start, args.end + 1):
            spec = TROCK_SPECS[idx - 1]
            hp0, before = int(session.wram()[0xF36D]), session.frame_count
            print(f"[trock] leg {idx:02d}/{len(TROCK_SPECS)} ({spec.name}) ...", flush=True)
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
                "big_key": f"0x{_u16(wram, 0xF366):04X}", "shield": int(wram[0xF35A]),
                "crystals": f"0x{int(wram[0xF37A]):02X}", "bombs": int(wram[0xF343]),
                "arrows": int(wram[0xF377]), "magic": int(wram[0xF36E]), "y_item": int(wram[0x0202]),
            }
            progress["legs"][spec.name] = rec
            prog_path.write_text(json.dumps(progress, indent=2) + "\n", encoding="utf-8")
            loc = f"IN {rec['room']}" if rec["indoors"] else f"OW {rec['screen']}"
            print(f"  OK {spec.name}: {strat} {rec['frames']}f hp={rec['hp']} {loc} xy={tuple(rec['xy'])} k={rec['keys']} bk={rec['big_key']} sh={rec['shield']} cry={rec['crystals']} b={rec['bombs']} arr={rec['arrows']} mag={rec['magic']} y={rec['y_item']}", flush=True)
    finally:
        env.close()


__all__ = [
    "CRYSTAL_7_MASK", "DEFAULT_JOBS", "RECORDING_DIR", "START_STATE",
    "TROCK_BIG_KEY_MASK", "TROCK_LEGS", "TROCK_SPECS",
    "ensure_dev_start_state", "load_state_file", "play_turtle_rock",
    "save_state_file", "verify_turtle_rock_replay",
]

if __name__ == "__main__":
    _run_cli()
