"""C13 Clean Bridge: Turtle Rock Exit (OW 0x47) -> Tempered Sword -> Gold Sword + Silver Arrows -> Ganon's Tower Lobby (IN 0x000C).

Chains continuously from the live ``v13`` Turtle Rock exit checkpoint at ``OW 0x47 (3848, 315)``:
1. ``t2g_01_47_to_tempered_sword``:
   Mirror ``DW 0x47 -> LW 0x07`` -> Flute #3 ``LW 0x18`` -> NW Portal ``0x10 -> DW 0x50 -> DW 0x58`` ->
   C-House 300-Rupee chest (``IN 0x011C`` right half, if ``rupees < 180``) -> ``DW 0x62`` lift Titan's Mitt
   rock -> rescue Frog (``follower == 7``) -> Mirror ``LW 0x22`` -> Smithy (``IN 0x0121``) forge Tempered
   Sword (10r) -> Flute #3 reload -> pick up Tempered Sword (``sword == 3``).
2. ``t2g_02_super_bomb_pyramid_fairy``:
   ``LW 0x22`` -> Flute #3 ``LW 0x18`` -> NW Portal ``DW 0x50 -> 0x58 -> 0x69 -> 0x6A -> 0x72 -> 0x73`` ->
   lift 2x2 rock -> ``0x74 -> 0x6C`` Bomb Shop (``IN 0x011C``) -> buy Super Bomb (100r, ``follower == 13``) ->
   escort ``DW 0x6C -> 0x6B -> 0x5B`` Pyramid crack (``(1912, 1984)``) -> detonate -> Pyramid Fairy
   (``IN 0x0116``) -> Gold Sword (``sword == 4``) + Silver Arrows (``bow == 4``).
3. ``t2g_03_dm_7crystals_gt_000c``:
   Mirror ``DW 0x5B -> LW 0x1B`` -> Witch's Hut full HP heal (Flute #2, if ``hp < max_hp``) ->
   Flute #1 ``LW 0x03`` -> Death Mountain ``LW 0x05`` lower east DW Portal -> ``DW 0x45`` ->
   DW DM Shop (``IN 0x0112``, buy 10 Bombs if ``bombs < 10``) -> Super Bunny Cave (``0x00F8 -> 0x00E8``) ->
   upper ``DW 0x45 -> DW 0x43`` 7-Crystal cutscene -> enter Ganon's Tower Lobby (``IN 0x000C``).

Zero RAM writes; zero state loads in replay; zero deaths; 100% NMG glitchless.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from alttp.dungeon.tilemap import read_room_tiles
from alttp.paths import GAME_DIR
from alttp.primitives import active_sprites
from alttp.routes.dark_world_ow.ice_to_mire import (
    _DM_LW_TO_PORTAL_WPS,
    _advance_dialogue,
    _flute_fly,
)
from alttp.routes.dark_world_ow.mire_to_tr import (
    _03_UPPER_TO_05_WPS,
    _18_TO_10E_HOPS,
    _exit_50_to_58,
    _ow_wps_pause,
)
from alttp.routes.dark_world_ow.pod_to_swamp import (
    DEFAULT_JOBS,
    ITEM_HAMMER,
    _58_TO_73_HOPS,
    _cap_jobs,
    _compat,
    _direct_tas,
    _enter_door_north,
    _equip_item,
    _exit_indoor_south,
    _leg_entry,
    _lift_2x2_rock,
    _ow_bfs_to,
    _ow_cross,
    _ow_wps,
    _pick_best_hp,
    _step_n,
    _u16,
    _use_mirror_to_lw,
    _walk_indoor,
    load_state_file,
    save_state_file,
)
from alttp.routes.runtime import ControllerSession, make_alttp_env
from alttp.routes.skills.beam import chord
from alttp.splice.assemble import guard_clean_replay, read_ram_summary

RECORDING_DIR = GAME_DIR / "recordings" / "c13_tr_to_gt_natural"
START_STATE = (
    GAME_DIR
    / "recordings"
    / "review"
    / "v13_c12_turtle_rock_crystal7_clean"
    / "leg_c12_tr_10_a4_trinexx_to_ow47_leave.state"
)


def _enter_door_simple(s: Any, want_room: int, *, max_frames: int = 360, reason: str = "enter") -> None:
    for _ in range(max_frames):
        r = s.wram()
        if int(r[0x10]) == 0x12 or int(r[0xF36D]) <= 0:
            raise RuntimeError(f"{reason}: Link died entering 0x{want_room:04X}")
        if bool(r[0x1B]) and _u16(r, 0xA0) == want_room and int(r[0x10]) == 7 and int(r[0x11]) == 0:
            return
        s.step(chord("U" if not bool(r[0x1B]) and int(r[0x11]) == 0 else "-"), reason=reason)
    raise TimeoutError(f"{reason}: failed entering 0x{want_room:04X} (rm=0x{_u16(s.wram(),0xA0):04X})")


def _nw_portal_to_58(s: Any, *, reason: str) -> None:
    """From LW 0x18 (Flute #3 landing), take NW Portal (0x10 -> DW 0x50) south into DW 0x58."""
    for tgt, xy, d in _18_TO_10E_HOPS:
        _ow_cross(s, tgt, xy, d, reason=f"{reason}_to_{tgt:02x}")
    _equip_item(s, ITEM_HAMMER, reason=f"{reason}_equip_hammer")
    if not _direct_tas(s, "306_ow_lw_s10.json", shifts=(0, 1, -1, 2, -2, 4), max_frames=850, reason=f"{reason}_306"):
        raise RuntimeError(f"{reason}: 306_ow_lw_s10 NW portal failed ({read_ram_summary(s.env.get_ram())})")
    _exit_50_to_58(s, reason=f"{reason}_50")


def _grab_chouse_300r(s: Any, *, reason: str = "t2g_chouse") -> None:
    """On DW 0x58, enter C-House (840, 1976 -> IN 0x011C R) and open the 300-rupee chest."""
    _ow_bfs_to(s, (840, 1976), tol=6, max_frames=1200, reason=f"{reason}_walk")
    _enter_door_simple(s, 0x011C, reason=f"{reason}_in")
    for wp in ((6520, 9152), (6448, 9152), (6448, 9056), (6544, 9056), (6544, 9028)):
        _walk_indoor(s, wp[0], wp[1], tol=2, reason=f"{reason}_to_chest")
    _step_n(s, "U", 14, f"{reason}_face")
    r0 = _u16(s.wram(), 0xF360)
    for k in range(260):
        r = s.wram()
        if _u16(r, 0xF360) >= r0 + 100 and int(r[0x10]) == 7 and int(r[0x11]) == 0 and int(r[0x5D]) == 0:
            break
        s.step(chord("A" if k % 6 == 0 else "-"), reason=f"{reason}_open")
    if _u16(s.wram(), 0xF360) < r0 + 100:
        raise RuntimeError(f"{reason}: C-House 300r chest did not open (rup={_u16(s.wram(), 0xF360)})")
    for wp in ((6544, 9056), (6448, 9056), (6448, 9152), (6520, 9152), (6520, 9170)):
        _walk_indoor(s, wp[0], wp[1], tol=2, reason=f"{reason}_out_walk")
    _exit_indoor_south(s, door_x=6520, want_screen=0x58, min_y=1968, reason=f"{reason}_exit")


def play_t2g_01_47_to_tempered_sword(session: Any, *, jobs: int = DEFAULT_JOBS) -> dict[str, Any]:
    """Leg 1: DW 0x47 -> Mirror LW 0x07 -> NW Portal -> C-House 300r -> DW 0x62 Frog -> LW 0x22 Smithy Tempered Sword."""
    del jobs
    s = _compat(session)
    hp0, f0 = int(s.wram()[0xF36D]), s.frame_count

    # 1. Step west of Turtle Rock cliff on DW 0x47 -> Mirror LW 0x07 -> step off sparkle -> Flute #3 Kakariko.
    _ow_bfs_to(s, (3760, 364), tol=6, max_frames=400, reason="t2g_01_47_clear")
    _use_mirror_to_lw(s, want_screen=0x07, reason="t2g_01_mirror_07")
    _step_n(s, "L", 16, "t2g_01_mirror_off")
    _flute_fly(s, 3, want_screen=0x18, reason="t2g_01_flute3")

    # 2. NW Portal -> DW 0x58 -> south to DW 0x69 -> hop cliff -> lift rock (0x53) at (624, 2704) -> rescue Frog (0x1A, follower == 7)!
    _nw_portal_to_58(s, reason="t2g_01_nwp")
    _ow_cross(s, 0x69, (848, 2532), "D", reason="t2g_01_58_to_69")
    _ow_wps(s, ((848, 2636),), tol=4, max_frames=200, reason="t2g_01_69_cliff")
    _step_n(s, "D", 50, "t2g_01_69_hop_cliff")
    _ow_bfs_to(s, (644, 2704), tol=4, max_frames=900, reason="t2g_01_69_rock_pos")
    _step_n(s, "L", 12, "t2g_01_69_touch_rock")
    _step_n(s, "L+A", 4, "t2g_01_69_grab_rock")
    _step_n(s, "-", 28, "t2g_01_69_lift_rock")
    _step_n(s, "A", 4, "t2g_01_69_toss_rock")
    _step_n(s, "L", 28, "t2g_01_69_enter_frog")
    # Walk to Frog sprite (0x1A) at ~(608, 2704) and talk -> follower == 7
    for k in range(420):
        r = s.wram()
        if int(r[0x10]) == 0x12 or int(r[0xF36D]) <= 0:
            raise RuntimeError("t2g_01: Link died rescuing Frog")
        if int(r[0xF3CC]) == 7 and int(r[0x10]) == 9 and int(r[0x11]) == 0 and int(r[0x5D]) == 0:
            break
        if int(r[0x10]) == 0x0E and int(r[0x11]) == 2:
            s.step(chord("A" if k % 4 == 0 else "-"), reason="t2g_01_frog_dlg")
            continue
        if int(r[0x11]) != 0:
            s.step(chord("-"), reason="t2g_01_frog_w")
            continue
        lx, ly = _u16(r, 0x22), _u16(r, 0x20)
        frog = None
        for sp in active_sprites(s.env):
            if int(sp.sprite_type) == 0x1A and int(r[0x0DD0 + sp.slot]) == 9:
                frog = (int(sp.x), int(sp.y))
                break
        tx, ty = frog if frog is not None else (608, 2704)
        dx, dy = tx - lx, ty - ly
        if abs(dx) <= 18 and abs(dy) <= 18 and k % 8 < 2:
            s.step(chord("A"), reason="t2g_01_frog_talk")
        else:
            b = ("D" if dy > 4 else ("U" if dy < -4 else ""))
            h = ("R" if dx > 4 else ("L" if dx < -4 else ""))
            s.step(chord("+".join(x for x in (b, h) if x) or "A"), reason="t2g_01_frog_walk")
    if int(s.wram()[0xF3CC]) != 7:
        raise RuntimeError(f"t2g_01: failed rescuing Frog (fol={int(s.wram()[0xF3CC])} xy=({_u16(s.wram(),0x22)},{_u16(s.wram(),0x20)}))")

    # 3. Mirror DW 0x69 -> LW 0x29 (Frog turns back into Dwarf!) -> LW 0x18 -> LW 0x22 -> Smithy (IN 0x0121).
    _ow_bfs_to(s, (696, 2752), tol=6, max_frames=500, reason="t2g_01_69_mirror_spot")
    _use_mirror_to_lw(s, want_screen=0x29, reason="t2g_01_mirror_29")
    _step_n(s, "R", 16, "t2g_01_29_off")
    _ow_cross(s, 0x18, (848, 2568), "U", reason="t2g_01_29_to_18")
    _ow_cross(s, 0x22, (1012, 2344), "R", reason="t2g_01_18_to_22_smith")
    _ow_bfs_to(s, (1240, 2176), tol=4, max_frames=900, reason="t2g_01_to_smithy1")
    _enter_door_simple(s, 0x0121, reason="t2g_01_in_smithy1")
    # Walk over to left Smithy (578, 9606) to trigger Dwarf reunion (fol: 8 -> 0), exit & re-enter 0x0121 so they offer tempering!
    _walk_indoor(s, 632, 9606, tol=2, reason="t2g_01_smithy_reunion_a")
    _walk_indoor(s, 578, 9606, tol=2, reason="t2g_01_smithy_reunion_b")
    for k in range(360):
        r = s.wram()
        if int(r[0xF3CC]) == 0 and int(r[0x10]) == 7 and int(r[0x11]) == 0 and int(r[0x5D]) == 0 and k > 20:
            break
        s.step(chord("A" if k % 4 == 0 else "-"), reason="t2g_01_frog_reunion")
    _walk_indoor(s, 632, 9606, tol=2, reason="t2g_01_smithy_re_outa")
    _walk_indoor(s, 632, 9680, tol=2, reason="t2g_01_smithy_re_outb")
    _exit_indoor_south(s, door_x=632, want_screen=0x22, min_y=2170, reason="t2g_01_smithy_re_exit")
    _step_n(s, "U", 6, "t2g_01_smithy_re_turn")
    _enter_door_simple(s, 0x0121, reason="t2g_01_smithy_re_enter")
    _walk_indoor(s, 632, 9590, tol=2, reason="t2g_01_smithy_talk1b")
    for k in range(600):
        r = s.wram()
        if int(r[0xF359]) in (3, 4, 0xFF) and int(r[0x10]) == 7 and int(r[0x11]) == 0 and int(r[0x5D]) == 0:
            break
        if int(r[0x10]) == 0x0E and int(r[0x11]) == 2:
            s.step(chord("A" if k % 4 == 0 else "-"), reason="t2g_01_smith_dlg1")
        elif int(r[0x11]) != 0:
            s.step(chord("-"), reason="t2g_01_smith_w1")
        else:
            s.step(chord("U" if k % 16 < 2 else ("A" if k % 16 in (4, 5) else "-")), reason="t2g_01_smith_ask1")
    if int(s.wram()[0xF359]) not in (3, 4, 0xFF):
        raise RuntimeError(f"t2g_01: Smithy did not take sword (sw={int(s.wram()[0xF359])} fol={int(s.wram()[0xF3CC])} rup={_u16(s.wram(),0xF360)})")
    _walk_indoor(s, 632, 9680, tol=2, reason="t2g_01_smithy_out1")
    _exit_indoor_south(s, door_x=632, want_screen=0x22, min_y=2170, reason="t2g_01_exit_smithy1")

    # 5. Flute #3 to LW 0x18 (completes forging!) -> walk east to LW 0x22 -> Smithy pick up Tempered Sword (sw == 3).
    if int(s.wram()[0xF359]) == 0xFF:
        _ow_bfs_to(s, (1240, 2240), tol=8, max_frames=300, slash=False, reason="t2g_01_flute_spot")
        _flute_fly(s, 3, want_screen=0x18, reason="t2g_01_flute3_forge")
        _ow_cross(s, 0x22, (1012, 2344), "R", slash=False, reason="t2g_01_18_to_22")
        _ow_bfs_to(s, (1240, 2176), tol=4, max_frames=900, slash=False, reason="t2g_01_to_smithy2")
        _enter_door_simple(s, 0x0121, reason="t2g_01_in_smithy2")
        _walk_indoor(s, 632, 9590, tol=2, reason="t2g_01_smithy_talk2")
        for k in range(500):
            r = s.wram()
            if int(r[0xF359]) >= 3 and int(r[0xF359]) != 0xFF and int(r[0x10]) == 7 and int(r[0x11]) == 0 and int(r[0x5D]) == 0:
                break
            if int(r[0x10]) == 0x0E and int(r[0x11]) == 2:
                s.step(chord("A" if k % 4 == 0 else "-"), reason="t2g_01_smith_dlg2")
            elif int(r[0x11]) != 0:
                s.step(chord("-"), reason="t2g_01_smith_w2")
            else:
                s.step(chord("U" if k % 16 < 2 else ("A" if k % 16 in (4, 5) else "-")), reason="t2g_01_smith_ask2")
        _walk_indoor(s, 632, 9680, tol=2, reason="t2g_01_smithy_out2")
        _exit_indoor_south(s, door_x=632, want_screen=0x22, min_y=2170, reason="t2g_01_exit_smithy2")

    if int(s.wram()[0xF359]) < 3 or int(s.wram()[0xF359]) == 0xFF:
        raise RuntimeError(f"t2g_01: failed forging Tempered Sword (sw={int(s.wram()[0xF359])})")
    return _leg_entry("t2g_01_47_to_tempered_sword", "chouse_frog_tempered", s.frame_count - f0, read_ram_summary(s.env.get_ram()), s.wram(), hp0)


def play_t2g_02_super_bomb_pyramid_fairy(session: Any, *, jobs: int = DEFAULT_JOBS) -> dict[str, Any]:
    """Leg 2: LW 0x22 -> Bomb Shop (DW 0x6C) Super Bomb -> Pyramid Crack -> Pyramid Fairy Gold Sword + Silver Arrows."""
    del jobs
    s = _compat(session)
    hp0, f0 = int(s.wram()[0xF36D]), s.frame_count

    # 1. Flute #4 (Link's House 0x2C) -> Castle Gate Portal (0x1B -> DW 0x5B) -> 0x65 -> 0x6D -> DW 0x6C Bomb Shop!
    #    (Skips 7 screens vs NW Portal -> Village -> Swamp -> Bomb Shop; uses Hype Cave only if rupees < 100.)
    _flute_fly(s, 4, want_screen=0x2C, reason="t2g_02_flute4")
    _ow_bfs_to(
        s, (2240, 2580),
        stop_fn=lambda ram: int(ram[0x8A]) == 0x1B and int(ram[0x10]) == 0x09 and int(ram[0x11]) == 0,
        tol=8, max_frames=900, reason="t2g_02_2c_to_1b",
    )
    _ow_bfs_to(
        s, (2040, 1764),
        stop_fn=lambda ram: int(ram[0x8A]) == 0x5B and int(ram[0x10]) == 0x09 and int(ram[0x11]) == 0,
        tol=6, max_frames=1800, reason="t2g_02_1b_portal",
    )
    for _ in range(300):
        r = s.wram()
        if int(r[0x8A]) == 0x5B and int(r[0x10]) == 0x09 and int(r[0x11]) == 0:
            break
        s.step(chord("-"), reason="t2g_02_portal_wait")
    _ow_cross(s, 0x65, (2540, 2224), "R", reason="t2g_02_5b_to_65")
    _ow_cross(s, 0x6D, (2816, 2540), "D", reason="t2g_02_65_to_6d")
    _equip_item(s, ITEM_HAMMER, reason="t2g_02_hammer_in")
    _ow_bfs_to(s, (2816, 2808), tol=6, max_frames=900, reason="t2g_02_6d_pegs_in")
    for i in range(4):
        _step_n(s, "D", 14, f"t2g_02_pegin_d{i}")
        _step_n(s, "Y", 4, f"t2g_02_pegin_h{i}")
        _step_n(s, "-", 22, f"t2g_02_pegin_w{i}")
    _step_n(s, "D", 24, "t2g_02_pegin_past")
    _ow_cross(s, 0x6C, (2576, 2948), "L", reason="t2g_02_6d_to_6c")
    if _u16(s.wram(), 0xF360) < 100 and int(s.wram()[0xF343]) >= 1:
        _ow_cross(s, 0x74, (2288, 3044), "D", reason="t2g_02_6c_to_74")
        _ow_bfs_to(s, (2440, 3200), tol=4, max_frames=900, reason="t2g_02_hype_walk")
        _equip_item(s, 4, reason="t2g_02_hype_bombs")
        _step_n(s, "U", 10, "t2g_02_hype_face")
        _step_n(s, "Y", 4, "t2g_02_hype_place")
        _step_n(s, "D", 28, "t2g_02_hype_back")
        _step_n(s, "-", 140, "t2g_02_hype_boom")
        _enter_door_simple(s, 0x011E, max_frames=360, reason="t2g_02_in_hype")
        _walk_indoor(s, 7552, 9078, tol=2, reason="t2g_02_hype_npc")
        _step_n(s, "U", 6, "t2g_02_hype_face_npc")
        r0 = _u16(s.wram(), 0xF360)
        for k in range(300):
            r = s.wram()
            if _u16(r, 0xF360) >= r0 + 200 and int(r[0x10]) == 7 and int(r[0x11]) == 0 and int(r[0x5D]) == 0:
                break
            s.step(chord("A" if k % 6 == 0 else "-"), reason="t2g_02_hype_talk")
        _walk_indoor(s, 7544, 9168, tol=2, reason="t2g_02_hype_door")
        _exit_indoor_south(s, door_x=7544, want_screen=0x74, min_y=3170, reason="t2g_02_hype_exit")
        _ow_cross(s, 0x6C, (2288, 3076), "U", reason="t2g_02_to_6c")

    # 2. Enter Bomb Shop (DW 0x6C -> IN 0x011C) and buy Super Bomb (100r, follower == 13).
    _ow_bfs_to(s, (2232, 2816), tol=4, max_frames=900, reason="t2g_02_to_bombshop")
    _enter_door_simple(s, 0x011C, reason="t2g_02_in_bombshop")
    _walk_indoor(s, 6232, 9092, tol=2, reason="t2g_02_sbomb_pos")
    _step_n(s, "U", 12, "t2g_02_sbomb_face")
    for k in range(360):
        r = s.wram()
        if int(r[0xF3CC]) == 13 and int(r[0x10]) == 7 and int(r[0x11]) == 0 and int(r[0x5D]) == 0:
            break
        s.step(chord("A" if k % 6 == 0 else "-"), reason="t2g_02_buy_sbomb")
    if int(s.wram()[0xF3CC]) != 13:
        raise RuntimeError(f"t2g_02: failed buying Super Bomb (fol={int(s.wram()[0xF3CC])} rup={_u16(s.wram(),0xF360)})")
    _walk_indoor(s, 6264, 9168, tol=2, reason="t2g_02_bshop_door")
    _exit_indoor_south(s, door_x=6264, want_screen=0x6C, min_y=2808, reason="t2g_02_exit_bshop")

    # 3. Escort Super Bomb via East Bridge (DW 0x6C -> DW 0x6D -> hammer 3 pegs -> DW 0x65 -> DW 0x5B -> crack (1904, 1994))!
    _ow_cross(s, 0x6D, (2548, 2948), "R", reason="t2g_02_6c_to_6d")
    _equip_item(s, ITEM_HAMMER, reason="t2g_02_hammer")
    _ow_bfs_to(s, (2816, 2896), tol=3, max_frames=900, reason="t2g_02_6d_bridge")
    for i in range(4):
        _step_n(s, "U", 14, f"t2g_02_peg_u{i}")
        _step_n(s, "Y", 4, f"t2g_02_peg_h{i}")
        _step_n(s, "-", 22, f"t2g_02_peg_w{i}")
    _step_n(s, "U", 24, "t2g_02_peg_past")
    _ow_cross(s, 0x65, (2816, 2568), "U", reason="t2g_02_6d_to_65")
    _ow_cross(s, 0x5B, (2568, 2224), "L", reason="t2g_02_65_to_5b")
    _ow_bfs_to(s, (1904, 1994), tol=4, max_frames=2400, reason="t2g_02_5b_crack")
    # Face crack, drop/detonate Super Bomb (wait until follower == 0 and crack blows open!)
    _step_n(s, "U", 8, "t2g_02_face_crack")
    _step_n(s, "A", 4, "t2g_02_drop_sbomb")
    _step_n(s, "R", 28, "t2g_02_step_back")
    for _ in range(420):
        r = s.wram()
        if int(r[0xF3CC]) == 0 and int(r[0x10]) == 9 and int(r[0x11]) == 0 and (int(r[0xF280 + 0x5B]) & 0x02):
            break
        s.step(chord("-"), reason="t2g_02_wait_boom")
    _step_n(s, "-", 30, "t2g_02_boom_settle")

    # 4. Enter Pyramid Fairy (IN 0x0116) -> throw Tempered Sword (sw -> 4) & Bow (bow -> 4)!
    _ow_bfs_to(s, (1904, 1994), tol=3, max_frames=400, reason="t2g_02_to_fairy")
    _enter_door_simple(s, 0x0116, max_frames=360, reason="t2g_02_in_fairy")
    _walk_indoor(s, 3448, 9120, tol=2, reason="t2g_02_pond_walk")

    def _throw_item(check_fn: Callable[[bytes | bytearray], bool], left_presses: int, tag: str) -> None:
        # Walk up to pond rim to open Box 1 ("-Mysterious Pond- Won't you throw something in?")
        for _ in range(60):
            if int(s.wram()[0x10]) == 0x0E:
                break
            s.step(chord("U"), reason=f"{tag}_rim")
        # Advance Box 1 -> select "Throw an item" -> wait for Box 1 close (0x0E -> 0x07)
        for k in range(250):
            r = s.wram()
            s.step(chord("A" if k % 6 == 0 else "-"), reason=f"{tag}_yes")
            if r[0x10] == 0x0E and s.wram()[0x10] == 0x07:
                break
        # Wait for Box 2 ("Select an item using the Control Pad and throw it using the Y Button.") to draw
        _step_n(s, "-", 80, f"{tag}_box2_draw")
        for _ in range(left_presses):
            _step_n(s, "L", 2, f"{tag}_sel")
            _step_n(s, "-", 4, f"{tag}_sel_w")
        _step_n(s, "Y", 3, f"{tag}_toss")
        # Advance Fairy dialogue ("Did you drop this?" -> YES! -> item get!) until upgraded AND Link can walk south again!
        upgraded = False
        for k in range(1600):
            r = s.wram()
            if check_fn(r):
                upgraded = True
            if upgraded and int(r[0x10]) == 7 and int(r[0x11]) == 0 and int(r[0x5D]) == 0 and _u16(r, 0x20) >= 9112:
                return
            if int(r[0x10]) == 0x0E:
                s.step(chord("A" if k % 6 == 0 else "-"), reason=f"{tag}_done")
            elif upgraded and int(r[0x10]) == 7 and int(r[0x11]) == 0:
                s.step(chord("D"), reason=f"{tag}_step_back")
            else:
                s.step(chord("-"), reason=f"{tag}_wait")
        raise RuntimeError(f"{tag}: Pyramid Fairy upgrade failed (sw={int(s.wram()[0xF359])} bow={int(s.wram()[0xF340])})")

    # Throw Tempered Sword first (L*3 -> Gold Sword sw == 4), then Bow (L*0 -> Silver Arrows bow == 4)
    _throw_item(lambda r: int(r[0xF359]) >= 4, 3, "t2g_02_gold_sword")
    _throw_item(lambda r: int(r[0xF340]) >= 4, 0, "t2g_02_silver_bow")
    _walk_indoor(s, 3448, 9170, tol=2, reason="t2g_02_fairy_door")
    _exit_indoor_south(s, door_x=3448, want_screen=0x5B, min_y=1964, reason="t2g_02_exit_fairy")
    return _leg_entry("t2g_02_super_bomb_pyramid_fairy", "sbomb_gold_silver", s.frame_count - f0, read_ram_summary(s.env.get_ram()), s.wram(), hp0)


def play_t2g_03_dm_7crystals_gt_000c(session: Any, *, jobs: int = DEFAULT_JOBS) -> dict[str, Any]:
    """Leg 3: DW 0x5B -> Witch's Hut heal -> Flute #1 DM -> DW 0x45 Shop + Super Bunny Cave -> 7-Crystal Cutscene -> IN 0x000C."""
    del jobs
    s = _compat(session)
    hp0, f0 = int(s.wram()[0xF36D]), s.frame_count

    # 1. Mirror DW 0x5B (2040, 2244) -> LW 0x1B -> optional Witch's Hut full HP heal -> Flute #1 LW 0x03.
    _ow_bfs_to(s, (2040, 2244), tol=6, max_frames=1200, reason="t2g_03_5b_mirror_spot")
    _use_mirror_to_lw(s, want_screen=0x1B, reason="t2g_03_mirror_1b")
    _ow_bfs_to(s, (2176, 2500), tol=8, max_frames=600, reason="t2g_03_flute_spot")
    if int(s.wram()[0xF36D]) < 80:
        _flute_fly(s, 2, want_screen=0x16, reason="t2g_03_flute2_heal")
        _enter_door_simple(s, 0x0109, reason="t2g_03_in_witch")
        _walk_indoor(s, 4768, 8640, tol=2, reason="t2g_03_sample_pos")
        _step_n(s, "U", 6, "t2g_03_sample_face")
        for k in range(360):
            r = s.wram()
            if int(r[0xF36D]) >= int(r[0xF36C]) and int(r[0x10]) == 7 and int(r[0x11]) == 0:
                break
            s.step(chord("A" if k % 6 == 0 else "-"), reason="t2g_03_sample_drink")
        _walk_indoor(s, 4728, 8656, tol=2, reason="t2g_03_witch_door")
        _exit_indoor_south(s, door_x=4728, want_screen=0x16, min_y=1340, reason="t2g_03_witch_exit")

    # 2. Flute #1 -> LW 0x03 -> DW 0x43 -> Mirror upper LW 0x03 -> LW 0x05 upper Hammer bridge -> hop down to lower east LW 0x05 DW Portal!
    _flute_fly(s, 1, want_screen=0x03, reason="t2g_03_flute1")
    on_43 = lambda r: bool(r[0xF3CA]) and int(r[0x8A]) == 0x43 and int(r[0x10]) == 9 and int(r[0x11]) == 0
    dm_waits = (0, 12, 24, 36, 52, 70, 95)
    for pi, (sl, stop) in enumerate((
        (slice(0, 6), None),
        (slice(6, 12), None),
        (slice(12, 19), None),
        (slice(19, None), on_43),
    )):
        seg_wps = _DM_LW_TO_PORTAL_WPS[sl]

        def _dm_seg(sess: Any, w: int, _wps: Sequence[tuple[int, int]] = seg_wps, _stop: Any = stop, _pi: int = pi) -> None:
            if w > 0:
                _step_n(sess, "-", w, f"t2g_03_dm{_pi}_w")
            _ow_wps(sess, _wps, stop_fn=_stop, tol=3, max_frames=1200, reason=f"t2g_03_dm{_pi}")
            if _stop is not None:
                for _ in range(280):
                    if _stop(sess.wram()):
                        return
                    sess.step(chord("-"), reason="t2g_03_43_wait")
                raise TimeoutError("t2g_03: failed warping to DW 0x43")

        _pick_best_hp(s, _dm_seg, dm_waits, int(s.wram()[0xF36D]), f"t2g_03_dm{pi}")

    # On DW 0x43 -> Mirror upper LW 0x03 -> LW 0x05 upper bridge -> hop south down to lower east LW 0x05 -> DW Portal 0x45!
    def _dw43_to_mirror(sess: Any, w: int) -> None:
        if w > 0:
            _step_n(sess, "-", w, "t2g_03_43_w")
        _ow_bfs_to(sess, (2065, 361), tol=6, max_frames=2200, slash=False, reason="t2g_03_dw43_walk")

    _pick_best_hp(s, _dw43_to_mirror, (0, 15, 30, 45, 60, 75, 90), int(s.wram()[0xF36D]), "t2g_03_dw43_walk")
    _use_mirror_to_lw(s, want_screen=0x03, reason="t2g_03_mirror_03")
    _equip_item(s, ITEM_HAMMER, reason="t2g_03_equip_hammer")

    def _upper_03_to_05(sess: Any, w: int) -> None:
        if w > 0:
            _step_n(sess, "-", w, "t2g_03_03_w")
        _ow_wps_pause(
            sess, _03_UPPER_TO_05_WPS,
            stop_fn=lambda r: int(r[0x8A]) == 0x05 and int(r[0x10]) == 9 and int(r[0x11]) == 0,
            tol=6, max_frames=1600, reason="t2g_03_03_to_05",
        )

    _pick_best_hp(s, _upper_03_to_05, (0, 15, 30, 45, 60, 80), int(s.wram()[0xF36D]), "t2g_03_03_to_05")

    def _05_bridge(sess: Any, w: int) -> None:
        if w > 0:
            _step_n(sess, "-", w, "t2g_03_05b_w")
        _ow_wps_pause(sess, ((2596, 120), (2648, 152), (2660, 192), (3004, 192)), tol=4, max_frames=1200, reason="t2g_03_05_bridge")
        _step_n(sess, "R", 8, "t2g_03_05_face_peg")
        _step_n(sess, "Y", 4, "t2g_03_05_ham_peg")
        _step_n(sess, "-", 22, "t2g_03_05_ham_w")
        _step_n(sess, "R", 32, "t2g_03_05_past_peg")

    _pick_best_hp(s, _05_bridge, (0, 15, 30, 45, 60, 80), int(s.wram()[0xF36D]), "t2g_03_05_bridge")

    # Hop down 2 south ledges on LW 0x05 (x=3272 -> y=376, x=3256 -> y=552) to lower east rock (3152, 928) -> DW 0x45!
    on_45 = lambda r: bool(r[0xF3CA]) and int(r[0x8A]) == 0x45 and int(r[0x10]) == 9 and int(r[0x11]) == 0

    def _05_drop_to_45(sess: Any, w: int) -> None:
        if w > 0:
            _step_n(sess, "-", w, "t2g_03_05d_w")
        _ow_bfs_to(sess, (3272, 260), tol=6, max_frames=700, dash=False, reason="t2g_03_05_hop1_pos")
        _step_n(sess, "D", 100, "t2g_03_05_hop1")
        _ow_bfs_to(sess, (3256, 376), tol=4, max_frames=300, dash=False, reason="t2g_03_05_hop2_pos")
        _step_n(sess, "D", 140, "t2g_03_05_hop2")
        _step_n(sess, "D", 50, "t2g_03_05_hop2_clear")
        _ow_bfs_to(sess, (3152, 908), stop_fn=on_45, tol=4, max_frames=900, dash=False, reason="t2g_03_05_to_portal_rock")
        if not on_45(sess.wram()):
            _step_n(sess, "D", 14, "t2g_03_05_touch_rock")
            _step_n(sess, "D+A", 4, "t2g_03_05_grab_rock")
            _step_n(sess, "-", 28, "t2g_03_05_lift_rock")
            _step_n(sess, "A", 4, "t2g_03_05_toss_rock")
            _step_n(sess, "D", 32, "t2g_03_05_step_portal")
            for _ in range(300):
                if on_45(sess.wram()):
                    break
                sess.step(chord("-"), reason="t2g_03_wait_45")
        if not on_45(sess.wram()):
            raise RuntimeError(f"t2g_03: failed reaching DW 0x45 ({read_ram_summary(sess.env.get_ram())})")

    _pick_best_hp(s, _05_drop_to_45, (0, 18, 36, 56, 80), int(s.wram()[0xF36D]) - 8, "t2g_03_05_drop_45")

    # 3. DW 0x45: walk to (3440, 666) -> buy 10 Bombs + top-off Hearts to >=104 HP at DW DM Shop (IN 0x0112).
    _ow_bfs_to(s, (3440, 666), tol=8, max_frames=1400, reason="t2g_03_45_650")
    for visit in range(4):
        need_bombs = int(s.wram()[0xF343]) < 10 and _u16(s.wram(), 0xF360) >= 50
        need_hp = int(s.wram()[0xF36D]) < min(104, int(s.wram()[0xF36C])) and _u16(s.wram(), 0xF360) >= 10
        if not (need_bombs or need_hp):
            break
        if visit == 0:
            _ow_bfs_to(s, (3496, 600), tol=4, max_frames=400, reason="t2g_03_to_dm_shop")
        else:
            _step_n(s, "U", 24, f"t2g_03_reenter_dm_shop_{visit}")
        _enter_door_simple(s, 0x0112, reason="t2g_03_in_dm_shop")
        if int(s.wram()[0xF343]) < 10 and _u16(s.wram(), 0xF360) >= 50:
            _walk_indoor(s, 1452, 9080, tol=2, reason="t2g_03_buy_bombs_pos")
            _step_n(s, "U", 6, "t2g_03_buy_bombs_face")
            for k in range(200):
                r = s.wram()
                if int(r[0xF343]) >= 10 and int(r[0x10]) == 7 and int(r[0x11]) == 0 and int(r[0x5D]) == 0:
                    break
                s.step(chord("A" if k % 6 == 0 else "-"), reason="t2g_03_buy_bombs")
        if int(s.wram()[0xF36D]) < int(s.wram()[0xF36C]) and _u16(s.wram(), 0xF360) >= 10:
            hp_pre = int(s.wram()[0xF36D])
            _walk_indoor(s, 1400, 9080, tol=2, reason="t2g_03_buy_heart_pos")
            _step_n(s, "U", 6, "t2g_03_buy_heart_face")
            for k in range(180):
                r = s.wram()
                if int(r[0xF36D]) > hp_pre and int(r[0x10]) == 7 and int(r[0x11]) == 0 and int(r[0x5D]) == 0:
                    break
                s.step(chord("A" if k % 6 == 0 else "-"), reason="t2g_03_buy_heart")
        _walk_indoor(s, 1400, 9170, tol=2, reason="t2g_03_dm_shop_door")
        _exit_indoor_south(s, door_x=1400, want_screen=0x45, min_y=560, reason="t2g_03_dm_shop_exit")

    # 4. Super Bunny Cave: DW 0x45 (3448, 600) -> 0x00F8 -> 0x00E8 -> drop1 -> push left block U ->
    #    0x00E8 TL -> drop2 -> 0x00E8 TR -> drop3 -> 0x00E8 center -> south exit x=4472 -> upper DW 0x45 (3512, 250).
    _ow_bfs_to(s, (3448, 600), tol=4, max_frames=400, reason="t2g_03_to_sbc")
    _enter_door_simple(s, 0x00F8, reason="t2g_03_in_f8")
    for wp in ((4344, 8096), (4280, 8084), (4264, 8072), (4240, 8064), (4160, 8064), (4160, 8048), (4152, 8048), (4152, 8032)):
        _walk_indoor(s, wp[0], wp[1], tol=2, reason="t2g_03_f8_stairs")
    for _ in range(360):
        r = s.wram()
        if _u16(r, 0xA0) == 0x00E8 and int(r[0x10]) == 7 and int(r[0x11]) == 0:
            break
        s.step(chord("U" if int(r[0x11]) == 0 else "-"), reason="t2g_03_f8_to_e8")
    if _u16(s.wram(), 0xA0) != 0x00E8:
        raise RuntimeError(f"t2g_03: failed reaching 0x00E8 (rm=0x{_u16(s.wram(),0xA0):04X})")
    # Drop1 into 0x00F8 mid-north -> push left block UP -> climb TL stairs into 0x00E8 TL
    for wp in ((4152, 7536), (4232, 7536), (4232, 7328)):
        _walk_indoor(s, wp[0], wp[1], tol=3, reason="t2g_03_e8_pit1")
    for _ in range(300):
        r = s.wram()
        if _u16(r, 0xA0) == 0x00F8 and int(r[0x10]) == 7 and int(r[0x11]) == 0 and int(r[0x5D]) == 0:
            break
        s.step(chord("U" if int(r[0x11]) == 0 and _u16(r, 0xA0) == 0x00E8 else "-"), reason="t2g_03_sbc_drop1")
    _walk_indoor(s, 4216, 7776, tol=2, reason="t2g_03_sbc_blk_align")
    _step_n(s, "U", 80, "t2g_03_sbc_blk_push")
    _walk_indoor(s, 4168, 7744, tol=3, reason="t2g_03_sbc_tl_stairs")
    for _ in range(360):
        r = s.wram()
        if _u16(r, 0xA0) == 0x00E8 and int(r[0x10]) == 7 and int(r[0x11]) == 0:
            break
        s.step(chord("U" if int(r[0x11]) == 0 else "-"), reason="t2g_03_sbc_up_tl")
    # Drop2 east of blocks in 0x00F8 -> climb TR stairs into 0x00E8 TR
    _walk_indoor(s, 4168, 7232, tol=2, reason="t2g_03_sbc_pit2_align")
    for _ in range(360):
        r = s.wram()
        if _u16(r, 0xA0) == 0x00F8 and int(r[0x10]) == 7 and int(r[0x11]) == 0 and int(r[0x5D]) == 0:
            break
        s.step(chord("R" if int(r[0x11]) == 0 and _u16(r, 0xA0) == 0x00E8 else "-"), reason="t2g_03_sbc_drop2")
    _walk_indoor(s, 4400, 7744, tol=3, reason="t2g_03_sbc_tr_stairs")
    for _ in range(360):
        r = s.wram()
        if _u16(r, 0xA0) == 0x00E8 and int(r[0x10]) == 7 and int(r[0x11]) == 0:
            break
        s.step(chord("U" if int(r[0x11]) == 0 else "-"), reason="t2g_03_sbc_up_tr")
    # Drop3 in 0x00E8 TR -> 0x00F8 mid-right -> stairs (4344, 7856) -> 0x00E8 center -> south exit x=4472 -> Upper DW 0x45
    for wp in ((4392, 7236), (4456, 7236), (4456, 7248), (4552, 7248), (4552, 7352)):
        _walk_indoor(s, wp[0], wp[1], tol=4, reason="t2g_03_sbc_pit3")
    for _ in range(300):
        r = s.wram()
        if _u16(r, 0xA0) == 0x00F8 and int(r[0x10]) == 7 and int(r[0x11]) == 0 and int(r[0x5D]) == 0:
            break
        s.step(chord("L" if int(r[0x11]) == 0 and _u16(r, 0xA0) == 0x00E8 else "-"), reason="t2g_03_sbc_drop3")
    _walk_indoor(s, 4344, 7856, tol=2, reason="t2g_03_sbc_mid_stairs")
    for _ in range(360):
        r = s.wram()
        if _u16(r, 0xA0) == 0x00E8 and int(r[0x10]) == 7 and int(r[0x11]) == 0:
            break
        s.step(chord("U" if int(r[0x11]) == 0 else "-"), reason="t2g_03_sbc_up_center")
    for wp in ((4356, 7416), (4488, 7552), (4472, 7616)):
        _walk_indoor(s, wp[0], wp[1], tol=4, reason="t2g_03_e8_walk")
    _exit_indoor_south(s, door_x=4472, want_screen=0x45, min_y=200, reason="t2g_03_e8_exit")

    # 5. Upper DW 0x45 (3512, 250) -> west into DW 0x43 -> 7-Crystal cutscene -> enter Ganon's Tower Lobby (IN 0x000C)!
    _step_n(s, "D", 14, "t2g_03_45_clear_door")

    def _upper_45_to_gt_front(sess: Any, w: int) -> None:
        if w > 0:
            _step_n(sess, "-", w, "t2g_03_45_w")
        _ow_bfs_to(sess, (3060, 192), tol=8, max_frames=900, reason="t2g_03_45_mid")
        _ow_cross(sess, 0x43, (2568, 120), "L", reason="t2g_03_45_to_43")
        _ow_bfs_to(sess, (2304, 196), tol=4, max_frames=900, reason="t2g_03_43_gt_front")

    _pick_best_hp(s, _upper_45_to_gt_front, (0, 15, 30, 45, 65), int(s.wram()[0xF36D]), "t2g_03_45_to_gt")
    # Step left onto (2298, 193) to trigger the 7-Crystal cutscene, wait for seal break (ow43 & 0x20), walk north into IN 0x000C!
    arrived_gt = lambda r: bool(r[0x1B]) and bool(r[0xF3CA]) and _u16(r, 0xA0) == 0x000C and int(r[0x10]) == 7 and int(r[0x11]) == 0
    for k in range(2400):
        r = s.wram()
        if int(r[0x10]) == 0x12 or int(r[0xF36D]) <= 0:
            raise RuntimeError("t2g_03: Link died entering Ganon's Tower")
        if arrived_gt(r):
            return _leg_entry("t2g_03_dm_7crystals_gt_000c", "sbc_7crystals_gt_000c", s.frame_count - f0, read_ram_summary(s.env.get_ram()), s.wram(), hp0)
        if int(r[0x10]) == 0x0E:
            s.step(chord("A" if k % 4 == 0 else "-"), reason="t2g_03_7c_dlg")
        elif not bool(r[0x1B]) and int(r[0x10]) == 9 and int(r[0x11]) == 0 and int(r[0x5D]) == 0 and int(r[0x02E4]) == 0:
            if (int(r[0xF280 + 0x43]) & 0x20) == 0 and _u16(r, 0x22) > 2298:
                s.step(chord("L"), reason="t2g_03_7c_trigger")
            else:
                lx = _u16(r, 0x22)
                s.step(chord("U+R" if lx < 2296 else ("U+L" if lx > 2300 else "U")), reason="t2g_03_enter_gt")
        else:
            s.step(chord("-"), reason="t2g_03_7c_cutscene")
    raise TimeoutError(f"t2g_03: failed entering Ganon's Tower 0x000C ({read_ram_summary(s.env.get_ram())})")


TR_TO_GT_LEGS: tuple[tuple[str, Callable[..., Any]], ...] = (
    ("t2g_01_47_to_tempered_sword", play_t2g_01_47_to_tempered_sword),
    ("t2g_02_super_bomb_pyramid_fairy", play_t2g_02_super_bomb_pyramid_fairy),
    ("t2g_03_dm_7crystals_gt_000c", play_t2g_03_dm_7crystals_gt_000c),
)


def play_tr_to_gt(session: Any, *, jobs: int = DEFAULT_JOBS) -> None:
    """Run complete C13 overworld bridge: Turtle Rock Exit (OW 0x47) -> Ganon's Tower Lobby (IN 0x000C)."""
    s, w = _compat(session), _cap_jobs(jobs)
    for _name, fn in TR_TO_GT_LEGS:
        fn(s, jobs=w)


def verify_tr_to_gt_replay(
    actions: np.ndarray, *, start_state: Path = START_STATE, save_final_state: Path | None = None,
) -> dict[str, Any]:
    """Replay complete tape from untouched ``start_state`` under ``guard_clean_replay``."""
    arr = np.ascontiguousarray(np.asarray(actions, dtype=np.int8))
    env = make_alttp_env("NONE")
    env.reset()
    env.em.set_state(load_state_file(start_state))
    deaths, min_hp, in_death = 0, 255, False
    t0 = time.monotonic()
    counters = {"state_loads": 0, "ram_writes": 0}
    restore = guard_clean_replay(env, counters)
    try:
        for i in range(len(arr)):
            env.step(arr[i])
            w = env.data.memory.blocks[0x7E0000]
            mode, hp = int(w[0x0010]), int(w[0xF36D])
            if mode in (0x07, 0x09) and hp > 0:
                min_hp = min(min_hp, hp)
            dead = mode == 0x12 or (mode in (0x07, 0x09) and hp == 0)
            if dead and not in_death:
                deaths += 1
                in_death = True
            elif not dead and mode in (0x07, 0x09) and hp > 0:
                in_death = False
        final = read_ram_summary(env.get_ram())
        w = env.data.memory.blocks[0x7E0000]
        final["dark_world"] = bool(w[0xF3CA])
        final["sword"] = int(w[0xF359])
        final["bow"] = int(w[0xF340])
        final["bombs"] = int(w[0xF343])
        final["arrows"] = int(w[0xF377])
        final["magic"] = int(w[0xF36E])
        final["rupees"] = _u16(w, 0xF360)
        if save_final_state is not None:
            save_state_file(save_final_state, env.em.get_state())
    finally:
        restore()
        env.close()
    checks = {
        "zero_state_loads": counters["state_loads"] == 0,
        "zero_ram_writes": counters["ram_writes"] == 0,
        "zero_deaths": deaths == 0,
        "no_opposing_dpad": not (bool(np.any(arr[:, 4] & arr[:, 5])) or bool(np.any(arr[:, 6] & arr[:, 7]))),
        "gold_sword": final["sword"] == 4,
        "silver_arrows": final["bow"] == 4,
        "in_gt_lobby_000c": bool(final["indoors"]) and bool(final["dark_world"]) and int(final["room_id"]) == 0x000C,
        "hp_gt_0": int(final["hp"]) > 0,
    }
    return {
        "ok": all(checks.values()),
        "checks": checks,
        "frames": int(len(arr)),
        "min_hp": int(min_hp),
        "deaths": deaths,
        "counters": dict(counters),
        "final": final,
        "wall_seconds": round(time.monotonic() - t0, 2),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="C13 Clean Bridge: Turtle Rock Exit (OW 0x47) -> Ganon's Tower Lobby (IN 0x000C)")
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--end", type=int, default=len(TR_TO_GT_LEGS))
    ap.add_argument("--jobs", type=int, default=DEFAULT_JOBS)
    ap.add_argument("--start-state", type=Path, default=START_STATE)
    ap.add_argument("--out", type=Path, default=RECORDING_DIR)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = _cap_jobs(args.jobs)

    if args.verify:
        parts = [np.load(args.out / f"{name}.npz")["actions"] for name, _ in TR_TO_GT_LEGS]
        full = np.concatenate(parts, axis=0)
        np.savez_compressed(args.out / "tr_to_gt_full.npz", actions=full)
        rep = verify_tr_to_gt_replay(full, start_state=args.start_state, save_final_state=args.out / "gt_lobby_000c.state")
        (args.out / "tr_to_gt_verify.json").write_text(json.dumps(rep, indent=2) + "\n")
        print(json.dumps(rep, indent=2))
        return 0 if rep["ok"] else 1

    env = make_alttp_env("NONE")
    env.reset()
    init_state = args.start_state if args.start <= 1 else (args.out / f"{TR_TO_GT_LEGS[args.start - 2][0]}.state")
    env.em.set_state(load_state_file(init_state))
    session = ControllerSession(env)
    manifest: list[dict[str, Any]] = []
    for idx in range(args.start, args.end + 1):
        name, fn = TR_TO_GT_LEGS[idx - 1]
        print(f"[tr_to_gt] leg {idx}/{len(TR_TO_GT_LEGS)} ({name}) ...", flush=True)
        n0 = session.frame_count
        entry = fn(session, jobs=jobs)
        seg = session.recorded_actions()[n0:]
        np.savez_compressed(args.out / f"{name}.npz", actions=seg)
        save_state_file(args.out / f"{name}.state", env.em.get_state())
        manifest.append(entry)
        w = env.data.memory.blocks[0x7E0000]
        print(
            f"  OK {name}: {entry['strategy']} {entry['frames']}f hp={entry['hp_start']}->{entry['hp_end']} "
            f"{'IN' if entry['indoors'] else ('DW' if entry['dark_world'] else 'LW')} "
            f"{entry['room'] if entry['indoors'] else entry['screen']} xy=({entry['x']},{entry['y']}) "
            f"sw={w[0xF359]} bow={w[0xF340]} rup={entry['rupees']} b={entry['bombs']} arr={w[0xF377]}",
            flush=True,
        )
    env.close()
    (args.out / "tr_to_gt_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
