"""C11 Clean Bridge: Ice Palace Exit (OW 0x75) -> Ice Rod -> Flute Bird -> Ether -> Misery Mire Lobby (IN 0x0098).

Chains continuously from any natural Ice Palace exit at ``OW 0x75 (3256, 3531)``
(defaults to ``snes/alttp/recordings/ice_palace_c10_dev/ice_palace_done_ow75.state``;
parameterized via ``--start-state`` / ``--out`` for real power-on chaining):
1. ``i2m_01_75_mirror_to_6a_shovel``: Mirror ``OW 0x75 -> LW 0x35`` -> swim NW -> ``0x2D -> 0x2C``
   (heal) -> ``0x18 -> 0x10`` -> NW Portal -> ``0x50 -> 0x58 -> 0x69 -> 0x6A`` -> Flute Boy (Shovel ``$F34C==1``)
2. ``i2m_02_6a_flute_bird``: Mirror ``DW 0x6A -> LW 0x2A`` -> dig Flute (``$F34C==2``) ->
   Kakariko Weathervane (``OW 0x18``) -> activate Flute Bird (``$F34C==3``)
3. ``i2m_03_flute8_ice_rod``: Flute #8 -> ``OW 0x3F -> 0x37`` -> bomb Ice Rod Cave (``IN 0x0120``) ->
   Ice Rod (``$F346==1``) (skipped cleanly if already owned)
4. ``i2m_04_flute1_ether_tablet``: Flute #1 -> Death Mountain ``OW 0x03`` -> DW Portal ``0x43`` ->
   Mirror ``OW 0x03 (2065, 361)`` -> Ether Tablet + Book of Mudora -> Ether Medallion (``$F348==1``)
5. ``i2m_05_flute6_mire_0098``: Flute #6 -> Desert ``OW 0x30`` -> Titan's Mitt rock -> DW Mire Portal
   ``0x70`` -> cast Ether Medallion on seal -> enter Misery Mire Lobby (``IN 0x0098``).

Zero RAM writes; zero state loads in replay; zero deaths; 100% NMG glitchless.
Accepts both ``ControllerSession`` and ``_LegSession``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from alttp.paths import GAME_DIR
from alttp.routes.dark_world_ow.pod_to_swamp import (
    DEFAULT_JOBS,
    ITEM_BOMBS,
    ITEM_HAMMER,
    _cap_jobs,
    _compat,
    _direct_tas,
    _equip_item,
    _exit_indoor_south,
    _heal_at_links_house,
    _leg_entry,
    _open_chest_up,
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

RECORDING_DIR = GAME_DIR / "recordings" / "c11_ice_to_mire_dev"
START_STATE = GAME_DIR / "recordings" / "ice_palace_c10_dev" / "ice_palace_done_ow75.state"

ITEM_ETHER = 9
ITEM_FLUTE = 13
ITEM_BOOK = 15

_LAKE_ISLAND_TO_NW_WPS: tuple[tuple[int, int], ...] = (
    (3160, 3529),
    (3140, 3543),
    (3091, 3543),
    (3082, 3519),
    (3077, 3423),
    (3043, 3356),
    (2989, 3301),
    (2923, 3268),
    (2904, 3224),
    (2904, 3200),
    (2880, 3200),
    (2864, 3180),
    (2864, 3052),
)

_2C_TO_10E_HOPS: tuple[tuple[int, tuple[int, int], str], ...] = (
    (0x2B, (2052, 2937), "L"),
    (0x33, (1711, 3040), "D"),
    (0x32, (1540, 3257), "L"),
    (0x2A, (1123, 3076), "U"),
    (0x29, (1028, 2967), "L"),
    (0x18, (904, 2564), "U"),
    (0x10, (144, 1540), "U"),
    (0x00, (88, 1028), "U"),
    (0x10, (376, 996), "D"),
)

_DM_LW_TO_PORTAL_WPS: tuple[tuple[int, int], ...] = (
    (1648, 880),
    (1720, 888),
    (1821, 961),
    (1965, 961),
    (2024, 916),
    (2024, 844),
    (2080, 792),
    (2176, 792),
    (2176, 696),
    (2158, 680),
    (2134, 680),
    (2086, 698),
    (1798, 698),
    (1669, 572),
    (1640, 544),
    (1640, 352),
    (1680, 344),
    (1706, 370),
    (1798, 462),
    (1820, 472),
    (2084, 472),
    (2107, 461),
    (2125, 443),
    (2272, 440),
    (2288, 421),
    (2288, 397),
    (2303, 354),
)

_DM_DW_TO_MIRROR_WPS: tuple[tuple[int, int], ...] = (
    (2328, 363),
    (2328, 607),
    (2344, 703),
    (2200, 701),
    (2133, 680),
    (2085, 698),
    (1773, 698),
    (1640, 549),
    (1640, 357),
    (1664, 344),
    (1808, 344),
    (1826, 362),
    (2065, 361),
)

_DM_UPPER_TO_ETHER_WPS: tuple[tuple[int, int], ...] = (
    (2065, 214),
    (2072, 191),
    (2141, 115),
    (2144, 80),
    (1808, 80),
    (1736, 74),
    (1728, 78),
)

_DW70_TO_MIRE_SEAL_WPS: tuple[tuple[int, int], ...] = (
    (115, 3986),
    (112, 3814),
    (144, 3747),
    (144, 3579),
    (161, 3561),
    (283, 3560),
    (296, 3539),
    (296, 3418),
    (272, 3416),
    (272, 3368),
    (288, 3350),
    (294, 3320),
)


def _advance_dialogue(
    session: Any, *, stop_fn: Callable[[bytes | bytearray], bool], max_frames: int = 1200, reason: str = "dlg",
) -> None:
    """Advance mode 0x0E.02 text boxes (choosing row 0 / YES) and item fanfares until ``stop_fn(wram)`` is True."""
    idle, tap_a, tap_u = chord("-"), chord("A"), chord("U")
    for k in range(max_frames):
        ram = session.wram()
        mode, sub, hp = int(ram[0x10]), int(ram[0x11]), int(ram[0xF36D])
        if mode == 0x12 or hp <= 0:
            raise RuntimeError(f"{reason}: Link died during dialogue")
        if stop_fn(ram):
            return
        if mode == 0x0E and sub == 2:
            act = (tap_u if k % 4 == 0 else idle) if int(ram[0x1CE8]) != 0 else (tap_a if k % 4 == 0 else idle)
            session.step(act, reason=reason)
        else:
            session.step(idle, reason=reason)
    raise TimeoutError(f"{reason}: dialogue timed out ({read_ram_summary(session.env.get_ram())})")


def _flute_fly(session: Any, dest: int, want_screen: int, *, reason: str = "flute_fly") -> None:
    """Equip Flute Bird (``$F34C==3``), open warp map, select destination ``1..8``, and land on ``want_screen``."""
    if int(session.wram()[0xF34C]) < 3:
        raise RuntimeError(f"{reason}: Flute Bird not activated ($F34C={int(session.wram()[0xF34C])})")
    _equip_item(session, ITEM_FLUTE, reason=f"{reason}_equip")

    # Press Y and wait for Flute map mode (0x0E.0A) while bird swoops in (retry once if previous bird was still leaving).
    for _attempt in range(3):
        _step_n(session, "Y", 4, f"{reason}_play")
        for _ in range(280):
            ram = session.wram()
            if int(ram[0x10]) == 0x12 or int(ram[0xF36D]) <= 0:
                raise RuntimeError(f"{reason}: Link died calling Flute bird")
            if int(ram[0x10]) == 0x0E and int(ram[0x11]) == 0x0A:
                break
            session.step(chord("-"), reason=f"{reason}_bird_in")
        if int(session.wram()[0x10]) == 0x0E and int(session.wram()[0x11]) == 0x0A:
            break
        _step_n(session, "D", 12, f"{reason}_nudge")
        _step_n(session, "-", 40, f"{reason}_retry_wait")
    if not (int(session.wram()[0x10]) == 0x0E and int(session.wram()[0x11]) == 0x0A):
        raise TimeoutError(f"{reason}: Flute map menu did not open ({read_ram_summary(session.env.get_ram())})")

    # Wait for Flute map fade-in, then closed-loop step cursor $1AF0 to (dest - 1) and confirm with A!
    _step_n(session, "-", 75, f"{reason}_map_ready")
    target_idx = (int(dest) - 1) % 8
    for _ in range(16):
        cur = int(session.wram()[0x1AF0]) % 8
        if cur == target_idx:
            break
        fwd = (target_idx - cur) % 8
        bwd = (cur - target_idx) % 8
        _step_n(session, "R" if fwd <= bwd else "L", 2, f"{reason}_sel")
        _step_n(session, "-", 6, f"{reason}_sel_w")
    _step_n(session, "A", 4, f"{reason}_confirm")

    # Wait for landing on want_screen in normal OW play (mode 9.0).
    for _ in range(420):
        ram = session.wram()
        if int(ram[0x10]) == 0x12 or int(ram[0xF36D]) <= 0:
            raise RuntimeError(f"{reason}: Link died landing from Flute #{dest}")
        if (not bool(ram[0x1B])) and (not bool(ram[0xF3CA])) and int(ram[0x8A]) == want_screen and int(ram[0x10]) == 9 and int(ram[0x11]) == 0:
            return
        session.step(chord("-"), reason=f"{reason}_land")
    raise TimeoutError(f"{reason}: Flute #{dest} landing on 0x{want_screen:02X} timed out ({read_ram_summary(session.env.get_ram())})")


def _refill_arrows_at_pond_of_happiness(s: Any, *, reason: str = "i2m_01_pond") -> None:
    """Spend 100 rupees at Pond of Happiness (``0x0115`` on ``LW 0x35``) to upgrade & refill Arrows to 35."""
    for _ in range(36):
        if _u16(s.wram(), 0x22) <= 3228:
            break
        s.step(chord("L"), reason=f"{reason}_l")
    for _ in range(36):
        if _u16(s.wram(), 0x20) <= 3504:
            break
        s.step(chord("U"), reason=f"{reason}_u")
    for _ in range(180):
        r = s.wram()
        if bool(r[0x1B]) and int(r[0x10]) == 7 and int(r[0x11]) == 0:
            break
        if not bool(r[0x1B]) and int(r[0x11]) == 0:
            lx = _u16(r, 0x22)
            s.step(chord("U+R" if lx < 3238 else ("U+L" if lx > 3242 else "U")), reason=f"{reason}_enter")
        else:
            s.step(chord("-"), reason=f"{reason}_wait")
    if not (bool(s.wram()[0x1B]) and _u16(s.wram(), 0xA0) == 0x0115):
        raise RuntimeError(f"{reason}: failed entering Pond of Happiness ({read_ram_summary(s.env.get_ram())})")
    for _ in range(260):
        if int(s.wram()[0x10]) == 0x0E:
            break
        s.step(chord("U"), reason=f"{reason}_to_pond")
    for f in range(2600):
        w = s.wram()
        mode, sub = int(w[0x10]), int(w[0x11])
        if int(w[0xF377]) >= 25 and mode == 7 and sub == 0:
            break
        if mode == 7 and sub == 0:
            _step_n(s, "D", 12, f"{reason}_back")
            for _ in range(60):
                if int(s.wram()[0x10]) == 0x0E:
                    break
                s.step(chord("U"), reason=f"{reason}_retrig")
            continue
        if mode == 0x0E and sub == 2:
            mid, cur = _u16(w, 0x1CF0), int(w[0x1CE8])
            if mid in (0x014E, 0x0095) and cur == 0:
                s.step(chord("D" if f % 6 == 0 else "-"), reason=f"{reason}_sel")
            else:
                s.step(chord("A" if f % 6 == 0 else "-"), reason=f"{reason}_dlg")
        else:
            s.step(chord("-"), reason=f"{reason}_anim")
    if int(s.wram()[0xF377]) < 25:
        raise RuntimeError(f"{reason}: Pond of Happiness arrow upgrade failed (arr={int(s.wram()[0xF377])})")
    _walk_indoor(s, 2680, 9160, tol=4, max_frames=480, reason=f"{reason}_out")
    _exit_indoor_south(s, door_x=2680, want_screen=0x35, min_y=3460, reason=f"{reason}_exit")
    _ow_wps(s, ((3220, 3524),), tol=6, max_frames=200, reason=f"{reason}_clear_rock")


def _resupply_bombs_in_kakariko(s: Any, *, reason: str = "i2m_02_well") -> None:
    """Drop into Kakariko Well (``0x002F`` on ``OW 0x18``) for +3 Bombs and +60 Rupees, then exit to ``OW 0x18``."""
    _ow_bfs_to(s, (96, 1656), tol=4, max_frames=1600, reason=f"{reason}_top")
    for _ in range(30):
        if _u16(s.wram(), 0x22) <= 88:
            break
        s.step(chord("L"), reason=f"{reason}_align")
    for _ in range(280):
        r = s.wram()
        if bool(r[0x1B]) and _u16(r, 0xA0) == 0x002F and int(r[0x10]) == 7 and int(r[0x11]) == 0 and int(r[0x5D]) == 0:
            break
        s.step(chord("D" if not bool(r[0x1B]) and int(r[0x11]) == 0 else "-"), reason=f"{reason}_drop")
    _step_n(s, "-", 70, f"{reason}_land")
    if not (bool(s.wram()[0x1B]) and _u16(s.wram(), 0xA0) == 0x002F):
        raise RuntimeError(f"{reason}: failed dropping into Kakariko Well ({read_ram_summary(s.env.get_ram())})")
    _walk_indoor(s, 7800, 1424, tol=2, max_frames=120, reason=f"{reason}_c1")
    _open_chest_up(s, 7800, 1420, face="U", reason=f"{reason}_open1")
    for tx, ty in ((7768, 1416), (7768, 1332), (7824, 1332), (7824, 1352)):
        _walk_indoor(s, tx, ty, tol=2, max_frames=200, reason=f"{reason}_topw")
    for cx in (7840, 7872, 7904):
        _walk_indoor(s, cx, 1352, tol=2, max_frames=160, reason=f"{reason}_c_{cx}")
        _open_chest_up(s, cx, 1348, face="U", reason=f"{reason}_o_{cx}")
    for tx, ty in ((8056, 1372), (8056, 1476)):
        _walk_indoor(s, tx, ty, tol=4, max_frames=360, reason=f"{reason}_se")
    _exit_indoor_south(s, door_x=8056, want_screen=0x18, min_y=1720, reason=f"{reason}_exit")
    if int(s.wram()[0xF343]) < 4:
        raise RuntimeError(f"{reason}: Kakariko Well did not grant >=4 bombs (b={int(s.wram()[0xF343])})")


def play_i2m_01_75_mirror_to_6a_shovel(session: Any, *, jobs: int = DEFAULT_JOBS) -> dict[str, Any]:
    """Leg 1: Mirror ``DW 0x75 -> LW 0x35`` -> ``0x2C`` -> NW Portal -> ``DW 0x6A`` -> Shovel (``$F34C==1``)."""
    del jobs
    s = _compat(session)
    hp0, f0 = int(s.wram()[0xF36D]), s.frame_count

    _use_mirror_to_lw(s, want_screen=0x35, reason="i2m_01_mirror_35")
    if int(s.wram()[0xF377]) < 20 and _u16(s.wram(), 0xF360) >= 100:
        _refill_arrows_at_pond_of_happiness(s, reason="i2m_01_pond")
    # Swim straight west off middle island (avoids both portals) and NW to Lake Hylia north exit -> 0x2D!
    _ow_wps(
        s,
        _LAKE_ISLAND_TO_NW_WPS,
        stop_fn=lambda r: int(r[0x8A]) == 0x2D and int(r[0x10]) == 9 and int(r[0x11]) == 0,
        swim_boost=True,
        tol=8,
        max_frames=1800,
        reason="i2m_01_35_to_2d",
    )
    if int(s.wram()[0x8A]) != 0x2D:
        _ow_cross(s, 0x2D, (2864, 3076), "U", reason="i2m_01_cross_2d")
    _ow_cross(s, 0x2C, (2564, 2922), "L", reason="i2m_01_to_2c")
    max_hp = int(s.wram()[0xF36C])
    if int(s.wram()[0xF36D]) < min(max_hp, 80):
        _heal_at_links_house(s, min_hp=min(max_hp, 80), reason="i2m_01_heal")

    for tgt, xy, d in _2C_TO_10E_HOPS:
        _ow_cross(s, tgt, xy, d, reason=f"i2m_01_to_{tgt:02x}")
    _equip_item(s, ITEM_HAMMER, reason="i2m_01_equip_hammer")
    if not _direct_tas(s, "306_ow_lw_s10.json", shifts=(0, 1, -1, 2, -2, 4), max_frames=850, reason="i2m_01_306"):
        raise RuntimeError(f"i2m_01: 306_ow_lw_s10 NW portal failed ({read_ram_summary(s.env.get_ram())})")
    if not _direct_tas(s, "307_ow_dw_s50.json", shifts=(0, 1, -1, 2, -2, 4, 15, 30, 45), max_frames=700, reason="i2m_01_307"):
        _step_n(s, "U+L", 12, "i2m_01_50_pos")
        _step_n(s, "B", 4, "i2m_01_50_cut")
        _step_n(s, "-", 14, "i2m_01_50_wait")
        _ow_wps(s, ((352, 1328), (344, 1256)), tol=1, max_frames=400, reason="i2m_01_50_align")
        for k in range(360):
            ram = s.wram()
            if int(ram[0x10]) == 9 and int(ram[0x11]) == 0 and _u16(ram, 0x22) <= 132:
                break
            ly = _u16(ram, 0x20)
            mv = "U+L" if ly > 1258 else ("D+L" if ly < 1254 else "L")
            s.step(chord(f"{mv}+B" if k % 22 == 10 else mv), reason="i2m_01_50_west")
        _ow_cross(s, 0x58, (128, 1508), "D", reason="i2m_01_50_to_58")

    # DW 0x58 -> 0x69 -> 0x6A (west) -> 0x72 -> 0x6A (Haunted Grove clearing — Flute Boy!).
    for tgt, xy, d in (
        (0x69, (848, 2532), "D"),
        (0x6A, (992, 2976), "R"),
        (0x72, (1075, 3040), "D"),
    ):
        _ow_cross(s, tgt, xy, d, reason=f"i2m_01_to_{tgt:02x}")
    # Walk DW 0x72 south around trees, slash bush at (1232, 3208), then walk north into DW 0x6A clearing!
    _ow_wps(s, ((1090, 3180), (1120, 3208), (1224, 3208)), tol=4, max_frames=600, reason="i2m_01_72_to_bush")
    for k in range(180):
        ram = s.wram()
        if int(ram[0x10]) == 9 and int(ram[0x11]) == 0 and _u16(ram, 0x22) >= 1240:
            break
        ly = _u16(ram, 0x20)
        mv = "R+U" if ly > 3210 else ("R+D" if ly < 3206 else "R")
        s.step(chord(f"{mv}+B" if k % 18 == 6 else mv), reason="i2m_01_72_cut_east")
    for k in range(280):
        ram = s.wram()
        if int(ram[0x8A]) == 0x6A and int(ram[0x10]) == 9 and int(ram[0x11]) == 0:
            break
        if int(ram[0x10]) != 9 or int(ram[0x11]) != 0:
            s.step(chord("-"), reason="i2m_01_72_wait")
            continue
        lx = _u16(ram, 0x22)
        mv = "U+R" if lx < 1240 else ("U+L" if lx > 1244 else "U")
        s.step(chord(f"{mv}+B" if k % 22 == 10 else mv), reason="i2m_01_72_north_6a")
    if int(s.wram()[0x8A]) != 0x6A:
        raise RuntimeError(f"i2m_01: failed entering DW 0x6A clearing ({read_ram_summary(s.env.get_ram())})")

    # Approach Flute Boy (sprite 0x2E at (1256, 2792)) in DW Haunted Grove, face RIGHT, talk (`A`), receive Shovel!
    if int(s.wram()[0xF34C]) < 1:
        _ow_bfs_to(
            s,
            (1232, 2792),
            tol=8,
            max_frames=1400,
            stop_fn=lambda r: int(r[0x10]) == 0x0E and int(r[0x11]) == 2,
            reason="i2m_01_flute_boy",
        )
        for _ in range(3):
            if int(s.wram()[0x10]) == 0x0E and int(s.wram()[0x11]) == 2:
                break
            _step_n(s, "R", 6, "i2m_01_fb_face")
            _step_n(s, "A", 4, "i2m_01_fb_talk")
            _step_n(s, "-", 12, "i2m_01_fb_wait")
        _advance_dialogue(
            s,
            stop_fn=lambda r: int(r[0xF34C]) >= 1 and int(r[0x10]) == 9 and int(r[0x11]) == 0 and int(r[0x5D]) == 0,
            max_frames=1800,
            reason="i2m_01_shovel_dlg",
        )
    if int(s.wram()[0xF34C]) < 1:
        raise RuntimeError(f"i2m_01: failed to obtain Shovel ($F34C={int(s.wram()[0xF34C])})")
    return _leg_entry("i2m_01_75_mirror_to_6a_shovel", "nw_portal_to_shovel", s.frame_count - f0, read_ram_summary(s.env.get_ram()), s.wram(), hp0)


def play_i2m_02_6a_flute_bird(session: Any, *, jobs: int = DEFAULT_JOBS) -> dict[str, Any]:
    """Leg 2: Mirror ``DW 0x6A -> LW 0x2A`` -> dig Flute (``$F34C==2``) -> Kakariko Weathervane -> Bird (``$F34C==3``)."""
    del jobs
    s = _compat(session)
    hp0, f0 = int(s.wram()[0xF36D]), s.frame_count

    if int(s.wram()[0xF34C]) < 2:
        # Mirror from DW 0x6A at (1280, 2840) (wide open meadow well east of the x=1224 exit corridor!).
        _ow_bfs_to(s, (1280, 2840), tol=6, max_frames=900, reason="i2m_02_mirror_pos")
        _use_mirror_to_lw(s, want_screen=0x2A, reason="i2m_02_mirror_2a")
        _equip_item(s, ITEM_FLUTE, reason="i2m_02_equip_shovel")

        # Walk to NW flower pocket (1164, 2691), face RIGHT, dig with Y -> Flute pops out at (1188, 2691)!
        _ow_bfs_to(s, (1164, 2691), tol=2, max_frames=900, slash=False, reason="i2m_02_dig_spot")
        for dx_off, dy_off in ((0, 0), (-4, 0), (4, 0), (0, 6), (0, -6)):
            if int(s.wram()[0xF34C]) >= 2:
                break
            _ow_wps(s, ((1164 + dx_off, 2691 + dy_off),), tol=1, max_frames=120, reason="i2m_02_dig_adj")
            _step_n(s, "R", 2, "i2m_02_dig_face")
            _step_n(s, "Y", 4, "i2m_02_dig")
            _step_n(s, "-", 38, "i2m_02_dig_wait")
            for _ in range(28):
                ram = s.wram()
                if int(ram[0xF34C]) >= 2 or (int(ram[0x10]) == 0x0E and int(ram[0x11]) == 2):
                    break
                s.step(chord("R"), reason="i2m_02_grab_flute")
            if int(s.wram()[0xF34C]) >= 2 or (int(s.wram()[0x10]) == 0x0E and int(s.wram()[0x11]) == 2):
                _advance_dialogue(
                    s,
                    stop_fn=lambda r: int(r[0xF34C]) >= 2 and int(r[0x10]) == 9 and int(r[0x11]) == 0 and int(r[0x5D]) == 0,
                    max_frames=1000,
                    reason="i2m_02_flute_dlg",
                )
        if int(s.wram()[0xF34C]) < 2:
            raise RuntimeError(f"i2m_02: failed to dig Flute ($F34C={int(s.wram()[0xF34C])}, xy=({_u16(s.wram(),0x22)},{_u16(s.wram(),0x20)}))")

    # Exit LW 0x2A clearing south -> 0x32, slash south through bushes at (1248, 3184..3264) to open road y=3280 -> 0x2A -> 0x29 -> 0x18!
    _ow_cross(s, 0x32, (1240, 3040), "D", reason="i2m_02_to_32")
    for k in range(280):
        ram = s.wram()
        if int(ram[0x10]) == 9 and int(ram[0x11]) == 0 and _u16(ram, 0x20) >= 3272:
            break
        lx = _u16(ram, 0x22)
        mv = "D+R" if lx < 1244 else ("D+L" if lx > 1252 else "D")
        s.step(chord(f"{mv}+B" if k % 18 == 6 else mv), reason="i2m_02_32_cut_south")
    for tgt, xy, d in (
        (0x2A, (1123, 3076), "U"),
        (0x29, (1028, 2967), "L"),
        (0x18, (904, 2564), "U"),
    ):
        _ow_cross(s, tgt, xy, d, reason=f"i2m_02_to_{tgt:02x}")
    if int(s.wram()[0xF34C]) < 3:
        _ow_bfs_to(s, (512, 2008), tol=4, max_frames=1600, reason="i2m_02_weathervane")
        _equip_item(s, ITEM_FLUTE, reason="i2m_02_equip_flute")
        _step_n(s, "U", 4, "i2m_02_face_vane")
        _step_n(s, "Y", 4, "i2m_02_play_vane")
        _advance_dialogue(
            s,
            stop_fn=lambda r: int(r[0xF34C]) >= 3 and int(r[0x10]) == 9 and int(r[0x11]) == 0 and int(r[0x5D]) == 0,
            max_frames=1400,
            reason="i2m_02_bird_cutscene",
        )
    if int(s.wram()[0xF34C]) < 3:
        raise RuntimeError(f"i2m_02: Flute Bird not activated ($F34C={int(s.wram()[0xF34C])})")
    if int(s.wram()[0xF343]) < 4:
        _resupply_bombs_in_kakariko(s, reason="i2m_02_shop")
    return _leg_entry("i2m_02_6a_flute_bird", "dig_flute_activate_bird", s.frame_count - f0, read_ram_summary(s.env.get_ram()), s.wram(), hp0)


def play_i2m_03_flute8_ice_rod(session: Any, *, jobs: int = DEFAULT_JOBS) -> dict[str, Any]:
    """Leg 3: Flute #8 -> ``OW 0x3F -> 0x37`` -> Ice Rod Cave (``IN 0x0120``) -> Ice Rod (``$F346==1``)."""
    del jobs
    s = _compat(session)
    hp0, f0 = int(s.wram()[0xF36D]), s.frame_count
    if int(s.wram()[0xF346]) >= 1:
        return _leg_entry("i2m_03_flute8_ice_rod", "already_owned", 0, read_ram_summary(s.env.get_ram()), s.wram(), hp0)

    _flute_fly(s, 8, 0x3F, reason="i2m_03_flute8")
    _ow_cross(s, 0x37, (3953, 3590), "U", reason="i2m_03_3f_to_37")
    # 100% glitchless vanilla walk north/west on OW 0x37 to Ice Rod Cave cracked wall (0x153) at (3656, 3160)!
    _ow_bfs_to(s, (3656, 3168), tol=4, max_frames=1600, reason="i2m_03_37_wall")
    _equip_item(s, ITEM_BOMBS, reason="i2m_03_equip_bombs")
    if (int(s.wram()[0xF280 + 0x37]) & 0x02) == 0:
        _step_n(s, "U", 16, "i2m_03_touch_wall")
        _step_n(s, "Y", 4, "i2m_03_drop_bomb")
        _step_n(s, "D", 20, "i2m_03_step_back")
        for _ in range(240):
            if (int(s.wram()[0xF280 + 0x37]) & 0x02) != 0:
                break
            s.step(chord("-"), reason="i2m_03_wait_boom")
        _step_n(s, "-", 24, "i2m_03_boom_clear")

    arrived = lambda r: bool(r[0x1B]) and _u16(r, 0xA0) == 0x0120 and int(r[0x10]) == 7 and int(r[0x11]) == 0
    for _ in range(260):
        ram = s.wram()
        if arrived(ram):
            break
        if not bool(ram[0x1B]) and int(ram[0x10]) == 9 and int(ram[0x11]) == 0:
            lx = _u16(ram, 0x22)
            s.step(chord("U+R" if lx < 3654 else ("U+L" if lx > 3658 else "U")), reason="i2m_03_enter_0120")
        else:
            s.step(chord("-"), reason="i2m_03_wait_0120")
    if not arrived(s.wram()):
        raise RuntimeError(f"i2m_03: failed entering Ice Rod Cave 0x0120 ({read_ram_summary(s.env.get_ram())})")

    for xy in ((120, 9408), (104, 9390), (104, 9342), (96, 9312)):
        _walk_indoor(s, xy[0], xy[1], tol=3, max_frames=500, reason="i2m_03_in")
    _open_chest_up(s, 96, 9306, face="U", reason="i2m_03_chest")
    if int(s.wram()[0xF346]) < 1:
        raise RuntimeError(f"i2m_03: Ice Rod chest did not grant Ice Rod ($F346={int(s.wram()[0xF346])})")
    for xy in ((104, 9342), (104, 9390), (120, 9408), (120, 9680)):
        _walk_indoor(s, xy[0], xy[1], tol=3, max_frames=500, reason="i2m_03_out")
    _exit_indoor_south(s, door_x=120, want_screen=0x37, min_y=3140, reason="i2m_03_exit")
    return _leg_entry("i2m_03_flute8_ice_rod", "flute8_ice_rod_0120", s.frame_count - f0, read_ram_summary(s.env.get_ram()), s.wram(), hp0)


def play_i2m_04_flute1_ether_tablet(session: Any, *, jobs: int = DEFAULT_JOBS) -> dict[str, Any]:
    """Leg 4: Flute #1 -> Death Mountain ``OW 0x03`` -> DW ``0x43`` -> Mirror -> Ether Tablet (``$F348==1``)."""
    del jobs
    s = _compat(session)
    hp0, f0 = int(s.wram()[0xF36D]), s.frame_count
    if int(s.wram()[0xF348]) >= 1:
        return _leg_entry("i2m_04_flute1_ether_tablet", "already_owned", 0, read_ram_summary(s.env.get_ram()), s.wram(), hp0)

    _flute_fly(s, 1, 0x03, reason="i2m_04_flute1")
    on_43 = lambda r: bool(r[0xF3CA]) and int(r[0x8A]) == 0x43 and int(r[0x10]) == 9 and int(r[0x11]) == 0

    def _dm_to_43(sess: Any, w: int) -> None:
        if w > 0:
            _step_n(sess, "-", w, "i2m_04_dm_w")
        _ow_wps(sess, _DM_LW_TO_PORTAL_WPS, stop_fn=on_43, tol=3, max_frames=2600, reason="i2m_04_dm_portal")
        for _ in range(280):
            if on_43(sess.wram()):
                return
            sess.step(chord("-"), reason="i2m_04_43_wait")
        raise TimeoutError("i2m_04: failed warping to DW 0x43")

    _pick_best_hp(s, _dm_to_43, (0, 20, 45), max(48, int(s.wram()[0xF36D]) - 8), "i2m_04_dm_portal")

    # Walk DW 0x43 -> (2065, 361) via tile BFS -> Mirror to LW 0x03 upper plateau below Tower of Hera!
    def _dw43_to_mirror(sess: Any, w: int) -> None:
        if w > 0:
            _step_n(sess, "-", w, "i2m_04_43_w")
        _ow_bfs_to(sess, (2065, 361), tol=6, max_frames=2200, slash=False, reason="i2m_04_dw43_walk")

    _pick_best_hp(s, _dw43_to_mirror, (0, 20, 45), max(48, int(s.wram()[0xF36D]) - 8), "i2m_04_dw43_walk")
    _use_mirror_to_lw(s, want_screen=0x03, reason="i2m_04_mirror_03")

    # Walk north/west across upper Death Mountain to Ether Tablet at (1728, 78) and read with Book of Mudora!
    _ow_wps(s, _DM_UPPER_TO_ETHER_WPS[:-1], tol=4, max_frames=1600, reason="i2m_04_to_ether")
    _ow_wps(s, ((1728, 78),), tol=1, max_frames=200, reason="i2m_04_align_tablet")
    _equip_item(s, ITEM_BOOK, reason="i2m_04_equip_book")
    _step_n(s, "U+Y", 4, "i2m_04_read_tablet")
    _advance_dialogue(
        s,
        stop_fn=lambda r: int(r[0xF348]) >= 1 and int(r[0x10]) == 9 and int(r[0x11]) == 0 and int(r[0x5D]) == 0,
        max_frames=1600,
        reason="i2m_04_ether_cutscene",
    )
    if int(s.wram()[0xF348]) < 1:
        raise RuntimeError(f"i2m_04: failed to obtain Ether Medallion ($F348={int(s.wram()[0xF348])})")
    return _leg_entry("i2m_04_flute1_ether_tablet", "flute1_dm_ether", s.frame_count - f0, read_ram_summary(s.env.get_ram()), s.wram(), hp0)


def play_i2m_05_flute6_mire_0098(session: Any, *, jobs: int = DEFAULT_JOBS) -> dict[str, Any]:
    """Leg 5: Flute #6 -> Desert ``OW 0x30`` -> Mire Portal ``DW 0x70`` -> Ether -> Misery Mire ``IN 0x0098``."""
    del jobs
    s = _compat(session)
    hp0, f0 = int(s.wram()[0xF36D]), s.frame_count

    # Step away from Ether Tablet slightly; if HP < 80, quick Flute #4 -> Link's House heal to full HP!
    _step_n(s, "R", 16, "i2m_05_clear_tablet")
    max_hp = int(s.wram()[0xF36C])
    if int(s.wram()[0xF36D]) < min(max_hp, 80):
        _flute_fly(s, 4, 0x2C, reason="i2m_05_flute4_heal")
        _heal_at_links_house(s, min_hp=min(max_hp, 88), reason="i2m_05_heal")
    _flute_fly(s, 6, 0x30, reason="i2m_05_flute6")

    # Walk straight right along y=4008 to touch Titan's Mitt rock at (144, 4008), lift & throw, step onto DW Portal!
    for _ in range(45):
        if _u16(s.wram(), 0x22) >= 143:
            break
        s.step(chord("R"), reason="i2m_05_to_rock")
    on_70 = lambda r: bool(r[0xF3CA]) and int(r[0x8A]) == 0x70 and int(r[0x10]) == 9 and int(r[0x11]) == 0
    for _attempt in range(3):
        if on_70(s.wram()):
            break
        _step_n(s, "R", 4, "i2m_05_face_rock")
        _step_n(s, "A", 4, "i2m_05_grab_rock")
        _step_n(s, "-", 30, "i2m_05_lift_rock")
        _step_n(s, "A", 4, "i2m_05_throw_rock")
        _step_n(s, "-", 8, "i2m_05_throw_settle")
        for _ in range(360):
            ram = s.wram()
            if int(ram[0x10]) == 0x12 or int(ram[0xF36D]) <= 0:
                raise RuntimeError("i2m_05: Link died entering Mire Portal")
            if on_70(ram):
                break
            if not bool(ram[0xF3CA]) and int(ram[0x10]) == 9 and int(ram[0x11]) == 0:
                s.step(chord("R"), reason="i2m_05_portal_walk")
            else:
                s.step(chord("-"), reason="i2m_05_portal_wait")
    if not on_70(s.wram()):
        raise RuntimeError(f"i2m_05: failed warping to DW 0x70 ({read_ram_summary(s.env.get_ram())})")

    # Walk north on DW 0x70 to Misery Mire medallion seal, cast Ether, and enter Misery Mire Lobby (IN 0x0098)!
    arrived = lambda r: bool(r[0x1B]) and bool(r[0xF3CA]) and _u16(r, 0xA0) == 0x0098 and int(r[0x10]) == 7 and int(r[0x11]) == 0

    def _seal_and_enter(sess: Any, w: int) -> None:
        if w > 0:
            _step_n(sess, "-", w, "i2m_05_70_w")
        _ow_bfs_to(sess, (294, 3320), tol=2, max_frames=2200, slash=True, reason="i2m_05_to_seal")
        if (int(sess.wram()[0xF280 + 0x70]) & 0x20) == 0:
            _equip_item(sess, ITEM_ETHER, reason="i2m_05_equip_ether")
            _step_n(sess, "Y", 4, "i2m_05_cast_ether")
            for _ in range(1200):
                ram = sess.wram()
                if int(ram[0x10]) == 0x12 or int(ram[0xF36D]) <= 0:
                    raise RuntimeError("i2m_05: Link died during Ether opening cutscene")
                if (int(ram[0xF280 + 0x70]) & 0x20) != 0 and int(ram[0x10]) == 9 and int(ram[0x11]) == 0 and int(ram[0x5D]) == 0:
                    break
                sess.step(chord("-"), reason="i2m_05_ether_cutscene")
        if (int(sess.wram()[0xF280 + 0x70]) & 0x20) == 0:
            raise RuntimeError(f"i2m_05: Misery Mire seal did not open (ow70=0x{int(sess.wram()[0xF280+0x70]):02X})")
        for _ in range(560):
            ram = sess.wram()
            if int(ram[0x10]) == 0x12 or int(ram[0xF36D]) <= 0:
                raise RuntimeError("i2m_05: Link died entering Misery Mire")
            if arrived(ram):
                return
            if not bool(ram[0x1B]) and int(ram[0x10]) == 9 and int(ram[0x11]) == 0:
                lx = _u16(ram, 0x22)
                sess.step(chord("U+R" if lx < 294 else ("U+L" if lx > 298 else "U")), reason="i2m_05_enter_0098")
            else:
                sess.step(chord("-"), reason="i2m_05_enter_wait")
        raise TimeoutError(f"i2m_05: failed entering Misery Mire 0x0098 ({read_ram_summary(sess.env.get_ram())})")

    _pick_best_hp(s, _seal_and_enter, (0, 20, 40, 60, 80), min(88, int(s.wram()[0xF36D])), "i2m_05_seal_enter")
    return _leg_entry("i2m_05_flute6_mire_0098", "ether_open_mire_0098", s.frame_count - f0, read_ram_summary(s.env.get_ram()), s.wram(), hp0)


ICE_TO_MIRE_LEGS: tuple[tuple[str, Callable[..., Any]], ...] = (
    ("i2m_01_75_mirror_to_6a_shovel", play_i2m_01_75_mirror_to_6a_shovel),
    ("i2m_02_6a_flute_bird", play_i2m_02_6a_flute_bird),
    ("i2m_03_flute8_ice_rod", play_i2m_03_flute8_ice_rod),
    ("i2m_04_flute1_ether_tablet", play_i2m_04_flute1_ether_tablet),
    ("i2m_05_flute6_mire_0098", play_i2m_05_flute6_mire_0098),
)


def play_ice_to_mire(session: Any, *, jobs: int = DEFAULT_JOBS) -> None:
    """Run complete C11 overworld bridge: Ice Palace Exit (OW 0x75) -> Misery Mire Lobby (IN 0x0098)."""
    s, w = _compat(session), _cap_jobs(jobs)
    for _name, fn in ICE_TO_MIRE_LEGS:
        fn(s, jobs=w)


def verify_ice_to_mire_replay(
    actions: np.ndarray, *, start_state: Path = START_STATE, save_final_state: Path | None = None,
) -> dict[str, Any]:
    """Replay complete tape from untouched ``start_state`` under ``guard_clean_replay``."""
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
            if int(ram[0x0010]) == 0x12 or hp <= 0:
                deaths += 1
        wram, summary = env.data.memory.blocks[0x7E0000], read_ram_summary(env.get_ram())
        summary.update({
            "dark_world": bool(wram[0xF3CA]),
            "ice_rod": int(wram[0xF346]),
            "flute": int(wram[0xF34C]),
            "ether": int(wram[0xF348]),
            "book": int(wram[0xF34E]),
            "hookshot": int(wram[0xF342]),
            "bombs": int(wram[0xF343]),
            "arrows": int(wram[0xF377]),
            "magic": int(wram[0xF36E]),
            "boots": int(wram[0xF355]),
            "lamp": int(wram[0xF34A]),
            "armor": int(wram[0xF35B]),
            "ow_70": int(wram[0xF280 + 0x70]),
            "y_item": int(wram[0x0202]),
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
        "indoors": bool(summary["indoors"]) is True,
        "dark_world": bool(summary["dark_world"]) is True,
        "room_0x0098": int(summary["room_id"]) == 0x0098,
        "has_control": bool(summary["has_control"]) is True,
        "ice_rod_ge_1": int(summary["ice_rod"]) >= 1,
        "flute_bird_3": int(summary["flute"]) >= 3,
        "ether_ge_1": int(summary["ether"]) >= 1,
        "hp_ge_72": int(summary["hp"]) >= 72,
        "magic_ge_40": int(summary["magic"]) >= 40,
        "arrows_ge_15": int(summary["arrows"]) >= 15,
        "bombs_ge_2": int(summary["bombs"]) >= 2,
        "hookshot_ge_1": int(summary["hookshot"]) >= 1,
        "boots_ge_1": int(summary["boots"]) >= 1,
        "lamp_ge_1": int(summary["lamp"]) >= 1,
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


def chain_verify_misery_mire(mire_entry_state: Path, out_dir: Path, *, jobs: int = DEFAULT_JOBS) -> dict[str, Any]:
    """Run ``play_misery_mire`` from ``mire_entry_state`` and verify clean replay to ``OW 0x70``."""
    from alttp.routes.misery_mire.legs import MIRE_SPECS, _run_spec, verify_misery_mire_replay

    out_dir.mkdir(parents=True, exist_ok=True)
    env = make_alttp_env("NONE")
    env.reset()
    env.em.set_state(load_state_file(mire_entry_state))
    session, w, t0 = ControllerSession(env), _cap_jobs(jobs), time.time()
    try:
        for idx, spec in enumerate(MIRE_SPECS, start=1):
            before, hp0 = session.frame_count, int(session.wram()[0xF36D])
            strat, _ = _run_spec(session, spec, jobs=w)
            print(
                f"  [mire {idx:02d}/{len(MIRE_SPECS)}] {spec.name}: {strat} "
                f"{session.frame_count - before}f hp={hp0}->{int(session.wram()[0xF36D])}",
                flush=True,
            )
        acts = session.recorded_actions()
    finally:
        env.close()
    done_state = out_dir / "mire_natural_done_ow70.state"
    np.savez_compressed(out_dir / "mire_chain_full.npz", actions=acts)
    res = verify_misery_mire_replay(acts, start_state=mire_entry_state, save_final_state=done_state)
    res.update({"elapsed_s": round(time.time() - t0, 1), "entry_state": str(mire_entry_state), "final_state": str(done_state)})
    (out_dir / "mire_chain_summary.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"MIRE_CHAIN ok={res['ok']} frames={res['frames']} min_hp={res['min_hp']} checks={res['checks']}", flush=True)
    return res


def _record_all(
    *, start_state: Path, out_dir: Path, jobs: int, resume: bool = False, start: int = 1, end: int = len(ICE_TO_MIRE_LEGS),
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    env = make_alttp_env("NONE")
    env.reset()
    all_chunks, stats, cur_state_path = [], [], start_state
    try:
        for idx, (name, fn) in enumerate(ICE_TO_MIRE_LEGS, start=1):
            npz_path, st_path = out_dir / f"{name}.npz", out_dir / f"{name}.state"
            if (idx < start or (resume and idx <= end)) and npz_path.exists() and st_path.exists():
                acts = np.asarray(np.load(npz_path)["actions"], dtype=np.int8)
                all_chunks.append(acts)
                cur_state_path = st_path
                env.em.set_state(load_state_file(st_path))
                sm, wr = read_ram_summary(env.get_ram()), env.data.memory.blocks[0x7E0000]
                stats.append(_leg_entry(name, "cached", len(acts), sm, wr, int(sm["hp"])))
                continue
            if idx > end:
                break
            env.em.set_state(load_state_file(cur_state_path))
            session, t0 = ControllerSession(env), time.time()
            meta = fn(session, jobs=_cap_jobs(jobs))
            dt, acts = time.time() - t0, session.recorded_actions()
            np.savez_compressed(npz_path, actions=acts)
            save_state_file(st_path, bytes(env.em.get_state()))
            cur_state_path = st_path
            all_chunks.append(acts)
            sm, wr = read_ram_summary(env.get_ram()), env.data.memory.blocks[0x7E0000]
            stats.append(meta if isinstance(meta, dict) else _leg_entry(name, "skill", len(acts), sm, wr, int(sm["hp"])))
            loc = f"IN 0x{sm['room_id']:04X}" if sm["indoors"] else f"OW 0x{sm['screen_id']:02X}"
            print(
                f"OK {idx}/{len(ICE_TO_MIRE_LEGS)} {name}: {len(acts)}f ({dt:.1f}s) "
                f"hp={sm['hp']}/{sm['max_hp']} {loc} xy=({sm['x']},{sm['y']}) "
                f"ir={wr[0xF346]} fl={wr[0xF34C]} eth={wr[0xF348]} b={wr[0xF343]} arr={wr[0xF377]} mag={wr[0xF36E]}",
                flush=True,
            )
    finally:
        env.close()
    return (np.concatenate(all_chunks, axis=0) if all_chunks else np.zeros((0, 12), dtype=np.int8)), stats


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Record & verify C11 Ice Palace Exit (OW 0x75) -> Misery Mire Lobby (IN 0x0098).")
    ap.add_argument("--start-state", type=Path, default=START_STATE)
    ap.add_argument("--out", "--out-dir", dest="out", type=Path, default=RECORDING_DIR)
    ap.add_argument("--jobs", type=int, default=DEFAULT_JOBS)
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--end", type=int, default=len(ICE_TO_MIRE_LEGS))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--chain-mire", action="store_true", help="Chain-verify Misery Mire from mire_entry_0x98.state")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    full_npz = args.out / "ice_to_mire_full.npz"
    entry_state = args.out / "mire_entry_0x98.state"
    summary_json = args.out / "summary.json"
    if args.chain_mire and args.verify_only:
        return 0 if chain_verify_misery_mire(entry_state, args.out, jobs=_cap_jobs(args.jobs))["ok"] else 1
    if args.verify_only:
        full_actions, stats = np.asarray(np.load(full_npz)["actions"], dtype=np.int8), []
    else:
        full_actions, stats = _record_all(
            start_state=args.start_state,
            out_dir=args.out,
            jobs=_cap_jobs(args.jobs),
            resume=args.resume,
            start=args.start,
            end=args.end,
        )
        if args.end < len(ICE_TO_MIRE_LEGS):
            return 0
        np.savez_compressed(full_npz, actions=full_actions)
    report = verify_ice_to_mire_replay(full_actions, start_state=args.start_state, save_final_state=entry_state)
    summary_json.write_text(
        json.dumps({"start_state": str(args.start_state), "tape": str(full_npz), "final_state": str(entry_state), "legs": stats, "replay": report}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"VERIFY ok={report['ok']} frames={report['frames']} min_hp={report['min_hp']} checks={report['checks']}", flush=True)
    if not report["ok"]:
        return 1
    return 0 if (not args.chain_mire or chain_verify_misery_mire(entry_state, args.out, jobs=_cap_jobs(args.jobs))["ok"]) else 1


__all__ = [
    "DEFAULT_JOBS",
    "ICE_TO_MIRE_LEGS",
    "RECORDING_DIR",
    "START_STATE",
    "chain_verify_misery_mire",
    "play_ice_to_mire",
    "verify_ice_to_mire_replay",
]

if __name__ == "__main__":
    raise SystemExit(main())
