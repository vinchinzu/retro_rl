"""C12 Clean Bridge: Misery Mire Exit (OW 0x70) -> Quake Medallion -> Turtle Rock Lobby (IN 0x00D6).

Chains continuously from any natural Misery Mire exit at ``OW 0x70 (296, 3290)``
(defaults to ``snes/alttp/recordings/misery_mire_c11_dev/misery_mire_done_ow70.state``;
parameterized via ``--start-state`` / ``--out`` for real power-on chaining):
1. ``m2t_01_70_to_4f_quake``: Mirror ``DW 0x70 -> LW 0x30`` -> Flute #3 ``LW 0x18`` ->
   NW Portal ``0x10 -> DW 0x50 -> 0x58 -> 0x73 -> 0x74 -> 0x6C -> 0x6D`` (3 Hammer pegs) ->
   ``0x65 -> 0x5D -> 0x55 -> 0x56 -> 0x57 -> 0x4F`` (Lake of Ill Omen) -> throw skull into
   stone circle -> Quake Medallion (``$F349==1``)
2. ``m2t_02_4f_heal_to_07``: Mirror ``DW 0x4F -> LW 0x0F`` -> Flute #4 Link's House heal ->
   Flute #1 Death Mountain ``LW 0x03 -> DW 0x43`` -> Mirror upper ``LW 0x03`` ->
   ``LW 0x05`` upper bridge (Hammer peg) -> ``LW 0x07``
3. ``m2t_03_07_pegs_quake_00d6``: Lift Titan's Mitt rock at ``LW 0x07`` south ladder ->
   climb mound -> Hammer 3 pegs (Right, Top, Left) -> DW Portal ``0x47`` ->
   cast Quake Medallion on seal -> enter Turtle Rock Lobby (``IN 0x00D6``).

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
from alttp.primitives import active_sprites
from alttp.routes.dark_world_ow.ice_to_mire import (
    _DM_LW_TO_PORTAL_WPS,
    _advance_dialogue,
    _flute_fly,
)
from alttp.routes.dark_world_ow.pod_to_swamp import (
    DEFAULT_JOBS,
    ITEM_HAMMER,
    _58_TO_73_HOPS,
    _cap_jobs,
    _compat,
    _direct_tas,
    _equip_item,
    _heal_at_links_house,
    _leg_entry,
    _lift_2x2_rock,
    _ow_bfs_to,
    _ow_cross,
    _ow_wps,
    _pick_best_hp,
    _step_n,
    _u16,
    _use_mirror_to_lw,
    load_state_file,
    save_state_file,
)
from alttp.routes.runtime import ControllerSession, make_alttp_env
from alttp.routes.skills.beam import chord
from alttp.splice.assemble import guard_clean_replay, read_ram_summary

RECORDING_DIR = GAME_DIR / "recordings" / "c12_mire_to_tr_dev"
START_STATE = GAME_DIR / "recordings" / "misery_mire_c11_dev" / "misery_mire_done_ow70.state"

ITEM_QUAKE = 10

_18_TO_10E_HOPS: tuple[tuple[int, tuple[int, int], str], ...] = (
    (0x10, (144, 1540), "U"),
    (0x00, (88, 1028), "U"),
    (0x10, (376, 996), "D"),
)

_5D_BRIDGE_WPS: tuple[tuple[int, int], ...] = (
    (2637, 1994),
    (2832, 1992),
    (2872, 1960),
    (2896, 1960),
    (2919, 1952),
    (2938, 1934),
    (2953, 1887),
    (2970, 1870),
    (2976, 1844),
    (2976, 1700),
)

_03_UPPER_TO_05_WPS: tuple[tuple[int, int], ...] = (
    (2065, 214),
    (2072, 191),
    (2288, 184),
    (2382, 184),
    (2428, 160),
    (2440, 120),
    (2548, 120),
)


def _ow_wps_pause(
    session: Any, wps: Sequence[tuple[int, int]], *,
    stop_fn: Callable[[bytes | bytearray], bool] | None = None,
    tol: int = 4, max_frames: int = 2400, reason: str = "ow_pause",
) -> None:
    """Walk waypoints while pausing briefly whenever a falling boulder or enemy is directly ahead."""
    wi, pause_streak, cool = 0, 0, 0
    for _ in range(max_frames):
        ram = session.wram()
        mode, sub, hp = int(ram[0x10]), int(ram[0x11]), int(ram[0xF36D])
        if mode == 0x12 or hp <= 0:
            raise RuntimeError(f"{reason}: Link died")
        if stop_fn is not None and stop_fn(ram):
            return
        if mode != 9 or sub != 0:
            session.step(chord("-"), reason=f"{reason}_w")
            continue
        lx, ly = _u16(ram, 0x22), _u16(ram, 0x20)
        wx, wy = wps[min(wi, len(wps) - 1)]
        dx, dy = wx - lx, wy - ly
        if abs(dx) <= tol and abs(dy) <= tol:
            if wi < len(wps) - 1:
                wi += 1
                wx, wy = wps[wi]
                dx, dy = wx - lx, wy - ly
            elif stop_fn is None:
                return
        sx = 1 if dx > 1 else (-1 if dx < -1 else 0)
        sy = 1 if dy > 1 else (-1 if dy < -1 else 0)
        cool = max(0, cool - 1)
        ahead_danger = False
        if cool == 0 and pause_streak < 22:
            for sp in active_sprites(session.env):
                stype = int(ram[0x0E20 + int(sp.slot)])
                if stype in (0x0D, 0x70, 0x71) or (0xD8 <= stype <= 0xE4):
                    continue
                sdx, sdy = int(sp.x) - lx, int(sp.y) - ly
                if abs(sdx) <= 30 and abs(sdy) <= 30 and ((sx != 0 and sdx * sx > 2) or (sy != 0 and sdy * sy > 2)):
                    ahead_danger = True
                    break
        if ahead_danger:
            pause_streak += 1
            session.step(chord("-"), reason=f"{reason}_wait")
            if pause_streak >= 22:
                cool = 25
            continue
        pause_streak = 0
        btn = ("D" if sy > 0 else ("U" if sy < 0 else ""))
        if sx != 0:
            btn += ("+" if btn else "") + ("R" if sx > 0 else "L")
        session.step(chord(btn or "-"), reason=reason)
    raise TimeoutError(f"{reason}: timed out at wp {wi}/{len(wps)}")


def _exit_50_to_58(s: Any, *, reason: str = "m2t_01_50") -> None:
    """Exit NW Portal landing ``DW 0x50 (369, 1363)`` cleanly south into ``DW 0x58``."""
    if _direct_tas(s, "307_ow_dw_s50.json", shifts=(0, 1, -1, 2, -2, 4, 15, 30, 45), max_frames=700, reason=f"{reason}_307"):
        return
    _step_n(s, "U+L", 12, f"{reason}_pos")
    _step_n(s, "B", 4, f"{reason}_cut")
    _step_n(s, "-", 14, f"{reason}_wait")
    _ow_wps(s, ((352, 1328), (344, 1256)), tol=1, max_frames=400, reason=f"{reason}_align")
    for k in range(360):
        ram = s.wram()
        if int(ram[0x10]) == 9 and int(ram[0x11]) == 0 and _u16(ram, 0x22) <= 132:
            break
        ly = _u16(ram, 0x20)
        mv = "U+L" if ly > 1258 else ("D+L" if ly < 1254 else "L")
        s.step(chord(f"{mv}+B" if k % 22 == 10 else mv), reason=f"{reason}_west")
    _ow_cross(s, 0x58, (128, 1508), "D", reason=f"{reason}_to_58")


def play_m2t_01_70_to_4f_quake(session: Any, *, jobs: int = DEFAULT_JOBS) -> dict[str, Any]:
    """Leg 1: ``DW 0x70`` -> Mirror -> Flute #3 -> NW Portal -> East DW -> Lake of Ill Omen -> Quake."""
    del jobs
    s = _compat(session)
    hp0, f0 = int(s.wram()[0xF36D]), s.frame_count
    if int(s.wram()[0xF349]) >= 1:
        return _leg_entry("m2t_01_70_to_4f_quake", "already_owned", 0, read_ram_summary(s.env.get_ram()), s.wram(), hp0)

    # Step south into open ground on DW 0x70 so Mirror lands on walkable LW 0x30 desert.
    _ow_wps(s, ((288, 3350), (272, 3368), (272, 3416), (296, 3418), (296, 3500)), tol=6, max_frames=600, reason="m2t_01_70_clear")
    _use_mirror_to_lw(s, want_screen=0x30, reason="m2t_01_mirror_30")
    _step_n(s, "D", 8, "m2t_01_mirror_settle")

    # Flute #3 to Kakariko (0x18) -> NW Portal (0x10 -> DW 0x50) -> Village of Outcasts (0x58).
    _flute_fly(s, 3, 0x18, reason="m2t_01_flute3")
    for tgt, xy, d in _18_TO_10E_HOPS:
        _ow_cross(s, tgt, xy, d, reason=f"m2t_01_to_{tgt:02x}")
    _equip_item(s, ITEM_HAMMER, reason="m2t_01_equip_hammer")
    if not _direct_tas(s, "306_ow_lw_s10.json", shifts=(0, 1, -1, 2, -2, 4), max_frames=850, reason="m2t_01_306"):
        raise RuntimeError(f"m2t_01: 306_ow_lw_s10 NW portal failed ({read_ram_summary(s.env.get_ram())})")
    _exit_50_to_58(s, reason="m2t_01_50")

    # 0x58 -> 0x69 -> 0x6A -> 0x72 -> 0x73 -> lift 2x2 rock -> 0x74 -> 0x6C -> 0x6D.
    for tgt, xy, d in _58_TO_73_HOPS:
        _ow_cross(s, tgt, xy, d, reason=f"m2t_01_to_{tgt:02x}")
    _ow_bfs_to(s, (1696, 3312), tol=3, max_frames=900, reason="m2t_01_73_a")
    for _ in range(85):
        if _u16(s.wram(), 0x20) >= 3400:
            break
        s.step(chord("D"), reason="m2t_01_73_to_rock")
    for _ in range(10):
        if _u16(s.wram(), 0x22) >= 1704:
            break
        s.step(chord("R"), reason="m2t_01_73_center")
    _step_n(s, "D", 4, "m2t_01_73_face")
    _lift_2x2_rock(s, "D", "m2t_01_73_rock")
    _step_n(s, "D", 45, "m2t_01_73_past")
    for tgt, xy, d in ((0x74, (2028, 3536), "R"), (0x6C, (2288, 3076), "U"), (0x6D, (2532, 2952), "R")):
        _ow_cross(s, tgt, xy, d, reason=f"m2t_01_to_{tgt:02x}")

    # DW 0x6D: Hammer the 3 purple pegs at (2816, 2880..2816) -> 0x65 -> 0x5D.
    _equip_item(s, ITEM_HAMMER, reason="m2t_01_6d_hammer")
    _ow_wps(s, ((2804, 2952), (2816, 2880)), tol=4, max_frames=400, reason="m2t_01_6d_pegs")
    for _ in range(4):
        if _u16(s.wram(), 0x20) <= 2816:
            break
        _step_n(s, "U", 8, "m2t_01_6d_face")
        _step_n(s, "Y", 4, "m2t_01_6d_ham")
        _step_n(s, "-", 22, "m2t_01_6d_w")
        _step_n(s, "U", 16, "m2t_01_6d_step")
    _ow_cross(s, 0x65, (2624, 2568), "U", reason="m2t_01_6d_to_65")
    _ow_cross(s, 0x5D, (2625, 2054), "U", reason="m2t_01_65_to_5d")

    # DW 0x5D: cross intact south bridge -> slash bush & lift skull at x=2976 -> 0x55 -> 0x56.
    _ow_wps(s, _5D_BRIDGE_WPS, tol=6, max_frames=1200, reason="m2t_01_5d_bridge")
    for k in range(320):
        r = s.wram()
        if int(r[0x8A]) == 0x55 and int(r[0x10]) == 9 and int(r[0x11]) == 0:
            break
        if int(r[0x10]) != 9 or int(r[0x11]) != 0:
            s.step(chord("-"), reason="m2t_01_5d_w")
            continue
        lx, ly = _u16(r, 0x22), _u16(r, 0x20)
        if k % 24 == 8:
            s.step(chord("U+B"), reason="m2t_01_5d_cut")
        elif k % 24 == 16 and ly <= 1650:
            _step_n(s, "U+A", 4, "m2t_01_5d_lift")
            _step_n(s, "U", 24, "m2t_01_5d_carry")
            _step_n(s, "A", 4, "m2t_01_5d_throw")
        else:
            b = "U+R" if lx < 2974 else ("U+L" if lx > 2978 else "U")
            s.step(chord(b), reason="m2t_01_5d_up")
    if int(s.wram()[0x8A]) != 0x55:
        raise RuntimeError(f"m2t_01: failed crossing 0x5D -> 0x55 ({read_ram_summary(s.env.get_ram())})")

    _ow_wps(
        s, ((2983, 1456), (3020, 1419), (3056, 1414)),
        stop_fn=lambda r: int(r[0x8A]) == 0x56 and int(r[0x10]) == 9 and int(r[0x11]) == 0,
        tol=8, max_frames=800, reason="m2t_01_55_to_56",
    )

    # DW 0x56: lift 2x2 rock -> 0x57 -> ledge hop -> 0x4F (Lake of Ill Omen).
    _ow_bfs_to(s, (3472, 1356), tol=4, max_frames=1200, slash=False, reason="m2t_01_56_rock")
    for _ in range(24):
        if _u16(s.wram(), 0x20) <= 1336:
            break
        s.step(chord("U"), reason="m2t_01_56_touch")
    _lift_2x2_rock(s, "U", "m2t_01_56_rock")
    for _ in range(40):
        if _u16(s.wram(), 0x20) <= 1280:
            break
        s.step(chord("U"), reason="m2t_01_56_past")
    _ow_cross(s, 0x57, (3564, 1190), "R", slash=False, reason="m2t_01_56_to_57")

    _ow_bfs_to(s, (3752, 1352), tol=6, max_frames=900, slash=False, reason="m2t_01_57_ledge")
    for _ in range(120):
        ram = s.wram()
        if int(ram[0x10]) == 9 and int(ram[0x11]) == 0 and _u16(ram, 0x20) >= 1416:
            break
        s.step(chord("L") if _u16(ram, 0x22) > 3728 else chord("D"), reason="m2t_01_57_hop")
    _ow_cross(s, 0x4F, (3952, 1040), "U", slash=False, reason="m2t_01_57_to_4f")

    # DW 0x4F: lift green skull at (3776, 760), carry to (3738, 678), throw LEFT into stone circle -> Quake!
    _ow_bfs_to(s, (3776, 760), tol=2, max_frames=1200, reason="m2t_01_4f_skull")
    _step_n(s, "U", 14, "m2t_01_touch_skull")
    _step_n(s, "U+A", 4, "m2t_01_grab_skull")
    _step_n(s, "-", 28, "m2t_01_lift_skull")
    _ow_wps(s, ((3744, 712), (3738, 678)), tol=2, max_frames=400, reason="m2t_01_carry_circle")
    _step_n(s, "L", 2, "m2t_01_face_circle")
    _step_n(s, "A", 4, "m2t_01_throw_skull")
    _advance_dialogue(
        s,
        stop_fn=lambda r: int(r[0xF349]) >= 1 and int(r[0x10]) == 9 and int(r[0x11]) == 0 and int(r[0x5D]) == 0,
        max_frames=1800,
        reason="m2t_01_quake_dlg",
    )
    if int(s.wram()[0xF349]) < 1:
        raise RuntimeError(f"m2t_01: failed to acquire Quake Medallion ($F349={int(s.wram()[0xF349])})")
    return _leg_entry("m2t_01_70_to_4f_quake", "nw_portal_to_quake", s.frame_count - f0, read_ram_summary(s.env.get_ram()), s.wram(), hp0)


def play_m2t_02_4f_heal_to_07(session: Any, *, jobs: int = DEFAULT_JOBS) -> dict[str, Any]:
    """Leg 2: Mirror ``DW 0x4F -> LW 0x0F`` -> Link's House heal -> Flute #1 -> Death Mountain ``LW 0x03 -> 0x05 -> 0x07``."""
    del jobs
    s = _compat(session)
    hp0, f0 = int(s.wram()[0xF36D]), s.frame_count

    _use_mirror_to_lw(s, want_screen=0x0F, reason="m2t_02_mirror_0f")
    _step_n(s, "R", 8, "m2t_02_mirror_settle")

    # Full heal at Link's House (Flute #4) before Death Mountain climb & Turtle Rock.
    _flute_fly(s, 4, 0x2C, reason="m2t_02_flute4")
    max_hp = int(s.wram()[0xF36C])
    _heal_at_links_house(s, min_hp=max_hp, reason="m2t_02_heal")

    # Flute #1 -> Death Mountain LW 0x03 -> DW 0x43 -> Mirror -> upper LW 0x03 (4-stage boulder dodge!).
    _flute_fly(s, 1, 0x03, reason="m2t_02_flute1")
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
                _step_n(sess, "-", w, f"m2t_02_dm{_pi}_w")
            _ow_wps(sess, _wps, stop_fn=_stop, tol=3, max_frames=1200, reason=f"m2t_02_dm{_pi}")
            if _stop is not None:
                for _ in range(280):
                    if _stop(sess.wram()):
                        return
                    sess.step(chord("-"), reason="m2t_02_43_wait")
                raise TimeoutError("m2t_02: failed warping to DW 0x43")

        _pick_best_hp(s, _dm_seg, dm_waits, int(s.wram()[0xF36D]), f"m2t_02_dm{pi}")

    def _dw43_to_mirror(sess: Any, w: int) -> None:
        if w > 0:
            _step_n(sess, "-", w, "m2t_02_43_w")
        _ow_bfs_to(sess, (2065, 361), tol=6, max_frames=2200, slash=False, reason="m2t_02_dw43_walk")

    _pick_best_hp(s, _dw43_to_mirror, (0, 15, 30, 45, 60, 75, 90, 110), int(s.wram()[0xF36D]), "m2t_02_dw43_walk")
    _use_mirror_to_lw(s, want_screen=0x03, reason="m2t_02_mirror_03")
    _equip_item(s, ITEM_HAMMER, reason="m2t_02_equip_hammer")

    # Upper LW 0x03 -> LW 0x05 upper Hammer bridge -> hammer peg -> LW 0x07.
    def _upper_03_to_05(sess: Any, w: int) -> None:
        if w > 0:
            _step_n(sess, "-", w, "m2t_02_03_w")
        _ow_wps_pause(
            sess, _03_UPPER_TO_05_WPS,
            stop_fn=lambda r: int(r[0x8A]) == 0x05 and int(r[0x10]) == 9 and int(r[0x11]) == 0,
            tol=6, max_frames=1600, reason="m2t_02_03_to_05",
        )

    _pick_best_hp(s, _upper_03_to_05, (0, 15, 30, 45, 60, 80, 100), int(s.wram()[0xF36D]), "m2t_02_03_to_05")

    def _05_bridge(sess: Any, w: int) -> None:
        if w > 0:
            _step_n(sess, "-", w, "m2t_02_05b_w")
        _ow_wps_pause(sess, ((2596, 120), (2648, 152), (2660, 192), (3004, 192)), tol=4, max_frames=1200, reason="m2t_02_05_bridge")
        _step_n(sess, "R", 8, "m2t_02_05_face_peg")
        _step_n(sess, "Y", 4, "m2t_02_05_ham_peg")
        _step_n(sess, "-", 22, "m2t_02_05_ham_w")
        _step_n(sess, "R", 32, "m2t_02_05_past_peg")

    def _05_east_to_07(sess: Any, w: int) -> None:
        if w > 0:
            _step_n(sess, "-", w, "m2t_02_05e_w")
        _ow_cross(sess, 0x07, (3568, 119), "R", slash=True, reason="m2t_02_05_to_07")

    _pick_best_hp(s, _05_bridge, (0, 15, 30, 45, 60, 75, 90, 110), int(s.wram()[0xF36D]), "m2t_02_05_bridge")
    _pick_best_hp(s, _05_east_to_07, (0, 15, 35, 60, 90), int(s.wram()[0xF36D]), "m2t_02_05_to_07")
    if int(s.wram()[0x8A]) != 0x07:
        raise RuntimeError(f"m2t_02: failed reaching LW 0x07 ({read_ram_summary(s.env.get_ram())})")
    return _leg_entry("m2t_02_4f_heal_to_07", "heal_flute1_dm_07", s.frame_count - f0, read_ram_summary(s.env.get_ram()), s.wram(), hp0)


def play_m2t_03_07_pegs_quake_00d6(session: Any, *, jobs: int = DEFAULT_JOBS) -> dict[str, Any]:
    """Leg 3: ``LW 0x07`` -> 3 Hammer pegs (Right, Top, Left) -> ``DW 0x47`` -> Quake -> Turtle Rock ``IN 0x00D6``."""
    del jobs
    s = _compat(session)
    hp0, f0 = int(s.wram()[0xF36D]), s.frame_count

    _equip_item(s, ITEM_HAMMER, reason="m2t_03_equip_hammer")
    on_47 = lambda r: bool(r[0xF3CA]) and int(r[0x8A]) == 0x47 and int(r[0x10]) == 9 and int(r[0x11]) == 0

    def _07_to_47(sess: Any, w: int) -> None:
        if w > 0:
            _step_n(sess, "-", w, "m2t_03_07_w")
        _ow_wps(sess, ((3744, 128), (3744, 364), (3820, 364)), tol=4, max_frames=700, reason="m2t_03_to_rock")
        _step_n(sess, "R", 10, "m2t_03_touch_rock")
        _lift_2x2_rock(sess, "R", "m2t_03_dark_rock")
        _ow_wps(sess, ((3848, 364), (3848, 256)), tol=4, max_frames=500, reason="m2t_03_up_ladder")
        # Hammer 3 pegs in exact order: Right -> Top -> Left to reveal DW Portal.
        for name, wp, face in (("r", (3872, 252), "R"), ("t", (3840, 192), "U"), ("l", (3812, 252), "L")):
            _ow_wps(sess, (wp,), tol=2, max_frames=200, reason=f"m2t_03_peg_{name}")
            _step_n(sess, face, 14, f"m2t_03_touch_{name}")
            _step_n(sess, "Y", 4, f"m2t_03_ham_{name}")
            _step_n(sess, "-", 24, f"m2t_03_w_{name}")
        _ow_wps(sess, ((3841, 212), (3841, 200)), stop_fn=on_47, tol=3, max_frames=400, reason="m2t_03_portal_47")
        for _ in range(320):
            if on_47(sess.wram()):
                return
            sess.step(chord("-"), reason="m2t_03_wait_47")
        raise TimeoutError("m2t_03: Turtle Rock DW Portal did not warp to 0x47")

    _pick_best_hp(s, _07_to_47, (0, 15, 30, 50, 75, 100), int(s.wram()[0xF36D]), "m2t_03_07_to_47")

    # Cast Quake Medallion on Turtle Rock seal if not yet open.
    if (int(s.wram()[0xF280 + 0x47]) & 0x20) == 0:
        _ow_wps(s, ((3848, 248),), tol=3, max_frames=200, reason="m2t_03_onto_seal")
        _equip_item(s, ITEM_QUAKE, reason="m2t_03_equip_quake")
        _step_n(s, "Y", 4, "m2t_03_cast_quake")
        for k in range(1200):
            ram = s.wram()
            if int(ram[0x10]) == 0x12 or int(ram[0xF36D]) <= 0:
                raise RuntimeError("m2t_03: Link died during Quake opening cutscene")
            if (
                k > 200
                and (int(ram[0xF280 + 0x47]) & 0x20) != 0
                and int(ram[0x10]) == 9
                and int(ram[0x11]) == 0
                and int(ram[0x5D]) == 0
                and int(ram[0x02E4]) == 0
            ):
                break
            s.step(chord("-"), reason="m2t_03_quake_cutscene")
    if (int(s.wram()[0xF280 + 0x47]) & 0x20) == 0:
        raise RuntimeError(f"m2t_03: Turtle Rock seal did not open (ow47=0x{int(s.wram()[0xF280+0x47]):02X})")

    # Clear seal rail north, hop down south ledge to mouth, walk north into Turtle Rock Lobby (IN 0x00D6).
    arrived = lambda r: bool(r[0x1B]) and bool(r[0xF3CA]) and _u16(r, 0xA0) == 0x00D6 and int(r[0x10]) == 7 and int(r[0x11]) == 0
    _ow_wps(s, ((3848, 212), (3872, 212), (3872, 356), (3848, 356)), tol=4, max_frames=500, reason="m2t_03_to_mouth")
    for _ in range(300):
        ram = s.wram()
        if int(ram[0x10]) == 0x12 or int(ram[0xF36D]) <= 0:
            raise RuntimeError("m2t_03: Link died entering Turtle Rock")
        if arrived(ram):
            return _leg_entry("m2t_03_07_pegs_quake_00d6", "pegs_quake_tr_00d6", s.frame_count - f0, read_ram_summary(s.env.get_ram()), s.wram(), hp0)
        if not bool(ram[0x1B]) and int(ram[0x10]) == 9 and int(ram[0x11]) == 0:
            lx = _u16(ram, 0x22)
            s.step(chord("U+R" if lx < 3846 else ("U+L" if lx > 3850 else "U")), reason="m2t_03_enter_00d6")
        else:
            s.step(chord("-"), reason="m2t_03_enter_wait")
    raise TimeoutError(f"m2t_03: failed entering Turtle Rock 0x00D6 ({read_ram_summary(s.env.get_ram())})")


MIRE_TO_TR_LEGS: tuple[tuple[str, Callable[..., Any]], ...] = (
    ("m2t_01_70_to_4f_quake", play_m2t_01_70_to_4f_quake),
    ("m2t_02_4f_heal_to_07", play_m2t_02_4f_heal_to_07),
    ("m2t_03_07_pegs_quake_00d6", play_m2t_03_07_pegs_quake_00d6),
)


def play_mire_to_tr(session: Any, *, jobs: int = DEFAULT_JOBS) -> None:
    """Run complete C12 overworld bridge: Misery Mire Exit (OW 0x70) -> Turtle Rock Lobby (IN 0x00D6)."""
    s, w = _compat(session), _cap_jobs(jobs)
    for _name, fn in MIRE_TO_TR_LEGS:
        fn(s, jobs=w)


def verify_mire_to_tr_replay(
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
            "quake": int(wram[0xF349]),
            "somaria": int(wram[0xF350]),
            "fire_rod": int(wram[0xF345]),
            "ice_rod": int(wram[0xF346]),
            "hookshot": int(wram[0xF342]),
            "hammer": int(wram[0xF34B]),
            "flute": int(wram[0xF34C]),
            "bombs": int(wram[0xF343]),
            "arrows": int(wram[0xF377]),
            "magic": int(wram[0xF36E]),
            "gloves": int(wram[0xF354]),
            "flippers": int(wram[0xF356]),
            "crystals": int(wram[0xF37A]),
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
        "room_0x00D6": int(summary["room_id"]) == 0x00D6,
        "has_control": bool(summary["has_control"]) is True,
        "quake_ge_1": int(summary["quake"]) >= 1,
        "somaria_ge_1": int(summary["somaria"]) >= 1,
        "hp_ge_72": int(summary["hp"]) >= 72,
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


def build_mire_to_tr(
    *,
    start_state: Path = START_STATE,
    out_dir: Path = RECORDING_DIR,
    jobs: int = DEFAULT_JOBS,
    save_legs: bool = True,
    resume_from: str | None = None,
) -> dict[str, Any]:
    """Run all C12 bridge legs continuously, save leg checkpoints, and verify Clean replay."""
    out_dir.mkdir(parents=True, exist_ok=True)
    w, t0 = _cap_jobs(jobs), time.time()
    leg_names = [n for n, _ in MIRE_TO_TR_LEGS]
    start_idx = 0
    if resume_from:
        if resume_from not in leg_names:
            raise ValueError(f"Unknown --resume-from leg {resume_from!r}; expected one of {leg_names}")
        start_idx = leg_names.index(resume_from)

    init_state = start_state if start_idx == 0 else (out_dir / f"{leg_names[start_idx - 1]}.state")
    env = make_alttp_env("NONE")
    env.reset()
    env.em.set_state(load_state_file(init_state))
    session = ControllerSession(env)
    prior_actions: list[np.ndarray] = []
    progress: list[dict[str, Any]] = []
    if start_idx > 0:
        prev_prog = out_dir / "progress.json"
        if prev_prog.exists():
            by_name = {e["leg"]: e for e in json.loads(prev_prog.read_text()).get("legs", [])}
            progress = [by_name[n] for n in leg_names[:start_idx] if n in by_name]
        for n in leg_names[:start_idx]:
            prior_actions.append(np.asarray(np.load(out_dir / f"{n}.npz")["actions"], dtype=np.int8))
    try:
        for name, fn in MIRE_TO_TR_LEGS[start_idx:]:
            idx0 = session.frame_count
            entry = fn(session, jobs=w)
            progress.append(entry)
            if save_legs:
                leg_acts = session.recorded_actions()[idx0:]
                np.savez_compressed(out_dir / f"{name}.npz", actions=leg_acts)
                save_state_file(out_dir / f"{name}.state", session.save_state())
                (out_dir / "progress.json").write_text(json.dumps({"legs": progress}, indent=2) + "\n")
            print(f"[m2t] {name}: {entry['frames']}f hp={entry['hp_start']}->{entry['hp_end']} {entry['screen']} ({entry['x']},{entry['y']}) room={entry['room']}", flush=True)
        new_acts = session.recorded_actions()
    finally:
        env.close()

    actions = np.concatenate(prior_actions + [new_acts], axis=0) if prior_actions else new_acts
    np.savez_compressed(out_dir / "mire_to_tr_full.npz", actions=actions)
    final_state = out_dir / "turtle_rock_lobby_00d6.state"
    replay = verify_mire_to_tr_replay(actions, start_state=start_state, save_final_state=final_state)
    summary = {
        "ok": replay["ok"],
        "start_state": str(start_state),
        "elapsed_s": round(time.time() - t0, 2),
        "total_frames": int(len(actions)),
        "legs": progress,
        "replay": replay,
        "tape": str(out_dir / "mire_to_tr_full.npz"),
        "final_state": str(final_state),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="C12 Clean Bridge: Misery Mire OW 0x70 -> Quake -> Turtle Rock IN 0x00D6")
    ap.add_argument("--start-state", type=Path, default=START_STATE)
    ap.add_argument("--out", type=Path, default=RECORDING_DIR)
    ap.add_argument("--jobs", type=int, default=DEFAULT_JOBS)
    ap.add_argument("--resume-from", type=str, default=None)
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args(argv)
    if args.verify_only:
        tape = args.out / "mire_to_tr_full.npz"
        res = verify_mire_to_tr_replay(np.asarray(np.load(tape)["actions"], dtype=np.int8), start_state=args.start_state)
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1
    res = build_mire_to_tr(start_state=args.start_state, out_dir=args.out, jobs=args.jobs, resume_from=args.resume_from)
    print(json.dumps(res["replay"], indent=2))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
