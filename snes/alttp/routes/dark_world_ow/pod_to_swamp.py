"""C7 Clean Bridge: Palace of Darkness Exit (OW 0x5E) -> 500r -> Flippers -> Dam -> Swamp Palace (IN 0x0028).

Chains continuously from any natural PoD exit at ``OW 0x5E (3920, 1595)`` (works
even starting from ``rupees=0``; verified from real power-on ``v7`` PoD exit):
1. ``p2s_01_mirror_to_1e``: Magic Mirror on ``OW 0x5E`` -> Light World ``OW 0x1E``
2. ``p2s_02_sahasrahla_100r``: Sahasrahla's Hut (``IN 0x0105``) -> dash-bonk (0 bombs) -> +100r + 3 bombs
3. ``p2s_03_1e_to_kakariko``: ``OW 0x1E -> .. -> OW 0x18`` (Kakariko)
4. ``p2s_04_blinds_hideout_100r``: Blind's Hideout (``IN 0x0119 -> 0x011D``) -> 5 chests (+100r, 1 bomb)
5. ``p2s_05_nw_portal_c_house_300r``: NW Portal (``0x10 -> 0x50 -> 0x58``) -> C-Shaped House (+300r -> >=500r)
6. ``p2s_06_58_to_7b_mirror``: ``OW 0x58 -> 0x7B`` -> plant Mirror Portal at ``(1968, 3896)`` -> ``OW 0x3B``
7. ``p2s_07_3b_to_zora_flippers``: ``OW 0x3B -> 0x2C`` (heal) -> ``0x16 -> 0x17 -> 0x0F -> 0x81`` -> buy Flippers
8. ``p2s_08_zora_to_swamp_0028``: ``0x0F -> 0x15`` Whirlpool -> ``0x33 -> 0x2C`` (heal) -> ``0x3B`` ->
   drain Dam (``IN 0x010B``) -> Mirror Portal -> ``OW 0x7B`` -> Swamp Palace Lobby (``IN 0x0028``).

Zero RAM writes; zero state loads in replay. Accepts ``ControllerSession`` and ``_LegSession``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from alttp.overworld import _path_segments, _short_of, find_overworld_path, read_overworld_tiles
from alttp.paths import GAME_DIR
from alttp.primitives import active_sprites
from alttp.routes.light_world.tas_runner import load_slice_bundle, solve_tas_slice
from alttp.routes.runtime import (
    ControllerSession,
    SessionCompat as _SessionCompat,
    chord,
    compat_session as _compat,
    load_state_file,
    make_alttp_env,
    save_state_file,
    u16 as _u16,
)
from alttp.routes.swamp_palace.legs import _equip_menu_env, _run_tas_pass, _strip_menu_rows
from alttp.splice.assemble import guard_clean_replay, read_ram_summary

CAL_DIR = GAME_DIR / "tas" / "slices" / "cal_statue_100"
RECORDING_DIR = GAME_DIR / "recordings" / "c7_pod_to_swamp_dev"
START_STATE = GAME_DIR / "recordings" / "review" / "v7_c6_pod_crystal1_clean" / "leg_c6_pod_22_5a_helmasaur_to_ow5e_leave.state"
DEFAULT_JOBS, ITEM_BOMBS, ITEM_HAMMER, ITEM_MIRROR = 4, 4, 12, 20
_1E_TO_18_HOPS = (
    (0x2E, (3186, 2532), "D"), (0x2D, (3076, 2665), "L"), (0x2C, (2564, 2922), "L"),
    (0x2B, (2052, 2937), "L"), (0x33, (1711, 3040), "D"), (0x32, (1540, 3257), "L"),
    (0x2A, (1123, 3076), "U"), (0x29, (1028, 2967), "L"), (0x18, (904, 2564), "U"),
)
_58_TO_73_HOPS = ((0x69, (848, 2532), "D"), (0x6A, (992, 2976), "R"), (0x72, (1075, 3040), "D"), (0x73, (1504, 3312), "R"))
_3B_TO_16_HOPS = (
    (0x33, (1696, 3588), "U"), (0x34, (2028, 3511), "R"), (0x2C, (2256, 3076), "U"),
    (0x2D, (2540, 2967), "R"), (0x25, (2800, 2564), "U"), (0x1D, (2816, 2052), "U"),
    (0x15, (2976, 1540), "U"), (0x16, (3044, 1414), "R"),
)
_2C_TO_3B_HOPS = ((0x34, (2256, 3040), "D"), (0x33, (2064, 3511), "L"), (0x3B, (1696, 3552), "D"))
_SANC_TO_18_HOPS = ((0x12, (1560, 1416), "L"), (0x11, (1048, 1144), "L"), (0x18, (776, 1516), "D"))
_BTN_MAP = {"UP": "U", "DOWN": "D", "LEFT": "L", "RIGHT": "R"}
_DIR_FACE = {"UP": 0, "DOWN": 2, "LEFT": 4, "RIGHT": 6}
_OPP_BTN = {"UP": "D", "DOWN": "U", "LEFT": "R", "RIGHT": "L"}


def _save_and_quit(
    session: Any,
    choice: int = 0,
    *,
    exit_door: bool = True,
    reason: str = "save_quit",
) -> None:
    """Save & Quit via SELECT menu and continue at spawn *choice* (0=House, 1=Sanctuary, 2=DM Cave; DW->Pyramid)."""
    s = _compat(session)
    idle = chord("-")
    # Wait for settled play mode and a short idle buffer so SELECT reliably opens the Save box.
    for _ in range(90):
        r = s.wram()
        if int(r[0x10]) in (0x07, 0x09) and int(r[0x11]) == 0 and int(r[0x5D]) in (0, 4):
            break
        s.step(idle, reason=f"{reason}_settle")
    _step_n(s, "-", 6, f"{reason}_pre")
    ready = False
    for _ in range(4):
        s.step(chord("SE"), reason=f"{reason}_select")
        s.step(idle, reason=f"{reason}_sel_w")
        for _ in range(80):
            r = s.wram()
            if int(r[0x10]) == 0x0E and int(r[0x11]) == 0x0B and int(r[0x1CE9]) == 0:
                ready = True
                break
            s.step(idle, reason=f"{reason}_box")
        if ready:
            break
    if not ready or _u16(s.wram(), 0x1CF0) != 0x0186:
        raise RuntimeError(f"{reason}: save box failed (m=0x{int(s.wram()[0x10]):02X} sub=0x{int(s.wram()[0x11]):02X} msg=0x{_u16(s.wram(),0x1CF0):04X})")
    # Move cursor to "Save and Quit" (row 1), wait for text settle, and confirm with B.
    s.step(chord("D"), reason=f"{reason}_down")
    for _ in range(30):
        s.step(idle, reason=f"{reason}_cur")
        r = s.wram()
        if int(r[0x1CE8]) == 1 and int(r[0x1CE9]) == 0:
            break
    _step_n(s, "-", 4, f"{reason}_cur_s")
    if int(s.wram()[0x1CE8]) != 1:
        raise RuntimeError(f"{reason}: save cursor did not reach row 1 (got {int(s.wram()[0x1CE8])})")
    for _ in range(4):
        s.step(chord("B"), reason=f"{reason}_confirm")
        _step_n(s, "-", 6, f"{reason}_conf_w")
        if int(s.wram()[0x10]) != 0x0E or int(s.wram()[0x11]) != 0x0B:
            break

    starts, file_presses = 0, 0
    opened, moved_count, confirmed = False, 0, False
    prev, idle_streak = None, 0
    for f in range(1200):
        s.step(idle, reason=f"{reason}_load")
        r = s.wram()
        mode, sub = int(r[0x10]), int(r[0x11])
        now = (mode, sub, _u16(r, 0xA0), _u16(r, 0x22), _u16(r, 0x20), int(r[0x1CE8]))
        idle_streak = (idle_streak + 1) if now == prev else 0
        prev = now
        if mode in (0x00, 0x14) and idle_streak == 12 and starts < 6:
            s.step(chord("ST"), reason=f"{reason}_start")
            starts += 1
            idle_streak = 0
        elif mode == 0x01 and idle_streak == 20 and file_presses < 3:
            s.step(chord("A"), reason=f"{reason}_file")
            file_presses += 1
            idle_streak = 0
        elif mode == 0x1B and not confirmed and int(r[0x1CE9]) == 0 and idle_streak >= 2:
            tstate = int(r[0x1CD4])
            if not opened:
                if tstate != 3:
                    s.step(chord("B"), reason=f"{reason}_spawn_open")
                opened = True
                idle_streak, prev = 0, None
                continue
            if moved_count < choice:
                s.step(chord("D"), reason=f"{reason}_spawn_down")
                _step_n(s, "-", 6, f"{reason}_spawn_d_w")
                moved_count += 1
                idle_streak, prev = 0, None
                continue
            _step_n(s, "-", 4, f"{reason}_spawn_settle")
            s.step(chord("B"), reason=f"{reason}_spawn_ok")
            confirmed = True
            idle_streak = 0
        if f > 120 and mode in (0x07, 0x09) and sub == 0 and int(r[0x5D]) == 0:
            if exit_door and bool(r[0x1B]):
                rm = _u16(r, 0xA0)
                if rm == 0x0104:  # Link's House -> OW 0x2C
                    _walk_indoor(s, 2424, 8656, tol=2, max_frames=240, reason=f"{reason}_lh_out")
                    _exit_indoor_south(s, door_x=2424, want_screen=0x2C, min_y=2808, reason=f"{reason}_lh_exit")
                elif rm == 0x0012:  # Sanctuary -> OW 0x13
                    _walk_indoor(s, 1272, 950, tol=4, max_frames=360, reason=f"{reason}_sanc_out")
                    _exit_indoor_south(s, door_x=1272, want_screen=0x13, min_y=0, reason=f"{reason}_sanc_exit")
            return
    raise TimeoutError(f"{reason}: Save & Quit timed out (m=0x{int(s.wram()[0x10]):02X} sub=0x{int(s.wram()[0x11]):02X})")


def _cap_jobs(jobs: int) -> int: return max(1, min(int(jobs), DEFAULT_JOBS))

def _step_n(session: Any, btn: str, count: int, reason: str) -> None:
    act = chord(btn)
    for _ in range(count): session.step(act, reason=reason)

def _equip_item(session: Any, item_id: int, reason: str = "p2s_equip") -> None:
    if int(session.wram()[0x0202]) == item_id: return
    blob = session.save_state(); acts = _equip_menu_env(session.env, item_id); session.load_state(blob)
    if acts: session.step_actions(np.stack(acts), reason=reason)


def _use_mirror_to_lw(session: Any, *, want_screen: int | None = None, reason: str = "mirror_to_lw") -> None:
    """Equip Magic Mirror (20) and warp cleanly from Dark World to Light World."""
    _equip_item(session, ITEM_MIRROR, reason=f"{reason}_equip")
    _step_n(session, "Y", 4, f"{reason}_use")
    idle = chord("-")
    for _ in range(320):
        ram = session.wram()
        if int(ram[0x0010]) == 0x12 or int(ram[0xF36D]) <= 0:
            raise RuntimeError(f"{reason}: Link died during Mirror warp")
        if (not bool(ram[0xF3CA])) and int(ram[0x0010]) == 0x09 and int(ram[0x0011]) == 0:
            if want_screen is None or int(ram[0x008A]) == want_screen:
                return
        session.step(idle, reason=f"{reason}_wait")
    raise TimeoutError(f"{reason}: Mirror warp timed out ({read_ram_summary(session.env.get_ram())})")


def _steer_btn(dx: int, dy: int, dead: int = 1) -> str:
    btn = ("D" if dy > 0 else "U") if abs(dy) > dead else ""
    if abs(dx) > dead:
        btn += ("+" if btn else "") + ("R" if dx > 0 else "L")
    return btn or "-"


def _walk_indoor(session: Any, tx: int, ty: int, *, tol: int = 2, max_frames: int = 400, reason: str = "in_walk") -> None:
    for k in range(max_frames):
        ram = session.wram()
        mode, sub, hp = int(ram[0x0010]), int(ram[0x0011]), int(ram[0xF36D])
        if mode == 0x12 or hp <= 0: raise RuntimeError(f"{reason}: Link died at step {k}")
        if mode == 0x0E and sub == 2: session.step(chord("A") if k % 4 == 0 else chord("-"), reason=f"{reason}_txt"); continue
        if mode != 0x07 or sub != 0: session.step(chord("-"), reason=f"{reason}_wait"); continue
        dx, dy = tx - _u16(ram, 0x0022), ty - _u16(ram, 0x0020)
        if abs(dx) <= tol and abs(dy) <= tol: return
        session.step(chord(_steer_btn(dx, dy, dead=0)), reason=reason)
    raise TimeoutError(f"{reason}: indoor walk to ({tx},{ty}) timed out at ({_u16(session.wram(),0x22)},{_u16(session.wram(),0x20)})")


def _open_chest_up(session: Any, cx: int, cy: int, *, face: str = "U", reason: str = "open_chest") -> None:
    rm_id = _u16(session.wram(), 0x00A0); fl0 = _u16(session.wram(), 0xF000 + 2 * rm_id)
    idle, tap_a = chord("-"), chord("A")
    for _ in range(3):
        _walk_indoor(session, cx, cy, tol=2, max_frames=300, reason=f"{reason}_walk")
        _step_n(session, face, 8, f"{reason}_face"); _step_n(session, "A", 4, f"{reason}_press")
        clear_streak = 0
        for k in range(420):
            ram = session.wram(); mode, sub, hp = int(ram[0x0010]), int(ram[0x0011]), int(ram[0xF36D])
            if mode == 0x12 or hp <= 0: raise RuntimeError(f"{reason}: Link died opening chest")
            if mode == 0x0E and sub == 2: clear_streak = 0; session.step(tap_a if k % 4 == 0 else idle, reason=f"{reason}_txt")
            elif mode == 0x07 and sub == 0 and int(ram[0x005D]) == 0 and k >= 32:
                clear_streak += 1
                if clear_streak >= 8: break
                session.step(idle, reason=f"{reason}_settle")
            else: clear_streak = 0; session.step(idle, reason=f"{reason}_anim")
        if _u16(session.wram(), 0xF000 + 2 * rm_id) != fl0: return
    raise RuntimeError(f"{reason}: chest at ({cx},{cy}) did not open")


def _wait_rupees_settle(session: Any, *, max_frames: int = 240, reason: str = "rup_settle") -> None:
    for _ in range(max_frames):
        ram = session.wram()
        if _u16(ram, 0xF360) == _u16(ram, 0xF362): return
        session.step(chord("-"), reason=reason)


def _nearby_enemy(session: Any, lx: int, ly: int, radius: int = 28) -> tuple[int, int] | None:
    ram, best, best_d = session.wram(), None, radius + 1
    for sp in active_sprites(session.env):
        slot = int(sp.slot)
        if int(ram[0x0E20 + slot]) == 0x0D or not (0 < int(ram[0x0E50 + slot]) < 200): continue
        dx, dy = int(sp.x) - lx, int(sp.y) - ly; d = max(abs(dx), abs(dy))
        if d < best_d: best_d, best = d, (dx, dy)
    return best


def _ow_bfs_to(
    session: Any, goal_xy: tuple[int, int], *,
    stop_fn: Callable[[bytes | bytearray], bool] | None = None,
    tol: int = 8, max_frames: int = 1800, slash: bool = True, dash: bool = True, reason: str = "ow_bfs",
) -> None:
    """Walk or Pegasus-dash on the current overworld screen to ``goal_xy`` using axis-locked tile BFS."""
    env = session.env
    segs: list[tuple[str, tuple[int, int]]] = []
    si, stall, prev_xy, slash_cd = 0, 0, None, 0
    dash_frames, dash_slow, dash_cd = 0, 0, 0

    def replan(lx: int, ly: int) -> None:
        nonlocal segs, si
        pts = find_overworld_path(read_overworld_tiles(env.get_ram()), (lx, ly), goal_xy)
        segs, si = (_path_segments(pts) if pts else []), 0

    for k in range(max_frames):
        ram = session.wram()
        mode, sub, hp = int(ram[0x0010]), int(ram[0x0011]), int(ram[0xF36D])
        if mode == 0x12 or hp <= 0:
            raise RuntimeError(f"{reason}: Link died at step {k}")
        if stop_fn is not None and stop_fn(ram):
            return
        if mode == 0x0E and sub == 2:
            session.step(chord("A") if k % 4 == 0 else chord("-"), reason=f"{reason}_txt")
            continue
        if mode != 0x09 or sub != 0:
            session.step(chord("-"), reason=f"{reason}_wait")
            dash_frames, dash_slow = 0, 0
            continue
        lx, ly = _u16(ram, 0x0022), _u16(ram, 0x0020)
        if abs(goal_xy[0] - lx) <= tol and abs(goal_xy[1] - ly) <= tol:
            if int(ram[0x005D]) == 0x11:
                session.step(chord("-"), reason=f"{reason}_stop")
            return
        st = int(ram[0x005D])
        if st == 0x11:
            dash_frames += 1
            if dash_frames > 34 and prev_xy is not None and (abs(lx - prev_xy[0]) + abs(ly - prev_xy[1])) < 2:
                dash_slow += 1
            else:
                dash_slow = 0
        else:
            dash_frames, dash_slow = 0, 0
        dash_cd = max(0, dash_cd - 1)
        if not segs or stall >= 10:
            if stall >= 10 and slash:
                session.step(chord("B"), reason=f"{reason}_cut")
            replan(lx, ly)
            stall = 0
        slash_cd = max(0, slash_cd - 1)
        if slash and slash_cd == 0 and st == 0:
            en = _nearby_enemy(session, lx, ly)
            if en is not None:
                edx, edy = en
                d_str = ("R" if edx > 0 else "L") if abs(edx) >= abs(edy) else ("D" if edy > 0 else "U")
                session.step(chord(d_str), reason=f"{reason}_aim")
                session.step(chord(f"{d_str}+B"), reason=f"{reason}_slash")
                slash_cd, prev_xy = 16, (lx, ly)
                continue
        while si < len(segs) and not _short_of(lx, ly, segs[si][1], segs[si][0]):
            si += 1
        if si < len(segs):
            seg_dir, (cx, cy) = segs[si]
            vert = seg_dir in ("UP", "DOWN")
            off = abs(lx - cx) if vert else abs(ly - cy)
            rem = abs(cy - ly) if vert else abs(cx - lx)
            if off > 12:
                if st == 0x11:
                    session.step(chord(_OPP_BTN[seg_dir]), reason=f"{reason}_dcancel")
                replan(lx, ly)
                continue
            can_boots = (
                dash
                and dash_cd == 0
                and bool(ram[0xF379] & 0x04)
                and int(ram[0xF3CC]) != 13
                and st in (0, 0x11)
            )
            if st == 0x11:
                if rem <= 20 or dash_slow >= 4 or off > 6 or not can_boots:
                    # Instant 1-frame dash cancel without wall bonk.
                    session.step(chord(_OPP_BTN[seg_dir]), reason=f"{reason}_dcancel")
                    dash_cd = 60 if dash_slow >= 4 else 8
                    prev_xy = (lx, ly)
                    continue
                session.step(chord(f"{_BTN_MAP[seg_dir]}+A"), reason=f"{reason}_dash")
                prev_xy = (lx, ly)
                continue
            if can_boots and stall == 0 and rem >= 80 and off <= 2 and int(ram[0x002F]) == _DIR_FACE[seg_dir] and _nearby_enemy(session, lx, ly, radius=44) is None:
                session.step(chord(f"{_BTN_MAP[seg_dir]}+A"), reason=f"{reason}_dash")
                prev_xy = (lx, ly)
                continue
            btn = _BTN_MAP[seg_dir] + (
                (("+R" if cx > lx else "+L") if abs(cx - lx) >= 2 else "") if vert
                else (("+D" if cy > ly else "+U") if abs(cy - ly) >= 2 else "")
            )
        else:
            if st == 0x11:
                session.step(chord("-"), reason=f"{reason}_dcancel")
            btn = _steer_btn(goal_xy[0] - lx, goal_xy[1] - ly, dead=1)
        session.step(chord(btn), reason=reason)
        stall, prev_xy = ((stall + 1) if prev_xy == (lx, ly) else 0), (lx, ly)

    ram = session.wram()
    raise TimeoutError(f"{reason}: timed out toward {goal_xy} at scr=0x{ram[0x8A]:02X} xy=({_u16(ram,0x22)},{_u16(ram,0x20)})")


def _ow_wps(
    session: Any, wps: Sequence[tuple[int, int]], *,
    stop_fn: Callable[[bytes | bytearray], bool] | None = None,
    tol: int = 6, max_frames: int = 1800, swim_boost: bool = False, reason: str = "ow_wps",
) -> None:
    """Walk or swim through overworld ``(x, y)`` waypoints (handles shallow/deep water)."""
    wi = 0
    for k in range(max_frames):
        ram = session.wram()
        mode, sub, hp = int(ram[0x0010]), int(ram[0x0011]), int(ram[0xF36D])
        if mode == 0x12 or hp <= 0:
            raise RuntimeError(f"{reason}: Link died at step {k}")
        if stop_fn is not None and stop_fn(ram):
            return
        if mode != 0x09 or sub != 0:
            session.step(chord("-"), reason=f"{reason}_wait")
            continue
        lx, ly = _u16(ram, 0x0022), _u16(ram, 0x0020)
        wx, wy = wps[min(wi, len(wps) - 1)]
        dx, dy = wx - lx, wy - ly
        if abs(dx) <= tol and abs(dy) <= tol:
            if wi < len(wps) - 1:
                wi += 1
                wx, wy = wps[wi]
                dx, dy = wx - lx, wy - ly
            elif stop_fn is None:
                return
        btn = _steer_btn(dx, dy, dead=1)
        if swim_boost and int(ram[0x005D]) == 4 and k % 16 == 0:
            btn = (btn + "+B") if btn != "-" else "B"
        session.step(chord(btn), reason=reason)
    ram = session.wram()
    raise TimeoutError(f"{reason}: timed out at wp {wi}/{len(wps)} scr=0x{ram[0x8A]:02X} xy=({_u16(ram,0x22)},{_u16(ram,0x20)})")


def _ow_cross(
    session: Any, target_screen: int, exit_xy: tuple[int, int], push_dir: str, *, slash: bool = True, reason: str = "ow_cross",
) -> None:
    """BFS to ``exit_xy`` and push ``push_dir`` across border into ``target_screen``."""
    _ow_bfs_to(
        session, exit_xy, tol=8, max_frames=1600, slash=slash,
        stop_fn=lambda r: (not bool(r[0x1B])) and int(r[0x8A]) == target_screen and int(r[0x10]) == 9 and int(r[0x11]) == 0,
        reason=f"{reason}_to",
    )
    push, idle = chord(push_dir), chord("-")
    for _ in range(260):
        ram = session.wram()
        mode, sub, hp = int(ram[0x0010]), int(ram[0x0011]), int(ram[0xF36D])
        if mode == 0x12 or hp <= 0:
            raise RuntimeError(f"{reason}: Link died crossing to 0x{target_screen:02X}")
        if (not bool(ram[0x1B])) and int(ram[0x8A]) == target_screen and mode == 0x09 and sub == 0:
            return
        session.step(push if (mode == 0x09 and sub == 0) else idle, reason=f"{reason}_push")
    ram = session.wram()
    raise TimeoutError(f"{reason}: failed crossing to 0x{target_screen:02X} (at 0x{ram[0x8A]:02X} xy=({_u16(ram,0x22)},{_u16(ram,0x20)}))")


def _enter_door_north(session: Any, door_xy: tuple[int, int], want_room: int, *, tol: int = 4, max_frames: int = 1200, slash: bool = True, reason: str = "enter_door") -> None:
    arrived = lambda r: bool(r[0x1B]) and _u16(r, 0xA0) == want_room and int(r[0x10]) == 7 and int(r[0x11]) == 0
    _ow_bfs_to(session, door_xy, tol=tol, max_frames=max_frames, slash=slash, stop_fn=arrived, reason=f"{reason}_to")
    for _ in range(260):
        ram = session.wram()
        if arrived(ram): return
        session.step(chord("U") if (not bool(ram[0x1B]) and int(ram[0x10]) == 9 and int(ram[0x11]) == 0) else chord("-"), reason=f"{reason}_in")
    raise TimeoutError(f"{reason}: failed entering room 0x{want_room:04X} ({read_ram_summary(session.env.get_ram())})")


def _exit_indoor_south(session: Any, door_x: int, want_screen: int, *, min_y: int = 0, reason: str = "exit_south") -> None:
    down, idle = chord("D"), chord("-")
    for _ in range(420):
        ram = session.wram()
        mode, sub, hp = int(ram[0x0010]), int(ram[0x0011]), int(ram[0xF36D])
        if mode == 0x12 or hp <= 0:
            raise RuntimeError(f"{reason}: Link died exiting indoors")
        if (not bool(ram[0x1B])) and int(ram[0x8A]) == want_screen and mode == 0x09 and sub == 0 and _u16(ram, 0x20) >= min_y:
            return
        if bool(ram[0x1B]) and mode == 0x07 and sub == 0:
            lx = _u16(ram, 0x22)
            session.step(chord("D+R") if lx < door_x - 2 else (chord("D+L") if lx > door_x + 2 else down), reason=reason)
        else:
            session.step(idle, reason=f"{reason}_wait")
    raise TimeoutError(f"{reason}: failed exiting to OW 0x{want_screen:02X}")


def _direct_tas(
    session: Any, slice_name: str, *, shifts: Sequence[int] = (0, 1, -1, 2, -2),
    allow_damage: bool = True, max_frames: int = 1200, reason: str = "direct_tas",
) -> bool:
    bundle = load_slice_bundle(CAL_DIR / slice_name)
    rows, blob, hp0 = _strip_menu_rows(bundle.rows), session.save_state(), int(session.wram()[0xF36D])
    acts = None
    for sh in shifts:
        acts = _run_tas_pass(session.env, blob, bundle, rows, hp0=hp0, allow_damage=allow_damage, max_frames=max_frames, shift=sh)
        if acts is not None:
            break
    session.load_state(blob)
    if acts is None:
        return False
    session.step_actions(acts, reason=reason)
    return True


def _lift_2x2_rock(session: Any, face_dir: str, reason: str) -> None:
    _step_n(session, f"{face_dir}+A", 3, f"{reason}_grab")
    _step_n(session, "-", 115, f"{reason}_lift")
    _step_n(session, "A", 3, f"{reason}_throw")


def _pick_best_hp(session: Any, runner: Callable[[Any, int], None], waits: Sequence[int], min_good: int, reason: str) -> None:
    """Try small idle waits on a scratch rollback and commit the highest-HP clean input sequence."""
    blob, best_hp, best_acts = session.save_state(), -1, None
    for w in waits:
        session.load_state(blob)
        probe = ControllerSession(session.env)
        try:
            runner(probe, w)
            hp = int(probe.wram()[0xF36D])
            if hp > best_hp:
                best_hp, best_acts = hp, probe.recorded_actions()
                if hp >= min_good: break
        except (RuntimeError, TimeoutError):
            pass
    session.load_state(blob)
    if best_acts is None: raise RuntimeError(f"{reason}: all wait timings failed")
    session.step_actions(best_acts, reason=reason)


def _heal_at_links_house(session: Any, *, min_hp: int = 56, reason: str = "heal_house") -> None:
    """While on Light World ``OW 0x2C``, enter Link's House (``0x0104``) and grab 3 heart pots (+24 HP/visit)."""
    for visit in range(5):
        if int(session.wram()[0xF36D]) >= min_hp: return
        def _enter_lh(sess: Any, w: int) -> None:
            if w > 0: _step_n(sess, "-", w, f"{reason}_w")
            _enter_door_north(sess, (2232, 2816), 0x0104, max_frames=900, slash=False, reason=f"{reason}_{visit}")
        _pick_best_hp(session, _enter_lh, (0, 20, 45, 75), int(session.wram()[0xF36D]), f"{reason}_in_{visit}")
        _walk_indoor(session, 2424, 8588, tol=2, reason=f"{reason}_w1")
        _walk_indoor(session, 2344, 8588, tol=1, reason=f"{reason}_w2")
        for k in range(210):
            ram = session.wram()
            if int(ram[0x10]) == 7 and int(ram[0x11]) == 0 and _u16(ram, 0x20) <= 8526: break
            lx = _u16(ram, 0x22)
            mv = "U+R" if lx < 2343 else ("U+L" if lx > 2345 else "U")
            session.step(chord(f"{mv}+A") if (k % 22 in (6, 7)) else chord(mv), reason=f"{reason}_pots")
        _step_n(session, "U", 18, f"{reason}_grab3")
        for xy in ((2344, 8588), (2424, 8588), (2424, 8656)): _walk_indoor(session, xy[0], xy[1], tol=2, reason=f"{reason}_out")
        _exit_indoor_south(session, door_x=2424, want_screen=0x2C, min_y=2808, reason=f"{reason}_exit_{visit}")


def _leg_entry(leg: str, strategy: str, frames: int, sm: dict[str, Any], wram: bytes | bytearray, hp_start: int) -> dict[str, Any]:
    return {
        "leg": leg, "strategy": strategy, "frames": int(frames),
        "hp_start": int(hp_start), "hp_end": int(sm["hp"]),
        "indoors": bool(sm["indoors"]), "dark_world": bool(wram[0xF3CA]),
        "room": f"0x{int(sm['room_id']):04X}", "screen": f"0x{int(sm['screen_id']):02X}",
        "x": int(sm["x"]), "y": int(sm["y"]),
        "rupees": int(_u16(wram, 0xF360)), "bombs": int(wram[0xF343]), "flippers": int(wram[0xF356]),
    }


def _hype_cave_300r(s: Any, *, reason: str = "hype_300r") -> None:
    """On DW 0x74, bomb open Hype Cave (2440, 3200 -> IN 0x011E), grab +300r from NPC, and exit."""
    _ow_bfs_to(s, (2440, 3200), tol=4, max_frames=900, reason=f"{reason}_walk")
    _equip_item(s, ITEM_BOMBS, reason=f"{reason}_bombs")
    _step_n(s, "U", 8, f"{reason}_face")
    _step_n(s, "Y", 4, f"{reason}_place")
    _step_n(s, "D", 28, f"{reason}_back")
    _step_n(s, "-", 135, f"{reason}_boom")
    for _ in range(360):
        r = s.wram()
        if int(r[0x10]) == 0x12 or int(r[0xF36D]) <= 0:
            raise RuntimeError(f"{reason}: Link died entering Hype Cave")
        if bool(r[0x1B]) and _u16(r, 0xA0) == 0x011E and int(r[0x10]) == 7 and int(r[0x11]) == 0:
            break
        s.step(chord("U" if not bool(r[0x1B]) and int(r[0x11]) == 0 else "-"), reason=f"{reason}_in")
    if not (bool(s.wram()[0x1B]) and _u16(s.wram(), 0xA0) == 0x011E):
        raise TimeoutError(f"{reason}: failed entering Hype Cave")
    _walk_indoor(s, 7552, 9078, tol=2, reason=f"{reason}_npc")
    _step_n(s, "U", 6, f"{reason}_face_npc")
    r0 = _u16(s.wram(), 0xF360)
    for k in range(320):
        r = s.wram()
        if _u16(r, 0xF360) >= r0 + 200 and int(r[0x10]) == 7 and int(r[0x11]) == 0 and int(r[0x5D]) == 0:
            break
        s.step(chord("A" if k % 4 == 0 else "-"), reason=f"{reason}_talk")
    _wait_rupees_settle(s, max_frames=260, reason=f"{reason}_rup")
    _walk_indoor(s, 7544, 9168, tol=2, reason=f"{reason}_door")
    _exit_indoor_south(s, door_x=7544, want_screen=0x74, min_y=3170, reason=f"{reason}_exit")


# ------------------------------------------------------------------ Leg 1..5 (Fast C7 OW)
def play_p2s_01_sq_kakariko(session: Any, *, jobs: int = DEFAULT_JOBS) -> dict[str, Any]:
    """Leg 1: Mirror ``0x5E -> 0x1E`` -> Save & Quit Sanctuary (``0x13``) -> Boots dash to Kakariko (``0x18``)."""
    del jobs
    s = _compat(session)
    hp0, f0 = int(s.wram()[0xF36D]), s.frame_count
    _use_mirror_to_lw(s, want_screen=0x1E, reason="p2s_01_mirror")
    _save_and_quit(s, choice=1, reason="p2s_01_sq_sanc")
    for tgt, xy, d in _SANC_TO_18_HOPS:
        _ow_cross(s, tgt, xy, d, reason=f"p2s_01_to_{tgt:02x}")
    return _leg_entry("p2s_01_sq_kakariko", "mirror_sq_sanctuary", s.frame_count - f0, read_ram_summary(s.env.get_ram()), s.wram(), hp0)


def play_p2s_01_mirror_to_1e(session: Any, *, jobs: int = DEFAULT_JOBS) -> dict[str, Any]:
    """Legacy Leg 1: Magic Mirror on ``OW 0x5E (3920, 1595)`` -> Light World ``OW 0x1E``."""
    del jobs
    s = _compat(session)
    hp0, f0 = int(s.wram()[0xF36D]), s.frame_count
    _use_mirror_to_lw(s, want_screen=0x1E, reason="p2s_01_mirror")
    return _leg_entry("p2s_01_mirror_to_1e", "magic_mirror", s.frame_count - f0, read_ram_summary(s.env.get_ram()), s.wram(), hp0)


def play_p2s_02_sahasrahla_100r(session: Any, *, jobs: int = DEFAULT_JOBS) -> dict[str, Any]:
    """Leg 2: ``OW 0x1E`` -> Sahasrahla's Hut (``IN 0x0105``) -> +100r + 3 bombs -> ``OW 0x1E``."""
    s = _compat(session)
    hp0, f0 = int(s.wram()[0xF36D]), s.frame_count
    for _ in range(14):
        if _u16(s.wram(), 0x20) <= 1580:
            break
        s.step(chord("U"), reason="p2s_02_align")
    solve_tas_slice(s, CAL_DIR / "059_ow_lw_s1e.json", jobs=_cap_jobs(jobs), allow_damage=True)

    # Walk around Sahasrahla, lift pot at (2696, 8504), Boots dash-bonk north wall (0 bombs).
    for xy, tol in (((2680, 8600), 2), ((2704, 8564), 2), ((2704, 8504), 0)):
        _walk_indoor(s, xy[0], xy[1], tol=tol, reason="p2s_02_in")
    for btn, n in (("L", 8), ("A", 2), ("L", 22), ("A", 2)):
        _step_n(s, btn, n, "p2s_02_pot")
    _walk_indoor(s, 2684, 8504, tol=1, reason="p2s_02_dash_pos")
    for btn, n in (("L", 1), ("A", 4), ("U+A", 4), ("A", 48), ("-", 25)):
        _step_n(s, btn, n, "p2s_02_bonk")

    for _ in range(220):
        ram = s.wram()
        if int(ram[0x10]) == 7 and int(ram[0x11]) == 0 and _u16(ram, 0x20) <= 8372:
            break
        s.step(chord("U") if (int(ram[0x10]) == 7 and int(ram[0x11]) == 0) else chord("-"), reason="p2s_02_enter_back")
    for cx in (2652, 2680, 2708):
        _open_chest_up(s, cx, 8368, reason=f"p2s_02_chest_{cx}")
    _wait_rupees_settle(s, reason="p2s_02_rup")

    _walk_indoor(s, 2680, 8396, tol=2, reason="p2s_02_back_door")
    for _ in range(200):
        ram = s.wram()
        if int(ram[0x10]) == 7 and int(ram[0x11]) == 0 and _u16(ram, 0x20) >= 8500:
            break
        s.step(chord("D") if (int(ram[0x10]) == 7 and int(ram[0x11]) == 0) else chord("-"), reason="p2s_02_leave_back")
    for xy in ((2704, 8564), (2704, 8592), (2680, 8592), (2680, 8656)):
        _walk_indoor(s, xy[0], xy[1], tol=2, reason="p2s_02_out")
    _exit_indoor_south(s, door_x=2680, want_screen=0x1E, min_y=1848, reason="p2s_02_exit")
    return _leg_entry("p2s_02_sahasrahla_100r", "sahasrahla_3chests", s.frame_count - f0, read_ram_summary(s.env.get_ram()), s.wram(), hp0)


def play_p2s_03_1e_to_kakariko(session: Any, *, jobs: int = DEFAULT_JOBS) -> dict[str, Any]:
    """Leg 3: ``OW 0x1E -> .. -> OW 0x18`` (Kakariko)."""
    del jobs
    s = _compat(session)
    hp0, f0 = int(s.wram()[0xF36D]), s.frame_count
    for tgt, xy, d in _1E_TO_18_HOPS:
        _ow_cross(s, tgt, xy, d, reason=f"p2s_03_to_{tgt:02x}")
    return _leg_entry("p2s_03_1e_to_kakariko", "ow_bfs_hops", s.frame_count - f0, read_ram_summary(s.env.get_ram()), s.wram(), hp0)


def play_p2s_04_blinds_hideout_100r(session: Any, *, jobs: int = DEFAULT_JOBS) -> dict[str, Any]:
    """Leg 4: Kakariko ``OW 0x18`` -> Blind's Hideout (``IN 0x0119 -> 0x011D``) -> +100r -> ``OW 0x18``."""
    del jobs
    s = _compat(session)
    hp0, f0 = int(s.wram()[0xF36D]), s.frame_count
    _enter_door_north(s, (520, 1712), 0x0119, tol=6, max_frames=1600, reason="p2s_04_door")
    _equip_item(s, ITEM_BOMBS, reason="p2s_04_equip_bombs")
    for xy in ((4856, 9024), (4808, 9024)):
        _walk_indoor(s, xy[0], xy[1], tol=3, reason="p2s_04_stairs")
    for _ in range(220):
        ram = s.wram()
        rm = _u16(ram, 0xA0)
        if rm == 0x011D and int(ram[0x10]) == 7 and int(ram[0x11]) == 0 and _u16(ram, 0x20) >= 9012:
            break
        act = chord("U") if (rm == 0x0119 and int(ram[0x10]) == 7 and int(ram[0x11]) == 0) else (
            chord("D") if (rm == 0x011D and int(ram[0x10]) == 7 and int(ram[0x11]) == 0) else chord("-")
        )
        s.step(act, reason="p2s_04_descend")
    _walk_indoor(s, 6857, 9014, tol=0, reason="p2s_04_align")
    s.step(chord("D"), reason="p2s_04_face_d")
    if not _direct_tas(s, "160_in_lw_r011d.json", allow_damage=False, max_frames=2600, reason="p2s_04_160"):
        raise RuntimeError("p2s_04: 160_in_lw_r011d direct replay failed")
    _wait_rupees_settle(s, reason="p2s_04_rup")
    for xy in ((4856, 9024), (4856, 9164)):
        _walk_indoor(s, xy[0], xy[1], tol=3, reason="p2s_04_out")
    _exit_indoor_south(s, door_x=4856, want_screen=0x18, min_y=1698, reason="p2s_04_exit")
    return _leg_entry("p2s_04_blinds_hideout_100r", "blinds_5chests", s.frame_count - f0, read_ram_summary(s.env.get_ram()), s.wram(), hp0)


def play_p2s_05_nw_portal_c_house_300r(session: Any, *, jobs: int = DEFAULT_JOBS) -> dict[str, Any]:
    """Leg 5: ``OW 0x18 -> 0x10`` (NW Portal -> ``0x50 -> 0x58``) -> C-Shaped House (+300r)."""
    del jobs
    s = _compat(session)
    hp0, f0 = int(s.wram()[0xF36D]), s.frame_count
    for tgt, xy, d in ((0x10, (144, 1540), "U"), (0x00, (88, 1028), "U"), (0x10, (376, 996), "D")):
        _ow_cross(s, tgt, xy, d, reason=f"p2s_05_to_{tgt:02x}")
    _equip_item(s, ITEM_HAMMER, reason="p2s_05_equip_hammer")
    if not _direct_tas(s, "306_ow_lw_s10.json", shifts=(0, 1, -1, 2, -2, 4), max_frames=850, reason="p2s_05_306"):
        raise RuntimeError(f"p2s_05: 306_ow_lw_s10 NW portal failed ({read_ram_summary(s.env.get_ram())})")
    if not _direct_tas(s, "307_ow_dw_s50.json", shifts=(0, 1, -1, 2, -2, 4), max_frames=700, reason="p2s_05_307"):
        _ow_cross(s, 0x58, (128, 1508), "D", reason="p2s_05_50_to_58")

    _enter_door_north(s, (840, 1968), 0x011C, tol=6, max_frames=1600, reason="p2s_05_chouse")
    rup_before = _u16(s.wram(), 0xF360)
    for xy, tol in (((6520, 9144), 3), ((6456, 9144), 3), ((6456, 9056), 2), ((6542, 9056), 2)):
        _walk_indoor(s, xy[0], xy[1], tol=tol, reason="p2s_05_ch_in")
    _open_chest_up(s, 6542, 9025, face="U", reason="p2s_05_ch_300r")
    _wait_rupees_settle(s, max_frames=420, reason="p2s_05_rup300")
    if _u16(s.wram(), 0xF360) < rup_before + 300:
        raise RuntimeError(f"p2s_05: C-Shaped House 300r chest missed ({rup_before}->{_u16(s.wram(), 0xF360)})")
    for xy, tol in (((6535, 9056), 2), ((6456, 9056), 2), ((6456, 9152), 3), ((6520, 9164), 3)):
        _walk_indoor(s, xy[0], xy[1], tol=tol, reason="p2s_05_ch_out")
    _exit_indoor_south(s, door_x=6520, want_screen=0x58, min_y=1956, reason="p2s_05_exit")
    return _leg_entry("p2s_05_nw_portal_c_house_300r", "nw_portal_300r", s.frame_count - f0, read_ram_summary(s.env.get_ram()), s.wram(), hp0)


def play_p2s_06_58_to_7b_mirror(session: Any, *, jobs: int = DEFAULT_JOBS) -> dict[str, Any]:
    """Leg 6: ``OW 0x58 -> 0x7B`` -> plant Mirror Portal at ``(1968, 3896)`` -> ``OW 0x3B``."""
    del jobs
    s = _compat(session)
    hp0, f0 = int(s.wram()[0xF36D]), s.frame_count
    for tgt, xy, d in _58_TO_73_HOPS:
        _ow_cross(s, tgt, xy, d, reason=f"p2s_06_to_{tgt:02x}")

    # On DW 0x73: lift 2x2 light rock at (1704, 3416) with Power Glove.
    _ow_bfs_to(s, (1696, 3312), tol=3, max_frames=900, reason="p2s_06_73_a")
    for _ in range(85):
        if _u16(s.wram(), 0x20) >= 3400:
            break
        s.step(chord("D"), reason="p2s_06_73_to_rock")
    for _ in range(10):
        if _u16(s.wram(), 0x22) >= 1704:
            break
        s.step(chord("R"), reason="p2s_06_73_center")
    _step_n(s, "D", 4, "p2s_06_73_face")
    _lift_2x2_rock(s, "D", "p2s_06_73_rock")
    if _u16(s.wram(), 0xF360) < 500:
        _step_n(s, "D", 45, "p2s_06_73_past")
        _ow_cross(s, 0x74, (2028, 3536), "R", reason="p2s_06_73_to_74")
        _hype_cave_300r(s, reason="p2s_06_hype")
        _ow_cross(s, 0x73, (2064, 3511), "L", reason="p2s_06_74_to_73")
        _ow_cross(s, 0x7B, (1696, 3552), "D", reason="p2s_06_73_to_7b_cross")
    else:
        for _ in range(260):
            ram = s.wram()
            if int(ram[0x8A]) == 0x7B and int(ram[0x10]) == 9 and int(ram[0x11]) == 0:
                break
            if int(ram[0x10]) != 9 or int(ram[0x11]) != 0:
                s.step(chord("-"), reason="p2s_06_73_wait")
                continue
            lx = _u16(ram, 0x22)
            s.step(chord("D+R" if lx < 1700 else ("D+L" if lx > 1712 else "D")), reason="p2s_06_73_to_7b")
    if int(s.wram()[0x8A]) != 0x7B:
        raise RuntimeError(f"p2s_06: failed crossing 0x73 -> 0x7B ({read_ram_summary(s.env.get_ram())})")

    # Plant Mirror Portal east of Swamp/Dam door at (1968, 3896), then step west off the portal!
    _ow_bfs_to(s, (1968, 3896), tol=4, max_frames=1200, reason="p2s_06_mirror_spot")
    _use_mirror_to_lw(s, want_screen=0x3B, reason="p2s_06_mirror_3b")
    for _ in range(40):
        if _u16(s.wram(), 0x22) <= 1920:
            break
        s.step(chord("L"), reason="p2s_06_clear_portal")
    return _leg_entry("p2s_06_58_to_7b_mirror", "plant_mirror_portal", s.frame_count - f0, read_ram_summary(s.env.get_ram()), s.wram(), hp0)


def play_p2s_07_3b_to_zora_flippers(session: Any, *, jobs: int = DEFAULT_JOBS) -> dict[str, Any]:
    """Leg 7: ``OW 0x3B -> 0x2C`` (heal) -> ``0x16 -> 0x17 -> 0x0F -> 0x81`` (buy Flippers) -> ``OW 0x0F``."""
    del jobs
    s = _compat(session)
    hp0, f0 = int(s.wram()[0xF36D]), s.frame_count
    for tgt, xy, d in _3B_TO_16_HOPS[:3]:
        _ow_cross(s, tgt, xy, d, reason=f"p2s_07_to_{tgt:02x}")
    if int(s.wram()[0xF36D]) < 56:
        _heal_at_links_house(s, min_hp=64, reason="p2s_07_heal")
    for tgt, xy, d in _3B_TO_16_HOPS[3:6]:
        _ow_cross(s, tgt, xy, d, reason=f"p2s_07_to_{tgt:02x}")

    # On 0x1D east bank: lift light rock at (2976, 1608), slash bush, walk north into 0x15 -> 0x16.
    _ow_bfs_to(s, (2976, 1608), tol=4, max_frames=1200, reason="p2s_07_1d_rock")
    for btn, n in (("U", 4), ("U+A", 3), ("U", 26), ("A", 3)):
        _step_n(s, btn, n, "p2s_07_1d_lift")
    for k in range(240):
        ram = s.wram()
        if int(ram[0x8A]) == 0x15 and int(ram[0x10]) == 9 and int(ram[0x11]) == 0:
            break
        if int(ram[0x10]) != 9 or int(ram[0x11]) != 0:
            s.step(chord("-"), reason="p2s_07_1d_wait")
            continue
        lx = _u16(ram, 0x22)
        btn = "U+B" if (k % 18 == 8) else ("U+R" if lx < 2974 else ("U+L" if lx > 2978 else "U"))
        s.step(chord(btn), reason="p2s_07_1d_to_15")
    if int(s.wram()[0x8A]) != 0x15:
        raise RuntimeError(f"p2s_07: failed crossing 0x1D -> 0x15 ({read_ram_summary(s.env.get_ram())})")
    _ow_cross(s, 0x16, (3044, 1414), "R", reason="p2s_07_15_to_16")

    # On 0x16 (slash=False avoids Buzz Blob shock): lift 2x2 rock -> 0x17 -> pick best-HP entry timing into 0x81!
    _ow_bfs_to(s, (3472, 1356), tol=3, max_frames=1200, slash=False, reason="p2s_07_16_rock")
    for _ in range(24):
        if _u16(s.wram(), 0x20) <= 1336: break
        s.step(chord("U"), reason="p2s_07_16_touch")
    _lift_2x2_rock(s, "U", "p2s_07_16_rock")
    for _ in range(40):
        if _u16(s.wram(), 0x20) <= 1280: break
        s.step(chord("U"), reason="p2s_07_16_past")
    _ow_cross(s, 0x17, (3564, 1190), "R", slash=False, reason="p2s_07_16_to_17")

    def _17_to_0f(sess: Any, wait_f: int) -> None:
        if wait_f > 0: _step_n(sess, "-", wait_f, "p2s_07_17_wait")
        _ow_bfs_to(sess, (3752, 1352), tol=6, max_frames=900, slash=False, reason="p2s_07_17_ledge")
        for _ in range(120):
            ram = sess.wram()
            if int(ram[0x10]) == 9 and int(ram[0x11]) == 0 and _u16(ram, 0x20) >= 1416: break
            sess.step(chord("L") if _u16(ram, 0x22) > 3728 else chord("D"), reason="p2s_07_17_hop")
        _ow_cross(sess, 0x0F, (3952, 1040), "U", slash=False, reason="p2s_07_17_to_0f")

    def _0f_to_81(sess: Any, wait_f: int) -> None:
        if wait_f > 0: _step_n(sess, "-", wait_f, "p2s_07_0f_wait")
        _ow_wps(sess, ((3952, 936), (3936, 840), (3968, 760), (3880, 712), (3880, 776), (3824, 776), (3824, 640), (3896, 640), (3896, 512)),
                stop_fn=lambda r: int(r[0x8A]) == 0x81 and int(r[0x10]) == 0x0B and int(r[0x11]) == 0, tol=8, max_frames=1600, reason="p2s_07_0f_to_81")
    _pick_best_hp(s, _17_to_0f, (0, 20, 45, 75), 64, "p2s_07_17_to_0f")
    _pick_best_hp(s, _0f_to_81, (0, 20, 40, 60, 80, 100), int(s.wram()[0xF36D]), "p2s_07_0f_to_81")

    # Inside Zora's Domain (0x81, mode=0x0B): closed-loop walk to King Zora (1456, 110), buy Flippers, swim straight out!
    def _zora_walk(wps: Sequence[tuple[int, int]], stop_fn: Callable[[bytes | bytearray], bool], reason: str) -> None:
        wi, idle = 0, chord("-")
        for k in range(2800):
            ram = s.wram()
            mode, sub, hp = int(ram[0x0010]), int(ram[0x0011]), int(ram[0xF36D])
            if mode == 0x12 or hp <= 0: raise RuntimeError(f"{reason}: Link died in Zora's Domain")
            if stop_fn(ram): return
            if mode != 0x0B or sub != 0:
                s.step(idle, reason=f"{reason}_wait"); continue
            lx, ly = _u16(ram, 0x22), _u16(ram, 0x20)
            while wi < len(wps) - 1 and abs(wps[wi][0] - lx) <= 8 and abs(wps[wi][1] - ly) <= 8:
                wi += 1
            wx, wy = wps[min(wi, len(wps) - 1)]
            btn = _steer_btn(wx - lx, wy - ly, dead=1)
            if int(ram[0x5D]) == 4 and k % 16 == 0: btn = (btn + "+B") if btn != "-" else "B"
            s.step(chord(btn), reason=reason)
        raise TimeoutError(f"{reason}: timed out in Zora's Domain ({read_ram_summary(s.env.get_ram())})")

    b190 = load_slice_bundle(CAL_DIR / "190_ow_lw_s0f.json")
    i0 = next(i for i, r in enumerate(b190.rows) if int(r["screen_id"]) == 0x81 and int(r["mode"]) == 0x0B and int(r["sub"]) == 0)
    flp_idx = next(i for i, r in enumerate(b190.rows) if int(r["flippers"]) == 1)
    for row in b190.rows[i0:flp_idx]:
        ram = s.wram()
        if int(ram[0x10]) == 0x12 or int(ram[0xF36D]) <= 0: raise RuntimeError("p2s_07: died in Zora's Domain")
        if int(ram[0x10]) == 0x0E and int(ram[0x11]) == 2: break
        s.step(np.asarray(row["pad"], dtype=np.int8), reason="p2s_07_zora_in")
    if not (int(s.wram()[0x10]) == 0x0E and int(s.wram()[0x11]) == 2):
        _zora_walk(((1456, 155), (1456, 108)), lambda r: int(r[0x10]) == 0x0E and int(r[0x11]) == 2, "p2s_07_zora_finish")
    tap_a, tap_u, idle, clear_streak = chord("A"), chord("U"), chord("-"), 0
    for k in range(1400):
        ram = s.wram()
        mode, sub, hp = int(ram[0x0010]), int(ram[0x0011]), int(ram[0xF36D])
        if mode == 0x12 or hp <= 0: raise RuntimeError("p2s_07: Link died during King Zora dialogue")
        if mode == 0x0E and sub == 2:
            clear_streak = 0
            s.step((tap_u if k % 4 == 0 else idle) if int(ram[0x1CE8]) != 0 else (tap_a if k % 4 == 0 else idle), reason="p2s_07_zora_yes")
        elif int(ram[0xF356]) >= 1 and mode == 0x0B and sub == 0 and int(ram[0x5D]) == 0:
            clear_streak += 1
            if clear_streak >= 8: break
            s.step(idle, reason="p2s_07_zora_settle")
        else:
            clear_streak = 0; s.step(idle, reason="p2s_07_zora_anim")
    if int(s.wram()[0xF356]) < 1:
        raise RuntimeError(f"p2s_07: failed to buy Flippers (rup={_u16(s.wram(), 0xF360)})")
    _zora_walk(
        ((1456, 266), (1456, 421), (1456, 607), (1455, 649), (1320, 649), (1292, 664), (1184, 664),
         (1184, 784), (1152, 833), (1118, 868), (950, 864), (949, 832), (687, 832), (687, 1008)),
        lambda r: int(r[0x8A]) == 0x0F and int(r[0x10]) == 0x09 and int(r[0x11]) == 0, "p2s_07_zora_out",
    )
    return _leg_entry("p2s_07_3b_to_zora_flippers", "zora_flippers", s.frame_count - f0, read_ram_summary(s.env.get_ram()), s.wram(), hp0)


def play_p2s_08_zora_to_swamp_0028(session: Any, *, jobs: int = DEFAULT_JOBS) -> dict[str, Any]:
    """Leg 8: ``OW 0x0F -> 0x15`` Whirlpool -> ``0x33 -> 0x2C`` (heal) -> ``0x3B`` -> Drain Dam -> Portal -> ``IN 0x0028``."""
    del jobs
    s = _compat(session)
    hp0, f0 = int(s.wram()[0xF36D]), s.frame_count

    # Swim 0x0F -> 0x17 -> hop ledge at y=1136 -> 0x16 -> 0x15 Whirlpool -> OW 0x33 -> Link's House (0x2C)!
    def _0f_to_17(sess: Any, wait_f: int) -> None:
        if wait_f > 0: _step_n(sess, "-", wait_f, "p2s_08_0f_wait")
        _ow_wps(sess, ((3884, 656), (3835, 667), (3743, 667), (3743, 728), (3824, 776), (3880, 776), (3880, 720),
                       (3928, 720), (3968, 768), (3968, 872), (3936, 872), (3936, 952), (3952, 952), (3952, 1028)),
                stop_fn=lambda r: int(r[0x8A]) == 0x17 and int(r[0x10]) == 9 and int(r[0x11]) == 0, swim_boost=True, reason="p2s_08_0f_to_17")
    def _17_to_16(sess: Any, wait_f: int) -> None:
        if wait_f > 0: _step_n(sess, "-", wait_f, "p2s_08_17_wait")
        for _ in range(120):
            ram = sess.wram()
            if int(ram[0x10]) == 9 and int(ram[0x11]) == 0 and _u16(ram, 0x20) >= 1134: break
            sess.step(chord("D"), reason="p2s_08_17_align")
        for _ in range(420):
            ram = sess.wram()
            if int(ram[0x10]) == 0x12 or int(ram[0xF36D]) <= 0: raise RuntimeError("p2s_08: Link died on 0x17")
            if int(ram[0x8A]) == 0x16 and int(ram[0x10]) == 9 and int(ram[0x11]) == 0: return
            sess.step(chord("L"), reason="p2s_08_17_to_16")
        raise TimeoutError("p2s_08: failed crossing 0x17 -> 0x16")
    _pick_best_hp(s, _0f_to_17, (0, 20, 40, 60), int(s.wram()[0xF36D]), "p2s_08_0f_to_17")
    _pick_best_hp(s, _17_to_16, (0, 30, 60), int(s.wram()[0xF36D]), "p2s_08_17_to_16")
    _ow_wps(s, ((3480, 1121), (3143, 1127), (3098, 1154), (3042, 1154)),
            stop_fn=lambda r: int(r[0x8A]) == 0x15 and int(r[0x10]) == 9 and int(r[0x11]) == 0, swim_boost=True, reason="p2s_08_16_to_15")
    _ow_wps(s, ((2861, 1154), (2831, 1164)),
            stop_fn=lambda r: int(r[0x8A]) == 0x33 and int(r[0x10]) == 9 and int(r[0x11]) == 0, swim_boost=True, max_frames=800, reason="p2s_08_15_whirlpool")
    _ow_wps(s, ((1948, 3352), (1948, 3272)),
            stop_fn=lambda r: int(r[0x5D]) == 0 and _u16(r, 0x20) <= 3284 and int(r[0x10]) == 9 and int(r[0x11]) == 0,
            swim_boost=True, max_frames=400, reason="p2s_08_33_shore")
    if int(s.wram()[0xF36D]) < 64:
        _ow_cross(s, 0x34, _3B_TO_16_HOPS[1][1], _3B_TO_16_HOPS[1][2], slash=False, reason="p2s_08_to_34")
        _ow_cross(s, 0x2C, _3B_TO_16_HOPS[2][1], _3B_TO_16_HOPS[2][2], slash=False, reason="p2s_08_to_2c")
        _heal_at_links_house(s, min_hp=64, reason="p2s_08_heal")
        _ow_cross(s, 0x34, _2C_TO_3B_HOPS[0][1], _2C_TO_3B_HOPS[0][2], reason="p2s_08_to_34b")
        def _34_to_33(sess: Any, w: int) -> None:
            if w > 0: _step_n(sess, "-", w, "p2s_08_34w")
            _ow_cross(sess, 0x33, _2C_TO_3B_HOPS[1][1], _2C_TO_3B_HOPS[1][2], slash=False, reason="p2s_08_to_33b")
        _pick_best_hp(s, _34_to_33, (0, 20, 40, 60, 80), 64, "p2s_08_34_to_33")
    _ow_cross(s, 0x3B, _2C_TO_3B_HOPS[2][1], _2C_TO_3B_HOPS[2][2], reason="p2s_08_to_3b")
    # Drain Dam (IN 0x010B) immediately before entering Mirror Portal -> OW 0x7B -> Swamp Palace Lobby (0x0028)!
    _enter_door_north(s, (1912, 3818), 0x010B, max_frames=800, reason="p2s_08_dam")
    b253_rows = load_slice_bundle(CAL_DIR / "253_in_lw_r010b.json").rows
    def _run_dam(sess: Any, wait_f: int) -> None:
        if wait_f > 0: _step_n(sess, "-", wait_f, "p2s_08_dam_w")
        for row in b253_rows: sess.step(np.asarray(row["pad"], dtype=np.int8), reason="p2s_08_253_dam")
        _step_n(sess, "-", 40, "p2s_08_dam_wait")
        if (int(sess.wram()[0xF280 + 0x3B]) & 0x20) == 0 or (int(sess.wram()[0xF280 + 0x7B]) & 0x20) == 0:
            raise RuntimeError("p2s_08: Dam drain flags not set")
    _pick_best_hp(s, _run_dam, (0, 20, 40, 60, 90), int(s.wram()[0xF36D]), "p2s_08_253_dam")
    if bool(s.wram()[0x1B]):
        for xy in ((5880, 8496), (5864, 8496), (5864, 8592), (5880, 8656)):
            _walk_indoor(s, xy[0], xy[1], tol=3, reason="p2s_08_dam_out")
        _exit_indoor_south(s, door_x=5880, want_screen=0x3B, min_y=3814, reason="p2s_08_dam_exit")
    on_7b = lambda r: bool(r[0xF3CA]) and int(r[0x8A]) == 0x7B and int(r[0x10]) == 9 and int(r[0x11]) == 0
    def _to_7b(sess: Any, w: int) -> None:
        if w > 0: _step_n(sess, "-", w, "p2s_08_pw")
        _ow_bfs_to(sess, (1968, 3896), tol=4, max_frames=1200, stop_fn=on_7b, reason="p2s_08_portal_7b")
        for _ in range(260):
            if on_7b(sess.wram()): return
            sess.step(chord("-"), reason="p2s_08_portal_wait")
        raise TimeoutError("p2s_08: Mirror Portal to OW 0x7B failed")
    _pick_best_hp(s, _to_7b, (0, 20, 40, 60), 64, "p2s_08_portal_7b")
    def _enter_swamp(sess: Any, w: int) -> None:
        if w > 0: _step_n(sess, "-", w, "p2s_08_sw_w")
        _enter_door_north(sess, (1912, 3818), 0x0028, max_frames=800, reason="p2s_08_swamp")
    _pick_best_hp(s, _enter_swamp, (0, 15, 30, 45, 60), 64, "p2s_08_swamp")
    # Settle so Swamp Palace Leg 1 (0x0028 -> 0x0038) joins cleanly via fast guided pass!
    b256 = load_slice_bundle(CAL_DIR / "256_in_dw_r0028.json")
    rows256, blob28, best_w = _strip_menu_rows(b256.rows), s.save_state(), 0
    for w in range(0, 48, 4):
        s.load_state(blob28)
        if w: _step_n(ControllerSession(s.env), "-", w, "w")
        _equip_menu_env(s.env, ITEM_BOMBS)
        b_eq = bytes(s.env.em.get_state())
        if _run_tas_pass(s.env, b_eq, b256, rows256, hp0=int(s.wram()[0xF36D]), allow_damage=True, max_frames=len(rows256) + 760, shift=0, guided=True, align_walk=0, unstick_dir="L") is not None or _run_tas_pass(s.env, b_eq, b256, rows256, hp0=int(s.wram()[0xF36D]), allow_damage=True, max_frames=len(rows256) + 760, shift=1, guided=True, align_walk=0, unstick_dir="L") is not None:
            best_w = w; break
    s.load_state(blob28)
    if best_w:
        _step_n(s, "-", best_w, "p2s_08_swamp_settle")
    return _leg_entry("p2s_08_zora_to_swamp_0028", "portal_to_swamp_0028", s.frame_count - f0, read_ram_summary(s.env.get_ram()), s.wram(), hp0)


POD_TO_SWAMP_LEGS: tuple[tuple[str, Callable[..., Any]], ...] = (
    ("p2s_01_sq_kakariko", play_p2s_01_sq_kakariko),
    ("p2s_05_nw_portal_c_house_300r", play_p2s_05_nw_portal_c_house_300r),
    ("p2s_06_58_to_7b_mirror", play_p2s_06_58_to_7b_mirror),
    ("p2s_07_3b_to_zora_flippers", play_p2s_07_3b_to_zora_flippers),
    ("p2s_08_zora_to_swamp_0028", play_p2s_08_zora_to_swamp_0028),
)


def play_pod_to_swamp(session: Any, *, jobs: int = DEFAULT_JOBS) -> None:
    """Run complete C7 overworld bridge: PoD Exit (OW 0x5E) -> Flippers -> Dam -> Swamp Lobby (IN 0x0028)."""
    s, w = _compat(session), _cap_jobs(jobs)
    for _name, fn in POD_TO_SWAMP_LEGS:
        fn(s, jobs=w)


def verify_pod_to_swamp_replay(
    actions: np.ndarray, *, start_state: Path = START_STATE, save_final_state: Path | None = None,
) -> dict[str, Any]:
    """Replay complete tape from untouched ``start_state`` under ``guard_clean_replay``."""
    env = make_alttp_env("NONE"); env.reset(); env.em.set_state(load_state_file(start_state))
    counters, deaths, min_hp = {"state_loads": 0, "ram_writes": 0}, 0, 255
    restore = guard_clean_replay(env, counters)
    try:
        for row in np.asarray(actions, dtype=np.int8):
            env.step(row)
            ram = env.data.memory.blocks[0x7E0000]
            mode, hp = int(ram[0x0010]), int(ram[0xF36D])
            if mode in (0x07, 0x09):
                min_hp = min(min_hp, hp)
            if mode == 0x12 or (mode in (0x07, 0x09) and hp <= 0): deaths += 1
        wram, summary = env.data.memory.blocks[0x7E0000], read_ram_summary(env.get_ram())
        summary.update({
            "dark_world": bool(wram[0xF3CA]), "flippers": int(wram[0xF356]), "hammer": int(wram[0xF34B]),
            "bombs": int(wram[0xF343]), "rupees": int(_u16(wram, 0xF360)), "crystals": int(wram[0xF37A]),
            "dam_ow_3b": int(wram[0xF280 + 0x3B]), "dam_ow_7b": int(wram[0xF280 + 0x7B]),
            "dam_room_10b": int(_u16(wram, 0xF000 + 2 * 0x10B)), "y_item": int(wram[0x0202]),
        })
        if save_final_state is not None: save_state_file(save_final_state, bytes(env.em.get_state()))
    finally:
        restore(); env.close()
    checks = {
        "zero_state_loads": counters["state_loads"] == 0, "zero_ram_writes": counters["ram_writes"] == 0,
        "zero_deaths": deaths == 0, "indoors": bool(summary["indoors"]) is True,
        "dark_world": bool(summary["dark_world"]) is True, "room_0x0028": int(summary["room_id"]) == 0x0028,
        "has_control": bool(summary["has_control"]) is True, "flippers_ge_1": int(summary["flippers"]) >= 1,
        "hammer_ge_1": int(summary["hammer"]) >= 1, "bombs_ge_4": int(summary["bombs"]) >= 4,
        "hp_ge_32": int(summary["hp"]) >= 32,
        "dam_drained": (int(summary["dam_ow_3b"]) & 0x20) != 0 and (int(summary["dam_ow_7b"]) & 0x20) != 0,
    }
    return {"ok": all(checks.values()), "checks": checks, "frames": int(len(actions)), "min_hp": int(min_hp), "deaths": deaths, "counters": counters, "final": summary}


def chain_verify_swamp_palace(swamp_entry_state: Path, out_dir: Path, *, jobs: int = DEFAULT_JOBS) -> dict[str, Any]:
    """Run ``play_swamp_palace`` from ``swamp_entry_state`` and verify clean replay to ``OW 0x7B``."""
    from alttp.routes.swamp_palace.legs import SWAMP_SPECS, _run_spec, verify_swamp_replay
    out_dir.mkdir(parents=True, exist_ok=True)
    env = make_alttp_env("NONE"); env.reset(); env.em.set_state(load_state_file(swamp_entry_state))
    session, w, t0 = ControllerSession(env), _cap_jobs(jobs), time.time()
    try:
        for idx, spec in enumerate(SWAMP_SPECS, start=1):
            before, hp0 = session.frame_count, int(session.wram()[0xF36D])
            strat, _ = _run_spec(session, spec, jobs=w)
            print(f"  [swamp {idx:02d}/{len(SWAMP_SPECS)}] {spec.name}: {strat} {session.frame_count - before}f hp={hp0}->{int(session.wram()[0xF36D])}", flush=True)
        acts = session.recorded_actions()
    finally:
        env.close()
    done_state = out_dir / "swamp_natural_done_ow7b.state"
    np.savez_compressed(out_dir / "swamp_chain_full.npz", actions=acts)
    res = verify_swamp_replay(acts, start_state=swamp_entry_state, save_final_state=done_state)
    res.update({"elapsed_s": round(time.time() - t0, 1), "entry_state": str(swamp_entry_state), "final_state": str(done_state)})
    (out_dir / "swamp_chain_summary.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"SWAMP_CHAIN ok={res['ok']} frames={res['frames']} min_hp={res['min_hp']} checks={res['checks']}", flush=True)
    return res


def _record_all(*, start_state: Path, out_dir: Path, jobs: int, resume: bool = False, start: int = 1, end: int = len(POD_TO_SWAMP_LEGS)) -> tuple[np.ndarray, list[dict[str, Any]]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    env = make_alttp_env("NONE"); env.reset()
    all_chunks, stats, cur_state_path = [], [], start_state
    try:
        for idx, (name, fn) in enumerate(POD_TO_SWAMP_LEGS, start=1):
            npz_path, st_path = out_dir / f"{name}.npz", out_dir / f"{name}.state"
            if (idx < start or (resume and idx <= end)) and npz_path.exists() and st_path.exists():
                acts = np.asarray(np.load(npz_path)["actions"], dtype=np.int8)
                all_chunks.append(acts); cur_state_path = st_path
                env.em.set_state(load_state_file(st_path))
                sm, wr = read_ram_summary(env.get_ram()), env.data.memory.blocks[0x7E0000]
                stats.append(_leg_entry(name, "cached", len(acts), sm, wr, int(sm["hp"])))
                continue
            if idx > end: break
            env.em.set_state(load_state_file(cur_state_path))
            session, t0 = ControllerSession(env), time.time()
            meta = fn(session, jobs=_cap_jobs(jobs))
            dt, acts = time.time() - t0, session.recorded_actions()
            np.savez_compressed(npz_path, actions=acts); save_state_file(st_path, bytes(env.em.get_state()))
            cur_state_path = st_path; all_chunks.append(acts)
            sm, wr = read_ram_summary(env.get_ram()), env.data.memory.blocks[0x7E0000]
            stats.append(meta if isinstance(meta, dict) else _leg_entry(name, "skill", len(acts), sm, wr, int(sm["hp"])))
            print(f"OK {idx}/{len(POD_TO_SWAMP_LEGS)} {name}: {len(acts)}f ({dt:.1f}s) hp={sm['hp']} ind={sm['indoors']} dw={int(bool(wr[0xF3CA]))} scr=0x{sm['screen_id']:02X} rm=0x{sm['room_id']:04X} xy=({sm['x']},{sm['y']}) rup={_u16(wr,0xF360)} b={wr[0xF343]} flp={wr[0xF356]}", flush=True)
    finally:
        env.close()
    return (np.concatenate(all_chunks, axis=0) if all_chunks else np.zeros((0, 12), dtype=np.int8)), stats


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Record & verify C7 PoD Exit -> Flippers -> Dam -> Swamp Lobby 0x0028.")
    ap.add_argument("--start-state", type=Path, default=START_STATE)
    ap.add_argument("--out", type=Path, default=RECORDING_DIR)
    ap.add_argument("--jobs", type=int, default=DEFAULT_JOBS)
    ap.add_argument("--start", type=int, default=1); ap.add_argument("--end", type=int, default=len(POD_TO_SWAMP_LEGS))
    ap.add_argument("--resume", action="store_true"); ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--chain-swamp", action="store_true", help="Chain-verify Swamp Palace from swamp_entry_0x28.state")
    args = ap.parse_args(argv)
    full_npz, swamp_state, summary_json = args.out / "pod_to_swamp_full.npz", args.out / "swamp_entry_0x28.state", args.out / "summary.json"
    if args.chain_swamp and args.verify_only:
        return 0 if chain_verify_swamp_palace(swamp_state, args.out, jobs=_cap_jobs(args.jobs))["ok"] else 1
    if args.verify_only:
        full_actions, stats = np.asarray(np.load(full_npz)["actions"], dtype=np.int8), []
    else:
        full_actions, stats = _record_all(start_state=args.start_state, out_dir=args.out, jobs=_cap_jobs(args.jobs), resume=args.resume, start=args.start, end=args.end)
        if args.end < len(POD_TO_SWAMP_LEGS): return 0
        np.savez_compressed(full_npz, actions=full_actions)
    report = verify_pod_to_swamp_replay(full_actions, start_state=args.start_state, save_final_state=swamp_state)
    summary_json.write_text(json.dumps({"start_state": str(args.start_state), "tape": str(full_npz), "final_state": str(swamp_state), "legs": stats, "replay": report}, indent=2) + "\n", encoding="utf-8")
    print(f"VERIFY ok={report['ok']} frames={report['frames']} min_hp={report['min_hp']} checks={report['checks']}", flush=True)
    if not report["ok"]: return 1
    return 0 if (not args.chain_swamp or chain_verify_swamp_palace(swamp_state, args.out, jobs=_cap_jobs(args.jobs))["ok"]) else 1


__all__ = [
    "DEFAULT_JOBS", "POD_TO_SWAMP_LEGS", "RECORDING_DIR", "START_STATE",
    "chain_verify_swamp_palace", "load_state_file", "play_pod_to_swamp",
    "save_state_file", "verify_pod_to_swamp_replay",
]

if __name__ == "__main__":
    raise SystemExit(main())
