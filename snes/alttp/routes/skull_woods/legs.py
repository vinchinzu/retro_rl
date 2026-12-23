"""Skull Woods (Crystal 3 — Fire Rod + Mothula) Clean NMG route skills.

Clears Skull Woods from Dark World Overworld ``0x40`` south entrance through
Pot Prison Key #1 (``0x0057`` BR), Big Key (``$F366 & 0x0080`` in ``0x0057`` TL),
Fire Rod (``$F345 >= 1`` in ``0x0058`` BL), Second Section west passage & Pot
Key #2 (``0x0056`` BL), burning the giant skull mouth on ``OW 0x40``, Final
Section (``0x0059 -> 0x0049 -> 0x0039 -> 0x0029``), Mothula (``0x0029``), Heart
Container, and Crystal 3 (``$F37A & 0x40``) to Overworld ``0x40`` strictly via
SNES-12 inputs and read-only WRAM inspection (zero RAM writes, zero state loads
in replay, zero deaths, No Major Glitches).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from alttp.paths import GAME_DIR
from alttp.routes.light_world.tas_runner import MAX_WORKERS
from alttp.routes.runtime import (
    ControllerSession,
    SessionCompat as _SessionCompat,
    chord,
    compat_session as _compat,
    load_state_file,
    make_alttp_env,
    save_state_file,
    steer_xy,
    u16 as _u16,
)


def _steer_xy(dx: int, dy: int, dead: int = 0) -> np.ndarray:
    return steer_xy(dx, dy, dead)
from alttp.routes.skills.tas_follow import _step
from alttp.splice.assemble import guard_clean_replay, read_ram_summary

RECORDING_DIR = GAME_DIR / "recordings" / "skull_woods_c9_dev"
START_STATE = RECORDING_DIR / "skull_woods_dev_entry.state"
DEFAULT_JOBS = min(4, MAX_WORKERS)
ITEM_HOOKSHOT, ITEM_BOMBS, ITEM_FIRE_ROD, ITEM_LAMP, ITEM_MIRROR = 3, 4, 6, 11, 20
SKULL_BIG_KEY_MASK, CRYSTAL_3_MASK = 0x0080, 0x40


def _sxy(r: bytes | bytearray, i: int) -> tuple[int, int]: return int(r[0x0D10 + i]) | (int(r[0x0D30 + i]) << 8), int(r[0x0D00 + i]) | (int(r[0x0D20 + i]) << 8)

def _hold(session: Any, name: str, n: int, reason: str = "hold") -> None:
    act = chord(name)
    for _ in range(n): session.step(act, reason=reason)

def _dash(s: Any, d: str, n: int, opp: str, *, settle: int = 6, reason: str = "dash") -> None:
    _hold(s, d, 2, reason); _hold(s, "A", n, reason); _hold(s, opp, 2, reason); _hold(s, "-", settle, reason)


def _wait_control(session: Any, *, max_f: int = 180, reason: str = "wait") -> None:
    for f in range(max_f):
        r = session.wram()
        mode, sub = int(r[0x10]), int(r[0x11])
        if mode in (0x07, 0x09) and sub == 0:
            return
        session.step(chord("A" if (mode == 0x0E and sub == 2 and f % 4 == 0) else "-"), reason=reason)


def _advance_text(session: Any, *, max_f: int = 240, reason: str = "text") -> None:
    seen = False
    for f in range(max_f):
        r = session.wram()
        mode, sub = int(r[0x10]), int(r[0x11])
        if mode == 0x0E and sub == 2:
            seen = True
            session.step(chord("A" if f % 4 == 0 else "-"), reason=reason)
        elif mode in (0x07, 0x09) and sub == 0 and (seen or f >= 20):
            return
        else:
            session.step(chord("-"), reason=reason)


def _walk_to(session: Any, tx: int, ty: int, *, max_f: int = 240, dead: int = 2, reason: str = "walk") -> bool:
    for f in range(max_f):
        r = session.wram()
        mode, sub = int(r[0x10]), int(r[0x11])
        if mode == 0x0E and sub == 2:
            session.step(chord("A" if f % 4 == 0 else "-"), reason=reason); continue
        if mode not in (0x07, 0x09) or sub != 0:
            session.step(chord("-"), reason=reason); continue
        lx, ly = _u16(r, 0x22), _u16(r, 0x20)
        if abs(lx - tx) <= dead and abs(ly - ty) <= dead:
            return True
        session.step(_steer_xy(tx - lx, ty - ly, dead=dead), reason=reason)
    return False


def _walk_path(session: Any, pts: Sequence[tuple[int, int]], *, max_f: int = 180, dead: int = 2, reason: str = "path") -> None:
    for tx, ty in pts: _walk_to(session, tx, ty, max_f=max_f, dead=dead, reason=reason)

def _lift_pot(session: Any, direction: str, *, push_f: int = 12, reason: str = "pot") -> None:
    """Lift and throw a pot reliably while Pegasus Boots are owned (DIR+A chord)."""
    _hold(session, direction, push_f, reason); _hold(session, f"{direction}+A", 4, reason)
    _hold(session, "-", 26, reason); _hold(session, "A", 4, reason); _hold(session, "-", 10, reason)

def _repulse(lx: int, ly: int, pts: Sequence[tuple[int, int]], rad: float, weight: float) -> tuple[float, float]:
    rx, ry, r2 = 0.0, 0.0, rad * rad
    for hx, hy in pts:
        dx, dy = lx - hx, ly - hy
        d2 = dx * dx + dy * dy
        if 0 < d2 < r2:
            d = d2 ** 0.5
            rx += (dx / d) * (rad - d) * weight; ry += (dy / d) * (rad - d) * weight
    return rx, ry

def _exit_to_ow40(s: Any, *, max_f: int = 240, reason: str = "out") -> None:
    for _ in range(max_f):
        r = s.wram()
        if int(r[0x1B]) == 0 and int(r[0x8A]) == 0x40 and int(r[0x10]) == 0x09 and int(r[0x11]) == 0: return
        s.step(chord("D"), reason=reason)
    raise TimeoutError(f"{reason}: failed to exit to OW 0x40")

def _enter_ow_portal(s: Any, tx: int, ty: int, target_room: int, *, max_f: int = 320, reason: str = "enter") -> None:
    for _ in range(max_f):
        r = s.wram()
        if int(r[0x1B]) == 1 and _u16(r, 0xA0) == target_room and int(r[0x10]) == 0x07 and int(r[0x11]) == 0: return
        s.step(_steer_xy(tx - _u16(r, 0x22), ty - _u16(r, 0x20), dead=1) if (int(r[0x10]) == 0x09 and int(r[0x11]) == 0) else chord("-"), reason=reason)
    raise TimeoutError(f"{reason}: failed to enter 0x{target_room:04X} from OW 0x40")

def _enter_room(s: Any, target_room: int, direction: str, *, max_f: int = 180, reason: str = "door") -> None:
    for _ in range(max_f):
        r = s.wram()
        if _u16(r, 0xA0) == target_room and int(r[0x10]) == 0x07 and int(r[0x11]) == 0: return
        s.step(chord(direction), reason=reason)
    raise TimeoutError(f"{reason}: failed to enter 0x{target_room:04X}")


def _equip_menu_env(env: Any, item_id: int) -> list[np.ndarray]:
    """Open Start menu, cycle to ``item_id``, close."""
    if int(env.data.memory.blocks[0x7E0000][0x0202]) == item_id:
        return []
    out, st, right, idle = [], chord("ST"), chord("R"), chord("-")

    def emit(act: np.ndarray, n: int) -> None:
        for _ in range(n):
            _step(env, act)
            out.append(act)

    for _ in range(12):
        emit(st, 2)
        for _ in range(42):
            emit(idle, 1)
            r = env.data.memory.blocks[0x7E0000]
            if int(r[0x10]) == 0x0E and int(r[0x11]) == 1:
                break
        if int(env.data.memory.blocks[0x7E0000][0x10]) == 0x0E and int(env.data.memory.blocks[0x7E0000][0x11]) == 1:
            break
    emit(idle, 12)
    for _ in range(24):
        if int(env.data.memory.blocks[0x7E0000][0x0202]) == item_id:
            break
        emit(right, 2); emit(idle, 6)
    for _ in range(4):
        emit(st, 2)
        for _ in range(55):
            emit(idle, 1)
            r = env.data.memory.blocks[0x7E0000]
            if int(r[0x10]) in (0x07, 0x09) and int(r[0x11]) == 0:
                return out
    return out


def _equip_menu_item(session: Any, item_id: int, reason: str = "skull_menu") -> None:
    if int(session.wram()[0x0202]) == item_id:
        return
    blob = session.save_state()
    acts = _equip_menu_env(session.env, item_id)
    session.load_state(blob)
    if acts:
        session.step_actions(np.stack(acts), reason=reason)
    if int(session.wram()[0x0202]) != item_id:
        raise RuntimeError(f"{reason}: failed to equip item {item_id} (got {int(session.wram()[0x0202])})")


def _play_ow58_to_ow40(session: Any, *, jobs: int = DEFAULT_JOBS) -> tuple[str, int]:
    """Leg 00: Village of Outcasts (DW OW 0x58) -> OW 0x50 -> Skull Woods south entry (DW OW 0x40, 376, 992)."""
    del jobs
    from alttp.routes.dark_world_ow.pod_to_swamp import _ow_bfs_to, _ow_cross

    s, before = _compat(session), session.frame_count
    _wait_control(s, reason="00_wait")
    if int(s.wram()[0x8A]) != 0x40:
        if int(s.wram()[0x8A]) == 0x58:
            _hold(s, "D", 20, "00_step_down")
            _ow_bfs_to(s, (128, 1550), tol=6, max_frames=2000, reason="00_58_north")
            _ow_cross(s, 0x50, (128, 1544), "U", reason="00_cross_50")
        _walk_to(s, 128, 1256, max_f=240, dead=2, reason="00_50_up")
        for k in range(360):
            r = s.wram()
            lx, ly = _u16(r, 0x22), _u16(r, 0x20)
            if lx >= 344:
                break
            mv = "U+R" if ly > 1258 else ("D+R" if ly < 1254 else "R")
            s.step(chord(f"{mv}+B" if k % 22 == 10 else mv), reason="00_50_east")
        _walk_to(s, 376, 1044, max_f=240, dead=2, reason="00_50_north")
        _ow_cross(s, 0x40, (376, 1036), "U", reason="00_cross_40")
    _walk_to(s, 376, 992, max_f=120, dead=1, reason="00_align_40")
    r = s.wram()
    if int(r[0x1B]) != 0 or int(r[0x8A]) != 0x40 or int(r[0x10]) != 0x09 or int(r[0x11]) != 0:
        raise RuntimeError(f"00_ow58_to_ow40: unexpected state scr=0x{int(r[0x8A]):02X} mode=0x{int(r[0x10]):02X}/{int(r[0x11])}")
    return "ow58_to_ow40", s.frame_count - before


def _ow40_ribcage_to_sec2(s: Any, reason: str, *, slash_snap: bool = False) -> None:
    """Walk OW 0x40 (744, 603) east of 3x3 flowers, cut top row, through double ribcage -> 0x0057 BL."""
    _walk_path(s, [(744, 636), (800, 636), (800, 504)], max_f=140, dead=2, reason=reason)
    for tx in (784, 768, 752, 736):
        _hold(s, "L", 2, reason); _hold(s, "B", 4, reason); _hold(s, "-", 8, reason)
        _walk_to(s, tx, 504, max_f=50, dead=2, reason=reason)
    if slash_snap:
        _walk_path(s, [(680, 504), (680, 322)], max_f=140, dead=2, reason=reason)
        _hold(s, "L", 2, reason); _hold(s, "B", 4, reason); _hold(s, "-", 10, reason); _hold(s, "B", 4, reason); _hold(s, "-", 6, reason)
        _walk_path(s, [(632, 322), (632, 496), (616, 504), (616, 560), (584, 616)], max_f=180, dead=2, reason=reason)
    else:
        _walk_path(s, [(680, 504), (680, 322), (632, 322), (632, 496), (616, 504), (616, 560), (584, 616)], max_f=220, dead=2, reason=reason)
    _enter_ow_portal(s, 584, 572, 0x0057, max_f=260, reason=reason)


def _play_ow40_to_67(session: Any, *, jobs: int = DEFAULT_JOBS) -> tuple[str, int]:
    """Leg 01: OW 0x40 south entrance (376, 992) -> East drop hole (632, 704) -> IN 0x0067."""
    s, before = _compat(session), session.frame_count
    _walk_to(s, 376, 936, reason="01_w1")
    _dash(s, "R", 48, "L", reason="01_d1")
    _walk_to(s, 444, 936, reason="01_w2")
    _hold(s, "R", 2, "01_f"); _hold(s, "B", 4, "01_cut"); _hold(s, "-", 10, "01_wc")
    _lift_pot(s, "R", push_f=14, reason="01_sk")
    _walk_to(s, 480, 920, reason="01_w3")
    _dash(s, "R", 62, "L", reason="01_d2")
    _walk_to(s, 640, 920, reason="01_w4")
    _dash(s, "U", 74, "D", reason="01_d3")
    _enter_ow_portal(s, 632, 704, 0x0067, max_f=320, reason="01_hole")
    return "dash_ow40_67", s.frame_count - before


def _play_67_to_57(session: Any, *, jobs: int = DEFAULT_JOBS) -> tuple[str, int]:
    """Leg 02: IN 0x0067 drop-in -> walk south-east-north -> IN 0x0057 BR."""
    s, before = _compat(session), session.frame_count
    _wait_control(s, reason="02_wait")
    _walk_path(s, [(3721, 3180), (3721, 3404), (3733, 3436), (3758, 3440), (3781, 3448), (3820, 3448)], max_f=240, dead=1, reason="02_w1")
    for _ in range(120):
        if _u16(s.wram(), 0x22) >= 3860 and int(s.wram()[0x11]) == 0:
            break
        s.step(chord("R"), reason="02_split")
    _wait_control(s, reason="02_split_w")
    _walk_path(s, [(3928, 3448), (3928, 3120), (3960, 3120)], max_f=240, dead=2, reason="02_w2")
    _enter_room(s, 0x0057, "U", max_f=140, reason="02_enter_57")
    return "walk_67_to_57", s.frame_count - before


def _play_57_key1_to_ow40(session: Any, *, jobs: int = DEFAULT_JOBS) -> tuple[str, int]:
    """Leg 03: 0x0057 BR Pot Prison Key #1 -> unlock east door -> 0x0058 BL -> OW 0x40 (744, 603)."""
    s, before = _compat(session), session.frame_count
    _wait_control(s, reason="03_wait")
    _walk_path(s, [(3960, 3008), (3888, 3008)], max_f=140, dead=1, reason="03_pot_app")
    _hold(s, "U", 8, "03_pf"); _hold(s, "U+A", 4, "03_plift"); _hold(s, "-", 24, "03_pw")
    _hold(s, "A", 4, "03_pthr"); _hold(s, "-", 10, "03_ptw")
    for step in range(420):
        r = s.wram()
        ly = _u16(r, 0x20)
        gy = next((_sxy(r, i)[1] for i in range(16)
                   if int(r[0x0DD0 + i]) in (9, 10) and int(r[0x0E20 + i]) == 0x8B and 3840 <= _sxy(r, i)[0] <= 3912), None)
        if gy is None:
            break
        d = ly - gy
        if d <= 34 and step % 10 == 0:
            _hold(s, "U", 2, "03_aim"); _hold(s, "B", 3, "03_sl")
        else:
            s.step(chord("D" if d <= 24 else "U"), reason="03_gib")
    for _ in range(3):
        _walk_to(s, 3888, 2888, max_f=160, dead=1, reason="03_chest_pos")
        _hold(s, "U", 8, "03_face"); _hold(s, "U+A", 6, "03_open")
        _advance_text(s, reason="03_key1_txt")
        if int(s.wram()[0xF36F]) >= 1:
            break
    if int(s.wram()[0xF36F]) < 1:
        raise RuntimeError(f"03_57_key1_to_ow40: Key #1 chest not opened (keys={int(s.wram()[0xF36F])})")
    _walk_to(s, 3888, 3008, max_f=160, dead=1, reason="03_down")
    _dash(s, "R", 56, "L", reason="03_dash")
    _walk_path(s, [(4024, 3008), (4024, 2936)], max_f=120, dead=2, reason="03_edoor")
    _enter_room(s, 0x0058, "R", max_f=180, reason="03_unlock")
    _wait_control(s, reason="03_in58")
    _walk_path(s, [(4160, 2936), (4216, 2936), (4216, 3016)], max_f=160, reason="03_58_exit")
    _exit_to_ow40(s, reason="03_out")
    return "pot_prison_key1_ow40", s.frame_count - before


def _search_wait(
    s: Any, fn: Callable[[Any], None], waits: Sequence[int], *, target_hp: int | None = None, min_magic: int = 0, reason: str = "search",
) -> None:
    """Try small zero-death entry waits via rollback search and replay the chosen tape cleanly."""
    blob, best_acts, best_score, last_err = s.save_state(), None, (-1, -1), None
    for w in waits:
        s.load_state(blob)
        sub = ControllerSession(s.env)
        try:
            if w:
                _hold(sub, "-", w, f"{reason}_w")
            fn(sub)
            acts = sub.recorded_actions()
            s.load_state(blob)
            died = False
            for row in acts:
                s.env.step(row)
                r = s.wram()
                if int(r[0x10]) == 0x12 or int(r[0xF36D]) <= 0:
                    died = True
                    break
            if died:
                last_err = RuntimeError(f"{reason}: died (w={w})")
                continue
            hp, mag = int(s.wram()[0xF36D]), int(s.wram()[0xF36E])
            score = (min(mag, min_magic), hp) if min_magic > 0 else (0, hp)
            if score > best_score:
                best_score, best_acts = score, acts
            if (target_hp is None or hp >= target_hp) and mag >= min_magic:
                break
        except Exception as exc:
            last_err = exc
    s.load_state(blob)
    if best_acts is None:
        raise RuntimeError(f"{reason}: all waits failed ({last_err})")
    s.step_actions(best_acts, reason=reason)


def _play_ow40_to_sec2(session: Any, *, jobs: int = DEFAULT_JOBS) -> tuple[str, int]:
    """Leg 04: OW 0x40 (744, 603) -> double ribcage -> (584, 584) -> IN 0x0057 BL."""
    del jobs
    s, before = _compat(session), session.frame_count
    _equip_menu_item(s, ITEM_HOOKSHOT, reason="04_eq_hs")
    _search_wait(s, lambda sub: _ow40_ribcage_to_sec2(sub, "04_rib"), (0, 16, 32, 48, 64, 80), target_hp=int(s.wram()[0xF36D]), reason="04_rib")
    return "ow40_to_57bl", s.frame_count - before


def _statue_pos(s: Any) -> tuple[int, int] | None:
    r = s.wram()
    return next((_sxy(r, i) for i in range(16) if int(r[0x0DD0 + i]) != 0 and int(r[0x0E20 + i]) == 0x1C), None)


def _fend_off(s: Any, *, max_dist: int = 28, reason: str = "fend") -> bool:
    """Slash any adjacent Gibdo inside 0x0057 BL (never slashing sparking Baris)."""
    r = s.wram()
    lx, ly = _u16(r, 0x22), _u16(r, 0x20)
    for i in range(16):
        if int(r[0x0DD0 + i]) in (9, 10) and int(r[0x0E20 + i]) == 0x8B:
            ex, ey = _sxy(r, i)
            dx, dy = ex - lx, ey - ly
            if abs(dx) + abs(dy) <= max_dist:
                d = ("R" if dx > 0 else "L") if abs(dx) >= abs(dy) else ("D" if dy > 0 else "U")
                _hold(s, d, 2, reason); _hold(s, "B", 3, reason); _hold(s, "-", 2, reason)
                return True
    return False


def _try_57_bigkey_to_ow40(s: Any) -> None:
    _wait_control(s, reason="05_wait")
    _equip_menu_item(s, ITEM_HOOKSHOT, reason="05_eq_hs")
    _walk_to(s, 3704, 2984, max_f=40, reason="05_enter")
    _hold(s, "U", 2, "05_hs_f"); _hold(s, "Y", 4, "05_hs"); _hold(s, "-", 12, "05_hs_w")
    _walk_path(s, [(3784, 2996), (3784, 2924)], max_f=100, reason="05_b2")
    _fend_off(s, max_dist=34, reason="05_fend0")
    sp = _statue_pos(s)
    assert sp is not None, "05_57_bigkey: statue missing"
    _walk_to(s, sp[0], sp[1] - 24, max_f=60, reason="05_above_st")
    for _ in range(260):
        sp = _statue_pos(s)
        if sp is None or sp[1] >= 2968:
            break
        if _fend_off(s, max_dist=32, reason="05_fend_d"):
            continue
        lx, ly = _u16(s.wram(), 0x22), _u16(s.wram(), 0x20)
        s.step(_steer_xy(sp[0] - lx, (sp[1] - 20) - ly, dead=1) if (abs(lx - sp[0]) > 2 or ly > sp[1] - 10) else chord("D"), reason="05_pushd")
    sp = _statue_pos(s)
    assert sp is not None
    _walk_path(s, [(sp[0] + 22, sp[1] - 20), (sp[0] + 22, sp[1] - 4)], max_f=80, reason="05_right_st")
    for _ in range(420):
        sp = _statue_pos(s)
        if sp is None or sp[0] <= 3704:
            break
        if _fend_off(s, max_dist=30, reason="05_fend_l"):
            continue
        lx, ly = _u16(s.wram(), 0x22), _u16(s.wram(), 0x20)
        if lx < sp[0] + 8:
            _walk_path(s, [(sp[0] + 22, sp[1] - 20), (sp[0] + 22, sp[1] - 4)], max_f=60, reason="05_realign")
            continue
        s.step(_steer_xy(0, (sp[1] - 4) - ly, dead=1) if abs(ly - (sp[1] - 4)) > 2 else chord("L"), reason="05_pushl")
    # Lift center skull pot above switch, throw DOWN, pull statue UP onto (3704, 2912)
    _walk_path(s, [(3736, 2962), (3736, 2944), (3704, 2944), (3704, 2920)], max_f=80, reason="05_chute")
    _hold(s, "U", 6, "05_cp_u"); _hold(s, "U+A", 4, "05_cp_l"); _hold(s, "-", 22, "05_cp_w")
    _hold(s, "D", 3, "05_cp_d"); _hold(s, "A", 4, "05_cp_t"); _hold(s, "-", 6, "05_cp_tw")
    for _ in range(3):
        sp = _statue_pos(s)
        if sp is None or sp[1] <= 2912:
            break
        for _ in range(80):
            sp = _statue_pos(s)
            assert sp is not None
            lx, ly = _u16(s.wram(), 0x22), _u16(s.wram(), 0x20)
            if abs(lx - sp[0]) <= 1 and ly >= sp[1] - 22:
                break
            s.step(_steer_xy(sp[0] - lx, (sp[1] - 20) - ly, dead=0), reason="05_touch")
        _hold(s, "D", 8, "05_seat"); _hold(s, "D+A", 6, "05_grab")
        st0 = _statue_pos(s)
        for step in range(280):
            sp = _statue_pos(s)
            if sp is None or sp[1] <= 2912:
                break
            if step == 30 and st0 is not None and sp[1] >= st0[1]:
                break
            s.step(chord("U+A"), reason="05_pullu")
    _hold(s, "U", 90, "05_enter_tl"); _wait_control(s, reason="05_in_tl")
    # 0x0057 TL: walk around U-wall to Big Key Chest (3712, 2688)
    _walk_to(s, 3704, 2748, max_f=60, reason="05_tl_in")
    _hold(s, "L", 2, "05_st_f"); _hold(s, "B", 4, "05_st_sl"); _hold(s, "-", 8, "05_st_w")
    _walk_path(s, [(3632, 2748), (3632, 2628), (3692, 2628), (3692, 2688), (3712, 2688)], max_f=160, reason="05_bk_walk")
    _hold(s, "U", 12, "05_bk_face"); _hold(s, "U+A", 6, "05_bk_open")
    _advance_text(s, reason="05_bk_txt")
    if (_u16(s.wram(), 0xF366) & SKULL_BIG_KEY_MASK) != SKULL_BIG_KEY_MASK:
        raise RuntimeError(f"05_57_bigkey: Big Key not set (0x{_u16(s.wram(), 0xF366):04X})")
    _walk_path(s, [(3692, 2688), (3692, 2628), (3632, 2628), (3632, 2748), (3704, 2748)], max_f=160, reason="05_bk_back")
    _hold(s, "D", 90, "05_to_bl"); _wait_control(s, reason="05_bl_wait")
    for _ in range(280):
        sp = _statue_pos(s)
        if sp is None or sp[1] >= 2962:
            break
        if not _fend_off(s, max_dist=30, reason="05_fend_out"):
            s.step(chord("D"), reason="05_push_out")
    _walk_path(s, [(3736, 2948), (3736, 2992), (3704, 2992), (3704, 3020)], max_f=140, reason="05_exit_bl")
    _exit_to_ow40(s, reason="05_out")


def _play_57_bigkey_to_ow40(session: Any, *, jobs: int = DEFAULT_JOBS) -> tuple[str, int]:
    """Leg 05: 0x0057 BL statue pull -> 0x0057 TL Big Key ($F366 & 0x0080) -> OW 0x40 (584, 587)."""
    del jobs
    s, before = _compat(session), session.frame_count
    _search_wait(s, _try_57_bigkey_to_ow40, (0, 12, 24, 36, 48, 60, 75, 95), target_hp=48, reason="05_bigkey")
    return "statue_bigkey_ow40", s.frame_count - before


def _try_ow40_to_north_hole(s: Any) -> None:
    _walk_path(s, [(584, 616), (616, 504), (632, 496), (632, 324)], max_f=200, dead=2, reason="06_rev1")
    _hold(s, "R", 2, "06_sf"); _hold(s, "B", 4, "06_sl"); _hold(s, "-", 8, "06_sw")
    _walk_path(s, [(680, 324), (680, 504), (736, 504)], max_f=200, dead=2, reason="06_rev2")
    for tx in (752, 768, 776):
        _hold(s, "R", 2, "06_rf"); _hold(s, "B", 3, "06_rc"); _hold(s, "-", 6, "06_rw")
        _walk_to(s, tx, 504, max_f=45, dead=2, reason="06_rx")
    _hold(s, "D", 2, "06_df"); _hold(s, "B", 3, "06_dc"); _hold(s, "-", 6, "06_dw")
    _enter_ow_portal(s, 776, 528, 0x0058, max_f=360, reason="06_drop")


def _play_ow40_to_north_hole(session: Any, *, jobs: int = DEFAULT_JOBS) -> tuple[str, int]:
    """Leg 06: OW 0x40 (584, 587) -> reverse double ribcage -> cut 3x3 flowers -> North Hole (776, 528)."""
    del jobs
    s, before = _compat(session), session.frame_count
    _search_wait(s, _try_ow40_to_north_hole, (0, 16, 32, 48, 64), target_hp=int(s.wram()[0xF36D]), reason="06_north_hole")
    return "ow40_north_hole_58tr", s.frame_count - before


def _grab_58tr_hearts(s: Any, reason: str, *, return_center: bool = True) -> None:
    _lift_pot(s, "R", push_f=10, reason=f"{reason}_rp")
    _walk_path(s, [(4528, 2665), (4496, 2665), (4480, 2665)], max_f=50, dead=1, reason=f"{reason}_h1")
    _lift_pot(s, "L", push_f=10, reason=f"{reason}_lp")
    pts = [(4464, 2665), (4496, 2665)] if return_center else [(4464, 2665)]
    _walk_path(s, pts, max_f=50, dead=1, reason=f"{reason}_h2")


def _try_58_fire_rod_to_ow40(s: Any) -> None:
    _wait_control(s, reason="07_wait")
    _grab_58tr_hearts(s, "07_p1")
    _lift_pot(s, "D", push_f=10, reason="07_bpot")
    _hold(s, "D", 4, "07_sl1"); _hold(s, "B", 4, "07_b1"); _hold(s, "-", 10, "07_w1"); _hold(s, "B", 4, "07_b2"); _hold(s, "-", 10, "07_w2")
    _walk_path(s, [(4496, 2722), (4472, 2722), (4472, 2738)], max_f=120, dead=1, reason="07_star")
    _walk_path(s, [(4472, 2720), (4496, 2720), (4496, 2665)], max_f=140, reason="07_back_ring")
    _equip_menu_item(s, ITEM_BOMBS, reason="07_eq_bomb")
    _walk_path(s, [(4432, 2665), (4432, 2680), (4392, 2680)], max_f=140, dead=1, reason="07_wall")
    b0 = int(s.wram()[0xF343])
    for _ in range(4):
        _hold(s, "L", 4, "07_bl"); _hold(s, "Y", 4, "07_drop_b"); _hold(s, "-", 8, "07_bw")
        if int(s.wram()[0xF343]) < b0:
            break
    _walk_to(s, 4432, 2632, max_f=90, reason="07_safe"); _hold(s, "-", 140, "07_boom")
    _walk_path(s, [(4432, 2680), (4392, 2680)], max_f=110, dead=1, reason="07_hole_pre")
    _hold(s, "L", 120, "07_to_tl"); _wait_control(s, reason="07_in_tl")
    # Pull lever in 0x0058 TL -> explodes south wall to Big Chest platform
    _walk_path(s, [(4288, 2752), (4216, 2752)], max_f=180, dead=1, reason="07_lever_walk")
    _hold(s, "U", 28, "07_lp"); _hold(s, "U+A", 6, "07_lg"); _hold(s, "D+A", 65, "07_lpull"); _hold(s, "-", 60, "07_wb")
    _hold(s, "D", 160, "07_to_bc"); _wait_control(s, reason="07_bc_wait")
    _walk_path(s, [(4248, 2880), (4248, 2932), (4216, 2932)], max_f=120, dead=2, reason="07_bc_pos")
    _hold(s, "U", 10, "07_bc_f"); _hold(s, "U+A", 6, "07_bc_open")
    _advance_text(s, max_f=360, reason="07_fr_txt"); _wait_control(s, max_f=120, reason="07_fr_ctrl")
    if int(s.wram()[0xF345]) < 1:
        raise RuntimeError(f"07_58_fire_rod: Fire Rod missing ($F345={int(s.wram()[0xF345])})")
    # Magic Mirror warps back to 0x0058 TR (respawns pot-ring hearts!) until 72 HP, then exit via BR -> BL
    _equip_menu_item(s, ITEM_MIRROR, reason="07_eq_mir")
    for _ in range(5):
        for _ in range(8):
            _hold(s, "Y", 4, "07_mir")
            _hold(s, "-", 12, "07_mir_w")
            if int(s.wram()[0x11]) != 0 or int(s.wram()[0x10]) != 0x07:
                break
        _wait_control(s, max_f=180, reason="07_mir_ctrl")
        _grab_58tr_hearts(s, "07_p2", return_center=False)
        _hold(s, "-", 16, "07_p2_settle")
        if int(s.wram()[0xF36D]) >= int(s.wram()[0xF36C]):
            break
    _walk_to(s, 4496, 2665, max_f=40, dead=1, reason="07_p2_ctr")
    _lift_pot(s, "D", push_f=10, reason="07_bpot2")
    _hold(s, "D", 4, "07_sl2"); _hold(s, "B", 4, "07_b3"); _hold(s, "-", 10, "07_w3"); _hold(s, "B", 4, "07_b4"); _hold(s, "-", 10, "07_w4")
    _walk_path(s, [(4496, 2722), (4472, 2722), (4472, 2768)], max_f=120, dead=1, reason="07_to_br")
    _hold(s, "D", 90, "07_enter_br"); _wait_control(s, reason="07_br_w")
    _walk_to(s, 4472, 2936, max_f=100, dead=2, reason="07_to_br_y")
    _dash(s, "L", 54, "R", settle=4, reason="07_dash_br")
    _walk_to(s, 4384, 2936, max_f=90, dead=2, reason="07_to_bl")
    _hold(s, "L", 90, "07_enter_bl"); _wait_control(s, reason="07_bl_w")
    _walk_path(s, [(4216, 2976), (4216, 3016)], max_f=180, dead=2, reason="07_exit_walk")
    _exit_to_ow40(s, reason="07_out")


def _play_58_fire_rod_to_ow40(session: Any, *, jobs: int = DEFAULT_JOBS) -> tuple[str, int]:
    """Leg 07: 0x0058 TR star flip + bomb wall -> TL lever -> BL Big Chest (Fire Rod) -> OW 0x40."""
    del jobs
    s, before = _compat(session), session.frame_count
    _search_wait(s, _try_58_fire_rod_to_ow40, (0, 16, 32, 48, 64), target_hp=56, reason="07_firerod")
    return "star_bomb_lever_firerod", s.frame_count - before


def _try_ow40_to_west_key2(s: Any) -> None:
    _ow40_ribcage_to_sec2(s, "08_rib", slash_snap=True)
    _walk_to(s, 3704, 2968, max_f=60, reason="08_57_u")
    _hold(s, "U", 2, "08_f"); _hold(s, "B", 3, "08_sl"); _hold(s, "-", 6, "08_w")
    _walk_path(s, [(3704, 2992), (3632, 2992), (3632, 2936)], max_f=100, reason="08_57_w")
    _enter_room(s, 0x0056, "L", max_f=180, reason="08_to_56br")
    _wait_control(s, reason="08_56br_wait")
    for _ in range(240):
        r = s.wram()
        if _u16(r, 0x22) < 3328 and int(r[0x11]) == 0:
            break
        lx, ly = _u16(r, 0x22), _u16(r, 0x20)
        s.step(_steer_xy(3350 - lx, 2936 - ly, dead=1) if lx > 3360 else chord("L"), reason="08_to_56bl")
    _wait_control(s, reason="08_56bl_wait")
    _walk_path(s, [(3164, 2936), (3164, 2968), (3112, 2968), (3112, 2890), (3120, 2888)], max_f=130, reason="08_key2_walk")
    _lift_pot(s, "U", push_f=10, reason="08_key2_pot")
    _walk_to(s, 3120, 2872, max_f=50, reason="08_key2_pick"); _hold(s, "-", 12, "08_key2_settle")
    if int(s.wram()[0xF36F]) < 1:
        raise RuntimeError(f"08_ow40_to_west_key2: Pot Key #2 missing (keys={int(s.wram()[0xF36F])})")
    _walk_path(s, [(3112, 2968), (3164, 2968), (3164, 3008), (3192, 3016)], max_f=110, reason="08_exit_56")
    _exit_to_ow40(s, reason="08_out")


def _play_ow40_to_west_key2(session: Any, *, jobs: int = DEFAULT_JOBS) -> tuple[str, int]:
    """Leg 08: OW 0x40 -> 0x0057 BL -> 0x0056 BR -> 0x0056 BL Pot Key #2 -> OW 0x40 West (232, 523)."""
    del jobs
    s, before = _compat(session), session.frame_count
    _search_wait(s, _try_ow40_to_west_key2, (0, 100, 70, 20, 40), target_hp=44, reason="08_key2")
    return "sec2_west_key2_ow40", s.frame_count - before


def _play_burn_skull_to_59(session: Any, *, jobs: int = DEFAULT_JOBS) -> tuple[str, int]:
    """Leg 09: OW 0x40 West (232, 523) -> burn giant skull ($F2C0 & 0x20) -> IN 0x0059."""
    s, before = _compat(session), session.frame_count
    _equip_menu_item(s, ITEM_FIRE_ROD, reason="09_eq_fr")
    _hold(s, "-", 50, "09_mob_wait")
    _walk_to(s, 232, 536, max_f=60, dead=2, reason="09_step_d")
    _dash(s, "L", 48, "R", settle=4, reason="09_dash_l")
    _walk_to(s, 136, 520, max_f=140, dead=2, reason="09_w_west")
    _dash(s, "U", 74, "D", settle=4, reason="09_dash_u")
    _walk_path(s, [(136, 264), (152, 264)], max_f=140, reason="09_skull_walk")
    _hold(s, "U", 6, "09_face"); _hold(s, "U+Y", 6, "09_burn")
    for _ in range(200):
        if int(s.wram()[0xF2C0]) & 0x20:
            break
        s.step(chord("-"), reason="09_wait_burn")
    if not (int(s.wram()[0xF2C0]) & 0x20):
        raise RuntimeError(f"09_burn_skull_to_59: skull did not burn ($F2C0=0x{int(s.wram()[0xF2C0]):02X})")
    _enter_ow_portal(s, 152, 196, 0x0059, max_f=260, reason="09_enter")
    return "burn_skull_59", s.frame_count - before


def _try_59_to_49(s: Any) -> None:
    _wait_control(s, reason="10_wait")
    _dash(s, "U", 60, "D", settle=4, reason="10_dash")
    _walk_path(s, [(4728, 2860), (4720, 2860), (4720, 2744), (4728, 2744), (4728, 2624)], max_f=200, dead=1, reason="10_bridge")
    _enter_room(s, 0x0049, "U", max_f=160, reason="10_unlock")


def _play_59_to_49(session: Any, *, jobs: int = DEFAULT_JOBS) -> tuple[str, int]:
    """Leg 10: IN 0x0059 center bridge -> unlock north door (Key #2) -> IN 0x0049 BL."""
    del jobs
    s, before = _compat(session), session.frame_count
    _search_wait(s, _try_59_to_49, (60, 0, 20, 40, 80, 100), target_hp=int(s.wram()[0xF36D]), reason="10_59_to_49")
    return "bridge_59_to_49", s.frame_count - before


def _try_49_to_39(s: Any) -> None:
    _wait_control(s, reason="11_wait")
    _equip_menu_item(s, ITEM_HOOKSHOT, reason="11_eq_hs")
    _walk_to(s, 4720, 2496, max_f=100, dead=1, reason="11_star")
    _walk_to(s, 4720, 2480, max_f=60, dead=1, reason="11_pot_pre")
    _lift_pot(s, "U", push_f=10, reason="11_pot1")
    _hold(s, "U", 4, "11_bf"); _hold(s, "U+Y", 6, "11_bhs"); _hold(s, "-", 20, "11_bw")
    for _ in range(3):
        _walk_path(s, [(4720, 2436), (4738, 2436)], max_f=100, dead=1, reason="11_hs_pos")
        _hold(s, "R", 4, "11_hs_f"); _hold(s, "R+Y", 6, "11_hs_fire"); _hold(s, "-", 40, "11_hs_zip")
        if _u16(s.wram(), 0x22) >= 4776:
            break
    _lift_pot(s, "R", push_f=10, reason="11_epot")
    for _ in range(120):
        if _u16(s.wram(), 0x22) >= 4848 and int(s.wram()[0x11]) == 0:
            break
        s.step(chord("R"), reason="11_to_br")
    _wait_control(s, reason="11_br_wait")
    # 0x0049 East Half: clear Gibdos, lift both MR magic pots (+32), 4-torch Boots sprint -> 0x0049 TL
    _equip_menu_item(s, ITEM_FIRE_ROD, reason="11_eq_fr")
    _walk_to(s, 4960, 2424, max_f=140, dead=1, reason="11_gib_pos")
    cd = 0
    for _ in range(520):
        r = s.wram()
        lx, ly = _u16(r, 0x22), _u16(r, 0x20)
        gibs = [(*_sxy(r, i), int(r[0x0EF0 + i])) for i in range(16)
                if int(r[0x0DD0 + i]) in (9, 10) and int(r[0x0E20 + i]) == 0x8B and _sxy(r, i)[0] >= 4900]
        if not gibs:
            break
        cd = max(0, cd - 1)
        gx, gy, ghit = min(gibs, key=lambda pt: abs(pt[0] - lx) + abs(pt[1] - ly))
        dx, dy = gx - lx, gy - ly
        if ghit > 0:
            s.step(chord("-"), reason="11_ghit_w")
            continue
        if cd == 0 and int(r[0xF36E]) >= 16:
            if abs(dy) <= 10 and 16 <= abs(dx) <= 108:
                _hold(s, "R" if dx > 0 else "L", 2, "11_ga"); _hold(s, "Y", 3, "11_gf"); _hold(s, "-", 22, "11_gw"); cd = 12
                continue
            if abs(dx) <= 10 and 16 <= abs(dy) <= 108:
                _hold(s, "D" if dy > 0 else "U", 2, "11_ga"); _hold(s, "Y", 3, "11_gf"); _hold(s, "-", 22, "11_gw"); cd = 12
                continue
        tx, ty = (gx, gy + (56 if ly >= gy else -56)) if abs(dx) < abs(dy) else (gx + (56 if lx >= gx else -56), gy)
        s.step(_steer_xy(max(4940, min(5028, tx)) - lx, max(2180, min(2428, ty)) - ly, dead=2), reason="11_galign")
    _walk_path(s, [(4976, 2300), (5006, 2300)], max_f=120, dead=1, reason="11_mr1")
    _lift_pot(s, "R", push_f=12, reason="11_mr_pot1")
    _walk_to(s, 5006, 2284, max_f=60, dead=1, reason="11_mr2")
    _lift_pot(s, "R", push_f=12, reason="11_mr_pot2")
    _walk_path(s, [(5024, 2284), (5024, 2304)], max_f=60, dead=2, reason="11_mag_grab")
    _walk_path(s, [(4976, 2304), (4976, 2436)], max_f=140, dead=1, reason="11_t4_pos")
    _hold(s, "R", 3, "11_t4f"); _hold(s, "Y", 4, "11_t4"); _hold(s, "-", 8, "11_t4w")
    _hold(s, "U", 3, "11_du")
    for _ in range(95):
        if _u16(s.wram(), 0x20) <= 2304:
            break
        s.step(chord("A"), reason="11_dash")
    _hold(s, "D", 2, "11_db"); _hold(s, "-", 5, "11_ds")
    _walk_to(s, 4976, 2296, max_f=50, dead=1, reason="11_t2_pos")
    _hold(s, "R", 3, "11_t2f"); _hold(s, "Y", 4, "11_t2"); _hold(s, "-", 10, "11_t2w")
    _hold(s, "L", 3, "11_t1f"); _hold(s, "Y", 4, "11_t1"); _hold(s, "-", 10, "11_t1w")
    _walk_to(s, 4976, 2180, max_f=110, dead=1, reason="11_t3_pos")
    _hold(s, "U", 3, "11_t3f"); _hold(s, "Y", 4, "11_t3"); _hold(s, "-", 14, "11_t3w")
    for _ in range(260):
        r = s.wram()
        if _u16(r, 0x22) <= 4840 and _u16(r, 0x20) < 2240 and int(r[0x11]) == 0:
            break
        s.step(chord("L"), reason="11_to_tl")
    _wait_control(s, reason="11_tl_wait")
    # 0x0049 TL: pause 20f for Mini-Moldorm, walk top wall around Bunny Beam -> cut north curtain -> 0x0039
    _hold(s, "-", 20, "11_tl_pause")
    _walk_path(s, [(4804, 2104), (4728, 2104)], max_f=150, dead=1, reason="11_curtain")
    _hold(s, "U", 14, "11_cf"); _hold(s, "B", 4, "11_cut"); _hold(s, "-", 14, "11_cw")
    _enter_room(s, 0x0039, "U", max_f=180, reason="11_to_39")


def _play_49_to_39(session: Any, *, jobs: int = DEFAULT_JOBS) -> tuple[str, int]:
    """Leg 11: 0x0049 BL Hookshot skip -> East 4-torch Boots sprint -> 0x0049 TL -> IN 0x0039."""
    del jobs
    s, before = _compat(session), session.frame_count
    _search_wait(s, _try_49_to_39, (0, 12, 24, 36, 48), target_hp=int(s.wram()[0xF36D]), min_magic=64, reason="11_49_to_39")
    return "hs_4torch_49_to_39", s.frame_count - before


def _try_39_to_29(s: Any) -> None:
    _wait_control(s, reason="12_wait")
    _equip_menu_item(s, ITEM_FIRE_ROD, reason="12_eq_fr")

    def _haz_39w(r: bytes | bytearray) -> list[tuple[int, int]]:
        return [(4688, 1952), (4768, 1888)] + [
            _sxy(r, i) for i in range(16)
            if int(r[0x0DD0 + i]) in (9, 10) and int(r[0x0E20 + i]) in (0x18, 0x13, 0x26, 0x8B) and _sxy(r, i)[0] < 4856
        ]

    def _nav_39w(gx: int, gy: int, max_f: int = 140, tol: int = 5) -> None:
        for _ in range(max_f):
            r = s.wram()
            lx, ly = _u16(r, 0x22), _u16(r, 0x20)
            if abs(lx - gx) <= tol and abs(ly - gy) <= tol:
                return
            rx, ry = _repulse(lx, ly, _haz_39w(r), 36.0, 3.0)
            s.step(_steer_xy(int(max(4652.0, min(4804.0, gx + rx)) - lx), int(max(1840.0, min(1996.0, gy + ry)) - ly), dead=2), reason="12_nav")

    # Kill key Gibdo ($0CBA==1) with Fire Rod 1-shot & grab Small Key #3 (0xE4)
    k0, cd = int(s.wram()[0xF36F]), 0
    for _ in range(420):
        r = s.wram()
        if int(r[0xF36F]) > k0 or int(r[0xF36F]) >= 1:
            break
        lx, ly = _u16(r, 0x22), _u16(r, 0x20)
        cd = max(0, cd - 1)
        key_pos, gib_pos, haz = None, None, [(4688, 1952), (4768, 1888)]
        for i in range(16):
            st, tp = int(r[0x0DD0 + i]), int(r[0x0E20 + i])
            if st == 0:
                continue
            sx, sy = _sxy(r, i)
            if sx >= 4856:
                continue
            if tp == 0xE4:
                key_pos = (sx, sy)
            elif st in (9, 10) and int(r[0x0CBA + i]) == 1:
                gib_pos = (sx, sy, int(r[0x0EF0 + i]))
            elif st in (9, 10) and tp in (0x18, 0x13, 0x26, 0x8B):
                haz.append((sx, sy))
        rx, ry = _repulse(lx, ly, haz, 36.0, 3.0)
        if key_pos is not None:
            tx, ty = float(key_pos[0]), float(key_pos[1])
        elif gib_pos is not None:
            gx, gy, ghit = gib_pos
            dx, dy = gx - lx, gy - ly
            if ghit == 0 and cd == 0 and int(r[0xF36E]) >= 16:
                if abs(dy) <= 10 and 16 <= abs(dx) <= 104:
                    _hold(s, "R" if dx > 0 else "L", 2, "12_a"); _hold(s, "Y", 3, "12_f"); _hold(s, "-", 14, "12_w"); cd = 12
                    continue
                if abs(dx) <= 10 and 16 <= abs(dy) <= 104:
                    _hold(s, "D" if dy > 0 else "U", 2, "12_a"); _hold(s, "Y", 3, "12_f"); _hold(s, "-", 14, "12_w"); cd = 12
                    continue
            tx, ty = (float(gx), float(gy + (56 if ly >= gy else -56))) if abs(dx) < abs(dy) else (float(gx + (56 if lx >= gx else -56)), float(gy))
        else:
            tx, ty = 4728.0, 1924.0
        s.step(_steer_xy(int(max(4652.0, min(4804.0, tx + rx)) - lx), int(max(1840.0, min(1996.0, ty + ry)) - ly), dead=2), reason="12_key")

    # Unlock east door via center corridor (avoids spike block at 4768, 1888)
    _nav_39w(4728, 1924, max_f=140, tol=8)
    _nav_39w(4796, 1924, max_f=140, tol=5)
    for _ in range(140):
        if _u16(s.wram(), 0x22) >= 4848 and int(s.wram()[0x11]) == 0:
            break
        s.step(chord("R"), reason="12_unlock")
    _wait_control(s, reason="12_east_wait")

    def _wait_top_trap_left() -> None:
        prev_x = None
        for _ in range(80):
            r = s.wram()
            tx = next((_sxy(r, i)[0] for i in range(16)
                       if int(r[0x0DD0 + i]) != 0 and int(r[0x0E20 + i]) == 0x8A and _sxy(r, i)[1] <= 1920), 4800)
            if prev_x is not None and tx < prev_x and tx <= 4990:
                return
            prev_x = tx
            s.step(chord("-"), reason="12_wait_top")

    _walk_path(s, [(4896, 1924), (4896, 1858), (5008, 1858)], max_f=160, dead=2, reason="12_east_top")
    if int(s.wram()[0xF36E]) < 128:
        _walk_to(s, 5008, 1866, max_f=25, dead=1, reason="12_tpot_pre"); _lift_pot(s, "D", push_f=8, reason="12_tpot")
        _walk_to(s, 5008, 1856, max_f=25, dead=1, reason="12_tpot_up"); _wait_top_trap_left()
        _walk_to(s, 5008, 1882, max_f=22, dead=2, reason="12_mag_pick"); _walk_to(s, 5008, 1856, max_f=25, dead=2, reason="12_mag_up")
    _wait_top_trap_left(); _walk_to(s, 5008, 1914, max_f=60, dead=2, reason="12_pit_pre")
    for _ in range(320):
        r = s.wram()
        if _u16(r, 0xA0) == 0x0029 and int(r[0x10]) == 0x07 and int(r[0x11]) == 0:
            return
        s.step(_steer_xy(4984 - _u16(r, 0x22), 1914 - _u16(r, 0x20), dead=1) if (int(r[0x10]) == 0x07 and int(r[0x11]) == 0) else chord("-"), reason="12_pit")
    raise TimeoutError("12_39_to_29: failed to drop into 0x0029 Mothula arena")


def _play_39_to_29(session: Any, *, jobs: int = DEFAULT_JOBS) -> tuple[str, int]:
    """Leg 12: 0x0039 West key Gibdo -> unlock east door -> grab magic pot -> drop into 0x0029."""
    del jobs
    s, before = _compat(session), session.frame_count
    _search_wait(s, _try_39_to_29, (0, 15, 45, 30, 60), target_hp=int(s.wram()[0xF36D]), reason="12_39_29")
    return "key3_39_to_mothula", s.frame_count - before


def _try_29_mothula(s: Any, *, dist: int = 52, cd_val: int = 20, spk_rad: float = 52.0) -> None:
    _wait_control(s, reason="13_wait")
    _equip_menu_item(s, ITEM_FIRE_ROD, reason="13_eq_fr")
    fire_cd = 0
    for f in range(6500):
        r = s.wram()
        mode, sub = int(r[0x10]), int(r[0x11])
        if int(r[0xF36D]) <= 0 or mode == 0x12:
            raise RuntimeError(f"13_29_mothula: died at f={f}")
        if int(r[0x1B]) == 0 and int(r[0x8A]) == 0x40 and (int(r[0xF37A]) & CRYSTAL_3_MASK) and mode == 0x09 and sub == 0:
            return
        if mode == 0x0E and sub == 2:
            s.step(chord("A" if (f % 4) < 2 else "-"), reason="13_dlg"); continue
        if mode != 0x07 or sub != 0:
            s.step(chord("-"), reason="13_trans"); continue
        lx, ly = _u16(r, 0x22), _u16(r, 0x20)
        moth, hc, beams, spikes = None, None, [], []
        for i in range(16):
            st, tp = int(r[0x0DD0 + i]), int(r[0x0E20 + i])
            if st == 0: continue
            sx, sy = _sxy(r, i)
            if tp == 0x88 and st in (9, 10): moth = (sx, sy - int(r[0x0F70 + i]), int(r[0x0D80 + i]), int(r[0x0EF0 + i]))
            elif tp == 0xEA: hc = (sx, sy)
            elif tp == 0x89: beams.append((sx, sy))
            elif tp not in (0x88, 0xEA, 0xD8, 0xD9, 0xDA, 0xDB, 0xDC, 0xDD, 0xDE, 0xDF): spikes.append((sx, sy))
        if moth is not None:
            mx, by, mai, mhit = moth
            bx, bz = _repulse(lx, ly, beams, 46.0, 3.5)
            kx, kz = _repulse(lx, ly, spikes, spk_rad, 3.5)
            use_fire = int(r[0xF36E]) >= 16
            mxr, myr = _repulse(lx, ly, [(mx, by)], 36.0 if use_fire else 18.0, 3.0)
            rep_x, rep_y, fire_cd = bx + kx + mxr, bz + kz + myr, max(0, fire_cd - 1)
            if mai >= 2 and mhit == 0 and fire_cd == 0:
                if use_fire:
                    ax, ay = abs(lx - mx) <= 12 and abs(ly - by) <= 104, abs(ly - by) <= 12 and abs(lx - mx) <= 104
                    if ax or ay:
                        d = ("D" if by > ly else "U") if ax else ("R" if mx > lx else "L")
                        _hold(s, d, 2, "13_aim"); _hold(s, "Y", 3, "13_fire"); fire_cd = cd_val; continue
                elif abs(lx - mx) <= 18 and 8 <= abs(ly - by) <= 28:
                    _hold(s, "U" if ly > by else "D", 2, "13_saim"); _hold(s, "B", 5, "13_slash"); fire_cd = 16; continue
                elif abs(ly - by) <= 14 and 12 <= abs(lx - mx) <= 28:
                    _hold(s, "R" if mx > lx else "L", 2, "13_saim"); _hold(s, "B", 5, "13_slash"); fire_cd = 16; continue
            if mai < 2: tx, ty = 4992.0, 1400.0
            elif use_fire: tx, ty = (float(mx), float(by + (dist if ly >= by else -dist))) if abs(lx - mx) < abs(ly - by) else (float(mx + (dist if lx >= mx else -dist)), float(by))
            else: tx, ty = float(mx), float(by + 20)
            s.step(_steer_xy(int(max(4928.0, min(5044.0, tx + rep_x)) - lx), int(max(1352.0, min(1448.0, ty + rep_y)) - ly), dead=2), reason="13_fight")
        else:
            cr = next(((int(r[0x0C04 + j]) | (int(r[0x0C18 + j]) << 8), int(r[0x0BFA + j]) | (int(r[0x0C0E + j]) << 8))
                       for j in range(10) if int(r[0x0C4A + j]) == 0x29), None)
            tgt = hc or cr or (4992, 1396)
            s.step(_steer_xy(tgt[0] - lx, tgt[1] - ly, dead=1 if (hc or cr) else 4), reason="13_post")
    raise TimeoutError("13_29_mothula: timed out before reaching OW 0x40 with Crystal 3")


def _play_29_mothula(session: Any, *, jobs: int = DEFAULT_JOBS) -> tuple[str, int]:
    """Leg 13: Mothula (0x0029) -> Heart Container -> Crystal 3 ($F37A & 0x40) -> OW 0x40."""
    del jobs
    s, before, blob, last_err = _compat(session), session.frame_count, session.save_state(), None
    for w, dist, cd_val, spk_rad in (
        (0, 52, 20, 52.0), (0, 64, 20, 56.0), (0, 44, 16, 56.0), (0, 60, 18, 58.0), (0, 56, 14, 54.0),
        (12, 52, 18, 56.0), (24, 56, 16, 56.0), (36, 48, 16, 54.0), (16, 64, 20, 58.0), (30, 52, 20, 56.0),
    ):
        s.load_state(blob)
        sub = ControllerSession(s.env)
        try:
            if w:
                _hold(sub, "-", w, "13_w")
            _try_29_mothula(sub, dist=dist, cd_val=cd_val, spk_rad=spk_rad)
            s.load_state(blob)
            s.step_actions(sub.recorded_actions(), reason="13_mothula")
            return "mothula_crystal3_ow40", s.frame_count - before
        except Exception as exc:
            last_err = exc
    s.load_state(blob)
    raise RuntimeError(f"13_29_mothula: all configs failed ({last_err})")


@dataclass(frozen=True)
class SkullLegSpec:
    name: str
    stem: str
    custom: Callable[..., tuple[str, int]]


OW58_ENTRY_SPEC = SkullLegSpec("00_ow58_to_ow40", "00_ow58_to_ow40", _play_ow58_to_ow40)

SKULL_SPECS: tuple[SkullLegSpec, ...] = tuple(
    SkullLegSpec(name, name, fn) for name, fn in (
        ("01_ow40_to_67", _play_ow40_to_67), ("02_67_to_57", _play_67_to_57),
        ("03_57_key1_to_ow40", _play_57_key1_to_ow40), ("04_ow40_to_sec2", _play_ow40_to_sec2),
        ("05_57_bigkey_to_ow40", _play_57_bigkey_to_ow40), ("06_ow40_to_north_hole", _play_ow40_to_north_hole),
        ("07_58_fire_rod_to_ow40", _play_58_fire_rod_to_ow40), ("08_ow40_to_west_key2", _play_ow40_to_west_key2),
        ("09_burn_skull_to_59", _play_burn_skull_to_59), ("10_59_to_49", _play_59_to_49),
        ("11_49_to_39", _play_49_to_39), ("12_39_to_29", _play_39_to_29), ("13_29_mothula", _play_29_mothula),
    )
)


def _make_leg_fn(spec: SkullLegSpec) -> Callable[[Any], None]:
    def _fn(session: Any, *, jobs: int = DEFAULT_JOBS) -> None:
        spec.custom(session, jobs=jobs)
    _fn.__name__ = f"play_skull_{spec.name}"
    return _fn


SKULL_LEGS: tuple[tuple[str, Callable[[Any], None]], ...] = tuple((s.name, _make_leg_fn(s)) for s in SKULL_SPECS)


def play_skull_woods(session: Any, *, jobs: int = DEFAULT_JOBS) -> None:
    """Clear all Skull Woods legs continuously from ``OW 0x40`` to Crystal 3 on ``OW 0x40``."""
    for spec in SKULL_SPECS:
        spec.custom(session, jobs=jobs)


def verify_skull_woods_replay(
    actions: np.ndarray, *, start_state: Path = START_STATE, save_final_state: Path | None = None,
) -> dict[str, Any]:
    """Replay full tape from ``start_state`` under ``guard_clean_replay``."""
    env = make_alttp_env("NONE"); env.reset(); env.em.set_state(load_state_file(start_state))
    counters, deaths, min_hp = {"state_loads": 0, "ram_writes": 0}, 0, 255
    restore = guard_clean_replay(env, counters)
    try:
        for row in np.asarray(actions, dtype=np.int8):
            env.step(row); ram = env.data.memory.blocks[0x7E0000]
            hp = int(ram[0xF36D]); min_hp = min(min_hp, hp)
            if int(ram[0x10]) == 0x12 or hp <= 0: deaths += 1
        wram, summary = env.data.memory.blocks[0x7E0000], read_ram_summary(env.get_ram())
        summary.update({"dark_world": bool(wram[0xF3CA]), "fire_rod": int(wram[0xF345]),
                        "crystals": int(wram[0xF37A]), "big_key": _u16(wram, 0xF366), "magic": int(wram[0xF36E])})
        if save_final_state is not None: save_state_file(save_final_state, bytes(env.em.get_state()))
    finally:
        restore(); env.close()
    checks = {
        "zero_state_loads": counters["state_loads"] == 0, "zero_ram_writes": counters["ram_writes"] == 0,
        "zero_deaths": deaths == 0, "outdoors": bool(summary["indoors"]) is False,
        "dark_world": bool(summary["dark_world"]) is True, "screen_0x40": int(summary["screen_id"]) == 0x40,
        "has_control": bool(summary["has_control"]) is True,
        "big_key": (int(summary["big_key"]) & SKULL_BIG_KEY_MASK) == SKULL_BIG_KEY_MASK,
        "fire_rod_ge_1": int(summary["fire_rod"]) >= 1,
        "crystal_3": (int(summary["crystals"]) & CRYSTAL_3_MASK) == CRYSTAL_3_MASK, "hp_gt_0": int(summary["hp"]) > 0,
    }
    return {"ok": all(checks.values()), "checks": checks, "frames": int(len(actions)),
            "min_hp": int(min_hp), "deaths": deaths, "counters": counters, "final": summary}


def _run_cli() -> None:
    p = argparse.ArgumentParser(description="Build/run Skull Woods clean NMG legs")
    p.add_argument("--start", type=int, default=None); p.add_argument("--end", type=int, default=len(SKULL_SPECS))
    p.add_argument("--jobs", type=int, default=DEFAULT_JOBS); p.add_argument("--verify", action="store_true")
    p.add_argument("--start-state", type=Path, default=START_STATE); p.add_argument("--out-dir", type=Path, default=RECORDING_DIR)
    p.add_argument("--include-ow58-entry", action="store_true")
    args = p.parse_args()
    out_dir: Path = args.out_dir; out_dir.mkdir(parents=True, exist_ok=True)
    jobs = max(1, min(int(args.jobs), DEFAULT_JOBS))
    include_entry = bool(args.include_ow58_entry)
    if not include_entry and args.start_state.resolve() != START_STATE.resolve():
        env0 = make_alttp_env("NONE")
        try:
            env0.reset(); env0.em.set_state(load_state_file(args.start_state))
            include_entry = int(env0.data.memory.blocks[0x7E0000][0x8A]) == 0x58
        finally:
            env0.close()
    specs: tuple[SkullLegSpec, ...] = (OW58_ENTRY_SPEC, *SKULL_SPECS) if include_entry else SKULL_SPECS
    min_idx = 0 if include_entry else 1
    start_idx, end_idx = (min_idx if args.start is None else int(args.start)), int(args.end)
    if args.verify:
        full_acts = np.concatenate([np.load(out_dir / f"{spec.stem}.npz")["actions"] for spec in specs], axis=0)
        np.savez_compressed(out_dir / "skull_woods_full.npz", actions=full_acts)
        res = verify_skull_woods_replay(full_acts, start_state=args.start_state, save_final_state=out_dir / "skull_woods_done_ow40.state")
        (out_dir / "summary.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print("VERIFY:", json.dumps(res, indent=2), flush=True)
        if not res["ok"]: raise SystemExit(1)
        return
    prog_path = out_dir / "progress.json"
    progress: dict[str, Any] = json.loads(prog_path.read_text(encoding="utf-8")) if prog_path.exists() else {"legs": {}}
    spec_by_idx = {(0 if spec is OW58_ENTRY_SPEC else i + (0 if include_entry else 1)): spec for i, spec in enumerate(specs)}
    prev_state = args.start_state if start_idx <= min_idx else (out_dir / f"{spec_by_idx[start_idx - 1].stem}.state")
    env = make_alttp_env("NONE"); env.reset(); env.em.set_state(load_state_file(prev_state))
    session = ControllerSession(env)
    try:
        for idx in range(start_idx, end_idx + 1):
            spec = spec_by_idx[idx]
            hp0, before = int(session.wram()[0xF36D]), session.frame_count
            print(f"[skull] leg {idx:02d}/{len(SKULL_SPECS)} ({spec.name}) ...", flush=True)
            strat, _ = spec.custom(session, jobs=jobs)
            acts = session.recorded_actions()[before:]
            np.savez_compressed(out_dir / f"{spec.stem}.npz", actions=acts)
            save_state_file(out_dir / f"{spec.stem}.state", bytes(env.em.get_state()))
            sm, wram = read_ram_summary(env.get_ram()), env.data.memory.blocks[0x7E0000]
            rec = {
                "leg": idx, "name": spec.name, "strategy": strat, "frames": int(len(acts)),
                "hp": f"{hp0}->{int(wram[0xF36D])}", "magic": int(wram[0xF36E]),
                "indoors": bool(sm["indoors"]), "room": f"0x{int(sm['room_id']):04X}",
                "screen": f"0x{int(sm['screen_id']):02X}", "xy": [_u16(wram, 0x22), _u16(wram, 0x20)],
                "keys": int(wram[0xF36F]), "big_key": f"0x{_u16(wram, 0xF366):04X}",
                "fire_rod": int(wram[0xF345]), "crystals": f"0x{int(wram[0xF37A]):02X}",
                "bombs": int(wram[0xF343]), "y_item": int(wram[0x0202]),
            }
            progress["legs"][spec.name] = rec
            prog_path.write_text(json.dumps(progress, indent=2) + "\n", encoding="utf-8")
            loc = f"IN {rec['room']}" if rec["indoors"] else f"OW {rec['screen']}"
            print(f"  OK {spec.name}: {strat} {rec['frames']}f hp={rec['hp']} mag={rec['magic']} {loc} "
                  f"xy={tuple(rec['xy'])} k={rec['keys']} bk={rec['big_key']} fr={rec['fire_rod']} cry={rec['crystals']} y={rec['y_item']}", flush=True)
    finally:
        env.close()


__all__ = [
    "CRYSTAL_3_MASK", "DEFAULT_JOBS", "OW58_ENTRY_SPEC", "RECORDING_DIR", "SKULL_BIG_KEY_MASK",
    "SKULL_LEGS", "SKULL_SPECS", "START_STATE",
    "load_state_file", "play_skull_woods", "save_state_file", "verify_skull_woods_replay",
]

if __name__ == "__main__":
    _run_cli()
