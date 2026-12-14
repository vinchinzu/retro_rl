"""Palace of Darkness (Crystal 1 — Hammer + Helmasaur King) Clean route skills.

Clears Palace of Darkness from ``0x004A`` through Big Key (``$F366 & 0x0200``),
Hammer (``$F34B >= 1``), Helmasaur King (``0x005A``), Heart Container, and
Crystal 1 (``$F37A & 0x02``) to Overworld ``0x5E`` strictly via SNES-12 inputs
and read-only WRAM inspection (zero RAM writes, zero state loads in replay).
"""

from __future__ import annotations

import argparse
import gzip
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from alttp.paths import GAME_DIR
from alttp.routes.light_world.tas_runner import MAX_WORKERS, SliceBundle, advance_dialogue, contract_satisfied, load_slice_bundle
from alttp.routes.runtime import ControllerSession, make_alttp_env
from alttp.routes.skills.beam import chord
from alttp.routes.skills.tas_follow import _step, pad_action
from alttp.splice.assemble import guard_clean_replay, read_ram_summary

FMP_DIR, CAL_DIR = GAME_DIR / "tas" / "slices" / "fmp_nmg", GAME_DIR / "tas" / "slices" / "cal_statue_100"
RECORDING_DIR = GAME_DIR / "recordings" / "pod_c6_dev"
START_STATE, DEFAULT_JOBS = RECORDING_DIR / "pod_dev_entry.state", min(12, MAX_WORKERS)
ITEM_BOW, ITEM_BOMBS, ITEM_LAMP, ITEM_HAMMER, ITEM_MIRROR = 1, 4, 11, 12, 20
POD_BIG_KEY_MASK, CRYSTAL_1_MASK = 0x0200, 0x02


class _SessionCompat:
    """Adapter ensuring ``_LegSession`` exposes ``recorded_actions()``."""
    def __init__(self, session: Any) -> None: self._s = session
    def recorded_actions(self) -> np.ndarray:
        fn = getattr(self._s, "recorded_actions", None)
        if callable(fn): return fn()
        acts = getattr(self._s, "actions", ())
        return acts if isinstance(acts, np.ndarray) else (np.zeros((0, 12), dtype=np.int8) if not acts else np.stack(acts, axis=0).astype(np.int8, copy=True))
    def __getattr__(self, name: str) -> Any: return getattr(self._s, name)

def _compat(session: Any) -> Any: return session if hasattr(session, "recorded_actions") else _SessionCompat(session)
def load_state_file(path: Path | str) -> bytes:
    raw = Path(path).read_bytes(); return gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw
def save_state_file(path: Path | str, blob: bytes) -> None:
    out = Path(path); out.parent.mkdir(parents=True, exist_ok=True); out.write_bytes(gzip.compress(blob, compresslevel=6))
def _u16(ram: bytes | bytearray, addr: int) -> int: return int(ram[addr]) | (int(ram[addr + 1]) << 8)
def _xy(ram: bytes | bytearray) -> tuple[int, int]: return _u16(ram, 0x0022), _u16(ram, 0x0020)
def _spr_xy(ram: bytes | bytearray, slot: int) -> tuple[int, int]:
    return int(ram[0x0D10 + slot]) | (int(ram[0x0D30 + slot]) << 8), int(ram[0x0D00 + slot]) | (int(ram[0x0D20 + slot]) << 8)
def _in_room(ram: bytes | bytearray, room_id: int) -> bool:
    return _u16(ram, 0x00A0) == room_id and int(ram[0x0010]) == 0x07 and int(ram[0x0011]) == 0
def _hold(session: Any, text: str, count: int, reason: str = "pod") -> None:
    act = chord(text)
    for _ in range(count): session.step(act, reason=reason)


def _equip_menu_item(session: Any, item_id: int, reason: str = "pod_menu") -> None:
    """Open Start menu safely (verifying ``0E/01`` opened), select ``item_id``, close."""
    if int(session.wram()[0x0202]) == item_id: return
    opened = False
    for _ in range(5):
        for k in range(45):
            w = session.wram()
            if int(w[0x0010]) == 0x0E and int(w[0x0011]) == 2: session.step(chord("A" if k % 4 == 0 else "-"), reason=reason); continue
            if int(w[0x0010]) in (0x07, 0x09) and int(w[0x0011]) == 0 and int(w[0x005D]) == 0: break
            session.step(chord("-"), reason=reason)
        _hold(session, "ST", 2, reason)
        for _ in range(42):
            session.step(chord("-"), reason=reason)
            if int(session.wram()[0x0010]) == 0x0E and int(session.wram()[0x0011]) == 1:
                opened = True; break
        if opened: break
    if not opened: raise RuntimeError(f"Start menu refused to open (doorway={int(session.wram()[0x006C])}, st={int(session.wram()[0x005D])})")
    for _ in range(20):
        if int(session.wram()[0x0202]) == item_id: break
        _hold(session, "R", 2, reason); _hold(session, "-", 6, reason)
    _hold(session, "ST", 2, reason)
    for _ in range(55):
        session.step(chord("-"), reason=reason)
        if int(session.wram()[0x0010]) in (0x07, 0x09) and int(session.wram()[0x0011]) == 0: break

def _use_mirror_to_entrance(session: Any, reason: str = "pod_mirror") -> None:
    _equip_menu_item(session, ITEM_MIRROR, reason=f"{reason}_equip")
    for attempt in range(3):
        _hold(session, "Y", 3, reason)
        for k in range(200):
            ram = session.wram(); mode, sub, hp = int(ram[0x0010]), int(ram[0x0011]), int(ram[0xF36D])
            if mode == 0x12 or hp <= 0: raise RuntimeError("Link died during Magic Mirror warp")
            if _in_room(ram, 0x004A) and abs(_u16(ram, 0x0022) - 5368) <= 32: return
            session.step(chord("A") if (mode == 0x0E and sub == 2 and k % 4 == 0) else chord("-"), reason=reason)
        if attempt == 2: raise TimeoutError(f"Mirror warp timed out: room=0x{_u16(session.wram(), 0x00A0):04X}")

def _dismiss_text(session: Any, tick: int, reason: str) -> bool:
    ram = session.wram()
    if int(ram[0x0010]) == 0x0E and int(ram[0x0011]) == 2:
        session.step(chord("A") if tick % 4 == 0 else chord("-"), reason=reason); return True
    return False

def _walk_to(session: Any, tx: int, ty: int, *, tol: int = 3, reason: str = "pod_walk") -> bool:
    lx, ly = _xy(session.wram()); dx, dy = tx - lx, ty - ly
    if abs(dx) <= tol and abs(dy) <= tol: return True
    mx, my = ("R" if dx > tol else ("L" if dx < -tol else "")), ("D" if dy > tol else ("U" if dy < -tol else ""))
    session.step(chord("+".join(x for x in (my, mx) if x) or "-"), reason=reason); return False


def _try_direct_skip_menu(env: Any, start_blob: bytes, bundle: SliceBundle, *, max_frames: int = 1200) -> np.ndarray | None:
    rows = [r for r in bundle.rows if not (int(r["mode"]) == 0x0E and int(r.get("sub", 0)) == 1)]
    pads = [np.asarray(r["pad"], dtype=np.int8) for r in rows]
    modes, subs = [int(r["mode"]) for r in rows], [int(r.get("sub", 0)) for r in rows]
    idle, tap_a, tap_b, min_exit = chord("-"), chord("A"), chord("B"), max(0, len(rows) - 100)
    for shift in (0, 4, 8, 14, 22, 32, -1, 1, -2, 2):
        env.em.set_state(start_blob)
        used: list[np.ndarray] = []
        idx = max(0, -shift) if shift < 0 else 0
        for _ in range(max(0, shift)):
            _step(env, idle); used.append(idle)
        ok, in_txt, tick = True, False, 0
        while len(used) < max_frames:
            ram = env.data.memory.blocks[0x7E0000]
            mode, sub, hp = int(ram[0x0010]), int(ram[0x0011]), int(ram[0xF36D])
            if mode == 0x12 or hp <= 0:
                ok = False; break
            if idx >= min_exit and contract_satisfied(ram, bundle.contract):
                return np.stack(used) if used else np.zeros((0, 12), dtype=np.int8)
            if mode == 0x0E and sub == 2:
                in_txt = True
                act = tap_a if tick % 4 == 0 else (tap_b if tick % 4 == 2 else idle)
                tick += 1; _step(env, act); used.append(act); continue
            if in_txt:
                in_txt, tick = False, 0
                while idx < len(rows) and modes[idx] == 0x0E and subs[idx] == 2: idx += 1
            if idx < len(rows) and modes[idx] == 0x0E and subs[idx] == 2 and mode != 0x0E:
                _step(env, idle); used.append(idle); continue
            if idx >= len(pads): break
            _step(env, pads[idx]); used.append(pads[idx]); idx += 1
        if ok:
            for k in range(360):
                ram = env.data.memory.blocks[0x7E0000]
                mode, sub, hp = int(ram[0x0010]), int(ram[0x0011]), int(ram[0xF36D])
                if mode == 0x12 or hp <= 0: break
                if contract_satisfied(ram, bundle.contract): return np.stack(used)
                act = (tap_a if k % 4 == 0 else idle) if (mode == 0x0E and sub == 2) else (pad_action(bundle.tas_leg.tail[k]) if k < len(bundle.tas_leg.tail) else idle)
                _step(env, act); used.append(act)
    return None


def _play_direct_slice(session: Any, slice_path: Path, *, pre_equip: int | None = None, step_up_door: bool = False) -> str:
    s = _compat(session)
    if step_up_door:
        _hold(s, "U", 10, f"{slice_path.stem}_door")
    if pre_equip is not None:
        _equip_menu_item(s, pre_equip, reason=f"{slice_path.stem}_equip")
    bundle = load_slice_bundle(slice_path)
    blob = s.save_state()
    acts = _try_direct_skip_menu(s.env, blob, bundle, max_frames=max(900, len(bundle.rows) + 500))
    if acts is None:
        s.load_state(blob)
        raise TimeoutError(f"direct_skip_menu failed on {slice_path.name}")
    s.load_state(blob)
    s.step_actions(acts, reason=f"{slice_path.stem}_direct")
    return "direct_skip_menu"


def _play_02_09_key1_mirror(session: Any) -> str:
    s = _compat(session)
    for r in load_slice_bundle(FMP_DIR / "145_in_dw_r0009.json").rows[:145]:
        s.step(r["pad"], reason="02_switch")
    for step in range(260):
        if int(s.wram()[0xF36F]) >= 1: break
        if _dismiss_text(s, step, "02_txt"): continue
        if _walk_to(s, 4794, 184, tol=1, reason="02_chest"):
            _hold(s, "U", 3, "02_u"); _hold(s, "A", 4, "02_open")
    if int(s.wram()[0xF36F]) < 1:
        raise RuntimeError("Failed to collect Key #1 in 0x0009")
    advance_dialogue(s, max_frames=240, wait_for_text=40, reason="02_dlg")
    _hold(s, "-", 10, "02_idle"); _use_mirror_to_entrance(s, reason="02_mirror")
    return "scripted_09_key1"


def _play_07_3a_bomb_to_0a(session: Any) -> str:
    s = _compat(session)
    for wx, wy in ((5368, 1872), (5326, 1872), (5284, 1848), (5248, 1848), (5244, 1712)):
        for step in range(420):
            if _dismiss_text(s, step, "07_txt"): continue
            if int(s.wram()[0x0011]) != 0: s.step(chord("-"), reason="07_anim"); continue
            if _walk_to(s, wx, wy, tol=1, reason="07_walk"): break
    for k in range(400):
        if not _dismiss_text(s, k, "07_txt") and int(s.wram()[0x005D]) == 0: break
    _hold(s, "Y", 4, "07_bomb")
    for k in range(800):
        w = s.wram()
        if _dismiss_text(s, k, "07_fuse_txt"): continue
        if k > 20 and not any(w[0x0C4A + a] == 0x07 for a in range(10)): break
        s.step(chord("D") if _xy(w)[1] < 1765 else chord("-"), reason="07_fuse")
    _hold(s, "-", 30, "07_blast")
    for step in range(420):
        w = s.wram()
        if _in_room(w, 0x000A): return "scripted_3a_bomb_drop"
        if _dismiss_text(s, step, "07_txt"): continue
        if int(w[0x0011]) != 0: s.step(chord("-"), reason="07_fall")
        else:
            lx, _ = _xy(w)
            s.step(chord("U+R" if lx < 5242 else ("U+L" if lx > 5246 else "U")), reason="07_hole")
    raise TimeoutError("Failed to drop into 0x000A from 0x003A")


def _grab_pot_arrows(session: Any, ax: int, ay: int, face: str, step_dir: str, delta: int = 5) -> None:
    """Walk beside a fixed arrow pot, lift/throw it, and step onto the drop."""
    a0 = int(session.wram()[0xF377])
    for _ in range(180):
        if _walk_to(session, ax, ay, tol=1, reason="pod_apot"): break
    _hold(session, face, 4, "pod_apot"); _hold(session, "A", 4, "pod_apot")
    _hold(session, "-", 26, "pod_apot"); _hold(session, "A", 4, "pod_apot"); _hold(session, "-", 10, "pod_apot")
    for _ in range(36):
        if int(session.wram()[0xF377]) >= a0 + delta: break
        session.step(chord(step_dir), reason="pod_apot")


def _play_08_0a_to_3a_bk(session: Any) -> str:
    s = _compat(session)
    if int(s.wram()[0xF377]) < 7:
        _grab_pot_arrows(s, 5248, 265, "D", "D")
    for _ in range(520):
        w = s.wram()
        if _in_room(w, 0x003A): return "scripted_0a_to_3a_bk"
        if int(w[0x0011]) != 0: s.step(chord("-"), reason="08_anim"); continue
        lx, ly = _xy(w)
        s.step(chord("U") if (lx < 5364 and ly > 52) else (chord("R") if lx < 5366 else (chord("L") if lx > 5370 else chord("U"))), reason="08_nav")
    raise TimeoutError("Failed to reach 0x003A Big Key balcony from 0x000A")


def _play_09_3a_bigkey_mirror(session: Any) -> str:
    s = _compat(session)
    for _ in range(120):
        if _walk_to(s, 5368, 1626, tol=1, reason="09_bk_walk"): break
    _equip_menu_item(s, ITEM_MIRROR, reason="09_mirror_eq")
    for wx, wy in ((5385, 1626), (5385, 1690), (5376, 1690)):
        for _ in range(120):
            if _walk_to(s, wx, wy, tol=1, reason="09_bk_walk"): break
    for _ in range(40):
        if _u16(s.wram(), 0xF366) & POD_BIG_KEY_MASK: break
        _hold(s, "U", 2, "09_u"); _hold(s, "A", 4, "09_open")
    if not (_u16(s.wram(), 0xF366) & POD_BIG_KEY_MASK):
        raise RuntimeError(f"Failed to collect PoD Big Key in 0x003A (xy={_xy(s.wram())})")
    advance_dialogue(s, max_frames=300, wait_for_text=80, reason="09_dlg")
    _hold(s, "-", 15, "09_idle"); _use_mirror_to_entrance(s, reason="09_mirror")
    return "scripted_3a_bigkey"


def _play_13_1a_hammer_mirror(session: Any) -> str:
    s = _compat(session)
    for r in load_slice_bundle(FMP_DIR / "156_in_dw_r001a.json").rows[:76]: s.step(r["pad"], reason="13_skulls")
    _hold(s, "A", 3, "13_throw"); _hold(s, "-", 10, "13_wait")
    for step in range(260):
        w = s.wram(); lx, ly = _xy(w)
        if ly <= 828: break
        if w[0x0DD0 + 5] == 9 and 0 <= ly - _spr_xy(w, 5)[1] <= 34 and abs(_spr_xy(w, 5)[0] - lx) <= 22:
            s.step(chord("U+B") if step % 8 < 2 else chord("-"), reason="13_helma"); continue
        tx = 5232 if ly > 884 else 5241
        s.step(chord("U+R") if lx < tx - 1 else (chord("U+L") if lx > tx + 1 else chord("U")), reason="13_up")
    for _ in range(40):
        if _walk_to(s, 5240, 827, tol=0, reason="13_pos"): break
    _hold(s, "U", 2, "13_u"); _hold(s, "Y", 3, "13_bomb")
    w = s.wram()
    by = next(w[0x0BFA + a] | (w[0x0C0E + a] << 8) for a in range(10) if w[0x0C4A + a] == 0x07)
    for _ in range(45):
        if _walk_to(s, 5238, by - 20, tol=0, reason="13_stand"): break
    for _ in range(195):
        lx, _ = _xy(s.wram())
        s.step(chord("U") if lx <= 5192 else chord("-"), reason="13_fly")
        if lx <= 5186 and int(s.wram()[0x005D]) == 0: break
    _hold(s, "U", 15, "13_land")
    for _ in range(120):
        if int(s.wram()[0xF34B]) >= 1: break
        if _walk_to(s, 5178, 777, tol=2, reason="13_chest"):
            _hold(s, "U", 2, "13_uc"); _hold(s, "A", 4, "13_open")
    if int(s.wram()[0xF34B]) < 1:
        raise RuntimeError(f"Failed to collect Hammer in 0x001A (xy={_xy(s.wram())})")
    advance_dialogue(s, max_frames=320, wait_for_text=80, reason="13_dlg")
    _hold(s, "-", 15, "13_idle"); _use_mirror_to_entrance(s, reason="13_mirror")
    return "scripted_1a_hammer_bombjump"


def _play_14_east_key_and_fairies_mirror(session: Any) -> str:
    s = _compat(session)
    _hold(s, "U", 10, "14_door"); _equip_menu_item(s, ITEM_HAMMER, reason="14_ham")
    # 1. 0x004A right switch -> 0x0009 east (0-damage lane x=5472) -> teleporter -> 0x004B
    for _ in range(900):
        w = s.wram()
        if _in_room(w, 0x0009): break
        if int(w[0x0011]) != 0: s.step(chord("-"), reason="14_4a"); continue
        lx, ly = _xy(w)
        if ly > 2433: act = "U"
        elif lx < 5489 and ly > 2400: act = "R"
        elif ly > 2245: act = "R" if lx < 5495 else ("L" if lx > 5497 else "U")
        elif ly > 2220: act = "L" if lx > 5472 else "U"
        elif ly > 2110: act = "U"
        else: act = "U+R" if lx < 5496 else "U"
        s.step(chord(act), reason="14_4a")
    for _ in range(320):
        w = s.wram()
        if _in_room(w, 0x004B): break
        if int(w[0x0011]) != 0: s.step(chord("-"), reason="14_09"); continue
        lx, ly = _xy(w)
        s.step(chord("D") if ly < 123 else (chord("L") if lx > 4963 else chord("-")), reason="14_09")
    # 2. 0x004B: 217[:300] -> Hammer Baris -> Bow + 217[395:] -> 0x003B
    b217 = load_slice_bundle(CAL_DIR / "217_in_dw_r004b.json")
    idx, tick = 0, 0
    while idx < 300:
        if _dismiss_text(s, tick, "14_4b"): tick += 1; continue
        s.step(b217.rows[idx]["pad"], reason="14_4b"); idx += 1
    for step in range(600):
        w = s.wram(); lx, ly = _xy(w)
        if lx <= 5760: break
        near = any(w[0x0DD0+k] == 9 and w[0x0E20+k] == 0x24 and 0 <= lx - _spr_xy(w, k)[0] <= 32 and abs(_spr_xy(w, k)[1] - ly) < 28 for k in range(16))
        s.step(chord("L+Y") if (near and step % 18 < 2) else (chord("U+L") if ly > 2434 else chord("L")), reason="14_4b")
    for _ in range(25):
        if _walk_to(s, 5760, 2423, tol=0, reason="14_4b"): break
    _equip_menu_item(s, ITEM_BOW, reason="14_bow"); _hold(s, "A", 8, "14_dash")
    for r in b217.rows[395:]:
        if _in_room(s.wram(), 0x003B): break
        s.step(r["pad"], reason="14_4b_t")
    for _ in range(120):
        if _in_room(s.wram(), 0x003B): break
        s.step(chord("U"), reason="14_4b_x")
    # 3. 0x003B -> 0x002B: Hammer Baris + pause only when Spike Block is physically in bridge center
    _hold(s, "U", 14, "14_3b"); _equip_menu_item(s, ITEM_HAMMER, reason="14_3b_h")
    for step in range(1200):
        w = s.wram()
        if _in_room(w, 0x002B): break
        if int(w[0x0011]) != 0: s.step(chord("-"), reason="14_3b"); continue
        lx, ly = _xy(w)
        bari = any(w[0x0DD0+k] == 9 and w[0x0E20+k] in (0x23, 0x24) and -4 <= ly - _spr_xy(w, k)[1] <= 22 and abs(_spr_xy(w, k)[0] - lx) <= 18 for k in range(16))
        spike = any(w[0x0DD0+k] == 9 and w[0x0E20+k] == 0x8A and 2 <= ly - _spr_xy(w, k)[1] <= 24 and abs(_spr_xy(w, k)[0] - 5752) < 42 for k in range(16))
        if bari and step % 22 < 2: s.step(chord("U+Y"), reason="14_3b")
        elif spike: s.step(chord("-"), reason="14_3b")
        else: s.step(chord("U+R") if lx < 5752 else (chord("U+L") if lx > 5756 else chord("U")), reason="14_3b")
    if not _in_room(s.wram(), 0x002B): raise RuntimeError(f"Failed to reach 0x002B from 0x003B (xy={_xy(s.wram())})")
    # 4. 0x002B: bomb east Fairies (56/56 HP), bomb west wall -> 0x002A key -> Mirror
    _hold(s, "U", 18, "14_2b")
    for step in range(200):
        w = s.wram(); lx, ly = _xy(w)
        if lx >= 5828 and abs(ly - 1400) <= 4: break
        bari = any(w[0x0DD0+k] == 9 and w[0x0E20+k] == 0x23 and abs(_spr_xy(w, k)[0] - lx) <= 30 and abs(_spr_xy(w, k)[1] - ly) <= 30 for k in range(16))
        if bari and step % 18 < 2: act = "U+Y"
        elif lx < 5828: act = "R"
        elif ly > 1402: act = "U"
        elif ly < 1398: act = "D"
        else: act = "R"
        s.step(chord(act), reason="14_2b")
    _equip_menu_item(s, ITEM_BOMBS, reason="14_b")
    _hold(s, "R", 2, "14_eb"); _hold(s, "Y", 2, "14_eb"); _hold(s, "D", 25, "14_eb"); _hold(s, "-", 200, "14_eb")
    for _ in range(360):
        w = s.wram()
        if int(w[0xF36D]) >= int(w[0xF36C]): break
        if int(w[0x0011]) != 0: s.step(chord("-"), reason="14_f"); continue
        lx, ly = _xy(w)
        if lx < 5940: s.step(chord("U" if ly > 1402 else ("D" if ly < 1398 else "R")), reason="14_f")
        else:
            fx, fy = next((_spr_xy(w, k) for k in range(16) if w[0x0DD0+k] == 9 and w[0x0E20+k] == 0xE3), (6000, 1416))
            _walk_to(s, fx, fy, tol=1, reason="14_f")
    if int(s.wram()[0xF377]) < 12:
        for _ in range(220):
            w = s.wram(); lx, ly = _xy(w)
            if lx <= 5820 and int(w[0x0011]) == 0: break
            if int(w[0x0011]) != 0: s.step(chord("-"), reason="14_w"); continue
            s.step(chord("U" if ly > 1402 else ("D" if ly < 1398 else "L")), reason="14_w")
        _grab_pot_arrows(s, 5800, 1400, "U", "U")
        _grab_pot_arrows(s, 5800, 1384, "U", "U")
    for _ in range(520):
        w = s.wram(); lx, ly = _xy(w)
        if lx <= 5676 and abs(ly - 1400) <= 4 and int(w[0x005D]) == 0: break
        if int(w[0x0011]) != 0: s.step(chord("-"), reason="14_w"); continue
        act = ("D" if ly < 1456 else "L") if (5684 < lx <= 5830) else ("U" if ly > 1402 else ("D" if ly < 1398 else "L"))
        s.step(chord(act), reason="14_w")
    b0 = int(s.wram()[0xF343])
    for _ in range(5):
        if int(s.wram()[0xF343]) < b0: break
        _hold(s, "L", 3, "14_wb"); _hold(s, "Y", 4, "14_wb"); _hold(s, "-", 6, "14_wb")
    _hold(s, "D", 25, "14_wb")
    for k in range(250):
        w = s.wram()
        if k > 20 and not any(w[0x0C4A + a] == 0x07 for a in range(10)): break
        s.step(chord("-"), reason="14_wb")
    _hold(s, "-", 20, "14_wb"); _equip_menu_item(s, ITEM_MIRROR, reason="14_m")
    for _ in range(240):
        w = s.wram()
        if _in_room(w, 0x002A): break
        if int(w[0x0011]) != 0: s.step(chord("-"), reason="14_2a"); continue
        _, ly = _xy(w)
        s.step(chord("U" if ly > 1402 else ("D" if ly < 1398 else "L")), reason="14_2a")
    if not _in_room(s.wram(), 0x002A): raise RuntimeError(f"Failed to enter 0x002A from 0x002B (xy={_xy(s.wram())})")
    for step in range(100):
        if int(s.wram()[0xF36F]) >= 1: break
        if _dismiss_text(s, step, "14_2a"): continue
        lx, ly = _xy(s.wram())
        s.step(chord("U" if ly > 1392 else ("L" if lx > 5576 else ("R" if lx < 5572 else ("A" if step % 4 == 0 else "U")))), reason="14_c")
    if int(s.wram()[0xF36F]) < 1: raise RuntimeError("Failed to collect east Small Key in 0x002A")
    advance_dialogue(s, max_frames=240, wait_for_text=40, reason="14_dlg")
    _hold(s, "-", 12, "14_idle"); _use_mirror_to_entrance(s, reason="14_mirror")
    return "scripted_east_key_fairies"


def _play_17_2a_switch_to_2b(session: Any) -> str:
    s = _compat(session)
    for step in range(550):
        if _dismiss_text(s, step, "17_txt"): continue
        lx, ly = _xy(s.wram())
        if ly <= 1378 and lx >= 5502: break
        s.step(chord(("U+R" if lx < 5504 else "U") if ly > 1378 else "R"), reason="17_bridge")
    _hold(s, "L", 4, "17_l"); _hold(s, "Y", 3, "17_shot"); _hold(s, "-", 45, "17_wait")
    for step in range(420):
        w = s.wram()
        if _in_room(w, 0x002B): return "scripted_2a_switch"
        if _dismiss_text(s, step, "17_txt"): continue
        if int(w[0x0011]) != 0: s.step(chord("-"), reason="17_anim"); continue
        lx, ly = _xy(w)
        act = ("U+R" if lx < 5502 else ("U+L" if lx > 5506 else "U")) if ly > 1274 else ("D" if ly < 1270 else "R")
        s.step(chord(act), reason="17_exit")
    raise TimeoutError("Failed to exit 0x002A -> 0x002B")


def _play_19_1b_mimics_eye_to_0b(session: Any) -> str:
    s = _compat(session)
    for r in load_slice_bundle(FMP_DIR / "162_in_dw_r001b.json").rows[:1530]:
        if int(r["mode"]) == 0x0E and int(r.get("sub", 0)) == 1: continue
        s.step(r["pad"], reason="19_tas")
    if _xy(s.wram())[0] < 5880:
        # Fallback if Mimic bumped Link before Eye Statue: walk to (5912, 685), shoot Eye Statue U, wait for wall, walk U to y=577!
        for wx, wy in ((5752, 685), (5912, 685)):
            for _ in range(300):
                if _walk_to(s, wx, wy, tol=2, reason="19_eye_walk"): break
        _hold(s, "U", 3, "19_u"); _hold(s, "Y", 3, "19_shoot"); _hold(s, "-", 200, "19_wall")
        for _ in range(200):
            if _walk_to(s, 5912, 577, tol=2, reason="19_pass"): break
    _equip_menu_item(s, ITEM_HAMMER, reason="19_ham")
    for _ in range(450):
        w = s.wram()
        if _in_room(w, 0x000B): return "scripted_1b_eye_stairs"
        if int(w[0x0011]) != 0: s.step(chord("-"), reason="19_anim"); continue
        lx, ly = _xy(w)
        s.step(chord(("U" if ly > 578 else "R") if lx < 6031 else ("L" if lx > 6033 else "D")), reason="19_exit")
    raise TimeoutError("Failed to descend 0x001B -> 0x000B")


def _play_20_0b_basement_to_6a(session: Any) -> str:
    s = _compat(session)
    b234 = load_slice_bundle(CAL_DIR / "234_in_dw_r000b.json")
    for r in b234.rows[1:240]:
        if int(r["mode"]) == 0x0E and int(r.get("sub", 0)) == 1: continue
        s.step(r["pad"], reason="20_unlock")
    for _ in range(180):
        w = s.wram()
        if _u16(w, 0x0022) <= 5848 and int(w[0x0011]) == 0: break
        s.step(chord("-" if int(w[0x0011]) != 0 else "L"), reason="20_door")
    start_i = next(i for i, r in enumerate(b234.rows) if i >= 240 and int(r["x"]) <= 5848 and int(r.get("sub", 0)) == 0)

    def live_turtles() -> list[tuple[int, int, int]]:
        w = s.wram()
        return [(k, *_spr_xy(w, k)) for k in range(16) if w[0x0DD0+k] == 9 and w[0x0E20+k] == 0x8E and 5640 <= _spr_xy(w, k)[0] <= 5860 and 260 <= _spr_xy(w, k)[1] <= 510]

    blob = s.save_state()
    best_key, best_cfg = (-999, -999, -999), (0, 920)
    for sh, end_i in ((0, 920), (-1, 1145), (4, 1145), (2, 1145)):
        s.env.em.set_state(blob)
        for _ in range(max(0, sh)): _step(s.env, chord("-"))
        for r in b234.rows[start_i + max(0, -sh):end_i]: _step(s.env, r["pad"])
        w = s.env.data.memory.blocks[0x7E0000]
        hp = int(w[0xF36D])
        if int(w[0x0010]) == 0x12 or hp <= 0: continue
        ts_n = sum(1 for k in range(16) if w[0x0DD0+k] == 9 and w[0x0E20+k] == 0x8E and 5640 <= _spr_xy(w, k)[0] <= 5860 and 260 <= _spr_xy(w, k)[1] <= 510)
        key = (1 if hp >= 32 else 0, -ts_n, hp)
        if key > best_key: best_key, best_cfg = key, (sh, end_i)
    s.load_state(blob)
    sh, end_i = best_cfg
    if sh > 0: _hold(s, "-", sh, "20_sh")
    for r in b234.rows[start_i + max(0, -sh):end_i]: s.step(r["pad"], reason="20_mid")

    def move_safe(tx: int, ty: int, tol: int, steps: int) -> None:
        for _ in range(steps):
            lx, ly = _xy(s.wram())
            if abs(tx - lx) + abs(ty - ly) <= tol: break
            if (ly > 380 and ty < 355) or (ly < 355 and ty > 380):
                if lx > 5768: s.step(chord("L"), reason="20_pil"); continue
                if lx < 5736: s.step(chord("R"), reason="20_pil"); continue
            _walk_to(s, tx, ty, tol=5, reason="20_nav")

    for _ in range(14):
        ts = live_turtles()
        if not ts: break
        lx, ly = _xy(s.wram())
        k_tgt, tx, ty = min(ts, key=lambda t: abs(t[1] - lx) + abs(t[2] - ly))
        move_safe(tx, ty, 40, 90); _hold(s, "Y", 3, "20_flip"); _hold(s, "-", 22, "20_fw")
        for _ in range(4):
            w = s.wram()
            if w[0x0DD0+k_tgt] != 9: break
            move_safe(*_spr_xy(w, k_tgt), 20, 45)
            w = s.wram()
            if w[0x0DD0+k_tgt] != 9: break
            lx, ly = _xy(w); tx, ty = _spr_xy(w, k_tgt); dx, dy = tx - lx, ty - ly
            s.step(chord(("R" if dx > 0 else "L") if abs(dx) >= abs(dy) else ("D" if dy > 0 else "U")), reason="20_f")
            _hold(s, "B", 2, "20_b"); _hold(s, "-", 14, "20_bw")
    _hold(s, "-", 90, "20_shut"); move_safe(5752, 424, 10, 120); move_safe(5832, 424, 10, 120); move_safe(5832, 376, 8, 90)
    for _ in range(260):
        w = s.wram(); lx, ly = _xy(w)
        if lx >= 5912 and int(w[0x0011]) == 0: break
        s.step(chord("-" if int(w[0x0011]) != 0 else ("D" if ly < 374 else ("U" if ly > 378 else "R"))), reason="20_ed")
    tail_i = next(i for i, r in enumerate(b234.rows) if i >= 1020 and int(r["x"]) >= 5912 and int(r.get("sub", 0)) == 0)
    for r in b234.rows[tail_i:]:
        if _in_room(s.wram(), 0x006A): return "scripted_0b_turtles"
        s.step(r["pad"], reason="20_tail")
    for _ in range(120):
        if _in_room(s.wram(), 0x006A): return "scripted_0b_turtles"
        s.step(chord("-"), reason="20_tp")
    raise TimeoutError("Failed to teleport 0x000B -> 0x006A")


def _play_22_5a_helmasaur_to_ow5e(session: Any) -> str:
    s = _compat(session)
    max_hp0 = int(s.wram()[0xF36C])
    _hold(s, "U", 10, "22_in")
    last_swing, bow_eq = -100, False
    for step in range(9500):
        w = s.wram()
        mode, sub, hp = int(w[0x0010]), int(w[0x0011]), int(w[0xF36D])
        if mode == 0x12 or hp <= 0: raise RuntimeError(f"Link died in Helmasaur King fight at step={step}")
        if w[0x001B] == 0 and bool(w[0xF3CA]) and w[0x008A] == 0x5E and mode == 0x09 and sub == 0 and (w[0xF37A] & CRYSTAL_1_MASK):
            return "scripted_helmasaur_hammer_bow"
        if mode == 0x0E and sub == 2: s.step(chord("A" if step % 4 == 0 else "-"), reason="22_dlg"); continue
        if mode != 0x07 or sub != 0: s.step(chord("A" if step % 8 == 0 else "-"), reason="22_cs"); continue
        lx, ly = _xy(w)
        boss = (*_spr_xy(w, 0), int(w[0x0E50])) if (w[0x0DD0] == 9 and w[0x0E20] == 0x92) else None
        heart, hazards = None, []
        for k in range(1, 16):
            if w[0x0DD0+k] == 9:
                sid, (sx, sy) = int(w[0x0E20+k]), _spr_xy(w, k)
                if sid == 0xEA: heart = (sx, sy)
                else: hazards.append((sid, sx, sy - int(w[0x0F70 + k])))
        crystal = next(((w[0x0C04+a]|(w[0x0C18+a]<<8), w[0x0BFA+a]|(w[0x0C0E+a]<<8)) for a in range(10) if w[0x0C4A+a] == 0x29), None)
        if boss is not None:
            bx, by, bhp = boss
            if bhp <= 31 and not bow_eq and int(w[0xF377]) >= 4:
                _equip_menu_item(s, ITEM_BOW, reason="22_bow"); bow_eq = True; continue
            if bow_eq and int(w[0xF377]) > 0:
                tx, ty = max(5416, min(5560, bx)), 2998
                danger = [(sid, hx, hy) for sid, hx, hy in hazards if abs(hx - lx) < 30 and abs(hy - ly) < 34]
                if danger: tx = (max(5416, lx - 48) if (danger[0][1] >= lx or lx >= 5536) and lx > 5436 else min(5560, lx + 48))
                if abs(bx - lx) <= 10 and ly - by >= 38 and step - last_swing >= 22 and not danger:
                    s.step(chord("U"), reason="22_a"); _hold(s, "U+Y", 2, "22_ar"); last_swing = step; continue
                _walk_to(s, tx, ty, tol=3, reason="22_bp")
            else:
                tx, ty = max(5416, min(5560, bx)), min(2998, by + 37)
                for sid, hx, hy in hazards:
                    if sid == 0x70 and abs(hx - lx) < 28 and abs(hy - ly) < 32:
                        tx, ty = (max(5416, lx - 36) if hx >= lx else min(5560, lx + 36)), min(2998, max(by + 44, ly)); break
                dy_b = ly - by
                if abs(bx - lx) <= 10 and 33 <= dy_b <= 42 and step - last_swing >= 28 and not any(sid == 0x70 and abs(hx - lx) < 26 and abs(hy - ly) < 28 for sid, hx, hy in hazards):
                    atk = "U+B" if (bhp <= 31 and bow_eq) else "U+Y"
                    s.step(chord("U"), reason="22_a"); _hold(s, atk, 2, "22_hm"); last_swing = step; continue
                if dy_b < 35 and ly < 2998:
                    mx = "R" if tx - lx > 4 else ("L" if tx - lx < -4 else "")
                    s.step(chord("D+" + mx if mx else "D"), reason="22_bk")
                else: _walk_to(s, tx, ty, tol=2, reason="22_hp")
        elif heart is not None: _walk_to(s, heart[0], heart[1], tol=3, reason="22_ht")
        elif crystal is not None and int(w[0xF36C]) > max_hp0:
            if _walk_to(s, crystal[0], crystal[1], tol=2, reason="22_cr"):
                s.step(chord("A" if step % 4 == 0 else "-"), reason="22_ct")
        else: s.step(chord("A" if (w[0xF37A] & CRYSTAL_1_MASK) and step % 4 == 0 else "-"), reason="22_w")
    raise TimeoutError("Helmasaur King / Crystal 1 sequence timed out")


@dataclass(frozen=True)
class PodLegSpec:
    name: str; stem: str; runner: Callable[[Any], str]

def _direct(slice_path: Path, *, pre_equip: int | None = None, step_up_door: bool = False) -> Callable[[Any], str]:
    return lambda s: _play_direct_slice(s, slice_path, pre_equip=pre_equip, step_up_door=step_up_door)

POD_SPECS: tuple[PodLegSpec, ...] = (
    PodLegSpec("01_4a_to_09", "144_in_dw_r004a", _direct(FMP_DIR / "144_in_dw_r004a.json", pre_equip=ITEM_MIRROR)),
    PodLegSpec("02_09_key1_mirror", "145_in_dw_r0009", _play_02_09_key1_mirror),
    PodLegSpec("03_4a_to_3a", "146_in_dw_r004a", _direct(FMP_DIR / "146_in_dw_r004a.json")),
    PodLegSpec("04_3a_to_0a", "147_in_dw_r003a", _direct(FMP_DIR / "147_in_dw_r003a.json")),
    PodLegSpec("05_0a_key2_mirror", "148_in_dw_r000a", _direct(FMP_DIR / "148_in_dw_r000a.json")),
    PodLegSpec("06_4a_to_3a", "149_in_dw_r004a", _direct(FMP_DIR / "149_in_dw_r004a.json", pre_equip=ITEM_BOMBS)),
    PodLegSpec("07_3a_bomb_to_0a", "150_in_dw_r003a", _play_07_3a_bomb_to_0a),
    PodLegSpec("08_0a_to_3a_bk", "151_in_dw_r000a", _play_08_0a_to_3a_bk),
    PodLegSpec("09_3a_bigkey_mirror", "152_in_dw_r003a", _play_09_3a_bigkey_mirror),
    PodLegSpec("10_4a_to_3a", "153_in_dw_r004a", _direct(FMP_DIR / "153_in_dw_r004a.json", pre_equip=ITEM_BOMBS, step_up_door=True)),
    PodLegSpec("11_3a_to_2a", "154_in_dw_r003a", _direct(FMP_DIR / "154_in_dw_r003a.json")),
    PodLegSpec("12_2a_key_to_1a", "155_in_dw_r002a", _direct(FMP_DIR / "155_in_dw_r002a.json")),
    PodLegSpec("13_1a_hammer_mirror", "156_hammer_mirror", _play_13_1a_hammer_mirror),
    PodLegSpec("14_east_key_fairies", "157_east_key_mirror", _play_14_east_key_and_fairies_mirror),
    PodLegSpec("15_4a_to_3a", "158_in_dw_r004a", _direct(FMP_DIR / "158_in_dw_r004a.json", pre_equip=ITEM_BOW, step_up_door=True)),
    PodLegSpec("16_3a_to_2a", "159_in_dw_r003a", _direct(FMP_DIR / "159_in_dw_r003a.json")),
    PodLegSpec("17_2a_switch_to_2b", "160_in_dw_r002a", _play_17_2a_switch_to_2b),
    PodLegSpec("18_2b_to_1b", "161_in_dw_r002b", _direct(FMP_DIR / "161_in_dw_r002b.json")),
    PodLegSpec("19_1b_mimics_eye_to_0b", "162_in_dw_r001b", _play_19_1b_mimics_eye_to_0b),
    PodLegSpec("20_0b_basement_to_6a", "234_in_dw_r000b", _play_20_0b_basement_to_6a),
    PodLegSpec("21_6a_pegs_to_5a", "235_in_dw_r006a", _direct(CAL_DIR / "235_in_dw_r006a.json")),
    PodLegSpec("22_5a_helmasaur_to_ow5e", "236_in_dw_r005a", _play_22_5a_helmasaur_to_ow5e),
)

def _make_leg_fn(spec: PodLegSpec) -> Callable[[Any], None]:
    def _fn(session: Any, *, jobs: int = DEFAULT_JOBS) -> None:
        del jobs; spec.runner(session)
    _fn.__name__ = f"play_pod_{spec.name}"; return _fn

POD_LEGS: tuple[tuple[str, Callable[[Any], None]], ...] = tuple((spec.name, _make_leg_fn(spec)) for spec in POD_SPECS)

def play_palace_of_darkness(session: Any, *, jobs: int = DEFAULT_JOBS) -> None:
    """Clear all 22 Palace of Darkness legs continuously from ``0x004A`` to OW ``0x5E``."""
    del jobs
    for spec in POD_SPECS: spec.runner(session)

def verify_pod_replay(actions: np.ndarray, *, start_state: Path = START_STATE, save_final_state: Path | None = None) -> dict[str, Any]:
    """Replay full tape from ``start_state`` under ``guard_clean_replay``."""
    env = make_alttp_env("NONE"); env.reset(); env.em.set_state(load_state_file(start_state))
    counters, deaths, min_hp = {"state_loads": 0, "ram_writes": 0}, 0, 255
    restore = guard_clean_replay(env, counters)
    try:
        for row in np.asarray(actions, dtype=np.int8):
            env.step(row); ram = env.data.memory.blocks[0x7E0000]
            hp = int(ram[0xF36D]); min_hp = min(min_hp, hp)
            if int(ram[0x0010]) == 0x12 or hp <= 0: deaths += 1
        wram = env.data.memory.blocks[0x7E0000]; summary = read_ram_summary(env.get_ram())
        summary["dark_world"], summary["hammer"], summary["crystals"] = bool(wram[0xF3CA]), int(wram[0xF34B]), int(wram[0xF37A])
        if save_final_state is not None: save_state_file(save_final_state, bytes(env.em.get_state()))
    finally: restore(); env.close()
    checks = {
        "zero_state_loads": counters["state_loads"] == 0, "zero_ram_writes": counters["ram_writes"] == 0,
        "zero_deaths": deaths == 0, "outdoors": bool(summary["indoors"]) is False,
        "dark_world": bool(summary["dark_world"]) is True, "screen_0x5E": int(summary["screen_id"]) == 0x5E,
        "has_control": bool(summary["has_control"]) is True, "hammer_ge_1": int(summary["hammer"]) >= 1,
        "crystal_1": (int(summary["crystals"]) & CRYSTAL_1_MASK) == CRYSTAL_1_MASK, "hp_gt_0": int(summary["hp"]) > 0,
    }
    return {"ok": all(checks.values()), "checks": checks, "frames": int(len(actions)), "min_hp": int(min_hp), "deaths": deaths, "counters": counters, "final": summary}


def _run_cli() -> None:
    parser = argparse.ArgumentParser(description="Build/run Palace of Darkness clean legs")
    parser.add_argument("--start", type=int, default=1); parser.add_argument("--end", type=int, default=len(POD_SPECS))
    parser.add_argument("--jobs", type=int, default=DEFAULT_JOBS); parser.add_argument("--verify", action="store_true")
    parser.add_argument("--start-state", type=Path, default=START_STATE)
    parser.add_argument("--out-dir", type=Path, default=RECORDING_DIR)
    args = parser.parse_args(); out_dir = args.out_dir; out_dir.mkdir(parents=True, exist_ok=True)
    if args.verify:
        full_acts = np.concatenate([np.load(out_dir / f"{spec.stem}.npz")["actions"] for spec in POD_SPECS], axis=0)
        np.savez_compressed(out_dir / "pod_full.npz", actions=full_acts)
        res = verify_pod_replay(full_acts, start_state=args.start_state, save_final_state=out_dir / "pod_done_ow5e.state")
        (out_dir / "summary.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print("VERIFY:", json.dumps(res, indent=2), flush=True)
        if not res["ok"]: raise SystemExit(1)
        return
    prog_path = out_dir / "progress.json"
    progress: dict[str, Any] = json.loads(prog_path.read_text(encoding="utf-8")) if prog_path.exists() else {"legs": {}}
    prev_state = args.start_state if args.start <= 1 else (out_dir / f"{POD_SPECS[args.start - 2].stem}.state")
    env = make_alttp_env("NONE"); env.reset(); env.em.set_state(load_state_file(prev_state))
    session = ControllerSession(env)
    try:
        for idx in range(args.start, args.end + 1):
            spec = POD_SPECS[idx - 1]; hp0, before = int(session.wram()[0xF36D]), session.frame_count
            print(f"[pod] leg {idx:02d}/{len(POD_SPECS)} ({spec.name} / {spec.stem}) ...", flush=True)
            strat = spec.runner(session); acts = session.recorded_actions()[before:]
            np.savez_compressed(out_dir / f"{spec.stem}.npz", actions=acts)
            save_state_file(out_dir / f"{spec.stem}.state", bytes(env.em.get_state()))
            sm, wram = read_ram_summary(env.get_ram()), env.data.memory.blocks[0x7E0000]
            rec = {
                "leg": idx, "name": spec.name, "slice": spec.stem, "strategy": strat, "frames": int(len(acts)),
                "hp": f"{hp0}->{int(wram[0xF36D])}", "indoors": bool(sm["indoors"]), "room": f"0x{int(sm['room_id']):04X}",
                "screen": f"0x{int(sm['screen_id']):02X}", "xy": list(_xy(wram)), "keys": int(wram[0xF36F]),
                "big_key": f"0x{_u16(wram, 0xF366):04X}", "hammer": int(wram[0xF34B]), "crystals": f"0x{int(wram[0xF37A]):02X}",
                "bombs": int(wram[0xF343]), "arrows": int(wram[0xF377]), "y_item": int(wram[0x0202]),
            }
            progress["legs"][f"{idx:02d}_{spec.name}"] = rec
            prog_path.write_text(json.dumps(progress, indent=2) + "\n", encoding="utf-8")
            print(f"  OK {spec.name}: {strat} {rec['frames']}f hp={rec['hp']} {'IN '+rec['room'] if rec['indoors'] else 'OW '+rec['screen']} xy={tuple(rec['xy'])} k={rec['keys']} bk={rec['big_key']} ham={rec['hammer']} cry={rec['crystals']} b={rec['bombs']} a={rec['arrows']}", flush=True)
    finally: env.close()

__all__ = ["CRYSTAL_1_MASK", "DEFAULT_JOBS", "POD_BIG_KEY_MASK", "POD_LEGS", "POD_SPECS", "RECORDING_DIR", "START_STATE", "load_state_file", "play_palace_of_darkness", "save_state_file", "verify_pod_replay"]
if __name__ == "__main__": _run_cli()
