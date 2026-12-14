"""Thieves' Town (Crystal 4 — Titan's Mitt + Blind) Clean route skills.

Clears Thieves' Town from ``0x00DB`` through Big Key (``$F366 & 0x0010``),
Attic bomb crack (``$F0CA & 0x0100``), Maiden escort (``$F3CC == 6``),
Titan's Mitt (``$F354 == 2``), Blind the Thief (``0x00AC``), Heart Container,
and Crystal 4 (``$F37A & 0x20``) to Dark World Overworld ``0x58`` strictly via
SNES-12 inputs and read-only WRAM inspection (zero RAM writes, zero state loads
in replay).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from alttp.paths import GAME_DIR
from alttp.primitives import active_sprites
from alttp.routes.light_world.tas_runner import MAX_WORKERS, SliceBundle, advance_dialogue, contract_satisfied, load_slice_bundle
from alttp.routes.runtime import ControllerSession, make_alttp_env
from alttp.routes.skills.beam import BeamSpec, WALK_CHORDS, chord, play_beam
from alttp.routes.skills.tas_follow import Follow, TasLeg, _step, pad_action, play_tas_follow
from alttp.splice.assemble import guard_clean_replay, read_ram_summary

CAL_DIR = GAME_DIR / "tas" / "slices" / "cal_statue_100"
RECORDING_DIR = GAME_DIR / "recordings" / "thieves_c8_dev"
BASE_PIN_STATE = GAME_DIR / "custom_integrations" / "Zelda3-Snes" / "ThievesTownEntry.state"
START_STATE = RECORDING_DIR / "thieves_dev_entry.state"
DEFAULT_JOBS = min(12, MAX_WORKERS)
ITEM_BOMBS, ITEM_HAMMER = 4, 12
THIEVES_BIG_KEY_MASK, CRYSTAL_4_MASK = 0x0010, 0x20
ATTIC_CRACK_ADDR, ATTIC_CRACK_MASK = 0xF0CA, 0x0100
_DIR_BIT = {0: 4, 2: 5, 4: 6, 6: 7}
_BLIND_TYPE, _HEART_TYPE = 0xCE, 0xEA
_BLIND_BOX = (6440, 6600, 5424, 5564)
_BLIND_PERIM = ((6444, 5428), (6520, 5428), (6596, 5428), (6596, 5494), (6596, 5560), (6520, 5560), (6444, 5560), (6444, 5494))
_MOVE_CANDS = (("-", 0, 0), ("U", 0, -2), ("D", 0, 2), ("L", -2, 0), ("R", 2, 0), ("U+L", -2, -2), ("U+R", 2, -2), ("D+L", -2, 2), ("D+R", 2, 2))


class _SessionCompat:
    """Adapter ensuring ``_LegSession`` exposes ``recorded_actions()``."""
    def __init__(self, session: Any) -> None: self._s = session
    def recorded_actions(self) -> np.ndarray:
        fn = getattr(self._s, "recorded_actions", None)
        if callable(fn): return fn()
        acts = getattr(self._s, "actions", ())
        return acts if isinstance(acts, np.ndarray) else (np.zeros((0, 12), dtype=np.int8) if not acts else np.stack(acts, axis=0).astype(np.int8, copy=True))
    def __getattr__(self, name: str) -> Any: return getattr(self._s, name)

def _compat(session: Any) -> Any:
    return session if hasattr(session, "recorded_actions") else _SessionCompat(session)

def load_state_file(path: Path | str) -> bytes:
    """Read a raw or gzip-compressed ``stable-retro`` ``.state`` checkpoint."""
    raw = Path(path).read_bytes()
    return gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw

def save_state_file(path: Path | str, blob: bytes) -> None:
    """Write a gzip-compressed ``stable-retro`` ``.state`` checkpoint."""
    out = Path(path); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(gzip.compress(blob, compresslevel=6))

def ensure_dev_start_state(*, force: bool = False) -> Path:
    """Create local dev start state from ``ThievesTownEntry.state`` fixing synthetic-pin bits once."""
    if START_STATE.exists() and not force: return START_STATE
    env = make_alttp_env("NONE")
    try:
        env.reset(); env.em.set_state(load_state_file(BASE_PIN_STATE))
        ram = env.data.memory.blocks[0x7E0000]
        w = lambda a, v: env.data.memory.assign(0x7E0000 + a, "|u1", int(v) & 0xFF)
        for addr, val in ((0xF3C5, 3), (0xF3CA, 0x40), (0xF379, 0xFC), (0xF3CC, 0), (0xF36C, 64), (0xF36D, 64)): w(addr, val)
        for addr, floor_v in ((0xF343, 10), (0xF355, 1), (0xF357, 1), (0xF359, 2)): w(addr, max(floor_v, int(ram[addr])))
        save_state_file(START_STATE, bytes(env.em.get_state()))
    finally:
        env.close()
    return START_STATE

def _u16(ram: bytes | bytearray, addr: int) -> int: return int(ram[addr]) | (int(ram[addr + 1]) << 8)
def _s8(v: int) -> int: return v - 256 if v >= 128 else v

def _steer_xy(dx: int, dy: int, dead: int = 0) -> np.ndarray:
    act = np.zeros(12, dtype=np.int8)
    if dx < -dead: act[6] = 1
    elif dx > dead: act[7] = 1
    if dy < -dead: act[4] = 1
    elif dy > dead: act[5] = 1
    return act

def _dir_chord(dx: int, dy: int) -> str:
    return ("R" if dx > 0 else "L") if abs(dx) >= abs(dy) else ("D" if dy > 0 else "U")

def _equip_menu_env(env: Any, item_id: int) -> list[np.ndarray]:
    """Open Start menu, cycle to ``item_id``, close."""
    if int(env.data.memory.blocks[0x7E0000][0x0202]) == item_id: return []
    out, st, right, idle = [], chord("ST"), chord("R"), chord("-")
    def emit(act: np.ndarray, n: int) -> None:
        for _ in range(n): _step(env, act); out.append(act)
    for _ in range(12):
        emit(st, 2)
        for _ in range(42):
            emit(idle, 1); r = env.data.memory.blocks[0x7E0000]
            if int(r[0x10]) == 0x0E and int(r[0x11]) == 1: break
        r = env.data.memory.blocks[0x7E0000]
        if int(r[0x10]) == 0x0E and int(r[0x11]) == 1: break
    emit(idle, 12)
    for _ in range(24):
        if int(env.data.memory.blocks[0x7E0000][0x0202]) == item_id: break
        emit(right, 2); emit(idle, 6)
    for _ in range(4):
        emit(st, 2)
        for _ in range(55):
            emit(idle, 1); r = env.data.memory.blocks[0x7E0000]
            if int(r[0x10]) in (0x07, 0x09) and int(r[0x11]) == 0: return out
    return out

def _equip_menu_item(session: Any, item_id: int, reason: str = "thieves_menu") -> None:
    if int(session.wram()[0x0202]) == item_id: return
    blob = session.save_state(); acts = _equip_menu_env(session.env, item_id); session.load_state(blob)
    if acts: session.step_actions(np.stack(acts), reason=reason)

def _strip_menu_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in rows if not (int(r["mode"]) == 0x0E and int(r.get("sub", 0)) == 1)]

def _guide_from_rows(rows: Sequence[dict[str, Any]], max_pts: int = 20) -> tuple[tuple[int, int], ...]:
    if not rows: return ()
    pts = [(int(r["x"]), int(r["y"])) for r in rows[:: max(1, len(rows) // max_pts)]]
    last = (int(rows[-1]["x"]), int(rows[-1]["y"]))
    return tuple(pts if pts[-1] == last else pts + [last])


def _settle_tas(
    env: Any, bundle: SliceBundle, rows: Sequence[dict[str, Any]], used: list[np.ndarray],
    *, hp0: int, allow_damage: bool, walk_exit: bool = False, max_k: int = 420,
) -> np.ndarray | None:
    idle, tap_a = chord("-"), chord("A")
    exit_row = next((r for r in reversed(rows) if int(r["room_id"]) == bundle.contract.src_room_id and int(r["mode"]) == 0x07 and int(r["sub"]) == 0), None) if walk_exit else None
    for k in range(max_k):
        ram = env.data.memory.blocks[0x7E0000]
        mode, sub, hp = int(ram[0x10]), int(ram[0x11]), int(ram[0xF36D])
        if mode == 0x12 or hp <= 0 or (not allow_damage and hp < hp0):
            return None
        if contract_satisfied(ram, bundle.contract):
            return np.stack(used) if used else np.zeros((0, 12), dtype=np.int8)
        if mode == 0x0E and sub == 2:
            act = tap_a if k % 4 == 0 else idle
        elif exit_row is not None and mode == 0x07 and sub == 0 and _u16(ram, 0xA0) == bundle.contract.src_room_id:
            act = _steer_xy(int(exit_row["x"]) - _u16(ram, 0x22), int(exit_row["y"]) - _u16(ram, 0x20), dead=1)
            if not act.any():
                act[_DIR_BIT.get(int(exit_row["dir"]), 4)] = 1
        else:
            act = pad_action(bundle.tas_leg.tail[k]) if k < len(bundle.tas_leg.tail) else idle
        _step(env, act); used.append(act)
    return None


def _run_tas_pass(
    env: Any, start_blob: bytes, bundle: SliceBundle, rows: Sequence[dict[str, Any]], *,
    hp0: int, allow_damage: bool, max_frames: int, shift: int = 0,
    guided: bool = False, align_walk: int = 0, unstick_dir: str = "L",
    sync_out: list[tuple[int, bytes, int, np.ndarray]] | None = None,
) -> np.ndarray | None:
    """Execute one direct or guided TAS replay pass with dialogue handling."""
    pads = [np.asarray(r["pad"], dtype=np.int8) for r in rows]
    modes, subs = [int(r["mode"]) for r in rows], [int(r.get("sub", 0)) for r in rows]
    idle, tap_a, tap_b, min_exit = chord("-"), chord("A"), chord("B"), max(0, len(rows) - 120)
    env.em.set_state(start_blob)
    used: list[np.ndarray] = []
    idx, wait_n = (max(0, -shift), 0) if shift < 0 else (0, shift)
    in_txt, tick, wait_txt, stall, prev_xy, burst, just_bursted, aligning, sdx, sdy, ab = False, 0, 0, 0, None, [], False, False, 0, 0, 0
    for _ in range(wait_n):
        _step(env, idle); used.append(idle)
    while len(used) < max_frames:
        ram = env.data.memory.blocks[0x7E0000]
        mode, sub, hp = int(ram[0x10]), int(ram[0x11]), int(ram[0xF36D])
        if mode == 0x12 or hp <= 0 or (not allow_damage and hp < hp0):
            return None
        if idx >= min_exit and contract_satisfied(ram, bundle.contract):
            return np.stack(used) if used else np.zeros((0, 12), dtype=np.int8)
        if sync_out is not None and idx < len(rows) - 30 and mode in (0x07, 0x09) and sub == 0 and modes[idx] == mode and subs[idx] == 0:
            if abs(_u16(ram, 0x22) - int(rows[idx]["x"])) + abs(_u16(ram, 0x20) - int(rows[idx]["y"])) <= 6:
                if (not sync_out or idx > sync_out[0][0]) and (idx % 16 == 0 or (idx > 0 and modes[idx - 1] == 0x0E)):
                    sync_out[:] = [(idx, bytes(env.em.get_state()), idx, np.stack(used) if used else np.zeros((0, 12), dtype=np.int8))]
        if mode == 0x0E and sub == 2:
            in_txt, wait_txt = True, 0
            act = tap_a if tick % 4 == 0 else (tap_b if tick % 4 == 2 else idle)
            tick += 1; _step(env, act); used.append(act); continue
        if in_txt:
            in_txt, tick = False, 0
            while idx < len(rows) and modes[idx] == 0x0E and subs[idx] == 2:
                idx += 1
        if idx < len(rows) and modes[idx] == 0x0E and subs[idx] == 2 and mode != 0x0E:
            if wait_txt < 45:
                wait_txt += 1; _step(env, idle); used.append(idle); continue
            while idx < len(rows) and modes[idx] == 0x0E and subs[idx] == 2:
                idx += 1
            wait_txt = 0
        else:
            wait_txt = 0
        if burst:
            act = burst.pop(0); _step(env, act); used.append(act)
            just_bursted = not burst; continue
        if idx >= len(pads):
            break

        if guided:
            lx, ly, lyr, lst = _u16(ram, 0x22), _u16(ram, 0x20), int(ram[0xEE]), int(ram[0x5D])
            if just_bursted:
                just_bursted, stall = False, 0
                idx = min(range(idx, min(len(rows), idx + 80)), key=lambda j: abs(int(rows[j]["x"]) - lx) + abs(int(rows[j]["y"]) - ly) + (0 if int(rows[j]["layer"]) == lyr else 100) + (0 if modes[j] == 0x07 and subs[j] == 0 else 100))
            r = rows[idx]
            stall = stall + 1 if (prev_xy == (lx, ly) and mode == 0x07 and sub == 0) else 0
            prev_xy = (lx, ly)
            if mode == 0x07 and sub == 0 and modes[idx] == 0x07 and subs[idx] == 0 and _u16(ram, 0xA0) == bundle.contract.src_room_id:
                dx, dy = int(r["x"]) - lx, int(r["y"]) - ly
                if stall >= 2 and lst in (0, 4) and lyr != int(r["layer"]):
                    perp = chord(unstick_dir) if dy != 0 else chord("U" if unstick_dir == "L" else "D")
                    push = chord("U" if dy < 0 else ("D" if dy > 0 else ("L" if dx < 0 else "R")))
                    burst, stall, aligning = [perp] * 4 + [push] * 16, 0, False
                    act = burst.pop(0); _step(env, act); used.append(act); continue
                if not aligning and stall >= 6 and lst in (0, 4) and lyr == int(r["layer"]) and 2 <= abs(dx) + abs(dy) <= 128:
                    aligning, sdx, sdy, ab = True, dx, dy, 0
                if aligning:
                    nx, ny = (sdx < 0 and dx < 0) or (sdx > 0 and dx > 0), (sdy < 0 and dy < 0) or (sdy > 0 and dy > 0)
                    if (not nx and not ny) or ab >= 80 or lst not in (0, 4) or lyr != int(r["layer"]):
                        aligning = False
                    else:
                        act = _steer_xy(dx if nx else 0, dy if ny else 0); ab += 1; _step(env, act); used.append(act); continue
                want_y = bool(int(pads[idx][1])) and lst == 0 and int(r["link_state"]) == 0
                want_dash = bool(int(pads[idx][8])) and lst == 0 and idx + 2 < len(rows) and int(rows[idx + 2]["link_state"]) == 17
                if want_dash and int(ram[0x2F]) != int(rows[idx + 2]["dir"]) and ab < 8 and int(rows[idx + 2]["dir"]) in _DIR_BIT:
                    act = np.zeros(12, dtype=np.int8); act[_DIR_BIT[int(rows[idx + 2]["dir"])]] = 1
                    ab += 1; _step(env, act); used.append(act); continue
                if want_y and ab < 24:
                    if 2 <= abs(dx) + abs(dy) <= 24 or abs(dx) >= 2 or abs(dy) >= 2:
                        act = _steer_xy(dx, dy); ab += 1; _step(env, act); used.append(act); continue
                    if int(ram[0x2F]) != int(r["dir"]) and int(r["dir"]) in _DIR_BIT:
                        act = np.zeros(12, dtype=np.int8); act[_DIR_BIT[int(r["dir"])]] = 1
                        ab += 1; _step(env, act); used.append(act); continue
                elif not want_dash:
                    ab = 0
                if align_walk > 0 and lst == 0 and int(r["link_state"]) == 0 and not int(pads[idx][8]) and lyr == int(r["layer"]):
                    if (abs(dx) >= align_walk or abs(dy) >= align_walk) and abs(dx) + abs(dy) <= 32:
                        act = _steer_xy(dx, dy); _step(env, act); used.append(act); continue

        _step(env, pads[idx]); used.append(pads[idx]); idx += 1
    return _settle_tas(env, bundle, rows, used, hp0=hp0, allow_damage=allow_damage, walk_exit=guided, max_k=420 if guided else 360)


def _blind_safe_move(lx: int, ly: int, tx: int, ty: int, hazards: Sequence[tuple[int, int, int]], *, body: Any | None = None, min_body: int = 28) -> np.ndarray:
    x0, x1, y0, y1 = _BLIND_BOX
    tx, ty = max(x0, min(x1, tx)), max(y0, min(y1, ty))
    best_a, best_sc = "-", -1e9
    for name, vx, vy in _MOVE_CANDS:
        nx, ny = lx + vx, ly + vy
        if not (x0 - 4 <= nx <= x1 + 4 and y0 - 4 <= ny <= y1 + 4):
            continue
        sc = -0.7 * (abs(tx - nx) + abs(ty - ny))
        if body is not None:
            db = max(abs(int(body.x) - nx), abs(int(body.y) - ny))
            sc -= (min_body - db) * 55.0 if db < min_body else 0.0
        for hx, hy, rad in hazards:
            dh = max(abs(hx - nx), abs(hy - ny))
            sc -= (rad - dh) * 70.0 if dh < rad else 0.0
        if sc > best_sc:
            best_sc, best_a = sc, name
    return chord(best_a)


def _blind_lookahead_swing(env: Any, slot: int, direction: str) -> list[np.ndarray] | None:
    """Verify a cardinal Hammer swing hits Blind's body with 0 damage to Link."""
    blob = bytes(env.em.get_state())
    ram0 = env.data.memory.blocks[0x7E0000]
    hp0, hits0, phase0 = int(ram0[0xF36D]), int(ram0[0x0F90 + slot]), int(ram0[0x0DB0 + slot])
    seq = [chord(direction), chord(direction), chord("Y"), chord("Y")]
    for a in seq:
        _step(env, a)
    hit = False
    for _ in range(14):
        _step(env, chord("-"))
        r = env.data.memory.blocks[0x7E0000]
        if int(r[0xF36D]) < hp0 or int(r[0x10]) == 0x12:
            env.em.set_state(blob); return None
        if int(r[0x0F90 + slot]) != hits0 or int(r[0x0DB0 + slot]) != phase0 or int(r[0x0EA0 + slot]) > 0 or int(r[0x0D80 + slot]) == 0:
            hit = True
    env.em.set_state(blob)
    return seq if hit else None


def _blind_safe_step(env: Any, pref: np.ndarray, tx: int, ty: int, hazards: Sequence[tuple[int, int, int]], body: Any | None) -> tuple[np.ndarray, int]:
    """Commit 2 frames of ``pref`` if undamaged for 4f; else pick safest 8-frame dodge."""
    blob = bytes(env.em.get_state())
    hp0 = int(env.data.memory.blocks[0x7E0000][0xF36D])
    for _ in range(4):
        _step(env, pref)
    r0 = env.data.memory.blocks[0x7E0000]
    if int(r0[0xF36D]) >= hp0 and int(r0[0x10]) != 0x12:
        env.em.set_state(blob); return pref, 2
    best_act, best_sc = pref, -1e9
    for name, _, _ in _MOVE_CANDS:
        env.em.set_state(blob); cand = chord(name); ok = True
        for _ in range(8):
            _step(env, cand)
            r = env.data.memory.blocks[0x7E0000]
            if int(r[0xF36D]) < hp0 or int(r[0x10]) == 0x12:
                ok = False; break
        r = env.data.memory.blocks[0x7E0000]
        nx, ny = _u16(r, 0x22), _u16(r, 0x20)
        sc = (10000.0 if ok else -10000.0) - 0.5 * (abs(tx - nx) + abs(ty - ny))
        if body is not None:
            sc += min(max(abs(int(body.x) - nx), abs(int(body.y) - ny)), 48) * 3.0
        for hx, hy, rad in hazards:
            dh = max(abs(hx - nx), abs(hy - ny))
            sc -= (rad - dh) * 40.0 if dh < rad else 0.0
        if sc > best_sc:
            best_sc, best_act = sc, cand
    env.em.set_state(blob)
    return best_act, 4


def _blind_trial(env: Any, start_blob: bytes, entry_wait: int, *, prefix_pads: Sequence[np.ndarray] = ()) -> tuple[int, np.ndarray] | None:
    """Single clean Blind the Thief fight rollout from room 0x00AC entry to OW 0x58."""
    env.em.set_state(start_blob)
    used, max_hp0 = [], int(env.data.memory.blocks[0x7E0000][0xF36C])

    def emit(act: np.ndarray, n: int = 1) -> None:
        for _ in range(n):
            _step(env, act); used.append(act)

    for pad in prefix_pads:
        emit(pad)
    emit(chord("-"), entry_wait)
    atk_cd, saw_blind, maiden_phase = 0, bool(prefix_pads), 0
    for f in range(9500):
        ram = env.data.memory.blocks[0x7E0000]
        mode, sub, hp = int(ram[0x10]), int(ram[0x11]), int(ram[0xF36D])
        if mode == 0x12 or hp <= 0:
            return None
        if not bool(ram[0x1B]) and bool(ram[0xF3CA]) and int(ram[0x8A]) == 0x58 and mode == 0x09 and sub == 0 and (int(ram[0xF37A]) & CRYSTAL_4_MASK) == CRYSTAL_4_MASK:
            return hp, np.stack(used)
        if mode == 0x0E and sub == 2:
            emit(chord("A") if f % 4 == 0 else (chord("B") if f % 4 == 2 else chord("-"))); continue
        if not bool(ram[0x1B]) or mode != 0x07 or sub != 0 or int(ram[0x5D]) in (19, 21):
            emit(chord("-")); continue

        atk_cd = max(0, atk_cd - 1)
        lx, ly, sprs = _u16(ram, 0x22), _u16(ram, 0x20), active_sprites(env)
        blinds = [sp for sp in sprs if int(sp.sprite_type) == _BLIND_TYPE]
        bodies = [sp for sp in blinds if int(ram[0x0D90 + int(sp.slot)]) == 0]
        heart = next((sp for sp in sprs if int(sp.sprite_type) == _HEART_TYPE), None)

        if blinds:
            saw_blind = True
        if int(ram[0xF3CC]) == 6 and not saw_blind:
            if maiden_phase == 0 and ly <= 5470:
                maiden_phase = 1
            emit(_steer_xy(6520 - lx, (5466 if maiden_phase == 0 else 5510) - ly, dead=1)); continue
        if not blinds:
            emit(_steer_xy(int(heart.x) - lx, int(heart.y) - ly, dead=2) if heart is not None else (_steer_xy(6520 - lx, 5521 - ly, dead=2) if int(ram[0xF36C]) > max_hp0 else chord("-"))); continue

        body = bodies[0] if bodies else None
        hazards: list[tuple[int, int, int]] = []
        for sp in sprs:
            st, sl = int(sp.sprite_type), int(sp.slot)
            if st == _BLIND_TYPE and int(ram[0x0D90 + sl]) != 0:
                hazards.append((int(sp.x), int(sp.y), 36 if int(ram[0x0D90 + sl]) == 2 else 28))
            elif st in (0x55, 0x41):
                hazards.append((int(sp.x), int(sp.y), 30))
                hazards.append((int(sp.x) + (_s8(int(ram[0x0D50 + sl])) // 3), int(sp.y) + (_s8(int(ram[0x0D40 + sl])) // 3), 26))
        if body is None:
            tx, ty = max(_BLIND_PERIM, key=lambda pt: min((max(abs(pt[0] - hx), abs(pt[1] - hy)) for hx, hy, _ in hazards), default=99))
            act, nstep = _blind_safe_step(env, _blind_safe_move(lx, ly, tx, ty, hazards), tx, ty, hazards, None)
            emit(act, nstep); continue

        slot = int(body.slot)
        ready = (int(ram[0x0DB0 + slot]) not in (6, 8) and int(ram[0x0F10 + slot]) <= 12 and int(ram[0x0EA0 + slot]) == 0 and (int(ram[0x0EF0 + slot]) & 0x80) == 0)
        bx, by = int(body.x), int(body.y)
        pbx, pby = bx + (_s8(int(ram[0x0D50 + slot])) // 4), by + (_s8(int(ram[0x0D40 + slot])) // 4)
        dx, dy = bx - lx, by - ly

        if ready and atk_cd == 0 and int(ram[0x5D]) == 0 and max(abs(dx), abs(dy)) <= 36:
            seq = _blind_lookahead_swing(env, slot, _dir_chord(dx, dy))
            if seq is not None:
                for a in seq:
                    emit(a)
                atk_cd = 20; continue

        if not ready:
            tx, ty = max(_BLIND_PERIM, key=lambda pt: min(max(abs(pt[0] - bx), abs(pt[1] - by)), 90) + 2.5 * min((max(abs(pt[0] - hx), abs(pt[1] - hy)) for hx, hy, _ in hazards), default=99))
            pref = _blind_safe_move(lx, ly, tx, ty, hazards, body=body, min_body=46)
        else:
            cands = ((pbx - 25, pby), (pbx + 25, pby), (pbx, pby + 28)) + (((pbx, pby - 22),) if pby >= 5448 else ())
            tx, ty = min(
                (pt for pt in cands if _BLIND_BOX[0] <= pt[0] <= _BLIND_BOX[1] and _BLIND_BOX[2] <= pt[1] <= _BLIND_BOX[3]),
                key=lambda pt: abs(pt[0] - lx) + abs(pt[1] - ly) + sum(max(0, 44 - max(abs(pt[0] - hx), abs(pt[1] - hy))) * 6 for hx, hy, _ in hazards),
                default=(pbx - 25, pby),
            )
            pref = _blind_safe_move(lx, ly, tx, ty, hazards, body=body, min_body=22)
        act, nstep = _blind_safe_step(env, pref, tx, ty, hazards, body)
        emit(act, nstep)
    return None


def _play_blind_00ac(session: Any, slice_path: Path) -> tuple[str, int]:
    """Defeat Blind the Thief (0x00AC), claim Heart Container + Crystal 4, exit to OW 0x58."""
    s = _compat(session); before = s.frame_count
    _equip_menu_item(s, ITEM_HAMMER, reason="blind_equip_hammer")
    bundle = load_slice_bundle(slice_path, goal_words=((0xF37A, CRYSTAL_4_MASK, CRYSTAL_4_MASK),))
    p1_pads = [np.asarray(r["pad"], dtype=np.int8) for r in _strip_menu_rows(bundle.rows)[:445]]
    start_blob, best = s.save_state(), None
    for tag, prefix in (("p1_hammer", p1_pads), ("full_hammer", ())):
        for ew in (0, 8, 16, 28, 40):
            got = _blind_trial(s.env, start_blob, ew, prefix_pads=prefix)
            if got is not None:
                cand = (got[0], -len(got[1]), got[1], tag)
                best = cand if (best is None or (cand[0], cand[1]) > (best[0], best[1])) else best
                if got[0] >= 48:
                    break
        if best is not None and best[0] >= 48:
            break
    s.load_state(start_blob)
    if best is None:
        raise TimeoutError("Blind clean controller failed across all timings")
    s.step_actions(best[2], reason=f"blind_clean_{best[3]}")
    return f"blind_clean_{best[3]}", s.frame_count - before


def _play_bc_to_ac_boss(session: Any, slice_path: Path) -> tuple[str, int]:
    """Deterministic clean Boots-dash + floor-switch + east-shutter walk from 0x00BC to 0x00AC."""
    del slice_path
    s = _compat(session)
    before = s.frame_count
    start_blob = s.save_state()
    env = s.env
    idle = chord("-")
    used: list[np.ndarray] = []

    def emit(act: np.ndarray, n: int = 1) -> None:
        for _ in range(n):
            _step(env, act)
            used.append(act)

    def walk_to(tx: int, ty: int, *, tol: int = 0, max_f: int = 260, stop_on_sub: int | None = None, stop_on_room: int | None = None) -> None:
        for _ in range(max_f):
            r = env.data.memory.blocks[0x7E0000]
            mode, sub, room = int(r[0x10]), int(r[0x11]), _u16(r, 0xA0)
            if stop_on_room is not None and room == stop_on_room:
                return
            if stop_on_sub is not None and sub == stop_on_sub:
                return
            if mode != 0x07 or sub != 0:
                emit(idle)
                continue
            lx, ly = _u16(r, 0x22), _u16(r, 0x20)
            if abs(tx - lx) <= tol and abs(ty - ly) <= tol:
                return
            emit(_steer_xy(tx - lx, ty - ly, dead=0))

    # Wait for control, then Boots-dash right while sliding down conveyor to x=6344 (0 damage)
    for _ in range(40):
        r = env.data.memory.blocks[0x7E0000]
        if int(r[0x10]) == 0x07 and int(r[0x11]) == 0:
            break
        emit(idle)
    if int(env.data.memory.blocks[0x7E0000][0x5D]) != 17:
        emit(chord("R+A"), 2)
    for _ in range(45):
        r = env.data.memory.blocks[0x7E0000]
        if _u16(r, 0x22) >= 6270:
            break
        emit(chord("A"))
    for _ in range(40):
        r = env.data.memory.blocks[0x7E0000]
        if _u16(r, 0x22) >= 6340 or int(r[0x5D]) != 17:
            emit(chord("U"), 1)
            break
        emit(idle)

    # Align below pot/skull covering east-shutter switch at (6344, 5681), lift, throw, step on switch
    walk_to(6344, 5696, tol=0)
    emit(chord("U"), 2)
    emit(chord("A"), 2)
    emit(idle, 22)
    emit(chord("U"), 10)
    emit(chord("A"), 2)
    walk_to(6344, 5680, tol=0, max_f=90, stop_on_sub=5)
    for _ in range(80):
        r = env.data.memory.blocks[0x7E0000]
        if int(r[0x10]) == 0x07 and int(r[0x11]) == 0:
            break
        emit(idle)
    if int(env.data.memory.blocks[0x7E0000][0x0308]):
        emit(chord("A"), 2)
        emit(idle, 4)

    # Walk down to east doorway corridor and cross into east half of 0x00BC
    walk_to(6344, 5752, tol=0)
    for _ in range(180):
        r = env.data.memory.blocks[0x7E0000]
        if int(r[0x10]) == 0x07 and int(r[0x11]) == 0 and _u16(r, 0x22) >= 6432:
            break
        emit(chord("R") if int(r[0x11]) == 0 else idle)

    # Skirt east corridor around floor obstacles to the north boss door (0x00AC)
    walk_to(6512, 5752, tol=1)
    walk_to(6512, 5692, tol=1)
    walk_to(6520, 5681, tol=1)
    for _ in range(220):
        r = env.data.memory.blocks[0x7E0000]
        if int(r[0x10]) == 0x07 and int(r[0x11]) == 0 and _u16(r, 0xA0) == 0x00AC:
            s.load_state(start_blob)
            s.step_actions(np.stack(used), reason="bc_to_ac_boss")
            return "bc_to_ac_walk", s.frame_count - before
        if _u16(r, 0xA0) == 0x00AC or int(r[0x11]) != 0:
            emit(idle)
        else:
            dx = 6520 - _u16(r, 0x22)
            act = chord("U")
            if dx < -1:
                act = chord("U+L")
            elif dx > 1:
                act = chord("U+R")
            emit(act)
    w = env.data.memory.blocks[0x7E0000]
    s.load_state(start_blob)
    raise TimeoutError(f"bc_to_ac_boss failed at room=0x{_u16(w, 0xA0):04X} xy=({_u16(w, 0x22)},{_u16(w, 0x20)}) sub={int(w[0x11])}")


def _solve_thieves_slice(
    session: Any, slice_path: Path, *, pre_equip: int | None = None, custom: str | None = None,
    goal_words: Sequence[tuple[int, int, int]] = (), extra_chords: Sequence[str] = (),
    jobs: int = DEFAULT_JOBS, allow_damage: bool = True, max_frames: int | None = None,
) -> tuple[str, int]:
    if custom == "blind_00ac":
        return _play_blind_00ac(session, slice_path)
    if custom == "bc_to_ac_boss":
        return _play_bc_to_ac_boss(session, slice_path)
    s = _compat(session); before = s.frame_count
    if pre_equip is not None:
        _equip_menu_item(s, pre_equip, reason=f"{slice_path.stem}_equip")
    bundle = load_slice_bundle(slice_path, goal_words=goal_words)
    c, rows = bundle.contract, _strip_menu_rows(bundle.rows)
    workers = max(1, min(int(jobs), DEFAULT_JOBS))
    budget = int(max_frames) if max_frames is not None else max(660, len(rows) + 460)
    chords = tuple(dict.fromkeys((*WALK_CHORDS, "A", "B", "U+B", "D+B", "L+B", "R+B", *extra_chords)))
    start_blob, hp0, sync_out = s.save_state(), int(s.wram()[0xF36D]), []

    for shift in (0, 4, 8, 14, 22, 32, -1, 1, -2, 2):
        acts = _run_tas_pass(s.env, start_blob, bundle, rows, hp0=hp0, allow_damage=allow_damage, max_frames=budget, shift=shift, sync_out=sync_out)
        if acts is not None:
            s.load_state(start_blob); s.step_actions(acts, reason=f"{slice_path.stem}_direct")
            return "direct_skip_menu", s.frame_count - before

    for iw in (0, 1):
        for aw, ud in ((0, "L"), (0, "R"), (4, "L"), (4, "R"), (2, "L")):
            acts = _run_tas_pass(s.env, start_blob, bundle, rows, hp0=hp0, allow_damage=allow_damage, max_frames=budget + 300, shift=iw, guided=True, align_walk=aw, unstick_dir=ud)
            if acts is not None:
                s.load_state(start_blob); s.step_actions(acts, reason=f"{slice_path.stem}_guided")
                return f"guided_{iw}_{aw}_{ud}", s.frame_count - before

    sync_seed = (sync_out[0][1], sync_out[0][2], sync_out[0][3]) if sync_out and sync_out[0][0] >= 24 else None
    attempts = ([("seeded", sync_seed[0], sync_seed[2], rows[sync_seed[1]:])] if sync_seed else []) + [("full", start_blob, np.zeros((0, 12), dtype=np.int8), rows)]
    for tag, blob, prefix, sub_rows in attempts:
        has_text = any(int(r["mode"]) == 0x0E and int(r.get("sub", 0)) == 2 for r in sub_rows)
        sub_leg = TasLeg.from_rows(sub_rows, indoors=c.src_indoors, room_id=c.src_room_id, screen_id=c.src_screen_id)
        if not has_text and sub_leg.states:
            trial = ControllerSession(s.env); trial.load_state(blob); er = trial.wram()
            pickups = tuple((max(0, len(sub_leg.states) - 45), a, max(1, need - (0 if a == 0xF36F and er[a] == 0xFF else int(er[a])))) for a, need in c.min_words if (0 if a == 0xF36F and er[a] == 0xFF else int(er[a])) < need)
            try:
                play_tas_follow(trial, sub_leg, [Follow(goal=None, chunk=4, width=64, per_cell=6, shifts=(-4, -2, -1, 0, 1, 2, 4), chords=chords, max_frames=min(budget, len(sub_rows) + 340), pickups=pickups, no_damage=not allow_damage)], dest_indoors=c.dest_indoors, dest_room=c.dest_room_id, dest_screen=c.dest_screen_id, label=f"{slice_path.stem}_{tag}", jobs=workers, join=min(80, len(sub_leg.states)))
                if contract_satisfied(trial.wram(), c):
                    acts = np.concatenate([prefix, trial.recorded_actions()]) if len(prefix) else trial.recorded_actions()
                    s.load_state(start_blob); s.step_actions(acts, reason=f"{slice_path.stem}_{tag}_follow")
                    return f"{tag}_tas_follow", s.frame_count - before
            except Exception:
                pass
        trial = ControllerSession(s.env); trial.load_state(blob)
        spec = BeamSpec(indoors=c.src_indoors, room=c.src_room_id, screen=c.src_screen_id, guide=_guide_from_rows(sub_rows, 20), chords=chords, goal=c.beam_goal, goal_room=c.dest_room_id, goal_screen=c.dest_screen_id, goal_mask=c.goal_mask, goal_words=c.goal_words, chunk=4 if len(sub_rows) <= 500 else 6, width=84, per_cell=6, max_frames=min(budget, max(480, len(sub_rows) + 320)), hp_weight=2.0 if allow_damage else 40.0, no_damage=not allow_damage, jobs=workers, smooth=False)
        try:
            play_beam(trial, spec, label=f"{slice_path.stem}_{tag}_beam"); advance_dialogue(trial, reason=f"{slice_path.stem}_dlg")
            if contract_satisfied(trial.wram(), c):
                acts = np.concatenate([prefix, trial.recorded_actions()]) if len(prefix) else trial.recorded_actions()
                s.load_state(start_blob); s.step_actions(acts, reason=f"{slice_path.stem}_{tag}_beam")
                return f"{tag}_beam", s.frame_count - before
        except Exception:
            pass

    s.load_state(start_blob); w = s.wram()
    raise TimeoutError(f"{slice_path.name}: failed from room=0x{_u16(w, 0xA0):04X} xy=({_u16(w, 0x22)},{_u16(w, 0x20)}) hp={int(w[0xF36D])}")


@dataclass(frozen=True)
class ThievesLegSpec:
    name: str
    slice_path: Path
    pre_equip: int | None = None
    custom: str | None = None
    goal_words: tuple[tuple[int, int, int], ...] = ()
    extra_chords: tuple[str, ...] = ()


THIEVES_SPECS: tuple[ThievesLegSpec, ...] = (
    ThievesLegSpec("01_db_entry_to_cb", CAL_DIR / "313_in_dw_r00db.json"),
    ThievesLegSpec("02_cb_to_cc", CAL_DIR / "314_in_dw_r00cb.json"),
    ThievesLegSpec("03_cc_to_dc", CAL_DIR / "315_in_dw_r00cc.json"),
    ThievesLegSpec("04_dc_to_db", CAL_DIR / "316_in_dw_r00dc.json"),
    ThievesLegSpec("05_db_bigkey_to_dc", CAL_DIR / "317_in_dw_r00db.json", goal_words=((0xF366, THIEVES_BIG_KEY_MASK, THIEVES_BIG_KEY_MASK),)),
    ThievesLegSpec("06_dc_to_cc", CAL_DIR / "318_in_dw_r00dc.json"),
    ThievesLegSpec("07_cc_bigdoor_to_bc", CAL_DIR / "319_in_dw_r00cc.json"),
    ThievesLegSpec("08_bc_to_bb", CAL_DIR / "320_in_dw_r00bc.json"),
    ThievesLegSpec("09_bb_to_ab", CAL_DIR / "321_in_dw_r00bb.json"),
    ThievesLegSpec("10_ab_stairs_to_64", CAL_DIR / "322_in_dw_r00ab.json"),
    ThievesLegSpec("11_64_attic_to_65", CAL_DIR / "323_in_dw_r0064.json"),
    ThievesLegSpec("12_65_bomb_crack_to_64", CAL_DIR / "324_in_dw_r0065.json", pre_equip=ITEM_BOMBS, goal_words=((ATTIC_CRACK_ADDR, ATTIC_CRACK_MASK, ATTIC_CRACK_MASK),), extra_chords=("Y",)),
    ThievesLegSpec("13_64_stairs_to_ab", CAL_DIR / "325_in_dw_r0064.json"),
    ThievesLegSpec("14_ab_to_bb", CAL_DIR / "326_in_dw_r00ab.json", pre_equip=ITEM_HAMMER),
    ThievesLegSpec("15_bb_to_bc", CAL_DIR / "327_in_dw_r00bb.json"),
    ThievesLegSpec("16_bc_stairs_to_45", CAL_DIR / "328_in_dw_r00bc.json"),
    ThievesLegSpec("17_45_maiden_to_44", CAL_DIR / "329_in_dw_r0045.json", goal_words=((0xF3CC, 0xFF, 6),)),
    ThievesLegSpec("18_44_mitt_to_45", CAL_DIR / "330_in_dw_r0044.json", pre_equip=ITEM_HAMMER, goal_words=((0xF354, 0xFF, 2),), extra_chords=("Y",)),
    ThievesLegSpec("19_45_stairs_to_bc", CAL_DIR / "331_in_dw_r0045.json"),
    ThievesLegSpec("20_bc_to_ac_boss", CAL_DIR / "332_in_dw_r00bc.json", custom="bc_to_ac_boss"),
    ThievesLegSpec("21_ac_blind_to_ow58", CAL_DIR / "333_in_dw_r00ac.json", pre_equip=ITEM_HAMMER, custom="blind_00ac"),
)


def _run_spec(session: Any, spec: ThievesLegSpec, *, jobs: int = DEFAULT_JOBS) -> tuple[str, int]:
    return _solve_thieves_slice(session, spec.slice_path, pre_equip=spec.pre_equip, custom=spec.custom, goal_words=spec.goal_words, extra_chords=spec.extra_chords, jobs=jobs)


def _make_leg_fn(spec: ThievesLegSpec) -> Callable[[Any], None]:
    def _fn(session: Any, *, jobs: int = DEFAULT_JOBS) -> None:
        _run_spec(session, spec, jobs=jobs)
    _fn.__name__ = f"play_thieves_{spec.name}"
    return _fn


THIEVES_LEGS: tuple[tuple[str, Callable[[Any], None]], ...] = tuple((s.name, _make_leg_fn(s)) for s in THIEVES_SPECS)


def play_thieves_town(session: Any, *, jobs: int = DEFAULT_JOBS) -> None:
    """Clear all Thieves' Town legs continuously from ``0x00DB`` to OW ``0x58``."""
    for spec in THIEVES_SPECS:
        _run_spec(session, spec, jobs=jobs)


def verify_thieves_replay(actions: np.ndarray, *, start_state: Path = START_STATE, save_final_state: Path | None = None) -> dict[str, Any]:
    """Replay full tape from ``start_state`` under ``guard_clean_replay``."""
    env = make_alttp_env("NONE"); env.reset(); env.em.set_state(load_state_file(start_state))
    counters, deaths, min_hp = {"state_loads": 0, "ram_writes": 0}, 0, 255
    restore = guard_clean_replay(env, counters)
    try:
        for row in np.asarray(actions, dtype=np.int8):
            env.step(row); ram = env.data.memory.blocks[0x7E0000]
            hp = int(ram[0xF36D]); min_hp = min(min_hp, hp)
            if int(ram[0x10]) == 0x12 or hp <= 0:
                deaths += 1
        wram, summary = env.data.memory.blocks[0x7E0000], read_ram_summary(env.get_ram())
        summary.update({"dark_world": bool(wram[0xF3CA]), "gloves": int(wram[0xF354]), "crystals": int(wram[0xF37A]), "big_key": _u16(wram, 0xF366), "attic_crack": bool(_u16(wram, ATTIC_CRACK_ADDR) & ATTIC_CRACK_MASK)})
        if save_final_state is not None:
            save_state_file(save_final_state, bytes(env.em.get_state()))
    finally:
        restore(); env.close()
    checks = {
        "zero_state_loads": counters["state_loads"] == 0, "zero_ram_writes": counters["ram_writes"] == 0,
        "zero_deaths": deaths == 0, "outdoors": bool(summary["indoors"]) is False,
        "dark_world": bool(summary["dark_world"]) is True, "screen_0x58": int(summary["screen_id"]) == 0x58,
        "has_control": bool(summary["has_control"]) is True, "titans_mitt": int(summary["gloves"]) == 2,
        "crystal_4": (int(summary["crystals"]) & CRYSTAL_4_MASK) == CRYSTAL_4_MASK, "hp_gt_0": int(summary["hp"]) > 0,
    }
    return {"ok": all(checks.values()), "checks": checks, "frames": int(len(actions)), "min_hp": int(min_hp), "deaths": deaths, "counters": counters, "final": summary}


def _run_cli() -> None:
    p = argparse.ArgumentParser(description="Build/run Thieves' Town clean legs")
    p.add_argument("--start", type=int, default=1); p.add_argument("--end", type=int, default=len(THIEVES_SPECS))
    p.add_argument("--jobs", type=int, default=DEFAULT_JOBS); p.add_argument("--verify", action="store_true")
    p.add_argument("--init-dev-state", action="store_true")
    p.add_argument("--start-state", type=Path, default=START_STATE)
    p.add_argument("--out-dir", type=Path, default=RECORDING_DIR)
    args = p.parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.init_dev_state or args.start_state.resolve() == START_STATE.resolve():
        ensure_dev_start_state(force=args.init_dev_state)
    jobs = max(1, min(int(args.jobs), DEFAULT_JOBS))

    if args.verify:
        full_acts = np.concatenate([np.load(out_dir / f"{spec.slice_path.stem}.npz")["actions"] for spec in THIEVES_SPECS], axis=0)
        np.savez_compressed(out_dir / "thieves_full.npz", actions=full_acts)
        res = verify_thieves_replay(full_acts, start_state=args.start_state, save_final_state=out_dir / "thieves_done_ow58.state")
        (out_dir / "summary.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print("VERIFY:", json.dumps(res, indent=2), flush=True)
        if not res["ok"]:
            raise SystemExit(1)
        return

    prog_path = out_dir / "progress.json"
    progress: dict[str, Any] = json.loads(prog_path.read_text(encoding="utf-8")) if prog_path.exists() else {"legs": {}}
    prev_state = args.start_state if args.start <= 1 else (out_dir / f"{THIEVES_SPECS[args.start - 2].slice_path.stem}.state")
    env = make_alttp_env("NONE"); env.reset(); env.em.set_state(load_state_file(prev_state))
    session = ControllerSession(env)
    try:
        for idx in range(args.start, args.end + 1):
            spec, stem = THIEVES_SPECS[idx - 1], THIEVES_SPECS[idx - 1].slice_path.stem
            hp0, before = int(session.wram()[0xF36D]), session.frame_count
            print(f"[thieves] leg {idx:02d}/{len(THIEVES_SPECS)} ({spec.name} / {stem}) ...", flush=True)
            strat, _ = _run_spec(session, spec, jobs=jobs)
            acts = session.recorded_actions()[before:]
            np.savez_compressed(out_dir / f"{stem}.npz", actions=acts)
            save_state_file(out_dir / f"{stem}.state", bytes(env.em.get_state()))
            sm, wram = read_ram_summary(env.get_ram()), env.data.memory.blocks[0x7E0000]
            rec = {
                "leg": idx, "name": spec.name, "slice": stem, "strategy": strat, "frames": int(len(acts)),
                "hp": f"{hp0}->{int(wram[0xF36D])}", "indoors": bool(sm["indoors"]), "room": f"0x{int(sm['room_id']):04X}",
                "screen": f"0x{int(sm['screen_id']):02X}", "xy": [_u16(wram, 0x22), _u16(wram, 0x20)],
                "keys": int(wram[0xF36F]), "big_key": f"0x{_u16(wram, 0xF366):04X}", "gloves": int(wram[0xF354]),
                "follower": int(wram[0xF3CC]), "attic": bool(_u16(wram, ATTIC_CRACK_ADDR) & ATTIC_CRACK_MASK),
                "crystals": f"0x{int(wram[0xF37A]):02X}", "bombs": int(wram[0xF343]), "y_item": int(wram[0x0202]),
            }
            progress["legs"][f"{idx:02d}_{spec.name}"] = rec
            prog_path.write_text(json.dumps(progress, indent=2) + "\n", encoding="utf-8")
            print(f"  OK {spec.name}: {strat} {rec['frames']}f hp={rec['hp']} {'IN ' + rec['room'] if rec['indoors'] else 'OW ' + rec['screen']} xy={tuple(rec['xy'])} k={rec['keys']} bk={rec['big_key']} glv={rec['gloves']} fol={rec['follower']} att={int(rec['attic'])} cry={rec['crystals']} b={rec['bombs']} y={rec['y_item']}", flush=True)
    finally:
        env.close()


__all__ = [
    "ATTIC_CRACK_MASK", "CRYSTAL_4_MASK", "DEFAULT_JOBS", "RECORDING_DIR", "START_STATE", "THIEVES_BIG_KEY_MASK",
    "THIEVES_LEGS", "THIEVES_SPECS", "ensure_dev_start_state", "load_state_file", "play_thieves_town", "save_state_file", "verify_thieves_replay",
]

if __name__ == "__main__":
    _run_cli()
