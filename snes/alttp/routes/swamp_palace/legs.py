"""Swamp Palace (Crystal 2 — Hookshot + Arrghus) Clean route skills.

Clears Swamp Palace from ``0x0028`` through Big Key (``$F366 & 0x0400``),
Hookshot (``$F342 >= 1``), Arrghus (``0x0006``), Heart Container, and
Crystal 2 (``$F37A & 0x10``) to Overworld ``0x7B`` strictly via SNES-12 inputs
and read-only WRAM inspection (zero RAM writes, zero state loads in replay).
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
RECORDING_DIR = GAME_DIR / "recordings" / "swamp_c7_dev"
START_STATE = RECORDING_DIR / "swamp_dev_entry.state"
DEFAULT_JOBS = min(12, MAX_WORKERS)
ITEM_HOOKSHOT, ITEM_BOMBS, ITEM_HAMMER = 3, 4, 12
SWAMP_BIG_KEY_MASK, CRYSTAL_2_MASK = 0x0400, 0x10
_DIR_BIT = {0: 4, 2: 5, 4: 6, 6: 7}
_BOSS_BOX = (3124, 3260, 324, 424)
_BOSS_PERIM = ((3124, 324), (3192, 324), (3260, 324), (3260, 374), (3260, 424), (3192, 424), (3124, 424), (3124, 374))
_MOVE_CANDS = (("-", 0, 0), ("U", 0, -2), ("D", 0, 2), ("L", -2, 0), ("R", 2, 0), ("U+L", -2, -2), ("U+R", 2, -2), ("D+L", -2, 2), ("D+R", 2, 2))


class _SessionCompat:
    """Adapter ensuring ``_LegSession`` exposes ``recorded_actions()``."""

    def __init__(self, session: Any) -> None:
        self._s = session

    def recorded_actions(self) -> np.ndarray:
        fn = getattr(self._s, "recorded_actions", None)
        if callable(fn):
            return fn()
        acts = getattr(self._s, "actions", ())
        return acts if isinstance(acts, np.ndarray) else (np.zeros((0, 12), dtype=np.int8) if not acts else np.stack(acts, axis=0).astype(np.int8, copy=True))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._s, name)


def _compat(session: Any) -> Any:
    return session if hasattr(session, "recorded_actions") else _SessionCompat(session)


def load_state_file(path: Path | str) -> bytes:
    """Read a raw or gzip-compressed ``stable-retro`` ``.state`` checkpoint."""
    raw = Path(path).read_bytes()
    return gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw


def save_state_file(path: Path | str, blob: bytes) -> None:
    """Write a gzip-compressed ``stable-retro`` ``.state`` checkpoint."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(gzip.compress(blob, compresslevel=6))


def _u16(ram: bytes | bytearray, addr: int) -> int:
    return int(ram[addr]) | (int(ram[addr + 1]) << 8)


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
    """Open Start menu (retrying past hold-up animations), cycle to ``item_id``, close."""
    if int(env.data.memory.blocks[0x7E0000][0x0202]) == item_id:
        return []
    out, st, right, idle = [], chord("ST"), chord("R"), chord("-")

    def emit(act: np.ndarray, n: int) -> None:
        for _ in range(n):
            _step(env, act); out.append(act)

    for _ in range(12):
        emit(st, 2)
        for _ in range(42):
            emit(idle, 1)
            r = env.data.memory.blocks[0x7E0000]
            if int(r[0x10]) == 0x0E and int(r[0x11]) == 1:
                break
        r = env.data.memory.blocks[0x7E0000]
        if int(r[0x10]) == 0x0E and int(r[0x11]) == 1:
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


def _equip_menu_item(session: Any, item_id: int, reason: str = "swamp_menu") -> None:
    if int(session.wram()[0x0202]) == item_id:
        return
    blob = session.save_state()
    acts = _equip_menu_env(session.env, item_id)
    session.load_state(blob)
    if acts:
        session.step_actions(np.stack(acts), reason=reason)


def _strip_menu_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in rows if not (int(r["mode"]) == 0x0E and int(r.get("sub", 0)) == 1)]


def _guide_from_rows(rows: Sequence[dict[str, Any]], max_pts: int = 20) -> tuple[tuple[int, int], ...]:
    if not rows:
        return ()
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
    equip_after_text: int | None = None, guided: bool = False, align_walk: int = 0, unstick_dir: str = "L",
    sync_out: list[tuple[int, bytes, int, np.ndarray]] | None = None,
) -> np.ndarray | None:
    """Execute one direct or guided TAS replay pass with dialogue and mid-slice equip handling."""
    pads = [np.asarray(r["pad"], dtype=np.int8) for r in rows]
    modes, subs = [int(r["mode"]) for r in rows], [int(r.get("sub", 0)) for r in rows]
    idle, tap_a, tap_b, min_exit = chord("-"), chord("A"), chord("B"), max(0, len(rows) - 100)
    env.em.set_state(start_blob)
    used: list[np.ndarray] = []
    idx, wait_n = (max(0, -shift), 0) if shift < 0 else (0, shift)
    in_txt, tick, equipped, stall, prev_xy, burst, just_bursted, aligning, sdx, sdy, ab = False, 0, False, 0, None, [], False, False, 0, 0, 0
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
            in_txt = True; act = tap_a if tick % 4 == 0 else (tap_b if tick % 4 == 2 else idle)
            tick += 1; _step(env, act); used.append(act); continue
        if in_txt:
            in_txt, tick = False, 0
            while idx < len(rows) and modes[idx] == 0x0E and subs[idx] == 2:
                idx += 1
            if equip_after_text is not None and not equipped and mode in (0x07, 0x09) and sub == 0:
                used.extend(_equip_menu_env(env, equip_after_text)); equipped = True
        if idx < len(rows) and modes[idx] == 0x0E and subs[idx] == 2 and mode != 0x0E:
            _step(env, idle); used.append(idle); continue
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


def _play_preboss_0016(session: Any, slice_path: Path) -> tuple[str, int]:
    """Clear room ``0x0016`` (switch + west swim + north door into ``0x0006``) cleanly."""
    s = _compat(session)
    before, start_blob = s.frame_count, s.save_state()
    pads = [np.asarray(r["pad"], dtype=np.int8) for r in _strip_menu_rows(load_slice_bundle(slice_path).rows)]
    s.env.em.set_state(start_blob)
    prefix = [chord("-")]
    _step(s.env, chord("-"))
    for k in range(420):
        _step(s.env, pads[k]); prefix.append(pads[k])
    mid_blob, best = bytes(s.env.em.get_state()), None
    for wait_w in (0, 12, 24, 36, 48):
        for down_n in (0, 8, 16, 24):
            s.env.em.set_state(mid_blob)
            tail = [chord("-")] * wait_w + [chord("D")] * down_n
            for act in tail:
                _step(s.env, act)
            for i in range(720):
                ram = s.env.data.memory.blocks[0x7E0000]
                mode, sub, hp = int(ram[0x10]), int(ram[0x11]), int(ram[0xF36D])
                if mode == 0x12 or hp <= 0:
                    break
                if mode == 0x07 and sub == 0 and _u16(ram, 0xA0) == 0x0006 and _u16(ram, 0x20) <= 460:
                    cand = (hp, -(len(prefix) + len(tail)), np.stack(prefix + tail))
                    best = cand if (best is None or (cand[0], cand[1]) > (best[0], best[1])) else best
                    break
                lx, lyr = _u16(ram, 0x22), int(ram[0xEE])
                act = chord("U") if _u16(ram, 0xA0) == 0x0006 else (
                    ((chord("L+B") if i % 16 == 0 else chord("L")) if lx > 3204 else (chord("R+U") if lx < 3196 else chord("U")))
                    if lyr == 1 else ((chord("L") if lx > 3192 else chord("R")) if abs(lx - 3192) > 2 else chord("U"))
                )
                _step(s.env, act); tail.append(act)
    s.load_state(start_blob)
    if best is None:
        raise TimeoutError("281_in_dw_r0016: pre-boss swim into 0x0006 failed")
    s.step_actions(best[2], reason="281_preboss_0016")
    return "preboss_swim", s.frame_count - before


def _boss_seg(lx: int, ly: int, tx: int, ty: int, ox: int, oy: int) -> float:
    return min(max(abs((lx + (tx - lx) * t / 4.0) - ox), abs((ly + (ty - ly) * t / 4.0) - oy)) for t in range(1, 5))


def _boss_orbit(lx: int, ly: int, core: Any, puffs: Sequence[Any]) -> tuple[int, int]:
    cx, cy = (int(core.x), int(core.y)) if core is not None else (3192, 374)
    cur = min(range(len(_BOSS_PERIM)), key=lambda i: abs(_BOSS_PERIM[i][0] - lx) + abs(_BOSS_PERIM[i][1] - ly))
    return max(
        (_BOSS_PERIM[(cur + off) % len(_BOSS_PERIM)] for off in (-2, -1, 1, 2, 3, -3)),
        key=lambda pt: min(max(abs(pt[0] - cx), abs(pt[1] - cy)), 120) + 2.5 * min(_boss_seg(lx, ly, pt[0], pt[1], cx, cy), 64) + 2.0 * min((_boss_seg(lx, ly, pt[0], pt[1], int(p.x), int(p.y)) for p in puffs), default=99.0),
    )


def _boss_safe_move(lx: int, ly: int, tx: int, ty: int, core: Any, puffs: Sequence[Any], *, ignore_slot: int | None = None, min_core: int = 54, min_puff: int = 24) -> np.ndarray:
    x0, x1, y0, y1 = _BOSS_BOX
    tx, ty = max(x0, min(x1, tx)), max(y0, min(y1, ty))
    best_a, best_sc = "-", -1e9
    for name, vx, vy in _MOVE_CANDS:
        nx, ny = lx + vx, ly + vy
        if not (x0 - 4 <= nx <= x1 + 4 and y0 - 4 <= ny <= y1 + 4):
            continue
        sc = -0.7 * (abs(tx - nx) + abs(ty - ny))
        if core is not None:
            dc = max(abs(int(core.x) - nx), abs(int(core.y) - ny))
            sc -= (min_core - dc) * 50.0 if dc < min_core else 0.0
        for p in puffs:
            if ignore_slot is None or int(p.slot) != ignore_slot:
                dp = max(abs(int(p.x) - nx), abs(int(p.y) - ny))
                sc -= (min_puff - dp) * 60.0 if dp < min_puff else 0.0
        if sc > best_sc:
            best_sc, best_a = sc, name
    return chord(best_a)


def _arrghus_trial(env: Any, start_blob: bytes, entry_wait: int) -> tuple[int, np.ndarray] | None:
    """Single clean Arrghus fight rollout from ``start_blob`` with ``entry_wait`` idle frames."""
    env.em.set_state(start_blob)
    used, max_hp0 = [], int(env.data.memory.blocks[0x7E0000][0xF36C])

    def emit(act: np.ndarray, n: int = 1) -> None:
        for _ in range(n):
            _step(env, act); used.append(act)

    emit(chord("-"), entry_wait); emit(chord("U"), 20)
    slash_cd, hook_cd = 0, 0
    for f in range(11000):
        ram = env.data.memory.blocks[0x7E0000]
        mode, sub, hp = int(ram[0x10]), int(ram[0x11]), int(ram[0xF36D])
        if mode == 0x12 or hp <= 0:
            return None
        if not bool(ram[0x1B]) and bool(ram[0xF3CA]) and int(ram[0x8A]) == 0x7B and mode == 0x09 and sub == 0 and (int(ram[0xF37A]) & CRYSTAL_2_MASK) == CRYSTAL_2_MASK:
            return hp, np.stack(used)
        if mode == 0x0E and sub == 2:
            emit(chord("A") if f % 4 == 0 else chord("-")); continue
        if not bool(ram[0x1B]) or mode != 0x07 or sub != 0 or int(ram[0x5D]) in (19, 21):
            emit(chord("-")); continue

        slash_cd, hook_cd = max(0, slash_cd - 1), max(0, hook_cd - 1)
        lx, ly, sprs = _u16(ram, 0x22), _u16(ram, 0x20), active_sprites(env)
        core = next((sp for sp in sprs if int(sp.sprite_type) == 0x8C and int(sp.hp) > 0), None)
        puffs = [sp for sp in sprs if int(sp.sprite_type) == 0x8D and int(sp.hp) > 0]
        heart = next((sp for sp in sprs if int(sp.sprite_type) == 0xEA), None)

        if core is None and not puffs:
            emit(_steer_xy(int(heart.x) - lx, int(heart.y) - ly, dead=2) if heart is not None else (_steer_xy(3192 - lx, 401 - ly, dead=2) if int(ram[0xF36C]) > max_hp0 else chord("-")))
            continue
        if puffs:
            pulled = [p for p in puffs if int(p.ai_state) != 0]
            if pulled:
                p = min(pulled, key=lambda sp: abs(int(sp.x) - lx) + abs(int(sp.y) - ly))
                dx, dy = int(p.x) - lx, int(p.y) - ly
                dist, cdist = max(abs(dx), abs(dy)), (max(abs(int(core.x) - lx), abs(int(core.y) - ly)) if core else 999)
                if dist <= 28 and cdist >= 42:
                    if slash_cd == 0:
                        d = _dir_chord(dx, dy); emit(chord(d)); emit(chord(f"{d}+B")); emit(chord("B")); slash_cd = 10
                    else:
                        emit(chord("-"))
                elif cdist < 46:
                    tx, ty = _boss_orbit(lx, ly, core, puffs); emit(_boss_safe_move(lx, ly, tx, ty, core, puffs, ignore_slot=int(p.slot)))
                else:
                    tx = int(p.x) - (20 if dx > 0 else -20) if abs(dx) >= abs(dy) else int(p.x)
                    ty = int(p.y) - (20 if dy > 0 else -20) if abs(dy) > abs(dx) else int(p.y)
                    emit(_boss_safe_move(lx, ly, tx, ty, core, puffs, ignore_slot=int(p.slot)))
                continue
            cdist = max(abs(int(core.x) - lx), abs(int(core.y) - ly)) if core else 999
            pdist = min(max(abs(int(p.x) - lx), abs(int(p.y) - ly)) for p in puffs)
            if cdist < 62 or pdist < 28:
                tx, ty = _boss_orbit(lx, ly, core, puffs); emit(_boss_safe_move(lx, ly, tx, ty, core, puffs, min_core=62, min_puff=28)); continue
            if hook_cd == 0:
                shot_dir = next((_dir_chord(int(p.x) - lx, int(p.y) - ly) for p in puffs if (abs(int(p.x) - lx) <= 10 and 26 <= abs(int(p.y) - ly) <= 124) or (abs(int(p.y) - ly) <= 10 and 26 <= abs(int(p.x) - lx) <= 124)), None)
                if shot_dir is not None:
                    emit(chord(shot_dir), 2); emit(chord("Y"), 2); hook_cd = 20; continue
            p = min(puffs, key=lambda sp: min(abs(int(sp.x) - lx), abs(int(sp.y) - ly)))
            tx, ty = (int(p.x), ly) if abs(int(p.x) - lx) <= abs(int(p.y) - ly) else (lx, int(p.y))
            emit(_boss_safe_move(lx, ly, tx, ty, core, puffs, min_core=60, min_puff=28)); continue

        slot, dx, dy = int(core.slot), int(core.x) - lx, int(core.y) - ly
        dist = max(abs(dx), abs(dy))
        if int(ram[0x0F70 + slot]) > 0 or int(ram[0x0EF0 + slot]) > 0:
            tx, ty = _boss_orbit(lx, ly, core, ()); emit(_boss_safe_move(lx, ly, tx, ty, core, (), min_core=64))
        elif 16 <= dist <= 30 and slash_cd == 0:
            d = _dir_chord(dx, dy); emit(chord(d)); emit(chord(f"{d}+B")); emit(chord("B")); slash_cd = 12
        elif dist < 20:
            tx, ty = _boss_orbit(lx, ly, core, ()); emit(_boss_safe_move(lx, ly, tx, ty, core, (), min_core=36))
        else:
            tx = int(core.x) - (22 if dx > 0 else -22) if abs(dx) >= abs(dy) else int(core.x)
            ty = int(core.y) - (22 if dy > 0 else -22) if abs(dy) > abs(dx) else int(core.y)
            emit(_boss_safe_move(lx, ly, tx, ty, core, (), min_core=24))
    return None


def _play_arrghus_0006(session: Any) -> tuple[str, int]:
    """Defeat Arrghus (0x0006), claim Heart Container + Crystal 2, exit to OW 0x7B."""
    s = _compat(session)
    before = s.frame_count
    _equip_menu_item(s, ITEM_HOOKSHOT, reason="arrghus_equip_hook")
    start_blob, best = s.save_state(), None
    for ew in (0, 6, 12, 18, 24, 32):
        got = _arrghus_trial(s.env, start_blob, ew)
        if got is not None:
            cand = (got[0], -len(got[1]), got[1])
            best = cand if (best is None or (cand[0], cand[1]) > (best[0], best[1])) else best
            if got[0] >= 48:
                break
    s.load_state(start_blob)
    if best is None:
        raise TimeoutError("Arrghus clean controller failed across all entry timings")
    s.step_actions(best[2], reason="arrghus_clean")
    return "arrghus_clean", s.frame_count - before


def _solve_swamp_slice(
    session: Any, slice_path: Path, *, pre_equip: int | None = None, equip_after_text: int | None = None,
    quick_exit_dir: str | None = None, custom: str | None = None, goal_words: Sequence[tuple[int, int, int]] = (),
    extra_chords: Sequence[str] = (), jobs: int = DEFAULT_JOBS, allow_damage: bool = True, max_frames: int | None = None,
) -> tuple[str, int]:
    if custom == "preboss_0016": return _play_preboss_0016(session, slice_path)
    if custom == "arrghus_0006": return _play_arrghus_0006(session)
    s = _compat(session)
    before = s.frame_count
    if pre_equip is not None:
        _equip_menu_item(s, pre_equip, reason=f"{slice_path.stem}_equip")
    bundle = load_slice_bundle(slice_path, goal_words=goal_words)
    c = bundle.contract
    if quick_exit_dir is not None:
        act = chord(quick_exit_dir)
        for _ in range(180):
            s.step(act, reason=f"{slice_path.stem}_quick_exit")
            ram = s.wram()
            if int(ram[0x10]) == 0x07 and int(ram[0x11]) == 0 and _u16(ram, 0xA0) == c.dest_room_id:
                return f"quick_exit_{quick_exit_dir}", s.frame_count - before
        raise TimeoutError(f"{slice_path.name}: quick_exit_{quick_exit_dir} failed")

    rows, workers = _strip_menu_rows(bundle.rows), max(1, min(int(jobs), DEFAULT_JOBS))
    budget = int(max_frames) if max_frames is not None else max(660, len(rows) + 460)
    chords = tuple(dict.fromkeys((*WALK_CHORDS, "A", "B", "U+B", "D+B", "L+B", "R+B", *extra_chords)))
    start_blob, hp0, sync_out = s.save_state(), int(s.wram()[0xF36D]), []

    for shift in (0, 4, 8, 14, 22, 32, -1, 1, -2, 2):
        acts = _run_tas_pass(s.env, start_blob, bundle, rows, hp0=hp0, allow_damage=allow_damage, max_frames=budget, shift=shift, equip_after_text=equip_after_text, sync_out=sync_out)
        if acts is not None:
            s.load_state(start_blob); s.step_actions(acts, reason=f"{slice_path.stem}_direct")
            return "direct_skip_menu", s.frame_count - before

    for iw in (0, 1):
        for aw, ud in ((0, "L"), (0, "R"), (4, "L"), (4, "R"), (2, "L")):
            acts = _run_tas_pass(s.env, start_blob, bundle, rows, hp0=hp0, allow_damage=allow_damage, max_frames=budget + 300, shift=iw, equip_after_text=equip_after_text, guided=True, align_walk=aw, unstick_dir=ud)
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

    s.load_state(start_blob)
    w = s.wram()
    raise TimeoutError(f"{slice_path.name}: failed from room=0x{_u16(w, 0xA0):04X} xy=({_u16(w, 0x22)},{_u16(w, 0x20)}) hp={int(w[0xF36D])}")


@dataclass(frozen=True)
class SwampLegSpec:
    name: str
    slice_path: Path
    pre_equip: int | None = None
    equip_after_text: int | None = None
    quick_exit_dir: str | None = None
    custom: str | None = None
    goal_words: tuple[tuple[int, int, int], ...] = ()
    extra_chords: tuple[str, ...] = ()


SWAMP_SPECS: tuple[SwampLegSpec, ...] = (
    SwampLegSpec("01_28_entry_to_38", CAL_DIR / "256_in_dw_r0028.json", pre_equip=ITEM_BOMBS, extra_chords=("Y",)),
    SwampLegSpec("02_38_to_37", CAL_DIR / "257_in_dw_r0038.json", extra_chords=("Y",)),
    SwampLegSpec("03_37_chest_to_38", CAL_DIR / "258_in_dw_r0037.json"),
    SwampLegSpec("04_38_to_37_lower", CAL_DIR / "259_in_dw_r0038.json", pre_equip=ITEM_HAMMER, extra_chords=("Y",)),
    SwampLegSpec("05_37_flood_to_36", CAL_DIR / "260_in_dw_r0037.json", extra_chords=("Y",)),
    SwampLegSpec("06_36_to_35", CAL_DIR / "261_in_dw_r0036.json"),
    SwampLegSpec("07_35_key_to_36", CAL_DIR / "262_in_dw_r0035.json"),
    SwampLegSpec("08_36_unlock_to_35", CAL_DIR / "263_in_dw_r0036.json"),
    SwampLegSpec("09_35_flood_to_36", CAL_DIR / "264_in_dw_r0035.json"),
    SwampLegSpec("10_36_to_35_swim", CAL_DIR / "265_in_dw_r0036.json"),
    SwampLegSpec("11_35_swim_to_34", CAL_DIR / "266_in_dw_r0035.json", extra_chords=("Y",)),
    SwampLegSpec("12_34_to_54_a", CAL_DIR / "267_in_dw_r0034.json"),
    SwampLegSpec("13_54_to_34_a", CAL_DIR / "268_in_dw_r0054.json"),
    SwampLegSpec("14_34_to_54_b", CAL_DIR / "269_in_dw_r0034.json"),
    SwampLegSpec("15_54_to_34_b", CAL_DIR / "270_in_dw_r0054.json"),
    SwampLegSpec("16_34_ledge_to_35", CAL_DIR / "271_in_dw_r0034.json"),
    SwampLegSpec("17_35_bigkey_to_34", CAL_DIR / "272_in_dw_r0035.json", goal_words=((0xF366, SWAMP_BIG_KEY_MASK, SWAMP_BIG_KEY_MASK),)),
    SwampLegSpec("18_34_to_35_return", CAL_DIR / "273_in_dw_r0034.json"),
    SwampLegSpec("19_35_swim_to_36", CAL_DIR / "274_in_dw_r0035.json", extra_chords=("Y",)),
    SwampLegSpec("20_36_hookshot_to_46", CAL_DIR / "275_in_dw_r0036.json", equip_after_text=ITEM_HOOKSHOT, goal_words=((0xF342, 0xFF, 1),), extra_chords=("Y",)),
    SwampLegSpec("21_46_to_36", CAL_DIR / "276_in_dw_r0046.json", quick_exit_dir="U"),
    SwampLegSpec("22_36_to_26", CAL_DIR / "277_in_dw_r0036.json", extra_chords=("Y",)),
    SwampLegSpec("23_26_statue_to_76", CAL_DIR / "278_in_dw_r0026.json", extra_chords=("Y",)),
    SwampLegSpec("24_76_flood_to_66", CAL_DIR / "279_in_dw_r0076.json", extra_chords=("Y",)),
    SwampLegSpec("25_66_to_16", CAL_DIR / "280_in_dw_r0066.json", extra_chords=("Y",)),
    SwampLegSpec("26_16_swim_to_06", CAL_DIR / "281_in_dw_r0016.json", custom="preboss_0016"),
    SwampLegSpec("27_06_arrghus_to_ow7b", CAL_DIR / "282_in_dw_r0006.json", custom="arrghus_0006"),
)


def _run_spec(session: Any, spec: SwampLegSpec, *, jobs: int = DEFAULT_JOBS) -> tuple[str, int]:
    return _solve_swamp_slice(session, spec.slice_path, pre_equip=spec.pre_equip, equip_after_text=spec.equip_after_text, quick_exit_dir=spec.quick_exit_dir, custom=spec.custom, goal_words=spec.goal_words, extra_chords=spec.extra_chords, jobs=jobs)


def _make_leg_fn(spec: SwampLegSpec) -> Callable[[Any], None]:
    def _fn(session: Any, *, jobs: int = DEFAULT_JOBS) -> None:
        _run_spec(session, spec, jobs=jobs)
    _fn.__name__ = f"play_swamp_{spec.name}"
    return _fn


SWAMP_LEGS: tuple[tuple[str, Callable[[Any], None]], ...] = tuple((s.name, _make_leg_fn(s)) for s in SWAMP_SPECS)


def play_swamp_palace(session: Any, *, jobs: int = DEFAULT_JOBS) -> None:
    """Clear all Swamp Palace legs continuously from ``0x0028`` to OW ``0x7B``."""
    for spec in SWAMP_SPECS:
        _run_spec(session, spec, jobs=jobs)


def verify_swamp_replay(actions: np.ndarray, *, start_state: Path = START_STATE, save_final_state: Path | None = None) -> dict[str, Any]:
    """Replay full tape from ``start_state`` under ``guard_clean_replay``."""
    env = make_alttp_env("NONE"); env.reset(); env.em.set_state(load_state_file(start_state))
    counters, deaths, min_hp = {"state_loads": 0, "ram_writes": 0}, 0, 255
    restore = guard_clean_replay(env, counters)
    try:
        for row in np.asarray(actions, dtype=np.int8):
            env.step(row)
            ram = env.data.memory.blocks[0x7E0000]
            hp = int(ram[0xF36D]); min_hp = min(min_hp, hp)
            if int(ram[0x10]) == 0x12 or hp <= 0:
                deaths += 1
        wram, summary = env.data.memory.blocks[0x7E0000], read_ram_summary(env.get_ram())
        summary["dark_world"], summary["hookshot"], summary["crystals"] = bool(wram[0xF3CA]), int(wram[0xF342]), int(wram[0xF37A])
        if save_final_state is not None:
            save_state_file(save_final_state, bytes(env.em.get_state()))
    finally:
        restore(); env.close()
    checks = {
        "zero_state_loads": counters["state_loads"] == 0, "zero_ram_writes": counters["ram_writes"] == 0,
        "zero_deaths": deaths == 0, "outdoors": bool(summary["indoors"]) is False,
        "dark_world": bool(summary["dark_world"]) is True, "screen_0x7B": int(summary["screen_id"]) == 0x7B,
        "has_control": bool(summary["has_control"]) is True, "hookshot_ge_1": int(summary["hookshot"]) >= 1,
        "crystal_2": (int(summary["crystals"]) & CRYSTAL_2_MASK) == CRYSTAL_2_MASK, "hp_gt_0": int(summary["hp"]) > 0,
    }
    return {"ok": all(checks.values()), "checks": checks, "frames": int(len(actions)), "min_hp": int(min_hp), "deaths": deaths, "counters": counters, "final": summary}


def _run_cli() -> None:
    p = argparse.ArgumentParser(description="Build/run Swamp Palace clean legs")
    p.add_argument("--start", type=int, default=1); p.add_argument("--end", type=int, default=len(SWAMP_SPECS))
    p.add_argument("--jobs", type=int, default=DEFAULT_JOBS); p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    RECORDING_DIR.mkdir(parents=True, exist_ok=True)
    jobs = max(1, min(int(args.jobs), DEFAULT_JOBS))

    if args.verify:
        full_acts = np.concatenate([np.load(RECORDING_DIR / f"{spec.slice_path.stem}.npz")["actions"] for spec in SWAMP_SPECS], axis=0)
        np.savez_compressed(RECORDING_DIR / "swamp_full.npz", actions=full_acts)
        res = verify_swamp_replay(full_acts, start_state=START_STATE, save_final_state=RECORDING_DIR / "swamp_done_ow7b.state")
        (RECORDING_DIR / "summary.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print("VERIFY:", json.dumps(res, indent=2), flush=True)
        if not res["ok"]:
            raise SystemExit(1)
        return

    prog_path = RECORDING_DIR / "progress.json"
    progress: dict[str, Any] = json.loads(prog_path.read_text(encoding="utf-8")) if prog_path.exists() else {"legs": {}}
    prev_state = START_STATE if args.start <= 1 else (RECORDING_DIR / f"{SWAMP_SPECS[args.start - 2].slice_path.stem}.state")
    env = make_alttp_env("NONE"); env.reset(); env.em.set_state(load_state_file(prev_state))
    session = ControllerSession(env)
    try:
        for idx in range(args.start, args.end + 1):
            spec, stem = SWAMP_SPECS[idx - 1], SWAMP_SPECS[idx - 1].slice_path.stem
            hp0, before = int(session.wram()[0xF36D]), session.frame_count
            print(f"[swamp] leg {idx:02d}/{len(SWAMP_SPECS)} ({spec.name} / {stem}) ...", flush=True)
            strat, _ = _run_spec(session, spec, jobs=jobs)
            acts = session.recorded_actions()[before:]
            np.savez_compressed(RECORDING_DIR / f"{stem}.npz", actions=acts)
            save_state_file(RECORDING_DIR / f"{stem}.state", bytes(env.em.get_state()))
            sm, wram = read_ram_summary(env.get_ram()), env.data.memory.blocks[0x7E0000]
            rec = {
                "leg": idx, "name": spec.name, "slice": stem, "strategy": strat, "frames": int(len(acts)),
                "hp": f"{hp0}->{int(wram[0xF36D])}", "indoors": bool(sm["indoors"]), "room": f"0x{int(sm['room_id']):04X}",
                "screen": f"0x{int(sm['screen_id']):02X}", "xy": [_u16(wram, 0x22), _u16(wram, 0x20)],
                "keys": int(wram[0xF36F]), "big_key": f"0x{_u16(wram, 0xF366):04X}", "hookshot": int(wram[0xF342]),
                "crystals": f"0x{int(wram[0xF37A]):02X}", "bombs": int(wram[0xF343]), "y_item": int(wram[0x0202]),
            }
            progress["legs"][f"{idx:02d}_{spec.name}"] = rec
            prog_path.write_text(json.dumps(progress, indent=2) + "\n", encoding="utf-8")
            print(f"  OK {spec.name}: {strat} {rec['frames']}f hp={rec['hp']} {'IN ' + rec['room'] if rec['indoors'] else 'OW ' + rec['screen']} xy={tuple(rec['xy'])} k={rec['keys']} bk={rec['big_key']} hook={rec['hookshot']} cry={rec['crystals']} b={rec['bombs']} y={rec['y_item']}", flush=True)
    finally:
        env.close()


__all__ = [
    "CRYSTAL_2_MASK", "DEFAULT_JOBS", "RECORDING_DIR", "START_STATE", "SWAMP_BIG_KEY_MASK",
    "SWAMP_LEGS", "SWAMP_SPECS", "load_state_file", "play_swamp_palace", "save_state_file", "verify_swamp_replay",
]

if __name__ == "__main__":
    _run_cli()
