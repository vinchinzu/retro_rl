"""Generic TAS-slice leg solver and chainer for ALttP routes."""
from __future__ import annotations

from dataclasses import dataclass
import gzip
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from alttp.routes.runtime import ControllerSession
from alttp.routes.skills.beam import BeamSpec, COMBAT_CHORDS, WALK_CHORDS, chord, play_beam
from alttp.routes.skills.tas_follow import Follow, TasLeg, _step, pad_action, play_tas_follow
from alttp.splice.assemble import read_ram_summary
from alttp.tas.breakdown import resolve_slice_path

MAX_WORKERS = 12
_NON_SHUTTER_SPRITES = frozenset({0x41, 0x61, 0x63})
_SCALAR_GAIN_ADDRS: dict[str, int] = {
    "bow": 0xF340, "boomerang": 0xF341, "hookshot": 0xF342, "bombs": 0xF343,
    "powder": 0xF344, "fire_rod": 0xF345, "ice_rod": 0xF346, "lamp": 0xF34A,
    "hammer": 0xF34B, "flute": 0xF34C, "net": 0xF34D, "book": 0xF34E,
    "somaria": 0xF350, "byrna": 0xF351, "cape": 0xF352, "mirror": 0xF353,
    "gloves": 0xF354, "boots": 0xF355, "flippers": 0xF356, "pearl": 0xF357, "sword": 0xF359,
}
_MASK_GAIN_ADDRS: dict[str, tuple[int, bool]] = {
    "big_key": (0xF366, True), "pendants": (0xF374, False), "crystals": (0xF37A, False),
}


@dataclass(frozen=True)
class SliceContract:
    src_indoors: bool; src_room_id: int; src_screen_id: int
    dest_indoors: bool; dest_room_id: int | None; dest_screen_id: int | None
    beam_goal: str; goal_mask: int
    goal_words: tuple[tuple[int, int, int], ...]
    min_words: tuple[tuple[int, int], ...]
    gains: dict[str, tuple[int, int]]
    dest_xy: tuple[int, int] | None = None


@dataclass(frozen=True)
class SliceBundle:
    path: Path; leg_index: int; raw: dict[str, Any]
    rows: tuple[dict[str, Any], ...]; tas_leg: TasLeg
    guide: tuple[tuple[int, int], ...]; contract: SliceContract
    text_spans: tuple[tuple[int, int, int], ...]


@dataclass(frozen=True)
class SliceResult:
    slice_path: str; leg_index: int; strategy: str; frames: int
    hp_start: int; hp_end: int; room_end: int; screen_end: int
    indoors_end: bool; actions: np.ndarray; summary: dict[str, Any]


def snes12_mask_to_row(mask: int) -> list[int]:
    """Decode a 12-bit SNES-12 ``BYsSudlrAXLR`` bitmask into a 12-element row."""
    return [(int(mask) >> i) & 1 for i in range(12)]

def _decode_row_pad(raw_pad: Any, schema_kind: str) -> Any:
    if isinstance(raw_pad, (list, tuple)):
        return [int(v) for v in raw_pad]
    val = int(raw_pad)
    return snes12_mask_to_row(val) if (schema_kind == "alttp_tas_slice" or val <= 0x0FFF) else val

def _u16(ram: bytes | bytearray, addr: int) -> int:
    return int(ram[addr]) | (int(ram[addr + 1]) << 8)

def _find_mode0e_spans(rows: Sequence[Mapping[str, Any]]) -> tuple[tuple[int, int, int], ...]:
    spans, i, n = [], 0, len(rows)
    while i < n:
        if int(rows[i]["mode"]) == 0x0E:
            sub, j = int(rows[i].get("sub", 0)), i + 1
            while j < n and int(rows[j]["mode"]) == 0x0E:
                j += 1
            spans.append((i, j, sub)); i = j
        else:
            i += 1
    return tuple(spans)

def _guide_from_rows(rows: Sequence[Mapping[str, Any]], max_pts: int = 16) -> tuple[tuple[int, int], ...]:
    if not rows:
        return ()
    pts = [(int(r["x"]), int(r["y"])) for r in rows[:: max(1, len(rows) // max_pts)]]
    last = (int(rows[-1]["x"]), int(rows[-1]["y"]))
    return tuple(pts if pts[-1] == last else pts + [last])


def infer_slice_contract(
    data: Mapping[str, Any], *, goal_override: str | None = None,
    goal_words: Sequence[tuple[int, int, int]] = (), dest_xy: tuple[int, int] | None = None,
) -> SliceContract:
    """Infer destination room/screen, beam goal, and required WRAM gains."""
    src_ind = bool(data.get("indoors", True))
    src_room, src_scr = int(data.get("room_id", 0)), int(data.get("screen_id", 0))
    ex = data.get("exit") or {}
    dst_ind = bool(ex.get("next_indoors", src_ind))
    dst_room = int(ex["next_room_id"]) if "next_room_id" in ex and dst_ind else None
    dst_scr = int(ex["next_screen_id"]) if "next_screen_id" in ex and not dst_ind else None
    merged = {k: (int(d.get("from", 0)), int(d.get("to", 0))) for k, d in (data.get("gains") or {}).items() if isinstance(d, Mapping)}
    ls, le = data.get("loadout_start") or {}, data.get("loadout_end") or {}
    for name in ("keys", *_SCALAR_GAIN_ADDRS, *_MASK_GAIN_ADDRS):
        if name not in merged and name in ls and name in le and int(ls[name]) != int(le[name]):
            merged[name] = (int(ls[name]), int(le[name]))
    words, mins, goal_mask = list(goal_words), [], 0
    for name, (frm, to) in merged.items():
        if name in _MASK_GAIN_ADDRS:
            addr, is_u16 = _MASK_GAIN_ADDRS[name]
            added = to & ~frm
            if added:
                mask = (added & 0xFFFF) if is_u16 else (added & 0xFF)
                words.append((addr, mask, mask)); goal_mask = goal_mask or mask
        elif name == "keys" and 0 <= frm < to < 0xFF:
            mins.append((0xF36F, to))
        elif name in _SCALAR_GAIN_ADDRS and to > frm:
            mins.append((_SCALAR_GAIN_ADDRS[name], to))
    beam_goal = (
        goal_override or ("enter_indoor" if (not src_ind and dst_ind) else
        "exit_outdoor" if (src_ind and not dst_ind) else
        "room_exit" if (src_ind and dst_room is not None and dst_room != src_room) else
        "screen_exit" if (not src_ind and dst_scr is not None and dst_scr != src_scr) else
        "pendant" if "pendants" in merged else "crystal" if "crystals" in merged else
        "big_key" if "big_key" in merged else "key" if any(a == 0xF36F for a, _ in mins) else
        "item" if (words or mins) else "region")
    )
    return SliceContract(src_ind, src_room, src_scr, dst_ind, dst_room, dst_scr, beam_goal, goal_mask, tuple(words), tuple(mins), merged, dest_xy)


def load_slice_bundle(
    slice_path: str | Path, *, goal_override: str | None = None, goal_words: Sequence[tuple[int, int, int]] = (),
) -> SliceBundle:
    """Load an ALttP TAS slice JSON with SNES-12 pad decoding and contract."""
    path = resolve_slice_path(slice_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    fields, schema_kind = list(data["fields"]), str(data.get("schema_kind", ""))
    pad_i = fields.index("pad")
    rows = [{**dict(zip(fields, f)), "pad": _decode_row_pad(f[pad_i], schema_kind)} for f in data["frames"]]
    tas_leg = TasLeg.from_rows(rows, indoors=data.get("indoors"), room_id=data.get("room_id"), screen_id=data.get("screen_id"))
    guide_raw = data.get("guide") or []
    guide = tuple((int(pt[0]), int(pt[1])) for pt in guide_raw) if guide_raw else _guide_from_rows(rows, 24)
    dest_xy = (int(rows[-1]["x"]), int(rows[-1]["y"])) if rows else None
    contract = infer_slice_contract(data, goal_override=goal_override, goal_words=goal_words, dest_xy=dest_xy)
    return SliceBundle(path, int(data.get("leg_index", -1)), data, tuple(rows), tas_leg, guide, contract, _find_mode0e_spans(rows))


def _words_ok(ram: bytes | bytearray, contract: SliceContract) -> bool:
    for addr, mask, want in contract.goal_words:
        val = int(ram[addr]) if mask <= 0 else (int(ram[addr]) & mask if mask <= 0xFF else _u16(ram, addr) & mask)
        if val != want:
            return False
    return all((0 if (a == 0xF36F and int(ram[a]) == 0xFF) else int(ram[a])) >= v for a, v in contract.min_words)

def contract_satisfied(ram: bytes | bytearray, contract: SliceContract) -> bool:
    """Return True if live WRAM is alive, has control at destination, and meets gains."""
    mode, sub, hp = int(ram[0x0010]), int(ram[0x0011]), int(ram[0xF36D])
    if mode == 0x12 or hp <= 0 or mode not in (0x07, 0x09) or sub != 0 or bool(ram[0x001B]) != contract.dest_indoors:
        return False
    if contract.dest_indoors and contract.dest_room_id is not None and _u16(ram, 0x00A0) != contract.dest_room_id:
        return False
    if not contract.dest_indoors and contract.dest_screen_id is not None and int(ram[0x008A]) != contract.dest_screen_id:
        return False
    if contract.dest_xy is not None and (abs(_u16(ram, 0x0022) - contract.dest_xy[0]) > 112 or abs(_u16(ram, 0x0020) - contract.dest_xy[1]) > 112):
        return False
    return _words_ok(ram, contract)

def advance_dialogue(session: ControllerSession, *, max_frames: int = 360, wait_for_text: int = 0, reason: str = "dialogue") -> int:
    """Advance active (or imminent) USA/JP dialogue boxes (``mode == 0x0E, sub == 2``)."""
    tap_a, tap_b, idle, saw_text = chord("A"), chord("B"), chord("-"), False
    for i in range(max_frames):
        ram = session.wram()
        mode, sub, hp = int(ram[0x0010]), int(ram[0x0011]), int(ram[0xF36D])
        if mode == 0x12 or hp <= 0:
            raise RuntimeError("Link died during dialogue advance")
        if mode == 0x0E and sub == 2:
            saw_text = True; act = tap_a if i % 4 == 0 else (tap_b if i % 4 == 2 else idle)
        else:
            if mode in (0x07, 0x09) and sub == 0 and int(ram[0x005D]) != 21 and (saw_text or i >= wait_for_text):
                return i
            act = idle
        session.step(act, reason=reason)
    return max_frames

def _settle_env(env: Any, contract: SliceContract, tail_pads: Sequence[int], max_frames: int = 420) -> list[np.ndarray] | None:
    idle, tap_a, tail = chord("-"), chord("A"), []
    for k in range(max_frames):
        ram = env.data.memory.blocks[0x7E0000]
        mode, sub, hp = int(ram[0x0010]), int(ram[0x0011]), int(ram[0xF36D])
        if mode == 0x12 or hp <= 0:
            return None
        if contract_satisfied(ram, contract):
            return tail
        act = (tap_a if k % 4 == 0 else idle) if (mode == 0x0E and sub == 2) else (pad_action(tail_pads[k]) if k < len(tail_pads) else idle)
        _step(env, act); tail.append(act)
    return tail if contract_satisfied(env.data.memory.blocks[0x7E0000], contract) else None


def _try_direct_replay(
    env: Any, start_blob: bytes, bundle: SliceBundle, *, hp0: int, allow_damage: bool, max_frames: int, rows_override: Sequence[dict[str, Any]] | None = None,
) -> tuple[np.ndarray | None, tuple[bytes, int, np.ndarray] | None]:
    rows = rows_override if rows_override is not None else bundle.rows
    pads = [np.asarray(r["pad"], dtype=np.int8) for r in rows]
    modes, subs = [int(r["mode"]) for r in rows], [int(r.get("sub", 0)) for r in rows]
    idle, tap_a, tap_b, min_exit, best_sync = chord("-"), chord("A"), chord("B"), max(0, len(rows) - 90), None
    for shift in (0, -1, 1, -2, 2):
        env.em.set_state(start_blob)
        used, idx, ok, in_txt, tick = [], max(0, shift), True, False, 0
        for _ in range(max(0, -shift)):
            _step(env, idle); used.append(idle)
        while len(used) < max_frames:
            ram = env.data.memory.blocks[0x7E0000]
            mode, sub, hp = int(ram[0x0010]), int(ram[0x0011]), int(ram[0xF36D])
            if mode == 0x12 or hp <= 0 or (not allow_damage and hp < hp0):
                ok = False; break
            if idx >= min_exit and contract_satisfied(ram, bundle.contract):
                return (np.stack(used) if used else np.zeros((0, 12), dtype=np.int8)), None
            if shift == 0 and idx < len(rows) - 30 and mode in (0x07, 0x09) and sub == 0 and modes[idx] == mode and subs[idx] == 0:
                if abs(_u16(ram, 0x0022) - int(rows[idx]["x"])) + abs(_u16(ram, 0x0020) - int(rows[idx]["y"])) <= 6:
                    if (best_sync is None or idx > best_sync[0]) and (idx % 16 == 0 or (idx > 0 and modes[idx - 1] == 0x0E)):
                        best_sync = (idx, bytes(env.em.get_state()), idx, np.stack(used) if used else np.zeros((0, 12), dtype=np.int8))
            if mode == 0x0E and sub == 2:
                in_txt = True; act = tap_a if tick % 4 == 0 else (tap_b if tick % 4 == 2 else idle)
                tick += 1; _step(env, act); used.append(act); continue
            if in_txt:
                in_txt, tick = False, 0
                while idx < len(rows) and modes[idx] == 0x0E and subs[idx] == 2:
                    idx += 1
            if idx < len(rows) and modes[idx] == 0x0E and subs[idx] == 2 and mode != 0x0E:
                _step(env, idle); used.append(idle); continue
            if idx >= len(pads):
                break
            _step(env, pads[idx]); used.append(pads[idx]); idx += 1
        if ok:
            tail = _settle_env(env, bundle.contract, bundle.tas_leg.tail)
            if tail is not None and (allow_damage or int(env.data.memory.blocks[0x7E0000][0xF36D]) >= hp0):
                return np.stack(used + tail), None
    return None, ((best_sync[1], best_sync[2], best_sync[3]) if best_sync is not None and best_sync[0] >= 24 else None)


def _local_killable(ram: bytes | bytearray) -> list[tuple[int, int, int]]:
    lx, ly, out = _u16(ram, 0x0022), _u16(ram, 0x0020), []
    for slot in range(16):
        if ram[0x0DD0 + slot] and int(ram[0x0E20 + slot]) not in _NON_SHUTTER_SPRITES and 0 < int(ram[0x0E50 + slot]) < 200:
            sx = int(ram[0x0D10 + slot]) | (int(ram[0x0D30 + slot]) << 8)
            sy = int(ram[0x0D00 + slot]) | (int(ram[0x0D20 + slot]) << 8)
            if abs(sx - lx) <= 180 and abs(sy - ly) <= 180:
                out.append((slot, sx, sy))
    return out

def _shutter_rewards(ram: bytes | bytearray) -> tuple[tuple[int, int, int, float], ...]:
    return () if int(ram[0x0468]) == 0 else ((0x0468, 0xFF, 0, 450.0),) + tuple((0x0E50 + s, 0xFF, 0, 220.0) for s, _, _ in _local_killable(ram))

def _clear_shutter_enemies(env: Any, start_blob: bytes, *, max_frames: int = 420) -> tuple[bytes, np.ndarray, int] | None:
    best: tuple[int, int, bytes, np.ndarray] | None = None
    for wait in (0, 8, 16, 28):
        trial = ControllerSession(env); trial.load_state(start_blob)
        for _ in range(wait):
            trial.step(chord("-"), reason="sh_wait")
        prev_xy, stuck = None, 0
        for i in range(max_frames):
            ram = trial.wram(); hp = int(ram[0xF36D])
            if int(ram[0x0010]) == 0x12 or hp <= 0:
                break
            if int(ram[0x0468]) == 0 and int(ram[0x0011]) == 0:
                cand = (hp, -trial.frame_count, trial.save_state(), trial.recorded_actions())
                if best is None or (cand[0], cand[1]) > (best[0], best[1]):
                    best = cand
                break
            lx, ly = _u16(ram, 0x0022), _u16(ram, 0x0020)
            stuck = stuck + 1 if prev_xy == (lx, ly) else 0; prev_xy = (lx, ly)
            enemies = _local_killable(ram)
            if not enemies:
                trial.step(chord("-"), reason="sh_wait"); continue
            _, sx, sy = min(enemies, key=lambda e: abs(e[1] - lx) + abs(e[2] - ly))
            dx, dy = sx - lx, sy - ly
            if abs(dx) <= 24 and abs(dy) <= 24:
                d = ("R" if dx > 0 else "L") if abs(dx) >= abs(dy) else ("D" if dy > 0 else "U")
                act = chord(f"{d}+B") if (i % 6 < 2) else chord(d)
            elif stuck >= 8:
                act = chord(("D" if abs(dx) >= abs(dy) else "R") if (i // 12) % 2 == 0 else ("U" if abs(dx) >= abs(dy) else "L"))
            else:
                act = chord("R" if dx > 0 else "L") if abs(dx) > abs(dy) else chord("D" if dy > 0 else "U")
            trial.step(act, reason="sh_clear")
    return (best[2], best[3], best[0]) if best is not None else None


def _run_parallel_tail(
    env: Any, blob: bytes, prefix: np.ndarray, rows: Sequence[dict[str, Any]],
    c: SliceContract, guide: tuple[tuple[int, int], ...], *,
    workers: int, chords: tuple[str, ...], hp0: int, allow_damage: bool, budget: int, label: str,
) -> tuple[str, np.ndarray] | None:
    has_text = any(int(r["mode"]) == 0x0E and int(r.get("sub", 0)) == 2 for r in rows)
    sub_leg = TasLeg.from_rows(rows, indoors=c.src_indoors, room_id=c.src_room_id, screen_id=c.src_screen_id)
    if not has_text and sub_leg.states:
        trial = ControllerSession(env); trial.load_state(blob); er = trial.wram()
        pickups = tuple((max(0, len(sub_leg.states) - 45), a, max(1, need - (0 if a == 0xF36F and er[a] == 0xFF else int(er[a])))) for a, need in c.min_words if (0 if a == 0xF36F and er[a] == 0xFF else int(er[a])) < need)
        try:
            play_tas_follow(trial, sub_leg, [Follow(goal=None, chunk=4, width=48, per_cell=6, shifts=(-4, -2, -1, 0, 1, 2, 4), chords=chords, max_frames=budget, pickups=pickups, no_damage=not allow_damage)], dest_indoors=c.dest_indoors, dest_room=c.dest_room_id, dest_screen=c.dest_screen_id, label=label, jobs=workers, join=min(80, len(sub_leg.states)))
            ram = trial.wram()
            if contract_satisfied(ram, c) and (allow_damage or int(ram[0xF36D]) >= hp0):
                return "tas_follow", (np.concatenate([prefix, trial.recorded_actions()]) if len(prefix) else trial.recorded_actions())
        except Exception:
            pass
    trial = ControllerSession(env); trial.load_state(blob); rewards = _shutter_rewards(trial.wram())
    spec = BeamSpec(indoors=c.src_indoors, room=c.src_room_id, screen=c.src_screen_id, guide=guide, chords=tuple(dict.fromkeys((*COMBAT_CHORDS, *chords))) if rewards else chords, goal=c.beam_goal, goal_room=c.dest_room_id, goal_screen=c.dest_screen_id, goal_mask=c.goal_mask, goal_words=c.goal_words, chunk=4 if budget <= 360 else 6, width=96 if rewards else 72, per_cell=8 if rewards else 6, max_frames=budget, hp_weight=1.0 if allow_damage else 40.0, enemy_weight=0.0, watch=tuple((a, m) for a, m, _, _ in rewards if a != 0x0468), reward=rewards, no_damage=not allow_damage, jobs=workers, smooth=False)
    try:
        play_beam(trial, spec, label=f"{label}_beam")
        advance_dialogue(trial, reason=f"{label}_dialogue")
        ram = trial.wram()
        if contract_satisfied(ram, c) and (allow_damage or int(ram[0xF36D]) >= hp0):
            return "beam", (np.concatenate([prefix, trial.recorded_actions()]) if len(prefix) else trial.recorded_actions())
    except Exception:
        pass
    return None

def _try_staged_solver(
    env: Any, blob: bytes, prefix: np.ndarray, rows: Sequence[dict[str, Any]],
    bundle: SliceBundle, *, workers: int, chords: tuple[str, ...], hp0: int, allow_damage: bool, budget: int, label: str,
) -> tuple[str, np.ndarray] | None:
    c = bundle.contract
    t_idx = next((i for i, r in enumerate(rows) if int(r["mode"]) == 0x0E and int(r.get("sub", 0)) == 2), None)
    if t_idx is not None and (c.goal_words or c.min_words):
        t_end = t_idx
        while t_end < len(rows) and int(rows[t_end]["mode"]) == 0x0E:
            t_end += 1
        p_goal = "big_key" if "big_key" in c.gains else ("pendant" if "pendants" in c.gains else "item")
        trial = ControllerSession(env); trial.load_state(blob)
        pre = BeamSpec(indoors=c.src_indoors, room=c.src_room_id, screen=c.src_screen_id, guide=_guide_from_rows(rows[:t_idx]), chords=chords, goal=p_goal, goal_mask=c.goal_mask, goal_words=c.goal_words or tuple((a, 0, v) for a, v in c.min_words), chunk=4, width=80, per_cell=8, max_frames=min(budget, max(320, t_idx + 200)), hp_weight=1.0 if allow_damage else 40.0, no_damage=not allow_damage, jobs=workers, smooth=False)
        try:
            play_beam(trial, pre, label=f"{label}_pickup")
            advance_dialogue(trial, max_frames=360, wait_for_text=90, reason=f"{label}_text")
            mid_pre = np.concatenate([prefix, trial.recorded_actions()]) if len(prefix) else trial.recorded_actions()
            post_rows = rows[t_end:]
            res = _run_parallel_tail(env, trial.save_state(), mid_pre, post_rows, c, _guide_from_rows(post_rows), workers=workers, chords=chords, hp0=hp0, allow_damage=allow_damage, budget=min(budget, max(320, len(post_rows) + 220)), label=f"{label}_post")
            if res is not None:
                return f"pickup_{res[0]}", res[1]
        except Exception:
            pass
    env.em.set_state(blob); ram = env.data.memory.blocks[0x7E0000]
    sub5_i = next((i for i, r in enumerate(rows) if int(r["mode"]) == 0x07 and int(r.get("sub", 0)) == 5), None)
    if int(ram[0x0468]) != 0 and _local_killable(ram) and sub5_i is not None and len(rows) - sub5_i >= 60:
        cleared = _clear_shutter_enemies(env, blob)
        if cleared is not None:
            sh_blob, sh_acts, _ = cleared
            post_i = next((i for i in range(sub5_i + 15, len(rows)) if int(rows[i]["sub"]) == 0 and abs(int(rows[i]["x"]) - int(rows[sub5_i]["x"])) + abs(int(rows[i]["y"]) - int(rows[sub5_i]["y"])) >= 64), sub5_i)
            tx, ty = int(rows[post_i]["x"]), int(rows[post_i]["y"])
            trial = ControllerSession(env); trial.load_state(sh_blob); r_now = trial.wram()
            door_spec = BeamSpec(indoors=c.src_indoors, room=c.src_room_id, screen=c.src_screen_id, guide=((_u16(r_now, 0x0022), _u16(r_now, 0x0020)), (int(rows[sub5_i]["x"]), int(rows[sub5_i]["y"])), (tx, ty)), chords=WALK_CHORDS, goal="region", goal_x=(tx - 16, tx + 16), goal_y=(ty - 16, ty + 16), chunk=4, width=64, per_cell=6, max_frames=240, hp_weight=4.0, jobs=workers, smooth=False)
            try:
                play_beam(trial, door_spec, label=f"{label}_door")
                mid_blob = trial.save_state()
                mid_pre = np.concatenate([prefix, sh_acts, trial.recorded_actions()]) if len(prefix) else np.concatenate([sh_acts, trial.recorded_actions()])
                r2 = trial.wram(); lx2, ly2 = _u16(r2, 0x0022), _u16(r2, 0x0020)
                join_i = min(range(sub5_i, len(rows)), key=lambda i: abs(int(rows[i]["x"]) - lx2) + abs(int(rows[i]["y"]) - ly2) + (0 if int(rows[i]["sub"]) == 0 else 50))
                post_rows = rows[join_i:]
                d_tail, _ = _try_direct_replay(env, mid_blob, bundle, hp0=hp0, allow_damage=allow_damage, max_frames=len(post_rows) + 240, rows_override=post_rows)
                if d_tail is not None:
                    return "shutter_direct", np.concatenate([mid_pre, d_tail])
                res = _run_parallel_tail(env, mid_blob, mid_pre, post_rows, c, _guide_from_rows(post_rows), workers=workers, chords=chords, hp0=hp0, allow_damage=allow_damage, budget=min(budget, max(480, len(post_rows) + 260)), label=f"{label}_post_sh")
                if res is not None:
                    return f"shutter_{res[0]}", res[1]
            except Exception:
                pass
    return None


def solve_tas_slice(
    session: ControllerSession, slice_path: str | Path, *,
    jobs: int = MAX_WORKERS, extra_chords: Sequence[str] = (),
    goal_override: str | None = None, goal_words: Sequence[tuple[int, int, int]] = (),
    max_frames: int | None = None, allow_damage: bool = True,
) -> SliceResult:
    """Solve one ALttP TAS slice: direct -> staged/seeded tail -> full."""
    bundle = load_slice_bundle(slice_path, goal_override=goal_override, goal_words=goal_words)
    workers, budget = max(1, min(int(jobs), MAX_WORKERS)), int(max_frames) if max_frames is not None else max(600, len(bundle.rows) + 420)
    chords = tuple(dict.fromkeys((*WALK_CHORDS, "A", "B", "U+B", "D+B", "L+B", "R+B", *extra_chords)))
    label, start_blob, hp0 = f"tas_leg_{bundle.leg_index:03d}", session.save_state(), int(session.wram()[0xF36D])
    direct, sync_seed = _try_direct_replay(session.env, start_blob, bundle, hp0=hp0, allow_damage=allow_damage, max_frames=budget)
    winner: tuple[str, np.ndarray] | None = ("direct_replay", direct) if direct is not None else None
    if winner is None and sync_seed is not None:
        s_blob, raw_idx, prefix = sync_seed
        tail_rows = bundle.rows[raw_idx:]
        res = _try_staged_solver(session.env, s_blob, prefix, tail_rows, bundle, workers=workers, chords=chords, hp0=hp0, allow_damage=allow_damage, budget=budget, label=f"{label}_seed") or _run_parallel_tail(session.env, s_blob, prefix, tail_rows, bundle.contract, _guide_from_rows(tail_rows, 12), workers=workers, chords=chords, hp0=hp0, allow_damage=allow_damage, budget=min(budget, max(320, len(tail_rows) + 220)), label=f"{label}_tail")
        if res is not None:
            winner = (f"seeded_{res[0]}", res[1])
    if winner is None:
        empty = np.zeros((0, 12), dtype=np.int8)
        winner = _try_staged_solver(session.env, start_blob, empty, bundle.rows, bundle, workers=workers, chords=chords, hp0=hp0, allow_damage=allow_damage, budget=budget, label=label) or _run_parallel_tail(session.env, start_blob, empty, bundle.rows, bundle.contract, bundle.guide, workers=workers, chords=chords, hp0=hp0, allow_damage=allow_damage, budget=budget, label=label)
    session.load_state(start_blob)
    if winner is None:
        raise TimeoutError(f"{label} ({bundle.path.name}): all strategies failed from {session.snapshot()}")
    strategy, actions = winner
    session.step_actions(actions, reason=f"{label}_{strategy}")
    sm = read_ram_summary(session.env.get_ram())
    return SliceResult(str(bundle.path), bundle.leg_index, strategy, int(len(actions)), hp0, int(sm["hp"]), int(sm["room_id"]), int(sm["screen_id"]), bool(sm["indoors"]), np.asarray(actions, dtype=np.int8), sm)


def save_checkpoint_state(session: ControllerSession, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(session.save_state()))
    return path


def chain_tas_slices(
    session: ControllerSession, slice_paths: Sequence[str | Path], *,
    out_dir: str | Path | None = None, jobs: int = MAX_WORKERS,
    extra_chords: Sequence[str] = (), allow_damage: bool = True,
) -> list[SliceResult]:
    """Chain ordered TAS slices, saving per-leg ``.npz`` and ``.state`` checkpoints."""
    dest = Path(out_dir) if out_dir is not None else None
    if dest is not None:
        dest.mkdir(parents=True, exist_ok=True)
    results, progress = [], []
    for slice_path in slice_paths:
        res = solve_tas_slice(session, slice_path, jobs=jobs, extra_chords=extra_chords, allow_damage=allow_damage)
        results.append(res)
        if dest is not None:
            stem = Path(res.slice_path).stem
            np.savez_compressed(dest / f"{stem}.npz", actions=res.actions)
            save_checkpoint_state(session, dest / f"{stem}.state")
            progress.append({"leg_index": res.leg_index, "slice": stem, "strategy": res.strategy, "frames": res.frames, "hp_start": res.hp_start, "hp_end": res.hp_end, "indoors_end": res.indoors_end, "room_end": f"0x{res.room_end:04X}", "screen_end": f"0x{res.screen_end:02X}", "gloves": res.summary.get("gloves"), "big_key": res.summary.get("big_key"), "keys": res.summary.get("keys"), "pendants": res.summary.get("pendants")})
            (dest / "progress.json").write_text(json.dumps(progress, indent=2) + "\n", encoding="utf-8")
    return results


def play_tas_slice_leg(
    session: ControllerSession, slice_path: str | Path, *,
    jobs: int = MAX_WORKERS, extra_chords: Sequence[str] = (),
    goal_override: str | None = None, goal_words: Sequence[tuple[int, int, int]] = (),
    max_frames: int | None = None, allow_damage: bool = True,
) -> SliceResult:
    """Splice ``skill`` executor (``alttp.routes.light_world.tas_runner:play_tas_slice_leg``)."""
    return solve_tas_slice(session, slice_path, jobs=jobs, extra_chords=extra_chords, goal_override=goal_override, goal_words=goal_words, max_frames=max_frames, allow_damage=allow_damage)


__all__ = [
    "MAX_WORKERS", "SliceBundle", "SliceContract", "SliceResult", "advance_dialogue",
    "chain_tas_slices", "contract_satisfied", "infer_slice_contract", "load_slice_bundle",
    "play_tas_slice_leg", "save_checkpoint_state", "snes12_mask_to_row", "solve_tas_slice",
]
