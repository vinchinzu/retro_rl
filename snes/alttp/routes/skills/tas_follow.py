"""Clear an ALttP room or overworld screen by following a TAS slice.

Searches shifted movie inputs ``(-4, -2, -1, 0, 1, 2, 4)`` plus fallback chords,
ranking candidates by distance to the reference trace ``(x, y, layer, mode)``
so JP/USA and bsnes/snes9x lag differences are absorbed automatically.

Steps compose as :class:`Follow`, :class:`Replay`, and :class:`Finish` (handing
the tail to :func:`alttp.routes.skills.beam.beam_search`). Nothing writes RAM.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import multiprocessing
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, NamedTuple, Sequence

import numpy as np

from alttp.routes.runtime import ControllerSession, make_alttp_env, rollout_jobs
from alttp.routes.skills.beam import BeamSpec, COMBAT_CHORDS, WALK_CHORDS, beam_search, chord

# Canonical slice columns matching tas/slices/<movie>/*.json.
FIELDS: tuple[str, ...] = (
    "pad", "mode", "sub", "indoors", "room_id", "screen_id", "layer",
    "x", "x_sub", "y", "y_sub", "dir", "link_state",
)
# SNES joypad word bits 15..4 -> SNES-12 (B, Y, SELECT, START, U, D, L, R, A, X, L, R).
_PAD_BITS = (15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4)
MOVE_CHORDS: tuple[str, ...] = COMBAT_CHORDS
_TRANSITION_MODES = frozenset({0x06, 0x08, 0x0B, 0x0F, 0x10})


class TracePose(NamedTuple):
    """Per-frame ALttP trace pose compared between live ROM and TAS slice."""

    x: float; y: float; layer: int; mode: int; sub: int; direction: int; link_state: int


def pose_cost(a: TracePose, b: TracePose) -> float:
    """Weighted distance to the TAS trace on ``(x, y, layer, mode, sub, dir, state)``."""
    return (
        abs(a.x - b.x) + abs(a.y - b.y)
        + (40.0 if a.layer != b.layer else 0.0) + (25.0 if a.mode != b.mode else 0.0)
        + (8.0 if a.sub != b.sub else 0.0) + (4.0 if a.direction != b.direction else 0.0)
        + (6.0 if a.link_state != b.link_state else 0.0)
    )


def pad_action(pad: int | Sequence[int]) -> np.ndarray:
    """Convert a 16-bit SNES joypad word (or 12-bit row) into SNES-12 ``int8``."""
    if isinstance(pad, (list, tuple, np.ndarray)):
        arr = np.asarray(pad, dtype=np.int8)
        if arr.shape != (12,):
            raise ValueError(f"expected 12-button row, got shape {arr.shape}")
        return arr
    word = int(pad)
    return np.array([(word >> bit) & 1 for bit in _PAD_BITS], dtype=np.int8)


def _pad_to_word(pad: int | Sequence[int]) -> int:
    if not isinstance(pad, (list, tuple, np.ndarray)):
        return int(pad)
    return sum((1 << bit) for bit, pressed in zip(_PAD_BITS, pad) if int(pressed))


def row_pose(row: Mapping[str, Any]) -> TracePose:
    return TracePose(
        float(row["x"]) + float(row.get("x_sub", 0)) / 256.0,
        float(row["y"]) + float(row.get("y_sub", 0)) / 256.0,
        int(row.get("layer", 0)), int(row["mode"]), int(row.get("sub", 0)),
        int(row.get("dir", 0)), int(row.get("link_state", 0)),
    )


def _is_exit_row(row: Mapping[str, Any], indoors: bool, room_id: int, screen_id: int) -> bool:
    if bool(row["indoors"]) != indoors or int(row["mode"]) in _TRANSITION_MODES:
        return True
    return (int(row["room_id"]) != room_id) if indoors else (int(row["screen_id"]) != screen_id)


@dataclass(frozen=True)
class TasLeg:
    """One ALttP room or overworld screen slice parsed from a TAS trace JSON."""

    indoors: bool; room_id: int; screen_id: int
    raw_pads: tuple[int, ...]; raw: tuple[TracePose, ...]
    states: tuple[TracePose, ...]; pads: tuple[int, ...]; frames: tuple[int, ...]
    tail: tuple[int, ...]; entry: TracePose
    dest_indoors: bool; dest_room_id: int; dest_screen_id: int

    @classmethod
    def from_rows(
        cls,
        rows: Sequence[Mapping[str, Any]],
        *,
        indoors: bool | None = None,
        room_id: int | None = None,
        screen_id: int | None = None,
    ) -> TasLeg:
        if not rows:
            raise ValueError("TasLeg requires at least one frame row")
        first, last = rows[0], rows[-1]
        ind = bool(first["indoors"]) if indoors is None else bool(indoors)
        rid = int(first["room_id"]) if room_id is None else int(room_id)
        sid = int(first["screen_id"]) if screen_id is None else int(screen_id)
        exit_idx = next((i for i, r in enumerate(rows) if _is_exit_row(r, ind, rid, sid)), len(rows))
        poses = tuple(row_pose(r) for r in rows)
        pad_words = tuple(_pad_to_word(r["pad"]) for r in rows)
        states, pads, frames, prev = [], [], [], None
        for i in range(exit_idx):
            key = (poses[i], pad_words[i])
            if key == prev:
                continue
            prev = key
            states.append(poses[i])
            pads.append(pad_words[i])
            frames.append(i)
        return cls(
            ind, rid, sid, pad_words[:exit_idx], poses[: min(exit_idx + 1, len(poses))],
            tuple(states), tuple(pads), tuple(frames),
            pad_words[exit_idx:-1] if exit_idx < len(pad_words) else (),
            poses[-1], bool(last["indoors"]), int(last["room_id"]), int(last["screen_id"]),
        )

    @classmethod
    def load(cls, path: str | Path) -> TasLeg:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        fields = list(data["fields"])
        lsb12 = data.get("schema_kind") == "alttp_tas_slice" or data.get("pad_encoding") == "snes12_lsb"
        rows = [dict(zip(fields, frame)) for frame in data["frames"]]
        if lsb12:
            for r in rows:
                p = r["pad"]
                if isinstance(p, int):
                    r["pad"] = tuple((p >> i) & 1 for i in range(12))
        return cls.from_rows(
            rows, indoors=data.get("indoors"), room_id=data.get("room_id"), screen_id=data.get("screen_id"),
        )


@dataclass(frozen=True)
class Follow:
    """Search from seeds to trace index ``goal`` (``None``: exit the leg)."""

    goal: int | None = None
    near: float = 18.0
    chunk: int = 2
    width: int = 240
    per_cell: int = 16
    shifts: tuple[int, ...] = (-4, -2, -1, 0, 1, 2, 4)
    chords: tuple[str, ...] = WALK_CHORDS
    max_frames: int = 520
    retries: tuple[tuple[float, int, int], ...] = ()
    pickups: tuple[tuple[int, int, int], ...] = ()  # (trace_idx, wram_addr, min_rise)
    stall: int = 160
    no_damage: bool = False


@dataclass(frozen=True)
class Replay:
    """Play verbatim slice pads from every seed at several start offsets."""

    goal: int
    near: float = 6.0
    offsets: tuple[int, ...] = (-3, -2, -1, 0, 1, 2, 3)


@dataclass(frozen=True)
class Finish:
    """Hand surviving seeds to chord beam legs to finish the room/screen."""

    legs: tuple[BeamSpec, ...]
    seeds: int = 2
    kept: int = 3


class Seed(NamedTuple):
    blob: bytes
    tau: int
    actions: np.ndarray


# ---------------------------------------------------------------- worker side
_WORKER: dict[str, Any] = {}


def _u16(ram: bytes | bytearray, addr: int) -> int:
    return int(ram[addr]) | (int(ram[addr + 1]) << 8)


def _live(env: Any) -> tuple[TracePose, bool, int, int, int, int, int]:
    """Read ``(pose, indoors, room, screen, hp, carry, shutter)`` from WRAM."""
    ram = env.data.memory.blocks[0x7E0000]
    pose = TracePose(
        _u16(ram, 0x0022) + int(ram[0x002B]) / 256.0,
        _u16(ram, 0x0020) + int(ram[0x002A]) / 256.0,
        int(ram[0x00EE]), int(ram[0x0010]), int(ram[0x0011]),
        int(ram[0x002F]), int(ram[0x005D]),
    )
    return (
        pose, bool(ram[0x001B]), _u16(ram, 0x00A0), int(ram[0x008A]),
        int(ram[0xF36D]), int(ram[0x0308]), int(ram[0x0468]),
    )


def _step(env: Any, action: np.ndarray) -> None:
    env.em.set_button_mask(action, 0)
    env.em.step()


def _init(ref: TasLeg) -> None:
    env = make_alttp_env("NONE")
    env.reset()
    _WORKER.update(env=env, ref=ref)


def _in_leg(ref: TasLeg, indoors: bool, room: int, screen: int, mode: int) -> bool:
    if mode == 0x12 or indoors != ref.indoors:
        return False
    return (room == ref.room_id and mode == 0x07) if ref.indoors else (screen == ref.screen_id and mode == 0x09)


def _expand(job: tuple[int, bytes, np.ndarray | None, int, Follow]) -> tuple[int, bytes, list[tuple[Any, ...]]]:
    key, blob, last, tau, step = job
    env, ref = _WORKER["env"], _WORKER["ref"]
    if last is not None:
        env.em.set_state(blob)
        for action in last:
            _step(env, action)
        blob = bytes(env.em.get_state())
    n = len(ref.states)
    moves = [
        np.stack([pad_action(ref.pads[min(tau + shift + m, n - 1)]) for m in range(step.chunk)])
        for shift in step.shifts if 0 <= tau + shift < n
    ]
    moves += [np.repeat(chord(text)[None], step.chunk, axis=0) for text in step.chords]
    hp0 = int(env.data.memory.blocks[0x7E0000][0xF36D]) if step.no_damage else 0
    children, seen = [], set()
    for move in moves:
        sig = move.tobytes()
        if sig in seen:
            continue
        seen.add(sig)
        env.em.set_state(blob)
        exited, damaged, hp_prev = None, False, hp0
        pose, indoors, room, screen, hp, carry, shutter = _live(env)
        for m, action in enumerate(move):
            _step(env, action)
            pose, indoors, room, screen, hp, carry, shutter = _live(env)
            if hp <= 0 or pose.mode == 0x12 or (step.no_damage and hp < hp_prev):
                damaged = True
                break
            hp_prev = hp
            if not _in_leg(ref, indoors, room, screen, pose.mode):
                exited = m + 1
                break
        if damaged:
            continue
        if exited is not None:
            if tau >= max(0, n - 45) and pose.mode in (0x06, 0x07, 0x08, 0x09, 0x0B, 0x0F, 0x10):
                children.append((move[:exited], True, 0, 0.0, None))
            continue
        window = range(max(0, tau - 6), min(n, tau + step.chunk + 5))
        best = min(window, key=lambda j: (pose_cost(pose, ref.states[j]) - 0.8 * (j - tau), -j))
        if step.pickups:
            ram = env.data.memory.blocks[0x7E0000]
            if any(best >= at and int(ram[addr]) < need for at, addr, need in step.pickups):
                continue
        node = (
            int(pose.x // 2), int(pose.y // 2), pose.layer, pose.mode, pose.sub,
            pose.direction, pose.link_state, best // 2, carry, shutter,
        )
        children.append((move, False, best, pose_cost(pose, ref.states[best]), node))
    return key, blob, children


def _replay_trial(job: tuple[int, bytes, int, int, int, float]) -> tuple[int, float, np.ndarray] | None:
    key, blob, tau, offset, goal, near = job
    env, ref = _WORKER["env"], _WORKER["ref"]
    env.em.set_state(blob)
    first, last = ref.frames[tau] + offset, ref.frames[goal]
    if first < 0 or first >= last:
        return None
    used, close = [], first
    for frame in range(first, min(last + 8, len(ref.raw_pads))):
        action = pad_action(ref.raw_pads[frame])
        _step(env, action)
        used.append(action)
        pose, indoors, room, screen, hp, *_ = _live(env)
        if hp <= 0 or not _in_leg(ref, indoors, room, screen, pose.mode):
            return None
        if frame >= last - 8:
            dist = pose_cost(pose, ref.states[goal])
            if dist <= near:
                return key, dist, np.stack(used)
        expected = ref.raw[min(frame + 1, len(ref.raw) - 1)]
        if abs(pose.x - expected.x) + abs(pose.y - expected.y) < 12:
            close = frame
        elif frame - close > 25:
            return None
    return None


# ---------------------------------------------------------------- parent side
def _follow(pool: Any, seeds: list[Seed], ref: TasLeg, step: Follow) -> tuple[list[tuple[Any, ...]], int]:
    final = step.goal is None
    empty = np.zeros((0, 12), dtype=np.int8)
    frontier = [(s.blob, None, s.tau, s.actions if len(s.actions) else empty) for s in seeds]
    hits, first, furthest, furthest_at = [], None, 0, 0
    for depth in range(max(1, step.max_frames // max(1, step.chunk))):
        jobs = [(i, blob, move, tau, step) for i, (blob, move, tau, _) in enumerate(frontier)]
        candidates = []
        for i, blob, children in pool.map(_expand, jobs, chunksize=1):
            path = frontier[i][3]
            for move, exited, tau, dist, node in children:
                actions = np.concatenate([path, move])
                if exited:
                    if final:
                        hits.append((len(actions), actions))
                        first = depth if first is None else first
                    continue
                if not final and tau >= step.goal and dist <= step.near:
                    hits.append((len(actions) + 1.5 * dist, tau, blob, move, actions))
                    first = depth if first is None else first
                candidates.append((tau - min(dist, 150.0) / 4.0, node, blob, move, tau, actions))
        if (first is not None and (depth - first) * step.chunk >= (24 if final else 14)) or not candidates:
            break
        candidates.sort(key=lambda c: -c[0])
        reach = max(c[4] for c in candidates)
        if reach > furthest:
            furthest, furthest_at = reach, depth
        elif (depth - furthest_at) * step.chunk > step.stall and first is None:
            break
        frontier, used, cells = [], set(), {}
        for _, node, blob, move, tau, actions in candidates:
            if node in used:
                continue
            cell = (node[0] // 4, node[1] // 4, node[2], node[7] // 4)
            if cells.get(cell, 0) >= step.per_cell:
                continue
            used.add(node)
            cells[cell] = cells.get(cell, 0) + 1
            frontier.append((blob, move, tau, actions))
            if len(frontier) >= step.width:
                break
    hits.sort(key=lambda h: h[0])
    return hits, furthest


def _materialize(env: Any, blob: bytes, actions: np.ndarray) -> tuple[bytes, tuple[Any, ...]]:
    env.em.set_state(blob)
    for action in actions:
        _step(env, action)
    return bytes(env.em.get_state()), _live(env)


def _seeds_from(env: Any, hits: list[tuple[Any, ...]], limit: int = 96) -> list[Seed]:
    seeds, seen = [], set()
    for _, tau, parent, move, actions in hits:
        blob, live = _materialize(env, parent, move)
        pose, _, _, _, hp, carry, shutter = live
        key = (int(pose.x * 2), int(pose.y * 2), pose.layer, pose.direction, pose.link_state, tau, hp, carry, shutter)
        if key in seen:
            continue
        seen.add(key)
        seeds.append(Seed(blob, tau, actions))
        if len(seeds) >= limit:
            break
    return seeds


def _replay(pool: Any, env: Any, seeds: list[Seed], step: Replay, limit: int = 96) -> list[Seed]:
    jobs = [(i, s.blob, s.tau, off, step.goal, step.near) for i, s in enumerate(seeds) for off in step.offsets if s.tau < step.goal]
    found = sorted((r for r in pool.map(_replay_trial, jobs) if r is not None), key=lambda r: len(seeds[r[0]].actions) + len(r[2]) + r[1])
    out = []
    for i, _, used in found[:limit]:
        blob, _ = _materialize(env, seeds[i].blob, used)
        out.append(Seed(blob, step.goal, np.concatenate([seeds[i].actions, used])))
    return out


def _finish(env: Any, seeds: list[Seed], step: Finish, label: str) -> list[tuple[int, np.ndarray]]:
    frontier = [(s.blob, s.actions) for s in seeds[: step.seeds]]
    for number, spec in enumerate(step.legs, start=1):
        found = [(len(act) + hit.frames, -hit.hp, blob, act, hit) for blob, act in frontier for hit in beam_search(blob, spec, keep=16)]
        if not found:
            raise TimeoutError(f"{label}: finish leg {number} found no route")
        found.sort(key=lambda item: (item[0], item[1]))
        if number == len(step.legs):
            return [(frames, np.concatenate([act, hit.actions])) for frames, _, _, act, hit in found]
        frontier, seen = [], set()
        for _, _, blob, act, hit in found:
            key = (round(hit.features["x"] / 3), round(hit.features["y"] / 3), hit.features["layer"])
            if key in seen:
                continue
            seen.add(key)
            state, _ = _materialize(env, blob, hit.actions)
            frontier.append((state, np.concatenate([act, hit.actions])))
            if len(frontier) >= step.kept:
                break
    raise ValueError("Finish needs at least one BeamSpec leg")


def _through_exit(
    env: Any, start: bytes, actions: np.ndarray, ref: TasLeg,
    dest_indoors: bool, dest_room: int | None, dest_screen: int | None,
) -> tuple[int, float, np.ndarray] | None:
    env.em.set_state(start)
    for action in actions:
        _step(env, action)
    idle, tail = chord("-"), []
    for k in range(480):
        pose, indoors, room, screen, hp, *_ = _live(env)
        if hp <= 0 or pose.mode == 0x12:
            return None
        loc_ok = indoors == dest_indoors and (
            (dest_room is None or room == dest_room) if dest_indoors else (dest_screen is None or screen == dest_screen)
        )
        if pose.mode in (0x07, 0x09) and pose.sub == 0 and loc_ok:
            buttons = np.concatenate([actions, np.stack(tail)]) if tail else actions
            return len(buttons), pose_cost(pose, ref.entry), buttons
        action = pad_action(ref.tail[k]) if k < len(ref.tail) else idle
        _step(env, action)
        tail.append(action)
    return None


def play_tas_follow(
    session: ControllerSession, tas_leg: TasLeg, steps: Sequence[Follow | Replay | Finish], *,
    dest_indoors: bool | None = None, dest_room: int | None = None, dest_screen: int | None = None,
    label: str = "tas_follow", jobs: int = 0, gap_weight: float = 2.0, join: int = 0,
) -> SimpleNamespace:
    """Follow ``tas_leg`` from ``session``'s live frame and replay the winner."""
    if not steps or not (isinstance(steps[-1], Finish) or getattr(steps[-1], "goal", 0) is None):
        raise ValueError(f"{label}: the last step must exit the leg (Finish or Follow(goal=None))")
    d_ind = tas_leg.dest_indoors if dest_indoors is None else bool(dest_indoors)
    d_room = (tas_leg.dest_room_id if dest_room is None else int(dest_room)) if d_ind else None
    d_scr = (tas_leg.dest_screen_id if dest_screen is None else int(dest_screen)) if not d_ind else None

    start = session.save_state()
    entry_ram = session.wram()
    resolved = [
        replace(step, pickups=tuple((at, addr, int(entry_ram[addr]) + rise) for at, addr, rise in step.pickups))
        if isinstance(step, Follow) and step.pickups else step
        for step in steps
    ]
    tau = 0
    if join > 0 and tas_leg.states:
        live_pose = _live(session.env)[0]
        tau = min(range(min(join, len(tas_leg.states))), key=lambda j: pose_cost(live_pose, tas_leg.states[j]))

    seeds = [Seed(start, tau, np.zeros((0, 12), dtype=np.int8))]
    exits: list[tuple[Any, ...]] = []
    best: tuple[int, float, np.ndarray] | None = None
    ctx = multiprocessing.get_context("spawn")
    try:
        with ctx.Pool(rollout_jobs(jobs), initializer=_init, initargs=(tas_leg,)) as pool:
            for number, step in enumerate(resolved, start=1):
                if isinstance(step, Finish):
                    exits = _finish(session.env, seeds, step, label)
                elif isinstance(step, Replay):
                    seeds = _replay(pool, session.env, seeds, step)
                    if not seeds:
                        raise TimeoutError(f"{label}: step {number} replay to {step.goal} lost the trace")
                else:
                    hits, furthest = _follow(pool, seeds, tas_leg, step)
                    for near, width, per_cell in step.retries:
                        if hits:
                            break
                        hits, furthest = _follow(pool, seeds, tas_leg, replace(step, near=near, width=width, per_cell=per_cell))
                    if not hits:
                        raise TimeoutError(f"{label}: step {number} to {step.goal} stalled at {furthest}/{len(tas_leg.states)}")
                    if step.goal is None:
                        exits = hits
                    else:
                        seeds = _seeds_from(session.env, hits)
        for _, actions in exits[:200]:
            got = _through_exit(session.env, start, actions, tas_leg, d_ind, d_room, d_scr)
            if got is not None and (best is None or got[0] + gap_weight * got[1] < best[0] + gap_weight * best[1]):
                best = got
    finally:
        session.load_state(start)

    if best is None:
        raise TimeoutError(f"{label}: no exit hit settled in destination")
    frames, gap, buttons = best
    session.step_actions(buttons, reason=label)
    return SimpleNamespace(frames=frames, entry_gap=gap, actions=buttons)


__all__ = [
    "FIELDS", "Finish", "Follow", "MOVE_CHORDS", "Replay", "Seed",
    "TasLeg", "TracePose", "pad_action", "play_tas_follow", "pose_cost", "row_pose",
]
