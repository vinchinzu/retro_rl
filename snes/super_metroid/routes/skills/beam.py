"""Parallel beam search over held-button chords from a live snapshot.

One search kit for movement legs. Promoted from the V8 First Missiles
experiments (``recordings/speed_benchmarks/v8_first_missiles_sonnet/beam.py``,
three rooms cut) with the spawn pool and fast ``em.step`` loop of
``combat.phantoon.search_phantoon_fight``.

A node is a snapshot plus the chord path that reached it. Workers restore,
play each chord for ``chunk`` frames and report RAM features; the parent ranks
children by progress along a guide polyline (a human or TAS line through the
room) and keeps a beam that stays diverse by position cell. The guide only
steers the ranking: the ROM decides what each chord does, so the same spec
re-plans from any entry pose, RNG or energy.

Nothing writes RAM. :func:`play_beam` replays the winning buttons through the
caller's session, so the master tape records them and the power-on proof
covers them like any other Skill.
"""

from __future__ import annotations

import math
import multiprocessing
import os
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from super_metroid.ram import SuperMetroidState
from super_metroid.routes.runtime import ControllerSession

# SNES-12 order used by every tape in this package.
_NAMES = ("B", "Y", "SELECT", "START", "UP", "DOWN", "LEFT", "RIGHT", "A", "X", "L", "R")
_SHORT = {"U": "UP", "D": "DOWN", "L": "LEFT", "R": "RIGHT", "SE": "SELECT", "ST": "START", "l": "L", "r": "R"}


def chord(text: str) -> np.ndarray:
    """``"L+B+A"`` -> one SNES-12 action row; ``"-"`` is idle. ``l``/``r`` are shoulders."""
    row = np.zeros(12, dtype=np.int8)
    if text in ("", "-"):
        return row
    for part in text.split("+"):
        row[_NAMES.index(_SHORT.get(part, part))] = 1
    return row


@dataclass(frozen=True)
class BeamSpec:
    """What one leg search is after. Coordinates are room pixels."""

    room: int
    guide: tuple[tuple[int, int], ...]
    chords: tuple[str, ...]
    goal_x: tuple[int, int]
    goal_y: tuple[int, int]
    goal: str = "region"  # "region": ordinary gameplay in the box; "door": transition starts in the box
    goal_grounded: bool = False  # region goal also needs no vertical motion
    chunk: int = 3
    width: int = 200
    per_cell: int = 25
    tube: float = 48.0
    speed_weight: float = 6.0
    energy_weight: float = 25.0
    max_frames: int = 900
    extra_frames: int = 9  # keep expanding this long after the first hit
    jobs: int = 0  # 0 = cpu_count - 4


@dataclass(frozen=True)
class BeamHit:
    frames: int
    actions: np.ndarray
    energy: int
    features: dict[str, Any]


# ---------------------------------------------------------------- worker side
_WORKER: dict[str, Any] = {}


def _init(spec: BeamSpec) -> None:
    from super_metroid.dev.common import make_dev_env

    env = make_dev_env()
    env.reset()
    _WORKER.update(env=env, spec=spec, chords=[chord(c) for c in spec.chords])


def _u16(ram: Any, addr: int) -> int:
    return int(ram[addr]) | int(ram[addr + 1]) << 8


def _features(env: Any) -> dict[str, Any]:
    env.data.update_ram()
    ram = env.get_ram()
    return {
        "x": _u16(ram, 0x0AF6) + _u16(ram, 0x0AF8) / 65536,
        "y": _u16(ram, 0x0AFA) + _u16(ram, 0x0AFC) / 65536,
        "gs": _u16(ram, 0x0998), "room": _u16(ram, 0x079B), "E": _u16(ram, 0x09C2),
        "pose": _u16(ram, 0x0A1C), "vdir": _u16(ram, 0x0B36) & 0xFF, "mx": _u16(ram, 0x0B3C) & 0xFF,
        "spd": _u16(ram, 0x0B42) + _u16(ram, 0x0B44) / 65536 + _u16(ram, 0x0B46) + _u16(ram, 0x0B48) / 65536,
        "yspd": _u16(ram, 0x0B2E) + _u16(ram, 0x0B2C) / 65536,
    }


def is_goal(spec: BeamSpec, f: dict[str, Any]) -> bool:
    in_box = spec.goal_x[0] <= f["x"] <= spec.goal_x[1] and spec.goal_y[0] <= f["y"] <= spec.goal_y[1]
    if spec.goal == "door":
        return f["room"] == spec.room and f["gs"] in (9, 11) and in_box
    if spec.goal == "region":
        grounded = f["vdir"] == 0 and f["yspd"] == 0
        return f["room"] == spec.room and f["gs"] == 8 and in_box and (grounded or not spec.goal_grounded)
    raise ValueError(f"unknown beam goal {spec.goal!r}")


def _step(env: Any, action: np.ndarray) -> dict[str, Any]:
    env.em.set_button_mask(action, 0)
    env.em.step()
    return _features(env)


def _expand(job: tuple[int, bytes, int | None]) -> tuple[int, bytes, list[tuple[int, int | None, dict[str, Any]]]]:
    """Replay the node's last chord from its parent, then try every chord once."""
    key, blob, last = job
    env, spec, chords = _WORKER["env"], _WORKER["spec"], _WORKER["chords"]
    em = env.em
    em.set_state(blob)
    if last is not None:
        for _ in range(spec.chunk):
            _step(env, chords[last])
        blob = em.get_state()
    children = []
    for idx, act in enumerate(chords):
        em.set_state(blob)
        hit = None
        feat: dict[str, Any] = {}
        for n in range(spec.chunk):
            feat = _step(env, act)
            if is_goal(spec, feat):
                hit = n + 1
                break
            if feat["gs"] != 8 or feat["E"] <= 0:
                break
        children.append((idx, hit, feat))
    return key, blob, children


# ---------------------------------------------------------------- parent side
def _progress(spec: BeamSpec, cum: list[float], seg: int, x: float, y: float) -> tuple[float, int, float]:
    """Arc length of the nearest guide point within a few segments of ``seg``."""
    best = None
    for j in range(max(0, seg - 1), min(len(spec.guide) - 1, seg + 3)):
        (ax, ay), (bx, by) = spec.guide[j], spec.guide[j + 1]
        dx, dy = bx - ax, by - ay
        ln = math.hypot(dx, dy) or 1.0
        t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / (ln * ln)))
        dist = math.hypot(x - ax - t * dx, y - ay - t * dy)
        along = cum[j] + t * ln
        if dist <= spec.tube and (best is None or along - dist > best[0] - best[2]):
            best = (along, j, dist)
    if best is None:
        ax, ay = spec.guide[seg]
        return cum[seg] - 200.0, seg, math.hypot(x - ax, y - ay)
    return best


def beam_search(start: bytes, spec: BeamSpec, *, keep: int = 8, log: Callable[[str], None] | None = None) -> list[BeamHit]:
    """Goal hits from ``start``, fewest frames first (then most energy, most speed)."""
    cum = [0.0]
    for (ax, ay), (bx, by) in zip(spec.guide, spec.guide[1:]):
        cum.append(cum[-1] + math.hypot(bx - ax, by - ay))
    k = spec.chunk
    jobs = spec.jobs or max(1, (os.cpu_count() or 8) - 4)
    # frontier node: (parent blob, last chord, chord path, guide segment)
    frontier: list[tuple[bytes, int | None, tuple[int, ...], int]] = [(start, None, (), 0)]
    seen: dict[tuple, int] = {}
    hits: list[tuple[int, tuple[int, ...], int, dict[str, Any]]] = []
    first_hit: int | None = None
    energy0: int | None = None
    depth = 0
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(jobs, initializer=_init, initargs=(spec,)) as pool:
        while frontier and depth * k < spec.max_frames:
            results = pool.map(_expand, [(i, node[0], node[1]) for i, node in enumerate(frontier)])
            cands = []
            for i, blob, children in results:
                path, seg = frontier[i][2], frontier[i][3]
                for idx, hit, f in children:
                    if energy0 is None:
                        energy0 = int(f["E"])
                    newpath = path + (idx,)
                    if hit is not None:
                        frames = len(path) * k + hit
                        hits.append((frames, newpath, int(f["E"]), f))
                        first_hit = frames if first_hit is None else min(first_hit, frames)
                        continue
                    if f["gs"] != 8 or f["E"] <= 0 or f["room"] != spec.room:
                        continue
                    along, j, dist = _progress(spec, cum, seg, f["x"], f["y"])
                    run = spec.guide[j + 1][0] - spec.guide[j][0]
                    fall = spec.guide[j + 1][1] - spec.guide[j][1]
                    if abs(fall) > abs(run):
                        bonus = spec.speed_weight * f["yspd"] * (1 if (fall > 0) == (f["vdir"] == 2) else 0)
                    else:
                        bonus = spec.speed_weight * f["spd"] * (1 if abs(run) > 4 else 0)
                    score = along - 0.35 * dist + bonus - spec.energy_weight * max(0, energy0 - int(f["E"]))
                    key = (int(f["x"] // 3), int(f["y"] // 3), f["pose"], f["vdir"],
                           int(f["spd"] * 2), int(f["yspd"] * 2), f["mx"], f["E"])
                    cands.append((score, key, blob, idx, newpath, j))
            depth += 1
            if first_hit is not None and depth * k >= first_hit + spec.extra_frames:
                break
            cands.sort(key=lambda c: -c[0])
            frontier, cells, used = [], {}, set()
            for score, key, blob, idx, path, j in cands:
                if key in used or (depth * k > 45 and seen.get(key, 1 << 30) < depth - 2):
                    continue
                cell = (key[0] // 8, key[1] // 8)
                if cells.get(cell, 0) >= spec.per_cell:
                    continue
                used.add(key)
                seen.setdefault(key, depth)
                cells[cell] = cells.get(cell, 0) + 1
                frontier.append((blob, idx, path, j))
                if len(frontier) >= spec.width:
                    break
            if log and depth % 20 == 0 and cands:
                top = cands[0]
                log(f"  beam depth {depth} f={depth * k} width={len(frontier)} best={top[0]:.1f} "
                    f"xy=({top[1][0] * 3},{top[1][1] * 3}) pose={top[1][2]} seg={top[5]}")
    hits.sort(key=lambda h: (h[0], -h[2], -h[3]["spd"]))
    table = [chord(c) for c in spec.chords]
    out = []
    for frames, path, energy, f in hits[:keep]:
        actions = np.concatenate([np.repeat(table[i][None], k, axis=0) for i in path])[:frames]
        out.append(BeamHit(frames, actions, energy, f))
    if log:
        log(f"  beam: {len(hits)} goal hits, first at {out[0].frames if out else None}f, depth {depth}")
    return out


def play_beam(session: ControllerSession, spec: BeamSpec, *, label: str) -> SuperMetroidState:
    """Search from the session's live snapshot and play the fastest hit through it."""
    env = getattr(session, "env", None)
    if env is None:
        raise RuntimeError(f"{label}: beam search needs a session with an emulator (.env)")
    hits = beam_search(env.em.get_state(), spec, keep=1, log=lambda line: print(f"[{label}]{line}", flush=True))
    if not hits:
        raise TimeoutError(f"{label}: beam found no goal within {spec.max_frames}f from {session.state}")
    for action in hits[0].actions:
        session.step(action, label)
    st = session.state
    in_box = spec.goal_x[0] <= st.samus_x <= spec.goal_x[1] and spec.goal_y[0] <= st.samus_y <= spec.goal_y[1]
    if not (in_box or (spec.goal == "door" and st.room_id != spec.room)):
        raise RuntimeError(f"{label}: live replay left the beam plan: {st}")
    return st


__all__ = ["BeamHit", "BeamSpec", "beam_search", "chord", "is_goal", "play_beam"]
