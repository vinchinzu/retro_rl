"""Fastcore parallel beam search and segment chaining toolkit for DKC SNES Clean runs.

All segments chain strictly from a cold power-on (``retro.State.NONE``) seed with
zero RAM writes and zero state loads during final playback. Intermediate segment
checkpoints are stored under ``snes/donkey_kong_country/logs/route_build/``.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from retro_harness.fastcore import StateSlots, make_fast_env
from retro_harness.fastcore.pool import (
    SearchContext,
    get_pool,
    make_state_slots,
    worker_ctx,
    worker_env,
)
from retro_harness.search import SnesFastFactory, chord, chord_cycle, expand_chords

ROOT = Path(__file__).resolve().parent
GAME = "DonkeyKongCountry-Snes"
ROM_PATH = ROOT / "custom_integrations" / GAME / "rom.sfc"
BUILD_DIR = ROOT / "logs" / "route_build"

# Button indices in SNES 12-button layout:
# ("B", "Y", "SELECT", "START", "UP", "DOWN", "LEFT", "RIGHT", "A", "X", "L", "R")
BTN_B, BTN_Y, BTN_SELECT, BTN_START = 0, 1, 2, 3
BTN_UP, BTN_DOWN, BTN_LEFT, BTN_RIGHT = 4, 5, 6, 7
BTN_A, BTN_X, BTN_L, BTN_R = 8, 9, 10, 11


def u16(ram: bytes | memoryview, addr: int) -> int:
    return int(ram[addr]) | (int(ram[addr + 1]) << 8)


def s16(ram: bytes | memoryview, addr: int) -> int:
    v = u16(ram, addr)
    return v - 65536 if v >= 32768 else v


def active_kong_pos(ram: bytes | memoryview) -> tuple[int, int, int]:
    """Return ``(x, y, act_state)`` for the currently active Kong."""
    kong = int(ram[0x056F])
    if kong == 2:
        return u16(ram, 0x0B1D), u16(ram, 0x0BC5), int(ram[0x10D5])
    return u16(ram, 0x0B1B), u16(ram, 0x0BC3), int(ram[0x10D3])


def dkc_snapshot(ram: bytes | memoryview) -> dict[str, Any]:
    """Read key verified Donkey Kong Country (USA v1.0) WRAM fields."""
    px, py, act = active_kong_pos(ram)
    return {
        "level_id": int(ram[0x003E]),
        "exit_target": int(ram[0x0040]),
        "stage_props": int(ram[0x0032]),
        "timer_frames": u16(ram, 0x0046),
        "timer_minutes": u16(ram, 0x0048),
        "cam_x": u16(ram, 0x00BE),
        "cam_y": u16(ram, 0x00C0),
        "tile_x": u16(ram, 0x00B2),
        "px": px,
        "py": py,
        "act": act,
        "dk_x": u16(ram, 0x0B1B),
        "dk_y": u16(ram, 0x0BC3),
        "diddy_x": u16(ram, 0x0B1D),
        "diddy_y": u16(ram, 0x0BC5),
        "active_kong": int(ram[0x056F]),
        "lives": int(ram[0x0575]),
        "partner": int(ram[0x0579]),
        "bananas": int(ram[0x057B]),
        "inv_dk": int(ram[0x16D5]),
        "inv_diddy": int(ram[0x16D7]),
        "brightness": int(ram[0x051A]),
        "stage_cleared": int(ram[0x0527]),
        "ow_node": int(ram[0x0563]),
        "bonus_timer": int(ram[0x13F3]),
    }


def list_objects(ram: bytes | memoryview, max_slots: int = 24) -> list[dict[str, int]]:
    """Return active DKC sprite/object table entries."""
    out: list[dict[str, int]] = []
    for i in range(max_slots):
        t = u16(ram, 0x0D45 + 2 * i)
        x = u16(ram, 0x0B19 + 2 * i)
        y = u16(ram, 0x0BC1 + 2 * i)
        if t != 0 or (i <= 2 and (x != 0 or y != 0)):
            out.append({
                "slot": i,
                "type": t,
                "x": x,
                "y": y,
                "act": int(ram[0x10D1 + 2 * i]),
                "m1501": int(ram[0x1501 + 2 * i]) if (0x1501 + 2 * i) < len(ram) else 0,
            })
    return out


def get_cold_poweron_state(cache_path: Path | None = None) -> bytes:
    """Capture (or load cached) exact cold power-on state from fresh stable-retro State.NONE."""
    p = cache_path or (BUILD_DIR / "cold_poweron.state")
    if p.exists():
        return p.read_bytes()
    p.parent.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("PYGLET_HEADLESS", "1")
    import stable_retro as retro
    from retro_harness.env import make_env

    env = make_env(game=GAME, state=retro.State.NONE, game_dir=ROOT, render_mode=None)
    env.reset()
    st = env.em.get_state()
    env.close()
    p.write_bytes(st)
    return st


def make_dkc_fast_env(start_state: bytes | None = None, *, skip_dsp: bool = True):
    env = make_fast_env(ROM_PATH, skip_dsp=skip_dsp, idle_loop=0)
    if start_state is not None:
        if not env.em.set_state(start_state):
            raise RuntimeError("make_dkc_fast_env: set_state failed")
    return env


def dkc_factory(*, skip_dsp: bool = True) -> SnesFastFactory:
    return SnesFastFactory(ROM_PATH, skip_dsp=skip_dsp, idle_loop=0)


def step_actions(env: Any, actions: np.ndarray) -> None:
    arr = np.asarray(actions, dtype=np.int8)
    for i in range(len(arr)):
        env.step(arr[i])


def save_segment(name: str, actions: np.ndarray, end_state: bytes, meta: dict[str, Any]) -> Path:
    seg_dir = BUILD_DIR / name
    seg_dir.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(actions, dtype=np.int8)
    np.save(seg_dir / "actions.npy", arr)
    (seg_dir / "end.state").write_bytes(end_state)
    full_meta = {"name": name, "frames": int(len(arr)), **meta}
    (seg_dir / "meta.json").write_text(json.dumps(full_meta, indent=2) + "\n", encoding="utf-8")
    return seg_dir


def load_segment(name: str) -> tuple[np.ndarray, bytes, dict[str, Any]]:
    seg_dir = BUILD_DIR / name
    arr = np.load(seg_dir / "actions.npy")
    st = (seg_dir / "end.state").read_bytes()
    meta = json.loads((seg_dir / "meta.json").read_text(encoding="utf-8"))
    return arr, st, meta


def dump_screenshot(state_bytes: bytes, out_png: str | Path) -> dict[str, Any]:
    """Render a fastcore or retro state in stable-retro and save PNG + return RAM snapshot."""
    os.environ.setdefault("PYGLET_HEADLESS", "1")
    import stable_retro as retro
    from PIL import Image
    from retro_harness.env import make_env

    env_f = make_dkc_fast_env(state_bytes)
    portable = env_f.em.get_state()
    snap = dkc_snapshot(env_f.wram)

    env_r = make_env(game=GAME, state=retro.State.NONE, game_dir=ROOT, render_mode="rgb_array")
    env_r.reset()
    if not env_r.em.set_state(portable):
        env_r.close()
        raise RuntimeError("dump_screenshot: set_state failed")
    frame = env_r.em.get_screen()
    if frame is None or frame.max() == 0:
        env_r.step(np.zeros(12, dtype=np.int8))
        frame = env_r.em.get_screen()
    out_p = Path(out_png)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(frame).save(out_p)
    env_r.close()
    return snap


# ---------------------------------------------------------------------------
# Fast parallel beam search (jobs strictly capped at 4)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BeamResult:
    found: bool
    frames: int
    chords: tuple[str, ...]
    actions: np.ndarray
    best_score: float
    final_state: bytes | None
    elapsed_s: float
    steps_run: int


def _row_to_mask(row: np.ndarray) -> int:
    bits = 0
    for i in range(12):
        if row[i]:
            bits |= 1 << i
    return bits


def _build_worker_ctx(payload: dict[str, Any]) -> dict[str, Any]:
    slots = StateSlots(
        payload["slots_path"],
        payload["slot_size"],
        payload["slot_count"],
        create=False,
        seed_size=payload["seed_size"],
    )
    cycles_masks = [
        [_row_to_mask(row) for row in chord_cycle(c, system="snes")]
        for c in payload["chords"]
    ]
    return {
        "slots": slots,
        "cycles": cycles_masks,
        "chunk": payload["chunk"],
        "eval_fn": payload["eval_fn"],
        "user_ctx": payload["user_ctx"],
        "early_check_every": payload["early_check_every"],
    }


def _expand_worker(task: tuple[int, int, int, int, tuple[int, str]]):
    parent_idx, src_slot, dst_base, start_frame, ctx_info = task
    env = worker_env()
    ctx = worker_ctx(ctx_info[0], ctx_info[1], _build_worker_ctx)
    slots: StateSlots = ctx["slots"]
    cycles: list[list[int]] = ctx["cycles"]
    chunk: int = ctx["chunk"]
    eval_fn = ctx["eval_fn"]
    user_ctx = ctx["user_ctx"]
    early_every: int = ctx["early_check_every"]
    em = env.em
    step_mask = em.step_mask
    wram = env.wram

    out = []
    for c_idx, masks in enumerate(cycles):
        slots.load(env, src_slot)
        clen = len(masks)
        ran = 0
        done = False
        dead = False
        score = float("-inf")
        bucket: Any = None
        if early_every > 0 and early_every < chunk:
            while ran < chunk:
                step_n = min(early_every, chunk - ran)
                if clen == 1:
                    m0 = masks[0]
                    for _ in range(step_n):
                        step_mask(m0)
                else:
                    for j in range(step_n):
                        step_mask(masks[(ran + j) % clen])
                ran += step_n
                score, bucket, done, dead = eval_fn(wram, start_frame + ran, user_ctx)
                if done or dead:
                    break
        else:
            if clen == 1:
                m0 = masks[0]
                for _ in range(chunk):
                    step_mask(m0)
            else:
                for j in range(chunk):
                    step_mask(masks[j % clen])
            ran = chunk
            score, bucket, done, dead = eval_fn(wram, start_frame + ran, user_ctx)
        if not dead:
            slots.save(env, dst_base + c_idx)
        out.append((parent_idx, c_idx, float(score), bucket, bool(done), bool(dead), ran))
    return out


def dkc_beam_search(
    start_state: bytes,
    eval_fn: Callable[[memoryview, int, Any], tuple[float, Any, bool, bool]],
    chords: Sequence[str],
    *,
    chunk: int = 10,
    width: int = 18,
    max_steps: int = 450,
    jobs: int = 4,
    user_ctx: Any = None,
    early_check_every: int = 5,
    stop_on_first: bool = True,
    max_per_bucket: int = 1,
    log_every: int = 25,
    stall_steps: int = 65,
) -> BeamResult:
    """Fast parallel DKC beam search (jobs strictly capped at 4)."""
    t0 = time.monotonic()
    jobs = max(1, min(4, int(jobs)))
    chords_tuple = tuple(chords)
    n_chords = len(chords_tuple)
    factory = dkc_factory()
    pool, owned = get_pool(factory.pool_key(), jobs, factory)
    max_children = max(width * n_chords, width)
    slots, root_slot = make_state_slots(start_state, max_children, pool=pool)

    frontier: list[tuple[int, tuple[int, ...], int, float]] = [(root_slot, (), 0, float("-inf"))]
    best_node = frontier[0]
    best_state_bytes: bytes | None = None
    found = False
    steps_run = 0
    last_improve_step = 0

    payload = {
        "slots_path": slots.path,
        "slot_size": slots.size,
        "slot_count": slots.count,
        "seed_size": slots.seed_size,
        "chords": chords_tuple,
        "chunk": int(chunk),
        "eval_fn": eval_fn,
        "user_ctx": user_ctx,
        "early_check_every": int(early_check_every),
    }

    try:
        with SearchContext(payload) as ctx_info:
            for step_i in range(max_steps):
                steps_run = step_i + 1
                write_bank = (step_i + 1) % 2
                tasks = [
                    (p_idx, node[0], slots.slot(write_bank, p_idx * n_chords), node[2], ctx_info)
                    for p_idx, node in enumerate(frontier)
                ]
                batches = pool.map(_expand_worker, tasks, chunksize=1)
                candidates = []
                winner = None
                for batch in batches:
                    for parent_idx, c_idx, score, bucket, done, dead, ran in batch:
                        if dead:
                            continue
                        _, p_path, p_frames, _ = frontier[parent_idx]
                        child_slot = slots.slot(write_bank, parent_idx * n_chords + c_idx)
                        child_path = p_path + (c_idx,)
                        child_frames = p_frames + ran
                        if done:
                            if winner is None or child_frames < winner[3] or (
                                child_frames == winner[3] and score > winner[0]
                            ):
                                winner = (score, child_slot, child_path, child_frames)
                        candidates.append((score, bucket, child_slot, child_path, child_frames, done))

                if winner is not None:
                    w_score, w_slot, w_path, w_frames = winner
                    found = True
                    best_node = (w_slot, w_path, w_frames, w_score)
                    best_state_bytes = bytes(slots.mm[w_slot * slots.stride : w_slot * slots.stride + slots.size])
                    if stop_on_first:
                        break

                if not candidates:
                    break

                candidates.sort(key=lambda item: item[0], reverse=True)
                next_frontier = []
                bucket_counts: dict[Any, int] = {}
                for score, bucket, c_slot, c_path, c_frames, _ in candidates:
                    if bucket is not None:
                        cnt = bucket_counts.get(bucket, 0)
                        if cnt >= max_per_bucket:
                            continue
                        bucket_counts[bucket] = cnt + 1
                    next_frontier.append((c_slot, c_path, c_frames, score))
                    if len(next_frontier) >= width:
                        break
                if not next_frontier:
                    top = candidates[0]
                    next_frontier.append((top[2], top[3], top[4], top[0]))

                frontier = next_frontier
                if frontier[0][3] > best_node[3] + 1.0:
                    best_node = frontier[0]
                    bslot = best_node[0]
                    best_state_bytes = bytes(slots.mm[bslot * slots.stride : bslot * slots.stride + slots.size])
                    last_improve_step = steps_run

                if log_every > 0 and (steps_run % log_every == 0):
                    print(
                        f"  [beam] step={steps_run}/{max_steps} best={best_node[3]:.1f} "
                        f"frontier={len(frontier)} dt={time.monotonic() - t0:.1f}s",
                        flush=True,
                    )
                if stall_steps > 0 and (steps_run - last_improve_step) >= stall_steps:
                    print(
                        f"  [beam] stalled for {stall_steps} steps at best={best_node[3]:.1f}, stopping early",
                        flush=True,
                    )
                    break
    finally:
        slots.close()
        if owned:
            pool.close()
            pool.join()

    chosen_chords = tuple(chords_tuple[i] for i in best_node[1])
    actions = expand_chords(chosen_chords, chunk, system="snes")[: best_node[2]]
    return BeamResult(
        found=found,
        frames=best_node[2],
        chords=chosen_chords,
        actions=actions,
        best_score=best_node[3],
        final_state=best_state_bytes,
        elapsed_s=time.monotonic() - t0,
        steps_run=steps_run,
    )


# ---------------------------------------------------------------------------
# Parallel 2D Grid BFS (Go-Explore) for underwater / maze / vertical stages
# ---------------------------------------------------------------------------

def _bfs_expand_worker(task: tuple[int, int, int, int, tuple[int, str]]):
    parent_idx, src_slot, dst_base, start_frame, ctx_info = task
    env = worker_env()
    ctx = worker_ctx(ctx_info[0], ctx_info[1], _build_worker_ctx)
    slots: StateSlots = ctx["slots"]
    cycles: list[list[int]] = ctx["cycles"]
    chunk: int = ctx["chunk"]
    user_ctx = ctx["user_ctx"]
    early_every: int = ctx["early_check_every"]
    em = env.em
    step_mask = em.step_mask
    wram = env.wram

    target_lid = user_ctx["level_id"]
    start_lives = user_ctx["start_lives"]
    cell_x = user_ctx.get("cell_x", 40)
    cell_y = user_ctx.get("cell_y", 40)
    phase_mod = user_ctx.get("phase_mod", 2)
    phase_frames = user_ctx.get("phase_frames", 48)
    pit_y = user_ctx.get("pit_y", 0)

    out = []
    for c_idx, masks in enumerate(cycles):
        slots.load(env, src_slot)
        clen = len(masks)
        ran = 0
        done = False
        dead = False
        while ran < chunk:
            step_n = min(early_every, chunk - ran) if early_every > 0 else (chunk - ran)
            if clen == 1:
                m0 = masks[0]
                for _ in range(step_n):
                    step_mask(m0)
            else:
                for j in range(step_n):
                    step_mask(masks[(ran + j) % clen])
            ran += step_n
            lid = int(wram[0x003E])
            lives = int(wram[0x0575])
            partner = int(wram[0x0579])
            px, py, act = active_kong_pos(wram)
            ak = int(wram[0x056F])
            if lives < start_lives or partner == 2 or (ak == 1 and act == 0x10) or (ak == 2 and act == 120):
                dead = True
                break
            if pit_y > 0 and (py > 60000 or py < pit_y):
                dead = True
                break
            if int(wram[0x0527]) != 0:
                if int(wram[0x0040]) != 0 and partner != 2 and lives >= start_lives:
                    done = True
                    break
                dead = True
                break
            if lid != target_lid:
                dead = True
                break

        if dead:
            out.append((parent_idx, c_idx, None, False, True, ran, 0, 0))
            continue

        px, py, _ = active_kong_pos(wram)
        f_now = start_frame + ran
        cell = (px // cell_x, py // cell_y, (f_now // phase_frames) % phase_mod if phase_mod > 1 else 0)
        slots.save(env, dst_base + c_idx)
        out.append((parent_idx, c_idx, cell, done, False, ran, px, py))
    return out


def dkc_grid_bfs(
    start_state: bytes,
    chords: Sequence[str],
    *,
    user_ctx: dict[str, Any],
    chunk: int = 16,
    batch_size: int = 24,
    max_rounds: int = 200,
    max_cells: int = 6000,
    jobs: int = 4,
    early_check_every: int = 4,
    log_every: int = 10,
    best_first: bool = False,
) -> BeamResult:
    """Parallel 2D Grid BFS / Best-First over ``(px//cell_x, py//cell_y, phase)`` using fastcore (jobs<=4).

    Automatically solves arbitrary 2D mazes, underwater levels, vertical shafts, and U-turns!
    """
    import heapq
    from collections import deque

    t0 = time.monotonic()
    jobs = max(1, min(4, int(jobs)))
    chords_tuple = tuple(chords)
    n_chords = len(chords_tuple)
    factory = dkc_factory()
    pool, owned = get_pool(factory.pool_key(), jobs, factory)
    max_children = max(batch_size * n_chords, batch_size)
    slots, root_slot = make_state_slots(start_state, max_children, pool=pool)

    # Queue entries: (state_bytes, chord_path, frames)
    env0 = make_dkc_fast_env(start_state)
    fast0 = env0.em.get_fast_state()
    px0, py0, _ = active_kong_pos(env0.wram)
    cell_x = user_ctx.get("cell_x", 40)
    cell_y = user_ctx.get("cell_y", 40)
    visited: set[Any] = {(px0 // cell_x, py0 // cell_y, 0)}
    visited_xy: set[tuple[int, int]] = {(px0 // cell_x, py0 // cell_y)}
    queue: deque[tuple[bytes, tuple[int, ...], int]] = deque([(fast0, (), 0)])
    heap: list[tuple[float, int, bytes, tuple[int, ...], int]] = [(0.0, 0, fast0, (), 0)]
    seq_id = 0

    found = False
    win_path: tuple[int, ...] = ()
    win_frames = 0
    win_state: bytes | None = None
    best_dist = 0.0
    best_state = fast0
    best_path: tuple[int, ...] = ()
    best_frames = 0
    rounds = 0

    payload = {
        "slots_path": slots.path,
        "slot_size": slots.size,
        "slot_count": slots.count,
        "seed_size": slots.seed_size,
        "chords": chords_tuple,
        "chunk": int(chunk),
        "eval_fn": None,
        "user_ctx": user_ctx,
        "early_check_every": int(early_check_every),
    }

    try:
        with SearchContext(payload) as ctx_info:
            for r_idx in range(max_rounds):
                has_more = bool(heap) if best_first else bool(queue)
                if not has_more or len(visited) >= max_cells:
                    break
                rounds = r_idx + 1
                batch: list[tuple[bytes, tuple[int, ...], int]] = []
                if best_first:
                    while heap and len(batch) < batch_size:
                        _, _, st_b, pth, frm = heapq.heappop(heap)
                        batch.append((st_b, pth, frm))
                else:
                    while queue and len(batch) < batch_size:
                        batch.append(queue.popleft())

                # Write batch states into bank 0, workers write children into bank 1
                for i, (st_b, _, _) in enumerate(batch):
                    off = slots.slot(0, i) * slots.stride
                    slots.mm[off : off + len(st_b)] = st_b

                tasks = [
                    (i, slots.slot(0, i), slots.slot(1, i * n_chords), batch[i][2], ctx_info)
                    for i in range(len(batch))
                ]
                results = pool.map(_bfs_expand_worker, tasks, chunksize=1)
                for res_list in results:
                    for p_idx, c_idx, cell, done, dead, ran, px, py in res_list:
                        if dead:
                            continue
                        _, p_path, p_frames = batch[p_idx]
                        c_path = p_path + (c_idx,)
                        c_frames = p_frames + ran
                        c_slot = slots.slot(1, p_idx * n_chords + c_idx)
                        c_off = c_slot * slots.stride
                        if done:
                            if not found or c_frames < win_frames:
                                found = True
                                win_path = c_path
                                win_frames = c_frames
                                win_state = bytes(slots.mm[c_off : c_off + slots.size])
                            continue
                        if cell not in visited:
                            visited.add(cell)
                            xy = (cell[0], cell[1])
                            is_new_xy = xy not in visited_xy
                            visited_xy.add(xy)
                            st_copy = bytes(slots.mm[c_off : c_off + slots.size])
                            if best_first:
                                seq_id += 1
                                # Prioritize brand-new (x, y) cells first, then higher distance + fewer frames!
                                prio = (0.0 if is_new_xy else 5000.0) - (px - px0) * 0.6 - (py - py0) * 1.2 + c_frames * 0.15
                                heapq.heappush(heap, (prio, seq_id, st_copy, c_path, c_frames))
                            else:
                                queue.append((st_copy, c_path, c_frames))
                            dist = abs(px - px0) + abs(py - py0)
                            if dist > best_dist:
                                best_dist = float(dist)
                                best_state = st_copy
                                best_path = c_path
                                best_frames = c_frames

                if found:
                    break
                if log_every > 0 and (rounds % log_every == 0):
                    xs = [c[0] * cell_x for c in visited_xy]
                    ys = [c[1] * cell_y for c in visited_xy]
                    qlen = len(heap) if best_first else len(queue)
                    print(
                        f"  [bfs] round={rounds}/{max_rounds} xy={len(visited_xy)} vis={len(visited)} "
                        f"q={qlen} x=[{min(xs)}..{max(xs)}] y=[{min(ys)}..{max(ys)}] dt={time.monotonic() - t0:.1f}s",
                        flush=True,
                    )
    finally:
        slots.close()
        if owned:
            pool.close()
            pool.join()

    if not found:
        xs = [c[0] for c in visited]
        ys = [c[1] for c in visited]
        print(
            f"  [bfs] visited={len(visited)} x_cells=[{min(xs)}..{max(xs)}] ({min(xs)*cell_x}..{max(xs)*cell_x}) "
            f"y_cells=[{min(ys)}..{max(ys)}] ({min(ys)*cell_y}..{max(ys)*cell_y})",
            flush=True,
        )
    final_path = win_path if found else best_path
    final_frames = win_frames if found else best_frames
    final_state = win_state if found else best_state
    chosen_chords = tuple(chords_tuple[i] for i in final_path)
    actions = expand_chords(chosen_chords, chunk, system="snes")[:final_frames]
    return BeamResult(
        found=found,
        frames=final_frames,
        chords=chosen_chords,
        actions=actions,
        best_score=1e7 - final_frames if found else best_dist,
        final_state=final_state,
        elapsed_s=time.monotonic() - t0,
        steps_run=rounds,
    )


# ---------------------------------------------------------------------------
# Generic horizontal / vertical / swim / overworld helpers
# ---------------------------------------------------------------------------

DEFAULT_RUN_CHORDS = (
    "R+Y",
    "R+Y+B",
    "R+B",
    "R",
    "B",
    "L+Y",
    "-",
    "R+Y/R/R+Y/R+Y",  # roll / cartwheel re-tap
)

SWIM_CHORDS = (
    "R+B/R",
    "R+U+B/R+U",
    "R+D",
    "U+B/U",
    "D",
    "L+B/L",
    "L+U+B/L+U",
    "L+D",
    "-",
)


def eval_horizontal_stage(ram: memoryview, frame: int, ctx: dict[str, Any]) -> tuple[float, Any, bool, bool]:
    """Generic horizontal platformer evaluator for DKC stages.

    ``ctx`` keys:
      - ``level_id`` (int): starting level ID (0x003E)
      - ``start_lives`` (int): initial lives (0x0575); dropping below = dead
      - ``min_exit_cam_x`` (int, default 2000): minimum cam_x before exit_target triggers done
      - ``start_cam_x`` (int, default 0): baseline cam_x
      - ``allow_warp`` (bool, default False): if True, exit_target!=0 or level_id change triggers done even at low cam_x
      - ``bonus_ids`` (set[int]): level IDs of bonus rooms to prune/avoid
      - ``prefer_partner`` (float, default 120.0): bonus for keeping both Kongs
      - ``y_weight`` (float, default 0.0): optional vertical preference
      - ``target_y`` (int, default 0): optional preferred Y
    """
    lid = int(ram[0x003E])
    exit_tgt = int(ram[0x0040])
    lives = int(ram[0x0575])
    partner = int(ram[0x0579])
    cam_x = u16(ram, 0x00BE)
    cam_y = u16(ram, 0x00C0)
    px, py, act = active_kong_pos(ram)

    start_lives = ctx["start_lives"]
    if lives < start_lives or partner == 2:
        return -1e9, None, False, True
    if partner == 0 and act == 0x10:
        return -1e9, None, False, True
    # Pit-fall early pruning (in DKC, Y increases upward; falling off bottom wraps u16 > 60000 or < pit_y)
    pit_y = ctx.get("pit_y", 0)
    if py > 60000 or (pit_y > 0 and py < pit_y):
        return -1e9, None, False, True

    target_lid = ctx["level_id"]
    bonus_ids = ctx.get("bonus_ids", ())
    if lid in bonus_ids:
        return -1e9, None, False, True

    allow_warp = ctx.get("allow_warp", False)
    stage_cleared = int(ram[0x0527])

    # 100% exact stage-clear signal: 0x0527!=0 while alive (partner != 2; handles both normal clears and OW forks!)
    if stage_cleared != 0:
        if partner != 2:
            return 1e7 - frame, ("DONE",), True, False
        return -1e9, None, False, True

    if lid != target_lid:
        # Sub-room / warp room vs unwanted bonus room!
        if not allow_warp:
            return -1e9, None, False, True
        # When allow_warp=True, allow warp destination rooms (which jump cam_x near end of stage),
        # but still prune timed bonus games (bonus_timer > 0)
        if int(ram[0x13F3]) > 0:
            return -1e9, None, False, True

    # Score: cam_x progress + small active Kong lead + partner bonus
    # Note: active Kong x is in tile_x space, so use cam_x as clean monotonic axis!
    # When camera stops scrolling near the exit room, tile_x / (dk_x or diddy_x) still increases.
    # Let's include low-weight relative Kong x via (px - tile_x) clamped to [0, 320]
    tile_x = u16(ram, 0x00B2)
    rel_x = (px - tile_x) & 0xFFFF
    if rel_x > 500:
        rel_x = 0
    score = float(cam_x) * 1.0 + float(rel_x) * 0.45
    if partner >= 1:
        score += float(ctx.get("prefer_partner", 120.0))
    # Tiny speed tie-breaker
    score -= frame * 0.02

    y_w = float(ctx.get("y_weight", 0.0))
    if y_w != 0.0:
        ty = int(ctx.get("target_y", 200))
        score -= abs(py - ty) * y_w

    # Bucket by coarse (cam_x, py, partner) to keep beam diverse across heights & waiting/advancing states!
    bx = cam_x // int(ctx.get("bucket_x", 40))
    by = py // int(ctx.get("bucket_y", 40))
    bucket = (bx, by, 1 if partner >= 1 else 0)
    return score, bucket, False, False


def record_boot_to_w1_1(env: Any) -> np.ndarray:
    """Clean cold power-on (State.NONE) -> File 1 -> Kongo Jungle -> Jungle Hijinxs gameplay start."""
    acts: list[np.ndarray] = []
    nop = np.zeros(12, dtype=np.int8)
    start = chord("START")
    btn_b = chord("B")

    # Wait through Rareware / Nintendo Presents, then tap START to skip Cranky & select File 1 -> 1 Player
    # Then tap B on Kongo Jungle map to enter Jungle Hijinxs and wait for Banana Hoard cutscene -> gameplay!
    for f in range(1, 3000):
        lid = int(env.wram[0x003E])
        cam_x = u16(env.wram, 0x00BE)
        bright = int(env.wram[0x051A])
        # Once inside Jungle Hijinxs (0x16), cam_x settled at 85 and brightness=0x0F, DK can move!
        if lid == 0x16 and cam_x == 85 and bright == 0x0F and f >= 1850:
            break
        if 650 <= f <= 1550 and (f % 30) < 3:
            act = start
        elif f > 1550 and lid in (0xEB, 0xEC, 0x16) and cam_x == 0 and (f % 30) < 3:
            act = btn_b
        else:
            act = nop
        env.step(act)
        acts.append(act)

    # Settle 10 idle frames at gameplay start
    for _ in range(10):
        env.step(nop)
        acts.append(nop)
    return np.stack(acts)


def record_wait_overworld(env: Any, max_frames: int = 1200, *, cleared_lid: int | None = None) -> np.ndarray:
    """Step through level-clear fadeout and overworld auto-walk until settled on next map node."""
    acts: list[np.ndarray] = []
    nop = np.zeros(12, dtype=np.int8)

    if cleared_lid is None:
        cleared_lid = int(env.wram[0x003E])
    target_node = int(env.wram[0x0040])
    saw_black = False
    stable = 0
    prev_pos = None
    for f in range(max_frames):
        cam_x = u16(env.wram, 0x00BE)
        cam_y = u16(env.wram, 0x00C0)
        bright = int(env.wram[0x051A])
        lid = int(env.wram[0x003E])
        r40 = int(env.wram[0x0040])
        ox = u16(env.wram, 0x0B1B)
        oy = u16(env.wram, 0x0BC3)

        if target_node == 0 and r40 != 0:
            target_node = r40
        if bright == 0:
            saw_black = True

        # Wait until back on overworld (cam=(0,0), bright=0x0F), arrived at target_node (if known)
        # or moved away from cleared_lid, AND Kong sprite settled for 30 frames!
        arrived = (
            (target_node != 0 and lid == target_node)
            or (target_node == 0 and lid != cleared_lid and lid != 0)
            or (f >= 450)
        )
        if saw_black and cam_x == 0 and cam_y == 0 and bright == 0x0F and lid != 0 and arrived:
            pos = (lid, r40, ox, oy)
            if pos == prev_pos:
                stable += 1
                if stable >= 30:
                    break
            else:
                stable = 0
                prev_pos = pos
        else:
            stable = 0
            prev_pos = None

        env.step(nop)
        acts.append(nop)
    return np.stack(acts) if acts else np.zeros((0, 12), dtype=np.int8)


def record_ow_move_and_enter(
    env: Any,
    dirs: Sequence[str] = (),
    *,
    enter: bool = True,
    pre_wait: int = 45,
    dir_settle: int = 120,
    max_enter_frames: int = 600,
) -> np.ndarray:
    """Optionally move along overworld ``dirs`` (e.g. ['D']) and press B until inside stage."""
    acts: list[np.ndarray] = []
    nop = np.zeros(12, dtype=np.int8)
    for _ in range(pre_wait):
        env.step(nop)
        acts.append(nop)
    for d in dirs:
        d_act = chord(d)
        for _ in range(12):
            env.step(d_act)
            acts.append(d_act)
        for _ in range(dir_settle):
            env.step(nop)
            acts.append(nop)

    if enter:
        btn_b = chord("B")
        # Tap B periodically until fade-out starts (brightness drops to 0)
        saw_fade = False
        for f in range(300):
            act = btn_b if (f % 15) < 4 else nop
            env.step(act)
            acts.append(act)
            if int(env.wram[0x051A]) == 0:
                saw_fade = True
                break
        if not saw_fade:
            raise RuntimeError(
                f"record_ow_move_and_enter: B never triggered level load (lid=0x{int(env.wram[0x003E]):02X})"
            )
        # Wait until brightness returns to 0x0F and stage_cleared (0x0527) == 0
        bright_frames = 0
        for f in range(max_enter_frames):
            env.step(nop)
            acts.append(nop)
            br = int(env.wram[0x051A])
            if br == 0x0F and int(env.wram[0x0527]) == 0:
                bright_frames += 1
                if bright_frames >= 25:
                    break
            else:
                bright_frames = 0
    return np.stack(acts) if acts else np.zeros((0, 12), dtype=np.int8)
