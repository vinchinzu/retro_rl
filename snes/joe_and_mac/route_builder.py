"""Fastcore parallel beam search and segment chaining toolkit for Joe & Mac (SNES).

All segments chain strictly from a cold power-on (``retro.State.NONE``) seed with
zero RAM writes and zero state loads during final playback. Intermediate segment
checkpoints are stored under ``snes/joe_and_mac/logs/route_build/``.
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
GAME = "JoeAndMac-Snes"
ROM_PATH = ROOT / "custom_integrations" / GAME / "rom.sfc"
BUILD_DIR = ROOT / "logs" / "route_build"

# Button indices in SNES 12-button layout:
# ("B", "Y", "SELECT", "START", "UP", "DOWN", "LEFT", "RIGHT", "A", "X", "L", "R")
BTN_B, BTN_Y, BTN_SELECT, BTN_START = 0, 1, 2, 3
BTN_UP, BTN_DOWN, BTN_LEFT, BTN_RIGHT = 4, 5, 6, 7
BTN_A, BTN_X, BTN_L, BTN_R = 8, 9, 10, 11


def u16(ram: bytes | memoryview, addr: int) -> int:
    return int(ram[addr]) | (int(ram[addr + 1]) << 8)


def s8(ram: bytes | memoryview, addr: int) -> int:
    v = int(ram[addr])
    return v - 256 if v >= 128 else v


def s16(ram: bytes | memoryview, addr: int) -> int:
    v = u16(ram, addr)
    return v - 65536 if v >= 32768 else v


def jm_snapshot(ram: bytes | memoryview) -> dict[str, Any]:
    """Read key verified Joe & Mac (SNES) WRAM fields."""
    return {
        "mode": int(ram[0x0081]),
        "actor_state": int(ram[0x0082]),
        "cam_x": u16(ram, 0x006C),
        "cam_y": u16(ram, 0x006E),
        "p_flags": int(ram[0x0800]),
        "p_state": int(ram[0x0801]),
        "x": u16(ram, 0x0803),
        "y": u16(ram, 0x0806),
        "vy": s16(ram, 0x0816),
        "hp": int(ram[0x081C]),
        "invuln": int(ram[0x081D]),
        "weapon": int(ram[0x081E]),
        "lives": int(ram[0x0822]),
        "b0824": int(ram[0x0824]),
        "b081a": int(ram[0x081A]),
    }


def list_actors(ram: bytes | memoryview, start: int = 0x1100, count: int = 24, stride: int = 0x30) -> list[dict[str, int]]:
    """Return active enemy/object actor slots starting at ``start``."""
    out: list[dict[str, int]] = []
    for i in range(count):
        base = start + i * stride
        fl = int(ram[base])
        if fl != 0:
            out.append({
                "slot": i,
                "addr": base,
                "flags": fl,
                "b01": int(ram[base + 1]),
                "x": u16(ram, base + 3),
                "y": u16(ram, base + 6),
                "b18": int(ram[base + 0x18]),
                "b1a": int(ram[base + 0x1A]),
                "b1c": int(ram[base + 0x1C]),
                "b1d": int(ram[base + 0x1D]),
                "b1e": int(ram[base + 0x1E]),
                "b20": int(ram[base + 0x20]),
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


def make_jm_fast_env(start_state: bytes | None = None, *, skip_dsp: bool = True) -> Any:
    env = make_fast_env(ROM_PATH, skip_dsp=skip_dsp, idle_loop=0)
    if start_state is not None:
        if not env.em.set_state(start_state):
            raise RuntimeError("make_jm_fast_env: set_state failed")
    return env


def jm_factory(*, skip_dsp: bool = True) -> SnesFastFactory:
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

    env_f = make_jm_fast_env(state_bytes)
    portable = env_f.em.get_state()
    snap = jm_snapshot(env_f.wram)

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
# Fast parallel beam search (using StateSlots directly, capped at jobs=4)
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


def jm_beam_search(
    start_state: bytes,
    eval_fn: Callable[[memoryview, int, Any], tuple[float, Any, bool, bool]],
    chords: Sequence[str],
    *,
    chunk: int = 8,
    width: int = 24,
    max_steps: int = 300,
    jobs: int = 4,
    user_ctx: Any = None,
    early_check_every: int = 2,
    stop_on_first: bool = True,
    max_per_bucket: int = 2,
    log_every: int = 25,
    stall_steps: int = 0,
    skip_dsp: bool = True,
) -> BeamResult:
    """Fast parallel Joe & Mac beam search (jobs capped at 4)."""
    t0 = time.monotonic()
    jobs = max(1, min(4, int(jobs)))
    chords_tuple = tuple(chords)
    n_chords = len(chords_tuple)
    factory = jm_factory(skip_dsp=skip_dsp)
    pool, owned = get_pool(factory.pool_key(), jobs, factory)
    max_children = max(width * n_chords, width)
    slots, root_slot = make_state_slots(start_state, max_children, pool=pool)

    frontier: list[tuple[int, tuple[int, ...], int, float]] = [(root_slot, (), 0, float("-inf"))]
    best_node = frontier[0]
    best_state_bytes: bytes | None = None
    found = False
    steps_run = 0
    steps_since_improve = 0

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
                if frontier[0][3] > best_node[3]:
                    best_node = frontier[0]
                    bslot = best_node[0]
                    best_state_bytes = bytes(slots.mm[bslot * slots.stride : bslot * slots.stride + slots.size])
                    steps_since_improve = 0
                else:
                    steps_since_improve += 1

                if log_every > 0 and (steps_run % log_every == 0):
                    print(
                        f"  [beam] step={steps_run}/{max_steps} best={best_node[3]:.1f} "
                        f"frontier={len(frontier)} dt={time.monotonic() - t0:.1f}s",
                        flush=True,
                    )
                if stall_steps > 0 and steps_since_improve >= stall_steps:
                    print(
                        f"  [beam] stalled {steps_since_improve} steps at step={steps_run}, stopping early "
                        f"(best={best_node[3]:.1f}, dt={time.monotonic() - t0:.1f}s)",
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


def build_easy_boot_segment() -> tuple[np.ndarray, bytes]:
    """Cold power-on -> OPTION (EASY) -> 1P GAME -> Overworld Map -> Stage 1."""
    cold = get_cold_poweron_state()
    env = make_jm_fast_env(cold)
    nop, st, sel, lf, up, b_btn = [chord(k) for k in ("-", "ST", "SE", "L", "U", "B")]
    acts: list[np.ndarray] = []

    def do(a: np.ndarray, n: int) -> None:
        for _ in range(n):
            env.step(a)
            acts.append(a)

    # 1. Wait 380f, tap START to skip Data East logo -> title screen
    do(nop, 380)
    do(st, 4)
    do(nop, 216)
    # 2. SELECT x3 -> OPTION
    for _ in range(3):
        do(sel, 4)
        do(nop, 12)
    # 3. START -> open OPTION, wait 160f for fade-in
    do(st, 4)
    do(nop, 160)
    # 4. LEFT -> select EASY
    do(lf, 4)
    do(nop, 20)
    # 5. START -> exit OPTION back to title, wait 160f
    do(st, 4)
    do(nop, 160)
    # 6. START -> 1P GAME -> wait 200f for Overworld Map
    do(st, 4)
    do(nop, 200)
    # 7. Hold UP until Joe reaches Stage 1 red node
    prev_y = -1
    for f in range(120):
        do(up, 1)
        y = u16(env.wram, 0x0806)
        if f > 20 and y == prev_y:
            break
        prev_y = y
    do(nop, 10)
    do(b_btn, 6)
    for _ in range(600):
        do(nop, 1)
        if env.wram[0x0081] == 1 and u16(env.wram, 0x0803) == 64:
            do(nop, 10)
            break

    arr = np.stack(acts).astype(np.int8, copy=False)
    st_end = env.em.get_state()
    save_segment("00_boot_easy_s1", arr, st_end, {"snap": jm_snapshot(env.wram)})
    return arr, st_end
