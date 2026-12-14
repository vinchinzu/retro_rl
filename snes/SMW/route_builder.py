"""Fastcore parallel beam search and segment chaining toolkit for SMW Clean runs.

All segments chain strictly from a cold power-on (``retro.State.NONE``) seed with
zero RAM writes and zero state loads during final playback. Intermediate segment
checkpoints are stored under ``snes/SMW/logs/route_build/``.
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
GAME = "SuperMarioWorld-Snes-v0"
ROM_PATH = ROOT / "custom_integrations" / GAME / "rom.sfc"
BUILD_DIR = ROOT / "logs" / "route_build"

# Button indices in SNES 12-button layout:
# ("B", "Y", "SELECT", "START", "UP", "DOWN", "LEFT", "RIGHT", "A", "X", "L", "R")
BTN_B, BTN_Y, BTN_SELECT, BTN_START = 0, 1, 2, 3
BTN_UP, BTN_DOWN, BTN_LEFT, BTN_RIGHT = 4, 5, 6, 7
BTN_A, BTN_X, BTN_L, BTN_R = 8, 9, 10, 11


def u16(ram: bytes | memoryview, addr: int) -> int:
    return ram[addr] | (ram[addr + 1] << 8)


def s8(ram: bytes | memoryview, addr: int) -> int:
    v = ram[addr]
    return v - 256 if v >= 128 else v


def s16(ram: bytes | memoryview, addr: int) -> int:
    v = u16(ram, addr)
    return v - 65536 if v >= 32768 else v


def smw_snapshot(ram: bytes | memoryview) -> dict[str, Any]:
    """Read key verified SMW WRAM fields."""
    return {
        "mode": int(ram[0x0100]),
        "trans": int(ram[0x13BF]),
        "sublevel_cnt": int(ram[0x141A]) & 0x7F,
        "load_lvl": int(ram[0x17BB]),
        "x": u16(ram, 0x0094),
        "y": u16(ram, 0x0096),
        "cam_x": u16(ram, 0x001A),
        "cam_y": u16(ram, 0x001C),
        "vx": s8(ram, 0x007B),
        "vy": s8(ram, 0x007D),
        "power": int(ram[0x0019]),
        "item_box": int(ram[0x0DC2]),
        "anim": int(ram[0x0071]),
        "in_air": int(ram[0x0072]),
        "on_ground": int(ram[0x13EF]),
        "p_meter": int(ram[0x13E4]),
        "lives": s8(ram, 0x0DBE),
        "coins": int(ram[0x0DBF]),
        "end_timer": int(ram[0x1493]),
        "keyhole_timer": int(ram[0x1434]),
        "exit_mode": int(ram[0x0DD5]),
        "exits": int(ram[0x1F2E]),
        "yoshi": int(ram[0x187A]),
        "carrying": int(ram[0x148F]),
        "pswitch": int(ram[0x14AD]),
        "midway": int(ram[0x13CE]),
        "boss": int(ram[0x13FC]),
        "bowser_phase": int(ram[0x14B2]),
        "bowser_hurt": int(ram[0x14B5]),
        "msg_box": int(ram[0x1426]),
        "ow_submap": int(ram[0x1F11]),
        "ow_x": u16(ram, 0x1F17),
        "ow_y": u16(ram, 0x1F19),
    }


def list_sprites(ram: bytes | memoryview) -> list[dict[str, int]]:
    """Return active SMW sprite slots (0..11)."""
    out = []
    for i in range(12):
        st = int(ram[0x14C8 + i])
        if st != 0:
            sx = int(ram[0x00E4 + i]) | (int(ram[0x14E0 + i]) << 8)
            sy = int(ram[0x00D8 + i]) | (int(ram[0x14D4 + i]) << 8)
            out.append({
                "slot": i,
                "id": int(ram[0x009E + i]),
                "status": st,
                "x": sx,
                "y": sy,
                "m1528": int(ram[0x1528 + i]),
                "m1534": int(ram[0x1534 + i]),
                "m160e": int(ram[0x160E + i]),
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


def make_smw_fast_env(start_state: bytes | None = None):
    env = make_fast_env(ROM_PATH, skip_dsp=True, idle_loop=0)
    if start_state is not None:
        if not env.em.set_state(start_state):
            raise RuntimeError("make_smw_fast_env: set_state failed")
    return env


def smw_factory() -> SnesFastFactory:
    return SnesFastFactory(ROM_PATH, skip_dsp=True, idle_loop=0)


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

    # Convert fast state to portable libretro state if needed
    env_f = make_smw_fast_env(state_bytes)
    portable = env_f.em.get_state()
    snap = smw_snapshot(env_f.wram)

    env_r = make_env(game=GAME, state=retro.State.NONE, game_dir=ROOT, render_mode="rgb_array")
    env_r.reset()
    if not env_r.em.set_state(portable):
        env_r.close()
        raise RuntimeError("dump_screenshot: set_state failed")
    # Run 1 frame? No, get_screen directly after set_state or step? Let's step 0 if screen is valid, else check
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
# Fast parallel beam search (using StateSlots.slot directly)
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


def smw_beam_search(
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
) -> BeamResult:
    """Fast parallel SMW beam search (jobs capped at 4)."""
    t0 = time.monotonic()
    jobs = max(1, min(4, int(jobs)))
    chords_tuple = tuple(chords)
    n_chords = len(chords_tuple)
    factory = smw_factory()
    pool, owned = get_pool(factory.pool_key(), jobs, factory)
    max_children = max(width * n_chords, width)
    slots, root_slot = make_state_slots(start_state, max_children, pool=pool)

    frontier: list[tuple[int, tuple[int, ...], int, float]] = [(root_slot, (), 0, float("-inf"))]
    best_node = frontier[0]
    best_state_bytes: bytes | None = None
    found = False
    steps_run = 0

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

                if log_every > 0 and (steps_run % log_every == 0):
                    print(
                        f"  [beam] step={steps_run}/{max_steps} best={best_node[3]:.1f} "
                        f"frontier={len(frontier)} dt={time.monotonic() - t0:.1f}s",
                        flush=True,
                    )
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
# Generic level-exit -> overworld wait & overworld navigation helpers
# ---------------------------------------------------------------------------

def record_wait_overworld(env: Any, max_frames: int = 1600, *, press_b_for_msg: bool = True) -> np.ndarray:
    """Step through goal/keyhole/castle cutscene until stable overworld (mode 0x0E, OverworldProcess 3)."""
    acts: list[np.ndarray] = []
    nop = np.zeros(12, dtype=np.int8)
    b_btn = chord("B")
    st_btn = chord("START")
    ow_stable = 0
    for f in range(max_frames):
        mode = int(env.wram[0x0100])
        msg = int(env.wram[0x1426])
        ow_proc = int(env.wram[0x13D9])
        msg_exp = int(env.wram[0x1B88])
        if mode == 0x0E and msg == 0 and msg_exp == 0 and ow_proc == 3:
            ow_stable += 1
            if ow_stable >= 15:
                break
        else:
            ow_stable = 0

        # Dismiss message boxes / castle cutscenes / save prompts!
        if press_b_for_msg and (msg != 0 or msg_exp != 0 or mode == 0x1B):
            act = b_btn if (f % 8) < 2 else (st_btn if (f % 8) == 4 else nop)
        else:
            act = nop
        env.step(act)
        acts.append(act)
    return np.stack(acts) if acts else np.zeros((0, 12), dtype=np.int8)


def record_ow_walk_and_enter(
    env: Any,
    dirs: Sequence[str],
    *,
    enter: bool = True,
    step_hold: int = 10,
    settle_max: int = 180,
) -> np.ndarray:
    """Walk on the overworld along ``dirs`` (e.g. ['R', 'U']) and optionally enter the level."""
    acts: list[np.ndarray] = []
    nop = np.zeros(12, dtype=np.int8)
    for d in dirs:
        d_act = chord(d)
        start_pos = (u16(env.wram, 0x1F17), u16(env.wram, 0x1F19), int(env.wram[0x1F11]))
        moved = False
        for f in range(step_hold):
            env.step(d_act)
            acts.append(d_act)
            cur = (u16(env.wram, 0x1F17), u16(env.wram, 0x1F19), int(env.wram[0x1F11]))
            if cur != start_pos:
                moved = True
        # Wait until Mario stops walking on OW
        still = 0
        for f in range(settle_max):
            # If a save prompt or submap transition happens, tap B if msg box opens
            act = chord("B") if (int(env.wram[0x1B88]) != 0 and (f % 10) < 2) else nop
            env.step(act)
            acts.append(act)
            cur = (u16(env.wram, 0x1F17), u16(env.wram, 0x1F19), int(env.wram[0x1F11]))
            if cur != start_pos:
                moved = True
            mode = int(env.wram[0x0100])
            ow_proc = int(env.wram[0x13D9])
            if mode == 0x0E and ow_proc == 3 and int(env.wram[0x1B88]) == 0:
                still += 1
                if still >= 6 and (moved or f >= 20):
                    break
            else:
                still = 0
    if enter:
        b_act = chord("B")
        for f in range(60):
            act = b_act if (f % 6) < 3 else nop
            env.step(act)
            acts.append(act)
            if int(env.wram[0x0100]) != 0x0E:
                break
        # Wait until inside level (mode == 0x14) and gameplay ready
        for f in range(400):
            msg = int(env.wram[0x1426])
            act = b_act if (msg != 0 and (f % 8) < 2) else nop
            env.step(act)
            acts.append(act)
            if int(env.wram[0x0100]) == 0x14 and msg == 0 and int(env.wram[0x0071]) == 0:
                break
    return np.stack(acts) if acts else np.zeros((0, 12), dtype=np.int8)
