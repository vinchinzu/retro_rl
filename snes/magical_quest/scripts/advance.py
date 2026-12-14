"""Generic fastcore stage-advancement & boss-discovery helpers for Magical Quest."""

from __future__ import annotations

from typing import Any

import numpy as np

from magical_quest.route_builder import (
    ROOT,
    _row_to_mask,
    dump_screenshot,
    load_segment,
    make_mq_fast_env,
    mq_beam_search,
    mq_snapshot,
    save_segment,
    u16,
)
from retro_harness.search import chord


from magical_quest.evaluators import eval_area_advance


FAST_PLAT_CHORDS = (
    "R",
    "R+B",
    "R+B/R/R/R",
    "R+Y",
    "R+B+Y",
    "B",
    "L+B",
    "-",
)

CLIMB_CHORDS = (
    "R",
    "R+B",
    "L",
    "L+B",
    "B",
    "U",
    "R+Y",
    "L+Y",
    "Y",
    "-",
)


def wait_until_controllable(
    start_state: bytes,
    *,
    max_frames: int = 400,
    min_wait: int = 40,
    mash: tuple[str, ...] = ("-",),
) -> tuple[np.ndarray, bytes]:
    """Step through fade/title card/cutscene until p_state==1 and active==1 and Mickey settles."""
    env = make_mq_fast_env(start_state)
    rows = [chord(c) for c in mash]
    masks = [_row_to_mask(r) for r in rows]
    acts: list[np.ndarray] = []
    ready_streak = 0
    for f in range(max_frames):
        idx = (f // 10) % len(masks)
        env.em.step_mask(masks[idx])
        acts.append(rows[idx])
        w = env.wram
        if f >= min_wait and w[0x02C0] == 1 and w[0x0490] != 0 and u16(w, 0x049C) > 0:
            ready_streak += 1
            if ready_streak >= 140:
                break
        else:
            ready_streak = 0
    arr = np.stack(acts).astype(np.int8, copy=False) if acts else np.zeros((0, 12), dtype=np.int8)
    return arr, env.em.get_state()


def inspect_actors(wram: memoryview | bytes, start: int = 0x0490, end: int = 0x1600, stride: int = 0x50) -> list[dict[str, int]]:
    """Scan active actor structs (exact stride 0x50)."""
    out = []
    for base in range(start, end, stride):
        if wram[base] != 0:
            out.append({
                "base": hex(base),
                "b00": int(wram[base]),
                "b01": int(wram[base + 1]),
                "x": u16(wram, base + 0x0C),
                "y": u16(wram, base + 0x0F),
                "hp": int(wram[base + 0x11]),
            })
    return out


def run_area_segment(
    prev_seg: str,
    new_seg: str,
    *,
    mode: str = "right",
    chords=FAST_PLAT_CHORDS,
    chunk: int = 14,
    width: int = 16,
    max_steps: int = 200,
    stall_steps: int = 25,
    min_hp: int = 2,
    hp_weight: float = 120.0,
    y_bias: float = 0.0,
    x_bias: float = 0.0,
    target_x: int | None = None,
    target_y: int | None = None,
    post_wait: int = 280,
    screenshot_name: str | None = None,
    extra_ctx: dict[str, Any] | None = None,
    jobs: int = 2,
) -> dict[str, Any]:
    """Load prev_seg, beam search across area, wait transition, save new_seg."""
    _, st0, _ = load_segment(prev_seg)
    env0 = make_mq_fast_env(st0)
    w0 = env0.wram
    ctx: dict[str, Any] = {
        "mode": mode,
        "orig_stage": int(w0[0x02AB]),
        "orig_sub_a": int(w0[0x02AC]),
        "orig_sub_b": int(w0[0x02AD]),
        "min_lives": int(w0[0x0372]),
        "min_hp": min_hp,
        "hp_weight": hp_weight,
        "y_bias": y_bias,
        "x_bias": x_bias,
        "target_x": target_x,
        "target_y": target_y,
    }
    if extra_ctx:
        ctx.update(extra_ctx)
    print(
        f"=== {new_seg} from {prev_seg} (stage={ctx['orig_stage']} sub={ctx['orig_sub_a']}/{ctx['orig_sub_b']} "
        f"x={u16(w0, 0x049C)} y={u16(w0, 0x049F)} hp={w0[0x02B1]} outfit={w0[0x02C3]}) ===",
        flush=True,
    )
    res = mq_beam_search(
        st0,
        eval_area_advance,
        chords,
        chunk=chunk,
        width=width,
        max_steps=max_steps,
        jobs=jobs,
        user_ctx=ctx,
        early_check_every=7,
        log_every=20,
        stall_steps=stall_steps,
    )
    print(
        f"  result: found={res.found} f={res.frames} score={res.best_score:.1f} dt={res.elapsed_s:.1f}s",
        flush=True,
    )
    assert res.final_state is not None
    acts = res.actions
    st_end = res.final_state
    if res.found and post_wait > 0:
        w_acts, st_end = wait_until_controllable(st_end, max_frames=post_wait)
        if len(w_acts):
            acts = np.concatenate([acts, w_acts], axis=0)
    env_e = make_mq_fast_env(st_end)
    snap = mq_snapshot(env_e.wram)
    print("  end snap:", snap, flush=True)
    save_segment(new_seg, acts, st_end, {"snap": snap, "found": res.found})
    if screenshot_name:
        dump_screenshot(st_end, ROOT / "logs/probe" / screenshot_name)
    return {"found": res.found, "snap": snap, "frames": len(acts)}


if __name__ == "__main__":
    # Test running Stage 1-2!
    run_area_segment(
        "02_s1_1_rest",
        "03_s1_2",
        mode="right",
        width=16,
        chunk=14,
        max_steps=160,
        stall_steps=25,
        min_hp=2,
        screenshot_name="seg03_s1_2_end.png",
    )
