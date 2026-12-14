"""Solve Stage 1 (Treetops) from cold power-on Easy boot using fastcore beam search."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from magical_quest.route_builder import (
    BUILD_DIR,
    ROOT,
    _row_to_mask,
    build_easy_boot_segment,
    dump_screenshot,
    load_segment,
    make_mq_fast_env,
    mq_beam_search,
    mq_snapshot,
    save_segment,
    u16,
)
from retro_harness.search import chord


def eval_walk_right_room(wram: memoryview, frame: int, ctx: dict[str, Any]):
    """Generic horizontal room advancement eval."""
    px = u16(wram, 0x049C)
    py = u16(wram, 0x049F)
    hp = int(wram[0x02B1])
    lives = int(wram[0x0372])
    active = int(wram[0x02C0])

    min_lives = ctx.get("min_lives", 2)
    min_hp = ctx.get("min_hp", 1)
    target_x = ctx.get("target_x", 9999)
    max_y = ctx.get("max_y", 2000)
    detect_transition = ctx.get("detect_transition", False)
    start_x = ctx.get("start_x", 0)
    prev_stage = ctx.get("prev_stage", None)
    prev_area = ctx.get("prev_area", None)

    if lives < min_lives or hp < min_hp or py > max_y:
        return -1e9, None, False, True

    # Detect room/area transition: active drops to 0 or x resets low after advancing far
    if detect_transition:
        if active == 0 and frame > 20:
            return 1e6 + hp * 1000.0 - frame * 0.1, ("trans",), True, False
        if prev_stage is not None and int(wram[0x02BB]) != prev_stage and frame > 10:
            return 1e6 + hp * 1000.0 - frame * 0.1, ("stage",), True, False
        if prev_area is not None and int(wram[0x02BC]) != prev_area and frame > 10:
            return 1e6 + hp * 1000.0 - frame * 0.1, ("area",), True, False
        if start_x > 400 and px < 250 and frame > 30:
            return 1e6 + hp * 1000.0 - frame * 0.1, ("resetx",), True, False

    done = px >= target_x
    hp_w = ctx.get("hp_weight", 120.0)
    y_bonus = ctx.get("y_bonus", 0.0) * (1000 - py)
    score = float(px) + hp * hp_w + y_bonus - frame * 0.05
    if done:
        score += 1e5
    bucket = (px // 16, py // 24)
    return score, bucket, done, False


def wait_transition_or_cutscene(
    start_state: bytes,
    *,
    max_frames: int = 1200,
    mash_buttons: tuple[str, ...] = ("-",),
    period: int = 12,
    stop_fn=None,
) -> tuple[np.ndarray, bytes]:
    """Advance through transitions/cutscenes recording exact actions."""
    env = make_mq_fast_env(start_state)
    chords_rows = [chord(c) for c in mash_buttons]
    masks = [_row_to_mask(r) for r in chords_rows]
    acts: list[np.ndarray] = []
    for f in range(max_frames):
        idx = (f // period) % len(masks)
        env.em.step_mask(masks[idx])
        acts.append(chords_rows[idx])
        if stop_fn is not None and stop_fn(env.wram, f + 1):
            break
    arr = np.stack(acts).astype(np.int8, copy=False) if acts else np.zeros((0, 12), dtype=np.int8)
    return arr, env.em.get_state()


def main() -> None:
    print("=== Building 00_boot_easy_s1 ===", flush=True)
    _, st = build_easy_boot_segment()
    env = make_mq_fast_env(st)
    print("Boot end snap:", mq_snapshot(env.wram), flush=True)

    # Segment 01: Stage 1-1 start -> House door (x >= 710) with FULL 5 HP!
    print("=== Solving 01_s1_1_to_house ===", flush=True)
    chords_plat = (
        "R",
        "R+B",
        "R+B/R/R/R",
        "R+Y",
        "R+B+Y",
        "B",
        "L",
        "L+B",
        "-",
        "Y",
    )
    res = mq_beam_search(
        st,
        eval_walk_right_room,
        chords_plat,
        chunk=10,
        width=20,
        max_steps=100,
        jobs=4,
        user_ctx={"target_x": 710, "min_hp": 5, "min_lives": 2, "hp_weight": 200.0},
        early_check_every=2,
        log_every=20,
    )
    print(f"01_s1_1_to_house: found={res.found} f={res.frames} score={res.best_score:.1f} dt={res.elapsed_s:.1f}s", flush=True)
    assert res.found and res.final_state is not None
    env = make_mq_fast_env(res.final_state)
    print("  end snap:", mq_snapshot(env.wram), flush=True)

    # Open door (tap Y, wait 15, tap Y, wait 30, walk right into wizard house)
    acts_extra: list[np.ndarray] = []
    def do(c: str, n: int) -> None:
        r = chord(c)
        m = _row_to_mask(r)
        for _ in range(n):
            env.em.step_mask(m)
            acts_extra.append(r)

    do("Y", 4)
    do("-", 15)
    do("Y", 4)
    do("-", 30)
    do("R", 140)
    # Wait through wizard dialogue (tap Y/B/START periodically or watch x/control return)
    st_wiz_start = env.em.get_state()
    w_before = bytes(env.wram[:0x1000])
    # Wait until Mickey can move again (test by holding R; once x > 920 dialogue is over!)
    for step in range(400):
        # Alternate Y+R and R so dialogue advances fast and Mickey walks right as soon as free
        do("R+Y", 2)
        do("R", 10)
        if u16(env.wram, 0x049C) > 925:
            print(f"  Wizard dialogue finished at step {step}! x={u16(env.wram, 0x049C)}", flush=True)
            break
    # Walk to back window (x >= 1060)
    do("R", 60)
    # Jump through back window!
    do("R+B", 24)
    do("R", 30)
    print("  After house exit snap:", mq_snapshot(env.wram), flush=True)

    full_01 = np.concatenate([res.actions, np.stack(acts_extra)], axis=0)
    st_after_house = env.em.get_state()
    save_segment("01_s1_1_house", full_01, st_after_house, {"snap": mq_snapshot(env.wram)})
    dump_screenshot(st_after_house, ROOT / "logs/probe/seg01_after_house.png")

    # Segment 02: Advance through rest of 1-1 until area transition!
    print("=== Solving 02_s1_1_rest ===", flush=True)
    snap1 = mq_snapshot(env.wram)
    w_s1_1 = bytes(env.wram[:0x2000])
    res2 = mq_beam_search(
        st_after_house,
        eval_walk_right_room,
        chords_plat,
        chunk=12,
        width=28,
        max_steps=200,
        jobs=4,
        user_ctx={
            "target_x": 99999,
            "detect_transition": True,
            "start_x": snap1["x"],
            "min_hp": 3,
            "min_lives": 2,
            "hp_weight": 150.0,
        },
        early_check_every=3,
        log_every=25,
        stall_steps=35,
    )
    print(f"02_s1_1_rest: found={res2.found} f={res2.frames} score={res2.best_score:.1f} dt={res2.elapsed_s:.1f}s", flush=True)
    assert res2.final_state is not None
    env2 = make_mq_fast_env(res2.final_state)
    print("  end snap:", mq_snapshot(env2.wram), flush=True)
    dump_screenshot(res2.final_state, ROOT / "logs/probe/seg02_end.png")

    # Wait 180f if in transition and dump again + diff stage/area bytes!
    acts_wait, st_post = wait_transition_or_cutscene(res2.final_state, max_frames=200, mash_buttons=("-",))
    env3 = make_mq_fast_env(st_post)
    w_s1_2 = bytes(env3.wram[:0x2000])
    print("  post-wait snap:", mq_snapshot(env3.wram), flush=True)
    dump_screenshot(st_post, ROOT / "logs/probe/seg02_postwait.png")
    cands = [
        (hex(i), w_s1_1[i], w_s1_2[i])
        for i in range(0x0400)
        if w_s1_1[i] != w_s1_2[i] and w_s1_1[i] <= 8 and w_s1_2[i] <= 8
    ]
    print("  small-byte diffs 1-1 -> post:", cands, flush=True)
    save_segment("02_s1_1_rest", np.concatenate([res2.actions, acts_wait], axis=0), st_post, {"snap": mq_snapshot(env3.wram)})


if __name__ == "__main__":
    main()
