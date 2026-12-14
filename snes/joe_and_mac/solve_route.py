"""Stage-by-stage Clean route solver for Joe & Mac (SNES).

Chains from cold power-on (``retro.State.NONE``) through Easy mode option select,
overworld map navigation, all stages, bosses, and final boss -> ending & credits.
"""

from __future__ import annotations

import argparse
from typing import Any, Sequence

import numpy as np

from joe_and_mac.route_builder import (
    BUILD_DIR,
    build_easy_boot_segment,
    dump_screenshot,
    jm_beam_search,
    jm_snapshot,
    list_actors,
    load_segment,
    make_jm_fast_env,
    save_segment,
    u16,
)
from retro_harness.search import chord

FAST_TRAVERSE_CHORDS = (
    "R",
    "R+Y/R/R/R",
    "R+B",
    "R+B+Y/R+B/R+B/R+B",
    "R+U+B",
    "L+B",
    "Y",
    "-",
)

CLIMB_TRAVERSE_CHORDS = (
    "R+U+B",
    "L+U+B",
    "U+B",
    "R+B",
    "L+B",
    "R+Y/R/R/R",
    "L+Y/L/L/L",
    "R",
    "L",
    "-",
)

SWIM_CHORDS = (
    "R+B/R/R/R",
    "R+Y/R/R/R",
    "R+U+B/R+U/R+U/R+U",
    "R+D+B/R+D/R+D/R+D",
    "R",
    "U+B/U/U/U",
    "D",
    "L+B/L/L/L",
    "-",
)

FAST_BOSS_CHORDS = (
    "Y",                   # hold Y to charge giant shot!
    "L+Y/L/L/L",           # face/move left + shoot
    "R+Y/R/R/R",           # face/move right + shoot
    "L+D+Y/L+D/L+D/L+D",   # crouch + shoot left (hits low bosses!)
    "R+D+Y/R+D/R+D/R+D",   # crouch + shoot right (hits low bosses!)
    "U+Y/U/-/-",           # shoot upward!
    "B+Y/B/B/B",           # jump + shoot
    "L+U+B",               # super jump left
    "R+U+B",               # super jump right
    "L",                   # walk left / dodge
    "R",                   # walk right / dodge
    "-",                   # release / idle
)


def eval_traverse(wram: memoryview, frame: int, ctx: dict[str, Any]) -> tuple[float, Any, bool, bool]:
    """Generic stage traversal evaluator (horizontal, vertical climb, or combined)."""
    stage = int(wram[0x0081])
    act = int(wram[0x0082])
    hp = int(wram[0x081C])
    lives = int(wram[0x0822])
    x = u16(wram, 0x0803)
    y = u16(wram, 0x0806)
    cam_x = u16(wram, 0x006C)
    cam_y = u16(wram, 0x006E)

    min_lives = ctx.get("min_lives", 2)
    min_hp = ctx.get("min_hp", 1)
    if lives < min_lives or hp < min_hp:
        return -1e9, None, False, True

    # Detect boss trigger or stage exit
    expected_stage = ctx.get("stage", 1)
    goal_cam_x = ctx.get("goal_cam_x", 99999)
    goal_x = ctx.get("goal_x", 99999)
    goal_y_lt = ctx.get("goal_y_lt", -1)
    goal_cam_y_le = ctx.get("goal_cam_y_le", -1)
    goal_act = ctx.get("goal_act", -1)

    done = (
        (stage != expected_stage)
        or (cam_x >= goal_cam_x)
        or (x >= goal_x)
        or (goal_y_lt >= 0 and y <= goal_y_lt)
        or (goal_cam_y_le >= 0 and cam_y <= goal_cam_y_le and x <= ctx.get("max_safe_x", 224))
        or (goal_act >= 0 and act == goal_act)
    )

    wx = float(ctx.get("wx", 1.0))
    wcam_x = float(ctx.get("wcam_x", 0.6))
    wy = float(ctx.get("wy", 0.0))       # negative if climbing up (smaller y is higher!)
    wcam_y = float(ctx.get("wcam_y", 0.0))
    whp = float(ctx.get("hp_weight", 30.0))
    wframe = float(ctx.get("frame_penalty", 0.05))
    wact = float(ctx.get("act_weight", 0.0))

    score = (
        wx * float(x)
        + wcam_x * float(cam_x)
        + wy * float(y)
        + wcam_y * float(cam_y)
        + whp * float(hp)
        + wact * float(act)
        - wframe * float(frame)
    )
    if ctx.get("autoscroll", False):
        sx = x - cam_x
        score -= 0.35 * abs(sx - ctx.get("target_sx", 115))
        if y > 195:
            score -= 3.0 * float(y - 195)
        if y >= 224:
            return -1e9, None, False, True
        vy = int(wram[0x0816]) | (int(wram[0x0817]) << 8)
        if vy == 0:
            score += 18.0
    if ctx.get("max_safe_x", 0) > 0 and x > ctx["max_safe_x"]:
        score -= 5.0 * float(x - ctx["max_safe_x"])
    bucket = (x // 24, y // 28, hp // 4)
    return score, bucket, done, False


def eval_boss_fight(wram: memoryview, frame: int, ctx: dict[str, Any]) -> tuple[float, Any, bool, bool]:
    """Generic boss fight evaluator targeting boss HP at ``boss_hp_addr`` (+ optional extras)."""
    stage = int(wram[0x0081])
    hp = int(wram[0x081C])
    lives = int(wram[0x0822])
    x = u16(wram, 0x0803)
    y = u16(wram, 0x0806)

    boss_hp_addr = ctx.get("boss_hp_addr", 0x111C)
    extra_addrs = ctx.get("extra_boss_hp_addrs", ())
    boss_hp = int(wram[boss_hp_addr]) + sum(int(wram[a]) for a in extra_addrs)
    start_boss_hp = ctx.get("start_boss_hp", 16)

    if lives < ctx.get("min_lives", 2):
        return -1e9, None, False, True
    if hp < ctx.get("min_hp", 1) and lives <= ctx.get("min_lives", 2):
        return -1e9, None, False, True

    expected_stage = ctx.get("stage", 1)
    done = (boss_hp == 0) or (stage != expected_stage)
    damage_dealt = float(start_boss_hp - boss_hp)
    charge = min(int(wram[0x0823]), 48)
    p_flags = int(wram[0x0800])
    grabbed_pen = -120.0 if (p_flags & 0x40) else 0.0
    score = (
        250.0 * damage_dealt
        + 300.0 * float(lives)
        + float(ctx.get("hp_weight", 45.0)) * float(hp)
        + 1.2 * float(charge)
        + grabbed_pen
        - float(ctx.get("frame_penalty", 0.30)) * float(frame)
    )
    if "prefer_x" in ctx:
        score -= float(ctx.get("prefer_x_w", 0.15)) * abs(x - ctx["prefer_x"])
    if ctx.get("track_boss_x", False):
        bx = u16(wram, ctx.get("boss_x_addr", 0x1103))
        by = u16(wram, ctx.get("boss_x_addr", 0x1103) + 3)
        if bx < 60000:
            if ctx.get("avoid_low_boss", False) and by > 110:
                dx = abs(x - bx)
                if dx < 46:
                    score -= 1.2 * float(46 - dx)
                elif dx > 96:
                    score -= 0.25 * float(dx - 96)
            else:
                score -= float(ctx.get("track_boss_x_w", 0.25)) * abs(x - bx)
    if ctx.get("safe_dist", 0) > 0:
        bx = u16(wram, ctx.get("boss_x_addr", 0x1103))
        if bx < 60000:
            score -= float(ctx.get("safe_dist_w", 0.30)) * abs(abs(x - bx) - ctx["safe_dist"])
    if "prefer_y" in ctx:
        score -= float(ctx.get("prefer_y_w", 0.10)) * abs(y - ctx["prefer_y"])
    if ctx.get("bucket_y", False):
        bucket = (boss_hp, x // 28, y // 48, hp)
    else:
        bucket = (boss_hp, x // 24, hp // 2, 1 if charge >= 24 else 0)
    return score, bucket, done, False


def wait_for_overworld(start_state: bytes, seg_name: str, *, settle: int = 100, max_frames: int = 1800) -> bytes:
    """Wait idle after boss death until Overworld Map (mode/stage == 0) is settled."""
    env = make_jm_fast_env(start_state)
    nop = chord("-")
    acts: list[np.ndarray] = []
    ow_cnt = 0
    for f in range(1, max_frames + 1):
        env.step(nop)
        acts.append(nop)
        if env.wram[0x0081] == 0:
            ow_cnt += 1
            if ow_cnt >= settle:
                break
        else:
            ow_cnt = 0
    st = env.em.get_state()
    snap = jm_snapshot(env.wram)
    save_segment(seg_name, np.stack(acts), st, {"snap": snap})
    print(f"[{seg_name}] Returned to OW in {len(acts)}f: pos=({snap['x']},{snap['y']}) lives={snap['lives']} hp={snap['hp']}", flush=True)
    return st


def ow_walk_and_enter(
    start_state: bytes,
    dirs: Sequence[str],
    seg_name: str,
    *,
    enter: bool = True,
    max_step_f: int = 200,
) -> bytes:
    """Walk on the Overworld Map along ``dirs`` and press B to enter the next stage."""
    env = make_jm_fast_env(start_state)
    nop = chord("-")
    b_btn = chord("B")
    acts: list[np.ndarray] = []

    for d_str in dirs:
        a = chord(d_str)
        prev = (u16(env.wram, 0x0803), u16(env.wram, 0x0806))
        still = 0
        moved = False
        for f in range(max_step_f):
            env.step(a)
            acts.append(a)
            pos = (u16(env.wram, 0x0803), u16(env.wram, 0x0806))
            if pos != prev:
                moved = True
                still = 0
            else:
                still += 1
                if still >= 10 and (moved or f > 20):
                    break
            prev = pos
        # Tiny pause between turns
        for _ in range(4):
            env.step(nop)
            acts.append(nop)
        print(f"  [ow] after {d_str}: pos={pos} ({len(acts)}f)", flush=True)

    if enter:
        for _ in range(6):
            env.step(b_btn)
            acts.append(b_btn)
        for f in range(600):
            env.step(nop)
            acts.append(nop)
            if env.wram[0x0081] != 0 and u16(env.wram, 0x0803) > 0:
                for _ in range(20):
                    env.step(nop)
                    acts.append(nop)
                break

    st = env.em.get_state()
    snap = jm_snapshot(env.wram)
    save_segment(seg_name, np.stack(acts), st, {"snap": snap})
    print(f"[{seg_name}] Done in {len(acts)}f: stage={snap['mode']} pos=({snap['x']},{snap['y']}) hp={snap['hp']} lives={snap['lives']}", flush=True)
    return st


def cmd_solve_s2_run() -> None:
    _, st_ow1, _ = load_segment("03_s1_clear_to_ow")
    st_s2 = ow_walk_and_enter(st_ow1, ["R", "U"], "04_ow_to_s2")
    env0 = make_jm_fast_env(st_s2)
    snap0 = jm_snapshot(env0.wram)
    dump_screenshot(st_s2, BUILD_DIR / "s2_start_clean.png")

    res = jm_beam_search(
        st_s2,
        eval_traverse,
        FAST_TRAVERSE_CHORDS,
        chunk=14,
        width=16,
        max_steps=260,
        jobs=4,
        user_ctx={
            "stage": snap0["mode"],
            "min_lives": snap0["lives"],
            "wx": 1.0,
            "wcam_x": 0.6,
            "wy": 0.0,
            "hp_weight": 35.0,
            "frame_penalty": 0.05,
        },
        early_check_every=7,
        log_every=20,
        stall_steps=30,
    )
    print(
        f"Stage 2 run: found={res.found} frames={res.frames} steps={res.steps_run} "
        f"dt={res.elapsed_s:.1f}s score={res.best_score:.1f}",
        flush=True,
    )
    if res.final_state is not None:
        env = make_jm_fast_env(res.final_state)
        snap = jm_snapshot(env.wram)
        print("S2 end snap:", snap, flush=True)
        dump_screenshot(res.final_state, BUILD_DIR / "s2_run_end.png")
        save_segment("05_s2_run", res.actions, res.final_state, {"snap": snap})

        # Wait 250f idle to see if boss spawns and print actors!
        nop = chord("-")
        for f in range(1, 301):
            env.step(nop)
            if f in (60, 120, 200, 300):
                acts = list_actors(env.wram)
                print(f"  S2 wait f={f}: snap={jm_snapshot(env.wram)} actors={[(hex(a['addr']), a['flags'], a['x'], a['y'], a['b1c']) for a in acts[:8]]}", flush=True)
        dump_screenshot(env.em.get_state(), BUILD_DIR / "s2_boss_wait.png")


def solve_boss_segment(
    start_state: bytes,
    seg_name: str,
    *,
    boss_hp_addr: int = 0x111C,
    extra_boss_hp_addrs: tuple[int, ...] = (),
    wait_max: int = 400,
    prefer_x: int | None = None,
    prefer_x_w: float = 0.25,
    track_boss_x: bool = False,
    safe_dist: int = 0,
    hp_weight: float = 110.0,
    min_lives_override: int | None = None,
    width: int = 16,
    chunk: int = 12,
    max_steps: int = 180,
    max_waves: int = 3,
    chords: Sequence[str] = FAST_BOSS_CHORDS,
) -> tuple[bool, bytes]:
    """Wait for boss HP to appear, then beam-search the boss fight to 0 HP (auto-resuming waves)."""
    env = make_jm_fast_env(start_state)
    nop = chord("-")
    wait_acts: list[np.ndarray] = []
    stage = int(env.wram[0x0081])
    for _ in range(wait_max):
        total_hp = int(env.wram[boss_hp_addr]) + sum(int(env.wram[a]) for a in extra_boss_hp_addrs)
        if total_hp >= 8:
            break
        env.step(nop)
        wait_acts.append(nop)
    cur_state = env.em.get_state()
    parts: list[np.ndarray] = [np.stack(wait_acts)] if wait_acts else []

    found = False
    for wave in range(1, max_waves + 1):
        env_w = make_jm_fast_env(cur_state)
        start_boss_hp = int(env_w.wram[boss_hp_addr]) + sum(int(env_w.wram[a]) for a in extra_boss_hp_addrs)
        snap0 = jm_snapshot(env_w.wram)
        if start_boss_hp == 0 or snap0["mode"] != stage:
            found = True
            break
        print(f"[{seg_name} w{wave}] Boss ready: boss_hp={start_boss_hp} snap={snap0}", flush=True)
        ctx: dict[str, Any] = {
            "stage": stage,
            "min_lives": snap0["lives"] if min_lives_override is None else min_lives_override,
            "boss_hp_addr": boss_hp_addr,
            "extra_boss_hp_addrs": extra_boss_hp_addrs,
            "start_boss_hp": start_boss_hp,
            "hp_weight": hp_weight,
            "frame_penalty": 0.25,
        }
        if prefer_x is not None:
            ctx["prefer_x"] = prefer_x
            ctx["prefer_x_w"] = prefer_x_w
        if track_boss_x:
            ctx["track_boss_x"] = True
        if safe_dist > 0:
            ctx["safe_dist"] = safe_dist

        res = jm_beam_search(
            cur_state,
            eval_boss_fight,
            chords,
            chunk=chunk,
            width=width,
            max_steps=max_steps,
            jobs=4,
            user_ctx=ctx,
            early_check_every=max(2, chunk // 2),
            max_per_bucket=4,
            log_every=25,
            stall_steps=0,
        )
        print(
            f"[{seg_name} w{wave}] found={res.found} frames={res.frames} steps={res.steps_run} "
            f"dt={res.elapsed_s:.1f}s score={res.best_score:.1f}",
            flush=True,
        )
        if res.final_state is None:
            break
        parts.append(res.actions)
        cur_state = res.final_state
        env2 = make_jm_fast_env(cur_state)
        end_boss_hp = int(env2.wram[boss_hp_addr]) + sum(int(env2.wram[a]) for a in extra_boss_hp_addrs)
        print(f"[{seg_name} w{wave}] End: boss_hp={end_boss_hp} snap={jm_snapshot(env2.wram)}", flush=True)
        if res.found or end_boss_hp == 0:
            found = True
            break
        if end_boss_hp >= start_boss_hp:
            print(f"[{seg_name} w{wave}] No boss HP progress, stopping waves.", flush=True)
            break

    all_acts = np.concatenate(parts, axis=0) if parts else np.zeros((0, 12), dtype=np.int8)
    env_final = make_jm_fast_env(cur_state)
    snap_end = jm_snapshot(env_final.wram)
    end_boss_hp = int(env_final.wram[boss_hp_addr]) + sum(int(env_final.wram[a]) for a in extra_boss_hp_addrs)
    save_segment(seg_name, all_acts, cur_state, {"snap": snap_end, "found": found, "end_boss_hp": end_boss_hp})
    return found, cur_state


def cmd_solve_s2_finish_and_s3() -> None:
    # Resume from 06_s2_boss (boss_hp=4!) and stitch cleanly into 06_s2_boss_p2!
    _, st_s2_mid, _ = load_segment("06_s2_boss")
    ok, st_s2_dead = solve_boss_segment(
        st_s2_mid, "06_s2_boss_p2", prefer_x=2880, prefer_x_w=0.4, width=22, chunk=8, max_steps=150, wait_max=0
    )
    dump_screenshot(st_s2_dead, BUILD_DIR / "s2_boss_dead.png")
    if not ok:
        print("S2 boss p2 did not finish.", flush=True)
        return
    st_ow2 = wait_for_overworld(st_s2_dead, "07_s2_clear_to_ow")
    dump_screenshot(st_ow2, BUILD_DIR / "ow_after_s2.png")
    # Walk RIGHT past gray node, then RIGHT to Stage 3 red node!
    st_s3 = ow_walk_and_enter(st_ow2, ["R", "R"], "08_ow_to_s3")
    dump_screenshot(st_s3, BUILD_DIR / "s3_start.png")
    env0 = make_jm_fast_env(st_s3)
    snap0 = jm_snapshot(env0.wram)
    if snap0["mode"] == 0:
        print("Still on OW map! Inspect s3_start.png to adjust dirs.", flush=True)
        return

    res = jm_beam_search(
        st_s3,
        eval_traverse,
        FAST_TRAVERSE_CHORDS,
        chunk=14,
        width=16,
        max_steps=260,
        jobs=4,
        user_ctx={
            "stage": snap0["mode"],
            "min_lives": snap0["lives"],
            "wx": 1.0,
            "wcam_x": 0.6,
            "wy": 0.0,
            "hp_weight": 35.0,
            "frame_penalty": 0.05,
        },
        early_check_every=7,
        log_every=20,
        stall_steps=30,
    )
    print(
        f"Stage 3 run: found={res.found} frames={res.frames} steps={res.steps_run} "
        f"dt={res.elapsed_s:.1f}s score={res.best_score:.1f}",
        flush=True,
    )
    if res.final_state is not None:
        env = make_jm_fast_env(res.final_state)
        snap = jm_snapshot(env.wram)
        print("S3 end snap:", snap, flush=True)
        dump_screenshot(res.final_state, BUILD_DIR / "s3_run_end.png")
        save_segment("09_s3_run", res.actions, res.final_state, {"snap": snap})
        nop = chord("-")
        for f in range(1, 301):
            env.step(nop)
            if f in (60, 150, 300):
                acts = list_actors(env.wram)
                print(
                    f"  S3 wait f={f}: snap={jm_snapshot(env.wram)} "
                    f"actors={[(hex(a['addr']), a['flags'], a['x'], a['y'], a['b1c']) for a in acts[:8]]}",
                    flush=True,
                )
        dump_screenshot(env.em.get_state(), BUILD_DIR / "s3_boss_wait.png")


def cmd_solve_s2_boss_and_s3() -> None:
    _, st_s2_end, _ = load_segment("05_s2_run")
    ok, st_s2_dead = solve_boss_segment(
        st_s2_end, "06_s2_boss", prefer_x=2890, prefer_x_w=0.3, width=20, chunk=10, max_steps=150, max_waves=3
    )
    dump_screenshot(st_s2_dead, BUILD_DIR / "s2_boss_end.png")
    if not ok:
        print("S2 boss did not finish in 180 steps; stopping so we can inspect.", flush=True)
        return
    st_ow2 = wait_for_overworld(st_s2_dead, "07_s2_clear_to_ow")
    dump_screenshot(st_ow2, BUILD_DIR / "ow_after_s2.png")
    # Walk RIGHT past gray node, then RIGHT to Stage 3 red node!
    st_s3 = ow_walk_and_enter(st_ow2, ["R", "R"], "08_ow_to_s3")
    dump_screenshot(st_s3, BUILD_DIR / "s3_start.png")
    env0 = make_jm_fast_env(st_s3)
    snap0 = jm_snapshot(env0.wram)
    if snap0["mode"] == 0:
        print("Still on OW map! Inspect s3_start.png to adjust dirs.", flush=True)
        return

    res = jm_beam_search(
        st_s3,
        eval_traverse,
        FAST_TRAVERSE_CHORDS,
        chunk=14,
        width=16,
        max_steps=260,
        jobs=4,
        user_ctx={
            "stage": snap0["mode"],
            "min_lives": snap0["lives"],
            "wx": 1.0,
            "wcam_x": 0.6,
            "wy": 0.0,
            "hp_weight": 35.0,
            "frame_penalty": 0.05,
        },
        early_check_every=7,
        log_every=20,
        stall_steps=30,
    )
    print(
        f"Stage 3 run: found={res.found} frames={res.frames} steps={res.steps_run} "
        f"dt={res.elapsed_s:.1f}s score={res.best_score:.1f}",
        flush=True,
    )
    if res.final_state is not None:
        env = make_jm_fast_env(res.final_state)
        snap = jm_snapshot(env.wram)
        print("S3 end snap:", snap, flush=True)
        dump_screenshot(res.final_state, BUILD_DIR / "s3_run_end.png")
        save_segment("09_s3_run", res.actions, res.final_state, {"snap": snap})
        nop = chord("-")
        for f in range(1, 301):
            env.step(nop)
            if f in (60, 150, 300):
                acts = list_actors(env.wram)
                print(
                    f"  S3 wait f={f}: snap={jm_snapshot(env.wram)} "
                    f"actors={[(hex(a['addr']), a['flags'], a['x'], a['y'], a['b1c']) for a in acts[:8]]}",
                    flush=True,
                )
        dump_screenshot(env.em.get_state(), BUILD_DIR / "s3_boss_wait.png")


def cmd_solve_s3() -> None:
    _, st_s3, _ = load_segment("08_ow_to_s3")
    env0 = make_jm_fast_env(st_s3)
    # Wait past any initial fade-in until player is in stage (cam_y == 768, y > 500)
    nop = chord("-")
    fade_acts: list[np.ndarray] = []
    for _ in range(150):
        if u16(env0.wram, 0x0806) > 400:
            break
        env0.step(nop)
        fade_acts.append(nop)
    st_s3_ready = env0.em.get_state()
    snap0 = jm_snapshot(env0.wram)
    print(f"Stage 3 ready after {len(fade_acts)}f fade: {snap0}", flush=True)

    # Phase 1: Vertical climb UP (y: 959 -> ~0, cam_y: 768 -> 0)!
    res1 = jm_beam_search(
        st_s3_ready,
        eval_traverse,
        CLIMB_TRAVERSE_CHORDS,
        chunk=12,
        width=18,
        max_steps=260,
        jobs=4,
        user_ctx={
            "stage": snap0["mode"],
            "min_lives": snap0["lives"],
            "wx": 0.0,
            "wcam_x": 0.0,
            "wy": -1.5,
            "wcam_y": -0.8,
            "hp_weight": 30.0,
            "frame_penalty": 0.05,
        },
        early_check_every=6,
        log_every=20,
        stall_steps=30,
    )
    print(
        f"S3 climb: found={res1.found} frames={res1.frames} steps={res1.steps_run} "
        f"dt={res1.elapsed_s:.1f}s score={res1.best_score:.1f}",
        flush=True,
    )
    assert res1.final_state is not None
    acts1 = np.concatenate([np.stack(fade_acts), res1.actions], axis=0) if fade_acts else res1.actions
    env1 = make_jm_fast_env(res1.final_state)
    snap1 = jm_snapshot(env1.wram)
    print("S3 climb end snap:", snap1, flush=True)
    dump_screenshot(res1.final_state, BUILD_DIR / "s3_climb_end.png")
    save_segment("09_s3_climb", acts1, res1.final_state, {"snap": snap1})

    # Wait 200f to see if boss spawns at top of climb OR if we need to go right/left!
    env_chk = make_jm_fast_env(res1.final_state)
    boss_found = False
    for f in range(1, 241):
        env_chk.step(nop)
        if f in (60, 120, 240):
            acts = list_actors(env_chk.wram)
            print(
                f"  S3 top wait f={f}: snap={jm_snapshot(env_chk.wram)} "
                f"actors={[(hex(a['addr']), a['flags'], a['x'], a['y'], a['b1c']) for a in acts[:8]]}",
                flush=True,
            )
            if any(a["b1c"] >= 8 for a in acts):
                boss_found = True
    dump_screenshot(env_chk.em.get_state(), BUILD_DIR / "s3_top_wait.png")

    if boss_found:
        # Boss is right here! Solve Stage 3 boss!
        ok, st_s3_dead = solve_boss_segment(
            res1.final_state, "10_s3_boss", width=20, chunk=10, max_steps=160, max_waves=3
        )
        dump_screenshot(st_s3_dead, BUILD_DIR / "s3_boss_end.png")
        if ok:
            st_ow3 = wait_for_overworld(st_s3_dead, "11_s3_clear_to_ow")
            dump_screenshot(st_ow3, BUILD_DIR / "ow_after_s3.png")
    else:
        # Try horizontal right traversal from top of climb!
        print("No boss at top yet — trying horizontal right traversal!", flush=True)
        res2 = jm_beam_search(
            res1.final_state,
            eval_traverse,
            FAST_TRAVERSE_CHORDS,
            chunk=14,
            width=16,
            max_steps=200,
            jobs=4,
            user_ctx={
                "stage": snap1["mode"],
                "min_lives": snap1["lives"],
                "wx": 1.0,
                "wcam_x": 0.6,
                "wy": 0.0,
                "hp_weight": 30.0,
                "frame_penalty": 0.05,
            },
            early_check_every=7,
            log_every=20,
            stall_steps=30,
        )
        assert res2.final_state is not None
        env2 = make_jm_fast_env(res2.final_state)
        print("S3 p2 end snap:", jm_snapshot(env2.wram), flush=True)
        dump_screenshot(res2.final_state, BUILD_DIR / "s3_p2_end.png")
        save_segment("09b_s3_p2", res2.actions, res2.final_state, {"snap": jm_snapshot(env2.wram)})
        for f in range(1, 241):
            env2.step(nop)
            if f in (60, 120, 240):
                acts = list_actors(env2.wram)
                print(
                    f"  S3 p2 wait f={f}: snap={jm_snapshot(env2.wram)} "
                    f"actors={[(hex(a['addr']), a['flags'], a['x'], a['y'], a['b1c']) for a in acts[:8]]}",
                    flush=True,
                )
        dump_screenshot(env2.em.get_state(), BUILD_DIR / "s3_p2_boss_wait.png")


def cmd_solve_s3_boss_and_s4() -> None:
    # Truncate 09_s3_climb cleanly at frame 880 (on boss floor x=207, y=191, cam_y=0!)
    _, st_s3, _ = load_segment("08_ow_to_s3")
    acts_raw, _, _ = load_segment("09_s3_climb")
    acts_trim = acts_raw[:880]
    env = make_jm_fast_env(st_s3)
    for i in range(len(acts_trim)):
        env.step(acts_trim[i])
    st_s3_floor = env.em.get_state()
    snap_fl = jm_snapshot(env.wram)
    save_segment("09_s3_climb", acts_trim, st_s3_floor, {"snap": snap_fl})
    print("Trimmed 09_s3_climb to 880f:", snap_fl, flush=True)

    ok, st_s3_dead = solve_boss_segment(
        st_s3_floor,
        "10_s3_boss",
        track_boss_x=True,
        width=20,
        chunk=10,
        max_steps=160,
        max_waves=3,
    )
    dump_screenshot(st_s3_dead, BUILD_DIR / "s3_boss_end.png")
    if not ok:
        print("S3 boss did not finish; inspect s3_boss_end.png", flush=True)
        return

    st_ow3 = wait_for_overworld(st_s3_dead, "11_s3_clear_to_ow")
    dump_screenshot(st_ow3, BUILD_DIR / "ow_after_s3.png")
    # Walk DOWN then LEFT to Stage 4 red node on river!
    st_s4 = ow_walk_and_enter(st_ow3, ["D", "L"], "12_ow_to_s4")
    # Wait past fade-in so screenshot shows actual Stage 4 gameplay
    env4 = make_jm_fast_env(st_s4)
    nop = chord("-")
    fade4 = []
    for _ in range(100):
        env4.step(nop)
        fade4.append(nop)
        if u16(env4.wram, 0x0803) > 0 and env4.wram[0x0081] != 0 and len(fade4) >= 60:
            break
    st_s4_ready = env4.em.get_state()
    acts12, _, _ = load_segment("12_ow_to_s4")
    save_segment("12_ow_to_s4", np.concatenate([acts12, np.stack(fade4)], axis=0), st_s4_ready, {"snap": jm_snapshot(env4.wram)})
    print("Stage 4 ready:", jm_snapshot(env4.wram), flush=True)
    dump_screenshot(st_s4_ready, BUILD_DIR / "s4_start.png")


TRAVERSE_UNIVERSAL_CHORDS = (
    "R",
    "R+Y/R/R/R",
    "R+B",
    "R+B/R/R/R",           # works for both hopping AND swimming!
    "R+B+Y/R+B/R+B/R+B",
    "R+U+B",
    "L+B",
    "Y",
    "-",
)


def wait_boss_actors(start_state: bytes, wait_max: int = 360) -> tuple[list[np.ndarray], bytes, list[dict[str, int]]]:
    """Wait idle up to ``wait_max`` frames until a boss actor (hp >= 8) appears."""
    env = make_jm_fast_env(start_state)
    nop = chord("-")
    acts: list[np.ndarray] = []
    found_actors: list[dict[str, int]] = []
    for f in range(wait_max):
        cur = [a for a in list_actors(env.wram) if a["b1c"] >= 8]
        if cur:
            found_actors = cur
            break
        env.step(nop)
        acts.append(nop)
    return acts, env.em.get_state(), found_actors


def solve_generic_stage(
    start_seg: str,
    run_seg: str,
    boss_seg: str,
    ow_seg: str,
    next_ow_dirs: Sequence[str] | None,
    next_enter_seg: str | None,
    *,
    tag: str,
    wx: float = 1.0,
    wcam_x: float = 0.6,
    wy: float = 0.0,
    wcam_y: float = 0.0,
    chords: Sequence[str] = TRAVERSE_UNIVERSAL_CHORDS,
    run_chunk: int = 14,
    run_width: int = 16,
    autoscroll: bool = False,
    boss_width: int = 16,
    boss_chunk: int = 12,
    track_boss_x: bool = True,
    max_run_steps: int = 280,
) -> None:
    _, st0, _ = load_segment(start_seg)
    env0 = make_jm_fast_env(st0)
    # Wait past black fade-in (40f)
    nop = chord("-")
    fade = []
    for _ in range(45):
        env0.step(nop)
        fade.append(nop)
    st_ready = env0.em.get_state()
    snap0 = jm_snapshot(env0.wram)
    dump_screenshot(st_ready, BUILD_DIR / f"{tag}_ready.png")
    print(f"[{tag}] Ready after 45f fade: {snap0}", flush=True)

    res = jm_beam_search(
        st_ready,
        eval_traverse,
        chords,
        chunk=run_chunk,
        width=run_width,
        max_steps=max_run_steps,
        jobs=4,
        user_ctx={
            "stage": snap0["mode"],
            "min_lives": snap0["lives"],
            "wx": wx,
            "wcam_x": wcam_x,
            "wy": wy,
            "wcam_y": wcam_y,
            "hp_weight": 35.0,
            "frame_penalty": 0.02 if autoscroll else 0.05,
            "autoscroll": autoscroll,
        },
        early_check_every=max(2, run_chunk // 2),
        log_every=25,
        stall_steps=35,
    )
    print(
        f"[{tag}] Traversal: found={res.found} frames={res.frames} steps={res.steps_run} "
        f"dt={res.elapsed_s:.1f}s score={res.best_score:.1f}",
        flush=True,
    )
    assert res.final_state is not None
    run_acts = np.concatenate([np.stack(fade), res.actions], axis=0)
    env1 = make_jm_fast_env(res.final_state)
    snap1 = jm_snapshot(env1.wram)
    print(f"[{tag}] End of run snap: {snap1}", flush=True)
    dump_screenshot(res.final_state, BUILD_DIR / f"{tag}_run_end.png")
    save_segment(run_seg, run_acts, res.final_state, {"snap": snap1})

    # Detect boss actors
    wait_acts, st_boss_ready, bosses = wait_boss_actors(res.final_state, wait_max=600)
    dump_screenshot(st_boss_ready, BUILD_DIR / f"{tag}_boss_ready.png")
    print(
        f"[{tag}] Boss wait ({len(wait_acts)}f): bosses="
        f"{[(hex(a['addr']), a['flags'], a['x'], a['y'], a['b1c']) for a in bosses]}",
        flush=True,
    )
    if not bosses:
        # Print all actors so we can see if boss needs a second sub-room or different direction!
        env_chk = make_jm_fast_env(st_boss_ready)
        print(
            f"[{tag}] No hp>=8 boss found! snap={jm_snapshot(env_chk.wram)} "
            f"all_actors={[(hex(a['addr']), a['flags'], a['x'], a['y'], a['b1c']) for a in list_actors(env_chk.wram)[:10]]}",
            flush=True,
        )
        return

    boss_hp_addr = bosses[0]["addr"] + 0x1C
    extra_hp_addrs = tuple(a["addr"] + 0x1C for a in bosses[1:])
    print(f"[{tag}] Targeting boss_hp_addr={hex(boss_hp_addr)} extras={[hex(a) for a in extra_hp_addrs]}", flush=True)

    ok, st_dead = solve_boss_segment(
        res.final_state,
        boss_seg,
        boss_hp_addr=boss_hp_addr,
        extra_boss_hp_addrs=extra_hp_addrs,
        track_boss_x=track_boss_x,
        wait_max=650,
        width=boss_width,
        chunk=boss_chunk,
        max_steps=160,
        max_waves=5,
    )
    dump_screenshot(st_dead, BUILD_DIR / f"{tag}_boss_end.png")
    if not ok:
        print(f"[{tag}] Boss did not finish; inspect {tag}_boss_end.png", flush=True)
        return

    st_ow = wait_for_overworld(st_dead, ow_seg)
    dump_screenshot(st_ow, BUILD_DIR / f"ow_after_{tag}.png")
    if next_ow_dirs and next_enter_seg:
        st_next = ow_walk_and_enter(st_ow, next_ow_dirs, next_enter_seg)
        dump_screenshot(st_next, BUILD_DIR / f"{next_enter_seg}_start.png")


def cmd_solve_s4() -> None:
    solve_generic_stage(
        "12_ow_to_s4",
        "13_s4_run",
        "14_s4_boss",
        "15_s4_clear_to_ow",
        ["D"],
        "16_ow_to_s5",
        tag="s4",
        wx=0.0,
        wcam_x=2.0,
        chords=CLIMB_TRAVERSE_CHORDS,
        run_chunk=10,
        run_width=20,
        autoscroll=True,
        max_run_steps=420,
    )


def eval_s4_swarm_boss(wram: memoryview, frame: int, ctx: dict[str, Any]) -> tuple[float, Any, bool, bool]:
    """Evaluator for Stage 4 Ichthyosaurs swarm boss (0x0083 counts down 10 -> 0)."""
    stage = int(wram[0x0081])
    hp = int(wram[0x081C])
    lives = int(wram[0x0822])
    x = u16(wram, 0x0803)
    waves_left = int(wram[0x0083])
    start_waves = int(ctx.get("start_waves", 10))

    if lives < ctx.get("min_lives", 1) or hp < 1:
        return -1e9, None, False, True

    done = (waves_left == 0) or (stage != 4)
    # Sum HP of the 4 active dolphin slots (0x1100, 0x1130, 0x1160, 0x1190)
    dol_hp = 0
    for base in (0x1100, 0x1130, 0x1160, 0x1190):
        if wram[base] != 0:
            dol_hp += min(int(wram[base + 0x1C]), 2)
    waves_done = start_waves - waves_left
    score = (
        800.0 * float(waves_done)
        + 70.0 * float(8 - dol_hp)
        + 35.0 * float(hp)
        - 0.20 * float(frame)
        - 0.15 * abs(x - 2940)
    )
    bucket = (waves_left, dol_hp, x // 28, hp // 4)
    return score, bucket, done, False


def cmd_solve_s4_finish() -> None:
    # 1. Finish Stage 4 autoscroll from 14_s4_boss (cam_x=2257, hp=20!) to cam_x=2816
    _, st_mid, _ = load_segment("14_s4_boss")
    env0 = make_jm_fast_env(st_mid)
    snap0 = jm_snapshot(env0.wram)
    print(f"[s4_p2] Starting from 14_s4_boss: {snap0}", flush=True)
    res_run = jm_beam_search(
        st_mid,
        eval_traverse,
        CLIMB_TRAVERSE_CHORDS,
        chunk=12,
        width=16,
        max_steps=130,
        jobs=4,
        user_ctx={
            "stage": 4,
            "min_lives": snap0["lives"],
            "wx": 0.0,
            "wcam_x": 2.0,
            "goal_cam_x": 2816,
            "hp_weight": 35.0,
            "frame_penalty": 0.02,
            "autoscroll": True,
        },
        early_check_every=6,
        log_every=25,
    )
    assert res_run.final_state is not None
    env1 = make_jm_fast_env(res_run.final_state)
    print(f"[s4_p2] Reached cam_x=2816: found={res_run.found} frames={res_run.frames} snap={jm_snapshot(env1.wram)}", flush=True)
    save_segment("13b_s4_run2", res_run.actions, res_run.final_state, {"snap": jm_snapshot(env1.wram)})

    # Wait until 0x0083 == 10 (boss spawns)
    nop = chord("-")
    wait_acts: list[np.ndarray] = []
    for _ in range(400):
        if env1.wram[0x0083] > 0 and env1.wram[0x1100] != 0:
            break
        env1.step(nop)
        wait_acts.append(nop)
    cur_state = env1.em.get_state()
    parts: list[np.ndarray] = [np.stack(wait_acts)] if wait_acts else []
    print(f"[14b_s4_boss] Spawned after {len(wait_acts)}f: 0x83={env1.wram[0x83]} snap={jm_snapshot(env1.wram)}", flush=True)

    found = False
    for wave in range(1, 9):
        ew = make_jm_fast_env(cur_state)
        wleft = int(ew.wram[0x0083])
        if wleft == 0 or ew.wram[0x0081] != 4:
            found = True
            break
        print(f"[14b_s4_boss w{wave}] waves_left={wleft} snap={jm_snapshot(ew.wram)}", flush=True)
        res_b = jm_beam_search(
            cur_state,
            eval_s4_swarm_boss,
            FAST_BOSS_CHORDS,
            chunk=12,
            width=16,
            max_steps=130,
            jobs=4,
            user_ctx={"min_lives": int(ew.wram[0x0822]), "start_waves": wleft},
            early_check_every=6,
            max_per_bucket=4,
            log_every=25,
        )
        print(f"[14b_s4_boss w{wave}] found={res_b.found} frames={res_b.frames} dt={res_b.elapsed_s:.1f}s score={res_b.best_score:.1f}", flush=True)
        if res_b.final_state is None:
            break
        parts.append(res_b.actions)
        cur_state = res_b.final_state
        ew2 = make_jm_fast_env(cur_state)
        print(f"[14b_s4_boss w{wave}] End: waves_left={ew2.wram[0x83]} snap={jm_snapshot(ew2.wram)}", flush=True)
        if res_b.found or ew2.wram[0x0083] == 0 or ew2.wram[0x0081] != 4:
            found = True
            break

    all_acts = np.concatenate(parts, axis=0) if parts else np.zeros((0, 12), dtype=np.int8)
    ef = make_jm_fast_env(cur_state)
    save_segment("14b_s4_boss", all_acts, cur_state, {"snap": jm_snapshot(ef.wram), "found": found, "waves_left": int(ef.wram[0x83])})
    dump_screenshot(cur_state, BUILD_DIR / "s4_swarm_end.png")
    if not found:
        print("Stage 4 swarm boss did not finish!", flush=True)
        return

    st_ow4 = wait_for_overworld(cur_state, "15_s4_clear_to_ow")
    dump_screenshot(st_ow4, BUILD_DIR / "ow_after_s4_real.png")
    st_s5 = ow_walk_and_enter(st_ow4, ["D"], "16_ow_to_s5")
    # Wait past fade-in
    env5 = make_jm_fast_env(st_s5)
    f5 = []
    for _ in range(60):
        env5.step(nop)
        f5.append(nop)
    acts16, _, _ = load_segment("16_ow_to_s5")
    st_s5_r = env5.em.get_state()
    save_segment("16_ow_to_s5", np.concatenate([acts16, np.stack(f5)], axis=0), st_s5_r, {"snap": jm_snapshot(env5.wram)})
    print("Stage 5 ready:", jm_snapshot(env5.wram), flush=True)
    dump_screenshot(st_s5_r, BUILD_DIR / "s5_start.png")


SHMUP_CHORDS = (
    "L",
    "R",
    "U",
    "D",
    "L+Y/L/L/L",
    "R+Y/R/R/R",
    "D+Y/D/D/D",
    "U+Y/U/U/U",
    "Y/-/-/-",
    "-",
)


def cmd_solve_s5() -> None:
    solve_generic_stage(
        "16_ow_to_s5",
        "17_s5_run",
        "18_s5_boss",
        "19_s5_clear_to_ow",
        ["R"],
        "20_ow_to_s6",
        tag="s5",
        wx=0.0,
        wcam_x=0.0,
        wy=0.2,
        wcam_y=2.0,
        chords=SHMUP_CHORDS,
        run_chunk=12,
        run_width=16,
        autoscroll=False,
        max_run_steps=380,
    )


def cmd_solve_s5_boss_and_s6() -> None:
    _, st_s5_end, _ = load_segment("17_s5_run")
    env = make_jm_fast_env(st_s5_end)
    nop = chord("-")
    rt = chord("R")
    acts: list[np.ndarray] = []
    # Walk right 50 frames to x~77 so Joe isn't on the left edge, then wait for boss (0x111C >= 8)
    for _ in range(50):
        env.step(rt)
        acts.append(rt)
    for _ in range(650):
        if env.wram[0x111C] >= 8:
            break
        env.step(nop)
        acts.append(nop)
    st_spawn = env.em.get_state()
    print(f"[17b_s5_wait] Boss ready after {len(acts)}f: boss_hp={env.wram[0x111C]} snap={jm_snapshot(env.wram)}", flush=True)
    save_segment("17b_s5_wait_boss", np.stack(acts), st_spawn, {"snap": jm_snapshot(env.wram)})

    ok, st_dead = solve_boss_segment(
        st_spawn,
        "18_s5_boss",
        boss_hp_addr=0x111C,
        prefer_x=96,
        prefer_x_w=0.12,
        track_boss_x=False,
        width=18,
        chunk=12,
        max_steps=160,
        max_waves=4,
        wait_max=0,
    )
    dump_screenshot(st_dead, BUILD_DIR / "s5_boss_end.png")
    if not ok:
        print("Stage 5 boss did not finish!", flush=True)
        return

    st_ow5 = wait_for_overworld(st_dead, "19_s5_clear_to_ow")
    dump_screenshot(st_ow5, BUILD_DIR / "ow_after_s5.png")
    # Walk RIGHT into Cave Stage 6!
    st_s6 = ow_walk_and_enter(st_ow5, ["R"], "20_ow_to_s6", max_step_f=260)
    env6 = make_jm_fast_env(st_s6)
    f6 = []
    for _ in range(60):
        env6.step(nop)
        f6.append(nop)
    acts20, _, _ = load_segment("20_ow_to_s6")
    st_s6_r = env6.em.get_state()
    save_segment("20_ow_to_s6", np.concatenate([acts20, np.stack(f6)], axis=0), st_s6_r, {"snap": jm_snapshot(env6.wram)})
    print("Stage 6 ready:", jm_snapshot(env6.wram), flush=True)
    dump_screenshot(st_s6_r, BUILD_DIR / "s6_start.png")


def cmd_solve_s5_finish() -> None:
    _, st_s5_mid, _ = load_segment("18_s5_boss")
    env0 = make_jm_fast_env(st_s5_mid)
    print(f"[18b_s5_boss] Resuming: boss_hp={env0.wram[0x111C]} snap={jm_snapshot(env0.wram)}", flush=True)
    ok, st_dead = solve_boss_segment(
        st_s5_mid,
        "18b_s5_boss_p2",
        boss_hp_addr=0x111C,
        prefer_x=None,
        track_boss_x=True,
        width=18,
        chunk=10,
        max_steps=150,
        max_waves=4,
        wait_max=0,
    )
    dump_screenshot(st_dead, BUILD_DIR / "s5_boss_p2_end.png")
    if not ok:
        print("Stage 5 boss p2 did not finish!", flush=True)
        return
    st_ow5 = wait_for_overworld(st_dead, "19_s5_clear_to_ow")
    dump_screenshot(st_ow5, BUILD_DIR / "ow_after_s5.png")
    st_s6 = ow_walk_and_enter(st_ow5, ["R"], "20_ow_to_s6", max_step_f=260)
    env6 = make_jm_fast_env(st_s6)
    nop = chord("-")
    f6 = []
    for _ in range(70):
        env6.step(nop)
        f6.append(nop)
    acts20, _, _ = load_segment("20_ow_to_s6")
    st_s6_r = env6.em.get_state()
    save_segment("20_ow_to_s6", np.concatenate([acts20, np.stack(f6)], axis=0), st_s6_r, {"snap": jm_snapshot(env6.wram)})
    print("Stage 6 ready:", jm_snapshot(env6.wram), flush=True)
    dump_screenshot(st_s6_r, BUILD_DIR / "s6_start.png")


def cmd_solve_s5_p3() -> None:
    _, st_mid, _ = load_segment("18b_s5_boss_p2")
    env0 = make_jm_fast_env(st_mid)
    print(f"[18c_s5_boss] Resuming: boss_hp={env0.wram[0x111C]} snap={jm_snapshot(env0.wram)}", flush=True)
    ok, st_dead = solve_boss_segment(
        st_mid,
        "18c_s5_boss_p3",
        boss_hp_addr=0x111C,
        track_boss_x=True,
        min_lives_override=0,
        width=16,
        chunk=10,
        max_steps=150,
        max_waves=3,
        wait_max=0,
    )
    dump_screenshot(st_dead, BUILD_DIR / "s5_boss_p3_end.png")
    if not ok:
        print("Stage 5 boss p3 did not finish!", flush=True)
        return
    st_ow5 = wait_for_overworld(st_dead, "19_s5_clear_to_ow")
    dump_screenshot(st_ow5, BUILD_DIR / "ow_after_s5.png")
    st_s6 = ow_walk_and_enter(st_ow5, ["R"], "20_ow_to_s6", max_step_f=260)
    env6 = make_jm_fast_env(st_s6)
    nop = chord("-")
    f6 = []
    for _ in range(70):
        env6.step(nop)
        f6.append(nop)
    acts20, _, _ = load_segment("20_ow_to_s6")
    st_s6_r = env6.em.get_state()
    save_segment("20_ow_to_s6", np.concatenate([acts20, np.stack(f6)], axis=0), st_s6_r, {"snap": jm_snapshot(env6.wram)})
    print("Stage 6 ready:", jm_snapshot(env6.wram), flush=True)
    dump_screenshot(st_s6_r, BUILD_DIR / "s6_start.png")


def cmd_solve_s6() -> None:
    solve_generic_stage(
        "20_ow_to_s6",
        "21_s6_run",
        "22_s6_boss",
        "23_s6_clear_to_ow",
        None,
        None,
        tag="s6",
        wx=1.0,
        wcam_x=0.6,
        chords=TRAVERSE_UNIVERSAL_CHORDS,
        run_chunk=14,
        run_width=16,
        boss_width=16,
        boss_chunk=10,
        track_boss_x=True,
        max_run_steps=300,
    )


def cmd_solve_s6_p2() -> None:
    _, st_chute, _ = load_segment("21_s6_run")
    env0 = make_jm_fast_env(st_chute)
    snap0 = jm_snapshot(env0.wram)
    print(f"[s6_chute] Start: {snap0}", flush=True)
    # 1. Drop cleanly down the spiked crystal chute and continue right to x>=2300!
    res1 = jm_beam_search(
        st_chute,
        eval_traverse,
        CLIMB_TRAVERSE_CHORDS,
        chunk=6,
        width=20,
        max_steps=90,
        jobs=4,
        user_ctx={
            "stage": 6,
            "min_lives": 0,
            "wx": 2.0,
            "wcam_x": 1.0,
            "wy": 0.4,
            "goal_x": 2320,
            "hp_weight": 10.0,
            "frame_penalty": 0.05,
        },
        early_check_every=3,
        log_every=20,
    )
    assert res1.final_state is not None
    env1 = make_jm_fast_env(res1.final_state)
    print(f"[s6_chute] Done: found={res1.found} frames={res1.frames} snap={jm_snapshot(env1.wram)}", flush=True)
    dump_screenshot(res1.final_state, BUILD_DIR / "s6_after_chute.png")
    save_segment("21b_s6_chute", res1.actions, res1.final_state, {"snap": jm_snapshot(env1.wram)})

    # 2. Run rest of Stage 6 -> Boss -> Overworld!
    solve_generic_stage(
        "21b_s6_chute",
        "21c_s6_run2",
        "22_s6_boss",
        "23_s6_clear_to_ow",
        None,
        None,
        tag="s6_p2",
        wx=1.0,
        wcam_x=0.6,
        chords=TRAVERSE_UNIVERSAL_CHORDS,
        run_chunk=12,
        run_width=16,
        boss_width=16,
        boss_chunk=10,
        track_boss_x=True,
        max_run_steps=260,
    )


def cmd_solve_s6_boss() -> None:
    _, st_s6_end, _ = load_segment("21c_s6_run2")
    env = make_jm_fast_env(st_s6_end)
    nop = chord("-")
    lf = chord("L")
    acts: list[np.ndarray] = []
    # Walk left 80f to center-left of ice arena so Mammoth enters from the right cleanly!
    for _ in range(80):
        env.step(lf)
        acts.append(lf)
    for _ in range(600):
        if env.wram[0x111C] >= 8:
            break
        env.step(nop)
        acts.append(nop)
    st_spawn = env.em.get_state()
    print(f"[21d_s6_wait] Boss ready after {len(acts)}f: boss_hp={env.wram[0x111C]} snap={jm_snapshot(env.wram)}", flush=True)
    dump_screenshot(st_spawn, BUILD_DIR / "s6_mammoth_spawn.png")
    save_segment("21d_s6_wait_boss", np.stack(acts), st_spawn, {"snap": jm_snapshot(env.wram)})

    ok, st_dead = solve_boss_segment(
        st_spawn,
        "22_s6_boss",
        boss_hp_addr=0x111C,
        track_boss_x=False,
        safe_dist=100,
        hp_weight=115.0,
        width=18,
        chunk=10,
        max_steps=180,
        max_waves=6,
        wait_max=0,
    )
    dump_screenshot(st_dead, BUILD_DIR / "s6_boss_end.png")
    if not ok:
        print("Stage 6 Mammoth boss did not finish!", flush=True)
        return
    st_ow6 = wait_for_overworld(st_dead, "23_s6_clear_to_ow")
    dump_screenshot(st_ow6, BUILD_DIR / "ow_after_s6.png")


def cmd_solve_s7() -> None:
    _, st0, _ = load_segment("24_ow_to_s7")
    env0 = make_jm_fast_env(st0)
    nop = chord("-")
    fade: list[np.ndarray] = []
    # Wait until cam_y == 768 and y > 800, plus 40f fade-in
    for _ in range(120):
        env0.step(nop)
        fade.append(nop)
        if u16(env0.wram, 0x006E) > 500 and len(fade) >= 60:
            break
    st_ready = env0.em.get_state()
    snap0 = jm_snapshot(env0.wram)
    dump_screenshot(st_ready, BUILD_DIR / "s7_ready.png")
    print(f"[s7] Ready after {len(fade)}f: {snap0}", flush=True)

    res = jm_beam_search(
        st_ready,
        eval_traverse,
        CLIMB_TRAVERSE_CHORDS,
        chunk=12,
        width=18,
        max_steps=260,
        jobs=4,
        user_ctx={
            "stage": 7,
            "min_lives": snap0["lives"],
            "wx": 0.0,
            "wcam_x": 0.0,
            "wy": -1.5,
            "wcam_y": -0.8,
            "goal_cam_y_le": 0,
            "max_safe_x": 220,
            "hp_weight": 45.0,
            "frame_penalty": 0.05,
        },
        early_check_every=6,
        log_every=25,
        stall_steps=35,
    )
    print(
        f"[s7] Climb: found={res.found} frames={res.frames} steps={res.steps_run} "
        f"dt={res.elapsed_s:.1f}s score={res.best_score:.1f}",
        flush=True,
    )
    assert res.final_state is not None
    run_acts = np.concatenate([np.stack(fade), res.actions], axis=0)
    env1 = make_jm_fast_env(res.final_state)
    snap1 = jm_snapshot(env1.wram)
    print(f"[s7] Climb end snap: {snap1}", flush=True)
    dump_screenshot(res.final_state, BUILD_DIR / "s7_climb_end.png")
    save_segment("25_s7_run", run_acts, res.final_state, {"snap": snap1})

    wait_acts, st_boss_ready, bosses = wait_boss_actors(res.final_state, wait_max=600)
    dump_screenshot(st_boss_ready, BUILD_DIR / "s7_boss_ready.png")
    print(
        f"[s7] Boss wait ({len(wait_acts)}f): bosses="
        f"{[(hex(a['addr']), a['flags'], a['x'], a['y'], a['b1c']) for a in bosses]}",
        flush=True,
    )
    if not bosses:
        env_chk = make_jm_fast_env(st_boss_ready)
        print(
            f"[s7] No hp>=8 boss! snap={jm_snapshot(env_chk.wram)} "
            f"all_actors={[(hex(a['addr']), a['flags'], a['x'], a['y'], a['b1c']) for a in list_actors(env_chk.wram)[:10]]}",
            flush=True,
        )
        return

    boss_hp_addr = bosses[0]["addr"] + 0x1C
    extra_hp_addrs = tuple(a["addr"] + 0x1C for a in bosses[1:])
    ok, st_dead = solve_boss_segment(
        res.final_state,
        "26_s7_boss",
        boss_hp_addr=boss_hp_addr,
        extra_boss_hp_addrs=extra_hp_addrs,
        track_boss_x=True,
        hp_weight=115.0,
        wait_max=650,
        width=18,
        chunk=10,
        max_steps=180,
        max_waves=5,
    )
    dump_screenshot(st_dead, BUILD_DIR / "s7_boss_end.png")
    if not ok:
        print("[s7] Boss did not finish!", flush=True)
        return
    st_ow7 = wait_for_overworld(st_dead, "27_s7_clear_to_ow")
    dump_screenshot(st_ow7, BUILD_DIR / "ow_after_s7.png")
    st_s8 = ow_walk_and_enter(st_ow7, ["R", "D"], "28_ow_to_s8", max_step_f=220)
    dump_screenshot(st_s8, BUILD_DIR / "s8_start.png")


def cmd_solve_s8() -> None:
    _, st0, _ = load_segment("28_ow_to_s8")
    env0 = make_jm_fast_env(st0)
    nop = chord("-")
    fade: list[np.ndarray] = []
    for _ in range(130):
        env0.step(nop)
        fade.append(nop)
        if u16(env0.wram, 0x0803) == 64 and len(fade) >= 100:
            break
    st_ready = env0.em.get_state()
    snap0 = jm_snapshot(env0.wram)
    print(f"[s8] Ready after {len(fade)}f: {snap0}", flush=True)
    dump_screenshot(st_ready, BUILD_DIR / "s8_ready.png")

    res = jm_beam_search(
        st_ready,
        eval_traverse,
        TRAVERSE_UNIVERSAL_CHORDS,
        chunk=12,
        width=18,
        max_steps=300,
        jobs=4,
        user_ctx={
            "stage": 8,
            "min_lives": 0,
            "wx": 1.0,
            "wcam_x": 0.6,
            "wy": 0.0,
            "hp_weight": 60.0,
            "frame_penalty": 0.05,
        },
        early_check_every=6,
        log_every=25,
        stall_steps=35,
    )
    print(
        f"[s8] Traversal: found={res.found} frames={res.frames} steps={res.steps_run} "
        f"dt={res.elapsed_s:.1f}s score={res.best_score:.1f}",
        flush=True,
    )
    assert res.final_state is not None
    run_acts = np.concatenate([np.stack(fade), res.actions], axis=0)
    env1 = make_jm_fast_env(res.final_state)
    snap1 = jm_snapshot(env1.wram)
    print(f"[s8] Run end snap: {snap1}", flush=True)
    dump_screenshot(res.final_state, BUILD_DIR / "s8_run_end.png")
    save_segment("29_s8_run", run_acts, res.final_state, {"snap": snap1})

    wait_acts, st_boss_ready, bosses = wait_boss_actors(res.final_state, wait_max=600)
    dump_screenshot(st_boss_ready, BUILD_DIR / "s8_boss_ready.png")
    print(
        f"[s8] Boss wait ({len(wait_acts)}f): bosses="
        f"{[(hex(a['addr']), a['flags'], a['x'], a['y'], a['b1c']) for a in bosses]}",
        flush=True,
    )
    if not bosses:
        env_chk = make_jm_fast_env(st_boss_ready)
        print(
            f"[s8] No hp>=8 boss! snap={jm_snapshot(env_chk.wram)} "
            f"all_actors={[(hex(a['addr']), a['flags'], a['x'], a['y'], a['b1c']) for a in list_actors(env_chk.wram)[:10]]}",
            flush=True,
        )
        return

    boss_hp_addr = bosses[0]["addr"] + 0x1C
    extra_hp_addrs = tuple(a["addr"] + 0x1C for a in bosses[1:])
    ok, st_dead = solve_boss_segment(
        res.final_state,
        "30_s8_boss",
        boss_hp_addr=boss_hp_addr,
        extra_boss_hp_addrs=extra_hp_addrs,
        safe_dist=90,
        hp_weight=115.0,
        wait_max=650,
        width=18,
        chunk=10,
        max_steps=180,
        max_waves=5,
    )
    dump_screenshot(st_dead, BUILD_DIR / "s8_boss_end.png")
    if not ok:
        print("[s8] Boss did not finish!", flush=True)
        return
    st_ow8 = wait_for_overworld(st_dead, "31_s8_clear_to_ow")
    dump_screenshot(st_ow8, BUILD_DIR / "ow_after_s8.png")
    st_s9 = ow_walk_and_enter(st_ow8, ["R"], "32_ow_to_s9", max_step_f=220)
    dump_screenshot(st_s9, BUILD_DIR / "s9_start.png")


def cmd_solve_s9() -> None:
    _, st0, _ = load_segment("32_ow_to_s9")
    env0 = make_jm_fast_env(st0)
    nop = chord("-")
    fade: list[np.ndarray] = []
    for _ in range(130):
        env0.step(nop)
        fade.append(nop)
        if u16(env0.wram, 0x0803) == 64 and len(fade) >= 100:
            break
    st_ready = env0.em.get_state()
    snap0 = jm_snapshot(env0.wram)
    print(f"[s9] Ready after {len(fade)}f: {snap0}", flush=True)
    dump_screenshot(st_ready, BUILD_DIR / "s9_ready.png")

    res = jm_beam_search(
        st_ready,
        eval_traverse,
        TRAVERSE_UNIVERSAL_CHORDS,
        chunk=12,
        width=18,
        max_steps=300,
        jobs=4,
        user_ctx={
            "stage": 9,
            "min_lives": 0,
            "wx": 1.0,
            "wcam_x": 0.6,
            "wy": 0.0,
            "goal_cam_x": 2814,
            "hp_weight": 110.0,
            "frame_penalty": 0.05,
        },
        early_check_every=6,
        log_every=25,
        stall_steps=35,
    )
    print(
        f"[s9] Traversal: found={res.found} frames={res.frames} steps={res.steps_run} "
        f"dt={res.elapsed_s:.1f}s score={res.best_score:.1f}",
        flush=True,
    )
    assert res.final_state is not None
    run_acts = np.concatenate([np.stack(fade), res.actions], axis=0)
    env1 = make_jm_fast_env(res.final_state)
    snap1 = jm_snapshot(env1.wram)
    print(f"[s9] Run end snap: {snap1}", flush=True)
    dump_screenshot(res.final_state, BUILD_DIR / "s9_run_end.png")
    save_segment("33_s9_run", run_acts, res.final_state, {"snap": snap1})

    wait_acts, st_boss_ready, bosses = wait_boss_actors(res.final_state, wait_max=600)
    dump_screenshot(st_boss_ready, BUILD_DIR / "s9_boss_ready.png")
    print(
        f"[s9] Boss wait ({len(wait_acts)}f): bosses="
        f"{[(hex(a['addr']), a['flags'], a['x'], a['y'], a['b1c']) for a in bosses]}",
        flush=True,
    )
    if not bosses:
        env_chk = make_jm_fast_env(st_boss_ready)
        print(
            f"[s9] No hp>=8 boss! snap={jm_snapshot(env_chk.wram)} "
            f"all_actors={[(hex(a['addr']), a['flags'], a['x'], a['y'], a['b1c']) for a in list_actors(env_chk.wram)[:10]]}",
            flush=True,
        )
        return

    boss_hp_addr = bosses[0]["addr"] + 0x1C
    extra_hp_addrs = tuple(a["addr"] + 0x1C for a in bosses[1:])
    # Wait ~180f idle while Ankylosaurus finishes its intro walk (flags 201 -> 137) so boss_hp is vulnerable!
    ok, st_dead = solve_boss_segment(
        res.final_state,
        "34_s9_boss",
        boss_hp_addr=boss_hp_addr,
        extra_boss_hp_addrs=extra_hp_addrs,
        safe_dist=80,
        hp_weight=115.0,
        wait_max=650,
        width=18,
        chunk=10,
        max_steps=180,
        max_waves=5,
    )
    dump_screenshot(st_dead, BUILD_DIR / "s9_boss_end.png")
    if not ok:
        print("[s9] Boss did not finish!", flush=True)
        return
    st_ow9 = wait_for_overworld(st_dead, "35_s9_clear_to_ow")
    dump_screenshot(st_ow9, BUILD_DIR / "ow_after_s9.png")
    st_s10 = ow_walk_and_enter(st_ow9, ["R"], "36_ow_to_s10", max_step_f=220)
    dump_screenshot(st_s10, BUILD_DIR / "s10_start.png")


def cmd_solve_s9_p2() -> None:
    _, st0, _ = load_segment("33_s9_run")
    env0 = make_jm_fast_env(st0)
    print(f"[s9_p2] Start: {jm_snapshot(env0.wram)}", flush=True)
    res = jm_beam_search(
        st0,
        eval_traverse,
        TRAVERSE_UNIVERSAL_CHORDS,
        chunk=10,
        width=20,
        max_steps=120,
        jobs=4,
        user_ctx={
            "stage": 9,
            "min_lives": 0,
            "wx": 1.2,
            "wcam_x": 0.8,
            "wy": 0.0,
            "goal_cam_x": 2814,
            "hp_weight": 85.0,
            "frame_penalty": 0.05,
        },
        early_check_every=5,
        log_every=25,
        stall_steps=35,
    )
    assert res.final_state is not None
    env1 = make_jm_fast_env(res.final_state)
    snap1 = jm_snapshot(env1.wram)
    print(f"[s9_p2] Done: found={res.found} frames={res.frames} snap={snap1}", flush=True)
    dump_screenshot(res.final_state, BUILD_DIR / "s9_p2_end.png")
    save_segment("33b_s9_run2", res.actions, res.final_state, {"snap": snap1})

    wait_acts, st_boss_ready, bosses = wait_boss_actors(res.final_state, wait_max=600)
    print(
        f"[s9_p2] Boss wait ({len(wait_acts)}f): bosses="
        f"{[(hex(a['addr']), a['flags'], a['x'], a['y'], a['b1c']) for a in bosses]}",
        flush=True,
    )
    if not bosses:
        return
    boss_hp_addr = bosses[0]["addr"] + 0x1C
    extra_hp_addrs = tuple(a["addr"] + 0x1C for a in bosses[1:])
    ok, st_dead = solve_boss_segment(
        res.final_state,
        "34_s9_boss",
        boss_hp_addr=boss_hp_addr,
        extra_boss_hp_addrs=extra_hp_addrs,
        safe_dist=85,
        hp_weight=115.0,
        wait_max=650,
        width=18,
        chunk=10,
        max_steps=180,
        max_waves=5,
    )
    dump_screenshot(st_dead, BUILD_DIR / "s9_boss_end.png")
    if not ok:
        print("[s9_p2] Boss did not finish!", flush=True)
        return
    st_ow9 = wait_for_overworld(st_dead, "35_s9_clear_to_ow")
    dump_screenshot(st_ow9, BUILD_DIR / "ow_after_s9.png")
    st_s10 = ow_walk_and_enter(st_ow9, ["R"], "36_ow_to_s10", max_step_f=220)
    dump_screenshot(st_s10, BUILD_DIR / "s10_start.png")


def eval_ankylo_boss(wram: memoryview, frame: int, ctx: dict[str, Any]) -> tuple[float, Any, bool, bool]:
    """Dedicated Stage 9 Ankylosaurus evaluator: dodge while rolled, match height & hit when b01==13."""
    stage = int(wram[0x0081])
    hp = int(wram[0x081C])
    lives = int(wram[0x0822])
    x = u16(wram, 0x0803)
    y = u16(wram, 0x0806)
    bhp = int(wram[0x111C])
    b01 = int(wram[0x1101])
    bx = u16(wram, 0x1103)
    by = u16(wram, 0x1106)
    start_bhp = int(ctx["start_bhp"])

    if lives < 0 or hp < int(ctx.get("min_hp", 1)):
        return -1e9, None, False, True

    # Stop immediately on dealing damage (or defeating boss!)
    done = (bhp < start_bhp) or (bhp == 0) or (stage != 9)
    dmg = float(start_bhp - bhp)
    score = 1000.0 * dmg + 120.0 * float(hp) - 0.05 * float(frame)
    if b01 == 13:
        # VULNERABLE! Match boss Y (platform y=95 vs ground y=175) and stand ~75px in front of boss!
        target_y = 95 if by < 130 else 175
        target_x = max(2830, min(3050, bx - 75 if bx > 2940 else bx + 75))
        score += 150.0 - 1.5 * abs(y - target_y) - 0.4 * abs(x - target_x)
    else:
        # Rolled / bouncing: stay safely away from boss!
        if bx < 60000 and by < 60000:
            dist = abs(x - bx) + abs(y - by)
            score += min(120.0, 0.5 * float(dist))
    bucket = (bhp, 1 if y < 130 else 0, x // 24, hp)
    return score, bucket, done, False


def cmd_solve_s9_boss() -> None:
    _, st0, _ = load_segment("33b_s9_run2")
    env = make_jm_fast_env(st0)
    acts_wait: list[np.ndarray] = []
    # Switch to Boomerang (SELECT), walk safely to x=2820, wait 1080f past unskippable intro roll at 0 damage!
    for f in range(1, 1081):
        px = u16(env.wram, 0x0803)
        if 10 <= f <= 13:
            a = chord("SE")
        elif f < 220 and px > 2820:
            a = chord("L")
        else:
            a = chord("-")
        env.step(a)
        acts_wait.append(a)
    cur_state = env.em.get_state()
    print(f"[34a_s9_wait] Ready @ 1080f: snap={jm_snapshot(env.wram)} boss_hp={env.wram[0x111C]} b01={env.wram[0x1101]}", flush=True)
    save_segment("34a_s9_wait", np.stack(acts_wait), cur_state, {"snap": jm_snapshot(env.wram)})

    parts: list[np.ndarray] = []
    ok = False
    for hit_i in range(1, 22):
        ew = make_jm_fast_env(cur_state)
        cur_bhp = int(ew.wram[0x111C])
        snap_w = jm_snapshot(ew.wram)
        cur_hp = snap_w["hp"]
        if cur_bhp == 0 or snap_w["mode"] != 9:
            ok = True
            break
        print(f"[34_s9_boss hit {hit_i}] bhp={cur_bhp} hp={cur_hp} b01={ew.wram[0x1101]} pos=({snap_w['x']},{snap_w['y']})", flush=True)
        # First try strict 0-damage hit! Fallback to allowing 2 damage only if 0-damage fails.
        res = jm_beam_search(
            cur_state,
            eval_ankylo_boss,
            FAST_BOSS_CHORDS,
            chunk=10,
            width=18,
            max_steps=160,
            jobs=4,
            user_ctx={"start_bhp": cur_bhp, "min_hp": cur_hp},
            early_check_every=5,
            max_per_bucket=4,
            log_every=50,
        )
        if not res.found and cur_hp > 2:
            print(f"[34_s9_boss hit {hit_i}] 0-damage missed; retrying allowing 2 dmg...", flush=True)
            res = jm_beam_search(
                cur_state,
                eval_ankylo_boss,
                FAST_BOSS_CHORDS,
                chunk=10,
                width=20,
                max_steps=160,
                jobs=4,
                user_ctx={"start_bhp": cur_bhp, "min_hp": max(1, cur_hp - 2)},
                early_check_every=5,
                max_per_bucket=4,
                log_every=50,
            )
        print(
            f"[34_s9_boss hit {hit_i}] found={res.found} frames={res.frames} dt={res.elapsed_s:.1f}s score={res.best_score:.1f}",
            flush=True,
        )
        if res.final_state is None:
            break
        parts.append(res.actions)
        cur_state = res.final_state
        ew2 = make_jm_fast_env(cur_state)
        new_bhp = int(ew2.wram[0x111C])
        print(f"[34_s9_boss hit {hit_i}] End: bhp={new_bhp} hp={ew2.wram[0x81c]} b01={ew2.wram[0x1101]}", flush=True)
        # Checkpoint after every hit so we never lose progress!
        save_segment("34_s9_boss", np.concatenate(parts, axis=0), cur_state, {"snap": jm_snapshot(ew2.wram), "bhp": new_bhp})
        if new_bhp == 0 or ew2.wram[0x0081] != 9:
            ok = True
            break
        if new_bhp >= cur_bhp:
            print(f"[34_s9_boss hit {hit_i}] No damage dealt in 1300f, stopping.", flush=True)
            break

    dump_screenshot(cur_state, BUILD_DIR / "s9_boss_end.png")
    if not ok:
        print("[s9_boss] Ankylosaurus did not finish!", flush=True)
        return
    st_ow9 = wait_for_overworld(cur_state, "35_s9_clear_to_ow")
    dump_screenshot(st_ow9, BUILD_DIR / "ow_after_s9.png")
    st_s10 = ow_walk_and_enter(st_ow9, ["R"], "36_ow_to_s10", max_step_f=220)
    dump_screenshot(st_s10, BUILD_DIR / "s10_start.png")


def cmd_solve_s10() -> None:
    _, st0, _ = load_segment("36_ow_to_s10")
    env0 = make_jm_fast_env(st0)
    nop = chord("-")
    fade: list[np.ndarray] = []
    for _ in range(130):
        env0.step(nop)
        fade.append(nop)
        if u16(env0.wram, 0x0803) == 64 and len(fade) >= 100:
            break
    st_ready = env0.em.get_state()
    snap0 = jm_snapshot(env0.wram)
    print(f"[s10] Ready after {len(fade)}f: {snap0}", flush=True)
    dump_screenshot(st_ready, BUILD_DIR / "s10_ready.png")

    res = jm_beam_search(
        st_ready,
        eval_traverse,
        TRAVERSE_UNIVERSAL_CHORDS,
        chunk=12,
        width=18,
        max_steps=320,
        jobs=4,
        user_ctx={
            "stage": 10,
            "min_lives": 0,
            "wx": 1.0,
            "wcam_x": 0.6,
            "wy": 0.0,
            "goal_cam_x": 2814,
            "hp_weight": 80.0,
            "frame_penalty": 0.05,
        },
        early_check_every=6,
        log_every=25,
        stall_steps=35,
    )
    print(
        f"[s10] Traversal: found={res.found} frames={res.frames} steps={res.steps_run} "
        f"dt={res.elapsed_s:.1f}s score={res.best_score:.1f}",
        flush=True,
    )
    assert res.final_state is not None
    run_acts = np.concatenate([np.stack(fade), res.actions], axis=0)
    env1 = make_jm_fast_env(res.final_state)
    snap1 = jm_snapshot(env1.wram)
    print(f"[s10] Run end snap: {snap1}", flush=True)
    dump_screenshot(res.final_state, BUILD_DIR / "s10_run_end.png")
    save_segment("37_s10_run", run_acts, res.final_state, {"snap": snap1})

    wait_acts, st_boss_ready, bosses = wait_boss_actors(res.final_state, wait_max=600)
    dump_screenshot(st_boss_ready, BUILD_DIR / "s10_boss_ready.png")
    print(
        f"[s10] Boss wait ({len(wait_acts)}f): bosses="
        f"{[(hex(a['addr']), a['flags'], a['x'], a['y'], a['b1c']) for a in bosses]}",
        flush=True,
    )
    if not bosses:
        env_chk = make_jm_fast_env(st_boss_ready)
        print(
            f"[s10] No hp>=8 boss! snap={jm_snapshot(env_chk.wram)} "
            f"all_actors={[(hex(a['addr']), a['flags'], a['x'], a['y'], a['b1c']) for a in list_actors(env_chk.wram)[:10]]}",
            flush=True,
        )
        return

    boss_hp_addr = bosses[0]["addr"] + 0x1C
    extra_hp_addrs = tuple(a["addr"] + 0x1C for a in bosses[1:])
    ok, st_dead = solve_boss_segment(
        res.final_state,
        "38_s10_boss",
        boss_hp_addr=boss_hp_addr,
        extra_boss_hp_addrs=extra_hp_addrs,
        safe_dist=90,
        hp_weight=115.0,
        wait_max=650,
        width=18,
        chunk=10,
        max_steps=180,
        max_waves=6,
    )
    dump_screenshot(st_dead, BUILD_DIR / "s10_boss_end.png")
    if not ok:
        print("[s10] Boss did not finish!", flush=True)
        return
    st_ow10 = wait_for_overworld(st_dead, "39_s10_clear_to_ow")
    dump_screenshot(st_ow10, BUILD_DIR / "ow_after_s10.png")
    # Walk UP past blue bonus node & gray node straight to the FINAL STAGE!
    st_s11 = ow_walk_and_enter(st_ow10, ["U", "U", "U"], "40_ow_to_s11", max_step_f=220)
    dump_screenshot(st_s11, BUILD_DIR / "s11_start.png")


def cmd_solve_s11_p1() -> None:
    _, st0, _ = load_segment("40_ow_to_s11")
    env0 = make_jm_fast_env(st0)
    nop = chord("-")
    fade: list[np.ndarray] = []
    for _ in range(160):
        env0.step(nop)
        fade.append(nop)
        if env0.wram[0x0082] == 0 and len(fade) >= 120:
            break
    st_ready = env0.em.get_state()
    snap0 = jm_snapshot(env0.wram)
    print(f"[s11] Ready after {len(fade)}f: {snap0}", flush=True)
    dump_screenshot(st_ready, BUILD_DIR / "s11_ready.png")

    res = jm_beam_search(
        st_ready,
        eval_traverse,
        TRAVERSE_UNIVERSAL_CHORDS,
        chunk=12,
        width=18,
        max_steps=340,
        jobs=4,
        user_ctx={
            "stage": 11,
            "min_lives": 0,
            "wx": 1.0,
            "wcam_x": 0.6,
            "wy": 0.0,
            "hp_weight": 90.0,
            "frame_penalty": 0.05,
        },
        early_check_every=6,
        log_every=25,
        stall_steps=35,
    )
    print(
        f"[s11] Traversal: found={res.found} frames={res.frames} steps={res.steps_run} "
        f"dt={res.elapsed_s:.1f}s score={res.best_score:.1f}",
        flush=True,
    )
    assert res.final_state is not None
    run_acts = np.concatenate([np.stack(fade), res.actions], axis=0)
    env1 = make_jm_fast_env(res.final_state)
    snap1 = jm_snapshot(env1.wram)
    print(f"[s11] Run end snap: {snap1}", flush=True)
    dump_screenshot(res.final_state, BUILD_DIR / "s11_run_end.png")
    save_segment("41_s11_run", run_acts, res.final_state, {"snap": snap1})

    wait_acts, st_boss_ready, bosses = wait_boss_actors(res.final_state, wait_max=600)
    dump_screenshot(st_boss_ready, BUILD_DIR / "s11_boss_ready.png")
    print(
        f"[s11] Boss wait ({len(wait_acts)}f): bosses="
        f"{[(hex(a['addr']), a['flags'], a['x'], a['y'], a['b1c']) for a in bosses]}",
        flush=True,
    )
    env_chk = make_jm_fast_env(st_boss_ready)
    print(
        f"[s11] Post-wait snap={jm_snapshot(env_chk.wram)} "
        f"all_actors={[(hex(a['addr']), a['flags'], a['x'], a['y'], a['b1c']) for a in list_actors(env_chk.wram)[:10]]}",
        flush=True,
    )


def cmd_solve_s11_boss1() -> None:
    _, st0, _ = load_segment("41_s11_run")
    env = make_jm_fast_env(st0)
    nop = chord("-")
    lf = chord("L")
    acts: list[np.ndarray] = []
    # Walk left 90f away from right edge where Giant T-Rex enters, then wait for boss (0x111C >= 8)!
    for _ in range(90):
        env.step(lf)
        acts.append(lf)
    for _ in range(300):
        if env.wram[0x111C] >= 8:
            break
        env.step(nop)
        acts.append(nop)
    # Wait 80 more frames for Giant T-Rex head to appear fully
    for _ in range(80):
        env.step(nop)
        acts.append(nop)
    st_spawn = env.em.get_state()
    print(f"[41b_s11_wait] Ready @ {len(acts)}f: bhp={env.wram[0x111C]} snap={jm_snapshot(env.wram)}", flush=True)
    dump_screenshot(st_spawn, BUILD_DIR / "s11_boss1_spawn.png")
    save_segment("41b_s11_wait", np.stack(acts), st_spawn, {"snap": jm_snapshot(env.wram)})

    ok, st_dead = solve_boss_segment(
        st_spawn,
        "42_s11_boss1",
        boss_hp_addr=0x111C,
        safe_dist=95,
        hp_weight=120.0,
        wait_max=0,
        width=18,
        chunk=10,
        max_steps=180,
        max_waves=6,
    )
    dump_screenshot(st_dead, BUILD_DIR / "s11_boss1_end.png")
    if not ok:
        print("[s11_boss1] Boss 1 did not finish!", flush=True)
        return
    # Watch what happens for 900 frames after Boss 1 dies (swallowed into belly -> Final Boss or Credits!)
    env2 = make_jm_fast_env(st_dead)
    post = []
    for f in range(1, 901):
        env2.step(nop)
        post.append(nop)
        if f % 100 == 0:
            print(
                f"  post-s11-b1 f={f:4d}: {jm_snapshot(env2.wram)} | "
                f"acts={[(hex(a['addr']), a['flags'], a['x'], a['y'], a['b1c']) for a in list_actors(env2.wram)[:4]]}",
                flush=True,
            )
        if f in (200, 450, 700, 900):
            dump_screenshot(env2.em.get_state(), BUILD_DIR / f"s11_post_b1_{f:04d}.png")
    save_segment("42b_s11_post_b1_probe", np.stack(post), env2.em.get_state(), {"snap": jm_snapshot(env2.wram)})


def cmd_solve_s12() -> None:
    # Transition cleanly from 42_s11_boss1 -> Stage 12 (T-Rex Belly)
    _, st_b1_dead, _ = load_segment("42_s11_boss1")
    env0 = make_jm_fast_env(st_b1_dead)
    nop = chord("-")
    trans: list[np.ndarray] = []
    s12_cnt = 0
    for _ in range(1800):
        env0.step(nop)
        trans.append(nop)
        if env0.wram[0x0081] == 12:
            s12_cnt += 1
            if s12_cnt >= 60:
                break
        else:
            s12_cnt = 0
    st_s12 = env0.em.get_state()
    snap0 = jm_snapshot(env0.wram)
    print(f"[42b_s11_to_s12] Entered Stage 12 in {len(trans)}f: {snap0}", flush=True)
    save_segment("42b_s11_to_s12", np.stack(trans), st_s12, {"snap": snap0})
    dump_screenshot(st_s12, BUILD_DIR / "s12_ready.png")

    # Traverse T-Rex Belly -> Final Boss!
    res = jm_beam_search(
        st_s12,
        eval_traverse,
        TRAVERSE_UNIVERSAL_CHORDS,
        chunk=12,
        width=18,
        max_steps=340,
        jobs=4,
        user_ctx={
            "stage": 12,
            "min_lives": 0,
            "wx": 1.0,
            "wcam_x": 0.6,
            "wy": 0.0,
            "hp_weight": 95.0,
            "frame_penalty": 0.05,
        },
        early_check_every=6,
        log_every=25,
        stall_steps=35,
    )
    print(
        f"[s12] Traversal: found={res.found} frames={res.frames} steps={res.steps_run} "
        f"dt={res.elapsed_s:.1f}s score={res.best_score:.1f}",
        flush=True,
    )
    assert res.final_state is not None
    env1 = make_jm_fast_env(res.final_state)
    snap1 = jm_snapshot(env1.wram)
    print(f"[s12] Run end snap: {snap1}", flush=True)
    dump_screenshot(res.final_state, BUILD_DIR / "s12_run_end.png")
    save_segment("43_s12_run", res.actions, res.final_state, {"snap": snap1})

    wait_acts, st_boss_ready, bosses = wait_boss_actors(res.final_state, wait_max=600)
    dump_screenshot(st_boss_ready, BUILD_DIR / "s12_final_boss_ready.png")
    print(
        f"[s12] Final Boss wait ({len(wait_acts)}f): bosses="
        f"{[(hex(a['addr']), a['flags'], a['x'], a['y'], a['b1c']) for a in bosses]}",
        flush=True,
    )
    env_chk = make_jm_fast_env(st_boss_ready)
    print(
        f"[s12] Post-wait snap={jm_snapshot(env_chk.wram)} "
        f"all_actors={[(hex(a['addr']), a['flags'], a['x'], a['y'], a['b1c']) for a in list_actors(env_chk.wram)[:10]]}",
        flush=True,
    )


def eval_final_boss_p1(wram: memoryview, frame: int, ctx: dict[str, Any]) -> tuple[float, Any, bool, bool]:
    """Final Boss Phase 1: destroy all batches of Stone Plant Heads (0x1B00, 0x1B20) until 0x1101 != 2."""
    stage = int(wram[0x0081])
    hp = int(wram[0x081C])
    lives = int(wram[0x0822])
    x = u16(wram, 0x0803)
    b01 = int(wram[0x1101])
    bhp = int(wram[0x111C])
    if lives < 0 or hp < 1:
        return -1e9, None, False, True

    # Phase 2 starts when 0x1101 != 2 (or boss HP < 80 or stage changes!)
    done = (b01 != 2) or (bhp < 80) or (stage != 12)
    h1 = int(wram[0x1B1C]) if (wram[0x1B00] & 0x80) else 0
    h2 = int(wram[0x1B3C]) if (wram[0x1B20] & 0x80) else 0
    heads_hp = min(h1, 8) + min(h2, 8)
    # Also reward clearing a batch (heads_hp == 0 -> stop early per wave or score high!)
    batch_done = bool(ctx.get("stop_on_batch_clear", False)) and (heads_hp == 0) and (frame >= 60)
    if batch_done:
        done = True
    score = (
        180.0 * float(16 - heads_hp)
        + 120.0 * float(hp)
        - 0.15 * float(frame)
        - 0.10 * abs(x - 2944)
    )
    if b01 != 2:
        score += 5000.0
    bucket = (b01, heads_hp, x // 24, hp // 2)
    return score, bucket, done, False


def cmd_solve_s12_p1() -> None:
    _, st0, _ = load_segment("43_s12_run")
    env = make_jm_fast_env(st0)
    nop = chord("-")
    lf = chord("L")
    wait_acts: list[np.ndarray] = []
    # Walk left to x=2930 and wait until first Stone Plant Head drops (0x1B00 & 0x80 and b1c > 0)
    for f in range(1, 800):
        a = lf if (f <= 90 and u16(env.wram, 0x0803) > 2930) else nop
        env.step(a)
        wait_acts.append(a)
        if env.wram[0x1101] == 2 and (env.wram[0x1B00] & 0x80) and env.wram[0x1B1C] > 0 and f >= 680:
            break
    cur_state = env.em.get_state()
    print(f"[44a_s12_wait] Ready @ {len(wait_acts)}f: snap={jm_snapshot(env.wram)} b01={env.wram[0x1101]} h1={env.wram[0x1B1C]} h2={env.wram[0x1B3C]}", flush=True)
    save_segment("44a_s12_wait", np.stack(wait_acts), cur_state, {"snap": jm_snapshot(env.wram)})

    parts: list[np.ndarray] = []
    phase2_reached = False
    for batch_i in range(1, 10):
        ew = make_jm_fast_env(cur_state)
        b01 = int(ew.wram[0x1101])
        if b01 != 2 or ew.wram[0x111C] < 80 or ew.wram[0x0081] != 12:
            phase2_reached = True
            break
        # Wait up to 200f if heads are currently respawning (heads_hp == 0)
        respawn_acts: list[np.ndarray] = []
        for _ in range(250):
            h1 = int(ew.wram[0x1B1C]) if (ew.wram[0x1B00] & 0x80) else 0
            h2 = int(ew.wram[0x1B3C]) if (ew.wram[0x1B20] & 0x80) else 0
            if ew.wram[0x1101] != 2 or h1 + h2 > 0:
                break
            ew.step(nop)
            respawn_acts.append(nop)
        if respawn_acts:
            parts.append(np.stack(respawn_acts))
            cur_state = ew.em.get_state()
        if ew.wram[0x1101] != 2:
            phase2_reached = True
            print(f"[44_s12_p1] PHASE 2 TRIGGERED after respawn wait! b01={ew.wram[0x1101]} snap={jm_snapshot(ew.wram)}", flush=True)
            break

        print(
            f"[44_s12_p1 batch {batch_i}] b01={ew.wram[0x1101]} hp={ew.wram[0x81c]} "
            f"h1={ew.wram[0x1B1C]} h2={ew.wram[0x1B3C]} bhp={ew.wram[0x111C]}",
            flush=True,
        )
        res = jm_beam_search(
            cur_state,
            eval_final_boss_p1,
            FAST_BOSS_CHORDS,
            chunk=10,
            width=18,
            max_steps=110,
            jobs=4,
            user_ctx={"stop_on_batch_clear": True},
            early_check_every=5,
            max_per_bucket=4,
            log_every=25,
        )
        print(f"[44_s12_p1 batch {batch_i}] found={res.found} frames={res.frames} dt={res.elapsed_s:.1f}s score={res.best_score:.1f}", flush=True)
        if res.final_state is None:
            break
        parts.append(res.actions)
        cur_state = res.final_state
        ew2 = make_jm_fast_env(cur_state)
        print(
            f"[44_s12_p1 batch {batch_i}] End: b01={ew2.wram[0x1101]} hp={ew2.wram[0x81c]} "
            f"h1={ew2.wram[0x1B1C] if ew2.wram[0x1B00]&0x80 else 0} "
            f"h2={ew2.wram[0x1B3C] if ew2.wram[0x1B20]&0x80 else 0} bhp={ew2.wram[0x111C]}",
            flush=True,
        )
        save_segment("44_s12_p1", np.concatenate(parts, axis=0), cur_state, {"snap": jm_snapshot(ew2.wram), "b01": int(ew2.wram[0x1101])})
        if ew2.wram[0x1101] != 2:
            phase2_reached = True
            break

    dump_screenshot(cur_state, BUILD_DIR / "s12_p1_end.png")
    print(f"[44_s12_p1] Finished! phase2_reached={phase2_reached}", flush=True)


DEVIL_CHORDS = (
    "U+B",                 # pure super-jump straight UP! (do NOT combine with Y!)
    "U+Y/U/-/-",           # throw Stone Wheel straight UP (at jump peak or ground)!
    "L+U+Y/L+U/L+U/L+U",   # drift left + throw UP!
    "R+U+Y/R+U/R+U/R+U",   # drift right + throw UP!
    "L+U+B",               # super-jump left (dodge/align!)
    "R+U+B",               # super-jump right (dodge/align!)
    "L+Y/L/L/L",           # move left + throw horizontal!
    "R+Y/R/R/R",           # move right + throw horizontal!
    "L",                   # walk left / dodge
    "R",                   # walk right / dodge
    "-",                   # idle / fall
)


def cmd_solve_final_boss() -> None:
    _, st_p1, _ = load_segment("44_s12_p1")
    env = make_jm_fast_env(st_p1)
    nop = chord("-")
    wait_acts: list[np.ndarray] = []
    for f in range(1, 900):
        env.step(nop)
        wait_acts.append(nop)
        if env.wram[0x1101] == 4:
            break
    cur_state = env.em.get_state()
    print(
        f"[44b_s12_devil_wait] Ready @ {len(wait_acts)}f: bhp={env.wram[0x111C]} b01={env.wram[0x1101]} "
        f"snap={jm_snapshot(env.wram)}",
        flush=True,
    )
    save_segment("44b_s12_devil_wait", np.stack(wait_acts), cur_state, {"snap": jm_snapshot(env.wram)})

    parts: list[np.ndarray] = []
    found = False
    for wave in range(1, 20):
        ew = make_jm_fast_env(cur_state)
        cur_bhp = int(ew.wram[0x111C])
        snap_w = jm_snapshot(ew.wram)
        if cur_bhp == 0 or snap_w["mode"] != 12:
            found = True
            break
        print(
            f"[45_final_boss w{wave}] bhp={cur_bhp} hp={snap_w['hp']} b01={ew.wram[0x1101]} "
            f"p=({snap_w['x']},{snap_w['y']}) boss=({u16(ew.wram,0x1103)},{u16(ew.wram,0x1106)})",
            flush=True,
        )
        res = jm_beam_search(
            cur_state,
            eval_boss_fight,
            DEVIL_CHORDS,
            chunk=8,
            width=18,
            max_steps=180,
            jobs=4,
            user_ctx={
                "stage": 12,
                "min_lives": 0,
                "boss_hp_addr": 0x111C,
                "start_boss_hp": cur_bhp,
                "track_boss_x": True,
                "track_boss_x_w": 0.35,
                "hp_weight": 115.0,
                "frame_penalty": 0.12,
            },
            early_check_every=4,
            max_per_bucket=4,
            log_every=45,
        )
        print(
            f"[45_final_boss w{wave}] found={res.found} frames={res.frames} dt={res.elapsed_s:.1f}s score={res.best_score:.1f}",
            flush=True,
        )
        if res.final_state is None:
            break
        parts.append(res.actions)
        cur_state = res.final_state
        ew2 = make_jm_fast_env(cur_state)
        new_bhp = int(ew2.wram[0x111C])
        print(f"[45_final_boss w{wave}] End: bhp={new_bhp} hp={ew2.wram[0x81c]} b01={ew2.wram[0x1101]} mode={ew2.wram[0x81]}", flush=True)
        save_segment("45_final_boss", np.concatenate(parts, axis=0), cur_state, {"snap": jm_snapshot(ew2.wram), "bhp": new_bhp})
        if res.found or new_bhp == 0 or ew2.wram[0x0081] != 12:
            found = True
            break
        if new_bhp >= cur_bhp:
            print(f"[45_final_boss w{wave}] No damage in 1600f, stopping.", flush=True)
            break

    dump_screenshot(cur_state, BUILD_DIR / "s12_final_boss_end.png")
    if not found:
        print("[45_final_boss] Final boss not finished yet!", flush=True)
        return

    print("FINAL BOSS DEFEATED!! Capturing Ending & Credits!", flush=True)
    env_end = make_jm_fast_env(cur_state)
    end_acts: list[np.ndarray] = []
    for f in range(1, 6001):
        env_end.step(nop)
        end_acts.append(nop)
        if f in (300, 600, 1000, 1500, 2000, 3000, 4000, 5000, 6000):
            print(f"  ending f={f:4d}: {jm_snapshot(env_end.wram)}", flush=True)
            dump_screenshot(env_end.em.get_state(), BUILD_DIR / f"ending_{f:04d}.png")
    save_segment("46_ending_credits", np.stack(end_acts), env_end.em.get_state(), {"snap": jm_snapshot(env_end.wram)})


BLUE_DEVIL_CHORDS = (
    # 12-frame super-jump + upward Stone Wheel throw macros (reach y=32..48 in 1 step!)
    "U+B/U+B/U+B/U+B/U+B/U+B/U+B/U+B/U+Y/U/U/U",
    "L+U+B/L+U+B/L+U+B/L+U+B/L+U+B/L+U+B/L+U+B/L+U+B/L+U+Y/L+U/L+U/L+U",
    "R+U+B/R+U+B/R+U+B/R+U+B/R+U+B/R+U+B/R+U+B/R+U+B/R+U+Y/R+U/R+U/R+U",
    "U+B",                 # pure super-jump hold (higher arc!)
    "U+Y/U/-/-",           # throw Stone Wheel straight UP (peak/mid-air followup!)
    "L+U+Y/L+U/L+U/L+U",   # drift left + throw UP
    "R+U+Y/R+U/R+U/R+U",   # drift right + throw UP
    "Y/-/-/-",             # stand & throw horizontal (when boss swoops low!)
    "L+Y/L/L/L",           # move left + throw horizontal
    "R+Y/R/R/R",           # move right + throw horizontal
    "L",                   # walk/dodge left
    "R",                   # walk/dodge right
    "-",                   # idle / fall
)


def eval_blue_devil_hit(wram: memoryview, frame: int, ctx: dict[str, Any]) -> tuple[float, Any, bool, bool]:
    """Hit-by-hit 0-damage evaluator for Stage 12 True Final Boss (Blue Devil, 80 HP)."""
    stage = int(wram[0x0081])
    hp = int(wram[0x081C])
    lives = int(wram[0x0822])
    x = u16(wram, 0x0803)
    y = u16(wram, 0x0806)
    boss_hp = int(wram[0x111C])
    bx = u16(wram, 0x1103)
    by = u16(wram, 0x1106)

    if lives < 0 or hp < ctx.get("min_hp", 1):
        return -1e9, None, False, True

    target_bhp = int(ctx.get("target_bhp", 0))
    start_bhp = int(ctx.get("start_boss_hp", 80))
    done = (boss_hp <= target_bhp) or (boss_hp == 0) or (stage != 12)
    dmg = float(start_bhp - boss_hp)

    score = 300.0 * dmg + 120.0 * float(hp) - 0.04 * float(frame)
    if by <= 95:
        score += 0.06 * float(max(0, 207 - y))
        if bx < 60000:
            score -= 0.08 * abs(x - bx)
    else:
        if bx < 60000:
            dx = abs(x - bx)
            if dx < 50:
                score -= 0.8 * float(50 - dx)
            elif dx > 110:
                score -= 0.1 * float(dx - 110)
    if int(wram[0x0800]) & 0x40:
        score -= 100.0
    bucket = (boss_hp, x // 24, y // 48, hp)
    return score, bucket, done, False


BLUE_HIT_CHORDS = (
    "U+B",
    "L+U+B",
    "R+U+B",
    "U+Y/U/-/-",
    "L+U+Y/L+U/L+U/L+U",
    "R+U+Y/R+U/R+U/R+U",
    "Y/-/-/-",
    "L+Y/L/L/L",
    "R+Y/R/R/R",
    "L",
    "R",
    "-",
)


def cmd_solve_blue_devil() -> None:
    """Solve Stage 12 True Final Boss (Blue Devil, 80 HP) hit-by-hit (0-dmg preferred), then capture Ending & Credits."""
    _, st_wait, _ = load_segment("45b_s12_blue_wait")
    cur_state = st_wait
    parts: list[np.ndarray] = []
    nop = chord("-")
    # Resume automatically if 46_blue_devil already made progress with bhp < 80? Start fresh from 45b_s12_blue_wait!
    ew0 = make_jm_fast_env(cur_state)
    print(
        f"[46_blue_devil] Starting hit-by-hit from 45b_s12_blue_wait: bhp={ew0.wram[0x111C]} "
        f"hp={ew0.wram[0x081C]} b01={ew0.wram[0x1101]}",
        flush=True,
    )

    found = False
    for hit_i in range(1, 50):
        ew = make_jm_fast_env(cur_state)
        cur_bhp = int(ew.wram[0x111C])
        cur_hp = int(ew.wram[0x081C])
        mode = int(ew.wram[0x0081])
        if cur_bhp == 0 or mode != 12:
            found = True
            break
        target_3 = max(0, cur_bhp - 3)
        print(
            f"[46_blue_devil hit {hit_i}] bhp={cur_bhp}->{target_3} hp={cur_hp} b01={ew.wram[0x1101]} "
            f"p=({u16(ew.wram,0x0803)},{u16(ew.wram,0x0806)}) boss=({u16(ew.wram,0x1103)},{u16(ew.wram,0x1106)})",
            flush=True,
        )
        # Try 0-damage 3-dmg hit first (fast! up to 110 steps = 880f), then any-damage 0-hp-loss, then allow -2 hp!
        attempts = [
            (target_3, cur_hp, 110, 28),
            (cur_bhp - 1, cur_hp, 110, 28),
            (target_3, max(1, cur_hp - 2), 110, 28),
            (cur_bhp - 1, 1, 130, 28),
        ]
        res = None
        for tgt, mhp, msteps, w_beam in attempts:
            r = jm_beam_search(
                cur_state,
                eval_blue_devil_hit,
                BLUE_HIT_CHORDS,
                chunk=8,
                width=w_beam,
                max_steps=msteps,
                jobs=4,
                user_ctx={
                    "start_boss_hp": cur_bhp,
                    "target_bhp": tgt,
                    "min_hp": mhp,
                },
                early_check_every=4,
                max_per_bucket=2,
                log_every=0,
            )
            if r.found and r.final_state is not None:
                res = r
                break
        if res is None or res.final_state is None:
            print(f"[46_blue_devil hit {hit_i}] Could not land hit in 1040f, stopping.", flush=True)
            break
        parts.append(res.actions)
        cur_state = res.final_state
        ew2 = make_jm_fast_env(cur_state)
        new_bhp = int(ew2.wram[0x111C])
        new_hp = int(ew2.wram[0x081C])
        print(
            f"  -> HIT! bhp: {cur_bhp}->{new_bhp} (-{cur_bhp - new_bhp}) hp={new_hp} "
            f"in {res.frames}f ({res.elapsed_s:.1f}s) b01={ew2.wram[0x1101]}",
            flush=True,
        )
        save_segment("46_blue_devil", np.concatenate(parts, axis=0), cur_state, {"snap": jm_snapshot(ew2.wram), "bhp": new_bhp})
        if new_bhp == 0 or ew2.wram[0x0081] != 12:
            found = True
            break

    dump_screenshot(cur_state, BUILD_DIR / "s12_blue_devil_end.png")
    if not found:
        print("[46_blue_devil] Blue Devil not finished yet!", flush=True)
        return

    print("BLUE DEVIL DEFEATED!! Capturing TRUE Ending & Credits!", flush=True)
    env_end = make_jm_fast_env(cur_state)
    end_acts: list[np.ndarray] = []
    for f in range(1, 10001):
        env_end.step(nop)
        end_acts.append(nop)
        if f in (300, 600, 1000, 1500, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000):
            print(f"  true_ending f={f:5d}: {jm_snapshot(env_end.wram)} b1100={(env_end.wram[0x1100], env_end.wram[0x1101], env_end.wram[0x111c])}", flush=True)
            dump_screenshot(env_end.em.get_state(), BUILD_DIR / f"true_ending_{f:05d}.png")
    save_segment("47_ending_credits", np.stack(end_acts), env_end.em.get_state(), {"snap": jm_snapshot(env_end.wram)})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "cmd",
        choices=[
            "solve_s2_run",
            "solve_s2_boss_and_s3",
            "solve_s2_finish_and_s3",
            "solve_s3",
            "solve_s3_boss_and_s4",
            "solve_s4",
            "solve_s4_finish",
            "solve_s5",
            "solve_s5_boss_and_s6",
            "solve_s5_finish",
            "solve_s5_p3",
            "solve_s6",
            "solve_s6_p2",
            "solve_s6_boss",
            "solve_s7",
            "solve_s8",
            "solve_s9",
            "solve_s9_p2",
            "solve_s9_boss",
            "solve_s10",
            "solve_s11_p1",
            "solve_s11_boss1",
            "solve_s12",
            "solve_s12_p1",
            "solve_final_boss",
            "solve_blue_devil",
        ],
    )
    args = parser.parse_args()
    if args.cmd == "solve_s2_run":
        cmd_solve_s2_run()
    elif args.cmd == "solve_s2_boss_and_s3":
        cmd_solve_s2_boss_and_s3()
    elif args.cmd == "solve_s2_finish_and_s3":
        cmd_solve_s2_finish_and_s3()
    elif args.cmd == "solve_s3":
        cmd_solve_s3()
    elif args.cmd == "solve_s3_boss_and_s4":
        cmd_solve_s3_boss_and_s4()
    elif args.cmd == "solve_s4":
        cmd_solve_s4()
    elif args.cmd == "solve_s4_finish":
        cmd_solve_s4_finish()
    elif args.cmd == "solve_s5":
        cmd_solve_s5()
    elif args.cmd == "solve_s5_boss_and_s6":
        cmd_solve_s5_boss_and_s6()
    elif args.cmd == "solve_s5_finish":
        cmd_solve_s5_finish()
    elif args.cmd == "solve_s5_p3":
        cmd_solve_s5_p3()
    elif args.cmd == "solve_s6":
        cmd_solve_s6()
    elif args.cmd == "solve_s6_p2":
        cmd_solve_s6_p2()
    elif args.cmd == "solve_s6_boss":
        cmd_solve_s6_boss()
    elif args.cmd == "solve_s7":
        cmd_solve_s7()
    elif args.cmd == "solve_s8":
        cmd_solve_s8()
    elif args.cmd == "solve_s9":
        cmd_solve_s9()
    elif args.cmd == "solve_s9_p2":
        cmd_solve_s9_p2()
    elif args.cmd == "solve_s9_boss":
        cmd_solve_s9_boss()
    elif args.cmd == "solve_s10":
        cmd_solve_s10()
    elif args.cmd == "solve_s11_p1":
        cmd_solve_s11_p1()
    elif args.cmd == "solve_s11_boss1":
        cmd_solve_s11_boss1()
    elif args.cmd == "solve_s12":
        cmd_solve_s12()
    elif args.cmd == "solve_s12_p1":
        cmd_solve_s12_p1()
    elif args.cmd == "solve_final_boss":
        cmd_solve_final_boss()
    elif args.cmd == "solve_blue_devil":
        cmd_solve_blue_devil()


if __name__ == "__main__":
    main()
