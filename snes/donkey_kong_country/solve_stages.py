"""Stage-by-stage fastcore parallel solver for Donkey Kong Country (SNES).

Chains strictly from cold power-on (``00_boot_to_w1_1``) through Worlds 1-6
and Gang-Plank Galleon (King K. Rool) -> Real Credits, saving every segment
under ``snes/donkey_kong_country/logs/route_build/``.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from donkey_kong_country.route_builder import (
    BUILD_DIR,
    DEFAULT_RUN_CHORDS,
    ROOT,
    SWIM_CHORDS,
    active_kong_pos,
    dkc_beam_search,
    dkc_grid_bfs,
    dkc_snapshot,
    dump_screenshot,
    eval_horizontal_stage,
    get_cold_poweron_state,
    list_objects,
    load_segment,
    make_dkc_fast_env,
    record_boot_to_w1_1,
    record_ow_move_and_enter,
    record_wait_overworld,
    save_segment,
    u16,
)
from retro_harness.search import chord


# ---------------------------------------------------------------------------
# Specialized evaluators (underwater, vertical, warp, boss)
# ---------------------------------------------------------------------------

def eval_underwater_stage(ram: memoryview, frame: int, ctx: dict[str, Any]) -> tuple[float, Any, bool, bool]:
    """Evaluator for DKC underwater levels (Coral Capers, Clam City, Croctopus Chase, Poison Pond).

    Supports multi-directional progress along cam_x / cam_y waypoints or pure cam_x/tile_x!
    """
    lid = int(ram[0x003E])
    exit_tgt = int(ram[0x0040])
    lives = int(ram[0x0575])
    partner = int(ram[0x0579])
    cam_x = u16(ram, 0x00BE)
    cam_y = u16(ram, 0x00C0)
    px, py, act = active_kong_pos(ram)

    if lives < ctx["start_lives"] or partner == 2:
        return -1e9, None, False, True
    if partner == 0 and act == 0x10:
        return -1e9, None, False, True

    target_lid = ctx["level_id"]
    bonus_ids = ctx.get("bonus_ids", ())
    if lid in bonus_ids:
        return -1e9, None, False, True

    if int(ram[0x0527]) != 0:
        if exit_tgt != target_lid and exit_tgt != 0:
            return 1e7 - frame, ("DONE",), True, False
        return -1e9, None, False, True
    if lid != target_lid:
        return -1e9, None, False, True

    # Optional intermediate sub-goal box (for multi-leg 2D stages)
    gx_min = ctx.get("goal_px_min")
    gx_max = ctx.get("goal_px_max")
    gy_min = ctx.get("goal_py_min")
    gy_max = ctx.get("goal_py_max")
    if gx_min is not None or gx_max is not None or gy_min is not None or gy_max is not None:
        ok_x = (gx_min is None or px >= gx_min) and (gx_max is None or px <= gx_max)
        ok_y = (gy_min is None or py >= gy_min) and (gy_max is None or py <= gy_max)
        if ok_x and ok_y:
            return 1e7 - frame, ("LEG_DONE",), True, False

    xw = float(ctx.get("x_weight", 1.0))
    yw = float(ctx.get("y_weight", 0.0))
    score = px * xw + py * yw

    if partner >= 1:
        score += float(ctx.get("prefer_partner", 120.0))
    score -= frame * 0.015

    bx = px // int(ctx.get("bucket_x", 24))
    by = py // int(ctx.get("bucket_y", 24))
    return score, (bx, by, 1 if partner >= 1 else 0), False, False


def eval_boss_generic(ram: memoryview, frame: int, ctx: dict[str, Any]) -> tuple[float, Any, bool, bool]:
    """Generic boss arena evaluator: rewards boss HP drops + proximity + survival."""
    lid = int(ram[0x003E])
    exit_tgt = int(ram[0x0040])
    lives = int(ram[0x0575])
    partner = int(ram[0x0579])
    px, py, act = active_kong_pos(ram)

    if lives < ctx["start_lives"] or partner == 2:
        return -1e9, None, False, True
    if partner == 0 and act == 0x10:
        return -1e9, None, False, True

    # Boss defeated: stage_cleared (0x0527) flips non-zero with exit_tgt != target_lid, or HP target hit!
    target_lid = ctx["level_id"]
    if int(ram[0x0527]) != 0:
        if exit_tgt != target_lid and exit_tgt != 0:
            return 1e7 - frame, ("DONE",), True, False
        return -1e9, None, False, True
    if lid != target_lid:
        return 1e7 - frame, ("DONE",), True, False

    hp_addr = ctx.get("hp_addr")
    hp_mode = ctx.get("hp_mode", "dec")  # "dec" (decreases toward 0) or "inc" (hit counter increases)
    score = 0.0
    hp_val = 0
    if hp_addr is not None:
        hp_val = int(ram[hp_addr])
        if hp_mode == "dec":
            score += (ctx.get("start_hp", 5) - hp_val) * 3000.0
        else:
            score += hp_val * 3000.0
        if ctx.get("done_hp") is not None and hp_val == ctx["done_hp"]:
            return 1e7 - frame, ("DONE_HP",), True, False
        if hp_mode == "dec" and hp_val == 0:
            # Boss defeated! Walk toward center (Giant Banana) until stage_cleared triggers!
            score += 10000.0 - abs(px - int(ctx.get("banana_x", 128))) * 2.0

    # Optional secondary counter (e.g., boss state / phase)
    extra_addr = ctx.get("extra_addr")
    if extra_addr is not None:
        score += int(ram[extra_addr]) * float(ctx.get("extra_weight", 0.0))

    # Optional target X/Y proximity (e.g., jump above boss X)
    boss_x_addr = ctx.get("boss_x_addr")
    if boss_x_addr is not None:
        bx = u16(ram, boss_x_addr)
        if 20 < bx < 600:
            score -= abs(px - bx) * float(ctx.get("approach_weight", 0.5))

    if partner >= 1:
        score += float(ctx.get("prefer_partner", 300.0))
    # Encourage jumping / staying active
    score += (py - 150) * float(ctx.get("y_bonus", 0.0))
    score -= frame * 0.05

    bucket = (hp_val, px // 24, py // 32, 1 if partner >= 1 else 0)
    return score, bucket, False, False


# ---------------------------------------------------------------------------
# Stage runner helpers
# ---------------------------------------------------------------------------

def rebuild_boot() -> tuple[np.ndarray, bytes, dict[str, Any]]:
    cold = get_cold_poweron_state()
    env = make_dkc_fast_env(cold)
    acts = record_boot_to_w1_1(env)
    st = env.em.get_state()
    snap = dkc_snapshot(env.wram)
    save_segment("00_boot_to_w1_1", acts, st, {"snap": snap})
    print(f"[00_boot_to_w1_1] {len(acts)}f -> lid=0x{snap['level_id']:02X} cam=({snap['cam_x']},{snap['cam_y']}) lives={snap['lives']}")
    return acts, st, snap


def solve_and_chain_stage(
    seg_name: str,
    prev_seg: str,
    *,
    ow_dirs: Sequence[str] = (),
    enter_from_ow: bool = True,
    enter_world_map: bool = False,
    chords: Sequence[str] = DEFAULT_RUN_CHORDS,
    chunk: int = 10,
    width: int = 20,
    max_steps: int = 400,
    early_check_every: int = 5,
    max_per_bucket: int = 1,
    eval_fn=eval_horizontal_stage,
    ctx_overrides: dict[str, Any] | None = None,
    post_wait_ow: bool = True,
    pre_script: Sequence[tuple[str, int]] = (),
) -> bool:
    """Enter stage from ``prev_seg`` end state, beam-search clear it, and wait to next OW node."""
    _, prev_st, _ = load_segment(prev_seg)
    env = make_dkc_fast_env(prev_st)

    pre_parts: list[np.ndarray] = []
    if enter_world_map:
        # Press B once on DK Island map to enter the World Map (stays on OW with stage_cleared=1)
        nop = np.zeros(12, dtype=np.int8)
        btn_b = chord("B")
        wm_acts = []
        for _ in range(30):
            env.step(nop); wm_acts.append(nop)
        saw_fade = False
        for f in range(240):
            act = btn_b if (f % 15) < 4 else nop
            env.step(act); wm_acts.append(act)
            if int(env.wram[0x051A]) == 0:
                saw_fade = True
                break
        if not saw_fade:
            raise RuntimeError(f"{seg_name}: failed to enter world map from DK Island")
        br_ok = 0
        for _ in range(300):
            env.step(nop); wm_acts.append(nop)
            if int(env.wram[0x051A]) == 0x0F:
                br_ok += 1
                if br_ok >= 25:
                    break
            else:
                br_ok = 0
        pre_parts.append(np.stack(wm_acts))
    if enter_from_ow:
        pre_parts.append(record_ow_move_and_enter(env, ow_dirs, enter=True))
    orig_lid = int(env.wram[0x003E])
    if pre_script:
        from retro_harness.search import chord_cycle
        sc_acts = []
        for c_txt, n_f in pre_script:
            cyc = chord_cycle(c_txt)
            for i in range(n_f):
                a = cyc[i % len(cyc)]
                env.step(a); sc_acts.append(a)
        if sc_acts:
            pre_parts.append(np.stack(sc_acts))
    pre_acts = np.concatenate(pre_parts, axis=0) if pre_parts else np.zeros((0, 12), dtype=np.int8)
    stage_start_st = env.em.get_state()
    snap0 = dkc_snapshot(env.wram)
    print(
        f"\n=== [{seg_name}] start: lid=0x{snap0['level_id']:02X} r40=0x{snap0['exit_target']:02X} "
        f"cam=({snap0['cam_x']},{snap0['cam_y']}) pos=({snap0['px']},{snap0['py']}) "
        f"lives={snap0['lives']} partner={snap0['partner']} clr={snap0['stage_cleared']} (pre={len(pre_acts)}f) ===",
        flush=True,
    )
    if snap0["stage_cleared"] != 0:
        dump_screenshot(stage_start_st, BUILD_DIR / seg_name / "bad_start.png")
        raise RuntimeError(f"{seg_name}: not inside stage (stage_cleared={snap0['stage_cleared']}, lid=0x{snap0['level_id']:02X})")

    ctx: dict[str, Any] = {
        "level_id": snap0["level_id"],
        "orig_level_id": orig_lid,
        "start_lives": snap0["lives"],
        "start_cam_x": snap0["cam_x"],
        "start_exit_target": snap0["exit_target"],
        "min_exit_cam_x": 2000,
        "bonus_ids": (),
    }
    if ctx_overrides:
        ctx.update(ctx_overrides)

    res = dkc_beam_search(
        stage_start_st,
        eval_fn,
        chords,
        chunk=chunk,
        width=width,
        max_steps=max_steps,
        jobs=4,
        user_ctx=ctx,
        early_check_every=early_check_every,
        max_per_bucket=max_per_bucket,
        log_every=25,
    )
    print(
        f"[{seg_name}] beam done: found={res.found} frames={res.frames} "
        f"score={res.best_score:.1f} steps={res.steps_run} dt={res.elapsed_s:.1f}s",
        flush=True,
    )

    if not res.found or res.final_state is None:
        if res.final_state is not None:
            seg_dir = BUILD_DIR / seg_name
            seg_dir.mkdir(parents=True, exist_ok=True)
            (seg_dir / "stall.state").write_bytes(res.final_state)
            np.save(seg_dir / "stall_actions.npy", np.concatenate([pre_acts, res.actions], axis=0))
            snap_fail = dump_screenshot(res.final_state, seg_dir / "stall.png")
            print(f"[{seg_name}] STALLED at snap={snap_fail}", flush=True)
        return False

    env2 = make_dkc_fast_env(res.final_state)
    snap_clear = dkc_snapshot(env2.wram)
    post_acts = np.zeros((0, 12), dtype=np.int8)
    if post_wait_ow:
        post_acts = record_wait_overworld(env2, cleared_lid=orig_lid)
    end_st = env2.em.get_state()
    snap_end = dkc_snapshot(env2.wram)

    parts = [a for a in (pre_acts, res.actions, post_acts) if len(a) > 0]
    full_acts = np.concatenate(parts, axis=0) if parts else np.zeros((0, 12), dtype=np.int8)
    save_segment(
        seg_name,
        full_acts,
        end_st,
        {
            "prev_seg": prev_seg,
            "stage_level_id": snap0["level_id"],
            "pre_frames": int(len(pre_acts)),
            "play_frames": int(len(res.actions)),
            "post_frames": int(len(post_acts)),
            "clear_snap": snap_clear,
            "end_snap": snap_end,
            "elapsed_s": round(res.elapsed_s, 2),
        },
    )
    dump_screenshot(end_st, BUILD_DIR / seg_name / "end.png")
    print(
        f"[{seg_name}] CLEARED! total={len(full_acts)}f (play={len(res.actions)}f, post={len(post_acts)}f) "
        f"-> OW lid=0x{snap_end['level_id']:02X} lives={snap_end['lives']} partner={snap_end['partner']}",
        flush=True,
    )
    return True


def solve_multi_leg_stage(
    seg_name: str,
    prev_seg: str,
    legs: Sequence[dict[str, Any]],
    *,
    ow_dirs: Sequence[str] = (),
    enter_from_ow: bool = True,
    post_wait_ow: bool = True,
) -> bool:
    """Solve a 2D/multi-directional stage by chaining intermediate beam legs."""
    _, prev_st, _ = load_segment(prev_seg)
    env = make_dkc_fast_env(prev_st)
    pre_acts = record_ow_move_and_enter(env, ow_dirs, enter=True) if enter_from_ow else np.zeros((0, 12), dtype=np.int8)
    cur_st = env.em.get_state()
    snap0 = dkc_snapshot(env.wram)
    print(
        f"\n=== [{seg_name}] multi-leg start: lid=0x{snap0['level_id']:02X} cam=({snap0['cam_x']},{snap0['cam_y']}) "
        f"pos=({snap0['px']},{snap0['py']}) lives={snap0['lives']} clr={snap0['stage_cleared']} (pre={len(pre_acts)}f) ===",
        flush=True,
    )
    if snap0["stage_cleared"] != 0:
        raise RuntimeError(f"{seg_name}: not inside stage (stage_cleared={snap0['stage_cleared']})")

    leg_acts: list[np.ndarray] = []
    cleared = False
    seg_dir = BUILD_DIR / seg_name
    seg_dir.mkdir(parents=True, exist_ok=True)
    for idx, leg in enumerate(legs):
        env_l = make_dkc_fast_env(cur_st)
        sl = dkc_snapshot(env_l.wram)
        if sl["stage_cleared"] != 0 and sl["exit_target"] != snap0["level_id"]:
            cleared = True
            break
        cache_st = seg_dir / f"leg{idx}_ok.state"
        cache_act = seg_dir / f"leg{idx}_ok.npy"
        if leg.get("use_cache", True) and cache_st.exists() and cache_act.exists():
            act_l = np.load(cache_act)
            cur_st = cache_st.read_bytes()
            leg_acts.append(act_l)
            env_c = make_dkc_fast_env(cur_st)
            sc = dkc_snapshot(env_c.wram)
            print(f"  [{seg_name} leg {idx}] CACHED ({len(act_l)}f) -> pos=({sc['px']},{sc['py']}) clr={sc['stage_cleared']}", flush=True)
            if sc["stage_cleared"] != 0 and sc["exit_target"] != snap0["level_id"]:
                cleared = True
                break
            continue
        ctx = {
            "level_id": snap0["level_id"],
            "start_lives": sl["lives"],
            "start_cam_x": sl["cam_x"],
            "start_exit_target": sl["exit_target"],
            "bonus_ids": (),
            **leg.get("ctx", {}),
        }
        res = dkc_beam_search(
            cur_st,
            leg.get("eval_fn", eval_underwater_stage),
            leg.get("chords", SWIM_CHORDS),
            chunk=leg.get("chunk", 12),
            width=leg.get("width", 20),
            max_steps=leg.get("max_steps", 250),
            jobs=4,
            user_ctx=ctx,
            early_check_every=leg.get("early_check_every", 6),
            max_per_bucket=leg.get("max_per_bucket", 1),
            log_every=25,
            stall_steps=leg.get("stall_steps", 50),
        )
        print(
            f"  [{seg_name} leg {idx}] found={res.found} frames={res.frames} score={res.best_score:.1f} dt={res.elapsed_s:.1f}s",
            flush=True,
        )
        if not res.found or res.final_state is None:
            if res.final_state is not None:
                (seg_dir / f"leg{idx}_stall.state").write_bytes(res.final_state)
                snap_f = dump_screenshot(res.final_state, seg_dir / f"leg{idx}_stall.png")
                print(f"  [{seg_name} leg {idx}] STALLED at {snap_f}", flush=True)
            return False
        cache_st.write_bytes(res.final_state)
        np.save(cache_act, res.actions)
        leg_acts.append(res.actions)
        cur_st = res.final_state
        env_c = make_dkc_fast_env(cur_st)
        sc = dkc_snapshot(env_c.wram)
        print(f"  [{seg_name} leg {idx}] end: pos=({sc['px']},{sc['py']}) cam=({sc['cam_x']},{sc['cam_y']}) clr={sc['stage_cleared']}", flush=True)
        if sc["stage_cleared"] != 0 and sc["exit_target"] != snap0["level_id"]:
            cleared = True
            break

    if not cleared:
        dump_screenshot(cur_st, BUILD_DIR / seg_name / "not_cleared.png")
        print(f"[{seg_name}] finished legs without clearing!", flush=True)
        return False

    env2 = make_dkc_fast_env(cur_st)
    snap_clear = dkc_snapshot(env2.wram)
    post_acts = record_wait_overworld(env2, cleared_lid=snap0["level_id"]) if post_wait_ow else np.zeros((0, 12), dtype=np.int8)
    end_st = env2.em.get_state()
    snap_end = dkc_snapshot(env2.wram)
    play_acts = np.concatenate(leg_acts, axis=0) if leg_acts else np.zeros((0, 12), dtype=np.int8)
    parts = [a for a in (pre_acts, play_acts, post_acts) if len(a) > 0]
    full_acts = np.concatenate(parts, axis=0)
    save_segment(
        seg_name,
        full_acts,
        end_st,
        {
            "prev_seg": prev_seg,
            "stage_level_id": snap0["level_id"],
            "pre_frames": int(len(pre_acts)),
            "play_frames": int(len(play_acts)),
            "post_frames": int(len(post_acts)),
            "clear_snap": snap_clear,
            "end_snap": snap_end,
        },
    )
    dump_screenshot(end_st, BUILD_DIR / seg_name / "end.png")
    print(f"[{seg_name}] CLEARED! total={len(full_acts)}f (play={len(play_acts)}f) -> OW lid=0x{snap_end['level_id']:02X} lives={snap_end['lives']}", flush=True)
    return True


def solve_bfs_stage(
    seg_name: str,
    prev_seg: str,
    *,
    ow_dirs: Sequence[str] = (),
    enter_from_ow: bool = True,
    chords: Sequence[str] = SWIM_CHORDS,
    chunk: int = 16,
    batch_size: int = 24,
    max_rounds: int = 250,
    max_cells: int = 6000,
    cell_x: int = 48,
    cell_y: int = 48,
    phase_mod: int = 2,
    phase_frames: int = 40,
    pit_y: int = 0,
    best_first: bool = False,
    post_wait_ow: bool = True,
) -> bool:
    """Solve any 2D maze / underwater / vertical stage automatically with parallel Grid BFS."""
    _, prev_st, _ = load_segment(prev_seg)
    env = make_dkc_fast_env(prev_st)
    pre_acts = record_ow_move_and_enter(env, ow_dirs, enter=True) if enter_from_ow else np.zeros((0, 12), dtype=np.int8)
    stage_start_st = env.em.get_state()
    snap0 = dkc_snapshot(env.wram)
    print(
        f"\n=== [{seg_name}] BFS start: lid=0x{snap0['level_id']:02X} cam=({snap0['cam_x']},{snap0['cam_y']}) "
        f"pos=({snap0['px']},{snap0['py']}) lives={snap0['lives']} clr={snap0['stage_cleared']} (pre={len(pre_acts)}f) ===",
        flush=True,
    )
    if snap0["stage_cleared"] != 0:
        raise RuntimeError(f"{seg_name}: not inside stage (stage_cleared={snap0['stage_cleared']})")

    ctx = {
        "level_id": snap0["level_id"],
        "start_lives": snap0["lives"],
        "cell_x": cell_x,
        "cell_y": cell_y,
        "phase_mod": phase_mod,
        "phase_frames": phase_frames,
        "pit_y": pit_y,
    }
    res = dkc_grid_bfs(
        stage_start_st,
        chords,
        user_ctx=ctx,
        chunk=chunk,
        batch_size=batch_size,
        max_rounds=max_rounds,
        max_cells=max_cells,
        jobs=4,
        best_first=best_first,
    )
    print(
        f"[{seg_name}] BFS done: found={res.found} frames={res.frames} rounds={res.steps_run} dt={res.elapsed_s:.1f}s",
        flush=True,
    )
    if not res.found or res.final_state is None:
        if res.final_state is not None:
            dump_screenshot(res.final_state, BUILD_DIR / seg_name / "bfs_stall.png")
        return False

    env2 = make_dkc_fast_env(res.final_state)
    snap_clear = dkc_snapshot(env2.wram)
    post_acts = record_wait_overworld(env2, cleared_lid=snap0["level_id"]) if post_wait_ow else np.zeros((0, 12), dtype=np.int8)
    end_st = env2.em.get_state()
    snap_end = dkc_snapshot(env2.wram)
    parts = [a for a in (pre_acts, res.actions, post_acts) if len(a) > 0]
    full_acts = np.concatenate(parts, axis=0)
    save_segment(
        seg_name,
        full_acts,
        end_st,
        {
            "prev_seg": prev_seg,
            "stage_level_id": snap0["level_id"],
            "pre_frames": int(len(pre_acts)),
            "play_frames": int(len(res.actions)),
            "post_frames": int(len(post_acts)),
            "clear_snap": snap_clear,
            "end_snap": snap_end,
            "elapsed_s": round(res.elapsed_s, 2),
        },
    )
    dump_screenshot(end_st, BUILD_DIR / seg_name / "end.png")
    print(
        f"[{seg_name}] CLEARED! total={len(full_acts)}f (play={len(res.actions)}f) "
        f"-> OW lid=0x{snap_end['level_id']:02X} lives={snap_end['lives']} partner={snap_end['partner']}",
        flush=True,
    )
    return True


def resume_from_stall(
    seg_name: str,
    prev_seg: str,
    *,
    chords: Sequence[str] = ("B", "-", "R+Y", "R+Y+B", "R+B", "L+Y"),
    chunk: int = 6,
    width: int = 28,
    max_steps: int = 350,
    early_check_every: int = 3,
    max_per_bucket: int = 3,
    ctx_overrides: dict[str, Any] | None = None,
    post_wait_ow: bool = True,
) -> bool:
    """Resume a stalled stage right from its saved ``stall.state`` + ``stall_actions.npy``!"""
    seg_dir = BUILD_DIR / seg_name
    st = (seg_dir / "stall.state").read_bytes()
    pre_acts = np.load(seg_dir / "stall_actions.npy")
    env = make_dkc_fast_env(st)
    snap0 = dkc_snapshot(env.wram)
    print(
        f"\n=== [{seg_name}] RESUME from stall ({len(pre_acts)}f): lid=0x{snap0['level_id']:02X} "
        f"cam=({snap0['cam_x']},{snap0['cam_y']}) pos=({snap0['px']},{snap0['py']}) lives={snap0['lives']} ===",
        flush=True,
    )
    ctx: dict[str, Any] = {
        "level_id": snap0["level_id"],
        "start_lives": snap0["lives"],
        "start_cam_x": snap0["cam_x"],
        "start_exit_target": snap0["exit_target"],
        "bonus_ids": (),
        "pit_y": 12,
        "allow_warp": True,
    }
    if ctx_overrides:
        ctx.update(ctx_overrides)
    res = dkc_beam_search(
        st,
        eval_horizontal_stage,
        chords,
        chunk=chunk,
        width=width,
        max_steps=max_steps,
        jobs=4,
        user_ctx=ctx,
        early_check_every=early_check_every,
        max_per_bucket=max_per_bucket,
        log_every=25,
    )
    print(f"[{seg_name}] resume done: found={res.found} frames={res.frames} score={res.best_score:.1f} dt={res.elapsed_s:.1f}s", flush=True)
    if not res.found or res.final_state is None:
        if res.final_state is not None:
            (seg_dir / "stall.state").write_bytes(res.final_state)
            np.save(seg_dir / "stall_actions.npy", np.concatenate([pre_acts, res.actions], axis=0))
            dump_screenshot(res.final_state, seg_dir / "stall.png")
        return False
    env2 = make_dkc_fast_env(res.final_state)
    snap_clear = dkc_snapshot(env2.wram)
    post_acts = record_wait_overworld(env2, cleared_lid=snap0["level_id"]) if post_wait_ow else np.zeros((0, 12), dtype=np.int8)
    end_st = env2.em.get_state()
    snap_end = dkc_snapshot(env2.wram)
    full_acts = np.concatenate([pre_acts, res.actions, post_acts], axis=0)
    save_segment(
        seg_name,
        full_acts,
        end_st,
        {
            "prev_seg": prev_seg,
            "stage_level_id": snap0["level_id"],
            "clear_snap": snap_clear,
            "end_snap": snap_end,
            "elapsed_s": round(res.elapsed_s, 2),
        },
    )
    dump_screenshot(end_st, seg_dir / "end.png")
    print(f"[{seg_name}] CLEARED! total={len(full_acts)}f -> OW lid=0x{snap_end['level_id']:02X} lives={snap_end['lives']} partner={snap_end['partner']}", flush=True)
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("target", help="boot | w1 | stage name")
    args = parser.parse_args()

    if args.target == "boot":
        rebuild_boot()
    elif args.target == "fix_w1_1_ow":
        # Finish overworld auto-walk at the end of 01_w1_1_jungle_hijinxs until settled on 0x0C!
        acts, st, meta = load_segment("01_w1_1_jungle_hijinxs")
        env = make_dkc_fast_env(st)
        nop = np.zeros(12, dtype=np.int8)
        extra = []
        stable = 0
        prev_pos = None
        for f in range(400):
            env.step(nop)
            extra.append(nop)
            lid = int(env.wram[0x003E])
            pos = (lid, int(env.wram[0x0040]), u16(env.wram, 0x0B1B), u16(env.wram, 0x0BC3))
            if lid == 0x0C and pos == prev_pos:
                stable += 1
                if stable >= 30:
                    break
            else:
                stable = 0
                prev_pos = pos
        new_acts = np.concatenate([acts, np.stack(extra)], axis=0)
        new_st = env.em.get_state()
        snap_end = dkc_snapshot(env.wram)
        meta["post_frames"] = int(meta.get("post_frames", 0)) + len(extra)
        meta["end_snap"] = snap_end
        save_segment("01_w1_1_jungle_hijinxs", new_acts, new_st, meta)
        dump_screenshot(new_st, BUILD_DIR / "01_w1_1_jungle_hijinxs" / "end.png")
        print(f"[01_w1_1_jungle_hijinxs] extended OW by {len(extra)}f -> lid=0x{snap_end['level_id']:02X} lives={snap_end['lives']}")
    elif args.target == "w1_2_3":
        # 1-2 Ropey Rampage (0x0C)
        ok = solve_and_chain_stage(
            "02_w1_2_ropey_rampage",
            "01_w1_1_jungle_hijinxs",
            enter_from_ow=True,
            chords=DEFAULT_RUN_CHORDS,
            chunk=10,
            width=24,
            max_steps=450,
            max_per_bucket=1,
            ctx_overrides={"pit_y": 12, "bucket_x": 36, "bucket_y": 36},
        )
        if not ok:
            sys.exit(1)
        # 1-3 Reptile Rumble (0x01)
        ok = solve_and_chain_stage(
            "03_w1_3_reptile_rumble",
            "02_w1_2_ropey_rampage",
            enter_from_ow=True,
            chords=DEFAULT_RUN_CHORDS,
            chunk=10,
            width=24,
            max_steps=450,
            max_per_bucket=1,
            ctx_overrides={"pit_y": 12},
        )
        if not ok:
            sys.exit(1)
    elif args.target == "w3_2_3_4":
        # Finish 3-2 Tree Top Town from cam_x=8850 (pit_y=0 so low barrel cannons aren't pruned!)
        ok = resume_from_stall(
            "14_w3_2_tree_top_town",
            "13_w3_1_vulture_culture",
            chords=("B", "-", "R+Y", "R+Y+B", "R+B", "L+Y"),
            chunk=8,
            width=36,
            max_steps=300,
            early_check_every=4,
            max_per_bucket=4,
            ctx_overrides={"pit_y": 0, "bucket_x": 24, "bucket_y": 24},
        )
        if not ok:
            sys.exit(1)
        # 3-3 Forest Frenzy
        ok = solve_and_chain_stage(
            "15_w3_3_forest_frenzy",
            "14_w3_2_tree_top_town",
            enter_from_ow=True,
            chords=DEFAULT_RUN_CHORDS,
            chunk=10,
            width=24,
            max_steps=500,
            ctx_overrides={"pit_y": 12},
        )
        if not ok:
            sys.exit(1)
        # 3-4 Temple Tempest
        ok = solve_and_chain_stage(
            "16_w3_4_temple_tempest",
            "15_w3_3_forest_frenzy",
            enter_from_ow=True,
            chords=DEFAULT_RUN_CHORDS,
            chunk=10,
            width=24,
            max_steps=500,
            ctx_overrides={"pit_y": 12},
        )
        if not ok:
            sys.exit(1)
    elif args.target == "w3_1_2_3":
        # 3-1 Vulture Culture (0xA5) — enter Vine Valley world map first!
        ok = solve_and_chain_stage(
            "13_w3_1_vulture_culture",
            "12_w2_boss_master_necky",
            enter_world_map=True,
            enter_from_ow=True,
            chords=DEFAULT_RUN_CHORDS,
            chunk=10,
            width=22,
            max_steps=450,
            ctx_overrides={"pit_y": 12, "allow_warp": True},
        )
        if not ok:
            sys.exit(1)
        # 3-2 Tree Top Town (0xA4)
        ok = solve_and_chain_stage(
            "14_w3_2_tree_top_town",
            "13_w3_1_vulture_culture",
            enter_from_ow=True,
            chords=DEFAULT_RUN_CHORDS,
            chunk=10,
            width=24,
            max_steps=450,
            ctx_overrides={"pit_y": 12, "allow_warp": True},
        )
        if not ok:
            sys.exit(1)
        # 3-3 Forest Frenzy
        ok = solve_and_chain_stage(
            "15_w3_3_forest_frenzy",
            "14_w3_2_tree_top_town",
            enter_from_ow=True,
            chords=DEFAULT_RUN_CHORDS,
            chunk=10,
            width=24,
            max_steps=500,
            ctx_overrides={"pit_y": 12},
        )
        if not ok:
            sys.exit(1)
    elif args.target == "w2_boss":
        BOSS_CHORDS = ("R+Y", "R+Y+B", "L+Y", "L+Y+B", "B", "R+B", "L+B", "-")
        ok = solve_and_chain_stage(
            "12_w2_boss_master_necky",
            "11_w2_5_millstone_mayhem",
            ow_dirs=["R"],
            enter_from_ow=True,
            chords=BOSS_CHORDS,
            chunk=8,
            width=32,
            max_steps=350,
            early_check_every=4,
            max_per_bucket=2,
            eval_fn=eval_boss_generic,
            ctx_overrides={
                "hp_addr": 0x1501,
                "start_hp": 5,
                "hp_mode": "dec",
                "boss_x_addr": 0x0B23,
                "approach_weight": 0.25,
                "y_bonus": 0.15,
                "banana_x": 384,
            },
        )
        if not ok:
            sys.exit(1)
    elif args.target == "w2_5":
        # 2-5 Millstone Mayhem (0x42) — move ['R', 'R'] past Funky's Flights!
        ok = solve_and_chain_stage(
            "11_w2_5_millstone_mayhem",
            "10_w2_4_stop_and_go_station",
            ow_dirs=["R", "R"],
            enter_from_ow=True,
            chords=DEFAULT_RUN_CHORDS,
            chunk=10,
            width=24,
            max_steps=500,
            ctx_overrides={"pit_y": 12, "allow_warp": True},
        )
        if not ok:
            sys.exit(1)
    elif args.target == "w2_4_5":
        # 2-4 Stop & Go Station (0x31) — BUILT-IN WARP BARREL (walk LEFT at start -> warps to cam_x=7913!)
        ok = solve_and_chain_stage(
            "10_w2_4_stop_and_go_station",
            "09_w2_3_bouncy_bonanza",
            enter_from_ow=True,
            pre_script=[("L+Y", 90), ("-", 120)],
            chords=DEFAULT_RUN_CHORDS,
            chunk=10,
            width=24,
            max_steps=250,
            ctx_overrides={"pit_y": 12, "allow_warp": True},
        )
        if not ok:
            sys.exit(1)
        # 2-5 Millstone Mayhem (0x42)
        ok = solve_and_chain_stage(
            "11_w2_5_millstone_mayhem",
            "10_w2_4_stop_and_go_station",
            enter_from_ow=True,
            chords=DEFAULT_RUN_CHORDS,
            chunk=10,
            width=24,
            max_steps=500,
            ctx_overrides={"pit_y": 12, "allow_warp": True},
        )
        if not ok:
            sys.exit(1)
    elif args.target == "w2_2_3_4_5":
        # 2-2 Mine Cart Carnage (0x2E) — BUILT-IN WARP BARREL (jump over start auto-barrel & hold left -> lid 0xCC!)
        ok = solve_and_chain_stage(
            "08_w2_2_mine_cart_carnage",
            "07_w2_1_winkys_walkway",
            enter_from_ow=True,
            pre_script=[("R+Y", 45), ("L", 5), ("R+Y", 17), ("R+Y+B", 18), ("R", 25), ("L+Y", 130), ("-", 110)],
            chords=DEFAULT_RUN_CHORDS,
            chunk=10,
            width=20,
            max_steps=180,
            ctx_overrides={"pit_y": 0, "allow_warp": True},
        )
        if not ok:
            sys.exit(1)
        # 2-3 Bouncy Bonanza (0x07)
        ok = solve_and_chain_stage(
            "09_w2_3_bouncy_bonanza",
            "08_w2_2_mine_cart_carnage",
            enter_from_ow=True,
            chords=DEFAULT_RUN_CHORDS,
            chunk=10,
            width=22,
            max_steps=450,
            ctx_overrides={"pit_y": 12},
        )
        if not ok:
            sys.exit(1)
        # 2-4 Stop & Go Station (0x31) — BUILT-IN WARP BARREL (walk LEFT at start -> warps to cam_x=7913!)
        ok = solve_and_chain_stage(
            "10_w2_4_stop_and_go_station",
            "09_w2_3_bouncy_bonanza",
            enter_from_ow=True,
            pre_script=[("L+Y", 90), ("-", 120)],
            chords=DEFAULT_RUN_CHORDS,
            chunk=10,
            width=20,
            max_steps=200,
            ctx_overrides={"pit_y": 12, "allow_warp": True},
        )
        if not ok:
            sys.exit(1)
        # 2-5 Millstone Mayhem (0x42)
        ok = solve_and_chain_stage(
            "11_w2_5_millstone_mayhem",
            "10_w2_4_stop_and_go_station",
            enter_from_ow=True,
            chords=DEFAULT_RUN_CHORDS,
            chunk=10,
            width=24,
            max_steps=500,
            ctx_overrides={"pit_y": 12, "allow_warp": True},
        )
        if not ok:
            sys.exit(1)
    elif args.target == "w2_1_2_3":
        # 2-1 Winky's Walkway (0xD9) — enter Monkey Mines world map first!
        ok = solve_and_chain_stage(
            "07_w2_1_winkys_walkway",
            "06_w1_boss_very_gnawty",
            enter_world_map=True,
            enter_from_ow=True,
            chords=DEFAULT_RUN_CHORDS,
            chunk=10,
            width=22,
            max_steps=400,
            ctx_overrides={"pit_y": 12},
        )
        if not ok:
            sys.exit(1)
        # 2-2 Mine Cart Carnage (0x2E) — autoscroller / warp barrel!
        MCC_CHORDS = ("R+Y", "R+Y+B", "B", "-", "R+B", "L+Y")
        ok = solve_and_chain_stage(
            "08_w2_2_mine_cart_carnage",
            "07_w2_1_winkys_walkway",
            enter_from_ow=True,
            chords=MCC_CHORDS,
            chunk=10,
            width=24,
            max_steps=500,
            ctx_overrides={"pit_y": 12, "allow_warp": True},
        )
        if not ok:
            sys.exit(1)
        # 2-3 Bouncy Bonanza (0x07)
        ok = solve_and_chain_stage(
            "09_w2_3_bouncy_bonanza",
            "08_w2_2_mine_cart_carnage",
            enter_from_ow=True,
            chords=DEFAULT_RUN_CHORDS,
            chunk=10,
            width=22,
            max_steps=450,
            ctx_overrides={"pit_y": 12},
        )
        if not ok:
            sys.exit(1)
    elif args.target == "w1_boss":
        BOSS_CHORDS = ("R+Y", "R+Y+B", "L+Y", "L+Y+B", "B", "R+B", "L+B", "-")
        ok = solve_and_chain_stage(
            "06_w1_boss_very_gnawty",
            "05_w1_5_barrel_cannon_canyon",
            ow_dirs=["U"],
            enter_from_ow=True,
            chords=BOSS_CHORDS,
            chunk=10,
            width=24,
            max_steps=250,
            max_per_bucket=1,
            eval_fn=eval_boss_generic,
            ctx_overrides={
                "hp_addr": 0x1503,
                "start_hp": 5,
                "hp_mode": "dec",
                "boss_x_addr": 0x0B21,
                "approach_weight": 0.4,
                "y_bonus": 0.15,
                "banana_x": 128,
            },
        )
        if not ok:
            sys.exit(1)
    elif args.target == "w1_5":
        # 1-5 Barrel Cannon Canyon (0x17) — move RIGHT from Funky's Flights (0xF4)!
        ok = solve_and_chain_stage(
            "05_w1_5_barrel_cannon_canyon",
            "04_w1_4_coral_capers",
            ow_dirs=["R"],
            enter_from_ow=True,
            chords=DEFAULT_RUN_CHORDS,
            chunk=10,
            width=26,
            max_steps=500,
            max_per_bucket=1,
            ctx_overrides={"pit_y": 12, "bucket_x": 36, "bucket_y": 36},
        )
        if not ok:
            sys.exit(1)
    elif args.target == "w1_4_5":
        # 1-4 Coral Capers (0xBF — underwater! Legs 0..3 cached -> (651, 19012), Leg 4 dives down to (381, 18431)!)
        ok = solve_multi_leg_stage(
            "04_w1_4_coral_capers",
            "03_w1_3_reptile_rumble",
            [
                {"ctx": {"x_weight": 1.0, "y_weight": 0.0, "goal_px_min": 1920}, "width": 20, "max_steps": 200},
                {"ctx": {"x_weight": -1.0, "y_weight": 0.8, "goal_px_max": 1575, "goal_py_min": 18850}, "width": 20, "max_steps": 150},
                {"ctx": {"x_weight": -1.0, "y_weight": -0.4, "goal_px_max": 1100}, "width": 20, "max_steps": 180},
                {"ctx": {"x_weight": -1.0, "y_weight": 0.15, "goal_px_max": 660}, "width": 20, "max_steps": 180, "stall_steps": 35},
                {"ctx": {"x_weight": -0.05, "y_weight": -1.0, "goal_py_max": 18500}, "width": 20, "max_steps": 180, "stall_steps": 40},
                {"ctx": {"x_weight": -1.0, "y_weight": -0.2, "goal_px_max": 150}, "width": 20, "max_steps": 180, "stall_steps": 35},
                {"ctx": {"x_weight": 0.0, "y_weight": 1.0, "goal_py_min": 19200}, "width": 20, "max_steps": 220, "stall_steps": 40},
                {"ctx": {"x_weight": 1.0, "y_weight": 0.1}, "width": 22, "max_steps": 350, "stall_steps": 50},
            ],
            ow_dirs=[],
            enter_from_ow=True,
        )
        if not ok:
            sys.exit(1)
        # 1-5 Barrel Cannon Canyon (0x17)
        ok = solve_and_chain_stage(
            "05_w1_5_barrel_cannon_canyon",
            "04_w1_4_coral_capers",
            ow_dirs=[],
            enter_from_ow=True,
            chords=DEFAULT_RUN_CHORDS,
            chunk=10,
            width=22,
            max_steps=450,
            max_per_bucket=1,
            ctx_overrides={"pit_y": 12},
        )
        if not ok:
            sys.exit(1)
    elif args.target == "w1_3_4_5":
        # 1-3 Reptile Rumble (0x01) — walk DOWN from Cranky's Cabin!
        ok = solve_and_chain_stage(
            "03_w1_3_reptile_rumble",
            "02_w1_2_ropey_rampage",
            ow_dirs=["D"],
            enter_from_ow=True,
            chords=DEFAULT_RUN_CHORDS,
            chunk=10,
            width=24,
            max_steps=450,
            max_per_bucket=1,
            ctx_overrides={"pit_y": 12},
        )
        if not ok:
            sys.exit(1)
        # 1-4 Coral Capers (0xBF — underwater!)
        ok = solve_and_chain_stage(
            "04_w1_4_coral_capers",
            "03_w1_3_reptile_rumble",
            ow_dirs=[],
            enter_from_ow=True,
            chords=SWIM_CHORDS,
            chunk=12,
            width=24,
            max_steps=500,
            max_per_bucket=1,
            eval_fn=eval_underwater_stage,
            ctx_overrides={"x_weight": 1.0, "y_weight": 0.0, "bucket_x": 40, "bucket_y": 40},
        )
        if not ok:
            sys.exit(1)
        # 1-5 Barrel Cannon Canyon (0x17)
        ok = solve_and_chain_stage(
            "05_w1_5_barrel_cannon_canyon",
            "04_w1_4_coral_capers",
            ow_dirs=[],
            enter_from_ow=True,
            chords=DEFAULT_RUN_CHORDS,
            chunk=10,
            width=24,
            max_steps=500,
            max_per_bucket=1,
            ctx_overrides={"pit_y": 12},
        )
        if not ok:
            sys.exit(1)
    elif args.target == "w1":
        if not (BUILD_DIR / "00_boot_to_w1_1" / "end.state").exists():
            rebuild_boot()
        # 1-1 Jungle Hijinxs (already inside level from 00_boot_to_w1_1!)
        ok = solve_and_chain_stage(
            "01_w1_1_jungle_hijinxs",
            "00_boot_to_w1_1",
            enter_from_ow=False,
            chunk=10,
            width=20,
            max_steps=350,
            ctx_overrides={"min_exit_cam_x": 4500, "bonus_ids": (0x06, 0x25)},
        )
        if not ok:
            sys.exit(1)
        # 1-2 Ropey Rampage
        ok = solve_and_chain_stage(
            "02_w1_2_ropey_rampage",
            "01_w1_1_jungle_hijinxs",
            enter_from_ow=True,
            chunk=10,
            width=24,
            max_steps=450,
            ctx_overrides={"min_exit_cam_x": 4000, "bonus_ids": (0xEE,)},
        )
        if not ok:
            sys.exit(1)
        # 1-3 Reptile Rumble
        ok = solve_and_chain_stage(
            "03_w1_3_reptile_rumble",
            "02_w1_2_ropey_rampage",
            enter_from_ow=True,
            chunk=10,
            width=24,
            max_steps=450,
            ctx_overrides={"min_exit_cam_x": 1800, "bonus_ids": (0x25, 0xEE)},
        )
        if not ok:
            sys.exit(1)


if __name__ == "__main__":
    main()
