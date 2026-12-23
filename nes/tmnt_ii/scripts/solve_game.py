"""Full-game Clean cold power-on solver for TMNT II: The Arcade Game (NES).

Chains verified checkpoints from cold power-on (``retro.State.NONE``, 0 RAM
writes, 0 mid-run state loads in the final tape) across all 12 stages (0..11)
through Krang & Shredder into the Ending & Staff Credits (stage 12).

Usage:
    RETRO_MAX_JOBS=2 QT_QPA_PLATFORM=offscreen PYGLET_HEADLESS=1 \\
      uv run python nes/tmnt_ii/scripts/solve_game.py --through 11 --jobs 2 --verify
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYGLET_HEADLESS", "1")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from retro_harness.nes_campaign import finalize_nes_m7
from tmnt_ii.paths import GAME, GAME_DIR, RECORDINGS_DIR
from tmnt_ii.ram import (
    ADDR_HEALTH,
    ADDR_STAGE,
    STAGE_NAMES,
    find_boss,
    is_ending_or_credits,
    snap_ram,
)
from tmnt_ii.solver import (
    BOSS_OVERRIDES,
    SKATE_OVERRIDES,
    WAVE_OVERRIDES,
    advance_idle,
    build_boot_tape,
    eval_boss,
    eval_stage,
    load_checkpoint,
    make_tmnt_factory,
    make_tmnt_fast_env,
    run_segment,
    save_checkpoint,
)

CKPT_DIR = RECORDINGS_DIR / "checkpoints"

# Stage specifications: (stage_id, ckpt_name, boss_slot, boss_type, style)
STAGE_SPECS: list[tuple[int, str, int | None, int | None, str]] = [
    (0, "s00_fire_building", None, None, "wave"),
    (1, "s01_rocksteady", 7, 81, "boss_only"),
    (2, "s02_streets_bebop", 7, 83, "wave_boss"),
    (3, "s03_sewers_baxter", 7, 85, "wave_boss"),
    (4, "s04_snow_tora", 7, 117, "wave_boss"),
    (5, "s05_garage_fly_baxter", 9, 87, "wave_boss"),
    (6, "s06_highway_foot", None, None, "wave"),
    (7, "s07_skateboard", None, None, "skate"),
    (8, "s08_factory_granitor", 7, 94, "wave_boss"),
    (9, "s09_dojo_shogun", 7, 112, "wave_boss"),
    (10, "s10_techno_traag", 7, 98, "wave_boss"),
    (11, "s11_krang_shredder", 7, 103, "final_gauntlet"),
]


def apply_actions(
    env: Any, start_state: bytes, actions: np.ndarray
) -> tuple[bytes, dict[str, int]]:
    """Replay ``actions`` from ``start_state`` on ``env`` and return ``(end_state, snap)``."""
    if env.em.set_state(start_state) is False:
        raise RuntimeError("apply_actions: set_state failed")
    for row in actions:
        env.step(row)
    return env.em.get_state(), snap_ram(env.get_ram())


def _concat(parts: list[np.ndarray]) -> np.ndarray:
    non_empty = [p for p in parts if len(p) > 0]
    if not non_empty:
        return np.zeros((0, 9), dtype=np.int8)
    return np.concatenate(non_empty, axis=0).astype(np.int8)


def solve_scroll_to_goal(
    env: Any,
    factory: Any,
    start_state: bytes,
    *,
    stage_id: int,
    goal_type: str,
    overrides: tuple[str, ...],
    jobs: int,
    width: int = 6,
    chunk: int = 16,
    leg_steps: int = 260,
    max_legs: int = 36,
    allow_deaths_fallback: int = 1,
) -> tuple[np.ndarray, bytes, dict[str, int], bool]:
    """Advance a scrolling stage in chained legs until ``goal_type`` is achieved."""
    from tmnt_ii.policy import reactive_policy

    parts: list[np.ndarray] = []
    cur_state = start_state
    env.em.set_state(cur_state)
    cur_info = snap_ram(env.get_ram())

    for leg in range(max_legs):
        # Check if goal is already satisfied
        if goal_type == "stage_advance" and cur_info["stage"] > stage_id:
            return _concat(parts), cur_state, cur_info, True
        if goal_type == "boss_spawn" and (
            cur_info["stage"] > stage_id or cur_info["boss_hp"] > 0
        ):
            return _concat(parts), cur_state, cur_info, True

        # Try 0-death (width=6, then width=10) before ever allowing a death
        attempts = [(0, width), (0, max(width + 4, 10)), (allow_deaths_fallback, max(width + 4, 10))]
        res = None
        progressed = False
        for idx_a, (allow_d, w) in enumerate(attempts):
            ctx = {
                "start_stage": stage_id,
                "start_lives": cur_info["lives"],
                "allow_deaths": allow_d,
                "goal_type": goal_type,
                "want_stage": stage_id + 1,
            }
            res = run_segment(
                cur_state,
                factory,
                ctx=ctx,
                eval_fn=eval_stage,
                overrides=overrides,
                chunk=chunk,
                width=w,
                max_steps=leg_steps,
                jobs=jobs,
                early_check_every=4,
                stall_steps=55,
                max_wall_s=25.0,
                log_every=40,
                use_dedup=(idx_a == 0),
                dedup_scope="layer",
            )
            if res.frames > 0:
                next_state, next_info = apply_actions(env, cur_state, res.actions)
                made_progress = (
                    res.found
                    or next_info["stage"] > stage_id
                    or next_info["scroll_x"] > cur_info["scroll_x"]
                    or next_info["score"] > cur_info["score"]
                )
                if made_progress or idx_a == len(attempts) - 1:
                    parts.append(res.actions)
                    cur_state, cur_info = next_state, next_info
                    progressed = made_progress
                    print(
                        f"  [stage {stage_id} leg {leg}] found={res.found} "
                        f"allow_d={allow_d} w={w} frames={res.frames} dt={res.elapsed_s:.1f}s "
                        f"scx={cur_info['scroll_x']} sc={cur_info['score']} "
                        f"hp={cur_info['hp']} lives={cur_info['lives']} "
                        f"boss={cur_info['boss_type']}:{cur_info['boss_hp']}",
                        flush=True,
                    )
                    break
        if res is not None and res.found:
            return _concat(parts), cur_state, cur_info, True
        # If a micro-leg stalled at a spawn boundary / corner, nudge 48 frames with reactive_policy
        if not progressed and cur_info["stage"] == stage_id and cur_info["hp"] > 0:
            env.em.set_state(cur_state)
            nudge_rows = []
            for k in range(48):
                m = reactive_policy(env.get_ram(), k, None)
                row = np.array([(m >> b) & 1 for b in range(9)], dtype=np.int8)
                env.step(row)
                nudge_rows.append(row)
                if int(env.get_ram()[ADDR_STAGE]) > stage_id:
                    break
            nudge = np.stack(nudge_rows).astype(np.int8)
            parts.append(nudge)
            cur_state = env.em.get_state()
            cur_info = snap_ram(env.get_ram())
            print(f"  [stage {stage_id} leg {leg} nudge] +{len(nudge)}f -> scx={cur_info['scroll_x']} hp={cur_info['hp']} px={cur_info['px']} py={cur_info['py']}", flush=True)

    ok = (
        (goal_type == "stage_advance" and cur_info["stage"] > stage_id)
        or (
            goal_type == "boss_spawn"
            and (cur_info["stage"] > stage_id or cur_info["boss_hp"] > 0)
        )
    )
    return _concat(parts), cur_state, cur_info, ok


def solve_boss_fight(
    env: Any,
    factory: Any,
    start_state: bytes,
    *,
    stage_id: int,
    boss_slot: int,
    boss_type: int,
    jobs: int,
    stop_on_boss_zero: bool = False,
    width: int = 10,
    chunk: int = 12,
    leg_steps: int = 340,
    max_legs: int = 10,
    allow_deaths_fallback: int = 1,
) -> tuple[np.ndarray, bytes, dict[str, int], bool]:
    """Defeat a stage boss in chained legs (preserving HP, 0 deaths preferred)."""
    parts: list[np.ndarray] = []
    cur_state = start_state
    env.em.set_state(cur_state)
    cur_info = snap_ram(env.get_ram())

    for leg in range(max_legs):
        if cur_info["stage"] > stage_id:
            return _concat(parts), cur_state, cur_info, True
        # If mid-respawn from a fallback death, step idle until fresh 60 HP turtle drops in
        if cur_info["hp"] == 0 and cur_info["lives"] < 200:
            env.em.set_state(cur_state)
            idle_row = np.zeros(9, dtype=np.int8)
            respawn_rows = []
            for _ in range(180):
                env.step(idle_row)
                respawn_rows.append(idle_row)
                if int(env.get_ram()[ADDR_HEALTH]) > 0 or int(env.get_ram()[ADDR_STAGE]) > stage_id:
                    break
            if respawn_rows:
                parts.append(np.stack(respawn_rows).astype(np.int8))
            cur_state = env.em.get_state()
            cur_info = snap_ram(env.get_ram())
            if cur_info["stage"] > stage_id:
                return _concat(parts), cur_state, cur_info, True

        cur_boss = find_boss(env.get_ram())
        if stop_on_boss_zero and (cur_boss is None or cur_boss.etype != boss_type):
            return _concat(parts), cur_state, cur_info, True

        actual_slot = cur_boss.slot if cur_boss is not None else boss_slot
        init_bhp = cur_boss.hp if cur_boss is not None else max(cur_info["boss_hp"], 60)
        res = None
        for idx_a, (allow_d, w) in enumerate(
            [(0, width), (0, max(width + 4, 14)), (allow_deaths_fallback, max(width + 4, 14))]
        ):
            ctx = {
                "start_stage": stage_id,
                "start_lives": cur_info["lives"],
                "allow_deaths": allow_d,
                "boss_slot": actual_slot,
                "boss_type": boss_type,
                "init_boss_hp": init_bhp,
                "stop_on_boss_zero": stop_on_boss_zero,
                "require_next_stage": not stop_on_boss_zero,
            }
            res = run_segment(
                cur_state,
                factory,
                ctx=ctx,
                eval_fn=eval_boss,
                overrides=BOSS_OVERRIDES,
                chunk=chunk,
                width=w,
                max_steps=leg_steps,
                jobs=jobs,
                early_check_every=4,
                stall_steps=65,
                max_wall_s=25.0,
                log_every=40,
                use_dedup=(idx_a == 0),
                dedup_scope="layer",
            )
            if res.frames > 0:
                next_state, next_info = apply_actions(env, cur_state, res.actions)
                made_progress = (
                    res.found
                    or next_info["stage"] > stage_id
                    or next_info["boss_hp"] < init_bhp
                )
                if made_progress or idx_a == 2:
                    parts.append(res.actions)
                    cur_state, cur_info = next_state, next_info
                    print(
                        f"  [boss st={stage_id} t={boss_type} leg {leg}] "
                        f"found={res.found} allow_d={allow_d} w={w} frames={res.frames} "
                        f"dt={res.elapsed_s:.1f}s bhp={init_bhp}->{cur_info['boss_hp']} "
                        f"hp={cur_info['hp']} lives={cur_info['lives']}",
                        flush=True,
                    )
                    break
        if res is not None and res.found:
            return _concat(parts), cur_state, cur_info, True

    env.em.set_state(cur_state)
    cur_boss = find_boss(env.get_ram())
    ok = cur_info["stage"] > stage_id or (
        stop_on_boss_zero and (cur_boss is None or cur_boss.etype != boss_type)
    )
    return _concat(parts), cur_state, cur_info, ok


def solve_single_stage(
    env: Any,
    factory: Any,
    start_state: bytes,
    spec: tuple[int, str, int | None, int | None, str],
    *,
    jobs: int,
) -> tuple[np.ndarray, bytes, dict[str, int]]:
    """Solve one complete stage (including entry transition + boss if present)."""
    stage_id, name, boss_slot, boss_type, style = spec
    parts: list[np.ndarray] = []
    cur_state = start_state

    # Wait for stage to become playable (pulse START safely on non-playable cutscenes)
    tr, cur_state, cur_info = advance_idle(
        env,
        cur_state,
        max_frames=1200,
        stop_stage=stage_id,
        stop_when_playable=True,
        press_start_every=16,
    )
    if len(tr) > 0:
        parts.append(tr)
    print(f"=== {name} (stage {stage_id}) start: {cur_info} ===", flush=True)

    if style in ("wave", "skate"):
        overrides = SKATE_OVERRIDES if style == "skate" else WAVE_OVERRIDES
        act, cur_state, cur_info, ok = solve_scroll_to_goal(
            env,
            factory,
            cur_state,
            stage_id=stage_id,
            goal_type="stage_advance",
            overrides=overrides,
            jobs=jobs,
            max_legs=24,
        )
        parts.append(act)
        if not ok:
            # Check if we entered an exit door fade-out (px==0, py==0, hp==0)
            tr_exit, cur_state, cur_info = advance_idle(
                env, cur_state, max_frames=1200, stop_stage=stage_id + 1
            )
            if len(tr_exit) > 0:
                parts.append(tr_exit)
            if cur_info["stage"] <= stage_id:
                raise RuntimeError(f"Failed to clear {name}: {cur_info}")
        elif cur_info["stage"] <= stage_id:
            # Door-entry cutscene triggered; step idle through fade-out to next stage
            tr_exit, cur_state, cur_info = advance_idle(
                env, cur_state, max_frames=1200, stop_stage=stage_id + 1
            )
            if len(tr_exit) > 0:
                parts.append(tr_exit)
            if cur_info["stage"] <= stage_id:
                raise RuntimeError(f"Door fade-out did not advance stage in {name}: {cur_info}")
        return _concat(parts), cur_state, cur_info

    if style in ("boss_only", "wave_boss"):
        assert boss_slot is not None and boss_type is not None
        # Scroll / walk until boss spawns
        act_sp, cur_state, cur_info, ok_sp = solve_scroll_to_goal(
            env,
            factory,
            cur_state,
            stage_id=stage_id,
            goal_type="boss_spawn",
            overrides=WAVE_OVERRIDES,
            jobs=jobs,
            max_legs=36,
        )
        parts.append(act_sp)
        if not ok_sp:
            raise RuntimeError(f"Boss never spawned in {name}: {cur_info}")
        if cur_info["stage"] == stage_id:
            act_b, cur_state, cur_info, ok_b = solve_boss_fight(
                env,
                factory,
                cur_state,
                stage_id=stage_id,
                boss_slot=boss_slot,
                boss_type=boss_type,
                jobs=jobs,
                stop_on_boss_zero=True,
                max_legs=14,
            )
            parts.append(act_b)
            if not ok_b:
                raise RuntimeError(f"Failed to defeat boss in {name}: {cur_info}")
            # Step through boss explosion + victory cutscene (pulse START to skip cutscene!)
            if cur_info["stage"] <= stage_id:
                tr_b, cur_state, cur_info = advance_idle(
                    env, cur_state, max_frames=1500, stop_stage=stage_id + 1, press_start_every=16
                )
                if len(tr_b) > 0:
                    parts.append(tr_b)
                if cur_info["stage"] <= stage_id:
                    raise RuntimeError(
                        f"Boss defeated but stage did not advance in {name}: {cur_info}"
                    )
        return _concat(parts), cur_state, cur_info

    if style == "final_gauntlet":
        # Stage 11: Krang (type=103, slot=7) -> Shredder (type=109, slot=7) -> Ending (stage=12)
        krang_ckpt = "s11a_krang"
        if (CKPT_DIR / f"{krang_ckpt}.npz").exists():
            act_pre_shredder, cur_state, cur_info = load_checkpoint(CKPT_DIR, krang_ckpt)
            parts.append(act_pre_shredder)
            print(f"  [stage 11] Loaded {krang_ckpt}: frames={len(act_pre_shredder)} {cur_info}", flush=True)
        else:
            # 1. Wait for Krang to spawn (idle/walk)
            act_k_sp, cur_state, cur_info, ok_ksp = solve_scroll_to_goal(
                env,
                factory,
                cur_state,
                stage_id=11,
                goal_type="boss_spawn",
                overrides=WAVE_OVERRIDES,
                jobs=jobs,
                leg_steps=120,
                max_legs=3,
            )
            parts.append(act_k_sp)
            if not ok_ksp:
                raise RuntimeError(f"Krang did not spawn in stage 11: {cur_info}")
            print(f"  [stage 11] Krang spawned: {cur_info}", flush=True)

            # 2. Defeat Krang (stop when boss HP == 0)
            act_k, cur_state, cur_info, ok_k = solve_boss_fight(
                env,
                factory,
                cur_state,
                stage_id=11,
                boss_slot=7,
                boss_type=103,
                jobs=jobs,
                stop_on_boss_zero=True,
                width=12,
                max_legs=24,
            )
            parts.append(act_k)
            if not ok_k:
                raise RuntimeError(f"Failed to defeat Krang: {cur_info}")
            print(f"  [stage 11] Krang defeated! {cur_info}", flush=True)

            # 3. Wait for Shredder (type=109, slot=7) to spawn
            env.em.set_state(cur_state)
            idle_row = np.zeros(9, dtype=np.int8)
            wait_rows = []
            for _ in range(1500):
                b = find_boss(env.get_ram())
                if b is not None and b.etype == 109:
                    break
                env.step(idle_row)
                wait_rows.append(idle_row)
            if wait_rows:
                parts.append(np.stack(wait_rows).astype(np.int8))
            cur_state = env.em.get_state()
            cur_info = snap_ram(env.get_ram())
            if cur_info["boss_type"] != 109:
                raise RuntimeError(f"Shredder did not spawn after Krang: {cur_info}")
            print(f"  [stage 11] Real Shredder spawned: {cur_info}", flush=True)
            save_checkpoint(CKPT_DIR, krang_ckpt, _concat(parts), cur_state, cur_info)
            print(f"  [stage 11] Saved intermediate {krang_ckpt}", flush=True)

        # 4. Defeat Real Shredder (slot=7, type=109; avoid killing clone in slot 10!)
        act_s, cur_state, cur_info, ok_s = solve_boss_fight(
            env,
            factory,
            cur_state,
            stage_id=11,
            boss_slot=7,
            boss_type=109,
            jobs=jobs,
            stop_on_boss_zero=True,
            width=10,
            max_legs=24,
        )
        parts.append(act_s)
        if not ok_s:
            raise RuntimeError(f"Failed to defeat Shredder: {cur_info}")
        print(f"  [stage 11] Shredder defeated! {cur_info}", flush=True)

        # 5. Step idle into Ending & Staff Credits (stage 12, ending_phase 8, +1800f settle)
        tr_end, cur_state, cur_info = advance_idle(
            env,
            cur_state,
            max_frames=3000,
            stop_on_ending=True,
        )
        parts.append(tr_end)
        if not is_ending_or_credits(env.get_ram()):
            raise RuntimeError(f"Did not reach ending/credits after Shredder: {cur_info}")

        # Hold idle 1800 frames (~30s) into the rolling staff credits for solid visual evidence
        settle = np.zeros((1800, 9), dtype=np.int8)
        cur_state, cur_info = apply_actions(env, cur_state, settle)
        parts.append(settle)
        print(f"  [ENDING REACHED!] {cur_info}", flush=True)
        return _concat(parts), cur_state, cur_info

    raise ValueError(f"Unknown stage style: {style}")


def main() -> None:
    global CKPT_DIR
    parser = argparse.ArgumentParser(description="TMNT II (NES) Clean power-on solver")
    parser.add_argument("--through", type=int, default=11, help="Solve through stage ID (0..11)")
    parser.add_argument("--jobs", type=int, default=2, help="Parallel worker count (strictly max 2)")
    parser.add_argument("--force", action="store_true", help="Re-solve existing checkpoints")
    parser.add_argument(
        "--from-stage",
        type=int,
        default=-1,
        help="Force re-solving starting at this stage ID (keeps earlier checkpoints)",
    )
    parser.add_argument("--verify", action="store_true", help="Verify full cold power-on replay + save M7 bundle")
    parser.add_argument("--ckpt-dir", type=Path, default=CKPT_DIR, help="Checkpoint directory")
    args = parser.parse_args()
    max_jobs = int(os.environ.get("RETRO_MAX_JOBS", "8"))
    args.jobs = max(1, min(args.jobs, max_jobs))
    ckpt_dir: Path = args.ckpt_dir
    CKPT_DIR = ckpt_dir

    t_start = time.monotonic()
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    factory = make_tmnt_factory()

    # 1. Boot checkpoint (cold power-on -> Stage 0 playable)
    boot_name = "s00_boot"
    if not args.force and args.from_stage != -2 and (ckpt_dir / f"{boot_name}.npz").exists():
        boot_act, cur_state, boot_info = load_checkpoint(ckpt_dir, boot_name)
        print(f"[load] {boot_name}: frames={len(boot_act)} info={boot_info}", flush=True)
    else:
        boot_act, cur_state, boot_info = build_boot_tape()
        save_checkpoint(ckpt_dir, boot_name, boot_act, cur_state, boot_info)
        print(f"[save] {boot_name}: frames={len(boot_act)} info={boot_info}", flush=True)

    # Create single live env AFTER build_boot_tape has closed its env!
    env = make_tmnt_fast_env(render=False)
    env.reset()

    all_tapes: list[np.ndarray] = [boot_act]
    splits: list[dict[str, Any]] = [
        {
            "name": boot_name,
            "stage": 0,
            "frames": int(len(boot_act)),
            "cum_frames": int(len(boot_act)),
            "hp": int(boot_info["hp"]),
            "lives": int(boot_info["lives"]),
            "score": int(boot_info["score"]),
        }
    ]
    cum_frames = len(boot_act)

    try:
        for spec in STAGE_SPECS:
            stage_id, name, _bslot, _btype, _style = spec
            if stage_id > args.through:
                break
            must_solve = args.force or (args.from_stage >= 0 and stage_id >= args.from_stage)
            if not must_solve and (ckpt_dir / f"{name}.npz").exists():
                seg_act, cur_state, seg_info = load_checkpoint(ckpt_dir, name)
                print(
                    f"[load] {name}: frames={len(seg_act)} cum={cum_frames + len(seg_act)} "
                    f"hp={seg_info['hp']} lives={seg_info['lives']} sc={seg_info['score']}",
                    flush=True,
                )
            else:
                seg_act, cur_state, seg_info = solve_single_stage(
                    env, factory, cur_state, spec, jobs=args.jobs
                )
                save_checkpoint(ckpt_dir, name, seg_act, cur_state, seg_info)
                print(
                    f"[save] {name}: frames={len(seg_act)} cum={cum_frames + len(seg_act)} "
                    f"info={seg_info}",
                    flush=True,
                )

            all_tapes.append(seg_act)
            cum_frames += len(seg_act)
            splits.append(
                {
                    "name": name,
                    "stage": stage_id,
                    "stage_label": STAGE_NAMES.get(stage_id, f"Stage {stage_id}"),
                    "frames": int(len(seg_act)),
                    "cum_frames": int(cum_frames),
                    "end_stage": int(seg_info["stage"]),
                    "hp": int(seg_info["hp"]),
                    "lives": int(seg_info["lives"]),
                    "score": int(seg_info["score"]),
                }
            )
    finally:
        env.close()

    full_actions = _concat(all_tapes)
    print(
        f"\nTOTAL CHAINED FRAMES: {len(full_actions)} ({len(full_actions)/60.0:.2f}s) "
        f"wall={time.monotonic() - t_start:.1f}s",
        flush=True,
    )

    if args.verify:
        n = len(full_actions)
        manifest = finalize_nes_m7(
            game_slug="tmnt_ii",
            game_id=GAME,
            game_dir=GAME_DIR,
            actions=full_actions,
            ending_predicate=is_ending_or_credits,
            splits=splits,
            ending_summary_fn=snap_ram,
            screenshot_frames={
                "ending_start.png": max(1, n - 1800),
                "ending_mid.png": max(1, n - 900),
            },
            extra_manifest={
                "title": "Teenage Mutant Ninja Turtles II: The Arcade Game",
                "title_codes_used": False,
            },
            verify_dual_core=True,
            replay_jobs=args.jobs,
        )
        print(
            f"FINALIZED M7: frames={manifest['frames']} "
            f"tape_sha256={manifest['tape_sha256']} "
            f"final_ram_sha256={manifest['final_ram_sha256']} "
            f"ending_verified={manifest['ending_verified']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
