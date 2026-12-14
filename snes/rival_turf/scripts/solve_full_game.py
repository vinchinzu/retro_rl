"""Full-game Clean solver for Rival Turf! (SNES) from cold power-on.

Runs parallel fastcore hybrid tactical rollout race + surgical chord beam
search (jobs<=4, skip_dsp=False, smp_idle_skip=True) from cold power-on
(``retro.State.NONE``) through all 6 stages and Big Al, checkpointing the
contiguous action tape at every stage/area transition and periodically.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGLET_HEADLESS", "1")

import numpy as np
import stable_retro as retro

from retro_harness.env import make_env
from retro_harness.fastcore import make_fast_env
from retro_harness.fastcore.pool import shutdown_pools
from retro_harness.search import SNES_BUTTONS
from rival_turf.fast_solver import (
    COMBAT_CHORDS,
    OBJ_BASES,
    OFF_ACTIVE,
    OFF_X,
    OFF_Y,
    RTSnap,
    RivalTurfFastFactory,
    build_cold_boot_tape,
    eval_combat_wave,
    race_tactics,
    read_snap,
    rt_beam_search,
)
from rival_turf.paths import GAME, GAME_DIR, RECORDINGS_DIR

STAGE_NAMES = {
    0: "Stage1_Alley",
    1: "Stage2_Stadium",
    2: "Stage3_Bus",
    3: "Stage4_Warehouse",
    4: "Stage5_Tower",
    5: "Stage6_BigAl",
}


def _btn(*names: str) -> np.ndarray:
    row = np.zeros(12, dtype=np.int8)
    for nm in names:
        row[SNES_BUTTONS.index(nm)] = 1
    return row


def capture_cold_state() -> bytes:
    """Capture exact stable-retro post-reset cold power-on state (retro.State.NONE)."""
    renv = make_env(GAME, retro.State.NONE, GAME_DIR, render_mode=None)
    try:
        renv.reset()
        return renv.em.get_state()
    finally:
        renv.close()


def save_checkpoint(
    out_dir: Path,
    name: str,
    tape: np.ndarray,
    snap: RTSnap,
    *,
    elapsed_s: float,
    area_seq: int = 0,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f"{name}.npz"
    meta_path = out_dir / f"{name}.json"
    np.savez_compressed(npz_path, actions=tape.astype(np.int8, copy=False))
    meta = {
        "frames": int(len(tape)),
        "duration_s": round(len(tape) / 60.0, 2),
        "elapsed_wall_s": round(elapsed_s, 1),
        "game_mode": int(snap.game_mode),
        "run_state": int(snap.run_state),
        "stage_id": int(snap.stage_id),
        "stage_name": STAGE_NAMES.get(snap.stage_id, f"Stage{snap.stage_id + 1}"),
        "area_id": int(snap.area_id),
        "area_seq": int(area_seq),
        "camera_x": int(snap.camera_x),
        "player_x": int(snap.px),
        "player_y": int(snap.py),
        "player_hp": int(snap.p_hp),
        "lives": int(snap.lives),
        "continues": int(snap.continues),
        "character": snap.p_name,
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return npz_path


def _walk_segment(env: any, max_frames: int = 360) -> tuple[np.ndarray, bool]:
    """Fast deterministic run/walk right while no living foes exist."""
    R = _btn("RIGHT")
    LR = _btn("L", "RIGHT")
    LRU = _btn("L", "RIGHT", "UP")
    LRD = _btn("L", "RIGHT", "DOWN")
    L = _btn("LEFT")
    U = _btn("UP")
    D = _btn("DOWN")
    Y = _btn("Y")

    s0 = read_snap(env.wram)
    start_st = s0.stage_id
    start_ar = s0.area_id
    start_gm = s0.game_mode
    last_px = s0.px
    stall_frames = 0
    truly_stuck = False

    rows: list[np.ndarray] = []
    for f in range(max_frames):
        snap = read_snap(env.wram)
        if (
            snap.stage_id != start_st
            or snap.area_id != start_ar
            or snap.game_mode != start_gm
            or snap.run_state == 0x04
            or (last_px > 350 and snap.px < 140)
            or snap.p_active == 0
            or snap.p_hp < 0
            or snap.lives == 0xFF
        ):
            break
        if snap.living_foes or snap.p_hp < s0.p_hp:
            break

        if abs(snap.px - last_px) > 1:
            last_px = snap.px
            stall_frames = 0
        else:
            stall_frames += 1

        # If stalled with no foes, sweep Y lane / brief left nudge before flagging stuck
        if stall_frames > 170:
            truly_stuck = True
            break

        if 65 <= stall_frames < 95:
            act = U if snap.py > 115 else D
        elif 95 <= stall_frames < 125:
            act = L
        elif 125 <= stall_frames < 155:
            act = D if snap.py < 155 else U
        elif snap.py > 152:
            act = LRU
        elif snap.py < 124:
            act = LRD
        else:
            act = LR if (f % 45 < 35) else R

        # Pick up nearby food/item if hurt
        if snap.p_hp < 56 and (f % 10 == 0):
            for base in OBJ_BASES:
                if env.wram[base + OFF_ACTIVE] != 0:
                    ox = int(env.wram[base + OFF_X]) | (int(env.wram[base + OFF_X + 1]) << 8)
                    oy = int(env.wram[base + OFF_Y])
                    if abs(ox - snap.px) < 36 and abs(oy - snap.py) < 16:
                        act = Y
                        break

        env.step(act)
        rows.append(act)

    arr = np.asarray(rows, dtype=np.int8) if rows else np.zeros((0, 12), dtype=np.int8)
    return arr, truly_stuck


def _advance_non_gameplay(
    env: any,
    *,
    max_frames: int = 720,
    allow_continue: bool = True,
    ending_guard: bool = False,
) -> tuple[np.ndarray, bool]:
    """Step through stage intros, transitions, respawns, or Continue screen."""
    idle = _btn()
    start = _btn("START")
    rows: list[np.ndarray] = []
    for f in range(max_frames):
        snap = read_snap(env.wram)
        if snap.in_gameplay:
            break
        if snap.true_game_over:
            break
        if snap.credit_over:
            if not allow_continue:
                break
            act = start if (f % 24 < 4) else idle
        elif ending_guard:
            # Never skip ending / credits!
            act = idle
        elif snap.game_mode != 0x09 and snap.run_state != 0x04:
            # Stage map / clear intermission: wait passively first, tap START only if stalled > 240f
            act = start if (f > 240 and f % 60 < 4) else idle
        else:
            act = idle
        env.step(act)
        rows.append(act)
    arr = np.asarray(rows, dtype=np.int8) if rows else np.zeros((0, 12), dtype=np.int8)
    return arr, False


def solve(
    *,
    jobs: int = 4,
    character: str = "oozie",
    max_total_frames: int = 120000,
    resume_npz: Path | None = None,
    checkpoint_dir: Path | None = None,
    width: int = 8,
    horizon: int = 8,
    commit_layers: int = 4,
    chunk: int = 12,
    allow_continues: bool = True,
) -> Path:
    t_start = time.monotonic()
    jobs = min(max(1, jobs), 4)
    rom_path = GAME_DIR / "roms" / "Rival Turf!.smc"
    ckpt_dir = checkpoint_dir or (RECORDINGS_DIR / "checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    cold_state = capture_cold_state()
    env = make_fast_env(rom_path, skip_dsp=False, render=False)
    env.em.set_smp_idle_skip(True)
    factory = RivalTurfFastFactory(rom_path, skip_dsp=False)

    if resume_npz is not None and resume_npz.exists():
        data = np.load(resume_npz)
        tape_chunks: list[np.ndarray] = [np.asarray(data["actions"], dtype=np.int8)]
        env.em.set_state(cold_state)
        arr = tape_chunks[0]
        bits = 1 << np.arange(12, dtype=np.uint16)
        masks = np.ascontiguousarray((arr.astype(np.uint16) @ bits), dtype=np.uint16)
        env.em.run_cycle(masks.ctypes.data, len(masks), len(masks))
        snap = read_snap(env.wram)
        print(
            f"[resume] loaded {resume_npz} frames={len(arr)} "
            f"S{snap.stage_id + 1}({STAGE_NAMES.get(snap.stage_id, '?')}) A{snap.area_id} "
            f"gm={snap.game_mode} rs={snap.run_state} cam={snap.camera_x} "
            f"hp={snap.p_hp} L{snap.lives} C{snap.continues}",
            flush=True,
        )
    else:
        boot_tape, post_boot_state, snap = build_cold_boot_tape(rom_path, cold_state, character=character)
        env.em.set_state(post_boot_state)
        tape_chunks = [boot_tape]
        print(
            f"[boot] cold->Stage1 ({snap.p_name}) frames={len(boot_tape)} "
            f"S{snap.stage_id + 1} A{snap.area_id} hp={snap.p_hp} L{snap.lives} C{snap.continues}",
            flush=True,
        )
        save_checkpoint(ckpt_dir, "boot_stage1", boot_tape, snap, elapsed_s=time.monotonic() - t_start)

    total_frames = sum(len(c) for c in tape_chunks)
    last_ckpt_frames = total_frames
    last_stage = snap.stage_id
    last_area = snap.area_id
    last_px = snap.px
    area_seq = 0
    stall_iters = 0
    seen_bosses: set[str] = set()
    stage6_gameplay_entered = False
    big_al_seen = False
    big_al_defeated = False

    try:
        while total_frames < max_total_frames:
            snap = read_snap(env.wram)
            # Track bosses encountered
            for f in snap.living_foes:
                if f.is_boss and f.name not in seen_bosses:
                    seen_bosses.add(f.name)
                    print(
                        f"[BOSS SPOTTED] {f.name} hp={f.hp} pos=({f.x},{f.y}) S{snap.stage_id + 1} A{snap.area_id} "
                        f"frame={total_frames} p_hp={snap.p_hp} L{snap.lives} C{snap.continues}",
                        flush=True,
                    )
                if "AL" in f.name or "BIG" in f.name or (snap.stage_id >= 5 and f.is_boss):
                    big_al_seen = True

            # Only mark Stage 6 gameplay entered AFTER the Stage 5->6 map resets px to ~30 (or Big Al is active)!
            if snap.stage_id >= 5 and snap.in_gameplay and snap.run_state == 0x01 and (snap.px < 250 or big_al_seen):
                if not stage6_gameplay_entered:
                    print(
                        f"[STAGE 6 GAMEPLAY ENTERED!] frame={total_frames} S{snap.stage_id + 1} "
                        f"A{snap.area_id} px={snap.px} py={snap.py} hp={snap.p_hp} L{snap.lives} C{snap.continues}",
                        flush=True,
                    )
                stage6_gameplay_entered = True

            # Detect stage or area transition!
            px_reset = last_px > 350 and snap.px < 140 and snap.p_active != 0
            if snap.stage_id != last_stage or snap.area_id != last_area or px_reset:
                area_seq += 1
                full_tape = np.concatenate(tape_chunks, axis=0)
                tag = f"s{snap.stage_id + 1}_a{snap.area_id}_seq{area_seq}"
                save_checkpoint(
                    ckpt_dir, tag, full_tape, snap, elapsed_s=time.monotonic() - t_start, area_seq=area_seq
                )
                save_checkpoint(
                    ckpt_dir, "latest", full_tape, snap, elapsed_s=time.monotonic() - t_start, area_seq=area_seq
                )
                print(
                    f"[TRANSITION #{area_seq}] S{last_stage + 1} A{last_area} -> "
                    f"S{snap.stage_id + 1}({STAGE_NAMES.get(snap.stage_id, '?')}) A{snap.area_id} "
                    f"gm={snap.game_mode} rs={snap.run_state} px={last_px}->{snap.px} "
                    f"frames={len(full_tape)} hp={snap.p_hp} L{snap.lives} C{snap.continues} "
                    f"wall={time.monotonic() - t_start:.1f}s",
                    flush=True,
                )
                last_stage, last_area = snap.stage_id, snap.area_id
                last_ckpt_frames = total_frames
                stall_iters = 0
            last_px = snap.px

            # Detect Big Al / Final Boss defeat -> Ending!
            # Only trigger AFTER we have actually entered Stage 6 gameplay!
            if stage6_gameplay_entered and (snap.game_mode != 0x09 or snap.stage_id >= 6):
                # Confirm we're not just on a continue screen
                if not snap.credit_over and not snap.true_game_over:
                    print(
                        f"[ENDING TRIGGERED!] frame={total_frames} S{snap.stage_id + 1} "
                        f"gm={snap.game_mode} rs={snap.run_state} hp={snap.p_hp} L{snap.lives} C{snap.continues}",
                        flush=True,
                    )
                    full_tape = np.concatenate(tape_chunks, axis=0)
                    save_checkpoint(
                        ckpt_dir,
                        "big_al_defeated",
                        full_tape,
                        snap,
                        elapsed_s=time.monotonic() - t_start,
                        area_seq=area_seq,
                    )
                    big_al_defeated = True
                    break

            # 1. Handle non-gameplay / cutscenes / transitions / respawns / continues
            if not snap.in_gameplay:
                if snap.true_game_over or (snap.credit_over and not allow_continues):
                    print(
                        f"[GAME OVER] frame={total_frames} S{snap.stage_id + 1} L{snap.lives} C{snap.continues}",
                        flush=True,
                    )
                    break
                arr, _ = _advance_non_gameplay(
                    env,
                    max_frames=600,
                    allow_continue=allow_continues,
                    ending_guard=stage6_gameplay_entered,
                )
                if len(arr) > 0:
                    tape_chunks.append(arr)
                    total_frames += len(arr)
                    snap2 = read_snap(env.wram)
                    print(
                        f"[cutscene] +{len(arr)}f -> total={total_frames} gm={snap2.game_mode} "
                        f"rs={snap2.run_state} S{snap2.stage_id + 1} A{snap2.area_id} "
                        f"p=({snap2.px},{snap2.py}) hp={snap2.p_hp} L{snap2.lives} C{snap2.continues}",
                        flush=True,
                    )
                    if stage6_gameplay_entered and not snap2.in_gameplay and len(arr) >= 600:
                        print("[ENDING CONFIRMED] Stayed out of gameplay 600f after Stage 6!", flush=True)
                        full_tape = np.concatenate(tape_chunks, axis=0)
                        save_checkpoint(
                            ckpt_dir,
                            "big_al_defeated",
                            full_tape,
                            snap2,
                            elapsed_s=time.monotonic() - t_start,
                            area_seq=area_seq,
                        )
                        big_al_defeated = True
                        break
                continue

            # 2. Fast deterministic walk when no living foes exist
            if len(snap.living_foes) == 0 and stall_iters == 0:
                walk_arr, truly_stuck = _walk_segment(env, max_frames=360)
                if len(walk_arr) > 0:
                    tape_chunks.append(walk_arr)
                    total_frames += len(walk_arr)
                    snap_after = read_snap(env.wram)
                    print(
                        f"[walk] +{len(walk_arr)}f total={total_frames} S{snap_after.stage_id + 1} A{snap_after.area_id} "
                        f"px={snap.px}->{snap_after.px} cam={snap_after.camera_x} "
                        f"foes={len(snap_after.living_foes)} hp={snap_after.p_hp} L{snap_after.lives} "
                        f"C{snap_after.continues} stuck={truly_stuck}",
                        flush=True,
                    )
                    if not truly_stuck:
                        continue
                    stall_iters += 1

            # 2b. Unstick offscreen boss / enemy bait reposition if stalled >= 3 iterations
            if stall_iters >= 3 and snap.living_foes:
                bait_dir = "LEFT" if snap.px > 300 else "RIGHT"
                bait_act = _btn("L", bait_dir)
                bait_rows = []
                for _ in range(90):
                    env.step(bait_act)
                    bait_rows.append(bait_act)
                    s_tmp = read_snap(env.wram)
                    if not s_tmp.in_gameplay or s_tmp.p_hp < snap.p_hp:
                        break
                bait_arr = np.asarray(bait_rows, dtype=np.int8)
                tape_chunks.append(bait_arr)
                total_frames += len(bait_arr)
                s_after = read_snap(env.wram)
                fpos = [(f.name, f.hp, f.x, f.y) for f in s_after.living_foes]
                print(
                    f"[bait-{bait_dir:5s}] +{len(bait_arr):2d}f total={total_frames} px={snap.px}->{s_after.px} "
                    f"hp={s_after.p_hp} L{s_after.lives} foes={fpos}",
                    flush=True,
                )
                stall_iters = 0
                continue

            # 3. Hybrid Fast Tactical Race + Surgical Beam Fallback!
            cur_state = env.em.get_state()
            has_boss = snap.boss is not None
            goal_mode = "boss" if has_boss else ("wave" if snap.living_foes else "advance")
            ctx = {
                "start_stage": snap.stage_id,
                "start_area": snap.area_id,
                "start_px": snap.px,
                "start_cam": snap.camera_x,
                "start_lives": snap.lives,
                "start_continues": snap.continues,
                "start_hp": max(0, snap.p_hp),
                "start_foe_hp": snap.total_foe_hp,
                "start_foe_count": len(snap.living_foes),
                "start_slot_hp": tuple(f.eff_hp for f in snap.foes),
                "had_boss": has_boss,
                "goal_mode": goal_mode,
            }

            tres = race_tactics(cur_state, factory, ctx, rollout_frames=144, jobs=jobs)

            need_beam = (
                not tres.found
                and (
                    tres.dead
                    or tres.hp_diff <= -14
                    or (tres.dmg_dealt <= 0 and stall_iters >= 1)
                    or (stall_iters >= 2)
                )
            )

            if not need_beam and len(tres.actions) > 0:
                step_arr = tres.actions if tres.found else tres.actions[: min(len(tres.actions), 60)]
                mode_tag = f"tac:{tres.name[:11]}"
                used_score = tres.score
                used_found = tres.found
                used_dt = tres.elapsed_s
            else:
                b_width = width + (2 if has_boss else 0)
                b_horizon = horizon + (1 if has_boss else 0)
                bres = rt_beam_search(
                    cur_state,
                    factory,
                    eval_combat_wave,
                    COMBAT_CHORDS,
                    chunk=chunk,
                    width=b_width,
                    max_steps=b_horizon,
                    jobs=jobs,
                    user_ctx=ctx,
                    stop_on_first=True,
                    max_per_bucket=2,
                )
                if len(bres.actions) > 0 and (bres.found or bres.best_score >= tres.score):
                    step_arr = (
                        bres.actions
                        if bres.found
                        else bres.actions[: min(len(bres.actions), commit_layers * chunk)]
                    )
                    mode_tag = f"beam:{goal_mode[:7]}"
                    used_score = bres.best_score
                    used_found = bres.found
                    used_dt = tres.elapsed_s + bres.elapsed_s
                elif len(tres.actions) > 0:
                    step_arr = tres.actions[: min(len(tres.actions), 48)]
                    mode_tag = f"tac*:{tres.name[:10]}"
                    used_score = tres.score
                    used_found = tres.found
                    used_dt = tres.elapsed_s + bres.elapsed_s
                else:
                    step_arr = np.zeros((12, 12), dtype=np.int8)
                    mode_tag = "idle_fb"
                    used_score = 0.0
                    used_found = False
                    used_dt = tres.elapsed_s

            for i in range(len(step_arr)):
                env.step(step_arr[i])
            tape_chunks.append(step_arr)
            total_frames += len(step_arr)

            snap2 = read_snap(env.wram)
            made_progress = (
                snap2.total_foe_hp < snap.total_foe_hp
                or len(snap2.living_foes) < len(snap.living_foes)
                or snap2.px > snap.px + 6
                or snap2.stage_id != snap.stage_id
                or snap2.area_id != snap.area_id
                or snap2.game_mode != snap.game_mode
            )
            stall_iters = 0 if made_progress else (stall_iters + 1)

            foe_str = ",".join(f"{f.name[:6]}:{f.hp}" for f in snap2.living_foes) or "none"
            print(
                f"[{mode_tag:15s}] +{len(step_arr):3d}f total={total_frames:5d} "
                f"S{snap2.stage_id + 1} A{snap2.area_id} px={snap2.px:4d} py={snap2.py:3d} "
                f"hp={snap2.p_hp:2d} L{snap2.lives} C{snap2.continues} "
                f"foes=[{foe_str}] sc={used_score:.0f} fnd={used_found} dt={used_dt:.2f}s",
                flush=True,
            )

            if total_frames - last_ckpt_frames >= 1000:
                full_tape = np.concatenate(tape_chunks, axis=0)
                save_checkpoint(
                    ckpt_dir, "latest", full_tape, snap2, elapsed_s=time.monotonic() - t_start, area_seq=area_seq
                )
                last_ckpt_frames = total_frames
    finally:
        shutdown_pools()

    full_tape = np.concatenate(tape_chunks, axis=0)
    final_snap = read_snap(env.wram)
    final_path = save_checkpoint(
        ckpt_dir, "latest", full_tape, final_snap, elapsed_s=time.monotonic() - t_start, area_seq=area_seq
    )
    print(
        f"[FINISH] saved {final_path} big_al_defeated={big_al_defeated} total_frames={len(full_tape)} "
        f"S{final_snap.stage_id + 1} A{final_snap.area_id} hp={final_snap.p_hp} "
        f"L{final_snap.lives} C{final_snap.continues} wall={time.monotonic() - t_start:.1f}s",
        flush=True,
    )
    return final_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--character", type=str, default="oozie", choices=("oozie", "jack"))
    parser.add_argument("--max-frames", type=int, default=120000)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--width", type=int, default=8)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--commit", type=int, default=4)
    parser.add_argument("--chunk", type=int, default=12)
    parser.add_argument("--no-continues", action="store_true")
    args = parser.parse_args()
    solve(
        jobs=args.jobs,
        character=args.character,
        max_total_frames=args.max_frames,
        resume_npz=args.resume,
        width=args.width,
        horizon=args.horizon,
        commit_layers=args.commit,
        chunk=args.chunk,
        allow_continues=not args.no_continues,
    )


if __name__ == "__main__":
    main()
