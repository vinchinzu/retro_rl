"""Full-game Clean solver for Final Fight (SNES) from cold power-on.

Runs parallel fastcore receding-horizon beam search (jobs<=4) from cold
power-on (retro.State.NONE) through all stages and bosses, checkpointing the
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

from final_fight.fast_solver import (
    COMBAT_CHORDS,
    FFSnap,
    OBJ_BASES,
    OFF_HP,
    OFF_X,
    OFF_Y,
    build_cold_boot_easy_tape,
    eval_combat_wave,
    ff_beam_search,
    race_tactics,
    read_snap,
)
from final_fight.paths import GAME, GAME_DIR, RECORDINGS_DIR
from retro_harness.env import make_env
from retro_harness.fastcore import make_fast_env
from retro_harness.fastcore.pool import shutdown_pools
from retro_harness.search import SNES_BUTTONS, SnesFastFactory

ROUND_NAMES = {
    0: "Slum",
    1: "Subway",
    2: "WestSide",
    3: "Industrial",
    4: "BayArea",
    5: "UpTown",
    6: "BreakCar",
    7: "BreakGlass",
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
    snap: FFSnap,
    *,
    elapsed_s: float,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f"{name}.npz"
    meta_path = out_dir / f"{name}.json"
    np.savez_compressed(npz_path, actions=tape.astype(np.int8, copy=False))
    meta = {
        "frames": int(len(tape)),
        "duration_s": round(len(tape) / 60.0, 2),
        "elapsed_wall_s": round(elapsed_s, 1),
        "game_status": int(snap.game_status),
        "round_id": int(snap.round_id),
        "round_name": ROUND_NAMES.get(snap.round_id, f"R{snap.round_id}"),
        "area": int(snap.area),
        "rounds_cleared": int(snap.rounds_cleared),
        "camera_x": int(snap.camera_x),
        "player_x": int(snap.px),
        "player_y": int(snap.py),
        "player_hp": int(snap.p_hp),
        "lives": int(snap.lives),
        "boss_dead": int(snap.boss_dead),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return npz_path


def _walk_segment(
    env,
    max_frames: int = 360,
) -> tuple[np.ndarray, bool]:
    """Fast deterministic walk right while no living foes exist.

    Returns ``(actions, truly_stuck)``. Handles map overlays, corpse-fade waits,
    and right-edge screen locks (oscillating briefly back to center if locked
    with no foes yet) at 2,500 FPS without burning beam search.
    """
    R = _btn("RIGHT")
    L = _btn("LEFT")
    RU = _btn("RIGHT", "UP")
    RD = _btn("RIGHT", "DOWN")
    Y = _btn("Y")

    s0 = read_snap(env.wram)
    start_gs = s0.game_status
    start_rd = s0.round_id
    start_ar = s0.area
    start_rc = s0.rounds_cleared
    last_cam = s0.camera_x
    last_px = s0.px
    stall_frames = 0
    truly_stuck = False

    rows: list[np.ndarray] = []
    for f in range(max_frames):
        snap = read_snap(env.wram)
        if (
            snap.game_status != start_gs
            or snap.round_id != start_rd
            or snap.area != start_ar
            or snap.rounds_cleared != start_rc
        ):
            break
        if snap.living_foes or snap.p_hp < s0.p_hp:
            break

        # Any corpse still fading/despawning? (status != 0 and hp < 0)
        corpse_active = any(e.status != 0 and e.hp < 0 for e in snap.foes)
        if snap.camera_x > last_cam or abs(snap.px - last_px) > 1:
            if snap.camera_x > last_cam:
                last_cam = snap.camera_x
            last_px = snap.px
            stall_frames = 0
        else:
            stall_frames += 1

        # If stuck at right edge for >70f with no corpses, try stepping left briefly
        # (triggers certain wave spawns or door/wall alignments), else mark truly stuck
        if stall_frames > 160 and not corpse_active:
            truly_stuck = True
            break

        local_y = snap.py - (snap.py // 256) * 256
        if 70 <= stall_frames < 105 and (snap.px - snap.camera_x) > 160:
            act = L
        elif local_y < 42:
            act = RU
        elif local_y > 74:
            act = RD
        else:
            act = R

        # If hurt and standing near an active barrel/food object, tap Y to break/eat
        if snap.p_hp < 65 and (f % 14 == 0):
            for base in OBJ_BASES:
                if env.wram[base] in (0x01, 0x03):
                    ox = int(env.wram[base + OFF_X]) | (int(env.wram[base + OFF_X + 1]) << 8)
                    oy = int(env.wram[base + OFF_Y]) | (int(env.wram[base + OFF_Y + 1]) << 8)
                    if abs(ox - snap.px) < 44 and abs(oy - snap.py) < 18:
                        act = Y
                        break

        env.step(act)
        rows.append(act)

    arr = np.asarray(rows, dtype=np.int8) if rows else np.zeros((0, 12), dtype=np.int8)
    return arr, truly_stuck


def _advance_non_gameplay(env, max_frames: int = 900) -> tuple[np.ndarray, bool]:
    """Step through cutscenes, area/round clears, stage intros, or Continue screen.

    Presses START only on the built-in Continue / character-select screens
    (``gs in (0x12, 0x14)``), never during ending/credits.
    """
    idle = _btn()
    start = _btn("START")
    rows: list[np.ndarray] = []
    for f in range(max_frames):
        snap = read_snap(env.wram)
        if snap.game_status in (0x06, 0x0E) and snap.p_status == 0x03 and snap.p_hp > 0:
            break
        # Built-in Continue screen (0x12) & post-continue char select (0x14)
        if snap.game_status in (0x12, 0x14):
            act = start if (f % 30 < 4) else idle
        else:
            act = idle
        env.step(act)
        rows.append(act)
        if snap.rounds_cleared >= 7 and snap.game_status not in (0x12, 0x14) and f >= 300:
            break
    arr = np.asarray(rows, dtype=np.int8) if rows else np.zeros((0, 12), dtype=np.int8)
    return arr, False


def solve(
    *,
    jobs: int = 4,
    target_rounds_cleared: int = 6,
    max_total_frames: int = 90000,
    resume_npz: Path | None = None,
    checkpoint_dir: Path | None = None,
    width: int = 10,
    horizon: int = 10,
    commit_layers: int = 4,
    chunk: int = 12,
) -> Path:
    t_start = time.monotonic()
    jobs = min(max(1, jobs), 4)
    rom_path = GAME_DIR / "roms" / "Final Fight.smc"
    ckpt_dir = checkpoint_dir or (RECORDINGS_DIR / "checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    cold_state = capture_cold_state()
    env = make_fast_env(rom_path, skip_dsp=False)
    factory = SnesFastFactory(rom_path, skip_dsp=False)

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
            f"R{snap.round_id}({ROUND_NAMES.get(snap.round_id, '?')}) A{snap.area} "
            f"rc={snap.rounds_cleared} cam={snap.camera_x} hp={snap.p_hp} lives={snap.lives}",
            flush=True,
        )
    else:
        boot_tape, post_boot_state, snap = build_cold_boot_easy_tape(rom_path, cold_state)
        env.em.set_state(post_boot_state)
        tape_chunks = [boot_tape]
        print(
            f"[boot] cold->Stage1 Easy frames={len(boot_tape)} "
            f"R{snap.round_id} A{snap.area} hp={snap.p_hp} lives={snap.lives} cam={snap.camera_x}",
            flush=True,
        )
        save_checkpoint(ckpt_dir, "boot_stage1", boot_tape, snap, elapsed_s=time.monotonic() - t_start)

    total_frames = sum(len(c) for c in tape_chunks)
    last_ckpt_frames = total_frames
    last_round = snap.round_id
    last_area = snap.area
    last_rc = snap.rounds_cleared
    stall_iters = 0
    iter_idx = 0

    try:
        while total_frames < max_total_frames:
            iter_idx += 1
            snap = read_snap(env.wram)

            # Check if round/area changed -> save milestone checkpoint!
            if (snap.round_id, snap.area, snap.rounds_cleared) != (last_round, last_area, last_rc):
                full_tape = np.concatenate(tape_chunks, axis=0)
                tag = f"r{snap.round_id}_a{snap.area}_rc{snap.rounds_cleared}"
                save_checkpoint(ckpt_dir, tag, full_tape, snap, elapsed_s=time.monotonic() - t_start)
                save_checkpoint(ckpt_dir, "latest", full_tape, snap, elapsed_s=time.monotonic() - t_start)
                print(
                    f"[TRANSITION] {ROUND_NAMES.get(last_round, last_round)} A{last_area} rc={last_rc} -> "
                    f"{ROUND_NAMES.get(snap.round_id, snap.round_id)} A{snap.area} rc={snap.rounds_cleared} "
                    f"gs=0x{snap.game_status:02x} frames={len(full_tape)} hp={snap.p_hp} lives={snap.lives} "
                    f"wall={time.monotonic() - t_start:.1f}s",
                    flush=True,
                )
                last_round, last_area, last_rc = snap.round_id, snap.area, snap.rounds_cleared
                last_ckpt_frames = total_frames
                stall_iters = 0

            # Stop condition: target rounds cleared reached (and we waited out clear-round cutscene if needed)
            if snap.rounds_cleared >= target_rounds_cleared:
                print(f"[DONE] Reached target rounds_cleared={snap.rounds_cleared} at frame {total_frames}!", flush=True)
                break

            # Ending detection: Up Town (round 5) boss dead or clear round!
            if snap.round_id == 5 and (snap.boss_dead == 1 or snap.game_status == 0x0A):
                print(f"[BELGER DEFEATED!] frame={total_frames} gs=0x{snap.game_status:02x}!", flush=True)
                full_tape = np.concatenate(tape_chunks, axis=0)
                save_checkpoint(ckpt_dir, "belger_defeated", full_tape, snap, elapsed_s=time.monotonic() - t_start)
                break

            # 1. Handle non-gameplay / cutscenes / stage clear / transitions / Continue
            if snap.game_status not in (0x06, 0x0E) or snap.p_status != 0x03 or snap.p_hp <= 0:
                if snap.player_dead and snap.game_status == 0x00:
                    print(f"[DEAD] True Game Over (no continues left) at frame {total_frames}!", flush=True)
                    break
                arr, _ = _advance_non_gameplay(env, max_frames=600)
                if len(arr) > 0:
                    tape_chunks.append(arr)
                    total_frames += len(arr)
                    snap2 = read_snap(env.wram)
                    print(
                        f"[cutscene] +{len(arr)}f -> total={total_frames} gs=0x{snap2.game_status:02x} "
                        f"R{snap2.round_id} A{snap2.area} rc={snap2.rounds_cleared} cam={snap2.camera_x} "
                        f"hp={snap2.p_hp} lives={snap2.lives}",
                        flush=True,
                    )
                    # Detect stuck cutscene (e.g., ending credits or title loop)
                    if snap2.game_status == snap.game_status and len(arr) >= 600:
                        print(f"[cutscene-long] stayed in gs=0x{snap2.game_status:02x} for 600f", flush=True)
                        if snap2.round_id == 5 or snap2.rounds_cleared >= 7:
                            break
                continue

            # 2. Fast walk when no living foes and in normal gameplay (0x06)
            if snap.game_status == 0x06 and len(snap.living_foes) == 0 and stall_iters == 0:
                walk_arr, truly_stuck = _walk_segment(env, max_frames=360)
                if len(walk_arr) > 0:
                    tape_chunks.append(walk_arr)
                    total_frames += len(walk_arr)
                    snap_after = read_snap(env.wram)
                    print(
                        f"[walk] +{len(walk_arr)}f total={total_frames} R{snap_after.round_id} A{snap_after.area} "
                        f"cam={snap.camera_x}->{snap_after.camera_x} p=({snap_after.px},{snap_after.py}) "
                        f"foes={len(snap_after.living_foes)} hp={snap_after.p_hp} L{snap_after.lives} stuck={truly_stuck}",
                        flush=True,
                    )
                    if not truly_stuck:
                        continue
                    stall_iters += 1

            # 3. Hybrid Fast Tactical Race + Surgical Beam Fallback!
            cur_state = env.em.get_state()
            is_bonus = snap.game_status == 0x0E
            has_boss = snap.boss is not None
            goal_mode = "bonus" if is_bonus else ("boss" if has_boss else ("wave" if snap.living_foes else "advance"))

            ctx = {
                "start_round": snap.round_id,
                "start_area": snap.area,
                "start_rounds_cleared": snap.rounds_cleared,
                "start_cam": snap.camera_x,
                "start_lives": snap.lives,
                "start_hp": snap.p_hp,
                "start_foe_hp": snap.total_foe_hp,
                "start_foe_count": len(snap.living_foes),
                "start_slot_hp": tuple(f.eff_hp for f in snap.foes),
                "had_boss": has_boss,
                "goal_mode": goal_mode,
            }

            # Stage A: Race 16 diverse beat-'em-up tactics in parallel (~0.5-0.8s!)
            tres = race_tactics(
                cur_state,
                factory,
                ctx,
                rollout_frames=144,
                jobs=jobs,
            )

            need_beam = (
                not tres.found
                and (
                    tres.dead
                    or tres.hp_diff <= -16
                    or (tres.dmg_dealt <= 0 and stall_iters >= 1)
                    or (stall_iters >= 2)
                )
            )

            if not need_beam and len(tres.actions) > 0:
                if tres.found:
                    step_arr = tres.actions
                else:
                    step_arr = tres.actions[: min(len(tres.actions), 60)]
                mode_tag = f"tac:{tres.name[:11]}"
                used_score = tres.score
                used_found = tres.found
                used_dt = tres.elapsed_s
            else:
                # Stage B: Surgical chord beam search fallback for tight spots / bosses!
                b_width = width + (2 if has_boss else 0)
                b_horizon = horizon + (1 if has_boss else 0)
                bres = ff_beam_search(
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
                    step_arr = bres.actions if bres.found else bres.actions[: min(len(bres.actions), commit_layers * chunk)]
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

            # Replay committed actions in main env to stay 100% exact
            for i in range(len(step_arr)):
                env.step(step_arr[i])
            tape_chunks.append(step_arr)
            total_frames += len(step_arr)

            snap2 = read_snap(env.wram)
            made_progress = (
                snap2.total_foe_hp < snap.total_foe_hp
                or len(snap2.living_foes) < len(snap.living_foes)
                or snap2.camera_x > snap.camera_x + 4
                or snap2.round_id != snap.round_id
                or snap2.area != snap.area
                or snap2.rounds_cleared > snap.rounds_cleared
                or snap2.game_status != snap.game_status
            )
            stall_iters = 0 if made_progress else (stall_iters + 1)

            foe_str = ",".join(
                f"{'B' if f.is_boss else f.slot}:{f.hp}" for f in snap2.living_foes
            ) or "none"
            print(
                f"[{mode_tag:15s}] +{len(step_arr):3d}f total={total_frames:5d} "
                f"R{snap2.round_id}({ROUND_NAMES.get(snap2.round_id, '?')[:4]}) A{snap2.area} "
                f"cam={snap2.camera_x:4d} p=({snap2.px:4d},{snap2.py:2d}) hp={snap2.p_hp:2d} L{snap2.lives} "
                f"foes=[{foe_str}] score={used_score:.0f} found={used_found} dt={used_dt:.2f}s",
                flush=True,
            )

            # Periodic checkpoint every 500 frames
            if total_frames - last_ckpt_frames >= 500:
                full_tape = np.concatenate(tape_chunks, axis=0)
                save_checkpoint(ckpt_dir, "latest", full_tape, snap2, elapsed_s=time.monotonic() - t_start)
                last_ckpt_frames = total_frames
    finally:
        shutdown_pools()

    full_tape = np.concatenate(tape_chunks, axis=0)
    final_snap = read_snap(env.wram)
    final_path = save_checkpoint(ckpt_dir, "latest", full_tape, final_snap, elapsed_s=time.monotonic() - t_start)
    print(
        f"[FINISH] saved {final_path} total_frames={len(full_tape)} "
        f"R{final_snap.round_id} A{final_snap.area} rc={final_snap.rounds_cleared} "
        f"hp={final_snap.p_hp} lives={final_snap.lives} wall={time.monotonic() - t_start:.1f}s",
        flush=True,
    )
    return final_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--target-rounds-cleared", type=int, default=6)
    parser.add_argument("--max-frames", type=int, default=90000)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--width", type=int, default=10)
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--commit", type=int, default=4)
    parser.add_argument("--chunk", type=int, default=12)
    args = parser.parse_args()
    solve(
        jobs=args.jobs,
        target_rounds_cleared=args.target_rounds_cleared,
        max_total_frames=args.max_frames,
        resume_npz=args.resume,
        width=args.width,
        horizon=args.horizon,
        commit_layers=args.commit,
        chunk=args.chunk,
    )


if __name__ == "__main__":
    main()
