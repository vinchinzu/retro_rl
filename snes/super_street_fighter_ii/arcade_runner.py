"""Clean cold power-on arcade ladder solver & recorder for Super Street Fighter II (SNES).

Searches round-by-round from the real predecessor state using parallel 4-worker
``retro_harness.fastcore`` + ``/dev/shm`` ``StateSlots`` beam search (pure controller
inputs, zero RAM writes, zero state loads during replay).

Replays the complete stitched tape from cold power-on (``retro.State.NONE``) in
``stable-retro`` to verify bit-exact parity and render the MP4 + manifest + tape.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("PYGLET_HEADLESS", "1")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

GAME_DIR = Path(__file__).resolve().parent
REPO_ROOT = GAME_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(GAME_DIR.parent) not in sys.path:
    sys.path.insert(0, str(GAME_DIR.parent))

from retro_harness.fastcore import StateSlots, make_fast_env
from retro_harness.fastcore.pool import SearchContext, get_pool, make_state_slots, worker_ctx, worker_env
from retro_harness.search import SnesFastFactory, chord, chord_cycle, expand_chords, replay_and_record

from super_street_fighter_ii.ram import (
    MAX_HEALTH,
    WRAM_BATTLE,
    WRAM_P1_HEALTH,
    WRAM_P1_X,
    WRAM_P2_HEALTH,
    WRAM_P2_X,
    WRAM_ROUND_NUM,
    WRAM_ROUND_OVER,
    WRAM_TIMER,
    clamp_hp,
    parse_wram,
)

GAME_ID = "SuperStreetFighterII-Snes"
ROM_PATH = REPO_ROOT / "roms" / "Super Street Fighter II - The New Challengers.smc"
RECORDINGS_DIR = GAME_DIR / "recordings"
CHECKPOINT_DIR = RECORDINGS_DIR / "checkpoints"

# Ryu combat macro palette (SNES SSF2 default controls: Y=LP, X=MP, l=HP, B=LK, A=MK, r=HK)
RYU_CHORDS: tuple[str, ...] = (
    "-",
    "R",
    "L",
    "D+L",
    "D+R",
    "D+r",  # Sweep (crouching HK)
    "D+l",  # Crouching HP anti-air
    "r",    # Standing HK
    "l",    # Standing HP
    "A",    # Standing MK
    "X",    # Standing MP
    "U+R+r",  # Jump-in right HK
    "U+L+r",  # Jump-in left HK
    "R+l",    # Forward throw / close HP
    "L+l",    # Back throw / close HP
    "D/D/D+R/D+R/R/R+l/R+l/-",  # Hadouken right
    "D/D/D+L/D+L/L/L+l/L+l/-",  # Hadouken left
    "R/R/D/D/D+R/D+R+l/D+R+l/-",  # Shoryuken right
    "L/L/D/D/D+L/D+L+l/D+L+l/-",  # Shoryuken left
)


def _build_worker_ctx(payload: dict[str, Any]) -> dict[str, Any]:
    slots = StateSlots(
        payload["slots_path"],
        payload["slot_size"],
        payload["slot_count"],
        create=False,
        seed_size=payload["seed_size"],
    )
    cycles = [chord_cycle(c, system="snes") for c in payload["chords"]]
    return {
        "slots": slots,
        "cycles": cycles,
        "chunk": int(payload["chunk"]),
        "battle": int(payload["battle"]),
        "start_round": int(payload["start_round"]),
    }


def _eval_round_wram(wram: memoryview, frame: int, battle: int, start_round: int) -> tuple[float, tuple[int, int, int], bool, bool]:
    p1_raw = int(wram[WRAM_P1_HEALTH])
    p2_raw = int(wram[WRAM_P2_HEALTH])
    p1_hp = clamp_hp(p1_raw)
    p2_hp = clamp_hp(p2_raw)
    timer = int(wram[WRAM_TIMER])
    p1_x = int(wram[WRAM_P1_X]) | (int(wram[WRAM_P1_X + 1]) << 8)
    p2_x = int(wram[WRAM_P2_X]) | (int(wram[WRAM_P2_X + 1]) << 8)
    dist = abs(p1_x - p2_x)

    # Dead if P1 KO'd or time ran out while losing/tied
    if p1_hp == 0:
        return (-1e6, (0, 0, 0), False, True)
    if timer == 0 and p1_hp <= p2_hp:
        return (-1e6, (0, 0, 0), False, True)

    # Done on true P2 KO (raw health underflow 0xFF or round-over flag while P2==0) or winning time-over
    round_over = int(wram[WRAM_ROUND_OVER])
    done = (p2_raw == 0xFF) or (p2_hp == 0 and round_over != 0) or (timer == 0 and p1_hp > p2_hp)
    p2_dmg = MAX_HEALTH - p2_hp
    p1_dmg = MAX_HEALTH - p1_hp
    score = p2_dmg * 12.0 - p1_dmg * 8.0 - dist * 0.04 - frame * 0.01
    if p2_hp == 0 and not done:
        score += 200.0
    if done:
        score += 10000.0 + p1_hp * 2.0 - frame * 0.5
    bucket = (p2_hp // 12, p1_hp // 16, p1_x // 48)
    return (score, bucket, done, False)


def _beam_worker(task: tuple[int, int, int, int, tuple[int, str]]) -> list[tuple[int, int, float, Any, bool, bool, int]]:
    parent_idx, src_slot, dst_base, start_frame, ctx_info = task
    env = worker_env()
    ctx = worker_ctx(ctx_info[0], ctx_info[1], _build_worker_ctx)
    slots: StateSlots = ctx["slots"]
    cycles: list[np.ndarray] = ctx["cycles"]
    chunk: int = ctx["chunk"]
    battle: int = ctx["battle"]
    start_round: int = ctx["start_round"]
    em = env.em
    wram = env.wram

    out: list[tuple[int, int, float, Any, bool, bool, int]] = []
    for c_idx, cyc in enumerate(cycles):
        slots.load(env, src_slot)
        clen = len(cyc)
        ran = 0
        done = False
        dead = False
        score = float("-inf")
        bucket: Any = None
        # Check every 2 frames for fast KO / death termination
        while ran < chunk:
            step_n = min(2, chunk - ran)
            if clen == 1:
                em.set_button_mask(cyc[0])
                for _ in range(step_n):
                    em.step()
            else:
                for j in range(step_n):
                    em.set_button_mask(cyc[(ran + j) % clen])
                    em.step()
            ran += step_n
            score, bucket, done, dead = _eval_round_wram(wram, start_frame + ran, battle, start_round)
            if done or dead:
                break
        if not dead:
            slots.save(env, dst_base + c_idx)
        out.append((parent_idx, c_idx, float(score), bucket, bool(done), bool(dead), ran))
    return out


def search_round(
    start_state: bytes,
    factory: SnesFastFactory,
    *,
    battle: int,
    start_round: int,
    chords: tuple[str, ...] = RYU_CHORDS,
    chunk: int = 10,
    width: int = 12,
    max_steps: int = 240,
    jobs: int = 4,
    max_per_bucket: int = 2,
) -> tuple[bool, np.ndarray, bytes | None, dict[str, Any]]:
    t0 = time.monotonic()
    n_chords = len(chords)
    pool, owned = get_pool(factory.pool_key(), max(1, min(4, int(jobs))), factory)
    max_children = max(width * n_chords, width)
    slots, root_slot = make_state_slots(start_state, max_children, pool=pool)
    frontier: list[tuple[int, tuple[int, ...], int, float]] = [(root_slot, (), 0, float("-inf"))]
    best_node = frontier[0]
    best_state: bytes | None = None
    found = False
    steps_run = 0

    payload = {
        "slots_path": slots.path,
        "slot_size": slots.size,
        "slot_count": slots.count,
        "seed_size": slots.seed_size,
        "chords": chords,
        "chunk": int(chunk),
        "battle": int(battle),
        "start_round": int(start_round),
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
                batches = pool.map(_beam_worker, tasks, chunksize=1)
                candidates: list[tuple[float, Any, int, tuple[int, ...], int, bool]] = []
                winner: tuple[float, int, tuple[int, ...], int] | None = None
                for batch in batches:
                    for parent_idx, c_idx, score, bucket, done, dead, ran in batch:
                        if dead:
                            continue
                        _, p_path, p_frames, _ = frontier[parent_idx]
                        child_slot = slots.slot(write_bank, parent_idx * n_chords + c_idx)
                        child_path = p_path + (c_idx,)
                        child_frames = p_frames + ran
                        if done:
                            if winner is None or score > winner[0]:
                                winner = (score, child_slot, child_path, child_frames)
                        candidates.append((score, bucket, child_slot, child_path, child_frames, done))

                if winner is not None:
                    w_score, w_slot, w_path, w_frames = winner
                    found = True
                    best_node = (w_slot, w_path, w_frames, w_score)
                    best_state = bytes(slots.mm[w_slot * slots.stride : w_slot * slots.stride + slots.size])
                    break

                if not candidates:
                    break

                candidates.sort(key=lambda item: item[0], reverse=True)
                next_frontier: list[tuple[int, tuple[int, ...], int, float]] = []
                bucket_counts: dict[Any, int] = {}
                for score, bucket, c_slot, c_path, c_frames, _ in candidates:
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
                    best_state = bytes(slots.mm[bslot * slots.stride : bslot * slots.stride + slots.size])

                if steps_run % 20 == 0:
                    print(
                        f"    [beam] step={steps_run}/{max_steps} best={best_node[3]:.1f} "
                        f"dt={time.monotonic() - t0:.1f}s",
                        flush=True,
                    )
    finally:
        slots.close()
        if owned:
            pool.close()
            pool.join()

    chosen_chords = tuple(chords[i] for i in best_node[1])
    actions = expand_chords(chosen_chords, chunk, system="snes")[: best_node[2]]
    info = {
        "found": found,
        "frames": int(len(actions)),
        "steps_run": steps_run,
        "best_score": float(best_node[3]),
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    return found, actions, best_state, info


def get_cold_boot_seed() -> bytes:
    """Capture exact post-reset state from stable-retro cold power-on."""
    import stable_retro as retro
    from retro_harness.env import add_custom_integrations, make_env

    add_custom_integrations(GAME_DIR)
    env = make_env(game=GAME_ID, state=retro.State.NONE, game_dir=GAME_DIR, render_mode=None)
    env.reset()
    s0 = env.em.get_state()
    env.close()
    return s0


def build_boot_to_fight1(fenv: Any) -> np.ndarray:
    """Cold power-on -> Super Battle (default 4-star Normal) -> Ryu -> Battle 1 active."""
    idle = chord("-")
    st = chord("ST")
    acts: list[np.ndarray] = []
    start_frames = {850, 851, 852, 980, 981, 982, 1100, 1101, 1102, 1280, 1281, 1282}
    for f in range(1, 3001):
        act = st if f in start_frames else idle
        fenv.step(act)
        acts.append(act)
        fs = parse_wram(fenv.wram)
        if fs.p1_hp == MAX_HEALTH and fs.p2_hp == MAX_HEALTH and fs.timer_bcd == 0x98 and fs.battle == 0:
            return np.stack(acts).astype(np.int8)
    raise RuntimeError("Failed to boot SSF2 to Battle 1 active fight")


def advance_to_next_round(fenv: Any, prev_battle: int, prev_round_num: int, *, max_frames: int = 5000) -> tuple[str, np.ndarray]:
    """Step after a KO until the next active round starts (handles Bonus Stages too!).

    Returns ``(status, actions)`` where status is ``"fight"`` or ``"timeout"``.
    """
    idle = chord("-")
    btn_a = chord("A")
    bonus_cycle = chord_cycle("r/r/r/R/R/l/l/l/L/L/-/-")
    acts: list[np.ndarray] = []
    saw_not_active = False
    in_bonus = False
    ready_streak = 0

    for f in range(1, max_frames + 1):
        fs = parse_wram(fenv.wram)
        # Detect bonus stage (timer <= 0x40 and p2_hp != 176 while p1_hp == 176)
        if f > 200 and 0 < fs.timer_bcd <= 0x40 and fs.p1_hp == MAX_HEALTH and fs.p2_hp != MAX_HEALTH:
            if not in_bonus:
                in_bonus = True
                print(f"    [transition] Bonus stage detected at +{f}f (battle={fs.battle}, timer={fs.timer_bcd:02x})", flush=True)
            act = bonus_cycle[f % len(bonus_cycle)]
        else:
            # Mash A periodically to skip score tally / win quotes cleanly without pausing
            act = btn_a if (f > 60 and (f % 16) in (0, 1) and ready_streak == 0) else idle

        fenv.step(act)
        acts.append(act)
        fs = parse_wram(fenv.wram)

        if fs.timer_bcd not in (0x99, 0x98) or fs.p2_hp != MAX_HEALTH:
            saw_not_active = True

        if saw_not_active and f > 60 and fs.p1_hp == MAX_HEALTH and fs.p2_hp == MAX_HEALTH and fs.timer_bcd == 0x99:
            ready_streak += 1
        else:
            ready_streak = 0

        if saw_not_active and f > 60 and (
            ready_streak >= 220
            or (fs.timer_bcd == 0x98 and fs.p1_hp > 100 and fs.p2_hp > 100)
        ):
            return "fight", np.stack(acts).astype(np.int8)

    return "timeout", np.stack(acts).astype(np.int8)


def solve_full_ladder(
    *,
    jobs: int = 4,
    width: int = 12,
    chunk: int = 10,
    max_battles: int = 12,
    ending_frames: int = 9600,
    resume: bool = True,
) -> Path:
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
    s0 = get_cold_boot_seed()
    fenv = make_fast_env(ROM_PATH, skip_dsp=True)
    factory = SnesFastFactory(ROM_PATH, skip_dsp=True)

    fenv.em.set_state(s0)
    all_actions: list[np.ndarray] = []
    match_log: list[dict[str, Any]] = []
    start_battle_idx = 0

    ckpt_tape = CHECKPOINT_DIR / "ssf2_latest_actions.npy"
    ckpt_meta = CHECKPOINT_DIR / "ssf2_latest_meta.json"
    if resume and ckpt_tape.exists() and ckpt_meta.exists():
        meta = json.loads(ckpt_meta.read_text(encoding="utf-8"))
        saved_acts = np.load(ckpt_tape)
        print(f"[resume] Replaying {len(saved_acts)} frames from checkpoint ({meta['battles_cleared']} battles cleared)...", flush=True)
        for row in saved_acts:
            fenv.step(row)
        all_actions.append(saved_acts)
        match_log = list(meta.get("matches", []))
        start_battle_idx = int(meta["battles_cleared"])
    else:
        boot_acts = build_boot_to_fight1(fenv)
        all_actions.append(boot_acts)
        fs = parse_wram(fenv.wram)
        print(f"[boot] Reached Battle 1 in {len(boot_acts)} frames (difficulty={fs.difficulty + 1} stars, battle={fs.battle})", flush=True)

    for b_idx in range(start_battle_idx, max_battles):
        b_t0 = time.monotonic()
        fs_start = parse_wram(fenv.wram)
        print(f"\n=== BATTLE {b_idx + 1}/{max_battles} (RAM battle={fs_start.battle}, round_num={fs_start.round_num}) ===", flush=True)
        rounds_won = 0
        battle_rounds_info: list[dict[str, Any]] = []

        while rounds_won < 2:
            fs_r = parse_wram(fenv.wram)
            r_state = fenv.em.get_state()
            # Try progressively wider beam on harder bosses if needed
            found = False
            r_acts = np.zeros((0, 12), dtype=np.int8)
            r_info: dict[str, Any] = {}
            for attempt_w, attempt_steps in [(width, 220), (max(width + 8, 20), 320), (28, 420)]:
                found, r_acts, _, r_info = search_round(
                    r_state,
                    factory,
                    battle=fs_r.battle,
                    start_round=fs_r.round_num,
                    chunk=chunk,
                    width=attempt_w,
                    max_steps=attempt_steps,
                    jobs=jobs,
                )
                if found:
                    break
                print(f"  [retry] Battle {b_idx+1} R{rounds_won+1} retrying with width={attempt_w}...", flush=True)

            if not found:
                print(f"[STOP] Failed to KO in Battle {b_idx + 1} Round {rounds_won + 1}", flush=True)
                break

            # Step the exact winning actions in master fenv to keep bit-exact state
            for row in r_acts:
                fenv.step(row)
            all_actions.append(r_acts)
            fs_end = parse_wram(fenv.wram)
            rounds_won += 1
            r_info["p1_hp_end"] = fs_end.p1_hp
            r_info["p2_hp_end"] = fs_end.p2_hp
            r_info["timer_bcd_end"] = fs_end.timer_bcd
            battle_rounds_info.append(r_info)
            print(
                f"  [WIN] Battle {b_idx+1} Round {rounds_won}: {r_info['frames']}f "
                f"p1_hp={fs_end.p1_hp} p2_hp={fs_end.p2_hp} ({r_info['elapsed_s']}s)",
                flush=True,
            )

            # Transition to next round or next battle (unless we just beat Battle 12 Round 2!)
            if b_idx == max_battles - 1 and rounds_won == 2:
                print(f"  [VICTORY!] Defeated M. Bison (Battle {max_battles})! Capturing ending & credits ({ending_frames}f)...", flush=True)
                idle = chord("-")
                end_acts = np.repeat(idle[None, :], ending_frames, axis=0).astype(np.int8)
                for row in end_acts:
                    fenv.step(row)
                all_actions.append(end_acts)
                break

            status, trans_acts = advance_to_next_round(fenv, fs_r.battle, fs_r.round_num)
            all_actions.append(trans_acts)
            if status != "fight":
                print(f"  [WARN] Transition after Battle {b_idx+1} R{rounds_won} timed out ({len(trans_acts)}f)!", flush=True)
                break

        if rounds_won < 2:
            break

        total_arr = np.concatenate(all_actions, axis=0)
        wram_sha = hashlib.sha256(bytes(fenv.wram)).hexdigest()[:16]
        match_log.append(
            {
                "battle": b_idx + 1,
                "rounds": battle_rounds_info,
                "total_frames_after": int(len(total_arr)),
                "wram_sha16": wram_sha,
                "elapsed_s": round(time.monotonic() - b_t0, 2),
            }
        )
        np.save(ckpt_tape, total_arr)
        ckpt_meta.write_text(
            json.dumps(
                {
                    "game": GAME_ID,
                    "battles_cleared": len(match_log),
                    "total_frames": int(len(total_arr)),
                    "matches": match_log,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(
            f"[checkpoint] Saved {len(match_log)}/{max_battles} battles, "
            f"total_frames={len(total_arr)}, wram_sha={wram_sha}",
            flush=True,
        )

    return ckpt_tape


def replay_clean_video(
    tape_path: Path,
    *,
    out_stem: str = "ssf2_arcade_ryu_4star_clean",
    scale: int = 2,
    snap_every: int = 0,
) -> dict[str, Any]:
    """Replay stitched tape from COLD POWER-ON (retro.State.NONE) in stable-retro and render MP4."""
    import stable_retro as retro
    from retro_harness.env import add_custom_integrations, make_env
    from retro_harness.video import FrameVideoWriter

    actions = np.load(tape_path) if tape_path.suffix == ".npy" else np.load(tape_path)["actions"]
    arr = np.asarray(actions, dtype=np.int8)
    add_custom_integrations(GAME_DIR)
    env = make_env(game=GAME_ID, state=retro.State.NONE, game_dir=GAME_DIR, render_mode=None)

    ckpt_meta_path = CHECKPOINT_DIR / "ssf2_latest_meta.json"
    extra: dict[str, Any] = {
        "game": GAME_ID,
        "character": "Ryu",
        "difficulty": "4-star (default Normal)",
        "continues_used": 0,
        "intervention_class": "clean",
    }
    expected_checks: dict[int, str] = {}
    if ckpt_meta_path.exists():
        cmeta = json.loads(ckpt_meta_path.read_text(encoding="utf-8"))
        extra["battles_cleared"] = cmeta.get("battles_cleared", 0)
        extra["matches"] = cmeta.get("matches", [])
        for m in extra["matches"]:
            tf = int(m.get("total_frames_after", 0))
            if 0 < tf <= len(arr) and m.get("wram_sha16"):
                expected_checks[tf] = str(m["wram_sha16"])

    out_mp4 = RECORDINGS_DIR / f"{out_stem}.mp4"
    out_json = RECORDINGS_DIR / f"{out_stem}.json"
    out_npz = RECORDINGS_DIR / f"{out_stem}.npz"
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    obs, _ = env.reset()
    h, w = obs.shape[:2]
    audio_rate = int(env.em.get_audio_rate()) if hasattr(env.em, "get_audio_rate") else None
    parity_checks = 0
    parity_desyncs = 0

    print(f"[replay] Replaying {len(arr)} frames from retro.State.NONE -> {out_mp4} (audio_rate={audio_rate})...", flush=True)
    with FrameVideoWriter(
        out_mp4,
        width=w,
        height=h,
        fps=60,
        scale=scale,
        preset="veryfast",
        footer=True,
        audio_rate=audio_rate,
    ) as writer:
        for i in range(len(arr)):
            obs, _, _, _, _ = env.step(arr[i])
            pcm = env.em.get_audio() if audio_rate else None
            writer.write(obs, audio=pcm, action=arr[i])
            fnum = i + 1
            if fnum in expected_checks:
                env.data.update_ram()
                got_sha = hashlib.sha256(bytes(env.data.memory.blocks[0x7E0000])).hexdigest()[:16]
                parity_checks += 1
                if got_sha != expected_checks[fnum]:
                    parity_desyncs += 1

    env.data.update_ram()
    final_sha = hashlib.sha256(bytes(env.data.memory.blocks[0x7E0000])).hexdigest()[:16]
    env.close()

    np.savez_compressed(out_npz, actions=arr)
    sha = hashlib.sha256(arr.tobytes()).hexdigest()
    meta: dict[str, Any] = {
        "video": str(out_mp4.relative_to(REPO_ROOT)),
        "tape_npz": str(out_npz.relative_to(REPO_ROOT)),
        "frames": int(len(arr)),
        "duration_s": round(len(arr) / 60.0, 3),
        "tape_sha256": sha,
        "power_on": True,
        "state_loads": 0,
        "ram_writes": 0,
        "wram_parity_checks": parity_checks,
        "wram_parity_desyncs": parity_desyncs,
        "final_wram_sha16": final_sha,
    }
    meta.update(extra)
    out_json.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(
        f"[replay] DONE! mp4={out_mp4} frames={meta['frames']} duration={meta['duration_s']}s "
        f"parity={parity_checks - parity_desyncs}/{parity_checks} final_wram_sha={final_sha}",
        flush=True,
    )
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description="SSF2 SNES Clean Arcade Ladder Solver & Recorder")
    ap.add_argument("--solve", action="store_true", help="Solve the arcade ladder from cold power-on")
    ap.add_argument("--replay", action="store_true", help="Replay stitched tape from retro.State.NONE and render MP4")
    ap.add_argument("--jobs", type=int, default=4, help="Worker pool size (capped at 4)")
    ap.add_argument("--width", type=int, default=12, help="Beam width")
    ap.add_argument("--chunk", type=int, default=10, help="Frames per beam step")
    ap.add_argument("--max-battles", type=int, default=12, help="Number of battles to clear (12 = full ladder)")
    ap.add_argument("--ending-frames", type=int, default=9600, help="Idle frames to capture ending & credits")
    ap.add_argument("--no-resume", action="store_true", help="Start fresh instead of resuming checkpoint")
    ap.add_argument("--out-stem", default="ssf2_arcade_ryu_4star_clean", help="Output recording stem")
    args = ap.parse_args()

    tape_path = CHECKPOINT_DIR / "ssf2_latest_actions.npy"
    if args.solve:
        tape_path = solve_full_ladder(
            jobs=min(4, args.jobs),
            width=args.width,
            chunk=args.chunk,
            max_battles=args.max_battles,
            ending_frames=args.ending_frames,
            resume=not args.no_resume,
        )
    if args.replay:
        replay_clean_video(tape_path, out_stem=args.out_stem)


if __name__ == "__main__":
    main()
