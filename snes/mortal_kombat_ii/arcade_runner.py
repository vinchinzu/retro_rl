"""Clean cold power-on arcade ladder solver & recorder for Mortal Kombat II (SNES).

Boot sequence (100% Clean, pure controller inputs):
  Cold power-on (retro.State.NONE) -> Title -> OPTIONS -> Difficulty: VERY EASY
  (Handicap 0/0) -> Title -> Choose Fighter: Liu Kang -> Full Tower (Match 1..N
  through Shang Tsung, Kintaro, Shao Kahn -> Ending & Staff Credits).

Uses ``fastcore`` with ``skip_dsp=False`` (verified 0 WRAM diffs vs ``stable-retro``),
``/dev/shm`` ``StateSlots``, C++ ``em.run_cycle()``, and ``jobs <= 4``.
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
from retro_harness.search import SnesFastFactory, chord, chord_cycle, expand_chords

from mortal_kombat_ii.ram import (
    MAX_HEALTH,
    WRAM_P1_HEALTH,
    WRAM_P1_ROUNDS,
    WRAM_P1_SPRITE_X,
    WRAM_P2_HEALTH,
    WRAM_P2_ROUNDS,
    parse_wram,
)

GAME_ID = "MortalKombatII-Snes"
ROM_PATH = REPO_ROOT / "roms" / "Mortal Kombat II.smc"
RECORDINGS_DIR = GAME_DIR / "recordings"
CHECKPOINT_DIR = RECORDINGS_DIR / "checkpoints"

_BITS = 1 << np.arange(12, dtype=np.uint16)

# MK2 SNES default controls: Y=HP, B=LP, X=HK, A=LK, r/l=Block
LIU_KANG_CHORDS: tuple[str, ...] = (
    "-",
    "R",
    "L",
    "r",       # Standing block
    "D+r",     # Crouch block
    "D+Y",     # Uppercut (high damage + anti-air)
    "L+A",     # Sweep (facing right)
    "R+A",     # Sweep (facing left)
    "X",       # Standing High Kick
    "Y",       # Standing High Punch / close throw
    "U+R+X",   # Jump Kick right
    "U+L+X",   # Jump Kick left
    "R/R/-/R/R/Y/Y/Y/-/-/-/-",  # High Fireball right
    "L/L/-/L/L/Y/Y/Y/-/-/-/-",  # High Fireball left
    "R/R/-/R/R/X/X/X/-/-/-/-",  # Flying Kick right
    "L/L/-/L/L/X/X/X/-/-/-/-",  # Flying Kick left
)


def _cycle_to_u16(cyc: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray((cyc.astype(np.uint16) * _BITS[None, :]).sum(axis=1), dtype=np.uint16)


def _build_worker_ctx(payload: dict[str, Any]) -> dict[str, Any]:
    slots = StateSlots(
        payload["slots_path"],
        payload["slot_size"],
        payload["slot_count"],
        create=False,
        seed_size=payload["seed_size"],
    )
    mask_cycles = [_cycle_to_u16(chord_cycle(c, system="snes")) for c in payload["chords"]]
    return {
        "slots": slots,
        "mask_cycles": mask_cycles,
        "chunk": int(payload["chunk"]),
        "start_p1_rounds": int(payload["start_p1_rounds"]),
        "start_p2_rounds": int(payload["start_p2_rounds"]),
    }


def _eval_round_wram(
    wram: memoryview, frame: int, start_p1_rounds: int, start_p2_rounds: int
) -> tuple[float, tuple[int, int, int], bool, bool]:
    p1_raw = int(wram[WRAM_P1_HEALTH])
    p2_raw = int(wram[WRAM_P2_HEALTH])
    p1_hp = 0 if p1_raw > MAX_HEALTH else p1_raw
    p2_hp = 0 if p2_raw > MAX_HEALTH else p2_raw
    p1_r = int(wram[WRAM_P1_ROUNDS])
    p2_r = int(wram[WRAM_P2_ROUNDS])
    sx = int(wram[WRAM_P1_SPRITE_X])

    if p1_hp == 0 or p2_r > start_p2_rounds:
        return (-1e6, (0, 0, 0), False, True)

    done = (p2_hp == 0) or (p1_r > start_p1_rounds)
    p2_dmg = MAX_HEALTH - p2_hp
    p1_dmg = MAX_HEALTH - p1_hp
    score = p2_dmg * 12.0 - p1_dmg * 8.0 - frame * 0.02
    if done:
        score += 10000.0 + p1_hp * 2.0 - frame * 0.5
    bucket = (p2_hp // 10, p1_hp // 14, sx // 32)
    return (score, bucket, done, False)


def _beam_worker(task: tuple[int, int, int, int, tuple[int, str]]) -> list[tuple[int, int, float, Any, bool, bool, int]]:
    parent_idx, src_slot, dst_base, start_frame, ctx_info = task
    env = worker_env()
    ctx = worker_ctx(ctx_info[0], ctx_info[1], _build_worker_ctx)
    slots: StateSlots = ctx["slots"]
    mask_cycles: list[np.ndarray] = ctx["mask_cycles"]
    chunk: int = ctx["chunk"]
    sp1r: int = ctx["start_p1_rounds"]
    sp2r: int = ctx["start_p2_rounds"]
    em = env.em
    wram = env.wram

    out: list[tuple[int, int, float, Any, bool, bool, int]] = []
    for c_idx, masks in enumerate(mask_cycles):
        slots.load(env, src_slot)
        em.run_cycle(masks.ctypes.data, len(masks), chunk)
        score, bucket, done, dead = _eval_round_wram(wram, start_frame + chunk, sp1r, sp2r)
        if not dead:
            slots.save(env, dst_base + c_idx)
        out.append((parent_idx, c_idx, float(score), bucket, bool(done), bool(dead), chunk))
    return out


def search_round(
    start_state: bytes,
    factory: SnesFastFactory,
    *,
    start_p1_rounds: int,
    start_p2_rounds: int,
    chords: tuple[str, ...] = LIU_KANG_CHORDS,
    chunk: int = 12,
    width: int = 10,
    max_steps: int = 200,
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
        "start_p1_rounds": int(start_p1_rounds),
        "start_p2_rounds": int(start_p2_rounds),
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


def build_boot_to_match1(fenv: Any) -> np.ndarray:
    """Cold power-on -> OPTIONS -> Very Easy (0) -> Liu Kang -> Match 1 active fight."""
    idle = chord("-")
    st = chord("ST")
    rt = chord("R")
    lt = chord("L")
    dn = chord("D")
    btn_b = chord("B")
    acts: list[np.ndarray] = []

    def push(act: np.ndarray, n: int) -> None:
        for _ in range(n):
            fenv.step(act)
            acts.append(act)

    # Skip intro logos to Title screen
    start_set = {540, 541, 542, 900, 901, 902, 1260, 1261, 1262, 1440, 1441, 1442}
    for f in range(1, 1560):
        act = st if f in start_set else idle
        fenv.step(act)
        acts.append(act)

    # Title -> RIGHT (OPTIONS) -> START -> DOWN (Difficulty) -> LEFT x2 (VERY EASY) -> START (exit)
    push(rt, 6)
    push(idle, 50)
    push(st, 6)
    push(idle, 100)
    push(dn, 6)
    push(idle, 25)
    push(lt, 6)
    push(idle, 25)
    push(lt, 6)
    push(idle, 25)
    assert parse_wram(fenv.wram).difficulty == 0, f"Expected difficulty=0 (Very Easy), got {parse_wram(fenv.wram).difficulty}"
    push(st, 6)
    push(idle, 200)
    # Title START -> Choose Your Fighter -> B selects Liu Kang
    push(st, 6)
    push(idle, 120)
    push(btn_b, 6)
    push(idle, 60)

    # Advance through Battle Plan + VS screen to Match 1 (161/161 held for 60 consecutive frames!)
    ready_streak = 0
    for f in range(1, 2400):
        act = st if (ready_streak == 0 and f % 80 in (0, 1, 2, 3)) else idle
        fenv.step(act)
        acts.append(act)
        fs = parse_wram(fenv.wram)
        if fs.p1_hp == MAX_HEALTH and fs.p2_hp == MAX_HEALTH:
            ready_streak += 1
            if ready_streak >= 90:
                return np.stack(acts).astype(np.int8)
        else:
            ready_streak = 0
    raise RuntimeError("Failed to boot MK2 to Match 1 active fight")


def advance_to_next_round(fenv: Any, *, is_match_win: bool, max_frames: int = 2400) -> tuple[str, np.ndarray]:
    """Wait after a KO until the next active round starts (or detect post-Shao-Kahn ending).

    Uses pure idle (no START presses after a match win) so it never skips the ending/credits!
    """
    idle = chord("-")
    acts: list[np.ndarray] = []
    saw_zero = False
    min_wait = 320 if is_match_win else 100

    ready_streak = 0
    for f in range(1, max_frames + 1):
        fenv.step(idle)
        acts.append(idle)
        fs = parse_wram(fenv.wram)
        if fs.p2_hp == 0 or fs.p1_hp == 0:
            saw_zero = True
        if saw_zero and f >= min_wait and fs.p1_hp == MAX_HEALTH and fs.p2_hp == MAX_HEALTH:
            ready_streak += 1
            if ready_streak >= 90:
                return "fight", np.stack(acts).astype(np.int8)
        else:
            ready_streak = 0
    return "ending_or_timeout", np.stack(acts).astype(np.int8)


def solve_full_tower(
    *,
    jobs: int = 4,
    width: int = 10,
    chunk: int = 12,
    max_matches: int = 16,
    ending_frames: int = 7200,
    resume: bool = True,
) -> Path:
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
    s0 = get_cold_boot_seed()
    fenv = make_fast_env(ROM_PATH, skip_dsp=False)
    factory = SnesFastFactory(ROM_PATH, skip_dsp=False)

    fenv.em.set_state(s0)
    all_actions: list[np.ndarray] = []
    match_log: list[dict[str, Any]] = []
    start_match_idx = 0

    ckpt_tape = CHECKPOINT_DIR / "mk2_latest_actions.npy"
    ckpt_meta = CHECKPOINT_DIR / "mk2_latest_meta.json"
    if resume and ckpt_tape.exists() and ckpt_meta.exists():
        meta = json.loads(ckpt_meta.read_text(encoding="utf-8"))
        saved_acts = np.load(ckpt_tape)
        print(f"[resume] Replaying {len(saved_acts)} frames ({meta['matches_cleared']} matches cleared)...", flush=True)
        for row in saved_acts:
            fenv.step(row)
        all_actions.append(saved_acts)
        match_log = list(meta.get("matches", []))
        start_match_idx = int(meta["matches_cleared"])
    else:
        boot_acts = build_boot_to_match1(fenv)
        all_actions.append(boot_acts)
        fs = parse_wram(fenv.wram)
        print(
            f"[boot] Reached Match 1 in {len(boot_acts)} frames "
            f"(difficulty={fs.difficulty} [Very Easy], tower={fs.tower_idx}, hp={fs.p1_hp}/{fs.p2_hp})",
            flush=True,
        )

    tower_cleared = False
    for m_idx in range(start_match_idx, max_matches):
        m_t0 = time.monotonic()
        fs_start = parse_wram(fenv.wram)
        print(
            f"\n=== MATCH {m_idx + 1} (tower_idx={fs_start.tower_idx}, stage={fs_start.stage_idx}, "
            f"hp={fs_start.p1_hp}/{fs_start.p2_hp}) ===",
            flush=True,
        )
        rounds_won = 0
        match_rounds_info: list[dict[str, Any]] = []

        while rounds_won < 2:
            fs_r = parse_wram(fenv.wram)
            r_state = fenv.em.get_state()
            found = False
            r_acts = np.zeros((0, 12), dtype=np.int8)
            r_info: dict[str, Any] = {}
            for attempt_w, attempt_steps in [(width, 180), (max(width + 6, 16), 260), (24, 340)]:
                found, r_acts, _, r_info = search_round(
                    r_state,
                    factory,
                    start_p1_rounds=fs_r.p1_rounds,
                    start_p2_rounds=fs_r.p2_rounds,
                    chunk=chunk,
                    width=attempt_w,
                    max_steps=attempt_steps,
                    jobs=jobs,
                )
                if found:
                    break
                print(f"  [retry] Match {m_idx+1} R{rounds_won+1} retrying with wider beam...", flush=True)

            if not found:
                print(f"[STOP] Failed to KO in Match {m_idx + 1} Round {rounds_won + 1}", flush=True)
                break

            for row in r_acts:
                fenv.step(row)
            all_actions.append(r_acts)
            fs_end = parse_wram(fenv.wram)
            rounds_won += 1
            r_info["p1_hp_end"] = fs_end.p1_hp
            r_info["p2_hp_end"] = fs_end.p2_hp
            match_rounds_info.append(r_info)
            print(
                f"  [WIN] Match {m_idx+1} Round {rounds_won}: {r_info['frames']}f "
                f"p1_hp={fs_end.p1_hp} p2_hp={fs_end.p2_hp} ({r_info['elapsed_s']}s)",
                flush=True,
            )

            status, trans_acts = advance_to_next_round(fenv, is_match_win=(rounds_won == 2))
            all_actions.append(trans_acts)
            if status != "fight":
                if rounds_won == 2:
                    print(
                        f"  [ENDING DETECTED!] No new match after Match {m_idx+1} win ({len(trans_acts)}f idle). "
                        f"Capturing additional ending/credits ({ending_frames}f)...",
                        flush=True,
                    )
                    idle = chord("-")
                    end_acts = np.repeat(idle[None, :], ending_frames, axis=0).astype(np.int8)
                    for row in end_acts:
                        fenv.step(row)
                    all_actions.append(end_acts)
                    tower_cleared = True
                else:
                    print(f"  [WARN] Round 1->2 transition timed out in Match {m_idx+1}!", flush=True)
                break

        if rounds_won < 2:
            break

        total_arr = np.concatenate(all_actions, axis=0)
        wram_sha = hashlib.sha256(bytes(fenv.wram)).hexdigest()[:16]
        match_log.append(
            {
                "match": m_idx + 1,
                "tower_idx": fs_start.tower_idx,
                "rounds": match_rounds_info,
                "total_frames_after": int(len(total_arr)),
                "wram_sha16": wram_sha,
                "elapsed_s": round(time.monotonic() - m_t0, 2),
            }
        )
        np.save(ckpt_tape, total_arr)
        ckpt_meta.write_text(
            json.dumps(
                {
                    "game": GAME_ID,
                    "matches_cleared": len(match_log),
                    "tower_cleared": tower_cleared,
                    "total_frames": int(len(total_arr)),
                    "matches": match_log,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(
            f"[checkpoint] Saved {len(match_log)} matches (tower_cleared={tower_cleared}), "
            f"total_frames={len(total_arr)}, wram_sha={wram_sha}",
            flush=True,
        )
        if tower_cleared:
            break

    return ckpt_tape


def replay_clean_video(
    tape_path: Path,
    *,
    out_stem: str = "mk2_arcade_liukang_veryeasy_clean",
    scale: int = 2,
    snaps_dir: Path | None = None,
) -> dict[str, Any]:
    """Replay stitched tape from COLD POWER-ON (retro.State.NONE) in stable-retro and render MP4."""
    import stable_retro as retro
    from PIL import Image
    from retro_harness.env import add_custom_integrations, make_env
    from retro_harness.video import FrameVideoWriter

    actions = np.load(tape_path) if tape_path.suffix == ".npy" else np.load(tape_path)["actions"]
    arr = np.asarray(actions, dtype=np.int8)
    add_custom_integrations(GAME_DIR)
    env = make_env(game=GAME_ID, state=retro.State.NONE, game_dir=GAME_DIR, render_mode=None)

    ckpt_meta_path = CHECKPOINT_DIR / "mk2_latest_meta.json"
    extra: dict[str, Any] = {
        "game": GAME_ID,
        "character": "Liu Kang",
        "difficulty": "Very Easy (Options menu, Handicap 0/0)",
        "continues_used": 0,
        "intervention_class": "clean",
    }
    expected_checks: dict[int, str] = {}
    if ckpt_meta_path.exists():
        cmeta = json.loads(ckpt_meta_path.read_text(encoding="utf-8"))
        extra["matches_cleared"] = cmeta.get("matches_cleared", 0)
        extra["tower_cleared"] = cmeta.get("tower_cleared", False)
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

    if snaps_dir is not None:
        snaps_dir.mkdir(parents=True, exist_ok=True)
    snap_set = {43500, 45500, 46100, 46800, 47600, 48500, 50000, 51500, 53000, 54500, len(arr) - 1}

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
            if snaps_dir is not None and i in snap_set:
                Image.fromarray(obs).save(snaps_dir / f"f{i:05d}.png")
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
    ap = argparse.ArgumentParser(description="MK2 SNES Clean Arcade Tower Solver & Recorder")
    ap.add_argument("--solve", action="store_true", help="Solve the full MK2 tower from cold power-on")
    ap.add_argument("--replay", action="store_true", help="Replay stitched tape from retro.State.NONE and render MP4")
    ap.add_argument("--jobs", type=int, default=4, help="Worker pool size (capped at 4)")
    ap.add_argument("--width", type=int, default=10, help="Beam width")
    ap.add_argument("--chunk", type=int, default=12, help="Frames per beam step")
    ap.add_argument("--max-matches", type=int, default=16, help="Max tower matches")
    ap.add_argument("--ending-frames", type=int, default=7200, help="Extra idle frames after ending detected")
    ap.add_argument("--no-resume", action="store_true", help="Start fresh instead of resuming checkpoint")
    ap.add_argument("--out-stem", default="mk2_arcade_liukang_veryeasy_clean", help="Output recording stem")
    ap.add_argument("--snaps-dir", type=Path, default=None, help="Optional directory for ending verification PNGs")
    args = ap.parse_args()

    tape_path = CHECKPOINT_DIR / "mk2_latest_actions.npy"
    if args.solve:
        tape_path = solve_full_tower(
            jobs=min(4, args.jobs),
            width=args.width,
            chunk=args.chunk,
            max_matches=args.max_matches,
            ending_frames=args.ending_frames,
            resume=not args.no_resume,
        )
    if args.replay:
        replay_clean_video(tape_path, out_stem=args.out_stem, snaps_dir=args.snaps_dir)


if __name__ == "__main__":
    main()
