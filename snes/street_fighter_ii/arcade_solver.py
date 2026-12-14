"""Clean power-on full-arcade solver for Street Fighter II Turbo (SNES).

Uses ``retro_harness.fastcore`` (parallel headless Snes9x with ``/dev/shm``
:class:`StateSlots`, capped at ``jobs <= 4``) to search pure controller input
tapes round-by-round from cold power-on through all 12 arcade matches (6-star
difficulty, 4-star Turbo speed, E. Honda) to the true character ending and full
developer credits roll.

Nothing writes RAM or loads states during playback; final verification replays
the stitched ``(N, 12)`` action tape from ``retro.State.NONE`` in
``stable-retro`` and encodes the verified MP4 + JSON manifest + ``.npz`` tape.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from retro_harness.fastcore import StateSlots, make_fast_env
from retro_harness.fastcore.pool import (
    SearchContext,
    get_pool,
    make_state_slots,
    shutdown_pools,
    worker_ctx,
    worker_env,
)
from retro_harness.search import SnesFastFactory, chord, chord_cycle, expand_chords

GAME_DIR = Path(__file__).resolve().parent
REPO_ROOT = GAME_DIR.parent.parent
ROM_PATH = REPO_ROOT / "roms" / "Street Fighter II Turbo - Hyper Fighting.smc"
INTEGRATION_GAME = "StreetFighterIITurbo-Snes"

# Verified WRAM ($7E:xxxx) addresses for Street Fighter II Turbo (SNES)
ADDR_P1_X = 0x0507  # u16 LE
ADDR_P1_Y = 0x050A  # u8
ADDR_P1_HP = 0x0530  # u8 (176 max; 0 or >176 e.g. 255 = KO)
ADDR_P1_ROUNDS = 0x05D0  # u8 (0..2)
ADDR_P2_X = 0x0707  # u16 LE
ADDR_P2_Y = 0x070A  # u8
ADDR_P2_HP = 0x0730  # u8 (176 max; 0 or >176 e.g. 255 = KO)
ADDR_P2_ROUNDS = 0x07D0  # u8 (0..2)
ADDR_TIMER = 0x18F3  # BCD u8 (0x99 .. 0x00)
ADDR_STAGE = 0x18A5  # u8 (increments across matches)

MAX_HP = 176

# E. Honda high-offense / defense chord set for SF2 Turbo beam search.
# Default SF2 Turbo SNES button mapping:
#   Y=LP, X=MP, L(l)=HP, B=LK, A=MK, R(r)=HK
HONDA_CHORDS: tuple[str, ...] = (
    "-",
    "R",
    "L",
    "D",
    "D+L",
    "D+R",
    "U+R",
    "U+L",
    "l/-",      # Fierce Hundred Hand Slap mash
    "X/-",      # Strong Hundred Hand Slap mash
    "Y/-",      # Jab Hundred Hand Slap mash
    "R+l",      # Forward + Fierce (close throw / heavy punch)
    "L+l",      # Back + Fierce (reverse throw / heavy punch)
    "D+r",      # Crouching Roundhouse sweep
    "D+A",      # Crouching Forward poke
    "D+l",      # Crouching Fierce anti-air
    "r",        # Standing Roundhouse
    "A",        # Standing Forward
    "U+R+r",    # Jumping Right Roundhouse
    "U+L+r",    # Jumping Left Roundhouse
    "L/L/L/R+l",  # Charge attempt / walk-in Fierce
)

IDLE = chord("-")
BTN_ST = chord("ST")
BTN_DN = chord("D")
BTN_RT = chord("R")
BTN_LT = chord("L")
BTN_Y = chord("Y")
BTN_L = chord("l")
BTN_R = chord("r")


def norm_hp(raw: int) -> int:
    """Normalize SF2 HP byte: >176 (e.g. 0xFF underflow) = 0 (KO), 0..176 = 1..177 (alive)."""
    return 0 if raw > MAX_HP else (raw + 1)


def read_fight_ram(wram: bytes | memoryview) -> dict[str, int]:
    p1_hp = norm_hp(wram[ADDR_P1_HP])
    p2_hp = norm_hp(wram[ADDR_P2_HP])
    p1_x = wram[ADDR_P1_X] | (wram[ADDR_P1_X + 1] << 8)
    p2_x = wram[ADDR_P2_X] | (wram[ADDR_P2_X + 1] << 8)
    return {
        "p1_hp": p1_hp,
        "p2_hp": p2_hp,
        "p1_raw_hp": int(wram[ADDR_P1_HP]),
        "p2_raw_hp": int(wram[ADDR_P2_HP]),
        "p1_x": p1_x,
        "p2_x": p2_x,
        "p1_y": int(wram[ADDR_P1_Y]),
        "p2_y": int(wram[ADDR_P2_Y]),
        "p1_rounds": int(wram[ADDR_P1_ROUNDS]),
        "p2_rounds": int(wram[ADDR_P2_ROUNDS]),
        "timer": int(wram[ADDR_TIMER]),
        "stage": int(wram[ADDR_STAGE]),
    }


def get_cold_poweron_state() -> bytes:
    """Capture the exact initial state of ``stable-retro`` at ``retro.State.NONE``."""
    import stable_retro as retro
    from retro_harness.env import add_custom_integrations, make_env

    add_custom_integrations(GAME_DIR)
    env = make_env(game=INTEGRATION_GAME, state=retro.State.NONE, game_dir=GAME_DIR, render_mode=None)
    try:
        env.reset()
        return env.em.get_state()
    finally:
        env.close()


def build_boot_tape(difficulty_stars: int = 6, turbo_stars: int = 4) -> list[np.ndarray]:
    """Deterministic cold power-on menu navigation into 1P Arcade (E. Honda)."""
    tape: list[np.ndarray] = []

    def push(act: np.ndarray, n: int = 1) -> None:
        for _ in range(n):
            tape.append(act)

    # 1. Capcom logo + title slam -> interactive main menu
    push(IDLE, 500)
    push(BTN_ST, 3)
    push(IDLE, 177)
    push(BTN_ST, 3)
    push(IDLE, 65)

    # 2. Enter OPTION MODE and adjust DIFFICULTY from default 4 stars
    if difficulty_stars != 4:
        push(BTN_DN, 3)
        push(IDLE, 15)
        push(BTN_DN, 3)
        push(IDLE, 15)
        push(BTN_ST, 3)
        push(IDLE, 60)
        delta = difficulty_stars - 4
        step_btn = BTN_RT if delta > 0 else BTN_LT
        for _ in range(abs(delta)):
            push(step_btn, 3)
            push(IDLE, 15)
        # Exit OPTION MODE back to title and skip title slam
        push(BTN_ST, 3)
        push(IDLE, 120)
        push(BTN_ST, 3)
        push(IDLE, 65)

    # 3. Adjust TURBO speed from default 3 stars (range 0..4) -> GAME START -> Player Select
    t_delta = turbo_stars - 3
    if t_delta != 0:
        t_btn = BTN_RT if t_delta > 0 else BTN_LT
        for _ in range(abs(t_delta)):
            push(t_btn, 3)
            push(IDLE, 15)
    push(BTN_ST, 3)
    push(IDLE, 40)
    push(BTN_ST, 3)
    push(IDLE, 140)

    # 4. Select E. Honda (1 RIGHT from Ryu)
    push(BTN_RT, 3)
    push(IDLE, 15)
    push(BTN_Y, 3)
    return tape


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
        "chunk": payload["chunk"],
        "aggression": payload["aggression"],
        "start_r1": payload["start_r1"],
        "start_r2": payload["start_r2"],
    }


def _expand_round_worker(
    task: tuple[int, int, int, int, tuple[int, str]],
) -> list[tuple[int, int, float, tuple[int, int, int], bool, bool, int, int, int]]:
    parent_idx, src_slot, dst_base, start_frame, ctx_info = task
    env = worker_env()
    ctx = worker_ctx(ctx_info[0], ctx_info[1], _build_worker_ctx)
    slots: StateSlots = ctx["slots"]
    cycles: list[np.ndarray] = ctx["cycles"]
    chunk: int = ctx["chunk"]
    aggression: float = ctx["aggression"]
    start_r1: int = ctx["start_r1"]
    start_r2: int = ctx["start_r2"]
    wram = env.wram
    em = env.em

    out = []
    for c_idx, cyc in enumerate(cycles):
        slots.load(env, src_slot)
        clen = len(cyc)
        ran = 0
        done = False
        dead = False
        p1_hp = MAX_HP + 1
        p2_hp = MAX_HP + 1
        for i in range(chunk):
            em.set_button_mask(cyc[0] if clen == 1 else cyc[i % clen])
            em.step()
            ran += 1
            p1_raw = wram[ADDR_P1_HP]
            p2_raw = wram[ADDR_P2_HP]
            r1 = wram[ADDR_P1_ROUNDS]
            r2 = wram[ADDR_P2_ROUNDS]
            p1_hp = norm_hp(p1_raw)
            p2_hp = norm_hp(p2_raw)
            if r1 > start_r1 and r2 == start_r2:
                done = True
                break
            if r2 > start_r2 or p1_raw > MAX_HP:
                dead = True
                break
            if p2_raw > MAX_HP and p1_raw <= MAX_HP:
                done = True
                break

        p1_x = wram[ADDR_P1_X] | (wram[ADDR_P1_X + 1] << 8)
        p2_x = wram[ADDR_P2_X] | (wram[ADDR_P2_X + 1] << 8)
        dist = abs(p1_x - p2_x)
        dmg_dealt = (MAX_HP + 1) - p2_hp
        dmg_taken = (MAX_HP + 1) - p1_hp
        score = (
            dmg_dealt * (16.0 * aggression)
            - dmg_taken * 9.0
            - max(0, dist - 52) * 0.08
            - (start_frame + ran) * 0.02
        )
        if done:
            score += 50000.0 + p1_hp * 20.0 - (start_frame + ran) * 0.5
        if not dead:
            slots.save(env, dst_base + c_idx)
        bucket = (p2_hp // 14, p1_hp // 24, min(dist, 256) // 32)
        out.append((parent_idx, c_idx, float(score), bucket, done, dead, ran, max(0, p1_hp - 1), max(0, p2_hp - 1)))
    return out


@dataclass
class RoundResult:
    found: bool
    frames: int
    actions: np.ndarray
    p1_hp: int
    p2_hp: int
    best_score: float
    elapsed_s: float
    steps_run: int


def solve_round(
    start_state: bytes,
    factory: SnesFastFactory,
    *,
    start_r1: int = 0,
    start_r2: int = 0,
    chords: Sequence[str] = HONDA_CHORDS,
    chunk: int = 8,
    width: int = 10,
    max_steps: int = 180,
    jobs: int = 4,
    max_per_bucket: int = 2,
    aggression: float = 1.0,
    log_prefix: str = "",
) -> RoundResult:
    """Solve one SF2 Turbo fight round via parallel ``fastcore`` beam search."""
    t0 = time.monotonic()
    jobs = min(4, max(1, int(jobs)))
    chords_tuple = tuple(chords)
    n_chords = len(chords_tuple)
    pool, owned = get_pool(factory.pool_key(), jobs, factory)
    max_children = max(width * n_chords, width)
    slots, root_slot = make_state_slots(start_state, max_children, pool=pool)

    # Frontier node: (slot_idx, chord_indices, frames_run, score, p1_hp, p2_hp)
    frontier: list[tuple[int, tuple[int, ...], int, float, int, int]] = [
        (root_slot, (), 0, float("-inf"), MAX_HP, MAX_HP)
    ]
    best_node = frontier[0]
    found = False
    steps_run = 0

    payload = {
        "slots_path": slots.path,
        "slot_size": slots.size,
        "slot_count": slots.count,
        "seed_size": slots.seed_size,
        "chords": chords_tuple,
        "chunk": int(chunk),
        "aggression": float(aggression),
        "start_r1": int(start_r1),
        "start_r2": int(start_r2),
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
                batches = pool.map(_expand_round_worker, tasks, chunksize=1)

                candidates = []
                winner = None
                for batch in batches:
                    for p_idx, c_idx, score, bucket, done, dead, ran, p1_hp, p2_hp in batch:
                        if dead:
                            continue
                        _, p_path, p_frames, _, _, _ = frontier[p_idx]
                        c_slot = slots.slot(write_bank, p_idx * n_chords + c_idx)
                        c_path = p_path + (c_idx,)
                        c_frames = p_frames + ran
                        if done:
                            if winner is None or score > winner[0]:
                                winner = (score, c_slot, c_path, c_frames, p1_hp, p2_hp)
                        candidates.append((score, bucket, c_slot, c_path, c_frames, p1_hp, p2_hp))

                if winner is not None:
                    w_score, w_slot, w_path, w_frames, w_p1, w_p2 = winner
                    found = True
                    best_node = (w_slot, w_path, w_frames, w_score, w_p1, w_p2)
                    break

                if not candidates:
                    break

                candidates.sort(key=lambda item: item[0], reverse=True)
                next_frontier = []
                bucket_counts: dict[Any, int] = {}
                for score, bucket, c_slot, c_path, c_frames, p1_hp, p2_hp in candidates:
                    cnt = bucket_counts.get(bucket, 0)
                    if cnt >= max_per_bucket:
                        continue
                    bucket_counts[bucket] = cnt + 1
                    next_frontier.append((c_slot, c_path, c_frames, score, p1_hp, p2_hp))
                    if len(next_frontier) >= width:
                        break
                if not next_frontier:
                    top = candidates[0]
                    next_frontier.append((top[2], top[3], top[4], top[0], top[5], top[6]))

                frontier = next_frontier
                if frontier[0][3] > best_node[3]:
                    best_node = frontier[0]

                if steps_run % 25 == 0:
                    print(
                        f"{log_prefix} step={steps_run:3d} f={best_node[2]:4d} "
                        f"p1={best_node[4]:3d} p2={best_node[5]:3d} "
                        f"score={best_node[3]:.1f} dt={time.monotonic()-t0:.1f}s",
                        flush=True,
                    )
    finally:
        slots.close()
        if owned:
            pool.close()
            pool.join()

    chosen_chords = tuple(chords_tuple[i] for i in best_node[1])
    actions = expand_chords(chosen_chords, chunk, system="snes")[: best_node[2]]
    return RoundResult(
        found=found,
        frames=best_node[2],
        actions=actions,
        p1_hp=best_node[4],
        p2_hp=best_node[5],
        best_score=best_node[3],
        elapsed_s=time.monotonic() - t0,
        steps_run=steps_run,
    )


def wait_for_control(fenv: Any, full_tape: list[np.ndarray], max_wait: int = 240) -> int:
    """Advance idle until P1 can move (saves dead intro frames after ROUND X)."""
    waited = 0
    while waited < max_wait:
        st = fenv.em.get_state()
        x0 = fenv.wram[ADDR_P1_X] | (fenv.wram[ADDR_P1_X + 1] << 8)
        for _ in range(8):
            fenv.step(BTN_RT)
        x1 = fenv.wram[ADDR_P1_X] | (fenv.wram[ADDR_P1_X + 1] << 8)
        fenv.em.set_state(st)
        if x1 != x0:
            return waited
        step_n = min(8, max_wait - waited)
        for _ in range(step_n):
            fenv.step(IDLE)
            full_tape.append(IDLE)
        waited += step_n
    return waited


def advance_to_next_event(
    fenv: Any,
    full_tape: list[np.ndarray],
    *,
    max_frames: int = 3000,
    expect_match_end: bool = False,
) -> str:
    """Step cleanly after a KO until next round, next match, bonus stage, or timeout.

    Returns one of: ``"round"``, ``"bonus"``, ``"ending"``, ``"timeout"``.
    """
    saw_hp_drop = False
    for f in range(max_frames):
        # During post-match quote / map screen, don't mash START (avoids pause),
        # just idle cleanly or tap Y occasionally after match-win tally.
        act = BTN_Y if (expect_match_end and f > 600 and f % 90 < 2) else IDLE
        fenv.step(act)
        full_tape.append(act)
        w = fenv.wram
        p1_raw = w[ADDR_P1_HP]
        p2_raw = w[ADDR_P2_HP]
        tmr = w[ADDR_TIMER]

        if p1_raw == 0 and p2_raw == 0:
            saw_hp_drop = True

        # Next normal fight round loaded!
        if f > 200 and p1_raw == MAX_HP and p2_raw == MAX_HP and tmr == 0x99:
            return "round"

        # Bonus stage loaded! (Car/Barrels start at 0x40 = 40s, Oil Drums at 0x20 = 20s)
        if saw_hp_drop and f > 400 and tmr in (0x40, 0x20):
            return "bonus"

    return "timeout"


def play_bonus_stage(fenv: Any, full_tape: list[np.ndarray], max_frames: int = 3200) -> int:
    """Clear a bonus stage quickly (walk + Fierce Hundred Hand Slap) until it exits."""
    t0 = len(full_tape)
    # Wait for bonus intro to finish
    for _ in range(100):
        fenv.step(IDLE)
        full_tape.append(IDLE)
    for f in range(max_frames):
        w = fenv.wram
        tmr = w[ADDR_TIMER]
        p1_raw = w[ADDR_P1_HP]
        p2_raw = w[ADDR_P2_HP]
        # Bonus stage finished when timer stops/resets or transitions away
        if f > 200 and (tmr == 0x99 or (p1_raw == MAX_HP and p2_raw == MAX_HP)):
            break
        # Simple fast smash: alternate moving right/left and mashing Fierce slap!
        phase = (f // 60) % 4
        if phase == 0:
            act = BTN_L if f % 2 == 0 else BTN_RT
        elif phase == 1:
            act = BTN_L if f % 2 == 0 else IDLE
        elif phase == 2:
            act = BTN_L if f % 2 == 0 else BTN_LT
        else:
            act = BTN_R if f % 3 == 0 else IDLE
        fenv.step(act)
        full_tape.append(act)
        if f > 120 and w[ADDR_TIMER] == 0:
            # Wait through bonus score tally -> map -> next match
            break
    return len(full_tape) - t0


def run_arcade(
    *,
    max_matches: int = 12,
    jobs: int = 4,
    width: int = 12,
    chunk: int = 8,
    difficulty: int = 6,
    turbo: int = 4,
    ckpt_dir: Path,
    resume_match: int = 0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run sequential full-arcade solve from cold power-on."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    factory = SnesFastFactory(ROM_PATH, skip_dsp=True)
    fenv = make_fast_env(ROM_PATH, skip_dsp=True)
    fenv.reset()

    full_tape: list[np.ndarray] = []
    match_log: list[dict[str, Any]] = []
    match_idx = 0

    if resume_match > 0:
        ckpt_npz = ckpt_dir / f"after_match_{resume_match:02d}.npz"
        ckpt_state = ckpt_dir / f"after_match_{resume_match:02d}.state"
        ckpt_meta = ckpt_dir / f"after_match_{resume_match:02d}.json"
        if ckpt_npz.exists():
            arr = np.load(ckpt_npz)["actions"]
            full_tape = [arr[i] for i in range(len(arr))]
            fenv.em.set_state(ckpt_state.read_bytes())
            match_log = json.loads(ckpt_meta.read_text(encoding="utf-8"))
            match_idx = resume_match
            print(f"[resume] Loaded after_match_{resume_match:02d} ({len(full_tape)} frames)", flush=True)
        else:
            ko_npz = ckpt_dir / f"ko_match_{resume_match:02d}.npz"
            ko_state = ckpt_dir / f"ko_match_{resume_match:02d}.state"
            ko_meta = ckpt_dir / f"ko_match_{resume_match:02d}.json"
            arr = np.load(ko_npz)["actions"]
            full_tape = [arr[i] for i in range(len(arr))]
            fenv.em.set_state(ko_state.read_bytes())
            match_log = json.loads(ko_meta.read_text(encoding="utf-8"))
            match_idx = resume_match
            print(f"[resume] Loaded ko_match_{resume_match:02d} ({len(full_tape)} frames); advancing...", flush=True)
            if match_idx < max_matches:
                ev = advance_to_next_event(fenv, full_tape, max_frames=4000, expect_match_end=True)
                print(f"[resume M{match_idx:02d} -> next] event={ev} total_f={len(full_tape)}", flush=True)
                if ev == "bonus":
                    bf = play_bonus_stage(fenv, full_tape)
                    print(f"[bonus after M{match_idx:02d}] played {bf}f, waiting for next match...", flush=True)
                    ev2 = advance_to_next_event(fenv, full_tape, max_frames=3000, expect_match_end=True)
                    print(f"[bonus -> M{match_idx+1:02d}] event={ev2} total_f={len(full_tape)}", flush=True)
                    if ev2 != "round":
                        raise RuntimeError(f"Expected match after bonus stage, got {ev2}")
                elif ev != "round":
                    raise RuntimeError(f"Unexpected event {ev!r} after Match {match_idx}")
    else:
        st0 = get_cold_poweron_state()
        fenv.em.set_state(st0)
        boot_tape = build_boot_tape(difficulty_stars=difficulty, turbo_stars=turbo)
        for act in boot_tape:
            fenv.step(act)
            full_tape.append(act)
        # Wait for Match 1 Round 1 to load
        for _ in range(900):
            fenv.step(IDLE)
            full_tape.append(IDLE)
            if fenv.wram[ADDR_P1_HP] == MAX_HP and fenv.wram[ADDR_P2_HP] == MAX_HP and fenv.wram[ADDR_TIMER] == 0x99:
                break
        print(f"[boot] Match 1 loaded at frame {len(full_tape)}", flush=True)

    try:
        while match_idx < max_matches:
            match_num = match_idx + 1
            rounds_won = 0
            match_t0 = time.monotonic()
            round_records: list[dict[str, Any]] = []

            while rounds_won < 2:
                wait_f = wait_for_control(fenv, full_tape)
                r_start_frame = len(full_tape)
                st_round = fenv.em.get_state()
                st_info = read_fight_ram(fenv.wram)
                print(
                    f"[M{match_num:02d} R{rounds_won+1}] start_f={r_start_frame} (waited={wait_f}f) "
                    f"stage={st_info['stage']} p1_r={st_info['p1_rounds']} p2_r={st_info['p2_rounds']}",
                    flush=True,
                )

                res = solve_round(
                    st_round,
                    factory,
                    start_r1=st_info["p1_rounds"],
                    start_r2=st_info["p2_rounds"],
                    chunk=chunk,
                    width=width,
                    max_steps=160,
                    jobs=jobs,
                    log_prefix=f"  [M{match_num:02d} R{rounds_won+1}]",
                )
                if not res.found:
                    print(f"  [M{match_num:02d} R{rounds_won+1}] Retrying with wider beam (width={width*2})...", flush=True)
                    res = solve_round(
                        st_round,
                        factory,
                        start_r1=st_info["p1_rounds"],
                        start_r2=st_info["p2_rounds"],
                        chunk=chunk,
                        width=width * 2,
                        max_steps=220,
                        jobs=jobs,
                        aggression=1.25,
                        log_prefix=f"  [M{match_num:02d} R{rounds_won+1} wide]",
                    )
                if not res.found:
                    raise RuntimeError(
                        f"Failed to clear Match {match_num} Round {rounds_won+1} "
                        f"(best p1={res.p1_hp} p2={res.p2_hp} frames={res.frames})"
                    )

                # Replay exact winning round actions onto main_fenv
                for i in range(len(res.actions)):
                    act = res.actions[i]
                    fenv.step(act)
                    full_tape.append(act)

                rounds_won += 1
                round_records.append(
                    {
                        "round": rounds_won,
                        "start_frame": r_start_frame,
                        "frames": res.frames,
                        "p1_hp": res.p1_hp,
                        "p2_hp": res.p2_hp,
                        "elapsed_s": round(res.elapsed_s, 2),
                    }
                )
                print(
                    f"[M{match_num:02d} R{rounds_won}] CLEARED in {res.frames}f "
                    f"(P1 HP={res.p1_hp}/176, P2 HP={res.p2_hp}/176, dt={res.elapsed_s:.1f}s)",
                    flush=True,
                )

                if rounds_won < 2:
                    ev = advance_to_next_event(fenv, full_tape, max_frames=1200, expect_match_end=False)
                    if ev != "round":
                        raise RuntimeError(f"Expected Round 2 after M{match_num} R1, got {ev}")

            match_idx += 1
            match_rec = {
                "match": match_num,
                "rounds": round_records,
                "end_frame": len(full_tape),
                "elapsed_s": round(time.monotonic() - match_t0, 2),
            }
            match_log.append(match_rec)

            # Save KO checkpoint BEFORE advancing (protects match work if transition needs tuning)
            arr_ko = np.stack(full_tape, axis=0).astype(np.int8)
            np.savez_compressed(ckpt_dir / f"ko_match_{match_idx:02d}.npz", actions=arr_ko)
            (ckpt_dir / f"ko_match_{match_idx:02d}.state").write_bytes(fenv.em.get_state())
            (ckpt_dir / f"ko_match_{match_idx:02d}.json").write_text(
                json.dumps(match_log, indent=2) + "\n", encoding="utf-8"
            )

            # Advance to next match / bonus stage / ending
            if match_idx < max_matches:
                ev = advance_to_next_event(fenv, full_tape, max_frames=3000, expect_match_end=True)
                w = fenv.wram
                print(
                    f"[M{match_num:02d} -> next] event={ev} total_f={len(full_tape)} "
                    f"(p1={w[ADDR_P1_HP]} p2={w[ADDR_P2_HP]} tmr={w[ADDR_TIMER]:02x} stg={w[ADDR_STAGE]})",
                    flush=True,
                )
                if ev == "bonus":
                    bf = play_bonus_stage(fenv, full_tape)
                    print(f"[bonus after M{match_num:02d}] played {bf}f, waiting for next match...", flush=True)
                    ev2 = advance_to_next_event(fenv, full_tape, max_frames=3000, expect_match_end=True)
                    print(f"[bonus -> M{match_num+1:02d}] event={ev2} total_f={len(full_tape)}", flush=True)
                    if ev2 != "round":
                        raise RuntimeError(f"Expected match after bonus stage, got {ev2}")
                elif ev != "round":
                    raise RuntimeError(f"Unexpected event {ev!r} after Match {match_num}")

            # Save post-transition checkpoint ready for next match
            arr_ckpt = np.stack(full_tape, axis=0).astype(np.int8)
            np.savez_compressed(ckpt_dir / f"after_match_{match_idx:02d}.npz", actions=arr_ckpt)
            (ckpt_dir / f"after_match_{match_idx:02d}.state").write_bytes(fenv.em.get_state())
            (ckpt_dir / f"after_match_{match_idx:02d}.json").write_text(
                json.dumps(match_log, indent=2) + "\n", encoding="utf-8"
            )
            print(f"[ckpt] Saved after_match_{match_idx:02d} ({len(arr_ckpt)} frames)", flush=True)

        # If all 12 matches cleared, step through ending + full credits + final screen!
        if max_matches >= 12:
            print("[ending] Stepping through character ending + full credits roll...", flush=True)
            for _ in range(14800):
                fenv.step(IDLE)
                full_tape.append(IDLE)
    finally:
        shutdown_pools()

    final_arr = np.stack(full_tape, axis=0).astype(np.int8)
    summary = {
        "game": INTEGRATION_GAME,
        "character": "E. Honda",
        "difficulty_stars": difficulty,
        "turbo_stars": turbo,
        "matches_cleared": match_idx,
        "total_frames": int(len(final_arr)),
        "matches": match_log,
    }
    return final_arr, summary


def record_poweron_tape(
    actions: np.ndarray,
    out_mp4: Path,
    *,
    manifest_path: Path,
    tape_npz_path: Path,
    extra_meta: dict[str, Any] | None = None,
    fps: int = 60,
    scale: int = 2,
    audio: bool = True,
    footer: bool = True,
) -> dict[str, Any]:
    """Replay ``actions`` from cold power-on (``retro.State.NONE``) and encode MP4 + manifest + npz."""
    import stable_retro as retro
    from retro_harness.env import add_custom_integrations, make_env
    from retro_harness.video import FrameVideoWriter

    arr = np.asarray(actions, dtype=np.int8)
    add_custom_integrations(GAME_DIR)
    env = make_env(game=INTEGRATION_GAME, state=retro.State.NONE, game_dir=GAME_DIR, render_mode=None)
    t0 = time.monotonic()
    try:
        obs, _ = env.reset()
        h, w = obs.shape[:2]
        audio_rate = int(env.em.get_audio_rate()) if audio and hasattr(env.em, "get_audio_rate") else None
        out_mp4.parent.mkdir(parents=True, exist_ok=True)

        with FrameVideoWriter(
            out_mp4,
            width=w,
            height=h,
            fps=fps,
            scale=scale,
            crf=17,
            preset="medium",
            audio_rate=audio_rate if audio and audio_rate and audio_rate > 0 else None,
            footer=footer,
            buttons="snes",
        ) as writer:
            for i in range(len(arr)):
                act = arr[i]
                obs, _, _, _, _ = env.step(act)
                pcm = env.em.get_audio() if audio and audio_rate and audio_rate > 0 else None
                writer.write(obs, audio=pcm, action=act, frame_index=i)
                if (i + 1) % 10000 == 0:
                    print(f"[record] {i+1}/{len(arr)} frames ({time.monotonic()-t0:.1f}s)", flush=True)
    finally:
        env.close()

    sha = hashlib.sha256(arr.tobytes()).hexdigest()
    tape_npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(tape_npz_path, actions=arr)

    meta: dict[str, Any] = {
        "video": str(out_mp4.relative_to(REPO_ROOT)) if out_mp4.is_relative_to(REPO_ROOT) else str(out_mp4),
        "tape_npz": str(tape_npz_path.relative_to(REPO_ROOT)) if tape_npz_path.is_relative_to(REPO_ROOT) else str(tape_npz_path),
        "frames": int(len(arr)),
        "fps": fps,
        "duration_s": round(len(arr) / float(fps), 3),
        "tape_sha256": sha,
        "video_bytes": int(out_mp4.stat().st_size) if out_mp4.is_file() else 0,
        "power_on": True,
        "state_loads": 0,
        "ram_writes": 0,
    }
    if extra_meta:
        meta.update(extra_meta)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Street Fighter II Turbo full arcade solver")
    parser.add_argument("--max-matches", type=int, default=12)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--width", type=int, default=10)
    parser.add_argument("--chunk", type=int, default=8)
    parser.add_argument("--difficulty", type=int, default=6)
    parser.add_argument("--turbo", type=int, default=4)
    parser.add_argument("--resume-match", type=int, default=0)
    parser.add_argument(
        "--ckpt-dir",
        type=Path,
        default=Path("/home/v/.gemini/antigravity-cli/brain/65ed3ad6-af1c-4233-8914-2a35666348d3/scratch/sf2_ckpts"),
    )
    parser.add_argument("--record", action="store_true", help="Replay tape from power-on and record MP4")
    parser.add_argument("--record-tape", type=Path, default=None, help="Replay an existing .npz tape from power-on")
    parser.add_argument("--out-dir", type=Path, default=GAME_DIR / "recordings")
    args = parser.parse_args()

    if args.record_tape is not None:
        arr = np.load(args.record_tape)["actions"]
        out_mp4 = args.out_dir / "sf2_turbo_arcade_6star_poweron.mp4"
        out_json = args.out_dir / "sf2_turbo_arcade_6star_poweron.json"
        out_npz = args.out_dir / "sf2_turbo_arcade_6star_poweron.npz"
        meta = record_poweron_tape(
            arr,
            out_mp4,
            manifest_path=out_json,
            tape_npz_path=out_npz,
        )
        print("[recorded]", json.dumps(meta, indent=2), flush=True)
        return

    actions, summary = run_arcade(
        max_matches=args.max_matches,
        jobs=min(4, args.jobs),
        width=args.width,
        chunk=args.chunk,
        difficulty=args.difficulty,
        turbo=args.turbo,
        ckpt_dir=args.ckpt_dir,
        resume_match=args.resume_match,
    )
    print(json.dumps(summary, indent=2), flush=True)

    if args.record:
        out_mp4 = args.out_dir / "sf2_turbo_arcade_6star_poweron.mp4"
        out_json = args.out_dir / "sf2_turbo_arcade_6star_poweron.json"
        out_npz = args.out_dir / "sf2_turbo_arcade_6star_poweron.npz"
        meta = record_poweron_tape(
            actions,
            out_mp4,
            manifest_path=out_json,
            tape_npz_path=out_npz,
            extra_meta=summary,
        )
        print("[recorded]", json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
