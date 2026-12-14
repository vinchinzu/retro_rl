#!/usr/bin/env python3
"""Solve Mortal Kombat (SNES) from the natural Fight 7 pin through Shang Tsung & ending.

Uses ``retro_harness.fastcore`` (``skip_dsp=False`` for bit-exact parity with
``stable-retro``) and a 4-worker parallel combat beam search over facing-relative
Liu Kang move macros to produce a pure controller-input tape (no state loads, no
RAM writes during playback) from cold power-on to arcade ending & credits.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_ROOT = Path(__file__).resolve().parents[3]
for _p in (_ROOT, _ROOT / "snes"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from mortal_kombat.paths import GAME_DIR, GAME_ID  # noqa: E402
from mortal_kombat.ram import (  # noqa: E402
    ADDR_CONTINUE_TIMER,
    ADDR_GAME_MODE,
    ADDR_MATCH_COUNTER,
    ADDR_P1_CHARACTER,
    ADDR_P1_HEALTH,
    ADDR_P1_ROUNDS,
    ADDR_P1_X,
    ADDR_P1_Y,
    ADDR_P2_CHARACTER,
    ADDR_P2_HEALTH,
    ADDR_P2_ROUNDS,
    ADDR_P2_X,
    ADDR_P2_Y,
    ADDR_TIMER,
    LIU_KANG_ID,
    MAX_HEALTH,
    char_name,
    parse_ram,
)
from mortal_kombat.scripts.replay_natural_fight7 import (  # noqa: E402
    NATURAL_THROUGH_FIGHT7_FRAMES,
    NATURAL_THROUGH_FIGHT7_RLE,
)
from retro_harness.fastcore import StateSlots, make_fast_env  # noqa: E402
from retro_harness.fastcore.pool import (  # noqa: E402
    SearchContext,
    get_pool,
    make_state_slots,
    shutdown_pools,
    worker_ctx,
    worker_env,
)
from retro_harness.search import SnesFastFactory  # noqa: E402

ROM_PATH = GAME_DIR / "custom_integrations" / GAME_ID / "rom.sfc"
SCRATCH_DIR = GAME_DIR / "scratch" / "arcade_tail"

# SNES 12-button bitmasks: B, Y, SELECT, START, UP, DOWN, LEFT, RIGHT, A, X, L, R
BIT_B = 1 << 0       # High Kick (HK)
BIT_Y = 1 << 1       # High Punch (HP)
BIT_SELECT = 1 << 2
BIT_START = 1 << 3
BIT_UP = 1 << 4
BIT_DOWN = 1 << 5
BIT_LEFT = 1 << 6
BIT_RIGHT = 1 << 7
BIT_A = 1 << 8       # Low Kick (LK)
BIT_X = 1 << 9       # Block
BIT_L = 1 << 10      # Low Punch (LP)
BIT_R = 1 << 11

MOVE_NAMES: tuple[str, ...] = (
    "idle_10",
    "walk_fwd",
    "walk_back",
    "block",
    "crouch_block",
    "duck",
    "hk",
    "lk",
    "hp",
    "sweep",
    "roundhouse",
    "uppercut",
    "crouch_kick",
    "fireball",
    "flying_kick",
    "jump_kick_early",
    "jump_kick_deep",
    "jump_back_kick",
    "jump_up_kick",
    "lp_throw",
)


def move_masks(move_idx: int, facing: int) -> list[int]:
    """Expand a facing-relative Liu Kang move macro into raw SNES uint16 masks."""
    fwd = BIT_RIGHT if facing >= 0 else BIT_LEFT
    back = BIT_LEFT if facing >= 0 else BIT_RIGHT
    if move_idx == 0:    # idle_10
        return [0] * 10
    if move_idx == 1:    # walk_fwd
        return [fwd] * 12
    if move_idx == 2:    # walk_back
        return [back] * 12
    if move_idx == 3:    # block
        return [BIT_X] * 14
    if move_idx == 4:    # crouch_block
        return [BIT_DOWN | BIT_X] * 14
    if move_idx == 5:    # duck
        return [BIT_DOWN] * 14
    if move_idx == 6:    # hk
        return [BIT_B] * 4 + [0] * 8
    if move_idx == 7:    # lk
        return [BIT_A] * 4 + [0] * 8
    if move_idx == 8:    # hp
        return [BIT_Y] * 4 + [0] * 8
    if move_idx == 9:    # sweep
        return [back | BIT_A] * 6 + [0] * 10
    if move_idx == 10:   # roundhouse
        return [back | BIT_B] * 6 + [0] * 10
    if move_idx == 11:   # uppercut
        return [BIT_DOWN | BIT_Y] * 6 + [0] * 12
    if move_idx == 12:   # crouch_kick
        return [BIT_DOWN | BIT_A] * 6 + [0] * 8
    if move_idx == 13:   # fireball (F, F, HP)
        return [fwd] * 4 + [0] * 2 + [fwd] * 4 + [0] + [BIT_Y] * 5 + [0] * 8
    if move_idx == 14:   # flying_kick (F, F, HK)
        return [fwd] * 4 + [0] * 2 + [fwd] * 4 + [0] + [BIT_B] * 5 + [0] * 10
    if move_idx == 15:   # jump_kick_early
        return [BIT_UP | fwd] * 8 + [0] * 6 + [BIT_B] * 14 + [0] * 4
    if move_idx == 16:   # jump_kick_deep
        return [BIT_UP | fwd] * 10 + [0] * 14 + [BIT_B] * 14 + [0] * 4
    if move_idx == 17:   # jump_back_kick
        return [BIT_UP | back] * 8 + [0] * 10 + [BIT_B] * 14 + [0] * 4
    if move_idx == 18:   # jump_up_kick
        return [BIT_UP] * 8 + [0] * 8 + [BIT_B] * 12 + [0] * 4
    if move_idx == 19:   # lp_throw
        return [BIT_L] * 6 + [0] * 8
    raise ValueError(f"Unknown move_idx: {move_idx}")


def _build_worker_ctx(payload: dict[str, Any]) -> dict[str, Any]:
    slots = StateSlots(
        payload["slots_path"],
        payload["slot_size"],
        payload["slot_count"],
        create=False,
        seed_size=payload["seed_size"],
    )
    return {
        "slots": slots,
        "move_indices": tuple(payload["move_indices"]),
        "start_p1_hp": int(payload["start_p1_hp"]),
        "start_p2_hp": int(payload["start_p2_hp"]),
        "target_match": int(payload["target_match"]),
        "dmg_weight": float(payload["dmg_weight"]),
        "hurt_weight": float(payload["hurt_weight"]),
        "min_p1_hp": int(payload["min_p1_hp"]),
    }


def _expand_parent_worker(
    task: tuple[int, int, int, int, tuple[int, str]],
) -> list[tuple[int, int, float, tuple[int, int, int, int], bool, bool, list[int], int, int]]:
    """Expand all move macros from one parent state slot."""
    parent_idx, src_slot, dst_base, start_frames, ctx_info = task
    env = worker_env()
    ctx = worker_ctx(ctx_info[0], ctx_info[1], _build_worker_ctx)
    slots: StateSlots = ctx["slots"]
    move_indices: tuple[int, ...] = ctx["move_indices"]
    start_p1_hp: int = ctx["start_p1_hp"]
    start_p2_hp: int = ctx["start_p2_hp"]
    target_match: int = ctx["target_match"]
    dmg_w: float = ctx["dmg_weight"]
    hurt_w: float = ctx["hurt_weight"]
    min_p1_hp: int = ctx["min_p1_hp"]

    wram = env._wram_arr
    em = env.em
    out: list[tuple[int, int, float, tuple[int, int, int, int], bool, bool, list[int], int, int]] = []

    for local_i, move_idx in enumerate(move_indices):
        slots.load(env, src_slot)
        p1_x0 = int(wram[ADDR_P1_X])
        p2_x0 = int(wram[ADDR_P2_X])
        facing = 1 if p1_x0 <= p2_x0 else -1
        seq = move_masks(move_idx, facing)

        played: list[int] = []
        done = False
        dead = False
        p1_hp = int(wram[ADDR_P1_HEALTH])
        p2_hp = int(wram[ADDR_P2_HEALTH])
        timer = int(wram[ADDR_TIMER])

        for m in seq:
            em.step_mask(m)
            played.append(m)
            p1_hp = int(wram[ADDR_P1_HEALTH])
            p2_hp = int(wram[ADDR_P2_HEALTH])
            timer = int(wram[ADDR_TIMER])
            cont = int(wram[ADDR_CONTINUE_TIMER])
            mc = int(wram[ADDR_MATCH_COUNTER])

            if cont > 0 or p1_hp == 0 or p1_hp < min_p1_hp:
                dead = True
                break
            if mc > target_match:
                done = True
                break
            if p2_hp == 0 and p1_hp > 0:
                done = True
                break
            if timer == 0:
                if p1_hp > p2_hp:
                    done = True
                else:
                    dead = True
                break

        total_frames = start_frames + len(played)
        p1_x = int(wram[ADDR_P1_X])
        p2_x = int(wram[ADDR_P2_X])
        dmg_dealt = max(0, start_p2_hp - p2_hp)
        dmg_taken = max(0, start_p1_hp - p1_hp)
        # Small spacing preference to avoid getting cornered while keeping aggression high
        dist = abs(p2_x - p1_x)
        score = dmg_dealt * dmg_w - dmg_taken * hurt_w - 0.015 * total_frames - 0.01 * abs(dist - 70)
        if done:
            # Strong bonus for finishing with more P1 HP
            score += 5000.0 + p1_hp * 5.0 - 0.05 * total_frames

        bucket = (p2_hp // 16, p1_hp // 20, p1_x // 48, p2_x // 48)
        if not dead:
            slots.save(env, dst_base + local_i)
        out.append((parent_idx, local_i, float(score), bucket, done, dead, played, p1_hp, p2_hp))
    return out


def search_ko_round(
    start_state: bytes,
    *,
    factory: SnesFastFactory,
    start_p1_hp: int,
    start_p2_hp: int,
    target_match: int,
    jobs: int = 4,
    width: int = 16,
    max_steps: int = 120,
    max_per_bucket: int = 2,
    dmg_weight: float = 4.5,
    hurt_weight: float = 3.0,
    min_p1_hp: int = 1,
    min_win_p1_hp: int = 40,
    move_indices: tuple[int, ...] = tuple(range(len(MOVE_NAMES))),
    label: str = "round",
) -> tuple[bool, list[int], bytes | None, dict[str, Any]]:
    """Run parallel fastcore beam search to KO the current opponent."""
    t0 = time.monotonic()
    n_moves = len(move_indices)
    pool, owned = get_pool(factory.pool_key(), max(1, min(4, int(jobs))), factory)
    max_children = max(width * n_moves, width)
    slots, root_slot = make_state_slots(start_state, max_children, pool=pool)

    # Frontier node: (slot_idx, masks_list, frames_run, score, p1_hp, p2_hp)
    frontier: list[tuple[int, list[int], int, float, int, int]] = [
        (root_slot, [], 0, float("-inf"), start_p1_hp, start_p2_hp)
    ]
    best_win: tuple[float, int, list[int], int, int, int] | None = None
    best_any = frontier[0]
    best_state_bytes: bytes | None = None
    steps_run = 0
    extra_win_layers = 0

    payload = {
        "slots_path": slots.path,
        "slot_size": slots.size,
        "slot_count": slots.count,
        "seed_size": slots.seed_size,
        "move_indices": move_indices,
        "start_p1_hp": start_p1_hp,
        "start_p2_hp": start_p2_hp,
        "target_match": target_match,
        "dmg_weight": dmg_weight,
        "hurt_weight": hurt_weight,
        "min_p1_hp": min_p1_hp,
    }

    try:
        with SearchContext(payload) as ctx_info:
            for step_i in range(max_steps):
                steps_run = step_i + 1
                write_bank = (step_i + 1) % 2
                tasks = [
                    (p_idx, node[0], slots.slot(write_bank, p_idx * n_moves), node[2], ctx_info)
                    for p_idx, node in enumerate(frontier)
                ]
                batches = pool.map(_expand_parent_worker, tasks, chunksize=1)
                candidates: list[tuple[float, Any, int, list[int], int, int, int, bool]] = []

                for batch in batches:
                    for parent_idx, local_i, score, bucket, done, dead, played, p1_hp, p2_hp in batch:
                        if dead:
                            continue
                        _, p_masks, p_frames, _, _, _ = frontier[parent_idx]
                        c_slot = slots.slot(write_bank, parent_idx * n_moves + local_i)
                        c_masks = p_masks + played
                        c_frames = p_frames + len(played)
                        if done:
                            if best_win is None or p1_hp > best_win[4] or (
                                p1_hp == best_win[4] and c_frames < best_win[3]
                            ):
                                best_win = (score, c_slot, c_masks, c_frames, p1_hp, p2_hp)
                                best_state_bytes = bytes(
                                    slots.mm[c_slot * slots.stride : c_slot * slots.stride + slots.size]
                                )
                        else:
                            candidates.append((score, bucket, c_slot, c_masks, c_frames, p1_hp, p2_hp, done))

                if best_win is not None:
                    if best_win[4] >= min_win_p1_hp or extra_win_layers >= 2:
                        break
                    extra_win_layers += 1

                if not candidates:
                    break

                candidates.sort(key=lambda item: item[0], reverse=True)
                next_frontier: list[tuple[int, list[int], int, float, int, int]] = []
                bucket_counts: dict[Any, int] = {}
                for score, bucket, c_slot, c_masks, c_frames, p1_hp, p2_hp, _ in candidates:
                    cnt = bucket_counts.get(bucket, 0)
                    if cnt >= max_per_bucket:
                        continue
                    bucket_counts[bucket] = cnt + 1
                    next_frontier.append((c_slot, c_masks, c_frames, score, p1_hp, p2_hp))
                    if len(next_frontier) >= width:
                        break
                if not next_frontier:
                    top = candidates[0]
                    next_frontier.append((top[2], top[3], top[4], top[0], top[5], top[6]))

                frontier = next_frontier
                if frontier[0][3] > best_any[3]:
                    best_any = frontier[0]
                    if best_win is None:
                        bs = best_any[0]
                        best_state_bytes = bytes(slots.mm[bs * slots.stride : bs * slots.stride + slots.size])

                if steps_run % 5 == 0 or best_win is not None:
                    top_p1, top_p2 = frontier[0][4], frontier[0][5]
                    min_p2 = min(n[5] for n in frontier)
                    dt = time.monotonic() - t0
                    print(
                        f"  [{label}] step={steps_run:3d}/{max_steps} top_hp={top_p1:3d}/{top_p2:3d} "
                        f"min_p2={min_p2:3d} f={frontier[0][2]:4d} dt={dt:.1f}s",
                        flush=True,
                    )
    finally:
        slots.close()
        if owned:
            pool.close()
            pool.join()

    dt = time.monotonic() - t0
    if best_win is not None:
        info = {
            "won": True,
            "frames": best_win[3],
            "p1_hp": best_win[4],
            "p2_hp": best_win[5],
            "steps": steps_run,
            "elapsed_s": round(dt, 2),
        }
        return True, best_win[2], best_state_bytes, info

    info = {
        "won": False,
        "frames": best_any[2],
        "p1_hp": best_any[4],
        "p2_hp": best_any[5],
        "steps": steps_run,
        "elapsed_s": round(dt, 2),
    }
    return False, best_any[1], best_state_bytes, info


def advance_to_next_combat(
    env: Any,
    *,
    max_frames: int = 3000,
    prev_match: int = 7,
    after_shang_ko2: bool = False,
) -> tuple[str, list[int], Any]:
    """Step idle (no buttons) until next live combat frame, continue, or ending.

    Returns ``(status, masks, snap)`` where status is one of:
    - ``"fight"``: live active combat (``p1_hp > 0``, ``p2_hp > 0``, timer active)
    - ``"continue"``: continue screen hit
    - ``"ending"``: post-Shang Tsung ending/credits sequence
    - ``"timeout"``: max_frames exceeded
    """
    wram = env._wram_arr
    em = env.em
    masks: list[int] = []

    if after_shang_ko2:
        # Let the full Shang Tsung ending + credits roll cleanly with 0 buttons
        for _ in range(max_frames):
            em.step_mask(0)
            masks.append(0)
        return "ending", masks, parse_ram(wram)

    # First wait until any current KO / zero-health frame clears OR we see a live fight
    saw_not_ko = False
    ready_streak = 0
    prev_timer = int(wram[ADDR_TIMER])
    start_p2_x = int(wram[ADDR_P2_X])

    for f in range(max_frames):
        em.step_mask(0)
        masks.append(0)
        p1_hp = int(wram[ADDR_P1_HEALTH])
        p2_hp = int(wram[ADDR_P2_HEALTH])
        timer = int(wram[ADDR_TIMER])
        cont = int(wram[ADDR_CONTINUE_TIMER])
        mc = int(wram[ADDR_MATCH_COUNTER])
        p2_x = int(wram[ADDR_P2_X])

        if cont > 0:
            return "continue", masks, parse_ram(wram)

        if p1_hp > 0 and p2_hp > 0 and timer > 10:
            if not saw_not_ko:
                saw_not_ko = True
                ready_streak = 0
                prev_timer = timer
                start_p2_x = p2_x
            ready_streak += 1
            # For Endurance tag-in (p1_hp < 161, p2_hp == 161, timer < 153), combat resumes quickly!
            if p1_hp < MAX_HEALTH and p2_hp == MAX_HEALTH and ready_streak >= 30:
                return "fight", masks, parse_ram(wram)
            # For standard round start (161/161, timer==153): wait until ~240f of ready
            # OR timer starts ticking (153 -> 152) OR opponent starts moving!
            if timer < prev_timer or (ready_streak >= 180 and abs(p2_x - start_p2_x) >= 4) or ready_streak >= 255:
                return "fight", masks, parse_ram(wram)
        else:
            ready_streak = 0
            saw_not_ko = False

    return "timeout", masks, parse_ram(wram)


def rle_to_masks(rle: tuple[tuple[int, int], ...]) -> list[int]:
    out: list[int] = []
    for mask, count in rle:
        out.extend([mask] * count)
    return out


def masks_to_actions(masks: list[int]) -> np.ndarray:
    arr = np.asarray(masks, dtype=np.uint16)
    bits = ((arr[:, None] >> np.arange(12, dtype=np.uint16)[None, :]) & 1).astype(np.int8)
    return bits


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--width", type=int, default=16)
    parser.add_argument("--max-steps", type=int, default=110)
    parser.add_argument("--stop-after-match", type=int, default=11, help="Stop after beating this match_counter (11=Shang Tsung)")
    parser.add_argument("--resume", action="store_true", help="Resume from latest saved checkpoint in scratch/arcade_tail")
    parser.add_argument("--ending-frames", type=int, default=4200, help="Idle frames to record after Shang Tsung final KO")
    args = parser.parse_args()

    jobs = max(1, min(4, args.jobs))
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    pin_path = GAME_DIR / "scratch" / "e1_pin.state"
    if not pin_path.exists():
        raise FileNotFoundError(f"Missing {pin_path}; create Endurance 1 pin first.")

    factory = SnesFastFactory(ROM_PATH, skip_dsp=False)
    env = make_fast_env(ROM_PATH, skip_dsp=False)

    ckpt_json = SCRATCH_DIR / "progress.json"
    ckpt_state = SCRATCH_DIR / "latest.state"
    ckpt_masks = SCRATCH_DIR / "tail_masks.npy"

    if args.resume and ckpt_json.exists() and ckpt_state.exists() and ckpt_masks.exists():
        progress = json.loads(ckpt_json.read_text(encoding="utf-8"))
        tail_masks: list[int] = np.load(ckpt_masks).tolist()
        env.em.set_state(ckpt_state.read_bytes())
        print(
            f"[resume] loaded {len(tail_masks)} tail frames, {len(progress['rounds'])} rounds solved",
            flush=True,
        )
    else:
        progress = {
            "prefix_frames": NATURAL_THROUGH_FIGHT7_FRAMES,
            "rounds": [],
            "match_kos": {},
        }
        tail_masks = []
        env.em.set_state(pin_path.read_bytes())
        print(f"[start] loaded {pin_path} (prefix={NATURAL_THROUGH_FIGHT7_FRAMES} frames)", flush=True)

    try:
        while True:
            snap = parse_ram(env._wram_arr)
            cur_match = snap.match_counter
            match_kos: dict[str, int] = progress["match_kos"]

            # Check if we already beat stop_after_match (2 KOs on match 11 = Shang Tsung!)
            if match_kos.get(str(args.stop_after_match), 0) >= 2:
                print(
                    f"[done] Beat match {args.stop_after_match} ({match_kos[str(args.stop_after_match)]} KOs)!",
                    flush=True,
                )
                break

            # Advance to next live combat
            t_adv0 = time.monotonic()
            status, adv_masks, snap = advance_to_next_combat(env, max_frames=2600, prev_match=cur_match)
            tail_masks.extend(adv_masks)
            print(
                f"[advance] status={status} +{len(adv_masks)}f (total_tail={len(tail_masks)}) "
                f"m={snap.match_counter} p2={snap.p2_character}/{char_name(snap.p2_character)} "
                f"hp={snap.p1_health}/{snap.p2_health} r={snap.p1_rounds}-{snap.p2_rounds} t={snap.timer} "
                f"({time.monotonic() - t_adv0:.1f}s)",
                flush=True,
            )
            if status != "fight":
                print(f"[STOP] Unexpected advance status={status}", flush=True)
                return 1

            m_id = snap.match_counter
            opp_name = char_name(snap.p2_character)
            round_num = len(progress["rounds"]) + 1
            label = f"R{round_num}:M{m_id}_{opp_name}"

            # Save portable state before this round
            round_start_state = env.em.get_state()
            p1_hp0 = snap.p1_health
            p2_hp0 = snap.p2_health

            # Tune min_win_p1_hp: require higher HP on Endurance opp 1 in case of tag-in,
            # more relaxed on Goro (m=10) & Shang Tsung (m=11)
            min_win_hp = 60 if m_id in (7, 9) else 25
            width = args.width
            max_steps = args.max_steps
            if m_id >= 10:  # Goro / Shang Tsung: slightly wider beam!
                width = max(width, 20)
                max_steps = max(max_steps, 140)

            won, round_masks, _, info = search_ko_round(
                round_start_state,
                factory=factory,
                start_p1_hp=p1_hp0,
                start_p2_hp=p2_hp0,
                target_match=m_id,
                jobs=jobs,
                width=width,
                max_steps=max_steps,
                min_win_p1_hp=min_win_hp,
                label=label,
            )

            # Retry once with wider beam and higher aggression if first search didn't KO
            if not won:
                print(f"  [{label}] retrying with width={width + 12}, dmg_weight=6.0, hurt_weight=2.0...", flush=True)
                won, round_masks, _, info = search_ko_round(
                    round_start_state,
                    factory=factory,
                    start_p1_hp=p1_hp0,
                    start_p2_hp=p2_hp0,
                    target_match=m_id,
                    jobs=jobs,
                    width=width + 12,
                    max_steps=max_steps + 40,
                    dmg_weight=6.0,
                    hurt_weight=2.0,
                    min_win_p1_hp=1,
                    label=f"{label}_retry",
                )

            if not won:
                print(f"[FAILED] Could not KO {label}: {info}", flush=True)
                return 1

            # Replay exact round_masks on main env so state is guaranteed bit-exact
            env.em.set_state(round_start_state)
            for m in round_masks:
                env.em.step_mask(m)
            tail_masks.extend(round_masks)
            end_snap = parse_ram(env._wram_arr)

            # Track KOs per match_counter (and also Endurance tag-ins if p1_hp < 161 on next fight!)
            k_key = str(m_id)
            match_kos[k_key] = match_kos.get(k_key, 0) + 1
            rec = {
                "round_idx": round_num,
                "match_counter": m_id,
                "p2_char": snap.p2_character,
                "p2_name": opp_name,
                "start_hp": [p1_hp0, p2_hp0],
                "end_hp": [end_snap.p1_health, end_snap.p2_health],
                "end_rounds": [end_snap.p1_rounds, end_snap.p2_rounds],
                "round_frames": len(round_masks),
                "total_frame": NATURAL_THROUGH_FIGHT7_FRAMES + len(tail_masks),
                "search_info": info,
            }
            progress["rounds"].append(rec)

            # Checkpoint after every KO!
            np.save(ckpt_masks, np.asarray(tail_masks, dtype=np.uint16))
            ckpt_state.write_bytes(env.em.get_state())
            ckpt_json.write_text(json.dumps(progress, indent=2) + "\n", encoding="utf-8")

            print(
                f"[KO!] {label} frames={len(round_masks)} end_hp={end_snap.p1_health}/{end_snap.p2_health} "
                f"m_kos={match_kos[k_key]} total_frame={rec['total_frame']} ({info['elapsed_s']}s)",
                flush=True,
            )

            # If we just got the 2nd KO on Shang Tsung (match 11), record the ending!
            if m_id == 11 and match_kos.get("11", 0) >= 2:
                print(f"[SHANG TSUNG DEFEATED!] Recording {args.ending_frames} ending/credits frames...", flush=True)
                _, end_masks, fin_snap = advance_to_next_combat(
                    env, max_frames=args.ending_frames, prev_match=11, after_shang_ko2=True
                )
                tail_masks.extend(end_masks)
                progress["ending_frames"] = len(end_masks)
                progress["final_total_frames"] = NATURAL_THROUGH_FIGHT7_FRAMES + len(tail_masks)
                progress["final_snap"] = {
                    "match_counter": fin_snap.match_counter,
                    "game_mode": fin_snap.game_mode,
                    "p1_character": fin_snap.p1_character,
                    "p2_character": fin_snap.p2_character,
                    "screen": fin_snap.screen.name,
                }
                np.save(ckpt_masks, np.asarray(tail_masks, dtype=np.uint16))
                ckpt_state.write_bytes(env.em.get_state())
                ckpt_json.write_text(json.dumps(progress, indent=2) + "\n", encoding="utf-8")
                break
    finally:
        shutdown_pools()

    print(
        f"\n[COMPLETE] Total tail frames: {len(tail_masks)} | "
        f"Grand total from power-on: {NATURAL_THROUGH_FIGHT7_FRAMES + len(tail_masks)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
