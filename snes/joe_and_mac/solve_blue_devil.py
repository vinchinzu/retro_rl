"""Fast single-process reactive-parametric solver for Joe & Mac Stage 12 True Final Boss (Blue Devil, 80 HP)."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from joe_and_mac.route_builder import (
    BUILD_DIR,
    dump_screenshot,
    jm_snapshot,
    load_segment,
    make_jm_fast_env,
    save_segment,
    u16,
)
from retro_harness.search import chord

ACT_L = chord("L")
ACT_R = chord("R")
ACT_U = chord("U")
ACT_NOP = chord("-")
ACT_UB = chord("U+B")
ACT_LUB = chord("L+U+B")
ACT_RUB = chord("R+U+B")
ACT_UY = chord("U+Y")
ACT_LY = chord("L+Y")
ACT_RY = chord("R+Y")
ACT_LB = chord("L+B")
ACT_RB = chord("R+B")


def reactive_step(
    wram: memoryview,
    f: int,
    *,
    x_off: int,
    peak_y: int,
    low_mode: int,
    low_dx: int,
    invuln_tx: int,
    fire_mod: int,
    jump_dodge: int,
) -> np.ndarray:
    """Compute one Clean SNES input frame from WRAM observations."""
    x = u16(wram, 0x0803)
    y = u16(wram, 0x0806)
    vy = u16(wram, 0x0816)
    bx = u16(wram, 0x1103)
    by = u16(wram, 0x1106)
    b111d = int(wram[0x111D])

    # When boss is invulnerable after taking a hit, reposition to invuln_tx (avoiding fireballs/swoops)
    if b111d >= 64 and invuln_tx > 0:
        if jump_dodge == 1 and (f % 48) < 10 and y == 207:
            return ACT_LB if x > invuln_tx else ACT_RB
        if x > invuln_tx + 6:
            return ACT_L
        if x < invuln_tx - 6:
            return ACT_R
        return ACT_NOP

    # Boss swooped low (y > 105)
    if by > 105 and low_mode != 0:
        if low_mode == 1:
            tx = bx - low_dx
        elif low_mode == 2:
            tx = bx + low_dx
        else:
            tx = (bx - low_dx) if bx >= 2944 else (bx + low_dx)
        tx = max(2836, min(3052, tx))
        if abs(x - tx) > 8:
            if jump_dodge == 2 and abs(x - bx) < 40 and y == 207:
                return ACT_LUB if tx < x else ACT_RUB
            return ACT_L if x > tx else ACT_R
        if (f % fire_mod) == 0:
            return ACT_RY if bx > x else ACT_LY
        return ACT_R if bx > x else ACT_L

    # Boss is high (or low_mode == 0: jump-attack regardless!)
    tx = max(2836, min(3052, bx + x_off))
    if abs(x - tx) > 8:
        if y < 207:
            if y <= peak_y and (f % fire_mod) == 0:
                return ACT_UY
            return ACT_L if x > tx else ACT_R
        return ACT_L if x > tx else ACT_R
    if y == 207:
        return ACT_UB
    if y > peak_y and (vy == 0 or vy > 32768):
        return ACT_UB
    if y <= peak_y + 4:
        return ACT_UY if (f % fire_mod) == 0 else ACT_U
    return ACT_U


def rollout_policy(
    env: Any,
    start_state: bytes,
    params: dict[str, int],
    max_frames: int,
    min_hp: int,
) -> tuple[int, int, int, bytes | None, list[np.ndarray]]:
    """Run one reactive rollout from start_state; return best (dmg, hp, best_f, best_state, acts[:best_f])."""
    env.em.set_state(start_state)
    w = env.wram
    start_bhp = int(w[0x111C])
    start_hp = int(w[0x081C])
    acts: list[np.ndarray] = []

    best_score = -1e9
    best_dmg = 0
    best_hp = start_hp
    best_f = 0
    best_state: bytes | None = None

    for f in range(1, max_frames + 1):
        act = reactive_step(w, f, **params)
        env.step(act)
        acts.append(act)
        hp = int(w[0x081C])
        lives = int(w[0x0822])
        mode = int(w[0x0081])
        bhp = int(w[0x111C])
        if lives < 0 or hp < min_hp or mode == 29:
            break
        dmg = start_bhp - bhp
        if bhp == 0 or mode != 12:
            # Boss dead!! Return immediately!
            return dmg, hp, f, env.em.get_state(), acts
        # Prefer snapshots right on or after dealing damage with high HP!
        # Give a bonus for being grounded or safe distance when checkpointing
        y = u16(w, 0x0806)
        sc = 220.0 * dmg + 260.0 * hp - 0.05 * f + (8.0 if y == 207 else 0.0)
        if dmg > 0 and sc > best_score:
            best_score = sc
            best_dmg = dmg
            best_hp = hp
            best_f = f
            best_state = env.em.get_state()

    return best_dmg, best_hp, best_f, best_state, acts[:best_f]


def build_candidate_params() -> list[dict[str, int]]:
    """Compact diverse grid of reactive tactics (~90 trials -> <3s total on 1 core!)."""
    grid: list[dict[str, int]] = []
    for x_off in (-20, -10, 0, 10, 18, 26):
        for peak_y in (110, 118):
            for low_mode, low_dx in ((0, 0), (3, 65), (3, 85), (1, 75), (2, 75)):
                for invuln_tx in (0, 2850, 2944, 3035):
                    grid.append(
                        {
                            "x_off": x_off,
                            "peak_y": peak_y,
                            "low_mode": low_mode,
                            "low_dx": low_dx,
                            "invuln_tx": invuln_tx,
                            "fire_mod": 4,
                            "jump_dodge": 0,
                        }
                    )
    # Also add a few fire_mod=3 and jump_dodge variants
    for x_off in (-16, 0, 16, 24):
        for invuln_tx in (2845, 2944, 3040):
            for jd in (1, 2):
                grid.append(
                    {
                        "x_off": x_off,
                        "peak_y": 112,
                        "low_mode": 3,
                        "low_dx": 75,
                        "invuln_tx": invuln_tx,
                        "fire_mod": 3,
                        "jump_dodge": jd,
                    }
                )
    return grid


def main() -> None:
    _, cur_state, _ = load_segment("45b_s12_blue_wait")
    env = make_jm_fast_env(cur_state)
    grid = build_candidate_params()
    parts: list[np.ndarray] = []
    t0 = time.monotonic()
    print(f"[blue_devil] Starting reactive search ({len(grid)} policies/wave) bhp={env.wram[0x111C]} hp={env.wram[0x081C]}", flush=True)

    found = False
    for wave in range(1, 35):
        env.em.set_state(cur_state)
        cur_bhp = int(env.wram[0x111C])
        cur_hp = int(env.wram[0x081C])
        if cur_bhp == 0 or env.wram[0x0081] != 12:
            found = True
            break

        # First try ZERO damage taken (min_hp = cur_hp); if none deals >= 3 dmg, relax by 1 HP at a time!
        best = None
        for hp_loss_allow in (0, 1, 2, 4):
            min_hp = max(1, cur_hp - hp_loss_allow)
            cand_best = None
            for p in grid:
                dmg, hp, bf, bst, bacts = rollout_policy(env, cur_state, p, max_frames=700, min_hp=min_hp)
                if bst is None or dmg <= 0:
                    continue
                # Rank by: kill first, then (dmg * 200 + hp * 300 - 0.1 * bf)
                killed = (cur_bhp - dmg) <= 0
                rank = (1 if killed else 0, dmg * 200.0 + hp * 350.0 - 0.1 * bf)
                if cand_best is None or rank > cand_best[0]:
                    cand_best = (rank, dmg, hp, bf, bst, bacts, p)
                if killed and hp >= cur_hp - hp_loss_allow:
                    break
            if cand_best is not None and (cand_best[1] >= 3 or (cur_bhp - cand_best[1]) <= 0 or hp_loss_allow >= 2):
                best = cand_best
                break

        if best is None:
            # Try longer window (1200f) in case boss is in a long animation!
            print(f"[w{wave}] No hit in 700f, trying 1400f window...", flush=True)
            for hp_loss_allow in (0, 1, 2, 5):
                min_hp = max(1, cur_hp - hp_loss_allow)
                for p in grid:
                    dmg, hp, bf, bst, bacts = rollout_policy(env, cur_state, p, max_frames=1400, min_hp=min_hp)
                    if bst is None or dmg <= 0:
                        continue
                    killed = (cur_bhp - dmg) <= 0
                    rank = (1 if killed else 0, dmg * 200.0 + hp * 350.0 - 0.05 * bf)
                    if best is None or rank > best[0]:
                        best = (rank, dmg, hp, bf, bst, bacts, p)
                if best is not None:
                    break

        if best is None:
            print(f"[w{wave}] Stalled at bhp={cur_bhp} hp={cur_hp}!", flush=True)
            break

        _, dmg, hp, bf, bst, bacts, bp = best
        parts.append(np.stack(bacts))
        cur_state = bst
        env.em.set_state(cur_state)
        new_bhp = int(env.wram[0x111C])
        new_hp = int(env.wram[0x081C])
        tot_f = sum(len(x) for x in parts)
        print(
            f"[w{wave:2d}] bhp: {cur_bhp:2d}->{new_bhp:2d} (-{dmg:2d}) | hp: {cur_hp}->{new_hp} | "
            f"+{bf:4d}f (tot={tot_f:5d}f) | dt={time.monotonic()-t0:5.1f}s | p={bp}",
            flush=True,
        )
        save_segment(
            "46_blue_devil",
            np.concatenate(parts, axis=0),
            cur_state,
            {"snap": jm_snapshot(env.wram), "bhp": new_bhp},
        )
        if new_bhp == 0 or env.wram[0x0081] != 12:
            found = True
            break

    dump_screenshot(cur_state, BUILD_DIR / "s12_blue_devil_end.png")
    if not found:
        print("Blue Devil not finished yet!", flush=True)
        return

    print("TRUE FINAL BOSS (BLUE DEVIL) DEFEATED!! Capturing Ending & Credits!", flush=True)
    env.em.set_state(cur_state)
    nop = ACT_NOP
    end_acts: list[np.ndarray] = []
    for f in range(1, 12001):
        env.step(nop)
        end_acts.append(nop)
        if f in (300, 600, 1000, 1500, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 11000, 12000):
            print(
                f"  true_ending f={f:5d}: {jm_snapshot(env.wram)} "
                f"b1100={(env.wram[0x1100], env.wram[0x1101], env.wram[0x111C])}",
                flush=True,
            )
            dump_screenshot(env.em.get_state(), BUILD_DIR / f"true_ending_{f:05d}.png")
    save_segment("47_ending_credits", np.stack(end_acts), env.em.get_state(), {"snap": jm_snapshot(env.wram)})


if __name__ == "__main__":
    main()
