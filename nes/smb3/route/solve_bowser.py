"""Bowser final boss fight + Princess Toadstool rescue + full credits solver."""

from __future__ import annotations

import os
import sys

os.environ.setdefault("PYGLET_HEADLESS", "1")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np

from smb3.route import ram_extra as rx
from smb3.route.pipeline import (
    SNAPS_DIR,
    factory,
    load_state,
    load_tape,
    make_smb3_env,
    save_segment,
)
from retro_harness.search import beam_search, chord
from retro_harness.segment_runner import save_rgb_png


def count_pit_bricks_broken(ram: bytes | np.ndarray) -> tuple[int, int, int]:
    """Return (total_broken_in_pit_cols_4_to_10, max_col_depth_0_to_3, best_col_x)."""
    base = 0x0800 + 14 * 0x1B0
    broken = 0
    max_depth = 0
    best_col = 7
    for c in range(4, 11):
        depth = 0
        for r in (23, 24, 25):
            if ram[base + r * 16 + c] != 0x9C:
                broken += 1
                depth += 1
        if depth > max_depth:
            max_depth = depth
            best_col = c
    return broken, max_depth, 3584 + best_col * 16 + 8


def eval_bowser_stage(ram: bytes, frame: int, ctx: dict) -> tuple[float, tuple, bool, bool]:
    """Multi-stage Bowser killer: target_depth=1 -> 2 -> 3 (falls into pit -> door opens!)."""
    if rx.is_dead(ram, ctx["lives0"]):
        return -1e9, None, False, True
    x = rx.player_x(ram)
    y = rx.player_y(ram)
    if ram[rx.ADDR_X_HI] >= 0x18 or y > 395:
        return -1e9, None, False, True

    broken, max_depth, best_cx = count_pit_bricks_broken(ram)
    # Bowser is in obj slot 4 (X in 3584..3840)
    bx = int(ram[0x0076 + 4]) * 256 + int(ram[0x0091 + 4])
    by = rx.s8(int(ram[0x0088 + 4])) * 256 + int(ram[0x00A3 + 4])
    door_tile = ram[0x0800 + 14 * 0x1B0 + 21 * 16 + 14]
    door_open = door_tile != 0x97

    target_depth = ctx["target_depth"]
    # Also count cols with depth >= target_depth (Bowser is 2-3 tiles wide, needs a 2-tile wide hole at depth 3!)
    base = 0x0800 + 14 * 0x1B0
    wide_deep = 0
    for c in range(4, 11):
        d = sum(1 for r in (23, 24, 25) if ram[base + r * 16 + c] != 0x9C)
        if d >= target_depth:
            wide_deep += 1

    if ctx.get("require_kill"):
        # Bowser falls through the hole (by > 405 or door_open or auto_control != 0)!
        if door_open or (max_depth >= 3 and (by > 405 or by < 0 or bx < 3584 or ram[rx.ADDR_AUTO_CONTROL] != 0)):
            return 1_000_000.0 - frame, None, True, False
    else:
        if max_depth >= target_depth and wide_deep >= 2:
            return 1_000_000.0 - frame, None, True, False

    # Strongly reward deepening the hole in cols 4..10 + keeping Mario near the target column to bait Bowser's stomp!
    bait_x = best_cx if max_depth > 0 else 3696
    bait_bonus = max(0.0, 200.0 - abs(x - bait_x) * 1.2)
    bowser_fall_bonus = max(0, by - 320) * 25.0 if max_depth >= 3 else 0.0
    score = (
        max_depth * 12000.0
        + wide_deep * 2500.0
        + broken * 1200.0
        + bowser_fall_bonus
        + bait_bonus
        - frame * 0.4
    )
    vx_b = rx.s8(ram[rx.ADDR_X_VEL]) // 16
    bucket = (max_depth, min(wide_deep, 5), min(broken, 20), (x - 3584) // 16, int(ram[rx.ADDR_IN_AIR]), vx_b)
    return score, bucket, False, False


def eval_bowser_cols78(ram: bytes, frame: int, ctx: dict) -> tuple[float, tuple, bool, bool]:
    """Focus Bowser's stomps directly on cols 7..8 (already broken at r23 in 13g1_bowser_leg1!)."""
    if rx.is_dead(ram, ctx["lives0"]):
        return -1e9, None, False, True
    x = rx.player_x(ram)
    y = rx.player_y(ram)
    if ram[rx.ADDR_X_HI] >= 0x18 or y > 395:
        return -1e9, None, False, True

    base = 0x0800 + 14 * 0x1B0
    # Count bricks broken specifically in cols 7 & 8 (and adjacent 6, 9 as minor helper)
    c78_r24 = int(ram[base + 24 * 16 + 7] != 0x9C) + int(ram[base + 24 * 16 + 8] != 0x9C)
    c78_r25 = int(ram[base + 25 * 16 + 7] != 0x9C) + int(ram[base + 25 * 16 + 8] != 0x9C)
    # Also check ANY 2-wide hole reaching r24 or r25 in cols 4..10!
    r24_cols = [c for c in range(4, 11) if ram[base + 24 * 16 + c] != 0x9C]
    r25_cols = [c for c in range(4, 11) if ram[base + 25 * 16 + c] != 0x9C]
    bx = int(ram[0x0076 + 4]) * 256 + int(ram[0x0091 + 4])
    by = rx.s8(int(ram[0x0088 + 4])) * 256 + int(ram[0x00A3 + 4])
    door_open = ram[base + 21 * 16 + 14] != 0x97

    stage = ctx["stage"]  # 2 = break r24 (2 cols), 3 = break r25 & drop Bowser!
    if stage == 2:
        if len(r24_cols) >= 2:
            return 1_000_000.0 - frame, None, True, False
    else:
        if door_open or (len(r25_cols) >= 2 and (by > 405 or by < 0 or bx < 3584 or ram[rx.ADDR_AUTO_CONTROL] != 0)):
            return 1_000_000.0 - frame, None, True, False

    # Bait Bowser right over cols 7..8 (x=3704..3712)!
    # Reward Mario staying near x=3704 when Bowser is high/about to pick target, or dodging cleanly!
    target_x = 3704 if len(r24_cols) == 0 else (3584 + r24_cols[0] * 16 + 12)
    bowser_align = max(0.0, 400.0 - abs(bx - target_x) * 4.0) if by < 300 else 0.0
    mario_align = max(0.0, 200.0 - abs(x - target_x) * 1.5)
    bowser_drop = max(0, by - 320) * 30.0 if len(r25_cols) >= 2 else 0.0
    score = (
        len(r25_cols) * 25000.0
        + len(r24_cols) * 10000.0
        + c78_r25 * 8000.0
        + c78_r24 * 4000.0
        + bowser_drop
        + bowser_align
        + mario_align
        - frame * 0.4
    )
    vx_b = rx.s8(ram[rx.ADDR_X_VEL]) // 16
    bucket = (len(r25_cols), len(r24_cols), (x - 3584) // 16, int(ram[rx.ADDR_IN_AIR]), vx_b, by // 48)
    return score, bucket, False, False


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "beat_bowser"
    if mode == "finish_bowser":
        st_cur = load_state("13g1_bowser_leg1")
        all_acts = [load_tape("13g1_bowser_leg1")]
        chords = ("R+B", "R+B+A", "R+A", "R", "L+B", "L+B+A", "L+A", "L", "A", "-")
        c_i = chord("-", system="nes")

        for stage, max_st in [(2, 70), (3, 85)]:
            res = beam_search(
                st_cur,
                factory(),
                eval_bowser_cols78,
                chords,
                system="nes",
                chunk=10,
                width=32,
                max_steps=max_st,
                jobs=4,
                user_ctx={"lives0": 5, "stage": stage},
                early_check_every=5,
                stop_on_first=True,
                log_every=15,
            )
            env = make_smb3_env(render_mode="rgb_array")
            env.reset()
            env.em.set_state(res.final_state)
            env.em.set_button_mask(c_i)
            env.em.step()
            env.data.update_ram()
            rr = env.get_ram()
            br, dp, _ = count_pit_bricks_broken(rr)
            bx = int(rr[0x76 + 4]) * 256 + int(rr[0x91 + 4])
            by = rx.s8(int(rr[0x88 + 4])) * 256 + int(rr[0xA3 + 4])
            dtile = rr[0x0800 + 14 * 0x1B0 + 21 * 16 + 14]
            print(
                f"BOWSER STAGE {stage}: found={res.found} frames={res.frames} dt={res.elapsed_s:.1f}s "
                f"-> Mario=({rx.player_x(rr)},{rx.player_y(rr)}) Bowser=({bx},{by}) "
                f"broken={br} depth={dp} door={hex(dtile)} lives={rr[rx.ADDR_LIVES]}"
            )
            save_rgb_png(env.em.get_screen(), SNAPS_DIR / f"bowser_stage{stage}.png")
            env.close()
            all_acts.append(res.actions)
            st_cur = res.final_state
            save_segment(f"13g{stage}_bowser_stage{stage}", np.concatenate(all_acts, axis=0), st_cur)
            if not res.found:
                print(f"Stage {stage} did not finish early!")
                return

        # BOWSER IS DEAD!! Walk right across the pit into Peach's Door -> PRINCESS TOADSTOOL!!
        env = make_smb3_env(render_mode="rgb_array")
        env.reset()
        env.em.set_state(st_cur)
        end_acts = []
        for f in range(420):
            env.data.update_ram()
            r = env.get_ram()
            x, y = rx.player_x(r), rx.player_y(r)
            if f < 90:
                a = c_i
            elif x < 3788:
                # Leap cleanly over the hole onto right stone ledge!
                a = chord("R+B+A", system="nes") if (3640 <= x <= 3765) else chord("R+B", system="nes")
            elif x < 3808:
                a = chord("R", system="nes")
            else:
                a = chord("U", system="nes") if (f % 16) < 8 else chord("R", system="nes")
            env.em.set_button_mask(a)
            env.em.step()
            end_acts.append(a)
            if f in (120, 220, 320, 419):
                save_rgb_png(env.em.get_screen(), SNAPS_DIR / f"peach_walk_f{f}.png")
                print(f"  Peach walk f={f}: x={x} y={y} auto={r[rx.ADDR_AUTO_CONTROL]} CE={r[0xCE]} world={r[rx.ADDR_WORLD]}")
        all_acts.append(np.asarray(end_acts, dtype=np.int8))
        full_bc = np.concatenate([load_tape("13a_enter_bowser_castle")] + all_acts, axis=0)
        save_segment("13_bowser_castle_win", full_bc, env.em.get_state())
        env.close()
    elif mode == "beat_bowser":
        # 1. Walk Mario right into the arena from 13f_bowser_fight_start (x=3600 -> 3685)
        env = make_smb3_env(render_mode="rgb_array")
        env.reset()
        env.em.set_state(load_state("13f_bowser_fight_start"))
        intro_acts = []
        c_r = chord("R+B", system="nes")
        c_i = chord("-", system="nes")
        for _ in range(90):
            env.data.update_ram()
            x = rx.player_x(env.get_ram())
            a = c_r if x < 3685 else c_i
            env.em.set_button_mask(a)
            env.em.step()
            intro_acts.append(a)
        st_cur = env.em.get_state()
        env.close()

        all_acts = [load_tape("13f_bowser_fight_start"), np.asarray(intro_acts, dtype=np.int8)]
        chords = ("R+B", "R+B+A", "R+A", "R", "L+B", "L+B+A", "L+A", "L", "A", "-")

        # Leg 1: Smash row 1 (depth >= 1)
        # Leg 2: Smash row 2 (depth >= 2)
        # Leg 3: Smash row 3 & drop Bowser into the pit!
        for leg_i, (td, req_kill, max_st) in enumerate([(1, False, 55), (2, False, 65), (3, True, 75)], start=1):
            res = beam_search(
                st_cur,
                factory(),
                eval_bowser_stage,
                chords,
                system="nes",
                chunk=10,
                width=30,
                max_steps=max_st,
                jobs=4,
                user_ctx={"lives0": 5, "target_depth": td, "require_kill": req_kill},
                early_check_every=5,
                stop_on_first=True,
                log_every=15,
            )
            env = make_smb3_env(render_mode="rgb_array")
            env.reset()
            env.em.set_state(res.final_state)
            env.em.set_button_mask(c_i)
            env.em.step()
            env.data.update_ram()
            rr = env.get_ram()
            br, dp, bcx = count_pit_bricks_broken(rr)
            bx = int(rr[0x76 + 4]) * 256 + int(rr[0x91 + 4])
            by = rx.s8(int(rr[0x88 + 4])) * 256 + int(rr[0xA3 + 4])
            dtile = rr[0x0800 + 14 * 0x1B0 + 21 * 16 + 14]
            print(
                f"BOWSER LEG {leg_i} (depth={td}, kill={req_kill}): found={res.found} frames={res.frames} "
                f"dt={res.elapsed_s:.1f}s -> Mario=({rx.player_x(rr)},{rx.player_y(rr)}) Bowser=({bx},{by}) "
                f"broken={br} depth={dp} door={hex(dtile)} lives={rr[rx.ADDR_LIVES]}"
            )
            save_rgb_png(env.em.get_screen(), SNAPS_DIR / f"bowser_leg{leg_i}.png")
            env.close()
            all_acts.append(res.actions)
            st_cur = res.final_state
            save_segment(f"13g{leg_i}_bowser_leg{leg_i}", np.concatenate(all_acts, axis=0), st_cur)
            if not res.found:
                print(f"Leg {leg_i} did not finish early; stopping here to inspect!")
                return

        # 4. BOWSER IS DEAD!! Wait for door to open, walk right into Peach's Door, rescue Princess Toadstool & watch FULL CREDITS!!
        env = make_smb3_env(render_mode="rgb_array")
        env.reset()
        env.em.set_state(st_cur)
        end_acts = []
        # Wait ~90f for Bowser's fall + door unlock cutscene, then jump/walk right to x=3808 and press U / walk through door!
        for f in range(420):
            env.data.update_ram()
            r = env.get_ram()
            x, y = rx.player_x(r), rx.player_y(r)
            if f < 80:
                a = c_i
            elif x < 3788:
                # Jump over the pit hole in cols 4..10 to reach the right stone ledge (x >= 3776)!
                a = chord("R+B+A", system="nes") if (x >= 3630 and x <= 3765) else chord("R+B", system="nes")
            elif x < 3808:
                a = chord("R", system="nes")
            else:
                a = chord("U", system="nes") if (f % 16) < 8 else chord("R", system="nes")
            env.em.set_button_mask(a)
            env.em.step()
            end_acts.append(a)
            if f in (120, 220, 320, 419):
                save_rgb_png(env.em.get_screen(), SNAPS_DIR / f"peach_walk_f{f}.png")
                print(f"  Peach walk f={f}: x={x} y={y} auto={r[rx.ADDR_AUTO_CONTROL]} CE={r[0xCE]} world={r[rx.ADDR_WORLD]}")

        # Save after Peach rescue trigger!
        all_acts.append(np.asarray(end_acts, dtype=np.int8))
        full_bc = np.concatenate(all_acts, axis=0)
        # Note: 13f_bowser_fight_start starts from 13a_enter_bowser_castle! So prepend 13a_enter_bowser_castle for full 13_bowser_castle!
        save_segment("13_bowser_castle_win", np.concatenate([load_tape("13a_enter_bowser_castle"), full_bc], axis=0), env.em.get_state())
        env.close()


if __name__ == "__main__":
    main()
