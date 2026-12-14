"""Reusable World 8 stage solvers (autoscrollers, boss rooms, standard levels, mazes)."""

from __future__ import annotations

import os
from typing import Any, Sequence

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
    replay_from_power_on,
    save_segment,
)
from retro_harness.search import beam_search, chord
from retro_harness.segment_runner import save_rgb_png


def map_hop(env, acts: list[np.ndarray], direction: str, settle: int = 55) -> None:
    c_dir = chord(direction, system="nes")
    c_i = chord("-", system="nes")
    for _ in range(8):
        env.em.set_button_mask(c_dir)
        env.em.step()
        acts.append(c_dir)
    for _ in range(settle):
        env.em.set_button_mask(c_i)
        env.em.step()
        acts.append(c_i)


def enter_stage_from_map(env, acts: list[np.ndarray], max_wait: int = 350) -> None:
    c_a = chord("A", system="nes")
    c_i = chord("-", system="nes")
    for _ in range(3):
        for _ in range(2):
            env.em.set_button_mask(c_a)
            env.em.step()
            acts.append(c_a)
        for _ in range(8):
            env.em.set_button_mask(c_i)
            env.em.step()
            acts.append(c_i)
    for f in range(max_wait):
        env.em.set_button_mask(c_i)
        env.em.step()
        acts.append(c_i)
        env.data.update_ram()
        r = env.get_ram()
        if f > 50 and rx.is_in_level(r) and rx.player_x(r) > 0:
            for _ in range(12):
                env.em.set_button_mask(c_i)
                env.em.step()
                acts.append(c_i)
            return


def wait_return_to_map(env, acts: list[np.ndarray], max_wait: int = 1200) -> bool:
    c_i = chord("-", system="nes")
    for f in range(max_wait):
        env.em.set_button_mask(c_i)
        env.em.step()
        acts.append(c_i)
        env.data.update_ram()
        r = env.get_ram()
        if f > 100 and rx.is_map_ready(r):
            return True
    return False


def eval_autoscroll(ram: bytes, frame: int, ctx: dict[str, Any]) -> tuple[float, Any, bool, bool]:
    """Survive an autoscroller (Tank 1, Battleship, Airship, Tank 2) and enter the end pipe!"""
    lives0 = ctx["lives0"]
    if rx.is_dead(ram, lives0):
        return -1e9, None, False, True
    x = rx.player_x(ram)
    y = rx.player_y(ram)
    sx = rx.scroll_x(ram)
    min_pipe_frame = ctx.get("min_pipe_frame", 600)
    # Detect entering boss room via end pipe! (x resets < 200 and sx == 0 after autoscroll progressed!)
    if frame >= min_pipe_frame and ram[rx.ADDR_X_HI] == 0 and x < 200 and sx < 64:
        return 1_000_000.0 + int(ram[rx.ADDR_SUIT]) * 1000.0 - frame, None, True, False
    if ram[rx.ADDR_X_HI] >= 0x18:
        return -1e9, None, False, True
    if y > ctx.get("max_y", 452):
        return -1e9, None, False, True
    suit = int(ram[rx.ADDR_SUIT])
    # Stay safely in the right half of the scrolling screen (rel_x ~ 130..215) to never get crushed!
    rel_x = x - sx
    edge_pen = 0.0
    if rel_x < 88:
        edge_pen = (88 - rel_x) * 18.0
    if rel_x < 44:
        edge_pen += (44 - rel_x) * 40.0
    # Near end of autoscroll (sx >= target_sx), push right toward the pipe!
    target_sx = ctx.get("target_sx", 2800)
    end_bonus = 0.0
    if sx >= target_sx:
        end_bonus = x * 2.0 + (400.0 if ram[rx.ADDR_PIPE_MOVE] != 0 else 0.0)
    # Prefer keeping powerup & staying high on decks/tanks
    suit_bonus = suit * 450.0
    elev_bonus = max(0, 380 - y) * 1.2
    score = float(sx) * 4.0 + min(rel_x, 215) * 2.0 + suit_bonus + elev_bonus + end_bonus - edge_pen
    bucket = (rel_x // 28, y // 32, min(suit, 3))
    done = False
    if ctx.get("stop_at_x") and x >= ctx["stop_at_x"]:
        done = True
    return score, bucket, done, False


def eval_platform_right(ram: bytes, frame: int, ctx: dict[str, Any]) -> tuple[float, Any, bool, bool]:
    """Generic right-progress beam search for standard levels (8-1, 8-2, Hand Traps)."""
    lives0 = ctx["lives0"]
    if rx.is_dead(ram, lives0):
        return -1e9, None, False, True
    x = rx.player_x(ram)
    y = rx.player_y(ram)
    # Goal card / auto-control completion
    if ram[rx.ADDR_AUTO_CONTROL] != 0 and x >= ctx.get("min_goal_x", 1500):
        return 1_000_000.0 + int(ram[rx.ADDR_SUIT]) * 1000.0 - frame, None, True, False
    # Pipe/door transition completion if requested
    if ctx.get("done_on_room_reset") and frame >= ctx.get("min_reset_frame", 120) and ram[rx.ADDR_X_HI] == 0 and x < 180:
        return 1_000_000.0 + int(ram[rx.ADDR_SUIT]) * 1000.0 - frame, None, True, False
    if ram[rx.ADDR_X_HI] >= 0x18 or y > 435:
        return -1e9, None, False, True
    suit = int(ram[rx.ADDR_SUIT])
    goal_jump = 300.0 if (x >= ctx.get("min_goal_x", 2200) and y < 340) else 0.0
    score = float(x) + suit * ctx.get("suit_weight", 250.0) + goal_jump - frame * 0.15
    bucket = (x // 48, y // 48, min(suit, 3))
    done = bool(ctx.get("target_x") and x >= ctx["target_x"])
    return score, bucket, done, False


def eval_boss_clear(ram: bytes, frame: int, ctx: dict[str, Any]) -> tuple[float, Any, bool, bool]:
    """Generic boss room solver (Boomerang Bro, Boom Boom)."""
    lives0 = ctx["lives0"]
    if rx.is_dead(ram, lives0):
        return -1e9, None, False, True
    if ram[rx.ADDR_AUTO_CONTROL] != 0 or ram[rx.ADDR_LEVEL_EXIT] != 0 or rx.is_map_ready(ram):
        return 1_000_000.0 + int(ram[rx.ADDR_SUIT]) * 1000.0 - frame, None, True, False
    # Check Mario's score (each boss stomp/kill awards points!)
    score_val = int(ram[0x0715]) * 65536 + int(ram[0x0716]) * 256 + int(ram[0x0717])
    score_delta = score_val - ctx["score0"]
    # Count active enemy objects & check Boom Boom hits/state ($0657..$065E, $066E..$0675)
    enemies_alive = sum(1 for i in range(8) if ram[0x0657 + i] == 2)
    # Boom Boom hit count is stored in Objects_Var5 ($066E..$0675) or $0685..
    hits_sum = sum(int(ram[0x066E + i]) for i in range(8) if ram[0x0657 + i] != 0)
    x = rx.player_x(ram)
    y = rx.player_y(ram)
    suit = int(ram[rx.ADDR_SUIT])
    # Encourage jumping/stomping onto enemies & grabbing the dropped magic orb!
    s = (
        score_delta * 25.0
        + hits_sum * 1500.0
        - enemies_alive * 600.0
        + suit * 300.0
        - frame * 0.25
    )
    bucket = (x // 24, y // 24, min(enemies_alive, 3), min(score_delta // 100, 15))
    return s, bucket, False, False


def solve_autoscroll_from_state(
    start_state: bytes,
    lives0: int,
    *,
    tag: str,
    max_legs: int = 6,
    steps_per_leg: int = 80,
    chunk: int = 16,
    width: int = 10,
    min_pipe_sx: int = 1600,
    max_y: int = 435,
    chords: Sequence[str] = ("R+B", "R+B+A", "L+B", "A", "D", "-"),
) -> tuple[bool, np.ndarray, bytes]:
    """Chain fast autoscroll beam legs until Mario enters the end pipe into the boss room."""
    cur_state = start_state
    all_acts: list[np.ndarray] = []
    env = make_smb3_env(render_mode="rgb_array")
    env.reset()
    try:
        for leg in range(max_legs):
            env.em.set_state(cur_state)
            env.data.update_ram()
            r0 = env.get_ram()
            sx0 = rx.scroll_x(r0)
            res = beam_search(
                cur_state,
                factory(),
                eval_autoscroll,
                chords,
                system="nes",
                chunk=chunk,
                width=width,
                max_steps=steps_per_leg,
                jobs=4,
                user_ctx={
                    "lives0": lives0,
                    "min_pipe_frame": 16 if sx0 >= min_pipe_sx else 1200,
                    "target_sx": min_pipe_sx,
                    "max_y": max_y,
                },
                early_check_every=4,
                stop_on_first=True,
                max_per_bucket=2,
                log_every=20,
            )
            if res.final_state is None:
                print(f"[{tag}] leg {leg}: dead end!")
                return False, np.concatenate(all_acts, axis=0) if all_acts else np.zeros((0, 9), dtype=np.int8), cur_state
            all_acts.append(res.actions)
            cur_state = res.final_state
            env.em.set_state(cur_state)
            env.data.update_ram()
            r1 = env.get_ram()
            print(
                f"[{tag}] leg {leg}: found={res.found} frames={res.frames} "
                f"x={rx.player_x(r1)} y={rx.player_y(r1)} sx={rx.scroll_x(r1)} "
                f"suit={r1[rx.ADDR_SUIT]} dt={res.elapsed_s:.1f}s",
                flush=True,
            )
            if res.found:
                env.em.set_button_mask(chord("-", system="nes"))
                env.em.step()
                save_rgb_png(env.em.get_screen(), SNAPS_DIR / f"{tag}_boss_room.png")
                return True, np.concatenate(all_acts, axis=0), cur_state
            # If autoscroll camera reached the end of the stage (sx barely moved), stop wasting legs!
            if rx.scroll_x(r1) <= sx0 + 4 and sx0 >= min_pipe_sx - 100:
                print(f"[{tag}] scroll reached end (sx={rx.scroll_x(r1)}), stopping legs.")
                break
        env.em.set_button_mask(chord("-", system="nes"))
        env.em.step()
        save_rgb_png(env.em.get_screen(), SNAPS_DIR / f"{tag}_leg_end.png")
        return False, np.concatenate(all_acts, axis=0), cur_state
    finally:
        env.close()


def dump_wram_map(ram: np.ndarray, col_start: int, col_end: int) -> None:
    wram = ram[0x0800:]
    print("Cols:  " + "".join(f"{c % 10}" for c in range(col_start, col_end)))
    for row in range(27):
        line = []
        for c_abs in range(col_start, col_end):
            s = c_abs // 16
            c = c_abs % 16
            tile = int(wram[s * 0x1B0 + row * 16 + c])
            ch = "." if tile in (0x00, 0x01, 0x02, 0x40, 0x41, 0x42, 0x43, 0xC0, 0xC1, 0xC2, 0xC3) else f"{tile:02x}"[0]
            line.append(ch)
        print(f"y={row*16:3d}: " + "".join(line) + f" (r{row:2d})")
