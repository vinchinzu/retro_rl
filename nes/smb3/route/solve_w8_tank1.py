"""Solve World 8 Tank 1 (autoscroller + Boomerang Bro boss)."""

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
    replay_from_power_on,
    save_segment,
)
from smb3.route.w8_solver import enter_stage_from_map, eval_autoscroll, map_hop, wait_return_to_map
from retro_harness.search import beam_search, chord
from retro_harness.segment_runner import save_rgb_png


def eval_boss_clear(ram: bytes, frame: int, ctx: dict) -> tuple[float, tuple, bool, bool]:
    lives0 = ctx["lives0"]
    if rx.is_dead(ram, lives0):
        return -1e9, None, False, True
    # Check for level clear / return to map / auto-control!
    if ram[rx.ADDR_AUTO_CONTROL] != 0 or ram[rx.ADDR_LEVEL_EXIT] != 0 or rx.is_map_ready(ram):
        return 1_000_000.0 + int(ram[rx.ADDR_SUIT]) * 1000.0 - frame, None, True, False
    # Check score increase (killing Boomerang Bro gives +1000 or +2000!)
    score_val = int(ram[0x0715]) * 65536 + int(ram[0x0716]) * 256 + int(ram[0x0717])
    score_delta = score_val - ctx["score0"]
    # Check enemy states ($0657..$065E)
    enemies_alive = sum(1 for i in range(8) if ram[0x0657 + i] == 2)
    x = rx.player_x(ram)
    y = rx.player_y(ram)
    suit = int(ram[rx.ADDR_SUIT])
    # Reward stomping / tail-whipping the boss (score_delta > 0, fewer enemies) and moving toward boss/orb
    s = score_delta * 20.0 - enemies_alive * 800.0 + suit * 400.0 + (380 - y) * 0.5 - frame * 0.3
    bucket = (x // 24, y // 24, min(enemies_alive, 3), min(score_delta // 100, 10))
    return s, bucket, False, False


def main() -> None:
    phase = sys.argv[1] if len(sys.argv) > 1 else "all"
    if phase in ("scroll", "all"):
        st = load_state("05_warp_to_world8")
        env = make_smb3_env(render_mode="rgb_array")
        env.reset()
        env.em.set_state(st)
        enter_acts: list[np.ndarray] = []
        c_i = chord("-", system="nes")
        for _ in range(90):
            env.em.set_button_mask(c_i); env.em.step(); enter_acts.append(c_i)
        map_hop(env, enter_acts, "D", settle=55)
        map_hop(env, enter_acts, "R", settle=55)
        # Wait to see if Tank 1 auto-entered, otherwise press A!
        env.data.update_ram()
        if not rx.is_in_level(env.get_ram()):
            enter_stage_from_map(env, enter_acts, max_wait=450)
        else:
            for _ in range(20):
                env.em.set_button_mask(c_i); env.em.step(); enter_acts.append(c_i)
        env.data.update_ram()
        r = env.get_ram()
        print(f"IN W8 TANK 1! x={rx.player_x(r)} y={rx.player_y(r)} sx={rx.scroll_x(r)} suit={r[rx.ADDR_SUIT]} lives={r[rx.ADDR_LIVES]}")
        save_rgb_png(env.em.get_screen(), SNAPS_DIR / "w8_tank1_start.png")
        st_in = env.em.get_state()
        save_segment("06a_enter_w8_tank1", np.stack(enter_acts), st_in)
        env.close()

        # Autoscroll search through Tank 1!
        res = beam_search(
            st_in,
            factory(),
            eval_autoscroll,
            ("R+B", "R+B+A", "R+A", "L+B", "L+A", "A", "D", "-"),
            system="nes",
            chunk=16,
            width=18,
            max_steps=190,
            jobs=4,
            user_ctx={"lives0": 4, "min_pipe_frame": 1000, "target_sx": 1700},
            early_check_every=4,
            stop_on_first=True,
            max_per_bucket=2,
            log_every=20,
        )
        print(f"Tank 1 scroll: found={res.found} frames={res.frames} score={res.best_score:.1f} dt={res.elapsed_s:.1f}s")
        env = make_smb3_env(render_mode="rgb_array")
        env.reset()
        env.em.set_state(res.final_state)
        env.em.set_button_mask(chord("-", system="nes"))
        env.em.step()
        env.data.update_ram()
        r = env.get_ram()
        print(f"After Tank 1 scroll: x={rx.player_x(r)} y={rx.player_y(r)} sx={rx.scroll_x(r)} suit={r[rx.ADDR_SUIT]} lives={r[rx.ADDR_LIVES]}")
        save_rgb_png(env.em.get_screen(), SNAPS_DIR / "w8_tank1_end_scroll.png")
        save_segment("06b_w8_tank1_scroll", res.actions, res.final_state)
        env.close()

    if phase in ("boss", "all"):
        st_boss = load_state("06b_w8_tank1_scroll")
        env = make_smb3_env(render_mode="rgb_array")
        env.reset()
        env.em.set_state(st_boss)
        env.data.update_ram()
        r = env.get_ram()
        if rx.scroll_x(r) > 64:
            print("Not in boss room yet! Check w8_tank1_end_scroll.png")
            env.close()
            return
        score0 = int(r[0x0715]) * 65536 + int(r[0x0716]) * 256 + int(r[0x0717])
        lives0 = int(r[rx.ADDR_LIVES])
        env.close()

        res_b = beam_search(
            st_boss,
            factory(),
            eval_boss_clear,
            ("R+B", "R+B+A", "R+A", "L+B", "L+B+A", "L+A", "B/-", "A", "-"),
            system="nes",
            chunk=12,
            width=20,
            max_steps=80,
            jobs=4,
            user_ctx={"lives0": lives0, "score0": score0},
            early_check_every=4,
            stop_on_first=True,
            max_per_bucket=2,
            log_every=10,
        )
        print(f"Tank 1 boss: found={res_b.found} frames={res_b.frames} score={res_b.best_score:.1f} dt={res_b.elapsed_s:.1f}s")
        env = make_smb3_env(render_mode="rgb_array")
        env.reset()
        env.em.set_state(res_b.final_state)
        post: list[np.ndarray] = []
        ok = wait_return_to_map(env, post, max_wait=900)
        env.data.update_ram()
        r = env.get_ram()
        print(f"Tank 1 map return={ok}: world={r[rx.ADDR_WORLD]} map_x={r[rx.ADDR_MAP_X]} map_y={r[rx.ADDR_MAP_Y]} form={r[rx.ADDR_MAP_FORM]} lives={r[rx.ADDR_LIVES]}")
        save_rgb_png(env.em.get_screen(), SNAPS_DIR / "w8_after_tank1.png")
        if ok:
            full = np.concatenate([load_tape("06a_enter_w8_tank1"), load_tape("06b_w8_tank1_scroll"), res_b.actions, np.stack(post)], axis=0)
            save_segment("06_w8_tank1", full, env.em.get_state())
        env.close()


if __name__ == "__main__":
    main()
