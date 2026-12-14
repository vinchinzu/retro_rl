"""Solve World 8-1 from 09a_enter_w8_1 (with height-aware beam + P-meter bonus) and verify cold power-on!"""

from __future__ import annotations

import os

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
from smb3.route.w8_solver import wait_return_to_map
from retro_harness.search import beam_search, chord
from retro_harness.segment_runner import save_rgb_png


def eval_w8_1(ram: bytes, frame: int, ctx: dict) -> tuple[float, tuple, bool, bool]:
    lives0 = ctx["lives0"]
    if rx.is_dead(ram, lives0):
        return -1e9, None, False, True
    x = rx.player_x(ram)
    y = rx.player_y(ram)
    if ram[rx.ADDR_AUTO_CONTROL] != 0 and x >= 2600:
        return 1_000_000.0 + int(ram[rx.ADDR_SUIT]) * 1000.0 - frame, None, True, False
    if ram[rx.ADDR_X_HI] >= 0x18 or y > 435:
        return -1e9, None, False, True
    suit = int(ram[rx.ADDR_SUIT])
    p = int(ram[rx.ADDR_P_METER])
    elev = max(0, 384 - y) * 0.55
    goal_jump = 350.0 if (x >= 3100 and y < 340) else 0.0
    score = float(x) + elev + suit * 250.0 + p * 0.6 + goal_jump - frame * 0.12
    bucket = (x // 32, y // 32, 1 if p >= 63 else 0)
    done = bool(ctx.get("target_x") and x >= ctx["target_x"])
    return score, bucket, done, False


def main() -> None:
    st_8_1 = load_state("09a_enter_w8_1")
    res = beam_search(
        st_8_1,
        factory(),
        eval_w8_1,
        ("R+B", "R+B+A", "R+A", "L+B", "L+A", "A", "-"),
        system="nes",
        chunk=10,
        width=26,
        max_steps=260,
        jobs=4,
        user_ctx={"lives0": 4},
        early_check_every=5,
        stop_on_first=True,
        max_per_bucket=2,
        log_every=25,
    )
    print(f"World 8-1 clear: found={res.found} frames={res.frames} score={res.best_score:.1f} dt={res.elapsed_s:.1f}s")
    env = make_smb3_env(render_mode="rgb_array")
    env.reset()
    env.em.set_state(res.final_state)
    env.em.set_button_mask(chord("-", system="nes"))
    env.em.step()
    env.data.update_ram()
    r = env.get_ram()
    print(f"After 8-1: x={rx.player_x(r)} y={rx.player_y(r)} auto={r[rx.ADDR_AUTO_CONTROL]} suit={r[rx.ADDR_SUIT]} lives={r[rx.ADDR_LIVES]}")
    save_rgb_png(env.em.get_screen(), SNAPS_DIR / "w8_1_end.png")

    if res.found:
        post: list[np.ndarray] = []
        ok_map = wait_return_to_map(env, post, max_wait=900)
        env.data.update_ram()
        r = env.get_ram()
        print(f"8-1 CLEARED={ok_map}! map_x={r[rx.ADDR_MAP_X]} map_y={r[rx.ADDR_MAP_Y]} form={r[rx.ADDR_MAP_FORM]} lives={r[rx.ADDR_LIVES]}")
        save_rgb_png(env.em.get_screen(), SNAPS_DIR / "w8_after_8_1.png")
        if ok_map:
            full = np.concatenate([load_tape("09a_enter_w8_1"), res.actions, np.stack(post)], axis=0)
            save_segment("09_w8_1", full, env.em.get_state())
        env.close()

        if ok_map:
            _, rv, _, nf = replay_from_power_on(
                [
                    "00_boot_to_after_1_2",
                    "01_enter_1_3",
                    "02_1_3_whistle1",
                    "03_leaf_and_enter_1_fort",
                    "04_1_fort_whistle2",
                    "05_warp_to_world8",
                    "06_w8_tank1",
                    "07_w8_battleship",
                    "08_w8_airship",
                    "09_w8_1",
                ],
                save_final_state_as="09_w8_1",
            )
            print(f"VERIFIED COLD POWER-ON -> W8-1 CLEARED!! frames={nf} world={rv[rx.ADDR_WORLD]} form={rv[rx.ADDR_MAP_FORM]} lives={rv[rx.ADDR_LIVES]}")
    else:
        save_segment("09b_w8_1_partial", res.actions, res.final_state)
        env.close()


if __name__ == "__main__":
    main()
