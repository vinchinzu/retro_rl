"""Navigate W8 Dark Map from 8-1 -> 8-2, clear World 8-2, verify cold power-on!"""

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
from smb3.route.w8_solver import enter_stage_from_map, map_hop, wait_return_to_map
from retro_harness.search import beam_search, chord
from retro_harness.segment_runner import save_rgb_png


def eval_w8_2(ram: bytes, frame: int, ctx: dict) -> tuple[float, tuple, bool, bool]:
    lives0 = ctx["lives0"]
    if rx.is_dead(ram, lives0):
        return -1e9, None, False, True
    x = rx.player_x(ram)
    y = rx.player_y(ram)
    if ram[rx.ADDR_AUTO_CONTROL] != 0 and x >= 1800:
        return 1_000_000.0 + int(ram[rx.ADDR_SUIT]) * 1000.0 - frame, None, True, False
    if ram[rx.ADDR_X_HI] >= 0x18 or y > 435:
        return -1e9, None, False, True
    suit = int(ram[rx.ADDR_SUIT])
    p = int(ram[rx.ADDR_P_METER])
    elev = max(0, 384 - y) * 0.25
    goal_jump = 350.0 if (x >= 3550 and y < 340) else 0.0
    score = float(x) + elev + suit * 250.0 + p * 0.4 + goal_jump - frame * 0.12
    bucket = (x // 32, y // 32, 1 if p >= 63 else 0)
    return score, bucket, False, False


def main() -> None:
    st = load_state("09_w8_1")
    env = make_smb3_env(render_mode="rgb_array")
    env.reset()
    env.em.set_state(st)

    # Walk Dark Map from 8-1 to 8-2: follow open path (L, then D, then R until tile == 0x04!)
    acts: list[np.ndarray] = []
    # Try stepping along the dark map path from 8-1 (64, y) -> L -> D -> R -> R -> U etc.
    # Remember World 8 Dark Map layout: pipe -> R -> D -> [8-1] -> L -> D -> R -> R -> [8-2] -> R -> U -> [8-Fortress] -> ...
    # Let's greedily step without backtracking until tile == 0x04 (World 8-2 panel)!
    for d in ("L", "D", "R", "R", "U", "R", "D", "R"):
        env.data.update_ram()
        r0 = env.get_ram()
        x0, y0, t0 = int(r0[rx.ADDR_MAP_X]), int(r0[rx.ADDR_MAP_Y]), int(r0[rx.ADDR_MAP_TILE])
        if t0 == 0x04:
            break
        test_st = env.em.get_state()
        tmp: list[np.ndarray] = []
        map_hop(env, tmp, d, settle=55)
        env.data.update_ram()
        r1 = env.get_ram()
        x1, y1, t1 = int(r1[rx.ADDR_MAP_X]), int(r1[rx.ADDR_MAP_Y]), int(r1[rx.ADDR_MAP_TILE])
        if (x1, y1, t1) != (x0, y0, t0):
            acts.extend(tmp)
            print(f"Dark map hop {d}: x={x1} y={y1} tile={hex(t1)}")
            if t1 == 0x04:
                break
        else:
            env.em.set_state(test_st)

    save_rgb_png(env.em.get_screen(), SNAPS_DIR / "w8_at_8_2.png")
    enter_stage_from_map(env, acts, max_wait=400)
    env.data.update_ram()
    r = env.get_ram()
    print(f"IN WORLD 8-2! x={rx.player_x(r)} y={rx.player_y(r)} suit={r[rx.ADDR_SUIT]} lives={r[rx.ADDR_LIVES]}")
    save_rgb_png(env.em.get_screen(), SNAPS_DIR / "w8_2_start.png")
    st_8_2 = env.em.get_state()
    lives0 = int(r[rx.ADDR_LIVES])
    save_segment("10a_enter_w8_2", np.stack(acts), st_8_2)
    env.close()

    if not rx.is_in_level(r):
        print("Did not enter 8-2! Check w8_at_8_2.png")
        return

    res = beam_search(
        st_8_2,
        factory(),
        eval_w8_2,
        ("R+B", "R+B+A", "R+A", "L+B", "L+A", "A", "-"),
        system="nes",
        chunk=10,
        width=24,
        max_steps=200,
        jobs=4,
        user_ctx={"lives0": lives0},
        early_check_every=5,
        stop_on_first=True,
        max_per_bucket=2,
        log_every=20,
    )
    print(f"World 8-2 clear: found={res.found} frames={res.frames} score={res.best_score:.1f} dt={res.elapsed_s:.1f}s")
    env = make_smb3_env(render_mode="rgb_array")
    env.reset()
    env.em.set_state(res.final_state)
    env.em.set_button_mask(chord("-", system="nes"))
    env.em.step()
    env.data.update_ram()
    r = env.get_ram()
    print(f"After 8-2: x={rx.player_x(r)} y={rx.player_y(r)} auto={r[rx.ADDR_AUTO_CONTROL]} lives={r[rx.ADDR_LIVES]}")
    save_rgb_png(env.em.get_screen(), SNAPS_DIR / "w8_2_end.png")

    if res.found:
        post: list[np.ndarray] = []
        ok_map = wait_return_to_map(env, post, max_wait=900)
        env.data.update_ram()
        r = env.get_ram()
        print(f"8-2 CLEARED={ok_map}! map_x={r[rx.ADDR_MAP_X]} map_y={r[rx.ADDR_MAP_Y]} form={r[rx.ADDR_MAP_FORM]} lives={r[rx.ADDR_LIVES]}")
        save_rgb_png(env.em.get_screen(), SNAPS_DIR / "w8_after_8_2.png")
        if ok_map:
            full = np.concatenate([load_tape("10a_enter_w8_2"), res.actions, np.stack(post)], axis=0)
            save_segment("10_w8_2", full, env.em.get_state())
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
                    "10_w8_2",
                ],
                save_final_state_as="10_w8_2",
            )
            print(f"VERIFIED COLD POWER-ON -> W8-2 CLEARED!! frames={nf} world={rv[rx.ADDR_WORLD]} form={rv[rx.ADDR_MAP_FORM]} lives={rv[rx.ADDR_LIVES]}")
    else:
        save_segment("10b_w8_2_partial", res.actions, res.final_state)
        env.close()


if __name__ == "__main__":
    main()
