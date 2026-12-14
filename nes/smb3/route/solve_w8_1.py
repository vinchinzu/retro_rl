"""Walk from cleared W8 Airship -> pipe tunnel -> W8 Dark Map -> enter and clear World 8-1!"""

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
from smb3.route.w8_solver import enter_stage_from_map, eval_platform_right, map_hop, wait_return_to_map
from retro_harness.search import beam_search, chord
from retro_harness.segment_runner import save_rgb_png


def pass_map_pipe_tunnel(env, acts: list[np.ndarray]) -> None:
    """Enter map pipe on current tile, traverse tunnel room, exit onto next map screen."""
    c_a = chord("A", system="nes")
    c_r = chord("R", system="nes")
    c_ra = chord("R+A", system="nes")
    c_d = chord("D", system="nes")
    c_i = chord("-", system="nes")

    for _ in range(3):
        for _ in range(3):
            env.em.set_button_mask(c_a); env.em.step(); acts.append(c_a)
        for _ in range(10):
            env.em.set_button_mask(c_i); env.em.step(); acts.append(c_i)
    for f in range(300):
        env.em.set_button_mask(c_i); env.em.step(); acts.append(c_i)
        env.data.update_ram()
        if f > 50 and rx.is_in_level(env.get_ram()) and rx.player_x(env.get_ram()) > 0:
            for _ in range(15):
                env.em.set_button_mask(c_i); env.em.step(); acts.append(c_i)
            break
    # Walk right to green pipe at right wall, hop onto pipe, press D!
    for _ in range(140):
        env.em.set_button_mask(c_r); env.em.step(); acts.append(c_r)
    for _ in range(22):
        env.em.set_button_mask(c_a); env.em.step(); acts.append(c_a)
    for _ in range(16):
        env.em.set_button_mask(c_ra); env.em.step(); acts.append(c_ra)
    for _ in range(18):
        env.em.set_button_mask(c_i); env.em.step(); acts.append(c_i)
    for f in range(420):
        act = c_d if f < 80 else c_i
        env.em.set_button_mask(act); env.em.step(); acts.append(act)
        env.data.update_ram()
        r = env.get_ram()
        if f > 80 and rx.is_map_ready(r) and r[rx.ADDR_MAP_X] > 0:
            break


def main() -> None:
    st = load_state("08_w8_airship")
    env = make_smb3_env(render_mode="rgb_array")
    env.reset()
    env.em.set_state(st)

    acts: list[np.ndarray] = []
    # From Airship (map_x=64): L -> orange pipe -> tunnel -> W8 Dark Map!
    map_hop(env, acts, "L", settle=55)
    pass_map_pipe_tunnel(env, acts)
    env.data.update_ram()
    r = env.get_ram()
    print(f"ON W8 DARK MAP! map_x={r[rx.ADDR_MAP_X]} map_y={r[rx.ADDR_MAP_Y]} tile={hex(r[rx.ADDR_MAP_TILE])}")
    save_rgb_png(env.em.get_screen(), SNAPS_DIR / "w8_dark_map.png")

    # Hop RIGHT -> DOWN onto World 8-1 and enter!
    map_hop(env, acts, "R", settle=55)
    map_hop(env, acts, "D", settle=55)
    env.data.update_ram()
    r = env.get_ram()
    print(f"At 8-1 panel: map_x={r[rx.ADDR_MAP_X]} map_y={r[rx.ADDR_MAP_Y]} tile={hex(r[rx.ADDR_MAP_TILE])}")
    enter_stage_from_map(env, acts, max_wait=400)
    env.data.update_ram()
    r = env.get_ram()
    print(f"IN WORLD 8-1! x={rx.player_x(r)} y={rx.player_y(r)} suit={r[rx.ADDR_SUIT]} lives={r[rx.ADDR_LIVES]}")
    save_rgb_png(env.em.get_screen(), SNAPS_DIR / "w8_1_start.png")
    st_8_1 = env.em.get_state()
    lives0 = int(r[rx.ADDR_LIVES])
    save_segment("09a_enter_w8_1", np.stack(acts), st_8_1)
    env.close()

    if len(sys.argv) > 1 and sys.argv[1] == "enter_only":
        return

    # Solve World 8-1! (Standard long horizontal platformer; ~3200px to goal card!)
    res = beam_search(
        st_8_1,
        factory(),
        eval_platform_right,
        ("R+B", "R+B+A", "R+A", "R", "L+B", "A", "-"),
        system="nes",
        chunk=10,
        width=20,
        max_steps=210,
        jobs=4,
        user_ctx={"lives0": lives0, "min_goal_x": 2800, "suit_weight": 300.0},
        early_check_every=5,
        stop_on_first=True,
        max_per_bucket=2,
        log_every=20,
    )
    print(f"World 8-1 clear: found={res.found} frames={res.frames} score={res.best_score:.1f} dt={res.elapsed_s:.1f}s")
    env = make_smb3_env(render_mode="rgb_array")
    env.reset()
    env.em.set_state(res.final_state)
    env.em.set_button_mask(chord("-", system="nes"))
    env.em.step()
    env.data.update_ram()
    r = env.get_ram()
    print(f"After 8-1 search: x={rx.player_x(r)} y={rx.player_y(r)} auto={r[rx.ADDR_AUTO_CONTROL]} lives={r[rx.ADDR_LIVES]}")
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
