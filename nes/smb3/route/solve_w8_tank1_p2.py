"""Finish World 8 Tank 1 from 06b_w8_tank1_scroll -> enter end pipe -> defeat Boomerang Bro -> World 8 map!"""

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
from smb3.route.w8_solver import eval_autoscroll, wait_return_to_map
from smb3.route.solve_w8_tank1 import eval_boss_clear
from retro_harness.search import beam_search, chord
from retro_harness.segment_runner import save_rgb_png


def main() -> None:
    st = load_state("06b_w8_tank1_scroll")
    # Continue scrolling the last ~700 frames to the end pipe & drop into boss room!
    res = beam_search(
        st,
        factory(),
        eval_autoscroll,
        ("R+B", "R+B+A", "L+B", "A", "D", "-"),
        system="nes",
        chunk=16,
        width=12,
        max_steps=80,
        jobs=4,
        user_ctx={"lives0": 4, "min_pipe_frame": 150, "target_sx": 1750},
        early_check_every=4,
        stop_on_first=True,
        max_per_bucket=2,
        log_every=10,
    )
    print(f"Tank 1 scroll part2: found={res.found} frames={res.frames} score={res.best_score:.1f} dt={res.elapsed_s:.1f}s")
    env = make_smb3_env(render_mode="rgb_array")
    env.reset()
    env.em.set_state(res.final_state)
    env.em.set_button_mask(chord("-", system="nes"))
    env.em.step()
    env.data.update_ram()
    r = env.get_ram()
    print(f"After part2: x={rx.player_x(r)} y={rx.player_y(r)} sx={rx.scroll_x(r)} suit={r[rx.ADDR_SUIT]}")
    save_rgb_png(env.em.get_screen(), SNAPS_DIR / "w8_tank1_boss_entry.png")

    if not res.found:
        # Maybe Mario is standing right on the end pipe! Check scroll & dump map
        env.close()
        return

    score0 = int(r[0x0715]) * 65536 + int(r[0x0716]) * 256 + int(r[0x0717])
    lives0 = int(r[rx.ADDR_LIVES])
    env.close()

    # Defeat Boomerang Bro boss!
    res_b = beam_search(
        res.final_state,
        factory(),
        eval_boss_clear,
        ("R+B", "R+B+A", "R+A", "L+B", "L+B+A", "B/-", "A", "-"),
        system="nes",
        chunk=10,
        width=16,
        max_steps=90,
        jobs=4,
        user_ctx={"lives0": lives0, "score0": score0},
        early_check_every=5,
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
    print(f"Tank 1 CLEARED? {ok} world={r[rx.ADDR_WORLD]} map_x={r[rx.ADDR_MAP_X]} map_y={r[rx.ADDR_MAP_Y]} form={r[rx.ADDR_MAP_FORM]} lives={r[rx.ADDR_LIVES]}")
    save_rgb_png(env.em.get_screen(), SNAPS_DIR / "w8_after_tank1.png")
    if ok:
        full = np.concatenate(
            [load_tape("06a_enter_w8_tank1"), load_tape("06b_w8_tank1_scroll"), res.actions, res_b.actions, np.stack(post)],
            axis=0,
        )
        save_segment("06_w8_tank1", full, env.em.get_state())
    env.close()


if __name__ == "__main__":
    main()
