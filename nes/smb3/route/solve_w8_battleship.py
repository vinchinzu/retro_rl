"""Solve World 8 Battleship (autoscroller + Boom Boom boss) and verify cold power-on."""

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
from smb3.route.w8_solver import (
    enter_stage_from_map,
    eval_autoscroll,
    eval_boss_clear,
    map_hop,
    solve_autoscroll_from_state,
    wait_return_to_map,
)
from retro_harness.search import beam_search, chord
from retro_harness.segment_runner import save_rgb_png


def main() -> None:
    st = load_state("06_w8_tank1")
    env = make_smb3_env(render_mode="rgb_array")
    env.reset()
    env.em.set_state(st)

    enter_acts: list[np.ndarray] = []
    c_i = chord("-", system="nes")
    # From Tank 1 tile: R (T-junction) -> R (Battleship)!
    map_hop(env, enter_acts, "R", settle=55)
    map_hop(env, enter_acts, "R", settle=55)
    env.data.update_ram()
    if not rx.is_in_level(env.get_ram()):
        enter_stage_from_map(env, enter_acts, max_wait=450)
    else:
        for _ in range(25):
            env.em.set_button_mask(c_i)
            env.em.step()
            enter_acts.append(c_i)
    env.data.update_ram()
    r = env.get_ram()
    print(
        f"IN W8 BATTLESHIP! x={rx.player_x(r)} y={rx.player_y(r)} sx={rx.scroll_x(r)} "
        f"suit={r[rx.ADDR_SUIT]} lives={r[rx.ADDR_LIVES]}"
    )
    save_rgb_png(env.em.get_screen(), SNAPS_DIR / "w8_battleship_start.png")
    st_in = env.em.get_state()
    lives0 = int(r[rx.ADDR_LIVES])
    save_segment("07a_enter_w8_battleship", np.stack(enter_acts), st_in)
    env.close()

    # Autoscroll legs across Battleship staying cleanly on top of decks (max_y=392)!
    ok, acts_scroll, st_end = solve_autoscroll_from_state(
        st_in,
        lives0,
        tag="w8_battleship",
        max_legs=4,
        steps_per_leg=100,
        chunk=16,
        width=12,
        min_pipe_sx=1800,
        max_y=392,
        chords=("R+B", "R+B+A", "R+A", "L+B", "A", "D", "-"),
    )
    save_segment("07b_w8_battleship_scroll", acts_scroll, st_end)
    print(f"Battleship scroll ok={ok} frames={len(acts_scroll)}")

    if ok:
        env = make_smb3_env(render_mode="rgb_array")
        env.reset()
        env.em.set_state(st_end)
        # Settle 45f for boss room fade
        settle = []
        for _ in range(45):
            env.em.set_button_mask(c_i)
            env.em.step()
            settle.append(c_i)
        env.data.update_ram()
        r = env.get_ram()
        score0 = int(r[0x0715]) * 65536 + int(r[0x0716]) * 256 + int(r[0x0717])
        st_boss = env.em.get_state()
        save_rgb_png(env.em.get_screen(), SNAPS_DIR / "w8_battleship_boss_settled.png")
        env.close()

        res_b = beam_search(
            st_boss,
            factory(),
            eval_boss_clear,
            ("R+B", "R+B+A", "R+A", "L+B", "L+B+A", "A", "-"),
            system="nes",
            chunk=12,
            width=18,
            max_steps=90,
            jobs=4,
            user_ctx={"lives0": lives0, "score0": score0},
            early_check_every=4,
            stop_on_first=True,
            log_every=15,
        )
        print(f"Battleship Boom Boom: found={res_b.found} frames={res_b.frames} score={res_b.best_score:.1f} dt={res_b.elapsed_s:.1f}s")
        env = make_smb3_env(render_mode="rgb_array")
        env.reset()
        env.em.set_state(res_b.final_state)
        post = []
        ok_map = wait_return_to_map(env, post, max_wait=1100)
        env.data.update_ram()
        r = env.get_ram()
        print(f"BATTLESHIP CLEARED={ok_map}! world={r[rx.ADDR_WORLD]} map_x={r[rx.ADDR_MAP_X]} form={r[rx.ADDR_MAP_FORM]} lives={r[rx.ADDR_LIVES]}")
        save_rgb_png(env.em.get_screen(), SNAPS_DIR / "w8_after_battleship.png")
        if ok_map:
            full = np.concatenate(
                [np.stack(enter_acts), acts_scroll, np.stack(settle), res_b.actions, np.stack(post)],
                axis=0,
            )
            save_segment("07_w8_battleship", full, env.em.get_state())
        env.close()


if __name__ == "__main__":
    main()
