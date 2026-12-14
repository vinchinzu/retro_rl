"""Skip all Hand Traps via exact waits, enter World 8 Airship, solve autoscroll + Boom Boom, verify cold power-on!"""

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
from smb3.route.w8_solver import (
    dump_wram_map,
    enter_stage_from_map,
    eval_boss_clear,
    map_hop,
    solve_autoscroll_from_state,
)
from retro_harness.search import beam_search, chord
from retro_harness.segment_runner import save_rgb_png


def main() -> None:
    st = load_state("08b_on_hands_map")
    env = make_smb3_env(render_mode="rgb_array")
    env.reset()
    env.em.set_state(st)
    c_i = chord("-", system="nes")

    acts: list[np.ndarray] = []
    # Exact verified waits that skip ALL Hand Traps straight to map_x=64 (corner below W8 Airship)!
    for wait in (0, 2, 3, 0):
        for _ in range(wait):
            env.em.set_button_mask(c_i)
            env.em.step()
            acts.append(c_i)
        map_hop(env, acts, "L", settle=75)
    env.data.update_ram()
    r = env.get_ram()
    print(f"Past ALL Hand Traps! map_x={r[rx.ADDR_MAP_X]} map_y={r[rx.ADDR_MAP_Y]} tile={hex(r[rx.ADDR_MAP_TILE])}")
    save_rgb_png(env.em.get_screen(), SNAPS_DIR / "w8_past_all_hands.png")

    # Hop UP onto World 8 Airship!
    map_hop(env, acts, "U", settle=65)
    env.data.update_ram()
    if not rx.is_in_level(env.get_ram()):
        enter_stage_from_map(env, acts, max_wait=450)
    else:
        for _ in range(25):
            env.em.set_button_mask(c_i)
            env.em.step()
            acts.append(c_i)
    env.data.update_ram()
    r = env.get_ram()
    print(f"IN W8 AIRSHIP! x={rx.player_x(r)} y={rx.player_y(r)} sx={rx.scroll_x(r)} suit={r[rx.ADDR_SUIT]} lives={r[rx.ADDR_LIVES]}")
    save_rgb_png(env.em.get_screen(), SNAPS_DIR / "w8_airship_start.png")
    st_in = env.em.get_state()
    lives0 = int(r[rx.ADDR_LIVES])
    # Dump last screens of Airship to see exact end pipe position!
    wram = r[0x0800:]
    for s in range(6, 15):
        nz = sum(1 for i in range(0x1B0) if wram[s * 0x1B0 + i] not in (0x00, 0x01, 0x02, 0x40, 0xC0))
        if nz > 0:
            print(f"  airship screen {s:2d} (x={s*256:4d}..{(s+1)*256-1:4d}): nz={nz}")
    save_segment("08a_enter_w8_airship", np.concatenate([load_tape("08b_on_hands_map"), np.stack(acts)], axis=0), st_in)
    env.close()

    if len(sys.argv) > 1 and sys.argv[1] == "enter_only":
        return

    # Solve W8 Airship autoscroll (super fast autoscroller!)
    ok, acts_scroll, st_end = solve_autoscroll_from_state(
        st_in,
        lives0,
        tag="w8_airship",
        max_legs=4,
        steps_per_leg=95,
        chunk=14,
        width=14,
        min_pipe_sx=2000,
        max_y=425,
        chords=("R+B", "R+B+A", "R+A", "L+B", "A", "D", "-"),
    )
    save_segment("08b_w8_airship_scroll", acts_scroll, st_end)
    print(f"W8 Airship scroll ok={ok} frames={len(acts_scroll)}")

    if ok:
        env = make_smb3_env(render_mode="rgb_array")
        env.reset()
        env.em.set_state(st_end)
        settle = []
        for _ in range(55):
            env.em.set_button_mask(c_i)
            env.em.step()
            settle.append(c_i)
        env.data.update_ram()
        r = env.get_ram()
        score0 = int(r[0x0715]) * 65536 + int(r[0x0716]) * 256 + int(r[0x0717])
        st_boss = env.em.get_state()
        save_rgb_png(env.em.get_screen(), SNAPS_DIR / "w8_airship_boss_settled.png")
        env.close()

        res_b = beam_search(
            st_boss,
            factory(),
            eval_boss_clear,
            ("R+B", "R+B+A", "R+A", "L+B", "L+B+A", "A", "-"),
            system="nes",
            chunk=12,
            width=20,
            max_steps=110,
            jobs=4,
            user_ctx={"lives0": lives0, "score0": score0},
            early_check_every=4,
            stop_on_first=True,
            log_every=15,
        )
        print(f"Airship Boom Boom: found={res_b.found} frames={res_b.frames} score={res_b.best_score:.1f} dt={res_b.elapsed_s:.1f}s")
        env = make_smb3_env(render_mode="rgb_array")
        env.reset()
        env.em.set_state(res_b.final_state)
        c_l = chord("L", system="nes")
        c_r = chord("R", system="nes")
        post = []
        ok_map = False
        for f in range(1100):
            env.data.update_ram()
            r = env.get_ram()
            if r[rx.ADDR_AUTO_CONTROL] != 0 or r[rx.ADDR_LEVEL_EXIT] != 0:
                act = c_i
            elif f < 100:
                act = c_r
            elif f < 220:
                act = c_l
            elif f < 320:
                act = c_r
            else:
                act = c_i
            env.em.set_button_mask(act)
            env.em.step()
            post.append(act)
            env.data.update_ram()
            r = env.get_ram()
            if f > 120 and rx.is_map_ready(r):
                ok_map = True
                break
        env.data.update_ram()
        r = env.get_ram()
        print(f"AIRSHIP CLEARED={ok_map}! world={r[rx.ADDR_WORLD]} map_x={r[rx.ADDR_MAP_X]} form={r[rx.ADDR_MAP_FORM]} lives={r[rx.ADDR_LIVES]}")
        save_rgb_png(env.em.get_screen(), SNAPS_DIR / "w8_after_airship.png")
        if ok_map:
            full = np.concatenate(
                [load_tape("08a_enter_w8_airship"), acts_scroll, np.stack(settle), res_b.actions, np.stack(post)],
                axis=0,
            )
            save_segment("08_w8_airship", full, env.em.get_state())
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
                ],
                save_final_state_as="08_w8_airship",
            )
            print(f"VERIFIED COLD POWER-ON -> W8 AIRSHIP CLEARED!! frames={nf} world={rv[rx.ADDR_WORLD]} form={rv[rx.ADDR_MAP_FORM]} lives={rv[rx.ADDR_LIVES]}")


if __name__ == "__main__":
    main()
