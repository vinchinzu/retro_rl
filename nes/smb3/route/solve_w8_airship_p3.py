"""Finish final 500px of World 8 Airship (low boat x~2290 -> mid boat x>=2376,y<=312 -> end pipe 2890,256 -> Boom Boom)!"""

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
from smb3.route.w8_solver import eval_boss_clear
from retro_harness.search import beam_search, chord
from retro_harness.segment_runner import save_rgb_png


def eval_airship_hop_up(ram: bytes, frame: int, ctx: dict) -> tuple[float, tuple, bool, bool]:
    lives0 = ctx["lives0"]
    if rx.is_dead(ram, lives0) or ram[rx.ADDR_X_HI] >= 0x18:
        return -1e9, None, False, True
    x = rx.player_x(ram)
    y = rx.player_y(ram)
    if y > 416:
        return -1e9, None, False, True
    # Goal: land on mid boat (cols 148..152 -> x>=2368, y<=300)!
    if x >= 2368 and y <= 300 and ram[rx.ADDR_IN_AIR] == 0:
        return 1_000_000.0 - frame, None, True, False
    xvel = rx.s8(ram[rx.ADDR_X_VEL])
    # Strongly reward standing on top of the engine block (x>=2312, y<=356) then leaping onto the upper boat!
    eng_bonus = 400.0 if (2312 <= x <= 2338 and y <= 356) else 0.0
    score = float(x) * 2.5 + max(0, 400 - y) * 6.0 + max(0, xvel) * 3.0 + eng_bonus
    bucket = (x // 16, y // 16, 1 if ram[rx.ADDR_IN_AIR] == 0 else 0)
    return score, bucket, False, False


def eval_airship_to_pipe(ram: bytes, frame: int, ctx: dict) -> tuple[float, tuple, bool, bool]:
    lives0 = ctx["lives0"]
    if rx.is_dead(ram, lives0):
        return -1e9, None, False, True
    x = rx.player_x(ram)
    y = rx.player_y(ram)
    sx = rx.scroll_x(ram)
    if frame >= 180 and ram[rx.ADDR_X_HI] < 2 and x < 400 and sx < 64:
        return 1_000_000.0 - frame, None, True, False
    if ram[rx.ADDR_X_HI] >= 0x18 or y > 416:
        return -1e9, None, False, True
    rel_x = x - sx
    if sx >= 2660:
        dx = abs(x - 2890)
        dy = abs(y - 272)
        on_pipe = 1 if (2880 <= x <= 2902 and y <= 278) else 0
        score = float(sx) * 4.0 + 4000.0 - dx * 3.0 - dy * 8.0 + on_pipe * 1500.0
    else:
        # Keep Mario safely around rel_x ~ 60..165 so he NEVER jumps off into an off-screen gap!
        edge_pen = max(0, 48 - rel_x) * 18.0 + max(0, rel_x - 165) * 18.0
        score = float(sx) * 5.0 - edge_pen
    bucket = (rel_x // 20, y // 24)
    return score, bucket, False, False


def main() -> None:
    st_in = load_state("08a_enter_w8_airship")
    full_prev = load_tape("08b_w8_airship_scroll")
    # Rewind 180 frames from end of full_prev (before the wrench blocks the engine block!)
    pre = full_prev[:-180]
    env = make_smb3_env(render_mode="rgb_array")
    env.reset()
    env.em.set_state(st_in)
    for row in pre:
        env.em.set_button_mask(row)
        env.em.step()
    st_low = env.em.get_state()
    env.data.update_ram()
    r = env.get_ram()
    print(f"Airship low boat: x={rx.player_x(r)} y={rx.player_y(r)} sx={rx.scroll_x(r)} suit={r[rx.ADDR_SUIT]}")
    save_rgb_png(env.em.get_screen(), SNAPS_DIR / "w8_airship_low_boat.png")
    env.close()

    res_h = beam_search(
        st_low,
        factory(),
        eval_airship_hop_up,
        ("R+B", "R+B+A", "R+A", "L+B", "A", "-"),
        system="nes",
        chunk=6,
        width=28,
        max_steps=45,
        jobs=4,
        user_ctx={"lives0": 4},
        early_check_every=3,
        stop_on_first=True,
        max_per_bucket=2,
        log_every=10,
    )
    print(f"Airship hop up: found={res_h.found} frames={res_h.frames} score={res_h.best_score:.1f} dt={res_h.elapsed_s:.1f}s")
    if not res_h.found:
        return
    save_segment("08b2_airship_mid_boat", np.concatenate([pre, res_h.actions], axis=0), res_h.final_state)

    # Now finish last 500px to white pipe at (2890, 256) and drop into Boom Boom's room!
    res = beam_search(
        res_h.final_state,
        factory(),
        eval_airship_to_pipe,
        ("R+B", "R+B+A", "R+A", "L+B", "L", "A", "D", "-"),
        system="nes",
        chunk=8,
        width=28,
        max_steps=130,
        jobs=4,
        user_ctx={"lives0": 4},
        early_check_every=4,
        stop_on_first=True,
        max_per_bucket=2,
        log_every=20,
    )
    print(f"Airship to pipe: found={res.found} frames={res.frames} score={res.best_score:.1f} dt={res.elapsed_s:.1f}s")
    all_scroll = np.concatenate([pre, res_h.actions, res.actions], axis=0)
    save_segment("08b_w8_airship_scroll", all_scroll, res.final_state)

    env = make_smb3_env(render_mode="rgb_array")
    env.reset()
    env.em.set_state(res.final_state)
    c_i = chord("-", system="nes")
    settle = []
    for _ in range(55 if res.found else 1):
        env.em.set_button_mask(c_i)
        env.em.step()
        settle.append(c_i)
    env.data.update_ram()
    r = env.get_ram()
    print(f"After Airship pipe: x={rx.player_x(r)} y={rx.player_y(r)} sx={rx.scroll_x(r)} suit={r[rx.ADDR_SUIT]} lives={r[rx.ADDR_LIVES]}")
    save_rgb_png(env.em.get_screen(), SNAPS_DIR / "w8_airship_pipe_end.png")
    if not res.found:
        env.close()
        return

    st_boss = env.em.get_state()
    score0 = int(r[0x0715]) * 65536 + int(r[0x0716]) * 256 + int(r[0x0717])
    lives0 = int(r[rx.ADDR_LIVES])
    save_segment(
        "08c_w8_airship_boss_start",
        np.concatenate([load_tape("08a_enter_w8_airship"), all_scroll, np.stack(settle)], axis=0),
        st_boss,
    )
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
        full = np.concatenate([load_tape("08c_w8_airship_boss_start"), res_b.actions, np.stack(post)], axis=0)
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
