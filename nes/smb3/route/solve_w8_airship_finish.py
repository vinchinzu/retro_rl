"""Clear both Airship gaps (x=1826 -> upper boat x>=2095, y<=264) -> white pipe (2890, 256) -> Boom Boom!"""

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


def eval_airship_double_gap(ram: bytes, frame: int, ctx: dict) -> tuple[float, tuple, bool, bool]:
    lives0 = ctx["lives0"]
    if rx.is_dead(ram, lives0) or ram[rx.ADDR_X_HI] >= 0x18:
        return -1e9, None, False, True
    x = rx.player_x(ram)
    y = rx.player_y(ram)
    if y > 412:
        return -1e9, None, False, True
    # Goal: land squarely on top of the upper boat (cols 130..134 -> x>=2086, y<=264)!
    if x >= 2088 and y <= 264 and ram[rx.ADDR_IN_AIR] == 0:
        return 1_000_000.0 + int(ram[rx.ADDR_SUIT]) * 1000.0 - frame, None, True, False
    xvel = rx.s8(ram[rx.ADDR_X_VEL])
    # Do NOT punish backing up left on a platform; strongly reward height and forward speed!
    score = float(x) * 2.2 + max(0, 390 - y) * 3.5 + max(0, xvel) * 4.5 + int(ram[rx.ADDR_SUIT]) * 150.0
    bucket = (x // 24, y // 24, 1 if xvel >= 25 else 0)
    return score, bucket, False, False


def eval_airship_final(ram: bytes, frame: int, ctx: dict) -> tuple[float, tuple, bool, bool]:
    lives0 = ctx["lives0"]
    if rx.is_dead(ram, lives0):
        return -1e9, None, False, True
    x = rx.player_x(ram)
    y = rx.player_y(ram)
    sx = rx.scroll_x(ram)
    if frame >= 200 and ram[rx.ADDR_X_HI] < 2 and x < 400 and sx < 64:
        return 1_000_000.0 + int(ram[rx.ADDR_SUIT]) * 1000.0 - frame, None, True, False
    if ram[rx.ADDR_X_HI] >= 0x18 or y > 416:
        return -1e9, None, False, True
    rel_x = x - sx
    edge_pen = max(0, 44 - rel_x) * 18.0
    suit = int(ram[rx.ADDR_SUIT])
    if sx >= 2680:
        dx = abs(x - 2890)
        dy = abs(y - 256)
        on_pipe = 1 if (2880 <= x <= 2902 and y <= 262) else 0
        score = float(sx) * 4.0 + 3000.0 - dx * 3.0 - dy * 8.0 + on_pipe * 1500.0 + suit * 300.0 - edge_pen
    else:
        score = float(sx) * 4.0 + float(x) * 2.0 + max(0, 380 - y) * 2.0 + suit * 250.0 - edge_pen
    bucket = (x // 28, y // 28, min(suit, 2))
    return score, bucket, False, False


def main() -> None:
    st_in = load_state("08a_enter_w8_airship")
    pre = load_tape("08b_w8_airship_scroll")[:1710]
    env = make_smb3_env(render_mode="rgb_array")
    env.reset()
    env.em.set_state(st_in)
    for row in pre:
        env.em.set_button_mask(row)
        env.em.step()
    st_gap = env.em.get_state()
    env.close()

    # Step 1: Clear BOTH gaps onto the upper boat (x>=2088, y<=264) using chunk=6!
    res_g = beam_search(
        st_gap,
        factory(),
        eval_airship_double_gap,
        ("R+B", "R+B+A", "R+A", "L+B", "L+B+A", "A", "-"),
        system="nes",
        chunk=6,
        width=32,
        max_steps=65,
        jobs=4,
        user_ctx={"lives0": 4},
        early_check_every=3,
        stop_on_first=True,
        max_per_bucket=2,
        log_every=10,
    )
    print(f"Airship double-gap: found={res_g.found} frames={res_g.frames} score={res_g.best_score:.1f} dt={res_g.elapsed_s:.1f}s")
    if not res_g.found:
        return
    save_segment("08b1_airship_past_gap", np.concatenate([pre, res_g.actions], axis=0), res_g.final_state)

    # Step 2: Finish remaining ~800px of Airship into Boom Boom's white pipe!
    res = beam_search(
        res_g.final_state,
        factory(),
        eval_airship_final,
        ("R+B", "R+B+A", "R+A", "L+B", "L+B+A", "A", "D", "-"),
        system="nes",
        chunk=6,
        width=24,
        max_steps=190,
        jobs=4,
        user_ctx={"lives0": 4},
        early_check_every=3,
        stop_on_first=True,
        max_per_bucket=2,
        log_every=25,
    )
    print(f"Airship final run: found={res.found} frames={res.frames} score={res.best_score:.1f} dt={res.elapsed_s:.1f}s")
    all_scroll = np.concatenate([pre, res_g.actions, res.actions], axis=0)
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
    print(f"After Airship final: x={rx.player_x(r)} y={rx.player_y(r)} sx={rx.scroll_x(r)} suit={r[rx.ADDR_SUIT]} lives={r[rx.ADDR_LIVES]}")
    save_rgb_png(env.em.get_screen(), SNAPS_DIR / "w8_airship_final_end.png")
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
