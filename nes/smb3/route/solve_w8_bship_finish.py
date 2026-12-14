"""Water-exit jump onto Battleship stern -> white pipe (2426, 256) -> Boom Boom -> verify cold power-on."""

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


def eval_to_bship_pipe(ram: bytes, frame: int, ctx: dict) -> tuple[float, tuple, bool, bool]:
    lives0 = ctx["lives0"]
    if rx.is_dead(ram, lives0):
        return -1e9, None, False, True
    x = rx.player_x(ram)
    y = rx.player_y(ram)
    if frame > 20 and ram[rx.ADDR_X_HI] < 2 and x < 400:
        return 1_000_000.0 - frame, None, True, False
    if ram[rx.ADDR_X_HI] >= 0x18 or y > 438:
        return -1e9, None, False, True
    dx = abs(x - 2426)
    dy = abs(y - 256)
    on_pipe = 1 if (2416 <= x <= 2436 and y <= 262) else 0
    on_deck = 1 if (y <= 325 and x <= 2500) else 0
    score = -dx * 2.0 - dy * 6.0 + on_deck * 600.0 + on_pipe * 1500.0 - frame * 0.15
    bucket = (x // 24, y // 20, on_pipe)
    return score, bucket, False, False


def main() -> None:
    st0 = load_state("07a_enter_w8_battleship")
    scroll_clean = load_tape("07c_w8_bship_p2")[:4744]
    env = make_smb3_env(render_mode="rgb_array")
    env.reset()
    env.em.set_state(st0)
    for row in scroll_clean:
        env.em.set_button_mask(row)
        env.em.step()
    st_stern = env.em.get_state()
    env.close()

    res_p = beam_search(
        st_stern,
        factory(),
        eval_to_bship_pipe,
        ("U+A", "L+U+A", "L+A", "L+B+A", "L", "R", "A", "D", "-"),
        system="nes",
        chunk=10,
        width=20,
        max_steps=75,
        jobs=4,
        user_ctx={"lives0": 4},
        early_check_every=5,
        stop_on_first=True,
        log_every=10,
    )
    print(f"Battleship stern jump -> pipe: found={res_p.found} frames={res_p.frames} score={res_p.best_score:.1f} dt={res_p.elapsed_s:.1f}s")
    env = make_smb3_env(render_mode="rgb_array")
    env.reset()
    env.em.set_state(res_p.final_state)
    c_i = chord("-", system="nes")
    settle = []
    for _ in range(55):
        env.em.set_button_mask(c_i)
        env.em.step()
        settle.append(c_i)
    env.data.update_ram()
    r = env.get_ram()
    print(f"After pipe: x={rx.player_x(r)} y={rx.player_y(r)} 00CE={r[0xCE]} suit={r[rx.ADDR_SUIT]} lives={r[rx.ADDR_LIVES]}")
    save_rgb_png(env.em.get_screen(), SNAPS_DIR / "w8_bship_boss_settled.png")
    if not res_p.found:
        env.close()
        return

    st_boss = env.em.get_state()
    score0 = int(r[0x0715]) * 65536 + int(r[0x0716]) * 256 + int(r[0x0717])
    lives0 = int(r[rx.ADDR_LIVES])
    save_segment(
        "07d_w8_bship_boss_start",
        np.concatenate([load_tape("07a_enter_w8_battleship"), scroll_clean, res_p.actions, np.stack(settle)], axis=0),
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
    print(f"Battleship Boom Boom: found={res_b.found} frames={res_b.frames} score={res_b.best_score:.1f} dt={res_b.elapsed_s:.1f}s")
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
    print(f"BATTLESHIP CLEARED={ok_map}! world={r[rx.ADDR_WORLD]} map_x={r[rx.ADDR_MAP_X]} map_y={r[rx.ADDR_MAP_Y]} form={r[rx.ADDR_MAP_FORM]} lives={r[rx.ADDR_LIVES]}")
    save_rgb_png(env.em.get_screen(), SNAPS_DIR / "w8_after_battleship.png")
    if ok_map:
        full = np.concatenate([load_tape("07d_w8_bship_boss_start"), res_b.actions, np.stack(post)], axis=0)
        save_segment("07_w8_battleship", full, env.em.get_state())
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
            ],
            save_final_state_as="07_w8_battleship",
        )
        print(f"VERIFIED COLD POWER-ON -> W8 BATTLESHIP CLEARED!! frames={nf} world={rv[rx.ADDR_WORLD]} form={rv[rx.ADDR_MAP_FORM]} lives={rv[rx.ADDR_LIVES]}")


if __name__ == "__main__":
    main()
