"""From 04b_1_fort_runway: run left to charge P-meter, fly straight up over ceiling, enter hidden door -> Whistle #2!"""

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
from retro_harness.search import beam_search, chord
from retro_harness.segment_runner import save_rgb_png


def eval_runway_takeoff(ram: bytes, frame: int, ctx: dict) -> tuple[float, tuple, bool, bool]:
    lives0 = ctx["lives0"]
    if rx.is_dead(ram, lives0):
        return -1e9, None, False, True
    x = rx.player_x(ram)
    y = rx.player_y(ram)
    if ram[rx.ADDR_X_HI] >= 0x18 or int(ram[rx.ADDR_SUIT]) < 3 or y > 410:
        return -1e9, None, False, True
    p = int(ram[rx.ADDR_P_METER])
    fly = int(ram[rx.ADDR_FLY_TIME])
    # Phase 1: charge P-meter running left, climb up through the open shaft (x ~ 1420..1560) to y <= 80!
    # Phase 2: once y <= 96, fly RIGHT across the top of the screen all the way to x >= 1740!
    if y <= 96 and x >= 1520:
        score = 50000.0 + (120 - y) * 20.0 + x * 25.0 - frame * 0.5
    elif y < 220:
        # Climbing in open shaft! Huge reward for getting higher (smaller y!)
        score = 10000.0 + (368 - y) * 80.0 + fly * 10.0 - frame * 0.3
    else:
        # Grounded/low: reward charging P-meter + initial liftoff!
        score = (368 - y) * 30.0 + (2000.0 if p == 0x7F else p * 12.0) + fly * 15.0 - frame * 0.2
    bucket = (x // 32, y // 20, 1 if p == 0x7F else 0)
    # Done when above ceiling AND past the ceiling staircase on the far right!
    done = (y <= 112 and x >= 1730)
    return score, bucket, done, False


def main() -> None:
    st = load_state("04b_1_fort_runway")
    # Pre-run LEFT until P-meter is almost full (65 frames of L+B puts Mario right at x~1578 with P=127!)
    env = make_smb3_env(render_mode="rgb_array")
    env.reset()
    env.em.set_state(st)
    c_lb = chord("L+B", system="nes")
    pre_left = []
    for f in range(60):
        env.em.set_button_mask(c_lb)
        env.em.step()
        pre_left.append(c_lb)
    env.data.update_ram()
    r = env.get_ram()
    print(f"After 60f L+B: x={rx.player_x(r)} y={rx.player_y(r)} p={r[rx.ADDR_P_METER]} xvel={rx.s8(r[rx.ADDR_X_VEL])}")
    st_charged = env.em.get_state()

    res = beam_search(
        st_charged,
        factory(),
        eval_runway_takeoff,
        ("L+B+A/L+B", "A/-", "R+B+A/R+B", "R+A/R", "L+B", "R+B", "L+B+A", "R+B+A"),
        system="nes",
        chunk=10,
        width=28,
        max_steps=45,
        jobs=4,
        user_ctx={"lives0": 4},
        early_check_every=5,
        stop_on_first=True,
        max_per_bucket=2,
        log_every=5,
    )
    print(f"Runway fly: found={res.found} frames={res.frames} score={res.best_score:.1f} dt={res.elapsed_s:.1f}s")
    env.em.set_state(res.final_state)
    env.em.set_button_mask(chord("-", system="nes"))
    env.em.step()
    env.data.update_ram()
    r = env.get_ram()
    print(f"After fly: x={rx.player_x(r)} y={rx.player_y(r)} p={r[rx.ADDR_P_METER]} fly={r[rx.ADDR_FLY_TIME]}")
    save_rgb_png(env.em.get_screen(), SNAPS_DIR / "1_fort_ceiling_flight.png")

    # Walk/press UP at the top-right hidden door!
    env.em.set_state(res.final_state)
    door_acts = []
    c_ru = chord("R+U", system="nes")
    c_u = chord("U", system="nes")
    c_r = chord("R", system="nes")
    c_rb = chord("R+B", system="nes")
    c_i = chord("-", system="nes")
    entered = False
    for f in range(180):
        act = c_ru if (f % 4 < 2) else c_u
        env.em.set_button_mask(act)
        env.em.step()
        door_acts.append(act)
        env.data.update_ram()
        r = env.get_ram()
        if f in (20, 60, 120):
            print(f"  door walk f={f} x={rx.player_x(r)} y={rx.player_y(r)}")
        if rx.player_x(r) < 180 and r[rx.ADDR_X_HI] == 0:
            print(f"ENTERED SECRET WHISTLE #2 ROOM at f={f}! x={rx.player_x(r)} y={rx.player_y(r)}")
            entered = True
            break
    if entered:
        for f in range(1100):
            if f < 40:
                act = c_i
            elif f < 420:
                act = c_rb if (f % 4 < 2) else c_r
            else:
                act = c_i
            env.em.set_button_mask(act)
            env.em.step()
            door_acts.append(act)
            env.data.update_ram()
            r = env.get_ram()
            if f in (40, 180, 320):
                save_rgb_png(env.em.get_screen(), SNAPS_DIR / f"1_fort_secret_f{f}.png")
            if f > 200 and rx.is_map_ready(r):
                inv = [hex(v) for v in rx.inventory(r) if v != 0]
                print(f"GOT WARP WHISTLE #2!! Back on map f={f} inv={inv} world={r[rx.ADDR_WORLD]}")
                save_rgb_png(env.em.get_screen(), SNAPS_DIR / "after_whistle2_map.png")
                full_fort = np.concatenate(
                    [load_tape("04b_1_fort_runway"), np.stack(pre_left), res.actions, np.stack(door_acts)],
                    axis=0,
                )
                save_segment("04_1_fort_whistle2", full_fort, env.em.get_state())
                break
    env.close()

    if entered:
        _, rv, _, nf = replay_from_power_on(
            [
                "00_boot_to_after_1_2",
                "01_enter_1_3",
                "02_1_3_whistle1",
                "03_leaf_and_enter_1_fort",
                "04_1_fort_whistle2",
            ],
            save_final_state_as="04_1_fort_whistle2",
        )
        print(
            f"VERIFIED COLD POWER-ON -> 2 WARP WHISTLES!! frames={nf} "
            f"inv={[hex(v) for v in rx.inventory(rv) if v != 0]} lives={rv[rx.ADDR_LIVES]}"
        )


if __name__ == "__main__":
    main()
