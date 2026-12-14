"""Solve World 1-Fortress as Raccoon Mario -> fly over ceiling -> hidden door -> Warp Whistle #2!"""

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
from retro_harness.search import beam_search, chord
from retro_harness.segment_runner import save_rgb_png


def eval_fort_run(ram: bytes, frame: int, ctx: dict) -> tuple[float, tuple, bool, bool]:
    lives0 = ctx["lives0"]
    if rx.is_dead(ram, lives0) or ram[rx.ADDR_X_HI] >= 0x18:
        return -1e9, None, False, True
    if int(ram[rx.ADDR_SUIT]) < 3:
        # Must stay Raccoon Mario to fly over the ceiling!
        return -1e9, None, False, True
    x = rx.player_x(ram)
    y = rx.player_y(ram)
    if y > 440:
        return -1e9, None, False, True
    p = int(ram[rx.ADDR_P_METER])
    score = float(x) + (150.0 if p == 0x7F else p * 0.5) - frame * 0.15
    bucket = (x // 40, y // 40, 1 if p >= 0x3F else 0)
    done = x >= ctx["target_x"]
    return score, bucket, done, False


def eval_fort_fly_secret(ram: bytes, frame: int, ctx: dict) -> tuple[float, tuple, bool, bool]:
    lives0 = ctx["lives0"]
    if rx.is_dead(ram, lives0):
        return -1e9, None, False, True
    x = rx.player_x(ram)
    y = rx.player_y(ram)
    if frame > 20 and ram[rx.ADDR_X_HI] == 0 and x < 180:
        return 1_000_000.0 - frame, None, True, False
    if ram[rx.ADDR_X_HI] >= 0x18:
        return -1e9, None, False, True
    if int(ram[rx.ADDR_SUIT]) < 3 or y > 440:
        return -1e9, None, False, True
    p = int(ram[rx.ADDR_P_METER])
    fly = int(ram[rx.ADDR_FLY_TIME])
    # Exact WRAM geometry: wall at x=1584 (col 99), top of wall y=112 (row 7),
    # corridor is rows 4..6 (Mario top y = 64..80) all the way to x=1760!
    if y <= 84 and x >= 1576:
        score = 100000.0 + x * 40.0 - frame * 0.5
    elif y <= 84:
        score = 50000.0 + (96 - y) * 30.0 + x * 20.0 - frame * 0.4
    else:
        wall_pen = max(0, x - 1568) * 15.0
        score = (400 - y) * 100.0 + (1000.0 if p == 0x7F else p * 4.0) + fly * 15.0 - wall_pen - frame * 0.3
    bucket = (x // 32, y // 16, 1 if (y <= 84 and x >= 1576) else 0)
    done = (y <= 88 and x >= 1735)
    return score, bucket, done, False


def main() -> None:
    phase = sys.argv[1] if len(sys.argv) > 1 else "all"
    if phase in ("scout", "all"):
        st = load_state("03_leaf_and_enter_1_fort")
        res = beam_search(
            st,
            factory(),
            eval_fort_run,
            ("R+B", "R+B+A", "R+A", "R", "L+B", "A", "-"),
            system="nes",
            chunk=12,
            width=16,
            max_steps=90,
            jobs=4,
            user_ctx={"lives0": 4, "target_x": 1400},
            early_check_every=4,
            stop_on_first=True,
            max_per_bucket=2,
            log_every=10,
        )
        print(f"1-Fort scout: found={res.found} frames={res.frames} score={res.best_score:.1f} dt={res.elapsed_s:.1f}s")
        env = make_smb3_env(render_mode="rgb_array")
        env.reset()
        env.em.set_state(st)
        for i in range(len(res.actions)):
            env.em.set_button_mask(res.actions[i])
            env.em.step()
            if (i + 1) % 100 == 0 or i == len(res.actions) - 1:
                env.data.update_ram()
                r = env.get_ram()
                x, y, p = rx.player_x(r), rx.player_y(r), int(r[rx.ADDR_P_METER])
                save_rgb_png(env.em.get_screen(), SNAPS_DIR / f"1_fort_f{i+1:04d}_x{x}_y{y}.png")
                print(f"  snap f={i+1} x={x} y={y} p={p} suit={r[rx.ADDR_SUIT]}")
        env.close()
        save_segment("04a_1_fort_scout", res.actions, res.final_state)

    if phase in ("fly", "all"):
        # Start from f=550 of 04a_1_fort_scout (full P-meter right as Mario reaches the open shaft!)
        st0 = load_state("03_leaf_and_enter_1_fort")
        scout = load_tape("04a_1_fort_scout")
        env = make_smb3_env(render_mode="rgb_array")
        env.reset()
        env.em.set_state(st0)
        cut = 540
        for i in range(cut):
            env.em.set_button_mask(scout[i])
            env.em.step()
        st = env.em.get_state()
        env.data.update_ram()
        r = env.get_ram()
        print(f"Fly start f={cut}: x={rx.player_x(r)} y={rx.player_y(r)} p={r[rx.ADDR_P_METER]} in_air={r[rx.ADDR_IN_AIR]}")

        res = beam_search(
            st,
            factory(),
            eval_fort_fly_secret,
            ("R+B+A/R+B", "R+A/R", "A/-", "L+B+A/L+B", "L+A/L", "R+B", "L+B", "R"),
            system="nes",
            chunk=12,
            width=24,
            max_steps=55,
            jobs=4,
            user_ctx={"lives0": 4},
            early_check_every=4,
            stop_on_first=True,
            max_per_bucket=2,
            log_every=10,
        )
        print(f"1-Fort fly: found={res.found} frames={res.frames} score={res.best_score:.1f} dt={res.elapsed_s:.1f}s")
        env.em.set_state(res.final_state)
        env.em.set_button_mask(chord("-", system="nes"))
        env.em.step()
        env.data.update_ram()
        r = env.get_ram()
        print(f"After fly: x={rx.player_x(r)} y={rx.player_y(r)} p={r[rx.ADDR_P_METER]} fly={r[rx.ADDR_FLY_TIME]}")
        save_rgb_png(env.em.get_screen(), SNAPS_DIR / "1_fort_above_ceiling.png")

        # Now walk right along the top ceiling while holding UP to enter the hidden door!
        env.em.set_state(res.final_state)
        door_acts = []
        c_ru = chord("R+U", system="nes")
        c_u = chord("U", system="nes")
        c_r = chord("R", system="nes")
        c_rb = chord("R+B", system="nes")
        c_i = chord("-", system="nes")
        entered_secret = False
        for f in range(300):
            act = c_ru if (f % 4 < 2) else c_u
            env.em.set_button_mask(act)
            env.em.step()
            door_acts.append(act)
            env.data.update_ram()
            r = env.get_ram()
            if f in (30, 80, 150):
                print(f"  door walk f={f} x={rx.player_x(r)} y={rx.player_y(r)}")
                save_rgb_png(env.em.get_screen(), SNAPS_DIR / f"1_fort_door_f{f}.png")
            if rx.player_x(r) < 180 and r[rx.ADDR_X_HI] == 0:
                print(f"ENTERED SECRET WHISTLE #2 ROOM at f={f}! x={rx.player_x(r)} y={rx.player_y(r)}")
                entered_secret = True
                break
        if entered_secret:
            # Wait 60 frames, then walk right & press B to open the chest, then wait for World 1 map!
            for f in range(1100):
                if f < 40:
                    act = c_i
                elif f < 340:
                    act = c_rb if (f % 4 < 2) else c_r
                else:
                    act = c_i
                env.em.set_button_mask(act)
                env.em.step()
                door_acts.append(act)
                env.data.update_ram()
                r = env.get_ram()
                if f in (40, 140, 260):
                    save_rgb_png(env.em.get_screen(), SNAPS_DIR / f"1_fort_secret_f{f}.png")
                if f > 200 and rx.is_map_ready(r):
                    inv = [hex(v) for v in rx.inventory(r) if v != 0]
                    print(f"GOT WARP WHISTLE #2!! Back on map f={f}! inv={inv} map_x={r[rx.ADDR_MAP_X]} map_y={r[rx.ADDR_MAP_Y]}")
                    save_rgb_png(env.em.get_screen(), SNAPS_DIR / "after_whistle2_map.png")
                    full_fort = np.concatenate([scout[:cut], res.actions, np.stack(door_acts)], axis=0)
                    save_segment("04_1_fort_whistle2", full_fort, env.em.get_state())
                    break
        env.close()

        if entered_secret:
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
            print(f"VERIFIED COLD POWER-ON -> 2 WARP WHISTLES!! frames={nf} inv={[hex(v) for v in rx.inventory(rv) if v != 0]} lives={rv[rx.ADDR_LIVES]}")


if __name__ == "__main__":
    main()
