"""Finish World 1-3 behind-scenery run into hidden Toad House and grab Warp Whistle #1."""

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


def eval_to_toad_house(ram: bytes, frame: int, ctx: dict) -> tuple[float, tuple, bool, bool]:
    lives0 = ctx["lives0"]
    if rx.is_dead(ram, lives0):
        return -1e9, None, False, True
    x = rx.player_x(ram)
    y = rx.player_y(ram)
    # In the black goal screen (x >= 2300), running behind the scenery past x~2500
    # transitions into the hidden Toad House (where x resets < 200!).
    if frame > 180 and ram[rx.ADDR_X_HI] == 0 and x < 200:
        return 500000.0 - frame, None, True, False
    # If we hit the normal goal card instead (ADDR_AUTO_CONTROL != 0 while still at x > 2200),
    # that's NOT the Toad House — penalize/kill!
    if ram[rx.ADDR_AUTO_CONTROL] != 0 and x > 2000:
        return -1e9, None, False, True
    if ram[rx.ADDR_X_HI] >= 0x18:
        return -1e9, None, False, True
    if y > 440:
        return -1e9, None, False, True
    score = float(x) - frame * 0.5
    bucket = (x // 32, y // 32)
    return score, bucket, False, False


def main() -> None:
    st = load_state("02a_1_3_behind")
    res = beam_search(
        st,
        factory(),
        eval_to_toad_house,
        ("R+B", "R+B+A", "R+A", "R"),
        system="nes",
        chunk=10,
        width=16,
        max_steps=65,
        jobs=4,
        user_ctx={"lives0": 4},
        early_check_every=5,
        stop_on_first=True,
        max_per_bucket=2,
        log_every=10,
    )
    print(f"Behind->ToadHouse: found={res.found} frames={res.frames} score={res.best_score:.1f} dt={res.elapsed_s:.1f}s")
    env = make_smb3_env(render_mode="rgb_array")
    env.reset()
    env.em.set_state(res.final_state)
    env.data.update_ram()
    r = env.get_ram()
    print(f"After search: x={rx.player_x(r)} y={rx.player_y(r)} x_hi={r[rx.ADDR_X_HI]} auto={r[rx.ADDR_AUTO_CONTROL]} map_op={hex(r[rx.ADDR_MAP_OP])}")
    save_rgb_png(env.em.get_screen(), SNAPS_DIR / "1_3_toad_arrival.png")

    if res.found:
        # Walk right and open the chest in the hidden Toad House!
        toad_acts = []
        c_r = chord("R", system="nes")
        c_rb = chord("R+B", system="nes")
        c_i = chord("-", system="nes")
        # Wait for Toad's text box to finish (~360f), then hold R+B to walk right and open the chest!
        for f in range(1400):
            # Alternate R+B and R after frame 350 so we both walk right and trigger B on chest
            if f < 350:
                act = c_i
            elif f < 650:
                act = c_rb if (f % 4 < 2) else c_r
            else:
                act = c_i
            env.em.set_button_mask(act)
            env.em.step()
            toad_acts.append(act)
            env.data.update_ram()
            r = env.get_ram()
            if f in (380, 480, 580):
                save_rgb_png(env.em.get_screen(), SNAPS_DIR / f"1_3_toad_f{f}.png")
            if f > 400 and rx.is_map_ready(r):
                inv = [hex(v) for v in rx.inventory(r) if v != 0]
                # Also find exact inventory address in WRAM!
                inv_nz = [
                    (hex(0x6000 + i), hex(int(r[0x0800 + i])))
                    for i in range(0x1D00, 0x1E00)
                    if r[0x0800 + i] != 0
                ]
                print(
                    f"BACK ON WORLD MAP at toad_f={f+1}! world={r[rx.ADDR_WORLD]} "
                    f"map_x={r[rx.ADDR_MAP_X]} map_y={r[rx.ADDR_MAP_Y]} inv={inv} 7dxx={inv_nz[:15]}"
                )
                save_rgb_png(env.em.get_screen(), SNAPS_DIR / "1_3_after_whistle1.png")
                full_1_3 = np.concatenate([load_tape("02a_1_3_behind"), res.actions, np.stack(toad_acts)], axis=0)
                save_segment("02_1_3_whistle1", full_1_3, env.em.get_state())
                break
        else:
            r = env.get_ram()
            print(f"End of 1400f toad wait: map_op={hex(r[rx.ADDR_MAP_OP])} x={rx.player_x(r)}")
            save_rgb_png(env.em.get_screen(), SNAPS_DIR / "1_3_toad_end.png")
    env.close()

    # Verify cold power-on replay through 1-3 Whistle #1!
    st_v, r_v, _, nf = replay_from_power_on(
        ["00_boot_to_after_1_2", "01_enter_1_3", "02_1_3_whistle1"],
        save_final_state_as="02_1_3_whistle1",
        snap_path=SNAPS_DIR / "verified_after_whistle1.png",
    )
    print(f"VERIFIED COLD POWER-ON -> WHISTLE #1: frames={nf} world={r_v[rx.ADDR_WORLD]} lives={r_v[rx.ADDR_LIVES]} map_op={hex(r_v[rx.ADDR_MAP_OP])}")


if __name__ == "__main__":
    main()
