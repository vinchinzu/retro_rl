"""Solve World 1-3 -> duck on white block -> hidden Toad House -> Warp Whistle #1."""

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

CHORDS_RUN = ("R+B", "R+B+A", "R+A", "R", "L+B", "L+B+A", "A", "-")
CHORDS_WHITE = ("R+A", "R+B+A", "R", "L", "L+A", "A", "D", "-")


def eval_land_and_duck(ram: bytes, frame: int, ctx: dict) -> tuple[float, tuple, bool, bool]:
    lives0 = ctx["lives0"]
    if rx.is_dead(ram, lives0) or ram[rx.ADDR_X_HI] >= 0x18:
        return -1e9, None, False, True
    x = rx.player_x(ram)
    y = rx.player_y(ram)
    behind = int(ram[rx.ADDR_BEHIND])
    # Check if Mario already dropped behind scenery!
    if behind > 0:
        return 100000.0 + behind, None, True, False
    # Target: on top of white block (x in 1650..1712, y == 304) and stomp/clear koopa
    # Give huge reward for being near x=1675, y=304 and grounded
    dx = abs(x - 1676)
    dy = abs(y - 304)
    in_air = int(ram[rx.ADDR_IN_AIR])
    on_white = 1 if (1648 <= x <= 1712 and 298 <= y <= 310 and in_air == 0) else 0
    # Also check white-block duck counter at $0556 or $0557 (Player_WhiteBlock / crouch timer)
    # Just reward standing safely on the white block after clearing the koopa (check enemy slots or score)
    score = -dx * 2.0 - dy * 4.0 + on_white * 400.0 - frame * 0.2
    bucket = (x // 16, y // 16, on_white)
    done = False
    return score, bucket, done, False


def eval_behind_to_toad(ram: bytes, frame: int, ctx: dict) -> tuple[float, tuple, bool, bool]:
    lives0 = ctx["lives0"]
    if rx.is_dead(ram, lives0):
        return -1e9, None, False, True
    # Detect entering the hidden Toad House!
    # In SMB3, entering the black goal area while behind scenery (or touching the far right x>=2500)
    # triggers the Toad House transition (x resets near 24 or level/bonus changes).
    x = rx.player_x(ram)
    y = rx.player_y(ram)
    behind = int(ram[rx.ADDR_BEHIND])
    bonus = int(ram[rx.ADDR_BONUS_TYPE])
    # If we crossed into the black goal area (x >= 2300) and then transitioned (x < 100 or bonus/exit changed)
    if frame > 100 and (ram[rx.ADDR_X_HI] == 0 and x < 120):
        return 200000.0 - frame, None, True, False
    if ram[rx.ADDR_X_HI] >= 0x18:
        return -1e9, None, False, True
    if y > 440:
        return -1e9, None, False, True
    if behind == 0 and x < 2320:
        # Lost behind-scenery before reaching black goal area!
        return -1e9, None, False, True
    score = float(x) + behind * 2.0 - frame * 0.5
    bucket = (x // 32, y // 32, 1 if behind > 0 else 0)
    done = (x >= 2520 and behind > 0)
    return score, bucket, done, False


def main() -> None:
    phase = sys.argv[1] if len(sys.argv) > 1 else "whistle1"
    if phase == "whistle1":
        # Start from f=735 of 02a_1_3_scout (Mario standing on pink block right before white block!)
        st0 = load_state("01_enter_1_3")
        scout = load_tape("02a_1_3_scout")
        prefix_len = 735
        env = make_smb3_env(render_mode="rgb_array")
        env.reset()
        env.em.set_state(st0)
        for i in range(prefix_len):
            env.em.set_button_mask(scout[i])
            env.em.step()
        st735 = env.em.get_state()
        env.data.update_ram()
        r = env.get_ram()
        print(f"At f={prefix_len}: x={rx.player_x(r)} y={rx.player_y(r)} in_air={r[rx.ADDR_IN_AIR]}")

        # Step A: Jump onto white block, stomp koopa, land on white block, then test ducking!
        # Let's beam-search getting onto the white block AND ducking behind it!
        # Wait: first let's check which RAM byte counts down while holding DOWN on white block!
        # Let's search up to 45 steps (chunk=10 -> 450 frames, plenty to stomp koopa + duck 260 frames!)
        # Actually, to make ducking instant and cheap, let's beam-search landing safely on top of
        # white block after stomping koopa, and inside a small probe test holding DOWN 320 frames!
        res_hop = beam_search(
            st735,
            factory(),
            eval_land_and_duck,
            ("R+A", "R", "L", "L+A", "A", "D", "-"),
            system="nes",
            chunk=12,
            width=24,
            max_steps=45,
            jobs=4,
            user_ctx={"lives0": 4},
            early_check_every=4,
            stop_on_first=True,
            max_per_bucket=3,
            log_every=5,
        )
        print(
            f"White block search: found={res_hop.found} frames={res_hop.frames} "
            f"score={res_hop.best_score:.1f} dt={res_hop.elapsed_s:.1f}s"
        )
        # Inspect final state + also check RAM changes if we hold DOWN 320 frames from res_hop.final_state!
        env.em.set_state(res_hop.final_state)
        env.data.update_ram()
        r0 = env.get_ram().copy()
        save_rgb_png(env.em.get_screen(), SNAPS_DIR / "1_3_on_white.png")
        print(
            f"After hop: x={rx.player_x(r0)} y={rx.player_y(r0)} in_air={r0[rx.ADDR_IN_AIR]} "
            f"behind(555)={r0[rx.ADDR_BEHIND]}"
        )
        duck_acts = []
        c_d = chord("D", system="nes")
        dropped_frame = None
        for f in range(360):
            env.em.set_button_mask(c_d)
            env.em.step()
            duck_acts.append(c_d)
            env.data.update_ram()
            r1 = env.get_ram()
            if rx.is_dead(r1, 4):
                print(f"Died while ducking at f={f}!")
                break
            # Check if Mario's Y dropped below 315 (fell through white block!) or 0x0555 changed
            if rx.player_y(r1) > 320 and dropped_frame is None:
                dropped_frame = f + 1
                diffs = [(hex(i), int(r0[i]), int(r1[i])) for i in range(0x0540, 0x0590) if r0[i] != r1[i]]
                print(f"DROPPED behind white block at duck f={dropped_frame}! x={rx.player_x(r1)} y={rx.player_y(r1)} diffs_540_590={diffs}")
                save_rgb_png(env.em.get_screen(), SNAPS_DIR / "1_3_behind.png")
                break
        if dropped_frame is None:
            r1 = env.get_ram()
            diffs = [(hex(i), int(r0[i]), int(r1[i])) for i in range(0x0540, 0x0590) if r0[i] != r1[i]]
            print(f"Did not drop after 360f duck. x={rx.player_x(r1)} y={rx.player_y(r1)} diffs={diffs}")
            save_rgb_png(env.em.get_screen(), SNAPS_DIR / "1_3_duck_end.png")
        else:
            # Save combined actions up to behind-scenery!
            st_behind = env.em.get_state()
            pre_acts = np.concatenate([scout[:prefix_len], res_hop.actions, np.stack(duck_acts)], axis=0)
            save_segment("02a_1_3_behind", pre_acts, st_behind)
            print(f"Saved 02a_1_3_behind frames={len(pre_acts)}")
        env.close()


if __name__ == "__main__":
    main()
