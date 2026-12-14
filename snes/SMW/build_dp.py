"""Build Donut Plains secret route: DP1 (secret) -> Donut Secret 1 (secret) -> Donut Secret House (secret -> Star Road!)."""

from __future__ import annotations

import sys
import numpy as np

from SMW.route_builder import (
    BUILD_DIR,
    chord,
    dump_screenshot,
    list_sprites,
    load_segment,
    make_smw_fast_env,
    record_ow_walk_and_enter,
    record_wait_overworld,
    save_segment,
    smw_beam_search,
    smw_snapshot,
    u16,
    s8,
)

# Cape + platforming chords: includes fly-up (L+Y+B / L+B), spin, run, tap-jump
DP1_CHORDS = (
    "R+Y",
    "R+Y+B",
    "R+Y/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B",
    "R+Y/R+Y+A/R+Y+A/R+Y+A/R+Y+A/R+Y+A/R+Y+A/R+Y+A/R+Y+A/R+Y+A",
    "L+Y+B",
    "L+Y",
    "L+B",
    "Y+B",
    "R+B",
    "-",
)

# Dedicated Cape Flight + Keyhole chords for the second half of DP1 (after x >= 2800 with cape)
DP1_FLY_CHORDS = (
    "R+Y",
    "R+Y+B",
    "R+Y/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B",
    "L+Y+B",
    "L+Y+B/L+Y+B/L+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B",
    "L+Y",
    "Y+B",
    "R+B",
    "L+B",
    "-",
)


def _has_seg(name: str) -> bool:
    return (BUILD_DIR / name / "end.state").is_file()


def eval_dp1_get_cape_and_advance(ram: memoryview, frame: int, ctx: dict) -> tuple[float, Any, bool, bool]:
    """Phase 1 of DP1: grab Cape (power==2) and reach the runway at x >= target_x with Cape!"""
    mode = ram[0x0100]
    anim = ram[0x0071]
    lives = s8(ram, 0x0DBE)
    if lives < ctx["lives0"] or anim == 9 or mode != 0x14:
        return -1e9, None, False, True
    if ram[0x1493] > 0:
        # Forbid normal exit!
        return -1e9, None, False, True
    if ram[0x1434] > 0:
        return 2e6 - frame, ("keyhole",), True, False
    if ram[0x1426] != 0:
        return -1e6, None, False, True

    x = u16(ram, 0x0094)
    y = u16(ram, 0x0096)
    if 415 < y < 60000:
        return -1e9, None, False, True

    power = ram[0x0019]
    item_box = ram[0x0DC2]
    has_cape = (power == 2) or (item_box == 4)
    if power == 2 and x >= ctx["target_x"] and ram[0x13EF] == 1:
        return 1e6 - frame, ("runway",), True, False

    # Look for Cape Feather sprite (0x77) or flashing Super Koopa (0x71/0x72) to nudge toward it!
    feather_bonus = 0.0
    if power != 2:
        for i in range(12):
            if ram[0x14C8 + i] != 0 and ram[0x009E + i] == 0x77:
                fx = ram[0x00E4 + i] | (ram[0x14E0 + i] << 8)
                fy = ram[0x00D8 + i] | (ram[0x14D4 + i] << 8)
                dist = abs(x - fx) + abs(y - fy)
                feather_bonus = max(feather_bonus, 1500.0 - dist * 2.0)

    # Strong reward for getting cape, plus progress right once cape acquired (or before x=1400)
    cape_score = 4000.0 if power == 2 else (1200.0 if has_cape else 0.0)
    # Don't run way past x=1600 without cape!
    if power != 2 and x > 1800:
        return -1e6, None, False, True
    on_ground = ram[0x13EF]
    score = cape_score + feather_bonus + float(x) + (60.0 if on_ground else 0.0) + 20.0 * power - 0.05 * frame
    bucket = (1 if power == 2 else 0, x // 48, (y // 48) if y < 60000 else -1, on_ground)
    return score, bucket, False, False


def eval_dp1_fly_to_keyhole(ram: memoryview, frame: int, ctx: dict) -> tuple[float, Any, bool, bool]:
    """Phase 2 of DP1: from runway with Cape, fly UP and RIGHT to the secret keyhole platform!"""
    mode = ram[0x0100]
    anim = ram[0x0071]
    lives = s8(ram, 0x0DBE)
    if lives < ctx["lives0"] or anim == 9 or mode != 0x14:
        return -1e9, None, False, True
    if ram[0x1493] > 0:
        # Forbid normal exit!
        return -1e9, None, False, True
    if ram[0x1434] > 0:
        return 2e6 - frame, ("keyhole_done",), True, False
    if ram[0x1426] != 0:
        return -1e6, None, False, True

    x = u16(ram, 0x0094)
    y = u16(ram, 0x0096)
    y_signed = y - 65536 if y >= 32768 else y
    if y_signed > 415:
        return -1e9, None, False, True

    power = ram[0x0019]
    p_meter = ram[0x13E4]
    carrying = ram[0x148F]
    on_ground = ram[0x13EF]

    # Check for Key (0x80) and Keyhole (0x0E) sprites!
    key_bonus = 0.0
    key_pos = None
    kh_pos = None
    for i in range(12):
        st = ram[0x14C8 + i]
        if st != 0:
            sid = ram[0x009E + i]
            sx = ram[0x00E4 + i] | (ram[0x14E0 + i] << 8)
            sy = ram[0x00D8 + i] | (ram[0x14D4 + i] << 8)
            if sy >= 32768:
                sy -= 65536
            if sid == 0x80:
                key_pos = (sx, sy, st)
            elif sid == 0x0E:
                kh_pos = (sx, sy)

    if carrying and key_pos is not None and key_pos[2] == 0x0B:
        # Carrying the Key! Go straight to Keyhole!
        if kh_pos is not None:
            dist_kh = abs(x - kh_pos[0]) + abs(y_signed - kh_pos[1])
            key_bonus = 60000.0 - dist_kh * 15.0
        else:
            key_bonus = 50000.0 + x * 2.0
    elif key_pos is not None and y_signed <= 108:
        # Only reward approaching Key when ABOVE the solid yellow pipe (y <= 108)!
        dist_k = abs(x - key_pos[0]) + abs(y_signed - key_pos[1])
        key_bonus = 30000.0 - dist_k * 10.0

    # Reward keeping cape, building P-meter, flying HIGH (y_signed <= 104!), and moving right toward x~4560!
    cape_keep = 2000.0 if power == 2 else 0.0
    # HUGE altitude priority so Mario flies OVER the yellow pipe at y=112!
    height_val = max(0, 360 - max(-60, y_signed)) * 18.0
    above_pipe = 8000.0 if (y_signed <= 104 and x >= 4100) else 0.0
    p_bonus = p_meter * 6.0 if y_signed > 200 else 0.0
    # Progress X toward 4560 (don't overshoot past 4700 underneath!)
    x_prog = min(x, 4560) * 3.0 if y_signed > 108 else min(x, 4680) * 4.0

    score = cape_keep + x_prog + height_val + above_pipe + p_bonus + key_bonus - 0.1 * frame
    bucket = (1 if carrying else 0, x // 64, max(-3, y_signed // 40), 1 if p_meter >= 112 else 0)
    return score, bucket, False, False


def enter_dp1() -> tuple[np.ndarray, bytes]:
    if _has_seg("04b_enter_dp1"):
        arr, st, meta = load_segment("04b_enter_dp1")
        print("=== 04b_enter_dp1: CACHED ===")
        return arr, st
    _, st, _ = load_segment("04_iggy_to_dp_ow")
    env = make_smw_fast_env(st)
    acts = []
    nop = np.zeros(12, dtype=np.int8)
    b = chord("B")
    st_btn = chord("START")
    for f in range(600):
        if int(env.wram[0x0100]) == 0x0E and int(env.wram[0x13D9]) == 3:
            for _ in range(15):
                env.step(nop)
                acts.append(nop)
            break
        act = b if (f % 10) < 2 else (st_btn if (f % 10) == 5 else nop)
        env.step(act)
        acts.append(act)
    w = record_ow_walk_and_enter(env, [], enter=True)
    all_acts = np.concatenate([np.stack(acts), w], axis=0)
    snap = smw_snapshot(env.wram)
    print("Entered DP1:", len(all_acts), snap)
    assert snap["mode"] == 0x14 and snap["trans"] == 0x15
    st_dp1 = env.em.get_fast_state()
    save_segment("04b_enter_dp1", all_acts, st_dp1, {"snap": snap})
    return all_acts, st_dp1


def build_dp1_secret() -> tuple[np.ndarray, bytes]:
    if _has_seg("05_dp1_secret_to_ds1"):
        arr, st, meta = load_segment("05_dp1_secret_to_ds1")
        print("=== 05_dp1_secret_to_ds1: CACHED ===")
        return arr, st

    _, st_dp1 = enter_dp1()
    if _has_seg("05a_dp1_runway"):
        p1_acts, st_p1, p1_meta = load_segment("05a_dp1_runway")
        s1 = p1_meta["snap"]
        print(f"=== 05a_dp1_runway: CACHED ({len(p1_acts)}f) x={s1['x']} y={s1['y']} pwr={s1['power']} ===")
    else:
        env = make_smw_fast_env(st_dp1)
        snap0 = smw_snapshot(env.wram)
        print(f"=== 05a DP1 Phase 1 (Get Cape & reach runway x>=3100): lives={snap0['lives']} pwr={snap0['power']} ===")
        res1 = smw_beam_search(
            st_dp1,
            eval_dp1_get_cape_and_advance,
            DP1_CHORDS,
            chunk=10,
            width=24,
            max_steps=300,
            jobs=4,
            user_ctx={"lives0": snap0["lives"], "target_x": 3100},
            early_check_every=5,
            max_per_bucket=1,
            log_every=25,
        )
        env1 = make_smw_fast_env(res1.final_state or st_dp1)
        s1 = smw_snapshot(env1.wram)
        print(f"  Phase 1: found={res1.found} frames={res1.frames} dt={res1.elapsed_s:.1f}s snap=x:{s1['x']} y:{s1['y']} pwr:{s1['power']}")
        if not res1.found or res1.final_state is None:
            dump_screenshot(res1.final_state or st_dp1, BUILD_DIR / "debug_dp1_p1.png")
            sys.exit(1)
        p1_acts, st_p1 = res1.actions, res1.final_state
        save_segment("05a_dp1_runway", p1_acts, st_p1, {"snap": s1})

    print(f"=== 05b DP1 Phase 2 (Fly to Keyhole!): x={s1['x']} y={s1['y']} pwr={s1['power']} ===")
    res2 = smw_beam_search(
        st_p1,
        eval_dp1_fly_to_keyhole,
        DP1_FLY_CHORDS,
        chunk=8,
        width=32,
        max_steps=250,
        jobs=4,
        user_ctx={"lives0": s1["lives"]},
        early_check_every=4,
        max_per_bucket=1,
        log_every=25,
    )
    env2 = make_smw_fast_env(res2.final_state or st_p1)
    s2 = smw_snapshot(env2.wram)
    print(f"  Phase 2: found={res2.found} frames={res2.frames} dt={res2.elapsed_s:.1f}s snap=x:{s2['x']} y:{s2['y']} pwr:{s2['power']} kh:{s2['keyhole_timer']}")
    if not res2.found or res2.final_state is None:
        print("  Phase 2 sprites:", list_sprites(env2.wram))
        dump_screenshot(res2.final_state or st_p1, BUILD_DIR / "debug_dp1_p2.png")
        sys.exit(1)

    wait_acts = record_wait_overworld(env2, max_frames=1600)
    s_ow = smw_snapshot(env2.wram)
    print(f"  After DP1 secret OW: +{len(wait_acts)}f mode={s_ow['mode']:#x} ow=({s_ow['ow_x']},{s_ow['ow_y']}) exits={s_ow['exits']} pwr={s_ow['power']}")
    assert s_ow["mode"] == 0x0E and s_ow["exits"] == 5, f"Expected exits=5 after DP1 secret, got {s_ow}"

    # Walk to Donut Secret 1! Let's check direction (after DP1 secret exit, path goes UP to Donut Secret 1!)
    walk_acts = record_ow_walk_and_enter(env2, ["U"], enter=True)
    s_ds1 = smw_snapshot(env2.wram)
    print(f"  Entered next level: +{len(walk_acts)}f mode={s_ds1['mode']:#x} trans={s_ds1['trans']:#x} ow=({s_ds1['ow_x']},{s_ds1['ow_y']}) pwr={s_ds1['power']}")
    total = np.concatenate([p1_acts, res2.actions, wait_acts, walk_acts], axis=0)
    st_end = env2.em.get_fast_state()
    save_segment("05_dp1_secret_to_ds1", total, st_end, {"snap": s_ds1})
    return total, st_end


if __name__ == "__main__":
    build_dp1_secret()
