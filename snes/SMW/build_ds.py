"""Build Donut Secret 1 (secret keyhole) -> Donut Secret House (secret Big Boo -> Star Road 1!)."""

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

# Underwater swim chords: tap-swim (R+Y/R+Y+B), swim up/down/right/left, carry item (hold Y), release Y (drop/press P-switch!)
SWIM_CHORDS = (
    "R+Y",
    "R+Y/R+Y+B/R+Y/R+Y+B/R+Y/R+Y+B/R+Y/R+Y+B",
    "R+U+Y/R+U+Y+B/R+U+Y/R+U+Y+B/R+U+Y/R+U+Y+B/R+U+Y/R+U+Y+B",
    "R+D+Y",
    "U+Y/U+Y+B/U+Y/U+Y+B/U+Y/U+Y+B/U+Y/U+Y+B",
    "L+Y/L+Y+B/L+Y/L+Y+B/L+Y/L+Y+B/L+Y/L+Y+B",
    "R/R+B/R/R+B/R/R+B/R/R+B",
    "D",
    "L+D",
    "-",
)


def _has_seg(name: str) -> bool:
    return (BUILD_DIR / name / "end.state").is_file()


def eval_ds1_secret(ram: memoryview, frame: int, ctx: dict) -> tuple[float, Any, bool, bool]:
    """Donut Secret 1 (underwater): swim right, hit P-Switch, grab Key, unlock Keyhole!"""
    mode = ram[0x0100]
    anim = ram[0x0071]
    lives = s8(ram, 0x0DBE)
    if lives < ctx["lives0"] or anim == 9 or mode != 0x14:
        return -1e9, None, False, True
    if ram[0x1493] > 0:
        return -1e9, None, False, True
    if ram[0x1434] > 0:
        return 2e6 - frame, ("keyhole",), True, False
    # Forbid entering normal exit pipe
    sub = ram[0x141A] & 0x7F
    if sub > 0 or anim in (5, 6):
        return -1e9, None, False, True

    x = u16(ram, 0x0094)
    y = u16(ram, 0x0096)
    y_s = y - 65536 if y >= 32768 else y
    if y_s > 415:
        return -1e9, None, False, True

    power = ram[0x0019]
    pswitch_t = ram[0x14AD]
    carrying = ram[0x148F]

    key_pos = None
    kh_pos = None
    ps_pos = None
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
            elif sid == 0x3E:
                ps_pos = (sx, sy, st)

    bonus = 0.0
    if carrying and key_pos is not None and key_pos[2] == 0x0B:
        # Carrying Key! Go straight to Keyhole!
        if kh_pos is not None:
            bonus = 60000.0 - (abs(x - kh_pos[0]) + abs(y_s - kh_pos[1])) * 15.0
        else:
            bonus = 50000.0 + x * 2.0
    elif pswitch_t > 0:
        # P-Switch active! Go straight to Key (or Keyhole)!
        bonus = 25000.0
        if key_pos is not None:
            bonus += 15000.0 - (abs(x - key_pos[0]) + abs(y_s - key_pos[1])) * 10.0
        elif kh_pos is not None:
            bonus += 10000.0 - (abs(x - kh_pos[0]) + abs(y_s - kh_pos[1])) * 8.0
    elif ps_pos is not None:
        # P-Switch spawned! Grab or stomp it!
        if ps_pos[2] == 0x0B:
            bonus = 12000.0 + min(x, 3800) * 1.5
        else:
            bonus = 8000.0 - (abs(x - ps_pos[0]) + abs(y_s - ps_pos[1])) * 4.0

    # Keep cape/big bonus so Mario stays strong for Donut Secret House!
    pwr_bonus = 600.0 if power == 2 else (200.0 if power >= 1 else 0.0)
    score = float(x) * 2.0 + bonus + pwr_bonus - 0.1 * frame
    bucket = (
        2 if (carrying and key_pos and key_pos[2] == 0x0B) else (1 if pswitch_t > 0 else 0),
        x // 64,
        y_s // 48,
        1 if carrying else 0,
    )
    return score, bucket, False, False


def build_ds1_secret() -> tuple[np.ndarray, bytes]:
    if _has_seg("06_ds1_secret_to_dsh"):
        arr, st, _ = load_segment("06_ds1_secret_to_dsh")
        print("=== 06_ds1_secret_to_dsh: CACHED ===")
        return arr, st

    _, st_ds1, _ = load_segment("05_dp1_secret_to_ds1")
    env = make_smw_fast_env(st_ds1)
    snap0 = smw_snapshot(env.wram)
    print(f"=== 06 Donut Secret 1 (Secret Keyhole): trans={snap0['trans']:#x} x={snap0['x']} y={snap0['y']} pwr={snap0['power']} lives={snap0['lives']} ===")
    res = smw_beam_search(
        st_ds1,
        eval_ds1_secret,
        SWIM_CHORDS,
        chunk=12,
        width=28,
        max_steps=400,
        jobs=4,
        user_ctx={"lives0": snap0["lives"]},
        early_check_every=6,
        max_per_bucket=1,
        log_every=25,
    )
    env_end = make_smw_fast_env(res.final_state or st_ds1)
    s_end = smw_snapshot(env_end.wram)
    print(f"  DS1 result: found={res.found} frames={res.frames} dt={res.elapsed_s:.1f}s snap=x:{s_end['x']} y:{s_end['y']} pwr:{s_end['power']} kh:{s_end['keyhole_timer']} ps:{s_end['pswitch']}")
    if not res.found or res.final_state is None:
        print("  DS1 sprites:", list_sprites(env_end.wram))
        dump_screenshot(res.final_state or st_ds1, BUILD_DIR / "debug_ds1.png")
        sys.exit(1)

    wait_acts = record_wait_overworld(env_end, max_frames=1600)
    s_ow = smw_snapshot(env_end.wram)
    print(f"  After DS1 secret OW: +{len(wait_acts)}f mode={s_ow['mode']:#x} ow=({s_ow['ow_x']},{s_ow['ow_y']}) exits={s_ow['exits']} pwr={s_ow['power']}")
    assert s_ow["mode"] == 0x0E and s_ow["exits"] == 6, f"Expected exits=6 after DS1 secret, got {s_ow}"

    # After DS1 secret exit, check which direction goes to Donut Secret House!
    for d in ["R", "U", "L", "D"]:
        e_t = make_smw_fast_env(env_end.em.get_fast_state())
        _ = record_ow_walk_and_enter(e_t, [d], enter=True)
        st_t = smw_snapshot(e_t.wram)
        print(f"    probe dir={d}: mode={st_t['mode']:#x} trans={st_t['trans']:#x} ow=({st_t['ow_x']},{st_t['ow_y']})")

    # Donut Secret House is UP (or RIGHT) from Donut Secret 1 — let's pick whichever changes trans from 0x0A!
    chosen_w = None
    for d in ["U", "R", "L", "D"]:
        e_t = make_smw_fast_env(env_end.em.get_fast_state())
        w = record_ow_walk_and_enter(e_t, [d], enter=True)
        st_t = smw_snapshot(e_t.wram)
        if st_t["mode"] == 0x14 and st_t["trans"] != 0x0A:
            chosen_w = (d, w, e_t, st_t)
            break
    assert chosen_w is not None, "Could not enter Donut Secret House from DS1!"
    d, walk_acts, env_dsh, s_dsh = chosen_w
    print(f"  Entered Donut Secret House via {d}: trans={s_dsh['trans']:#x} ow=({s_dsh['ow_x']},{s_dsh['ow_y']}) pwr={s_dsh['power']}")
    total = np.concatenate([res.actions, wait_acts, walk_acts], axis=0)
    st_dsh = env_dsh.em.get_fast_state()
    save_segment("06_ds1_secret_to_dsh", total, st_dsh, {"snap": s_dsh})
    return total, st_dsh


if __name__ == "__main__":
    build_ds1_secret()
