"""Build Donut Secret House (Secret Exit: Big Boo Boss -> Star Road 1!)."""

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

DSH_CHORDS = (
    "R+Y",
    "R+Y+B",
    "R+Y/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B",
    "L+Y",
    "L+Y+B",
    "L+Y/L+Y+B/L+Y+B/L+Y+B/L+Y+B/L+Y+B/L+Y+B/L+Y+B/L+Y+B/L+Y+B",
    "U",
    "R+U",
    "L+U",
    "B",
    "-",
)

BIG_BOO_CHORDS = (
    "R+Y",
    "R+Y/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B",
    "L+Y",
    "L+Y/L+Y+B/L+Y+B/L+Y+B/L+Y+B/L+Y+B/L+Y+B/L+Y+B",
    "U",
    "U+R",
    "U+L",
    "R",
    "L",
    "B",
    "Y",
    "-",
)


def _has_seg(name: str) -> bool:
    return (BUILD_DIR / name / "end.state").is_file()


def _tile_at(ram: memoryview, x_px: int, y_px: int) -> int:
    tx = x_px // 16
    ty = y_px // 16
    s = tx // 16
    cx = tx % 16
    off = 0xC800 + s * 0x1B0 + ty * 16 + cx
    return ram[off] | (ram[0x10000 + off] << 8)


def eval_dsh_room1(ram: memoryview, frame: int, ctx: dict) -> tuple[float, Any, bool, bool]:
    """Donut Secret House Room 1: drop under brick wall -> enter door at (1232, 224) -> Room 2!"""
    mode = ram[0x0100]
    anim = ram[0x0071]
    lives = s8(ram, 0x0DBE)
    if lives < ctx["lives0"] or anim == 9:
        return -1e9, None, False, True
    sub = ram[0x141A] & 0x7F
    if sub >= 1 and mode == 0x14:
        return 2e6 - frame, ("room2",), True, False
    if mode != 0x14:
        return 90000.0 - 0.1 * frame, ("fade", mode), False, False

    x = u16(ram, 0x0094)
    y = u16(ram, 0x0096)
    y_s = y - 65536 if y >= 32768 else y
    if y_s > 415:
        return -1e9, None, False, True

    on_ground = ram[0x13EF]
    power = ram[0x0019]
    if power != 2:
        return -1e9, None, False, True
    door_bonus = 30000.0 if anim in (0x0D, 0x0F) else 0.0
    if x >= 550:
        dist_door = abs(x - 1232) + abs(y_s - 224)
        wp = 14000.0 - dist_door * 3.0
    elif x >= 290 and y_s >= 336:
        wp = 5000.0 + float(x) * 2.0
    elif y_s >= 270 and x >= 340:
        wp = 2200.0 + (540 - x) * 2.0
    else:
        wp = float(x) * 2.0
    score = wp + door_bonus + 900.0 * min(power, 2) + (40.0 if on_ground else 0.0) - 0.1 * frame
    bucket = (1 if power == 2 else 0, x // 48, y_s // 48, on_ground)
    return score, bucket, False, False


def eval_dsh_r2_get_pswitch(ram: memoryview, frame: int, ctx: dict) -> tuple[float, Any, bool, bool]:
    """07b1: From x=1248 in DSH Room 2, walk left to (784, 320), bonk P-Switch block (0x123), and PICK UP P-Switch (0x3E)!"""
    mode = ram[0x0100]
    anim = ram[0x0071]
    lives = s8(ram, 0x0DBE)
    if lives < ctx["lives0"] or anim == 9 or mode != 0x14:
        return -1e9, None, False, True
    if anim in (0x0D, 0x0F):
        return -1e9, None, False, True

    x = u16(ram, 0x0094)
    y = u16(ram, 0x0096)
    y_s = y - 65536 if y >= 32768 else y
    if y_s > 415:
        return -1e9, None, False, True

    # Done as soon as Mario is CARRYING the P-Switch (id=0x3E, status=0x0B)!
    ps_spawned = False
    ps_dist = 999
    for i in range(12):
        st = ram[0x14C8 + i]
        if st != 0 and ram[0x009E + i] == 0x3E:
            if st == 0x0B:
                return 2e6 - frame, ("got_pswitch",), True, False
            ps_spawned = True
            sx = ram[0x00E4 + i] | (ram[0x14E0 + i] << 8)
            sy = ram[0x00D8 + i] | (ram[0x14D4 + i] << 8)
            ps_dist = min(ps_dist, abs(x - sx) + abs(y_s - sy))

    if ram[0x14AD] > 0:
        # Don't press it yet — we want to carry it to the vine!
        return -1e6, None, False, True

    ps_hit = (_tile_at(ram, 784, 320) != 0x123)
    on_ground = ram[0x13EF]
    if ps_spawned:
        score = 30000.0 - ps_dist * 10.0 - 0.1 * frame
    elif ps_hit:
        score = 20000.0 - abs(x - 784) * 5.0 - 0.1 * frame
    else:
        # Walk left to (784, 340) and jump underneath (784, 320)!
        dist = abs(x - 784) + abs(y_s - 352)
        score = 5000.0 - dist * 3.0 + (40.0 if on_ground else 0.0) - 0.1 * frame
    bucket = (2 if ps_spawned else (1 if ps_hit else 0), x // 40, y_s // 40, on_ground)
    return score, bucket, False, False


def eval_dsh_r2_vine_to_bigboo(ram: memoryview, frame: int, ctx: dict) -> tuple[float, Any, bool, bool]:
    """07b: In DSH Room 2:
    1) Go left to (480, 272) and bonk Vine block (0x11A)
    2) Go left to (96, 288) and STOMP the P-Switch (0x3E) -> BluePSwitchTimer > 0
    3) Sprint right to vine at (480, 272), climb UP to y <= 176, run right to Blue P-Door (784, 144) -> Big Boo Boss!
    """
    mode = ram[0x0100]
    anim = ram[0x0071]
    lives = s8(ram, 0x0DBE)
    if lives < ctx["lives0"] or anim == 9:
        return -1e9, None, False, True
    if ram[0x1493] > 0:
        return -1e9, None, False, True

    sub = ram[0x141A] & 0x7F
    if sub >= 2 and mode == 0x14:
        for i in range(12):
            if ram[0x14C8 + i] != 0 and ram[0x009E + i] == 0xC5:
                return 2e6 - frame, ("big_boo_room",), True, False
        return -1e9, None, False, True
    if mode != 0x14:
        return 140000.0 - 0.1 * frame, ("fade_upper", mode), False, False

    x = u16(ram, 0x0094)
    y = u16(ram, 0x0096)
    y_s = y - 65536 if y >= 32768 else y
    if y_s > 415:
        return -1e9, None, False, True
    # Forbid entering any lower-floor door!
    if anim in (0x0D, 0x0F) and y_s > 200:
        return -1e9, None, False, True

    vine_hit = (_tile_at(ram, 480, 272) != 0x11A)
    ps_t = ram[0x14AD]
    on_ground = ram[0x13EF]
    climbing = ram[0x0074] != 0
    power = ram[0x0019]
    if power != 2:
        return -1e9, None, False, True

    if vine_hit and ps_t > 0:
        if y_s <= 176:
            dist = abs(x - 784) + abs(y_s - 144) * 2.0
            door_b = 50000.0 if anim in (0x0D, 0x0F) else 0.0
            score = 100000.0 - dist * 10.0 + door_b + 300.0 * min(power, 2) - 0.1 * frame
            bucket = (4, x // 32, y_s // 32, on_ground)
        else:
            # Sprint right from x=96 to vine x=480, climb up to y<=176!
            dist_vine = abs(x - 480) + max(0, y_s - 160) * 3.0
            climb_b = 5000.0 if climbing else 0.0
            score = 70000.0 - dist_vine * 6.0 + climb_b + 300.0 * min(power, 2) - 0.1 * frame
            bucket = (3, x // 40, y_s // 32, 1 if climbing else 0)
    elif vine_hit:
        # Stage 2: Vine hit! Go left to P-Switch at (96, 288) and stomp it! (No y penalty until x <= 200 so Mario exits the x=480 box cleanly!)
        dist_ps = abs(x - 96) + (abs(y_s - 288) * 1.5 if x <= 200 else 0.0)
        score = 35000.0 - dist_ps * 5.0 + (40.0 if on_ground else 0.0) + 300.0 * min(power, 2) - 0.1 * frame
        bucket = (2, x // 40, y_s // 40, on_ground)
    else:
        # Stage 1: Go left from x=1248 to vine block at (480, 272) and bonk it!
        dist_v = abs(x - 480) + abs(y_s - 304)
        score = 10000.0 - dist_v * 4.0 + (40.0 if on_ground else 0.0) + 300.0 * min(power, 2) - 0.1 * frame
        bucket = (1, x // 48, y_s // 48, on_ground)

    return score, bucket, False, False


def eval_big_boo_boss(ram: memoryview, frame: int, ctx: dict) -> tuple[float, Any, bool, bool]:
    """Defeat Big Boo Boss (sprite 0xC5 = 197): throw 3 blue blocks at Big Boo -> EndLevelTimer > 0 AND Mario safe!"""
    mode = ram[0x0100]
    anim = ram[0x0071]
    lives = s8(ram, 0x0DBE)
    if lives < ctx["lives0"] or anim == 9:
        return -1e9, None, False, True
    if mode != 0x14:
        return -1e9, None, False, True

    x = u16(ram, 0x0094)
    y = u16(ram, 0x0096)
    if 385 < y < 60000 or ram[0x0019] != 2:
        return -1e9, None, False, True
    on_ground = ram[0x13EF]
    if ram[0x1493] > 0:
        if on_ground == 1 and y <= 360:
            return 2e6 - frame, ("big_boo_dead_safe",), True, False
        return 500000.0 - abs(x - 128) * 5.0 - 0.1 * frame, ("end_wait", x // 16, on_ground), False, False
    carrying = ram[0x148F]
    power = ram[0x0019]

    hits = 0
    boo_c2 = 0
    boo_x, boo_y = 128, 250
    boo_present = False
    thrown_near_boo = 0.0
    for i in range(12):
        st = ram[0x14C8 + i]
        if st != 0:
            sid = ram[0x009E + i]
            sx = ram[0x00E4 + i] | (ram[0x14E0 + i] << 8)
            sy = ram[0x00D8 + i] | (ram[0x14D4 + i] << 8)
            if sid == 0xC5:  # Big Boo Boss = 197!
                boo_present = True
                hits = ram[0x1534 + i]
                boo_c2 = ram[0x00C2 + i]
                boo_x, boo_y = sx, sy
                if st == 2:
                    hits = 4
            elif st in (9, 10):  # Thrown/kicked blue block in flight!
                dist = abs(sx - boo_x) + abs(sy - boo_y)
                thrown_near_boo = max(thrown_near_boo, max(0.0, 6000.0 - dist * 25.0))

    if not boo_present:
        hits = 4
    hurt_bonus = 35000.0 if boo_c2 in (3, 4, 6) else 0.0
    carry_bonus = 3000.0 if carrying else 0.0
    align = -abs(x - boo_x) * 3.0 if (carrying and boo_c2 == 2) else 0.0
    score = hits * 100000.0 + hurt_bonus + thrown_near_boo + carry_bonus + align + 400.0 * min(power, 2) - 0.1 * frame
    bucket = (hits, boo_c2, 1 if carrying else 0, x // 24, y // 48)
    return score, bucket, False, False


def main() -> None:
    # 07a: Room 1 -> Room 2
    if _has_seg("07a_dsh_room1"):
        r1_acts, st_r2, _ = load_segment("07a_dsh_room1")
        print(f"=== 07a_dsh_room1: CACHED ({len(r1_acts)}f) ===")
    else:
        _, st_dsh, _ = load_segment("06_ds1_secret_to_dsh")
        env0 = make_smw_fast_env(st_dsh)
        s0 = smw_snapshot(env0.wram)
        print(f"=== 07a DSH Room 1: trans={s0['trans']:#x} x={s0['x']} y={s0['y']} pwr={s0['power']} ===")
        res1 = smw_beam_search(
            st_dsh,
            eval_dsh_room1,
            DSH_CHORDS,
            chunk=10,
            width=28,
            max_steps=220,
            jobs=4,
            user_ctx={"lives0": s0["lives"]},
            early_check_every=5,
            max_per_bucket=1,
            log_every=25,
        )
        if not res1.found or res1.final_state is None:
            e1 = make_smw_fast_env(res1.final_state or st_dsh)
            print("  07a FAIL:", smw_snapshot(e1.wram), list_sprites(e1.wram))
            dump_screenshot(res1.final_state or st_dsh, BUILD_DIR / "debug_dsh_r1_fail.png")
            sys.exit(1)
        r1_acts, st_r2 = res1.actions, res1.final_state
        save_segment("07a_dsh_room1", r1_acts, st_r2, {"snap": smw_snapshot(make_smw_fast_env(st_r2).wram)})

    # 07b: Room 2 (already carrying P-Switch!) -> Hit Vine (480, 272) -> Stomp P-Switch -> Climb Vine -> Upper Blue P-Door (784, 144) -> Big Boo!
    if _has_seg("07b_dsh_to_bigboo"):
        r2_acts, st_boo, _ = load_segment("07b_dsh_to_bigboo")
        print(f"=== 07b_dsh_to_bigboo: CACHED ({len(r2_acts)}f) ===")
    else:
        e2 = make_smw_fast_env(st_r2)
        s2 = smw_snapshot(e2.wram)
        print(f"=== 07b DSH Room 2 (carrying P-Switch={s2['carrying']}) -> Vine + Stomp -> Big Boo! ===")
        res2b = smw_beam_search(
            st_r2,
            eval_dsh_r2_vine_to_bigboo,
            DSH_CHORDS,
            chunk=10,
            width=32,
            max_steps=260,
            jobs=4,
            user_ctx={"lives0": s2["lives"]},
            early_check_every=5,
            max_per_bucket=1,
            log_every=25,
        )
        eb = make_smw_fast_env(res2b.final_state or st_r2)
        sb = smw_snapshot(eb.wram)
        print(f"  07b result: found={res2b.found} frames={res2b.frames} dt={res2b.elapsed_s:.1f}s snap=x:{sb['x']} y:{sb['y']} sub:{sb['sublevel_cnt']} ps:{sb['pswitch']}")
        print("  07b sprites:", list_sprites(eb.wram))
        if not res2b.found or res2b.final_state is None:
            dump_screenshot(res2b.final_state or st_r2, BUILD_DIR / "debug_dsh_r2_fail.png")
            sys.exit(1)
        r2_acts = res2b.actions
        st_boo = res2b.final_state
        save_segment("07b_dsh_to_bigboo", r2_acts, st_boo, {"snap": sb})

    # 07c: Big Boo Boss -> Star Road 1!
    e_boo = make_smw_fast_env(st_boo)
    sb = smw_snapshot(e_boo.wram)
    print(f"=== 07c Big Boo Boss: x={sb['x']} y={sb['y']} sprites={list_sprites(e_boo.wram)} ===")
    res3 = smw_beam_search(
        st_boo,
        eval_big_boo_boss,
        BIG_BOO_CHORDS,
        chunk=8,
        width=24,
        max_steps=300,
        jobs=4,
        user_ctx={"lives0": sb["lives"]},
        early_check_every=4,
        max_per_bucket=2,
        log_every=25,
    )
    e_end = make_smw_fast_env(res3.final_state or st_boo)
    s_end = smw_snapshot(e_end.wram)
    print(f"  07c Big Boo result: found={res3.found} frames={res3.frames} dt={res3.elapsed_s:.1f}s snap={s_end}")
    if not res3.found or res3.final_state is None:
        print("  07c sprites:", list_sprites(e_end.wram))
        dump_screenshot(res3.final_state or st_boo, BUILD_DIR / "debug_bigboo_fail.png")
        sys.exit(1)

    wait_acts = record_wait_overworld(e_end, max_frames=2000)
    s_ow = smw_snapshot(e_end.wram)
    print(f"  After Big Boo OW: +{len(wait_acts)}f mode={s_ow['mode']:#x} submap={s_ow['ow_submap']} ow=({s_ow['ow_x']},{s_ow['ow_y']}) exits={s_ow['exits']}")
    assert s_ow["mode"] == 0x0E and s_ow["exits"] == 7, f"Expected exits=7 after Big Boo, got {s_ow}"

    total = np.concatenate([r1_acts, r2_acts, res3.actions, wait_acts], axis=0)
    save_segment("07_dsh_secret_to_star_ow", total, e_end.em.get_fast_state(), {"snap": s_ow})
    print("=== DONUT SECRET HOUSE SECRET EXIT (BIG BOO) COMPLETE! STAR ROAD UNLOCKED! ===")


if __name__ == "__main__":
    main()
