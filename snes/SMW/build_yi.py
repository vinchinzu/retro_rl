"""Build Clean chained segments from cold power-on through Yoshi's Island + Iggy's Castle."""

from __future__ import annotations

import sys
import numpy as np

from SMW.route_builder import (
    BUILD_DIR,
    chord,
    get_cold_poweron_state,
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

# Tight 8-chord platforming set with tap-jump (releases B for 1f so landing immediately re-jumps!)
RUN_CHORDS = (
    "R+Y",
    "R+Y+B",
    "R+Y/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B",
    "R+Y/R+Y+A/R+Y+A/R+Y+A/R+Y+A/R+Y+A/R+Y+A/R+Y+A/R+Y+A/R+Y+A",
    "R+B",
    "L+Y",
    "L+Y/L+Y+B/L+Y+B/L+Y+B/L+Y+B/L+Y+B/L+Y+B/L+Y+B/L+Y+B/L+Y+B",
    "-",
)

IGGY_ROOM1_CHORDS = (
    "R+Y",
    "R+Y+B",
    "R+Y/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B",
    "R+U",
    "U",
    "L+Y",
    "L+Y/L+Y+B/L+Y+B/L+Y+B/L+Y+B/L+Y+B/L+Y+B/L+Y+B/L+Y+B/L+Y+B",
    "R+B",
    "-",
)

IGGY_BOSS_CHORDS = (
    "R+Y",
    "R+Y+B",
    "R+Y/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B",
    "L+Y",
    "L+Y+B",
    "L+Y/L+Y+B/L+Y+B/L+Y+B/L+Y+B/L+Y+B",
    "B",
    "A",
    "-",
)


def eval_normal_right(ram: memoryview, frame: int, ctx: dict) -> tuple[float, Any, bool, bool]:
    """Generic left-to-right normal exit evaluator with pit-avoidance and grounded preference."""
    mode = ram[0x0100]
    anim = ram[0x0071]
    lives = s8(ram, 0x0DBE)
    if lives < ctx["lives0"] or anim == 9 or mode in (0x15, 0x16, 0x17):
        return -1e9, None, False, True
    end_timer = ram[0x1493]
    if end_timer > 0:
        return 1e6 - frame, ("done",), True, False
    if mode != 0x14:
        if mode in (0x0B, 0x0C, 0x0D, 0x0E):
            if ram[0x0DD5] in (1, 2):
                return 1e6 - frame, ("done",), True, False
            return -1e9, None, False, True
        if ctx.get("forbid_sublevel"):
            return -1e6, None, False, True
        return 6000.0 - 0.1 * frame, ("trans", mode), False, False
    if ram[0x1426] != 0:
        return -1e6, ("msg",), False, True

    x = u16(ram, 0x0094)
    y = u16(ram, 0x0096)
    vy = s8(ram, 0x007D)
    on_ground = ram[0x13EF]
    pit_y = ctx.get("pit_y", 412)
    # Signed-wrap guard: y > 60000 means above top of screen (safe high jump!)
    if pit_y < y < 60000:
        return -1e9, None, False, True

    power = ram[0x0019]
    yoshi = 1 if ram[0x187A] > 0 else 0
    sub = ram[0x141A] & 0x7F
    if ctx.get("forbid_sublevel") and sub > 0:
        return -1e6, None, False, True
    if ctx.get("forbid_yoshi") and yoshi > 0:
        return -1e6, None, False, True

    sub_bonus = 8000.0 * sub if ctx.get("want_sublevel") else 0.0
    pipe_bonus = 4500.0 if (ctx.get("want_sublevel") and sub == 0 and anim in (5, 6, 13, 15)) else 0.0
    # Strongly prefer being grounded or rising over falling low into pits!
    safe_bonus = 90.0 if on_ground else (35.0 if vy <= 0 else -max(0, y - 260) * 1.2 if y < 60000 else 30.0)
    elev_bonus = max(0, 352 - y) * 0.35 if y < 60000 else 80.0
    score = sub_bonus + pipe_bonus + float(x) + safe_bonus + elev_bonus + 40.0 * min(power, 2) + (60.0 * yoshi if ctx.get("want_yoshi") else 0.0)
    score += 0.3 * max(0, s8(ram, 0x007B)) - 0.05 * frame
    bucket = (sub, x // 48, (y // 48) if y < 60000 else -1, on_ground)
    return score, bucket, False, False


def eval_iggy_room1(ram: memoryview, frame: int, ctx: dict) -> tuple[float, Any, bool, bool]:
    """Iggy's Castle rooms 1 & 2 -> enter Iggy boss room (sublevel_cnt >= 2 or ActiveBoss)."""
    mode = ram[0x0100]
    anim = ram[0x0071]
    lives = s8(ram, 0x0DBE)
    if lives < ctx["lives0"] or anim == 9:
        return -1e9, None, False, True
    sub = ram[0x141A] & 0x7F
    if (sub >= 2 or ram[0x13FC] != 0) and mode == 0x14:
        return 1e6 - frame, ("boss_room",), True, False
    if mode != 0x14:
        return 10000.0 * (sub + 0.7) - 0.1 * frame, ("door_fade", sub, mode), False, False
    x = u16(ram, 0x0094)
    y = u16(ram, 0x0096)
    on_ground = ram[0x13EF]
    if 415 < y < 60000:
        return -1e9, None, False, True
    power = ram[0x0019]
    door_bonus = 4000.0 if anim in (0x0D, 0x0F) else 0.0
    safe = 60.0 if on_ground else 0.0
    score = 10000.0 * sub + float(x) + door_bonus + safe + 40.0 * min(power, 2) - 0.05 * frame
    bucket = (sub, x // 48, (y // 48) if y < 60000 else -1, anim)
    return score, bucket, False, False


def eval_iggy_boss(ram: memoryview, frame: int, ctx: dict) -> tuple[float, Any, bool, bool]:
    """Defeat Iggy by knocking him into lava AND keeping Mario safely on the platform."""
    mode = ram[0x0100]
    anim = ram[0x0071]
    lives = s8(ram, 0x0DBE)
    if lives < ctx["lives0"] or anim == 9:
        return -1e9, None, False, True
    if mode in (0x18, 0x19, 0x1A, 0x1B):
        return 1e6 - frame, ("iggy_dead",), True, False
    if mode != 0x14:
        return -1e9, None, False, True

    x = u16(ram, 0x0094)
    y = u16(ram, 0x0096)
    on_ground = ram[0x13EF]
    end_timer = ram[0x1493]
    if end_timer > 0:
        if 64 <= x <= 188 and on_ground == 1 and (y < 40 or y > 60000):
            return 1e6 - frame, ("iggy_dead_safe",), True, False
        # Stay near center of platform while end_timer runs!
        return 50000.0 - abs(x - 128) * 15.0 - 0.1 * frame, ("end", x // 16, on_ground), False, False

    iggy_score = 0.0
    iggy_bx = 0
    for i in range(12):
        st = ram[0x14C8 + i]
        if st != 0:
            sid = ram[0x009E + i]
            if sid in (0x29, 0xA0, 0xA1, 0xA9, 0xAA, 0x2B):
                sx = ram[0x00E4 + i] | (ram[0x14E0 + i] << 8)
                sy = ram[0x00D8 + i] | (ram[0x14D4 + i] << 8)
                dist_edge = abs(sx - 128)
                iggy_score = dist_edge * 10.0 + max(0, sy - 40 if sy < 60000 else 0) * 10.0
                dist_m = abs(x - sx)
                iggy_score -= dist_m * 0.4
                iggy_bx = sx // 16
                break
    # Keep Mario from going too far into lava on edges
    edge_pen = max(0, abs(x - 128) - 85) * 8.0
    score = iggy_score - edge_pen + 20.0 * ram[0x0019] - 0.1 * frame
    bucket = (iggy_bx, x // 24, on_ground)
    return score, bucket, False, False


def build_boot_to_yi2() -> tuple[np.ndarray, bytes]:
    print("=== 00: Cold Power-On -> YI2 ===")
    st0 = get_cold_poweron_state()
    env = make_smw_fast_env(st0)
    acts: list[np.ndarray] = []
    nop = np.zeros(12, dtype=np.int8)
    st_btn = chord("START")
    b_btn = chord("B")

    # Boot title -> File 1 -> Intro message -> Overworld (mode 0x0E)
    in_intro = False
    for f in range(2400):
        m = int(env.wram[0x0100])
        msg = int(env.wram[0x1426])
        if m == 0x14 and int(env.wram[0x13BF]) == 0x00:
            in_intro = True
        if in_intro and m == 0x0E and msg == 0 and u16(env.wram, 0x1F19) == 120 and int(env.wram[0x0DCF]) == 0:
            for _ in range(45):
                env.step(nop)
                acts.append(nop)
            break
        if m == 0x07:
            act = st_btn if (f % 6) < 2 else nop
        elif m in (0x08, 0x0A):
            act = b_btn if (f % 8) < 2 else nop
        elif m == 0x14:
            # Intro level: press B periodically to close the intro text box
            act = b_btn if (f % 10) < 2 else nop
        else:
            act = nop
        env.step(act)
        acts.append(act)

    snap_ow = smw_snapshot(env.wram)
    print("  Reached OW:", len(acts), f"mode={snap_ow['mode']:#x} ow=({snap_ow['ow_x']},{snap_ow['ow_y']})")
    assert snap_ow["mode"] == 0x0E, f"Expected OW 0x0E, got {snap_ow}"

    w_acts = record_ow_walk_and_enter(env, ["R"], enter=True)
    all_acts = np.concatenate([np.stack(acts), w_acts], axis=0)
    snap = smw_snapshot(env.wram)
    print("  Entered YI2:", len(all_acts), f"trans={snap['trans']:#x} x={snap['x']} y={snap['y']} lives={snap['lives']}")
    assert snap["mode"] == 0x14 and snap["trans"] == 0x2A, f"Expected YI2 0x2A, got {snap}"
    st = env.em.get_fast_state()
    save_segment("00_boot_to_yi2", all_acts, st, {"snap": snap})
    return all_acts, st


def _has_seg(name: str) -> bool:
    return (BUILD_DIR / name / "end.state").is_file()


def run_level_and_advance(
    seg_name: str,
    start_state: bytes,
    eval_fn,
    chords: tuple[str, ...],
    ow_dirs: list[str],
    expected_next_trans: int,
    *,
    chunk: int = 10,
    width: int = 24,
    max_steps: int = 350,
    ctx_extra: dict | None = None,
) -> tuple[np.ndarray, bytes]:
    if _has_seg(seg_name):
        arr, st_end, meta = load_segment(seg_name)
        print(f"=== {seg_name}: CACHED ({len(arr)}f, snap={meta.get('snap', {}).get('trans')}) ===")
        return arr, st_end
    env = make_smw_fast_env(start_state)
    snap0 = smw_snapshot(env.wram)
    print(f"=== {seg_name}: start trans={snap0['trans']:#x} x={snap0['x']} y={snap0['y']} pwr={snap0['power']} lives={snap0['lives']} ===")
    ctx = {"lives0": snap0["lives"], **(ctx_extra or {})}
    res = smw_beam_search(
        start_state,
        eval_fn,
        chords,
        chunk=chunk,
        width=width,
        max_steps=max_steps,
        jobs=4,
        user_ctx=ctx,
        early_check_every=5,
        max_per_bucket=1,
        log_every=25,
    )
    print(f"  Beam result: found={res.found} frames={res.frames} score={res.best_score:.1f} dt={res.elapsed_s:.1f}s")
    if not res.found or res.final_state is None:
        env2 = make_smw_fast_env(res.final_state or start_state)
        print("  FAILED snap:", smw_snapshot(env2.wram))
        sys.exit(1)

    env = make_smw_fast_env(res.final_state)
    wait_acts = record_wait_overworld(env, max_frames=1600)
    snap_ow = smw_snapshot(env.wram)
    print(f"  After clear OW: +{len(wait_acts)}f mode={snap_ow['mode']:#x} submap={snap_ow['ow_submap']} ow=({snap_ow['ow_x']},{snap_ow['ow_y']}) exits={snap_ow['exits']}")
    assert snap_ow["mode"] == 0x0E, f"Did not reach OW after {seg_name}: {snap_ow}"

    walk_acts = record_ow_walk_and_enter(env, ow_dirs, enter=(expected_next_trans >= 0))
    snap_next = smw_snapshot(env.wram)
    print(f"  Next state: +{len(walk_acts)}f mode={snap_next['mode']:#x} trans={snap_next['trans']:#x} ow=({snap_next['ow_x']},{snap_next['ow_y']}) pwr={snap_next['power']}")
    if expected_next_trans >= 0:
        assert snap_next["mode"] == 0x14 and snap_next["trans"] == expected_next_trans, (
            f"Expected trans={expected_next_trans:#x}, got {snap_next}"
        )

    total_acts = np.concatenate([res.actions, wait_acts, walk_acts], axis=0)
    st_end = env.em.get_fast_state()
    save_segment(seg_name, total_acts, st_end, {"snap": snap_next, "level_frames": res.frames})
    return total_acts, st_end


def main() -> None:
    if _has_seg("00_boot_to_yi2"):
        _, st, _ = load_segment("00_boot_to_yi2")
        print("=== 00_boot_to_yi2: CACHED ===")
    else:
        _, st = build_boot_to_yi2()

    # 01: YI2 (0x2A) -> UP -> YI3 (0x27)
    _, st = run_level_and_advance(
        "01_yi2_to_yi3",
        st,
        eval_normal_right,
        RUN_CHORDS,
        ow_dirs=["U"],
        expected_next_trans=0x27,
        chunk=10,
        width=24,
        max_steps=350,
        ctx_extra={"forbid_sublevel": True, "forbid_yoshi": True},
    )

    # 02: YI3 (0x27) -> RIGHT -> YI4 (0x26)
    _, st = run_level_and_advance(
        "02_yi3_to_yi4",
        st,
        eval_normal_right,
        RUN_CHORDS,
        ow_dirs=["R"],
        expected_next_trans=0x26,
        chunk=10,
        width=28,
        max_steps=350,
        ctx_extra={"forbid_sublevel": True, "pit_y": 405},
    )

    # 03: YI4 (0x26) -> Iggy's Castle (0x25)
    _, st = run_level_and_advance(
        "03_yi4_to_iggy",
        st,
        eval_normal_right,
        RUN_CHORDS,
        ow_dirs=[],
        expected_next_trans=0x25,
        chunk=10,
        width=20,
        max_steps=350,
        ctx_extra={"want_sublevel": True, "pit_y": 420},
    )

    # 04: Iggy's Castle (0x25) -> Room 1 -> Boss -> Castle Cutscene -> Donut Plains OW!
    if _has_seg("04_iggy_to_dp_ow"):
        _, st, _ = load_segment("04_iggy_to_dp_ow")
        print("=== 04_iggy_to_dp_ow: CACHED ===")
        return

    env = make_smw_fast_env(st)
    snap0 = smw_snapshot(env.wram)
    print(f"=== 04a_iggy_room1: trans={snap0['trans']:#x} x={snap0['x']} y={snap0['y']} ===")
    res1 = smw_beam_search(
        st,
        eval_iggy_room1,
        IGGY_ROOM1_CHORDS,
        chunk=10,
        width=24,
        max_steps=550,
        jobs=4,
        user_ctx={"lives0": snap0["lives"]},
        early_check_every=5,
        max_per_bucket=1,
        log_every=25,
    )
    print(f"  Iggy room1: found={res1.found} frames={res1.frames} score={res1.best_score:.1f} dt={res1.elapsed_s:.1f}s")
    if not res1.found or res1.final_state is None:
        env2 = make_smw_fast_env(res1.final_state or st)
        print("  Iggy room1 FAIL snap:", smw_snapshot(env2.wram))
        sys.exit(1)

    env = make_smw_fast_env(res1.final_state)
    snap_boss = smw_snapshot(env.wram)
    print("  In Iggy boss room:", snap_boss)
    print("  Boss sprites:", list_sprites(env.wram))

    res2 = smw_beam_search(
        res1.final_state,
        eval_iggy_boss,
        IGGY_BOSS_CHORDS,
        chunk=6,
        width=32,
        max_steps=350,
        jobs=4,
        user_ctx={"lives0": snap_boss["lives"]},
        early_check_every=3,
        log_every=25,
    )
    print(f"  Iggy boss: found={res2.found} frames={res2.frames} score={res2.best_score:.1f} dt={res2.elapsed_s:.1f}s")
    if not res2.found or res2.final_state is None:
        env2 = make_smw_fast_env(res2.final_state or res1.final_state)
        print("  Iggy boss FAIL snap:", smw_snapshot(env2.wram), "sprites:", list_sprites(env2.wram))
        sys.exit(1)

    env = make_smw_fast_env(res2.final_state)
    wait_acts = record_wait_overworld(env, max_frames=2400)
    snap_dp = smw_snapshot(env.wram)
    print(f"  After Iggy OW: +{len(wait_acts)}f mode={snap_dp['mode']:#x} submap={snap_dp['ow_submap']} ow=({snap_dp['ow_x']},{snap_dp['ow_y']}) exits={snap_dp['exits']}")
    iggy_all = np.concatenate([res1.actions, res2.actions, wait_acts], axis=0)
    save_segment("04_iggy_to_dp_ow", iggy_all, env.em.get_fast_state(), {"snap": snap_dp})
    print("=== YOSHI'S ISLAND + IGGY'S CASTLE COMPLETE! ===")


if __name__ == "__main__":
    main()
