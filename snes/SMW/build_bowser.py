"""Build Front Door of Bowser's Castle (Door 2 -> Door 8 -> Bowser Hallway -> Bowser Fight -> Credits!)."""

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
    save_segment,
    smw_beam_search,
    smw_snapshot,
    u16,
    s8,
)

CASTLE_CHORDS = (
    "R+Y",
    "R+Y+B",
    "R+Y/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B",
    "R+Y/R+Y+A/R+Y+A/R+Y+A/R+Y+A/R+Y+A/R+Y+A/R+Y+A/R+Y+A/R+Y+A",
    "R+B",
    "L+Y",
    "L+Y/L+Y+B/L+Y+B/L+Y+B/L+Y+B/L+Y+B/L+Y+B/L+Y+B/L+Y+B/L+Y+B",
    "U",
    "R+U",
    "-",
)

BOWSER_CHORDS = (
    "R+Y",
    "R+Y+B",
    "R+Y/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B",
    "L+Y",
    "L+Y+B",
    "L+Y/L+Y+B/L+Y+B/L+Y+B/L+Y+B/L+Y+B/L+Y+B/L+Y+B",
    "U",
    "U+R",
    "U+L",
    "R",
    "L",
    "B",
    "-",
)


def _has_seg(name: str) -> bool:
    return (BUILD_DIR / name / "end.state").is_file()


def find_doors(wram: memoryview, max_screens: int = 16) -> list[tuple[int, int]]:
    doors = []
    for s_i in range(max_screens):
        base = 0xC800 + s_i * 0x1B0
        for ty in range(27):
            for cx in range(16):
                t = wram[base + ty * 16 + cx] | (wram[0x10000 + base + ty * 16 + cx] << 8)
                if t in (0x01F, 0x021):  # top of regular door or boss door
                    doors.append(((s_i * 16 + cx) * 16, ty * 16))
                elif t == 0x098:  # Bowser double boss door top-left -> center is +8, +32
                    doors.append(((s_i * 16 + cx) * 16 + 8, ty * 16 + 32))
    doors.sort()
    return doors


def eval_walk_to_door(ram: memoryview, frame: int, ctx: dict) -> tuple[float, Any, bool, bool]:
    """Generic Bowser's Castle room evaluator: reach target door (or rightmost door) and enter -> sublevel_cnt >= target_sub!"""
    mode = ram[0x0100]
    anim = ram[0x0071]
    lives = s8(ram, 0x0DBE)
    if lives < ctx["lives0"] or anim == 9:
        return -1e9, None, False, True

    sub = ram[0x141A] & 0x7F
    if sub >= ctx["target_sub"] and mode == 0x14 and anim == 0:
        return 2e6 - frame, ("next_room",), True, False
    if mode != 0x14:
        return 120000.0 - 0.1 * frame, ("door_fade", mode), False, False

    x = u16(ram, 0x0094)
    y = u16(ram, 0x0096)
    y_s = y - 65536 if y >= 32768 else y
    if y_s > ctx.get("pit_y", 412):
        return -1e9, None, False, True

    tx, ty = ctx["door_xy"]
    # Forbid entering the wrong door if there are multiple doors (like in Lobby 1/2!)
    if anim in (0x0D, 0x0F) and abs(x - tx) > 40:
        return -1e9, None, False, True

    on_ground = ram[0x13EF]
    vy = s8(ram, 0x007D)
    power = ram[0x0019]
    door_b = 50000.0 if (anim in (0x0D, 0x0F) and abs(x - tx) <= 40) else 0.0

    # If far from door, use safe platforming progress toward tx; when close, home right onto (tx, ty)!
    dist_x = abs(x - tx)
    if dist_x < 160:
        prog = 20000.0 - (dist_x * 4.0 + abs(y_s - ty) * 2.0)
    else:
        safe_b = 90.0 if on_ground else (35.0 if vy <= 0 else -max(0, y_s - 280) * 1.2)
        prog = (10000.0 - dist_x * 2.0) + safe_b

    score = prog + door_b + 300.0 * min(power, 2) - 0.05 * frame
    bucket = (x // 48, max(-1, y_s // 48), on_ground, 1 if anim in (0x0D, 0x0F) else 0)
    return score, bucket, False, False


def record_intro_to_lobby1(st_enter: bytes) -> tuple[np.ndarray, bytes]:
    env = make_smw_fast_env(st_enter)
    nop = np.zeros(12, dtype=np.int8)
    acts = []
    for f in range(450):
        env.step(nop)
        acts.append(nop)
        if env.wram[0x100] == 0x14 and (env.wram[0x141A] & 0x7F) >= 1 and env.wram[0x71] == 0:
            break
    return np.stack(acts), env.em.get_fast_state()


def run_castle_room(
    seg_name: str,
    start_state: bytes,
    door_idx: int,
    *,
    width: int = 24,
    max_steps: int = 350,
    chunk: int = 10,
    pit_y: int = 412,
) -> tuple[np.ndarray, bytes]:
    if _has_seg(seg_name):
        arr, st, meta = load_segment(seg_name)
        print(f"=== {seg_name}: CACHED ({len(arr)}f, snap={meta.get('snap', {}).get('sublevel_cnt')}) ===")
        return arr, st

    env = make_smw_fast_env(start_state)
    s0 = smw_snapshot(env.wram)
    doors = find_doors(env.wram)
    print(f"=== {seg_name}: sub={s0['sublevel_cnt']} x={s0['x']} y={s0['y']} pwr={s0['power']} lives={s0['lives']} doors={doors} ===")
    assert doors, f"No doors found in {seg_name}!"
    target_door = doors[door_idx]
    print(f"  Targeting door[{door_idx}] = {target_door} -> sub={s0['sublevel_cnt'] + 1}")

    res = smw_beam_search(
        start_state,
        eval_walk_to_door,
        CASTLE_CHORDS,
        chunk=chunk,
        width=width,
        max_steps=max_steps,
        jobs=4,
        user_ctx={
            "lives0": s0["lives"],
            "target_sub": s0["sublevel_cnt"] + 1,
            "door_xy": target_door,
            "pit_y": pit_y,
        },
        early_check_every=max(2, chunk // 2),
        max_per_bucket=1,
        log_every=25,
    )
    e1 = make_smw_fast_env(res.final_state or start_state)
    s1 = smw_snapshot(e1.wram)
    print(f"  {seg_name} result: found={res.found} frames={res.frames} dt={res.elapsed_s:.1f}s snap=sub:{s1['sublevel_cnt']} x:{s1['x']} y:{s1['y']} pwr:{s1['power']}")
    if not res.found or res.final_state is None:
        print("  FAIL sprites:", list_sprites(e1.wram))
        dump_screenshot(res.final_state or start_state, BUILD_DIR / f"debug_{seg_name}_fail.png")
        sys.exit(1)
    save_segment(seg_name, res.actions, res.final_state, {"snap": s1})
    return res.actions, res.final_state


def ensure_12a_enter_bowser_castle() -> tuple[np.ndarray, bytes]:
    if _has_seg("12a_enter_bowser_castle"):
        arr, st, _ = load_segment("12a_enter_bowser_castle")
        print("=== 12a_enter_bowser_castle: CACHED ===")
        return arr, st
    from SMW.route_builder import record_ow_walk_and_enter

    _, st, _ = load_segment("11_sw4_to_bowser_ow")
    env = make_smw_fast_env(st)
    acts = []
    nop = np.zeros(12, dtype=np.int8)
    b = chord("B")
    for f in range(300):
        act = b if f < 10 else nop
        env.step(act)
        acts.append(act)
        if env.wram[0x1F11] != 6 and env.wram[0x100] == 0x0E and env.wram[0x13D9] == 3 and f > 60:
            break
    for _ in range(20):
        env.step(nop)
        acts.append(nop)
    w = record_ow_walk_and_enter(env, ["R"], enter=True)
    all_acts = np.concatenate([np.stack(acts), w], axis=0)
    s = smw_snapshot(env.wram)
    print("Saved 12a_enter_bowser_castle:", len(all_acts), f"trans={s['trans']:#x} pwr={s['power']}")
    assert s["mode"] == 0x14 and s["trans"] == 0x31
    st_end = env.em.get_fast_state()
    save_segment("12a_enter_bowser_castle", all_acts, st_end, {"snap": s})
    return all_acts, st_end


def main() -> None:
    _, st = ensure_12a_enter_bowser_castle()

    # 12b: Intro walk-in -> Lobby 1 -> Door 2 (index 1, at x=592)
    if _has_seg("12b_lobby1_door2"):
        _, st, _ = load_segment("12b_lobby1_door2")
        print("=== 12b_lobby1_door2: CACHED ===")
    else:
        intro_acts, st_l1 = record_intro_to_lobby1(st)
        e_l1 = make_smw_fast_env(st_l1)
        s_l1 = smw_snapshot(e_l1.wram)
        doors1 = find_doors(e_l1.wram)
        print(f"=== 12b Lobby 1: sub={s_l1['sublevel_cnt']} x={s_l1['x']} y={s_l1['y']} doors={doors1} ===")
        res_l1 = smw_beam_search(
            st_l1,
            eval_walk_to_door,
            CASTLE_CHORDS,
            chunk=10,
            width=16,
            max_steps=80,
            jobs=4,
            user_ctx={"lives0": s_l1["lives"], "target_sub": s_l1["sublevel_cnt"] + 1, "door_xy": doors1[1], "pit_y": 412},
            early_check_every=5,
            max_per_bucket=1,
            log_every=25,
        )
        assert res_l1.found and res_l1.final_state is not None
        tot = np.concatenate([intro_acts, res_l1.actions], axis=0)
        st = res_l1.final_state
        save_segment("12b_lobby1_door2", tot, st, {"snap": smw_snapshot(make_smw_fast_env(st).wram)})

    # 12c: Room 2 -> rightmost door -> Lobby 2!
    _, st = run_castle_room("12c_room2_to_lobby2", st, door_idx=-1, width=28, max_steps=380, chunk=10)

    # 12d: Lobby 2 -> Door 8 (index 3, rightmost door!) -> Room 8 (flat spotlight room!)
    _, st = run_castle_room("12d_lobby2_door8", st, door_idx=-1, width=16, max_steps=120, chunk=10)

    # 12e: Room 8 (spotlight room) -> rightmost door -> Bowser Hallway!
    _, st = run_castle_room("12e_room8_to_hallway", st, door_idx=-1, width=28, max_steps=320, chunk=10)

    # 12f: Bowser Hallway -> Boss Door -> BOWSER ROOFTOP ARENA!
    _, st = run_castle_room("12f_hallway_to_bowser", st, door_idx=-1, width=28, max_steps=350, chunk=10)

    eb = make_smw_fast_env(st)
    sb = smw_snapshot(eb.wram)
    print("=== ARRIVED AT BOWSER FINAL BOSS ARENA!! ===")
    print("  Bowser arena snap:", sb)
    print("  Bowser arena sprites:", list_sprites(eb.wram))
    dump_screenshot(st, BUILD_DIR / "debug_bowser_arena.png")


if __name__ == "__main__":
    main()
