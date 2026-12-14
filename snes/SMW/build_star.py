"""Build Star World 1 -> 2 -> 3 -> 4 (all secret keyhole exits) -> Star Road Warp 5 -> Bowser's Castle Front Door!"""

from __future__ import annotations

import sys
import numpy as np

from SMW.route_builder import (
    BUILD_DIR,
    ROM_PATH,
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

# Star World 1: vertical spin-jump digger!
SW1_CHORDS = (
    "A",
    "R+A",
    "L+A",
    "R+Y",
    "L+Y",
    "R+Y/R+Y+A/R+Y+A/R+Y+A/R+Y+A/R+Y+A/R+Y+A/R+Y+A",
    "L+Y/L+Y+A/L+Y+A/L+Y+A/L+Y+A/L+Y+A/L+Y+A/L+Y+A",
    "R+Y/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B",
    "L+Y/L+Y+B/L+Y+B/L+Y+B/L+Y+B/L+Y+B/L+Y+B/L+Y+B",
    "-",
)

# Star World 2: underwater swim!
SW2_CHORDS = (
    "R+Y",
    "R+Y/R+Y+B/R+Y/R+Y+B/R+Y/R+Y+B/R+Y/R+Y+B",
    "R+U+Y/R+U+Y+B/R+U+Y/R+U+Y+B/R+U+Y/R+U+Y+B/R+U+Y/R+U+Y+B",
    "R+D+Y",
    "U+Y/U+Y+B/U+Y/U+Y+B/U+Y/U+Y+B/U+Y/U+Y+B",
    "L+Y/L+Y+B/L+Y/L+Y+B/L+Y/L+Y+B/L+Y/L+Y+B",
    "D",
    "-",
)

# Star World 3: steal Lakitu's cloud, bonk Key block at (128, 48), fly to Keyhole (376, 80)!
SW3_CHORDS = (
    "R+Y",
    "R+Y+B",
    "L+Y",
    "L+Y+B",
    "U+Y",
    "U+R+Y",
    "U+L+Y",
    "D+Y",
    "R+Y/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B",
    "L+Y/L+Y+B/L+Y+B/L+Y+B/L+Y+B/L+Y+B/L+Y+B/L+Y+B",
    "B",
    "-",
)

# Star World 4: cape/platforming/throw-block!
SW34_CHORDS = (
    "R+Y",
    "R+Y+B",
    "R+Y/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B",
    "L+Y",
    "L+Y+B",
    "L+Y/L+Y+B/L+Y+B/L+Y+B/L+Y+B/L+Y+B/L+Y+B/L+Y+B",
    "L+Y+B/L+Y+B/L+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B",
    "U+Y",
    "R+B",
    "Y+B",
    "A",
    "-",
)


def _has_seg(name: str) -> bool:
    return (BUILD_DIR / name / "end.state").is_file()


def decode_level_sprites(wram: memoryview) -> list[tuple[int, int, int]]:
    """Decode (sprite_id, x, y) for all sprites in current SMW room from SpriteDataPtr ($CE)."""
    rom = ROM_PATH.read_bytes()
    lo, hi, bank = int(wram[0xCE]), int(wram[0xCF]), int(wram[0xD0])
    pc = ((bank & 0x7F) << 15) | ((hi & 0x7F) << 8) | lo
    # Check vertical vs horizontal level mode ($5B bit 0: 1 = vertical!)
    vert = bool(wram[0x5B] & 1)
    out = []
    i = pc + 1
    while i + 2 < len(rom) and rom[i] != 0xFF:
        b0, b1, b2 = rom[i], rom[i + 1], rom[i + 2]
        if vert:
            # Vertical level: screen number is Y screen!
            scr = ((b0 & 0x02) << 3) | (b1 & 0x0F)
            sy = scr * 256 + ((b0 >> 4) & 0x0F) * 16
            sx = (((b0 & 0x01) << 4) | ((b1 >> 4) & 0x0F)) * 16
        else:
            sy = (((b0 & 0x01) << 4) | ((b0 >> 4) & 0x0F)) * 16
            sx = (((b0 & 0x02) << 3) | (b1 & 0x0F)) * 256 + ((b1 >> 4) & 0x0F) * 16
        out.append((b2, sx, sy))
        i += 3
    return out


def eval_sw3_secret(ram: memoryview, frame: int, ctx: dict) -> tuple[float, Any, bool, bool]:
    """Star World 3 (1-screen): keep Cape ($0019==2!), climb stairs to Lakitu's cloud, bonk Key block (128, 48), grab Key -> Keyhole (376, 80)!"""
    mode = ram[0x0100]
    anim = ram[0x0071]
    lives = s8(ram, 0x0DBE)
    if lives < ctx["lives0"] or anim == 9 or mode != 0x14:
        return -1e9, None, False, True
    if ram[0x1493] > 0 or ram[0x1426] != 0:
        return -1e9, None, False, True
    if ram[0x1434] > 0:
        if ctx.get("keep_cape") and ram[0x0019] != 2:
            return -1e9, None, False, True
        return 2e6 - frame, ("sw3_keyhole",), True, False
    if ctx.get("keep_cape") and ram[0x0019] != 2:
        return -1e9, None, False, True

    x = u16(ram, 0x0094)
    y = u16(ram, 0x0096)
    y_s = y - 65536 if y >= 32768 else y
    if y_s > 415:
        return -1e9, None, False, True

    in_cloud = (ram[0x18C2] != 0)
    lakitu_alive = False
    cloud_pos = None
    key_carrying = False
    key_live = None
    for i in range(12):
        st = ram[0x14C8 + i]
        if st != 0:
            sid = ram[0x009E + i]
            sx = ram[0x00E4 + i] | (ram[0x14E0 + i] << 8)
            sy = ram[0x00D8 + i] | (ram[0x14D4 + i] << 8)
            if sy >= 32768:
                sy -= 65536
            if sid == 0x1E and st == 8:
                lakitu_alive = True
            elif sid == 0x87 and st == 8:
                cloud_pos = (sx, sy)
            elif sid == 0x80:
                if st == 0x0B:
                    key_carrying = True
                key_live = (sx, sy, st)

    on_ground = ram[0x13EF]

    if key_carrying:
        # Jump/fly RIGHT across the 2-tile center gap (x=224..272) straight into Keyhole (376, 80)!
        dist_h = abs(x - 376) + abs(y_s - 80) * 1.2
        score = 120000.0 - dist_h * 15.0 + (4000.0 if in_cloud else 0.0) - 0.1 * frame
        bucket = (4, x // 24, y_s // 24, 1 if in_cloud else 0)
    elif key_live is not None:
        # Key spawned on top of block (128, 37)! Reward getting ABOVE y=48 (on top of block) OR staying in cloud!
        on_top_b = 12000.0 if y_s <= 44 else 0.0
        dist_k = abs(x - key_live[0]) + abs(y_s - key_live[1]) * 1.5
        # Penalize standing directly underneath block at x=120..136, y>48!
        under_pen = 4000.0 if (116 <= x <= 140 and y_s > 48 and not in_cloud) else 0.0
        score = 65000.0 + on_top_b - dist_k * 12.0 - under_pen + (15000.0 if in_cloud else 0.0) - 0.1 * frame
        bucket = (3, x // 24, y_s // 24, 1 if in_cloud else 0)
    elif in_cloud or (y_s <= 96):
        # First fly UP through the center chute (x=240) PAST the lip at y=80 to y <= 44, THEN go LEFT to Key block (128, 48)!
        if x > 216 and y_s > 44:
            dist_chute = abs(x - 240) + max(0, y_s - 36) * 2.5
            score = 40000.0 - dist_chute * 10.0 - 0.1 * frame
            bucket = (2, x // 32, y_s // 24, 0)
        else:
            dist_blk = abs(x - 128) + abs(y_s - 64) * 1.5
            score = 56000.0 - dist_blk * 10.0 + (2000.0 if in_cloud else 0.0) - 0.1 * frame
            bucket = (2, x // 32, y_s // 24, 1)
    else:
        # Climb the staircase on the right (x~288, y~240) to stomp Lakitu and hop straight into his cloud!
        if not lakitu_alive and cloud_pos is not None:
            # Only reward if cloud is reachable (x >= 160 or y >= 270)!
            if cloud_pos[0] < 160 and cloud_pos[1] < 270:
                return -1e6, None, False, True
            dist_c = abs(x - cloud_pos[0]) + abs(y_s - cloud_pos[1]) * 1.5
            score = 20000.0 - dist_c * 8.0 - 0.1 * frame
            bucket = (1, x // 32, y_s // 32, on_ground)
        else:
            # Climb right staircase to (288, 224)!
            dist_stair = abs(x - 288) + abs(y_s - 224) * 2.0
            score = 8000.0 - dist_stair * 5.0 + 300.0 * ram[0x0019] - 0.1 * frame
            bucket = (0, x // 32, y_s // 32, on_ground)

    return score, bucket, False, False


def _tile_at(ram: memoryview, x_px: int, y_px: int) -> int:
    tx = x_px // 16
    ty = y_px // 16
    s = tx // 16
    cx = tx % 16
    off = 0xC800 + s * 0x1B0 + ty * 16 + cx
    return ram[off] | (ram[0x10000 + off] << 8)


def eval_sw4_phase1(ram: memoryview, frame: int, ctx: dict) -> tuple[float, Any, bool, bool]:
    """SW4 Phase 1 (Cape Mario!): cross rotating platforms + pipes to the green mushroom ledge (x >= 3550, y <= 248, on_ground, pwr==2)."""
    mode = ram[0x0100]
    anim = ram[0x0071]
    lives = s8(ram, 0x0DBE)
    if lives < ctx["lives0"] or anim == 9 or mode != 0x14:
        return -1e9, None, False, True
    if ram[0x1493] > 0 or ram[0x1426] != 0:
        return -1e9, None, False, True
    if ram[0x1434] > 0:
        return 2e6 - frame, ("done",), True, False
    power = ram[0x0019]
    if power != 2:
        return -1e9, None, False, True

    x = u16(ram, 0x0094)
    y = u16(ram, 0x0096)
    y_s = y - 65536 if y >= 32768 else y
    if y_s > 405:
        return -1e9, None, False, True
    on_ground = ram[0x13EF]
    vy = s8(ram, 0x007D)

    if x >= 3550 and y_s <= 248 and on_ground == 1:
        return 1e6 - frame, ("mushroom_ledge",), True, False

    safe_b = 110.0 if on_ground else (45.0 if vy <= 0 else -max(0, y_s - 260) * 1.4)
    elev_b = max(0, 352 - y_s) * 0.45
    score = float(x) + safe_b + elev_b + 0.3 * max(0, s8(ram, 0x007B)) - 0.05 * frame
    bucket = (x // 48, max(-1, y_s // 48), on_ground)
    return score, bucket, False, False


def eval_sw4_phase2(ram: memoryview, frame: int, ctx: dict) -> tuple[float, Any, bool, bool]:
    """SW4 Phase 2 (Cape Mario!): glide LEFT off mushroom ledge (x=3632) onto Keyhole shelf (x=3376..3488, y=352), Cape-spin Key block (3392, 352), grab Key -> Keyhole (3464, 352)!"""
    mode = ram[0x0100]
    anim = ram[0x0071]
    lives = s8(ram, 0x0DBE)
    if lives < ctx["lives0"] or anim == 9 or mode != 0x14:
        return -1e9, None, False, True
    if ram[0x1493] > 0 or ram[0x1426] != 0:
        return -1e9, None, False, True
    if ram[0x1434] > 0:
        return 2e6 - frame, ("sw4_keyhole",), True, False

    x = u16(ram, 0x0094)
    y = u16(ram, 0x0096)
    y_s = y - 65536 if y >= 32768 else y
    if y_s > 405 or x < 3320 or x > 3700:
        return -1e9, None, False, True

    power = ram[0x0019]
    if power != 2:
        return -1e9, None, False, True

    on_ground = ram[0x13EF]
    block_hit = (_tile_at(ram, 3392, 352) != 0x125)

    key_carrying = False
    key_live = None
    for i in range(12):
        st = ram[0x14C8 + i]
        if st != 0 and ram[0x009E + i] == 0x80:
            if st == 0x0B:
                key_carrying = True
            sx = ram[0x00E4 + i] | (ram[0x14E0 + i] << 8)
            sy = ram[0x00D8 + i] | (ram[0x14D4 + i] << 8)
            if sy >= 32768:
                sy -= 65536
            key_live = (sx, sy, st)

    if key_carrying:
        dist_h = abs(x - 3464) + abs(y_s - 352)
        score = 160000.0 - dist_h * 20.0 - 0.1 * frame
        bucket = (4, x // 16, y_s // 24, on_ground)
    elif key_live is not None or block_hit:
        if key_live is not None:
            dist_k = abs(x - key_live[0]) + abs(y_s - key_live[1])
            score = 120000.0 - dist_k * 15.0 - 0.1 * frame
        else:
            score = 110000.0 - abs(x - 3392) * 10.0 - 0.1 * frame
        bucket = (3, x // 16, y_s // 24, on_ground)
    elif y_s >= 300 and 3360 <= x <= 3510:
        # Landed on the Keyhole shelf! Walk left to Key block (3392, 352) and Cape-spin (Y)!
        dist_blk = abs(x - 3408) + abs(y_s - 340)
        score = 70000.0 - dist_blk * 12.0 + (3000.0 if on_ground else 0.0) - 0.1 * frame
        bucket = (2, x // 16, y_s // 24, on_ground)
    elif y_s > 248:
        # Gliding down underneath the mushroom ledge: steer HARD LEFT toward x=3460!
        score = 45000.0 - abs(x - 3450) * 20.0 + (y_s - 248) * 15.0 - 0.1 * frame
        bucket = (1, x // 20, y_s // 20, 0)
    else:
        # Still on top of mushroom ledge: walk right to edge x=3632 to drop off!
        score = 20000.0 - abs(x - 3632) * 10.0 - 0.1 * frame
        bucket = (0, x // 20, y_s // 20, on_ground)

    return score, bucket, False, False


def eval_keyhole_target(ram: memoryview, frame: int, ctx: dict) -> tuple[float, Any, bool, bool]:
    """Generic secret keyhole evaluator using exact (key_x, key_y) and (kh_x, kh_y)!"""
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
        # Forbid message boxes (like Yoshi hatching text!)
        return -1e6, None, False, True
    sub = ram[0x141A] & 0x7F
    if ctx.get("forbid_sublevel", True) and (sub > 0 or anim in (5, 6)):
        return -1e9, None, False, True

    x = u16(ram, 0x0094)
    y = u16(ram, 0x0096)
    y_s = y - 65536 if y >= 32768 else y
    pit_y = ctx.get("pit_y", 415)
    if not ctx.get("vertical", False) and y_s > pit_y:
        return -1e9, None, False, True

    power = ram[0x0019]
    carrying = ram[0x148F]
    on_ground = ram[0x13EF]
    yoshi = 1 if ram[0x187A] > 0 else 0

    kx, ky = ctx["key_xy"]
    hx, hy = ctx["kh_xy"]

    # Check live Key (0x80) and Keyhole (0x0E) sprites!
    key_carrying = False
    key_live = None
    kh_live = None
    in_cloud = False
    for i in range(12):
        st = ram[0x14C8 + i]
        if st != 0:
            sid = ram[0x009E + i]
            sx = ram[0x00E4 + i] | (ram[0x14E0 + i] << 8)
            sy = ram[0x00D8 + i] | (ram[0x14D4 + i] << 8)
            if not ctx.get("vertical", False) and sy >= 32768:
                sy -= 65536
            if sid == 0x80:
                if st == 0x0B:
                    key_carrying = True
                key_live = (sx, sy, st)
            elif sid == 0x0E:
                kh_live = (sx, sy)
            elif sid == 0x87:  # Lakitu cloud!
                if abs(sx - x) < 24 and abs(sy - y_s) < 32:
                    in_cloud = True

    tx_k, ty_k = (key_live[0], key_live[1]) if key_live else (kx, ky)
    tx_h, ty_h = kh_live if kh_live else (hx, hy)

    pwr_b = 500.0 if power == 2 else (150.0 if power >= 1 else 0.0)
    yoshi_b = ctx.get("yoshi_bonus", 0.0) * yoshi
    cloud_b = 4000.0 if in_cloud else 0.0

    if key_carrying:
        dist_h = abs(x - tx_h) + abs(y_s - ty_h)
        score = 80000.0 - dist_h * 15.0 + pwr_b + yoshi_b - 0.1 * frame
        bucket = (2, x // 40, y_s // 40, on_ground)
    else:
        # Weight X and Y appropriately
        yw = ctx.get("y_weight", 1.5)
        dist_k = abs(x - tx_k) + abs(y_s - ty_k) * yw
        # Optional cape flight altitude boost (e.g. for SW4!)
        fly_b = 0.0
        if ctx.get("want_high_after_x") and x >= ctx["want_high_after_x"]:
            fly_b = max(0, 340 - max(-40, y_s)) * 4.0
        score = 30000.0 - dist_k * 4.0 + fly_b + pwr_b + yoshi_b + cloud_b + (40.0 if on_ground else 0.0) - 0.1 * frame
        bucket = (1 if key_live else 0, x // 48, y_s // 48, on_ground)

    return score, bucket, False, False


def enter_star_world_1() -> tuple[np.ndarray, bytes]:
    if _has_seg("08a_enter_sw1"):
        arr, st, _ = load_segment("08a_enter_sw1")
        print("=== 08a_enter_sw1: CACHED ===")
        return arr, st
    _, st, _ = load_segment("07_dsh_secret_to_star_ow")
    env = make_smw_fast_env(st)
    acts = []
    nop = np.zeros(12, dtype=np.int8)
    b = chord("B")
    # Dismiss any post-Big-Boo Save prompt and activate Star Road Warp 1 -> Star World (submap 6)!
    for f in range(450):
        act = b if (env.wram[0x1F11] != 6 and (f % 16) < 4) else nop
        env.step(act)
        acts.append(act)
        if env.wram[0x1F11] == 6 and env.wram[0x100] == 0x0E and env.wram[0x13D9] == 3 and f > 60:
            break
    assert env.wram[0x1F11] == 6, f"Did not warp to Star World! submap={env.wram[0x1F11]} ow=({u16(env.wram,0x1F17)},{u16(env.wram,0x1F19)})"
    for _ in range(20):
        env.step(nop)
        acts.append(nop)
    w = record_ow_walk_and_enter(env, ["U"], enter=True)
    all_acts = np.concatenate([np.stack(acts), w], axis=0)
    s = smw_snapshot(env.wram)
    print(f"Entered Star World 1: {len(all_acts)}f trans={s['trans']:#x} x={s['x']} y={s['y']} pwr={s['power']}")
    assert s["mode"] == 0x14 and s["trans"] == 0x58
    st_end = env.em.get_fast_state()
    save_segment("08a_enter_sw1", all_acts, st_end, {"snap": s})
    return all_acts, st_end


def walk_star_ow_bfs(env, visited_trans: set[int], *, max_depth: int = 3) -> np.ndarray:
    """BFS up to max_depth steps on Star World OW (submap 6) to find & enter the next unvisited level!"""
    from collections import deque

    start_st = env.em.get_fast_state()
    start_ow = (u16(env.wram, 0x1F17), u16(env.wram, 0x1F19))
    seen_ow = {start_ow}
    q = deque([((), start_st)])

    while q:
        path, st = q.popleft()
        # Check if pressing B here enters a NEW level (mode 0x14, trans not in visited_trans)!
        if path:
            et = make_smw_fast_env(st)
            _ = record_ow_walk_and_enter(et, [], enter=True)
            s = smw_snapshot(et.wram)
            if s["mode"] == 0x14 and s["trans"] not in visited_trans:
                # Restore start_st (fastcore env is a process singleton!) before committing walk + enter!
                env.em.set_state(start_st)
                w1 = record_ow_walk_and_enter(env, list(path), enter=False)
                w2 = record_ow_walk_and_enter(env, [], enter=True)
                s_real = smw_snapshot(env.wram)
                print(f"  Star OW BFS {list(path)} -> ow=({s_real['ow_x']},{s_real['ow_y']}) entered trans={s_real['trans']:#x} pwr={s_real['power']}")
                return np.concatenate([w1, w2], axis=0)
        if len(path) >= max_depth:
            continue
        for d in ("U", "R", "L", "D"):
            et = make_smw_fast_env(st)
            _ = record_ow_walk_and_enter(et, [d], enter=False)
            if et.wram[0x1F11] != 6:
                continue
            new_ow = (u16(et.wram, 0x1F17), u16(et.wram, 0x1F19))
            if new_ow not in seen_ow:
                seen_ow.add(new_ow)
                q.append((path + (d,), et.em.get_fast_state()))

    raise RuntimeError(f"Star OW BFS could not find unvisited level from {start_ow}, seen={seen_ow}")


def run_star_level(
    seg_name: str,
    start_state: bytes,
    chords: tuple[str, ...],
    visited_trans: set[int],
    expected_exits: int,
    *,
    eval_fn=eval_keyhole_target,
    chunk: int = 8,
    width: int = 28,
    max_steps: int = 350,
    vertical: bool = False,
    enter_next: bool = True,
    extra_ctx: dict | None = None,
) -> tuple[np.ndarray, bytes]:
    if _has_seg(seg_name):
        arr, st, meta = load_segment(seg_name)
        print(f"=== {seg_name}: CACHED ({len(arr)}f, next_trans={meta.get('snap', {}).get('trans')}) ===")
        return arr, st

    ow_ckpt = f"{seg_name}_ow"
    if _has_seg(ow_ckpt):
        lvl_and_ow_acts, st_ow, _ = load_segment(ow_ckpt)
        e_end = make_smw_fast_env(st_ow)
        s_ow = smw_snapshot(e_end.wram)
        print(f"=== {ow_ckpt}: CACHED ({len(lvl_and_ow_acts)}f, ow=({s_ow['ow_x']},{s_ow['ow_y']}) exits={s_ow['exits']}) ===")
    else:
        env = make_smw_fast_env(start_state)
        s0 = smw_snapshot(env.wram)
        sprs = decode_level_sprites(env.wram)
        keys = [(sx, sy) for sid, sx, sy in sprs if sid == 0x80]
        khs = [(sx, sy) for sid, sx, sy in sprs if sid == 0x0E]
        print(f"=== {seg_name}: trans={s0['trans']:#x} vert={vertical} x={s0['x']} y={s0['y']} pwr={s0['power']} lives={s0['lives']} ===")
        print(f"  Decoded Keys={keys} Keyholes={khs} (total sprites={len(sprs)})")
        assert khs, f"No Keyhole found in {seg_name}! sprites={sprs[:20]}"

        ctx = {
            "lives0": s0["lives"],
            "key_xy": keys[0] if keys else khs[0],
            "kh_xy": khs[0],
            "vertical": vertical,
            **(extra_ctx or {}),
        }
        res = smw_beam_search(
            start_state,
            eval_fn,
            chords,
            chunk=chunk,
            width=width,
            max_steps=max_steps,
            jobs=4,
            user_ctx=ctx,
            early_check_every=max(2, chunk // 2),
            max_per_bucket=1,
            log_every=25,
        )
        e_end = make_smw_fast_env(res.final_state or start_state)
        s_end = smw_snapshot(e_end.wram)
        print(f"  {seg_name} beam: found={res.found} frames={res.frames} dt={res.elapsed_s:.1f}s snap=x:{s_end['x']} y:{s_end['y']} pwr:{s_end['power']} kh:{s_end['keyhole_timer']}")
        if not res.found or res.final_state is None:
            print("  FAIL sprites:", list_sprites(e_end.wram))
            dump_screenshot(res.final_state or start_state, BUILD_DIR / f"debug_{seg_name}_fail.png")
            sys.exit(1)

        wait_acts = record_wait_overworld(e_end, max_frames=1600)
        nop = np.zeros(12, dtype=np.int8)
        pad = []
        for _ in range(15):
            e_end.step(nop)
            pad.append(nop)
        s_ow = smw_snapshot(e_end.wram)
        print(f"  After {seg_name} OW: +{len(wait_acts)}f mode={s_ow['mode']:#x} submap={s_ow['ow_submap']} ow=({s_ow['ow_x']},{s_ow['ow_y']}) exits={s_ow['exits']} pwr={s_ow['power']}")
        assert s_ow["mode"] == 0x0E and s_ow["exits"] == expected_exits, f"Expected exits={expected_exits}, got {s_ow}"
        lvl_and_ow_acts = np.concatenate([res.actions, wait_acts, np.stack(pad)], axis=0)
        save_segment(ow_ckpt, lvl_and_ow_acts, e_end.em.get_fast_state(), {"snap": s_ow})

    if enter_next:
        walk_acts = walk_star_ow_bfs(e_end, visited_trans, max_depth=3)
    else:
        walk_acts = np.zeros((0, 12), dtype=np.int8)

    total = np.concatenate([lvl_and_ow_acts, walk_acts], axis=0)
    s_next = smw_snapshot(e_end.wram)
    st_end = e_end.em.get_fast_state()
    save_segment(seg_name, total, st_end, {"snap": s_next})
    return total, st_end


def main() -> None:
    _, st = enter_star_world_1()
    visited = {0x58}

    # 08: Star World 1 (0x58, vertical!) -> walk to Star World 2!
    _, st = run_star_level(
        "08_sw1_to_sw2",
        st,
        SW1_CHORDS,
        visited,
        expected_exits=8,
        chunk=8,
        width=28,
        max_steps=260,
        vertical=True,
        extra_ctx={"y_weight": 2.0},
    )
    visited.add(int(make_smw_fast_env(st).wram[0x13BF]))

    # 09: Star World 2 (0x54, underwater!) -> walk to Star World 3!
    _, st = run_star_level(
        "09_sw2_to_sw3",
        st,
        SW2_CHORDS,
        visited,
        expected_exits=9,
        chunk=16,
        width=20,
        max_steps=260,
        vertical=False,
        extra_ctx={"y_weight": 1.2, "pit_y": 425},
    )
    visited.add(int(make_smw_fast_env(st).wram[0x13BF]))

    # 10: Star World 3 (1-screen!) -> keep Cape Mario (pwr=2) -> walk to Star World 4!
    _, st = run_star_level(
        "10_sw3_to_sw4",
        st,
        SW3_CHORDS,
        visited,
        expected_exits=10,
        eval_fn=eval_sw3_secret,
        chunk=8,
        width=24,
        max_steps=200,
        vertical=False,
        extra_ctx={"keep_cape": True},
    )
    visited.add(int(make_smw_fast_env(st).wram[0x13BF]))

    # 11: Star World 4 (2-phase: reach upper shelf -> grab shell, drop to Keyhole shelf, open Key block -> Keyhole!)
    if _has_seg("11_sw4_to_bowser_ow"):
        _, st, _ = load_segment("11_sw4_to_bowser_ow")
        print("=== 11_sw4_to_bowser_ow: CACHED ===")
    else:
        if _has_seg("11a_sw4_shelf"):
            p1_acts, st_shelf, _ = load_segment("11a_sw4_shelf")
            print(f"=== 11a_sw4_shelf: CACHED ({len(p1_acts)}f) ===")
        else:
            e4 = make_smw_fast_env(st)
            s4 = smw_snapshot(e4.wram)
            print(f"=== 11a SW4 Phase 1 (to upper shelf x>=3220): trans={s4['trans']:#x} x={s4['x']} y={s4['y']} pwr={s4['power']} ===")
            sw4_p1_chords = (
                "R+Y",
                "R+Y+B",
                "R+Y/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B",
                "R+Y/R+Y+A/R+Y+A/R+Y+A/R+Y+A/R+Y+A/R+Y+A/R+Y+A/R+Y+A/R+Y+A",
                "R+B",
                "L+Y",
                "L+Y/L+Y+B/L+Y+B/L+Y+B/L+Y+B/L+Y+B/L+Y+B/L+Y+B/L+Y+B/L+Y+B",
                "-",
            )
            res4a = smw_beam_search(
                st,
                eval_sw4_phase1,
                sw4_p1_chords,
                chunk=10,
                width=24,
                max_steps=350,
                jobs=4,
                user_ctx={"lives0": s4["lives"]},
                early_check_every=5,
                max_per_bucket=1,
                log_every=25,
            )
            e4a = make_smw_fast_env(res4a.final_state or st)
            s4a = smw_snapshot(e4a.wram)
            print(f"  11a result: found={res4a.found} frames={res4a.frames} dt={res4a.elapsed_s:.1f}s snap=x:{s4a['x']} y:{s4a['y']} pwr:{s4a['power']}")
            if not res4a.found or res4a.final_state is None:
                dump_screenshot(res4a.final_state or st, BUILD_DIR / "debug_11a_fail.png")
                sys.exit(1)
            p1_acts, st_shelf = res4a.actions, res4a.final_state
            save_segment("11a_sw4_shelf", p1_acts, st_shelf, {"snap": s4a})

        e4b0 = make_smw_fast_env(st_shelf)
        s4b0 = smw_snapshot(e4b0.wram)
        print(f"=== 11b SW4 Phase 2 (Shell -> Drop -> Key -> Keyhole): x={s4b0['x']} y={s4b0['y']} spr={[(p['id'], p['x'], p['y']) for p in list_sprites(e4b0.wram)]} ===")
        sw4_p2_chords = (
            "R+Y",
            "R+Y+B",
            "R+B",
            "L+B",
            "L+Y+B",
            "L+Y",
            "L/L+Y/L/L+Y/L/L+Y/L/L+Y",
            "R/R+Y/R/R+Y/R/R+Y/R/R+Y",
            "L",
            "R",
            "B",
            "-",
        )
        res4b = smw_beam_search(
            st_shelf,
            eval_sw4_phase2,
            sw4_p2_chords,
            chunk=8,
            width=32,
            max_steps=200,
            jobs=4,
            user_ctx={"lives0": s4b0["lives"]},
            early_check_every=4,
            max_per_bucket=1,
            log_every=25,
        )
        e4b = make_smw_fast_env(res4b.final_state or st_shelf)
        s4b = smw_snapshot(e4b.wram)
        print(f"  11b result: found={res4b.found} frames={res4b.frames} dt={res4b.elapsed_s:.1f}s snap=x:{s4b['x']} y:{s4b['y']} kh:{s4b['keyhole_timer']}")
        if not res4b.found or res4b.final_state is None:
            print("  11b sprites:", list_sprites(e4b.wram))
            dump_screenshot(res4b.final_state or st_shelf, BUILD_DIR / "debug_11b_fail.png")
            sys.exit(1)

        wait_acts = record_wait_overworld(e4b, max_frames=1600)
        nop = np.zeros(12, dtype=np.int8)
        pad = []
        for _ in range(15):
            e4b.step(nop)
            pad.append(nop)
        s_ow = smw_snapshot(e4b.wram)
        print(f"  After SW4 OW: +{len(wait_acts)}f mode={s_ow['mode']:#x} submap={s_ow['ow_submap']} ow=({s_ow['ow_x']},{s_ow['ow_y']}) exits={s_ow['exits']}")
        assert s_ow["mode"] == 0x0E and s_ow["exits"] == 11, f"Expected exits=11, got {s_ow}"
        total = np.concatenate([p1_acts, res4b.actions, wait_acts, np.stack(pad)], axis=0)
        st = e4b.em.get_fast_state()
        save_segment("11_sw4_to_bowser_ow", total, st, {"snap": s_ow})

    # Probe walking from SW4 clear OW to Star Road Warp 5 -> Bowser's Castle Front Door!
    env = make_smw_fast_env(st)
    print("At SW4 clear OW:", smw_snapshot(env.wram))
    for d in ["R", "D", "L", "U"]:
        et = make_smw_fast_env(st)
        _ = record_ow_walk_and_enter(et, [d], enter=False)
        s = smw_snapshot(et.wram)
        print(f"  SW4 OW dir={d}: submap={s['ow_submap']} ow=({s['ow_x']},{s['ow_y']})")
    print("=== ALL 4 STAR WORLD SECRET EXITS COMPLETE! ===")


if __name__ == "__main__":
    main()
