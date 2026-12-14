"""Picklable beam-search evaluators for The Magical Quest (SNES)."""

from __future__ import annotations

from typing import Any

from magical_quest.route_builder import u16


def eval_area_advance(wram: memoryview, frame: int, ctx: dict[str, Any]):
    """Advance through a scrolling area (horizontal, vertical, or point) until transition."""
    px = u16(wram, 0x049C)
    py = u16(wram, 0x049F)
    hp = int(wram[0x02B1])
    lives = int(wram[0x0372])
    active = int(wram[0x02C0])
    p_state = int(wram[0x0490])
    sub_a = int(wram[0x02AC])
    sub_b = int(wram[0x02AD])
    stage = int(wram[0x02AB])

    min_lives = ctx.get("min_lives", 1)
    min_hp = ctx.get("min_hp", 1)
    if lives < min_lives or (p_state != 0 and hp < min_hp):
        return -1e9, None, False, True
    if ctx.get("max_y") is not None and p_state != 0 and py > ctx["max_y"]:
        return -1e9, None, False, True
    if ctx.get("max_y") is not None and p_state != 0 and py > ctx["max_y"]:
        return -1e9, None, False, True
    if ctx.get("min_y") is not None and p_state != 0 and py < ctx["min_y"]:
        return -1e9, None, False, True
    if ctx.get("min_x") is not None and p_state != 0 and px < ctx["min_x"]:
        return -1e9, None, False, True
    if ctx.get("max_x") is not None and p_state != 0 and px > ctx["max_x"]:
        return -1e9, None, False, True

    orig_stage = ctx["orig_stage"]
    orig_sub_a = ctx["orig_sub_a"]

    trans = False
    if frame > ctx.get("min_trans_frame", 20) and ctx.get("detect_transition", True):
        if stage != orig_stage or sub_a != orig_sub_a:
            trans = True
        elif p_state == 0 and hp >= min_hp and lives >= min_lives:
            trans = True
        elif active == 0 and hp >= min_hp and lives >= min_lives:
            trans = True
        elif ctx.get("orig_outfit") is not None and int(wram[0x02C3]) != ctx["orig_outfit"]:
            trans = True

    if trans:
        return 1e6 + hp * 500.0 - frame * 0.1, ("trans",), True, False

    mode = ctx.get("mode", "right")
    hp_w = ctx.get("hp_weight", 120.0)
    target_x = ctx.get("target_x")
    target_y = ctx.get("target_y")

    if mode == "right":
        prog = float(px) + ctx.get("y_bias", 0.0) * (1000.0 - py)
        done = target_x is not None and px >= target_x
    elif mode == "left":
        prog = float(8192 - px) + ctx.get("y_bias", 0.0) * (1000.0 - py)
        done = target_x is not None and px <= target_x
    elif mode == "up":
        prog = float(8192 - py) + ctx.get("x_bias", 0.0) * px
        done = target_y is not None and py <= target_y
    elif mode == "down":
        prog = float(py) + ctx.get("x_bias", 0.0) * px
        done = target_y is not None and py >= target_y
    elif mode == "point":
        tx, ty = ctx["goal_x"], ctx["goal_y"]
        dist = ((px - tx) ** 2 + (py - ty) ** 2) ** 0.5
        prog = 10000.0 - dist
        done = dist <= ctx.get("goal_r", 24.0)
    else:
        prog = float(px)
        done = False

    magic_w = ctx.get("magic_weight", 0.0)
    water_w = ctx.get("water_weight", 0.0)
    score = (
        prog
        + hp * hp_w
        + int(wram[0x02B7]) * magic_w
        + int(wram[0x02B9]) * water_w
        - frame * 0.05
    )
    if done:
        score += 1e5
    bx = ctx.get("bucket_x", 20)
    by = ctx.get("bucket_y", 24)
    bucket = (px // bx, py // by)
    return score, bucket, done, False


def eval_boss_fight(wram: memoryview, frame: int, ctx: dict[str, Any]):
    """Defeat a boss at ``boss_addr`` with HP at ``boss_addr + hp_off``."""
    px = u16(wram, 0x049C)
    py = u16(wram, 0x049F)
    hp = int(wram[0x02B1])
    lives = int(wram[0x0372])
    p_state = int(wram[0x0490])
    stage = int(wram[0x02AB])
    sub_a = int(wram[0x02AC])

    min_lives = ctx.get("min_lives", 1)
    min_hp = ctx.get("min_hp", 1)
    if lives < min_lives or (p_state != 0 and hp < min_hp):
        return -1e9, None, False, True
    if ctx.get("max_y") is not None and p_state != 0 and py > ctx["max_y"]:
        return -1e9, None, False, True

    boss_addr = ctx["boss_addr"]
    hp_off = ctx.get("hp_off", 0x2F)
    max_boss_hp = ctx.get("max_boss_hp", 20)
    b_active = int(wram[boss_addr])
    b_hp = int(wram[boss_addr + hp_off])
    bx = u16(wram, boss_addr + 0x0C)
    by = u16(wram, boss_addr + 0x0F)

    # Check boss defeated!
    boss_dead = False
    if frame > 10:
        if b_active == 0 or b_hp == 0 or b_hp > max_boss_hp + 5:
            boss_dead = True
        elif ctx.get("orig_stage") is not None and stage != ctx["orig_stage"]:
            boss_dead = True
        elif ctx.get("orig_sub_a") is not None and sub_a != ctx["orig_sub_a"]:
            boss_dead = True
        elif ctx.get("unlock_x") is not None and px >= ctx["unlock_x"]:
            boss_dead = True

    if boss_dead:
        return 1e6 + hp * 500.0 - frame * 0.2, ("boss_dead",), True, False

    dmg = max(0, max_boss_hp - b_hp)
    # Optional score bonus for grabbing / throwing / being near boss
    dist = abs(px - bx) + abs(py - by)
    hp_w = ctx.get("hp_weight", 250.0)
    dmg_w = ctx.get("dmg_weight", 4000.0)
    dist_w = ctx.get("dist_weight", 0.6)
    magic_w = ctx.get("magic_weight", 0.0)
    water_w = ctx.get("water_weight", 0.0)
    y_bonus = ctx.get("y_bonus", 0.0) * (250.0 - py)
    score = (
        dmg * dmg_w
        + hp * hp_w
        + int(wram[0x02B7]) * magic_w
        + int(wram[0x02B9]) * water_w
        + y_bonus
        - dist * dist_w
        - frame * 0.1
    )
    if ctx.get("bonus_score_addr") is not None:
        score += u16(wram, ctx["bonus_score_addr"]) * ctx.get("bonus_score_w", 0.5)
    hp_div = ctx.get("bucket_hp_div", 1)
    bucket = (b_hp // hp_div, px // 24, py // 24)
    return score, bucket, False, False


def eval_probe_boss_hit(wram: memoryview, frame: int, ctx: dict[str, Any]):
    """Probe to land a first hit on boss_addr and discover which byte drops."""
    px = u16(wram, 0x049C)
    py = u16(wram, 0x049F)
    hp = int(wram[0x02B1])
    lives = int(wram[0x0372])
    if lives < ctx.get("min_lives", 1) or hp < ctx.get("min_hp", 1):
        return -1e9, None, False, True

    boss_addr = ctx["boss_addr"]
    w0 = ctx["w0"]
    bx = u16(wram, boss_addr + 0x0C)
    by = u16(wram, boss_addr + 0x0F)
    b00 = int(wram[boss_addr])
    # Watch score (0x02A8?) and candidate HP offsets in boss struct
    cand_offs = ctx.get("cand_offs", (0x26, 0x27, 0x28, 0x29, 0x2E, 0x2F, 0x30, 0x3E, 0x3F))
    drops = sum(1 for o in cand_offs if 0 < w0[o] <= 40 and wram[boss_addr + o] < w0[o])
    done = (b00 == 0 and frame > 10) or (drops > 0 and frame > 15)
    dist = abs(px - bx) + abs((py + 12) - by)
    score = drops * 5000.0 + (20000.0 if b00 == 0 else 0.0) - dist + hp * 80.0
    return score, (px // 20, py // 20, drops), done, False


def eval_worm_boss(wram: memoryview, frame: int, ctx: dict[str, Any]):
    """Defeat Stage 1-4 Giant Worm Boss (head at 0x0800, segments 0x0800..0x0B20)."""
    px = u16(wram, 0x049C)
    py = u16(wram, 0x049F)
    hp = int(wram[0x02B1])
    lives = int(wram[0x0372])
    p_state = int(wram[0x0490])
    stage = int(wram[0x02BB])

    min_lives = ctx.get("min_lives", 1)
    min_hp = ctx.get("min_hp", 1)
    if lives < min_lives or (p_state != 0 and hp < min_hp):
        return -1e9, None, False, True
    if ctx.get("max_y") is not None and p_state != 0 and py > ctx["max_y"]:
        return -1e9, None, False, True

    head_active = int(wram[0x0800])
    # Count active worm segments (0x800, 0x8a0, 0x8f0, 0x940, 0x990, 0x9e0, 0xa30, 0xa80, 0xad0, 0xb20)
    seg_addrs = (0x800, 0x8A0, 0x8F0, 0x940, 0x990, 0x9E0, 0xA30, 0xA80, 0xAD0, 0xB20)
    active_segs = sum(1 for a in seg_addrs if wram[a] != 0)
    # 0x800+0x11 wraps downward by 4 on each hit (0 -> 252 -> 248 -> ...)
    h11 = int(wram[0x0811])
    hits_from_11 = (256 - h11) if h11 >= 128 else 0

    if frame > 40 and (head_active == 0 or active_segs == 0 or stage != 1):
        return 1e6 + hp * 500.0 - frame * 0.2, ("worm_dead",), True, False

    wx = u16(wram, 0x080C)
    wy = u16(wram, 0x080F)
    segs_killed = 10 - active_segs
    # Prefer being above the worm's head (y < wy) and close horizontally
    dist = abs(px - wx) + abs((py + 24) - wy)
    score = (
        segs_killed * 12000.0
        + hits_from_11 * 1500.0
        + hp * 400.0
        - dist * 0.8
        - frame * 0.1
    )
    # Keep track of distinct hit/segment states in buckets
    bucket = (segs_killed, hits_from_11 // 4, px // 24, py // 24)
    return score, bucket, False, False


def eval_carpet_ride(wram: memoryview, frame: int, ctx: dict[str, Any]):
    """Ride a magic carpet at ``carpet_addr`` safely down/across a shaft."""
    px = u16(wram, 0x049C)
    py = u16(wram, 0x049F)
    hp = int(wram[0x02B1])
    lives = int(wram[0x0372])
    p_state = int(wram[0x0490])
    stage = int(wram[0x02AB])
    sub_a = int(wram[0x02AC])

    if lives < ctx.get("min_lives", 1) or (p_state != 0 and hp < ctx.get("min_hp", 1)):
        return -1e9, None, False, True
    if frame > 20 and (stage != ctx["orig_stage"] or sub_a != ctx["orig_sub_a"] or p_state == 0):
        return 1e6 + hp * 500.0 - frame * 0.1, ("trans",), True, False

    caddr = ctx.get("carpet_addr", 0x08A0)
    cx = u16(wram, caddr + 0x0C)
    cy = u16(wram, caddr + 0x0F)
    c_act = int(wram[caddr])
    # Require staying near the carpet while above target_y!
    target_y = ctx.get("target_y", 9999)
    if py < target_y and (c_act == 0 or abs(px - cx) > 36 or py > cy + 8 or py < cy - 56):
        return -1e9, None, False, True

    done = py >= target_y
    score = (
        float(cy if c_act else py) * 2.0
        + ctx.get("x_bias", 0.0) * px
        + hp * ctx.get("hp_weight", 250.0)
        - abs(px - cx) * 0.5
        - frame * 0.05
    )
    if done:
        score += 1e5
    return score, (px // 20, py // 24), done, False


