"""RAM-reactive Boss FSMs & evaluators for DKC Worlds 5–7 bosses.

Kept separate from ``token_solver.py`` to stay well below the ~1000 LOC
soft file cap while remaining top-level importable for ``spawn`` workers.
"""
from __future__ import annotations

from typing import Any

from snes.donkey_kong_country.token_solver import (
    ADDR_EXIT_TARGET,
    ADDR_LEVEL_ID,
    ADDR_LIVES,
    ADDR_OBJ_ACT,
    ADDR_OBJ_TYPE,
    ADDR_OBJ_X,
    ADDR_OBJ_Y,
    ADDR_PARTNER,
    ADDR_STAGE_CLEARED,
    GROUNDED_VY,
    kong_state,
    u16,
)

# Non-enemy particle/controller/boss types to ignore when scanning arena minions
_DUMB_DRUM_IGNORE = frozenset({0, 1, 2, 23, 42, 60, 102, 105, 108, 112, 116})


def _active_minions(ram: bytes | memoryview) -> list[tuple[int, int, int, int, int]]:
    """Return list of (slot, type, x, y, act) for active arena minions in 5-B."""
    out: list[tuple[int, int, int, int, int]] = []
    for i in range(6, 20):
        t = u16(ram, ADDR_OBJ_TYPE + 2 * i)
        if t == 0 or t in _DUMB_DRUM_IGNORE:
            continue
        x = u16(ram, ADDR_OBJ_X + 2 * i)
        y = u16(ram, ADDR_OBJ_Y + 2 * i)
        act = int(ram[ADDR_OBJ_ACT + 2 * i])
        if 240 <= x <= 530 and y < 400:
            out.append((i, t, x, y, act))
    return out


def dumb_drum_policy(ram: bytes | memoryview, frame: int, ctx: dict[str, Any] | None = None) -> str:
    """Pure RAM-reactive FSM for 5-B Boss Dumb Drum (0xE3, arena x in [272..496])."""
    cfg = ctx or {}
    px, py, _vx, vy, _act, partner, ak = kong_state(ram)
    grounded = vy == GROUNDED_VY

    # Keep DK in front if both Kongs alive (DK can stomp Klumps directly!)
    if ak == 2 and (partner & 1) and frame < 8:
        return "SE"

    dd_type = u16(ram, ADDR_OBJ_TYPE + 10)
    dd_x = u16(ram, ADDR_OBJ_X + 10)
    dd_y = u16(ram, ADDR_OBJ_Y + 10)
    wave = int(ram[0x1503])

    # If Dumb Drum exploded / giant banana spawned, walk to center (384)
    if dd_type != 112 and frame > 120:
        bx = 384
        for i in range(3, 20):
            t = u16(ram, ADDR_OBJ_TYPE + 2 * i)
            if t in (102, 116):
                bx = u16(ram, ADDR_OBJ_X + 2 * i)
                break
        if px < bx - 6:
            return "R+Y"
        if px > bx + 6:
            return "L+Y"
        return "-"

    # Priority 1: Dodge Dumb Drum slam!
    if dd_type == 112 and dd_y < 215 and abs(px - dd_x) < 72:
        tx = 472 if dd_x < 384 else 296
        if px < tx - 8:
            return "R+Y"
        if px > tx + 8:
            return "L+Y"
        return "-"

    # Priority 2: Stomp active minions
    minions = _active_minions(ram)
    if minions:
        # Pick closest minion horizontally
        m_slot, m_type, mx, my, m_act = min(minions, key=lambda m: abs(m[2] - px))
        dx = mx - px
        # If falling/jumping over minion, steer directly onto its head
        if not grounded:
            if dx > 6:
                return "R+Y+B" if vy > 0 else "R+Y"
            if dx < -6:
                return "L+Y+B" if vy > 0 else "L+Y"
            return "B" if vy > 0 else "-"
        # Grounded: jump early enough to land on top
        stomp_dist = int(cfg.get("stomp_dist", 54))
        if abs(dx) <= stomp_dist and my <= 120:
            return "R+Y+B" if dx >= 0 else "L+Y+B"
        if dx > 0:
            return "R+Y"
        return "L+Y"

    # Priority 3: Bait Dumb Drum slam on one side, then move to the other
    # Move away from Dumb Drum's X whenever it hovers overhead
    if dd_type == 112:
        if dd_x < 384:
            tx = 468
        else:
            tx = 300
        if abs(px - dd_x) < 60:
            return "R+Y" if px < tx else "L+Y"
        # Stay slightly off-center so slams have room on the other side
        if px < 310:
            return "R+Y"
        if px > 458:
            return "L+Y"
        return "R+Y" if dd_x < px else "L+Y"
    return "-"


def eval_dumb_drum(ram: bytes | memoryview, frame: int, ctx: dict[str, Any]) -> tuple[float, Any, bool, bool]:
    """Evaluator for 5-B Boss Dumb Drum (0xE3)."""
    lid = int(ram[ADDR_LEVEL_ID])
    exit_tgt = int(ram[ADDR_EXIT_TARGET])
    lives = int(ram[ADDR_LIVES])
    partner = int(ram[ADDR_PARTNER])
    px, py, _vx, _vy, act, _, ak = kong_state(ram)

    if lives < ctx["start_lives"] or partner == 2 or (ak == 1 and act == 0x10) or (ak == 2 and act == 120):
        return -1e9, None, False, True

    target_lid = ctx["level_id"]
    if int(ram[ADDR_STAGE_CLEARED]) != 0:
        if exit_tgt != 0:
            return 1e7 - frame, ("DONE",), True, False
        return -1e9, None, False, True
    if lid != target_lid:
        return 1e7 - frame, ("DONE",), True, False

    wave = int(ram[0x1503])
    dd_type = u16(ram, ADDR_OBJ_TYPE + 10)
    dd_act = int(ram[ADDR_OBJ_ACT + 10])
    minions = _active_minions(ram)
    n_min = len(minions)

    # Wave increments 1 -> 2 -> 3 -> 4 -> 5 -> 6/0 on defeat
    eff_wave = wave if wave <= 10 else 0
    if dd_type != 112 and frame > 200:
        eff_wave = 7

    score = eff_wave * 4000.0
    # Once minions spawn, strongly reward killing them (fewer minions = closer to next wave!)
    # Note: distinguish "pre-spawn" vs "minions alive" via dd_y / n_min
    score -= n_min * 600.0
    if n_min > 0:
        nearest = min(minions, key=lambda m: abs(m[2] - px))
        score -= abs(px - nearest[2]) * 0.5
        if py > 75:
            score += 40.0  # encourage jump-stomps
    if dd_type != 112 and frame > 200:
        score += 12000.0 - abs(px - 384) * 2.0
    if partner >= 1:
        score += 350.0
    if ak == 1:
        score += 50.0
    score -= frame * 0.05

    bucket = (eff_wave, n_min, px // 24, 1 if py > 80 else 0, 1 if partner >= 1 else 0)
    return score, bucket, False, False


# ---------------------------------------------------------------------------
# Track-platform stages (6-1 Tanked Up Trouble, 6-5 Platform Perils)
# ---------------------------------------------------------------------------

def _nearest_track_platform(ram: bytes | memoryview, px: int) -> tuple[int, int, int] | None:
    """Return (slot, x, y) of nearest track platform (type=88) within 200px, else None."""
    best = None
    best_d = 220
    for i in range(3, 22):
        t = u16(ram, ADDR_OBJ_TYPE + 2 * i)
        if t == 88:
            x = u16(ram, ADDR_OBJ_X + 2 * i)
            y = u16(ram, ADDR_OBJ_Y + 2 * i)
            d = abs(x - px)
            if d < best_d and y < 60000:
                best_d = d
                best = (i, x, y)
    return best


def track_platform_policy(ram: bytes | memoryview, frame: int, ctx: dict[str, Any] | None = None) -> str:
    """Stay on track platform (type=88), grab fuel drums (type=92), jump enemies."""
    from snes.donkey_kong_country.token_solver import dkc_horizontal_policy
    px, py, _vx, vy, _act, _partner, _ak = kong_state(ram)
    grounded = vy == GROUNDED_VY
    plat = _nearest_track_platform(ram, px)
    if plat is None:
        return dkc_horizontal_policy(ram, frame, ctx)
    _, plat_x, plat_y = plat
    # If platform is still far ahead (>48px), jump/run onto it
    if plat_x - px > 48:
        return "R+Y+B" if grounded else "R+Y"
    # Check for overhead fuel barrel (type=92) or close enemy on platform
    for i in range(3, 22):
        t = u16(ram, ADDR_OBJ_TYPE + 2 * i)
        if t in (0, 1, 2, 56, 60, 88, 90, 105, 108):
            continue
        ox = u16(ram, ADDR_OBJ_X + 2 * i)
        oy = u16(ram, ADDR_OBJ_Y + 2 * i)
        if t == 90 and abs(ox - px) < 34 and oy > py + 8 and grounded:
            return "B"
        if t not in (90, 92) and 0 <= ox - px < 52 and abs(oy - py) < 36 and grounded:
            return "R+Y+B"
    if px < plat_x - 10:
        return "R"
    if px > plat_x + 12:
        return "L"
    return "-"


def eval_track_platform(ram: bytes | memoryview, frame: int, ctx: dict[str, Any]) -> tuple[float, Any, bool, bool]:
    """Evaluator for 6-1 Tanked Up Trouble & 6-5 Platform Perils."""
    from snes.donkey_kong_country.token_solver import ADDR_BONUS_TIMER, ADDR_CAM_X, ADDR_TILE_X
    lid = int(ram[ADDR_LEVEL_ID])
    exit_tgt = int(ram[ADDR_EXIT_TARGET])
    lives = int(ram[ADDR_LIVES])
    partner = int(ram[ADDR_PARTNER])
    cam_x = u16(ram, ADDR_CAM_X)
    px, py, _vx, _vy, act, _, ak = kong_state(ram)

    if lives < ctx["start_lives"] or partner == 2 or (ak == 1 and act == 0x10) or (ak == 2 and act == 120):
        return -1e9, None, False, True
    if py > 60000:
        return -1e9, None, False, True

    target_lid = ctx["level_id"]
    if lid != target_lid and int(ram[ADDR_BONUS_TIMER]) != 0:
        return -1e9, None, False, True
    if lid != target_lid and not ctx.get("allow_warp", False):
        return -1e9, None, False, True
    if int(ram[ADDR_STAGE_CLEARED]) != 0:
        if exit_tgt != 0:
            return 1e7 - frame, ("DONE",), True, False
        return -1e9, None, False, True

    goal_cam_x = ctx.get("goal_cam_x")
    if goal_cam_x is not None and cam_x >= int(goal_cam_x):
        return 1e7 - frame, ("LEG_DONE",), True, False

    tile_x = u16(ram, ADDR_TILE_X)
    rel_x = (px - tile_x) & 0xFFFF
    if rel_x > 500:
        rel_x = 0

    score = float(cam_x) + float(rel_x) * 0.25
    plat = _nearest_track_platform(ram, px)
    on_plat = 0
    fuel_b = 0
    if plat is not None:
        plat_slot, plat_x, plat_y = plat
        dx_p = abs(px - plat_x)
        if dx_p <= 56 and py >= plat_y - 18:
            on_plat = 1
            score += float(ctx.get("on_plat_bonus", 450.0)) - dx_p * 1.0
        elif px > plat_x + 120:
            score -= (px - plat_x - 120) * 3.5
        if ctx.get("use_plat_fuel", False):
            fuel = min(int(ram[0x116D + 2 * plat_slot]), 6)
            score += fuel * float(ctx.get("fuel_weight", 320.0))
            fuel_b = fuel
    if partner >= 1:
        score += 120.0
    score -= frame * 0.02

    bx = cam_x // int(ctx.get("bucket_x", 32))
    by = py // int(ctx.get("bucket_y", 32))
    return score, (bx, by, on_plat, fuel_b, 1 if (partner & 1) else 0), False, False


# ---------------------------------------------------------------------------
# Final Boss: 7-B King K. Rool (0x68, Gang-Plank Galleon -> Real Credits)
# ---------------------------------------------------------------------------

def krool_policy(ram: bytes | memoryview, frame: int, ctx: dict[str, Any] | None = None) -> str:
    """RAM-reactive FSM for King K. Rool (0x68): dodge crown/dash/cannonballs, stomp bare head."""
    px, py, _vx, vy, _act, partner, ak = kong_state(ram)
    grounded = vy == GROUNDED_VY

    kx = u16(ram, ADDR_OBJ_X + 12)
    ky = u16(ram, ADDR_OBJ_Y + 12)
    kact = int(ram[ADDR_OBJ_ACT + 12])
    ktype = u16(ram, ADDR_OBJ_TYPE + 12)

    # Intro or Fake Kredits (K. Rool off-screen / collapsed): wait safely near left edge
    if ktype != 112 or ky > 460:
        if px > 96:
            return "L+Y"
        if px < 48:
            return "R+Y"
        return "-"

    # Dodge falling cannonballs or flying crown in slots >= 7
    for i in range(7, 20):
        t = u16(ram, ADDR_OBJ_TYPE + 2 * i)
        if t in (0, 23, 60, 105, 108, 117):
            continue
        ox = u16(ram, ADDR_OBJ_X + 2 * i)
        oy = u16(ram, ADDR_OBJ_Y + 2 * i)
        if oy > 330 and abs(ox - px) < 40:
            # Falling cannonball directly overhead -> dodge sideways
            return "L+Y" if px > ox else "R+Y"
        if oy <= 340 and abs(ox - px) < 62 and grounded:
            # Crown flying low -> jump over it toward K. Rool!
            return "R+Y+B" if kx > px else "L+Y+B"

    # High leap (Phase 3): run underneath K. Rool
    if ky > 345 and abs(px - kx) < 95:
        tx = 80 if kx > 256 else 432
        return "R+Y" if px < tx else "L+Y"

    # Charging across deck (act==165): wait near middle and jump early over K. Rool!
    if kact == 165:
        if abs(px - kx) < 115:
            if grounded:
                return "L+Y+B" if kx < px else "R+Y+B"
            return "L+Y+B" if kx < px else "R+Y+B"
        if px < 220:
            return "R+Y"
        if px > 292:
            return "L+Y"
        return "-"

    # Crown thrown / bare head vulnerable (act==166): wait at safe distance until 0x1AF1==2!
    if kact == 166:
        bare_head = int(ram[0x1AF1]) == 2
        dx = kx - px
        if not bare_head:
            # Winding up crown throw -> stay ~160px away facing K. Rool!
            tx = kx - 160 if kx > 256 else kx + 160
            if px < tx - 14:
                return "R+Y"
            if px > tx + 14:
                return "L+Y"
            return "-"
        # Bare head vulnerable -> jump over crown & stomp!
        if abs(dx) < 96 and grounded:
            return "R+Y+B" if dx >= 0 else "L+Y+B"
        if not grounded:
            if dx > 8:
                return "R+Y+B" if vy > 0 else "R+Y"
            if dx < -8:
                return "L+Y+B" if vy > 0 else "L+Y"
            return "-"
        return "R+Y" if dx > 0 else "L+Y"

    # Default (hurt/recovering): wait near center so we never get cornered
    tx = 210 if kx > 256 else 302
    if px < tx - 12:
        return "R+Y"
    if px > tx + 12:
        return "L+Y"
    return "-"


def eval_krool(ram: bytes | memoryview, frame: int, ctx: dict[str, Any]) -> tuple[float, Any, bool, bool]:
    """Evaluator for King K. Rool (0x68): tracks hit counter (0x15D5) & bare-head flag (0x1AF1==2)."""
    lid = int(ram[ADDR_LEVEL_ID])
    lives = int(ram[ADDR_LIVES])
    partner = int(ram[ADDR_PARTNER])
    px, py, _vx, _vy, act, _, ak = kong_state(ram)

    if lives < ctx["start_lives"] or partner == 2 or (ak == 1 and act == 0x10) or (ak == 2 and act == 120):
        return -1e9, None, False, True

    # Real victory leaves level_id 0x68 (into Banana Hoard / Real Credits!)
    if lid != ctx["level_id"] and frame > 60:
        return 1e7 - frame, ("DONE",), True, False

    hit_addr = ctx.get("hit_addr")
    hits = int(ram[hit_addr]) if hit_addr is not None else 0
    done_hits = ctx.get("done_hits")
    if done_hits is not None and hits >= int(done_hits):
        return 1e7 - frame, ("PHASE_DONE", hits), True, False

    kx = u16(ram, ADDR_OBJ_X + 12)
    kact = int(ram[ADDR_OBJ_ACT + 12])
    bare_head = 1 if int(ram[0x1AF1]) == 2 else 0

    if ctx.get("done_on_hurt", False) and kact in (168, 175, 177, 178, 179) and frame >= int(ctx.get("min_hurt_frame", 30)):
        return 1e7 - frame, ("HURT_DONE", kact), True, False

    score = hits * 5000.0
    if kact == 166 and bare_head and 20 < kx < 500:
        score += 300.0 - abs(px - kx) * 0.6
        if py > 315:
            score += 50.0
    elif kact == 166 and not bare_head and 20 < kx < 500:
        # Reward safe staging distance (~150px) while K. Rool winds up crown throw
        score -= abs(abs(px - kx) - 150) * 0.4
    if partner >= 1:
        score += 450.0
    score -= frame * 0.03

    bucket = (hits, bare_head, px // 24, 1 if py > 320 else 0, 1 if partner >= 1 else 0)
    return score, bucket, False, False


