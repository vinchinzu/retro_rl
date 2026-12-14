"""Token-first reactive + surgical policy-beam solver for Donkey Kong Country (SNES).

Built strictly on ``retro_harness.segments`` (``SegmentStore``, ``run_policy``,
``FailurePack``) and ``retro_harness.search`` (``SnesFastFactory``, ``race_params``,
``policy_beam_search``). Chains strictly from cold power-on with 0 RAM writes and
0 mid-run state loads during playback.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from donkey_kong_country.route_builder import (
    BUILD_DIR,
    GAME,
    ROM_PATH,
    ROOT,
    dkc_snapshot,
    dump_screenshot,
    list_objects,
    record_ow_move_and_enter,
    record_wait_overworld,
    s16,
    u16,
)
from retro_harness.search import (
    SnesFastFactory,
    chord,
    chord_cycle,
    policy_beam_search,
)
from retro_harness.segments import SegmentStore, run_policy

# Verified WRAM addresses (bank $7E, USA v1.0)
ADDR_LEVEL_ID = 0x003E
ADDR_EXIT_TARGET = 0x0040
ADDR_TILE_X = 0x00B2
ADDR_CAM_X = 0x00BE
ADDR_CAM_Y = 0x00C0
ADDR_BRIGHTNESS = 0x051A
ADDR_STAGE_CLEARED = 0x0527
ADDR_ACTIVE_KONG = 0x056F
ADDR_LIVES = 0x0575
ADDR_PARTNER = 0x0579
ADDR_OBJ_X = 0x0B19
ADDR_OBJ_Y = 0x0BC1
ADDR_OBJ_TYPE = 0x0D45
ADDR_OBJ_VX = 0x0E89
ADDR_OBJ_VY = 0x0EF1
ADDR_OBJ_ACT = 0x10D1
ADDR_BONUS_TIMER = 0x13F3
ADDR_OBJ_HP = 0x1501
ADDR_OBJ_INV = 0x16D3

GROUNDED_VY = -768  # 0xFD00 (-3.0 px/f floor snap, verified for DK & Diddy)

# Common DKC object type IDs (verified in W1-W3)
TYPE_TIRE = 31
TYPE_PLATFORM = 32
TYPE_ROPE_MOVE = 48
TYPE_ROPE_SWING = 49
TYPE_BARREL_CANNON = 56
TYPE_ELEVATOR = 57
TYPE_MOVING_TIRE = 68
BENIGN_TYPES = frozenset({
    1, 2, TYPE_TIRE, TYPE_PLATFORM, TYPE_ROPE_MOVE, TYPE_ROPE_SWING,
    TYPE_BARREL_CANNON, TYPE_ELEVATOR, TYPE_MOVING_TIRE,
})

# Compact surgical override palettes (branch 0 is ALWAYS the reactive policy!)
HORIZ_OVERRIDES: tuple[str, ...] = (
    "R+Y+B",
    "R+Y",
    "R+B",
    "L+Y",
    "B",
    "-",
)

ROPE_OVERRIDES: tuple[str, ...] = (
    "R+Y+B",
    "R+Y",
    "U",
    "D",
    "R+B",
    "L+B",
    "-",
)

CART_OVERRIDES: tuple[str, ...] = (
    "B",
    "R+B",
    "R+Y+B",
    "R+Y",
    "L+Y",
    "-",
)

SWIM_OVERRIDES: tuple[str, ...] = (
    "R+B/R/R/R",
    "R+D",
    "R",
    "U+B/U/U/U",
    "D",
    "L+B/L/L/L",
    "L+D",
    "-",
)

BOSS_OVERRIDES: tuple[str, ...] = (
    "R+Y+B",
    "L+Y+B",
    "R+Y",
    "L+Y",
    "R+B",
    "L+B",
    "B",
    "Y",
    "-",
)


def kong_state(ram: bytes | memoryview) -> tuple[int, int, int, int, int, int, int]:
    """Return ``(px, py, vx, vy, act, partner, active_kong)`` for the lead Kong."""
    ak = int(ram[ADDR_ACTIVE_KONG])
    slot = 2 if ak == 2 else 1
    off = 2 * slot
    return (
        u16(ram, ADDR_OBJ_X + off),
        u16(ram, ADDR_OBJ_Y + off),
        s16(ram, ADDR_OBJ_VX + off),
        s16(ram, ADDR_OBJ_VY + off),
        int(ram[ADDR_OBJ_ACT + off]),
        int(ram[ADDR_PARTNER]),
        ak,
    )


def make_dkc_factory(*, skip_dsp: bool = True) -> SnesFastFactory:
    return SnesFastFactory(ROM_PATH, skip_dsp=skip_dsp, idle_loop=0)


def make_render_fn():
    """Lazy stable-retro RGB renderer for FailurePack PNG capture."""
    os.environ.setdefault("PYGLET_HEADLESS", "1")
    cache: dict[str, Any] = {}

    def _render(state_bytes: bytes) -> np.ndarray | None:
        if "env" not in cache:
            import stable_retro as retro
            from retro_harness.env import make_env

            env_r = make_env(game=GAME, state=retro.State.NONE, game_dir=ROOT, render_mode="rgb_array")
            env_r.reset()
            cache["env"] = env_r
        env_r = cache["env"]
        if not env_r.em.set_state(state_bytes):
            return None
        frame = env_r.em.get_screen()
        if frame is None or frame.max() == 0:
            env_r.step(np.zeros(12, dtype=np.int8))
            frame = env_r.em.get_screen()
        return frame

    def _close() -> None:
        if "env" in cache:
            cache["env"].close()
            cache.clear()

    return _render, _close


# ---------------------------------------------------------------------------
# 1. Reusable Reactive Policies (5 DKC archetypes)
# ---------------------------------------------------------------------------

def dkc_horizontal_policy(ram: bytes | memoryview, frame: int, ctx: dict[str, Any] | None = None) -> str:
    """WRAM-reactive horizontal runner + barrel cannon + enemy/ledge jump policy."""
    cfg = ctx or {}
    px, py, vx, vy, _act, partner, _ak = kong_state(ram)
    grounded = vy == GROUNDED_VY
    enemy_jump_dx = int(cfg.get("enemy_jump_dx", 60))
    drop_jump_y = int(cfg.get("drop_jump_y", 96))

    near_barrel = False
    near_rope = False
    near_hazard = False
    on_platform_x: int | None = None
    rope_threat_dy = 0
    for i in range(3, 24):
        t = u16(ram, ADDR_OBJ_TYPE + 2 * i)
        if t == 0:
            continue
        ox = u16(ram, ADDR_OBJ_X + 2 * i)
        oy = u16(ram, ADDR_OBJ_Y + 2 * i)
        dx = ox - px
        dy = oy - py
        if t == TYPE_BARREL_CANNON and abs(dx) <= 14 and abs(dy) <= 14:
            near_barrel = True
            break
        if t in (TYPE_ELEVATOR, TYPE_MOVING_TIRE) and (partner & 8) != 0 and abs(dx) <= 36 and -48 <= dy <= 16:
            on_platform_x = ox
            continue
        if t == TYPE_ROPE_MOVE and abs(dx) <= 20 and abs(dy) <= 80:
            near_rope = True
            continue
        if t not in BENIGN_TYPES and 8 <= dx <= enemy_jump_dx and -24 <= dy <= 44:
            near_hazard = True
        if t not in BENIGN_TYPES and -16 <= dx <= 96 and abs(dy) <= 44:
            rope_threat_dy = -1 if dy >= 0 else 1

    # On a moving platform / elevator (type=57, partner&8): ride centered on the platform!
    if on_platform_x is not None:
        if px < on_platform_x - 8:
            return "R"
        if px > on_platform_x + 8:
            return "L"
        return "-"

    # On a moving rope (type=48, partner&8): climb away from incoming Neckys/Zingers
    if near_rope and (partner & 8) != 0:
        if rope_threat_dy > 0 and py < 220:
            return "U"
        if rope_threat_dy < 0 and py > 105:
            return "D"
        return "-"

    # Stationary inside barrel cannon: fire! In flight (partner & 8): steer right.
    if near_barrel and abs(vx) < 64 and abs(vy) < 64:
        period = int(cfg.get("barrel_period", 10))
        return "B" if (frame % period) < 2 else "-"
    if (partner & 8) != 0:
        return "R+Y"

    if grounded and near_hazard:
        return "R+Y+B"
    if not grounded and vy > 0:
        return "R+Y+B"
    if not grounded and vy < -950 and py < drop_jump_y:
        return "R+Y+B"
    return "R+Y"


def dkc_underwater_policy(ram: bytes | memoryview, frame: int, ctx: dict[str, Any] | None = None) -> str:
    """WRAM-reactive 2D swimmer (B always swims up; pure D/R+D sinks fast)."""
    cfg = ctx or {}
    px, py, _vx, _vy, _act, _partner, _ak = kong_state(ram)
    tx = cfg.get("target_x")
    ty = cfg.get("target_y")

    # Determine desired direction from target or weights
    if tx is not None:
        dx = int(tx) - px
    else:
        dx = 100 if float(cfg.get("x_weight", 1.0)) >= 0 else -100
    if ty is not None:
        dy = int(ty) - py
    else:
        yw = float(cfg.get("y_weight", 0.0))
        dy = 100 if yw > 0.1 else (-100 if yw < -0.1 else 0)

    # Local obstacle repulsion (Clambo pearls, Bitesize, Mincers, Croctopus)
    rep_x, rep_y = 0, 0
    for i in range(3, 24):
        t = u16(ram, ADDR_OBJ_TYPE + 2 * i)
        if t == 0 or t in BENIGN_TYPES:
            continue
        ox = u16(ram, ADDR_OBJ_X + 2 * i)
        oy = u16(ram, ADDR_OBJ_Y + 2 * i)
        ddx, ddy = px - ox, py - oy
        if abs(ddx) < 42 and abs(ddy) < 36:
            rep_x += 30 if ddx >= 0 else -30
            rep_y += 36 if ddy >= 0 else -36

    want_x = dx + rep_x
    want_y = dy + rep_y
    h = "R" if want_x > 10 else ("L" if want_x < -10 else "")
    if want_y > 10:
        # Pulse B to swim up cleanly
        swim = (frame % 4) == 0
        if h and swim:
            return f"{h}+B"
        if swim:
            return "B"
        return h or "U"
    if want_y < -10:
        return f"{h}+D" if h else "D"
    return h or "-"


def dkc_platform_cart_policy(ram: bytes | memoryview, frame: int, ctx: dict[str, Any] | None = None) -> str:
    """WRAM-reactive cart / track-platform / elevator policy."""
    cfg = ctx or {}
    px, py, vx, vy, _act, _partner, _ak = kong_state(ram)
    grounded = vy == GROUNDED_VY

    # Mine cart mode (stage_props == 5 or minecart=True): jump on hazards/drops
    if cfg.get("minecart", False):
        for i in range(3, 24):
            t = u16(ram, ADDR_OBJ_TYPE + 2 * i)
            if t == 0 or t in BENIGN_TYPES:
                continue
            ox = u16(ram, ADDR_OBJ_X + 2 * i)
            oy = u16(ram, ADDR_OBJ_Y + 2 * i)
            if 10 <= (ox - px) <= 64 and -24 <= (oy - py) <= 44:
                return "B"
        if not grounded and vy > 0:
            return "B"
        if not grounded and vy < -900:
            return "B"
        return "-"

    # Track platform / fuel / elevator mode: default conservative forward + enemy hop
    return dkc_horizontal_policy(ram, frame, ctx)


def dkc_boss_policy(ram: bytes | memoryview, frame: int, ctx: dict[str, Any] | None = None) -> str:
    """Unified RAM-reactive Boss FSM for W3–W7 bosses (Queen B., Really Gnawty, Dumb Drum, Necky Snr., K. Rool)."""
    cfg = ctx or {}
    px, py, _vx, vy, _act, _partner, _ak = kong_state(ram)
    grounded = vy == GROUNDED_VY
    mode = cfg.get("boss_mode", "stomp")
    boss_x_addr = cfg.get("boss_x_addr")
    boss_y_addr = cfg.get("boss_y_addr")
    bx = u16(ram, boss_x_addr) if boss_x_addr else 256
    by = u16(ram, boss_y_addr) if boss_y_addr else 175
    arena_mid = int(cfg.get("arena_mid_x", 256))

    # Defeated -> walk to center Giant Banana
    hp_addr = cfg.get("hp_addr")
    if hp_addr is not None and int(ram[hp_addr]) == 0 and cfg.get("hp_mode", "dec") == "dec":
        banana_x = int(cfg.get("banana_x", arena_mid))
        if px < banana_x - 8:
            return "R+Y"
        if px > banana_x + 8:
            return "L+Y"
        return "-"

    if mode == "queen_b":
        # Switch to DK (holds barrel overhead!) when both Kongs alive
        if _ak == 2 and _partner == 1 and frame < 8:
            return "SE"
        qx, qy = u16(ram, 0x0B23), u16(ram, 0x0BCB)
        red_timer = int(ram[0x1501])
        # Check if holding a barrel (bar_y > py + 24 and |bar_x - px| < 20) or nearest floor barrel
        holding = False
        floor_bar = None
        for i in range(3, 24):
            if u16(ram, ADDR_OBJ_TYPE + 2 * i) == 36:
                bx_i = u16(ram, ADDR_OBJ_X + 2 * i)
                by_i = u16(ram, ADDR_OBJ_Y + 2 * i)
                if abs(bx_i - px) <= 20 and by_i > py + 20:
                    holding = True
                elif by_i <= 330:
                    if floor_bar is None or abs(bx_i - px) < abs(floor_bar[0] - px):
                        floor_bar = (bx_i, by_i)
        if red_timer > 0:
            # Stay opposite side of red rushing Queen B. while keeping Y held if carrying
            tx = 72 if qx > 256 else 440
            if holding:
                return ("R+Y" if px < tx - 10 else ("L+Y" if px > tx + 10 else "Y"))
            return ("R" if px < tx - 10 else ("L" if px > tx + 10 else "-"))
        if not holding and floor_bar is not None:
            bx_i = floor_bar[0]
            if px < bx_i - 8:
                return "R+Y"
            if px > bx_i + 8:
                return "L+Y"
            return "Y"
        # Carrying barrel while Queen B. is yellow -> move under her & jump-tag!
        if px < qx - 16:
            return "R+Y"
        if px > qx + 16:
            return "L+Y"
        if grounded and qy < 460:
            return "Y+B"
        return "Y+B" if (not grounded and vy > 0) else "Y"

    if mode == "really_gnawty":
        if by > 220:
            # High bounce: run underneath to opposite half
            tx = arena_mid - 70 if bx > arena_mid else arena_mid + 70
            return "R+Y" if px < tx else "L+Y"
        if abs(px - bx) < 42 and grounded:
            return ("R+Y+B" if bx > px else "L+Y+B")
        return "R+Y" if px < bx else "L+Y"

    if mode == "krool":
        # Stay mobile; jump over crown/low rush, dodge falling cannonballs
        min_x = int(cfg.get("arena_min_x", 96))
        max_x = int(cfg.get("arena_max_x", 416))
        if by > 220 and abs(px - bx) < 90:
            tx = min_x + 24 if bx > arena_mid else max_x - 24
            return "R+Y" if px < tx else "L+Y"
        if abs(px - bx) < 56 and grounded:
            return "R+Y+B" if bx > px else "L+Y+B"
        return "R+Y" if px < bx else "L+Y"

    # Generic stomp / minion / barrel boss default
    if abs(px - bx) < 48 and grounded:
        return "R+Y+B" if bx >= px else "L+Y+B"
    return "R+Y" if px < bx else "L+Y"


# ---------------------------------------------------------------------------
# 2. Evaluators (horizontal, 2D/underwater, boss)
# ---------------------------------------------------------------------------

def pol_warp_4_2(ram: bytes | memoryview, frame: int, ctx: dict[str, Any] | None = None) -> str:
    """DK Slipslide Ride ceiling warp barrel policy: ride 1st teal upward rope -> head left to (48, 26163)."""
    px, py, _vx, _vy, _act, _partner, _ak = kong_state(ram)
    if py < 26010:
        if px < 320:
            return "R+Y+B" if (frame % 24) < 12 else "R+Y"
        return "U"
    if px > 54:
        return "L+Y"
    return "B"


def eval_warp_4_2(ram: bytes | memoryview, frame: int, ctx: dict[str, Any]) -> tuple[float, Any, bool, bool]:
    lid = int(ram[ADDR_LEVEL_ID])
    lives = int(ram[ADDR_LIVES])
    partner = int(ram[ADDR_PARTNER])
    px, py, _vx, _vy, act, _, _ = kong_state(ram)
    if lives < ctx["start_lives"] or partner == 2 or (partner == 0 and act == 0x10):
        return -1e9, None, False, True
    if px > 700:
        return -1e9, None, False, True
    if lid != ctx["level_id"]:
        if int(ram[ADDR_BONUS_TIMER]) != 0:
            return -1e9, None, False, True
        return 1e7 - frame, ("WARPED",), True, False
    if py < 26010:
        score = float(py - 25580) * 4.0 + float(px) * 0.25 - frame * 0.05
    else:
        score = 2200.0 + float(py - 26010) * 5.0 - abs(px - 48) * 4.0 - frame * 0.05
    return score, (px // 24, py // 24), False, False


def eval_horizontal_stage(ram: bytes | memoryview, frame: int, ctx: dict[str, Any]) -> tuple[float, Any, bool, bool]:
    lid = int(ram[ADDR_LEVEL_ID])
    exit_tgt = int(ram[ADDR_EXIT_TARGET])
    lives = int(ram[ADDR_LIVES])
    partner = int(ram[ADDR_PARTNER])
    cam_x = u16(ram, ADDR_CAM_X)
    px, py, _vx, _vy, act, _, ak = kong_state(ram)

    if lives < ctx["start_lives"] or partner == 2 or (ak == 1 and act == 0x10) or (ak == 2 and act == 120):
        return -1e9, None, False, True
    if not ctx.get("allow_low_y", False) and py > 60000:
        return -1e9, None, False, True

    target_lid = ctx["level_id"]
    if lid in ctx.get("bonus_ids", ()) or (lid != target_lid and int(ram[ADDR_BONUS_TIMER]) != 0):
        return -1e9, None, False, True

    if int(ram[ADDR_STAGE_CLEARED]) != 0:
        if exit_tgt != 0 and (exit_tgt != target_lid or ctx.get("allow_same_exit_tgt", True)):
            return 1e7 - frame, ("DONE",), True, False
        return -1e9, None, False, True

    # Optional sub-goal (for multi-leg stages)
    goal_cam_x = ctx.get("goal_cam_x")
    if goal_cam_x is not None and cam_x >= int(goal_cam_x):
        return 1e7 - frame, ("LEG_DONE",), True, False
    goal_px = ctx.get("goal_px")
    if goal_px is not None and px >= int(goal_px):
        return 1e7 - frame, ("LEG_DONE",), True, False

    warp_bonus = 0.0
    if lid != target_lid:
        if not ctx.get("allow_warp", True):
            return -1e9, None, False, True
        warp_bonus = float(ctx.get("warp_bonus", 6000.0))

    tile_x = u16(ram, ADDR_TILE_X)
    rel_x = (px - tile_x) & 0xFFFF
    if rel_x > 500:
        rel_x = 0
    score = float(cam_x) + float(rel_x) * 0.45 + warp_bonus
    if partner >= 1:
        score += float(ctx.get("prefer_partner", 120.0))
    if (partner & 8) != 0 and ctx.get("platform_bonus", 0.0) != 0.0:
        score += float(ctx["platform_bonus"])
    if ctx.get("y_weight", 0.0) != 0.0:
        score += float(py) * float(ctx["y_weight"])
    if "target_y" in ctx and ctx.get("target_y_weight", 0.0) != 0.0:
        score -= abs(py - int(ctx["target_y"])) * float(ctx["target_y_weight"])
    score -= frame * float(ctx.get("frame_penalty", 0.02))

    bx = cam_x // int(ctx.get("bucket_x", 40))
    by = (py if py < 60000 else 0) // int(ctx.get("bucket_y", 40))
    return score, (lid, bx, by, 1 if (partner & 1) else 0, 1 if (partner & 8) else 0), False, False


def eval_2d_stage(ram: bytes | memoryview, frame: int, ctx: dict[str, Any]) -> tuple[float, Any, bool, bool]:
    """2D / underwater / vertical stage evaluator with optional leg box."""
    lid = int(ram[ADDR_LEVEL_ID])
    exit_tgt = int(ram[ADDR_EXIT_TARGET])
    lives = int(ram[ADDR_LIVES])
    partner = int(ram[ADDR_PARTNER])
    px, py, _vx, _vy, act, _, ak = kong_state(ram)

    if lives < ctx["start_lives"] or partner == 2 or (ak == 1 and act == 0x10) or (ak == 2 and act == 120):
        return -1e9, None, False, True
    if py > 60000:
        return -1e9, None, False, True

    target_lid = ctx["level_id"]
    if lid in ctx.get("bonus_ids", ()) or (lid != target_lid and int(ram[ADDR_BONUS_TIMER]) != 0):
        return -1e9, None, False, True

    if int(ram[ADDR_STAGE_CLEARED]) != 0:
        if exit_tgt != 0:
            return 1e7 - frame, ("DONE",), True, False
        return -1e9, None, False, True

    if lid != target_lid:
        if not ctx.get("allow_warp", True):
            return -1e9, None, False, True

    gx_min, gx_max = ctx.get("goal_px_min"), ctx.get("goal_px_max")
    gy_min, gy_max = ctx.get("goal_py_min"), ctx.get("goal_py_max")
    if any(v is not None for v in (gx_min, gx_max, gy_min, gy_max)):
        ok_x = (gx_min is None or px >= gx_min) and (gx_max is None or px <= gx_max)
        ok_y = (gy_min is None or py >= gy_min) and (gy_max is None or py <= gy_max)
        if ok_x and ok_y:
            return 1e7 - frame, ("LEG_DONE",), True, False

    tx, ty = ctx.get("target_x"), ctx.get("target_y")
    if tx is not None or ty is not None:
        score = 0.0
        if tx is not None:
            score -= abs(px - int(tx)) * float(ctx.get("tx_weight", 1.2))
        if ty is not None:
            score -= abs(py - int(ty)) * float(ctx.get("ty_weight", 1.2))
    else:
        score = px * float(ctx.get("x_weight", 1.0)) + py * float(ctx.get("y_weight", 0.0))

    if partner >= 1:
        score += float(ctx.get("prefer_partner", 120.0))
    if (partner & 8) != 0 and ctx.get("platform_bonus", 0.0) != 0.0:
        score += float(ctx["platform_bonus"])
    score -= frame * float(ctx.get("frame_penalty", 0.015))

    bx = px // int(ctx.get("bucket_x", 28))
    by = py // int(ctx.get("bucket_y", 28))
    return score, (lid, bx, by, 1 if partner >= 1 else 0), False, False


def eval_boss_stage(ram: bytes | memoryview, frame: int, ctx: dict[str, Any]) -> tuple[float, Any, bool, bool]:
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

    hp_addr = ctx.get("hp_addr")
    hp_mode = ctx.get("hp_mode", "dec")
    score = 0.0
    hp_val = 0
    if hp_addr is not None:
        hp_val = int(ram[hp_addr])
        if hp_mode == "dec":
            score += (int(ctx.get("start_hp", 5)) - hp_val) * 3000.0
            if hp_val == 0:
                score += 10000.0 - abs(px - int(ctx.get("banana_x", 256))) * 2.0
        else:
            score += hp_val * 3000.0
        if ctx.get("done_hp") is not None and hp_val == int(ctx["done_hp"]):
            return 1e7 - frame, ("DONE_HP",), True, False

    # Optional wave/minion count bonus (for Boss Dumb Drum)
    if ctx.get("count_minions", False):
        minions = 0
        for i in range(3, 24):
            t = u16(ram, ADDR_OBJ_TYPE + 2 * i)
            if t != 0 and t not in ctx.get("ignore_types", ()):
                minions += 1
        score -= minions * float(ctx.get("minion_penalty", 80.0))

    boss_x_addr = ctx.get("boss_x_addr")
    if boss_x_addr is not None:
        bx = u16(ram, boss_x_addr)
        if 20 < bx < 600:
            score -= abs(px - bx) * float(ctx.get("approach_weight", 0.4))

    if partner >= 1:
        score += float(ctx.get("prefer_partner", 300.0))
    score -= frame * float(ctx.get("frame_penalty", 0.05))
    bucket = (hp_val, px // 24, py // 32, 1 if partner >= 1 else 0)
    return score, bucket, False, False


def _policy_eval_adapter(eval_fn: Callable) -> Callable:
    def _wrap(ram: bytes, frame: int, ctx: dict[str, Any]) -> tuple[float, bool, bool]:
        score, _bucket, done, dead = eval_fn(ram, frame, ctx)
        return score, done, dead
    return _wrap


# ---------------------------------------------------------------------------
# 3. Overworld Helpers & Token-First Stage Runner
# ---------------------------------------------------------------------------

def record_enter_world_map(env: Any) -> np.ndarray:
    """Press B on DK Island map to enter the highlighted World Map."""
    nop = np.zeros(12, dtype=np.int8)
    btn_b = chord("B")
    acts: list[np.ndarray] = []
    for _ in range(30):
        env.step(nop)
        acts.append(nop)
    saw_fade = False
    for f in range(240):
        act = btn_b if (f % 15) < 4 else nop
        env.step(act)
        acts.append(act)
        if int(env.wram[ADDR_BRIGHTNESS]) == 0:
            saw_fade = True
            break
    if not saw_fade:
        raise RuntimeError("record_enter_world_map: B never triggered world map load")
    br_ok = 0
    for _ in range(300):
        env.step(nop)
        acts.append(nop)
        if int(env.wram[ADDR_BRIGHTNESS]) == 0x0F:
            br_ok += 1
            if br_ok >= 25:
                break
        else:
            br_ok = 0
    return np.stack(acts)


def enter_stage_from_segment(
    store: SegmentStore,
    prev_seg: str,
    *,
    enter_world_map: bool = False,
    ow_dirs: Sequence[str] = (),
    enter_from_ow: bool = True,
    pre_script: Sequence[tuple[str, int]] = (),
    skip_dsp: bool = True,
) -> tuple[Any, np.ndarray, bytes, dict[str, Any]]:
    _, prev_st, _ = store.load(prev_seg)
    env = make_dkc_factory(skip_dsp=skip_dsp)()
    env.em.set_state(prev_st)
    pre_parts: list[np.ndarray] = []
    if enter_world_map:
        pre_parts.append(record_enter_world_map(env))
    if enter_from_ow:
        pre_parts.append(record_ow_move_and_enter(env, ow_dirs, enter=True))
    if pre_script:
        sc_acts: list[np.ndarray] = []
        for c_txt, n_f in pre_script:
            cyc = chord_cycle(c_txt, system="snes")
            for i in range(n_f):
                a = cyc[i % len(cyc)]
                env.step(a)
                sc_acts.append(a)
        if sc_acts:
            pre_parts.append(np.stack(sc_acts))
    pre_acts = np.concatenate(pre_parts, axis=0) if pre_parts else np.zeros((0, 12), dtype=np.int8)
    stage_st = env.em.get_state()
    snap0 = dkc_snapshot(env.wram)
    return env, pre_acts, stage_st, snap0


def probe_ow_from_segment(
    store: SegmentStore,
    prev_seg: str,
    *,
    enter_world_map: bool = False,
    candidates: Sequence[tuple[str, ...]] = (
        (), ("R",), ("L",), ("U",), ("D",),
        ("R", "R"), ("L", "L"), ("U", "U"), ("D", "D"),
        ("R", "U"), ("R", "D"), ("L", "U"), ("L", "D"), ("U", "R"), ("U", "L"), ("D", "R"), ("D", "L"),
    ),
) -> list[tuple[tuple[str, ...], int, int, int, int]]:
    """Probe overworld directions from ``prev_seg`` in <1s without entering stages."""
    _, prev_st, _ = store.load(prev_seg)
    env = make_dkc_factory(skip_dsp=True)()
    env.em.set_state(prev_st)
    if enter_world_map:
        record_enter_world_map(env)
    base_st = env.em.get_state()
    results = []
    for dirs in candidates:
        env.em.set_state(base_st)
        record_ow_move_and_enter(env, dirs, enter=False)
        s = dkc_snapshot(env.wram)
        results.append((dirs, s["level_id"], s["ow_node"], s["dk_x"], s["dk_y"]))
    return results


def probe_stage_objects(
    store: SegmentStore,
    prev_seg: str,
    *,
    enter_world_map: bool = False,
    ow_dirs: Sequence[str] = (),
    pre_script: Sequence[tuple[str, int]] = (),
    step_frames: int = 30,
) -> dict[str, Any]:
    """Enter a stage/boss once (<0.5s) and dump snapshot + active SoA objects + 0x1501..0x1525."""
    env, pre_acts, stage_st, snap0 = enter_stage_from_segment(
        store, prev_seg, enter_world_map=enter_world_map, ow_dirs=ow_dirs, pre_script=pre_script
    )
    nop = np.zeros(12, dtype=np.int8)
    for _ in range(step_frames):
        env.step(nop)
    w = env.wram
    snap1 = dkc_snapshot(w)
    objs = list_objects(w, 24)
    hp_block = {f"0x{a:04X}": int(w[a]) for a in range(0x1501, 0x1526) if int(w[a]) != 0}
    return {
        "pre_frames": len(pre_acts),
        "snap0": snap0,
        "snap1": snap1,
        "objects": objs,
        "hp_nonzero": hp_block,
        "stage_state": stage_st,
    }


def solve_stage_token_first(
    seg_name: str,
    prev_seg: str,
    *,
    policy_fn: Callable = dkc_horizontal_policy,
    eval_fn: Callable = eval_horizontal_stage,
    override_chords: Sequence[str] = HORIZ_OVERRIDES,
    enter_world_map: bool = False,
    ow_dirs: Sequence[str] = (),
    enter_from_ow: bool = True,
    pre_script: Sequence[tuple[str, int]] = (),
    ctx_overrides: dict[str, Any] | None = None,
    chunk: int = 8,
    width: int = 16,
    max_steps: int = 380,
    max_wall_s: float = 25.0,
    stall_steps: int = 35,
    early_check_every: int = 4,
    max_per_bucket: int = 1,
    jobs: int = 8,
    post_wait_ow: bool = True,
    try_pure_policy_first: bool = True,
    dump_failure_pack: bool = True,
    resume_from_stall: bool = False,
    skip_dsp: bool = True,
) -> bool:
    """Solve one DKC stage using the Token-First loop: pure policy -> policy_beam_search -> FailurePack."""
    store = SegmentStore(BUILD_DIR)
    factory = make_dkc_factory(skip_dsp=skip_dsp)
    seg_dir = BUILD_DIR / seg_name
    stall_st_path = seg_dir / "stall.state"
    stall_act_path = seg_dir / "stall_actions.npy"

    if resume_from_stall and stall_st_path.exists() and stall_act_path.exists():
        env = factory()
        stage_st = stall_st_path.read_bytes()
        env.em.set_state(stage_st)
        pre_acts = np.load(stall_act_path)
        snap0 = dkc_snapshot(env.wram)
        orig_lid = snap0["level_id"]
        print(
            f"\n=== [{seg_name}] RESUME lid=0x{orig_lid:02X} cam=({snap0['cam_x']},{snap0['cam_y']}) "
            f"pos=({snap0['px']},{snap0['py']}) lives={snap0['lives']} partner={snap0['partner']} "
            f"pre={len(pre_acts)}f ===",
            flush=True,
        )
    else:
        env, pre_acts, stage_st, snap0 = enter_stage_from_segment(
            store,
            prev_seg,
            enter_world_map=enter_world_map,
            ow_dirs=ow_dirs,
            enter_from_ow=enter_from_ow,
            pre_script=pre_script,
            skip_dsp=skip_dsp,
        )
        orig_lid = snap0["level_id"]
        print(
            f"\n=== [{seg_name}] lid=0x{orig_lid:02X} cam=({snap0['cam_x']},{snap0['cam_y']}) "
            f"pos=({snap0['px']},{snap0['py']}) lives={snap0['lives']} partner={snap0['partner']} "
            f"kong={snap0['active_kong']} clr={snap0['stage_cleared']} pre={len(pre_acts)}f ===",
            flush=True,
        )
    if snap0["stage_cleared"] != 0:
        dump_screenshot(stage_st, BUILD_DIR / seg_name / "bad_start.png")
        raise RuntimeError(f"{seg_name}: not inside stage (clr={snap0['stage_cleared']}, lid=0x{orig_lid:02X})")

    ctx: dict[str, Any] = {
        "level_id": orig_lid,
        "orig_level_id": orig_lid,
        "start_lives": snap0["lives"],
        "start_cam_x": snap0["cam_x"],
        "allow_warp": False,
        "bonus_ids": (),
    }
    if ctx_overrides:
        ctx.update(ctx_overrides)

    play_acts: np.ndarray | None = None
    clear_st: bytes | None = None
    elapsed_s = 0.0
    solver_tag = "run_policy"

    # 1. Try pure closed-loop reactive policy (~0.1s)
    if try_pure_policy_first:
        t0 = time.monotonic()
        pol = run_policy(
            env,
            stage_st,
            policy_fn,
            _policy_eval_adapter(eval_fn),
            max_frames=3600,
            stall_frames=240,
            system="snes",
            user_ctx=ctx,
            snapshot_fn=dkc_snapshot,
        )
        dt_p = time.monotonic() - t0
        print(
            f"  [run_policy] done={pol.done} reason={pol.reason} f={pol.frames} "
            f"best={pol.best_score:.1f} dt={dt_p:.2f}s",
            flush=True,
        )
        if pol.done and pol.end_state is not None:
            play_acts = pol.actions
            clear_st = pol.end_state
            elapsed_s = dt_p

    # 2. Surgical policy-guided beam search (policy = branch 0 + tight overrides + hard cap)
    if play_acts is None:
        solver_tag = "policy_beam_search"
        res = policy_beam_search(
            stage_st,
            factory,
            policy_fn,
            eval_fn,
            override_chords,
            system="snes",
            chunk=chunk,
            width=width,
            max_steps=max_steps,
            jobs=jobs,
            user_ctx=ctx,
            early_check_every=early_check_every,
            max_per_bucket=max_per_bucket,
            max_wall_s=max_wall_s,
            stall_steps=stall_steps,
            log_every=25,
        )
        elapsed_s = res.elapsed_s
        print(
            f"  [policy_beam] found={res.found} stop={res.stop_reason} f={res.frames} "
            f"best={res.best_score:.1f} steps={res.steps_run} sim_f={res.total_frames_simulated} dt={res.elapsed_s:.2f}s",
            flush=True,
        )
        if res.found and res.final_state is not None:
            play_acts = res.actions
            clear_st = res.final_state
        else:
            seg_dir = BUILD_DIR / seg_name
            seg_dir.mkdir(parents=True, exist_ok=True)
            if res.final_state is not None:
                (seg_dir / "stall.state").write_bytes(res.final_state)
                np.save(seg_dir / "stall_actions.npy", np.concatenate([pre_acts, res.actions], axis=0))
                snap_fail = dump_screenshot(res.final_state, seg_dir / "stall.png")
                env_s = factory()
                env_s.em.set_state(res.final_state)
                objs_fail = list_objects(env_s.wram, 24)
                print(f"  [{seg_name}] STALLED snap={snap_fail} objs={objs_fail[:8]}", flush=True)
            if dump_failure_pack and res.final_state is not None:
                # Emit full FailurePack from the stall point so we can inspect T-60/T-15/T_fail PNGs
                render_fn, close_render = make_render_fn()
                try:
                    fp_dir = seg_dir / "failure_pack"
                    run_policy(
                        env,
                        res.final_state,
                        policy_fn,
                        _policy_eval_adapter(eval_fn),
                        max_frames=180,
                        stall_frames=90,
                        system="snes",
                        user_ctx=ctx,
                        failure_pack_dir=fp_dir,
                        snapshot_fn=dkc_snapshot,
                        render_fn=render_fn,
                    )
                finally:
                    close_render()
            return False

    # 3. Wait back to overworld (unless disabled for final boss credits) & save segment
    assert play_acts is not None and clear_st is not None
    env2 = factory()
    env2.em.set_state(clear_st)
    snap_clear = dkc_snapshot(env2.wram)
    post_acts = record_wait_overworld(env2, cleared_lid=orig_lid) if post_wait_ow else np.zeros((0, 12), dtype=np.int8)
    end_st = env2.em.get_state()
    snap_end = dkc_snapshot(env2.wram)

    parts = [a for a in (pre_acts, play_acts, post_acts) if len(a) > 0]
    full_acts = np.concatenate(parts, axis=0) if parts else np.zeros((0, 12), dtype=np.int8)
    store.save(
        seg_name,
        full_acts,
        end_st,
        {
            "prev_seg": prev_seg,
            "stage_level_id": orig_lid,
            "pre_frames": int(len(pre_acts)),
            "play_frames": int(len(play_acts)),
            "post_frames": int(len(post_acts)),
            "clear_snap": snap_clear,
            "end_snap": snap_end,
            "elapsed_s": round(elapsed_s, 2),
            "solver": solver_tag,
        },
    )
    dump_screenshot(end_st, BUILD_DIR / seg_name / "end.png")
    print(
        f"  [{seg_name}] CLEARED ({solver_tag})! total={len(full_acts)}f (play={len(play_acts)}f) "
        f"-> OW lid=0x{snap_end['level_id']:02X} lives={snap_end['lives']} partner={snap_end['partner']} dt={elapsed_s:.2f}s",
        flush=True,
    )
    return True


def solve_underwater_bfs(
    seg_name: str,
    prev_seg: str,
    *,
    ow_dirs: Sequence[str] = (),
    enter_world_map: bool = False,
    pre_script: Sequence[tuple[str, int]] = (),
    chords: Sequence[str] = ("R+B/R/R/R", "R+D", "U+B/U/U/U", "D", "L+B/L/L/L", "L+D"),
    chunk: int = 32,
    cell_x: int = 18,
    cell_y: int = 18,
    phase_mod: int = 2,
    phase_frames: int = 40,
    batch_size: int = 32,
    max_rounds: int = 400,
    max_wall_s: float = 45.0,
    jobs: int = 8,
) -> bool:
    """Fast 8-core 2D grid BFS for winding underwater/maze DKC stages (3-6, 4-4, 5-4)."""
    import heapq
    from retro_harness.fastcore.pool import SearchContext, get_pool, make_state_slots
    from donkey_kong_country.route_builder import _bfs_expand_worker, _row_to_mask, active_kong_pos
    from retro_harness.search import expand_chords

    store = SegmentStore(BUILD_DIR)
    factory = make_dkc_factory(skip_dsp=True)
    env, pre_acts, stage_st, snap0 = enter_stage_from_segment(
        store, prev_seg, enter_world_map=enter_world_map, ow_dirs=ow_dirs, pre_script=pre_script
    )
    orig_lid = snap0["level_id"]
    print(
        f"\n=== [{seg_name}] UW-BFS lid=0x{orig_lid:02X} pos=({snap0['px']},{snap0['py']}) "
        f"lives={snap0['lives']} partner={snap0['partner']} ===",
        flush=True,
    )
    t0 = time.monotonic()
    chords_tuple = tuple(chords)
    n_chords = len(chords_tuple)
    pool, owned = get_pool(factory.pool_key(), jobs, factory)
    max_children = max(batch_size * n_chords, batch_size)
    slots, _ = make_state_slots(stage_st, max_children, pool=pool)
    fast0 = env.em.get_fast_state()
    px0, py0, _ = active_kong_pos(env.wram)
    visited: set[Any] = {(px0 // cell_x, py0 // cell_y, 0)}
    visited_xy: set[tuple[int, int]] = {(px0 // cell_x, py0 // cell_y)}
    heap: list[tuple[float, int, bytes, tuple[int, ...], int]] = [(0.0, 0, fast0, (), 0)]
    seq_id = 0
    found = False
    win_path: tuple[int, ...] = ()
    win_frames = 0
    win_state: bytes | None = None
    best_x = px0
    best_state = fast0
    user_ctx = {
        "level_id": orig_lid,
        "start_lives": snap0["lives"],
        "cell_x": cell_x,
        "cell_y": cell_y,
        "phase_mod": phase_mod,
        "phase_frames": phase_frames,
    }
    payload = {
        "slots_path": slots.path,
        "slot_size": slots.size,
        "slot_count": slots.count,
        "seed_size": slots.seed_size,
        "chords": chords_tuple,
        "chunk": int(chunk),
        "eval_fn": None,
        "user_ctx": user_ctx,
        "early_check_every": 8,
    }
    try:
        with SearchContext(payload) as ctx_info:
            for r_idx in range(1, max_rounds + 1):
                if not heap or (time.monotonic() - t0) >= max_wall_s:
                    break
                batch: list[tuple[bytes, tuple[int, ...], int]] = []
                while heap and len(batch) < batch_size:
                    _, _, st_b, pth, frm = heapq.heappop(heap)
                    batch.append((st_b, pth, frm))
                for i, (st_b, _, _) in enumerate(batch):
                    off = slots.slot(0, i) * slots.stride
                    slots.mm[off : off + len(st_b)] = st_b
                tasks = [
                    (i, slots.slot(0, i), slots.slot(1, i * n_chords), batch[i][2], ctx_info)
                    for i in range(len(batch))
                ]
                for res_list in pool.map(_bfs_expand_worker, tasks, chunksize=1):
                    for p_idx, c_idx, cell, done, dead, ran, px, py in res_list:
                        if dead:
                            continue
                        _, p_path, p_frames = batch[p_idx]
                        c_path = p_path + (c_idx,)
                        c_frames = p_frames + ran
                        c_slot = slots.slot(1, p_idx * n_chords + c_idx)
                        c_off = c_slot * slots.stride
                        if done:
                            if not found or c_frames < win_frames:
                                found = True
                                win_path = c_path
                                win_frames = c_frames
                                win_state = bytes(slots.mm[c_off : c_off + slots.size])
                            continue
                        if cell not in visited:
                            visited.add(cell)
                            xy = (cell[0], cell[1])
                            is_new_xy = xy not in visited_xy
                            visited_xy.add(xy)
                            st_copy = bytes(slots.mm[c_off : c_off + slots.size])
                            seq_id += 1
                            prio = (0.0 if is_new_xy else 4000.0) - (px - px0) * 1.0 + c_frames * 0.08
                            heapq.heappush(heap, (prio, seq_id, st_copy, c_path, c_frames))
                            if px > best_x:
                                best_x = px
                                best_state = st_copy
                if found:
                    break
                if r_idx % 20 == 0:
                    xs = [c[0] * cell_x for c in visited_xy]
                    ys = [c[1] * cell_y for c in visited_xy]
                    print(
                        f"  [uw-bfs] r={r_idx}/{max_rounds} xy={len(visited_xy)} vis={len(visited)} "
                        f"q={len(heap)} x=[{min(xs)}..{max(xs)}] y=[{min(ys)}..{max(ys)}] dt={time.monotonic()-t0:.1f}s",
                        flush=True,
                    )
    finally:
        slots.close()
        if owned:
            pool.close()
            pool.join()

    dt = time.monotonic() - t0
    if not found or win_state is None:
        dump_screenshot(best_state, BUILD_DIR / seg_name / "uw_stall.png")
        print(f"  [{seg_name}] UW-BFS STALLED best_x={best_x} xy={len(visited_xy)} dt={dt:.1f}s", flush=True)
        return False

    play_acts = expand_chords([chords_tuple[i] for i in win_path], chunk, system="snes")[:win_frames]
    env2 = factory()
    env2.em.set_state(win_state)
    snap_clear = dkc_snapshot(env2.wram)
    post_acts = record_wait_overworld(env2, cleared_lid=orig_lid)
    end_st = env2.em.get_state()
    snap_end = dkc_snapshot(env2.wram)
    full_acts = np.concatenate([pre_acts, play_acts, post_acts], axis=0)
    store.save(
        seg_name,
        full_acts,
        end_st,
        {
            "prev_seg": prev_seg,
            "stage_level_id": orig_lid,
            "pre_frames": len(pre_acts),
            "play_frames": len(play_acts),
            "post_frames": len(post_acts),
            "clear_snap": snap_clear,
            "end_snap": snap_end,
            "elapsed_s": round(dt, 2),
            "solver": "solve_underwater_bfs",
        },
    )
    dump_screenshot(end_st, BUILD_DIR / seg_name / "end.png")
    print(
        f"  [{seg_name}] CLEARED (uw-bfs)! total={len(full_acts)}f (play={len(play_acts)}f) "
        f"-> OW lid=0x{snap_end['level_id']:02X} lives={snap_end['lives']} dt={dt:.1f}s",
        flush=True,
    )
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="DKC Token-First CLI helpers")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ow = sub.add_parser("probe-ow", help="Probe overworld directions from a saved segment")
    p_ow.add_argument("prev_seg")
    p_ow.add_argument("--world-map", action="store_true")

    p_obj = sub.add_parser("probe-stage", help="Enter a stage and dump snapshot + objects + HP bytes")
    p_obj.add_argument("prev_seg")
    p_obj.add_argument("--world-map", action="store_true")
    p_obj.add_argument("--dirs", default="", help="Comma-separated OW dirs e.g. D,D")
    p_obj.add_argument("--frames", type=int, default=30)

    args = parser.parse_args()
    store = SegmentStore(BUILD_DIR)
    if args.cmd == "probe-ow":
        rows = probe_ow_from_segment(store, args.prev_seg, enter_world_map=args.world_map)
        seen = set()
        for dirs, lid, ow, x, y in rows:
            key = (lid, ow, x, y)
            tag = "" if key in seen else " *NEW*"
            seen.add(key)
            print(f"dirs={dirs!r:<12} -> lid=0x{lid:02X} ow=0x{ow:02X} dk=({x},{y}){tag}")
    elif args.cmd == "probe-stage":
        dirs = tuple(d for d in args.dirs.split(",") if d)
        info = probe_stage_objects(
            store, args.prev_seg, enter_world_map=args.world_map, ow_dirs=dirs, step_frames=args.frames
        )
        print("snap0:", info["snap0"])
        print("snap1:", info["snap1"])
        print("objects:", info["objects"])
        print("hp_nonzero:", info["hp_nonzero"])


if __name__ == "__main__":
    main()
