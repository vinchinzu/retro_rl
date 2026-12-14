"""Parallel beam-search solver for Contra (NES).

Uses ``retro_harness.search.beam_search`` with ``RetroGameFactory`` (capped at
``jobs=4``) to synthesize pure 9-button NES controller tapes from cold power-on
(0 state loads, 0 RAM writes during final replay).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("PYGLET_HEADLESS", "1")

import numpy as np
import stable_retro as retro

from contra.paths import GAME, GAME_DIR
from retro_harness.env import add_custom_integrations, make_env
from retro_harness.search import (
    RetroGameFactory,
    SearchResult,
    beam_search,
    chord,
)

# Verified Contra (NES) RAM addresses
ADDR_GAME_MODE = 0x002C  # 00=title, 02=stage intro, 03=load, 04=play, 05+=clear/end
ADDR_SUB_MODE = 0x002D
ADDR_STAGE = 0x0030  # 0..7 (Stage 1..Stage 8)
ADDR_LIVES = 0x0032  # P1 reserve lives (29 = 30 lives via Konami code)
ADDR_SCROLL_X_HI = 0x0064  # Horizontal screen page (high byte)
ADDR_SCROLL_X_LO = 0x0065  # Horizontal scroll pixel (low byte)
ADDR_SCROLL_Y_HI = 0x0066  # Vertical scroll high byte (Stage 3 Waterfall)
ADDR_SCROLL_Y_LO = 0x0067  # Vertical scroll low byte
ADDR_P1_STATE = 0x0090  # 01=alive, 02=dying, 00=dead/respawning
ADDR_P1_WEAPON = 0x00AA  # low nibble: 0=Rifle, 1=M, 2=F, 3=S, 4=L; bit 4 (+0x10)=Rapid
ADDR_P1_INVULN = 0x00B4  # non-zero during death/invulnerability
ADDR_P1_Y = 0x031A  # P1 screen Y
ADDR_ENEMY_Y_BASE = 0x0324  # 16 enemy screen Y slots
ADDR_P1_X = 0x0334  # P1 screen X
ADDR_ENEMY_X_BASE = 0x033E  # 16 enemy screen X slots
ADDR_ENEMY_TYPE_BASE = 0x04B8  # 16 enemy state/active slots (0 = inactive)
ADDR_ENEMY_HP_BASE = 0x0578  # 16 enemy HP slots (240+ = invincible/barrier)
ADDR_SCORE_LO = 0x07E2  # P1 score (units of 100, little-endian)
ADDR_SCORE_HI = 0x07E3

# Side-scrolling chord palette (NES 9-button layout, tuned for speed + coverage)
SIDE_CHORDS: tuple[str, ...] = (
    "R+B/R",
    "R+A+B/R+A",
    "R+U+B/R+U",
    "D+B/D",
    "D+A+B/D+A",
    "U+B/U",
    "A+B/A",
    "L+B/L",
    "B/-",
)

# Focused boss-fight chord palette (precise dodging + aiming + Laser-safe pulse)
BOSS_CHORDS: tuple[str, ...] = (
    "B/-",
    "B/-/-/-/-/-/-/-",
    "U+B/U",
    "R+B/R",
    "R+U+B/R+U",
    "R+A+B/R+A",
    "L+B/L",
    "L+U+B/L+U",
    "D+B/D",
    "A+B/A",
)

# Vertical climb chord palette (Stage 3 Waterfall)
VERT_CHORDS: tuple[str, ...] = (
    "R+A+B/R+A",
    "L+A+B/L+A",
    "A+B/A",
    "R+B/R",
    "L+B/L",
    "U+B/U",
    "R+U+B/R+U",
    "L+U+B/L+U",
    "D+B/D",
    "B/-",
)

# 3D Base corridor chord palette (Stages 2 & 4)
# Covers standing (B/-), crouching (D+B/D for low y=112 sensors), jumping (A+B/A
# for high sensors & bosses), strafing (R+B/R, L+B/L), and Laser-safe pulse!
BASE3D_CHORDS: tuple[str, ...] = (
    "B/-",
    "D+B/D",
    "A+B/A",
    "R+B/R",
    "L+B/L",
    "B/-/-/-/-/-/-/-",
    "R",
    "L",
    "D",
    "-",
)


def make_contra_factory() -> RetroGameFactory:
    """Create a picklable RetroGameFactory for Contra-Nes."""
    return RetroGameFactory(GAME, game_dir=GAME_DIR, state=None)


def make_contra_env(*, state: Any = None) -> Any:
    """Create a single Contra-Nes stable-retro environment."""
    add_custom_integrations(GAME_DIR)
    st = retro.State.NONE if state is None else state
    return make_env(game=GAME, state=st, game_dir=GAME_DIR, render_mode=None)


def build_konami_boot_tape() -> tuple[np.ndarray, bytes, dict[str, int]]:
    """Run cold power-on + Konami Code (30 lives) to first playable Stage 1 frame.

    100% pure controller input from ``retro.State.NONE``.
    """
    env = make_contra_env(state=None)
    try:
        env.reset()
        rows: list[np.ndarray] = []

        def push(btn: str, count: int) -> None:
            a = chord(btn, system="nes")
            for _ in range(count):
                env.step(a)
                rows.append(a)

        # Let NES reset settle, snap title screen in with START, then enter Konami Code
        push("-", 40)
        push("START", 4)
        push("-", 10)
        for btn in ("U", "U", "D", "D", "L", "R", "L", "R", "B", "A", "START"):
            push(btn, 3)
            push("-", 3)

        # Wait until Stage 1 active gameplay (mode==4, p1_state==1)
        idle = chord("-", system="nes")
        for _ in range(1000):
            env.step(idle)
            rows.append(idle)
            ram = env.get_ram()
            if int(ram[ADDR_GAME_MODE]) == 4 and int(ram[ADDR_P1_STATE]) == 1:
                break
        else:
            raise RuntimeError("Konami boot did not reach Stage 1 active gameplay")

        ram = env.get_ram()
        state_bytes = env.em.get_state()
        info = {
            "frames": len(rows),
            "stage": int(ram[ADDR_STAGE]),
            "lives": int(ram[ADDR_LIVES]),
            "mode": int(ram[ADDR_GAME_MODE]),
            "px": int(ram[ADDR_P1_X]),
            "py": int(ram[ADDR_P1_Y]),
        }
        return np.stack(rows).astype(np.int8), state_bytes, info
    finally:
        env.close()


def weapon_bonus(weap_byte: int, *, prefer_spread: bool = True) -> float:
    """Score bonus for Contra weapons (Spread Gun strongly preferred)."""
    w = weap_byte & 0x0F
    rapid = 120.0 if (weap_byte & 0x10) else 0.0
    if w == 3:  # Spread Gun
        return (1500.0 if prefer_spread else 300.0) + rapid
    if w == 1:  # Machine Gun
        return 140.0 + rapid
    if w == 2:  # Fireball
        return 90.0 + rapid
    if w == 4:  # Laser
        return 110.0 + rapid
    return rapid


def eval_side_scroll(
    ram: bytes, frame: int, ctx: dict[str, Any]
) -> tuple[float, Any, bool, bool]:
    """Eval function for horizontal side-scrolling stages (1, 5, 6, 7, 8)."""
    target_stage: int = ctx["stage"]
    start_lives: int = ctx["start_lives"]
    allow_deaths: int = ctx.get("allow_deaths", 0)
    goal_scroll_x: int | None = ctx.get("goal_scroll_x")
    boss_scroll_x: int = ctx.get("boss_scroll_x", 99999)
    prefer_spread: bool = ctx.get("prefer_spread", True)
    elev_weight: float = ctx.get("elev_weight", 0.8)

    mode = ram[ADDR_GAME_MODE]
    stage = ram[ADDR_STAGE]
    lives = ram[ADDR_LIVES]
    p1_state = ram[ADDR_P1_STATE]
    scroll_x = (ram[ADDR_SCROLL_X_HI] << 8) | ram[ADDR_SCROLL_X_LO]
    px = ram[ADDR_P1_X]
    py = ram[ADDR_P1_Y]
    weap = ram[ADDR_P1_WEAPON]
    score_pts = ram[ADDR_SCORE_LO] | (ram[ADDR_SCORE_HI] << 8)

    # Check stage completion FIRST (stage incremented or mode changed to clear/ending)
    if stage > target_stage or mode == 8 or (mode not in (3, 4) and scroll_x >= 1600):
        return 200000.0 + lives * 1000.0 + weapon_bonus(weap) - frame * 0.1, None, True, False

    if goal_scroll_x is not None and scroll_x >= goal_scroll_x:
        if p1_state == 1 and lives >= start_lives - allow_deaths:
            wb = weapon_bonus(weap, prefer_spread=prefer_spread)
            return 50000.0 + scroll_x + wb + score_pts * 2.0 - frame * 0.1, None, True, False

    # Death / game over checks
    deaths = max(0, start_lives - lives)
    if mode in (0, 1) or lives > 40:  # Game over / underflow
        return -1e9, None, False, True
    if allow_deaths == 0:
        if p1_state != 1 or deaths > 0:
            return -1e9, None, False, True
    else:
        if deaths > allow_deaths or (deaths == allow_deaths and p1_state == 2):
            return -1e9, None, False, True

    world_x = scroll_x + px
    wb = weapon_bonus(weap, prefer_spread=prefer_spread)

    # Active high-HP enemy damage once at boss/mini-boss screen (strictly above traversal score).
    # Filter 3 <= hp < 200 so infinite 1-2 HP facehuggers/soldiers never outscore hitting the boss!
    if scroll_x >= boss_scroll_x:
        active_hp = 0
        for i in range(16):
            if ram[ADDR_ENEMY_TYPE_BASE + i] != 0:
                hp = ram[ADDR_ENEMY_HP_BASE + i]
                if 3 <= hp < 200:
                    active_hp += hp
        score = (
            80000.0
            + (scroll_x - boss_scroll_x) * 15.0
            + score_pts * 0.5
            - active_hp * 500.0
            + wb
            + px * 0.5
            - deaths * 3000.0
            - (400.0 if p1_state == 2 else 0.0)
            - frame * 0.2
        )
        bucket = (px // 20, py // 28, active_hp // 3, deaths)
        return score, bucket, False, False

    # Stay high on platforms to avoid bottomless pits; penalize py > 215 (falling off)
    elev_score = (210 - py) * elev_weight - (400.0 if py > 215 else 0.0)

    score = (
        world_x * 2.5
        + score_pts * 4.0
        + wb
        + elev_score
        - deaths * 2000.0
        - (400.0 if p1_state == 2 else 0.0)
        - frame * 0.05
    )
    bucket = (world_x // 12, py // 24, weap & 0x0F, deaths)
    return score, bucket, False, False


def eval_base_3d(
    ram: bytes, frame: int, ctx: dict[str, Any]
) -> tuple[float, Any, bool, bool]:
    """Eval function for 3D behind-the-back Base stages (Stage 2 & Stage 4)."""
    target_stage: int = ctx["stage"]
    start_lives: int = ctx["start_lives"]
    allow_deaths: int = ctx.get("allow_deaths", 0)
    goal_barrier_down: bool = ctx.get("goal_barrier_down", False)
    prefer_spread: bool = ctx.get("prefer_spread", True)

    mode = ram[ADDR_GAME_MODE]
    stage = ram[ADDR_STAGE]
    lives = ram[ADDR_LIVES]
    p1_state = ram[ADDR_P1_STATE]
    room = ram[ADDR_SCROLL_X_HI]  # 0x0064: 3D room index (0, 1, 2, ...)
    walk_step = ram[ADDR_SCROLL_X_LO]  # 0x0065: forward walk step (0..3)
    barrier_up = ram[0x0086]  # 1+ = sensors/barrier active, 0 = door open
    px = ram[ADDR_P1_X]
    py = ram[ADDR_P1_Y]
    weap = ram[ADDR_P1_WEAPON]
    score_pts = ram[ADDR_SCORE_LO] | (ram[ADDR_SCORE_HI] << 8)

    # Stage clear detection!
    if stage > target_stage or mode == 8 or (mode not in (3, 4) and room >= 3):
        return 200000.0 + lives * 1000.0 + weapon_bonus(weap) - frame * 0.1, None, True, False

    # Death / game over checks
    deaths = max(0, start_lives - lives)
    if mode in (0, 1) or lives > 40:
        return -1e9, None, False, True
    if allow_deaths == 0:
        if p1_state != 1 or deaths > 0:
            return -1e9, None, False, True
    else:
        if deaths > allow_deaths or (deaths == allow_deaths and p1_state == 2):
            return -1e9, None, False, True

    if goal_barrier_down and barrier_up == 0:
        return 100000.0 + lives * 1000.0 + weapon_bonus(weap) - frame * 0.1, None, True, False

    # Sum active non-barrier target HP (sensors, turrets, boss parts: 2 <= hp < 200)
    # In 3D Base perspective, a back-wall target at tx projects to foreground
    # aim_x ~= 128 + (tx - 128) * 2. Prioritize open/vulnerable targets (st == 4).
    target_hp = 0
    open_dx = 255
    open_ty = 104
    any_dx = 255
    any_ty = 104
    for i in range(16):
        st = ram[ADDR_ENEMY_TYPE_BASE + i]
        if st != 0:
            hp = ram[ADDR_ENEMY_HP_BASE + i]
            if 2 <= hp < 200:
                target_hp += hp
                tx = ram[ADDR_ENEMY_X_BASE + i]
                ty = ram[ADDR_ENEMY_Y_BASE + i]
                aim_x = max(48, min(208, 128 + (tx - 128) * 2))
                dx = abs(px - aim_x)
                if dx < any_dx:
                    any_dx = dx
                    any_ty = ty
                if st >= 3 and dx < open_dx:
                    open_dx = dx
                    open_ty = ty
    if open_dx < 255:
        min_dx, target_y = open_dx, open_ty
    elif any_dx < 255:
        min_dx, target_y = any_dx, any_ty
    else:
        min_dx, target_y = 0, 104

    # Count player bullets currently in flight (0x031C..0x0323 non-zero)
    # so shooting chords immediately outscore idle while bullets travel ~45f to back wall!
    bullets_in_flight = 0
    for k in range(8):
        if ram[0x031C + k] != 0:
            bullets_in_flight += 1

    # Match posture to target height: low sensors (y >= 108) need crouch (0x00BC != 0)!
    is_crouching = ram[0x00BC] != 0
    posture_bonus = 0.0
    if min_dx <= 16:
        if target_y >= 108 and is_crouching:
            posture_bonus = 140.0
        elif target_y <= 92 and py < 160:
            posture_bonus = 60.0

    # Deadzone within 10px of aim_x so micro-jitter never outscores crouching/shooting
    aim_pen = max(0, min_dx - 10) * 4.5
    wb = weapon_bonus(weap, prefer_spread=prefer_spread)
    score = (
        room * 15000.0
        + (4000.0 if barrier_up == 0 else -barrier_up * 800.0)
        + walk_step * 800.0
        - target_hp * 200.0
        - aim_pen
        + posture_bonus
        + bullets_in_flight * 15.0
        + score_pts * 1.5
        + wb
        - deaths * 3000.0
        - (500.0 if p1_state == 2 else 0.0)
        - frame * 0.15
    )
    posture = 2 if py < 160 else (1 if is_crouching else 0)
    bucket = (room, barrier_up, px // 24, posture, target_hp // 3, deaths)
    return score, bucket, False, False


def eval_vertical_climb(
    ram: bytes, frame: int, ctx: dict[str, Any]
) -> tuple[float, Any, bool, bool]:
    """Eval function for vertical climb stage (Stage 3 Waterfall)."""
    target_stage: int = ctx["stage"]
    start_lives: int = ctx["start_lives"]
    allow_deaths: int = ctx.get("allow_deaths", 0)
    boss_scroll_y: int = ctx.get("boss_scroll_y", 1700)
    prefer_spread: bool = ctx.get("prefer_spread", True)

    mode = ram[ADDR_GAME_MODE]
    stage = ram[ADDR_STAGE]
    lives = ram[ADDR_LIVES]
    p1_state = ram[ADDR_P1_STATE]
    # Stage 3 uses the exact same 0x0064:0x0065 scroll counter for upward progress!
    scroll_y = (ram[ADDR_SCROLL_X_HI] << 8) | ram[ADDR_SCROLL_X_LO]
    px = ram[ADDR_P1_X]
    py = ram[ADDR_P1_Y]
    weap = ram[ADDR_P1_WEAPON]
    score_pts = ram[ADDR_SCORE_LO] | (ram[ADDR_SCORE_HI] << 8)

    # Stage clear detection
    if stage > target_stage or mode == 8 or (mode not in (3, 4) and scroll_y >= 1200):
        return 200000.0 + lives * 1000.0 + weapon_bonus(weap) - frame * 0.1, None, True, False

    # Death / game over checks
    deaths = max(0, start_lives - lives)
    if mode in (0, 1) or lives > 40:
        return -1e9, None, False, True
    if allow_deaths == 0:
        if p1_state != 1 or deaths > 0:
            return -1e9, None, False, True
    else:
        if deaths > allow_deaths or (deaths == allow_deaths and p1_state == 2):
            return -1e9, None, False, True

    wb = weapon_bonus(weap, prefer_spread=prefer_spread)
    climb_y = scroll_y + (224 - py)

    # Detect Alien Head boss at top of waterfall (either scroll_y >= boss_scroll_y or hp >= 24)
    active_hp = 0
    max_hp = 0
    for i in range(16):
        if ram[ADDR_ENEMY_TYPE_BASE + i] != 0:
            hp = ram[ADDR_ENEMY_HP_BASE + i]
            if 0 < hp < 200:
                active_hp += hp
                if hp > max_hp:
                    max_hp = hp

    if scroll_y >= boss_scroll_y or (scroll_y >= 1860 and max_hp >= 24):
        score = (
            80000.0
            + score_pts * 20.0
            - active_hp * 120.0
            + wb
            + (224 - py) * 0.5
            - deaths * 3000.0
            - (500.0 if p1_state == 2 else 0.0)
            - frame * 0.1
        )
        bucket = (px // 20, py // 28, active_hp // 4, deaths)
        return score, bucket, False, False

    score = (
        scroll_y * 8.0
        + (224 - py) * 1.5
        + score_pts * 2.0
        + wb
        - (400.0 if py > 215 else 0.0)
        - deaths * 3000.0
        - (500.0 if p1_state == 2 else 0.0)
        - frame * 0.05
    )
    bucket = (px // 32, py // 32, weap & 0x0F, deaths)
    return score, bucket, False, False


def eval_stage3_boss_climb(
    ram: bytes, frame: int, ctx: dict[str, Any]
) -> tuple[float, Any, bool, bool]:
    """Targeted climb from Waterfall scr_y=1832 to top Alien Head boss & clear."""
    start_lives: int = ctx["start_lives"]
    allow_deaths: int = ctx.get("allow_deaths", 0)

    mode = ram[ADDR_GAME_MODE]
    stage = ram[ADDR_STAGE]
    lives = ram[ADDR_LIVES]
    p1_state = ram[ADDR_P1_STATE]
    scroll_y = (ram[ADDR_SCROLL_X_HI] << 8) | ram[ADDR_SCROLL_X_LO]
    px = ram[ADDR_P1_X]
    py = ram[ADDR_P1_Y]
    weap = ram[ADDR_P1_WEAPON]
    score_pts = ram[ADDR_SCORE_LO] | (ram[ADDR_SCORE_HI] << 8)

    if stage > 2 or mode == 8:
        return 300000.0 + lives * 1000.0 + weapon_bonus(weap) - frame * 0.1, None, True, False

    deaths = max(0, start_lives - lives)
    if mode in (0, 1) or lives > 40:
        return -1e9, None, False, True
    if allow_deaths == 0:
        if p1_state != 1 or deaths > 0:
            return -1e9, None, False, True
    else:
        if deaths > allow_deaths or (deaths == allow_deaths and p1_state == 2):
            return -1e9, None, False, True

    wb = weapon_bonus(weap, prefer_spread=True)
    # Check active enemies (Alien Head mouth + arms!)
    active_hp = 0
    max_hp = 0
    for i in range(16):
        if ram[ADDR_ENEMY_TYPE_BASE + i] != 0:
            hp = ram[ADDR_ENEMY_HP_BASE + i]
            if 0 < hp < 200:
                active_hp += hp
                if hp > max_hp:
                    max_hp = hp

    # Once scroll_y >= 1900 (or Alien Head boss spawns with hp >= 16!), kill the boss!
    if scroll_y >= 1910 or (scroll_y >= 1860 and max_hp >= 16):
        score = (
            120000.0
            + score_pts * 25.0
            - active_hp * 150.0
            + wb
            - deaths * 3000.0
            - frame * 0.1
        )
        bucket = (px // 20, py // 28, active_hp // 4, deaths)
        return score, bucket, False, False

    # Phase guidance from scr_y=1832 -> mid-left (x<=96, y<=116) -> scr_y>1832!
    if scroll_y <= 1835:
        if px <= 105 and py <= 116:
            # On mid-left ledge! Now jump RIGHT/UP to trigger scroll_y > 1835!
            phase_score = 4000.0 + (224 - py) * 5.0 + px * 2.0
        elif px <= 125 and py <= 165:
            # On lower-left ledge! Move left & jump up to mid-left ledge!
            phase_score = 2000.0 + (165 - py) * 15.0 + (125 - px) * 5.0
        else:
            # Still on right side: move LEFT!
            phase_score = (256 - px) * 8.0
    else:
        # Climbing past 1835 up to the Alien Head boss!
        phase_score = 10000.0 + (scroll_y - 1832) * 40.0 + (224 - py) * 4.0

    score = (
        phase_score
        + wb
        + score_pts * 1.0
        - (500.0 if py > 215 else 0.0)
        - deaths * 3000.0
        - frame * 0.05
    )
    bucket = (scroll_y // 16, px // 24, py // 24, deaths)
    return score, bucket, False, False


def eval_stage3_boss(
    ram: bytes, frame: int, ctx: dict[str, Any]
) -> tuple[float, Any, bool, bool]:
    """Defeat Stage 3 Waterfall Alien Head boss once at scr_y >= 1942."""
    start_lives: int = ctx["start_lives"]
    allow_deaths: int = ctx.get("allow_deaths", 0)

    mode = ram[ADDR_GAME_MODE]
    stage = ram[ADDR_STAGE]
    lives = ram[ADDR_LIVES]
    p1_state = ram[ADDR_P1_STATE]
    scroll_y = (ram[ADDR_SCROLL_X_HI] << 8) | ram[ADDR_SCROLL_X_LO]
    px = ram[ADDR_P1_X]
    py = ram[ADDR_P1_Y]
    weap = ram[ADDR_P1_WEAPON]
    score_pts = ram[ADDR_SCORE_LO] | (ram[ADDR_SCORE_HI] << 8)

    if stage > 2 or mode == 8:
        return 300000.0 + lives * 1000.0 + weapon_bonus(weap) - frame * 0.1, None, True, False

    deaths = max(0, start_lives - lives)
    if mode in (0, 1) or lives > 40:
        return -1e9, None, False, True
    if allow_deaths == 0:
        if p1_state != 1 or deaths > 0:
            return -1e9, None, False, True
    else:
        if deaths > allow_deaths or (deaths == allow_deaths and p1_state == 2):
            return -1e9, None, False, True

    wb = weapon_bonus(weap, prefer_spread=True)
    if scroll_y < 2060:
        score = scroll_y * 20.0 + (224 - py) * 5.0 + wb - deaths * 3000.0 - frame * 0.1
        bucket = (scroll_y // 16, px // 32, py // 28, deaths)
        return score, bucket, False, False

    # On Alien Head boss arena (scroll_y == 2065):
    # Reward score_pts heavily + penalize remaining boss HP (both 0<hp<200 and active count)
    # and encourage staying near center (x=128) to hit mouth & arms!
    active_hp = 0
    for i in range(16):
        if ram[ADDR_ENEMY_TYPE_BASE + i] != 0:
            hp = ram[ADDR_ENEMY_HP_BASE + i]
            if 0 < hp < 200:
                active_hp += hp

    # Note: boss mouth HP may also reside in 0x0578+13 or another slot when open,
    # and damaging/killing boss parts always increases score_pts or reduces active_hp.
    # Give a huge base (100000) so entering scroll_y>=2060 is strictly preferred.
    # Also reward shooting while centered so mouth takes maximum Spread hits!
    center_bonus = -abs(px - 128) * 1.2
    score = (
        100000.0
        + score_pts * 30.0
        - active_hp * 150.0
        + center_bonus
        + wb
        - deaths * 3000.0
        - frame * 0.1
    )
    bucket = (px // 20, py // 36, active_hp // 4, deaths)
    return score, bucket, False, False


def solve_side_scroll_stage(
    start_state: bytes,
    stage_idx: int,
    factory: RetroGameFactory,
    *,
    width: int = 10,
    chunk: int = 10,
    trav_max_steps: int = 380,
    boss_max_steps: int = 180,
    elev_weight: float = 0.8,
    jobs: int = 4,
) -> tuple[bool, np.ndarray, bytes]:
    """Solve a horizontal side-scroll stage (1, 5, 6, 7, 8) cleanly in traversal + boss phases."""
    env = make_contra_env()
    env.reset()
    cur_state = start_state
    all_actions: list[np.ndarray] = []

    try:
        # Phase 1: Traversal until boss arena / mini-boss screen-lock (or stage clear directly!)
        for leg in range(6):
            env.em.set_state(cur_state)
            env.data.update_ram()
            ram = env.get_ram()
            cur_lives = int(ram[ADDR_LIVES])
            cur_scr = (int(ram[ADDR_SCROLL_X_HI]) << 8) | int(ram[ADDR_SCROLL_X_LO])
            cur_weap = int(ram[ADDR_P1_WEAPON])
            print(
                f"[side stg={stage_idx}] leg={leg} scr_x={cur_scr} lives={cur_lives} weap={cur_weap:02x}",
                flush=True,
            )

            res = None
            for allow_d in (0, 1):
                spec = SegmentSpec(
                    name=f"s{stage_idx + 1}_leg{leg}",
                    eval_fn=eval_side_scroll,
                    chords=SIDE_CHORDS,
                    ctx={
                        "stage": stage_idx,
                        "start_lives": cur_lives,
                        "allow_deaths": allow_d,
                        "boss_scroll_x": 99999,
                        "prefer_spread": True,
                        "elev_weight": elev_weight,
                    },
                    chunk=chunk,
                    width=width,
                    max_steps=trav_max_steps,
                    early_check_every=0,
                    jobs=jobs,
                )
                res = run_segment(cur_state, spec, factory, log_every=25)
                if res.final_state is None:
                    print(
                        f"  leg={leg} allow_d={allow_d} -> dead on step 1 (frames=0), retrying",
                        flush=True,
                    )
                    continue
                env.em.set_state(res.final_state)
                env.data.update_ram()
                ram_end = env.get_ram()
                end_scr = (int(ram_end[ADDR_SCROLL_X_HI]) << 8) | int(ram_end[ADDR_SCROLL_X_LO])
                print(
                    f"  leg={leg} allow_d={allow_d} -> found={res.found} frames={res.frames} "
                    f"scr_x={cur_scr}->{end_scr} lives={int(ram_end[ADDR_LIVES])} "
                    f"weap={int(ram_end[ADDR_P1_WEAPON]):02x} dt={res.elapsed_s:.1f}s",
                    flush=True,
                )
                if res.found or end_scr > cur_scr + 120:
                    break

            if res is None or res.final_state is None:
                break
            if res.found:
                all_actions.append(res.actions)
                return True, np.concatenate(all_actions, axis=0), res.final_state

            # Rewind 50 frames if possible so we don't resume 1 frame from an unavoidable hit/pit
            keep_acts = res.actions[:-50] if len(res.actions) > 80 else res.actions
            env.em.set_state(cur_state)
            for a in keep_acts:
                env.em.set_button_mask(a)
                env.em.step()
            env.data.update_ram()
            ram_end = env.get_ram()
            cur_state = env.em.get_state()
            all_actions.append(keep_acts)
            end_scr = (int(ram_end[ADDR_SCROLL_X_HI]) << 8) | int(ram_end[ADDR_SCROLL_X_LO])
            # Check if we stopped at a boss or mid-stage screen-lock mini-boss!
            if end_scr >= 300 and (
                end_scr <= cur_scr + 40
                or res.frames < trav_max_steps * chunk - 300
                or (end_scr - cur_scr) < (trav_max_steps * chunk) * 0.55
            ):
                cur_lives = int(ram_end[ADDR_LIVES])
                hps = [
                    (i, int(ram_end[ADDR_ENEMY_TYPE_BASE + i]), int(ram_end[ADDR_ENEMY_HP_BASE + i]))
                    for i in range(16)
                    if ram_end[ADDR_ENEMY_TYPE_BASE + i] > 0
                ]
                print(
                    f"[side stg={stage_idx}] BOSS/LOCK phase at scr_x={end_scr} lives={cur_lives} "
                    f"weap={int(ram_end[ADDR_P1_WEAPON]):02x} hps={hps}",
                    flush=True,
                )
                bres = None
                for allow_d in (0, 1):
                    bspec = SegmentSpec(
                        name=f"s{stage_idx + 1}_boss{leg}",
                        eval_fn=eval_side_scroll,
                        chords=BOSS_CHORDS,
                        ctx={
                            "stage": stage_idx,
                            "start_lives": cur_lives,
                            "allow_deaths": allow_d,
                            "boss_scroll_x": max(0, end_scr - 32),
                            "goal_scroll_x": end_scr + 80,
                            "prefer_spread": True,
                            "elev_weight": 0.2,
                        },
                        chunk=8,
                        width=width,
                        max_steps=boss_max_steps,
                        early_check_every=0,
                        jobs=jobs,
                    )
                    bres = run_segment(cur_state, bspec, factory, log_every=20)
                    print(
                        f"  boss allow_d={allow_d} -> found={bres.found} frames={bres.frames} "
                        f"score={bres.best_score:.1f} dt={bres.elapsed_s:.1f}s",
                        flush=True,
                    )
                    if bres.found and bres.final_state is not None:
                        all_actions.append(bres.actions)
                        cur_state = bres.final_state
                        env.em.set_state(cur_state)
                        env.data.update_ram()
                        ram_b = env.get_ram()
                        if int(ram_b[ADDR_STAGE]) > stage_idx or int(ram_b[ADDR_GAME_MODE]) == 8 or (
                            int(ram_b[ADDR_GAME_MODE]) not in (3, 4)
                        ):
                            return True, np.concatenate(all_actions, axis=0), cur_state
                        # Mid-stage mini-boss cleared and screen unlocked! Continue traversal!
                        print(
                            f"  mini-boss unlocked! scr_x={(int(ram_b[ADDR_SCROLL_X_HI]) << 8) | int(ram_b[ADDR_SCROLL_X_LO])}",
                            flush=True,
                        )
                        break

        return False, np.concatenate(all_actions, axis=0), cur_state
    finally:
        env.close()


def solve_base_3d_stage(
    start_state: bytes,
    stage_idx: int,
    factory: RetroGameFactory,
    *,
    width: int = 10,
    chunk: int = 8,
    max_rooms: int = 10,
    room_max_steps: int = 160,
    boss_max_steps: int = 300,
    jobs: int = 4,
) -> tuple[bool, np.ndarray, bytes]:
    """Solve a 3D Base stage (Stage 2 or Stage 4) room by room."""
    env = make_contra_env()
    env.reset()
    cur_state = start_state
    all_actions: list[np.ndarray] = []

    try:
        for r_iter in range(max_rooms):
            env.em.set_state(cur_state)
            env.data.update_ram()
            ram = env.get_ram()

            # 1) Wait out room entry walk-in animation (0x74 > 0)
            idle_rows: list[np.ndarray] = []
            idle_act = chord("-", system="nes")
            while int(ram[0x0074]) > 0 and int(ram[ADDR_GAME_MODE]) == 4:
                env.em.set_button_mask(idle_act)
                env.em.step()
                idle_rows.append(idle_act)
                env.data.update_ram()
                ram = env.get_ram()
                if len(idle_rows) > 300:
                    break
            if idle_rows:
                all_actions.append(np.stack(idle_rows).astype(np.int8))
                cur_state = env.em.get_state()

            mode = int(ram[ADDR_GAME_MODE])
            stg = int(ram[ADDR_STAGE])
            if stg > stage_idx or mode == 8:
                return True, np.concatenate(all_actions, axis=0), cur_state

            cur_room = int(ram[ADDR_SCROLL_X_HI])
            cur_lives = int(ram[ADDR_LIVES])
            barrier_up = int(ram[0x0086])
            weap = int(ram[ADDR_P1_WEAPON])
            hps = [
                (i, int(ram[ADDR_ENEMY_TYPE_BASE + i]), int(ram[ADDR_ENEMY_HP_BASE + i]))
                for i in range(16)
                if ram[ADDR_ENEMY_TYPE_BASE + i] > 0
            ]
            print(
                f"[base3d stg={stage_idx}] room={cur_room} barr={barrier_up} "
                f"lives={cur_lives} weap={weap:02x} hps={hps}",
                flush=True,
            )

            # 2) Beam search to clear room barrier (or defeat boss when barrier_up==0)
            is_boss_room = barrier_up == 0
            res = None
            for allow_d in (0, 1):
                spec = SegmentSpec(
                    name=f"s{stage_idx + 1}_r{cur_room}",
                    eval_fn=eval_base_3d,
                    chords=BASE3D_CHORDS,
                    ctx={
                        "stage": stage_idx,
                        "start_lives": cur_lives,
                        "allow_deaths": allow_d,
                        "goal_barrier_down": not is_boss_room,
                        "prefer_spread": True,
                    },
                    chunk=chunk,
                    width=width,
                    max_steps=boss_max_steps if is_boss_room else room_max_steps,
                    early_check_every=0,
                    jobs=jobs,
                )
                res = run_segment(cur_state, spec, factory, log_every=25)
                print(
                    f"  room={cur_room} allow_d={allow_d} -> found={res.found} "
                    f"frames={res.frames} score={res.best_score:.1f} dt={res.elapsed_s:.1f}s",
                    flush=True,
                )
                if res.found:
                    break

            assert res is not None and res.final_state is not None
            all_actions.append(res.actions)
            cur_state = res.final_state
            if not res.found:
                return False, np.concatenate(all_actions, axis=0), cur_state

            env.em.set_state(cur_state)
            env.data.update_ram()
            ram = env.get_ram()
            if int(ram[ADDR_STAGE]) > stage_idx or int(ram[ADDR_GAME_MODE]) == 8:
                return True, np.concatenate(all_actions, axis=0), cur_state

            # 3) Barrier is down! Walk UP into the next room!
            up_act = chord("U", system="nes")
            up_rows: list[np.ndarray] = []
            for _ in range(320):
                env.em.set_button_mask(up_act)
                env.em.step()
                up_rows.append(up_act)
                env.data.update_ram()
                ram = env.get_ram()
                if int(ram[ADDR_STAGE]) > stage_idx or int(ram[ADDR_GAME_MODE]) == 8:
                    break
                if int(ram[ADDR_SCROLL_X_HI]) > cur_room:
                    break
            all_actions.append(np.stack(up_rows).astype(np.int8))
            cur_state = env.em.get_state()
            print(
                f"  walked UP {len(up_rows)}f -> room={int(ram[ADDR_SCROLL_X_HI])} "
                f"mode={int(ram[ADDR_GAME_MODE]):02x} lives={int(ram[ADDR_LIVES])}",
                flush=True,
            )
            if int(ram[ADDR_STAGE]) > stage_idx or int(ram[ADDR_GAME_MODE]) == 8:
                return True, np.concatenate(all_actions, axis=0), cur_state

        return False, np.concatenate(all_actions, axis=0), cur_state
    finally:
        env.close()


def advance_to_next_stage_play(
    start_state: bytes, expected_stage: int, max_frames: int = 1200
) -> tuple[np.ndarray, bytes, dict[str, int]]:
    """Step idle through stage-clear fanfare & next stage intro until active play."""
    env = make_contra_env(state=None)
    try:
        env.reset()
        if env.em.set_state(start_state) is False:
            raise RuntimeError("Failed to restore state in advance_to_next_stage_play")
        idle = chord("-", system="nes")
        rows: list[np.ndarray] = []
        for i in range(max_frames):
            env.step(idle)
            rows.append(idle)
            ram = env.get_ram()
            mode = int(ram[ADDR_GAME_MODE])
            stage = int(ram[ADDR_STAGE])
            p1_state = int(ram[ADDR_P1_STATE])
            if stage == expected_stage and mode == 4 and p1_state == 1:
                info = {
                    "frames": len(rows),
                    "stage": stage,
                    "mode": mode,
                    "lives": int(ram[ADDR_LIVES]),
                    "weap": int(ram[ADDR_P1_WEAPON]),
                    "px": int(ram[ADDR_P1_X]),
                    "py": int(ram[ADDR_P1_Y]),
                    "scroll_x": (int(ram[ADDR_SCROLL_X_HI]) << 8) | int(ram[ADDR_SCROLL_X_LO]),
                    "scroll_y": (int(ram[ADDR_SCROLL_Y_HI]) << 8) | int(ram[ADDR_SCROLL_Y_LO]),
                }
                return np.stack(rows).astype(np.int8), env.em.get_state(), info
        ram = env.get_ram()
        raise RuntimeError(
            f"Did not reach stage {expected_stage} play in {max_frames} frames "
            f"(ended at stage={int(ram[ADDR_STAGE])}, mode={int(ram[ADDR_GAME_MODE])}, "
            f"sub={int(ram[ADDR_SUB_MODE])}, p1={int(ram[ADDR_P1_STATE])})"
        )
    finally:
        env.close()


@dataclass
class SegmentSpec:
    name: str
    eval_fn: Any
    chords: tuple[str, ...]
    ctx: dict[str, Any]
    chunk: int = 8
    width: int = 12
    max_steps: int = 300
    max_per_bucket: int = 2
    early_check_every: int = 2
    jobs: int = 4


def run_segment(
    start_state: bytes,
    spec: SegmentSpec,
    factory: RetroGameFactory | None = None,
    *,
    log_every: int = 25,
) -> SearchResult:
    """Run one beam_search segment with jobs capped at 4."""
    fac = factory or make_contra_factory()
    jobs = min(4, max(1, int(spec.jobs)))
    return beam_search(
        start_state,
        fac,
        spec.eval_fn,
        spec.chords,
        system="nes",
        chunk=spec.chunk,
        width=spec.width,
        max_steps=spec.max_steps,
        jobs=jobs,
        user_ctx=spec.ctx,
        early_check_every=spec.early_check_every,
        stop_on_first=True,
        max_per_bucket=spec.max_per_bucket,
        log_every=log_every,
    )
