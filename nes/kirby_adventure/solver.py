"""Parallel beam-search solver for Kirby's Adventure (NES).

Uses ``retro_harness.search.beam_search`` with ``RetroGameFactory`` (capped at
``jobs=4``) to synthesize pure 9-button NES controller tapes from cold power-on
(0 state loads, 0 RAM writes during final replay).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

os.environ.setdefault("PYGLET_HEADLESS", "1")

import numpy as np
import stable_retro as retro

from kirby_adventure.paths import GAME, GAME_DIR
from kirby_adventure.ram import (
    ADDR_ABILITY,
    ADDR_DOOR_A,
    ADDR_DOOR_B,
    ADDR_GAME_SUBMODE,
    ADDR_HP,
    ADDR_KIRBY_ACTION,
    ADDR_KIRBY_X_HI,
    ADDR_KIRBY_X_LO,
    ADDR_KIRBY_Y_HI,
    ADDR_KIRBY_Y_LO,
    ADDR_LIVES,
    ADDR_ROOM_ID,
    ADDR_SCORE_LO,
    ADDR_SCROLL_X_HI,
    ADDR_SCROLL_X_LO,
    ADDR_SCROLL_Y_HI,
    ADDR_SCROLL_Y_LO,
    hp_bars,
    kirby_x,
    kirby_y,
    scroll_x,
    scroll_y,
    world_x,
)
from retro_harness.env import add_custom_integrations, make_env
from retro_harness.search import (
    RetroGameFactory,
    SearchResult,
    beam_search,
    chord,
)

# General platforming/flying chord palette for Kirby's Adventure (NES)
# Notes:
# - Pressing U inflates Kirby & flaps upward; B exhales puff (so Kirby can land & enter doors!)
# - Holding B inhales enemies or fires copy ability; D swallows or crouches; D+A slides.
TRAV_CHORDS: tuple[str, ...] = (
    "R",
    "R+A",
    "R+U/R+U/R/R",
    "R+B",
    "L",
    "L+U/L+U/L/L",
    "U",
    "B",
    "D",
    "-",
)

# Super-fast 6-chord right traversal palette (~2.5x faster than full palette)
FAST_RIGHT_CHORDS: tuple[str, ...] = (
    "R",
    "R+A",
    "R+U/R+U/R/R",
    "U/U/-/-",
    "B",
    "U",
)

# Compact fast right-biased traversal chords (great for standard side-scrolling rooms)
RIGHT_CHORDS: tuple[str, ...] = (
    "R",
    "R+A",
    "R+U/R+U/R/R",
    "U/U/-/-",
    "R+B",
    "L",
    "B",
    "U",
)

# Door-hunting / local navigation chords (precise alignment + exhale + press U)
DOOR_CHORDS: tuple[str, ...] = (
    "U",
    "R",
    "L",
    "B",
    "R+U/R+U/R/R",
    "L+U/L+U/L/L",
    "R+A",
    "L+A",
    "D",
    "-",
)

# Boss-fight chords (dodge, fly, inhale stars/projectiles, spit stars, attack with ability)
BOSS_CHORDS: tuple[str, ...] = (
    "B",
    "R+B",
    "L+B",
    "R",
    "L",
    "R+U/R+U/R/R",
    "L+U/L+U/L/L",
    "U/U/-/-",
    "A",
    "D",
    "-",
)


def make_kirby_factory() -> RetroGameFactory:
    """Create a picklable RetroGameFactory for KirbysAdventure-Nes."""
    return RetroGameFactory(GAME, game_dir=GAME_DIR, state=None)


def make_kirby_env(*, state: Any = None) -> Any:
    """Create a single KirbysAdventure-Nes stable-retro environment."""
    add_custom_integrations(GAME_DIR)
    st = retro.State.NONE if state is None else state
    return make_env(game=GAME, state=st, game_dir=GAME_DIR, render_mode=None)


def build_boot_tape() -> tuple[np.ndarray, bytes, dict[str, int]]:
    """Run cold power-on -> File 1 -> Vegetable Valley hub controllable.

    100% pure 9-button NES controller input from ``retro.State.NONE``.
    """
    env = make_kirby_env(state=None)
    try:
        env.reset()
        rows: list[np.ndarray] = []

        def push(btn: str, count: int) -> None:
            act = chord(btn, system="nes")
            for _ in range(count):
                env.step(act)
                rows.append(act)

        # Boot -> skip intro -> title -> File 1 -> skip Level 1 title card -> hub landing
        push("-", 100)
        push("START", 4)
        push("-", 60)
        push("START", 4)
        push("-", 60)
        push("A", 4)
        push("-", 60)
        push("A", 4)
        push("-", 120)
        push("A", 4)
        push("-", 180)
        push("START", 4)
        push("-", 220)

        ram = env.get_ram()
        state_bytes = env.em.get_state()
        info = {
            "frames": len(rows),
            "room_id": int(ram[ADDR_ROOM_ID]),
            "submode": int(ram[ADDR_GAME_SUBMODE]),
            "lives": int(ram[ADDR_LIVES]),
            "hp": int(ram[ADDR_HP]),
            "wx": kirby_x(ram),
            "wy": kirby_y(ram),
        }
        if info["lives"] != 4 or info["room_id"] != 0:
            raise RuntimeError(f"Unexpected boot state: {info}")
        return np.stack(rows).astype(np.int8), state_bytes, info
    finally:
        env.close()


def wait_transition_idle(
    env: Any,
    cur_state: bytes,
    max_frames: int = 180,
) -> tuple[np.ndarray, bytes]:
    """Advance idle frames until room/stage transition and landing animation finish."""
    env.em.set_state(cur_state)
    idle = chord("-", system="nes")
    rows: list[np.ndarray] = []
    for i in range(max_frames):
        env.em.set_button_mask(idle)
        env.em.step()
        rows.append(idle)
        if i >= 120:
            env.data.update_ram()
            ram = env.get_ram()
            act = int(ram[ADDR_KIRBY_ACTION])
            if act == 0 and i >= 135:
                break
    return np.stack(rows).astype(np.int8), env.em.get_state()


def eval_traverse_room(
    ram: bytes, frame: int, ctx: dict[str, Any]
) -> tuple[float, Any, bool, bool]:
    """Eval function to traverse a Kirby's Adventure room and enter its exit door."""
    start_room: int = ctx["start_room"]
    forbidden_rooms: tuple[int, ...] = ctx.get("forbidden_rooms", ())
    target_rooms: tuple[int, ...] = ctx.get("target_rooms", ())
    start_lives: int = ctx["start_lives"]
    min_hp_raw: int = ctx.get("min_hp_raw", 7)
    direction: str = ctx.get("direction", "right")  # right, left, up, down, pos
    target_x: int | None = ctx.get("target_x")
    target_y: int | None = ctx.get("target_y")
    goal_wx: int | None = ctx.get("goal_wx")
    stop_on_room_change: bool = ctx.get("stop_on_room_change", True)
    prefer_high: float = ctx.get("prefer_high", 0.15)

    room = ram[ADDR_ROOM_ID]
    submode = ram[ADDR_GAME_SUBMODE]
    lives = ram[ADDR_LIVES]
    hp = ram[ADDR_HP]
    wx = ram[ADDR_KIRBY_X_LO] | (ram[ADDR_KIRBY_X_HI] << 8)
    wy = ram[ADDR_KIRBY_Y_LO] | (ram[ADDR_KIRBY_Y_HI] << 8)
    scr_y = ram[ADDR_SCROLL_Y_LO] | (ram[ADDR_SCROLL_Y_HI] << 8)
    py = max(0, min(240, wy - (scr_y if wy >= scr_y else 0)))
    action = ram[ADDR_KIRBY_ACTION]

    # Death / life loss check
    if lives < start_lives or lives > 99 or hp == 0 or hp >= 0xF0:
        return -1e9, None, False, True
    if hp < min_hp_raw:
        return -1e9, None, False, True

    # Room exit detection!
    if stop_on_room_change and room != start_room:
        if room in forbidden_rooms:
            return -1e9, None, False, True
        if target_rooms and room not in target_rooms:
            if ctx.get("strict_target_rooms", False):
                return -1e9, None, False, True
        return 500000.0 + hp * 50.0 - frame * 0.1, None, True, False

    # Goal-door / bonus-game detection (submode changes away from normal gameplay!)
    start_submode = ctx.get("start_submode", submode)
    if ctx.get("stop_on_submode_change", False) and submode != start_submode:
        return 600000.0 + hp * 50.0 - frame * 0.1, None, True, False

    # Instant door-entry bonus: when Kirby presses UP on a door, (0x056B, 0x056C)
    # changes on frame 0 while the ~30-frame walk-in/fade animation plays before
    # ADDR_ROOM_ID updates. Keep this branch at the top of the beam so it never
    # gets pruned before ADDR_ROOM_ID switches!
    start_door = ctx.get("start_door")
    if start_door is not None:
        cur_door = (ram[ADDR_DOOR_A], ram[ADDR_DOOR_B])
        if cur_door != start_door:
            return 80000.0 + hp * 30.0 - frame * 0.1, ("door", cur_door), False, False

    # Optional intermediate waypoint goal
    if goal_wx is not None:
        if direction == "right" and wx >= goal_wx:
            return 100000.0 + wx + hp * 20.0 - frame * 0.1, None, True, False
        if direction == "left" and wx <= goal_wx:
            return 100000.0 - wx + hp * 20.0 - frame * 0.1, None, True, False

    # Directional progress shaping
    if direction == "right":
        prog = wx * 4.0 + (180 - py) * prefer_high
        if target_x is not None and abs(wx - target_x) < 48:
            prog += (48 - abs(wx - target_x)) * 12.0
            if action == 0:
                prog += 150.0
        bucket = (wx // 24, wy // 24, 1 if action == 4 else 0)
    elif direction == "left":
        prog = (4096 - wx) * 4.0 + (180 - py) * prefer_high
        bucket = (wx // 24, wy // 24, 1 if action == 4 else 0)
    elif direction == "up":
        prog = (4096 - wy) * 4.0
        bucket = (wx // 24, wy // 16, 1 if action == 4 else 0)
    elif direction == "down":
        prog = wy * 4.0
        bucket = (wx // 24, wy // 16, 1 if action == 4 else 0)
    elif direction == "pos" and target_x is not None:
        dx = abs(wx - target_x)
        dy = abs(wy - target_y) if target_y is not None else 0
        prog = 20000.0 - dx * 12.0 - dy * 8.0 + (120.0 if (dx < 20 and action == 0) else 0.0)
        bucket = (wx // 12, wy // 20, 1 if action == 4 else 0)
    elif direction == "door_sweep" and target_x is not None:
        # Sweep across [target_x - sweep_w .. target_x] at ALL heights to land on
        # high or low ledges/platforms and press UP on exit/goal doors!
        sweep_w: int = ctx.get("sweep_w", 140)
        in_band = (target_x - sweep_w) <= wx <= (target_x + 24)
        dist = 0 if in_band else min(abs(wx - target_x), abs(wx - (target_x - sweep_w)))
        # Strongly reward exhaling (action != 4) + descending to ledges so UP enters doors!
        deflated_bonus = 400.0 if action not in (3, 4) else 0.0
        prog = 15000.0 - dist * 12.0 + deflated_bonus + wy * 1.5
        bucket = (wx // 10, wy // 10, 1 if action in (3, 4) else 0)
    else:
        prog = wx * 3.0
        bucket = (wx // 20, wy // 24, 1 if action == 4 else 0)

    hp_pen = (47 - hp) * 15.0
    score = prog - hp_pen - frame * 0.08
    return score, bucket, False, False
