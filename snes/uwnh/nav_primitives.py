"""Shared navigation primitives for town and sea navigation.

This module contains generic action helpers and navigation dataclasses
that can be shared between town_nav.py and potentially sea_navigation.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

import numpy as np

from retro_harness.controls import (
    SNES_A,
    SNES_B,
    SNES_DOWN,
    SNES_LEFT,
    SNES_RIGHT,
    SNES_UP,
)
from .uwnh_screens import Screen
from .uwnh_state import UwnhState

if TYPE_CHECKING:
    from retro_harness.env import RetroEnv


# -----------------------------------------------------------------------------
# Dataclasses
# -----------------------------------------------------------------------------


class NavStatus(str, Enum):
    ARRIVED = "arrived"
    MOVING = "moving"
    STALLED = "stalled"
    ENTERED_BUILDING = "entered_building"
    TIMEOUT = "timeout"
    ERROR = "error"


@dataclass
class NavResult:
    status: NavStatus
    state: UwnhState
    screen: Screen
    frames_used: int
    message: str = ""


# -----------------------------------------------------------------------------
# Low-level helpers
# -----------------------------------------------------------------------------

ACTION_SIZE = 12  # SNES action space


def make_action(*buttons: int) -> np.ndarray:
    """Create an action vector with the specified buttons pressed."""
    a = np.zeros(ACTION_SIZE, dtype=np.int8)
    for b in buttons:
        a[b] = 1
    return a


IDLE = make_action()
MOVE_UP = make_action(SNES_UP)
MOVE_DOWN = make_action(SNES_DOWN)
MOVE_LEFT = make_action(SNES_LEFT)
MOVE_RIGHT = make_action(SNES_RIGHT)
MOVE_UP_LEFT = make_action(SNES_UP, SNES_LEFT)
MOVE_UP_RIGHT = make_action(SNES_UP, SNES_RIGHT)
MOVE_DOWN_LEFT = make_action(SNES_DOWN, SNES_LEFT)
MOVE_DOWN_RIGHT = make_action(SNES_DOWN, SNES_RIGHT)
PRESS_A = make_action(SNES_A)
PRESS_B = make_action(SNES_B)


def step_frames(env: "RetroEnv", action: np.ndarray, frames: int = 1) -> UwnhState:
    """Advance *frames* frames with the same action; return final state."""
    from .uwnh_state import read_state
    for _ in range(frames):
        env.step(action)
    return read_state(env.get_ram())


def get_position(state: UwnhState) -> tuple[int, int]:
    """Get the current position from state."""
    return (state.local_x or 0, state.local_y or 0)


# -----------------------------------------------------------------------------
# Direction selection
# -----------------------------------------------------------------------------

# Bias order when stuck: try perpendicular + diagonals before giving up.
DETOUR_SEQUENCES: dict[int, list[np.ndarray]] = {
    SNES_UP:    [MOVE_LEFT, MOVE_RIGHT, MOVE_UP_LEFT, MOVE_UP_RIGHT],
    SNES_DOWN:  [MOVE_LEFT, MOVE_RIGHT, MOVE_DOWN_LEFT, MOVE_DOWN_RIGHT],
    SNES_LEFT:  [MOVE_UP, MOVE_DOWN, MOVE_UP_LEFT, MOVE_DOWN_LEFT],
    SNES_RIGHT: [MOVE_UP, MOVE_DOWN, MOVE_UP_RIGHT, MOVE_DOWN_RIGHT],
}


def choose_direction(dx: int, dy: int) -> np.ndarray:
    """Pick a cardinal or diagonal action toward (dx, dy) offset."""
    if dx == 0 and dy == 0:
        return IDLE

    # UWNH: Y increases downward on screen
    # Prefer the axis with the larger delta
    if abs(dx) > abs(dy):
        if dx > 0:
            if dy > 0:
                return MOVE_DOWN_RIGHT
            elif dy < 0:
                return MOVE_UP_RIGHT
            return MOVE_RIGHT
        else:
            if dy > 0:
                return MOVE_DOWN_LEFT
            elif dy < 0:
                return MOVE_UP_LEFT
            return MOVE_LEFT
    else:
        if dy > 0:
            if dx > 0:
                return MOVE_DOWN_RIGHT
            elif dx < 0:
                return MOVE_DOWN_LEFT
            return MOVE_DOWN
        else:
            if dx > 0:
                return MOVE_UP_RIGHT
            elif dx < 0:
                return MOVE_UP_LEFT
            return MOVE_UP
