"""SNES action vectors shared by every UWNH task."""

from __future__ import annotations

import numpy as np

from retro_harness.controls import (
    SNES_A,
    SNES_B,
    SNES_DOWN,
    SNES_LEFT,
    SNES_R,
    SNES_RIGHT,
    SNES_START,
    SNES_UP,
    SNES_X,
)

ACTION_SIZE = 12  # SNES action space


def make_action(*buttons: int) -> np.ndarray:
    """Create an action vector with the specified buttons pressed."""
    a = np.zeros(ACTION_SIZE, dtype=np.int8)
    for b in buttons:
        a[b] = 1
    return a


IDLE = make_action()
PRESS_A = make_action(SNES_A)
PRESS_B = make_action(SNES_B)
PRESS_X = make_action(SNES_X)
PRESS_R = make_action(SNES_R)
PRESS_START = make_action(SNES_START)
PRESS_UP = make_action(SNES_UP)
PRESS_DOWN = make_action(SNES_DOWN)
PRESS_LEFT = make_action(SNES_LEFT)
PRESS_RIGHT = make_action(SNES_RIGHT)
PRESS_UP_LEFT = make_action(SNES_UP, SNES_LEFT)
PRESS_UP_RIGHT = make_action(SNES_UP, SNES_RIGHT)
PRESS_DOWN_LEFT = make_action(SNES_DOWN, SNES_LEFT)
PRESS_DOWN_RIGHT = make_action(SNES_DOWN, SNES_RIGHT)

#: Helm / walk vectors by 8-way compass heading.
HEADING_ACTIONS: dict[str, np.ndarray] = {
    "N": PRESS_UP,
    "NE": PRESS_UP_RIGHT,
    "E": PRESS_RIGHT,
    "SE": PRESS_DOWN_RIGHT,
    "S": PRESS_DOWN,
    "SW": PRESS_DOWN_LEFT,
    "W": PRESS_LEFT,
    "NW": PRESS_UP_LEFT,
}


def step_toward(cur: tuple[int, int], nxt: tuple[int, int]) -> np.ndarray:
    """Cardinal walk action from ``cur`` to the adjacent tile ``nxt``."""
    if nxt[0] != cur[0]:
        return PRESS_RIGHT if nxt[0] > cur[0] else PRESS_LEFT
    return PRESS_DOWN if nxt[1] > cur[1] else PRESS_UP
