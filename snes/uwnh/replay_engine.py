"""Menu replay engine for port automation.

This module contains the core replay framework extracted from port_menu.py:
- BranchAnchor: RAM signature for identifying facility prompts
- ActionRoute: Named, replayable button sequences
- TaskResult: Result of task execution
- ActionStep: Button press with duration
- Anchor builders for bank/shipyard dialogue states
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .uwnh_state import UwnhState


# -----------------------------------------------------------------------------
# Core types
# -----------------------------------------------------------------------------

ActionStep = tuple[int | None, int]


@dataclass(frozen=True)
class BranchAnchor:
    """RAM signature that identifies a specific facility prompt/state.

    All fields are optional -- only non-None fields are checked.
    """
    game_mode: int | None = None
    menu_indicator: int | None = None
    port_id: int | None = None
    local_y: int | None = None
    indoor_x: int | None = None
    menu_depth: int | None = None
    menu_flag_alt: int | None = None

    def matches(self, state: UwnhState) -> bool:
        for attr in (
            "game_mode", "menu_indicator", "port_id",
            "local_y", "indoor_x", "menu_depth", "menu_flag_alt",
        ):
            expected = getattr(self, attr)
            if expected is not None and getattr(state, attr) != expected:
                return False
        return True


@dataclass(frozen=True)
class ActionRoute:
    """A named, replayable button sequence."""
    name: str
    steps: tuple[ActionStep, ...]


@dataclass
class TaskResult:
    """Result of a task execution."""
    success: bool
    message: str
    gold_delta: int = 0
    sram_changed_bytes: int = 0
    supplies_delta: dict[str, int] | None = None
    final_state: "UwnhState | None" = None


# -----------------------------------------------------------------------------
# Anchor registry -- one entry per known facility prompt
# -----------------------------------------------------------------------------

SEVILLE_MARKET_DESK = BranchAnchor(
    game_mode=0x3C, menu_indicator=0x55, local_y=9, indoor_x=10,
)
SEVILLE_PRICE_LIST = BranchAnchor(
    game_mode=0x00, menu_indicator=0x0F, port_id=0xC8, local_y=9, indoor_x=10,
)
SEVILLE_FISH_QUANTITY = BranchAnchor(
    game_mode=0x08, menu_indicator=0x10, menu_depth=3, local_y=9, indoor_x=10,
)
LISBON_HARBOR_SUPPLY = BranchAnchor(
    game_mode=0x00, menu_indicator=0x0F, port_id=0x64, local_y=8, indoor_x=7,
)
LISBON_BAR_HIRE = BranchAnchor(
    game_mode=0x08, menu_indicator=0x10, menu_depth=3, local_y=6, indoor_x=5,
)
LISBON_INN_CHECKOUT = BranchAnchor(
    game_mode=0x00, menu_indicator=0x0F, port_id=0x2F, local_y=10, indoor_x=4,
)
LISBON_INN_SAVE = BranchAnchor(
    game_mode=0x00, menu_indicator=0x50, port_id=0x02, local_y=10, indoor_x=4,
)


def bank_dialogue_anchor(port_id: int) -> BranchAnchor:
    """Create a BranchAnchor for bank dialogue at the given port."""
    return BranchAnchor(
        game_mode=0x90, menu_indicator=0x0F, menu_flag_alt=0,
        port_id=port_id, local_y=9, indoor_x=7,
    )


def shipyard_dialogue_anchor(port_id: int) -> BranchAnchor:
    """Create a BranchAnchor for shipyard dialogue at the given port."""
    return BranchAnchor(
        game_mode=0x90, menu_indicator=0x0F, menu_flag_alt=0,
        port_id=port_id, local_y=9, indoor_x=7,
    )


# -----------------------------------------------------------------------------
# Facility enums
# -----------------------------------------------------------------------------

class BankOption(IntEnum):
    DEPOSIT = 0
    WITHDRAW = 1
    BORROW = 2
    REPAY = 3


class ShipyardOption(IntEnum):
    NEW_SHIP = 0
    USED_SHIP = 1
    REPAIR = 2
    SELL = 3
    REMODEL = 4
    INVEST = 5


# -----------------------------------------------------------------------------
# Route registry -- named button sequences (require retro_harness.controls)
# -----------------------------------------------------------------------------

# SNES button constants for routes
def _SNES_UP() -> int:
    from retro_harness.controls import SNES_UP
    return SNES_UP


def _SNES_DOWN() -> int:
    from retro_harness.controls import SNES_DOWN
    return SNES_DOWN


def _SNES_LEFT() -> int:
    from retro_harness.controls import SNES_LEFT
    return SNES_LEFT


def _SNES_RIGHT() -> int:
    from retro_harness.controls import SNES_RIGHT
    return SNES_RIGHT


def _SNES_A() -> int:
    from retro_harness.controls import SNES_A
    return SNES_A


def _SNES_SELECT() -> int:
    from retro_harness.controls import SNES_SELECT
    return SNES_SELECT


def _make_route(name: str, steps_raw: tuple) -> ActionRoute:
    """Create a route with lazy button resolution to avoid import issues."""
    resolved: list[tuple[int | None, int]] = []
    for btn, frames in steps_raw:
        if btn is None:
            resolved.append((None, frames))
        elif btn == "UP":
            resolved.append((_SNES_UP(), frames))
        elif btn == "DOWN":
            resolved.append((_SNES_DOWN(), frames))
        elif btn == "LEFT":
            resolved.append((_SNES_LEFT(), frames))
        elif btn == "RIGHT":
            resolved.append((_SNES_RIGHT(), frames))
        elif btn == "A":
            resolved.append((_SNES_A(), frames))
        elif btn == "SELECT":
            resolved.append((_SNES_SELECT(), frames))
        else:
            resolved.append((btn, frames))  # Already resolved
    return ActionRoute(name, tuple(resolved))


# Route definitions (button references as strings for lazy resolution)
ROUTE_SEVILLE_DESK_TO_PRICE_LIST = _make_route("seville_desk_to_price_list", (
    ("UP", 8), ("A", 10), (None, 45), ("A", 10), (None, 45),
    ("A", 10), (None, 45), ("A", 10), (None, 60), ("A", 10),
    (None, 60), ("A", 10), (None, 60), ("A", 10), (None, 60),
    ("A", 10), (None, 60),
))

ROUTE_SEVILLE_PRICE_LIST_TO_FISH_QTY = _make_route("seville_price_list_to_fish_qty", (
    ("LEFT", 8), ("A", 10), (None, 45), ("A", 10), (None, 60),
    ("A", 10), (None, 60), ("A", 10), (None, 60), ("A", 10),
    (None, 60), ("UP", 8), ("A", 10), (None, 60),
))

ROUTE_LISBON_HARBOR_DEFAULT_BUY = _make_route("lisbon_harbor_default_buy", (
    ("A", 10), (None, 60), ("A", 10), (None, 60),
    ("A", 10), (None, 120), ("A", 10), (None, 120),
))

ROUTE_LISBON_BAR_HIRE_10 = _make_route("lisbon_bar_hire_10", (
    ("UP", 8), ("A", 10), (None, 90),
))

ROUTE_LISBON_INN_REST = _make_route("lisbon_inn_rest", (
    ("A", 10), (None, 120), ("A", 10), (None, 120),
    ("A", 10), (None, 120),
))

ROUTE_LISBON_INN_SAVE = _make_route("lisbon_inn_save", (
    ("A", 8), (None, 24), ("A", 8), (None, 24),
    ("A", 8), (None, 24),
))

ROUTE_OPEN_SYSTEM_MENU = _make_route("open_system_menu", (
    ("SELECT", 8), (None, 60),
))

ROUTE_CONFIRM_SYSTEM_SAVE = _make_route("confirm_system_save", (
    ("A", 8), (None, 120), ("A", 8), (None, 180),
))

ROUTE_BANK_DIALOGUE_TO_PROMPT = _make_route("bank_dialogue_to_prompt", (
    ("A", 8), (None, 60), ("A", 8), (None, 60),
))

ROUTE_SHIPYARD_DIALOGUE_TO_PROMPT = _make_route("shipyard_dialogue_to_prompt", (
    ("A", 8), (None, 60),
))
