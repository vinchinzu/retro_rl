"""Harbor entry logic and port-specific macros for UWNH.

This module handles:
- Port dock overview detection
- Harbor menu and supply prompt detection
- Dock-to-harbor navigation macros (per port)
- Harbor supply purchase macros
- Macro registries for validated port sequences
"""

from __future__ import annotations

import logging
from typing import Callable

from .uwnh_screens import Screen, detect_screen
from .uwnh_state import UwnhState

from .sea_nav_utils import _normalize_port_ref

MacroStep = tuple[tuple[str, ...], int]


# -----------------------------------------------------------------------------
# State detection predicates
# -----------------------------------------------------------------------------


def is_harbor_departure_menu(state: UwnhState) -> bool:
    """Harbor departure menu detection across home and foreign ports.

    port_id==0x03 is the harbor-mode game value, not a port index.
    menu_depth encodes menu box height (0xA0 in home port with Moor,
    0x78..0x90 in foreign ports like Seville with fewer options).
    """
    return (
        state.game_mode == 0x00
        and state.port_id == 0x03
        and state.menu_indicator == 0x50
        and state.menu_depth in {0x78, 0x80, 0x88, 0x90, 0xA0}
        and state.local_y in {8, 9}
        and state.indoor_x in {5, 7}
    )


def is_harbor_menu(state: UwnhState) -> bool:
    """Harbor departure menu detection (alias for is_harbor_departure_menu)."""
    return is_harbor_departure_menu(state)


def is_harbor_supply_prompt(state: UwnhState) -> bool:
    """Harbor supply purchase prompt detection."""
    return (
        state.game_mode == 0x00
        and state.port_id == 0x64
        and state.menu_indicator == 0x0F
        and state.menu_depth == 1
        and state.local_y in {8, 9}
        and state.indoor_x in {5, 7}
    )


def has_loaded_departure_supplies(state: UwnhState) -> bool:
    """Check if the ship has minimum supplies for departure.
    
    Checks for harbor departure menu or supply prompt with sufficient food/water.
    """
    return (
        (is_harbor_departure_menu(state) or is_harbor_supply_prompt(state))
        and state.supplies_food is not None
        and state.supplies_water is not None
        and state.supplies_food >= 300
        and state.supplies_water >= 300
    )


def is_dock_overview(state: UwnhState, port_index: int | None = None) -> bool:
    """Check if the current state is a port dock overview.
    
    If port_index is provided, verify we're at that specific port.
    Otherwise, check for any port overview state.
    """
    if detect_screen(state) != Screen.PORT_OVERVIEW:
        return False
    if port_index is not None and state.port_rom_index != port_index:
        return False
    # Port overview typically has local_y between 6-9 depending on dock position
    return state.local_y is not None and 6 <= state.local_y <= 9


# -----------------------------------------------------------------------------
# Port-specific state detection (Lisbon validated)
# -----------------------------------------------------------------------------


def is_lisbon_harbor_menu(state: UwnhState) -> bool:
    """Lisbon-specific harbor menu detection."""
    return (
        is_harbor_departure_menu(state)
        and state.indoor_x == 7
        and state.supplies_food is not None
        and state.supplies_food <= 100
    )


def is_lisbon_harbor_supply_prompt(state: UwnhState) -> bool:
    """Lisbon-specific harbor supply prompt detection."""
    return is_harbor_supply_prompt(state) and state.indoor_x == 7


def is_lisbon_dock_overview(state: UwnhState) -> bool:
    """Lisbon-specific dock overview detection."""
    return (
        detect_screen(state) == Screen.PORT_OVERVIEW
        and state.port_rom_index == 0
        and state.local_y is not None
        and 6 <= state.local_y <= 9
    )


# -----------------------------------------------------------------------------
# Dock-to-harbor navigation macros
# -----------------------------------------------------------------------------

# Town-to-harbor macro: starts from directly in front of the harbor building
# door in town (local_x=7, local_y=8 for Lisbon).  Differs from dock macros
# only in that it skips the initial LEFT walk to the door.
# Frame counts mirror the validated LISBON_DOCK_TO_HARBOR_MENU.
# NOTE: unvalidated — record and replace when emulator session is available.
TOWN_TO_HARBOR_GENERIC: tuple[MacroStep, ...] = (
    # Enter building (character already at door)
    (("UP",), 8),
    (("IDLE",), 12),
    # Walk through building interior to harbor master
    (("UP",), 30),
    (("IDLE",), 180),
    # Final approach to desk
    (("UP",), 8),
    (("IDLE",), 8),
    (("UP",), 8),
    (("IDLE",), 8),
    (("UP",), 8),
    (("IDLE",), 8),
    # Press A to initiate dialogue/enter harbor menu
    (("A",), 8),
    (("IDLE",), 180),
    (("A",), 8),
    (("IDLE",), 60),
)

# Generic dock-to-harbor navigation pattern for ports with standard layout
# From dock overview: LEFT (toward harbor building), UP (enter building),
# then UP through the building to reach the harbor master
DOCK_TO_HARBOR_GENERIC: tuple[MacroStep, ...] = (
    # Walk left toward harbor building
    (("LEFT",), 8),
    (("IDLE",), 12),
    # Walk up to enter building
    (("UP",), 8),
    (("IDLE",), 12),
    # Navigate through building interior to harbor master
    (("UP",), 30),
    (("IDLE",), 180),
    # Final approach to desk
    (("UP",), 8),
    (("IDLE",), 8),
    (("UP",), 8),
    (("IDLE",), 8),
    (("UP",), 8),
    (("IDLE",), 8),
    # Press A to initiate dialogue/enter harbor menu
    (("A",), 8),
    (("IDLE",), 180),
    (("A",), 8),
    (("IDLE",), 60),
)

# Lisbon-specific dock-to-harbor macro (validated)
LISBON_DOCK_TO_HARBOR_MENU: tuple[MacroStep, ...] = (
    (("LEFT",), 8),
    (("IDLE",), 12),
    (("UP",), 8),
    (("IDLE",), 12),
    (("UP",), 30),
    (("IDLE",), 180),
    (("UP",), 8),
    (("IDLE",), 8),
    (("UP",), 8),
    (("IDLE",), 8),
    (("UP",), 8),
    (("IDLE",), 8),
    (("A",), 8),
    (("IDLE",), 180),
    (("A",), 8),
    (("IDLE",), 60),
)

# Genoa dock-to-harbor macro (validated via record_sail_genoa_athens.json).
# Genoa harbor building is further north from the dock spawn (local_x=2, local_y=7)
# than Lisbon — requires UP 161 walk before building entry, then dismissing port
# arrival dialogue before the harbor departure menu appears.
GENOA_DOCK_TO_HARBOR_MENU: tuple[MacroStep, ...] = (
    (("IDLE",), 30),
    (("UP",), 161),
    (("UP", "A"), 9),
    (("A",), 7),
    (("IDLE",), 3),
    (("A",), 9),
    (("IDLE",), 3),
    (("A",), 8),
    (("IDLE",), 6),
    (("A",), 5),
    (("IDLE",), 7),
    (("A",), 7),
    (("IDLE",), 14),
    (("A",), 8),
    (("IDLE",), 35),
    (("A",), 8),
    (("IDLE",), 66),
    (("A",), 8),
    (("IDLE",), 61),
    (("A",), 10),
    (("IDLE",), 8),
    (("A",), 9),
    (("IDLE",), 9),
    (("A",), 9),
    (("IDLE",), 60),
)


# -----------------------------------------------------------------------------
# Harbor supply macros
# -----------------------------------------------------------------------------

# Harbor menu to supply purchase prompt
HARBOR_TO_SUPPLY: tuple[MacroStep, ...] = (
    (("DOWN",), 8),
    (("IDLE",), 30),
    (("A",), 8),
    (("IDLE",), 120),
)

# Supply purchase sequence (buy food, water, lumber, shot)
HARBOR_BUY_SUPPLIES: tuple[MacroStep, ...] = (
    # Buy food
    (("A",), 10),
    (("IDLE",), 60),
    (("A",), 10),
    (("IDLE",), 60),
    # Buy water
    (("A",), 10),
    (("IDLE",), 60),
    (("A",), 10),
    (("IDLE",), 120),
    # Exit supply menu
    (("A",), 10),
    (("IDLE",), 120),
)

# Legacy Lisbon-specific macro (for backward compatibility)
LISBON_HARBOR_TO_SUPPLY: tuple[MacroStep, ...] = HARBOR_TO_SUPPLY

LISBON_HARBOR_BUY_SUPPLIES: tuple[MacroStep, ...] = (
    (("A",), 10),
    (("IDLE",), 60),
    (("A",), 10),
    (("IDLE",), 60),
    (("A",), 10),
    (("IDLE",), 120),
    (("A",), 10),
    (("IDLE",), 120),
)


# -----------------------------------------------------------------------------
# Default supply levels
# -----------------------------------------------------------------------------

DEFAULT_DEPARTURE_FOOD_MIN = 300
DEFAULT_DEPARTURE_WATER_MIN = 300


# -----------------------------------------------------------------------------
# Port macro registries
# -----------------------------------------------------------------------------

# Registry of port-specific dock entry macros.
# Ports listed here with a non-_default macro have been validated via emulator replay.
# Ports absent from this dict (or mapped to DOCK_TO_HARBOR_GENERIC) are unvalidated —
# the generic macro is a copy of Lisbon's sequence and may not work for other port layouts.
_PORT_DOCK_MACROS: dict[str, tuple[MacroStep, ...]] = {
    "lisbon": LISBON_DOCK_TO_HARBOR_MENU,
    "genoa": GENOA_DOCK_TO_HARBOR_MENU,
    # TODO uwnh-3a5: record and validate Seville dock state, then replace generic
    "seville": DOCK_TO_HARBOR_GENERIC,
    # TODO uwnh-3a5: record and validate Athens dock state, then replace generic
    "athens": DOCK_TO_HARBOR_GENERIC,
    # TODO uwnh-3a5: record and validate Istanbul dock state, then replace generic
    "istanbul": DOCK_TO_HARBOR_GENERIC,
    # TODO uwnh-3a5: record and validate Alexandria dock state, then replace generic
    "alexandria": DOCK_TO_HARBOR_GENERIC,
    # Unvalidated fallback for all other ports
    "_default": DOCK_TO_HARBOR_GENERIC,
}

# Ports whose dock-to-harbor macro has been validated via emulator replay test.
_VALIDATED_DOCK_MACRO_PORTS: frozenset[str] = frozenset({"lisbon", "genoa"})

# Registry of port-specific harbor supply purchase macros.
# The supply purchase flow (food/water/lumber/shot) may differ per port in:
# - menu cursor starting position, purchase order, dialogue timing, indoor_x offsets
_PORT_SUPPLY_MACROS: dict[str, tuple[MacroStep, ...]] = {
    "lisbon": LISBON_HARBOR_BUY_SUPPLIES,
    # TODO uwnh-e5n: record and validate Genoa supply macro, then replace generic
    "genoa": LISBON_HARBOR_BUY_SUPPLIES,
    # TODO uwnh-e5n: record and validate Athens supply macro, then replace generic
    "athens": LISBON_HARBOR_BUY_SUPPLIES,
    # TODO uwnh-e5n: record and validate other ports as needed
    "_default": LISBON_HARBOR_BUY_SUPPLIES,
}

# Ports whose harbor supply purchase macro has been validated via emulator replay.
# Currently only Lisbon is confirmed; other ports use the generic Lisbon sequence.
_VALIDATED_SUPPLY_MACRO_PORTS: frozenset[str] = frozenset({"lisbon"})

# Port index to name mapping for macro selection.
# These match the port_rom_index values in UwnhState and PORT_BY_INDEX.
_PORT_INDEX_TO_NAME: dict[int, str] = {
    0: "lisbon",
    1: "seville",
    2: "istanbul",
    8: "genoa",
    16: "athens",
    18: "alexandria",
    27: "bordeaux",
}


# -----------------------------------------------------------------------------
# Registry lookup functions
# -----------------------------------------------------------------------------


def _get_port_name_from_index(port_index: int | None) -> str | None:
    """Convert port_rom_index to port name for macro selection."""
    if port_index is None or port_index == 255:
        return None
    return _PORT_INDEX_TO_NAME.get(port_index)


def get_dock_to_harbor_macro(port_ref: str) -> tuple[MacroStep, ...]:
    """Get the dock-to-harbor macro for a given port reference.
    
    Returns the validated macro for known ports, or the generic Lisbon sequence
    for unvalidated ports (with a warning).
    """
    normalized = _normalize_port_ref(port_ref)
    # Check for exact match
    if normalized in _PORT_DOCK_MACROS:
        if normalized not in _VALIDATED_DOCK_MACRO_PORTS:
            logging.getLogger(__name__).warning(
                "dock_to_harbor macro for %r is unvalidated — using generic Lisbon sequence", port_ref
            )
        return _PORT_DOCK_MACROS[normalized]
    # Check for partial match in registry keys
    for key, macro in _PORT_DOCK_MACROS.items():
        if key != "_default" and (key in normalized or normalized in key):
            if key not in _VALIDATED_DOCK_MACRO_PORTS:
                logging.getLogger(__name__).warning(
                    "dock_to_harbor macro for %r is unvalidated — using generic Lisbon sequence", port_ref
                )
            return macro
    # Return default generic macro
    logging.getLogger(__name__).warning(
        "dock_to_harbor macro for %r is unvalidated — using generic Lisbon sequence", port_ref
    )
    return _PORT_DOCK_MACROS["_default"]


def get_harbor_buy_supplies_macro(port_ref: str | None = None) -> tuple[MacroStep, ...]:
    """Get the harbor supply purchase macro for a given port reference.
    
    If port_ref is None, returns the generic macro (Lisbon sequence).
    If the port has no validated specific macro, logs a warning and falls back
    to the generic Lisbon sequence.
    """
    if port_ref is None:
        return _PORT_SUPPLY_MACROS["_default"]
    
    normalized = _normalize_port_ref(port_ref)
    # Check for exact match
    if normalized in _PORT_SUPPLY_MACROS:
        if normalized not in _VALIDATED_SUPPLY_MACRO_PORTS:
            logging.getLogger(__name__).warning(
                "harbor supply macro for %r is unvalidated — using generic Lisbon sequence", port_ref
            )
        return _PORT_SUPPLY_MACROS[normalized]
    # Check for partial match in registry keys
    for key, macro in _PORT_SUPPLY_MACROS.items():
        if key != "_default" and (key in normalized or normalized in key):
            if key not in _VALIDATED_SUPPLY_MACRO_PORTS:
                logging.getLogger(__name__).warning(
                    "harbor supply macro for %r is unvalidated — using generic Lisbon sequence", port_ref
                )
            return macro
    # Return default generic macro
    logging.getLogger(__name__).warning(
        "harbor supply macro for %r is unvalidated — using generic Lisbon sequence", port_ref
    )
    return _PORT_SUPPLY_MACROS["_default"]


# -----------------------------------------------------------------------------
# Supply task building
# -----------------------------------------------------------------------------


def build_auto_supply_tasks(
    start_state: UwnhState,
    *,
    port_ref: str | None = None,
    supply_macro: tuple[MacroStep, ...] | None = None,
    task_builder: Callable[[str, tuple[MacroStep, ...], Callable[[UwnhState], bool]], object] | None = None,
) -> list[object]:
    """Build tasks for automated supply purchase at a harbor.
    
    Args:
        start_state: Current game state to determine starting point
        port_ref: Optional port reference (e.g., "lisbon", "genoa"). If provided,
                 uses port-specific supply macro if validated, otherwise falls back
                 to generic sequence with a warning.
        supply_macro: Optional explicit macro to use (overrides port_ref selection)
        task_builder: Callable to construct task objects (e.g., ReplayMacroTask).
                     Must accept (name, steps, success_predicate) arguments.
    
    Returns:
        List of tasks to execute for supply purchase (may be empty if already loaded)
    """
    tasks: list[object] = []
    
    if has_loaded_departure_supplies(start_state):
        return tasks
    
    # Get the appropriate supply macro
    if supply_macro is not None:
        macro = supply_macro
    else:
        macro = get_harbor_buy_supplies_macro(port_ref)
    
    # Build the task using the provided builder or default to a lambda
    if task_builder is None:
        # Return the macro info as a tuple for manual construction
        if is_harbor_supply_prompt(start_state):
            tasks.append(("harbor_buy_supplies", macro, has_loaded_departure_supplies))
        elif is_harbor_departure_menu(start_state):
            tasks.append(("harbor_to_supply", HARBOR_TO_SUPPLY, is_harbor_supply_prompt))
            tasks.append(("harbor_buy_supplies", macro, has_loaded_departure_supplies))
        return tasks
    
    # Use the task builder
    if is_harbor_supply_prompt(start_state):
        tasks.append(
            task_builder(
                "harbor_buy_supplies",
                macro,
                has_loaded_departure_supplies,
            )
        )
        return tasks
    
    if is_harbor_departure_menu(start_state):
        tasks.append(
            task_builder(
                "harbor_to_supply",
                HARBOR_TO_SUPPLY,
                is_harbor_supply_prompt,
            )
        )
        tasks.append(
            task_builder(
                "harbor_buy_supplies",
                macro,
                has_loaded_departure_supplies,
            )
        )
    
    return tasks


# ---------------------------------------------------------------------------
# Port-Agnostic Harbor Supply & Cast-Off Task
# ---------------------------------------------------------------------------


class HarborDepartTask:
    """Port-agnostic: walk to Harbor, talk to clerk, buy supplies if needed, and cast off."""

    name = "harbor_depart"

    def __init__(
        self,
        *,
        min_food: int = 300,
        min_water: int = 300,
        auto_supply: bool = True,
        max_frames: int = 6000,
    ) -> None:
        self.min_food = min_food
        self.min_water = min_water
        self.auto_supply = auto_supply
        self.max_frames = max_frames
        self._frames = 0
        self._phase = "walk_harbor"
        self._phase_frames = 0
        self._walk = None
        self._enter = None
        self._supply_open = None
        self._supply_buy = None
        self._cast_off = None

    def reset(self, world) -> None:
        from .sea_nav_utils import has_free_sailing_signature
        from .town_tasks import TilemapWalkTask
        from .uwnh_state import read_state

        self._frames = 0
        self._phase_frames = 0
        state = read_state(world.ram)
        if has_free_sailing_signature(state):
            self._phase = "done"
        elif is_harbor_departure_menu(state) or is_harbor_supply_prompt(state):
            self._phase = "check_supply"
        else:
            self._walk = TilemapWalkTask(building="harbor", name="walk_harbor")
            self._walk.reset(world)
            self._phase = "walk_harbor"

    def can_start(self, world) -> bool:
        del world
        return True

    def _needs_supplies(self, state: UwnhState) -> bool:
        if not self.auto_supply:
            return False
        return (state.supplies_food or 0) < self.min_food or (state.supplies_water or 0) < self.min_water

    def step(self, world):
        from retro_harness.controls import SNES_UP
        from retro_harness.protocol import ActionResult, TaskResult, TaskStatus
        from .nav_primitives import IDLE, PRESS_A, PRESS_B, make_action
        from .sea_nav_tasks import CastOffTask, ReplayMacroTask
        from .sea_nav_utils import has_free_sailing_signature
        from .town_tasks import EnterAndTalkToClerkTask
        from .uwnh_screens import Screen, detect_screen
        from .uwnh_state import read_state

        press_up = make_action(SNES_UP)
        state = read_state(world.ram)
        self._frames += 1
        self._phase_frames += 1

        if self._phase == "done" or (
            has_free_sailing_signature(state)
            and state.game_mode == 0x1A
            and state.menu_flag_alt == 0x00
        ):
            return TaskResult(status=TaskStatus.SUCCESS, action=ActionResult(action=IDLE, reason="harbor_depart: at sea"))

        if state.port_rom_index == 255 and (state.menu_flag_alt == 0x10 or detect_screen(state) == Screen.PORT_MENU):
            act = PRESS_B if (self._frames % 18) < 4 else IDLE
            return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=act, reason="harbor_depart: close sea wheel"))
        if state.port_rom_index == 255 and detect_screen(state) == Screen.DIALOGUE:
            act = PRESS_A if (self._frames % 16) < 4 else IDLE
            return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=act, reason="harbor_depart: clear castoff dialog"))

        if self._frames > self.max_frames:
            return TaskResult(
                status=TaskStatus.FAILURE,
                reason=f"harbor_depart: timeout in phase={self._phase} screen={detect_screen(state)}",
            )

        if self._phase == "walk_harbor":
            assert self._walk is not None
            res = self._walk.step(world)
            if res.status == TaskStatus.SUCCESS:
                self._enter = EnterAndTalkToClerkTask(target_screen=Screen.HARBOR_MENU, max_frames=3600, name="enter_harbor")
                self._enter.reset(world)
                self._phase = "enter_harbor"
                self._phase_frames = 0
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason="harbor_depart: enter harbor"))
            return res

        if self._phase == "enter_harbor":
            assert self._enter is not None
            res = self._enter.step(world)
            if res.status == TaskStatus.SUCCESS:
                self._phase = "check_supply"
                self._phase_frames = 0
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason="harbor_depart: at harbor menu"))
            return res

        if self._phase == "check_supply":
            if self._needs_supplies(state) and not is_harbor_supply_prompt(state):
                self._supply_open = ReplayMacroTask(
                    name="harbor_to_supply",
                    steps=HARBOR_TO_SUPPLY,
                    success_predicate=is_harbor_supply_prompt,
                )
                self._supply_open.reset(world)
                self._phase = "open_supply"
                self._phase_frames = 0
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason="harbor_depart: open supply"))
            if self._needs_supplies(state) and is_harbor_supply_prompt(state):
                self._supply_buy = ReplayMacroTask(
                    name="harbor_buy_supplies",
                    steps=HARBOR_BUY_SUPPLIES,
                    success_predicate=lambda s: (s.supplies_food or 0) >= self.min_food and (s.supplies_water or 0) >= self.min_water,
                )
                self._supply_buy.reset(world)
                self._phase = "buy_supply"
                self._phase_frames = 0
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason="harbor_depart: buy supply"))
            self._cast_off = CastOffTask()
            self._cast_off.reset(world)
            self._phase = "cast_off"
            self._phase_frames = 0
            return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason="harbor_depart: cast off"))

        if self._phase == "open_supply":
            assert self._supply_open is not None
            res = self._supply_open.step(world)
            if res.status in (TaskStatus.SUCCESS, TaskStatus.FAILURE):
                self._supply_buy = ReplayMacroTask(
                    name="harbor_buy_supplies",
                    steps=HARBOR_BUY_SUPPLIES,
                    success_predicate=lambda s: (s.supplies_food or 0) >= self.min_food and (s.supplies_water or 0) >= self.min_water,
                )
                self._supply_buy.reset(world)
                self._phase = "buy_supply"
                self._phase_frames = 0
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason="harbor_depart: buy supply"))
            return res

        if self._phase == "buy_supply":
            assert self._supply_buy is not None
            res = self._supply_buy.step(world)
            if res.status in (TaskStatus.SUCCESS, TaskStatus.FAILURE):
                self._phase = "select_sail"
                self._phase_frames = 0
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason="harbor_depart: return to harbor menu"))
            return res

        if self._phase == "select_sail":
            if is_harbor_supply_prompt(state):
                act = PRESS_B if (self._phase_frames % 20) < 4 else IDLE
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=act, reason="harbor_depart: close supply prompt"))
            if detect_screen(state) == Screen.DIALOGUE:
                act = PRESS_A if (self._phase_frames % 16) < 4 else IDLE
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=act, reason="harbor_depart: clear supply dialog"))
            if is_harbor_departure_menu(state):
                if (state.menu_cursor_pos or 0) != 0:
                    act = press_up if (self._phase_frames % 16) < 4 else IDLE
                    return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=act, reason=f"harbor_depart: cursor {state.menu_cursor_pos}->0"))
                self._cast_off = CastOffTask()
                self._cast_off.reset(world)
                self._phase = "cast_off"
                self._phase_frames = 0
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason="harbor_depart: cast off"))
            if self._phase_frames > 180:
                self._cast_off = CastOffTask()
                self._cast_off.reset(world)
                self._phase = "cast_off"
                self._phase_frames = 0
            return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason="harbor_depart: settle harbor menu"))

        assert self._cast_off is not None
        return self._cast_off.step(world)
