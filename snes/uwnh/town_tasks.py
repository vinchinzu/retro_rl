"""Task-protocol town navigation and building interaction tasks.

Provides frame-by-frame Task implementations (same protocol as sea_nav_tasks)
for town-level automation: walking to buildings, entering them, dismissing
dialogue, and exiting back to PORT_OVERVIEW.

These tasks can be composed with TaskSequencer to build full port visit plans,
or embedded inside higher-level mission tasks.

Protocol: each task implements:
  reset(world: WorldState) -> None
  step(world: WorldState) -> TaskResult
  can_start(world: WorldState) -> bool    (optional but good practice)
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from retro_harness.protocol import ActionResult, TaskResult, TaskStatus, WorldState
from .uwnh_screens import Screen, detect_screen
from .uwnh_state import UwnhState, read_state

from .nav_primitives import (
    DETOUR_SEQUENCES,
    IDLE,
    MOVE_DOWN,
    MOVE_LEFT,
    MOVE_RIGHT,
    MOVE_UP,
    PRESS_A,
    PRESS_B,
    choose_direction,
    get_position,
)
from retro_harness.controls import SNES_UP, SNES_DOWN, SNES_LEFT, SNES_RIGHT


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

DEFAULT_WALK_MAX_FRAMES = 800
DEFAULT_HOLD_FRAMES = 6
DEFAULT_SETTLE_FRAMES = 4
DEFAULT_STALL_THRESHOLD = 4       # consecutive hold+settle cycles with no progress
DEFAULT_STALL_DETOUR_CYCLES = 3   # hold+settle cycles to hold each detour direction
DEFAULT_WALK_TOLERANCE = 1        # Manhattan distance per axis

DEFAULT_DISMISS_MAX_FRAMES = 300
DEFAULT_DISMISS_PULSE_FRAMES = 8
DEFAULT_DISMISS_SETTLE_FRAMES = 30

DEFAULT_ENTER_APPROACH_FRAMES = 12  # UP presses to walk into the doorway
DEFAULT_ENTER_A_FRAMES = 8
DEFAULT_ENTER_SETTLE_FRAMES = 80

DEFAULT_EXIT_MAX_FRAMES = 300
DEFAULT_EXIT_PULSE_FRAMES = 8
DEFAULT_EXIT_SETTLE_FRAMES = 30


# ---------------------------------------------------------------------------
# WalkToTask
# ---------------------------------------------------------------------------


class WalkToTask:
    """Walk the town character to (target_x, target_y) using RAM position feedback.

    Mirrors the logic of town_nav.walk_to() but expressed as a frame-by-frame
    Task so it can be composed with TaskSequencer.

    The move cycle is: hold direction for hold_frames → idle for settle_frames →
    check position → repeat.  On stall, a detour direction is tried for
    stall_detour_cycles cycles before resuming the primary direction.

    SUCCESS: position within tolerance of target.
    FAILURE: max_frames elapsed without reaching the target.
    """

    def __init__(
        self,
        target_x: int,
        target_y: int,
        *,
        tolerance: int = DEFAULT_WALK_TOLERANCE,
        max_frames: int = DEFAULT_WALK_MAX_FRAMES,
        hold_frames: int = DEFAULT_HOLD_FRAMES,
        settle_frames: int = DEFAULT_SETTLE_FRAMES,
        stall_threshold: int = DEFAULT_STALL_THRESHOLD,
        stall_detour_cycles: int = DEFAULT_STALL_DETOUR_CYCLES,
        success_screens: frozenset[Screen] = frozenset({Screen.PORT_OVERVIEW, Screen.UNKNOWN}),
        exit_screens: frozenset[Screen] = frozenset({
            Screen.DIALOGUE, Screen.MARKET_MENU, Screen.HARBOR_MENU,
            Screen.BAR_MENU, Screen.BANK_MENU, Screen.GUILD_MENU,
            Screen.INN_MENU, Screen.ITEM_SHOP_MENU, Screen.CHURCH_MENU,
            Screen.PALACE_MENU, Screen.SHIPYARD_MENU, Screen.SUBMENU,
        }),
        name: str = "walk_to",
    ) -> None:
        self.target_x = target_x
        self.target_y = target_y
        self.tolerance = tolerance
        self.max_frames = max_frames
        self.hold_frames = hold_frames
        self.settle_frames = settle_frames
        self.stall_threshold = stall_threshold
        self.stall_detour_cycles = stall_detour_cycles
        self.success_screens = success_screens
        self.exit_screens = exit_screens
        self.name = f"{name}({target_x},{target_y})"

        # Internal state — reset() initialises these
        self._total_frames = 0
        self._phase = "move"     # "move" | "settle"
        self._phase_frames_left = hold_frames
        self._current_action: np.ndarray = IDLE
        self._last_pos: tuple[int, int] | None = None
        self._stall_count = 0
        self._detour_idx = 0
        self._detour_cycles_left = 0
        self._primary_button: int | None = None

    def reset(self, world: WorldState) -> None:
        self._total_frames = 0
        self._phase = "move"
        self._phase_frames_left = self.hold_frames
        self._current_action = IDLE
        state = read_state(world.ram)
        self._last_pos = get_position(state)
        self._stall_count = 0
        self._detour_idx = 0
        self._detour_cycles_left = 0
        self._primary_button = None
        # Choose initial direction
        dx = self.target_x - self._last_pos[0]
        dy = self.target_y - self._last_pos[1]
        self._current_action = choose_direction(dx, dy)
        self._primary_button = self._dominant_button(self._current_action)

    def can_start(self, world: WorldState) -> bool:
        state = read_state(world.ram)
        return detect_screen(state) in (Screen.PORT_OVERVIEW, Screen.UNKNOWN)

    def step(self, world: WorldState) -> TaskResult:
        state = read_state(world.ram)
        screen = detect_screen(state)

        # If we've entered a building / hit dialogue, treat as success so the
        # sequencer can hand off to the next task (EnterBuildingTask or similar).
        if screen in self.exit_screens:
            return TaskResult(
                status=TaskStatus.SUCCESS,
                action=ActionResult(action=IDLE, reason=f"{self.name}: screen={screen}, handed off"),
            )

        self._total_frames += 1
        if self._total_frames > self.max_frames:
            return TaskResult(
                status=TaskStatus.FAILURE,
                reason=f"{self.name}: timeout after {self._total_frames} frames",
            )

        x, y = get_position(state)
        dx = self.target_x - x
        dy = self.target_y - y

        # Arrival check (done at start of settle phase after position update)
        if abs(dx) <= self.tolerance and abs(dy) <= self.tolerance:
            return TaskResult(
                status=TaskStatus.SUCCESS,
                action=ActionResult(action=IDLE, reason=f"{self.name}: arrived at ({x},{y})"),
            )

        # Move phase: hold current direction
        if self._phase == "move":
            action = self._current_action
            self._phase_frames_left -= 1
            if self._phase_frames_left <= 0:
                self._phase = "settle"
                self._phase_frames_left = self.settle_frames
            return TaskResult(
                status=TaskStatus.RUNNING,
                action=ActionResult(action=action, reason=f"{self.name}: move to ({self.target_x},{self.target_y})"),
            )

        # Settle phase: idle, check position on last settle frame
        if self._phase == "settle":
            self._phase_frames_left -= 1
            if self._phase_frames_left <= 0:
                # Check progress
                new_pos = get_position(state)
                if new_pos == self._last_pos:
                    self._stall_count += 1
                else:
                    self._stall_count = 0
                    self._detour_cycles_left = 0
                    self._detour_idx = 0
                self._last_pos = new_pos

                # Choose next action
                if self._stall_count >= self.stall_threshold:
                    # Pick a detour direction
                    options = DETOUR_SEQUENCES.get(self._primary_button, [MOVE_UP, MOVE_DOWN])
                    self._current_action = options[self._detour_idx % len(options)]
                    self._detour_cycles_left += 1
                    if self._detour_cycles_left >= self.stall_detour_cycles:
                        self._detour_idx += 1
                        self._detour_cycles_left = 0
                        if self._detour_idx % len(options) == 0:
                            self._stall_count = 0
                else:
                    ndx = self.target_x - new_pos[0]
                    ndy = self.target_y - new_pos[1]
                    self._current_action = choose_direction(ndx, ndy)
                    self._primary_button = self._dominant_button(self._current_action)

                self._phase = "move"
                self._phase_frames_left = self.hold_frames

            return TaskResult(
                status=TaskStatus.RUNNING,
                action=ActionResult(action=IDLE, reason=f"{self.name}: settle"),
            )

        return TaskResult(status=TaskStatus.FAILURE, reason=f"{self.name}: bad phase {self._phase!r}")

    @staticmethod
    def _dominant_button(action: np.ndarray) -> int | None:
        for btn in (SNES_UP, SNES_DOWN, SNES_LEFT, SNES_RIGHT):
            if action[btn]:
                return btn
        return None


# ---------------------------------------------------------------------------
# DismissDialogueTask
# ---------------------------------------------------------------------------


class DismissDialogueTask:
    """Pulse A until the screen leaves DIALOGUE (or reaches a target screen).

    SUCCESS: screen matches target_screen (or any non-DIALOGUE screen if
             target_screen is None).
    FAILURE: timeout reached.
    """

    name = "dismiss_dialogue"

    def __init__(
        self,
        target_screen: Screen | None = None,
        *,
        pulse_frames: int = DEFAULT_DISMISS_PULSE_FRAMES,
        settle_frames: int = DEFAULT_DISMISS_SETTLE_FRAMES,
        max_frames: int = DEFAULT_DISMISS_MAX_FRAMES,
    ) -> None:
        self.target_screen = target_screen
        self.pulse_frames = pulse_frames
        self.settle_frames = settle_frames
        self.max_frames = max_frames
        self._total = 0
        self._phase = "pulse"
        self._phase_left = pulse_frames

    def reset(self, world: WorldState) -> None:
        del world
        self._total = 0
        self._phase = "pulse"
        self._phase_left = self.pulse_frames

    def can_start(self, world: WorldState) -> bool:
        state = read_state(world.ram)
        return detect_screen(state) == Screen.DIALOGUE

    def step(self, world: WorldState) -> TaskResult:
        state = read_state(world.ram)
        screen = detect_screen(state)

        # Check success
        if self.target_screen is not None:
            if screen == self.target_screen:
                return TaskResult(status=TaskStatus.SUCCESS)
        elif screen != Screen.DIALOGUE:
            return TaskResult(status=TaskStatus.SUCCESS)

        self._total += 1
        if self._total > self.max_frames:
            return TaskResult(status=TaskStatus.FAILURE, reason="dismiss_dialogue: timeout")

        if self._phase == "pulse":
            self._phase_left -= 1
            if self._phase_left <= 0:
                self._phase = "settle"
                self._phase_left = self.settle_frames
            return TaskResult(
                status=TaskStatus.RUNNING,
                action=ActionResult(action=PRESS_A, reason="dismiss_dialogue: A"),
            )

        # settle
        self._phase_left -= 1
        if self._phase_left <= 0:
            self._phase = "pulse"
            self._phase_left = self.pulse_frames
        return TaskResult(
            status=TaskStatus.RUNNING,
            action=ActionResult(action=IDLE, reason="dismiss_dialogue: settle"),
        )


# ---------------------------------------------------------------------------
# EnterBuildingTask
# ---------------------------------------------------------------------------


class EnterBuildingTask:
    """Press UP + A to enter a building doorway and wait for the interior screen.

    Assumes the character is already adjacent to the door.  If
    success_screen is provided the task waits until that screen appears;
    otherwise any non-PORT_OVERVIEW, non-UNKNOWN screen triggers success.

    SUCCESS: desired interior screen reached.
    FAILURE: timeout reached still on PORT_OVERVIEW/UNKNOWN.
    """

    def __init__(
        self,
        success_screen: Screen | None = None,
        *,
        approach_frames: int = DEFAULT_ENTER_APPROACH_FRAMES,
        a_frames: int = DEFAULT_ENTER_A_FRAMES,
        settle_frames: int = DEFAULT_ENTER_SETTLE_FRAMES,
        max_frames: int = 400,
        name: str = "enter_building",
    ) -> None:
        self.success_screen = success_screen
        self.approach_frames = approach_frames
        self.a_frames = a_frames
        self.settle_frames = settle_frames
        self.max_frames = max_frames
        self.name = name
        self._total = 0
        self._phase = "approach"
        self._phase_left = approach_frames

    def reset(self, world: WorldState) -> None:
        del world
        self._total = 0
        self._phase = "approach"
        self._phase_left = self.approach_frames

    def can_start(self, world: WorldState) -> bool:
        state = read_state(world.ram)
        return detect_screen(state) in (Screen.PORT_OVERVIEW, Screen.UNKNOWN)

    def step(self, world: WorldState) -> TaskResult:
        state = read_state(world.ram)
        screen = detect_screen(state)

        # Check success — DIALOGUE counts as success so DismissDialogueTask
        # can take over and handle any greeting before the real interior screen.
        if screen == Screen.DIALOGUE:
            return TaskResult(status=TaskStatus.SUCCESS)
        if self.success_screen is not None:
            if screen == self.success_screen:
                return TaskResult(status=TaskStatus.SUCCESS)
        elif screen not in (Screen.PORT_OVERVIEW, Screen.UNKNOWN):
            return TaskResult(status=TaskStatus.SUCCESS)

        self._total += 1
        if self._total > self.max_frames:
            return TaskResult(
                status=TaskStatus.FAILURE,
                reason=f"{self.name}: timeout — still on {screen}",
            )

        if self._phase == "approach":
            self._phase_left -= 1
            if self._phase_left <= 0:
                self._phase = "press_a"
                self._phase_left = self.a_frames
            return TaskResult(
                status=TaskStatus.RUNNING,
                action=ActionResult(action=MOVE_UP, reason=f"{self.name}: approach UP"),
            )

        if self._phase == "press_a":
            self._phase_left -= 1
            if self._phase_left <= 0:
                self._phase = "settle"
                self._phase_left = self.settle_frames
            return TaskResult(
                status=TaskStatus.RUNNING,
                action=ActionResult(action=PRESS_A, reason=f"{self.name}: press A"),
            )

        # settle
        self._phase_left -= 1
        if self._phase_left <= 0:
            # Retry approach if not yet inside
            self._phase = "approach"
            self._phase_left = self.approach_frames
        return TaskResult(
            status=TaskStatus.RUNNING,
            action=ActionResult(action=IDLE, reason=f"{self.name}: settle"),
        )


# ---------------------------------------------------------------------------
# ExitToTownTask
# ---------------------------------------------------------------------------


class ExitToTownTask:
    """Pulse B until back on PORT_OVERVIEW.

    SUCCESS: PORT_OVERVIEW reached.
    FAILURE: timeout.
    """

    name = "exit_to_town"

    def __init__(
        self,
        *,
        pulse_frames: int = DEFAULT_EXIT_PULSE_FRAMES,
        settle_frames: int = DEFAULT_EXIT_SETTLE_FRAMES,
        max_frames: int = DEFAULT_EXIT_MAX_FRAMES,
    ) -> None:
        self.pulse_frames = pulse_frames
        self.settle_frames = settle_frames
        self.max_frames = max_frames
        self._total = 0
        self._phase = "pulse"
        self._phase_left = pulse_frames

    def reset(self, world: WorldState) -> None:
        del world
        self._total = 0
        self._phase = "pulse"
        self._phase_left = self.pulse_frames

    def can_start(self, world: WorldState) -> bool:
        del world
        return True

    def step(self, world: WorldState) -> TaskResult:
        state = read_state(world.ram)
        screen = detect_screen(state)

        if screen in (Screen.PORT_OVERVIEW, Screen.UNKNOWN):
            return TaskResult(status=TaskStatus.SUCCESS)

        self._total += 1
        if self._total > self.max_frames:
            return TaskResult(
                status=TaskStatus.FAILURE,
                reason=f"exit_to_town: timeout — still on {screen}",
            )

        if self._phase == "pulse":
            self._phase_left -= 1
            if self._phase_left <= 0:
                self._phase = "settle"
                self._phase_left = self.settle_frames
            return TaskResult(
                status=TaskStatus.RUNNING,
                action=ActionResult(action=PRESS_B, reason="exit_to_town: B"),
            )

        self._phase_left -= 1
        if self._phase_left <= 0:
            self._phase = "pulse"
            self._phase_left = self.pulse_frames
        return TaskResult(
            status=TaskStatus.RUNNING,
            action=ActionResult(action=IDLE, reason="exit_to_town: settle"),
        )


# ---------------------------------------------------------------------------
# VisitBuildingTask
# ---------------------------------------------------------------------------


class VisitBuildingTask:
    """Walk to a named building, enter it, and optionally run an interior task.

    Sequences:
      WalkToTask(door_x, door_y)
      → EnterBuildingTask(success_screen)
      → [optional interior_task]
      → ExitToTownTask  (if exit_after=True)

    The door coordinates come from port_actions.BUILDING_COORDS keyed by
    port_rom_index.  You can override with explicit door_x / door_y.

    SUCCESS: interior task (if any) completes, or we've reached interior screen
             (and optionally exited back to PORT_OVERVIEW).
    FAILURE: any sub-task fails or building not found for port.
    """

    def __init__(
        self,
        building: str,
        port_index: int | None = None,
        *,
        door_x: int | None = None,
        door_y: int | None = None,
        success_screen: Screen | None = None,
        interior_task: object | None = None,
        exit_after: bool = True,
        name: str | None = None,
    ) -> None:
        self.building = building
        self.port_index = port_index
        self.door_x = door_x
        self.door_y = door_y
        self.success_screen = success_screen
        self.interior_task = interior_task
        self.exit_after = exit_after
        self.name = name or f"visit_{building}"
        self._sequencer: object | None = None

    def reset(self, world: WorldState) -> None:
        from retro_harness.bot_runner import TaskSequencer
        from .port_actions import BUILDING_COORDS

        # Resolve door coords
        dx, dy = self.door_x, self.door_y
        if dx is None or dy is None:
            # Try to get from state
            if self.port_index is not None:
                coords = BUILDING_COORDS.get(self.port_index, {}).get(self.building)
            else:
                state = read_state(world.ram)
                idx = state.port_rom_index
                coords = BUILDING_COORDS.get(idx, {}).get(self.building) if idx is not None else None
            if coords:
                dx, dy = coords
            else:
                # Record failure; step() will return FAILURE immediately
                self._sequencer = None
                self._resolve_error = (
                    f"{self.name}: no coords for building={self.building!r} "
                    f"port_index={self.port_index}"
                )
                return

        self._resolve_error: str | None = None
        tasks: list[object] = [
            WalkToTask(dx, dy, name=f"walk_to_{self.building}"),
            EnterBuildingTask(self.success_screen, name=f"enter_{self.building}"),
            # Dismiss any greeting dialogue before handing off to the interior task.
            # target_screen=None means "succeed on any non-DIALOGUE screen".
            DismissDialogueTask(target_screen=None),
        ]
        if self.interior_task is not None:
            tasks.append(self.interior_task)
        if self.exit_after:
            tasks.append(ExitToTownTask())

        from retro_harness.bot_runner import TaskSequencer
        self._sequencer = TaskSequencer(tasks)
        self._sequencer.reset(world)

    def can_start(self, world: WorldState) -> bool:
        state = read_state(world.ram)
        return detect_screen(state) in (Screen.PORT_OVERVIEW, Screen.UNKNOWN)

    def step(self, world: WorldState) -> TaskResult:
        if self._sequencer is None:
            return TaskResult(
                status=TaskStatus.FAILURE,
                reason=getattr(self, "_resolve_error", f"{self.name}: not initialized"),
            )
        return self._sequencer.step(world)


# ---------------------------------------------------------------------------
# Universal WRAM-tilemap tasks (true town_x/town_y + indoor clerk walking)
# ---------------------------------------------------------------------------


class TilemapWalkTask:
    """Walk to a building door or (x, y) tile using the live 32x32 WRAM tilemap.

    Unlike legacy ``WalkToTask`` (which used camera_x / screen_y), this uses
    true ``(town_x, town_y)`` coordinates and live BFS over ``0x0E6A7`` with
    NPC avoidance and dynamic obstacle discovery.
    """

    def __init__(
        self,
        building: str | None = None,
        target_xy: tuple[int, int] | None = None,
        *,
        max_frames: int = 1200,
        stall_frames: int = 24,
        name: str | None = None,
    ) -> None:
        if building is None and target_xy is None:
            raise ValueError("TilemapWalkTask requires either building or target_xy")
        self.building = building
        self.target_xy = target_xy
        self.max_frames = max_frames
        self.stall_frames = stall_frames
        self.name = name or f"tilemap_walk({building or target_xy})"
        self._goal: tuple[int, int] | None = target_xy
        self._frames = 0
        self._last_pos: tuple[int, int] | None = None
        self._same_pos_frames = 0
        self._attempted_tile: tuple[int, int] | None = None
        self._blocked_extra: set[tuple[int, int]] = set()
        self._error: str | None = None

    def reset(self, world: WorldState) -> None:
        from .town_nav import resolve_building_door

        self._frames = 0
        self._same_pos_frames = 0
        self._attempted_tile = None
        self._blocked_extra = set()
        self._error = None
        state = read_state(world.ram)
        self._last_pos = (state.town_x or 0, state.town_y or 0)
        if self.target_xy is not None:
            self._goal = self.target_xy
        elif self.building is not None:
            self._goal = resolve_building_door(world.ram, self.building)
            if self._goal is None:
                self._error = f"{self.name}: building {self.building!r} not found in town tilemap"

    def can_start(self, world: WorldState) -> bool:
        from .uwnh_screens import is_controllable_town

        return is_controllable_town(read_state(world.ram))

    def step(self, world: WorldState) -> TaskResult:
        from .town_nav import find_town_path

        if self._error is not None or self._goal is None:
            return TaskResult(status=TaskStatus.FAILURE, reason=self._error or f"{self.name}: no goal")

        state = read_state(world.ram)
        pos = (state.town_x or 0, state.town_y or 0)
        if pos == self._goal:
            return TaskResult(
                status=TaskStatus.SUCCESS,
                action=ActionResult(action=IDLE, reason=f"{self.name}: arrived at {pos}"),
            )

        self._frames += 1
        if self._frames > self.max_frames:
            return TaskResult(
                status=TaskStatus.FAILURE,
                reason=f"{self.name}: timeout at {pos} -> {self._goal}",
            )

        if pos == self._last_pos:
            self._same_pos_frames += 1
            if self._same_pos_frames >= self.stall_frames:
                if self._attempted_tile is not None and self._attempted_tile != self._goal:
                    self._blocked_extra.add(self._attempted_tile)
                self._same_pos_frames = 0
        else:
            self._last_pos = pos
            self._same_pos_frames = 0

        path = find_town_path(
            world.ram,
            pos,
            self._goal,
            blocked_extra=frozenset(self._blocked_extra),
            avoid_npcs=True,
        )
        if path is None or len(path) < 2:
            # Clear temporary dynamic blocks (e.g. an NPC moved away) and retry once.
            if self._blocked_extra:
                self._blocked_extra.clear()
                path = find_town_path(world.ram, pos, self._goal, avoid_npcs=False)
            if path is None or len(path) < 2:
                return TaskResult(
                    status=TaskStatus.FAILURE,
                    reason=f"{self.name}: no path from {pos} to {self._goal}",
                )

        nxt = path[1]
        self._attempted_tile = nxt
        dx, dy = nxt[0] - pos[0], nxt[1] - pos[1]
        if dx > 0:
            act = MOVE_RIGHT
        elif dx < 0:
            act = MOVE_LEFT
        elif dy > 0:
            act = MOVE_DOWN
        else:
            act = MOVE_UP
        return TaskResult(
            status=TaskStatus.RUNNING,
            action=ActionResult(action=act, reason=f"{self.name}: {pos}->{nxt} (goal {self._goal})"),
        )


class EnterAndTalkToClerkTask:
    """Step UP into a building door, walk to ``npcs[0]`` at ``(cx, cy+2)``, and open its menu.

    Works port-agnostically across Harbor, Market, Shipyard, Bar, Inn, Bank,
    Guild, and Item Shop. Also handles greeting/tutorial dialogue cleanly.
    """

    _FACILITY_SCREENS = frozenset({
        Screen.HARBOR_MENU,
        Screen.MARKET_MENU,
        Screen.BAR_MENU,
        Screen.BANK_MENU,
        Screen.GUILD_MENU,
        Screen.INN_MENU,
        Screen.SHIPYARD_MENU,
        Screen.ITEM_SHOP_MENU,
        Screen.CHURCH_MENU,
        Screen.PALACE_MENU,
        Screen.SUBMENU,
    })

    def __init__(
        self,
        *,
        target_screen: Screen | None = None,
        max_frames: int = 2400,
        name: str = "enter_and_talk",
    ) -> None:
        self.target_screen = target_screen
        self.max_frames = max_frames
        self.name = name
        self._frames = 0
        self._phase = "enter_door"  # enter_door -> wait_indoor -> walk_clerk -> talk
        self._phase_frames = 0

    def reset(self, world: WorldState) -> None:
        del world
        self._frames = 0
        self._phase = "enter_door"
        self._phase_frames = 0

    def can_start(self, world: WorldState) -> bool:
        del world
        return True

    def _matches_target(self, state: UwnhState, screen: Screen) -> bool:
        # Never treat outdoor walking/fade (0x40) or indoor walking at the counter (0x3C)
        # as an already-open facility menu.
        if state.game_mode in (0x3C, 0x40):
            return False
        if self.target_screen is not None:
            return screen == self.target_screen
        if screen == Screen.SUBMENU and ((state.camera_x or 0) != 0 or (state.camera_y or 0) != 0):
            return False
        return screen in self._FACILITY_SCREENS

    def step(self, world: WorldState) -> TaskResult:
        state = read_state(world.ram)
        screen = detect_screen(state)
        self._frames += 1
        self._phase_frames += 1

        if self._frames > self.max_frames:
            return TaskResult(
                status=TaskStatus.FAILURE,
                reason=f"{self.name}: timeout in phase={self._phase} screen={screen}",
            )

        if self._phase != "enter_door" and self._matches_target(state, screen):
            return TaskResult(
                status=TaskStatus.SUCCESS,
                action=ActionResult(action=IDLE, reason=f"{self.name}: reached {screen}"),
            )

        if self._phase == "enter_door":
            if self._phase_frames <= 24:
                return TaskResult(
                    status=TaskStatus.RUNNING,
                    action=ActionResult(action=MOVE_UP, reason=f"{self.name}: step into door"),
                )
            self._phase = "wait_indoor"
            self._phase_frames = 0
            return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: fade in"))

        if self._phase == "wait_indoor":
            if screen == Screen.INDOOR_WALK:
                self._phase = "walk_clerk"
                self._phase_frames = 0
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: indoor"))
            if screen == Screen.DIALOGUE or (self._phase_frames > 160 and self._phase_frames % 16 < 4):
                act = PRESS_A if (self._phase_frames % 16 < 4) else IDLE
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=act, reason=f"{self.name}: clear entry dialog"))
            return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: wait fade"))

        if self._phase == "walk_clerk":
            if screen != Screen.INDOOR_WALK:
                self._phase = "talk"
                self._phase_frames = 0
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: left walk"))
            if not state.npcs:
                self._phase = "talk"
                self._phase_frames = 0
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=PRESS_A, reason=f"{self.name}: no npc, talk"))
            cx, cy, _ = state.npcs[0]
            tx, ty = cx, cy + 2
            px, py = state.screen_x or 0, state.screen_y or 0
            if (px, py) == (tx, ty):
                self._phase = "face_up"
                self._phase_frames = 0
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=MOVE_UP, reason=f"{self.name}: face clerk"))
            if tx > px:
                act = MOVE_RIGHT
            elif tx < px:
                act = MOVE_LEFT
            elif ty > py:
                act = MOVE_DOWN
            else:
                act = MOVE_UP
            return TaskResult(
                status=TaskStatus.RUNNING,
                action=ActionResult(action=act, reason=f"{self.name}: indoor ({px},{py})->({tx},{ty})"),
            )

        if self._phase == "face_up":
            if self._phase_frames <= 6:
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=MOVE_UP, reason=f"{self.name}: face up"))
            if self._phase_frames <= 12:
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: settle"))
            self._phase = "talk"
            self._phase_frames = 0
            return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=PRESS_A, reason=f"{self.name}: talk A"))

        # talk phase: pulse A cleanly through greeting/tutorial dialogue until facility menu opens
        act = PRESS_A if (self._phase_frames % 18 < 4) else IDLE
        return TaskResult(
            status=TaskStatus.RUNNING,
            action=ActionResult(action=act, reason=f"{self.name}: advance dialog ({screen})"),
        )


class ExitBuildingWalkTask:
    """Exit any facility menu with B pulses and walk DOWN out the door back to town."""

    name = "exit_building_walk"

    def __init__(self, *, max_frames: int = 900) -> None:
        self.max_frames = max_frames
        self._frames = 0
        self._last_indoor_pos: tuple[int, int] | None = None
        self._stall_frames = 0
        self._scan_dir = -1  # -1 = LEFT first, +1 = RIGHT
        self._horiz_steps = 0

    def reset(self, world: WorldState) -> None:
        del world
        self._frames = 0
        self._last_indoor_pos = None
        self._stall_frames = 0
        self._scan_dir = -1
        self._horiz_steps = 0

    def can_start(self, world: WorldState) -> bool:
        del world
        return True

    def step(self, world: WorldState) -> TaskResult:
        from .uwnh_screens import is_controllable_town

        state = read_state(world.ram)
        if is_controllable_town(state):
            return TaskResult(status=TaskStatus.SUCCESS, action=ActionResult(action=IDLE, reason="exit: back in town"))

        self._frames += 1
        if self._frames > self.max_frames:
            return TaskResult(
                status=TaskStatus.FAILURE,
                reason=f"exit_building_walk: timeout on {detect_screen(state)}",
            )

        screen = detect_screen(state)
        if screen == Screen.INDOOR_WALK or state.game_mode == 0x3C:
            pos = (state.screen_x or 0, state.screen_y or 0)
            if pos == self._last_indoor_pos:
                self._stall_frames += 1
            else:
                self._last_indoor_pos = pos
                self._stall_frames = 0
                # After stepping 1 tile sideways along the south wall, immediately probe DOWN for the doorway.
                if self._horiz_steps > 0:
                    self._horiz_steps = 0
                    return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=MOVE_DOWN, reason="exit: probe door DOWN"))
            # If walking DOWN hit the south wall off-center from the exit doorway,
            # scan along the south wall (LEFT first, then reverse to RIGHT on wall hit).
            if self._stall_frames >= 8:
                if self._horiz_steps >= 14:
                    self._scan_dir = -self._scan_dir
                    self._horiz_steps = 0
                    self._stall_frames = 0
                self._horiz_steps += 1
                act = MOVE_LEFT if self._scan_dir < 0 else MOVE_RIGHT
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=act, reason="exit: scan wall for door"))
            return TaskResult(
                status=TaskStatus.RUNNING,
                action=ActionResult(action=MOVE_DOWN, reason="exit: walk out door"),
            )
        self._stall_frames = 0
        self._horiz_steps = 0
        if screen == Screen.DIALOGUE:
            act = PRESS_A if (self._frames % 16 < 4) else IDLE
            return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=act, reason="exit: clear dialog"))
        act = PRESS_B if (self._frames % 20 < 4) else IDLE
        return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=act, reason=f"exit: B from {screen}"))
