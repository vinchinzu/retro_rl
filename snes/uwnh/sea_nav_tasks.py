"""Task classes for sea navigation.

This module contains the task implementations extracted from sea_navigation.py:
- ReplayMacroTask: Task wrapper around a fixed button macro
- CastOffTask: Leave port from a harbor menu after supplies are loaded
- WorldMapRouteTask: Pilot a planned world-map route toward a target port
- DockToDockRouteTask: Complete dock-to-dock automation
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import numpy as np

from retro_harness.bot_runner import TaskSequencer
from retro_harness.protocol import ActionResult, TaskResult, TaskStatus, WorldState
from .uwnh_screens import Screen, detect_screen
from .uwnh_state import UwnhState, read_state

from .sea_nav_utils import (
    choose_heading_for_target,
    estimate_environment_bias,
    has_at_sea_transition_signature,
    has_free_sailing_signature,
    plan_route_between_points,
    plan_route_between_ports,
    plan_route_to_world_xy,
    PortRoutePlan,
    SeaRouteSegment,
    _resolve_port,
    _rotate_heading,
)
from .harbor_entry import (
    build_auto_supply_tasks,
    get_dock_to_harbor_macro,
    is_dock_overview,
    is_harbor_departure_menu,
    is_harbor_menu,
    is_harbor_supply_prompt,
    HARBOR_BUY_SUPPLIES,
    HARBOR_TO_SUPPLY,
    MacroStep,
    DEFAULT_DEPARTURE_FOOD_MIN,
    DEFAULT_DEPARTURE_WATER_MIN,
)

if TYPE_CHECKING:
    from retro_harness.controls import action_from_snes_button_names


# Task default constants
DEFAULT_LOOKAHEAD_STEPS = 8
DEFAULT_APPROACH_RADIUS = 6
DEFAULT_CAST_OFF_CONFIRM_WAIT = 100
DEFAULT_CAST_OFF_PULSE_INTERVAL = 60
DEFAULT_CAST_OFF_PULSE_FRAMES = 8
DEFAULT_CAST_OFF_TIMEOUT = 2400
DEFAULT_DOCK_TIMEOUT = 1800
DEFAULT_ROUTE_TIMEOUT = 36000
DEFAULT_ROUTE_READY_TIMEOUT = 900
DEFAULT_ROUTE_READY_PULSE_INTERVAL = 60
DEFAULT_ROUTE_READY_PULSE_FRAMES = 8
DEFAULT_INFO_CHECK_INTERVAL = 300
DEFAULT_INFO_CHECK_HOLD_FRAMES = 8
DEFAULT_INFO_CHECK_SETTLE_FRAMES = 45
DEFAULT_LOW_SPEED_THRESHOLD = 20


# Helper functions (duplicated from sea_navigation.py for self-containment)
def _button_action(button_names: tuple[str, ...], *, action_size: int = 12) -> np.ndarray:
    from retro_harness.controls import action_from_snes_button_names
    return np.asarray(
        action_from_snes_button_names(button_names, action_size=action_size),
        dtype=np.int8,
    )


def _idle_action(*, action_size: int = 12) -> np.ndarray:
    return np.zeros(action_size, dtype=np.int8)


def _step_reason(label: str, button_names: tuple[str, ...], frames_left: int) -> str:
    joined = "+".join(button_names)
    return f"{label}: {joined} ({frames_left} frame(s) left)"


# =============================================================================
# Task Classes
# =============================================================================

class ReplayMacroTask:
    """Task wrapper around a fixed button macro."""

    def __init__(
        self,
        *,
        name: str,
        steps: tuple[MacroStep, ...],
        success_predicate: Callable[[UwnhState], bool] | None = None,
        action_size: int = 12,
    ) -> None:
        self.name = name
        self.steps = steps
        self.success_predicate = success_predicate
        self.action_size = action_size
        self._step_index = 0
        self._frames_left = steps[0][1] if steps else 0

    def reset(self, world: WorldState) -> None:
        del world
        self._step_index = 0
        self._frames_left = self.steps[0][1] if self.steps else 0

    def can_start(self, world: WorldState) -> bool:
        del world
        return True

    def step(self, world: WorldState) -> TaskResult:
        state = read_state(world.ram)
        if self.success_predicate is not None and self.success_predicate(state):
            return TaskResult(status=TaskStatus.SUCCESS)
        if self._step_index >= len(self.steps):
            if self.success_predicate is None or self.success_predicate(state):
                return TaskResult(status=TaskStatus.SUCCESS)
            return TaskResult(
                status=TaskStatus.FAILURE,
                reason=f"{self.name} finished but did not reach the expected branch",
            )

        button_names, _frames = self.steps[self._step_index]
        action = _button_action(button_names, action_size=self.action_size)
        self._frames_left -= 1
        if self._frames_left <= 0:
            self._step_index += 1
            if self._step_index < len(self.steps):
                self._frames_left = self.steps[self._step_index][1]

        return TaskResult(
            status=TaskStatus.RUNNING,
            action=ActionResult(
                action=action,
                reason=_step_reason(self.name, button_names, max(self._frames_left, 0)),
            ),
        )


class CastOffTask:
    """Leave port from a harbor menu after supplies are loaded."""

    name = "cast_off"

    def __init__(
        self,
        *,
        select_frames: int = DEFAULT_CAST_OFF_PULSE_FRAMES,
        confirm_wait_frames: int = DEFAULT_CAST_OFF_CONFIRM_WAIT,
        confirm_frames: int = DEFAULT_CAST_OFF_PULSE_FRAMES,
        dismiss_pulse_frames: int = DEFAULT_CAST_OFF_PULSE_FRAMES,
        dismiss_interval_frames: int = DEFAULT_CAST_OFF_PULSE_INTERVAL,
        timeout_frames: int = DEFAULT_CAST_OFF_TIMEOUT,
        action_size: int = 12,
    ) -> None:
        self.select_frames = select_frames
        self.confirm_wait_frames = confirm_wait_frames
        self.confirm_frames = confirm_frames
        self.dismiss_pulse_frames = dismiss_pulse_frames
        self.dismiss_interval_frames = dismiss_interval_frames
        self.timeout_frames = timeout_frames
        self.action_size = action_size
        self._phase = "select"
        self._phase_frame = 0
        self._total_frames = 0

    def reset(self, world: WorldState) -> None:
        del world
        self._phase = "select"
        self._phase_frame = 0
        self._total_frames = 0

    def can_start(self, world: WorldState) -> bool:
        state = read_state(world.ram)
        return detect_screen(state) in {Screen.HARBOR_MENU, Screen.DIALOGUE, Screen.UNKNOWN}

    def step(self, world: WorldState) -> TaskResult:
        state = read_state(world.ram)
        screen = detect_screen(state)
        if has_free_sailing_signature(state) or has_at_sea_transition_signature(state):
            return TaskResult(status=TaskStatus.SUCCESS)
        if self._total_frames >= self.timeout_frames:
            return TaskResult(status=TaskStatus.FAILURE, reason="Cast-off timed out")
        if (
            self._phase == "dismiss"
            and self._phase_frame >= self.dismiss_interval_frames
            and screen == Screen.HARBOR_MENU
        ):
            return TaskResult(
                status=TaskStatus.FAILURE,
                reason="Cast-off returned to the harbor menu instead of leaving port",
            )

        action = _idle_action(action_size=self.action_size)
        reason = "Cast-off idle"

        if self._phase == "select":
            action = _button_action(("A",), action_size=self.action_size)
            reason = "Select Sail"
            if self._phase_frame + 1 >= self.select_frames:
                self._phase = "wait_confirm"
                self._phase_frame = -1
        elif self._phase == "wait_confirm":
            reason = "Wait for cast-off confirmation prompt"
            if self._phase_frame + 1 >= self.confirm_wait_frames:
                self._phase = "confirm"
                self._phase_frame = -1
        elif self._phase == "confirm":
            action = _button_action(("A",), action_size=self.action_size)
            reason = "Confirm cast-off"
            if self._phase_frame + 1 >= self.confirm_frames:
                self._phase = "dismiss"
                self._phase_frame = -1
        else:
            pulse_frame = self._phase_frame % self.dismiss_interval_frames
            if pulse_frame < self.dismiss_pulse_frames:
                action = _button_action(("A",), action_size=self.action_size)
                reason = "Dismiss departure dialogue / cutscene"
            else:
                reason = "Wait through departure transition"

        self._phase_frame += 1
        self._total_frames += 1
        return TaskResult(
            status=TaskStatus.RUNNING,
            action=ActionResult(action=action, reason=reason),
        )


class WorldMapRouteTask:
    """Pilot a planned world-map route toward a target port."""

    name = "world_map_route"

    def __init__(
        self,
        target_port_ref: str,
        *,
        target_xy: tuple[int, int] | None = None,
        lookahead_steps: int = DEFAULT_LOOKAHEAD_STEPS,
        approach_radius: int = DEFAULT_APPROACH_RADIUS,
        route_timeout_frames: int = DEFAULT_ROUTE_TIMEOUT,
        dock_timeout_frames: int = DEFAULT_DOCK_TIMEOUT,
        info_check_interval: int = DEFAULT_INFO_CHECK_INTERVAL,
        action_size: int = 12,
        dock_on_arrival: bool = True,
        require_port_entry: bool = False,
        route_plan: PortRoutePlan | None = None,
    ) -> None:
        self.target_port_ref = target_port_ref
        self.explicit_target_xy = target_xy
        self.lookahead_steps = lookahead_steps
        self.approach_radius = approach_radius
        self.route_timeout_frames = route_timeout_frames
        self.dock_timeout_frames = dock_timeout_frames
        self.info_check_interval = info_check_interval
        self.action_size = action_size
        self.dock_on_arrival = dock_on_arrival
        self.require_port_entry = require_port_entry
        self._preset_plan = route_plan

        # Internal state
        self._plan: PortRoutePlan | None = None
        self._frames = 0
        self._segment_index = 0
        self._target_xy: tuple[int, int] | None = None
        self._route_complete = False
        self._wind_stalled_frames = 0
        self._unstick_frames = 0
        self._unstick_attempt = 0
        self._last_pos: tuple[int, int] | None = None
        self._info_check_phase = 0
        self._dock_frames = 0
        self._docking_latched = False
        self._wheel_frames = 0
        self._wheel_already_open = False
        self._anchor_ready = False
        self._flag_clicks = 0
        self._dock_stall_frames = 0
        self._dock_dir_retry = 0
        self._sea_wheel_stable = 0
        self._sea_dialog_stable = 0
        self._anchor_tried_xy: tuple[int, int] | None = None
        self._ready_frames = 0
        self._best_dist = float("inf")

    def reset(self, world: WorldState) -> None:
        state = read_state(world.ram)
        if self._preset_plan is not None:
            self._plan = self._preset_plan
        elif self.explicit_target_xy is not None:
            self._plan = plan_route_to_world_xy(
                (state.world_x or 0, state.world_y or 0),
                self.explicit_target_xy,
                target_name=self.target_port_ref,
            )
        else:
            self._plan = plan_route_between_points(
                (state.world_x or 0, state.world_y or 0),
                self.target_port_ref,
            )
        self._frames = 0
        self._segment_index = 0
        self._target_xy = self._plan.path[-1] if self._plan.path else None
        self._route_complete = False
        self._wind_stalled_frames = 0
        self._unstick_frames = 0
        self._unstick_attempt = 0
        self._last_pos = None
        self._last_heading: str | None = None
        self._info_check_phase = 0
        self._dock_frames = 0
        self._docking_latched = False
        self._wheel_frames = 0
        self._wheel_already_open = False
        self._anchor_ready = False
        self._flag_clicks = 0
        self._dock_stall_frames = 0
        self._dock_dir_retry = 0
        self._sea_wheel_stable = 0
        self._sea_dialog_stable = 0
        self._anchor_tried_xy: tuple[int, int] | None = None
        self._ready_frames = 0
        self._best_dist = float("inf")

    def can_start(self, world: WorldState) -> bool:
        state = read_state(world.ram)
        return (
            has_at_sea_transition_signature(state)
            or has_free_sailing_signature(state)
        )

    def step(self, world: WorldState) -> TaskResult:
        state = read_state(world.ram)
        self._frames += 1

        if state.world_x is None or state.world_y is None:
            return TaskResult(
                status=TaskStatus.FAILURE,
                reason="World position unknown",
            )

        # If we have already transitioned into a port (e.g. entering on approach),
        # hand off immediately to _attempt_dock to finish port entry / arrival dialogue.
        if self.require_port_entry and self.dock_on_arrival and state.port_rom_index not in (None, 255):
            return self._attempt_dock(state)

        # Detect the at-sea action wheel (Sail/Lookout/Battle/Anchor/Parley).
        # Require menu_flag_alt == 0x10 to enter so the daily date-rollover banner
        # (gm=0x50, mi=0x0f, ma=0x00) never false-matches, while tolerating transient
        # ma=0x00 flicker frames once the wheel is already open. Exclude port_id == 0x48
        # (auto-dock "Would you like to stop in <Port>?" Thumbs Up/Down prompt).
        wheel_base = (
            state.port_rom_index == 255
            and state.port_id != 0x48
            and state.menu_indicator in (0x0F, 0x10)
            and state.menu_depth in (0, 1)
            and state.game_mode in (0x50, 0x90, 0xF0)
        )
        wheel_sig = wheel_base and (state.menu_flag_alt == 0x10 or self._sea_wheel_stable > 0)
        self._sea_wheel_stable = (self._sea_wheel_stable + 1) if wheel_sig else 0
        sea_wheel_open = self._sea_wheel_stable >= 6

        # Clear at-sea story/event dialogues (e.g. Domingo stowaway on João's first
        # voyage, sightings, storms) ONLY after dialogue is stable for 8+ frames and
        # not a sea-wheel signature (pressing A during free sailing opens the wheel!).
        screen = detect_screen(state)
        true_sea_dialog = (screen == Screen.DIALOGUE) and (not wheel_sig)
        self._sea_dialog_stable = (self._sea_dialog_stable + 1) if true_sea_dialog else 0
        if self._sea_dialog_stable >= 8:
            self._info_check_phase = 0
            if self._wheel_frames >= 102 and state.port_id != 0x48:
                # Anchor attempt produced a non-port dialogue (e.g. "We can't land there."
                # while facing adjacent coastline): rotate approach heading next retry.
                self._dock_dir_retry += 1
            self._wheel_frames = 0
            self._wheel_already_open = False
            self._dock_stall_frames = 0
            act = (
                _button_action(("A",), action_size=self.action_size)
                if (self._sea_dialog_stable % 16 < 4)
                else _idle_action(action_size=self.action_size)
            )
            return TaskResult(
                status=TaskStatus.RUNNING,
                action=ActionResult(action=act, reason="Clear at-sea dialogue"),
            )

        # If the at-sea action wheel is open while sailing (not yet docking), close it
        # cleanly with B so helm works again.
        if (
            sea_wheel_open
            and self._info_check_phase == 0
            and not self._docking_latched
            and not (self._target_xy and self._at_target((state.world_x, state.world_y)))
        ):
            act = (
                _button_action(("B",), action_size=self.action_size)
                if (self._frames % 18 < 4)
                else _idle_action(action_size=self.action_size)
            )
            return TaskResult(
                status=TaskStatus.RUNNING,
                action=ActionResult(action=act, reason=f"Close at-sea wheel (mode={state.game_mode:#x})"),
            )

        current_xy = (state.world_x, state.world_y)
        at_target = self._docking_latched or (self._target_xy and self._at_target(current_xy))

        if at_target:
            if not self.dock_on_arrival:
                return TaskResult(status=TaskStatus.SUCCESS)
            self._docking_latched = True
            return self._attempt_dock(state)

        if self._frames >= self.route_timeout_frames:
            return TaskResult(status=TaskStatus.FAILURE, reason="Route timeout")

        # Check wind/coastline stall: sidestep around 1-px coastline mismatches, then re-plan.
        if self._last_pos is not None:
            if current_xy == self._last_pos or (state.flagship_speed is not None and state.flagship_speed < DEFAULT_LOW_SPEED_THRESHOLD):
                self._wind_stalled_frames += 1
            else:
                self._wind_stalled_frames = 0
                self._unstick_frames = 0
        if self._wind_stalled_frames >= 180:
            self._unstick_attempt += 1
            self._unstick_frames = 90
            self._wind_stalled_frames = 0
            if self._preset_plan is None and self._unstick_attempt % 2 == 0:
                try:
                    if self.explicit_target_xy is not None:
                        self._plan = plan_route_to_world_xy(
                            current_xy,
                            self.explicit_target_xy,
                            target_name=self.target_port_ref,
                        )
                    else:
                        self._plan = plan_route_between_points(current_xy, self.target_port_ref)
                    self._segment_index = 0
                    self._target_xy = self._plan.path[-1] if self._plan.path else self._target_xy
                    if self._target_xy and self._at_target(current_xy):
                        if not self.dock_on_arrival:
                            return TaskResult(status=TaskStatus.SUCCESS)
                        self._docking_latched = True
                        return self._attempt_dock(state)
                except ValueError:
                    pass
        self._last_pos = current_xy

        # Calculate heading toward next waypoint (with coastline-unstick rotation if stalled).
        waypoint_xy = self._pick_waypoint(current_xy)
        heading = choose_heading_for_target(current_xy, waypoint_xy)
        if heading is not None and self._unstick_frames > 0:
            offsets = (-1, 1, -2, 2, -3, 3, 4)
            heading = _rotate_heading(heading, offsets[(self._unstick_attempt - 1) % len(offsets)])
            self._unstick_frames -= 1

        if heading is None:
            if (
                self._target_xy is not None
                and abs(current_xy[0] - self._target_xy[0]) <= 1
                and abs(current_xy[1] - self._target_xy[1]) <= 1
            ):
                if not self.dock_on_arrival:
                    return TaskResult(status=TaskStatus.SUCCESS)
                self._docking_latched = True
                return self._attempt_dock(state)
            return TaskResult(
                status=TaskStatus.FAILURE,
                reason="No valid heading toward target",
            )

        self._last_heading = heading
        self._last_pos = current_xy
        action = _button_action(_DIRECTIONAL_BUTTONS[heading], action_size=self.action_size)
        reason = f"Sail toward {self.target_port_ref} ({heading})"

        # Check if we should sample navigation info
        check_len = DEFAULT_INFO_CHECK_HOLD_FRAMES + DEFAULT_INFO_CHECK_SETTLE_FRAMES
        frames_since_check = self._frames % self.info_check_interval

        if frames_since_check == 0 and self._frames > 0:
            self._info_check_phase = 1

        if self._info_check_phase == 0:
            return TaskResult(
                status=TaskStatus.RUNNING,
                action=ActionResult(action=action, reason=reason),
            )

        if self._info_check_phase <= DEFAULT_INFO_CHECK_HOLD_FRAMES:
            action = _button_action(("R",), action_size=self.action_size)
            reason = "R info-pane check: open navigation overlay (wind/speed)"
        else:
            action = _idle_action(action_size=self.action_size)
            reason = "R info-pane check: settle and sample navigation data"

        self._info_check_phase += 1
        if self._info_check_phase > check_len:
            self._info_check_phase = 0

        return TaskResult(
            status=TaskStatus.RUNNING,
            action=ActionResult(
                action=action,
                reason=reason,
                metrics={
                    "flagship_speed": state.flagship_speed,
                    "wind_direction": state.wind_direction,
                    "wind_force": state.wind_force,
                },
            ),
        )

    def _pick_waypoint(self, current_xy: tuple[int, int]) -> tuple[int, int]:
        """Pick the next waypoint to steer toward on the planned path.

        Finds the nearest path tile to the current position and advances from
        there, ensuring the ship corrects back to the planned water-safe path
        even when it drifts off-course.
        """
        if self._plan is None or not self._plan.path:
            return self._target_xy or current_xy
        path = self._plan.path

        # Find the closest path tile at or ahead of the current segment index.
        # Searching ahead only (not behind) avoids backtracking.
        best_idx = self._segment_index
        best_dist = abs(current_xy[0] - path[best_idx][0]) + abs(current_xy[1] - path[best_idx][1])
        search_end = min(self._segment_index + 20, len(path))
        for i in range(self._segment_index, search_end):
            d = abs(current_xy[0] - path[i][0]) + abs(current_xy[1] - path[i][1])
            if d < best_dist:
                best_dist = d
                best_idx = i

        # Update segment index to the closest tile found (never go backward)
        self._segment_index = max(self._segment_index, best_idx)

        # Steer toward the NEXT tile on the path (tight path-following)
        next_idx = min(self._segment_index + 1, len(path) - 1)
        return path[next_idx]

    def _at_target(self, current_xy: tuple[int, int]) -> bool:
        if self._target_xy is None:
            return False
        dx = abs(current_xy[0] - self._target_xy[0])
        dy = abs(current_xy[1] - self._target_xy[1])
        if self.require_port_entry:
            # Follow the A* water channel all the way to the exact final water tile,
            # or 1 tile away if touching the port icon already opened the sea wheel
            # or stalled against a 1-tile coastline/port boundary (e.g. Athens (323,368)).
            return (dx == 0 and dy == 0) or (
                dx <= 1
                and dy <= 1
                and (self._sea_wheel_stable >= 6 or self._wind_stalled_frames >= 60)
            )
        return dx <= self.approach_radius and dy <= self.approach_radius

    def _attempt_dock(self, state: UwnhState) -> TaskResult:
        self._dock_frames += 1
        screen = detect_screen(state)

        # Resolve target port metadata
        from .sea_nav_utils import _resolve_port
        try:
            _, target_port_index, target_px, target_py = _resolve_port(self.target_port_ref)
        except (KeyError, ValueError):
            target_port_index = None
            target_px = target_py = None

        # Hard success: port index changed or PORT_OVERVIEW on screen.
        # When require_port_entry is True, wait until the arrival fade/dialogue finishes
        # and the destination port's controllable town + 32x32 tilemap are loaded.
        from .uwnh_screens import is_controllable_town

        if self.require_port_entry:
            if (
                (target_port_index is None or state.port_rom_index == target_port_index)
                and is_controllable_town(state)
            ):
                return TaskResult(status=TaskStatus.SUCCESS)
            if target_port_index is not None and state.port_rom_index == target_port_index:
                # Port fade-in or arrival dialogue (e.g. "Welcome to Seville"): advance with A pulses.
                act = (
                    _button_action(("A",), action_size=self.action_size)
                    if (self._dock_frames % 16 < 4)
                    else _idle_action(action_size=self.action_size)
                )
                return TaskResult(
                    status=TaskStatus.RUNNING,
                    action=ActionResult(action=act, reason=f"Finish arrival into {self.target_port_ref}"),
                )
        else:
            if target_port_index is not None and state.port_rom_index == target_port_index:
                return TaskResult(status=TaskStatus.SUCCESS)
            if screen == Screen.PORT_OVERVIEW:
                return TaskResult(status=TaskStatus.SUCCESS)

        # Soft success (when require_port_entry is False): ship has stalled adjacent
        # to the port entrance for 60+ frames.
        if (
            not self.require_port_entry
            and state.world_x is not None
            and target_px is not None
            and self._dock_frames >= 60
        ):
            dist = abs(state.world_x - target_px) + abs(state.world_y - target_py)
            if dist <= 10 and self._last_pos == (state.world_x, state.world_y):
                return TaskResult(
                    status=TaskStatus.SUCCESS,
                    action=ActionResult(
                        action=_idle_action(action_size=self.action_size),
                        reason=f"Arrived near {self.target_port_ref} (dist={dist})",
                    ),
                )

        if self._dock_frames > self.dock_timeout_frames:
            return TaskResult(status=TaskStatus.FAILURE, reason="Dock timeout")

        # Auto-dock "Would you like to stop in <Port>?" prompt + Thumbs Up/Down confirm
        # (port_id==0x48, including its ~9-frame Thumbs Up box fade-in): NEVER touch the
        # D-pad (holding E/RIGHT shifts Thumbs Up -> Thumbs Down and declines docking!).
        auto_dock_confirm = (
            state.port_rom_index == 255
            and state.port_id == 0x48
            and state.game_mode != 0x1A
            and state.menu_indicator in (0x03, 0x09, 0x0B, 0x0D, 0x0F, 0x4C, 0x72)
        )
        # Port entry prompt (DIALOGUE / SUBMENU / auto-dock Thumbs Up): rising-edge A pulse
        if screen in (Screen.DIALOGUE, Screen.SUBMENU) or auto_dock_confirm:
            act = (
                _button_action(("A",), action_size=self.action_size)
                if (self._dock_frames % 16 < 4)
                else _idle_action(action_size=self.action_size)
            )
            return TaskResult(
                status=TaskStatus.RUNNING,
                action=ActionResult(
                    action=act,
                    reason=f"Confirm dock at {self.target_port_ref}",
                ),
            )

        # Still at sea: follow the water A* path to the final water tile, then steer
        # directly into the port icon. Only use the Anchor wheel when touching (dist <= 2).
        if state.world_x is not None:
            current_xy = (state.world_x, state.world_y)
            if self._last_pos == current_xy:
                self._dock_stall_frames += 1
            else:
                self._dock_stall_frames = 0
                self._dock_dir_retry = 0
            self._last_pos = current_xy
            target_goal = (target_px, target_py) if (target_px is not None and target_py is not None) else self._pick_waypoint(current_xy)
            if self.require_port_entry and target_px is not None and target_py is not None:
                dist = abs(current_xy[0] - target_px) + abs(current_xy[1] - target_py)
                cheb = max(abs(current_xy[0] - target_px), abs(current_xy[1] - target_py))
                # Trigger deterministic Anchor dock when either:
                #   (a) the sea wheel is detected open, OR
                #   (b) ship is genuinely stalled against the port for 90+ frames at cheb <= 2
                #       (crossing one open-water tile takes ~30-60 frames, so 90+ avoids
                #       firing mid-tile before touching the port icon).
                wheel_trigger = (
                    self._wheel_frames > 0
                    or self._sea_wheel_stable >= 6
                    or (cheb <= 2 and self._dock_stall_frames >= 90)
                )
                if wheel_trigger:
                    if cheb <= 2:
                        wf = self._wheel_frames
                        if wf == 0:
                            self._wheel_already_open = self._sea_wheel_stable >= 6
                        elif wf < 32 and self._sea_wheel_stable >= 6:
                            self._wheel_already_open = True
                        self._wheel_frames += 1
                        # Step 1 (wf 0..31): release D-pad for 32 frames so any auto-opening
                        # sea wheel finishes its ~25-frame animation and settles.
                        if wf < 32:
                            act = _idle_action(action_size=self.action_size)
                            reason = f"Release helm before Anchor at {self.target_port_ref}"
                        # Step 2 (wf 32..39): ONLY if wheel still isn't open after 32 idle frames, press A.
                        elif wf < 40:
                            if not self._wheel_already_open and self._sea_wheel_stable < 6:
                                act = _button_action(("A",), action_size=self.action_size)
                                reason = f"Open sea wheel at {self.target_port_ref}"
                            else:
                                act = _idle_action(action_size=self.action_size)
                                reason = f"Wheel already open at {self.target_port_ref}"
                        # Step 3 (wf 40..69): wait for wheel to settle open.
                        elif wf < 70:
                            act = _idle_action(action_size=self.action_size)
                            reason = f"Settle sea wheel at {self.target_port_ref}"
                        # Step 4 (wf 70..101): closed-loop steering onto Anchor (cursor==2)
                        # on the 5-icon '+' wheel (0=Sail, 1=Lookout/UP, 2=Anchor/RIGHT,
                        # 3=Parley/DOWN, 4=Battle/LEFT) — reaches Anchor in <=2 pulses from
                        # any starting icon (even if holding N/S/W opened on Lookout/Parley/Battle).
                        elif wf < 102:
                            cur = state.sea_wheel_cursor
                            in_pulse = (70 <= wf < 76) or (86 <= wf < 92)
                            if cur == 2 or not in_pulse:
                                act = _idle_action(action_size=self.action_size)
                                reason = f"Settle Anchor icon (cur={cur}) for {self.target_port_ref}"
                            elif cur == 1:
                                act = _button_action(("DOWN",), action_size=self.action_size)
                                reason = f"Center wheel from Lookout for {self.target_port_ref}"
                            elif cur == 3:
                                act = _button_action(("UP",), action_size=self.action_size)
                                reason = f"Center wheel from Parley for {self.target_port_ref}"
                            else:
                                act = _button_action(("RIGHT",), action_size=self.action_size)
                                reason = f"Select Anchor icon (cur={cur}) for {self.target_port_ref}"
                        # Step 5 (wf 102..109): press A ONLY if Anchor (2) was highlighted at wf==102.
                        # Never touch the D-pad once A is pressed (0x005D resets to 0 on confirm).
                        elif wf < 110:
                            if wf == 102:
                                self._anchor_ready = state.sea_wheel_cursor in (2, None)
                            if self._anchor_ready:
                                act = _button_action(("A",), action_size=self.action_size)
                                reason = f"Confirm Anchor dock at {self.target_port_ref}"
                            else:
                                act = _idle_action(action_size=self.action_size)
                                reason = f"Skip A (wheel cur={state.sea_wheel_cursor}) at {self.target_port_ref}"
                        # Step 6 (wf 110..131): wait for Red Landing Flag (gm=0x80/0x50/0xF0, mi=0x0F)
                        # or auto-dock confirm prompt to settle (~22 frames after Anchor A).
                        elif wf < 132:
                            act = _idle_action(action_size=self.action_size)
                            reason = f"Wait Red Flag / port prompt at {self.target_port_ref}"
                        else:
                            # Closed-loop Red Landing Flag steering using WRAM 0x13BD7 (8-slot
                            # clockwise ring: 0=NNW, 1=NNE, 2=ENE, 3=ESE, 4=SSE, 5=SSW, 6=WSW, 7=WNW).
                            # Computes exact shortest modular delta from the flag's live slot (which
                            # persists across Anchor attempts!) to the port's direction around the ship.
                            if wf == 132:
                                in_red_flag = (
                                    self._anchor_ready
                                    and state.port_rom_index == 255
                                    and state.port_id != 0x48
                                    and state.menu_indicator == 0x0F
                                    and state.game_mode in (0x50, 0x80, 0xF0)
                                )
                                if in_red_flag:
                                    slot_map = {
                                        "N": 0, "NE": 1, "E": 2, "SE": 4,
                                        "S": 5, "SW": 5, "W": 6, "NW": 7,
                                    }
                                    h = choose_heading_for_target(current_xy, target_goal) or "N"
                                    retry_adj = (0, 1, -1, 2, -2)[self._dock_dir_retry % 5]
                                    desired = (slot_map.get(h, 0) + retry_adj) % 8
                                    cur_slot = (state.sea_flag_slot or 0) % 8
                                    self._flag_clicks = ((desired - cur_slot + 4) % 8) - 4
                                else:
                                    self._flag_clicks = 0
                            aim_frames = abs(self._flag_clicks) * 20
                            aim_end = 132 + aim_frames
                            if wf < aim_end:
                                btn = "RIGHT" if self._flag_clicks > 0 else "LEFT"
                                if (wf - 132) % 20 < 6:
                                    act = _button_action((btn,), action_size=self.action_size)
                                    reason = f"Aim Red Flag ({btn}, delta={self._flag_clicks}) at {self.target_port_ref}"
                                else:
                                    act = _idle_action(action_size=self.action_size)
                                    reason = f"Settle Red Flag step at {self.target_port_ref}"
                            else:
                                wf_post = wf - aim_end
                                if wf_post < 12:
                                    act = _idle_action(action_size=self.action_size)
                                    reason = f"Settle Red Flag on {self.target_port_ref}"
                                elif wf_post < 20:
                                    act = _button_action(("A",), action_size=self.action_size)
                                    reason = f"Confirm Red Flag / thumbs-up at {self.target_port_ref}"
                                elif wf_post < 52:
                                    act = _idle_action(action_size=self.action_size)
                                    reason = f"Wait port entry at {self.target_port_ref}"
                                elif wf_post < 60:
                                    act = _button_action(("A",), action_size=self.action_size)
                                    reason = f"Confirm dock (2nd A) at {self.target_port_ref}"
                                elif wf_post < 94:
                                    act = _idle_action(action_size=self.action_size)
                                    reason = f"Wait port transition at {self.target_port_ref}"
                                elif wf_post < 100:
                                    act = _button_action(("B",), action_size=self.action_size)
                                    reason = f"Close wheel before retry at {current_xy}"
                                else:
                                    # Close wheel and rotate dock-approach heading so we face the actual port tile
                                    # (e.g. if Anchor said "We can't land there." while facing adjacent coastline).
                                    self._wheel_frames = 0
                                    self._wheel_already_open = False
                                    self._dock_stall_frames = 0
                                    self._dock_dir_retry += 1
                                    act = _idle_action(action_size=self.action_size)
                                    reason = f"Retry steer after Anchor at {current_xy}"
                        return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=act, reason=reason))
                    self._wheel_frames = 0
                    self._wheel_already_open = False
                    self._dock_stall_frames = 0
                    act = (
                        _button_action(("B",), action_size=self.action_size)
                        if (self._dock_frames % 18 < 4)
                        else _idle_action(action_size=self.action_size)
                    )
                    return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=act, reason=f"Close sea wheel (cheb={cheb})"))
                self._wheel_frames = 0
            waypoint = target_goal if self.require_port_entry else self._pick_waypoint(current_xy)
            heading = choose_heading_for_target(current_xy, waypoint)
            if heading is not None and self._dock_dir_retry > 0:
                retry_offsets = (-1, 1, -2, 2, 0)
                heading = _rotate_heading(heading, retry_offsets[(self._dock_dir_retry - 1) % len(retry_offsets)])
            if heading is not None:
                action = _button_action(_DIRECTIONAL_BUTTONS[heading], action_size=self.action_size)
                return TaskResult(
                    status=TaskStatus.RUNNING,
                    action=ActionResult(action=action, reason=f"Sailing into {self.target_port_ref} ({heading})"),
                )

        return TaskResult(
            status=TaskStatus.RUNNING,
            action=ActionResult(action=_idle_action(action_size=self.action_size), reason="Waiting for dock"),
        )


class DockToDockRouteTask:
    """Complete dock-to-dock automation: from source port dock to target port dock.
    
    This task orchestrates the entire journey:
    1. Pre-departure at source port (dock → harbor → supplies → cast off)
    2. Sailing via WorldMapRouteTask
    3. Arrival and docking at destination port
    
    The task auto-detects the current state and starts from the appropriate phase.
    """

    name = "dock_to_dock_route"

    def __init__(
        self,
        target_port_ref: str,
        source_port_ref: str | None = None,
        *,
        auto_buy_supplies: bool = True,
        food_min: int = DEFAULT_DEPARTURE_FOOD_MIN,
        water_min: int = DEFAULT_DEPARTURE_WATER_MIN,
        dock_on_arrival: bool = True,
        route_plan: PortRoutePlan | None = None,
        route_timeout_frames: int = DEFAULT_ROUTE_TIMEOUT,
        dock_timeout_frames: int = DEFAULT_DOCK_TIMEOUT,
        cast_off_timeout_frames: int = DEFAULT_CAST_OFF_TIMEOUT,
        action_size: int = 12,
    ) -> None:
        self.target_port_ref = target_port_ref
        self.source_port_ref = source_port_ref
        self.auto_buy_supplies = auto_buy_supplies
        self.food_min = food_min
        self.water_min = water_min
        self.dock_on_arrival = dock_on_arrival
        self._preset_plan = route_plan
        self.route_timeout_frames = route_timeout_frames
        self.dock_timeout_frames = dock_timeout_frames
        self.cast_off_timeout_frames = cast_off_timeout_frames
        self.action_size = action_size

        # Internal state
        self._phase: str = "init"
        self._subtask: object | None = None
        self._sequencer: TaskSequencer | None = None
        self._plan: PortRoutePlan | None = None
        self._total_frames = 0
        self._source_port_index: int | None = None
        self._target_port_index: int | None = None

        # Resolve target port index
        try:
            _, self._target_port_index, _, _ = _resolve_port(target_port_ref)
        except KeyError:
            self._target_port_index = None

    def reset(self, world: WorldState) -> None:
        state = read_state(world.ram)
        
        # Resolve source port if not already set
        if self.source_port_ref is not None:
            try:
                _, self._source_port_index, _, _ = _resolve_port(self.source_port_ref)
            except KeyError:
                self._source_port_index = None
        elif state.port_rom_index is not None and state.port_rom_index != 255:
            self._source_port_index = state.port_rom_index

        # Auto-detect starting phase
        self._detect_starting_phase(state)
        
        # Reset internals
        self._total_frames = 0
        if self._sequencer is not None:
            self._sequencer.reset(world)
        if self._subtask is not None:
            self._subtask.reset(world)

    def _detect_starting_phase(self, state: UwnhState) -> None:
        """Detect which phase we should start from based on current state."""
        # Check if we're already at the destination
        if (self._target_port_index is not None and 
            state.port_rom_index == self._target_port_index and
            detect_screen(state) == Screen.PORT_OVERVIEW):
            self._phase = "arrived"
            return

        # Check if we're already at sea (skip pre-departure)
        if has_free_sailing_signature(state) or has_at_sea_transition_signature(state):
            self._phase = "sailing"
            self._ensure_plan(state)
            return

        # Check if we're in a harbor menu (skip dock entry)
        if is_harbor_menu(state) or is_harbor_departure_menu(state):
            self._phase = "pre_departure"
            return

        # Check if we're at a supply prompt
        if is_harbor_supply_prompt(state):
            self._phase = "pre_departure"
            return

        # Default: start from dock entry
        if is_dock_overview(state, self._source_port_index) or detect_screen(state) == Screen.PORT_OVERVIEW:
            self._phase = "dock_entry"
            return

        # Unknown state - assume we're in dock entry phase
        self._phase = "dock_entry"

    def _ensure_plan(self, state: UwnhState) -> None:
        """Ensure we have a route plan computed."""
        if self._plan is not None:
            return
        if self._preset_plan is not None:
            self._plan = self._preset_plan
            return
        if state.world_x is None or state.world_y is None:
            return
        self._plan = plan_route_between_points(
            (state.world_x, state.world_y),
            self.target_port_ref,
        )

    def _build_pre_departure_sequencer(self, state: UwnhState) -> TaskSequencer | None:
        """Build a TaskSequencer for pre-departure steps."""
        tasks: list[object] = []

        # If we're at a harbor supply prompt, buy supplies and cast off
        if is_harbor_supply_prompt(state):
            if self.auto_buy_supplies and not self._has_minimum_supplies(state):
                tasks.append(
                    ReplayMacroTask(
                        name="harbor_buy_supplies",
                        steps=HARBOR_BUY_SUPPLIES,
                        success_predicate=lambda s: self._has_minimum_supplies(s),
                    )
                )
            tasks.append(CastOffTask(timeout_frames=self.cast_off_timeout_frames))
            return TaskSequencer(tasks) if tasks else None

        # If we're at harbor menu, enter supply menu, buy supplies, cast off
        if is_harbor_menu(state) or is_harbor_departure_menu(state):
            if self.auto_buy_supplies and not self._has_minimum_supplies(state):
                # Navigate to supply menu
                tasks.append(
                    ReplayMacroTask(
                        name="harbor_to_supply",
                        steps=HARBOR_TO_SUPPLY,
                        success_predicate=is_harbor_supply_prompt,
                    )
                )
                # Buy supplies
                tasks.append(
                    ReplayMacroTask(
                        name="harbor_buy_supplies",
                        steps=HARBOR_BUY_SUPPLIES,
                        success_predicate=lambda s: self._has_minimum_supplies(s),
                    )
                )
            tasks.append(CastOffTask(timeout_frames=self.cast_off_timeout_frames))
            return TaskSequencer(tasks) if tasks else None

        # We're at dock - need full sequence: dock → harbor → supplies → cast off
        if self.source_port_ref is not None:
            dock_macro = get_dock_to_harbor_macro(self.source_port_ref)
            tasks.append(
                ReplayMacroTask(
                    name="dock_to_harbor",
                    steps=dock_macro,
                    success_predicate=is_harbor_menu,
                )
            )
        
        if self.auto_buy_supplies:
            tasks.append(
                ReplayMacroTask(
                    name="harbor_to_supply",
                    steps=HARBOR_TO_SUPPLY,
                    success_predicate=is_harbor_supply_prompt,
                )
            )
            tasks.append(
                ReplayMacroTask(
                    name="harbor_buy_supplies",
                    steps=HARBOR_BUY_SUPPLIES,
                    success_predicate=lambda s: self._has_minimum_supplies(s),
                )
            )
        
        tasks.append(CastOffTask(timeout_frames=self.cast_off_timeout_frames))
        return TaskSequencer(tasks) if tasks else None

    def _has_minimum_supplies(self, state: UwnhState) -> bool:
        """Check if the ship has minimum required supplies for departure."""
        if state.supplies_food is None or state.supplies_water is None:
            return False
        return (
            state.supplies_food >= self.food_min
            and state.supplies_water >= self.water_min
        )

    def can_start(self, world: WorldState) -> bool:
        """Check if this task can start from the current state."""
        state = read_state(world.ram)
        # Can start from dock, harbor, or at-sea
        return (
            is_dock_overview(state)
            or is_harbor_menu(state)
            or is_harbor_departure_menu(state)
            or is_harbor_supply_prompt(state)
            or has_at_sea_transition_signature(state)
            or has_free_sailing_signature(state)
        )

    def step(self, world: WorldState) -> TaskResult:
        """Execute one step of the dock-to-dock task."""
        state = read_state(world.ram)
        self._total_frames += 1

        # Check for timeout
        if self._total_frames > self.route_timeout_frames + self.dock_timeout_frames + 1000:
            return TaskResult(
                status=TaskStatus.FAILURE,
                reason=f"Dock-to-dock route timed out after {self._total_frames} frames",
            )

        # Phase: Arrived
        if self._phase == "arrived":
            if self._target_port_index is not None and state.port_rom_index == self._target_port_index:
                if detect_screen(state) == Screen.PORT_OVERVIEW:
                    return TaskResult(status=TaskStatus.SUCCESS)
            # Check if we've arrived at target port
            if state.port_rom_index == self._target_port_index:
                if self.dock_on_arrival and detect_screen(state) != Screen.PORT_OVERVIEW:
                    return self._attempt_dock(state)
                return TaskResult(status=TaskStatus.SUCCESS)
            # Reset phase to continue
            self._phase = "sailing"

        # Phase: Dock Entry (dock → harbor)
        if self._phase == "dock_entry":
            if self._sequencer is None:
                self._sequencer = self._build_pre_departure_sequencer(state)
                if self._sequencer is None:
                    # Already past this phase
                    self._phase = "sailing"
                    return self.step(world)
                self._sequencer.reset(world)
            
            result = self._sequencer.step(world)
            if result.status is not None:
                if result.status == TaskStatus.SUCCESS:
                    self._phase = "sailing"
                    self._sequencer = None
                    return self.step(world)
                else:
                    return TaskResult(
                        status=TaskStatus.FAILURE,
                        reason=f"Pre-departure failed: {result.reason}",
                    )
            return result

        # Phase: Pre-departure (harbor → supplies → cast off)
        if self._phase == "pre_departure":
            if self._sequencer is None:
                self._sequencer = self._build_pre_departure_sequencer(state)
                if self._sequencer is None:
                    self._phase = "sailing"
                    return self.step(world)
                self._sequencer.reset(world)
            
            result = self._sequencer.step(world)
            if result.status is not None:
                if result.status == TaskStatus.SUCCESS:
                    self._phase = "sailing"
                    self._sequencer = None
                    return self.step(world)
                else:
                    return TaskResult(
                        status=TaskStatus.FAILURE,
                        reason=f"Pre-departure failed: {result.reason}",
                    )
            return result

        # Phase: Sailing
        if self._phase == "sailing":
            if self._subtask is None:
                self._ensure_plan(state)
                self._subtask = WorldMapRouteTask(
                    self.target_port_ref,
                    route_plan=self._plan,
                    dock_on_arrival=self.dock_on_arrival,
                    route_timeout_frames=self.route_timeout_frames,
                    dock_timeout_frames=self.dock_timeout_frames,
                    action_size=self.action_size,
                )
                self._subtask.reset(world)

            result = self._subtask.step(world)
            if result.status is not None:
                if result.status == TaskStatus.SUCCESS:
                    self._phase = "arrived"
                    return self.step(world)
                else:
                    return TaskResult(
                        status=TaskStatus.FAILURE,
                        reason=f"Sailing failed: {result.reason}",
                    )
            return result

        # Unknown phase
        return TaskResult(
            status=TaskStatus.FAILURE,
            reason=f"Unknown phase: {self._phase}",
        )

    def _attempt_dock(self, state: UwnhState) -> TaskResult:
        """Attempt to dock at the destination port."""
        # Simple docking: press A when near port
        if self._target_port_index is not None and state.port_rom_index == self._target_port_index:
            return TaskResult(
                status=TaskStatus.RUNNING,
                action=ActionResult(
                    action=_button_action(("A",), action_size=self.action_size),
                    reason=f"Attempting to dock at {self.target_port_ref}",
                ),
            )
        return TaskResult(status=TaskStatus.SUCCESS)


def build_autoplay_task(
    start_state,
    target_port_ref: str | None = None,
    dock_on_arrival: bool = True,
):
    """Build an autoplay task based on the starting state.
    
    This factory function creates the appropriate task or task sequence
    depending on where the player currently is (dock, harbor, at sea).
    
    Args:
        start_state: Current UwnhState from RAM
        target_port_ref: Optional target port name to sail to
        dock_on_arrival: Whether to attempt docking when arriving at target
        
    Returns:
        A task object (typically TaskSequencer, WorldMapRouteTask, or similar)
        
    Raises:
        ValueError: If the starting state is not supported for autoplay
    """
    from retro_harness.bot_runner import TaskSequencer
    from .sea_nav_utils import has_free_sailing_signature, has_at_sea_transition_signature
    from .harbor_entry import (
        is_harbor_supply_prompt,
        is_harbor_menu,
        is_harbor_departure_menu,
        is_dock_overview,
        build_auto_supply_tasks,
        _get_port_name_from_index,
    )
    
    tasks = []
    
    # Check if we're already at sea
    if has_free_sailing_signature(start_state) or has_at_sea_transition_signature(start_state):
        if target_port_ref is not None:
            tasks.append(
                WorldMapRouteTask(
                    target_port_ref,
                    dock_on_arrival=dock_on_arrival,
                )
            )
            return TaskSequencer(tasks)
        return TaskSequencer(tasks)  # Empty sequencer for at-sea with no target
    
    def _make_macro_task(name, steps, predicate):
        return ReplayMacroTask(name=name, steps=steps, success_predicate=predicate)

    # Check if we're at a harbor supply prompt
    if is_harbor_supply_prompt(start_state):
        port_name = None
        if start_state.port_rom_index is not None and start_state.port_rom_index != 255:
            port_name = _get_port_name_from_index(start_state.port_rom_index)
        tasks.extend(build_auto_supply_tasks(
            start_state, port_ref=port_name, task_builder=_make_macro_task
        ))
        tasks.append(CastOffTask())
        if target_port_ref is not None:
            tasks.append(WorldMapRouteTask(target_port_ref, dock_on_arrival=dock_on_arrival))
        return TaskSequencer(tasks)

    # Check if we're at a harbor menu
    if is_harbor_menu(start_state) or is_harbor_departure_menu(start_state):
        # Get port name for supply tasks
        port_name = None
        if start_state.port_rom_index is not None and start_state.port_rom_index != 255:
            port_name = _get_port_name_from_index(start_state.port_rom_index)

        if port_name:
            tasks.extend(build_auto_supply_tasks(
                start_state, port_ref=port_name, task_builder=_make_macro_task
            ))
        tasks.append(CastOffTask())
        if target_port_ref is not None:
            tasks.append(
                WorldMapRouteTask(
                    target_port_ref,
                    dock_on_arrival=dock_on_arrival,
                )
            )
        return TaskSequencer(tasks)

    # Check if we're at a dock
    if is_dock_overview(start_state):
        # Full sequence: dock → harbor → supplies → cast off → sail
        port_name = None
        if start_state.port_rom_index is not None and start_state.port_rom_index != 255:
            port_name = _get_port_name_from_index(start_state.port_rom_index)

        if port_name:
            # Need dock-to-harbor macro first
            from .harbor_entry import get_dock_to_harbor_macro
            dock_macro = get_dock_to_harbor_macro(port_name)
            tasks.append(
                ReplayMacroTask(
                    name="dock_to_harbor",
                    steps=dock_macro,
                    success_predicate=is_harbor_menu,
                )
            )
            tasks.extend(build_auto_supply_tasks(
                start_state, port_ref=port_name, task_builder=_make_macro_task
            ))

        tasks.append(CastOffTask())
        if target_port_ref is not None:
            tasks.append(
                WorldMapRouteTask(
                    target_port_ref,
                    dock_on_arrival=dock_on_arrival,
                )
            )
        return TaskSequencer(tasks)
    
    # Unsupported starting state
    raise ValueError(
        "Unsupported starting state for autoplay. "
        "Start from a validated harbor anchor (dock, harbor menu, or supply prompt) "
        "or an at-sea state."
    )


# Import at bottom to avoid circular imports
from .sea_nav_utils import _DIRECTIONAL_BUTTONS
