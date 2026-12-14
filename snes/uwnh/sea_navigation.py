"""Replayable sea-navigation helpers and tasks for UWNH.

This module is now a thin re-export shim for backwards compatibility.
New code should import directly from sea_nav_tasks and sea_nav_utils.

Original purpose: Level 4 replayable navigation for Lisbon dock/harbor/supply 
macros, cast-off automation, world-map routing, and autopilot tasks.
"""

from __future__ import annotations

# Re-export from sea_nav_tasks (task classes)
from .sea_nav_tasks import (
    ReplayMacroTask,
    CastOffTask,
    WorldMapRouteTask,
    DockToDockRouteTask,
    build_autoplay_task,
    DEFAULT_LOOKAHEAD_STEPS,
    DEFAULT_APPROACH_RADIUS,
    DEFAULT_CAST_OFF_CONFIRM_WAIT,
    DEFAULT_CAST_OFF_PULSE_INTERVAL,
    DEFAULT_CAST_OFF_PULSE_FRAMES,
    DEFAULT_CAST_OFF_TIMEOUT,
    DEFAULT_DOCK_TIMEOUT,
    DEFAULT_ROUTE_TIMEOUT,
    DEFAULT_ROUTE_READY_TIMEOUT,
    DEFAULT_ROUTE_READY_PULSE_INTERVAL,
    DEFAULT_ROUTE_READY_PULSE_FRAMES,
    DEFAULT_INFO_CHECK_INTERVAL,
    DEFAULT_INFO_CHECK_HOLD_FRAMES,
    DEFAULT_INFO_CHECK_SETTLE_FRAMES,
    DEFAULT_LOW_SPEED_THRESHOLD,
)

# Re-export from sea_nav_utils (utilities)
from .sea_nav_utils import (
    choose_heading_for_target,
    estimate_environment_bias,
    has_at_sea_transition_signature,
    has_free_sailing_signature,
    heading_from_button_names,
    is_water_pixel,
    nearest_water_candidates,
    plan_route_between_points,
    plan_route_between_ports,
    plan_route_from_path,
    PortRoutePlan,
    SeaRouteSegment,
    WORLD_MAP_HEIGHT,
    WORLD_MAP_WIDTH,
    world_distance,
)

# Re-export from harbor_entry (harbor/port logic)
from .harbor_entry import (
    build_auto_supply_tasks,
    get_dock_to_harbor_macro,
    get_harbor_buy_supplies_macro,
    has_loaded_departure_supplies,
    is_dock_overview,
    is_harbor_departure_menu,
    is_harbor_menu,
    is_harbor_supply_prompt,
    is_lisbon_dock_overview,
    is_lisbon_harbor_menu,
    is_lisbon_harbor_supply_prompt,
    DOCK_TO_HARBOR_GENERIC,
    GENOA_DOCK_TO_HARBOR_MENU,
    LISBON_DOCK_TO_HARBOR_MENU,
    LISBON_HARBOR_BUY_SUPPLIES,
    LISBON_HARBOR_TO_SUPPLY,
    HARBOR_BUY_SUPPLIES,
    HARBOR_TO_SUPPLY,
    MacroStep,
    DEFAULT_DEPARTURE_FOOD_MIN,
    DEFAULT_DEPARTURE_WATER_MIN,
    _get_port_name_from_index,
)

# Internal helpers kept here for backwards compat
def _button_action(button_names: tuple[str, ...], *, action_size: int = 12):
    import numpy as np
    from retro_harness.controls import action_from_snes_button_names
    return np.asarray(
        action_from_snes_button_names(button_names, action_size=action_size),
        dtype=np.int8,
    )


def _idle_action(*, action_size: int = 12):
    import numpy as np
    return np.zeros(action_size, dtype=np.int8)


def _step_reason(label: str, button_names: tuple[str, ...], frames_left: int) -> str:
    joined = "+".join(button_names)
    return f"{label}: {joined} ({frames_left} frame(s) left)"
