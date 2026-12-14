"""High-level mission planner for UWNH autoplay.

Builds Task-protocol task trees for common mission patterns:

  build_port_visit_task(port_index, steps)
      Walk through a list of port buildings/actions in order,
      then optionally depart (harbor → supply → cast off → sail).

  build_trade_loop_task(itinerary)
      Multi-port trade mission: visit each port's buildings, then
      sail to the next, repeat.

  PortStep / PortVisitPlan
      Declarative plan types that describe what to do at a single port.

Usage example:

    from .mission_planner import build_port_visit_task, PortStep
    from .sea_nav_tasks import build_autoplay_task
    from retro_harness.bot_runner import TaskSequencer

    # At Lisbon dock, visit guild + market, then sail to Seville
    plan = build_port_visit_task(
        port_index=0,   # Lisbon
        steps=[
            PortStep.visit("guild"),
            PortStep.visit("market"),
        ],
        depart_to="seville",
    )
    # plan is a TaskSequencer ready to run.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from retro_harness.bot_runner import TaskSequencer
from retro_harness.protocol import TaskResult, TaskStatus, WorldState

from .uwnh_screens import Screen, detect_screen
from .uwnh_state import read_state
from .sea_nav_tasks import (
    CastOffTask,
    DockToDockRouteTask,
    ReplayMacroTask,
    WorldMapRouteTask,
)
from .harbor_entry import (
    HARBOR_TO_SUPPLY,
    TOWN_TO_HARBOR_GENERIC,
    build_auto_supply_tasks,
    get_dock_to_harbor_macro,
    is_dock_overview,
    is_harbor_departure_menu,
    is_harbor_menu,
    is_harbor_supply_prompt,
    _get_port_name_from_index,
)
from .town_tasks import (
    DismissDialogueTask,
    EnterBuildingTask,
    ExitToTownTask,
    VisitBuildingTask,
    WalkToTask,
)

# ---------------------------------------------------------------------------
# Port index → name (mirrors harbor_entry._PORT_INDEX_TO_NAME)
# ---------------------------------------------------------------------------

_PORT_NAME: dict[int, str] = {
    0: "lisbon",
    1: "seville",
    2: "istanbul",
    8: "genoa",
    16: "athens",
    18: "alexandria",
    27: "bordeaux",
}

# Screen each building typically shows when entered
_BUILDING_SCREEN: dict[str, Screen] = {
    "market":   Screen.MARKET_MENU,
    "harbor":   Screen.HARBOR_MENU,
    "bar":      Screen.BAR_MENU,
    "bank":     Screen.BANK_MENU,
    "guild":    Screen.GUILD_MENU,
    "inn":      Screen.INN_MENU,
    "shipyard": Screen.SHIPYARD_MENU,
}


# ---------------------------------------------------------------------------
# PortStep — declarative building-visit description
# ---------------------------------------------------------------------------


@dataclass
class PortStep:
    """One step within a port visit plan.

    kind:
      "visit"   — walk to building + enter + optional interior_task + exit back
      "task"    — run an arbitrary Task object directly (no walking involved)

    Fields:
      building      : name key in BUILDING_COORDS / _BUILDING_SCREEN
      interior_task : optional Task to run once inside (e.g. buy/sell macro)
      exit_after    : whether to press B back to town after interior_task
      raw_task      : for kind="task", the Task object to insert directly
    """

    kind: str                   # "visit" | "task"
    building: str = ""
    interior_task: object | None = None
    exit_after: bool = True
    raw_task: object | None = None

    @classmethod
    def visit(
        cls,
        building: str,
        interior_task: object | None = None,
        *,
        exit_after: bool = True,
    ) -> "PortStep":
        return cls(kind="visit", building=building, interior_task=interior_task, exit_after=exit_after)

    @classmethod
    def task(cls, raw_task: object) -> "PortStep":
        return cls(kind="task", raw_task=raw_task)


# ---------------------------------------------------------------------------
# build_port_visit_task
# ---------------------------------------------------------------------------


def build_port_visit_task(
    port_index: int | None,
    steps: list[PortStep],
    *,
    depart_to: str | None = None,
    dock_on_arrival: bool = True,
    auto_supply: bool = True,
) -> TaskSequencer:
    """Build a TaskSequencer for a port visit + optional departure.

    Args:
        port_index    : ROM port index (e.g. 0=Lisbon).  If None, building
                        coord lookups will use the live state's port_rom_index.
        steps         : ordered list of PortStep to execute in this port.
        depart_to     : if provided, add harbor-entry + supply + cast-off +
                        WorldMapRouteTask(depart_to) after all steps.
        dock_on_arrival: passed through to the route task.
        auto_supply   : whether to buy supplies before departing.

    Returns:
        A ready-to-reset TaskSequencer.
    """
    tasks: list[object] = []
    port_name = _PORT_NAME.get(port_index) if port_index is not None else None

    for step in steps:
        if step.kind == "visit":
            success_screen = _BUILDING_SCREEN.get(step.building)
            tasks.append(
                VisitBuildingTask(
                    step.building,
                    port_index=port_index,
                    success_screen=success_screen,
                    interior_task=step.interior_task,
                    exit_after=step.exit_after,
                )
            )
        elif step.kind == "task":
            if step.raw_task is not None:
                tasks.append(step.raw_task)

    if depart_to is not None:
        tasks.extend(_build_departure_tasks(port_name, depart_to, dock_on_arrival=dock_on_arrival))

    return TaskSequencer(tasks)


def _build_departure_tasks(
    port_name: str | None,
    target_port_ref: str,
    *,
    dock_on_arrival: bool = True,
) -> list[object]:
    """Dock → harbor → supply → cast off → WorldMapRouteTask."""
    tasks: list[object] = []

    if port_name is not None:
        dock_macro = get_dock_to_harbor_macro(port_name)
        tasks.append(
            ReplayMacroTask(
                name="dock_to_harbor",
                steps=dock_macro,
                success_predicate=is_harbor_menu,
            )
        )
        tasks.append(
            ReplayMacroTask(
                name="harbor_to_supply",
                steps=HARBOR_TO_SUPPLY,
                success_predicate=is_harbor_supply_prompt,
            )
        )

    tasks.append(CastOffTask())
    tasks.append(
        WorldMapRouteTask(
            target_port_ref,
            dock_on_arrival=dock_on_arrival,
        )
    )
    return tasks


# ---------------------------------------------------------------------------
# PortVisitPlan — declarative multi-step port plan
# ---------------------------------------------------------------------------


@dataclass
class PortVisitPlan:
    """Declarative plan for one port in a multi-port itinerary.

    port_ref      : name or index accepted by route planner (e.g. "seville")
    port_index    : ROM index for building-coord lookup (e.g. 1)
    steps         : PortStep list to execute on arrival
    """

    port_ref: str
    port_index: int | None = None
    steps: list[PortStep] = field(default_factory=list)


# ---------------------------------------------------------------------------
# build_trade_loop_task
# ---------------------------------------------------------------------------


def build_trade_loop_task(itinerary: list[PortVisitPlan]) -> TaskSequencer:
    """Build a multi-port trade loop task.

    For each port in itinerary (except the last), append a departure to the
    next port.  The final port in the list gets no departure task.

    Example:
        itinerary = [
            PortVisitPlan("lisbon", port_index=0, steps=[PortStep.visit("guild")]),
            PortVisitPlan("seville", port_index=1, steps=[PortStep.visit("market")]),
        ]
        task = build_trade_loop_task(itinerary)

    Returns:
        A TaskSequencer that visits each port in order.
    """
    all_tasks: list[object] = []

    for i, plan in enumerate(itinerary):
        next_port = itinerary[i + 1].port_ref if i + 1 < len(itinerary) else None
        port_seq = build_port_visit_task(
            plan.port_index,
            plan.steps,
            depart_to=next_port,
        )
        # Flatten: add the inner tasks directly so current_task_index is useful
        all_tasks.extend(port_seq.tasks)

    return TaskSequencer(all_tasks)


# ---------------------------------------------------------------------------
# Convenience: build_autoplay_plan — replaces build_autoplay_task for complex plans
# ---------------------------------------------------------------------------


def build_autoplay_plan(
    start_state,
    *,
    port_visit_steps: list[PortStep] | None = None,
    target_port_ref: str | None = None,
    dock_on_arrival: bool = True,
) -> TaskSequencer:
    """Build an autoplay task from a starting state, optionally with port steps.

    This is the high-level entry point analogous to sea_nav_tasks.build_autoplay_task
    but extended to support town-level port building visits before departure.

    Args:
        start_state       : Current UwnhState from RAM.
        port_visit_steps  : Optional list of PortStep to execute before departing.
                            If None, skips directly to departure (same as original).
        target_port_ref   : Where to sail after port steps (or immediately if no steps).
        dock_on_arrival   : Whether to dock at target.

    Returns:
        TaskSequencer ready to run.
    """
    tasks: list[object] = []

    port_index = start_state.port_rom_index
    if port_index == 255:
        port_index = None
    port_name = _get_port_name_from_index(port_index)

    # If we're at dock/harbor, add port visit steps first
    if port_visit_steps:
        # Build visit tasks — these run in town while at PORT_OVERVIEW
        for step in port_visit_steps:
            if step.kind == "visit":
                success_screen = _BUILDING_SCREEN.get(step.building)
                tasks.append(
                    VisitBuildingTask(
                        step.building,
                        port_index=port_index,
                        success_screen=success_screen,
                        interior_task=step.interior_task,
                        exit_after=step.exit_after,
                    )
                )
            elif step.kind == "task" and step.raw_task is not None:
                tasks.append(step.raw_task)

    if target_port_ref is not None:
        if port_visit_steps:
            # After in-town visits walk to the harbor door, then use the
            # town-to-harbor macro (navigates building interior to desk).
            harbor_coords = None
            if port_index is not None:
                from .port_actions import BUILDING_COORDS
                harbor_coords = BUILDING_COORDS.get(port_index, {}).get("harbor")
            if harbor_coords:
                tasks.append(WalkToTask(*harbor_coords, name="walk_to_harbor"))
            tasks.append(
                ReplayMacroTask(
                    name="town_to_harbor",
                    steps=TOWN_TO_HARBOR_GENERIC,
                    success_predicate=is_harbor_menu,
                )
            )
            tasks.append(CastOffTask())
            tasks.append(WorldMapRouteTask(target_port_ref, dock_on_arrival=dock_on_arrival))
        else:
            # No building visits — use the standard dock-aware factory
            from .sea_nav_tasks import build_autoplay_task
            sail_task = build_autoplay_task(
                start_state,
                target_port_ref=target_port_ref,
                dock_on_arrival=dock_on_arrival,
            )
            if hasattr(sail_task, "tasks"):
                tasks.extend(sail_task.tasks)
            else:
                tasks.append(sail_task)

    return TaskSequencer(tasks)
