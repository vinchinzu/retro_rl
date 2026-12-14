"""Tests for town_tasks.py — frame-by-frame Task-protocol town navigation."""

from __future__ import annotations

import unittest
import numpy as np

# Minimal stand-ins so we don't need a live ROM
from uwnh.uwnh_state import UwnhState
from uwnh.uwnh_screens import Screen
from retro_harness.protocol import TaskStatus, WorldState


def _fake_world(
    *,
    local_x: int = 5,
    local_y: int = 5,
    screen: Screen = Screen.PORT_OVERVIEW,
    game_mode: int = 0x40,
    menu_indicator: int = 0x57,
) -> WorldState:
    """Build a minimal WorldState with the RAM fields needed for navigation."""
    # Fake RAM: fill UwnhState fields via known addresses from uwnh_state.py
    # Instead we build the state via a mock UwnhState and patch read_state.
    state = UwnhState(
        local_x=local_x,
        local_y=local_y,
        game_mode=game_mode,
        menu_indicator=menu_indicator,
    )
    # Pack enough RAM to pass read_state (addresses from CONFIRMED_ADDRESSES)
    # We'll monkeypatch read_state in each test instead.
    ram = np.zeros(0x10000, dtype=np.uint8)
    info: dict = {}
    obs = np.zeros(1, dtype=np.uint8)
    return WorldState(frame=0, ram=ram, info=info, obs=obs, meta={})


class _MockState:
    """Mutable container so tests can change which state read_state returns."""

    def __init__(self, **kwargs):
        self._state = UwnhState(**kwargs)

    def update(self, **kwargs):
        # Build a new UwnhState with updated fields
        from dataclasses import asdict
        d = asdict(self._state)
        d.update(kwargs)
        self._state = UwnhState(**d)

    def __call__(self, _ram) -> UwnhState:
        return self._state


# ---------------------------------------------------------------------------
# WalkToTask
# ---------------------------------------------------------------------------


class TestWalkToTask(unittest.TestCase):

    def _make_task(self, tx=8, ty=8):
        from uwnh.town_tasks import WalkToTask
        return WalkToTask(tx, ty, hold_frames=2, settle_frames=1, max_frames=200)

    def test_already_at_target(self):
        """Task succeeds immediately if already at target."""
        from uwnh.town_tasks import WalkToTask
        import uwnh.town_tasks as tt

        mock = _MockState(local_x=8, local_y=8, game_mode=0x40, menu_indicator=0x57)
        original_rs = tt.read_state
        original_ds = tt.detect_screen
        try:
            tt.read_state = mock
            tt.detect_screen = lambda s: Screen.PORT_OVERVIEW
            task = self._make_task(8, 8)
            world = _fake_world(local_x=8, local_y=8)
            task.reset(world)
            result = task.step(world)
            self.assertEqual(result.status, TaskStatus.SUCCESS)
        finally:
            tt.read_state = original_rs
            tt.detect_screen = original_ds

    def test_moves_toward_target(self):
        """Task returns RUNNING with a direction action when not yet at target."""
        import uwnh.town_tasks as tt

        mock = _MockState(local_x=4, local_y=4, game_mode=0x40, menu_indicator=0x57)
        original_rs = tt.read_state
        original_ds = tt.detect_screen
        try:
            tt.read_state = mock
            tt.detect_screen = lambda s: Screen.PORT_OVERVIEW
            task = self._make_task(8, 8)
            world = _fake_world(local_x=4, local_y=4)
            task.reset(world)
            result = task.step(world)
            self.assertEqual(result.status, TaskStatus.RUNNING)
            self.assertIsNotNone(result.action)
            # Should be pressing a direction (non-zero action)
            self.assertTrue(np.any(result.action.action != 0))
        finally:
            tt.read_state = original_rs
            tt.detect_screen = original_ds

    def test_timeout(self):
        """Task fails after max_frames with no progress."""
        import uwnh.town_tasks as tt

        mock = _MockState(local_x=4, local_y=4, game_mode=0x40, menu_indicator=0x57)
        original_rs = tt.read_state
        original_ds = tt.detect_screen
        try:
            tt.read_state = mock
            tt.detect_screen = lambda s: Screen.PORT_OVERVIEW
            task = self._make_task(8, 8)
            task.max_frames = 5  # tiny budget
            world = _fake_world(local_x=4, local_y=4)
            task.reset(world)
            result = None
            for _ in range(20):
                result = task.step(world)
                if result.status != TaskStatus.RUNNING:
                    break
            self.assertEqual(result.status, TaskStatus.FAILURE)
        finally:
            tt.read_state = original_rs
            tt.detect_screen = original_ds

    def test_hands_off_on_dialogue_screen(self):
        """If dialogue appears mid-walk, task returns SUCCESS to hand off."""
        import uwnh.town_tasks as tt

        mock = _MockState(local_x=4, local_y=4, game_mode=0x40, menu_indicator=0x57)
        original_rs = tt.read_state
        original_ds = tt.detect_screen
        try:
            tt.read_state = mock
            tt.detect_screen = lambda s: Screen.DIALOGUE
            task = self._make_task(8, 8)
            world = _fake_world(local_x=4, local_y=4)
            task.reset(world)
            result = task.step(world)
            self.assertEqual(result.status, TaskStatus.SUCCESS)
        finally:
            tt.read_state = original_rs
            tt.detect_screen = original_ds


# ---------------------------------------------------------------------------
# DismissDialogueTask
# ---------------------------------------------------------------------------


class TestDismissDialogueTask(unittest.TestCase):

    def test_success_when_not_dialogue(self):
        """Already past dialogue → success immediately."""
        import uwnh.town_tasks as tt

        mock = _MockState(game_mode=0x40, menu_indicator=0x57)
        original_rs = tt.read_state
        original_ds = tt.detect_screen
        try:
            tt.read_state = mock
            tt.detect_screen = lambda s: Screen.PORT_OVERVIEW
            from uwnh.town_tasks import DismissDialogueTask
            task = DismissDialogueTask()
            world = _fake_world()
            task.reset(world)
            result = task.step(world)
            self.assertEqual(result.status, TaskStatus.SUCCESS)
        finally:
            tt.read_state = original_rs
            tt.detect_screen = original_ds

    def test_pulses_a_while_in_dialogue(self):
        """While in DIALOGUE, task returns RUNNING with A presses."""
        import uwnh.town_tasks as tt
        from uwnh.nav_primitives import PRESS_A

        mock = _MockState(game_mode=0x00, menu_indicator=0x09)
        original_rs = tt.read_state
        original_ds = tt.detect_screen
        try:
            tt.read_state = mock
            tt.detect_screen = lambda s: Screen.DIALOGUE
            from uwnh.town_tasks import DismissDialogueTask
            task = DismissDialogueTask(pulse_frames=3, settle_frames=2, max_frames=100)
            world = _fake_world()
            task.reset(world)
            result = task.step(world)
            self.assertEqual(result.status, TaskStatus.RUNNING)
            # Should be pressing A
            self.assertTrue(np.array_equal(result.action.action, PRESS_A))
        finally:
            tt.read_state = original_rs
            tt.detect_screen = original_ds

    def test_timeout(self):
        """Fails when max_frames reached still in dialogue."""
        import uwnh.town_tasks as tt

        mock = _MockState(game_mode=0x00, menu_indicator=0x09)
        original_rs = tt.read_state
        original_ds = tt.detect_screen
        try:
            tt.read_state = mock
            tt.detect_screen = lambda s: Screen.DIALOGUE
            from uwnh.town_tasks import DismissDialogueTask
            task = DismissDialogueTask(pulse_frames=2, settle_frames=1, max_frames=5)
            world = _fake_world()
            task.reset(world)
            result = None
            for _ in range(20):
                result = task.step(world)
                if result.status != TaskStatus.RUNNING:
                    break
            self.assertEqual(result.status, TaskStatus.FAILURE)
        finally:
            tt.read_state = original_rs
            tt.detect_screen = original_ds


# ---------------------------------------------------------------------------
# ExitToTownTask
# ---------------------------------------------------------------------------


class TestExitToTownTask(unittest.TestCase):

    def test_success_when_port_overview(self):
        import uwnh.town_tasks as tt

        mock = _MockState(game_mode=0x40, menu_indicator=0x57)
        original_rs = tt.read_state
        original_ds = tt.detect_screen
        try:
            tt.read_state = mock
            tt.detect_screen = lambda s: Screen.PORT_OVERVIEW
            from uwnh.town_tasks import ExitToTownTask
            task = ExitToTownTask()
            world = _fake_world()
            task.reset(world)
            result = task.step(world)
            self.assertEqual(result.status, TaskStatus.SUCCESS)
        finally:
            tt.read_state = original_rs
            tt.detect_screen = original_ds

    def test_pulses_b_in_menu(self):
        """While in a menu, pulses B to back out."""
        import uwnh.town_tasks as tt
        from uwnh.nav_primitives import PRESS_B

        mock = _MockState(game_mode=0x90, menu_indicator=0x0F)
        original_rs = tt.read_state
        original_ds = tt.detect_screen
        try:
            tt.read_state = mock
            tt.detect_screen = lambda s: Screen.MARKET_MENU
            from uwnh.town_tasks import ExitToTownTask
            task = ExitToTownTask(pulse_frames=3, settle_frames=2, max_frames=200)
            world = _fake_world()
            task.reset(world)
            result = task.step(world)
            self.assertEqual(result.status, TaskStatus.RUNNING)
            self.assertTrue(np.array_equal(result.action.action, PRESS_B))
        finally:
            tt.read_state = original_rs
            tt.detect_screen = original_ds


# ---------------------------------------------------------------------------
# EnterBuildingTask
# ---------------------------------------------------------------------------


class TestEnterBuildingTask(unittest.TestCase):

    def test_success_when_already_inside(self):
        """If already in a building screen, succeeds immediately."""
        import uwnh.town_tasks as tt

        mock = _MockState(game_mode=0x00, menu_indicator=0x0F)
        original_rs = tt.read_state
        original_ds = tt.detect_screen
        try:
            tt.read_state = mock
            tt.detect_screen = lambda s: Screen.MARKET_MENU
            from uwnh.town_tasks import EnterBuildingTask
            task = EnterBuildingTask(success_screen=Screen.MARKET_MENU)
            world = _fake_world()
            task.reset(world)
            result = task.step(world)
            self.assertEqual(result.status, TaskStatus.SUCCESS)
        finally:
            tt.read_state = original_rs
            tt.detect_screen = original_ds

    def test_presses_up_then_a(self):
        """While at PORT_OVERVIEW, presses UP then A to enter."""
        import uwnh.town_tasks as tt
        from uwnh.nav_primitives import MOVE_UP, PRESS_A

        mock = _MockState(game_mode=0x40, menu_indicator=0x57)
        original_rs = tt.read_state
        original_ds = tt.detect_screen
        try:
            tt.read_state = mock
            tt.detect_screen = lambda s: Screen.PORT_OVERVIEW
            from uwnh.town_tasks import EnterBuildingTask
            task = EnterBuildingTask(approach_frames=2, a_frames=2, settle_frames=2, max_frames=200)
            world = _fake_world()
            task.reset(world)
            # First N frames: UP (approach)
            r1 = task.step(world)
            self.assertEqual(r1.status, TaskStatus.RUNNING)
            self.assertTrue(np.array_equal(r1.action.action, MOVE_UP))
        finally:
            tt.read_state = original_rs
            tt.detect_screen = original_ds


# ---------------------------------------------------------------------------
# mission_planner: build_port_visit_task
# ---------------------------------------------------------------------------


class TestBuildPortVisitTask(unittest.TestCase):

    def test_task_count_visit_two_buildings(self):
        """Two visits + departure should produce the right number of sub-tasks."""
        from uwnh.mission_planner import build_port_visit_task, PortStep
        # 2 VisitBuildingTask + dock_to_harbor + harbor_to_supply + CastOffTask + WorldMapRouteTask = 6
        plan = build_port_visit_task(
            0,
            [PortStep.visit("guild"), PortStep.visit("market")],
            depart_to="seville",
        )
        self.assertEqual(len(plan.tasks), 6)

    def test_task_count_no_departure(self):
        """With no departure, only the visit tasks are included."""
        from uwnh.mission_planner import build_port_visit_task, PortStep
        plan = build_port_visit_task(0, [PortStep.visit("guild")], depart_to=None)
        self.assertEqual(len(plan.tasks), 1)

    def test_raw_task_step(self):
        """PortStep.task() inserts a raw task object directly."""
        from uwnh.mission_planner import build_port_visit_task, PortStep

        class _Dummy:
            pass

        dummy = _Dummy()
        plan = build_port_visit_task(0, [PortStep.task(dummy)], depart_to=None)
        self.assertEqual(len(plan.tasks), 1)
        self.assertIs(plan.tasks[0], dummy)

    def test_trade_loop(self):
        """build_trade_loop_task flattens tasks across two ports."""
        from uwnh.mission_planner import build_trade_loop_task, PortVisitPlan, PortStep
        # Lisbon: 1 visit → depart to Seville (4 extra tasks: dock_to_harbor, harbor_to_supply, castoff, route)
        # Seville: 1 visit, no departure
        loop = build_trade_loop_task([
            PortVisitPlan("lisbon", port_index=0, steps=[PortStep.visit("guild")]),
            PortVisitPlan("seville", port_index=1, steps=[PortStep.visit("market")]),
        ])
        # Lisbon: 1 (visit guild) + 3 departure (dock+supply+castoff+route=4) = 5
        # Seville: 1 (visit market)
        # Total: 6
        self.assertEqual(len(loop.tasks), 6)


if __name__ == "__main__":
    unittest.main()
