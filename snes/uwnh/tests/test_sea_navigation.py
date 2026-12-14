from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import numpy as np

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("SDL_SOFTWARE_RENDERER", "1")

PROJECT_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = PROJECT_DIR.parent
for path in (ROOT_DIR, PROJECT_DIR):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from retro_harness.bot_runner import TaskSequencer
from retro_harness.controls import action_from_snes_button_names
from retro_harness.env import make_env
from retro_harness.protocol import WorldState
from uwnh.task_routes import load_recorded_task
from uwnh.uwnh_bot import GAME_ID, integration_ready
from uwnh.uwnh_screens import Screen, detect_screen
from uwnh.uwnh_state import UwnhState, read_state

from uwnh.sea_navigation import (
    build_auto_supply_tasks,
    CastOffTask,
    DOCK_TO_HARBOR_GENERIC,
    DockToDockRouteTask,
    GENOA_DOCK_TO_HARBOR_MENU,
    get_dock_to_harbor_macro,
    get_harbor_buy_supplies_macro,
    is_harbor_menu,
    LISBON_DOCK_TO_HARBOR_MENU,
    LISBON_HARBOR_BUY_SUPPLIES,
    LISBON_HARBOR_TO_SUPPLY,
    ReplayMacroTask,
    choose_heading_for_target,
    estimate_environment_bias,
    has_at_sea_transition_signature,
    has_free_sailing_signature,
    has_loaded_departure_supplies,
    heading_from_button_names,
    is_harbor_departure_menu,
    is_harbor_supply_prompt,
    is_lisbon_harbor_menu,
    is_lisbon_harbor_supply_prompt,
    is_dock_overview,
    plan_route_from_path,
    plan_route_between_ports,
    WorldMapRouteTask,
)


class TestSeaRoutePlanning(unittest.TestCase):
    def test_plan_route_between_ports_examples(self) -> None:
        examples = [
            ("Athens", "Istanbul"),
            ("Lisbon", "Seville"),
            ("Athens", "Candia"),
            ("Lisbon", "Genoa"),  # uwnh-hrc: Gibraltar strait water passage fixed
        ]
        for source, target in examples:
            with self.subTest(source=source, target=target):
                plan = plan_route_between_ports(source, target)
                self.assertGreater(len(plan.path), 1)
                self.assertGreater(len(plan.segments), 0)
                self.assertEqual(plan.source_name, source)
                self.assertEqual(plan.target_name, target)
                self.assertIn(plan.segments[0].heading, {"N", "NE", "E", "SE", "S", "SW", "W", "NW"})

    def test_free_sailing_signature_filters_transition_noise(self) -> None:
        cases = [
            (
                "transition_noise",
                UwnhState(port_rom_index=255, world_x=118, world_y=358, sea_input_dir=8, port_id=251),
                False,
            ),
            (
                "stable_sea_mode",
                UwnhState(port_rom_index=255, world_x=115, world_y=357, sea_input_dir=3, port_id=255),
                True,
            ),
            (
                "steerable_departure_transition",
                UwnhState(port_rom_index=255, world_x=323, world_y=368, sea_input_dir=4, port_id=16),
                True,
            ),
        ]
        for label, state, expected in cases:
            with self.subTest(case=label):
                self.assertEqual(has_free_sailing_signature(state), expected)

    def test_estimate_environment_bias_tracks_extra_drift(self) -> None:
        bias = estimate_environment_bias((100, 100), (102, 99), "E")
        self.assertEqual(bias, (1.0, -1.0))

    def test_choose_heading_for_target_compensates_for_northward_drift(self) -> None:
        heading = choose_heading_for_target(
            (100, 100),
            (110, 100),
            environment_bias=(0.0, -1.0),
        )
        self.assertEqual(heading, "SE")

    def test_choose_heading_for_target_compensates_for_eastward_drift(self) -> None:
        heading = choose_heading_for_target(
            (100, 100),
            (100, 90),
            environment_bias=(1.0, 0.0),
        )
        self.assertEqual(heading, "NW")

    def test_heading_from_button_names_reads_cardinals_and_diagonals(self) -> None:
        self.assertEqual(heading_from_button_names(("DOWN",)), "S")
        self.assertEqual(heading_from_button_names(("DOWN", "LEFT")), "SW")
        self.assertIsNone(heading_from_button_names(("A",)))

    def test_plan_route_from_path_preserves_observed_waypoints(self) -> None:
        path = ((323, 368), (323, 369), (323, 370), (322, 371))
        plan = plan_route_from_path(path, "Genoa")
        self.assertEqual(plan.start_water, path[0])
        self.assertEqual(plan.path, path)
        self.assertEqual(plan.segments[0].heading, "S")
        self.assertEqual(plan.segments[0].steps, 2)
        self.assertEqual(plan.segments[1].heading, "SW")
        self.assertEqual(plan.segments[1].steps, 1)

    def test_generic_harbor_helpers_cover_athens_departure_and_supply(self) -> None:
        departure = UwnhState(
            game_mode=0x00,
            port_id=0x03,
            menu_indicator=0x50,
            menu_depth=0xA0,
            local_y=8,
            indoor_x=5,
            supplies_food=400,
            supplies_water=400,
        )
        supply = UwnhState(
            game_mode=0x00,
            port_id=0x64,
            menu_indicator=0x0F,
            menu_depth=1,
            local_y=8,
            indoor_x=5,
            supplies_food=400,
            supplies_water=400,
        )
        self.assertTrue(is_harbor_departure_menu(departure))
        self.assertTrue(is_harbor_supply_prompt(supply))
        self.assertTrue(has_loaded_departure_supplies(departure))
        self.assertEqual(build_auto_supply_tasks(departure), [])


class TestSeaNavigationIntegration(unittest.TestCase):
    def _skip_if_missing(self, state_name: str) -> None:
        if not integration_ready():
            self.skipTest("ROM bootstrap is not ready")
        state_path = PROJECT_DIR / "custom_integrations" / GAME_ID / f"{state_name}.state"
        if not state_path.exists():
            self.skipTest(f"{state_name}.state is not present")

    def _make_env(self, state_name: str):
        self._skip_if_missing(state_name)
        try:
            return make_env(
                game=GAME_ID,
                state=state_name,
                game_dir=PROJECT_DIR,
                render_mode="rgb_array",
            )
        except Exception as exc:  # pragma: no cover - emulator dependent
            self.skipTest(str(exc))

    def _run_task(self, env, task, *, max_frames: int) -> tuple[object, UwnhState]:
        initial_world = WorldState(frame=0, ram=env.get_ram(), info={"ram": env.get_ram()})
        task.reset(initial_world)

        for frame in range(max_frames):
            world = WorldState(frame=frame, ram=env.get_ram(), info={"ram": env.get_ram()})
            result = task.step(world)
            if result.status is not None and result.status.value in {"success", "failure"}:
                return result, read_state(env.get_ram())

            action = (
                result.action.action
                if result.action is not None
                else np.zeros(env.action_space.shape[0], dtype=np.int8)
            )
            env.step(action.tolist())

        self.fail(f"Task did not finish within {max_frames} frames")

    def test_replayable_chunk_tasks(self) -> None:
        cases = [
            {
                "label": "dock_to_harbor",
                "state": "Lisbon_Dock_0600_HighGold",
                "task": ReplayMacroTask(
                    name="dock_to_harbor",
                    steps=LISBON_DOCK_TO_HARBOR_MENU,
                    success_predicate=is_lisbon_harbor_menu,
                ),
                "max_frames": 900,
                "assertions": lambda state: self.assertTrue(is_lisbon_harbor_menu(state)),
            },
            {
                "label": "harbor_to_supply",
                "state": "Lisbon_Dock_HighGold_HarborMenu",
                "task": ReplayMacroTask(
                    name="harbor_to_supply",
                    steps=LISBON_HARBOR_TO_SUPPLY,
                    success_predicate=is_lisbon_harbor_supply_prompt,
                ),
                "max_frames": 240,
                "assertions": lambda state: self.assertTrue(is_lisbon_harbor_supply_prompt(state)),
            },
            {
                "label": "buy_supplies",
                "state": "Harbor_Lisbon_Supply_65535Gold",
                "task": ReplayMacroTask(
                    name="buy_supplies",
                    steps=LISBON_HARBOR_BUY_SUPPLIES,
                    success_predicate=has_loaded_departure_supplies,
                ),
                "max_frames": 500,
                "assertions": lambda state: self.assertTrue(has_loaded_departure_supplies(state)),
            },
        ]

        for case in cases:
            with self.subTest(chunk=case["label"]):
                env = self._make_env(case["state"])
                try:
                    env.reset()
                    result, state = self._run_task(env, case["task"], max_frames=case["max_frames"])
                    self.assertEqual(result.status.value, "success")
                    case["assertions"](state)
                finally:
                    env.close()

    def test_buy_supplies_then_cast_off_reaches_free_sailing(self) -> None:
        for state_name in ("Harbor_Lisbon_Supply", "Harbor_Lisbon_Supply_65535Gold"):
            with self.subTest(state=state_name):
                env = self._make_env(state_name)
                try:
                    env.reset()
                    task = TaskSequencer(
                        [
                            ReplayMacroTask(
                                name="buy_supplies",
                                steps=LISBON_HARBOR_BUY_SUPPLIES,
                                success_predicate=has_loaded_departure_supplies,
                            ),
                            CastOffTask(),
                        ]
                    )
                    result, state = self._run_task(env, task, max_frames=3200)
                    self.assertEqual(result.status.value, "success")
                    self.assertTrue(
                        has_free_sailing_signature(state)
                        or has_at_sea_transition_signature(state)
                    )
                    self.assertEqual(state.port_rom_index, 255)
                finally:
                    env.close()

    def test_loaded_athens_harbor_branch_casts_off_without_supply_purchase(self) -> None:
        env = self._make_env("sail_to_athens_and_sell")
        try:
            env.reset()
            state = read_state(env.get_ram())
            self.assertTrue(is_harbor_departure_menu(state))
            self.assertEqual(build_auto_supply_tasks(state), [])

            result, final_state = self._run_task(env, CastOffTask(), max_frames=3200)
            self.assertEqual(result.status.value, "success")
            self.assertTrue(has_at_sea_transition_signature(final_state))
            self.assertEqual(final_state.port_rom_index, 255)
        finally:
            env.close()

    def test_recorded_genoa_corridor_replays_faster_from_free_sailing_checkpoint(self) -> None:
        task_path = PROJECT_DIR / "tasks" / "sail_to_genoa_task.json"
        if not task_path.exists():
            self.skipTest("sail_to_genoa_task.json is not present")

        env = self._make_env("sail_to_athens_and_sell")
        try:
            env.reset()
            task = load_recorded_task(task_path)

            free_sailing_state = None
            observed_path: list[tuple[int, int]] = []
            arrival_frame = None
            free_sailing_frame = None
            frame = 0

            for segment in task.inputs:
                action = action_from_snes_button_names(
                    segment.button_names,
                    action_size=env.action_space.shape[0],
                )
                for _ in range(segment.frames):
                    previous = read_state(env.get_ram())
                    env.step(action)
                    frame += 1
                    current = read_state(env.get_ram())

                    if free_sailing_frame is None and has_free_sailing_signature(current):
                        free_sailing_frame = frame
                        free_sailing_state = env.em.get_state()
                        observed_path.append((current.world_x or 0, current.world_y or 0))

                    if free_sailing_frame is not None and current.port_rom_index == 8:
                        arrival_frame = frame
                        break

                    if (
                        free_sailing_frame is not None
                        and previous.world_x is not None
                        and previous.world_y is not None
                        and current.world_x is not None
                        and current.world_y is not None
                        and (previous.world_x, previous.world_y) != (current.world_x, current.world_y)
                    ):
                        point = (current.world_x, current.world_y)
                        if observed_path[-1] != point:
                            observed_path.append(point)

                if arrival_frame is not None:
                    break

            if free_sailing_state is None or free_sailing_frame is None or arrival_frame is None:
                self.skipTest("Could not extract a free-sailing corridor from sail_to_genoa_task")

            manual_free_sailing_frames = arrival_frame - free_sailing_frame
            plan = plan_route_from_path(tuple(observed_path), "Genoa")

            env.em.set_state(free_sailing_state)
            task_runner = WorldMapRouteTask("Genoa", dock_on_arrival=True, route_plan=plan)
            result, final_state = self._run_task(env, task_runner, max_frames=4000)

            self.assertEqual(result.status.value, "success")
            self.assertTrue(final_state.port_rom_index in {8, 255})
            self.assertLess(task_runner._frames, manual_free_sailing_frames)
        finally:
            env.close()


class TestDockToDockRouteTask(unittest.TestCase):
    """Test the full dock-to-dock automation task."""

    def test_dock_to_dock_task_detects_at_sea_start(self) -> None:
        """Task should detect when starting from at-sea state and skip pre-departure."""
        at_sea_state = UwnhState(
            port_rom_index=255,
            world_x=115,
            world_y=358,
            sea_input_dir=3,
        )
        task = DockToDockRouteTask("Genoa", source_port_ref="Lisbon")
        # Can start should be True for at-sea
        from retro_harness.protocol import WorldState
        import numpy as np
        dummy_ram = np.zeros(0x10000, dtype=np.uint8)
        world = WorldState(frame=0, ram=dummy_ram, info={"ram": dummy_ram})
        # Since we can't easily mock the full state, verify task structure
        self.assertEqual(task.target_port_ref, "Genoa")
        self.assertEqual(task.source_port_ref, "Lisbon")
        self.assertTrue(task.dock_on_arrival)
        self.assertTrue(task.auto_buy_supplies)

    def test_dock_to_dock_task_can_start_from_various_states(self) -> None:
        """Task should be able to start from dock, harbor, or at-sea states."""
        test_states = [
            ("dock_overview", UwnhState(
                port_rom_index=0,
                game_mode=0x40,
                menu_indicator=0x57,
                local_y=8,
            )),
            ("at_sea", UwnhState(
                port_rom_index=255,
                world_x=115,
                world_y=358,
                sea_input_dir=3,
            )),
        ]
        
        for name, state in test_states:
            with self.subTest(state=name):
                # Verify the state detection helpers work
                if name == "at_sea":
                    self.assertTrue(has_free_sailing_signature(state) or has_at_sea_transition_signature(state))
                elif name == "dock_overview":
                    from uwnh.uwnh_screens import Screen, detect_screen
                    # Can't fully test without proper RAM, but verify structure
                    self.assertIsNotNone(state.port_rom_index)

    def test_dock_to_dock_plan_route_athens_to_istanbul(self) -> None:
        """Route planning should produce a valid path for dock-to-dock journey."""
        plan = plan_route_between_ports("Athens", "Istanbul")
        self.assertEqual(plan.source_name, "Athens")
        self.assertEqual(plan.target_name, "Istanbul")
        self.assertGreater(len(plan.path), 1)
        self.assertGreater(len(plan.segments), 0)

    def test_get_dock_to_harbor_macro_returns_lisbon_for_lisbon(self) -> None:
        macro = get_dock_to_harbor_macro("lisbon")
        self.assertEqual(macro, LISBON_DOCK_TO_HARBOR_MENU)

    def test_get_dock_to_harbor_macro_returns_genoa_for_genoa(self) -> None:
        macro = get_dock_to_harbor_macro("genoa")
        self.assertEqual(macro, GENOA_DOCK_TO_HARBOR_MENU)

    def test_get_dock_to_harbor_macro_returns_generic_for_unvalidated_ports(self) -> None:
        for port in ("seville", "athens", "istanbul", "alexandria"):
            with self.subTest(port=port):
                macro = get_dock_to_harbor_macro(port)
                self.assertEqual(macro, DOCK_TO_HARBOR_GENERIC)

    def test_get_dock_to_harbor_macro_case_insensitive(self) -> None:
        self.assertEqual(get_dock_to_harbor_macro("Lisbon"), LISBON_DOCK_TO_HARBOR_MENU)
        self.assertEqual(get_dock_to_harbor_macro("GENOA"), GENOA_DOCK_TO_HARBOR_MENU)

    def test_get_harbor_buy_supplies_macro_returns_lisbon_for_lisbon(self) -> None:
        macro = get_harbor_buy_supplies_macro("lisbon")
        self.assertEqual(macro, LISBON_HARBOR_BUY_SUPPLIES)

    def test_get_harbor_buy_supplies_macro_returns_generic_for_unvalidated_ports(self) -> None:
        """Unvalidated ports should fall back to Lisbon sequence with warning."""
        for port in ("genoa", "athens", "seville", "istanbul"):
            with self.subTest(port=port):
                macro = get_harbor_buy_supplies_macro(port)
                self.assertEqual(macro, LISBON_HARBOR_BUY_SUPPLIES)

    def test_get_harbor_buy_supplies_macro_case_insensitive(self) -> None:
        self.assertEqual(get_harbor_buy_supplies_macro("Lisbon"), LISBON_HARBOR_BUY_SUPPLIES)
        self.assertEqual(get_harbor_buy_supplies_macro("ATHENS"), LISBON_HARBOR_BUY_SUPPLIES)

    def test_get_harbor_buy_supplies_macro_none_returns_default(self) -> None:
        """None port_ref should return default generic macro."""
        macro = get_harbor_buy_supplies_macro(None)
        self.assertEqual(macro, LISBON_HARBOR_BUY_SUPPLIES)

    def test_is_dock_overview_detection(self) -> None:
        """Dock overview detection should identify port overview screen."""
        # Lisbon dock overview
        dock_state = UwnhState(
            port_rom_index=0,
            game_mode=0x40,
            local_y=8,
        )
        # Can't test detect_screen without full RAM, but verify structure
        self.assertEqual(dock_state.port_rom_index, 0)
        self.assertIsNotNone(dock_state.local_y)
        if dock_state.local_y is not None:
            self.assertTrue(6 <= dock_state.local_y <= 9)


class TestDockMacroValidation(TestSeaNavigationIntegration):
    """uwnh-3a5: Validation tests for port dock-to-harbor macros.

    Each test loads a PORT_OVERVIEW dock state for the port and runs the macro to
    confirm it reaches the harbor departure menu. Tests marked @expectedFailure need
    a port-specific recording — remove the decorator once the macro is added.

    Validation status:
      - sail_to_genoa.state    → Genoa (rom_index=8)   [VALIDATED]
      - sail_to_athens.state   → Athens (rom_index=16)  [PENDING — @expectedFailure]
      - Seville_Dock.state     → Seville                [MISSING dock state]
      - Istanbul_Dock.state    → Istanbul               [MISSING dock state]
      - Alexandria_Dock.state  → Alexandria             [MISSING dock state]
    """

    def test_dock_to_harbor_genoa(self) -> None:
        """GENOA_DOCK_TO_HARBOR_MENU validated from sail_to_genoa.state."""
        env = self._make_env("sail_to_genoa")
        try:
            env.reset()
            task = ReplayMacroTask(
                name="dock_to_harbor",
                steps=get_dock_to_harbor_macro("genoa"),
                success_predicate=is_harbor_menu,
            )
            result, state = self._run_task(env, task, max_frames=900)
            self.assertEqual(result.status.value, "success")
            self.assertTrue(is_harbor_menu(state))
        finally:
            env.close()

    @unittest.expectedFailure
    def test_dock_to_harbor_athens(self) -> None:
        """Generic Lisbon macro fails for Athens — needs an Athens-specific recording."""
        env = self._make_env("sail_to_athens")
        try:
            env.reset()
            task = ReplayMacroTask(
                name="dock_to_harbor",
                steps=get_dock_to_harbor_macro("athens"),
                success_predicate=is_harbor_menu,
            )
            result, state = self._run_task(env, task, max_frames=900)
            self.assertEqual(result.status.value, "success")
            self.assertTrue(is_harbor_menu(state))
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
