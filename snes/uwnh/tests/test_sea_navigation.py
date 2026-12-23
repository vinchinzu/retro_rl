from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("SDL_SOFTWARE_RENDERER", "1")

PROJECT_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = PROJECT_DIR.parent
for path in (ROOT_DIR, PROJECT_DIR):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

import numpy as np

from retro_harness.env import make_env
from retro_harness.protocol import WorldState
from uwnh.campaign import depart, run_beats
from uwnh.harbor_entry import is_harbor_departure_menu, is_harbor_supply_prompt
from uwnh.items import BALM
from uwnh.rom_manager import GAME_ID, _state_path, integration_ready
from uwnh.sea_nav_utils import (
    choose_heading_for_target,
    estimate_environment_bias,
    has_free_sailing_signature,
    plan_route_between_points,
    plan_route_between_ports,
    plan_route_from_path,
)
from uwnh.sea_nav_tasks import STORM_BOX_FRAMES, WorldMapRouteTask
from uwnh.uwnh_screens import Screen
from uwnh.uwnh_state import UwnhState, read_state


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

    def test_route_goes_around_tiles_that_refused_the_ship(self) -> None:
        plan = plan_route_between_points((600, 560), "calicut")
        jam = plan.path[len(plan.path) // 2]
        around = plan_route_between_points((600, 560), "calicut", avoid=frozenset({jam}))
        self.assertNotIn(jam, around.path)
        self.assertEqual(plan.path[-1], around.path[-1])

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


def _ram_at(xy: tuple[int, int]) -> np.ndarray:
    ram = np.zeros(0x20000, dtype=np.uint8)
    for addr, value in zip((0x81BB, 0x81BD), xy):
        ram[addr], ram[addr + 1] = value & 0xFF, value >> 8
    return ram


def test_docking_tries_every_heading_even_when_bumped_off_the_tile() -> None:
    """Malacca's icon is due east of its berth, but bears north-east: both other headings slide away."""
    berth, slid = (784, 607), (783, 606)
    ram = _ram_at(berth)
    task = WorldMapRouteTask("malacca", require_port_entry=True)
    task.reset(WorldState(frame=0, ram=ram, info={}, obs=None))
    state = read_state(ram)
    headings = []
    for _ in range(4):
        headings.append(task._step_dock(state, Screen.UNKNOWN, berth).action.reason)
        task._step_dock(state, Screen.UNKNOWN, slid)
    assert any(reason.endswith("(E)") for reason in headings), headings


def test_storm_warning_uses_one_balm() -> None:
    ram = _ram_at((784, 607))
    ram[0x819D : 0x819D + 20] = 255
    world = WorldState(frame=0, ram=ram, info={}, obs=None)
    task = WorldMapRouteTask("malacca", require_port_entry=True)
    task.reset(world)

    def warn(text: bytes) -> bool:
        ram[0x07B0 : 0x07B0 + 96] = 0
        ram[0x07C0 : 0x07C0 + len(text)] = np.frombuffer(text, dtype=np.uint8)
        task._storm_frames, task._balm = 0, None
        for _ in range(STORM_BOX_FRAMES + 5):
            if task._balm is None:
                task._step_storm(world)
        return task._balm is not None

    storm = b"Commodore, it's a storm!!"
    assert not warn(storm), "nothing to use"
    ram[0x819D] = BALM
    assert not warn(b"Commodore, the sky looks ominous.")
    assert warn(storm)


@pytest.mark.rom
class TestHarborDeparture(unittest.TestCase):
    """The harbor task from a supply prompt, a loaded harbor menu, and the street."""

    def test_reaches_open_sea(self) -> None:
        for state_name in ("Harbor_Lisbon_Supply", "sail_to_athens_and_sell", "sail_to_genoa"):
            with self.subTest(state=state_name):
                if not integration_ready() or not _state_path(state_name).exists():
                    self.skipTest(f"ROM or {state_name} not present")
                env = make_env(game=GAME_ID, state=state_name, game_dir=PROJECT_DIR, render_mode="rgb_array")
                try:
                    obs, info = env.reset()
                    results = run_beats(env, obs, info, [depart("depart", min_food=100, min_water=100)])
                    self.assertTrue(results[-1].ok, results[-1].reason)
                    self.assertEqual(read_state(env.get_ram()).port_rom_index, 255)
                finally:
                    env.close()


if __name__ == "__main__":
    unittest.main()
