"""Reactive hoe/plant/water/carry skills — no tape replay."""

from __future__ import annotations

import unittest
import pytest

import numpy as np

from harvest.core.carry import ADDR_TOOL_BACKPACK, SEED_ITEM
from harvest.core.ram_catalog import field_spec
from harvest.core.tile_catalog import (
    ADDR_INPUT_LOCK,
    ADDR_MAP,
    ADDR_TILEMAP,
    ADDR_TOOL,
    ADDR_X,
    ADDR_Y,
    MAP_WIDTH,
    TILE_SIZE,
    Tool,
)
from harvest.maps.farm_pond import FARM_NO_GO_TILES, WEST_POCKET_PLANT_CENTER
from harvest.tasks.crop_geometry import WATER_PLAN_CENTER, hoe_plan, plot_tiles
from harvest.tasks.crop_skills import (
    PLANTED_DRY,
    PLANTED_WET,
    PLOT_RING_SIZE,
    EnsureCanFilledTask,
    PlantPlotSkill,
    SelectCarrySkill,
    _RING_NAV_RADIUS,
    _RING_NAV_SOFT_RADIUS,
    count_ring_planted,
    count_ring_wet,
    hoe_stand_px,
    hoe_until_tilled_skill,
    plant_until_crop_skill,
    plant_until_plot_skill,
    pocket_hoe_ring_skills,
    pocket_water_ring_skills,
    remap_pocket_hoe_stand,
    water_until_wet_skill,
)
from harvest.tasks.skills import (
    farm_nav_pocket_hoe_stand_skill,
    farm_pocket_plant_skill,
    farm_pocket_water_skill,
)
from retro_harness import TaskResult, TaskStatus, WorldState
from retro_harness.actions import action_names

ADDR_DIR = field_spec("player_direction").address


@pytest.mark.rom
def test_d7_waters_every_potato_after_the_natural_tool_swap():
    from retro_harness import AuditCapabilities, AuditedEnv
    from harvest.runtime.retro_setup import make_harvest_env
    from harvest.planner.day_plan import DayPlanTask, DayPlannerPolicy
    from harvest.planner.day_phase_catalog import EXIT_TO_FARM_PHASE, crop_water_phases
    from harvest.tasks.nav import make_action
    from harvest.tasks.crop_geometry import count_crop_survival
    env = AuditedEnv(make_harvest_env("PR_spring_check_Y1_Spring_D7", lean_step=True),
                     capabilities=AuditCapabilities.all("harvest.d7_water"))
    try:
        env.reset()
        task = DayPlanTask(policy=DayPlannerPolicy(include_end_day=False),
                           phase_sequence=[EXIT_TO_FARM_PHASE, *crop_water_phases(include_nav=False)])
        task.reset(WorldState(frame=0, ram=env.get_ram(), info={}, obs=None))
        for frame in range(5_000):
            result = task.step(WorldState(frame=frame, ram=env.get_ram(), info={}, obs=None))
            if result.status != TaskStatus.RUNNING:
                break
            env.step(result.action.action if result.action else make_action())
        census = count_crop_survival(env.get_ram())
        assert result.status == TaskStatus.SUCCESS, (frame, result.reason)
        assert census["wet"] == 8 and census["dry"] == 0, (frame, census, task.phase_results)
        row = next(row for row in task.phase_results if row["phase"] == "CROP_WATER")
        assert row["watered_count"] == 8 and row["skipped_water"] == 0
        assert row["work"]["after"]["gates"]["all_growing_crops_wet"] is True
        print({"frames": frame, "water_frames": row["frames"], "wet": census["wet"]})
        assert env.audit().ram_writes == env.audit().mid_run_loads == 0
    finally:
        env.close()


def _ram(*, tile=(13, 28), tid=0x01, selected=0, backpack=0) -> np.ndarray:
    ram = np.zeros(ADDR_MAP + MAP_WIDTH * MAP_WIDTH, dtype=np.uint8)
    px = tile[0] * TILE_SIZE + 8
    py = tile[1] * TILE_SIZE + 8
    ram[ADDR_X] = px & 0xFF
    ram[ADDR_X + 1] = (px >> 8) & 0xFF
    ram[ADDR_Y] = py & 0xFF
    ram[ADDR_Y + 1] = (py >> 8) & 0xFF
    ram[ADDR_TOOL] = selected
    ram[ADDR_TOOL_BACKPACK] = backpack
    ram[ADDR_INPUT_LOCK] = 1
    ram[ADDR_MAP + tile[1] * MAP_WIDTH + tile[0]] = tid
    from tests.crop_planter_test_helpers import set_stamina

    set_stamina(ram)
    return ram


class SelectCarryTests(unittest.TestCase):
    def test_already_selected_is_success(self) -> None:
        world = WorldState(frame=0, ram=_ram(selected=int(Tool.HOE)), info={}, obs=None)
        skill = SelectCarrySkill(wanted=int(Tool.HOE))
        skill.reset(world)
        self.assertEqual(skill.step(world).status, TaskStatus.SUCCESS)

    def test_swaps_when_wanted_in_backpack(self) -> None:
        ram = _ram(selected=int(Tool.HOE), backpack=SEED_ITEM["potato"])
        world = WorldState(frame=0, ram=ram, info={}, obs=None)
        skill = SelectCarrySkill(wanted=SEED_ITEM["potato"])
        skill.reset(world)
        result = skill.step(world)
        self.assertEqual(result.status, TaskStatus.RUNNING)
        self.assertIsNotNone(result.action)

    def test_missing_tool_fails(self) -> None:
        world = WorldState(frame=0, ram=_ram(selected=0, backpack=0), info={}, obs=None)
        skill = SelectCarrySkill(wanted=int(Tool.HOE))
        skill.reset(world)
        self.assertEqual(skill.step(world).status, TaskStatus.FAILURE)

    def test_swaps_wait_when_input_locked(self) -> None:
        ram = _ram(selected=int(Tool.HOE), backpack=SEED_ITEM["potato"])
        ram[ADDR_INPUT_LOCK] = 0
        world = WorldState(frame=0, ram=ram, info={}, obs=None)
        skill = SelectCarrySkill(wanted=SEED_ITEM["potato"])
        skill.reset(world)
        result = skill.step(world)
        self.assertEqual(result.status, TaskStatus.RUNNING)
        self.assertNotIn("X", set(action_names(result.action.action)))


class UseToolUntilTileTests(unittest.TestCase):
    def _edge_world(self, *, py: int, facing: int) -> WorldState:
        """Can selected at the south edge of stand (20,26) facing the crop below."""
        ram = _ram(tile=(20, 26), tid=0x58, selected=int(Tool.WATERING_CAN))
        ram[ADDR_Y] = py & 0xFF
        ram[ADDR_Y + 1] = (py >> 8) & 0xFF
        ram[ADDR_DIR] = facing
        ram[ADDR_MAP + 27 * MAP_WIDTH + 20] = 0x58
        return WorldState(frame=0, ram=ram, info={}, obs=None)

    def test_water_backs_off_the_edge_before_face_tap(self) -> None:
        """run25 D30: stand (20,26) reached at y=431; a 1f DOWN tap crosses
        into the target tile (y=432), 'step off target' flips the face, and
        the pair loops to the timeout. Back off the shared edge first."""
        world = self._edge_world(py=431, facing=1)
        skill = water_until_wet_skill(target_tile=(20, 27), face="down", timeout=1200)
        skill.reset(world)
        result = skill.step(world)
        self.assertEqual(result.status, TaskStatus.RUNNING)
        self.assertIn("nudge off down edge", result.reason)
        self.assertEqual(set(action_names(result.action.action)), {"UP"})

    def test_water_taps_face_when_there_is_room(self) -> None:
        world = self._edge_world(py=424, facing=1)
        skill = water_until_wet_skill(target_tile=(20, 27), face="down", timeout=1200)
        skill.reset(world)
        result = skill.step(world)
        self.assertIn("tap face down", result.reason)

    def test_water_repeats_the_y_window_when_the_first_press_is_swallowed(self) -> None:
        """run26 D6: player_state was busy for 100+ frames after nav, the one
        20f Y window was eaten, and the skill idled to the 1200-step timeout.
        The window must recur until the tile flips."""
        ram = _ram(tile=(19, 30), tid=0x01, selected=int(Tool.WATERING_CAN))
        ram[ADDR_MAP + 29 * MAP_WIDTH + 19] = 0x5A
        ram[ADDR_DIR] = 1  # already facing up
        world = WorldState(frame=0, ram=ram, info={}, obs=None)
        skill = water_until_wet_skill(target_tile=(19, 29), face="up", timeout=1200)
        skill.reset(world)
        y_steps = []
        for i in range(1, 260):
            result = skill.step(world)
            self.assertEqual(result.status, TaskStatus.RUNNING)
            if "Y" in set(action_names(result.action.action)):
                y_steps.append(i)
        windows = sum(1 for a, b in zip(y_steps, y_steps[1:]) if b - a > 1) + 1
        self.assertGreaterEqual(windows, 3)

    def test_x_swap_pulses_instead_of_holding(self) -> None:
        """run27 D6: the can was in the backpack slot; a held X has a single
        rising edge, the farmer was busy for it, and the swap never came."""
        ram = _ram(tile=(19, 30), tid=0x01, selected=int(Tool.HOE), backpack=int(Tool.WATERING_CAN))
        ram[ADDR_MAP + 29 * MAP_WIDTH + 19] = 0x5A
        ram[ADDR_DIR] = 1
        world = WorldState(frame=0, ram=ram, info={}, obs=None)
        skill = water_until_wet_skill(target_tile=(19, 29), face="up", timeout=1200)
        skill.reset(world)
        pressed = []
        for _ in range(30):
            result = skill.step(world)
            self.assertIn("x-swap", result.reason)
            pressed.append("X" in set(action_names(result.action.action)))
        self.assertTrue(any(pressed))
        self.assertTrue(any(not p for p in pressed))
        edges = sum(1 for a, b in zip(pressed, pressed[1:]) if b and not a)
        self.assertGreaterEqual(edges, 3)

    def test_busy_player_state_is_waited_out_not_spent(self) -> None:
        """run28 D14: player_state 5 after nav drops buttons for 100+ frames.
        The face/give-up budgets must not run down while it lasts."""
        ram = _ram(tile=(17, 28), tid=0x01, selected=int(Tool.WATERING_CAN))
        ram[ADDR_MAP + 28 * MAP_WIDTH + 18] = 0x5A
        ram[ADDR_DIR] = 3
        ram[field_spec("player_state").address] = 5
        world = WorldState(frame=0, ram=ram, info={}, obs=None)
        skill = water_until_wet_skill(target_tile=(18, 28), face="right", timeout=1200)
        skill.reset(world)
        for _ in range(150):
            result = skill.step(world)
            self.assertEqual(result.status, TaskStatus.RUNNING)
            self.assertIn("wait player_state", result.reason)
        ram[field_spec("player_state").address] = 1
        result = skill.step(world)
        self.assertEqual(result.status, TaskStatus.RUNNING)
        self.assertNotIn("wait player_state", result.reason)

    def test_tool_swap_does_not_consume_the_facing_window(self) -> None:
        ram = _ram(tile=(14, 30), selected=int(Tool.HOE), backpack=int(Tool.WATERING_CAN))
        ram[ADDR_MAP + 29 * MAP_WIDTH + 14] = 0x5C
        ram[ADDR_DIR] = 3
        world = WorldState(frame=0, ram=ram, info={}, obs=None)
        skill = water_until_wet_skill(target_tile=(14, 29), face="up", timeout=1200)
        skill.reset(world)
        for _ in range(50):
            self.assertIn("x-swap", skill.step(world).reason)
        ram[ADDR_TOOL] = int(Tool.WATERING_CAN)
        result = skill.step(world)
        self.assertIn("face up", result.reason)
        self.assertNotIn("Y until", result.reason)

    def test_water_gives_up_when_the_face_never_lands(self) -> None:
        world = self._edge_world(py=424, facing=1)
        skill = water_until_wet_skill(target_tile=(20, 27), face="down", timeout=1200)
        skill.reset(world)
        result = None
        for _ in range(80):
            result = skill.step(world)
            if result.status != TaskStatus.RUNNING:
                break
        self.assertEqual(result.status, TaskStatus.FAILURE)
        self.assertIn("cannot face down", result.reason)

    def test_hoe_already_tilled_is_success(self) -> None:
        world = WorldState(
            frame=0,
            ram=_ram(tid=0x07, selected=int(Tool.HOE)),
            info={},
            obs=None,
        )
        skill = hoe_until_tilled_skill()
        skill.reset(world)
        self.assertEqual(skill.step(world).status, TaskStatus.SUCCESS)

    def test_hoe_watered_tilled_is_already_done(self) -> None:
        # D14: hoe_until_tilled timeout tid=0x08 at (12,28) after harvest.
        world = WorldState(
            frame=0,
            ram=_ram(tid=0x08, selected=int(Tool.HOE)),
            info={},
            obs=None,
        )
        skill = hoe_until_tilled_skill()
        skill.reset(world)
        self.assertEqual(skill.step(world).status, TaskStatus.SUCCESS)

    def test_hoe_on_weed_fails_fast(self) -> None:
        world = WorldState(
            frame=0,
            ram=_ram(tid=0x03, selected=int(Tool.HOE)),
            info={},
            obs=None,
        )
        skill = hoe_until_tilled_skill()
        skill.reset(world)
        result = skill.step(world)
        self.assertEqual(result.status, TaskStatus.FAILURE)
        self.assertIn("blocked", result.reason or "")

    def test_hoe_watches_faced_target_instead_of_stand_tile(self) -> None:
        ram = _ram(tile=(13, 29), tid=0x01, selected=int(Tool.HOE))
        ram[ADDR_MAP + 28 * MAP_WIDTH + 13] = 0x07
        world = WorldState(frame=0, ram=ram, info={}, obs=None)
        skill = hoe_until_tilled_skill(target_tile=(13, 28), face="up")
        skill.reset(world)

        result = skill.step(world)

        self.assertEqual(result.status, TaskStatus.SUCCESS)

    def test_hoe_holds_face_until_ram_direction_then_y(self) -> None:
        ram = _ram(tile=(13, 29), tid=0x01, selected=int(Tool.HOE))
        ram[ADDR_MAP + 28 * MAP_WIDTH + 13] = 0x01
        ram[ADDR_DIR] = 0
        world = WorldState(frame=0, ram=ram, info={}, obs=None)
        skill = hoe_until_tilled_skill(target_tile=(13, 28), face="up")
        skill.reset(world)
        first = skill.step(world)
        self.assertIn("UP", set(action_names(first.action.action)))
        self.assertNotIn("Y", set(action_names(first.action.action)))
        ram[ADDR_DIR] = 1
        for _ in range(6):
            settle = skill.step(world)
            self.assertNotIn("Y", set(action_names(settle.action.action)))
            self.assertNotIn("UP", set(action_names(settle.action.action)))
        y_press = skill.step(world)
        self.assertIn("Y", set(action_names(y_press.action.action)))
        self.assertNotIn("UP", set(action_names(y_press.action.action)))

    def test_hoe_face_is_a_tap_not_a_hold(self) -> None:
        ram = _ram(tile=(13, 29), tid=0x01, selected=int(Tool.HOE))
        ram[ADDR_MAP + 28 * MAP_WIDTH + 13] = 0x01
        ram[ADDR_DIR] = 0
        world = WorldState(frame=0, ram=ram, info={}, obs=None)
        skill = hoe_until_tilled_skill(target_tile=(13, 28), face="up")
        skill.reset(world)
        first = skill.step(world)
        self.assertIn("UP", set(action_names(first.action.action)))
        second = skill.step(world)
        self.assertNotIn("UP", set(action_names(second.action.action)))
        self.assertNotIn("Y", set(action_names(second.action.action)))

    def test_hoe_steps_off_the_target_tile(self) -> None:
        ram = _ram(tile=(13, 28), tid=0x01, selected=int(Tool.HOE))
        ram[ADDR_DIR] = 1
        world = WorldState(frame=0, ram=ram, info={}, obs=None)
        skill = hoe_until_tilled_skill(target_tile=(13, 28), face="up")
        skill.reset(world)
        result = skill.step(world)
        self.assertEqual(result.status, TaskStatus.RUNNING)
        self.assertIn("DOWN", set(action_names(result.action.action)))
        self.assertIn("step off target", result.reason or "")

    def test_hoe_waits_when_input_locked(self) -> None:
        ram = _ram(tile=(13, 29), tid=0x01, selected=int(Tool.HOE))
        ram[ADDR_MAP + 28 * MAP_WIDTH + 13] = 0x01
        ram[ADDR_INPUT_LOCK] = 0
        world = WorldState(frame=0, ram=ram, info={}, obs=None)
        skill = hoe_until_tilled_skill(target_tile=(13, 28), face="up")
        skill.reset(world)
        result = skill.step(world)
        self.assertEqual(result.status, TaskStatus.RUNNING)
        self.assertNotIn("Y", set(action_names(result.action.action)))

    def test_plant_succeeds_when_bag_spent_before_tile_updates(self) -> None:
        ram = _ram(
            tile=(13, 28),
            tid=0x07,
            selected=SEED_ITEM["potato"],
            backpack=int(Tool.HOE),
        )
        world = WorldState(frame=0, ram=ram, info={}, obs=None)
        skill = plant_until_crop_skill(target_tile=(13, 28))
        skill.reset(world)
        first = skill.step(world)
        self.assertEqual(first.status, TaskStatus.RUNNING)
        ram[ADDR_TOOL] = 0
        done = skill.step(world)
        self.assertEqual(done.status, TaskStatus.SUCCESS)
        self.assertIn("bag spent", done.reason or "")

    def test_plant_on_weed_fails_fast(self) -> None:
        world = WorldState(
            frame=0,
            ram=_ram(tid=0x03, selected=SEED_ITEM["potato"]),
            info={},
            obs=None,
        )
        skill = plant_until_crop_skill()
        skill.reset(world)
        result = skill.step(world)
        self.assertEqual(result.status, TaskStatus.FAILURE)
        self.assertIn("blocked", result.reason or "")

    def test_plant_already_crop_is_success(self) -> None:
        world = WorldState(
            frame=0,
            ram=_ram(tid=PLANTED_DRY, selected=SEED_ITEM["potato"]),
            info={},
            obs=None,
        )
        skill = plant_until_crop_skill()
        skill.reset(world)
        self.assertEqual(skill.step(world).status, TaskStatus.SUCCESS)


class PocketPlantComposeTests(unittest.TestCase):
    def test_establish_sequence_hoes_ring_then_plants_plot(self) -> None:
        seq = farm_pocket_plant_skill(include_water=False)
        self.assertEqual(seq.name, "pocket_plant_plot")
        names = [t.name for t in seq.tasks]
        self.assertEqual(names[0], "fence_jump_toss")
        self.assertLess(
            names.index("nav_pocket_hoe_stand"), names.index("select_carry_0x02")
        )
        self.assertLess(
            names.index("select_carry_0x02"), names.index("hoe_until_tilled")
        )
        hoe_steps = [t for t in seq.tasks if t.name == "hoe_until_tilled"]
        self.assertEqual(len(hoe_steps), PLOT_RING_SIZE)
        self.assertEqual(len(hoe_plan(WEST_POCKET_PLANT_CENTER)), PLOT_RING_SIZE)
        hoe_targets = {t.target_tile for t in hoe_steps}
        self.assertNotIn(WEST_POCKET_PLANT_CENTER, hoe_targets)
        self.assertEqual(
            hoe_targets,
            {target for target, _stand, _face in hoe_plan(WEST_POCKET_PLANT_CENTER)},
        )
        self.assertIn("plant_until_plot", names)
        self.assertNotIn("plant_until_crop", names)
        self.assertLess(names.index("hoe_until_tilled"), names.index("nav_pocket_plant"))
        self.assertLess(names.index("nav_pocket_plant"), names.index("plant_until_plot"))
        self.assertNotIn("water_until_wet", names)
        self.assertTrue(all("record" not in n for n in names))

    def test_hoe_only_skips_plant(self) -> None:
        seq = farm_pocket_plant_skill(include_plant=False)
        names = [t.name for t in seq.tasks]
        self.assertEqual(sum(1 for n in names if n == "hoe_until_tilled"), PLOT_RING_SIZE)
        self.assertNotIn("plant_until_plot", names)
        self.assertNotIn("nav_pocket_plant", names)

    def test_hoe_stand_px_nudges_away_from_target(self) -> None:
        cx, cy = 13 * TILE_SIZE + 8, 30 * TILE_SIZE + 8
        self.assertEqual(hoe_stand_px((13, 30), "up"), (cx, cy))
        self.assertEqual(hoe_stand_px((13, 29), "up"), (13 * TILE_SIZE + 8, 29 * TILE_SIZE + 8 + 5))
        self.assertEqual(hoe_stand_px((15, 27), "left"), (15 * TILE_SIZE + 8 + 5, 27 * TILE_SIZE + 8))

    def test_hoe_ring_skills_match_hoe_plan(self) -> None:
        skills = pocket_hoe_ring_skills(WEST_POCKET_PLANT_CENTER)
        self.assertEqual(len(skills), PLOT_RING_SIZE * 2)
        self.assertTrue(all(s.name.startswith("nav_hoe_ring_") for s in skills[0::2]))
        self.assertEqual(skills[0].name, "nav_hoe_ring_0_right")
        self.assertEqual(skills[0].radius, _RING_NAV_RADIUS)
        self.assertEqual(skills[0].soft_radius, _RING_NAV_SOFT_RADIUS)
        self.assertEqual([s.name for s in skills[1::2]], ["hoe_until_tilled"] * PLOT_RING_SIZE)

    def test_face_down_stand_radius_covers_south_approach(self) -> None:
        # Run7 D15: farmer on the notch (209,457) vs stand center (216,456).
        # Chebyshev 7 missed radius 3 around the 5px-north nudge. Center ±7
        # arrives on-tile and rejects the south neighbor (the hoe target).
        stand = (13, 28)
        skills = pocket_hoe_ring_skills(WEST_POCKET_PLANT_CENTER)
        down = next(s for s in skills[0::2] if s.name.endswith("_down"))
        # A face-down stand is north of its target; pick any ring nav and
        # check the geometry against the live D15 pose + tile math.
        center = (stand[0] * TILE_SIZE + 8, stand[1] * TILE_SIZE + 8)
        south_edge = (center[0], stand[1] * TILE_SIZE + 15)
        post_harvest = (209, 457)
        cheb = lambda a, b: max(abs(a[0] - b[0]), abs(a[1] - b[1]))
        self.assertEqual(down.radius, _RING_NAV_RADIUS)
        self.assertEqual(down.soft_radius, _RING_NAV_SOFT_RADIUS)
        self.assertLessEqual(cheb(post_harvest, center), _RING_NAV_RADIUS)
        self.assertLessEqual(cheb(south_edge, center), _RING_NAV_SOFT_RADIUS)
        target_near = (center[0], (stand[1] + 1) * TILE_SIZE)
        self.assertGreater(cheb(target_near, center), _RING_NAV_SOFT_RADIUS)
        # Away-neighbor (west of a face-right stand) must also stay out —
        # radius 10 around hoe_stand_px landed on (17,29) for target (19,29).
        right_stand = (18, 29)
        right_center = (
            right_stand[0] * TILE_SIZE + 8,
            right_stand[1] * TILE_SIZE + 8,
        )
        west_neighbor = (282, 474)  # live miss pos, tile (17, 29)
        self.assertGreater(
            cheb(west_neighbor, right_center), _RING_NAV_RADIUS
        )

    def test_hoe_stand_nav_leaves_shed_door_south_past_the_facade(self) -> None:
        ram = _ram(tile=(26, 30), tid=0x01)
        ram[ADDR_TILEMAP] = 0x00
        py = 30 * TILE_SIZE + 4
        ram[ADDR_Y] = py & 0xFF
        ram[ADDR_Y + 1] = (py >> 8) & 0xFF
        world = WorldState(frame=0, ram=ram, info={}, obs=None)
        skill = farm_nav_pocket_hoe_stand_skill()
        skill.reset(world)
        first = skill.step(world)
        self.assertEqual(first.status, TaskStatus.RUNNING)
        self.assertIn("DOWN", set(action_names(first.action.action)))
        py = 30 * TILE_SIZE + 8
        ram[ADDR_Y] = py & 0xFF
        ram[ADDR_Y + 1] = (py >> 8) & 0xFF
        second = skill.step(world)
        self.assertEqual(second.status, TaskStatus.RUNNING)
        self.assertIn("DOWN", set(action_names(second.action.action)))
        self.assertNotIn("UP", set(action_names(second.action.action)))

    def test_hoe_stand_nav_fails_inside_shed(self) -> None:
        ram = _ram()
        ram[ADDR_TILEMAP] = 0x26
        world = WorldState(frame=0, ram=ram, info={}, obs=None)
        skill = farm_nav_pocket_hoe_stand_skill()
        skill.reset(world)
        result = skill.step(world)
        self.assertEqual(result.status, TaskStatus.FAILURE)
        self.assertIn("left map", result.reason or "")

    def test_include_water_uses_eight_ring(self) -> None:
        seq = farm_pocket_plant_skill(include_water=True)
        names = [t.name for t in seq.tasks]
        self.assertIn("plant_until_plot", names)
        self.assertIn("pocket_water_ring", names)
        self.assertEqual(names.count("water_until_wet"), 0)
        water = next(t for t in seq.tasks if t.name == "pocket_water_ring")
        water_names = [t.name for t in water.tasks]
        self.assertEqual(
            sum(1 for n in water_names if n == "water_until_wet"), PLOT_RING_SIZE
        )

    def test_hoe_ring_never_stands_on_well_no_go(self) -> None:
        cx, cy = WEST_POCKET_PLANT_CENTER
        skills = pocket_hoe_ring_skills((cx, cy))
        hoes = skills[1::2]
        navs = skills[0::2]
        stands = []
        for nav in navs:
            px, py = nav.target_px
            stands.append((px // TILE_SIZE, py // TILE_SIZE))
        self.assertNotIn((15, 27), stands)
        for stand in stands:
            self.assertNotIn(stand, FARM_NO_GO_TILES)
        self.assertEqual(
            {h.target_tile for h in hoes},
            {target for target, _stand, _face in hoe_plan((cx, cy))},
        )
        well_target = (cx + 1, cy - 1)
        well_hoe = next(h for h in hoes if h.target_tile == well_target)
        self.assertEqual(well_hoe.face, "up")
        well_nav = skills[list(skills).index(well_hoe) - 1]
        self.assertEqual(
            (well_nav.target_px[0] // TILE_SIZE, well_nav.target_px[1] // TILE_SIZE),
            (14, 28),
        )
        stand, face = remap_pocket_hoe_stand((cx, cy), well_target, (15, 27), "left")
        self.assertEqual((stand, face), ((14, 28), "up"))
        fence_stand, fence_face = remap_pocket_hoe_stand(
            (cx, cy), (cx, cy + 1), (cx, cy + 2), "up"
        )
        self.assertEqual((fence_stand, fence_face), ((cx - 1, cy + 1), "right"))
        east_bottom = (cx + 1, cy + 1)
        east_hoe = next(h for h in hoes if h.target_tile == east_bottom)
        self.assertEqual(east_hoe.face, "right")
        east_nav = skills[list(skills).index(east_hoe) - 1]
        self.assertEqual(
            (east_nav.target_px[0] // TILE_SIZE, east_nav.target_px[1] // TILE_SIZE),
            (cx, cy + 1),
        )
        self.assertNotIn((cx + 2, cy + 1), stands)
        self.assertTrue(all(stand[1] < 30 for stand in stands))
        east_stand, east_face = remap_pocket_hoe_stand(
            (cx, cy), east_bottom, (cx + 2, cy + 1), "left"
        )
        self.assertEqual((east_stand, east_face), ((cx, cy + 1), "right"))
        left_mid = (cx - 1, cy)
        left_hoe = next(h for h in hoes if h.target_tile == left_mid)
        self.assertEqual(left_hoe.face, "left")
        left_nav = skills[list(skills).index(left_hoe) - 1]
        self.assertEqual(
            (left_nav.target_px[0] // TILE_SIZE, left_nav.target_px[1] // TILE_SIZE),
            (cx, cy),
        )
        up_stand_ys = [
            nav.target_px[1] // TILE_SIZE
            for nav in navs
            if nav.name.endswith("_up")
        ]
        self.assertTrue(all(y < 29 for y in up_stand_ys))
        left_stand, left_face = remap_pocket_hoe_stand(
            (cx, cy), left_mid, (cx - 2, cy), "right"
        )
        self.assertEqual((left_stand, left_face), ((cx, cy), "left"))

    def test_pocket_water_ring_waters_eight_skips_center(self) -> None:
        cx, cy = WEST_POCKET_PLANT_CENTER
        skills = pocket_water_ring_skills((cx, cy))
        waters = [s for s in skills if s.name == "water_until_wet"]
        self.assertEqual(len(waters), PLOT_RING_SIZE)
        targets = {s.target_tile for s in waters}
        self.assertNotIn((cx, cy), targets)
        self.assertEqual(targets, set(plot_tiles((cx, cy), include_center=False)))
        expected = {
            ((cx + tdx, cy + tdy), face)
            for tdx, tdy, _sdx, _sdy, face in WATER_PLAN_CENTER
            if (tdx, tdy) != (0, 0)
        }
        self.assertEqual({(s.target_tile, s.face) for s in waters}, expected)
        seq = farm_pocket_water_skill()
        self.assertEqual(seq.name, "pocket_water_ring")
        names = [t.name for t in seq.tasks]
        self.assertEqual(sum(1 for n in names if n == "water_until_wet"), PLOT_RING_SIZE)
        self.assertIn("nav_pocket_plant", names)
        self.assertIn(f"select_carry_0x{int(Tool.WATERING_CAN):02X}", names)
        self.assertLess(
            names.index("ensure_can_filled"), names.index("nav_pocket_plant")
        )
        self.assertLess(
            names.index(f"select_carry_0x{int(Tool.WATERING_CAN):02X}"),
            names.index("ensure_can_filled"),
        )

    def test_ensure_can_filled_skips_when_already_full(self) -> None:
        ram = _ram(selected=int(Tool.WATERING_CAN))
        ram[0x0926] = 20
        world = WorldState(frame=0, ram=ram, info={}, obs=None)
        skill = EnsureCanFilledTask()
        skill.reset(world)
        result = skill.step(world)
        self.assertEqual(result.status, TaskStatus.SUCCESS)
        self.assertIn("can=20", result.reason or "")

    def test_water_until_wet_on_target_succeeds(self) -> None:
        ram = _ram(tile=(13, 28), tid=0x01, selected=int(Tool.WATERING_CAN))
        ram[ADDR_MAP + 27 * MAP_WIDTH + 13] = PLANTED_WET
        world = WorldState(frame=0, ram=ram, info={}, obs=None)
        from harvest.tasks.crop_skills import water_until_wet_skill

        skill = water_until_wet_skill(target_tile=(13, 27), face="up")
        skill.reset(world)
        self.assertEqual(skill.step(world).status, TaskStatus.SUCCESS)
        self.assertEqual(count_ring_wet(ram, WEST_POCKET_PLANT_CENTER), 1)


class PlantPlotSkillTests(unittest.TestCase):
    def test_counts_ring_not_center(self) -> None:
        ram = _ram(tile=(13, 28), tid=0x01, selected=SEED_ITEM["potato"])
        cx, cy = WEST_POCKET_PLANT_CENTER
        for tx, ty in plot_tiles((cx, cy), include_center=False):
            ram[ADDR_MAP + ty * MAP_WIDTH + tx] = PLANTED_DRY
        ram[ADDR_MAP + cy * MAP_WIDTH + cx] = 0x01
        self.assertEqual(count_ring_planted(ram, (cx, cy)), PLOT_RING_SIZE)

    def test_eight_ring_tiles_is_success(self) -> None:
        ram = _ram(tile=(13, 28), tid=0x01, selected=SEED_ITEM["potato"])
        cx, cy = WEST_POCKET_PLANT_CENTER
        for tx, ty in plot_tiles((cx, cy), include_center=False):
            ram[ADDR_MAP + ty * MAP_WIDTH + tx] = PLANTED_DRY
        world = WorldState(frame=0, ram=ram, info={}, obs=None)
        skill = plant_until_plot_skill()
        skill.reset(world)
        result = skill.step(world)
        self.assertEqual(result.status, TaskStatus.SUCCESS)
        self.assertIn("planted=8", result.reason or "")

    def test_bag_spent_with_two_tiles_is_failure(self) -> None:
        ram = _ram(
            tile=(13, 28),
            tid=0x01,
            selected=SEED_ITEM["potato"],
            backpack=int(Tool.HOE),
        )
        cx, cy = WEST_POCKET_PLANT_CENTER
        ram[ADDR_MAP + (cy + 1) * MAP_WIDTH + cx] = PLANTED_DRY
        ram[ADDR_MAP + cy * MAP_WIDTH + cx] = PLANTED_DRY
        world = WorldState(frame=0, ram=ram, info={}, obs=None)
        skill = PlantPlotSkill()
        skill.reset(world)
        first = skill.step(world)
        self.assertEqual(first.status, TaskStatus.RUNNING)
        ram[ADDR_TOOL] = 0
        ram[ADDR_TOOL_BACKPACK] = int(Tool.HOE)
        done = skill.step(world)
        self.assertEqual(done.status, TaskStatus.FAILURE)
        self.assertIn("bag spent planted=1", done.reason or "")


class SecondPocketPlotTests(unittest.TestCase):
    """rr-20w.3 D3: the second potato ring beside the D2 rows (19,28)."""

    def _field_ram(self, *, west_planted=False) -> np.ndarray:
        from harvest.tasks.crop_geometry import UNTILLED

        ram = np.zeros(ADDR_MAP + MAP_WIDTH * MAP_WIDTH, dtype=np.uint8)
        # West field tillable; the x21 column is a 0xA8 bank wall.
        for y in range(20, 32):
            for x in range(9, 22):
                ram[ADDR_MAP + y * MAP_WIDTH + x] = UNTILLED
        # South field (rings 3-6) is open soil too.
        for y in range(32, 41):
            for x in range(20, 30):
                ram[ADDR_MAP + y * MAP_WIDTH + x] = UNTILLED
        for y in range(20, 32):
            ram[ADDR_MAP + y * MAP_WIDTH + 21] = 0xA8
        for y in (26, 27):
            for x in (15, 16, 17):
                ram[ADDR_MAP + y * MAP_WIDTH + x] = 0xA1  # well body
        if west_planted:
            for x, y in plot_tiles((13, 28), include_center=False):
                ram[ADDR_MAP + y * MAP_WIDTH + x] = PLANTED_DRY
        ram[ADDR_INPUT_LOCK] = 1
        return ram

    def test_second_center_is_registered(self) -> None:
        from harvest.maps.farm_pond import (
            POCKET_PLANT_CENTERS,
            SECOND_POCKET_PLANT_CENTER,
            ring_layout_name,
        )

        self.assertEqual(SECOND_POCKET_PLANT_CENTER, (19, 28))
        self.assertIn(SECOND_POCKET_PLANT_CENTER, POCKET_PLANT_CENTERS)
        second = {"legacy": (9, 35), "blocks": (8, 35), "cshape": (8, 35)}.get(ring_layout_name(), (19, 28))
        self.assertEqual(POCKET_PLANT_CENTERS[:2], ((13, 28), second))
        self.assertGreaterEqual(len(POCKET_PLANT_CENTERS), 4)

    def test_ring_sites_do_not_overlap_or_touch_the_pasture(self) -> None:
        from harvest.maps.farm_pond import POCKET_PLANT_CENTERS
        from harvest.tasks.grass_planter import PASTURE_BOUNDS

        px0, py0, px1, py1 = PASTURE_BOUNDS
        centers = list(POCKET_PLANT_CENTERS)
        self.assertEqual(len(centers), len(set(centers)))
        for i, (ax, ay) in enumerate(centers):
            # 5x5 footprint (ring + hoe stands) clear of the pasture rect.
            self.assertFalse(
                px0 - 2 <= ax <= px1 + 2 and py0 - 2 <= ay <= py1 + 2, (ax, ay)
            )
            for bx, by in centers[i + 1:]:
                # Neighbours keep at least a 1-tile lane between 3x3 rings.
                self.assertTrue(abs(ax - bx) >= 4 or abs(ay - by) >= 4, ((ax, ay), (bx, by)))

    def test_next_center_and_water_center_follow_planted_rings(self) -> None:
        from harvest.maps.farm_pond import (
            next_unplanted_pocket_center,
            pocket_water_center,
        )

        empty = self._field_ram()
        self.assertEqual(next_unplanted_pocket_center(empty), (13, 28))
        self.assertEqual(pocket_water_center(empty), (13, 28))

        from harvest.maps.farm_pond import POCKET_PLANT_CENTERS

        west = self._field_ram(west_planted=True)
        self.assertEqual(next_unplanted_pocket_center(west), POCKET_PLANT_CENTERS[1])
        self.assertEqual(pocket_water_center(west), (13, 28))

    def test_pocket_plant_target_is_west_center_when_rings_are_bare(self) -> None:
        from harvest.maps.farm_pond import (
            next_unplanted_pocket_center,
            pocket_plant_target,
        )

        self.assertEqual(pocket_plant_target(self._field_ram()), (13, 28))
        self.assertEqual(
            next_unplanted_pocket_center(self._field_ram()), (13, 28)
        )
        # No RAM -> no capacity fact -> None (callers default the flag True).
        self.assertIsNone(pocket_plant_target(None))
        self.assertIsNone(next_unplanted_pocket_center(None))

    def test_pocket_plant_target_is_none_when_every_ring_is_full(self) -> None:
        from harvest.maps.farm_pond import (
            next_unplanted_pocket_center,
            pocket_plant_target,
        )

        from harvest.maps.farm_pond import POCKET_PLANT_CENTERS

        ram = self._field_ram(west_planted=True)
        for center in POCKET_PLANT_CENTERS[1:]:
            for x, y in plot_tiles(center, include_center=False):
                ram[ADDR_MAP + y * MAP_WIDTH + x] = 0x56  # grown potato
        self.assertIsNone(pocket_plant_target(ram))
        self.assertIsNone(next_unplanted_pocket_center(ram))

    def test_pocket_plant_target_is_none_when_ring_has_no_bare_capacity(self) -> None:
        from harvest.maps.farm_pond import pocket_plant_target

        from harvest.maps.farm_pond import POCKET_PLANT_CENTERS

        ram = self._field_ram(west_planted=True)
        for center in POCKET_PLANT_CENTERS:
            if center in {(13, 28), (19, 28)}:
                continue
            for x, y in plot_tiles(center, include_center=False):
                ram[ADDR_MAP + y * MAP_WIDTH + x] = 0x56
        ring = plot_tiles((19, 28), include_center=False)
        for x, y in ring[:6]:
            ram[ADDR_MAP + y * MAP_WIDTH + x] = 0x56  # 6/8 grown crops
        for x, y in ring[6:]:
            ram[ADDR_MAP + y * MAP_WIDTH + x] = 0xA1  # boxed-in structure tiles
        # 6/8 planted but 0 sowable tiles left -> cannot receive the rest.
        self.assertIsNone(pocket_plant_target(ram))

    def test_establish_sequence_targets_the_second_ring(self) -> None:
        seq = farm_pocket_plant_skill(center=(19, 28))
        hoe_steps = [t for t in seq.tasks if t.name == "hoe_until_tilled"]
        self.assertEqual(
            {t.target_tile for t in hoe_steps},
            {target for target, _s, _f in hoe_plan((19, 28))},
        )
        plant = next(t for t in seq.tasks if t.name == "plant_until_plot")
        self.assertEqual(plant.center, (19, 28))
        nav_stand = next(t for t in seq.tasks if t.name == "nav_pocket_hoe_stand")
        self.assertEqual(
            (nav_stand.target_px[0] // TILE_SIZE, nav_stand.target_px[1] // TILE_SIZE),
            (19, 26),
        )

    def test_ram_remap_skips_the_x21_bank_wall(self) -> None:
        ram = self._field_ram()
        # Without ram the east-column stand stays on the 0xA8 bank column.
        legacy, _ = remap_pocket_hoe_stand((19, 28), (20, 27), (21, 27), "left")
        self.assertEqual(legacy, (21, 27))
        # With ram the stand moves off x21 onto a real tillable tile, north face.
        stand, face = remap_pocket_hoe_stand(
            (19, 28), (20, 27), (21, 27), "left", ram
        )
        self.assertNotEqual(stand[0], 21)
        self.assertEqual(abs(stand[0] - 20) + abs(stand[1] - 27), 1)

    def test_hoe_ring_navs_land_on_walkable_tiles(self) -> None:
        ram = self._field_ram()
        skills = pocket_hoe_ring_skills((19, 28), ram=ram)
        navs = skills[0::2]
        for nav in navs:
            sx = nav.target_px[0] // TILE_SIZE
            sy = nav.target_px[1] // TILE_SIZE
            self.assertNotEqual(sx, 21, f"stand {sx,sy} on the x21 bank")
            self.assertLess(sy, 30, f"stand {sx,sy} on the fence lip")

    def test_ram_skips_already_tilled_or_crop_ring_tiles(self) -> None:
        from harvest.tasks.crop_geometry import WATERED_TILLED

        ram = self._field_ram()
        ring = plot_tiles((13, 28), include_center=False)
        for x, y in ring[:3]:
            ram[ADDR_MAP + y * MAP_WIDTH + x] = WATERED_TILLED
        ram[ADDR_MAP + ring[3][1] * MAP_WIDTH + ring[3][0]] = 0x56
        skills = pocket_hoe_ring_skills((13, 28), ram=ram)
        hoes = skills[1::2]
        self.assertEqual(len(hoes), 4)
        skipped = set(ring[:4])
        self.assertTrue(all(h.target_tile not in skipped for h in hoes))


class HoeUntilTilledCropGuardTests(unittest.TestCase):
    """A growing crop must never be hoed (rr-20w.3 safety net)."""

    def test_hoe_until_tilled_succeeds_immediately_on_a_grown_crop(self) -> None:
        ram = _ram(tile=(13, 28), tid=0x01, selected=int(Tool.HOE))
        ram[ADDR_MAP + 27 * MAP_WIDTH + 13] = 0x56  # target has sprouted a crop
        world = WorldState(frame=0, ram=ram, info={}, obs=None)
        skill = hoe_until_tilled_skill(target_tile=(13, 27), face="up")
        skill.reset(world)
        result = skill.step(world)
        self.assertEqual(result.status, TaskStatus.SUCCESS)
        self.assertIn("already crop", result.reason or "")


class BestEffortSkipTests(unittest.TestCase):
    def test_failed_group_skips_without_aborting_the_next_stand(self) -> None:
        from harvest.tasks.skills import BestEffortSkill, sequence_skills

        class _Scripted:
            def __init__(self, name: str, status: TaskStatus, reason: str) -> None:
                self.name = name
                self._status = status
                self._reason = reason

            def reset(self, _world) -> None:
                return None

            def can_start(self, _world) -> bool:
                return True

            def step(self, _world) -> TaskResult:
                return TaskResult(status=self._status, reason=self._reason)

        world = WorldState(frame=0, ram=_ram(), info={}, obs=None)
        skipped_group = BestEffortSkill(
            name="stand_a",
            tasks=(_Scripted("nav", TaskStatus.FAILURE, "no path"),),
        )
        skipped_group.reset(world)
        skipped = skipped_group.step(world)
        self.assertTrue(skipped_group.skipped)
        self.assertTrue((skipped.reason or "").startswith("stand_a skipped:"), skipped.reason)
        self.assertNotIn("complete", skipped.reason or "")
        # SUCCESS is only the continue token; the reason is the skip.
        self.assertEqual(skipped.status, TaskStatus.SUCCESS)

        nxt = BestEffortSkill(
            name="stand_b",
            tasks=(_Scripted("wet", TaskStatus.SUCCESS, "watered"),),
        )
        seq = sequence_skills("crop_water", skipped_group, nxt, idle_between=False)
        seq.reset(world)
        done = seq.step(world)
        self.assertEqual(done.status, TaskStatus.SUCCESS)
        self.assertTrue(skipped_group.skipped)
        self.assertFalse(nxt.skipped)


class WaterStandArrivalTests(unittest.TestCase):
    """Chebyshev 33 is the tile past a stand that can face the crop."""

    def _world_at(self, px: int, py: int, *, dry: bool) -> WorldState:
        ram = _ram(tile=(13, 28), tid=0x01)
        ram[ADDR_TILEMAP] = 0x00
        ram[ADDR_X] = px & 0xFF
        ram[ADDR_X + 1] = (px >> 8) & 0xFF
        ram[ADDR_Y] = py & 0xFF
        ram[ADDR_Y + 1] = (py >> 8) & 0xFF
        if dry:
            ram[ADDR_MAP + 27 * MAP_WIDTH + 13] = 0x54
        return WorldState(frame=0, ram=ram, info={}, obs=None)

    def test_nav_crop_rejects_33px_water_stand(self) -> None:
        from harvest.planner.tasks.navigation import WATER_STAND_ARRIVE_PX, NavTask
        from harvest.tasks.nav import Point

        center = (13 * TILE_SIZE + 8, 28 * TILE_SIZE + 8)
        world = self._world_at(center[0] + 33, center[1], dry=True)
        task = NavTask(
            name="nav_NAV_CROP",
            target_px=Point(center[0], center[1]),
            radius=28,
            soft_radius=64,
            soft_stasis=90,
            timeout=9000,
        )
        task.reset(world)
        task._water_repaths = 1
        task._navigator.stasis = 90
        result = task.step(world)
        dist = task._distance_to_target()
        self.assertEqual(dist, 33)
        self.assertLess(WATER_STAND_ARRIVE_PX, 33)
        self.assertFalse(task._soft_arrived(world.ram))
        self.assertEqual(result.status, TaskStatus.FAILURE)
        self.assertNotIn("soft arrived", result.reason or "")
        self.assertIn("dist=33", result.reason or "")
        self.assertIn(f"limit={WATER_STAND_ARRIVE_PX}", result.reason or "")

        # Same miss is still a soft arrive for a non-water hop.
        other = self._world_at(center[0] + 33, center[1], dry=False)
        plain = NavTask(
            name="nav_home",
            target_px=Point(center[0], center[1]),
            radius=28,
            soft_radius=64,
            soft_stasis=90,
            timeout=9000,
        )
        plain.reset(other)
        plain._navigator.stasis = 90
        arrived = plain.step(other)
        self.assertEqual(arrived.status, TaskStatus.SUCCESS)
        self.assertIn("soft arrived", arrived.reason or "")
        self.assertIn("dist=33", arrived.reason or "")

    def test_nav_crop_repaths_33px_miss_onto_stand_within_23(self) -> None:
        """Same-day retarget. A 33px sealed center is not a soft arrive."""
        from harvest.planner.tasks.navigation import WATER_STAND_ARRIVE_PX, NavTask
        from harvest.tasks.nav import Point

        self.assertEqual(WATER_STAND_ARRIVE_PX, 23)
        center = (13 * TILE_SIZE + 8, 28 * TILE_SIZE + 8)
        world = self._world_at(center[0] + 33, center[1], dry=True)
        task = NavTask(
            name="nav_NAV_CROP",
            target_px=Point(center[0], center[1]),
            radius=28,
            soft_radius=64,
            soft_stasis=90,
            timeout=9000,
        )
        task.reset(world)
        task._water_repaths = 0
        task._navigator.stasis = 90
        result = task.step(world)
        dist = task._distance_to_target()
        self.assertNotEqual(result.status, TaskStatus.FAILURE, result.reason)
        self.assertNotIn("soft arrived", result.reason or "")
        self.assertLessEqual(dist, WATER_STAND_ARRIVE_PX)
        self.assertNotEqual((int(task.target_px.x), int(task.target_px.y)), center)
        self.assertEqual(task._water_repaths, 1)


if __name__ == "__main__":
    unittest.main()
