"""Unit tests for the Year-1-upward speed, reliability, and C-shape layout overhaul."""
from __future__ import annotations

import numpy as np

from harvest.core.tile_catalog import Tool
from harvest.maps import farm_pond
from harvest.maps.map_routes import ROUTES
from harvest.planner import livestock_econ as econ
from harvest.planner.day_phase_catalog import pasture_day_phases
from harvest.planner.day_phase_cow import ENTER_BARN_PHASE, NAV_TO_BARN_PHASE
from harvest.planner.day_phase_registry import TaskBuildContext, _build_multi_nav
from harvest.planner.day_phase_types import PhaseSpec
from harvest.planner.day_plan_orchestrator import DayPlanTask
from harvest.planner.tasks.home import HouseUpgradeTask, pending_house_gold
from harvest.planner.tasks.inventory_exit import ExitToFarmTask
from harvest.planner.tasks.inventory_shed import EnsureAnimalToolsTask, EnsureCarryToolTask
from harvest.tasks.crop_geometry import hoe_plan
from harvest.tasks.grass_planter import GrassPlantTask, PASTURE_BOUNDS
from retro_harness import TaskStatus
from tests.day_plan_test_helpers import make_world, set_player_pos
from tests.test_run_strategy import set_field


def _ram(**fields) -> np.ndarray:
    data = np.zeros(0x20000, dtype=np.uint8)
    for key, val in fields.items():
        set_field(data, key, val)
    return data


def test_ensure_animal_tools_stays_in_shed_after_first_tool():
    world = make_world(0x00)
    set_field(world.ram, "year", 2)
    world.ram[0x0921] = int(Tool.WATERING_CAN)
    world.ram[0x0923] = int(Tool.HOE)
    task = EnsureAnimalToolsTask()
    task.reset(world)
    res = task.step(world)
    assert res.status == TaskStatus.RUNNING
    assert isinstance(task._task, EnsureCarryToolTask)
    assert task._task.tool_id == int(Tool.BRUSH)
    assert task._task.exit_when_done is False

    # Once brush is carried in backpack, fetching the second tool exits the shed.
    world.ram[0x0921] = int(Tool.HOE)
    world.ram[0x0923] = int(Tool.BRUSH)
    task2 = EnsureAnimalToolsTask()
    task2.reset(world)
    res2 = task2.step(world)
    assert res2.status == TaskStatus.RUNNING
    assert isinstance(task2._task, EnsureCarryToolTask)
    assert task2._task.tool_id == int(Tool.MILKER)
    assert task2._task.exit_when_done is True


def test_shed_to_barn_route_selected_near_shed_without_west_detour():
    world = make_world(0x00)
    set_field(world.ram, "year", 2)
    set_player_pos(world.ram, 424, 489)
    ctx = TaskBuildContext(seed_type="potato", tasks_dir="", state_name=None, policy=None)
    nav = _build_multi_nav(ctx, NAV_TO_BARN_PHASE, world)
    assert nav is not None
    assert nav.waypoints == ROUTES["shed_to_barn"]
    assert all(wp.target_px[0] >= 329 for wp in nav.waypoints)
    assert nav.initial_settle_frames == 0
    from harvest.planner.day_phase_registry import _build_directional_transition
    assert _build_directional_transition(ctx, ENTER_BARN_PHASE, world).settle_frames == 15
    set_field(world.ram, "year", 0)
    assert _build_directional_transition(ctx, ENTER_BARN_PHASE, world).settle_frames == 45
    set_field(world.ram, "year", 2)

    # From house front, original farm_to_barn still runs.
    set_player_pos(world.ram, 136, 360)
    nav_house = _build_multi_nav(ctx, NAV_TO_BARN_PHASE, world)
    assert nav_house.waypoints == ROUTES["farm_to_barn"]


def test_house_upgrade_debit_blocks_unaffordable_cow_buy_y2sud6(monkeypatch):
    monkeypatch.setenv("HARVEST_STRATEGY", "score_herd")
    monkeypatch.setenv("HARVEST_FAST_ALL_YEARS", "1")
    # Exact Y2SuD6 scenario: married, house 1 done, carpenter visit pending (0x40),
    # wallet 11,000G -> carpenter takes 10,000G leaving 1,000G (< 5,000G cow).
    ram = _ram(
        year=1, season=1, day=6, weekday=3, money=11_000,
        upgrade_flags=0x0040, marriage_flags=0x0010 | 0x0040,
        num_cows=6, num_chickens=2, planted_grass=250, stored_grass=60,
    )
    assert pending_house_gold(ram) == 10_000
    assert econ.livestock_block(ram, "cow") == "house_payment"

    # With 16,000G (enough for both 10k house + 5k cow + 1k reserve), cow buy is allowed.
    set_field(ram, "money", 16_000)
    assert econ.livestock_block(ram, "cow") is None


def test_animal_shop_0x24_exit_and_existing_cows_never_skipped():
    # ExitToFarmTask supports tilemap 0x24 directly.
    world = make_world(0x24)
    set_field(world.ram, "year", 2)
    set_player_pos(world.ram, 120, 160)
    exit_task = ExitToFarmTask()
    exit_task.reset(world)
    res = exit_task.step(world)
    assert res.status == TaskStatus.RUNNING
    assert exit_task._task is not None

    # Failing BUY_COW_VENDOR inside 0x24 with existing cows keeps EXIT_ANIMAL_SHOP and COW_CHORES.
    plan = DayPlanTask(
        phase_sequence=[
            PhaseSpec("BUY_COW_VENDOR", "unknown_kind", failure_policy="optional"),
            PhaseSpec("EXIT_ANIMAL_SHOP", "multi_nav", {"route": "animal_shop_to_town"}, failure_policy="optional"),
            PhaseSpec("RETURN_FARM_AFTER_COW_PURCHASE", "multi_nav", {"route": "animal_shop_town_to_farm"}, failure_policy="optional"),
            PhaseSpec("COW_CHORES", "cow_chores"),
        ]
    )
    set_field(world.ram, "year", 2)
    set_field(world.ram, "num_cows", 6)
    plan.reset(world)
    plan.step(world)
    remaining = [p.phase for p in plan._schedule.active[plan._phase_index:]]
    assert "EXIT_ANIMAL_SHOP" in remaining
    assert "COW_CHORES" in remaining


def test_late_summer_y1_sizes_pasture_for_upcoming_cow_winter_hay(monkeypatch):
    monkeypatch.setenv("HARVEST_FAST_ALL_YEARS", "1")
    # Year 1 Summer D20 with 2 hens and 0 cows yet -> still sizes pasture for 1 cow + 2 hens.
    ram = _ram(year=0, season=1, day=20, num_cows=0, num_chickens=2, stored_grass=10, planted_grass=35)
    target = econ.pasture_target_tiles(ram)
    assert target >= 75


def test_cshape_layout_geometry_and_sprinkler_stamina(monkeypatch):
    monkeypatch.setenv("HARVEST_RING_LAYOUT", "cshape")
    block_rows = {row[0]: row for row in farm_pond.BLOCK_PLAN_ROWS + farm_pond.Y2_BLOCK_PLAN_ROWS}
    monkeypatch.setattr(farm_pond, "_BLOCK_ROWS", block_rows)
    assert farm_pond.is_packed_layout("cshape")
    assert "cshape" in farm_pond.RING_LAYOUTS
    # Pre-sprinkler (Year 1, or Year 2+ without Golden Sprinkler): notch-8 (8 crops/bag for higher profit).
    assert farm_pond.plot_layout_name((12, 35), year=0) == "eight_east_notch"
    assert farm_pond.plot_layout_name((8, 35), year=0) == "eight_west_notch"
    assert len(farm_pond.plot_crop_tiles((12, 35), year=0)) == 8
    assert farm_pond.plot_layout_name((12, 35), year=1, has_sprinkler=False) == "eight_east_notch"
    # Once Golden Sprinkler is owned (Year 2+): C-shape 7-crop (1 spray = 8 stamina).
    assert farm_pond.plot_layout_name((12, 35), year=1, has_sprinkler=True) == "seven_east_access"
    assert farm_pond.plot_layout_name((8, 35), year=1, has_sprinkler=True) == "seven_west_access"
    assert len(farm_pond.plot_crop_tiles((12, 35), year=1, has_sprinkler=True)) == 7
    # Hoe plan for 7-crop C-shape leaves both center and opening unhoed (7 tiles).
    east_steps = hoe_plan((12, 35), opening=(1, 0), plant_center=False)
    east_targets = {s[0] for s in east_steps}
    assert len(east_targets) == 7
    assert (12, 35) not in east_targets
    assert (13, 35) not in east_targets

    west_steps = hoe_plan((8, 35), opening=(-1, 0), plant_center=False)
    west_targets = {s[0] for s in west_steps}
    assert len(west_targets) == 7
    assert (8, 35) not in west_targets
    assert (7, 35) not in west_targets


def test_cut_fodder_stays_in_pasture_when_pasture_has_enough_mature_grass(monkeypatch):
    monkeypatch.setenv("HARVEST_STRATEGY", "score_herd")
    ram = _ram(year=2, season=1, day=10, weekday=2, num_cows=4, num_chickens=2, stored_grass=5, planted_grass=120)
    px0, py0, _, _ = PASTURE_BOUNDS
    from harvest.core.tile_catalog import MATURE_GRASS_TILES, metatile_grid_base
    mature_id = next(iter(MATURE_GRASS_TILES))
    base = metatile_grid_base(ram)
    # Only 3 mature tiles inside pasture while hay_cut_target (12) - stored_grass (5) = 7 -> expands to full cover bounds.
    for dx in range(3):
        ram[base + py0 * 64 + (px0 + dx)] = mature_id
    phases_short = pasture_day_phases(ram)
    cuts_short = [p for p in phases_short if p.phase == "CUT_FODDER"]
    assert cuts_short
    assert cuts_short[0].params.get("bounds") == (2, 3, 62, 60)

    # 10 mature tiles inside PASTURE_BOUNDS covers the 7 hay needed -> stays in pasture.
    for dx in range(10):
        ram[base + py0 * 64 + (px0 + dx)] = mature_id
    phases = pasture_day_phases(ram)
    cuts = [p for p in phases if p.phase == "CUT_FODDER"]
    assert cuts
    assert "bounds" not in cuts[0].params  # stays in PASTURE_BOUNDS, not (2, 3, 62, 60)


def test_house_upgrade_pay_timeout_bails_quickly_when_carpenter_absent(monkeypatch):
    monkeypatch.setenv("HARVEST_FAST_ALL_YEARS", "1")
    world = make_world(0x00)
    set_field(world.ram, "marriage_flags", 0x0040)
    set_field(world.ram, "input_lock", 1)
    set_player_pos(world.ram, 136, 376)
    task = HouseUpgradeTask(goal="house2")
    task.reset(world)
    task._child = None
    task._phase = "pay"
    result = None
    for _ in range(400):
        result = task.step(world)
        if result.status != TaskStatus.RUNNING:
            break
    assert result is not None and result.status == TaskStatus.FAILURE
    assert "carpenter timeout pay" in result.reason
    assert task._pay_steps <= 365


def test_y3_summer_d29_never_cuts_fodder_and_hay_goal_zero_stops_immediately(monkeypatch):
    monkeypatch.setenv("HARVEST_STRATEGY", "score_herd")
    from harvest.core.tile_catalog import MATURE_GRASS_TILES, metatile_grid_base
    from harvest.tasks.grass_planter import GrassPlantTask

    ram = _ram(year=2, season=1, day=29, weekday=2, num_cows=12, num_chickens=12, stored_grass=24, planted_grass=2800)
    mature_id = next(iter(MATURE_GRASS_TILES))
    base = metatile_grid_base(ram)
    px0, py0, _, _ = PASTURE_BOUNDS
    for dx in range(16):
        ram[base + py0 * 64 + (px0 + dx)] = mature_id
    # Y3 Summer D29 needs 0 hay; HAY_CUT_FLOOR must not trigger a cut.
    assert econ.hay_cut_target(ram) == 0
    assert not econ.pasture_errand(ram).cut
    assert not [p for p in pasture_day_phases(ram) if p.phase == "CUT_FODDER"]

    # Defense in depth: GrassPlantTask with hay_goal=0 or stored_grass>=999 stops on step 1.
    w = make_world(0x00)
    set_field(w.ram, "input_lock", 1)
    set_field(w.ram, "stored_grass", 24)
    task0 = GrassPlantTask(cut_only=True, hay_goal=0)
    task0.reset(w)
    res0 = task0.step(w)
    assert res0.status == TaskStatus.SUCCESS

    set_field(w.ram, "stored_grass", 999)
    task999 = GrassPlantTask(cut_only=True, hay_goal=None)
    task999.reset(w)
    res999 = task999.step(w)
    assert res999.status == TaskStatus.SUCCESS
    assert "ROM cap" in res999.reason


def test_late_forage_skipped_when_score_run_is_funded(monkeypatch):
    monkeypatch.setenv("HARVEST_STRATEGY", "score_herd")
    from harvest.planner.day_phase_berry import _berry_run_phases
    from harvest.planner.day_phase_types import DayPlannerPolicy
    from harvest.planner.day_plan_phases import build_outdoor_day_phases_from_ram

    # Y3 non-shop day with 300kG skips MOUNTAIN_BERRY (forage adds no happiness).
    y3_capped = _berry_run_phases(
        is_sunday=False, hour=8, has_seeds=True, policy=DayPlannerPolicy(),
        season=1, day=10, money=300_000, has_plant_capacity=False, year=2, happiness=980,
    )
    assert "MOUNTAIN_BERRY" not in [p.phase for p in y3_capped]

    # Y2 Fall with 12 cows and 50kG skips MUSHROOM_GATHER when fast trims are active.
    monkeypatch.setenv("HARVEST_FAST_ALL_YEARS", "1")
    y2_fall = _ram(year=1, season=2, day=5, weekday=2, num_cows=12, num_chickens=2, money=50_000, stored_grass=300)
    set_field(y2_fall, "hour", 8)
    phases = build_outdoor_day_phases_from_ram(y2_fall, policy=DayPlannerPolicy(include_mushroom_gather=True))
    assert "MUSHROOM_GATHER" not in [p.phase for p in phases]

    # Y1 Fall (0-1 cows, 14kG) still gathers mushrooms.
    y1_fall = _ram(year=0, season=2, day=5, weekday=2, num_cows=1, num_chickens=1, money=14_000, stored_grass=30)
    set_field(y1_fall, "hour", 8)
    phases_y1 = build_outdoor_day_phases_from_ram(y1_fall, policy=DayPlannerPolicy(include_mushroom_gather=True))
    assert "MUSHROOM_GATHER" in [p.phase for p in phases_y1]


def test_cow_day_phases_skip_shed_and_milking_when_capped_and_funded(monkeypatch):
    monkeypatch.setenv("HARVEST_STRATEGY", "score_herd")
    from tests.cow_test_helpers import ADULT, set_cow
    from harvest.planner.day_phase_catalog import cow_day_phases

    ram = _ram(
        year=2, season=1, day=10, weekday=2,
        num_cows=12, num_chickens=12, money=320_000, stored_grass=120, planted_grass=2500,
    )
    set_field(ram, "happiness", 999)
    set_field(ram, "upgrade_flags", 0x00C0)
    ram[0x11F01] = 0x60  # brush + milker owned (shed row 2)
    ram[0x11F02] = 0x10  # sprinkler owned (shed row 3)
    for slot in range(12):
        set_cow(ram, slot, status=ADULT, happiness=255)

    # All 12 cows at 255 happiness + wallet funded: feed-only, zero shed visit!
    phases = cow_day_phases(ram)
    names = [p.phase for p in phases]
    assert "ENSURE_ANIMAL_TOOLS" not in names
    assert "ENSURE_BRUSH" not in names
    assert "ENSURE_MILKER" not in names
    chores = next(p for p in phases if p.phase == "COW_CHORES")
    assert chores.params["feed"] is True
    assert chores.params["talk"] is False
    assert chores.params["brush"] is False
    assert chores.params["milk"] is False

    # If one cow drops below 255 (e.g. birth day), brush automatically re-enables (still no milker!).
    set_cow(ram, 3, status=ADULT, happiness=240)
    phases2 = cow_day_phases(ram)
    names2 = [p.phase for p in phases2]
    assert "ENSURE_BRUSH" in names2
    assert "ENSURE_MILKER" not in names2
    chores2 = next(p for p in phases2 if p.phase == "COW_CHORES")
    assert chores2.params["talk"] is True
    assert chores2.params["brush"] is True
    assert chores2.params["milk"] is False

    # If wallet drops below campaign need, milking automatically re-enables!
    set_field(ram, "money", 80_000)
    phases3 = cow_day_phases(ram)
    names3 = [p.phase for p in phases3]
    assert "ENSURE_ANIMAL_TOOLS" in names3
    chores3 = next(p for p in phases3 if p.phase == "COW_CHORES")
    assert chores3.params["milk"] is True


def test_golden_tool_resolution_and_tool_matches():
    from harvest.core.tile_catalog import Tool, resolve_owned_tool, tool_matches
    from harvest.tasks.farm_ops import ToolManager

    assert tool_matches(int(Tool.GOLD_HAMMER), int(Tool.HAMMER))
    assert tool_matches(int(Tool.GOLD_AXE), int(Tool.AXE))
    assert tool_matches(int(Tool.GOLD_HOE), int(Tool.HOE))
    assert tool_matches(int(Tool.GOLD_SICKLE), int(Tool.SICKLE))
    assert not tool_matches(int(Tool.GOLD_AXE), int(Tool.HAMMER))

    ram = _ram()
    ram[0x11F02] = 0x04 | 0x08  # gold hammer + gold axe on shed row 3
    assert resolve_owned_tool(ram, int(Tool.HAMMER)) == int(Tool.GOLD_HAMMER)
    assert resolve_owned_tool(ram, int(Tool.AXE)) == int(Tool.GOLD_AXE)
    assert resolve_owned_tool(ram, int(Tool.HOE)) == int(Tool.HOE)

    tm = ToolManager()
    tm.current = int(Tool.GOLD_HAMMER)
    assert tm.has(int(Tool.HAMMER))
    assert not tm.needs_swap(int(Tool.HAMMER))
    tm.current = int(Tool.AXE)
    tm.backpack = int(Tool.GOLD_HAMMER)
    assert tm.has(int(Tool.HAMMER))
    assert tm.needs_swap(int(Tool.HAMMER))


def test_d2_defer_clear_ignores_outer_farm_and_hammers_stones(monkeypatch):
    monkeypatch.setenv("HARVEST_D2_DEFER_CLEAR", "1")
    from harvest.planner.d2_work import (
        D2FarmOutcome,
        D2FarmStatus,
        _in_d2_clear_scope,
        next_d2_spec,
    )
    from harvest.core.stamina import Stamina

    # Inside Y1 working zone
    assert _in_d2_clear_scope(12, 35, deferred=True)
    assert _in_d2_clear_scope(35, 24, deferred=True)
    # Outer farm deferred to Year 2+
    assert not _in_d2_clear_scope(50, 50, deferred=True)
    assert not _in_d2_clear_scope(55, 10, deferred=True)
    assert not _in_d2_clear_scope(10, 55, deferred=True)

    # Deferred D2 hammers small stones in CLEAR_ROCKS instead of pond-hauling CLEAR_STONES.
    status = D2FarmStatus(
        season=0, day=2, planted=8, wet=8,
        weeds=0, fences=0, stones=5, small_rocks=0, large_rocks=0, trees_or_stumps=0,
        damaged_boulder=False, stamina=Stamina(100, 100), hands_clear=True,
        farm_map_loaded=True, animating=False, shipped_before_17=True,
        hour=18, minute=0, tilemap=0, input_stable=True, settled=True,
        outcome=D2FarmOutcome.WORK_REMAINING,
        weeds_by_chunk=(0, 0, 0, 0), fences_by_chunk=(0, 0, 0, 0),
        stones_by_chunk=(5, 0, 0, 0), rocks_by_chunk=(0, 0, 0, 0),
        stumps_by_chunk=(0, 0, 0, 0), planted_grass=9, grass_seeds=0,
    )
    spec = next_d2_spec(status, last_phase="ENSURE_HAMMER")
    assert spec is not None
    assert spec.phase == "CLEAR_ROCKS"
    assert "stone" in spec.params["priority"]
    assert spec.params["prefer_lift_for_stones"] is False

    # No spa trip when grass_seeds == 0 even if planted_grass < 9 and stamina < 40.
    no_seed_status = D2FarmStatus(
        season=0, day=2, planted=8, wet=8,
        weeds=0, fences=0, stones=0, small_rocks=0, large_rocks=0, trees_or_stumps=0,
        damaged_boulder=False, stamina=Stamina(10, 100), hands_clear=False,
        farm_map_loaded=True, animating=False, shipped_before_17=True,
        hour=18, minute=0, tilemap=0, input_stable=True, settled=True,
        outcome=D2FarmOutcome.WORK_REMAINING,
        weeds_by_chunk=(0, 0, 0, 0), fences_by_chunk=(0, 0, 0, 0),
        stones_by_chunk=(0, 0, 0, 0), rocks_by_chunk=(0, 0, 0, 0),
        stumps_by_chunk=(0, 0, 0, 0), planted_grass=7, grass_seeds=0,
    )
    assert next_d2_spec(no_seed_status) is None


def test_cover_clear_stamina_fail_passes_cleared_progress_for_multi_soak():
    from harvest.planner.day_phase_types import DayPlannerPolicy

    world = make_world(0x00)
    set_field(world.ram, "stamina", 2)
    set_field(world.ram, "max_stamina", 180)
    plan = DayPlanTask(
        phase_sequence=[
            PhaseSpec("COVER_CLEAR_ROCKS", "clear_field", failure_policy="optional", failure_modes=("stamina_low",)),
        ],
        policy=DayPlannerPolicy(include_end_day=False),
    )
    plan.reset(world)
    # Simulate 5 consecutive stamina_low_fail passes that each cleared debris: must keep soaking (> 4).
    for _ in range(5):
        spec = plan._schedule.active[plan._phase_index]
        res = plan._handle_failed_phase(spec, TaskStatus.FAILURE, "stamina_low cleared=3", world)
        assert res is None
        assert plan._schedule.active[plan._phase_index].phase == "HOT_SPRING_STAMINA"
        # Advance past spliced HOT_SPRING_STAMINA to the re-queued COVER_CLEAR_ROCKS.
        plan._phase_index += 1
        assert plan._schedule.active[plan._phase_index].phase == "COVER_CLEAR_ROCKS"


def test_fall_storm_day_and_include_pasture_false_no_unbound_local(monkeypatch):
    monkeypatch.setenv("HARVEST_STRATEGY", "score_herd")
    monkeypatch.setenv("HARVEST_FAST_ALL_YEARS", "1")
    from harvest.planner.day_phase_types import DayPlannerPolicy
    from harvest.planner.day_plan_phases import build_outdoor_day_phases_from_ram

    ram = _ram(year=1, season=2, day=5, weekday=2, num_cows=12, money=50_000)
    set_field(ram, "hour", 8)
    # include_pasture=False must not raise UnboundLocalError on `active`.
    phases = build_outdoor_day_phases_from_ram(ram, policy=DayPlannerPolicy(include_pasture=False, include_mushroom_gather=True))
    assert "MUSHROOM_GATHER" not in [p.phase for p in phases]


def test_cover_debris_phases_includes_small_rocks_and_weeds():
    from harvest.core.tile_catalog import ROCK, STUMP_TILES, WEED, metatile_grid_base
    from harvest.planner.field_cover import cover_debris_phases

    ram = _ram(year=1, season=0, day=5)
    base = metatile_grid_base(ram)
    ram[base + 50 * 64 + 50] = ROCK   # 0x06 broken fence -> small_rocks
    ram[base + 50 * 64 + 49] = WEED   # 0x03 weed blocking access
    phases = cover_debris_phases(ram)
    rock = next(p for p in phases if p.phase == "COVER_CLEAR_ROCKS")
    assert rock.params["quota"]["small_rocks"] > 0
    assert rock.params["quota"]["weeds"] > 0


def test_growing_tile_crop_covers_newly_sown_tomato_0x1e_and_0x1f():
    from harvest.core.tile_catalog import growing_tile_crop

    assert growing_tile_crop(0x1E) == "tomato"
    assert growing_tile_crop(0x1F) == "tomato"
    assert growing_tile_crop(0x39) == "tomato"
    assert growing_tile_crop(0x3A) == "corn"
    assert growing_tile_crop(0x54) == "potato"
    assert growing_tile_crop(0x62) == "turnip"
    assert growing_tile_crop(0x01) is None


def test_ring_establish_affordable_respects_missing_sprinkler_in_year2(monkeypatch):
    monkeypatch.setenv("HARVEST_RING_LAYOUT", "cshape")
    block_rows = {row[0]: row for row in farm_pond.BLOCK_PLAN_ROWS + farm_pond.Y2_BLOCK_PLAN_ROWS}
    monkeypatch.setattr(farm_pond, "_BLOCK_ROWS", block_rows)
    ram = _ram(year=1, season=0, day=2, stamina=2, max_stamina=160)
    # 7 of 8 cells hoed, sprinkler NOT owned -> still 1 unhoed tile (2 stamina needed).
    from harvest.core.tile_catalog import metatile_grid_base
    base = metatile_grid_base(ram)
    tiles_8 = farm_pond.plot_crop_tiles((12, 35), year=1, has_sprinkler=False)
    assert len(tiles_8) == 8
    for tx, ty in tiles_8[:7]:
        ram[base + ty * 64 + tx] = 0x07
    assert farm_pond.ring_establish_affordable(ram, (12, 35)) is True
    set_field(ram, "stamina", 1)
    assert farm_pond.ring_establish_affordable(ram, (12, 35)) is False


def test_deferred_d2_skips_legacy_evening_clear_loop(monkeypatch):
    monkeypatch.setenv("HARVEST_D2_DEFER_CLEAR", "1")
    from harvest.planner.day_phase_stamina import evening_clear_phases
    from harvest.planner.day_phase_types import DayPlannerPolicy

    assert evening_clear_phases(has_debris=True, late_day=True, policy=DayPlannerPolicy(), season=0, day=3) == []


def test_shed_shelf_task_accepts_14px_soft_arrival_for_snow_flower():
    """Snow flower shelf (0x17) soft-arrives ~14px from (48, 185); must take instead of re-nav looping."""
    from harvest.planner.tasks.shed_slots import SHED_TILEMAP, ShedShelfToolTask

    w = make_world(SHED_TILEMAP)
    set_field(w.ram, "input_lock", 1)
    set_player_pos(w.ram, 62, 183)  # 14px from stand_px=(48, 185)
    task = ShedShelfToolTask(tool_id=0x17, stand_px=(48, 185), face="up", settle_frames=0)
    task.reset(w)
    task._phase = "take"
    res = task.step(w)
    assert res.status == TaskStatus.RUNNING
    assert task._phase == "take"
    assert task._take_tries == 1


def test_y3_summer_frog_hunt_adds_stop_on_frog_cut_until_happiness_996(monkeypatch):
    monkeypatch.setenv("HARVEST_STRATEGY", "score_herd")
    from harvest.core.tile_catalog import MATURE_GRASS_TILES, metatile_grid_base

    ram = _ram(
        year=2, season=1, day=25, weekday=2, num_cows=12, num_chickens=12,
        stored_grass=240, planted_grass=2850, happiness=988,
    )
    mature_id = next(iter(MATURE_GRASS_TILES))
    base = metatile_grid_base(ram)
    px0, py0, _, _ = PASTURE_BOUNDS
    for dx in range(20):
        ram[base + py0 * 64 + (px0 + dx)] = mature_id

    # Happiness < 996 and daily frog bit (0x2000) clear -> schedules stop_on_frog CUT_FODDER.
    phases = pasture_day_phases(ram)
    cuts = [p for p in phases if p.phase == "CUT_FODDER"]
    assert len(cuts) == 1
    assert cuts[0].params.get("stop_on_frog") is True
    assert cuts[0].params.get("hay_goal") == 272

    # Once happiness >= 996 (or frog bit set), frog hunt does not run.
    set_field(ram, "happiness", 996)
    assert not [p for p in pasture_day_phases(ram) if p.phase == "CUT_FODDER"]
    set_field(ram, "happiness", 988)
    set_field(ram, "event_flags_1f5a", 0x2000)
    assert not [p for p in pasture_day_phases(ram) if p.phase == "CUT_FODDER"]

    # GrassPlantTask with stop_on_frog exits SUCCESS immediately when 0x2000 sets.
    w = make_world(0x00)
    set_field(w.ram, "input_lock", 1)
    set_field(w.ram, "stored_grass", 240)
    set_field(w.ram, "event_flags_1f5a", 0x2000)
    task = GrassPlantTask(cut_only=True, hay_goal=272, stop_on_frog=True)
    task.reset(w)
    res = task.step(w)
    assert res.status == TaskStatus.SUCCESS
    assert "summer frog" in res.reason


def test_y3_social_church_runs_before_harvest_so_door_is_open():
    from harvest.planner import social_calendar

    church = PhaseSpec("SOCIAL_CHURCH", "church_court")
    ram_y3_final = _ram(year=2, season=1, day=24, weekday=0)
    assert social_calendar.court_before_harvest(ram_y3_final, church) is True
    ram_y3_spring = _ram(year=2, season=0, day=12, weekday=0)
    assert social_calendar.court_before_harvest(ram_y3_spring, church) is False
    ram_y2 = _ram(year=1, season=1, day=24, weekday=0)
    assert social_calendar.court_before_harvest(ram_y2, church) is False



