"""Unit tests for Year-3 999-score reliability fixes (all gated to year >= 2)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from harvest.maps import farm_pond
from harvest.planner import field_cover as fc
from harvest.planner import livestock_econ as le
from harvest.planner import run_strategy as rs
from harvest.planner.tasks.multi_nav import MultiMapNavTask
from harvest.tasks.coop_egg_ops import _y3_skip_egg_shipping
from harvest.tasks.nav import Point
from retro_harness import TaskStatus, WorldState
from tests.test_field_cover import W, morning


def _blank_ram(year: int = 2, season: int = 1, day: int = 1, money: int = 345_000) -> np.ndarray:
    return morning(year=year, season=season, day=day, money=money)


def test_y3_clear_spring_crops_only_fires_in_year_three_summer(monkeypatch):
    monkeypatch.delenv(farm_pond.Y3_CLEAR_SPRING_CROPS_ENV, raising=False)
    assert not farm_pond.y3_clear_spring_crops_enabled(0, 1)
    assert not farm_pond.y3_clear_spring_crops_enabled(1, 1)
    assert not farm_pond.y3_clear_spring_crops_enabled(2, 0)
    assert farm_pond.y3_clear_spring_crops_enabled(2, 1)
    monkeypatch.setenv(farm_pond.Y3_CLEAR_SPRING_CROPS_ENV, "0")
    assert not farm_pond.y3_clear_spring_crops_enabled(2, 1)


def test_hay_wanted_caps_at_remaining_days_in_y3_summer(monkeypatch):
    monkeypatch.setenv(rs.ENV_VAR, "score_herd")
    ram_d29 = _blank_ram(year=2, season=1, day=29)
    assert le.hay_wanted(ram_d29) == 0
    ram_y2 = _blank_ram(year=1, season=1, day=29)
    assert le.hay_wanted(ram_y2) > 0


def test_y3_skip_egg_shipping_only_in_year_three_with_abundant_cash():
    task_ship = SimpleNamespace(egg_mode="ship")
    task_gift = SimpleNamespace(egg_mode="gift")
    ram_y3_rich = _blank_ram(year=2, season=1, day=15, money=300_000)
    ram_y3_poor = _blank_ram(year=2, season=1, day=15, money=50_000)
    ram_y2_rich = _blank_ram(year=1, season=1, day=15, money=300_000)
    assert _y3_skip_egg_shipping(task_ship, ram_y3_rich)
    assert not _y3_skip_egg_shipping(task_gift, ram_y3_rich)
    assert not _y3_skip_egg_shipping(task_ship, ram_y3_poor)
    assert not _y3_skip_egg_shipping(task_ship, ram_y2_rich)


def test_multi_nav_soft_timeout_also_softens_second_wedge():
    from harvest.core.tile_catalog import ADDR_INPUT_LOCK
    from harvest.maps.map_config import Waypoint

    ram = _blank_ram(year=2, season=1, day=26)
    ram[ADDR_INPUT_LOCK] = 1
    task = MultiMapNavTask(waypoints=[Waypoint(0x00, (760, 184), radius=8)], soft_timeout=True)
    world = WorldState(ram=ram, info={}, frame=0)
    task.reset(world)
    task._initial_settle = task.initial_settle_frames
    task._unwedges = 1
    task._step_count = 700
    task._motion.observe(0, 0, 773, 262)
    task._navigator.current_pos = Point(773, 262)
    res = task._wedge_check(world)
    assert res is not None and res.status == TaskStatus.SUCCESS
    assert "wedged (soft)" in (res.reason or "")


def test_cover_errand_prestocks_reserve_on_y3_summer_d12(monkeypatch):
    monkeypatch.setenv(rs.ENV_VAR, "score_herd")
    monkeypatch.setenv(fc.EARLY_COVER_ENV, "1")
    tiles = [0xA0] * (W * W)
    # 2,700 grass tiles -> behind = 250 (< 1000) and one open 3x3 patch near door
    grass_placed = 0
    for y in range(3, 60):
        for x in range(2, 62):
            if grass_placed < 2700:
                tiles[y * W + x] = 0x70
                grass_placed += 1
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            tiles[(26 + dy) * W + (14 + dx)] = 0x01
    for x in range(8, 15):
        tiles[26 * W + x] = 0x01
    ram_d12 = morning(year=2, season=1, day=12)
    errand = fc.cover_errand(ram_d12, spendable_g=350_000, stock=0, shop_open=True, tiles=tiles, ripe=0)
    assert errand.buy > errand.bags  # pre-stocks storm/final-fill reserve beyond today's open stands
    assert errand.buy <= fc.FINAL_FILL_TARGET_BAGS
