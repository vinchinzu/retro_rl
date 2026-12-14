"""Tests covering all core João Franco automation layers (RAM, screens, tilemap, M1 boot)."""

from __future__ import annotations

import gzip
import os
import sys
import unittest
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = PROJECT_DIR.parent
for path in (ROOT_DIR, PROJECT_DIR):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("SDL_SOFTWARE_RENDERER", "1")

from uwnh.rom_manager import GAME_ID, _state_path, integration_ready
from uwnh.save_state_tools import SaveStateArchive
from uwnh.town_nav import find_building_doors, find_town_path, resolve_building_door
from uwnh.uwnh_screens import Screen, detect_screen, is_controllable_town
from uwnh.uwnh_state import (
    TOWN_TILEMAP_ADDR,
    UwnhState,
    read_flagship_cargo,
    read_npcs,
    read_state,
    read_town_tilemap,
)


def _wram_to_env_ram(state_name: str) -> bytes | None:
    path = _state_path(state_name)
    if not path.exists():
        return None
    wram = SaveStateArchive.load(path).require_block("RAM")
    # Reconstruct env.get_ram() layout: [0x0000:0x2000]=low WRAM, [0x2000:0x4000]=pad, [0x4000:0x24000]=WRAM
    return wram[:0x2000] + (b"\x00" * 0x2000) + wram


class TestVerifiedRamLayers(unittest.TestCase):
    """Verify u32 gold, all 3 fames, real calendar, true town_x/town_y, and cargo holds."""

    def test_u32_gold_and_fames_across_canonical_states(self) -> None:
        cases = [
            ("Start", 0, 0, 0, 0),
            ("Lisbon_Dock_0600", 1000, 0, 0, 0),
            ("Guild_Bordeaux_DiscoveryPayout", 90855, 0, 0, 200),
            ("Bordeaux_Town_AfterDiscoveryPayout", 93355, 0, 0, 280),
            ("lisbon_meet_king", 184588, 1180, 1000, 28060),
        ]
        for name, exp_gold, exp_trade, exp_piracy, exp_adv in cases:
            ram = _wram_to_env_ram(name)
            if ram is None:
                continue
            with self.subTest(state=name):
                st = read_state(ram)
                self.assertEqual(st.gold, exp_gold)
                self.assertEqual(st.trade_fame, exp_trade)
                self.assertEqual(st.piracy_fame, exp_piracy)
                self.assertEqual(st.adventure_fame, exp_adv)

    def test_real_calendar_across_states(self) -> None:
        cases = [
            ("Start", (1522, 5, 17, 9, 0)),
            ("Lisbon_Dock_0600", (1522, 5, 22, 6, 0)),
            ("Market_Seville_Desk", (1522, 5, 22, 8, 0)),
            ("timbuktu", (1522, 11, 1, 17, 0)),
            ("timbuktu_2am", (1522, 11, 2, 2, 0)),
            ("lisbon_meet_king", (1524, 7, 31, 11, 30)),
        ]
        for name, expected in cases:
            ram = _wram_to_env_ram(name)
            if ram is None:
                continue
            with self.subTest(state=name):
                st = read_state(ram)
                self.assertEqual((st.year, st.month, st.day, st.time_hour, st.time_minute), expected)

    def test_true_town_coordinates_combine_camera_and_screen(self) -> None:
        cases = [
            ("Start", (27, 19)),
            ("Lisbon_Dock_0600", (20, 25)),
            ("lisbon_meet_king", (16, 6)),
            ("AfterBuy_Seville_Port", (13, 23)),
        ]
        for name, expected in cases:
            ram = _wram_to_env_ram(name)
            if ram is None:
                continue
            with self.subTest(state=name):
                st = read_state(ram)
                self.assertEqual((st.town_x, st.town_y), expected)

    def test_flagship_cargo_holds_track_seville_fish_purchase(self) -> None:
        before_ram = _wram_to_env_ram("Market_Seville_PriceList")
        after_ram = _wram_to_env_ram("Market_Seville_AfterFishBuy")
        if before_ram is None or after_ram is None:
            self.skipTest("Seville market states missing")
        before = read_flagship_cargo(before_ram)
        after = read_flagship_cargo(after_ram)
        # Slot 0: Porcelain (0x2A, qty=6); Slot 1: Fish (0x0C, qty 1 -> 2)
        self.assertEqual(before, ((0x2A, 6), (0x0C, 1)))
        self.assertEqual(after, ((0x2A, 6), (0x0C, 2)))

    def test_indoor_clerk_is_npcs_zero(self) -> None:
        for name, expected_clerk in [
            ("Harbor_Lisbon_Supply", (7, 6)),
            ("Market_Seville_Desk", (10, 7)),
            ("Shipyard_Lisbon_Menu", (7, 7)),
            ("sail_to_athens_and_sell", (5, 6)),
        ]:
            ram = _wram_to_env_ram(name)
            if ram is None:
                continue
            with self.subTest(state=name):
                npcs = read_npcs(ram)
                self.assertGreaterEqual(len(npcs), 1)
                self.assertEqual((npcs[0][0], npcs[0][1]), expected_clerk)


class TestUniversalTilemapAndScreens(unittest.TestCase):
    """Verify live 32x32 WRAM tilemap building discovery and pathfinding across ports."""

    def test_port_overview_never_misclassified_as_market(self) -> None:
        # Standing outdoors at town (27, 19) has screen_x/indoor_x == 10 and port_id can overlap market IDs.
        st = UwnhState(
            game_mode=0x40,
            menu_indicator=0x10,
            menu_depth=0x04,
            port_rom_index=0,
            port_id=0x1E,
            indoor_x=10,
            local_y=7,
        )
        self.assertEqual(detect_screen(st), Screen.PORT_OVERVIEW)
        self.assertTrue(is_controllable_town(st))

    def test_boot_and_indoor_screens_classified(self) -> None:
        self.assertEqual(
            detect_screen(UwnhState(port_rom_index=255, game_mode=0x10, menu_indicator=0x03, menu_depth=0x0F)),
            Screen.TITLE_MENU,
        )
        self.assertEqual(
            detect_screen(UwnhState(port_rom_index=255, game_mode=0x00, menu_indicator=0x0F, menu_depth=0x01, port_id=0x06)),
            Screen.CHARACTER_SELECT,
        )
        self.assertEqual(
            detect_screen(UwnhState(port_rom_index=255, game_mode=0x00, menu_indicator=0x26, menu_depth=0x1C)),
            Screen.NAME_ENTRY,
        )
        self.assertEqual(
            detect_screen(UwnhState(port_rom_index=0, game_mode=0x3C, menu_indicator=0x10, camera_x=0, camera_y=0)),
            Screen.INDOOR_WALK,
        )

    def test_building_doors_and_paths_in_lisbon_and_seville(self) -> None:
        for state_name, required_buildings in [
            ("Start", ("harbor", "market", "bar", "inn", "bank", "guild", "item_shop", "shipyard", "mansion", "church", "palace")),
            ("AfterBuy_Seville_Port", ("harbor", "market", "bar", "inn", "bank", "guild", "item_shop", "shipyard", "fortune_teller")),
            ("sail_to_athens", ("harbor", "market", "bar", "inn", "bank", "guild", "item_shop", "shipyard")),
            ("sail_to_genoa", ("harbor", "market", "bar", "inn", "bank", "guild", "item_shop", "shipyard", "palace")),
            ("Bordeaux_Town_AfterDiscoveryPayout", ("harbor", "market", "bar", "inn", "bank", "guild", "item_shop", "shipyard", "mansion")),
        ]:
            ram = _wram_to_env_ram(state_name)
            if ram is None:
                continue
            with self.subTest(state=state_name):
                self.assertEqual(len(read_town_tilemap(ram)), 1024)
                doors = find_building_doors(ram)
                st = read_state(ram)
                start = (st.town_x, st.town_y)
                for bld in required_buildings:
                    self.assertIn(bld, doors, f"{bld} missing in {state_name}: {doors}")
                    goal = resolve_building_door(ram, bld)
                    self.assertIsNotNone(goal)
                    path = find_town_path(ram, start, goal)
                    self.assertIsNotNone(path, f"No path in {state_name} from {start} to {bld} {goal}")


class TestColdBootM1Integration(unittest.TestCase):
    """Verify M1 Clean cold boot from retro.State.NONE to controllable Lisbon."""

    def test_m1_cold_boot_reaches_controllable_lisbon(self) -> None:
        if not integration_ready():
            self.skipTest("ROM bootstrap is not ready")
        from retro_harness.env import make_env
        from retro_harness.protocol import TaskStatus, WorldState
        from uwnh.joao_campaign import BootJoaoNewGameTask

        env = make_env(game=GAME_ID, state="NONE", game_dir=PROJECT_DIR, render_mode="rgb_array")
        try:
            obs, info = env.reset()
            task = BootJoaoNewGameTask()
            world = WorldState(frame=0, ram=env.get_ram(), info=info, obs=obs, meta={})
            task.reset(world)
            status = TaskStatus.RUNNING
            for frame in range(1, 8000):
                world = WorldState(frame=frame, ram=env.get_ram(), info=info, obs=obs, meta={})
                res = task.step(world)
                status = res.status
                if status != TaskStatus.RUNNING:
                    break
                act = res.action.action if res.action is not None else [0] * 12
                obs, _rew, term, trunc, info = env.step(act)
                if term or trunc:
                    break
            self.assertEqual(status, TaskStatus.SUCCESS)
            st = read_state(env.get_ram())
            self.assertEqual(st.port_rom_index, 0)
            self.assertEqual((st.town_x, st.town_y), (27, 19))
            self.assertEqual((st.year, st.month, st.day), (1522, 5, 17))
            self.assertTrue(is_controllable_town(st))
        finally:
            env.close()


class TestJoaoOpeningRoundTripM5Integration(unittest.TestCase):
    """Verify Clean M5 chained campaign: NONE -> Ch0 Lisbon -> Seville -> Lisbon."""

    def test_m5_clean_power_on_round_trip_lisbon_seville_lisbon(self) -> None:
        if not integration_ready():
            self.skipTest("ROM bootstrap is not ready")
        from retro_harness.env import make_env
        from retro_harness.protocol import TaskStatus, WorldState
        from uwnh.joao_campaign import build_joao_opening_beats

        env = make_env(game=GAME_ID, state="NONE", game_dir=PROJECT_DIR, render_mode="rgb_array")
        try:
            obs, info = env.reset()
            beats = build_joao_opening_beats(
                include_boot=True,
                target_port="seville",
                return_port="lisbon",
                require_port_entry=True,
            )
            frame = 0
            checkpoints: dict[str, UwnhState] = {}
            for beat in beats:
                world = WorldState(frame=frame, ram=env.get_ram(), info=info, obs=obs, meta={})
                beat.task.reset(world)
                status = TaskStatus.RUNNING
                reason = None
                for _ in range(20000):
                    world = WorldState(frame=frame, ram=env.get_ram(), info=info, obs=obs, meta={})
                    res = beat.task.step(world)
                    status = res.status
                    reason = res.reason
                    if status != TaskStatus.RUNNING:
                        break
                    act = res.action.action if res.action is not None else [0] * 12
                    obs, _rew, term, trunc, info = env.step(act)
                    frame += 1
                    if term or trunc:
                        break
                self.assertEqual(status, TaskStatus.SUCCESS, f"Beat {beat.id} failed: {reason}")
                checkpoints[beat.id] = read_state(env.get_ram())

            # Chapter 0 milestones
            self.assertEqual(checkpoints["ch0_bar_goodbye"].gold, 1000)
            self.assertEqual(checkpoints["ch0_shipyard_hermes"].flagship_type_id, 0x05)
            self.assertGreaterEqual(checkpoints["ch0_shipyard_hermes"].supplies_food or 0, 100)

            # Outbound voyage to Seville (natural entry, controllable town)
            seville = checkpoints["voyage_1_sail_seville"]
            self.assertEqual(seville.port_rom_index, 1)
            self.assertTrue(is_controllable_town(seville))

            # Return voyage to Lisbon (natural entry, controllable town, resupplied)
            lisbon = checkpoints["voyage_2_sail_lisbon"]
            self.assertEqual(lisbon.port_rom_index, 0)
            self.assertTrue(is_controllable_town(lisbon))
            self.assertGreaterEqual(lisbon.supplies_food or 0, 250)
            self.assertGreaterEqual(lisbon.supplies_water or 0, 250)
            self.assertGreater(lisbon.day or 0, 17)
        finally:
            env.close()


class TestStoryFlagsAndTradePrimitives(unittest.TestCase):
    """Verify story progression WRAM fields, ending detector, market slot resolution, and Timbuktu doors."""

    def test_story_progress_fields_across_canonical_states(self) -> None:
        cases = [
            # (state, chapter, stage, flags, fame_gate)
            ("Start", 0, 0, 0x0010, 0),
            ("AfterBuy_Seville_Port", 0, 1, 0x043F, 0),
            ("Lisbon_Dock_0600", 1, 0, 0x0000, 0),
            ("Bordeaux_Town_AfterDiscoveryPayout", 1, 0, 0x0000, 2000),
            ("se_asia", 1, 2, 0x0102, 2000),
            ("brazil", 1, 2, 0x0102, 2000),
            ("lisbon_meet_king", 2, 8, 0x0000, 8000),
            ("in_castle", 2, 8, 0x0000, 8000),
        ]
        for name, exp_ch, exp_st, exp_fl, exp_gate in cases:
            ram = _wram_to_env_ram(name)
            if ram is None:
                continue
            with self.subTest(state=name):
                st = read_state(ram)
                self.assertEqual(st.story_chapter, exp_ch)
                self.assertEqual(st.story_stage, exp_st)
                self.assertEqual(st.story_event_flags, exp_fl)
                self.assertEqual(st.story_fame_gate, exp_gate)

    def test_market_slot_resolution_and_inn_prompt_formatting(self) -> None:
        from uwnh.joao_campaign import (
            _format_inn_checkout_prompt,
            build_trade_loop_beats,
            is_joao_ending_dialog,
            resolve_market_buy_slot,
        )
        from uwnh.uwnh_state import DIALOG_TEXT_ADDR, PROMPT_TEXT_ADDR, read_prompt_text

        self.assertEqual(resolve_market_buy_slot(0, "Rock Salt")[:2], (9, 16))
        self.assertEqual(resolve_market_buy_slot(16, "Art")[:2], (8, 36))
        self.assertEqual(resolve_market_buy_slot(2, "Carpet")[:2], (8, 37))

        self.assertEqual(_format_inn_checkout_prompt(0), "12A")
        self.assertEqual(_format_inn_checkout_prompt(2), "02A")
        self.assertEqual(_format_inn_checkout_prompt(12), "12P")
        self.assertEqual(_format_inn_checkout_prompt(14), "02P")

        buf = bytearray(DIALOG_TEXT_ADDR + 256)
        buf[PROMPT_TEXT_ADDR:PROMPT_TEXT_ADDR + 4] = b"02A\x00"
        self.assertEqual(read_prompt_text(buf), "02A")
        self.assertFalse(is_joao_ending_dialog(buf))
        msg = b"I have decided to recommend that you replace me as Prime Minister of Portugal.\x00"
        buf[DIALOG_TEXT_ADDR:DIALOG_TEXT_ADDR + len(msg)] = msg
        self.assertTrue(is_joao_ending_dialog(buf))

        beats = build_trade_loop_beats("athens", "Art", "istanbul", "Carpet", cycles=1, buy_quantity=50)
        self.assertEqual(len(beats), 10)

    def test_west_african_door_tiles_and_nighttime_controllable_town(self) -> None:
        ram = _wram_to_env_ram("timbuktu")
        if ram is not None:
            doors = find_building_doors(ram)
            self.assertEqual(doors["inn"], (24, 20))
        night_seville = _wram_to_env_ram("AfterBuy_Seville_Port")
        if night_seville is not None:
            self.assertTrue(is_controllable_town(read_state(night_seville)))


class TestInnAndTradeLoopIntegration(unittest.TestCase):
    """Verify Clean cursor-driven InnRestTask and profitable Athens <-> Istanbul trade loop."""

    def test_inn_rest_custom_2am_checkout_in_lisbon(self) -> None:
        if not integration_ready() or not _state_path("Lisbon_Dock_0600").exists():
            self.skipTest("ROM or Lisbon_Dock_0600 state not ready")
        from retro_harness.env import make_env
        from retro_harness.protocol import TaskStatus, WorldState
        from uwnh.joao_campaign import InnRestTask

        env = make_env(game=GAME_ID, state="Lisbon_Dock_0600", game_dir=PROJECT_DIR, render_mode="rgb_array")
        try:
            obs, info = env.reset()
            task = InnRestTask(target_hour=2)
            task.reset(WorldState(frame=0, ram=env.get_ram(), info=info, obs=obs, meta={}))
            status = TaskStatus.RUNNING
            for frame in range(1, 3000):
                res = task.step(WorldState(frame=frame, ram=env.get_ram(), info=info, obs=obs, meta={}))
                status = res.status
                if status != TaskStatus.RUNNING:
                    break
                obs, _rew, term, trunc, info = env.step(res.action.action if res.action else [0] * 12)
                if term or trunc:
                    break
            self.assertEqual(status, TaskStatus.SUCCESS)
            st = read_state(env.get_ram())
            self.assertEqual((st.day, st.time_hour), (23, 2))
            self.assertTrue(is_controllable_town(st))
        finally:
            env.close()

    def test_clean_profitable_athens_istanbul_trade_loop(self) -> None:
        if not integration_ready() or not _state_path("sail_to_athens").exists():
            self.skipTest("ROM or sail_to_athens state not ready")
        from retro_harness.env import make_env
        from retro_harness.protocol import TaskStatus, WorldState
        from uwnh.joao_campaign import build_trade_loop_beats

        env = make_env(game=GAME_ID, state="sail_to_athens", game_dir=PROJECT_DIR, render_mode="rgb_array")
        try:
            obs, info = env.reset()
            start_gold = read_state(env.get_ram()).gold or 0
            beats = build_trade_loop_beats("athens", "Art", "istanbul", "Carpet", cycles=1, buy_quantity=50)
            frame = 0
            for beat in beats:
                beat.task.reset(WorldState(frame=frame, ram=env.get_ram(), info=info, obs=obs, meta={}))
                status = TaskStatus.RUNNING
                reason = None
                for _ in range(20000):
                    res = beat.task.step(WorldState(frame=frame, ram=env.get_ram(), info=info, obs=obs, meta={}))
                    status, reason = res.status, res.reason
                    if status != TaskStatus.RUNNING:
                        break
                    obs, _rew, term, trunc, info = env.step(res.action.action if res.action else [0] * 12)
                    frame += 1
                    if term or trunc:
                        break
                self.assertEqual(status, TaskStatus.SUCCESS, f"Beat {beat.id} failed: {reason}")
            end = read_state(env.get_ram())
            self.assertEqual(end.port_rom_index, 16)
            self.assertEqual(end.cargo_holds, ())
            self.assertTrue(is_controllable_town(end))
            self.assertGreater((end.gold or 0) - start_gold, 3000)
        finally:
            env.close()


class TestInventoryFleetAndFacilityScreens(unittest.TestCase):
    """Verify 20-slot item inventory, 10-slot fleet roster, fixed signs, and facility screen detection."""

    def test_item_inventory_and_fleet_roster_across_canonical_states(self) -> None:
        from uwnh.port_actions import item_name
        from uwnh.uwnh_state import read_fleet_roster, read_item_inventory

        start_ram = _wram_to_env_ram("Start")
        if start_ram is not None:
            self.assertEqual(read_item_inventory(start_ram), ())

        dock_ram = _wram_to_env_ram("Lisbon_Dock_0600")
        if dock_ram is not None:
            items = read_item_inventory(dock_ram)
            self.assertEqual(items, (52,))  # Aquamarine Tiara
            self.assertEqual(item_name(items[0]), "Aquamarine Tiara")
            fleet = read_fleet_roster(dock_ram)
            self.assertEqual(len(fleet), 1)
            self.assertEqual(fleet[0].name, "Hermes II")
            self.assertEqual((fleet[0].ship_type_id, fleet[0].crew_capacity, fleet[0].cargo_capacity), (5, 30, 80))

        big_ram = _wram_to_env_ram("Shipyard_Lisbon_AfterBigShip")
        if big_ram is not None:
            fleet = read_fleet_roster(big_ram)
            self.assertEqual(len(fleet), 2)
            self.assertEqual(fleet[1].name, "NZ")
            self.assertEqual((fleet[1].ship_type_id, fleet[1].crew_capacity, fleet[1].cargo_capacity), (9, 70, 530))

        king_ram = _wram_to_env_ram("lisbon_meet_king")
        if king_ram is not None:
            items = read_item_inventory(king_ram)
            self.assertIn(42, items)  # Balm
            self.assertIn(20, items)  # Quadrant
            fleet = read_fleet_roster(king_ram)
            self.assertEqual(len(fleet), 2)
            self.assertEqual((fleet[0].ship_type_id, fleet[1].ship_type_id), (0x0A, 0x15))

    def test_facility_menu_screen_classification_distinguishes_shop_church_inn_bar_guild(self) -> None:
        self.assertEqual(
            detect_screen(UwnhState(game_mode=0x00, menu_indicator=0x50, menu_depth=0xB8, port_id=0x02)),
            Screen.ITEM_SHOP_MENU,
        )
        self.assertEqual(
            detect_screen(UwnhState(game_mode=0x00, menu_indicator=0x50, menu_depth=0xA0, port_id=0x02)),
            Screen.CHURCH_MENU,
        )
        self.assertEqual(
            detect_screen(UwnhState(game_mode=0x00, menu_indicator=0x50, menu_depth=0x90, port_id=0x02)),
            Screen.INN_MENU,
        )
        self.assertEqual(
            detect_screen(UwnhState(game_mode=0x00, menu_indicator=0x50, menu_depth=0x70, port_id=0x03)),
            Screen.BAR_MENU,
        )
        self.assertEqual(
            detect_screen(UwnhState(game_mode=0x00, menu_indicator=0x50, menu_depth=0x60, port_id=0x03)),
            Screen.GUILD_MENU,
        )
        # Harbor cutscene flicker (mi=0x07 at (7,8)) must never false-match HARBOR_MENU.
        self.assertNotEqual(
            detect_screen(UwnhState(game_mode=0x00, menu_indicator=0x07, menu_depth=0x03, port_id=0x03, indoor_x=7, local_y=8)),
            Screen.HARBOR_MENU,
        )
        # Indoor walk inside Guild at indoor_x=11 must not false-match MARKET_MENU.
        self.assertEqual(
            detect_screen(UwnhState(game_mode=0x3C, menu_indicator=0x10, port_id=0x32, indoor_x=11, camera_x=0, camera_y=0, port_rom_index=0)),
            Screen.INDOOR_WALK,
        )


class TestPortFacilitiesAndTiaraRemodelIntegration(unittest.TestCase):
    """Live emulator verification of ItemShopTask, ShipyardTask, GuildTask, BarTask, and Tiara+Remodel."""

    @staticmethod
    def _run_task(env, task, max_frames: int = 4500):
        from retro_harness.protocol import TaskStatus, WorldState

        task.reset(WorldState(frame=0, ram=env.get_ram(), info={}, obs=None, meta={}))
        status = TaskStatus.RUNNING
        reason = None
        for frame in range(1, max_frames):
            res = task.step(WorldState(frame=frame, ram=env.get_ram(), info={}, obs=None, meta={}))
            status, reason = res.status, res.reason
            if status != TaskStatus.RUNNING:
                break
            obs, _rew, term, trunc, _info = env.step(res.action.action if res.action else [0] * 12)
            if term or trunc:
                break
        return status, reason

    def test_lisbon_facilities_item_shop_shipyard_bar_guild(self) -> None:
        if not integration_ready() or not _state_path("Lisbon_Dock_0600_HighGold").exists():
            self.skipTest("ROM or Lisbon_Dock_0600_HighGold state not ready")
        from retro_harness.env import make_env
        from retro_harness.protocol import TaskStatus
        from uwnh.port_actions import BarTask, GuildTask, InnRestTask, ItemShopTask, ShipyardTask

        env = make_env(game=GAME_ID, state="Lisbon_Dock_0600_HighGold", game_dir=PROJECT_DIR, render_mode="rgb_array")
        try:
            env.reset()
            st_rest, r_rest = self._run_task(env, InnRestTask(target_hour=10))
            self.assertEqual(st_rest, TaskStatus.SUCCESS, r_rest)
            snap = env.em.get_state()

            # 1. Item Shop: buy Quadrant (slot 0) then sell Aquamarine Tiara (id 52)
            st_buy, r_buy = self._run_task(env, ItemShopTask(action="buy", slot=0))
            self.assertEqual(st_buy, TaskStatus.SUCCESS, r_buy)
            after_buy = read_state(env.get_ram())
            self.assertEqual(after_buy.gold, 61535)
            self.assertIn(20, after_buy.items)
            self.assertTrue(is_controllable_town(after_buy))

            st_sell, r_sell = self._run_task(env, ItemShopTask(action="sell", item_id=52))
            self.assertEqual(st_sell, TaskStatus.SUCCESS, r_sell)
            after_sell = read_state(env.get_ram())
            self.assertEqual(after_sell.gold, 64035)
            self.assertNotIn(52, after_sell.items)
            self.assertTrue(is_controllable_town(after_sell))

            # 2. Shipyard: remodel Hermes II (20 crew, 0 guns -> 100 cargo) & buy used Balsa
            env.em.set_state(snap)
            st_rem, r_rem = self._run_task(env, ShipyardTask(action="remodel_capacity", ship_slot=0, crew_bunks=20, gun_ports=0))
            self.assertEqual(st_rem, TaskStatus.SUCCESS, r_rem)
            after_rem = read_state(env.get_ram())
            self.assertEqual(after_rem.gold, 65295)
            self.assertEqual((after_rem.fleet[0].crew_capacity, after_rem.fleet[0].cargo_capacity), (20, 100))

            st_used, r_used = self._run_task(env, ShipyardTask(action="buy_used", ship_slot=0))
            self.assertEqual(st_used, TaskStatus.SUCCESS, r_used)
            after_used = read_state(env.get_ram())
            self.assertEqual(len(after_used.fleet), 2)
            self.assertEqual(after_used.fleet[1].name, "A")

            # 3. Bar (recruit 5 + treat 1) & Guild (Round Earth donate 100 + Adventurer Guild job 0)
            env.em.set_state(snap)
            st_bar, r_bar = self._run_task(env, BarTask(action="recruit", count=5))
            self.assertEqual(st_bar, TaskStatus.SUCCESS, r_bar)
            self.assertEqual(read_state(env.get_ram()).gold, 65315)

            st_don, r_don = self._run_task(env, GuildTask(building="round_earth", action="donate", amount=100))
            self.assertEqual(st_don, TaskStatus.SUCCESS, r_don)
            self.assertEqual(read_state(env.get_ram()).gold, 65215)

            st_job, r_job = self._run_task(env, GuildTask(building="guild", action="job", slot=0))
            self.assertEqual(st_job, TaskStatus.SUCCESS, r_job)
            self.assertTrue(is_controllable_town(read_state(env.get_ram())))
        finally:
            env.close()

    def test_clean_power_on_ch0_tiara_remodel_round_trip(self) -> None:
        if not integration_ready():
            self.skipTest("ROM bootstrap is not ready")
        from retro_harness.env import make_env
        from retro_harness.protocol import TaskStatus, WorldState
        from uwnh.joao_campaign import build_joao_opening_beats

        env = make_env(game=GAME_ID, state="NONE", game_dir=PROJECT_DIR, render_mode="rgb_array")
        try:
            obs, info = env.reset()
            beats = build_joao_opening_beats(
                include_boot=True,
                target_port="seville",
                return_port="lisbon",
                require_port_entry=True,
                collect_tiara_and_remodel=True,
            )
            frame = 0
            checkpoints: dict[str, UwnhState] = {}
            for beat in beats:
                beat.task.reset(WorldState(frame=frame, ram=env.get_ram(), info=info, obs=obs, meta={}))
                status = TaskStatus.RUNNING
                reason = None
                for _ in range(20000):
                    res = beat.task.step(WorldState(frame=frame, ram=env.get_ram(), info=info, obs=obs, meta={}))
                    status, reason = res.status, res.reason
                    if status != TaskStatus.RUNNING:
                        break
                    obs, _rew, term, trunc, info = env.step(res.action.action if res.action else [0] * 12)
                    frame += 1
                    if term or trunc:
                        break
                self.assertEqual(status, TaskStatus.SUCCESS, f"Beat {beat.id} failed: {reason}")
                checkpoints[beat.id] = read_state(env.get_ram())

            # Christiana's Aquamarine Tiara collected at 10 PM, sold for +2,500g, Hermes II remodeled to 100 cargo
            self.assertIn(52, checkpoints["ch0_christiana_tiara"].items)
            self.assertEqual(checkpoints["ch0_sell_tiara"].gold, 3500)
            self.assertEqual(
                (checkpoints["ch0_remodel_hermes"].fleet[0].crew_capacity, checkpoints["ch0_remodel_hermes"].fleet[0].cargo_capacity),
                (20, 100),
            )
            self.assertEqual(checkpoints["voyage_1_sail_seville"].port_rom_index, 1)
            self.assertEqual(checkpoints["voyage_2_sail_lisbon"].port_rom_index, 0)
            self.assertTrue(is_controllable_town(checkpoints["voyage_2_sail_lisbon"]))
            self.assertGreaterEqual(checkpoints["voyage_2_sail_lisbon"].gold or 0, 2000)
        finally:
            env.close()


class TestEquipDiscoveryAndCh1Progression(unittest.TestCase):
    """Verify equipped-item WRAM, 98-slot discovery table, X-menu equip, village discovery, and Ch1 beats."""

    def test_equipped_items_and_discovery_table_across_canonical_states(self) -> None:
        from uwnh.joao_campaign import _desired_flag_slot, build_ch1_discovery_beats
        from uwnh.uwnh_state import read_active_discoveries, read_discoveries, read_equipped_items

        start_ram = _wram_to_env_ram("Start")
        if start_ram is not None:
            self.assertEqual(read_equipped_items(start_ram), ())
            discs = read_discoveries(start_ram)
            self.assertEqual(len(discs), 98)
            self.assertEqual(len(read_active_discoveries(start_ram)), 50)
            self.assertTrue(discs[0].active and not discs[0].discovered)
            self.assertEqual((discs[0].world_x, discs[0].world_y), (168, 270))

        pre_b = _wram_to_env_ram("Guild_Bordeaux_DiscoveryPayout")
        post_b = _wram_to_env_ram("Bordeaux_Town_AfterDiscoveryPayout")
        if pre_b is not None and post_b is not None:
            self.assertEqual(read_equipped_items(pre_b), ())
            self.assertTrue(read_discoveries(pre_b)[0].discovered and read_discoveries(pre_b)[0].unreported)
            self.assertTrue(read_discoveries(post_b)[0].reported)

        t1 = _wram_to_env_ram("timbuktu")
        t2 = _wram_to_env_ram("timbuktu_post_discovery")
        if t1 is not None and t2 is not None:
            self.assertEqual(read_equipped_items(t1), (3, 18))
            self.assertEqual(find_building_doors(t1)["harbor"], (22, 25))
            self.assertTrue(read_discoveries(t1)[11].sighted and not read_discoveries(t1)[11].discovered)
            self.assertTrue(read_discoveries(t2)[11].discovered and read_discoveries(t2)[11].unreported)

        king_ram = _wram_to_env_ram("lisbon_meet_king")
        if king_ram is not None:
            self.assertEqual(read_equipped_items(king_ram), (3, 18))
            reported_count = sum(1 for d in read_discoveries(king_ram) if d.reported)
            self.assertEqual(reported_count, 42)

        # Red Landing Flag octant mapping (0=NNW..7=WNW)
        self.assertEqual(_desired_flag_slot((165, 528), (164, 530)), 5)  # SSW
        self.assertEqual(_desired_flag_slot((163, 528), (164, 530)), 4)  # SSE
        self.assertEqual(_desired_flag_slot((168, 272), (168, 270)), 1)  # N/NNE
        self.assertEqual(len(build_ch1_discovery_beats()), 17)
        self.assertEqual(len(build_ch1_discovery_beats(visit_mercator=True)), 23)

    def test_xmenu_equip_unequip_rapier_and_half_plate(self) -> None:
        if not integration_ready() or not _state_path("lisbon_meet_king").exists():
            self.skipTest("ROM or lisbon_meet_king state not ready")
        from retro_harness.env import make_env
        from retro_harness.protocol import TaskStatus
        from uwnh.port_menu import EquipItemTask

        env = make_env(game=GAME_ID, state="lisbon_meet_king", game_dir=PROJECT_DIR, render_mode="rgb_array")
        try:
            env.reset()
            st_u, r_u = TestPortFacilitiesAndTiaraRemodelIntegration._run_task(env, EquipItemTask(item_id=3, unequip=True), max_frames=2000)
            self.assertEqual(st_u, TaskStatus.SUCCESS, r_u)
            self.assertNotIn(3, read_state(env.get_ram()).equipped_items)

            st_e, r_e = TestPortFacilitiesAndTiaraRemodelIntegration._run_task(env, EquipItemTask(item_id=3, unequip=False), max_frames=2000)
            self.assertEqual(st_e, TaskStatus.SUCCESS, r_e)
            after = read_state(env.get_ram())
            self.assertIn(3, after.equipped_items)
            self.assertIn(18, after.equipped_items)
            self.assertTrue(is_controllable_town(after))
        finally:
            env.close()

    def test_timbuktu_village_discover_and_amsterdam_mercator(self) -> None:
        if not integration_ready() or not _state_path("timbuktu").exists() or not _state_path("Bordeaux_Town_AfterDiscoveryPayout").exists():
            self.skipTest("ROM or Timbuktu/Bordeaux states not ready")
        from retro_harness.env import make_env
        from retro_harness.protocol import TaskStatus
        from uwnh.joao_campaign import GuildTask, HarborDepartTask, InnRestTask, VillageDiscoverTask, WorldMapRouteTask
        from uwnh.uwnh_state import read_discoveries

        # 1. Timbuktu -> Harbor departure -> discover nearest village (#11 Clay Mosque) -> cast off
        env = make_env(game=GAME_ID, state="timbuktu", game_dir=PROJECT_DIR, render_mode="rgb_array")
        try:
            env.reset()
            st_dep, r_dep = TestPortFacilitiesAndTiaraRemodelIntegration._run_task(env, HarborDepartTask(min_food=200, min_water=200), max_frames=3000)
            self.assertEqual(st_dep, TaskStatus.SUCCESS, r_dep)
            st_v, r_v = TestPortFacilitiesAndTiaraRemodelIntegration._run_task(env, VillageDiscoverTask(), max_frames=8000)
            self.assertEqual(st_v, TaskStatus.SUCCESS, r_v)
            d11 = read_discoveries(env.get_ram())[11]
            self.assertTrue(d11.discovered and d11.unreported)
        finally:
            env.close()

        # 2. Bordeaux -> sail & dock Amsterdam -> Mercator Learn Cartography + Contract + Report Map
        env2 = make_env(game=GAME_ID, state="Bordeaux_Town_AfterDiscoveryPayout", game_dir=PROJECT_DIR, render_mode="rgb_array")
        try:
            env2.reset()
            for task, lim in [
                (HarborDepartTask(min_food=250, min_water=250), 3000),
                (WorldMapRouteTask("amsterdam", dock_on_arrival=True, require_port_entry=True), 12000),
                (InnRestTask(target_hour=10, only_if_closed=True), 3000),
                (GuildTask(building="cartographer", action="learn_skills"), 3500),
                (GuildTask(building="cartographer", action="contract"), 3500),
                (GuildTask(building="cartographer", action="report_map"), 3500),
            ]:
                st_t, r_t = TestPortFacilitiesAndTiaraRemodelIntegration._run_task(env2, task, max_frames=lim)
                self.assertEqual(st_t, TaskStatus.SUCCESS, f"{task.name}: {r_t}")
            end = read_state(env2.get_ram())
            self.assertEqual(end.port_rom_index, 33)
            self.assertLess(end.gold or 0, 93355)
            self.assertTrue(is_controllable_town(end))
        finally:
            env2.close()

    def test_clean_power_on_ch0_to_ch1_stonehenge_bordeaux_payout(self) -> None:
        if not integration_ready():
            self.skipTest("ROM bootstrap is not ready")
        from retro_harness.env import make_env
        from retro_harness.protocol import TaskStatus, WorldState
        from uwnh.joao_campaign import build_ch1_discovery_beats
        from uwnh.uwnh_state import read_discoveries

        env = make_env(game=GAME_ID, state="NONE", game_dir=PROJECT_DIR, render_mode="rgb_array")
        try:
            obs, info = env.reset()
            beats = build_ch1_discovery_beats(
                include_boot=True,
                collect_tiara_and_remodel=True,
                equip_rapier=True,
                discovery_id=0,
                collector_port="bordeaux",
            )
            frame = 0
            checkpoints: dict[str, UwnhState] = {}
            for beat in beats:
                beat.task.reset(WorldState(frame=frame, ram=env.get_ram(), info=info, obs=obs, meta={}))
                status = TaskStatus.RUNNING
                reason = None
                for _ in range(30000):
                    res = beat.task.step(WorldState(frame=frame, ram=env.get_ram(), info=info, obs=obs, meta={}))
                    status, reason = res.status, res.reason
                    if status != TaskStatus.RUNNING:
                        break
                    obs, _rew, term, trunc, info = env.step(res.action.action if res.action else [0] * 12)
                    frame += 1
                    if term or trunc:
                        break
                self.assertEqual(status, TaskStatus.SUCCESS, f"Beat {beat.id} failed: {reason}")
                checkpoints[beat.id] = read_state(env.get_ram())

            self.assertIn(3, checkpoints["ch0_equip_rapier"].equipped_items)
            self.assertEqual(checkpoints["ch0_sell_tiara"].gold, 3500)
            self.assertEqual(checkpoints["ch1_discover_village"].story_chapter, 1)
            self.assertEqual(checkpoints["ch1_discover_village"].adventure_fame, 50)
            end = checkpoints["ch1_report_bordeaux"]
            self.assertEqual(end.port_rom_index, 27)
            self.assertTrue(is_controllable_town(end))
            self.assertEqual(end.adventure_fame, 130)
            self.assertGreaterEqual(end.gold or 0, 4900)
            self.assertTrue(read_discoveries(env.get_ram())[0].reported)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
