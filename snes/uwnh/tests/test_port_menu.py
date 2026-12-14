"""Tests for PortMenuTask automation.

These tests verify that port menu navigation and common tasks
work correctly.
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("SDL_SOFTWARE_RENDERER", "1")

PROJECT_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = PROJECT_DIR.parent
for path in (ROOT_DIR, PROJECT_DIR):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from retro_harness.env import make_env
from uwnh.uwnh_bot import GAME_ID, integration_ready
from uwnh.uwnh_screens import Screen, detect_screen
from uwnh.uwnh_state import read_state

from uwnh.port_menu import (
    PortMenuTask,
    SEVILLE_FISH_GOOD_ID,
    SEVILLE_RECORDED_SELL_GOOD_ID,
    TaskResult,
)


class MockEnv:
    """Mock environment for testing."""
    
    def __init__(self):
        self.action_space = Mock()
        self.action_space.shape = (12,)
        self._ram = bytearray(147456)
    
    def get_ram(self):
        return self._ram
    
    def step(self, action):
        return None, 0, False, False, {}


class TestPortMenuTaskBasics(unittest.TestCase):
    """Test basic PortMenuTask functionality."""
    
    def test_import_port_menu_task(self):
        """PortMenuTask can be imported."""
        try:
            from uwnh.port_menu import PortMenuTask, TaskResult
        except ImportError as e:
            self.fail(f"Failed to import PortMenuTask: {e}")
    
    def test_task_result_creation(self):
        """TaskResult dataclass works."""
        result = TaskResult(
            success=True,
            message="Test message",
            gold_delta=-100,
        )
        
        self.assertTrue(result.success)
        self.assertEqual(result.message, "Test message")
        self.assertEqual(result.gold_delta, -100)

    def test_sell_goods_without_recording_fails_with_hint(self):
        task = PortMenuTask(MockEnv())
        result = task.sell_goods(good_id=1, quantity=1)

        self.assertFalse(result.success)
        self.assertIn("record_menu_sequence.py", result.message)

    def test_hire_sailors_without_recording_fails_with_hint(self):
        task = PortMenuTask(MockEnv())
        result = task.hire_sailors(count=5)

        self.assertFalse(result.success)
        self.assertIn("Bar_Lisbon_Hire", result.message)

    def test_save_game_without_save_anchor_fails_with_hint(self):
        task = PortMenuTask(MockEnv())
        result = task.save_game()

        self.assertFalse(result.success)
        self.assertIn("Lisbon_Dock_0600", result.message)

    def test_buy_goods_wrong_good_id_fails(self):
        task = PortMenuTask(MockEnv())
        result = task.buy_goods(good_id=99, quantity=1)

        self.assertFalse(result.success)
        self.assertIn("good_id=0", result.message)

    def test_sell_goods_wrong_good_id_fails(self):
        task = PortMenuTask(MockEnv())
        result = task.sell_goods(good_id=5, quantity=1)

        self.assertFalse(result.success)
        self.assertIn("record", result.message.lower())

    def test_sell_goods_quantity_gt_1_fails(self):
        task = PortMenuTask(MockEnv())
        result = task.sell_goods(good_id=SEVILLE_RECORDED_SELL_GOOD_ID, quantity=5)

        self.assertFalse(result.success)
        self.assertIn("quantity=1", result.message)

    def test_buy_supplies_non_default_bundle_fails(self):
        task = PortMenuTask(MockEnv())
        result = task.buy_supplies(food=50, water=50)

        self.assertFalse(result.success)
        # Fails either because anchor is wrong or because bundle isn't supported
        self.assertTrue(
            "Harbor_Lisbon_Supply" in result.message or "food=30" in result.message
        )

    def test_repair_ship_always_fails(self):
        task = PortMenuTask(MockEnv())
        result = task.repair_ship()

        self.assertFalse(result.success)
        self.assertIn("not recorded", result.message)

    def test_rest_from_wrong_state_fails(self):
        task = PortMenuTask(MockEnv())
        result = task.rest()

        self.assertFalse(result.success)
        self.assertIn("Inn_Lisbon_Menu", result.message)

    def test_go_to_market_from_wrong_state_fails(self):
        task = PortMenuTask(MockEnv())
        result = task.go_to_market()

        self.assertFalse(result.success)
        self.assertIn("record", result.message.lower())

    def test_go_to_harbor_from_wrong_state_fails(self):
        task = PortMenuTask(MockEnv())
        result = task.go_to_harbor()

        self.assertFalse(result.success)

    def test_go_to_guild_from_wrong_state_fails(self):
        task = PortMenuTask(MockEnv())
        result = task.go_to_guild()

        self.assertFalse(result.success)
        self.assertIn("Guild_Lisbon_Menu", result.message)

    def test_go_to_bank_from_wrong_state_fails(self):
        task = PortMenuTask(MockEnv())
        result = task.go_to_bank()

        self.assertFalse(result.success)
        self.assertIn("Bank_Lisbon_Menu", result.message)

    def test_go_to_shipyard_from_wrong_state_fails(self):
        task = PortMenuTask(MockEnv())
        result = task.go_to_shipyard()

        self.assertFalse(result.success)
        self.assertIn("Shipyard_Lisbon_Menu", result.message)


class TestPortMenuTaskIntegration(unittest.TestCase):
    """Integration tests with real game - skipped in CI."""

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
        except Exception as exc:  # pragma: no cover - depends on local emulator install
            self.skipTest(str(exc))

    def test_buy_goods_at_market(self):
        """Buy one lot of Seville fish from the stable quantity prompt."""
        env = self._make_env("Market_Seville_FishQuantity")
        try:
            env.reset()
            task = PortMenuTask(env)
            result = task.buy_goods(good_id=SEVILLE_FISH_GOOD_ID, quantity=1)

            self.assertTrue(result.success, result.message)
            self.assertEqual(result.gold_delta, -22)
            self.assertIsNotNone(result.final_state)
            if result.final_state is not None:
                self.assertEqual(result.final_state.gold, 14)
        finally:
            env.close()

    def test_buy_goods_at_market_with_high_gold_prompt(self):
        """High-gold quantity prompts should still buy exactly one lot."""
        env = self._make_env("Market_Seville_FishQuantity_65535Gold")
        try:
            env.reset()
            task = PortMenuTask(env)
            result = task.buy_goods(good_id=SEVILLE_FISH_GOOD_ID, quantity=1)

            self.assertTrue(result.success, result.message)
            self.assertEqual(result.gold_delta, -22)
            self.assertIsNotNone(result.final_state)
            if result.final_state is not None:
                # Legacy fixture only patched WRAM 0x25F3..0x25F4 (u32_le@0x25F4 = 255 -> 233).
                self.assertEqual(result.final_state.gold, 233)
        finally:
            env.close()

    def test_buy_goods_from_market_desk(self):
        """Replay the validated Seville desk-to-fish-buy route."""
        env = self._make_env("Market_Seville_Desk")
        try:
            env.reset()
            task = PortMenuTask(env)
            result = task.buy_goods(good_id=SEVILLE_FISH_GOOD_ID, quantity=1)

            self.assertTrue(result.success, result.message)
            self.assertEqual(result.gold_delta, -22)
            self.assertIsNotNone(result.final_state)
            if result.final_state is not None:
                self.assertEqual(result.final_state.gold, 14)
        finally:
            env.close()

    def test_buy_supplies_at_harbor(self):
        """Execute the validated default Lisbon harbor supply bundle route."""
        env = self._make_env("Harbor_Lisbon_Supply")
        try:
            env.reset()
            task = PortMenuTask(env)
            result = task.buy_supplies(food=30, water=30)

            self.assertTrue(result.success, result.message)
            self.assertIsNotNone(result.final_state)
            if result.final_state is not None:
                self.assertEqual(detect_screen(result.final_state), Screen.HARBOR_MENU)
        finally:
            env.close()

    def test_hire_sailors_at_bar(self):
        """Hire 10 sailors from the validated Lisbon bar quantity prompt."""
        env = self._make_env("Bar_Lisbon_Hire")
        try:
            env.reset()
            task = PortMenuTask(env)
            result = task.hire_sailors(count=10)

            self.assertTrue(result.success, result.message)
            # True u32_le cost for hiring 10 sailors at 44 gold each is 440 gold.
            self.assertEqual(result.gold_delta, -440)
            self.assertIsNotNone(result.final_state)
            if result.final_state is not None:
                self.assertEqual(detect_screen(result.final_state), Screen.BAR_MENU)
        finally:
            env.close()

    def test_rest_at_inn(self):
        """Accept the default inn checkout prompt and reach the nap screen."""
        env = self._make_env("Inn_Lisbon_Menu")
        try:
            env.reset()
            task = PortMenuTask(env)
            result = task.rest()

            self.assertTrue(result.success, result.message)
            self.assertIsNotNone(result.final_state)
            if result.final_state is not None:
                self.assertEqual(detect_screen(result.final_state), Screen.INN_MENU)
        finally:
            env.close()

    def test_sell_goods_from_sell_prompt(self):
        """Sell one lot from the recorded Seville sell quantity prompt."""
        env = self._make_env("Market_Seville_SellQuantity")
        try:
            env.reset()
            task = PortMenuTask(env)
            result = task.sell_goods(good_id=SEVILLE_RECORDED_SELL_GOOD_ID, quantity=1)

            self.assertTrue(result.success, result.message)
            self.assertEqual(result.gold_delta, 47)
            self.assertIsNotNone(result.final_state)
            if result.final_state is not None:
                self.assertEqual(result.final_state.gold, 83)
                self.assertEqual(detect_screen(result.final_state), Screen.DIALOGUE)
        finally:
            env.close()

    def test_sell_goods_from_price_list(self):
        """Replay the recorded Seville sell route from the price list anchor."""
        env = self._make_env("Market_Seville_PriceList")
        try:
            env.reset()
            task = PortMenuTask(env)
            result = task.sell_goods(good_id=SEVILLE_RECORDED_SELL_GOOD_ID, quantity=1)

            self.assertTrue(result.success, result.message)
            self.assertEqual(result.gold_delta, 47)
            self.assertIsNotNone(result.final_state)
            if result.final_state is not None:
                self.assertEqual(result.final_state.gold, 83)
                self.assertEqual(detect_screen(result.final_state), Screen.DIALOGUE)
        finally:
            env.close()

    def test_save_game_from_dock_overview_commits_sram(self):
        """Field save from Lisbon dock should modify SRAM and return to town."""
        env = self._make_env("Lisbon_Dock_0600")
        try:
            env.reset()
            task = PortMenuTask(env)
            result = task.save_game()

            self.assertTrue(result.success, result.message)
            self.assertGreater(result.sram_changed_bytes, 0)
            self.assertIsNotNone(result.final_state)
            if result.final_state is not None:
                self.assertEqual(detect_screen(result.final_state), Screen.PORT_OVERVIEW)
        finally:
            env.close()

    def test_save_game_from_inn_prompt_rejects_non_committing_flow(self):
        """Inn save prompt should not be treated as a verified SRAM save path."""
        env = self._make_env("Inn_Lisbon_SaveMenu")
        try:
            env.reset()
            task = PortMenuTask(env)
            result = task.save_game()

            self.assertFalse(result.success)
            self.assertIn("does not commit a verified SRAM save", result.message)
        finally:
            env.close()

    def test_go_to_bank_from_bank_anchor(self):
        """Bank anchor should be recognized as an already-open bank branch."""
        env = self._make_env("Bank_Lisbon_Menu")
        try:
            env.reset()
            task = PortMenuTask(env)
            result = task.go_to_bank()

            self.assertTrue(result.success, result.message)
            self.assertEqual(result.screen, Screen.BANK_MENU)
        finally:
            env.close()

    def test_choose_bank_default_option(self):
        """Selecting the default bank option should enter a dialogue branch."""
        env = self._make_env("Bank_Lisbon_Menu")
        try:
            env.reset()
            task = PortMenuTask(env)
            result = task.choose_bank_option(0)

            self.assertTrue(result.success, result.message)
            self.assertIsNotNone(result.final_state)
            if result.final_state is not None:
                self.assertEqual(detect_screen(result.final_state), Screen.DIALOGUE)
        finally:
            env.close()

    def test_open_bank_deposit_prompt(self):
        """Bank deposit should advance through the clerk dialogue into an amount prompt."""
        env = self._make_env("Bank_Lisbon_Menu")
        try:
            env.reset()
            task = PortMenuTask(env)
            result = task.open_bank_deposit_prompt()

            self.assertTrue(result.success, result.message)
            self.assertIsNotNone(result.final_state)
            if result.final_state is not None:
                self.assertEqual(detect_screen(result.final_state), Screen.QUANTITY_PROMPT)
        finally:
            env.close()

    def test_open_bank_borrow_prompt(self):
        """Bank borrow should advance through the clerk dialogue into an amount prompt."""
        env = self._make_env("Bank_Lisbon_Menu")
        try:
            env.reset()
            task = PortMenuTask(env)
            result = task.open_bank_borrow_prompt()

            self.assertTrue(result.success, result.message)
            self.assertIsNotNone(result.final_state)
            if result.final_state is not None:
                self.assertEqual(detect_screen(result.final_state), Screen.QUANTITY_PROMPT)
        finally:
            env.close()

    def test_go_to_guild_from_guild_anchor(self):
        """Guild anchor should be recognized as an already-open guild branch."""
        env = self._make_env("Guild_Lisbon_Menu")
        try:
            env.reset()
            task = PortMenuTask(env)
            result = task.go_to_guild()

            self.assertTrue(result.success, result.message)
            self.assertEqual(result.screen, Screen.GUILD_MENU)
        finally:
            env.close()

    def test_go_to_shipyard_from_shipyard_anchor(self):
        """Shipyard anchor should be recognized as an already-open shipyard branch."""
        env = self._make_env("Shipyard_Lisbon_Menu")
        try:
            env.reset()
            task = PortMenuTask(env)
            result = task.go_to_shipyard()

            self.assertTrue(result.success, result.message)
            self.assertEqual(result.screen, Screen.SHIPYARD_MENU)
        finally:
            env.close()

    def test_choose_shipyard_default_option(self):
        """Selecting the default shipyard option should enter a dialogue branch."""
        env = self._make_env("Shipyard_Lisbon_Menu")
        try:
            env.reset()
            task = PortMenuTask(env)
            result = task.choose_shipyard_option(0)

            self.assertTrue(result.success, result.message)
            self.assertIsNotNone(result.final_state)
            if result.final_state is not None:
                self.assertEqual(detect_screen(result.final_state), Screen.DIALOGUE)
        finally:
            env.close()

    def test_open_shipyard_new_ship_prompt(self):
        """Shipyard new-ship route should advance into the ship list submenu."""
        env = self._make_env("Shipyard_Lisbon_Menu")
        try:
            env.reset()
            task = PortMenuTask(env)
            result = task.open_shipyard_new_ship_prompt()

            self.assertTrue(result.success, result.message)
            self.assertIsNotNone(result.final_state)
            if result.final_state is not None:
                self.assertEqual(detect_screen(result.final_state), Screen.SUBMENU)
        finally:
            env.close()

    def test_open_shipyard_used_ship_prompt(self):
        """Shipyard used-ship route should advance into the ship list submenu."""
        env = self._make_env("Shipyard_Lisbon_Menu")
        try:
            env.reset()
            task = PortMenuTask(env)
            result = task.open_shipyard_used_ship_prompt()

            self.assertTrue(result.success, result.message)
            self.assertIsNotNone(result.final_state)
            if result.final_state is not None:
                self.assertEqual(detect_screen(result.final_state), Screen.SUBMENU)
        finally:
            env.close()

    def test_open_shipyard_repair_prompt(self):
        """Shipyard repair should reach the ship-selection submenu."""
        env = self._make_env("Shipyard_Lisbon_Menu")
        try:
            env.reset()
            task = PortMenuTask(env)
            result = task.open_shipyard_repair_prompt()

            self.assertTrue(result.success, result.message)
            self.assertIsNotNone(result.final_state)
            if result.final_state is not None:
                self.assertEqual(detect_screen(result.final_state), Screen.SUBMENU)
        finally:
            env.close()

    def test_open_shipyard_remodel_prompt(self):
        """Shipyard remodel should reach the remodel submenu."""
        env = self._make_env("Shipyard_Lisbon_Menu")
        try:
            env.reset()
            task = PortMenuTask(env)
            result = task.open_shipyard_remodel_prompt()

            self.assertTrue(result.success, result.message)
            self.assertIsNotNone(result.final_state)
            if result.final_state is not None:
                self.assertEqual(detect_screen(result.final_state), Screen.SUBMENU)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
