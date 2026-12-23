from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("SDL_SOFTWARE_RENDERER", "1")

TESTS_DIR = Path(__file__).resolve().parent
PROJECT_DIR = TESTS_DIR.parent
ROOT_DIR = PROJECT_DIR.parent
for path in (ROOT_DIR, PROJECT_DIR):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from uwnh.market_rates import (
    LIVE_MARKET_RATE_BLOCK_OFFSET,
    MARKET_RATE_BLOCK_LENGTH,
    SNAPSHOT_MARKET_RATE_BLOCK_OFFSET,
    compute_market_display_percent,
    looks_like_market_trading_screen,
    read_market_rate_snapshot,
)
from retro_harness.env import make_env
from uwnh.save_state_tools import MutableSaveState
from uwnh.rom_manager import GAME_ID, integration_ready
from uwnh.uwnh_state import UwnhState, read_state


INTEGRATION_DIR = PROJECT_DIR / "custom_integrations" / GAME_ID

LISBON_100_BLOCK = (49, 50, 52, 50, 45, 54, 52, 51, 51, 51)
LISBON_97_BLOCK = (45, 46, 54, 46, 41, 50, 48, 47, 47, 47)
LISBON_110_BLOCK = (58, 59, 69, 59, 54, 63, 61, 60, 60, 60)


class TestMarketRateHelpers(unittest.TestCase):
    def test_compute_market_display_percent_matches_known_blocks(self) -> None:
        self.assertEqual(compute_market_display_percent(list(LISBON_97_BLOCK)), 97)
        self.assertEqual(compute_market_display_percent(list(LISBON_100_BLOCK)), 100)
        self.assertEqual(compute_market_display_percent(list(LISBON_110_BLOCK)), 110)

    def test_market_trading_screen_signature(self) -> None:
        self.assertTrue(
            looks_like_market_trading_screen(
                UwnhState(
                    game_mode=0x00,
                    menu_indicator=0x0F,
                    menu_depth=0,
                    port_id=0xC8,
                )
            )
        )
        self.assertTrue(
            looks_like_market_trading_screen(
                UwnhState(
                    game_mode=0x00,
                    menu_indicator=0x0F,
                    menu_depth=1,
                    port_id=0xC8,
                )
            )
        )
        self.assertTrue(
            looks_like_market_trading_screen(
                UwnhState(
                    game_mode=0x08,
                    menu_indicator=0x10,
                    menu_depth=3,
                    quantity_active=0x80,
                    indoor_x=11,
                    port_rom_index=0,
                )
            )
        )
        self.assertFalse(
            looks_like_market_trading_screen(
                UwnhState(
                    game_mode=0x00,
                    menu_indicator=0x57,
                    menu_depth=0,
                    port_id=0xC8,
                )
            )
        )

    def test_read_market_rate_snapshot_respects_state_guard(self) -> None:
        ram = bytearray(SNAPSHOT_MARKET_RATE_BLOCK_OFFSET + MARKET_RATE_BLOCK_LENGTH + 1)
        ram[
            SNAPSHOT_MARKET_RATE_BLOCK_OFFSET :
            SNAPSHOT_MARKET_RATE_BLOCK_OFFSET + MARKET_RATE_BLOCK_LENGTH
        ] = bytes(
            LISBON_100_BLOCK
        )

        snapshot = read_market_rate_snapshot(ram)
        self.assertIsNotNone(snapshot)
        assert snapshot is not None
        self.assertEqual(snapshot.source_offset, SNAPSHOT_MARKET_RATE_BLOCK_OFFSET)
        self.assertEqual(snapshot.raw_subindices, LISBON_100_BLOCK)
        self.assertEqual(snapshot.display_percent, 100)

        hidden = read_market_rate_snapshot(
            ram,
            state=UwnhState(
                game_mode=0x40,
                menu_indicator=0x57,
                menu_depth=0,
                port_id=0x1B,
            ),
        )
        self.assertIsNone(hidden)


class TestNamedStateMarketRateBlocks(unittest.TestCase):
    def _load_named_ram_or_skip(self, state_name: str):
        path = INTEGRATION_DIR / f"{state_name}.state"
        if not path.exists():
            self.skipTest(f"{state_name}.state is not present")
        return MutableSaveState.load(path).ram

    def test_named_price_lists_decode_known_display_percents(self) -> None:
        expected = {
            "Market_Lisbon_Buy": (LISBON_100_BLOCK, 100),
            "AfterBigShip_Working": (LISBON_97_BLOCK, 97),
            "Market_Seville_PriceList": (LISBON_100_BLOCK, 100),
        }
        for state_name, (expected_block, expected_percent) in expected.items():
            with self.subTest(state=state_name):
                ram = self._load_named_ram_or_skip(state_name)
                snapshot = read_market_rate_snapshot(ram)
                self.assertIsNotNone(snapshot)
                assert snapshot is not None
                self.assertEqual(snapshot.source_offset, SNAPSHOT_MARKET_RATE_BLOCK_OFFSET)
                self.assertEqual(snapshot.raw_subindices, expected_block)
                self.assertEqual(snapshot.display_percent, expected_percent)


class TestMarketRatesIntegration(unittest.TestCase):
    def _make_env_or_skip(self, state_name: str):
        if not integration_ready():
            self.skipTest("ROM bootstrap is not ready")
        path = INTEGRATION_DIR / f"{state_name}.state"
        if not path.exists():
            self.skipTest(f"{state_name}.state is not present")
        try:
            return make_env(
                game=GAME_ID,
                state=state_name,
                game_dir=PROJECT_DIR,
                render_mode="rgb_array",
            )
        except Exception as exc:  # pragma: no cover - local emulator dependent
            self.skipTest(str(exc))

    def test_after_big_ship_working_populates_market_rates_in_read_state(self) -> None:
        env = self._make_env_or_skip("AfterBigShip_Working")
        try:
            env.reset()
            state = read_state(env.get_ram())
            self.assertEqual(state.market_rate_display_percent, 97)
            self.assertEqual(state.market_rate_subindices, LISBON_97_BLOCK)
            snapshot = read_market_rate_snapshot(env.get_ram(), state=state)
            self.assertIsNotNone(snapshot)
            assert snapshot is not None
            self.assertEqual(snapshot.source_offset, LIVE_MARKET_RATE_BLOCK_OFFSET)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
