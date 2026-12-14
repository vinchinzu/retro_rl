from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("SDL_SOFTWARE_RENDERER", "1")

PROJECT_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = PROJECT_DIR.parent
for path in (ROOT_DIR, PROJECT_DIR):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from uwnh.navigation_discovery import (
    approach_counter_and_talk,
    discover_outdoor_entry_probes,
    discover_outdoor_positions,
)
from retro_harness.env import make_env
from uwnh.uwnh_bot import GAME_ID, integration_ready
from uwnh.uwnh_screens import Screen


class TestNavigationDiscoveryIntegration(unittest.TestCase):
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

    def test_sail_to_athens_discovers_harbor_entry(self) -> None:
        env = self._make_env("sail_to_athens")
        try:
            env.reset()
            positions = discover_outdoor_positions(env)
            probes = discover_outdoor_entry_probes(env, positions)

            harbor_probe = next(
                (
                    probe
                    for probe in probes
                    if probe.action == "UP"
                    and probe.source.fingerprint.local_x == 1
                    and probe.outcome.fingerprint.local_y == 11
                    and probe.outcome.fingerprint.indoor_x == 5
                ),
                None,
            )
            self.assertIsNotNone(harbor_probe)
        finally:
            env.close()

    def test_athens_buy_art_discovers_istanbul_market_menu(self) -> None:
        env = self._make_env("athens_buy_art")
        try:
            env.reset()
            positions = discover_outdoor_positions(env)
            probes = discover_outdoor_entry_probes(env, positions)

            market_probe = next(
                (
                    probe
                    for probe in probes
                    if probe.action == "UP"
                    and probe.source.fingerprint.local_x == 11
                    and probe.outcome.fingerprint.local_y == 12
                    and probe.outcome.fingerprint.indoor_x == 7
                ),
                None,
            )
            self.assertIsNotNone(market_probe)
            assert market_probe is not None

            interaction = approach_counter_and_talk(env, market_probe.outcome.snapshot)
            self.assertEqual(interaction.after_first_talk.fingerprint.port_id, 53)
            self.assertIsNotNone(interaction.after_second_talk)
            if interaction.after_second_talk is not None:
                self.assertEqual(
                    interaction.after_second_talk.fingerprint.screen,
                    Screen.MARKET_MENU.value,
                )
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
