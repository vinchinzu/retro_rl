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

from retro_harness.env import make_env
from uwnh.rom_manager import GAME_ID, integration_ready
from uwnh.uwnh_state import read_state


INTEGRATION_DIR = PROJECT_DIR / "custom_integrations" / GAME_ID


class TestAdventureFameTracking(unittest.TestCase):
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

    def _read_state(self, state_name: str):
        env = self._make_env_or_skip(state_name)
        try:
            env.reset()
            return read_state(env.get_ram())
        finally:
            env.close()

    def test_bordeaux_discovery_report_increases_adventure_fame_by_80(self) -> None:
        before = self._read_state("Guild_Bordeaux_DiscoveryPayout")
        after = self._read_state("Bordeaux_Town_AfterDiscoveryPayout")

        self.assertEqual(before.adventure_fame, 200)
        self.assertEqual(after.adventure_fame, 280)
        self.assertEqual(after.adventure_fame - before.adventure_fame, 80)

    def test_character_bordeaux_fame_matches_post_report_town_state(self) -> None:
        town = self._read_state("Bordeaux_Town_AfterDiscoveryPayout")
        fame = self._read_state("Character_Bordeaux_Fame")

        self.assertEqual(town.adventure_fame, 280)
        self.assertEqual(fame.adventure_fame, 280)

    def test_early_lisbon_starts_with_zero_adventure_fame(self) -> None:
        state = self._read_state("PortMenu_Lisbon")
        self.assertEqual(state.adventure_fame, 0)


if __name__ == "__main__":
    unittest.main()
