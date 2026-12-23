from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path
import hashlib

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
from retro_harness.controls import SNES_RIGHT, SNES_X
from uwnh.rom_manager import DEFAULT_STATE, GAME_ID, REQUIRED_STATES, integration_ready


class TestBootstrapLayout(unittest.TestCase):
    def test_expected_files_exist(self) -> None:
        required_paths = [
            PROJECT_DIR / "run_bot.sh",
            PROJECT_DIR / "uwnh_bot.py",
            PROJECT_DIR / "uwnh_state.py",
            PROJECT_DIR / "uwnh_screens.py",
            PROJECT_DIR / "scripts" / "ram_explorer.py",
            PROJECT_DIR / "docs" / "bootstrap.md",
            PROJECT_DIR / "docs" / "ram" / "discovery_log.md",
            PROJECT_DIR / "docs" / "screens" / "state_matrix.md",
            PROJECT_DIR / "custom_integrations" / GAME_ID / "data.json",
            PROJECT_DIR / "custom_integrations" / GAME_ID / "metadata.json",
            PROJECT_DIR / "custom_integrations" / GAME_ID / "scenario.json",
        ]
        for path in required_paths:
            with self.subTest(path=path):
                self.assertTrue(path.exists(), path)

    def test_metadata_default_state(self) -> None:
        metadata_path = PROJECT_DIR / "custom_integrations" / GAME_ID / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        self.assertEqual(metadata["default_state"], DEFAULT_STATE)

    def test_state_matrix_lists_required_states(self) -> None:
        state_matrix = (PROJECT_DIR / "docs" / "screens" / "state_matrix.md").read_text(
            encoding="utf-8"
        )
        for state in REQUIRED_STATES:
            with self.subTest(state=state):
                self.assertIn(state, state_matrix)


class TestBootstrapRuntime(unittest.TestCase):
    def _make_env_or_skip(self, state: str):
        if not integration_ready():
            self.skipTest("ROM bootstrap is not ready")
        try:
            return make_env(game=GAME_ID, state=state, game_dir=PROJECT_DIR, render_mode="rgb_array")
        except Exception as exc:  # pragma: no cover - only hits when local assets are incomplete
            self.skipTest(str(exc))

    def test_cold_boot_smoke(self) -> None:
        env = self._make_env_or_skip("NONE")
        try:
            obs, info = env.reset()
            ram = env.get_ram()
            self.assertEqual(obs.ndim, 3)
            self.assertGreater(obs.shape[0], 0)
            self.assertGreater(obs.shape[1], 0)
            self.assertGreater(len(ram), 0)

            for _ in range(5):
                obs, reward, terminated, truncated, info = env.step([0] * env.action_space.shape[0])
                self.assertFalse(terminated and truncated)

            self.assertEqual(len(env.get_ram()), len(ram))
        finally:
            env.close()

    def test_required_states_load_if_present(self) -> None:
        present = [
            state for state in REQUIRED_STATES
            if (PROJECT_DIR / "custom_integrations" / GAME_ID / f"{state}.state").exists()
        ]
        if not present:
            self.skipTest("No canonical states are present yet")

        for state in REQUIRED_STATES:
            state_path = PROJECT_DIR / "custom_integrations" / GAME_ID / f"{state}.state"
            if not state_path.exists():
                continue
            with self.subTest(state=state):
                env = self._make_env_or_skip(state)
                try:
                    obs, info = env.reset()
                    ram = env.get_ram()
                    self.assertEqual(obs.ndim, 3)
                    self.assertGreater(len(ram), 0)
                finally:
                    env.close()

    def test_start_working_replay_is_deterministic_if_present(self) -> None:
        state_path = PROJECT_DIR / "custom_integrations" / GAME_ID / "Start_Working.state"
        if not state_path.exists():
            self.skipTest("Start_Working.state is not present")

        def run_macro(button: int, hold_frames: int, idle_frames: int) -> str:
            env = self._make_env_or_skip("Start_Working")
            try:
                obs, info = env.reset()
                action = [0] * env.action_space.shape[0]
                action[button] = 1
                for _ in range(hold_frames):
                    obs, reward, terminated, truncated, info = env.step(action)
                    if terminated or truncated:
                        break

                action = [0] * env.action_space.shape[0]
                for _ in range(idle_frames):
                    obs, reward, terminated, truncated, info = env.step(action)
                    if terminated or truncated:
                        break

                return hashlib.sha1(obs.tobytes()).hexdigest()
            finally:
                env.close()

        self.assertEqual(run_macro(SNES_X, 12, 45), run_macro(SNES_X, 12, 45))
        self.assertEqual(run_macro(SNES_RIGHT, 30, 15), run_macro(SNES_RIGHT, 30, 15))
