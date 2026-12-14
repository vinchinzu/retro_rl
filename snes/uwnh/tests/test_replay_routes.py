from __future__ import annotations

import gzip
import hashlib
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

from retro_harness.controls import SNES_A, SNES_B, SNES_DOWN, SNES_LEFT, SNES_RIGHT, SNES_UP, SNES_X
from retro_harness.env import make_env
from uwnh.task_routes import load_recorded_task, replay_recorded_task
from uwnh.uwnh_bot import GAME_ID, integration_ready
from uwnh.uwnh_state import read_state


class TestReplayRoutes(unittest.TestCase):
    def _skip_if_missing(self, *states: str) -> None:
        if not integration_ready():
            self.skipTest("ROM bootstrap is not ready")
        for state in states:
            path = PROJECT_DIR / "custom_integrations" / GAME_ID / f"{state}.state"
            if not path.exists():
                self.skipTest(f"{state}.state is not present")

    def _run_macro(self, state: str, sequence: list[tuple[int | None, int]]) -> str:
        try:
            env = make_env(game=GAME_ID, state=state, game_dir=PROJECT_DIR, render_mode="rgb_array")
        except Exception as exc:  # pragma: no cover - depends on local emulator install
            self.skipTest(str(exc))

        try:
            obs, info = env.reset()
            for button, frames in sequence:
                action = [0] * env.action_space.shape[0]
                if button is not None:
                    action[button] = 1
                for _ in range(frames):
                    obs, reward, terminated, truncated, info = env.step(action)
                    if terminated or truncated:
                        break
            return hashlib.sha1(obs.tobytes()).hexdigest()
        finally:
            env.close()

    def _run_macro_and_read_state(self, state: str, sequence: list[tuple[int | None, int]]):
        try:
            env = make_env(game=GAME_ID, state=state, game_dir=PROJECT_DIR, render_mode="rgb_array")
        except Exception as exc:  # pragma: no cover - depends on local emulator install
            self.skipTest(str(exc))

        try:
            obs, info = env.reset()
            for button, frames in sequence:
                action = [0] * env.action_space.shape[0]
                if button is not None:
                    action[button] = 1
                for _ in range(frames):
                    obs, reward, terminated, truncated, info = env.step(action)
                    if terminated or truncated:
                        break
            return hashlib.sha1(obs.tobytes()).hexdigest(), read_state(env.get_ram())
        finally:
            env.close()

    def _read_confirmed_state(self, state: str):
        try:
            env = make_env(game=GAME_ID, state=state, game_dir=PROJECT_DIR, render_mode="rgb_array")
        except Exception as exc:  # pragma: no cover - depends on local emulator install
            self.skipTest(str(exc))

        try:
            env.reset()
            return read_state(env.get_ram())
        finally:
            env.close()

    def test_lisbon_port_menu_route_matches_published_state(self) -> None:
        self._skip_if_missing("Start_Working", "PortMenu_Lisbon")
        expected = self._run_macro("PortMenu_Lisbon", [])
        actual = self._run_macro("Start_Working", [(SNES_X, 12), (None, 45)])
        self.assertEqual(actual, expected)

    def test_seville_port_menu_route_matches_published_state(self) -> None:
        self._skip_if_missing("Start_Working_Seville", "PortMenu_Seville")
        expected = self._run_macro("PortMenu_Seville", [])
        actual = self._run_macro("Start_Working_Seville", [(SNES_X, 12), (None, 45)])
        self.assertEqual(actual, expected)

    def test_port_menu_lisbon_cursor_move_is_deterministic(self) -> None:
        self._skip_if_missing("PortMenu_Lisbon")
        expected = self._run_macro("PortMenu_Lisbon", [(SNES_DOWN, 8), (None, 12)])
        actual = self._run_macro("PortMenu_Lisbon", [(SNES_DOWN, 8), (None, 12)])
        self.assertEqual(actual, expected)
        self.assertNotEqual(actual, self._run_macro("PortMenu_Lisbon", []))

    def test_port_menu_lisbon_known_a_routes_are_distinct(self) -> None:
        self._skip_if_missing("PortMenu_Lisbon")
        fleet = self._run_macro("PortMenu_Lisbon", [(SNES_UP, 8), (SNES_A, 12), (None, 60)])
        discovery = self._run_macro("PortMenu_Lisbon", [(SNES_A, 12), (None, 60)])
        cargo = self._run_macro("PortMenu_Lisbon", [(SNES_DOWN, 8), (SNES_A, 12), (None, 60)])
        crew = self._run_macro("PortMenu_Lisbon", [(SNES_LEFT, 8), (SNES_A, 12), (None, 60)])
        character = self._run_macro("PortMenu_Lisbon", [(SNES_RIGHT, 8), (SNES_A, 12), (None, 60)])
        self.assertNotEqual(fleet, discovery)
        self.assertNotEqual(fleet, cargo)
        self.assertNotEqual(discovery, cargo)
        self.assertNotEqual(crew, character)
        self.assertNotEqual(crew, cargo)
        self.assertNotEqual(character, cargo)

    def test_seville_anchor_movement_routes_are_deterministic(self) -> None:
        self._skip_if_missing("Start_Working_Seville")
        base = self._run_macro("Start_Working_Seville", [])
        right = self._run_macro("Start_Working_Seville", [(SNES_RIGHT, 24), (None, 12)])
        left = self._run_macro("Start_Working_Seville", [(SNES_LEFT, 24), (None, 12)])
        self.assertEqual(right, self._run_macro("Start_Working_Seville", [(SNES_RIGHT, 24), (None, 12)]))
        self.assertEqual(left, self._run_macro("Start_Working_Seville", [(SNES_LEFT, 24), (None, 12)]))
        self.assertNotEqual(base, right)
        self.assertNotEqual(base, left)
        self.assertNotEqual(right, left)

    def test_market_seville_helper_dialogue_route_is_deterministic(self) -> None:
        self._skip_if_missing("Market_Seville_Buy")
        base = self._run_macro("Market_Seville_Buy", [])
        talk = self._run_macro("Market_Seville_Buy", [(SNES_UP, 30), (SNES_A, 12), (None, 60)])
        talk_again = self._run_macro("Market_Seville_Buy", [(SNES_UP, 30), (SNES_A, 12), (None, 60)])
        miss = self._run_macro("Market_Seville_Buy", [(SNES_UP, 30), (SNES_B, 12), (None, 60)])
        menu = self._run_macro("Market_Seville_Buy", [(SNES_UP, 30), (SNES_X, 12), (None, 60)])
        self.assertEqual(talk, talk_again)
        self.assertNotEqual(base, talk)
        self.assertNotEqual(talk, miss)
        self.assertNotEqual(talk, menu)

    def test_market_seville_exit_route_is_deterministic(self) -> None:
        self._skip_if_missing("Market_Seville_Buy")
        route = [(SNES_DOWN, 30), (SNES_UP, 60), (None, 45)]
        end_a = self._run_macro("Market_Seville_Buy", route)
        end_b = self._run_macro("Market_Seville_Buy", route)
        self.assertEqual(end_a, end_b)

    def test_market_seville_desk_route_is_deterministic(self) -> None:
        self._skip_if_missing("Market_Seville_Desk")
        route = [
            (SNES_UP, 8),
            (SNES_A, 10),
            (None, 45),
            (SNES_A, 10),
            (None, 45),
            (SNES_A, 10),
            (None, 45),
        ]
        base = self._run_macro("Market_Seville_Desk", [])
        end_a = self._run_macro("Market_Seville_Desk", route)
        end_b = self._run_macro("Market_Seville_Desk", route)
        self.assertEqual(end_a, end_b)
        self.assertNotEqual(base, end_a)

    def test_market_seville_desk_route_keeps_visible_gold(self) -> None:
        self._skip_if_missing("Market_Seville_Desk")
        _, state = self._run_macro_and_read_state(
            "Market_Seville_Desk",
            [
                (SNES_UP, 8),
                (SNES_A, 10),
                (None, 45),
                (SNES_A, 10),
                (None, 45),
                (SNES_A, 10),
                (None, 45),
            ],
        )
        self.assertEqual(state.gold, 36)

    def test_market_seville_goods_panel_route_matches_published_price_list(self) -> None:
        self._skip_if_missing("Market_Seville_GoodsPanel", "Market_Seville_PriceList")
        expected = self._run_macro("Market_Seville_PriceList", [])
        actual = self._run_macro(
            "Market_Seville_GoodsPanel",
            [
                (SNES_A, 10),
                (None, 60),
                (SNES_A, 10),
                (None, 60),
            ],
        )
        self.assertEqual(actual, expected)

    def test_market_seville_fish_buy_route_is_deterministic(self) -> None:
        self._skip_if_missing("Market_Seville_FishQuantity")
        route = [
            (SNES_UP, 8),
            (SNES_A, 10),
            (None, 60),
        ]
        base = self._run_macro("Market_Seville_FishQuantity", [])
        end_a = self._run_macro("Market_Seville_FishQuantity", route)
        end_b = self._run_macro("Market_Seville_FishQuantity", route)
        self.assertEqual(end_a, end_b)
        self.assertNotEqual(base, end_a)

    def test_market_seville_fish_buy_route_spends_22_gold(self) -> None:
        self._skip_if_missing("Market_Seville_FishQuantity")
        _, after = self._run_macro_and_read_state(
            "Market_Seville_FishQuantity",
            [
                (SNES_UP, 8),
                (SNES_A, 10),
                (None, 60),
            ],
        )
        self.assertEqual(after.gold, 14)

    def test_market_seville_gold_delta_matches_fish_price(self) -> None:
        self._skip_if_missing("Market_Seville_FishQuantity", "Market_Seville_AfterFishBuy")
        before = self._read_confirmed_state("Market_Seville_FishQuantity")
        after = self._read_confirmed_state("Market_Seville_AfterFishBuy")
        self.assertEqual(before.gold, 36)
        self.assertEqual(after.gold, 14)
        self.assertEqual(before.gold - after.gold, 22)

    def test_sell_goods_recording_matches_published_state(self) -> None:
        task_path = PROJECT_DIR / "tasks" / "sell_goods.json"
        if not task_path.exists():
            self.skipTest("sell_goods.json is not present")

        task = load_recorded_task(task_path)
        if task.final_state_name is None:
            self.skipTest("sell_goods task has no final_state_name")
        self._skip_if_missing(task.from_state, task.final_state_name)

        try:
            env = make_env(game=GAME_ID, state=task.from_state, game_dir=PROJECT_DIR, render_mode="rgb_array")
        except Exception as exc:  # pragma: no cover - depends on local emulator install
            self.skipTest(str(exc))

        try:
            env.reset()
            replay_recorded_task(env, task)
            with gzip.open(
                PROJECT_DIR / "custom_integrations" / GAME_ID / f"{task.final_state_name}.state",
                "rb",
            ) as fh:
                expected = fh.read()
            self.assertEqual(env.em.get_state(), expected)
        finally:
            env.close()
