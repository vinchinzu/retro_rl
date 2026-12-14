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

from retro_harness.controls import action_from_snes_button_names
from retro_harness.env import make_env
from uwnh.level4_sweep import (
    build_memory_layout,
    compute_action_exclusive_changes,
    dedupe_mirrored_records,
    find_forward_dominant_candidates,
    find_turn_opposed_candidates,
    rank_changed_bytes,
    summarize_changed_ranges,
)
from uwnh.uwnh_bot import GAME_ID, integration_ready
from uwnh.uwnh_cheats import apply_cheats
from uwnh.uwnh_state import read_state


class TestLevel4SweepHelpers(unittest.TestCase):
    def test_build_memory_layout_translates_indices_and_addresses(self) -> None:
        layout = build_memory_layout(
            {
                0x000000: b"\x00\x00",
                0x7E0000: b"\x00\x00\x00",
            }
        )

        self.assertEqual(len(layout.ranges), 2)
        self.assertEqual(layout.address_for_index(0), 0x000000)
        self.assertEqual(layout.address_for_index(1), 0x000001)
        self.assertEqual(layout.address_for_index(2), 0x7E0000)
        self.assertEqual(layout.address_for_index(4), 0x7E0002)
        self.assertEqual(layout.index_for_address(0x7E0001), 3)
        self.assertIsNone(layout.address_for_index(5))
        self.assertIsNone(layout.index_for_address(0x123456))

    def test_compute_action_exclusive_changes_tracks_baseline_and_action_values(self) -> None:
        changes = compute_action_exclusive_changes(
            bytearray([1, 2, 3, 4]),
            bytearray([1, 9, 3, 8]),
        )
        self.assertEqual(changes, {1: (2, 9), 3: (4, 8)})

    def test_rank_changed_bytes_prefers_multi_probe_hits(self) -> None:
        layout = build_memory_layout({0x7E0000: b"\x00" * 8})
        ranked = rank_changed_bytes(
            {
                "turn_left": {1: (5, 9), 2: (10, 12)},
                "turn_right": {1: (5, 1)},
                "display_l": {3: (0, 7)},
            },
            layout,
            limit=8,
        )

        self.assertEqual(ranked[0]["index"], 1)
        self.assertEqual(ranked[0]["address_hex"], "0x7E0001")
        self.assertEqual(ranked[0]["hits"], 2)
        self.assertEqual(ranked[0]["deltas"], {"turn_left": 4, "turn_right": -4})

    def test_candidate_heuristics_find_turn_and_forward_bias(self) -> None:
        ranked = [
            {
                "index": 1,
                "index_hex": "0x0001",
                "address": 0x7E0001,
                "address_hex": "0x7E0001",
                "hits": 2,
                "max_abs_delta": 5,
                "deltas": {"turn_left": 5, "turn_right": -4},
            },
            {
                "index": 2,
                "index_hex": "0x0002",
                "address": 0x7E0002,
                "address_hex": "0x7E0002",
                "hits": 3,
                "max_abs_delta": 9,
                "deltas": {"thrust_short": 9, "turn_left": 1, "turn_right": 0},
            },
            {
                "index": 3,
                "index_hex": "0x0003",
                "address": 0x7E0003,
                "address_hex": "0x7E0003",
                "hits": 3,
                "max_abs_delta": 7,
                "deltas": {"turn_left": 5, "turn_right": -6, "display_l": 1},
            },
        ]

        turn = find_turn_opposed_candidates(
            ranked,
            left_labels=("turn_left",),
            right_labels=("turn_right",),
            excluded_labels=("display_l",),
        )
        forward = find_forward_dominant_candidates(
            ranked,
            forward_labels=("thrust_short",),
            turn_labels=("turn_left", "turn_right"),
            excluded_labels=("display_l",),
        )

        self.assertEqual([row["index"] for row in turn], [1])
        self.assertEqual([row["index"] for row in forward], [2])

    def test_summarize_changed_ranges_reports_addresses(self) -> None:
        layout = build_memory_layout({0x7E0000: b"\x00" * 16})
        rows = summarize_changed_ranges(
            {
                1: (0, 2),
                2: (0, 3),
                8: (1, 9),
            },
            layout,
            limit=8,
        )

        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["start_index"], 1)
        self.assertEqual(rows[0]["end_index"], 2)
        self.assertEqual(rows[0]["start_address_hex"], "0x7E0001")
        self.assertEqual(rows[1]["start_index"], 8)
        self.assertEqual(rows[1]["start_address_hex"], "0x7E0008")

    def test_dedupe_mirrored_records_prefers_wram_address(self) -> None:
        deduped = dedupe_mirrored_records(
            [
                {
                    "index": 1,
                    "index_hex": "0x0001",
                    "address": 0x000001,
                    "address_hex": "0x000001",
                    "hits": 2,
                    "max_abs_delta": 4,
                    "deltas": {"turn_left": 4, "turn_right": -4},
                },
                {
                    "index": 0x4001,
                    "index_hex": "0x4001",
                    "address": 0x7E0001,
                    "address_hex": "0x7E0001",
                    "hits": 2,
                    "max_abs_delta": 4,
                    "deltas": {"turn_left": 4, "turn_right": -4},
                },
            ]
        )

        self.assertEqual(len(deduped), 1)
        self.assertEqual(deduped[0]["address_hex"], "0x7E0001")


class TestSeaNavigationFields(unittest.TestCase):
    def _make_env_or_skip(self, state_name: str):
        if not integration_ready():
            self.skipTest("ROM bootstrap is not ready")
        state_path = PROJECT_DIR / "custom_integrations" / GAME_ID / f"{state_name}.state"
        if not state_path.exists():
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

    def test_sea_input_dir_matches_8_way_compass_encoding(self) -> None:
        cases = [
            (("UP",), 0),
            (("UP", "RIGHT"), 1),
            (("RIGHT",), 2),
            (("DOWN", "RIGHT"), 3),
            (("DOWN",), 4),
            (("DOWN", "LEFT"), 5),
            (("LEFT",), 6),
            (("UP", "LEFT"), 7),
        ]
        for button_names, expected in cases:
            with self.subTest(buttons=button_names, expected=expected):
                env = self._make_env_or_skip("WorldMap_Near_Lisbon")
                try:
                    env.reset()
                    apply_cheats(env, ["sea-dev"])
                    action = action_from_snes_button_names(
                        button_names,
                        action_size=env.action_space.shape[0],
                    )
                    for _ in range(10):
                        env.step(action)
                    state = read_state(env.get_ram())
                    self.assertEqual(state.sea_input_dir, expected)
                finally:
                    env.close()


if __name__ == "__main__":
    unittest.main()
