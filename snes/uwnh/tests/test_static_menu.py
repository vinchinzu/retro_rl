from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = PROJECT_DIR.parent
for path in (ROOT_DIR, PROJECT_DIR):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from uwnh.static_menu import StaticMenuConfig, build_static_menu_macro


class TestStaticMenuHelpers(unittest.TestCase):
    def test_build_static_menu_macro_for_default_option(self) -> None:
        macro = build_static_menu_macro(0)
        self.assertEqual(
            macro,
            (
                (("A",), 8),
                (("IDLE",), 120),
            ),
        )

    def test_build_static_menu_macro_for_second_option(self) -> None:
        macro = build_static_menu_macro(1)
        self.assertEqual(
            macro,
            (
                (("DOWN",), 8),
                (("IDLE",), 20),
                (("A",), 8),
                (("IDLE",), 120),
            ),
        )

    def test_build_static_menu_macro_honors_custom_config(self) -> None:
        macro = build_static_menu_macro(
            2,
            config=StaticMenuConfig(
                move_frames=3,
                move_settle_frames=4,
                confirm_frames=5,
                final_settle_frames=6,
            ),
        )
        self.assertEqual(
            macro,
            (
                (("DOWN",), 3),
                (("IDLE",), 4),
                (("DOWN",), 3),
                (("IDLE",), 4),
                (("A",), 5),
                (("IDLE",), 6),
            ),
        )

    def test_build_static_menu_macro_rejects_negative_index(self) -> None:
        with self.assertRaises(ValueError):
            build_static_menu_macro(-1)


if __name__ == "__main__":
    unittest.main()
