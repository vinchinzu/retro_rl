"""Unit tests for ``autosail`` helpers that do not require a ROM."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = PROJECT_DIR.parent
for path in (ROOT_DIR, PROJECT_DIR):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("SDL_SOFTWARE_RENDERER", "1")

from uwnh.autosail import (
    NAME_BY_SEA_DIR,
    SEA_DIR_BY_NAME,
    START_OVERLAY_MINIMAP_BOUNDS,
    WORLD_MAP_MENU_OPEN,
    crop_minimap,
    read_u16_le,
)


class TestHeadingEncoding(unittest.TestCase):
    def test_compass_roundtrip_covers_all_eight_directions(self) -> None:
        self.assertEqual(len(SEA_DIR_BY_NAME), 8)
        self.assertEqual(len(NAME_BY_SEA_DIR), 8)
        for name, value in SEA_DIR_BY_NAME.items():
            self.assertEqual(NAME_BY_SEA_DIR[value], name)

    def test_compass_order_matches_sea_input_dir_encoding(self) -> None:
        expected = [
            ("N", 0), ("NE", 1), ("E", 2), ("SE", 3),
            ("S", 4), ("SW", 5), ("W", 6), ("NW", 7),
        ]
        for name, value in expected:
            self.assertEqual(SEA_DIR_BY_NAME[name], value)

    def test_world_map_menu_open_constant(self) -> None:
        # settled menu_open value on open sea, verified 2026-04-05
        self.assertEqual(WORLD_MAP_MENU_OPEN, 31)


class TestReadU16LE(unittest.TestCase):
    def test_reads_little_endian_pair(self) -> None:
        ram = [0] * 16
        ram[0x04] = 0x34
        ram[0x05] = 0x12
        self.assertEqual(read_u16_le(ram, 0x04), 0x1234)

    def test_zero_pair_is_zero(self) -> None:
        self.assertEqual(read_u16_le([0, 0], 0), 0)

    def test_max_pair(self) -> None:
        self.assertEqual(read_u16_le([0xFF, 0xFF], 0), 0xFFFF)

    def test_accepts_numpy_like_ints(self) -> None:
        # ``env.get_ram()`` returns a numpy array; ints-from-numpy should
        # still round-trip correctly through ``int()``.
        class Fake(int):
            pass

        ram = [Fake(0x78), Fake(0x56)]
        self.assertEqual(read_u16_le(ram, 0), 0x5678)


class TestStartOverlayHelpers(unittest.TestCase):
    def test_crop_minimap_uses_fixed_start_overlay_bounds(self) -> None:
        obs = np.arange(120 * 160).reshape(120, 160)

        cropped = crop_minimap(obs, bounds=(10, 20, 15, 24))

        self.assertEqual(cropped.shape, (4, 5))
        self.assertEqual(int(cropped[0][0]), obs[20, 10])
        self.assertEqual(int(cropped[-1][-1]), obs[23, 14])

    def test_default_minimap_bounds_are_positive_area(self) -> None:
        left, top, right, bottom = START_OVERLAY_MINIMAP_BOUNDS
        self.assertLess(left, right)
        self.assertLess(top, bottom)


if __name__ == "__main__":
    unittest.main()
