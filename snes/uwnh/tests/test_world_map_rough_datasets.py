from __future__ import annotations

import json
import unittest
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent.parent


class TestWorldMapRoughDatasets(unittest.TestCase):
    def _load(self, relative_path: str) -> dict:
        path = PROJECT_DIR / relative_path
        return json.loads(path.read_text())

    def test_ports_rough_dataset_counts_and_examples(self) -> None:
        payload = self._load("datasets/world/ports_rough_gamefaqs.json")
        self.assertEqual(payload["counts"]["port"], 100)
        self.assertEqual(payload["counts"]["supply_port"], 30)

        names = {entry["name"] for entry in payload["entries"]}
        self.assertIn("Lisbon", names)
        self.assertIn("Seville", names)
        self.assertIn("Naalehu", names)

    def test_discoveries_rough_dataset_counts_and_examples(self) -> None:
        payload = self._load("datasets/world/discoveries_rough_gamefaqs.json")
        self.assertEqual(payload["counts"]["discovery"], 98)

        names = {entry["name"] for entry in payload["entries"]}
        self.assertIn("Stonehenge", names)
        self.assertIn("Amazon Water Lily", names)
        self.assertIn("Victoria Falls", names)

    def test_all_marker_coords_stay_in_bounds(self) -> None:
        payload = self._load("datasets/world/all_markers_rough_gamefaqs.json")

        for entry in payload["entries"]:
            self.assertGreaterEqual(entry["normalized_x"], 0.0)
            self.assertLessEqual(entry["normalized_x"], 1.0)
            self.assertGreaterEqual(entry["normalized_y"], 0.0)
            self.assertLessEqual(entry["normalized_y"], 1.0)
            self.assertGreaterEqual(entry["approx_world_x_2160"], 0)
            self.assertLessEqual(entry["approx_world_x_2160"], 2160)
            self.assertGreaterEqual(entry["approx_world_y_1080"], 0)
            self.assertLessEqual(entry["approx_world_y_1080"], 1080)
