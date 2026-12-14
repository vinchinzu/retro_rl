"""Tests for the menu-sequence recorder helpers."""

from __future__ import annotations

import importlib.util
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = PROJECT_DIR.parent
for path in (ROOT_DIR, PROJECT_DIR):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from retro_harness.controls import SNES_A, SNES_LEFT


def _load_record_menu_sequence_module():
    script_path = PROJECT_DIR / "scripts" / "record_menu_sequence.py"
    spec = importlib.util.spec_from_file_location("record_menu_sequence", script_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {script_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


record_menu_sequence = _load_record_menu_sequence_module()


class TestSequenceRecorder(unittest.TestCase):
    def test_format_action_label_uses_idle_for_empty_action(self):
        self.assertEqual(record_menu_sequence.format_action_label([0] * 12), "IDLE")

    def test_format_action_label_joins_pressed_buttons(self):
        action = [0] * 12
        action[SNES_LEFT] = 1
        action[SNES_A] = 1

        self.assertEqual(
            record_menu_sequence.format_action_label(action),
            "LEFT+A",
        )

    def test_sequence_recorder_preserves_idle_and_button_spans(self):
        recorder = record_menu_sequence.SequenceRecorder()
        idle = [0] * 12
        press_a = [0] * 12
        press_a[SNES_A] = 1

        for action in (idle, idle, press_a, press_a, press_a, idle):
            recorder.observe_action(action)
        recorder.flush_current()

        self.assertEqual(
            recorder.inputs,
            [("IDLE", 2), ("A", 3), ("IDLE", 1)],
        )
        self.assertEqual(recorder.total_frames, 6)

    def test_task_input_metadata_records_button_semantics(self):
        with patch.dict(
            os.environ,
            {"RETRO_PAD_SWAP_AB": "1", "RETRO_PAD_SWAP_XY": "1"},
            clear=True,
        ):
            metadata = record_menu_sequence.task_input_metadata()

        self.assertIn("SNES internal button names", metadata["label_semantics"])
        self.assertTrue(metadata["mapping"]["swap_ab"])
        self.assertTrue(metadata["mapping"]["swap_xy"])
        self.assertEqual(metadata["mapping"]["controller_buttons"]["0"], "A")
        self.assertEqual(metadata["mapping"]["controller_buttons"]["1"], "B")


if __name__ == "__main__":
    unittest.main()
