from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from uwnh.task_routes import load_recorded_task, parse_button_label


class TestTaskRoutes(unittest.TestCase):
    def test_parse_button_label_uses_shared_names(self) -> None:
        self.assertEqual(parse_button_label("A+LEFT"), ("A", "LEFT"))
        self.assertEqual(parse_button_label("idle"), ("IDLE",))

    def test_load_recorded_task_computes_idle_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "example.json"
            path.write_text(
                json.dumps(
                    {
                        "action": "example",
                        "from_state": "Start",
                        "final_state_name": "End",
                        "completed_with_f6": True,
                        "inputs": [
                            ["IDLE", 10],
                            ["A", 4],
                            ["IDLE", 6],
                        ],
                    }
                )
            )

            task = load_recorded_task(path)

        self.assertEqual(task.action, "example")
        self.assertEqual(task.from_state, "Start")
        self.assertEqual(task.final_state_name, "End")
        self.assertEqual(task.leading_idle_frames, 10)
        self.assertEqual(task.trailing_idle_frames, 6)
        self.assertEqual(len(task.non_idle_segments), 1)
        self.assertEqual(task.non_idle_segments[0].label, "A")


if __name__ == "__main__":
    unittest.main()
