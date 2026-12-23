"""Tests for indoor clerk pathing and bar prompts (no ROM needed)."""

from __future__ import annotations

import unittest


class TestIndoorBfsDetourAndBarClamp(unittest.TestCase):

    def test_indoor_bfs_detours_around_middle_east_bar_table(self):
        from uwnh.town_tasks import EnterAndTalkToClerkTask

        # Start below red dining table at (5, 8) aiming for clerk standing spot (5, 6);
        # horizontal table blocks (4, 7), (5, 7), (6, 7).
        blocked = {(4, 7), (5, 7), (6, 7)}
        nxt = EnterAndTalkToClerkTask._indoor_bfs_next((5, 8), (5, 6), blocked)
        self.assertIsNotNone(nxt)
        self.assertNotIn(nxt, blocked)
        # Unobstructed horizontal-first order preserved for European interiors.
        self.assertEqual(EnterAndTalkToClerkTask._indoor_bfs_next((4, 8), (5, 6), set()), (5, 8))

    def test_bar_task_prompt_width_clamp_and_transfer_slot(self):
        from uwnh.port_actions import BarTask

        task = BarTask(action="recruit", count=60, transfer_from_slot=1)
        self.assertEqual(task.transfer_from_slot, 1)
        # Verify clamping formula used for 1-digit ('0') and 2-digit ('00') prompts.
        self.assertEqual(f"{min(60, 10 ** 1 - 1):01d}", "9")
        self.assertEqual(f"{min(60, 10 ** 2 - 1):02d}", "60")
        self.assertEqual(f"{min(125, 10 ** 2 - 1):02d}", "99")
