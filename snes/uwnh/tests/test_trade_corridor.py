"""Tests for source->target trade corridor summaries."""

from __future__ import annotations

import unittest

from uwnh.trade_corridor import rank_good_destinations, summarize_trade_corridor


class TradeCorridorTest(unittest.TestCase):
    def test_athens_to_istanbul_prefers_art_when_locked_goods_are_included(self) -> None:
        summary = summarize_trade_corridor(
            "Athens",
            "Istanbul",
            include_locked=True,
            top_n=5,
        )

        self.assertEqual(summary.source_port_name, "Athens")
        self.assertEqual(summary.target_port_name, "Istanbul")
        self.assertEqual(summary.route_plan.source_name, "Athens")
        self.assertEqual(summary.route_plan.target_name, "Istanbul")
        self.assertGreater(len(summary.route_plan.path), 1)
        self.assertGreater(len(summary.opportunities), 0)

        top = summary.opportunities[0]
        self.assertEqual(top.good_name, "Art")
        self.assertEqual(top.buy_price, 310)
        self.assertEqual(top.sell_price, 400)
        self.assertEqual(top.unit_profit, 90)
        self.assertTrue(top.is_specialty)

    def test_rank_good_destinations_prefers_shorter_reachable_carpet_route(self) -> None:
        ranks = rank_good_destinations(
            "Istanbul",
            "Carpet",
            include_locked=True,
            reachable_only=True,
            top_n=5,
        )

        self.assertGreater(len(ranks), 0)
        top = ranks[0]
        self.assertEqual(top.good_name, "Carpet")
        self.assertEqual(top.target_port_name, "Nantes")
        self.assertEqual(top.unit_profit, 140)
        self.assertEqual(top.route_tiles, 342)
        # Tied profit=140 ports are ordered by shortest sailing route.
        tied = [r for r in ranks if r.unit_profit == top.unit_profit]
        self.assertGreater(len(tied), 1)
        self.assertEqual(
            [r.route_tiles for r in tied],
            sorted(r.route_tiles for r in tied),
        )


if __name__ == "__main__":
    unittest.main()
