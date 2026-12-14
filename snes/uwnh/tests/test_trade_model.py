"""Tests for the shared ROM-backed trade model."""

from __future__ import annotations

import unittest

from uwnh.trade_model import load_rom_trade_model


class TradeModelTest(unittest.TestCase):
    def setUp(self) -> None:
        self.model = load_rom_trade_model()

    def test_metadata_matches_canonical_rom_snapshot(self) -> None:
        self.assertEqual(
            self.model.meta["romSha1"],
            "c798b09bcc37f71068e6fc711278b7f31a6854ac",
        )
        self.assertEqual(self.model.meta["commodityCount"], 46)
        self.assertEqual(self.model.meta["marketTypeCount"], 13)
        self.assertEqual(self.model.meta["portCount"], 100)
        self.assertFalse(self.model.meta["supplyPortsIncluded"])

    def test_seville_goods_filter_respects_thresholds(self) -> None:
        offers = self.model.available_goods("Seville", economy=100, industry=0)
        self.assertEqual(
            [offer.name for offer in offers],
            [
                "Cheese",
                "Fish",
                "Olive Oil",
                "Cotton Cloth",
                "Linen Cloth",
                "Porce- lain",
            ],
        )

        all_offers = self.model.available_goods("Seville", include_locked=True)
        self.assertEqual(
            [offer.name for offer in all_offers],
            [
                "Cheese",
                "Fish",
                "Olive Oil",
                "Raisins",
                "Cotton Cloth",
                "Velvet",
                "Linen Cloth",
                "Dye",
                "Arms",
                "Porce- lain",
            ],
        )

    def test_best_static_routes_are_sorted_and_profitable(self) -> None:
        routes = self.model.best_static_opportunities(
            "2",
            economy=100,
            industry=0,
            top_n=5,
        )

        self.assertEqual(len(routes), 5)
        self.assertTrue(all(route.unit_profit > 0 for route in routes))
        self.assertTrue(all(route.is_specialty for route in routes))
        self.assertTrue(
            all(routes[index].unit_profit >= routes[index + 1].unit_profit for index in range(len(routes) - 1))
        )
        self.assertEqual(routes[0].source_port_name, "Seville")
        self.assertEqual(routes[0].good_name, "Porce- lain")


if __name__ == "__main__":
    unittest.main()
