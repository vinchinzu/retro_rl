from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "market_price_probe.py"
SPEC = importlib.util.spec_from_file_location("market_price_probe", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class MarketPriceProbeTests(unittest.TestCase):
    def test_parse_quantities_csv(self) -> None:
        self.assertEqual(MODULE.parse_quantities_csv("1,5,10"), [1, 5, 10])
        self.assertEqual(MODULE.parse_quantities_csv(" 3 "), [3])

    def test_parse_sequence_csv(self) -> None:
        self.assertEqual(
            MODULE.parse_sequence_csv("UP@3,IDLE@45,A@10"),
            [
                ("UP", [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0], 3),
                ("IDLE", [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], 45),
                ("A", [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0], 10),
            ],
        )

    def test_resolve_probe_defaults(self) -> None:
        self.assertEqual(
            MODULE.resolve_probe_defaults("buy", None, None),
            ("Market_Seville_FishQuantity_UsableCash65535", 0),
        )
        self.assertEqual(
            MODULE.resolve_probe_defaults("sell", None, None),
            ("Market_Seville_SellQuantity_UsableCash65535", 0),
        )
        self.assertEqual(
            MODULE.resolve_probe_defaults("buy", "CustomState", 9),
            ("CustomState", 9),
        )


if __name__ == "__main__":
    unittest.main()
