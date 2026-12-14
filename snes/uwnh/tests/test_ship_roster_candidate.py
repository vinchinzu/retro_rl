from __future__ import annotations

from pathlib import Path
import unittest

from uwnh.save_state_tools import SaveStateArchive
from uwnh.ship_roster_candidate import parse_ship_roster_candidates


STATE_DIR = Path(__file__).resolve().parents[1] / "custom_integrations" / "UnchartedWatersNewHorizons-Snes"


def _load_state_ram(state_name: str) -> bytes:
    return SaveStateArchive.load(STATE_DIR / f"{state_name}.state").require_block("RAM")


class ShipRosterCandidateTests(unittest.TestCase):
    def test_new_ship_prompt_has_only_hermes_slot_populated(self) -> None:
        slots = parse_ship_roster_candidates(_load_state_ram("Shipyard_Lisbon_NewShipPrompt_UsableCash65535"))

        self.assertEqual(slots[0].name, "Hermes II")
        self.assertTrue(slots[0].present)
        self.assertFalse(slots[1].present)

    def test_after_big_ship_populates_second_slot_with_nz(self) -> None:
        slots = parse_ship_roster_candidates(_load_state_ram("Shipyard_Lisbon_AfterBigShip"))

        self.assertEqual(slots[0].name, "Hermes II")
        self.assertEqual(slots[1].name, "NZ")
        self.assertTrue(slots[1].present)
        self.assertEqual(slots[1].crew_candidate, 70)
        self.assertEqual(slots[1].guns_candidate, 18)
        self.assertEqual(slots[1].cargo_candidate, 562)


if __name__ == "__main__":
    unittest.main()
