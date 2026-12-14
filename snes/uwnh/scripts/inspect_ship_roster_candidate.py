#!/usr/bin/env python3
"""Inspect the candidate ship-roster cache from a named save state."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = PROJECT_DIR.parent
for path in (ROOT_DIR, PROJECT_DIR):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from uwnh.save_state_tools import SaveStateArchive
from uwnh.ship_roster_candidate import parse_ship_roster_candidates
from uwnh.uwnh_bot import GAME_ID


def _load_named_state_ram(state_name: str) -> bytes:
    path = PROJECT_DIR / "custom_integrations" / GAME_ID / f"{state_name}.state"
    archive = SaveStateArchive.load(path)
    return archive.require_block("RAM")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inspect the candidate ship-roster cache in a named state.",
    )
    parser.add_argument("--state", required=True, help="Published state name")
    parser.add_argument("--slots", type=int, default=2, help="Number of candidate slots to print")
    parser.add_argument("--json", action="store_true", help="Emit JSON instead of text")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    ram = _load_named_state_ram(args.state)
    slots = parse_ship_roster_candidates(ram, max_slots=args.slots)

    if args.json:
        payload = [
            {
                "slotIndex": slot.slot_index,
                "start": f"0x{slot.start:05X}",
                "present": slot.present,
                "name": slot.name,
                "rawNameHex": slot.raw_name.hex(),
                "rawStatsHex": slot.raw_stats.hex(),
                "typeIdCandidate": slot.type_id_candidate,
                "durabilityCandidate": slot.durability_candidate,
                "crewCandidate": slot.crew_candidate,
                "gunsCandidate": slot.guns_candidate,
                "cargoCandidate": slot.cargo_candidate,
            }
            for slot in slots
        ]
        print(json.dumps(payload, indent=2))
        return 0

    print(f"Candidate ship roster for {args.state}")
    for slot in slots:
        print(
            f"slot={slot.slot_index} start=0x{slot.start:05X} "
            f"present={slot.present} name={slot.name or '-'} "
            f"type={slot.type_id_candidate} dur={slot.durability_candidate} "
            f"crew={slot.crew_candidate} guns={slot.guns_candidate} "
            f"cargo={slot.cargo_candidate} raw_stats={slot.raw_stats.hex()}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
