#!/usr/bin/env python3
"""RAM address confirmation and cross-validation tool.

This tool helps systematically validate RAM address candidates by:
1. Loading known states
2. Checking candidate values across states
3. Verifying address stability
4. Recording provenance for confirmed addresses
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any


PROJECT_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = PROJECT_DIR.parent
for path in (ROOT_DIR, PROJECT_DIR):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from retro_harness.env import make_env
from uwnh.uwnh_bot import GAME_ID, INTEGRATION_DIR


@dataclass
class CandidateAddress:
    """A candidate RAM address to validate."""
    name: str
    address: int
    width: str  # "u8", "u16", "u16_be"
    description: str
    test_states: list[str]
    expected_values: dict[str, int | None]  # state -> expected value (None = any)


# Tier A candidate addresses from discovery_log.md
TIER_A_CANDIDATES = [
    CandidateAddress(
        name="menu_open",
        address=0x0030,
        width="u8",
        description="Top-level menu open flag (0x40=town, 0x90=menu)",
        test_states=["Start", "PortMenu_Lisbon", "PortMenu_Seville"],
        expected_values={
            "Start": 0x40,  # town
            "PortMenu_Lisbon": 0x90,  # menu open
            "PortMenu_Seville": 0x90,  # menu open
        },
    ),
    CandidateAddress(
        name="menu_flag_alt",
        address=0x0038,
        width="u8",
        description="Alternative menu flag (0x00=town, 0x10=menu)",
        test_states=["Start", "PortMenu_Lisbon", "PortMenu_Seville"],
        expected_values={
            "Start": 0x00,
            "PortMenu_Lisbon": 0x10,
            "PortMenu_Seville": 0x10,
        },
    ),
    CandidateAddress(
        name="menu_indicator",
        address=0x0052,
        width="u8",
        description="Menu indicator converging to 0x0F when port menu open",
        test_states=["Start", "PortMenu_Lisbon", "PortMenu_Seville"],
        expected_values={
            "Start": None,  # varies
            "PortMenu_Lisbon": 0x0F,
            "PortMenu_Seville": 0x0F,
        },
    ),
    CandidateAddress(
        name="local_x",
        address=0x601C,
        width="u8",
        description="Local town horizontal coordinate (Seville)",
        test_states=["Start_Working_Seville", "PortMenu_Seville"],
        expected_values={
            "Start_Working_Seville": None,  # varies by position
            "PortMenu_Seville": None,  # unchanged by menu
        },
    ),
    CandidateAddress(
        name="local_y",
        address=0x6022,
        width="u8",
        description="Local town vertical coordinate (Seville)",
        test_states=["Start_Working_Seville", "PortMenu_Seville"],
        expected_values={
            "Start_Working_Seville": None,
            "PortMenu_Seville": None,
        },
    ),
    CandidateAddress(
        name="indoor_x",
        address=0x6020,
        width="u8",
        description="Indoor horizontal coordinate (market)",
        test_states=["Market_Seville_Desk", "Menu_Seville_Market"],
        expected_values={
            "Market_Seville_Desk": None,
            "Menu_Seville_Market": None,
        },
    ),
    CandidateAddress(
        name="input_direction",
        address=0x0B5F,
        width="u8",
        description="Directional input flag (up=0x08, down=0x04, left=0x02, right=0x01)",
        test_states=["Market_Seville_PriceList"],
        expected_values={
            "Market_Seville_PriceList": 0x00,  # base state, no input
        },
    ),
    CandidateAddress(
        name="quantity_a",
        address=0x187A,
        width="u8",
        description="Quantity candidate A (changes 0->1 with UP in quantity prompt)",
        test_states=["Market_Seville_FishQuantity", "Market_Seville_AfterFishBuy"],
        expected_values={
            "Market_Seville_FishQuantity": None,  # 0 or 1
            "Market_Seville_AfterFishBuy": None,
        },
    ),
    CandidateAddress(
        name="quantity_b",
        address=0x12C27,
        width="u8",
        description="Quantity candidate B (mirrors 187A)",
        test_states=["Market_Seville_FishQuantity", "Market_Seville_AfterFishBuy"],
        expected_values={
            "Market_Seville_FishQuantity": None,
            "Market_Seville_AfterFishBuy": None,
        },
    ),
]


def read_value(ram: bytes, address: int, width: str) -> int:
    """Read a value from RAM at the given address."""
    if width == "u8":
        return int(ram[address])
    elif width == "u16":
        return int(ram[address]) | (int(ram[address + 1]) << 8)
    elif width == "u16_be":
        return (int(ram[address]) << 8) | int(ram[address + 1])
    else:
        raise ValueError(f"Unknown width: {width}")


def load_state_ram(state_name: str) -> bytes | None:
    """Load RAM from a named state."""
    state_path = INTEGRATION_DIR / f"{state_name}.state"
    if not state_path.exists():
        return None
    
    try:
        import gzip
        with gzip.open(state_path, "rb") as f:
            state_data = f.read()
        
        # stable-retro states have a header; RAM typically starts after it
        # For now, use the env to get RAM properly
        env = make_env(
            game=GAME_ID,
            state=state_name,
            game_dir=PROJECT_DIR,
            render_mode="rgb_array",
        )
        env.reset()
        ram = env.get_ram().copy()
        env.close()
        return ram
    except Exception as e:
        print(f"Error loading {state_name}: {e}")
        return None


def validate_candidate(candidate: CandidateAddress) -> dict[str, Any]:
    """Validate a candidate address against its test states."""
    results = {
        "name": candidate.name,
        "address": f"0x{candidate.address:04X}",
        "width": candidate.width,
        "description": candidate.description,
        "states_tested": [],
        "values_found": {},
        "matches_expected": {},
        "consistent": True,
        "notes": [],
    }
    
    values_seen = []
    
    for state in candidate.test_states:
        ram = load_state_ram(state)
        if ram is None:
            results["notes"].append(f"State {state} not found")
            results["consistent"] = False
            continue
        
        try:
            value = read_value(ram, candidate.address, candidate.width)
            values_seen.append(value)
            results["states_tested"].append(state)
            results["values_found"][state] = value
            
            expected = candidate.expected_values.get(state)
            if expected is not None:
                matches = value == expected
                results["matches_expected"][state] = matches
                if not matches:
                    results["consistent"] = False
                    results["notes"].append(
                        f"{state}: expected {expected}, got {value}"
                    )
        except IndexError:
            results["notes"].append(f"Address 0x{candidate.address:04X} out of range")
            results["consistent"] = False
    
    # Check for multiple distinct values (indicates it might be the right address)
    unique_values = set(values_seen)
    if len(unique_values) > 1:
        results["notes"].append(f"Multiple values observed: {sorted(unique_values)}")
    
    return results


def cmd_validate(args: argparse.Namespace) -> int:
    """Validate all candidate addresses."""
    results = []
    
    print("Validating Tier A RAM candidates...")
    print("=" * 60)
    
    for candidate in TIER_A_CANDIDATES:
        print(f"\nTesting: {candidate.name} (0x{candidate.address:04X})")
        result = validate_candidate(candidate)
        results.append(result)
        
        status = "✓" if result["consistent"] else "?"
        print(f"  Status: {status}")
        print(f"  Values: {result['values_found']}")
        if result["notes"]:
            print(f"  Notes: {', '.join(result['notes'])}")
    
    # Save results
    out_path = PROJECT_DIR / "debug_ram" / "validation_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n\nResults saved to: {out_path}")
    
    # Print summary
    print("\n" + "=" * 60)
    print("Summary:")
    consistent = [r for r in results if r["consistent"]]
    inconsistent = [r for r in results if not r["consistent"]]
    
    if consistent:
        print(f"\nConsistent ({len(consistent)}):")
        for r in consistent:
            print(f"  ✓ {r['name']} at {r['address']}")
    
    if inconsistent:
        print(f"\nNeeds more validation ({len(inconsistent)}):")
        for r in inconsistent:
            print(f"  ? {r['name']} at {r['address']}")
    
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    """Inspect a specific state and show candidate values."""
    ram = load_state_ram(args.state)
    if ram is None:
        print(f"State not found: {args.state}")
        return 1
    
    print(f"Inspecting state: {args.state}")
    print(f"RAM size: {len(ram)} bytes")
    print("\nCandidate values:")
    print("-" * 60)
    
    for candidate in TIER_A_CANDIDATES:
        try:
            value = read_value(ram, candidate.address, candidate.width)
            print(f"  0x{candidate.address:04X} ({candidate.name:20s}): {value:4d} (0x{value:02X})")
        except IndexError:
            print(f"  0x{candidate.address:04X} ({candidate.name:20s}): OUT OF RANGE")
    
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    """Compare candidate values across two states."""
    ram_a = load_state_ram(args.state_a)
    ram_b = load_state_ram(args.state_b)
    
    if ram_a is None:
        print(f"State not found: {args.state_a}")
        return 1
    if ram_b is None:
        print(f"State not found: {args.state_b}")
        return 1
    
    print(f"Comparing: {args.state_a} vs {args.state_b}")
    print("-" * 60)
    print(f"{'Address':12s} {'Name':20s} {args.state_a:15s} {args.state_b:15s} {'Diff'}")
    print("-" * 60)
    
    differences = []
    for candidate in TIER_A_CANDIDATES:
        try:
            val_a = read_value(ram_a, candidate.address, candidate.width)
            val_b = read_value(ram_b, candidate.address, candidate.width)
            diff = "*" if val_a != val_b else " "
            print(f"0x{candidate.address:04X}     {candidate.name:20s} {val_a:15d} {val_b:15d} {diff}")
            if val_a != val_b:
                differences.append((candidate.name, val_a, val_b))
        except IndexError:
            print(f"0x{candidate.address:04X}     {candidate.name:20s} OUT OF RANGE")
    
    print("-" * 60)
    if differences:
        print(f"\nDifferences found ({len(differences)}):")
        for name, val_a, val_b in differences:
            print(f"  {name}: {val_a} -> {val_b}")
    else:
        print("\nNo differences in candidate addresses.")
    
    return 0


def cmd_export_confirmed(args: argparse.Namespace) -> int:
    """Export confirmed addresses to uwnh_state.py format."""
    # For now, just print what would be added
    confirmed = []
    
    for candidate in TIER_A_CANDIDATES:
        result = validate_candidate(candidate)
        if result["consistent"] and len(result["states_tested"]) >= 2:
            confirmed.append(candidate)
    
    print("# Confirmed addresses for uwnh_state.py:")
    print("CONFIRMED_ADDRESSES: dict[str, tuple[int, str]] = {")
    print('    # Verified gold address from market experiments')
    print('    "gold": (0x65F3, "u16_be"),')
    
    for c in confirmed:
        print(f'    # {c.description}')
        print(f'    "{c.name}": (0x{c.address:04X}, "{c.width}"),')
    
    print("}")
    
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="RAM address confirmation and cross-validation tool"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    
    validate = subparsers.add_parser("validate", help="Validate all candidates")
    validate.set_defaults(func=cmd_validate)
    
    inspect = subparsers.add_parser("inspect", help="Inspect a specific state")
    inspect.add_argument("state", help="State name to inspect")
    inspect.set_defaults(func=cmd_inspect)
    
    compare = subparsers.add_parser("compare", help="Compare two states")
    compare.add_argument("state_a", help="First state")
    compare.add_argument("state_b", help="Second state")
    compare.set_defaults(func=cmd_compare)
    
    export = subparsers.add_parser("export", help="Export confirmed addresses")
    export.set_defaults(func=cmd_export_confirmed)
    
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
