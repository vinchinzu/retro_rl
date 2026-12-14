"""CLI for ALttP ADR-0010 route policy compilation, A/B testing, and benchmarking.

Usage:
    uv run python -m alttp.splice policy list
    uv run python -m alttp.splice policy build nmg_mainline --stem snes/alttp/recordings/mainline/v0_c9_clean
    uv run python -m alttp.splice policy ab nmg_mainline c2_sanctuary_to_c9 --checkpoint-dir DIR
    uv run python -m alttp.splice benchmark snes/alttp/recordings/mainline/v0_c9_clean
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from alttp.splice.benchmark import format_benchmark_report, scan_master_splits
from alttp.splice.route_policy import (
    ab_test_leg,
    build_policy_chain,
    format_policy_list,
    load_policy,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m alttp.splice",
        description="ALttP ADR-0010 route policy compiler and NMG split benchmark.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    pol = sub.add_parser("policy", help="List, inspect, build, and A/B test route policies")
    pol_sub = pol.add_subparsers(dest="policy_cmd", required=True)

    pol_sub.add_parser("list", help="List route profiles and registered skills")

    p_show = pol_sub.add_parser("show", help="Show a route policy JSON")
    p_show.add_argument("policy", help="Policy ID or JSON path")
    p_show.add_argument("--enable", action="append", default=[])
    p_show.add_argument("--disable", action="append", default=[])

    p_build = pol_sub.add_parser("build", help="Build and verify a Clean master tape from a policy")
    p_build.add_argument("policy", help="Policy ID or JSON path")
    p_build.add_argument("--stem", type=Path, required=True, help="Output stem for <stem>.npz and <stem>.json")
    p_build.add_argument("--checkpoint-dir", type=Path, default=None, help="Optional per-leg .state checkpoint directory")
    p_build.add_argument("--stop-after", default=None, help="Build only through this leg_id")
    p_build.add_argument("--enable", action="append", default=[])
    p_build.add_argument("--disable", action="append", default=[])
    p_build.add_argument("--skip-replay", action="store_true", help="Dev only: skip final power-on replay proof")

    p_ab = pol_sub.add_parser("ab", help="A/B test one leg from its predecessor checkpoint")
    p_ab.add_argument("policy", help="Policy ID or JSON path")
    p_ab.add_argument("leg_id", help="Leg ID to test")
    p_ab.add_argument("--checkpoint-dir", type=Path, required=True, help="Directory with leg_<id>_leave.state checkpoints")
    p_ab.add_argument("--candidate-target", default=None)
    p_ab.add_argument("--candidate-mode", default=None)
    p_ab.add_argument("--candidate-params", default=None, help="JSON dict of candidate params")

    bench = sub.add_parser("benchmark", help="Scan a master tape from power-on for ALttP NMG splits")
    bench.add_argument("stem", type=Path, help="Tape stem or .npz path")
    bench.add_argument("--save-checkpoints", action="store_true")
    bench.add_argument("--checkpoint-dir", type=Path, default=None)
    bench.add_argument("--max-frames", type=int, default=None)
    bench.add_argument("--json", action="store_true")
    bench.add_argument("--markdown-out", type=Path, default=None)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.cmd == "policy":
        if args.policy_cmd == "list":
            print(format_policy_list(), end="")
            return 0
        if args.policy_cmd == "show":
            pol = load_policy(args.policy).with_toggles(enable=args.enable, disable=args.disable)
            print(json.dumps(pol.to_dict(), indent=2))
            return 0
        if args.policy_cmd == "build":
            pol = load_policy(args.policy).with_toggles(enable=args.enable, disable=args.disable)
            ledger = build_policy_chain(
                pol,
                stem=args.stem,
                checkpoint_dir=args.checkpoint_dir,
                stop_after=args.stop_after,
                verify_replay=not args.skip_replay,
            )
            proof = ledger.get("proof") or {}
            summary = {
                "route_id": ledger["route_id"],
                "stem": ledger["stem"],
                "total_frames": ledger["total_frames"],
                "total_clock": ledger["total_clock"],
                "tape_sha256": ledger["tape_sha256"],
                "endpoint_sha256": ledger["endpoint_sha256"],
                "rom_vanilla": ledger["rom_vanilla"],
                "checkpoint_seeded_legs": ledger["checkpoint_seeded_legs"],
                "policy_coverage": ledger["policy_coverage"],
                "legs": [
                    {
                        "leg_id": l["leg_id"],
                        "mode": l["mode"],
                        "frames": l["frames"],
                        "room": f"0x{l['room_id']:02X}" if l["indoors"] else f"OW:0x{l['screen_id']:02X}",
                        "hp": f"{l['hp']}/{l['max_hp']}",
                        "expect_ok": l["expect_ok"],
                    }
                    for l in ledger["legs"]
                ],
                "proof": {
                    k: proof.get(k)
                    for k in ("success", "state_loads", "ram_writes", "deaths", "endpoint_matches", "credits_reached")
                } if proof else None,
            }
            print(json.dumps(summary, indent=2))
            return 0 if (not proof or proof.get("success")) else 1
        if args.policy_cmd == "ab":
            pol = load_policy(args.policy)
            params = json.loads(args.candidate_params) if args.candidate_params else None
            result = ab_test_leg(
                pol,
                args.leg_id,
                checkpoint_dir=args.checkpoint_dir,
                candidate_target=args.candidate_target,
                candidate_params=params,
                candidate_mode=args.candidate_mode,
            )
            print(json.dumps(result, indent=2))
            return 0 if result["verdict"] == "PASS" else 1

    if args.cmd == "benchmark":
        scan = scan_master_splits(
            args.stem,
            save_checkpoints=bool(args.save_checkpoints),
            checkpoint_dir=args.checkpoint_dir,
            max_frames=args.max_frames,
        )
        if args.markdown_out is not None:
            args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
            args.markdown_out.write_text(format_benchmark_report(scan))
        if args.json:
            print(json.dumps(scan, indent=2))
        else:
            print(format_benchmark_report(scan), end="")
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
