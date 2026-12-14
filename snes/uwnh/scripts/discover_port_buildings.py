#!/usr/bin/env python3
"""Sweep an outdoor port anchor for reachable building entries and clerk menus."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = PROJECT_DIR.parent
for path in (ROOT_DIR, PROJECT_DIR):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from uwnh.navigation_discovery import (
    approach_counter_and_talk,
    discover_outdoor_entry_probes,
    discover_outdoor_positions,
    restore_snapshot,
)
from retro_harness.env import make_env
from uwnh.uwnh_bot import GAME_ID


def _save_frame(env, path: Path, snapshot: bytes) -> str:
    restore_snapshot(env, snapshot)
    frame = env.render()
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(frame).save(path)
    return str(path.relative_to(PROJECT_DIR))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Discover building-entry routes from an outdoor port anchor.",
    )
    parser.add_argument("--state", required=True, help="Named state to load.")
    parser.add_argument(
        "--label",
        help="Optional output label. Defaults to the input state name.",
    )
    parser.add_argument(
        "--max-pulses",
        type=int,
        default=12,
        help="Max left/right movement pulses to test per direction.",
    )
    parser.add_argument(
        "--no-follow-counter",
        action="store_true",
        help="Skip the indoor clerk/menu follow-up pass.",
    )
    parser.add_argument(
        "--no-screenshots",
        action="store_true",
        help="Skip saving rendered screenshots for discovered branches.",
    )
    parser.add_argument(
        "--json-out",
        help=(
            "Optional explicit JSON path. Defaults to "
            "debug_ram/building_discovery/<label>/summary.json"
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    label = args.label or args.state
    json_out = (
        Path(args.json_out).resolve()
        if args.json_out
        else PROJECT_DIR / "debug_ram" / "building_discovery" / label / "summary.json"
    )
    screenshot_dir = PROJECT_DIR / "debug_screens" / "building_discovery" / label

    env = make_env(
        game=GAME_ID,
        state=args.state,
        game_dir=PROJECT_DIR,
        render_mode="rgb_array",
    )
    try:
        env.reset()
        positions = discover_outdoor_positions(
            env,
            max_pulses_per_direction=args.max_pulses,
        )
        probes = discover_outdoor_entry_probes(env, positions)

        payload: dict[str, object] = {
            "state": args.state,
            "label": label,
            "positions": [position.as_dict() for position in positions],
            "probes": [],
        }

        for idx, probe in enumerate(probes):
            row = probe.as_dict()
            if not args.no_screenshots:
                row["outcomeScreenshot"] = _save_frame(
                    env,
                    screenshot_dir / f"{idx:02d}_{probe.action.lower()}_outcome.png",
                    probe.outcome.snapshot,
                )

            if not args.no_follow_counter and probe.action == "UP":
                interaction = approach_counter_and_talk(env, probe.outcome.snapshot)
                row["counterInteraction"] = interaction.as_dict()
                if not args.no_screenshots:
                    row["counterScreenshot"] = _save_frame(
                        env,
                        screenshot_dir / f"{idx:02d}_{probe.action.lower()}_counter.png",
                        interaction.approach.snapshot,
                    )
                    row["afterFirstTalkScreenshot"] = _save_frame(
                        env,
                        screenshot_dir / f"{idx:02d}_{probe.action.lower()}_talk1.png",
                        interaction.after_first_talk.snapshot,
                    )
                    if interaction.after_second_talk is not None:
                        row["afterSecondTalkScreenshot"] = _save_frame(
                            env,
                            screenshot_dir / f"{idx:02d}_{probe.action.lower()}_talk2.png",
                            interaction.after_second_talk.snapshot,
                        )

            payload["probes"].append(row)

        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(json_out)
        return 0
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())
