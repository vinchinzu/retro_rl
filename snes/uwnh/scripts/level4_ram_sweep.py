#!/usr/bin/env python3
"""Run a reproducible world-map RAM sweep with matched idle baselines."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = PROJECT_DIR.parent
for path in (ROOT_DIR, PROJECT_DIR):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from uwnh.level4_sweep import (
    build_memory_layout,
    compute_action_exclusive_changes,
    dedupe_mirrored_records,
    find_forward_dominant_candidates,
    find_turn_opposed_candidates,
    format_hex,
    rank_changed_bytes,
    summarize_changed_ranges,
)
from retro_harness.controls import action_from_snes_button_names, parse_snes_button_label
from retro_harness.env import make_env
from uwnh.uwnh_bot import GAME_ID
from uwnh.uwnh_cheats import apply_cheats
from uwnh.uwnh_state import CONFIRMED_ADDRESSES


DEFAULT_PROBES = (
    ("thrust_short", "UP@30,IDLE@60"),
    ("turn_left", "LEFT@20,IDLE@60"),
    ("turn_right", "RIGHT@20,IDLE@60"),
    ("display_l", "L@8,IDLE@60"),
    ("thrust_left", "LEFT@12,UP@30,IDLE@60"),
    ("thrust_right", "RIGHT@12,UP@30,IDLE@60"),
)

WIDTH_BYTES = {
    "u8": 1,
    "u16": 2,
    "u16_be": 2,
    "u24": 3,
}


def parse_segment(text: str) -> tuple[tuple[str, ...], int]:
    try:
        buttons_text, frames_text = text.split("@", 1)
    except ValueError as exc:  # pragma: no cover - CLI parsing
        raise argparse.ArgumentTypeError(f"Invalid segment: {text}") from exc
    frames = int(frames_text)
    names = parse_snes_button_label(buttons_text)
    if not names:
        raise argparse.ArgumentTypeError(f"No buttons in segment: {text}")
    return names, frames


def parse_probe(text: str) -> tuple[str, tuple[tuple[tuple[str, ...], int], ...]]:
    try:
        label, sequence_text = text.split("=", 1)
    except ValueError as exc:  # pragma: no cover - CLI parsing
        raise argparse.ArgumentTypeError(
            f"Probe must look like label=UP@30,IDLE@60: {text}"
        ) from exc
    segments = tuple(
        parse_segment(part.strip())
        for part in sequence_text.split(",")
        if part.strip()
    )
    if not segments:
        raise argparse.ArgumentTypeError(f"Probe has no segments: {text}")
    return label.strip(), segments


def _run_segments(env, segments: tuple[tuple[tuple[str, ...], int], ...]) -> None:
    for button_names, frames in segments:
        if button_names == ("IDLE",):
            action = [0] * env.action_space.shape[0]
        else:
            action = action_from_snes_button_names(
                button_names,
                action_size=env.action_space.shape[0],
            )
        for _ in range(frames):
            obs, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                return


def _snapshot_probe(
    state_name: str,
    cheats: list[str],
    segments: tuple[tuple[tuple[str, ...], int], ...],
):
    env = make_env(
        game=GAME_ID,
        state=state_name,
        game_dir=PROJECT_DIR,
        render_mode="rgb_array",
    )
    try:
        env.reset()
        applied = apply_cheats(env, cheats)
        start_ram = env.get_ram().copy()
        _run_segments(env, segments)
        final_ram = env.get_ram().copy()
        layout = build_memory_layout(env.data.memory.blocks)
        return start_ram, final_ram, layout, tuple(preset.name for preset in applied)
    finally:
        env.close()


def _confirmed_indices() -> set[int]:
    indices: set[int] = set()
    for index, width in CONFIRMED_ADDRESSES.values():
        byte_count = WIDTH_BYTES.get(width, 1)
        indices.update(range(index, index + byte_count))
    return indices


def _top_changed_bytes(
    changes: dict[int, tuple[int, int]],
    layout,
    *,
    limit: int,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for index, (baseline_value, action_value) in changes.items():
        address = layout.address_for_index(index)
        rows.append(
            {
                "index": index,
                "index_hex": format_hex(index, width=4),
                "address": address,
                "address_hex": format_hex(address, width=6),
                "baseline_value": baseline_value,
                "action_value": action_value,
                "delta": action_value - baseline_value,
                "abs_delta": abs(action_value - baseline_value),
            }
        )
    rows.sort(key=lambda row: (int(row["abs_delta"]), int(row["index"])), reverse=True)
    return dedupe_mirrored_records(rows)[:limit]


def _probe_sequences(raw_probes: list[str]) -> tuple[tuple[str, tuple[tuple[tuple[str, ...], int], ...]], ...]:
    if not raw_probes:
        return tuple(parse_probe(f"{label}={sequence}") for label, sequence in DEFAULT_PROBES)
    return tuple(parse_probe(text) for text in raw_probes)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a Level 4 RAM sweep from a world-map state")
    parser.add_argument("--state", default="WorldMap_Near_Lisbon")
    parser.add_argument("--label", required=True, help="Output folder under debug_ram/level4_sweep/")
    parser.add_argument(
        "--cheat",
        action="append",
        default=[],
        help="Named cheat preset or raw cheat code; repeatable",
    )
    parser.add_argument(
        "--probe",
        action="append",
        default=[],
        help="Probe like turn_left=LEFT@20,IDLE@60; repeatable",
    )
    parser.add_argument("--top-per-probe", type=int, default=24)
    parser.add_argument("--top-ranked", type=int, default=64)
    parser.add_argument("--top-ranges", type=int, default=20)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    probes = _probe_sequences(args.probe)
    out_dir = PROJECT_DIR / "debug_ram" / "level4_sweep" / args.label
    out_dir.mkdir(parents=True, exist_ok=True)

    confirmed_indices = _confirmed_indices()
    applied_cheats: tuple[str, ...] = ()
    layout = None
    per_probe_changes: dict[str, dict[int, tuple[int, int]]] = {}
    probe_rows: list[dict[str, object]] = []

    for label, segments in probes:
        total_frames = sum(frames for _, frames in segments)
        _, action_ram, layout, applied_cheats = _snapshot_probe(args.state, args.cheat, segments)
        _, baseline_ram, _, _ = _snapshot_probe(args.state, args.cheat, ((("IDLE",), total_frames),))
        changes = compute_action_exclusive_changes(baseline_ram, action_ram)
        novel_changes = {
            index: values
            for index, values in changes.items()
            if index not in confirmed_indices
        }
        per_probe_changes[label] = novel_changes
        probe_rows.append(
            {
                "label": label,
                "sequence": ",".join(
                    f"{'+'.join(button_names)}@{frames}"
                    for button_names, frames in segments
                ),
                "total_frames": total_frames,
                "changed_vs_baseline": len(changes),
                "novel_changed_vs_baseline": len(novel_changes),
                "top_ranges": summarize_changed_ranges(
                    novel_changes,
                    layout,
                    limit=args.top_ranges,
                ),
                "top_bytes": _top_changed_bytes(
                    novel_changes,
                    layout,
                    limit=args.top_per_probe,
                ),
            }
        )

    assert layout is not None  # pragma: no cover - probes are required

    ranked_bytes = rank_changed_bytes(
        per_probe_changes,
        layout,
        limit=args.top_ranked,
    )
    turn_candidates = find_turn_opposed_candidates(
        ranked_bytes,
        left_labels=("turn_left", "thrust_left"),
        right_labels=("turn_right", "thrust_right"),
        excluded_labels=("display_l",),
    )
    forward_candidates = find_forward_dominant_candidates(
        ranked_bytes,
        forward_labels=("thrust_short", "thrust_left", "thrust_right"),
        turn_labels=("turn_left", "turn_right"),
        excluded_labels=("display_l",),
    )

    summary = {
        "state": args.state,
        "cheats": list(applied_cheats),
        "label": args.label,
        "layout": [
            {
                "base": memory_range.base,
                "base_hex": format_hex(memory_range.base, width=6),
                "start_index": memory_range.start_index,
                "start_index_hex": format_hex(memory_range.start_index, width=4),
                "length": memory_range.length,
                "end_index": memory_range.end_index,
                "end_index_hex": format_hex(memory_range.end_index, width=4),
                "end_address": memory_range.end_address,
                "end_address_hex": format_hex(memory_range.end_address, width=6),
            }
            for memory_range in layout.ranges
        ],
        "probes": probe_rows,
        "ranked_bytes": ranked_bytes,
        "turn_opposed_candidates": turn_candidates,
        "forward_dominant_candidates": forward_candidates,
    }

    json_path = out_dir / "summary.json"
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, sort_keys=False)

    with (out_dir / "ranked_bytes.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["index_hex", "address_hex", "hits", "max_abs_delta", "deltas"])
        for row in ranked_bytes:
            writer.writerow(
                [
                    row["index_hex"],
                    row["address_hex"],
                    row["hits"],
                    row["max_abs_delta"],
                    json.dumps(row["deltas"], sort_keys=True),
                ]
            )

    print(json_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
