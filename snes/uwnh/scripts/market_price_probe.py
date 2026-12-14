#!/usr/bin/env python3
"""Probe Seville market price movement from stable named anchors.

This drives real in-game buy/sell actions from known quantity-prompt anchors,
captures before/after emulator snapshots, and writes a compact RAM diff
manifest for reverse-engineering the hidden market-price index logic.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path
from typing import Literal


PROJECT_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = PROJECT_DIR.parent
for path in (ROOT_DIR, PROJECT_DIR):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from uwnh.port_menu import (
    PortMenuTask,
    SEVILLE_FISH_GOOD_ID,
    SEVILLE_RECORDED_SELL_GOOD_ID,
    TaskResult,
)
from retro_harness.controls import action_from_snes_button_names, parse_snes_button_label
from retro_harness.env import make_env
from uwnh.save_state_tools import SaveStateArchive, count_changed_bytes, diff_byte_ranges
from uwnh.uwnh_bot import GAME_ID
from uwnh.market_rates import read_market_rate_snapshot
from uwnh.uwnh_screens import detect_screen
from uwnh.uwnh_state import read_state


Mode = Literal["buy", "sell"]
SequenceStep = tuple[str, list[int], int]

BUY_DEFAULT_STATE = "Market_Seville_FishQuantity_UsableCash65535"
SELL_DEFAULT_STATE = "Market_Seville_SellQuantity_UsableCash65535"


def parse_quantities_csv(text: str) -> list[int]:
    values: list[int] = []
    for part in text.split(","):
        stripped = part.strip()
        if not stripped:
            continue
        quantity = int(stripped, 10)
        if quantity <= 0:
            raise ValueError(f"Quantities must be positive, got: {quantity}")
        values.append(quantity)
    if not values:
        raise ValueError("No quantities provided")
    return values


def parse_sequence_csv(text: str) -> list[SequenceStep]:
    segments: list[SequenceStep] = []
    for raw_part in text.split(","):
        part = raw_part.strip()
        if not part:
            continue
        try:
            buttons_text, frames_text = part.split("@", 1)
        except ValueError as exc:
            raise ValueError(f"Invalid sequence segment: {part!r}") from exc
        frames = int(frames_text, 10)
        if frames <= 0:
            raise ValueError(f"Frames must be positive, got: {frames}")
        button_names = list(parse_snes_button_label(buttons_text))
        action = action_from_snes_button_names(button_names)
        label = "+".join(button_names)
        segments.append((label, action, frames))
    if not segments:
        raise ValueError("No sequence segments provided")
    return segments


def resolve_probe_defaults(
    mode: Mode,
    state: str | None,
    good_id: int | None,
) -> tuple[str, int]:
    if mode == "buy":
        return state or BUY_DEFAULT_STATE, SEVILLE_FISH_GOOD_ID if good_id is None else good_id
    return state or SELL_DEFAULT_STATE, SEVILLE_RECORDED_SELL_GOOD_ID if good_id is None else good_id


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Drive Seville trade actions and dump before/after RAM diffs.",
    )
    parser.add_argument("--label", required=True, help="Output folder label under debug_ram/market_price_probe/")
    parser.add_argument(
        "--mode",
        choices=("buy", "sell"),
        default="buy",
        help="Trade direction to probe (default: buy).",
    )
    parser.add_argument(
        "--state",
        help=(
            "Starting named state. Defaults to the rich Seville quantity prompt "
            "for the selected mode."
        ),
    )
    parser.add_argument(
        "--good-id",
        type=int,
        help="Good id to trade. Defaults to the validated Seville good for the selected mode.",
    )
    parser.add_argument(
        "--quantities",
        default="1,5,10",
        help="Comma-separated lot sizes to test independently (default: 1,5,10).",
    )
    parser.add_argument(
        "--diff-limit",
        type=int,
        default=32,
        help="Max changed RAM ranges to include per run in the JSON preview.",
    )
    parser.add_argument(
        "--sequence",
        help=(
            "Optional raw input sequence like UP@3,IDLE@45,A@10. "
            "When set, runs one exploratory macro instead of buy/sell quantity loops."
        ),
    )
    parser.add_argument(
        "--json-out",
        help="Optional explicit JSON manifest path. Defaults to debug_ram/market_price_probe/<label>/manifest.json",
    )
    return parser


def _write_state_gz(path: Path, state_bytes: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as raw_fh:
        with gzip.GzipFile(
            filename=path.name,
            mode="wb",
            fileobj=raw_fh,
            compresslevel=9,
            mtime=0,
        ) as fh:
            fh.write(state_bytes)
    return path


def _live_summary(env) -> dict[str, object]:
    ram = env.get_ram()
    state = read_state(ram)
    summary = {
        "state": state.as_dict(),
        "screen": detect_screen(state).value,
    }
    market_rates = read_market_rate_snapshot(ram, state=state)
    if market_rates is not None:
        summary["marketRate"] = market_rates.as_dict()
    return summary


def _snapshot_blocks(state_bytes: bytes) -> tuple[bytes, bytes]:
    archive = SaveStateArchive.from_bytes(state_bytes)
    return archive.require_block("RAM"), archive.blocks.get("SRA", b"")


def _preview_ranges(before_ram: bytes, after_ram: bytes, limit: int) -> list[dict[str, object]]:
    rows = []
    for diff in diff_byte_ranges(before_ram, after_ram)[:limit]:
        rows.append(
            {
                "start": f"0x{diff.start:05X}",
                "end": f"0x{diff.end:05X}",
                "length": diff.length,
                "beforeHex": diff.before.hex(),
                "afterHex": diff.after.hex(),
            }
        )
    return rows


def _run_trade(task: PortMenuTask, mode: Mode, good_id: int, quantity: int) -> TaskResult:
    task._record_baseline()
    if mode == "buy":
        setup_error = task._navigate_to_seville_fish_quantity(good_id)
        if setup_error is not None:
            return setup_error
    else:
        setup_error = task._navigate_to_seville_sell_quantity(good_id)
        if setup_error is not None:
            return setup_error

    quantity_error = task._set_quantity_and_confirm(quantity)
    if quantity_error is not None:
        return quantity_error

    gold_delta, supplies_delta = task._calculate_deltas()
    verb = "Bought" if mode == "buy" else "Sold"
    return TaskResult(
        success=True,
        message=f"{verb} {quantity} lot(s) in exploratory {mode} probe (good_id={good_id})",
        gold_delta=gold_delta,
        supplies_delta=supplies_delta,
        final_state=task._state(),
    )


def _run_sequence(env, sequence: list[SequenceStep]) -> TaskResult:
    for _label, action, frames in sequence:
        for _ in range(frames):
            _obs, _reward, terminated, truncated, _info = env.step(action)
            if terminated or truncated:
                break
    final_state = read_state(env.get_ram())
    return TaskResult(
        success=True,
        message="Ran exploratory raw input sequence.",
        final_state=final_state,
    )


def run_probe(
    *,
    label: str,
    mode: Mode,
    state_name: str,
    good_id: int,
    quantities: list[int],
    diff_limit: int,
    json_out: Path,
    sequence: list[SequenceStep] | None,
) -> int:
    output_dir = json_out.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, object] = {
        "label": label,
        "mode": "sequence" if sequence is not None else mode,
        "state": state_name,
        "goodId": None if sequence is not None else good_id,
        "quantities": [] if sequence is not None else quantities,
        "sequence": (
            [{"label": step_label, "frames": frames} for step_label, _action, frames in sequence]
            if sequence is not None
            else None
        ),
        "runs": [],
    }
    any_failures = False

    run_plan: list[int | None] = [None] if sequence is not None else list(quantities)

    for quantity in run_plan:
        env = make_env(
            game=GAME_ID,
            state=state_name,
            game_dir=PROJECT_DIR,
            render_mode="rgb_array",
        )
        try:
            env.reset()
            before_state_bytes = env.em.get_state()
            before_summary = _live_summary(env)
            before_state_path = _write_state_gz(
                output_dir
                / (f"q{quantity:02d}_before.state.gz" if quantity is not None else "sequence_before.state.gz"),
                before_state_bytes,
            )

            if sequence is not None:
                result = _run_sequence(env, sequence)
            else:
                task = PortMenuTask(env)
                result = _run_trade(task, mode, good_id, quantity)

            after_state_bytes = env.em.get_state()
            after_summary = _live_summary(env)
            after_state_path = _write_state_gz(
                output_dir
                / (f"q{quantity:02d}_after.state.gz" if quantity is not None else "sequence_after.state.gz"),
                after_state_bytes,
            )

            before_ram, before_sra = _snapshot_blocks(before_state_bytes)
            after_ram, after_sra = _snapshot_blocks(after_state_bytes)

            run_row = {
                "quantity": quantity,
                "success": result.success,
                "message": result.message,
                "goldDelta": result.gold_delta,
                "suppliesDelta": result.supplies_delta,
                "beforeStatePath": str(before_state_path.relative_to(PROJECT_DIR)),
                "afterStatePath": str(after_state_path.relative_to(PROJECT_DIR)),
                "before": before_summary,
                "after": after_summary,
                "ramChangedBytes": count_changed_bytes(before_ram, after_ram),
                "ramChangedRanges": len(diff_byte_ranges(before_ram, after_ram)),
                "sraChangedBytes": count_changed_bytes(before_sra, after_sra),
                "diffPreview": _preview_ranges(before_ram, after_ram, diff_limit),
            }
            manifest["runs"].append(run_row)

            status = "ok" if result.success else "fail"
            if quantity is None:
                print(
                    f"[{status}] mode=sequence gold_delta={result.gold_delta} "
                    f"ram_changed={run_row['ramChangedBytes']}"
                )
            else:
                print(
                    f"[{status}] mode={mode} quantity={quantity} "
                    f"gold_delta={result.gold_delta} ram_changed={run_row['ramChangedBytes']}"
                )
            if not result.success:
                any_failures = True
        finally:
            env.close()

    json_out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json_out)
    return 1 if any_failures else 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    quantities = parse_quantities_csv(args.quantities)
    sequence = parse_sequence_csv(args.sequence) if args.sequence else None
    mode = args.mode
    state_name, good_id = resolve_probe_defaults(mode, args.state, args.good_id)
    json_out = (
        Path(args.json_out).resolve()
        if args.json_out
        else PROJECT_DIR / "debug_ram" / "market_price_probe" / args.label / "manifest.json"
    )

    return run_probe(
        label=args.label,
        mode=mode,
        state_name=state_name,
        good_id=good_id,
        quantities=quantities,
        diff_limit=args.diff_limit,
        json_out=json_out,
        sequence=sequence,
    )


if __name__ == "__main__":
    raise SystemExit(main())
