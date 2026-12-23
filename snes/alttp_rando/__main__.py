"""Unified CLI entrypoint for the ALTTP Randomizer runner (``python -m alttp_rando``)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path
import sys

from retro_harness.headed import add_headed_flag

from alttp_rando.runner import fork_tape, parse_edge_spec, replay_tape, run_seed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m alttp_rando",
        description="Run the ALTTP Randomizer blind or spoiler-guided solver on a seed ROM.",
    )
    parser.add_argument("--rom", required=True, type=Path, help="Path to the seed .sfc ROM.")

    tape_mode = parser.add_mutually_exclusive_group()
    tape_mode.add_argument(
        "--record",
        type=Path,
        help="Create a power-on .npz route tape and bank each completed step.",
    )
    tape_mode.add_argument(
        "--resume",
        type=Path,
        help="Replay a banked .npz prefix and continue to --steps.",
    )
    tape_mode.add_argument(
        "--replay",
        type=Path,
        help="Verify a banked .npz tape from power-on using only its inputs.",
    )

    add_headed_flag(parser, help="Show --replay in a live pygame window ([ and ] adjust speed).")
    parser.add_argument(
        "--state",
        default=None,
        type=Path,
        help="Optional .state save state to start from (forbidden with tape modes or --live).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=10,
        help="Maximum exploration/check steps to execute (default: 10).",
    )
    parser.add_argument(
        "--mode",
        choices=("open", "standard"),
        default="open",
        help="ALTTPR world state mode for power-on boot (default: open).",
    )
    parser.add_argument(
        "--seed-id",
        default="",
        help="Optional explicit seed identifier stored in tapes and reports.",
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=0.0,
        help="Graceful wall-clock budget in seconds (0 = unlimited).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=2,
        help="Maximum failed attempts per edge before backing off (default: 2).",
    )
    parser.add_argument(
        "--low-hp-threshold",
        type=int,
        default=16,
        help="Low-HP threshold in 1/8-heart units (default: 16 = 2 hearts).",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Strict live mode (LiveGuardEnv: 0 state restores, 0 RAM writes, opposing-D-pad guard).",
    )
    parser.add_argument(
        "--pace-60hz",
        action="store_true",
        help="Pace live-mode emulation to true 60 Hz (16.67 ms/frame).",
    )
    parser.add_argument(
        "--spoiler",
        default=None,
        type=Path,
        help="Optional ALTTPR spoiler.json for SpoilerGuide planning (same Clean execution).",
    )
    parser.add_argument(
        "--fork-step",
        type=int,
        default=None,
        help="Fork the --resume tape at this step count before continuing (or exit if --steps 0).",
    )
    parser.add_argument(
        "--fork-out",
        type=Path,
        default=None,
        help="Destination .npz path for --fork-step (default: <tape>_fork_s<N>.npz).",
    )
    parser.add_argument(
        "--ban-edge",
        action="append",
        default=[],
        metavar="EDGE",
        help="Ban an edge from planning (repeatable, e.g. 'Links House->Hyrule Castle').",
    )
    parser.add_argument(
        "--stats-from",
        action="append",
        default=[],
        type=Path,
        metavar="PATH",
        help="Pool ExecutionStats from .npz tapes, progress JSONs, or stats JSONs (repeatable).",
    )
    parser.add_argument(
        "--repro-step",
        type=int,
        default=None,
        help="With --replay TAPE, dump entry .state and 1-step repro command for step N (-1 = last failed).",
    )
    parser.add_argument(
        "--repro-out",
        type=Path,
        default=None,
        help="Output directory for --repro-step artifacts (default: parent dir of tape).",
    )
    parser.add_argument(
        "--save-graph",
        default=None,
        type=Path,
        help="Optional JSON output path for the discovered BlindWorldGraph.",
    )
    parser.add_argument(
        "--progress-file",
        default=None,
        type=Path,
        help="Optional JSON path atomically updated after each step.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit the structured report as JSON on stdout.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.state is not None and (args.record or args.resume or args.replay):
        parser.error("Tape modes require power-on. Remove --state.")
    if args.state is not None and args.live:
        parser.error("--live requires power-on. Remove --state.")
    if args.headed and args.replay is None:
        parser.error("--headed requires --replay.")
    if args.fork_step is not None and args.resume is None:
        parser.error("--fork-step requires --resume TAPE.")
    if args.repro_step is not None and args.replay is None:
        parser.error("--repro-step requires --replay TAPE.")

    if args.replay is not None:
        try:
            info = replay_tape(
                args.rom,
                args.replay,
                headed=args.headed,
                repro_step=args.repro_step,
                repro_out=args.repro_out,
                spoiler_path=args.spoiler,
            )
        except KeyboardInterrupt:
            return 130
        if args.json:
            print(json.dumps(info, indent=2))
        elif args.repro_step is not None:
            print(
                f"[alttp_rando] repro step {info['step_index']} "
                f"({info['kind']} {info.get('target_location') or info.get('edge_key')}, "
                f"detail={info['detail']})"
            )
            print(f"[alttp_rando] state: {info['state_path']}")
            print(f"[alttp_rando] cmd:   {info['command']}")
        else:
            print(
                f"[alttp_rando] replay verified {info['frames']} frames "
                f"at {info['boundaries']} boundaries"
            )
        return 0

    active_tape_path = args.resume or args.record
    if args.fork_step is not None and args.resume is not None:
        forked = fork_tape(
            args.rom,
            args.resume,
            args.fork_step,
            fork_out=args.fork_out,
        )
        active_tape_path = forked.path
        if args.steps <= 0:
            payload = {
                "forked_from": str(args.resume),
                "fork_step": int(args.fork_step),
                "fork_path": str(forked.path),
                "frames": len(forked.frames),
                "boundaries": len(forked.boundaries),
            }
            if args.json:
                print(json.dumps(payload, indent=2))
            else:
                print(
                    f"[alttp_rando] forked {args.resume} at step {args.fork_step} "
                    f"({len(forked.frames)} frames) -> {forked.path}"
                )
            return 0

    parsed_bans = [parse_edge_spec(spec) for spec in args.ban_edge]
    log_fn = None if args.json else (lambda line: print(line, flush=True))

    report = run_seed(
        args.rom,
        max_steps=args.steps,
        tape_path=active_tape_path,
        resume=args.resume is not None,
        start_state_path=args.state,
        live_mode=args.live,
        pace_realtime=args.pace_60hz,
        spoiler_path=args.spoiler,
        banned_edges=parsed_bans or None,
        stats_paths=args.stats_from or None,
        progress_file=args.progress_file,
        save_graph_path=args.save_graph,
        mode=args.mode,
        seed_id=args.seed_id,
        max_seconds=args.max_seconds,
        max_retries=args.max_retries,
        low_hp_threshold=args.low_hp_threshold,
        log=log_fn,
    )

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        summary = report.execution_summary
        print(
            f"[alttp_rando] done ({report.stopped_reason}): "
            f"steps={report.steps_executed}/{report.steps_requested} "
            f"ok={report.steps_succeeded} "
            f"checks={len(report.checks_collected)} "
            f"items={len(report.items_gained)} "
            f"frames={report.total_frames} "
            f"region={report.final_region}",
            flush=True,
        )
        if summary:
            print(
                f"[alttp_rando] exec: live={report.live_mode} "
                f"compliant={summary.get('live_compliant', False)} "
                f"realtime={summary.get('realtime_ratio', 0.0):.2f}x "
                f"restores={summary.get('state_restores', 0)} "
                f"max_stall={summary.get('max_frame_stall_ms', 0.0):.2f}ms",
                flush=True,
            )
    return 0


__all__ = ["build_parser", "main"]


if __name__ == "__main__":
    sys.exit(main())
