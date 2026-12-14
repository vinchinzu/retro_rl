"""CLI for the ALttP review pipeline.

Usage:
    uv run python -m alttp.review trace STEM
    uv run python -m alttp.review report STEM [--base OLD]
    uv run python -m alttp.review sheet STEM --leg c2_sanctuary_to_c9
    uv run python -m alttp.review sheet STEM --at 10:05 --window 4
    uv run python -m alttp.review video STEM --out OUT.mp4 [--max-frames 300]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from alttp.paths import GAME_DIR
from alttp.review import report as report_mod
from alttp.review import telemetry


def _resolve_stem(text: str) -> Path:
    p = Path(text)
    if p.suffix in (".json", ".npz"):
        p = p.with_suffix("")
    if not p.with_suffix(".npz").is_file():
        alt = GAME_DIR / "recordings" / p
        if alt.with_suffix(".npz").is_file():
            p = alt
    if not p.with_suffix(".npz").is_file():
        raise argparse.ArgumentTypeError(f"no tape found at {p}.npz")
    return p


def _parse_span(text: str) -> tuple[int, int]:
    a, _, b = text.partition("-")
    return int(a), int(b or a)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m alttp.review", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_tr = sub.add_parser("trace", help="Single power-on pass writing telemetry.npz, splits.json, and leg checkpoints")
    p_tr.add_argument("stem", type=_resolve_stem)
    p_tr.add_argument("--max-frames", type=int, default=None)
    p_tr.add_argument("--no-checkpoints", action="store_true")

    p_rep = sub.add_parser("report", help="Generate findings.json and Markdown review report")
    p_rep.add_argument("stem", type=_resolve_stem)
    p_rep.add_argument("--base", type=_resolve_stem, default=None)
    p_rep.add_argument("--base-label", default="baseline")
    p_rep.add_argument("--title", default="")
    p_rep.add_argument("--out", type=Path, default=None)
    p_rep.add_argument("--top", type=int, default=30)

    p_sh = sub.add_parser("sheet", help="Render a PNG contact sheet for a leg, timestamp, or frame span")
    p_sh.add_argument("stem", type=_resolve_stem)
    p_sh.add_argument("--leg", default=None, help="Leg ID from <stem>.json")
    p_sh.add_argument("--at", default=None, help="Clock time M:SS[.cc]")
    p_sh.add_argument("--window", type=float, default=4.0, help="Window seconds around --at")
    p_sh.add_argument("--frames", default=None, help="Frame range A-B")
    p_sh.add_argument("--every", type=int, default=0)
    p_sh.add_argument("--out", type=Path, default=None)

    p_vid = sub.add_parser("video", help="Render 1080p60 MP4 with 4x SNES gameplay and ALttP split sidebar")
    p_vid.add_argument("stem", type=_resolve_stem)
    p_vid.add_argument("--out", type=Path, required=True)
    p_vid.add_argument("--title", default="ALttP NMG Clean")
    p_vid.add_argument("--start-frame", type=int, default=0)
    p_vid.add_argument("--max-frames", type=int, default=0, help="Limit rendered frames (0 = full tape)")
    p_vid.add_argument("--workers", type=int, default=1, help="Parallel render workers (>1 uses leg checkpoints)")

    args = ap.parse_args(argv)

    if args.cmd == "trace":
        t = telemetry.trace(
            args.stem,
            max_frames=args.max_frames,
            save_checkpoints=not args.no_checkpoints,
        )
        out_dir = telemetry.review_dir(args.stem)
        print(
            f"traced {len(t):,} frames | splits={t.splits['splits_reached']}/{t.splits['splits_total']} "
            f"| checkpoints={t.splits['checkpoints_written']} -> {out_dir}"
        )
        return 0

    if args.cmd == "report":
        t = telemetry.load(args.stem)
        base = telemetry.load(args.base) if args.base else None
        md_path, findings_path = report_mod.write_report(
            t,
            base,
            out=args.out,
            title=args.title,
            base_label=args.base_label,
            top=args.top,
        )
        print(f"report={md_path} findings={findings_path}")
        return 0

    from alttp.review import video as video_mod

    t = telemetry.load(args.stem)

    if args.cmd == "sheet":
        if args.leg:
            start, end = t.leg_span(args.leg)
            name = f"leg_{args.leg}"
        elif args.at:
            mid = video_mod.parse_clock(args.at)
            pad = int(args.window * 60 / 2)
            start, end = max(0, mid - pad), min(len(t), mid + pad)
            name = f"at_{args.at.replace(':', 'm')}"
        elif args.frames:
            start, end = _parse_span(args.frames)
            name = f"f{start}-{end}"
        else:
            ap.error("sheet requires --leg, --at, or --frames")
        out = args.out or (telemetry.review_dir(args.stem) / "sheets" / f"{name}.png")
        print(video_mod.contact_sheet(t, start, end, out, every=args.every))
        return 0

    if args.cmd == "video":
        start = max(0, args.start_frame)
        end = len(t) if not args.max_frames else min(len(t), start + args.max_frames)
        if args.workers > 1:
            out = video_mod.render_parallel(t, start, end, args.out, title=args.title, workers=args.workers)
        else:
            out = video_mod.render(t, [(start, end)], args.out, title=args.title)
        print(out)
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
