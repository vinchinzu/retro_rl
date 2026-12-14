#!/usr/bin/env python3
"""Concatenate one-hour e2e video_partNNN.mp4 files into 10-hour segments and verify with ffprobe."""
from __future__ import annotations

import argparse
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path

PART_RE = re.compile(r"^video_part(\d+)\.mp4$")


def ffprobe_duration(path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-hide_banner",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        text=True,
    ).strip()
    return float(out)


def find_parts(run_dir: Path) -> list[Path]:
    parts: list[tuple[int, Path]] = []
    for p in run_dir.iterdir():
        m = PART_RE.match(p.name)
        if m:
            parts.append((int(m.group(1)), p))
    parts.sort(key=lambda item: item[0])
    return [p for _, p in parts]


def chunk_run_video(
    run_dir: Path,
    *,
    tag: str | None = None,
    hours_per_chunk: int = 10,
    score_label: str = "999",
    remove_sources: bool = False,
) -> list[tuple[Path, float]]:
    parts = find_parts(run_dir)
    if not parts:
        raise FileNotFoundError(f"No video_partNNN.mp4 files found in {run_dir}")

    tag = tag or run_dir.name
    out_dir = run_dir / f"chunks_{hours_per_chunk}h"
    out_dir.mkdir(parents=True, exist_ok=True)

    source_durations = [ffprobe_duration(p) for p in parts]
    total_source_sec = sum(source_durations)
    print(
        f"[chunk] {len(parts)} source parts in {run_dir}, total={total_source_sec:.2f}s ({total_source_sec / 3600:.2f}h)",
        flush=True,
    )

    outputs: list[tuple[Path, float]] = []
    chunk_idx = 0
    for start in range(0, len(parts), hours_per_chunk):
        chunk_idx += 1
        group = parts[start : start + hours_per_chunk]
        group_sec = sum(source_durations[start : start + hours_per_chunk])
        start_h = start
        end_h = start_h + math.ceil(group_sec / 3600.0)
        out_name = f"{tag}_{score_label}_part{chunk_idx}_{start_h:02d}h-{end_h:02d}h.mp4"
        out_path = out_dir / out_name

        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
            list_path = Path(tf.name)
            for p in group:
                escaped = str(p.resolve()).replace("'", "'\\''")
                tf.write(f"file '{escaped}'\n")
        try:
            subprocess.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(list_path),
                    "-c",
                    "copy",
                    "-movflags",
                    "+faststart",
                    str(out_path),
                ],
                check=True,
            )
        finally:
            list_path.unlink(missing_ok=True)

        actual_sec = ffprobe_duration(out_path)
        if abs(actual_sec - group_sec) > 2.0:
            raise RuntimeError(
                f"Duration mismatch for {out_path.name}: got {actual_sec:.2f}s vs expected {group_sec:.2f}s"
            )
        size_gb = out_path.stat().st_size / (1024**3)
        print(
            f"[chunk] OK {out_path.name}: {actual_sec:.2f}s ({actual_sec / 3600:.2f}h), {size_gb:.2f} GB",
            flush=True,
        )
        outputs.append((out_path, actual_sec))

    total_out_sec = sum(sec for _, sec in outputs)
    if abs(total_out_sec - total_source_sec) > 5.0:
        raise RuntimeError(
            f"Total duration mismatch: out={total_out_sec:.2f}s vs source={total_source_sec:.2f}s"
        )
    print(
        f"[chunk] Verified {len(outputs)} chunks totaling {total_out_sec:.2f}s ({total_out_sec / 3600:.2f}h)",
        flush=True,
    )

    if remove_sources:
        for p in parts:
            p.unlink()
        print(f"[chunk] Removed {len(parts)} hourly source parts.", flush=True)

    return outputs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="e2e recording directory containing video_partNNN.mp4")
    parser.add_argument("--tag", default=None, help="Output filename prefix (defaults to run_dir.name)")
    parser.add_argument("--hours", type=int, default=10, help="Hours per output segment (default: 10)")
    parser.add_argument("--score-label", default="999", help="Score token in filename (default: 999)")
    parser.add_argument("--remove-sources", action="store_true", help="Delete hourly video_partNNN.mp4 after verification")
    args = parser.parse_args(argv)
    chunk_run_video(
        args.run_dir,
        tag=args.tag,
        hours_per_chunk=args.hours,
        score_label=args.score_label,
        remove_sources=args.remove_sources,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
