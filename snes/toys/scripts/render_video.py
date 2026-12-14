"""Render the 1080p60 rich-sidebar full-game output video for Toys (SNES).

Usage:
    # 1. Capture cold-boot telemetry + checkpoints & inspect 6 QA sample frames
    QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGLET_HEADLESS=1 \\
        uv run python snes/toys/scripts/render_video.py --samples-only

    # 2. Render full 1080p60 MP4 across parallel workers and update manifest
    QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGLET_HEADLESS=1 \\
        uv run python snes/toys/scripts/render_video.py --workers 16 --update-manifest --cleanup
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from retro_harness.repo import ensure_import_paths

ensure_import_paths()

from toys.paths import RECORDINGS_DIR
from toys.video import (
    ToysTelemetry,
    collect_telemetry_and_checkpoints,
    render_parallel,
    render_sample_frames,
)


def _default_sample_frames(t: ToysTelemetry) -> list[int]:
    """Pick 6 representative frames across all 4 levels, minigame, and ending."""
    n = len(t)
    # 1. Level 1 combat (mid Camera 1)
    f_l1 = min(n - 1, 5000)
    # 2. Water-spray minigame (first active minigame frame + 90)
    mg_idx = [i for i in range(n) if t.mg_active[i]]
    f_mg = mg_idx[min(90, len(mg_idx) - 1)] if mg_idx else 10400
    # 3. Level 2 Cafeteria
    f_l2 = min(n - 1, t.level_starts.get(2, 86000) + 12000)
    # 4. Level 3 Warehouse
    f_l3 = min(n - 1, t.level_starts.get(3, 139000) + 20000)
    # 5. Level 4 Manhattan Model Flight
    f_l4 = min(n - 1, t.level_starts.get(4, 223000) + 6000)
    # 6. Ending DOS terminal (very last frame)
    f_end = n - 1
    return [f_l1, f_mg, f_l2, f_l3, f_l4, f_end]


def main() -> int:
    parser = argparse.ArgumentParser(description="Render 1080p60 rich-sidebar Toys (SNES) full-game MP4.")
    parser.add_argument(
        "--output",
        type=Path,
        default=RECORDINGS_DIR / "toys_full_clean_power_on.mp4",
        help="Destination MP4 path (default: snes/toys/recordings/toys_full_clean_power_on.mp4)",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=RECORDINGS_DIR / ".render_work",
        help="Working directory for telemetry cache and chunk checkpoints",
    )
    parser.add_argument(
        "--chunks",
        type=int,
        default=16,
        help="Number of chunks for parallel rendering (default: 16)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=16,
        help="Parallel worker processes (default: 16)",
    )
    parser.add_argument(
        "--reuse-telemetry",
        action="store_true",
        help="Reuse existing telemetry.npz and chunk checkpoints from --work-dir",
    )
    parser.add_argument(
        "--samples-only",
        action="store_true",
        help="Render 6 representative 1080p sample PNGs and exit without full MP4 encode",
    )
    parser.add_argument(
        "--update-manifest",
        action="store_true",
        help="Update snes/toys/recordings/toys_full_clean_power_on.json with new video stats",
    )
    parser.add_argument(
        "--cleanup",
        action="store_true",
        help="Delete --work-dir after successful full render",
    )
    args = parser.parse_args()

    work_dir = args.work_dir
    if args.reuse_telemetry and (work_dir / "telemetry.npz").is_file() and (work_dir / "spans.json").is_file():
        t = ToysTelemetry.load(work_dir)
        spans = [tuple(s) for s in json.loads((work_dir / "spans.json").read_text(encoding="utf-8"))]
        print(f"[telemetry] loaded cached telemetry: frames={len(t):,} chunks={len(spans)} sha={t.final_wram_sha256[:16]}")
    else:
        t, spans = collect_telemetry_and_checkpoints(work_dir, num_chunks=args.chunks)
        print(
            f"[telemetry] captured cold-boot run: frames={len(t):,} chunks={len(spans)} "
            f"tape_sha={t.tape_sha256[:16]} final_wram_sha={t.final_wram_sha256[:16]}"
        )

    if args.samples_only:
        samples_dir = work_dir / "samples"
        paths = render_sample_frames(work_dir, t, spans, _default_sample_frames(t), samples_dir)
        for p in paths:
            print(f"[sample] {p}")
        return 0

    report = render_parallel(work_dir, t, spans, args.output, workers=args.workers)
    print(f"[render] DONE {json.dumps(report, indent=2)}")

    if args.update_manifest:
        manifest_path = RECORDINGS_DIR / "toys_full_clean_power_on.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        else:
            manifest = {}
        manifest["video_bytes"] = report["video_bytes"]
        manifest["video_resolution"] = "1920x1080"
        manifest["video_fps"] = 60
        manifest["video_layout"] = "sidebar_1080p60"
        manifest["audio_rate_hz"] = report["output_audio_rate_hz"]
        manifest["source_audio_rate_hz"] = report["exact_source_audio_rate_hz"]
        manifest["video_frames"] = report["total_frames"]
        manifest["video_duration_seconds"] = report["duration_s"]
        manifest["final_wram_sha256"] = report["final_wram_sha256"]
        manifest["splits"] = t.splits
        manifest["render_command"] = (
            "QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGLET_HEADLESS=1 "
            "uv run python snes/toys/scripts/render_video.py --workers 16 --update-manifest --cleanup"
        )
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"[manifest] updated {manifest_path}")

    if args.cleanup:
        shutil.rmtree(work_dir, ignore_errors=True)
        print(f"[cleanup] removed {work_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
