"""Post-process an existing 1x Chrono Trigger MP4 into a sub-10hr variable-speed MP4.

Reads a ``speed_plan.json`` (or generates one from ``--recording``) and applies
segment-wise ``setpts=PTS/{speed}`` + pitch-preserved ``atempo`` via chunked
``ffmpeg`` filter_complex + stream-copy concat. Because the 1x source video
already carries the true emulated frame counter and timer in its overlay, the
sped-up output preserves the exact emulated frame count and final timer!

Example:
    uv run python -m snes.chrono_trigger.scripts.speedup_video \\
        --input snes/chrono_trigger/recordings/m7_poweron/chrono_trigger_1x.mp4 \\
        --recording snes/chrono_trigger/recordings/m7_poweron \\
        --output snes/chrono_trigger/recordings/m7_poweron/chrono_trigger_sub10h.mp4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Any

from retro_harness.video import concat_videos, probe_video_evidence
from snes.chrono_trigger.scripts.video_speedup import (
    SpeedConfig,
    SpeedSegment,
    atempo_filter_chain,
    build_speed_plan,
    load_segments_from_plan,
    print_plan_summary,
)

# Max segments per ffmpeg filter_complex batch so CLI/graph stays small & fast.
SEGMENTS_PER_BATCH = 24


def _render_batch(
    *,
    ffmpeg: str,
    input_mp4: Path,
    segments: list[SpeedSegment],
    fps: float,
    out_path: Path,
    crf: int,
    preset: str,
    audio_bitrate: str,
    has_audio: bool,
) -> None:
    batch_start_s = segments[0].start_frame / fps
    batch_end_s = segments[-1].end_frame / fps
    filter_parts: list[str] = []
    concat_inputs: list[str] = []

    for i, seg in enumerate(segments):
        rel_s0 = seg.start_frame / fps - batch_start_s
        rel_s1 = seg.end_frame / fps - batch_start_s
        spd = max(1.0, seg.speed)
        v_chain = (
            f"[0:v]trim=start={rel_s0:.6f}:end={rel_s1:.6f},"
            f"setpts=(PTS-STARTPTS)/{spd:.6f},fps={fps:.6f}[v{i}]"
        )
        filter_parts.append(v_chain)
        concat_inputs.append(f"[v{i}]")
        if has_audio:
            a_chain = (
                f"[0:a]atrim=start={rel_s0:.6f}:end={rel_s1:.6f},"
                f"asetpts=PTS-STARTPTS,{atempo_filter_chain(spd)}[a{i}]"
            )
            filter_parts.append(a_chain)
            concat_inputs.append(f"[a{i}]")

    n = len(segments)
    if has_audio:
        filter_parts.append(f"{''.join(concat_inputs)}concat=n={n}:v=1:a=1[vout][aout]")
    else:
        filter_parts.append(f"{''.join(concat_inputs)}concat=n={n}:v=1:a=0[vout]")

    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{batch_start_s:.6f}",
        "-to",
        f"{batch_end_s + 0.05:.6f}",
        "-i",
        str(input_mp4),
        "-filter_complex",
        ";".join(filter_parts),
        "-map",
        "[vout]",
        "-c:v",
        "libx264",
        "-preset",
        preset,
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
    ]
    if has_audio:
        cmd.extend(["-map", "[aout]", "-c:a", "aac", "-b:a", audio_bitrate])
    else:
        cmd.append("-an")
    cmd.extend(["-movflags", "+faststart", str(out_path)])

    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg batch failed ({res.returncode}): {res.stderr.strip()}")


def speedup_existing_video(
    *,
    input_mp4: Path,
    output_mp4: Path,
    plan: dict[str, Any],
    crf: int = 18,
    preset: str = "veryfast",
    audio_bitrate: str = "192k",
    batch_size: int = SEGMENTS_PER_BATCH,
) -> dict[str, Any]:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required")
    if not input_mp4.is_file():
        raise FileNotFoundError(f"Missing input MP4: {input_mp4}")

    fps = float(plan.get("fps", 60.0))
    segments = load_segments_from_plan(plan)
    if not segments:
        raise ValueError("speed plan has no segments")

    # Probe source to check audio presence
    probe = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "json", str(input_mp4)],
            text=True,
        )
    )
    has_audio = any(s.get("codec_type") == "audio" for s in probe.get("streams") or [])

    t0 = time.monotonic()
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_mp4.parent, prefix=".ct_speedup_") as tmp:
        tmp_dir = Path(tmp)
        parts: list[Path] = []
        total_batches = (len(segments) + batch_size - 1) // batch_size
        for b_idx in range(0, len(segments), batch_size):
            batch = segments[b_idx : b_idx + batch_size]
            part_path = tmp_dir / f"part_{b_idx // batch_size:04d}.mp4"
            _render_batch(
                ffmpeg=ffmpeg,
                input_mp4=input_mp4,
                segments=batch,
                fps=fps,
                out_path=part_path,
                crf=crf,
                preset=preset,
                audio_bitrate=audio_bitrate,
                has_audio=has_audio,
            )
            parts.append(part_path)
            done = b_idx // batch_size + 1
            print(
                f"  batch {done:3d}/{total_batches} "
                f"(frames {batch[0].start_frame:,d}..{batch[-1].end_frame:,d}) "
                f"dt={time.monotonic()-t0:.1f}s",
                flush=True,
            )
        if len(parts) == 1:
            shutil.move(str(parts[0]), str(output_mp4))
        else:
            concat_videos(parts, output_mp4, reencode=False)

    evidence = probe_video_evidence(output_mp4, expected_frames=int(plan["output_frames"]))
    evidence.update({
        "source_video": str(input_mp4.resolve()),
        "emulated_frames": int(plan["emulated_frames"]),
        "emulated_final_timer": plan["final_timer"],
        "output_duration_hours": round(float(evidence["duration_seconds"]) / 3600.0, 4),
        "sub_10h": float(evidence["duration_seconds"]) < 10.0 * 3600.0,
        "wall_seconds": round(time.monotonic() - t0, 2),
    })
    evidence_path = output_mp4.with_suffix(".evidence.json")
    evidence_path.write_text(json.dumps(evidence, indent=2) + "\n")
    print(f"Evidence -> {evidence_path}", flush=True)
    return evidence


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Existing 1x MP4")
    parser.add_argument("--output", type=Path, required=True, help="Output sped-up MP4")
    parser.add_argument("--speed-plan", type=Path, default=None, help="Existing speed_plan.json")
    parser.add_argument("--recording", type=Path, default=None, help="Recording dir if generating speed_plan.json")
    parser.add_argument("--target-hours", type=float, default=9.5)
    parser.add_argument("--boring-fight-speed", type=float, default=2.0)
    parser.add_argument("--grind-fight-speed", type=float, default=2.0)
    parser.add_argument("--transition-speed", type=float, default=1.25)
    parser.add_argument("--crf", type=int, default=18)
    parser.add_argument("--preset", default="veryfast")
    parser.add_argument("--audio-bitrate", default="192k")
    args = parser.parse_args(argv)

    if args.speed_plan is not None:
        plan = json.loads(args.speed_plan.read_text())
    elif args.recording is not None:
        report_path = args.recording / "report.json" if args.recording.is_dir() else args.recording
        cfg = SpeedConfig(
            target_hours=args.target_hours,
            boring_fight_speed=args.boring_fight_speed,
            grind_fight_speed=args.grind_fight_speed,
            transition_speed=args.transition_speed,
        )
        plan = build_speed_plan(report_path, config=cfg, mode="speedup")
    else:
        parser.error("provide --speed-plan or --recording")

    print_plan_summary(plan)
    speedup_existing_video(
        input_mp4=args.input,
        output_mp4=args.output,
        plan=plan,
        crf=args.crf,
        preset=args.preset,
        audio_bitrate=args.audio_bitrate,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
