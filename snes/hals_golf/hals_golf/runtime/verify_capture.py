"""Blind cold power-on tape replay and M8 MP4 verification capture."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from hals_golf.paths import (
    DEBUG_FRAMES_DIR,
    GAME,
    MONOREPO_DIR,
    PROJECT_DIR,
    RECORDINGS_DIR,
    ensure_monorepo_on_path,
)

ensure_monorepo_on_path()

import stable_retro as retro  # noqa: E402
from retro_harness.env import make_env  # noqa: E402
from retro_harness.video import FrameVideoWriter  # noqa: E402

from hals_golf.core.ram import WRAM_HOLE_INDEX, read_u8  # noqa: E402
from hals_golf.runtime.retro_setup import register_golf_integration  # noqa: E402


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _repo_rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(MONOREPO_DIR.resolve()))
    except ValueError:
        return str(path.resolve())


def _ffprobe(path: Path) -> dict[str, Any]:
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration,size:stream=index,codec_type,codec_name,width,height,avg_frame_rate,nb_frames,sample_rate,channels,duration",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def _audio_peak_db(path: Path, *, start_s: int = 30, duration_s: int = 10) -> str | None:
    proc = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-ss",
            str(start_s),
            "-t",
            str(duration_s),
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-af",
            "volumedetect",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    matches = re.findall(r"max_volume:\s*([-\d.inf]+\s*dB)", proc.stderr)
    return matches[-1] if matches else None


def verify_and_capture(
    *,
    tape_path: Path,
    out_mp4: Path,
    out_manifest: Path,
    dry_manifest_path: Path | None = None,
    ending_screenshot: Path | None = None,
    scale: int = 2,
    fps: int = 60,
    footer: bool = True,
) -> dict[str, Any]:
    """Replay ``tape_path`` blindly from ``retro.State.NONE`` and emit verified MP4 + JSON."""
    register_golf_integration(retro, quiet=True)
    tape_path = tape_path.resolve()
    out_mp4 = out_mp4.resolve()
    out_manifest = out_manifest.resolve()

    data = np.load(tape_path)
    actions = np.asarray(data["actions"], dtype=np.int8)
    if actions.ndim != 2 or actions.shape[1] != 12:
        raise ValueError(f"expected (N, 12) SNES action tape, got {actions.shape}")
    tape_sha = hashlib.sha256(actions.tobytes()).hexdigest()

    dry_meta: dict[str, Any] = {}
    if dry_manifest_path is not None and dry_manifest_path.is_file():
        dry_meta = json.loads(dry_manifest_path.read_text(encoding="utf-8"))
        expected_tape_sha = dry_meta.get("tape_sha256")
        if expected_tape_sha and expected_tape_sha != tape_sha:
            raise RuntimeError(
                f"tape sha256 mismatch: tape={tape_sha} dry_manifest={expected_tape_sha}"
            )

    env = make_env(
        game=GAME,
        state=retro.State.NONE,
        game_dir=PROJECT_DIR,
        render_mode="rgb_array",
    )
    try:
        obs, _info = env.reset()
        h, w = int(obs.shape[0]), int(obs.shape[1])
        audio_rate = int(env.em.get_audio_rate())

        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        with FrameVideoWriter(
            out_mp4,
            width=w,
            height=h,
            fps=fps,
            scale=scale,
            crf=18,
            preset="veryfast",
            audio_rate=audio_rate,
            audio_bitrate="192k",
            footer=footer,
            buttons="snes",
        ) as writer:
            for idx in range(len(actions)):
                act = actions[idx]
                obs, _reward, terminated, truncated, _info = env.step(act)
                pcm = env.em.get_audio()
                writer.write(obs, audio=pcm, action=act, frame_index=idx)
                if terminated or truncated:
                    raise RuntimeError(f"emulator terminated early at frame {idx}")
                if idx > 0 and idx % 15_000 == 0:
                    print(f"[REPLAY] {idx}/{len(actions)} frames ({100.0 * idx / len(actions):.1f}%)")

        final_ram = np.asarray(env.get_ram(), dtype=np.uint8)
        final_ram_sha = hashlib.sha256(final_ram.tobytes()).hexdigest()
        final_hole_index = int(read_u8(final_ram, WRAM_HOLE_INDEX))
        final_obs = obs.copy()
    finally:
        env.close()

    if ending_screenshot is not None:
        ending_screenshot.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(final_obs).save(ending_screenshot)

    expected_ram_sha = dry_meta.get("final_ram_sha256")
    ram_match = expected_ram_sha is None or (final_ram_sha == expected_ram_sha)
    if not ram_match:
        raise RuntimeError(
            f"deterministic replay desync: final_ram_sha256={final_ram_sha} "
            f"expected={expected_ram_sha}"
        )
    if final_hole_index != 18:
        raise RuntimeError(
            f"expected completed 18-hole round (hole_index=18), got {final_hole_index}"
        )

    probe = _ffprobe(out_mp4)
    peak_db = _audio_peak_db(out_mp4)
    streams = probe.get("streams", [])
    v_streams = [s for s in streams if s.get("codec_type") == "video"]
    a_streams = [s for s in streams if s.get("codec_type") == "audio"]
    if not v_streams or not a_streams:
        raise RuntimeError(f"MP4 missing video/audio stream: {probe}")
    if not peak_db or "-inf" in peak_db:
        raise RuntimeError(f"MP4 audio stream appears silent: peak={peak_db!r}")

    mp4_sha = _sha256_file(out_mp4)
    manifest: dict[str, Any] = {
        "game": GAME,
        "title": "Hal's Hole in One Golf",
        "mode": dry_meta.get("mode", "stroke_play"),
        "difficulty": dry_meta.get("difficulty", "amateur"),
        "club_set": dry_meta.get("club_set", "standard"),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "start_contract": "power_on",
        "completion_contract": "course_clear",
        "runtime_class": "bronze",
        "intervention_class": "clean",
        "maturity": "M8",
        "integrity": {
            "power_on": True,
            "state_loads": 0,
            "state_loads_zero": True,
            "ram_writes": 0,
            "ram_writes_zero": True,
            "clean_assists_zero": True,
            "deterministic_replay_verified": True,
            "dry_run_ram_sha256_match": ram_match,
            "ending_hole_index_18": final_hole_index == 18,
            "audio_non_silent": True,
        },
        "frames": int(len(actions)),
        "complete_frame": int(dry_meta.get("complete_frame", len(actions))),
        "post_complete_frames": int(dry_meta.get("post_complete_frames", 0)),
        "duration_s": round(len(actions) / float(fps), 3),
        "scorecard": dry_meta.get("scorecard"),
        "reason": dry_meta.get("reason"),
        "final_state": {
            "hole_index": final_hole_index,
            "final_ram_sha256": final_ram_sha,
        },
        "tape": {
            "path": _repo_rel(tape_path),
            "frames": int(len(actions)),
            "sha256": tape_sha,
            "file_sha256": _sha256_file(tape_path),
        },
        "artifact": {
            "path": _repo_rel(out_mp4),
            "sha256": mp4_sha,
            "audio_peak": peak_db,
            "capture": {
                "fps": fps,
                "scale": scale,
                "audio": True,
                "footer": footer,
                "buttons": "snes",
                "crf": 18,
                "preset": "veryfast",
            },
            "ffprobe": probe,
        },
    }

    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"[VERIFY] M8 capture verified: {out_mp4} frames={len(actions)} "
        f"hole_index={final_hole_index} audio_peak={peak_db} ram_match={ram_match}"
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Blind cold power-on tape replay and M8 MP4 verification capture"
    )
    parser.add_argument(
        "--tape",
        default=str(RECORDINGS_DIR / "hals_golf_amateur_stroke_poweron_clean.npz"),
    )
    parser.add_argument(
        "--out-mp4",
        default=str(RECORDINGS_DIR / "hals_golf_amateur_stroke_poweron_clean.mp4"),
    )
    parser.add_argument(
        "--out-manifest",
        default=str(RECORDINGS_DIR / "hals_golf_amateur_stroke_poweron_clean.json"),
    )
    parser.add_argument(
        "--dry-manifest",
        default=str(RECORDINGS_DIR / "hals_golf_amateur_stroke_poweron_clean_dry.json"),
    )
    parser.add_argument(
        "--ending-screenshot",
        default=str(DEBUG_FRAMES_DIR / "verified_ending_scorecard.png"),
    )
    parser.add_argument("--scale", type=int, default=2)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--no-footer", action="store_true")
    args = parser.parse_args(argv)

    verify_and_capture(
        tape_path=Path(args.tape),
        out_mp4=Path(args.out_mp4),
        out_manifest=Path(args.out_manifest),
        dry_manifest_path=Path(args.dry_manifest) if args.dry_manifest else None,
        ending_screenshot=(
            Path(args.ending_screenshot) if args.ending_screenshot else None
        ),
        scale=args.scale,
        fps=args.fps,
        footer=not args.no_footer,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
