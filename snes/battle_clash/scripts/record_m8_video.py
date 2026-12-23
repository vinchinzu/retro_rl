"""Record verified Clean M8 H.264+AAC MP4 for Battle Clash from clean_m7_tape.npz.

Uses stock `stable_retro`'s `snes9x_libretro.so` (which emits native stereo PCM
at 32,040 Hz and matches `snes9x_fast_libretro.so` bit-identically on WRAM).
Verifies WRAM SHA-256 parity against `clean_m7_manifest.json` and writes
`recordings/clean_m8_video_evidence.json` via `probe_video_evidence`.
"""

from __future__ import annotations

import ctypes
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import stable_retro

from retro_harness.video import FrameVideoWriter, probe_video_evidence
from snes.battle_clash.solve_campaign import MANIFEST_PATH, RECORDINGS_DIR, TAPE_PATH
from snes.battle_clash.superscope_env import SCREEN_H, SCREEN_W, SuperScopeEnv

MP4_PATH = RECORDINGS_DIR / "clean_m8_full.mp4"
EVIDENCE_PATH = RECORDINGS_DIR / "clean_m8_video_evidence.json"
STOCK_CORE = Path(stable_retro.__path__[0]) / "cores" / "snes9x_libretro.so"


class _Geo(ctypes.Structure):
    _fields_ = [
        ("bw", ctypes.c_uint),
        ("bh", ctypes.c_uint),
        ("mw", ctypes.c_uint),
        ("mh", ctypes.c_uint),
        ("ar", ctypes.c_float),
    ]


class _Tim(ctypes.Structure):
    _fields_ = [("fps", ctypes.c_double), ("sr", ctypes.c_double)]


class _AV(ctypes.Structure):
    _fields_ = [("geo", _Geo), ("tim", _Tim)]


def record_m8() -> dict[str, Any]:
    t0 = time.time()
    manifest = json.loads(MANIFEST_PATH.read_text())
    expected_sha = manifest["wram_sha256"]
    arr = np.load(TAPE_PATH)["actions"]
    total = int(arr.shape[0])

    with SuperScopeEnv(
        core_path=STOCK_CORE,
        render=True,
        capture_audio=True,
    ) as env:
        av = _AV()
        env._lib.retro_get_system_av_info(ctypes.byref(av))
        audio_rate = int(round(av.tim.sr))
        # Exact SNES NTSC ratio (~60.098812 fps) keeps audio/video locked cleanly
        fps_str = f"{av.tim.fps:.6f}"
        print(
            f"Recording M8: {total} frames @ {fps_str} fps, "
            f"audio={audio_rate} Hz stereo -> {MP4_PATH}",
            flush=True,
        )
        with FrameVideoWriter(
            MP4_PATH,
            width=SCREEN_W,
            height=SCREEN_H,
            fps=fps_str,
            scale=2,
            crf=18,
            preset="fast",
            audio_rate=audio_rate,
            audio_bitrate="192k",
        ) as writer:
            for i, row in enumerate(arr):
                env.step(
                    dx=int(row[0]),
                    dy=int(row[1]),
                    trigger=int(row[2]),
                    cursor=int(row[3]),
                    turbo=int(row[4]),
                    pause=int(row[5]),
                    joypad=int(row[6]),
                )
                pcm = env.drain_audio()
                writer.write(env._frame, audio=pcm)
                if (i + 1) % 15_000 == 0 or (i + 1) == total:
                    print(
                        f"  frame {i+1:6d}/{total} ({100*(i+1)/total:5.1f}%) "
                        f"dt={time.time()-t0:.1f}s",
                        flush=True,
                    )
        assert env.loads == 0 and env.ram_writes == 0
        actual_sha = env.wram_sha256()
        print(
            f"Replay done: frames={env.frame_count} loads={env.loads} "
            f"ram_writes={env.ram_writes} wram_sha256={actual_sha}",
            flush=True,
        )
        if actual_sha != expected_sha:
            raise RuntimeError(
                f"Stock core WRAM mismatch! expected={expected_sha} got={actual_sha}"
            )

    evidence = probe_video_evidence(MP4_PATH, expected_frames=total)
    evidence["wram_sha256"] = actual_sha
    evidence["matches_clean_m7_manifest"] = actual_sha == expected_sha
    evidence["core"] = str(STOCK_CORE)
    evidence["tape_sha256"] = manifest["tape_sha256"]
    EVIDENCE_PATH.write_text(json.dumps(evidence, indent=2) + "\n")
    print(f"Evidence -> {EVIDENCE_PATH}", flush=True)
    print(json.dumps(evidence, indent=2), flush=True)
    if not evidence["frame_count_matches"] or not evidence["has_audio"]:
        raise RuntimeError(f"Invalid M8 video evidence: {evidence}")
    return evidence


if __name__ == "__main__":
    record_m8()
