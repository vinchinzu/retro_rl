"""Cold power-on stable-retro verification and MP4 recording for Super Double Dragon.

Stitches all pure controller action tapes from ``full_run_checkpoints/`` plus
6,000 idle frames for the Staff Credits -> THE END roll, replays the entire
tape from ``retro.State.NONE`` (0 state loads, 0 RAM writes) in ``stable-retro``,
verifies every mission transition + Duke defeat + Staff Credits + THE END, and
writes MP4 + JSON manifest + compressed ``.npz`` tape.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from retro_harness.env import make_env
from retro_harness.segment_runner import configure_headless, save_rgb_png
from retro_harness.video import FrameVideoWriter
from super_double_dragon.paths import GAME, GAME_DIR, RECORDINGS_DIR
from super_double_dragon.ram import (
    ADDR_CREDITS,
    ADDR_LIVES,
    ADDR_PLAYER_PAGE,
    ADDR_SCENE_LOCK,
    ADDR_STAGE,
    OFF_HP,
)
from super_double_dragon.scripts.solve_full_game import CKPT_DIR, SEGMENTS

OUT_DIR = RECORDINGS_DIR / "full_game_clean"
CREDITS_IDLE_FRAMES = 6000


def load_stitched_tape(ckpt_dir: Path = CKPT_DIR, *, credits_frames: int = CREDITS_IDLE_FRAMES) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Load and concatenate all checkpoint action tapes plus credits tail."""
    names = ["00_boot"] + [seg[0] for seg in SEGMENTS]
    parts: list[np.ndarray] = []
    manifest_segments: list[dict[str, Any]] = []
    offset = 0
    for name in names:
        npz = ckpt_dir / f"{name}.npz"
        if not npz.exists():
            raise FileNotFoundError(f"Missing checkpoint tape: {npz}")
        arr = np.load(npz)["actions"].astype(np.int8, copy=False)
        if arr.ndim != 2 or arr.shape[1] != 12:
            raise ValueError(f"Bad action tape shape {arr.shape} in {npz}")
        parts.append(arr)
        manifest_segments.append(
            {"name": name, "start_frame": offset, "frames": int(len(arr))}
        )
        offset += len(arr)
    if credits_frames > 0:
        tail = np.zeros((credits_frames, 12), dtype=np.int8)
        parts.append(tail)
        manifest_segments.append(
            {"name": "18_credits_roll", "start_frame": offset, "frames": int(credits_frames)}
        )
    return np.concatenate(parts, axis=0), manifest_segments


def verify_and_record(
    *,
    ckpt_dir: Path = CKPT_DIR,
    out_dir: Path = OUT_DIR,
    credits_frames: int = CREDITS_IDLE_FRAMES,
    record_video: bool = True,
    scale: int = 2,
    crf: int = 20,
    preset: str = "fast",
) -> dict[str, Any]:
    """Replay stitched tape from cold power-on in stable-retro and record MP4."""
    configure_headless()
    out_dir.mkdir(parents=True, exist_ok=True)
    shots_dir = out_dir / "screenshots"
    shots_dir.mkdir(parents=True, exist_ok=True)

    actions, seg_list = load_stitched_tape(ckpt_dir, credits_frames=credits_frames)
    tape_sha256 = hashlib.sha256(actions.tobytes()).hexdigest()
    npz_path = out_dir / "super_double_dragon_clean_full_run.npz"
    mp4_path = out_dir / "super_double_dragon_clean_full_run.mp4"
    json_path = out_dir / "super_double_dragon_clean_full_run.json"
    np.savez_compressed(npz_path, actions=actions)

    env = make_env(GAME, "NONE", GAME_DIR, render_mode="rgb_array")
    t0 = time.monotonic()
    transitions: list[dict[str, Any]] = []
    seen_stages: set[int] = set()
    credits_started_frame: int | None = None
    the_end_frame: int | None = None
    screenshots_saved: list[str] = []

    mission_starts = {
        0x10: "mission1_start.png",
        0x14: "mission2_start.png",
        0x17: "mission3_start.png",
        0x1C: "mission4_start.png",
        0x1D: "mission5_start.png",
        0x1F: "mission6_start.png",
        0x20: "mission7_start.png",
    }
    captured_missions: set[int] = set()
    captured_credits_staff = False
    captured_the_end = False

    try:
        obs, _ = env.reset()
        h, w_px = obs.shape[:2]
        audio_rate = int(env.em.get_audio_rate()) if hasattr(env.em, "get_audio_rate") else None

        writer: FrameVideoWriter | None = None
        if record_video:
            writer = FrameVideoWriter(
                mp4_path,
                width=w_px,
                height=h,
                fps=60,
                scale=scale,
                crf=crf,
                preset=preset,
                audio_rate=audio_rate,
            )

        last_stage = -1
        total = len(actions)
        try:
            for i in range(total):
                obs, _, _, _, _ = env.step(actions[i])
                if writer is not None:
                    pcm = env.em.get_audio() if audio_rate else None
                    writer.write(obs, audio=pcm)

                wram = env.data.memory.blocks[0x7E0000]
                stage = int(wram[ADDR_STAGE])
                sl = int(wram[ADDR_SCENE_LOCK])
                pp = int(wram[ADDR_PLAYER_PAGE])
                lv = int(wram[ADDR_LIVES])
                cr = int(wram[ADDR_CREDITS])

                if stage != last_stage:
                    hp = int(wram[(pp << 8) + OFF_HP]) if 2 <= pp < 0x18 else 0
                    ev = {
                        "frame": i + 1,
                        "stage": stage,
                        "stage_hex": f"0x{stage:02x}",
                        "hp": hp,
                        "lives": lv,
                        "credits": cr,
                        "scene_lock": sl,
                    }
                    transitions.append(ev)
                    seen_stages.add(stage)
                    print(
                        f"[replay] f={i+1:6d}/{total} stage={stage:#04x} "
                        f"hp={hp:2d} lv={lv} cr={cr} sl={sl} "
                        f"dt={time.monotonic()-t0:.1f}s",
                        flush=True,
                    )
                    if stage == 0x07 and credits_started_frame is None:
                        credits_started_frame = i + 1
                    last_stage = stage

                # Save clean gameplay screenshot 180 frames into each mission
                if stage in mission_starts and stage not in captured_missions and 2 <= pp < 0x18 and wram[pp << 8] == 3:
                    fname = mission_starts[stage]
                    save_rgb_png(obs, shots_dir / fname)
                    screenshots_saved.append(fname)
                    captured_missions.add(stage)

                if credits_started_frame is not None:
                    since_cred = (i + 1) - credits_started_frame
                    if not captured_credits_staff and since_cred == 1600:
                        save_rgb_png(obs, shots_dir / "credits_staff.png")
                        screenshots_saved.append("credits_staff.png")
                        captured_credits_staff = True
                    if stage == 0x07 and sl == 255 and the_end_frame is None:
                        the_end_frame = i + 1
                        print(f"[replay] THE END latched at frame {the_end_frame}!", flush=True)
                    if the_end_frame is not None and not captured_the_end and (i + 1) - the_end_frame >= 60:
                        save_rgb_png(obs, shots_dir / "credits_the_end.png")
                        screenshots_saved.append("credits_the_end.png")
                        captured_the_end = True

                if (i + 1) % 30000 == 0:
                    fps_now = (i + 1) / max(1e-6, time.monotonic() - t0)
                    print(
                        f"[replay] progress {i+1:6d}/{total} ({100*(i+1)/total:5.1f}%) "
                        f"stage={stage:#04x} speed={fps_now:.0f} FPS",
                        flush=True,
                    )
        finally:
            if writer is not None:
                writer.close()

        elapsed_s = time.monotonic() - t0
        required_areas = {
            0x10, 0x11, 0x12, 0x13,
            0x14, 0x15, 0x16,
            0x17, 0x18, 0x19, 0x1A, 0x1B,
            0x1C,
            0x1D, 0x1E,
            0x1F,
            0x20,
            0x07,
        }
        missing_areas = sorted(required_areas - seen_stages)
        verified_m8 = (
            not missing_areas
            and credits_started_frame is not None
            and the_end_frame is not None
            and (not record_video or (mp4_path.exists() and mp4_path.stat().st_size > 0))
        )

        meta: dict[str, Any] = {
            "game": "super_double_dragon",
            "title": "Super Double Dragon",
            "integration": GAME,
            "intervention_class": "clean",
            "start_contract": "power_on",
            "completion_contract": "full_credits",
            "verified": verified_m8,
            "power_on": True,
            "state_loads": 0,
            "ram_writes": 0,
            "dev_heals": 0,
            "frames": int(total),
            "gameplay_clear_frame": credits_started_frame,
            "the_end_frame": the_end_frame,
            "duration_s": round(total / 60.0, 2),
            "replay_elapsed_s": round(elapsed_s, 1),
            "tape_sha256": tape_sha256,
            "tape_npz": str(npz_path.relative_to(GAME_DIR)),
            "video": str(mp4_path.relative_to(GAME_DIR)) if record_video else None,
            "video_bytes": int(mp4_path.stat().st_size) if (record_video and mp4_path.exists()) else 0,
            "missing_areas": [f"0x{a:02x}" for a in missing_areas],
            "screenshots": screenshots_saved,
            "segments": seg_list,
            "transitions": transitions,
        }
        json_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        print(
            f"[replay] DONE verified_m8={verified_m8} frames={total} "
            f"credits_frame={credits_started_frame} the_end_frame={the_end_frame} "
            f"missing={meta['missing_areas']} video_mb={meta['video_bytes']/1e6:.1f}MB "
            f"elapsed={elapsed_s:.1f}s",
            flush=True,
        )
        return meta
    finally:
        env.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--credits-frames", type=int, default=CREDITS_IDLE_FRAMES)
    args = parser.parse_args()
    meta = verify_and_record(
        record_video=not args.no_video,
        credits_frames=args.credits_frames,
    )
    return 0 if meta["verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
