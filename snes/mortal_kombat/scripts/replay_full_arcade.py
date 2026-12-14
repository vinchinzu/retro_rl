#!/usr/bin/env python3
"""Replay and record the full Clean cold power-on Mortal Kombat (SNES) arcade clear.

Replays a single pure controller-input tape from cold power-on (``retro.State.NONE``,
0 state loads, 0 RAM writes) through Matches 1–7, Endurance 1, Endurance 2,
Endurance 3, Goro, Shang Tsung, Liu Kang's ending, and the full credits roll,
encoding an MP4 with native audio, a JSON verification manifest, and a compressed
``.npz`` tape under ``snes/mortal_kombat/recordings/``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

_ROOT = Path(__file__).resolve().parents[3]
for _p in (_ROOT, _ROOT / "snes"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from mortal_kombat.paths import GAME_DIR, GAME_ID  # noqa: E402
from mortal_kombat.ram import (  # noqa: E402
    ADDR_CONTINUE_TIMER,
    ADDR_P1_X,
    ADDR_P2_X,
    LIU_KANG_ID,
    MAX_HEALTH,
    char_name,
    parse_ram,
)
from mortal_kombat.scripts.replay_natural_fight7 import (  # noqa: E402
    NATURAL_THROUGH_FIGHT7_FRAMES,
    NATURAL_THROUGH_FIGHT7_RLE,
)
from retro_harness.env import make_env, reset_obs  # noqa: E402
from retro_harness.video import FrameVideoWriter  # noqa: E402

RECORDINGS_DIR = GAME_DIR / "recordings"
DEFAULT_MP4 = RECORDINGS_DIR / "mortal_kombat_full_arcade_clean.mp4"
DEFAULT_JSON = RECORDINGS_DIR / "mortal_kombat_full_arcade_clean.json"
DEFAULT_NPZ = RECORDINGS_DIR / "mortal_kombat_full_arcade_clean.npz"
DEFAULT_TAIL_NPY = GAME_DIR / "scratch" / "arcade_tail" / "tail_masks.npy"
DEFAULT_ENDING_FRAMES = 8500  # Covers Shang Tsung defeat + Liu Kang ending + full credits to fade-out


def rle_to_masks(rle: tuple[tuple[int, int], ...]) -> np.ndarray:
    masks: list[int] = []
    for mask, count in rle:
        masks.extend([mask] * count)
    return np.asarray(masks, dtype=np.uint16)


def masks_to_actions(masks: np.ndarray) -> np.ndarray:
    arr = np.asarray(masks, dtype=np.uint16).reshape(-1)
    return ((arr[:, None] >> np.arange(12, dtype=np.uint16)[None, :]) & 1).astype(np.int8)


def build_full_actions(
    *,
    from_npz: Path | None = None,
    tail_npy: Path = DEFAULT_TAIL_NPY,
    ending_frames: int = DEFAULT_ENDING_FRAMES,
) -> np.ndarray:
    if from_npz is not None:
        data = np.load(from_npz)
        return np.asarray(data["actions"], dtype=np.int8)
    prefix = rle_to_masks(NATURAL_THROUGH_FIGHT7_RLE)
    assert len(prefix) == NATURAL_THROUGH_FIGHT7_FRAMES
    tail = np.load(tail_npy).astype(np.uint16)
    ending = np.zeros(int(ending_frames), dtype=np.uint16)
    full_masks = np.concatenate([prefix, tail, ending])
    return masks_to_actions(full_masks)


def replay_and_verify(
    actions: np.ndarray,
    *,
    out_mp4: Path | None,
    out_json: Path | None,
    out_npz: Path | None,
    save_keyframes_dir: Path | None = None,
    fps: float = 60.0,
    scale: int = 2,
    audio: bool = True,
) -> dict[str, Any]:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

    t0 = time.monotonic()
    env = make_env(GAME_ID, "NONE", GAME_DIR, render_mode="rgb_array")
    obs = reset_obs(env)
    if isinstance(obs, tuple):
        obs = obs[0]
    h, w = obs.shape[:2]
    audio_rate = int(env.unwrapped.em.get_audio_rate()) if audio and hasattr(env.unwrapped.em, "get_audio_rate") else 0

    arr = np.asarray(actions, dtype=np.int8)
    n_frames = len(arr)

    ko_events: list[dict[str, Any]] = []
    match_transitions: list[dict[str, Any]] = []
    continue_frames = 0
    prev_hp: tuple[int, int] | None = None
    prev_match: int | None = None
    fight_active = False
    shang_ko_frames: list[int] = []
    ram_digest = hashlib.sha256()

    if save_keyframes_dir is not None:
        save_keyframes_dir.mkdir(parents=True, exist_ok=True)
    if out_mp4 is not None:
        out_mp4.parent.mkdir(parents=True, exist_ok=True)

    # Key frames to dump for visual verification
    keyframe_targets = {
        42370: "e1_kano_start.png",
        42900: "e1_opp2_tagin.png",
        47620: "e2_subzero_start.png",
        48250: "e2_opp2_tagin.png",
        52250: "e3_raiden_start.png",
        52800: "e3_opp2_tagin.png",
        56100: "goro_start.png",
        58494: "goro_ko2.png",
        60660: "shang_start.png",
        62375: "shang_ko2.png",
        63875: "defeated_shang_tsung.png",
        65375: "liu_kang_ending.png",
        67175: "credits_team.png",
        70475: "credits_cast.png",
    }

    writer_ctx = (
        FrameVideoWriter(
            out_mp4,
            width=w,
            height=h,
            fps=fps,
            scale=scale,
            audio_rate=audio_rate if (audio and audio_rate > 0) else None,
            footer=True,
        )
        if out_mp4 is not None
        else None
    )

    try:
        writer = writer_ctx.__enter__() if writer_ctx is not None else None
        for i in range(n_frames):
            ram = env.unwrapped.get_ram()
            snap = parse_ram(ram)

            if snap.continue_timer > 0:
                continue_frames += 1

            if prev_match is None or snap.match_counter != prev_match:
                match_transitions.append(
                    {
                        "frame": i,
                        "match_counter": int(snap.match_counter),
                        "p1_char": int(snap.p1_character),
                        "p2_char": int(snap.p2_character),
                        "p2_name": char_name(snap.p2_character),
                    }
                )
                prev_match = snap.match_counter
                fight_active = False
                prev_hp = None

            hp = (snap.p1_health, snap.p2_health)
            if snap.p1_character == LIU_KANG_ID and snap.timer > 50 and hp[0] > 0 and hp[1] > 0:
                fight_active = True

            if fight_active and prev_hp is not None:
                if prev_hp[1] > 0 and hp[1] == 0 and hp[0] > 0:
                    ev = {
                        "frame": i,
                        "ko_index": len(ko_events) + 1,
                        "match_counter": int(snap.match_counter),
                        "p2_char": int(snap.p2_character),
                        "p2_name": char_name(snap.p2_character),
                        "winner": "P1",
                        "p1_hp": int(hp[0]),
                        "p2_hp": int(hp[1]),
                        "flawless": bool(hp[0] == MAX_HEALTH),
                        "p1_rounds": int(snap.p1_rounds),
                        "p2_rounds": int(snap.p2_rounds),
                    }
                    ko_events.append(ev)
                    if snap.match_counter == 10 and snap.p2_character == 8:
                        shang_ko_frames.append(i)
                elif prev_hp[0] > 0 and hp[0] == 0 and hp[1] > 0:
                    ev = {
                        "frame": i,
                        "ko_index": len(ko_events) + 1,
                        "match_counter": int(snap.match_counter),
                        "p2_char": int(snap.p2_character),
                        "p2_name": char_name(snap.p2_character),
                        "winner": "P2",
                        "p1_hp": int(hp[0]),
                        "p2_hp": int(hp[1]),
                        "flawless": False,
                        "p1_rounds": int(snap.p1_rounds),
                        "p2_rounds": int(snap.p2_rounds),
                    }
                    ko_events.append(ev)
            prev_hp = hp if fight_active else None

            if i % 60 == 0:
                p1x = int(ram[ADDR_P1_X]) & 0xFF
                p2x = int(ram[ADDR_P2_X]) & 0xFF
                ram_digest.update(
                    bytes(
                        (
                            snap.match_counter,
                            snap.p1_character,
                            snap.p2_character,
                            snap.p1_health,
                            snap.p2_health,
                            snap.timer,
                            snap.p1_rounds,
                            snap.p2_rounds,
                            p1x,
                            p2x,
                        )
                    )
                )

            obs, _, _, _, _ = env.step(arr[i])
            if writer is not None:
                pcm = env.unwrapped.em.get_audio() if audio and audio_rate > 0 else None
                writer.write(obs, audio=pcm, action=arr[i], frame_index=i)

            if save_keyframes_dir is not None and (i + 1) in keyframe_targets:
                from PIL import Image

                Image.fromarray(obs).save(save_keyframes_dir / keyframe_targets[i + 1])

            if (i + 1) % 10000 == 0:
                dt = time.monotonic() - t0
                print(
                    f"  [replay] f={i + 1}/{n_frames} ({(i + 1) / dt:.0f} fps) "
                    f"m={snap.match_counter} p2={char_name(snap.p2_character)} kos={len(ko_events)}",
                    flush=True,
                )

        final_snap = parse_ram(env.unwrapped.get_ram())
    finally:
        if writer_ctx is not None:
            writer_ctx.__exit__(None, None, None)
        env.close()

    if out_npz is not None:
        out_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_npz, actions=arr)

    tape_sha = hashlib.sha256(arr.tobytes()).hexdigest()
    p1_kos = sum(1 for e in ko_events if e["winner"] == "P1")
    p2_kos = sum(1 for e in ko_events if e["winner"] == "P2")
    flawless_kos = sum(1 for e in ko_events if e["winner"] == "P1" and e["flawless"])
    shang_defeated = len(shang_ko_frames) >= 2
    elapsed_s = round(time.monotonic() - t0, 2)

    meta: dict[str, Any] = {
        "game": "mortal_kombat",
        "game_id": GAME_ID,
        "character": "LiuKang",
        "character_id": LIU_KANG_ID,
        "intervention_class": "clean",
        "runtime_class": "bronze",
        "maturity": "M8",
        "start_contract": "power_on",
        "completion_contract": "arcade_ending_and_credits",
        "power_on": True,
        "state_loads": 0,
        "ram_writes": 0,
        "continue_frames": continue_frames,
        "frames": int(n_frames),
        "fps": float(fps),
        "duration_s": round(n_frames / float(fps), 3),
        "shang_tsung_defeated": shang_defeated,
        "shang_tsung_ko_frames": shang_ko_frames,
        "ending_frames_after_final_ko": int(n_frames - shang_ko_frames[-1]) if shang_ko_frames else 0,
        "total_p1_kos": p1_kos,
        "total_p2_kos": p2_kos,
        "flawless_kos": flawless_kos,
        "tape_sha256": tape_sha,
        "ram_digest_60f": ram_digest.hexdigest(),
        "video": str(out_mp4.relative_to(_ROOT)) if out_mp4 is not None else (
            str(DEFAULT_MP4.relative_to(_ROOT)) if DEFAULT_MP4.exists() else None
        ),
        "tape_npz": str(out_npz.relative_to(_ROOT)) if out_npz is not None else (
            str(DEFAULT_NPZ.relative_to(_ROOT)) if DEFAULT_NPZ.exists() else None
        ),
        "verified_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "replay_elapsed_s": elapsed_s,
        "final_ram": {
            "match_counter": int(final_snap.match_counter),
            "game_mode": int(final_snap.game_mode),
            "p1_character": int(final_snap.p1_character),
            "p2_character": int(final_snap.p2_character),
            "screen": final_snap.screen.name,
        },
        "ko_events": ko_events,
        "match_transitions": match_transitions,
    }

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-npz", type=Path, default=None, help="Replay an existing .npz tape instead of stitching scratch")
    parser.add_argument("--tail-npy", type=Path, default=DEFAULT_TAIL_NPY)
    parser.add_argument("--ending-frames", type=int, default=DEFAULT_ENDING_FRAMES)
    parser.add_argument("--mp4", type=Path, default=DEFAULT_MP4)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--npz", type=Path, default=DEFAULT_NPZ)
    parser.add_argument("--keyframes-dir", type=Path, default=GAME_DIR / "scratch" / "verify_frames")
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()

    actions = build_full_actions(
        from_npz=args.from_npz,
        tail_npy=args.tail_npy,
        ending_frames=args.ending_frames,
    )
    print(f"[start] replaying {len(actions)} frames from cold power-on (retro.State.NONE)...", flush=True)
    meta = replay_and_verify(
        actions,
        out_mp4=None if args.no_video else args.mp4,
        out_json=args.manifest,
        out_npz=None if args.from_npz is not None else args.npz,
        save_keyframes_dir=args.keyframes_dir,
    )
    print(
        f"[DONE] shang_defeated={meta['shang_tsung_defeated']} "
        f"frames={meta['frames']} ({meta['duration_s']}s) "
        f"p1_kos={meta['total_p1_kos']} p2_kos={meta['total_p2_kos']} "
        f"flawless={meta['flawless_kos']} continues={meta['continue_frames']} "
        f"shang_kos={meta['shang_tsung_ko_frames']}",
        flush=True,
    )
    if args.mp4 and not args.no_video and args.mp4.exists():
        print(f"  MP4:      {args.mp4} ({args.mp4.stat().st_size / (1024 * 1024):.2f} MiB)", flush=True)
    if args.manifest and args.manifest.exists():
        print(f"  Manifest: {args.manifest}", flush=True)
    if args.npz and args.npz.exists():
        print(f"  Tape NPZ: {args.npz} ({args.npz.stat().st_size / 1024:.1f} KiB)", flush=True)
    return 0 if (meta["shang_tsung_defeated"] and meta["continue_frames"] == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
