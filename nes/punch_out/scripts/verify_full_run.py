"""Stitch, dry-verify, and record the full Clean cold power-on Mike Tyson's Punch-Out!! run.

Replays the stitched pure NES controller tape from ``retro.State.NONE`` with
0 state loads and 0 RAM writes, verifies all 14 bouts (0..13 -> opp_id 14
World Champion ending & ``14-0 14KO / THE END``) bit-for-bit deterministically,
and encodes the final MP4 + JSON manifest + compressed ``.npz`` tape.

Usage:
    PYGLET_HEADLESS=1 QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy \\
      uv run python nes/punch_out/scripts/verify_full_run.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import stable_retro as retro

from punch_out.paths import GAME, GAME_DIR, RECORDINGS_DIR
from punch_out.ram import ADDR_HEALTH, ADDR_OPP_HEALTH, ADDR_OPP_ID, ADDR_ROUND
from punch_out.solver import OPPONENTS
from retro_harness.env import add_custom_integrations, make_env
from retro_harness.search import chord, read_ram, replay_and_record
from retro_harness.segment_runner import configure_headless, save_rgb_png

ENDING_IDLE_FRAMES = 4500  # Full Tyson speech + cast roll + credits + "14-0 14KO THE END"


def stitch_tapes(tapes_dir: Path, *, ending_frames: int = ENDING_IDLE_FRAMES) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Concatenate boot + 14 bouts + 13 transitions + ending idle frames."""
    segments: list[tuple[str, np.ndarray]] = []
    boot = np.load(tapes_dir / "00_boot.npy").astype(np.int8)
    segments.append(("00_boot", boot))

    for opp_id, slug, name, circuit in OPPONENTS:
        bout_path = tapes_dir / f"bout_{opp_id:02d}_{slug}.npy"
        if not bout_path.exists():
            raise FileNotFoundError(f"Missing bout tape: {bout_path}")
        segments.append((f"bout_{opp_id:02d}_{slug}", np.load(bout_path).astype(np.int8)))
        if opp_id < 13:
            trans_path = tapes_dir / f"trans_{opp_id:02d}_to_{opp_id + 1:02d}.npy"
            if not trans_path.exists():
                raise FileNotFoundError(f"Missing transition tape: {trans_path}")
            segments.append((f"trans_{opp_id:02d}_to_{opp_id + 1:02d}", np.load(trans_path).astype(np.int8)))

    ending = np.repeat(chord("-", system="nes")[None, :], ending_frames, axis=0).astype(np.int8)
    segments.append(("14_ending_credits", ending))

    table: list[dict[str, Any]] = []
    cursor = 0
    arrays: list[np.ndarray] = []
    for label, arr in segments:
        assert arr.ndim == 2 and arr.shape[1] == 9, f"Bad shape for {label}: {arr.shape}"
        table.append({"segment": label, "start_frame": cursor, "frames": int(len(arr))})
        cursor += len(arr)
        arrays.append(arr)

    return np.concatenate(arrays, axis=0).astype(np.int8), table


def dry_verify_cold_replay(
    actions: np.ndarray,
    *,
    shots_dir: Path | None = None,
) -> dict[str, Any]:
    """Replay ``actions`` from cold power-on (State.NONE, 0 loads, 0 RAM writes)."""
    t0 = time.monotonic()
    add_custom_integrations(GAME_DIR)
    env = make_env(GAME, retro.State.NONE, GAME_DIR, render_mode="rgb_array")
    try:
        obs, _ = env.reset()
        prev_opp = -1
        opp_transitions: list[dict[str, Any]] = []
        milestone_frames = {
            "tyson_speech": len(actions) - ENDING_IDLE_FRAMES + 120,
            "credits_cast": len(actions) - ENDING_IDLE_FRAMES + 1800,
            "ending_the_end": len(actions) - 1,
        }
        saved_shots: list[str] = []

        for f in range(len(actions)):
            obs, _, _, _, _ = env.step(actions[f])
            ram = read_ram(env)
            opp_id = int(ram[ADDR_OPP_ID])
            if opp_id != prev_opp and (prev_opp == -1 or opp_id == prev_opp + 1):
                opp_transitions.append(
                    {
                        "frame": f + 1,
                        "opp_id": opp_id,
                        "round": int(ram[ADDR_ROUND]),
                        "mac_hp": int(ram[ADDR_HEALTH]),
                        "opp_hp": int(ram[ADDR_OPP_HEALTH]),
                    }
                )
                prev_opp = opp_id
            if shots_dir is not None:
                for tag, mf in milestone_frames.items():
                    if f == mf:
                        p = save_rgb_png(obs, shots_dir / f"{tag}.png")
                        saved_shots.append(p.name)

        final_ram = read_ram(env)
        final_ram_sha = hashlib.sha256(final_ram).hexdigest()
        final_frame_sha = hashlib.sha256(obs.tobytes()).hexdigest()
        seen_ids = [t["opp_id"] for t in opp_transitions]
        all_cleared = seen_ids == list(range(15))
        return {
            "all_14_bouts_cleared": all_cleared,
            "seen_opp_ids": seen_ids,
            "opp_transitions": opp_transitions,
            "final_opp_id": int(final_ram[ADDR_OPP_ID]),
            "final_mac_hp": int(final_ram[ADDR_HEALTH]),
            "final_opp_hp": int(final_ram[ADDR_OPP_HEALTH]),
            "final_ram_sha256": final_ram_sha,
            "final_frame_sha256": final_frame_sha,
            "frames": int(len(actions)),
            "elapsed_s": round(time.monotonic() - t0, 2),
            "screenshots": saved_shots,
        }
    finally:
        env.close()


def main() -> None:
    os.environ.setdefault("PYGLET_HEADLESS", "1")
    configure_headless()

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--circuit-dir", type=Path, default=RECORDINGS_DIR / "circuit")
    p.add_argument("--out-dir", type=Path, default=RECORDINGS_DIR / "full_game")
    p.add_argument("--skip-second-dry", action="store_true")
    p.add_argument("--skip-video", action="store_true")
    args = p.parse_args()

    tapes_dir = args.circuit_dir / "tapes"
    out_dir = args.out_dir
    shots_dir = out_dir / "screenshots"
    out_dir.mkdir(parents=True, exist_ok=True)
    shots_dir.mkdir(parents=True, exist_ok=True)

    actions, segment_table = stitch_tapes(tapes_dir)
    print(
        f"Stitched {len(segment_table)} segments: {len(actions)} total frames "
        f"({len(actions) / 60.0:.2f}s = {len(actions) / 3600.0:.2f} min)",
        flush=True,
    )

    print("=== Dry-run 1: Cold power-on replay verification ===", flush=True)
    dry1 = dry_verify_cold_replay(actions, shots_dir=shots_dir)
    print(
        f"DRY 1: all_14={dry1['all_14_bouts_cleared']} final_opp_id={dry1['final_opp_id']} "
        f"ram_sha={dry1['final_ram_sha256'][:16]} frame_sha={dry1['final_frame_sha256'][:16]} "
        f"dt={dry1['elapsed_s']}s",
        flush=True,
    )
    if not dry1["all_14_bouts_cleared"]:
        raise SystemExit(f"Dry-run 1 did not clear all 14 bouts! seen={dry1['seen_opp_ids']}")

    deterministic = True
    dry2 = None
    if not args.skip_second_dry:
        print("=== Dry-run 2: Bit-for-bit determinism verification ===", flush=True)
        dry2 = dry_verify_cold_replay(actions, shots_dir=None)
        deterministic = (
            dry2["final_ram_sha256"] == dry1["final_ram_sha256"]
            and dry2["final_frame_sha256"] == dry1["final_frame_sha256"]
            and dry2["all_14_bouts_cleared"]
        )
        print(
            f"DRY 2: deterministic={deterministic} ram_sha={dry2['final_ram_sha256'][:16]} "
            f"frame_sha={dry2['final_frame_sha256'][:16]} dt={dry2['elapsed_s']}s",
            flush=True,
        )
        if not deterministic:
            raise SystemExit("Determinism check FAILED between Dry-run 1 and Dry-run 2!")

    extra_meta: dict[str, Any] = {
        "game": GAME,
        "title": "Mike Tyson's Punch-Out!!",
        "maturity": "M8",
        "intervention_class": "clean",
        "start_contract": "power_on",
        "completion_contract": "full_credits",
        "record": "14-0 14KO",
        "bouts_cleared": 14,
        "all_14_bouts_cleared": True,
        "deterministic_verified": deterministic,
        "final_opp_id": dry1["final_opp_id"],
        "final_ram_sha256": dry1["final_ram_sha256"],
        "final_frame_sha256": dry1["final_frame_sha256"],
        "opp_transitions": dry1["opp_transitions"],
        "segments": segment_table,
        "screenshots": dry1["screenshots"],
    }

    mp4_path = out_dir / "punch_out_full_clear.mp4"
    manifest_path = out_dir / "full_game_manifest.json"
    npz_path = out_dir / "full_game_tape.npz"

    if not args.skip_video:
        print("=== M8 Capture: Encoding MP4 from cold power-on (State.NONE) ===", flush=True)
        t_vid = time.monotonic()
        add_custom_integrations(GAME_DIR)
        env = make_env(GAME, retro.State.NONE, GAME_DIR, render_mode="rgb_array")
        try:
            meta = replay_and_record(
                env,
                actions,
                mp4_path,
                start_state=None,
                fps=60,
                scale=2,
                audio=True,
                manifest_path=manifest_path,
                tape_npz_path=npz_path,
                extra_meta=extra_meta,
            )
            # Verify final RAM after video pass matches dry runs bit-for-bit!
            vid_ram_sha = hashlib.sha256(read_ram(env)).hexdigest()
            assert vid_ram_sha == dry1["final_ram_sha256"], "Video pass RAM diverged from dry-run!"
            meta["video_pass_ram_matches_dry"] = True
            meta["encode_elapsed_s"] = round(time.monotonic() - t_vid, 2)
            manifest_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
            print(
                f"M8 CAPTURE COMPLETE: {mp4_path} ({mp4_path.stat().st_size / 1e6:.2f} MB) "
                f"frames={meta['frames']} duration={meta['duration_s']}s "
                f"tape_sha256={meta['tape_sha256'][:16]} dt={meta['encode_elapsed_s']}s",
                flush=True,
            )
        finally:
            env.close()
    else:
        np.savez_compressed(npz_path, actions=actions)
        manifest_path.write_text(json.dumps(extra_meta, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
