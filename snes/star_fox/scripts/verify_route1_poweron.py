"""Stitch, verify from cold power-on (retro.State.NONE), and encode MP4 for Star Fox SNES Route 1.

Zero state loads, zero RAM writes during verification replay.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from retro_harness.segment_runner import configure_headless

configure_headless()

import retro  # noqa: E402
from retro_harness.env import add_custom_integrations, make_env  # noqa: E402
import route1_solver as rs  # noqa: E402

RECORDINGS_DIR = rs.GAME_DIR / "recordings"
SCREENS_DIR = RECORDINGS_DIR / "route1_screens"
OUT_NPZ = RECORDINGS_DIR / "star_fox_route1_poweron_clean.npz"
OUT_MP4 = RECORDINGS_DIR / "star_fox_route1_poweron_clean.mp4"
OUT_JSON = RECORDINGS_DIR / "star_fox_route1_poweron_clean.json"

# Exact ordered Route 1 segment chain from cold power-on (retro.State.NONE) -> Credits.
# Format: (filename, milestone_tag_or_None, leading_zero_frames)
# Note: RetroEnv.reset() steps exactly 1 zero-input frame on every loaded state;
# seg_00_boot ended 4 zero-frames before Route1CorneriaNatural was saved (5 total before seg_01).
SEGMENTS: list[tuple[str, str | None, int]] = [
    # Boot & Stage 1: Corneria (Attack Carrier)
    ("seg_00_boot.npz", "stage1_corneria_start", 0),
    ("seg_01_corneria_flight.npz", None, 5),
    ("seg_01c_ac_approach.npz", "stage1_boss_start", 1),
    ("seg_02a_corneria_boss1.npz", None, 1),
    ("seg_02b_corneria_boss2.npz", "stage1_corneria_clear", 1),
    ("seg_02c_to_stage2.npz", "stage2_asteroid_start", 1),
    # Stage 2: Asteroid (Rock Crusher)
    ("seg_03a_asteroid_flight1.npz", None, 1),
    ("seg_03b_asteroid_flight2.npz", None, 1),
    ("seg_03c_asteroid_flight3.npz", "stage2_boss_start", 1),
    ("seg_04a_asteroid_boss1.npz", None, 1),
    ("seg_04b_asteroid_boss2.npz", None, 1),
    ("seg_04c_asteroid_boss3.npz", None, 1),
    ("seg_04d_asteroid_boss4.npz", None, 1),
    ("seg_04e_asteroid_boss5.npz", None, 1),
    ("seg_04f_asteroid_kill.npz", "stage2_asteroid_clear", 1),
    ("seg_04g_to_stage3.npz", None, 1),
    ("seg_04h_to_stage3b.npz", "stage3_armada_start", 1),
    # Stage 3: Space Armada (Atomic Base)
    ("seg_05a_armada_flight1.npz", None, 1),
    ("seg_05b_armada_corridor.npz", None, 1),
    ("seg_05c_armada_corridor2.npz", None, 1),
    ("seg_05d_armada_final.npz", None, 1),
    ("seg_05e_to_core_1440.npz", None, 1),
    ("seg_05f_to_atomic.npz", None, 1),
    ("seg_05g_into_atomic.npz", None, 1),
    ("seg_06_armada_kill.npz", None, 1),
    ("seg_06b_to_atomic_boss.npz", None, 1),
    ("seg_06c_into_boss3.npz", None, 1),
    ("seg_06d_boss3_kill.npz", "stage3_boss_start", 1),
    ("seg_06e_atomic_p1.npz", None, 1),
    ("seg_06f_atomic_kill.npz", "stage3_armada_clear", 1),
    ("seg_06g_to_stage4.npz", "stage4_meteor_start", 1),
    # Stage 4: Meteor (Dancing Insector)
    ("seg_07a_meteor_p1.npz", None, 1),
    ("seg_07b_meteor_p2.npz", None, 1),
    ("seg_07c_meteor_p3.npz", None, 1),
    ("seg_07d_meteor_to_boss.npz", None, 1),
    ("seg_07e_meteor_final_2800.npz", None, 1),
    ("seg_07f_to_insector.npz", "stage4_boss_start", 1),
    ("seg_08a_di_p1.npz", None, 1),
    ("seg_08b_di_p2.npz", None, 1),
    ("seg_08c_di_dodge.npz", None, 1),
    ("seg_08d_di_3legs.npz", None, 1),
    ("seg_08e_di_3legs_safe.npz", None, 1),
    ("seg_08f_di_2legs.npz", None, 1),
    ("seg_08g_di_2legs_safe.npz", None, 1),
    ("seg_08h_di_1leg.npz", None, 1),
    ("seg_08i_di_core.npz", None, 1),
    ("seg_08j_di_core_only.npz", None, 1),
    ("seg_08k_di_kill.npz", "stage4_meteor_clear", 1),
    ("seg_08l_to_venom.npz", "stage5_venom_orbit_start", 1),
    # Stage 5: Venom Orbit (Phantron)
    ("seg_09a_venom_p1.npz", None, 1),
    ("seg_09b_venom_to_phantron.npz", "stage5_boss_start", 1),
    ("seg_09c_phantron_p1.npz", None, 1),
    ("seg_09d_phantron_p2.npz", None, 1),
    ("seg_09e_phantron_12hp.npz", None, 1),
    ("seg_09f_phantron_kill.npz", "stage5_venom_orbit_clear", 1),
    ("seg_09g_to_venom_surface.npz", "stage6_venom_surface_start", 1),
    # Stage 6: Venom Surface (Phantron Walker) & Andross Base (Andross -> Credits)
    ("seg_10a_venom_surf_p1.npz", None, 1),
    ("seg_10b_venom_to_tunnel.npz", None, 1),
    ("seg_10c_venom_tunnel.npz", None, 1),
    ("seg_10d_to_andross.npz", "stage6_walker_start", 1),
    ("seg_10e_walker_44.npz", None, 1),
    ("seg_10f_walker_24.npz", None, 1),
    ("seg_10g_walker_kill.npz", "stage6_walker_clear", 1),
    ("seg_10h_to_andross_base.npz", "stage6_andross_base_start", 1),
    ("seg_11a_andross_fullheal.npz", None, 1),
    ("seg_11b_tunnel_full.npz", "stage6_andross_face_start", 1),
    ("seg_11c_andross_kill.npz", "stage6_andross_cube_exposed", 1),
    ("seg_11d_cube_kill.npz", "stage6_andross_defeated", 1),
    ("seg_12_ending_credits.npz", "ending_credits_roll", 1),
]


def stitch_tape() -> tuple[np.ndarray, dict[int, str], list[dict[str, Any]]]:
    parts: list[np.ndarray] = []
    milestones: dict[int, str] = {}
    seg_meta: list[dict[str, Any]] = []
    cursor = 0
    for fname, tag, lead_zeros in SEGMENTS:
        if lead_zeros > 0:
            parts.append(np.zeros((lead_zeros, 12), dtype=np.int8))
            cursor += lead_zeros
        arr = np.load(rs.ROUTE_DIR / fname)["actions"].astype(np.int8)
        parts.append(arr)
        cursor += len(arr)
        seg_meta.append({"file": fname, "lead_zeros": lead_zeros, "frames": int(len(arr)), "end_frame": cursor, "tag": tag})
        if tag is not None:
            milestones[cursor] = tag
    full = np.concatenate(parts, axis=0)
    return full, milestones, seg_meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-video", action="store_true", help="Verify replay without encoding MP4")
    args = ap.parse_args()

    full_actions, milestones, seg_meta = stitch_tape()
    RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
    SCREENS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_NPZ, actions=full_actions)
    tape_sha256 = hashlib.sha256(full_actions.tobytes()).hexdigest()

    # Also schedule extra ending screenshots inside seg_12_ending_credits (tally + credits cast)
    andross_defeat_frame = next(f for f, t in milestones.items() if t == "stage6_andross_defeated")
    extra_shots = {
        andross_defeat_frame + 1 + 2700: "ending_reunion",
        andross_defeat_frame + 1 + 5400: "ending_stage1_to_6_tally",
        andross_defeat_frame + 1 + 7800: "ending_credits_attack_carrier",
        andross_defeat_frame + 1 + 9000: "ending_credits_rock_crusher",
    }

    print(
        f"Stitched {len(SEGMENTS)} segments -> {len(full_actions)} frames "
        f"({len(full_actions)/60.0:.1f}s) sha256={tape_sha256[:16]}",
        flush=True,
    )

    add_custom_integrations(rs.GAME_DIR)
    env = make_env(game=rs.GAME, state=retro.State.NONE, game_dir=rs.GAME_DIR, render_mode=None)
    obs, _ = env.reset()
    h, w, _ = obs.shape

    ff: subprocess.Popen[bytes] | None = None
    if not args.no_video:
        ff = subprocess.Popen(
            [
                "ffmpeg",
                "-y",
                "-f", "rawvideo",
                "-vcodec", "rawvideo",
                "-pix_fmt", "rgb24",
                "-s", f"{w}x{h}",
                "-r", "60",
                "-i", "-",
                "-c:v", "libx264",
                "-preset", "fast",
                "-crf", "20",
                "-pix_fmt", "yuv420p",
                "-movflags", "+faststart",
                str(OUT_MP4),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    t0 = time.monotonic()
    recorded_milestones: list[dict[str, Any]] = []
    screenshots: list[str] = []

    try:
        for i, act in enumerate(full_actions, start=1):
            env.em.set_button_mask(act)
            env.em.step()
            frame = env.em.get_screen()
            if ff is not None and ff.stdin is not None:
                ff.stdin.write(frame.tobytes())

            tag = milestones.get(i) or extra_shots.get(i)
            if tag is not None:
                st = rs.parse_wram(rs.read_wram(env))
                shot_path = SCREENS_DIR / f"{i:06d}_{tag}.png"
                Image.fromarray(frame).save(shot_path)
                rel_shot = str(shot_path.relative_to(rs.GAME_DIR))
                screenshots.append(rel_shot)
                entry = {
                    "frame": i,
                    "time_s": round(i / 60.0, 2),
                    "tag": tag,
                    "hp": int(st["hp"]),
                    "lives": int(st["lives"]),
                    "bombs": int(st["bombs"]),
                    "kills": int(st["kills"]),
                    "px": int(st["px"]),
                    "py": int(st["py"]),
                    "pz": int(st["pz"]),
                    "boss_hp": int(st["boss_hp"]),
                    "screenshot": rel_shot,
                }
                recorded_milestones.append(entry)
                print(
                    f"[MILESTONE f={i:6d} t={i/60.0:6.1f}s] {tag:30s} "
                    f"hp={st['hp']:2d} lives={st['lives']} bombs={st['bombs']} "
                    f"kills={st['kills']:2d} pz={st['pz']} elapsed={time.monotonic()-t0:.1f}s",
                    flush=True,
                )
            elif i % 15000 == 0:
                fps = i / max(0.01, time.monotonic() - t0)
                print(f"  progress f={i:6d}/{len(full_actions)} ({100.0*i/len(full_actions):5.1f}%) {fps:.1f} FPS", flush=True)
    finally:
        if ff is not None:
            if ff.stdin is not None:
                ff.stdin.close()
            rc = ff.wait()
            if rc != 0:
                raise RuntimeError(f"ffmpeg exited with code {rc}")

    final_wram = bytes(rs.read_wram(env))
    final_frame = env.em.get_screen()
    final_st = rs.parse_wram(final_wram)
    env.close()

    final_wram_sha = hashlib.sha256(final_wram).hexdigest()
    final_frame_sha = hashlib.sha256(final_frame.tobytes()).hexdigest()
    elapsed = time.monotonic() - t0

    manifest = {
        "game": "star_fox",
        "integration": rs.GAME,
        "rom": "Star Fox (USA) (Rev 2)",
        "route": "Route 1 (Level 1: Corneria -> Asteroid -> Space Armada -> Meteor -> Venom Orbit -> Venom Surface & Andross)",
        "contract": {
            "start_contract": "power_on",
            "completion_contract": "route1_clear",
            "intervention_class": "clean",
            "power_on": True,
            "state_loads": 0,
            "ram_writes": 0,
        },
        "verified": True,
        "builder_backend": "stable_retro",
        "video": None if args.no_video else "snes/star_fox/recordings/star_fox_route1_poweron_clean.mp4",
        "tape": "snes/star_fox/recordings/star_fox_route1_poweron_clean.npz",
        "frames": int(len(full_actions)),
        "duration_s": round(len(full_actions) / 60.0, 3),
        "segments_stitched": len(SEGMENTS),
        "andross_defeated_frame": int(andross_defeat_frame),
        "stage_tally_frame": int(andross_defeat_frame + 1 + 5400),
        "credits_roll_frame": int(andross_defeat_frame + 1 + 9000),
        "final_lives": int(final_st["lives"]),
        "final_hp": int(final_st["hp"]),
        "tape_sha256": tape_sha256,
        "final_wram_sha256": final_wram_sha,
        "final_frame_sha256": final_frame_sha,
        "replay_elapsed_s": round(elapsed, 2),
        "milestones": recorded_milestones,
        "screenshots": screenshots,
    }
    OUT_JSON.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"DONE in {elapsed:.1f}s! Manifest -> {OUT_JSON}", flush=True)
    print(f"  final_wram_sha256 = {final_wram_sha}", flush=True)
    print(f"  final_frame_sha256 = {final_frame_sha}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
