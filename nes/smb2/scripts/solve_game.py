#!/usr/bin/env python3
"""Stitch, replay, and verify the Super Mario Bros. 2 (NES) Clean cold power-on full-game run.

Replays the synthesized 9-button NES controller tape strictly from cold power-on
(``retro.State.NONE``, 0 mid-run state loads, 0 RAM writes), verifies the ending/credits
RAM predicate, captures ending/credits screenshots, and emits the canonical M7 manifest.

Usage:
    RETRO_MAX_JOBS=5 QT_QPA_PLATFORM=offscreen PYGLET_HEADLESS=1 \\
        uv run python nes/smb2/scripts/solve_game.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("PYGLET_HEADLESS", "1")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PIL import Image

from smb2.paths import GAME, RECORDINGS_DIR
from smb2.ram import (
    ADDR_BG_CHR1,
    ADDR_BOSS_BEATEN,
    ADDR_LEVEL,
    ADDR_LIVES,
    ADDR_MILESTONE,
    ADDR_MUSIC2,
    LEVEL_NAMES,
    is_ending,
)
from smb2.solver import load_checkpoint, make_smb2_env, snap_ram

CHECKPOINTS_DIR = RECORDINGS_DIR / "checkpoints"
TAPE_PATH = RECORDINGS_DIR / "smb2_full_clean_power_on.npz"
MANIFEST_PATH = RECORDINGS_DIR / "smb2_full_clean_power_on.json"
ENDING_PNG_PATH = RECORDINGS_DIR / "ending_credits.png"

# Exact verified Any% Warp-Route checkpoint chain from cold power-on to Mario Sleeping / Cast Roll
ACTIVE_CHECKPOINTS: tuple[str, ...] = (
    "00_boot_1_1",
    "01_1_1_a0",
    "02_1_1_a2",
    "03_1_1_a3",
    "04_1_1_boss_to_1_2",
    "05_1_2_a0_skip",
    "06_1_2_boss_to_1_3",
    "07_1_3_warp_to_4_1",
    "08_4_1_a0_rocket",
    "09_4_1_clear_to_4_2",
    "10_4_2_a0",
    "11_4_2_a1",
    "12_4_2_warp_to_6_1",
    "13_6_1_a0",
    "13b_6_1_in_key_jar",
    "14_6_1_to_boss",
    "15_6_1_boss_to_6_2",
    "16_6_2_a0",
    "17_6_2_a1",
    "18_6_2_boss_to_6_3",
    "19_6_3_a0",
    "20_6_3_shortcut",
    "21_6_3_a4",
    "21b_6_3_to_tryclyde",
    "22_6_3_tryclyde_to_7_1",
    "23_7_1_a0",
    "24_7_1_rocket",
    "25_7_1_a2",
    "26_7_1_a3",
    "27_7_1_boss_to_7_2",
    "28_7_2_a0",
    "29_7_2_a1",
    "30_7_2_a2_to_a8",
    "31_7_2_a8_to_a4",
    "32_7_2_a4_to_birdo",
    "33_7_2_birdo_key_to_a4",
    "34_7_2_unlock_to_hawkmouth",
    "35_7_2_hawkmouth_to_wart",
    "35b_7_2_wart_arena",
    "36_7_2_wart_defeated",
    "37_7_2_ending",
)

STAGE_BOUNDARY_CHECKPOINTS: tuple[tuple[str, str], ...] = (
    ("1-1_start", "00_boot_1_1"),
    ("1-1_clear_to_1-2", "04_1_1_boss_to_1_2"),
    ("1-2_clear_to_1-3", "06_1_2_boss_to_1_3"),
    ("1-3_warp_to_4-1", "07_1_3_warp_to_4_1"),
    ("4-1_clear_to_4-2", "09_4_1_clear_to_4_2"),
    ("4-2_warp_to_6-1", "12_4_2_warp_to_6_1"),
    ("6-1_clear_to_6-2", "15_6_1_boss_to_6_2"),
    ("6-2_clear_to_6-3", "18_6_2_boss_to_6_3"),
    ("6-3_tryclyde_clear_to_7-1", "22_6_3_tryclyde_to_7_1"),
    ("7-1_clear_to_7-2", "27_7_1_boss_to_7_2"),
    ("7-2_wart_defeated", "36_7_2_wart_defeated"),
    ("7-2_ending_credits", "37_7_2_ending"),
)


def stitch_checkpoints(
    seg_dir: Path = CHECKPOINTS_DIR,
    checkpoints: tuple[str, ...] = ACTIVE_CHECKPOINTS,
) -> tuple[np.ndarray, dict[str, int]]:
    """Concatenate all verified checkpoint tapes into one contiguous (N, 9) int8 array."""
    chunks: list[np.ndarray] = []
    cum_frames: dict[str, int] = {}
    total = 0
    for name in checkpoints:
        actions, _, _ = load_checkpoint(seg_dir, name)
        arr = np.ascontiguousarray(actions, dtype=np.int8)
        if arr.ndim != 2 or arr.shape[1] != 9:
            raise ValueError(f"Checkpoint {name} has invalid shape {arr.shape}")
        chunks.append(arr)
        total += len(arr)
        cum_frames[name] = total
    full = np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.int8)
    return full, cum_frames


def verify_and_emit(
    actions: np.ndarray,
    cum_frames: dict[str, int],
    *,
    tape_path: Path = TAPE_PATH,
    manifest_path: Path = MANIFEST_PATH,
    ending_png_path: Path = ENDING_PNG_PATH,
) -> dict[str, Any]:
    """Save tape, replay from cold power-on on stable-retro, capture screenshots, emit manifest."""
    tape_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.ascontiguousarray(actions, dtype=np.int8)
    np.savez_compressed(tape_path, actions=arr)
    tape_sha256 = hashlib.sha256(arr.tobytes()).hexdigest()

    n_frames = len(arr)
    wart_frame = cum_frames.get("36_7_2_wart_defeated", n_frames - 4000)

    env = make_smb2_env(state=None, render_mode="rgb_array")
    first_ending_frame: int | None = None
    first_contributor_frame: int | None = None
    first_cast_roll_frame: int | None = None
    min_lives = 99
    deaths = 0
    prev_lives: int | None = None
    stage_first_frames: dict[str, int] = {}
    captured_imgs: dict[str, np.ndarray] = {}

    try:
        env.reset()
        for f in range(n_frames):
            obs, _, _, _, _ = env.step(arr[f])
            # Poll RAM cheaply at coarse intervals during gameplay, every frame in ending
            if f >= wart_frame or f % 30 == 0 or f == n_frames - 1:
                env.data.update_ram()
                ram = env.get_ram()
                lvl = int(ram[ADDR_LEVEL])
                lives = int(ram[ADDR_LIVES])
                mile = int(ram[ADDR_MILESTONE])
                mus2 = int(ram[ADDR_MUSIC2])
                chr1 = int(ram[ADDR_BG_CHR1])

                if f > 400 and lives > 0:
                    min_lives = min(min_lives, lives)
                    if prev_lives is not None and lives < prev_lives:
                        deaths += prev_lives - lives
                    prev_lives = lives

                sname = LEVEL_NAMES.get(lvl)
                if sname and sname not in stage_first_frames and f > 350 and mile == 1:
                    stage_first_frames[sname] = f

                if first_ending_frame is None and is_ending(ram):
                    first_ending_frame = f
                if first_contributor_frame is None and mile == 2:
                    first_contributor_frame = f
                if first_cast_roll_frame is None and mile >= 3:
                    first_cast_roll_frame = f

                if first_contributor_frame is not None and f == first_contributor_frame + 120:
                    captured_imgs["contributor"] = obs.copy()
                if first_cast_roll_frame is not None and f == first_cast_roll_frame + 240:
                    captured_imgs["cast_roll"] = obs.copy()
                if f == n_frames - 1:
                    captured_imgs["final"] = obs.copy()

        env.data.update_ram()
        final_ram = env.get_ram()
        final_ram_sha256 = hashlib.sha256(final_ram.tobytes()).hexdigest()
        final_snap = snap_ram(final_ram)
        ending_ok = bool(is_ending(final_ram) and int(final_ram[ADDR_MILESTONE]) >= 3)
    finally:
        env.close()

    if not ending_ok:
        raise RuntimeError(
            f"Ending predicate FAILED at end of cold power-on replay: {final_snap}"
        )

    # Save primary ending/credits screenshot (and companion contributor/cast captures if present)
    primary_img = captured_imgs.get("final")
    if primary_img is None:
        raise RuntimeError("Failed to capture final ending frame image")
    Image.fromarray(primary_img).save(ending_png_path)
    if "contributor" in captured_imgs:
        Image.fromarray(captured_imgs["contributor"]).save(
            ending_png_path.with_name("ending_contributor.png")
        )
    if "cast_roll" in captured_imgs:
        Image.fromarray(captured_imgs["cast_roll"]).save(
            ending_png_path.with_name("ending_cast_roll.png")
        )

    splits: dict[str, dict[str, Any]] = {}
    for label, ckpt in STAGE_BOUNDARY_CHECKPOINTS:
        if ckpt in cum_frames:
            fr = cum_frames[ckpt]
            splits[label] = {
                "checkpoint": ckpt,
                "frame": fr,
                "time_s": round(fr / 60.0, 2),
            }

    manifest: dict[str, Any] = {
        "game": GAME,
        "title": "Super Mario Bros. 2 (NES)",
        "route": "Any% Warp (1-1 -> 1-2 -> 1-3 [Warp W4] -> 4-1 -> 4-2 [Warp W6] -> 6-1 -> 6-2 -> 6-3 -> 7-1 -> 7-2 -> Wart -> Ending/Credits)",
        "character": "Princess Toadstool",
        "maturity": "M7",
        "start_contract": "power_on",
        "completion_contract": "full_credits",
        "runtime_observation_class": "Bronze",
        "intervention_class": "Clean",
        "power_on": True,
        "ram_writes": 0,
        "mid_run_loads": 0,
        "state_loads": 0,
        "frames": n_frames,
        "duration_s": round(n_frames / 60.0, 2),
        "tape_npz": str(tape_path.relative_to(Path.cwd())),
        "tape_sha256": tape_sha256,
        "final_ram_sha256": final_ram_sha256,
        "ending_verified": True,
        "zero_deaths": deaths == 0,
        "deaths": deaths,
        "final_lives": final_snap["lives"],
        "final_hp": final_snap["hp"],
        "ending_evidence": {
            "first_ending_frame": first_ending_frame,
            "first_contributor_frame": first_contributor_frame,
            "first_cast_roll_frame": first_cast_roll_frame,
            "final_level": final_snap["level"],
            "final_stage": final_snap["stage_name"],
            "final_milestone": final_snap["milestone"],
            "final_music2": final_snap["music2"],
            "final_bg_chr1": final_snap["bg_chr1"],
            "final_boss_beaten": final_snap["boss_beaten"],
            "screenshot": str(ending_png_path.relative_to(Path.cwd())),
        },
        "stage_first_frames": stage_first_frames,
        "splits": splits,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoints-dir", type=Path, default=CHECKPOINTS_DIR)
    ap.add_argument("--tape", type=Path, default=TAPE_PATH)
    ap.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    ap.add_argument("--screenshot", type=Path, default=ENDING_PNG_PATH)
    args = ap.parse_args(argv)

    actions, cum_frames = stitch_checkpoints(args.checkpoints_dir)
    print(f"Stitched {len(ACTIVE_CHECKPOINTS)} checkpoints -> {len(actions)} frames ({len(actions)/60.0:.2f}s)")
    manifest = verify_and_emit(
        actions,
        cum_frames,
        tape_path=args.tape,
        manifest_path=args.manifest,
        ending_png_path=args.screenshot,
    )
    print(f"Cold power-on replay PASSED! ending_verified={manifest['ending_verified']}")
    print(f"  frames           : {manifest['frames']} ({manifest['duration_s']}s)")
    print(f"  deaths           : {manifest['deaths']} (final_lives={manifest['final_lives']}, final_hp={manifest['final_hp']})")
    print(f"  tape_sha256      : {manifest['tape_sha256']}")
    print(f"  final_ram_sha256 : {manifest['final_ram_sha256']}")
    print(f"  ending_evidence  : {manifest['ending_evidence']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
