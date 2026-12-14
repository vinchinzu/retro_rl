"""Stitch, verify, and record the full Clean power-on Contra (NES) clear to Credits.

Replays the complete 9-button NES controller tape from COLD POWER-ON
(``retro.State.NONE``, 0 state loads, 0 RAM writes) through all 8 stages to
Red Falcon's Heart defeat, Island Explosion / Chopper Escape, and full Staff
Credits ("PRESENTED BY KONAMI").
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("PYGLET_HEADLESS", "1")

import numpy as np
from PIL import Image

from contra.paths import GAME, GAME_DIR, RECORDINGS_DIR
from contra.solver import (
    ADDR_GAME_MODE,
    ADDR_LIVES,
    ADDR_P1_WEAPON,
    ADDR_SCORE_HI,
    ADDR_SCORE_LO,
    ADDR_STAGE,
    ADDR_SUB_MODE,
    make_contra_env,
)
from retro_harness.search import chord, replay_and_record

CKPT_DIR = GAME_DIR / "logs" / "checkpoints"
TAPE_PATH = RECORDINGS_DIR / "contra_full_clean_power_on.npz"
MP4_PATH = RECORDINGS_DIR / "contra_full_clean_power_on.mp4"
MANIFEST_PATH = RECORDINGS_DIR / "contra_full_clean_power_on.json"

SEGMENT_FILES: tuple[str, ...] = (
    "boot.npz",
    "stage1_clear.npz",
    "stage1_to_2.npz",
    "stage2_clear.npz",
    "stage2_to_3.npz",
    "stage3_clear.npz",
    "stage3_to_4.npz",
    "stage4_clear.npz",
    "stage4_to_5.npz",
    "stage5_clear.npz",
    "stage5_to_6.npz",
    "stage6_clear.npz",
    "stage6_to_7.npz",
    "stage7_clear.npz",
    "stage7_to_8.npz",
    "stage8_clear.npz",
)
ENDING_IDLE_FRAMES = 5800


def stitch_tape() -> np.ndarray:
    """Concatenate per-stage checkpoints + ending credits idle frames into one tape."""
    parts: list[np.ndarray] = []
    for name in SEGMENT_FILES:
        p = CKPT_DIR / name
        if not p.is_file():
            raise FileNotFoundError(f"Missing segment tape: {p}")
        arr = np.load(p)["actions"].astype(np.int8, copy=False)
        parts.append(arr)
    idle = chord("-", system="nes")
    parts.append(np.repeat(idle[None, :], ENDING_IDLE_FRAMES, axis=0))
    return np.concatenate(parts, axis=0).astype(np.int8, copy=False)


def verify_cold_power_on(actions: np.ndarray) -> dict[str, Any]:
    """Fast headless cold power-on verification pass tracking every stage split."""
    env = make_contra_env(state=None)
    stage_splits: dict[str, int] = {}
    stage_clear_frames: dict[str, int] = {}
    ending_chopper_frame: int | None = None
    ending_credits_frame: int | None = None
    try:
        env.reset()
        prev_mode = 0
        prev_stage = -1
        for i in range(len(actions)):
            env.em.set_button_mask(actions[i])
            env.em.step()
            if (i & 15) != 0 and i != len(actions) - 1:
                continue
            env.data.update_ram()
            ram = env.get_ram()
            mode = int(ram[ADDR_GAME_MODE])
            sub = int(ram[ADDR_SUB_MODE])
            stage = int(ram[ADDR_STAGE])

            if mode == 4 and stage != prev_stage:
                key = f"stage_{stage + 1}_play"
                if key not in stage_splits:
                    stage_splits[key] = i
                prev_stage = stage
            if mode == 8 and prev_mode == 4:
                ckey = f"stage_{stage + 1}_clear"
                if ckey not in stage_clear_frames:
                    stage_clear_frames[ckey] = i
            if stage == 8 and mode == 0 and sub == 1 and ending_chopper_frame is None:
                ending_chopper_frame = i
            if stage == 8 and mode == 0 and sub == 2 and ending_credits_frame is None:
                ending_credits_frame = i
            prev_mode = mode

        env.data.update_ram()
        ram = env.get_ram()
        final_ram_sha = hashlib.sha256(ram.tobytes()).hexdigest()
        score_100 = int(ram[ADDR_SCORE_LO]) | (int(ram[ADDR_SCORE_HI]) << 8)
        return {
            "frames": int(len(actions)),
            "final_stage": int(ram[ADDR_STAGE]),
            "final_mode": int(ram[ADDR_GAME_MODE]),
            "final_sub_mode": int(ram[ADDR_SUB_MODE]),
            "final_lives_reserve": int(ram[ADDR_LIVES]),
            "final_weapon": int(ram[ADDR_P1_WEAPON]),
            "final_score_points": score_100 * 100,
            "final_ram_sha256": final_ram_sha,
            "stage_splits": stage_splits,
            "stage_clear_frames": stage_clear_frames,
            "ending_chopper_frame": ending_chopper_frame,
            "ending_credits_frame": ending_credits_frame,
            "all_8_stages_cleared": (
                len(stage_clear_frames) == 8
                and int(ram[ADDR_STAGE]) == 8
                and int(ram[ADDR_GAME_MODE]) == 0
                and int(ram[ADDR_SUB_MODE]) == 2
                and ending_chopper_frame is not None
                and ending_credits_frame is not None
            ),
        }
    finally:
        env.close()


def main() -> int:
    stitch_from_ckpts = "--verify-only" not in sys.argv
    if stitch_from_ckpts and (CKPT_DIR / SEGMENT_FILES[0]).is_file():
        actions = stitch_tape()
        RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(TAPE_PATH, actions=actions)
        print(f"Stitched {len(actions)} frames -> {TAPE_PATH}", flush=True)
    else:
        actions = np.load(TAPE_PATH)["actions"].astype(np.int8, copy=False)
        print(f"Loaded {len(actions)} frames from {TAPE_PATH}", flush=True)

    # Pass 1: Fast cold power-on verification
    print("Pass 1: Cold power-on verification...", flush=True)
    v1 = verify_cold_power_on(actions)
    print(json.dumps(v1, indent=2), flush=True)
    if not v1["all_8_stages_cleared"]:
        raise RuntimeError(f"Cold power-on replay failed to clear all 8 stages + credits: {v1}")

    # Pass 2: Independent determinism check
    print("Pass 2: Independent cold power-on determinism check...", flush=True)
    v2 = verify_cold_power_on(actions)
    if v1["final_ram_sha256"] != v2["final_ram_sha256"]:
        raise RuntimeError(
            f"Determinism mismatch: {v1['final_ram_sha256']} != {v2['final_ram_sha256']}"
        )
    print(f"Determinism verified: RAM SHA256={v1['final_ram_sha256']}", flush=True)

    if "--verify-only" in sys.argv:
        return 0

    # Pass 3: Encode full MP4 + manifest from COLD POWER-ON (start_state=None!)
    print(f"Pass 3: Encoding MP4 from cold power-on -> {MP4_PATH}...", flush=True)
    env = make_contra_env(state=None)
    try:
        extra_meta = {
            "game": GAME,
            "title": "Contra (NES)",
            "start_contract": "power_on",
            "completion_contract": "full_credits",
            "intervention_class": "clean",
            "konami_code_30_lives": True,
            "deterministic_verified": True,
            "stages_cleared": 8,
            **v1,
            "tape_npz": str(TAPE_PATH.relative_to(GAME_DIR.parent.parent)),
            "video": str(MP4_PATH.relative_to(GAME_DIR.parent.parent)),
        }
        meta = replay_and_record(
            env,
            actions,
            MP4_PATH,
            start_state=None,
            fps=60,
            scale=2,
            audio=True,
            manifest_path=MANIFEST_PATH,
            tape_npz_path=TAPE_PATH,
            extra_meta=extra_meta,
        )
        # Ensure manifest uses repo-relative paths for video & tape
        meta["video"] = str(MP4_PATH.relative_to(GAME_DIR.parent.parent))
        meta["tape_npz"] = str(TAPE_PATH.relative_to(GAME_DIR.parent.parent))
        MANIFEST_PATH.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

        # Save final credits screenshot from the live end frame
        Image.fromarray(env.em.get_screen()).save(RECORDINGS_DIR / "ending_credits.png")
        print(f"Encoded MP4 ({MP4_PATH.stat().st_size / (1024*1024):.2f} MB) + manifest!", flush=True)
    finally:
        env.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
