"""Stitch, verify, and record the full Clean power-on Castlevania (NES) clear to Credits.

Replays the complete 9-button NES controller tape from COLD POWER-ON
(``retro.State.NONE``, 0 state loads, 0 RAM writes) through all 6 stages (Blocks 1-18)
to Count Dracula + Spirit of Dracula defeat, Castle Collapse, and full Staff Credits
("THANK YOU FOR PLAYING.") with zero deaths.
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

from castlevania.paths import GAME, GAME_DIR, RECORDINGS_DIR
from castlevania.ram import (
    ADDR_BOSS_HP,
    ADDR_GAME_MODE,
    ADDR_HEALTH,
    ADDR_LIVES,
    ADDR_MULTISHOT,
    ADDR_STAGE,
    ADDR_SUB_MODE,
    ADDR_SUBWEAPON,
    ADDR_WHIP_LEVEL,
    read_score,
)
from castlevania.solver import make_castlevania_env
from retro_harness.search import replay_and_record

SEG_DIR = GAME_DIR / "logs" / "segments"
TAPE_PATH = RECORDINGS_DIR / "castlevania_full_clean_power_on.npz"
MP4_PATH = RECORDINGS_DIR / "castlevania_full_clean_power_on.mp4"
MANIFEST_PATH = RECORDINGS_DIR / "castlevania_full_clean_power_on.json"

SEGMENT_NAMES: tuple[str, ...] = (
    # Cold power-on boot -> Stage 1 Courtyard
    "00_boot",
    # Stage 1 (Blocks 1-3): Courtyard -> Hall -> Basement -> Phantom Bat
    "01_s1_b1_courtyard",
    "02_s1_b2_hall",
    "03_s1_to_basement",
    "04_s1_basement",
    "05_s1_to_bat",
    "06a_s1_b3_walk",
    "06b_s1_boss_bat",
    # Stage 2 (Blocks 4-6): Towers -> Clock -> Medusa Corridor -> Queen Medusa
    "07_0_s2_b4_r0",
    "07_1_s2_b4_r1",
    "08_s2_b5",
    "09a_s2_b5_r1_mid",
    "09b_s2_b5_r1_door",
    "10a_s2_b6_corridor",
    "10b_s2_b6_upper",
    "10c_s2_medusa_corridor",
    "11_s2_boss_medusa",
    # Stage 3 (Blocks 7-9): Dungeon -> Bone Pillars -> Mummy Men
    "12_0_s3_b7_r0",
    "12_1_s3",
    "12_2_s3_b8_r0",
    "12_3_s3_b8_r1",
    "13_s3_b9_partial",
    "14_s3_boss_mummies",
    # Stage 4 (Blocks 10-12): Cave -> Stalactites -> Flea Men -> Frankenstein & Igor
    "15a_s4_b10_pre",
    "15b_s4_b10_exit",
    "16_s4_b11",
    "17a_s4_frank_pre",
    "17b_s4_boss_frank",
    # Stage 5 (Blocks 13-15): Prison -> Skeletons -> Hallway of Death -> Grim Reaper
    "18a1_s5_b13_stairs",
    "18a2_s5_b13_upper",
    "18a3_s5_b13_exit",
    "18b1_s5_13_1_top",
    "18b2_s5_13_1_right_partial",
    "18b3_s5_13_1_exit",
    "19a1_s5_14_mid",
    "19a2_s5_14_exit",
    "19b1_s5_14_1_up",
    "19b2a_s5_14_1_down",
    "19b2b_s5_14_1_exit",
    "20a1_s5_15_0_base",
    "20a2_s5_15_0_up",
    "20a3_s5_15_0_exit",
    "20b_s5_death_corridor",
    "20c_s5_death_trigger",
    "21_s5_boss_death",
    # Stage 6 (Blocks 16-18): Bridge -> Clock Tower -> Dracula P1 -> Spirit of Dracula P2 -> Credits
    "22_s6_b16_bridge",
    "23a_s6_b17_r0",
    "23b1_s6_17_1_top",
    "23b2_s6_17_1_mid",
    "23b3_s6_17_1_down",
    "23c1_s6_17_0_bot",
    "23c2_s6_17_0_up",
    "23d_s6_17_1_to_drac",
    "24b_s6_dracula_risen",
    "25_s6_dracula_p1",
    "25b_s6_dracula_p2_ready",
    "26_s6_dracula_p2",
    "27_s6_ending_credits",
)


def stitch_tape() -> np.ndarray:
    """Concatenate all verified segment action arrays into one continuous NES tape."""
    parts: list[np.ndarray] = []
    for name in SEGMENT_NAMES:
        p = SEG_DIR / f"{name}.npz"
        if not p.is_file():
            raise FileNotFoundError(f"Missing segment tape: {p}")
        arr = np.load(p)["actions"].astype(np.int8, copy=False)
        parts.append(arr)
    return np.concatenate(parts, axis=0).astype(np.int8, copy=False)


def verify_cold_power_on(
    actions: np.ndarray, *, save_ending_shots: bool = False
) -> dict[str, Any]:
    """Fast headless cold power-on verification pass tracking all 18 blocks, 6 bosses, and Credits."""
    env = make_castlevania_env(state=None)
    block_splits: dict[str, int] = {}
    stage_clear_frames: dict[str, int] = {}
    dracula_p1_kill_frame: int | None = None
    dracula_p2_kill_frame: int | None = None
    ending_castle_collapse_frame: int | None = None
    ending_credits_frame: int | None = None
    ending_thank_you_frame: int | None = None
    deaths_observed = 0
    saved_collapse = False
    saved_staff = False
    saved_thanks = False

    try:
        env.reset()
        prev_mode = 0
        prev_stage = -1
        prev_lives: int | None = None
        prev_boss_hp = 64
        for i in range(len(actions)):
            env.em.set_button_mask(actions[i])
            env.em.step()
            if (i & 7) != 0 and i != len(actions) - 1:
                continue
            env.data.update_ram()
            ram = env.get_ram()
            mode = int(ram[ADDR_GAME_MODE])
            sub = int(ram[ADDR_SUB_MODE])
            stage = int(ram[ADDR_STAGE])
            lives = int(ram[ADDR_LIVES])
            boss_hp_raw = int(ram[ADDR_BOSS_HP])
            boss_hp = 0 if boss_hp_raw > 64 else boss_hp_raw

            if mode == 0x05 and sub == 0x06:
                if prev_lives is not None and lives < prev_lives:
                    deaths_observed += prev_lives - lives
                prev_lives = lives
                if stage != prev_stage:
                    bkey = f"block_{stage:02d}"
                    if bkey not in block_splits:
                        block_splits[bkey] = i
                    prev_stage = stage
                if stage == 18 and prev_boss_hp > 0 and boss_hp == 0:
                    if dracula_p1_kill_frame is None:
                        dracula_p1_kill_frame = i
                    elif dracula_p2_kill_frame is None and i > dracula_p1_kill_frame + 100:
                        dracula_p2_kill_frame = i
                prev_boss_hp = boss_hp

            # Mode 0x0C = Magic Crystal stage-clear tally (requires boss_hp == 0)
            if (
                mode == 0x0C
                and prev_mode == 0x05
                and boss_hp == 0
                and stage in (3, 6, 9, 12, 15, 18)
                and (stage != 18 or dracula_p2_kill_frame is not None)
            ):
                snum = stage // 3
                ckey = f"stage_{snum}_clear"
                if ckey not in stage_clear_frames:
                    stage_clear_frames[ckey] = i

            # Mode 0x0F = Castle Collapse (sub 0..4), Staff Credits (sub 5..9), Thank You (sub 0x0A)
            if mode == 0x0F:
                if ending_castle_collapse_frame is None:
                    ending_castle_collapse_frame = i
                if save_ending_shots and not saved_collapse and sub == 0x03 and i >= ending_castle_collapse_frame + 350:
                    RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(env.em.get_screen()).save(RECORDINGS_DIR / "ending_castle_collapse.png")
                    saved_collapse = True
                if sub >= 0x05 and ending_credits_frame is None:
                    ending_credits_frame = i
                if save_ending_shots and not saved_staff and ending_credits_frame is not None and i >= ending_credits_frame + 350:
                    RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(env.em.get_screen()).save(RECORDINGS_DIR / "ending_credits_staff.png")
                    saved_staff = True
                if sub == 0x0A and ending_thank_you_frame is None:
                    ending_thank_you_frame = i
                if save_ending_shots and not saved_thanks and ending_thank_you_frame is not None and i >= ending_thank_you_frame + 120:
                    RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(env.em.get_screen()).save(RECORDINGS_DIR / "ending_credits.png")
                    saved_thanks = True

            prev_mode = mode

        env.data.update_ram()
        ram = env.get_ram()
        final_ram_sha = hashlib.sha256(ram.tobytes()).hexdigest()
        all_cleared = (
            len(stage_clear_frames) == 6
            and len(block_splits) == 19
            and int(ram[ADDR_STAGE]) == 18
            and int(ram[ADDR_GAME_MODE]) == 0x0F
            and int(ram[ADDR_SUB_MODE]) == 0x0A
            and dracula_p1_kill_frame is not None
            and dracula_p2_kill_frame is not None
            and ending_castle_collapse_frame is not None
            and ending_credits_frame is not None
            and ending_thank_you_frame is not None
        )
        return {
            "frames": int(len(actions)),
            "duration_seconds": round(len(actions) / 60.0, 2),
            "final_stage": int(ram[ADDR_STAGE]),
            "final_mode": int(ram[ADDR_GAME_MODE]),
            "final_sub_mode": int(ram[ADDR_SUB_MODE]),
            "final_hp": int(ram[ADDR_HEALTH]),
            "final_lives": int(ram[ADDR_LIVES]),
            "final_whip_level": int(ram[ADDR_WHIP_LEVEL]),
            "final_subweapon": int(ram[ADDR_SUBWEAPON]),
            "final_multishot": int(ram[ADDR_MULTISHOT]),
            "final_score_points": read_score(ram),
            "deaths": deaths_observed,
            "zero_deaths": deaths_observed == 0,
            "final_ram_sha256": final_ram_sha,
            "block_splits": block_splits,
            "stage_clear_frames": stage_clear_frames,
            "dracula_p1_kill_frame": dracula_p1_kill_frame,
            "dracula_p2_kill_frame": dracula_p2_kill_frame,
            "ending_castle_collapse_frame": ending_castle_collapse_frame,
            "ending_credits_frame": ending_credits_frame,
            "ending_thank_you_frame": ending_thank_you_frame,
            "all_6_stages_cleared": all_cleared,
        }
    finally:
        env.close()


def main() -> int:
    stitch_from_segs = "--verify-only" not in sys.argv
    if stitch_from_segs and (SEG_DIR / f"{SEGMENT_NAMES[0]}.npz").is_file():
        actions = stitch_tape()
        RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(TAPE_PATH, actions=actions)
        print(f"Stitched {len(actions)} frames ({len(SEGMENT_NAMES)} segments) -> {TAPE_PATH}", flush=True)
    else:
        actions = np.load(TAPE_PATH)["actions"].astype(np.int8, copy=False)
        print(f"Loaded {len(actions)} frames from {TAPE_PATH}", flush=True)

    # Pass 1: Fast cold power-on verification + ending screenshots
    print("Pass 1: Cold power-on verification...", flush=True)
    v1 = verify_cold_power_on(actions, save_ending_shots=True)
    print(json.dumps(v1, indent=2), flush=True)
    if not v1["all_6_stages_cleared"]:
        raise RuntimeError(f"Cold power-on replay failed to clear all 6 stages + credits: {v1}")

    # Pass 2: Independent cold power-on determinism check
    print("Pass 2: Independent cold power-on determinism check...", flush=True)
    v2 = verify_cold_power_on(actions, save_ending_shots=False)
    if v1["final_ram_sha256"] != v2["final_ram_sha256"]:
        raise RuntimeError(
            f"Determinism mismatch: {v1['final_ram_sha256']} != {v2['final_ram_sha256']}"
        )
    print(f"Determinism verified: RAM SHA256={v1['final_ram_sha256']}", flush=True)

    if "--verify-only" in sys.argv:
        return 0

    # Pass 3: Encode full MP4 + manifest from COLD POWER-ON (start_state=None!)
    print(f"Pass 3: Encoding MP4 from cold power-on -> {MP4_PATH}...", flush=True)
    env = make_castlevania_env(state=None)
    try:
        extra_meta = {
            "game": GAME,
            "title": "Castlevania (NES)",
            "start_contract": "power_on",
            "completion_contract": "full_credits",
            "intervention_class": "clean",
            "deterministic_verified": True,
            "stages_cleared": 6,
            "blocks_cleared": 18,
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
        meta["video"] = str(MP4_PATH.relative_to(GAME_DIR.parent.parent))
        meta["tape_npz"] = str(TAPE_PATH.relative_to(GAME_DIR.parent.parent))
        MANIFEST_PATH.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        print(f"Encoded MP4 ({MP4_PATH.stat().st_size / (1024*1024):.2f} MB) + manifest!", flush=True)
    finally:
        env.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
