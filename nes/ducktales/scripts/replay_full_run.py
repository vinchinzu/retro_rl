"""Stitch, verify, and record the full Clean power-on DuckTales (NES) clear to Ending.

Replays the complete 9-button NES controller tape from COLD POWER-ON
(``retro.State.NONE``, 0 state loads, 0 RAM writes) on EASY difficulty through
all 5 Legendary Treasures + Final Transylvania (Count Dracula Duck + Flintheart
Glomgold Rope Race) to the Duck Press Newspaper & final "End." screen.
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

from ducktales.paths import GAME, GAME_DIR, RECORDINGS_DIR
from ducktales.solver import (
    ADDR_BOSS_HP,
    ADDR_DIFFICULTY,
    ADDR_LIVES,
    ADDR_MAP_W,
    ADDR_MINES_KEY,
    ADDR_OBJ_COL,
    ADDR_ROOM_ROW,
    ADDR_STAGE,
    ADDR_TREASURES,
    make_ducktales_env,
)
from retro_harness.search import replay_and_record

CKPT_DIR = GAME_DIR / "logs" / "checkpoints"
TAPE_PATH = RECORDINGS_DIR / "ducktales_full_clean_power_on.npz"
MP4_PATH = RECORDINGS_DIR / "ducktales_full_clean_power_on.mp4"
MANIFEST_PATH = RECORDINGS_DIR / "ducktales_full_clean_power_on.json"

ADDR_REMOTE = 0x00A1

SEGMENT_FILES: tuple[str, ...] = (
    "seg00_boot.npz",
    "seg01_mines_key.npz",
    "seg02_transylvania_v2.npz",
    "seg03_african_mines_v2.npz",
    "seg04_amazon_v2.npz",
    "seg05_himalayas_v2.npz",
    "seg06_moon_v2.npz",
    "seg07_finale_v2.npz",
)

TREASURE_BITS: tuple[tuple[str, int], ...] = (
    ("transylvania_giant_crown", 0x02),
    ("african_mines_giant_diamond", 0x04),
    ("amazon_scepter_incan_king", 0x01),
    ("himalayas_lost_crown", 0x08),
    ("moon_green_cheese", 0x10),
)


def stitch_tape() -> np.ndarray:
    """Concatenate per-segment verified checkpoints into a single cold-boot tape."""
    parts: list[np.ndarray] = []
    for name in SEGMENT_FILES:
        p = CKPT_DIR / name
        if not p.is_file():
            raise FileNotFoundError(f"Missing segment tape: {p}")
        parts.append(np.load(p)["actions"].astype(np.int8, copy=False))
    return np.concatenate(parts, axis=0).astype(np.int8, copy=False)


def verify_cold_power_on(
    actions: np.ndarray, *, capture_screenshots: bool = False
) -> dict[str, Any]:
    """Cold power-on (retro.State.NONE) replay verifying every milestone split."""
    env = make_ducktales_env(state=None)
    splits: dict[str, int] = {}
    dracula_entered_frame: int | None = None
    dracula_ko_frame: int | None = None
    ending_frame: int | None = None
    newspaper_saved = False
    min_lives = 99
    try:
        env.reset()
        in_dracula_fight = False
        for i in range(len(actions)):
            env.em.set_button_mask(actions[i])
            env.em.step()
            if (i & 7) != 0 and i != len(actions) - 1:
                continue
            env.data.update_ram()
            ram = env.get_ram()

            treasures = int(ram[ADDR_TREASURES])
            keys = int(ram[ADDR_MINES_KEY])
            remote = int(ram[ADDR_REMOTE])
            stage = int(ram[ADDR_STAGE])
            map_w = int(ram[ADDR_MAP_W])
            boss_hp = int(ram[ADDR_BOSS_HP])
            lives = int(ram[ADDR_LIVES])

            if i >= 160:
                if lives < min_lives:
                    min_lives = lives
                if (keys & 0x02) and "african_mines_key" not in splits:
                    splits["african_mines_key"] = i
                if (keys & 0x04) and "moon_ufo_key" not in splits:
                    splits["moon_ufo_key"] = i
                if (remote & 0x01) and "moon_remote_control" not in splits:
                    splits["moon_remote_control"] = i
                for name, bit in TREASURE_BITS:
                    if (treasures & bit) and name not in splits:
                        splits[name] = i

            if treasures == 0x1F and stage == 1 and map_w == 8:
                if boss_hp > 0 and dracula_entered_frame is None:
                    dracula_entered_frame = i
                    in_dracula_fight = True
                elif in_dracula_fight and boss_hp == 0 and dracula_ko_frame is None:
                    dracula_ko_frame = i
                    in_dracula_fight = False

            if stage == 9 and map_w == 6 and ending_frame is None:
                ending_frame = i

            if (
                capture_screenshots
                and ending_frame is not None
                and not newspaper_saved
                and i >= ending_frame + 1250
            ):
                Image.fromarray(env.em.get_screen()).save(
                    RECORDINGS_DIR / "ending_newspaper.png"
                )
                newspaper_saved = True

        env.data.update_ram()
        ram = env.get_ram()
        final_ram_sha = hashlib.sha256(ram.tobytes()).hexdigest()
        if capture_screenshots:
            Image.fromarray(env.em.get_screen()).save(
                RECORDINGS_DIR / "ending_credits.png"
            )
        all_5_and_ending = (
            int(ram[ADDR_DIFFICULTY]) == 0
            and (int(ram[ADDR_TREASURES]) & 0x1F) == 0x1F
            and int(ram[ADDR_STAGE]) == 9
            and int(ram[ADDR_MAP_W]) == 6
            and dracula_entered_frame is not None
            and dracula_ko_frame is not None
            and ending_frame is not None
            and all(name in splits for name, _ in TREASURE_BITS)
        )
        return {
            "frames": int(len(actions)),
            "duration_seconds": round(len(actions) / 60.0, 2),
            "difficulty": "EASY" if int(ram[ADDR_DIFFICULTY]) == 0 else str(int(ram[ADDR_DIFFICULTY])),
            "final_stage": int(ram[ADDR_STAGE]),
            "final_map_w": int(ram[ADDR_MAP_W]),
            "final_treasures_mask": hex(int(ram[ADDR_TREASURES])),
            "final_keys_mask": hex(int(ram[ADDR_MINES_KEY])),
            "final_remote_flag": hex(int(ram[ADDR_REMOTE])),
            "final_lives_reserve": int(ram[ADDR_LIVES]),
            "min_lives_reserve": int(min_lives),
            "zero_deaths": min_lives == 2 and int(ram[ADDR_LIVES]) == 2,
            "final_ram_sha256": final_ram_sha,
            "splits": splits,
            "dracula_duck_entered_frame": dracula_entered_frame,
            "dracula_duck_ko_frame": dracula_ko_frame,
            "ending_sequence_frame": ending_frame,
            "all_5_treasures_and_ending_verified": all_5_and_ending,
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

    # Pass 1: Cold power-on verification + ending screenshots
    print("Pass 1: Cold power-on verification...", flush=True)
    v1 = verify_cold_power_on(actions, capture_screenshots=True)
    print(json.dumps(v1, indent=2), flush=True)
    if not v1["all_5_treasures_and_ending_verified"]:
        raise RuntimeError(f"Cold power-on replay failed verification: {v1}")

    # Pass 2: Independent determinism check
    print("Pass 2: Independent cold power-on determinism check...", flush=True)
    v2 = verify_cold_power_on(actions, capture_screenshots=False)
    if v1["final_ram_sha256"] != v2["final_ram_sha256"]:
        raise RuntimeError(
            f"Determinism mismatch: {v1['final_ram_sha256']} != {v2['final_ram_sha256']}"
        )
    print(f"Determinism verified: RAM SHA256={v1['final_ram_sha256']}", flush=True)

    if "--verify-only" in sys.argv:
        return 0

    tape_sha256 = hashlib.sha256(
        np.ascontiguousarray(actions, dtype=np.int8).tobytes()
    ).hexdigest()
    ending_evidence = {
        "final_stage": v1["final_stage"],
        "final_map_w": v1["final_map_w"],
        "final_treasures_mask": v1["final_treasures_mask"],
        "dracula_duck_entered_frame": v1["dracula_duck_entered_frame"],
        "dracula_duck_ko_frame": v1["dracula_duck_ko_frame"],
        "ending_sequence_frame": v1["ending_sequence_frame"],
        "ending_newspaper_png": str(
            (RECORDINGS_DIR / "ending_newspaper.png").relative_to(GAME_DIR.parent.parent)
        ),
        "ending_credits_png": str(
            (RECORDINGS_DIR / "ending_credits.png").relative_to(GAME_DIR.parent.parent)
        ),
    }
    base_meta: dict[str, Any] = {
        "game": GAME,
        "title": "DuckTales (NES)",
        "maturity": "M7",
        "runtime_observation_class": "Bronze",
        "intervention_class": "Clean",
        "start_contract": "power_on",
        "completion_contract": "full_credits",
        "ram_writes": 0,
        "mid_run_loads": 0,
        "frames": v1["frames"],
        "duration_s": v1["duration_seconds"],
        "tape_sha256": tape_sha256,
        "final_ram_sha256": v1["final_ram_sha256"],
        "deterministic_verified": True,
        "ending_verified": True,
        "ending_evidence": ending_evidence,
        "lands_cleared": 5,
        "final_boss_cleared": "Dracula Duck + Glomgold Rope Race",
        "segments": [Path(s).stem for s in SEGMENT_FILES],
        **v1,
        "tape_npz": str(TAPE_PATH.relative_to(GAME_DIR.parent.parent)),
        "verified": "2026-12-18",
    }

    if "--no-video" in sys.argv:
        MANIFEST_PATH.write_text(json.dumps(base_meta, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote M7 manifest -> {MANIFEST_PATH}", flush=True)
        return 0

    # Pass 3: Encode full MP4 + manifest from COLD POWER-ON (start_state=None!)
    print(f"Pass 3: Encoding MP4 from cold power-on -> {MP4_PATH}...", flush=True)
    env = make_ducktales_env(state=None)
    try:
        extra_meta = {
            **base_meta,
            "maturity": "M8",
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
        print(
            f"Encoded MP4 ({MP4_PATH.stat().st_size / (1024 * 1024):.2f} MB) + manifest!",
            flush=True,
        )
    finally:
        env.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
