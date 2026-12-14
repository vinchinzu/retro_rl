"""Cold power-on verification, determinism check, and Clean MP4 recording for SMB3 Warp Any%."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("PYGLET_HEADLESS", "1")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np

from smb3.paths import GAME, RECORDINGS_DIR
from smb3.route import ram_extra as rx
from smb3.route.pipeline import concat_tapes, record_clean_run, replay_from_power_on
from retro_harness.segment_runner import save_rgb_png

FULL_RUN_SEGMENTS = [
    "00_boot_to_after_1_2",
    "01_enter_1_3",
    "02_1_3_whistle1",
    "03_leaf_and_enter_1_fort",
    "04_1_fort_whistle2",
    "05_warp_to_world8",
    "06_w8_tank1",
    "07_w8_battleship",
    "08_w8_airship",
    "09_w8_1",
    "10_w8_2",
    "11_w8_fortress",
    "12_w8_tank2",
    "13_bowser_castle_and_credits",
]


def main() -> None:
    RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
    out_mp4 = RECORDINGS_DIR / "smb3_warp_anypct_clean.mp4"
    manifest_path = RECORDINGS_DIR / "smb3_warp_anypct_clean.json"
    tape_npz_path = RECORDINGS_DIR / "smb3_warp_anypct_clean.npz"
    end_png = RECORDINGS_DIR / "smb3_the_end.png"

    actions = concat_tapes(FULL_RUN_SEGMENTS)
    n_frames = int(len(actions))
    tape_sha256 = hashlib.sha256(actions.tobytes()).hexdigest()
    print(f"Stitched {len(FULL_RUN_SEGMENTS)} segments: {n_frames} frames ({n_frames / 60.0:.2f}s), tape sha256={tape_sha256[:16]}...")

    # 1. Cold power-on replay + MP4 + audio + manifest + .npz tape!
    extra_meta = {
        "game": GAME,
        "route": "Warp Any% (Double Whistle -> World 8 -> Bowser -> Peach & Credits)",
        "category": "any%_warp",
        "intervention": "clean",
        "start_state": "retro.State.NONE",
        "state_loads": 0,
        "ram_writes": 0,
        "deaths": 0,
        "segments": FULL_RUN_SEGMENTS,
        "stages_cleared": [
            "1-1",
            "1-2",
            "1-3 (Warp Whistle #1)",
            "W1 Toad House (Super Leaf)",
            "1-Fortress (Warp Whistle #2)",
            "Warp Zone (Double-Whistle -> World 8)",
            "W8 Tank 1 (Boomerang Bro + Starman)",
            "W8 Battleship (Boom Boom)",
            "W8 Hand Trap Skip (0/3) + W8 Airship (Boom Boom)",
            "8-1 (+1UP)",
            "8-2 (Quicksand Blue Coin Room Shortcut)",
            "W8 Fortress (Silver P-Switch + Boom Boom)",
            "W8 Super Tank / Tank 2 (Boom Boom)",
            "Bowser's Castle + Bowser Defeat + Princess Toadstool Rescue + Full Credits (THE END)",
        ],
        "tape_sha256": tape_sha256,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    meta = record_clean_run(
        FULL_RUN_SEGMENTS,
        out_mp4,
        manifest_path,
        tape_npz_path,
        extra_meta=extra_meta,
    )
    print(f"Encoded MP4: {out_mp4} ({out_mp4.stat().st_size / (1024 * 1024):.2f} MiB)")

    # 2. Independent second cold power-on replay (retro.State.NONE) to verify determinism + capture final PNG!
    _, ram1, obs1, n1 = replay_from_power_on(FULL_RUN_SEGMENTS, snap_path=end_png)
    _, ram2, obs2, n2 = replay_from_power_on(FULL_RUN_SEGMENTS)
    assert n1 == n2 == n_frames
    ram_match = bool(np.array_equal(ram1, ram2))
    obs_match = bool(np.array_equal(obs1, obs2))
    obs_sha = hashlib.sha256(obs1.tobytes()).hexdigest()
    ram_sha = hashlib.sha256(ram1.tobytes()).hexdigest()
    print(
        f"Determinism check: ram_match={ram_match} obs_match={obs_match} "
        f"final_lives={ram1[rx.ADDR_LIVES]} final_world={ram1[rx.ADDR_WORLD]} "
        f"obs_sha={obs_sha[:16]} ram_sha={ram_sha[:16]}"
    )
    assert ram_match and obs_match, "Cold replay determinism mismatch!"

    # Enrich manifest with determinism proof
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    man.update(
        {
            "deterministic_verified": True,
            "final_lives": int(ram1[rx.ADDR_LIVES]),
            "final_world": int(ram1[rx.ADDR_WORLD]),
            "final_screen_sha256": obs_sha,
            "final_ram_sha256": ram_sha,
            "final_screenshot": str(end_png.relative_to(RECORDINGS_DIR.parent.parent.parent)),
        }
    )
    manifest_path.write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    print(f"Updated manifest: {manifest_path}")
    print(f"Final screenshot: {end_png}")


if __name__ == "__main__":
    main()
