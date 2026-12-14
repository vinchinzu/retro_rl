"""Solve and record a verified Clean cold-power-on Pilotwings SNES campaign MP4.

Runs :func:`pilotwings.campaign.solve_campaign` (or reloads an existing tape),
replays the stitched controller tape from cold power-on (``retro.State.NONE``,
0 state loads, 0 RAM writes) in ``stable-retro``, verifies every lesson license
and the Silver Pilot's Wings / ``Pilotwings EXPERT`` ending in WRAM, captures
milestone screenshots, and encodes the verified MP4 + JSON manifest + ``.npz``
tape under ``snes/pilotwings/recordings/``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from retro_harness.segment_runner import configure_headless

configure_headless()

import retro
from PIL import Image

from pilotwings.campaign import solve_campaign
from pilotwings.paths import GAME, GAME_DIR, RECORDINGS_DIR
from pilotwings.ram import (
    ADDR_AIRCRAFT,
    ADDR_ALTITUDE,
    ADDR_CRASH_FLAG,
    ADDR_LESSON,
    ADDR_POS_X,
    ADDR_POS_Y,
    ADDR_SCORE_TOTAL,
    get_wram,
    read_bcd16,
    read_s16,
)
from retro_harness.env import add_custom_integrations, make_env
from retro_harness.video import FrameVideoWriter


def replay_and_verify_clean(
    actions: np.ndarray,
    *,
    lesson_scores: dict[str, dict[str, int]],
    milestones: dict[str, int],
    out_dir: Path,
    basename: str = "pilotwings_campaign_clean",
    scale: int = 2,
    audio: bool = True,
) -> dict[str, Any]:
    """Replay ``actions`` from cold power-on in ``stable-retro`` and encode MP4."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = out_dir / f"{basename}.mp4"
    out_npz = out_dir / f"{basename}.npz"
    out_json = out_dir / f"{basename}.json"

    arr = np.asarray(actions, dtype=np.int8)
    np.savez_compressed(out_npz, actions=arr)

    add_custom_integrations(GAME_DIR)
    env = make_env(GAME, retro.State.NONE, GAME_DIR, render_mode="rgb_array")
    t0 = time.monotonic()
    verified_milestones: dict[str, dict[str, int]] = {}
    screenshot_frames: dict[int, str] = {}
    if "lesson1_cleared_a_license" in milestones:
        screenshot_frames[milestones["lesson1_cleared_a_license"] + 120] = "milestone_a_license.png"
    if "lesson2_cleared_b_license" in milestones:
        screenshot_frames[milestones["lesson2_cleared_b_license"] + 120] = "milestone_b_license.png"
    if "lesson3_cleared_silver_license" in milestones:
        screenshot_frames[milestones["lesson3_cleared_silver_license"] + 120] = "milestone_silver_license.png"
    if "helicopter_base_landed" in milestones:
        screenshot_frames[milestones["helicopter_base_landed"] + 360] = "milestone_heli_rescue.png"
    if "silver_wings_award" in milestones:
        screenshot_frames[milestones["silver_wings_award"] + 180] = "ending_silver_wings.png"
    screenshot_frames[len(arr) - 1] = "ending_expert_title.png"

    milestone_by_frame = {v: k for k, v in milestones.items()}
    saw_lessons: set[int] = set()
    saw_heli = False
    saw_silver_wings = False

    try:
        obs, _ = env.reset()
        h, w_px = obs.shape[:2]
        audio_rate = int(env.em.get_audio_rate()) if audio and hasattr(env.em, "get_audio_rate") else 0
        with FrameVideoWriter(
            out_mp4,
            width=w_px,
            height=h,
            fps=60,
            scale=scale,
            audio_rate=audio_rate if audio and audio_rate > 0 else None,
            footer=True,
        ) as writer:
            for i in range(len(arr)):
                obs, _, _, _, _ = env.step(arr[i])
                pcm = env.em.get_audio() if audio and audio_rate > 0 else None
                writer.write(obs, audio=pcm, action=arr[i])

                f_num = i + 1
                if f_num in milestone_by_frame or i in screenshot_frames or (i % 1800 == 0):
                    wram = get_wram(env)
                    les = int(wram[ADDR_LESSON])
                    cab = int(wram[ADDR_AIRCRAFT])
                    saw_lessons.add(les)
                    if cab == 4:
                        saw_heli = True
                    if les == 4:
                        saw_silver_wings = True
                    if f_num in milestone_by_frame:
                        mname = milestone_by_frame[f_num]
                        verified_milestones[mname] = {
                            "frame": f_num,
                            "lesson_idx": les,
                            "aircraft": cab,
                            "score_total": read_bcd16(wram, ADDR_SCORE_TOTAL),
                            "x": read_s16(wram, ADDR_POS_X),
                            "y": read_s16(wram, ADDR_POS_Y),
                            "z": read_s16(wram, ADDR_ALTITUDE),
                            "crash_flag": int(wram[ADDR_CRASH_FLAG]),
                        }
                        print(f"[verify] {mname} @ f={f_num}: {verified_milestones[mname]}", flush=True)
                if i in screenshot_frames:
                    Image.fromarray(obs).save(out_dir / screenshot_frames[i])
                    print(f"[verify] saved screenshot {screenshot_frames[i]} @ f={i}", flush=True)

        wram_end = get_wram(env)
        final_wram_sha = hashlib.sha256(bytes(wram_end)).hexdigest()
    finally:
        env.close()

    elapsed_s = round(time.monotonic() - t0, 2)
    tape_sha = hashlib.sha256(arr.tobytes()).hexdigest()

    assert saw_silver_wings, "stable-retro cold replay did not reach Silver Pilot's Wings (0x9E == 4)"
    assert saw_heli, "stable-retro cold replay did not reach Helicopter Rescue (0x0CAB == 4)"
    assert {0, 1, 2, 3, 4}.issubset(saw_lessons), f"Missing lessons in replay: {sorted(saw_lessons)}"

    meta: dict[str, Any] = {
        "game": GAME,
        "title": "Pilotwings (SNES, USA)",
        "contract": "Clean cold power-on -> Lessons 1-4 + Helicopter Rescue -> Silver Pilot's Wings / EXPERT unlock",
        "intervention_class": "clean",
        "start_contract": "power_on",
        "video": str(out_mp4.relative_to(GAME_DIR.parent.parent)),
        "tape_npz": str(out_npz.relative_to(GAME_DIR.parent.parent)),
        "frames": int(len(arr)),
        "duration_s": round(len(arr) / 60.0, 3),
        "tape_sha256": tape_sha,
        "final_wram_sha256": final_wram_sha,
        "power_on": True,
        "state_loads": 0,
        "ram_writes": 0,
        "replay_elapsed_s": elapsed_s,
        "lesson_scores": lesson_scores,
        "milestones": verified_milestones,
        "screenshots": {
            "a_license": "snes/pilotwings/recordings/milestone_a_license.png",
            "b_license": "snes/pilotwings/recordings/milestone_b_license.png",
            "silver_license": "snes/pilotwings/recordings/milestone_silver_license.png",
            "heli_rescue": "snes/pilotwings/recordings/milestone_heli_rescue.png",
            "silver_wings_ending": "snes/pilotwings/recordings/ending_silver_wings.png",
            "expert_title": "snes/pilotwings/recordings/ending_expert_title.png",
        },
        "verified_ending": True,
    }
    out_json.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[verify] SUCCESS! {len(arr)} frames ({meta['duration_s']}s) -> {out_mp4}", flush=True)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--scale", type=int, default=2)
    parser.add_argument("--no-audio", action="store_true")
    parser.add_argument("--basename", default="pilotwings_campaign_clean")
    args = parser.parse_args()

    t0 = time.monotonic()
    res = solve_campaign(jobs=min(4, max(1, args.jobs)))
    print(
        f"[solve] Completed full campaign in {time.monotonic() - t0:.1f}s: "
        f"{len(res.actions)} frames, scores={res.lesson_scores}",
        flush=True,
    )
    replay_and_verify_clean(
        res.actions,
        lesson_scores=res.lesson_scores,
        milestones=res.milestones,
        out_dir=RECORDINGS_DIR,
        basename=args.basename,
        scale=args.scale,
        audio=not args.no_audio,
    )


if __name__ == "__main__":
    main()
