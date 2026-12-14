"""Build, verify, and record the Clean cold power-on Knight League Grand Prix run.

Produces:
- ``snes/f_zero/recordings/f_zero_knight_league_poweron_clean.mp4`` (H.264 + AAC)
- ``snes/f_zero/recordings/f_zero_knight_league_poweron_clean.json`` (manifest)
- ``snes/f_zero/recordings/f_zero_knight_league_poweron_clean.npz`` (compressed tape)
- Milestone screenshots under ``snes/f_zero/recordings/knight_league_screens/``
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import stable_retro as retro

from f_zero.knight_league import (
    RACE_NAMES,
    build_knight_league_tape,
    read_s16,
    read_u16,
)
from f_zero.paths import GAME, GAME_DIR, RECORDINGS_DIR, ROMS_DIR
from f_zero.ram import (
    ADDR_FINISH_STATE,
    ADDR_GAMESTATE,
    ADDR_GAMESTATE_SUB,
    ADDR_LAP,
    ADDR_LIVES,
    ADDR_POWER,
    ADDR_RACE_INDEX,
    ADDR_SCORE,
    GAMESTATE_RECORDS,
    GAMESTATE_SUB_RECORDS_MENU,
)
from retro_harness.env import make_env
from retro_harness.segment_runner import save_rgb_png
from retro_harness.video import FrameVideoWriter

DEFAULT_STEM = "f_zero_knight_league_poweron_clean"


def replay_poweron_and_record(
    tape: np.ndarray,
    build_meta: dict[str, Any],
    *,
    out_mp4: Path,
    manifest_path: Path,
    tape_npz_path: Path,
    screens_dir: Path,
    scale: int = 2,
    fps: int = 60,
    audio: bool = True,
) -> dict[str, Any]:
    """Blind cold power-on replay in stable-retro with zero state loads and zero RAM writes."""
    t0 = time.monotonic()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    screens_dir.mkdir(parents=True, exist_ok=True)

    # Frame indices to snapshot during the blind replay
    snap_frames: dict[int, str] = {}
    for r in build_meta["races"]:
        idx = int(r["race_index"])
        snap_frames[int(r["finish_frame"])] = f"race_{idx + 1}_{RACE_NAMES[idx].lower().replace(' ', '_')}_finish.png"
    parade_start = int(build_meta["ending_parade_start_frame"])
    snap_frames[parade_start + 950] = "parade_race1_mute_city.png"
    snap_frames[parade_start + 1500] = "parade_race2_big_blue.png"
    snap_frames[parade_start + 2100] = "parade_race3_sand_ocean.png"
    snap_frames[parade_start + 2700] = "parade_race4_death_wind.png"
    snap_frames[parade_start + 3500] = "parade_race5_silence.png"
    snap_frames[int(build_meta["records_menu_frame"]) + 120] = "records_menu_knight_clear.png"
    snap_frames[len(tape)] = "final_frame.png"

    env = make_env(GAME, retro.State.NONE, GAME_DIR, render_mode="rgb_array")
    saved_screens: list[str] = []
    race_checks: list[dict[str, Any]] = []
    finish_frame_set = {int(r["finish_frame"]): r for r in build_meta["races"]}

    try:
        reset_res = env.reset()
        obs = reset_res[0] if isinstance(reset_res, tuple) else reset_res
        h, w = obs.shape[:2]
        audio_rate = int(env.em.get_audio_rate()) if audio and hasattr(env.em, "get_audio_rate") else 0

        with FrameVideoWriter(
            out_mp4,
            width=w,
            height=h,
            fps=fps,
            scale=scale,
            audio_rate=audio_rate if audio and audio_rate > 0 else None,
            footer=True,
        ) as writer:
            for i in range(len(tape)):
                obs, _, _, _, _ = env.step(tape[i])
                pcm = env.em.get_audio() if audio and audio_rate > 0 else None
                writer.write(obs, audio=pcm, action=tape[i])
                frame_num = i + 1
                if frame_num in finish_frame_set:
                    env.data.update_ram()
                    wram = env.data.memory.blocks[0x7E0000]
                    r_exp = finish_frame_set[frame_num]
                    race_checks.append(
                        {
                            "race_index": r_exp["race_index"],
                            "name": r_exp["name"],
                            "finish_frame": frame_num,
                            "lap": int(wram[ADDR_LAP]),
                            "finish_state": int(wram[ADDR_FINISH_STATE]),
                            "power": read_s16(wram, ADDR_POWER),
                            "score": read_u16(wram, ADDR_SCORE) * 10,
                            "lives": int(wram[ADDR_LIVES]),
                        }
                    )
                if frame_num in snap_frames:
                    p = save_rgb_png(obs, screens_dir / snap_frames[frame_num])
                    saved_screens.append(str(p.relative_to(GAME_DIR)))

        env.data.update_ram()
        final_wram = bytes(env.data.memory.blocks[0x7E0000])
    finally:
        env.close()

    final_wram_sha = hashlib.sha256(final_wram).hexdigest()
    tape_sha = hashlib.sha256(tape.tobytes()).hexdigest()
    np.savez_compressed(tape_npz_path, actions=tape)

    builder_sha = build_meta["builder_final_wram_sha256"]
    parity_ok = final_wram_sha == builder_sha
    records_ok = (
        final_wram[ADDR_GAMESTATE] == GAMESTATE_RECORDS
        and final_wram[ADDR_GAMESTATE_SUB] == GAMESTATE_SUB_RECORDS_MENU
    )

    manifest: dict[str, Any] = {
        "game": "f_zero",
        "integration": GAME,
        "league": "Knight League",
        "difficulty": "Beginner",
        "machine": "Blue Falcon",
        "contract": {
            "start_contract": "power_on",
            "completion_contract": "cup_clear",
            "intervention_class": "clean",
            "power_on": True,
            "state_loads": 0,
            "ram_writes": 0,
        },
        "verified": bool(parity_ok and records_ok and len(race_checks) == 5),
        "builder_backend": build_meta["builder_backend"],
        "blind_replay_wram_match": parity_ok,
        "records_menu_reached": records_ok,
        "video": str(out_mp4.relative_to(GAME_DIR.parent.parent)),
        "tape": str(tape_npz_path.relative_to(GAME_DIR.parent.parent)),
        "frames": int(len(tape)),
        "duration_s": round(len(tape) / float(fps), 3),
        "boot_frames": build_meta["boot_frames"],
        "ending_parade_start_frame": build_meta["ending_parade_start_frame"],
        "records_menu_frame": build_meta["records_menu_frame"],
        "records_hold_frames": build_meta["records_hold_frames"],
        "final_score": read_u16(final_wram, ADDR_SCORE) * 10,
        "final_lives": int(final_wram[ADDR_LIVES]),
        "final_race_index": int(final_wram[ADDR_RACE_INDEX]),
        "final_gamestate": int(final_wram[ADDR_GAMESTATE]),
        "final_gamestate_sub": int(final_wram[ADDR_GAMESTATE_SUB]),
        "tape_sha256": tape_sha,
        "final_wram_sha256": final_wram_sha,
        "builder_final_wram_sha256": builder_sha,
        "races": build_meta["races"],
        "retro_race_checks": race_checks,
        "screenshots": saved_screens,
        "replay_elapsed_s": round(time.monotonic() - t0, 2),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def verify_blind_replay(tape: np.ndarray, expected_wram_sha: str) -> tuple[bool, str]:
    """Run a second independent blind State.NONE replay in stable-retro."""
    env = make_env(GAME, retro.State.NONE, GAME_DIR, render_mode=None)
    try:
        env.reset()
        for i in range(len(tape)):
            env.step(tape[i])
        env.data.update_ram()
        wram = bytes(env.data.memory.blocks[0x7E0000])
    finally:
        env.close()
    sha = hashlib.sha256(wram).hexdigest()
    return sha == expected_wram_sha, sha


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stem", default=DEFAULT_STEM)
    parser.add_argument("--scale", type=int, default=2)
    parser.add_argument("--verify-twice", action="store_true")
    parser.add_argument("--tape-only", action="store_true")
    args = parser.parse_args()

    rom_path = ROMS_DIR / "F-Zero.smc"
    print("Building complete Knight League power-on tape via stable-retro...", flush=True)
    t0 = time.monotonic()
    tape, meta = build_knight_league_tape(rom_path, GAME, GAME_DIR, use_retro=True)
    print(
        f"Built tape: {len(tape)}f ({len(tape)/60:.1f}s gameplay) in {time.monotonic()-t0:.1f}s "
        f"| races={meta['races_cleared']}/5 | score={meta['final_score']} | lives={meta['final_lives']} "
        f"| records_f={meta['records_menu_frame']}",
        flush=True,
    )

    out_mp4 = RECORDINGS_DIR / f"{args.stem}.mp4"
    manifest_path = RECORDINGS_DIR / f"{args.stem}.json"
    tape_npz_path = RECORDINGS_DIR / f"{args.stem}.npz"
    screens_dir = RECORDINGS_DIR / "knight_league_screens"

    if args.tape_only:
        np.savez_compressed(tape_npz_path, actions=tape)
        print(f"Saved tape only: {tape_npz_path}")
        return 0

    print("Replaying blind from State.NONE in stable-retro and encoding MP4...", flush=True)
    manifest = replay_poweron_and_record(
        tape,
        meta,
        out_mp4=out_mp4,
        manifest_path=manifest_path,
        tape_npz_path=tape_npz_path,
        screens_dir=screens_dir,
        scale=args.scale,
    )
    print(
        f"MP4 recorded in {manifest['replay_elapsed_s']}s: {out_mp4} "
        f"| verified={manifest['verified']} | match={manifest['blind_replay_wram_match']} "
        f"| records={manifest['records_menu_reached']} | wram_sha={manifest['final_wram_sha256'][:16]}",
        flush=True,
    )

    if args.verify_twice:
        print("Running second independent blind State.NONE determinism check...", flush=True)
        t2 = time.monotonic()
        ok2, sha2 = verify_blind_replay(tape, manifest["final_wram_sha256"])
        manifest["second_blind_replay_ok"] = ok2
        manifest["second_blind_replay_wram_sha256"] = sha2
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(
            f"Second blind replay in {time.monotonic()-t2:.1f}s: ok={ok2} sha={sha2[:16]}",
            flush=True,
        )
        if not ok2:
            return 1

    return 0 if manifest["verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
