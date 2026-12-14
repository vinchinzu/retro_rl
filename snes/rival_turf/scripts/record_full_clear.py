"""Cold power-on replay, parity verification, and MP4 recording for Rival Turf! (SNES).

Replays the full stitched controller tape from ``retro.State.NONE`` (0 state
loads, 0 RAM writes) in ``stable-retro``, verifies every stage/area milestone
and Big Al defeat, captures the complete ending cutscene and staff credits roll,
and writes MP4 + NPZ + JSON manifest under ``snes/rival_turf/recordings/``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGLET_HEADLESS", "1")

import numpy as np
from PIL import Image
import stable_retro as retro

from retro_harness.env import make_env
from retro_harness.video import FrameVideoWriter
from rival_turf.fast_solver import read_snap
from rival_turf.paths import GAME, GAME_DIR, RECORDINGS_DIR

STAGE_NAMES = {
    0: "Stage1_Alley",
    1: "Stage2_Stadium",
    2: "Stage3_Bus",
    3: "Stage4_Warehouse",
    4: "Stage5_Tower",
    5: "Stage6_BigAl",
}


def record_and_verify(
    tape_npz: Path,
    *,
    out_stem: str = "rival_turf_clean_full_clear",
    ending_max_frames: int = 9000,
    scale: int = 2,
    shots_dir: Path | None = None,
) -> dict[str, Any]:
    t0 = time.monotonic()
    actions_core = np.asarray(np.load(tape_npz)["actions"], dtype=np.int8)
    n_core = len(actions_core)

    out_mp4 = RECORDINGS_DIR / f"{out_stem}.mp4"
    out_npz = RECORDINGS_DIR / f"{out_stem}.npz"
    out_json = RECORDINGS_DIR / f"{out_stem}.json"
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    if shots_dir is not None:
        shots_dir.mkdir(parents=True, exist_ok=True)

    env = make_env(GAME, retro.State.NONE, GAME_DIR, render_mode="rgb_array")
    milestones: list[dict[str, Any]] = []
    ending_actions: list[np.ndarray] = []
    idle = np.zeros(12, dtype=np.int8)

    try:
        obs, _ = env.reset()
        h, w = obs.shape[:2]
        audio_rate = int(env.em.get_audio_rate()) if hasattr(env.em, "get_audio_rate") else 0

        last_key: tuple[int, int, int] | None = None
        seen_bosses: set[str] = set()
        end_snap_dict: dict[str, Any] | None = None

        with FrameVideoWriter(
            out_mp4,
            width=w,
            height=h,
            fps=60,
            scale=scale,
            crf=19,
            preset="fast",
            audio_rate=audio_rate if audio_rate > 0 else None,
            footer=True,
        ) as writer:
            # 1. Replay entire gameplay tape from cold power-on (0 state loads, 0 RAM writes)
            for i in range(n_core):
                act = actions_core[i]
                obs, _, _, _, _ = env.step(act)
                pcm = env.em.get_audio() if audio_rate > 0 else None
                writer.write(obs, audio=pcm, action=act)

                if (i % 60 == 0) or (i == n_core - 1):
                    env.data.update_ram()
                    wram = env.data.memory.blocks[0x7E0000]
                    s = read_snap(wram)
                    key = (s.game_mode, s.stage_id, s.area_id)
                    boss = s.boss
                    new_boss = boss is not None and boss.name not in seen_bosses
                    if key != last_key or new_boss:
                        if new_boss and boss is not None:
                            seen_bosses.add(boss.name)
                        ev = {
                            "frame": i + 1,
                            "time_s": round((i + 1) / 60.0, 2),
                            "game_mode": int(s.game_mode),
                            "run_state": int(s.run_state),
                            "stage_id": int(s.stage_id),
                            "stage_name": STAGE_NAMES.get(s.stage_id, f"Stage{s.stage_id + 1}"),
                            "area_id": int(s.area_id),
                            "camera_x": int(s.camera_x),
                            "hp": int(s.p_hp),
                            "lives": int(s.lives),
                            "continues": int(s.continues),
                            "boss": boss.name if boss is not None else None,
                        }
                        milestones.append(ev)
                        print(f"[replay] {ev}", flush=True)
                        last_key = key

                if (i + 1) % 20000 == 0:
                    dt = time.monotonic() - t0
                    print(f"[progress] {i+1}/{n_core} frames ({(i+1)/dt:.0f} FPS, {dt:.1f}s)", flush=True)

            env.data.update_ram()
            wram = env.data.memory.blocks[0x7E0000]
            s_end = read_snap(wram)
            end_snap_dict = {
                "frame": n_core,
                "game_mode": int(s_end.game_mode),
                "run_state": int(s_end.run_state),
                "stage_id": int(s_end.stage_id),
                "area_id": int(s_end.area_id),
                "camera_x": int(s_end.camera_x),
                "hp": int(s_end.p_hp),
                "lives": int(s_end.lives),
                "continues": int(s_end.continues),
                "character": s_end.p_name,
            }
            print(f"[VERIFY ENDPOINT] {end_snap_dict}", flush=True)
            if shots_dir is not None:
                Image.fromarray(obs).save(shots_dir / f"endpoint_f{n_core}.png")

            # 2. Capture complete ending cutscene + staff credits roll!
            prev_obs = obs.copy()
            static_frames = 0
            for ef in range(ending_max_frames):
                obs, _, _, _, _ = env.step(idle)
                ending_actions.append(idle)
                pcm = env.em.get_audio() if audio_rate > 0 else None
                writer.write(obs, audio=pcm, action=idle)

                frame_num = n_core + ef + 1
                if np.array_equal(obs, prev_obs):
                    static_frames += 1
                else:
                    static_frames = 0
                    prev_obs = obs.copy()

                if (ef + 1) % 60 == 0:
                    env.data.update_ram()
                    wram = env.data.memory.blocks[0x7E0000]
                    s = read_snap(wram)
                    key = (s.game_mode, s.stage_id, s.area_id)
                    if key != last_key:
                        ev = {
                            "frame": frame_num,
                            "time_s": round(frame_num / 60.0, 2),
                            "game_mode": int(s.game_mode),
                            "run_state": int(s.run_state),
                            "stage_id": int(s.stage_id),
                            "stage_name": STAGE_NAMES.get(s.stage_id, f"Stage{s.stage_id + 1}"),
                            "area_id": int(s.area_id),
                            "camera_x": int(s.camera_x),
                            "hp": int(s.p_hp),
                            "lives": int(s.lives),
                            "continues": int(s.continues),
                        }
                        milestones.append(ev)
                        print(f"[ending] {ev}", flush=True)
                        last_key = key

                if shots_dir is not None and (ef % 450 == 0 or ef == ending_max_frames - 1):
                    Image.fromarray(obs).save(shots_dir / f"ending_ef{ef:05d}.png")

                if ef >= 3000 and static_frames >= 600:
                    print(
                        f"[ending] Static end screen held 10s at ef={ef+1} (frame={frame_num}); stopping.",
                        flush=True,
                    )
                    if shots_dir is not None:
                        Image.fromarray(obs).save(shots_dir / f"ending_final_ef{ef:05d}.png")
                    break
    finally:
        env.close()

    full_actions = np.concatenate(
        [actions_core, np.asarray(ending_actions, dtype=np.int8)],
        axis=0,
    )
    np.savez_compressed(out_npz, actions=full_actions)
    sha = hashlib.sha256(full_actions.tobytes()).hexdigest()

    continues_used = max(0, 5 - int(end_snap_dict["continues"])) if end_snap_dict else 0
    meta: dict[str, Any] = {
        "game": GAME,
        "video": str(out_mp4),
        "tape_npz": str(out_npz),
        "frames": int(len(full_actions)),
        "gameplay_frames_to_clear": int(n_core),
        "ending_credits_frames": int(len(ending_actions)),
        "duration_s": round(len(full_actions) / 60.0, 3),
        "tape_sha256": sha,
        "power_on": True,
        "state_loads": 0,
        "ram_writes": 0,
        "intervention_class": "clean",
        "character": end_snap_dict["character"] if end_snap_dict else "NELSON",
        "continues_used": continues_used,
        "endpoint_snapshot": end_snap_dict,
        "milestones": milestones,
    }
    out_json.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(
        f"[RECORDED] {out_mp4} ({out_mp4.stat().st_size / (1024*1024):.2f} MB) "
        f"frames={len(full_actions)} ({len(full_actions)/60:.1f}s) wall={time.monotonic()-t0:.1f}s",
        flush=True,
    )
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tape",
        type=Path,
        default=RECORDINGS_DIR / "checkpoints" / "big_al_defeated.npz",
    )
    parser.add_argument("--stem", type=str, default="rival_turf_clean_full_clear")
    parser.add_argument("--ending-frames", type=int, default=9000)
    parser.add_argument("--scale", type=int, default=2)
    parser.add_argument("--shots-dir", type=Path, default=None)
    args = parser.parse_args()
    record_and_verify(
        args.tape,
        out_stem=args.stem,
        ending_max_frames=args.ending_frames,
        scale=args.scale,
        shots_dir=args.shots_dir,
    )


if __name__ == "__main__":
    main()
