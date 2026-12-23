"""Stitch, verify bit-exact cold power-on determinism, and record the Clean M8 MP4 for Joe & Mac (SNES)."""

from __future__ import annotations

import hashlib
import json
import time
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import stable_retro as retro

from joe_and_mac.route_builder import (
    BUILD_DIR,
    GAME as GAME_ID,
    ROOT as GAME_DIR,
    jm_snapshot,
    load_segment,
    make_jm_fast_env,
)
from retro_harness.video import FrameVideoWriter

INTEGRATIONS_DIR = GAME_DIR / "custom_integrations"
RECORDINGS_DIR = GAME_DIR / "recordings"
ROM_SHA1 = "be48f2193ad088b6ea395caeb2d03fa190480418"
ENDING_TRIM_FRAMES = 5400  # Captures Victory -> Full Credits -> ~10s of THE END

ROUTE_SEGMENTS: tuple[str, ...] = (
    "00_boot_easy_s1",
    "01_s1_run_probe",
    "02_s1_boss",
    "02_s1_boss_p2",
    "03_s1_clear_to_ow",
    "04_ow_to_s2",
    "05_s2_run",
    "06_s2_boss",
    "07_s2_clear_to_ow",
    "08_ow_to_s3",
    "09_s3_climb",
    "10_s3_boss",
    "11_s3_clear_to_ow",
    "12_ow_to_s4",
    "13_s4_run",
    "14_s4_boss",
    "13b_s4_run2",
    "14b_s4_boss",
    "15_s4_clear_to_ow",
    "16_ow_to_s5",
    "17_s5_run",
    "17b_s5_wait_boss",
    "18_s5_boss",
    "18b_s5_boss_p2",
    "18c_s5_boss_p3",
    "19_s5_clear_to_ow",
    "20_ow_to_s6",
    "21_s6_run",
    "21b_s6_chute",
    "21c_s6_run2",
    "21d_s6_wait_boss",
    "22_s6_boss",
    "23_s6_clear_to_ow",
    "24_ow_to_s7",
    "25_s7_run",
    "26_s7_boss",
    "27_s7_clear_to_ow",
    "28_ow_to_s8",
    "29_s8_run",
    "30_s8_boss",
    "31_s8_clear_to_ow",
    "32_ow_to_s9",
    "33_s9_run",
    "33b_s9_run2",
    "34a_s9_wait",
    "34_s9_boss",
    "35_s9_clear_to_ow",
    "36_ow_to_s10",
    "37_s10_run",
    "38_s10_boss",
    "39_s10_clear_to_ow",
    "40_ow_to_s11",
    "41_s11_run",
    "41b_s11_wait",
    "42_s11_boss1",
    "42b_s11_to_s12",
    "43_s12_run",
    "44a_s12_wait",
    "44_s12_p1",
    "44b_s12_devil_wait",
    "45_final_boss",
    "45b_s12_blue_wait",
    "46_blue_devil",
    "47_ending_credits",
)


def stitch_segments() -> tuple[np.ndarray, list[dict[str, Any]], int]:
    """Load and concatenate all 64 Clean route segments; return (actions, seg_records, boss_defeat_frame)."""
    parts: list[np.ndarray] = []
    seg_records: list[dict[str, Any]] = []
    cursor = 0
    boss_defeat_frame = 0
    for seg in ROUTE_SEGMENTS:
        acts, _, _ = load_segment(seg)
        if seg == "47_ending_credits":
            acts = acts[:ENDING_TRIM_FRAMES]
        arr = np.asarray(acts, dtype=np.int8)
        parts.append(arr)
        seg_records.append(
            {
                "segment": seg,
                "start_frame": cursor,
                "frames": int(len(arr)),
                "end_frame": cursor + int(len(arr)),
            }
        )
        cursor += int(len(arr))
        if seg == "46_blue_devil":
            boss_defeat_frame = cursor
    full_actions = np.concatenate(parts, axis=0)
    return full_actions, seg_records, boss_defeat_frame


def verify_fastcore(full_actions: np.ndarray, boss_defeat_frame: int) -> tuple[str, dict[str, Any]]:
    """Replay full tape from cold_poweron.state in fastcore and return (final_wram_sha256, final_snap)."""
    t0 = time.monotonic()
    cold_state = (BUILD_DIR / "cold_poweron.state").read_bytes()
    env = make_jm_fast_env(cold_state)
    # Capture reference WRAM before replaying from cold_state: fastcore shares one global C core per process.
    _, st_boss_ref, _ = load_segment("46_blue_devil")
    if not env.em.set_state(st_boss_ref):
        raise RuntimeError("verify_fastcore: failed to load 46_blue_devil reference state")
    ref_boss_wram = bytes(env.wram)
    if not env.em.set_state(cold_state):
        raise RuntimeError("verify_fastcore: failed to load cold_poweron.state")
    for i in range(len(full_actions)):
        env.step(full_actions[i])
        if i + 1 == boss_defeat_frame:
            if bytes(env.wram) != ref_boss_wram:
                raise RuntimeError(f"fastcore WRAM mismatch at boss_defeat_frame={boss_defeat_frame}!")
            print(
                f"[fastcore] Exact WRAM match at Blue Devil defeat (f={boss_defeat_frame})! "
                f"snap={jm_snapshot(env.wram)}",
                flush=True,
            )
    wram_bytes = bytes(env.wram)
    sha = hashlib.sha256(wram_bytes).hexdigest()
    snap = jm_snapshot(env.wram)
    print(
        f"[fastcore] Full replay verified: {len(full_actions)}f in {time.monotonic()-t0:.1f}s | "
        f"final_mode={snap['mode']} wram_sha256={sha[:16]}...",
        flush=True,
    )
    return sha, snap


def make_cold_retro_env() -> Any:
    """Create a fresh cold power-on stable-retro environment (retro.State.NONE)."""
    retro.data.Integrations.add_custom_path(str(INTEGRATIONS_DIR))
    return retro.make(
        GAME_ID,
        state=retro.State.NONE,
        inttype=retro.data.Integrations.CUSTOM_ONLY,
        use_restricted_actions=retro.Actions.ALL,
        render_mode=None,
    )


def retro_wram_bytes(env: Any) -> bytes:
    """Extract the 128 KiB SNES WRAM ($7E0000) block from stable-retro."""
    env.data.update_ram()
    return bytes(env.data.memory.blocks[0x7E0000])


def replay_stable_retro(
    full_actions: np.ndarray,
    boss_defeat_frame: int,
    *,
    record_mp4: Path | None = None,
    save_pngs: bool = False,
) -> tuple[str, dict[str, Any], list[dict[str, Any]]]:
    """Replay full tape from cold power-on (retro.State.NONE, 0 loads, 0 RAM writes) in stable-retro."""
    t0 = time.monotonic()
    env = make_cold_retro_env()
    obs, _ = env.reset()
    h, w = obs.shape[:2]
    audio_rate = int(env.em.get_audio_rate()) if hasattr(env.em, "get_audio_rate") else 0

    milestones: list[dict[str, Any]] = []
    seen_stages: set[int] = set()
    credits_started = False
    end_screen_seen = False

    png_frames = {
        boss_defeat_frame + 600: RECORDINGS_DIR / "m8_final_boss_clear.png",
        boss_defeat_frame + 1000: RECORDINGS_DIR / "m8_credits.png",
        boss_defeat_frame + 4000: RECORDINGS_DIR / "m8_cavewomen_credits.png",
        boss_defeat_frame + 5000: RECORDINGS_DIR / "m8_the_end.png",
    }

    writer_ctx: Any = None
    if record_mp4 is not None:
        record_mp4.parent.mkdir(parents=True, exist_ok=True)
        writer_ctx = FrameVideoWriter(
            record_mp4,
            width=w,
            height=h,
            fps=60,
            scale=2,
            audio_rate=audio_rate if audio_rate > 0 else None,
            footer=True,
        )
        writer_ctx.__enter__()

    try:
        for i in range(len(full_actions)):
            act = full_actions[i]
            obs, _, _, _, _ = env.step(act)
            if writer_ctx is not None:
                pcm = env.em.get_audio() if audio_rate > 0 else None
                writer_ctx.write(obs, audio=pcm, action=act)

            f_num = i + 1
            if save_pngs and f_num in png_frames:
                RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
                Image.fromarray(obs).save(png_frames[f_num])
                print(f"[retro] Saved verification PNG: {png_frames[f_num].name} @ f={f_num}", flush=True)

            # Sample WRAM at stride 15 (and exact key frames) for milestones
            if (f_num % 15 == 0) or (f_num == boss_defeat_frame) or (f_num == len(full_actions)):
                wram = retro_wram_bytes(env)
                mode = wram[0x0081]
                lives = wram[0x0822]
                hp = wram[0x081C]
                if 1 <= mode <= 12 and mode not in seen_stages:
                    seen_stages.add(mode)
                    milestones.append(
                        {"frame": f_num, "event": f"stage_{mode}_start", "stage": mode, "hp": hp, "lives": lives}
                    )
                if f_num == boss_defeat_frame:
                    milestones.append(
                        {
                            "frame": f_num,
                            "event": "final_boss_blue_devil_defeated",
                            "stage": mode,
                            "boss_hp": wram[0x111C],
                            "hp": hp,
                            "lives": lives,
                        }
                    )
                if mode == 28 and not credits_started:
                    credits_started = True
                    milestones.append({"frame": f_num, "event": "ending_credits_start", "mode": mode})
                if credits_started and not end_screen_seen and f_num >= boss_defeat_frame + 4700:
                    end_screen_seen = True
                    milestones.append({"frame": f_num, "event": "the_end_screen", "mode": mode})

            if f_num % 20000 == 0:
                fps_now = f_num / max(0.001, time.monotonic() - t0)
                print(
                    f"[retro {'rec' if record_mp4 else 'det'}] {f_num}/{len(full_actions)}f "
                    f"({100.0*f_num/len(full_actions):.1f}%) @ {fps_now:.0f} FPS",
                    flush=True,
                )
    finally:
        if writer_ctx is not None:
            writer_ctx.__exit__(None, None, None)

    final_wram = retro_wram_bytes(env)
    env.close()
    sha = hashlib.sha256(final_wram).hexdigest()
    snap = jm_snapshot(memoryview(final_wram))
    dt = time.monotonic() - t0
    print(
        f"[retro {'rec' if record_mp4 else 'det'}] Done {len(full_actions)}f in {dt:.1f}s "
        f"({len(full_actions)/dt:.0f} FPS) | mode={snap['mode']} wram_sha256={sha[:16]}...",
        flush=True,
    )
    return sha, snap, milestones


def main() -> None:
    RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
    out_mp4 = RECORDINGS_DIR / "joe_and_mac_clean_m8.mp4"
    out_json = RECORDINGS_DIR / "joe_and_mac_clean_m8.json"
    out_npz = RECORDINGS_DIR / "joe_and_mac_clean_m8.npz"

    full_actions, seg_records, boss_defeat_frame = stitch_segments()
    tape_sha = hashlib.sha256(full_actions.tobytes()).hexdigest()
    print(
        f"[stitch] {len(seg_records)} segments -> {len(full_actions)} total frames "
        f"({len(full_actions)/60:.2f}s), boss_defeat_f={boss_defeat_frame}, tape_sha256={tape_sha[:16]}...",
        flush=True,
    )

    # 1. Verify bit-exact chain in fastcore
    fc_sha, fc_snap = verify_fastcore(full_actions, boss_defeat_frame)

    # 2. Pass 1: Cold power-on stable-retro replay + MP4 video & verification PNGs
    r1_sha, r1_snap, milestones = replay_stable_retro(
        full_actions,
        boss_defeat_frame,
        record_mp4=out_mp4,
        save_pngs=True,
    )
    if r1_sha != fc_sha:
        raise RuntimeError(f"WRAM PARITY MISMATCH! fastcore={fc_sha} vs stable-retro-1={r1_sha}")
    print("[parity] BIT-EXACT 131,072/131,072 WRAM parity between fastcore and stable-retro Pass 1!!", flush=True)

    # 3. Pass 2: Independent cold power-on stable-retro determinism verification
    r2_sha, r2_snap, _ = replay_stable_retro(
        full_actions,
        boss_defeat_frame,
        record_mp4=None,
        save_pngs=False,
    )
    if r2_sha != r1_sha:
        raise RuntimeError(f"DETERMINISM MISMATCH! pass1={r1_sha} vs pass2={r2_sha}")
    print("[determinism] BIT-EXACT match across 2 independent cold power-on stable-retro replays!!", flush=True)

    # 4. Save compressed NPZ action tape & M8 JSON manifest
    np.savez_compressed(out_npz, actions=full_actions)
    video_bytes = out_mp4.stat().st_size

    manifest: dict[str, Any] = {
        "game": "joe_and_mac",
        "game_id": GAME_ID,
        "rom_sha1": ROM_SHA1,
        "difficulty": "EASY (selected cleanly via in-game Option menu)",
        "route": (
            "Cold Power-On -> Option (Easy) -> 1P Game -> All 12 Stages "
            "(S1 T-Rex -> S2 Maneater Plant -> S3 Green Pterodactyl -> S4 Ichthyosaurs -> "
            "S5 Plesiosaur -> S6 Woolly Mammoth -> S7 Red Pterodactyl -> S8 Volcano Boss -> "
            "S9 Ankylosaurus -> S10 Skeleton T-Rex -> S11 Red T-Rex -> S12 T-Rex Belly: "
            "Stone Plant Heads + Red Devil + Fake Cavewoman + True Blue Devil) -> "
            "Cavewomen Rescue -> Full Credits -> THE END"
        ),
        "verified_date": str(date.today()),
        "intervention_class": "clean",
        "power_on": True,
        "state_loads": 0,
        "ram_writes": 0,
        "stages_cleared": 12,
        "frames": int(len(full_actions)),
        "duration_s": round(len(full_actions) / 60.0, 2),
        "final_boss_defeat_frame": int(boss_defeat_frame),
        "final_game_mode": int(r1_snap["mode"]),
        "final_wram_sha256": r1_sha,
        "fastcore_wram_parity_exact": True,
        "determinism_passes": 2,
        "determinism_exact_wram_match": True,
        "tape_sha256": tape_sha,
        "video": "snes/joe_and_mac/recordings/joe_and_mac_clean_m8.mp4",
        "video_bytes": int(video_bytes),
        "tape_npz": "snes/joe_and_mac/recordings/joe_and_mac_clean_m8.npz",
        "milestones": milestones,
        "segments": seg_records,
    }
    out_json.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Wrote MP4 ({video_bytes/1e6:.1f} MB), NPZ, and manifest -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
