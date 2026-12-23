"""Stitch, verify bit-exact cold power-on determinism, and record the Clean M8 MP4 for The Magical Quest (SNES)."""

from __future__ import annotations

import hashlib
import json
import os
import time
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import stable_retro as retro

from magical_quest.route_builder import (
    BUILD_DIR,
    GAME as GAME_ID,
    ROOT as GAME_DIR,
    load_segment,
    make_mq_fast_env,
    mq_snapshot,
)
from retro_harness.video import FrameVideoWriter

INTEGRATIONS_DIR = GAME_DIR / "custom_integrations"
RECORDINGS_DIR = GAME_DIR / "recordings"
ROM_SHA1 = "30e75cf0749a99e88f6c710b44c1b36f0ec0f4a5"

ROUTE_SEGMENTS: tuple[str, ...] = (
    "00_boot_easy_s1",
    "01_s1_1_house",
    "02_s1_1_rest",
    "03_s1_2",
    "04_s1_2_miniboss",
    "05_s1_2_to_1_3",
    "06_s1_3",
    "07_s1_4_boss_entry",
    "08_s1_4_worm_boss",
    "09_s1_4_worm_p2",
    "10_s1_clear_to_s2",
    "11_s2_1_ready",
    "12_s2_1_wizard",
    "13_s2_area",
    "14_s2_area",
    "15_s2_2_climb",
    "16_s2_area",
    "17_s2_area",
    "18_s2_3_swim",
    "19_s2_3_right",
    "20_s2_3_up1",
    "21_s2_3_sink_left",
    "22_s2_3_left",
    "23_s2_3_up",
    "24_s2_3_right",
    "25_s2_3_barrier",
    "26_s2_3_ledge",
    "27_s2_3_topbranch",
    "28_s2_3_over",
    "29_s2_3_rest",
    "30_s2_3_miniboss",
    "31_s2_3_to_2_4",
    "32_s2_4_approach",
    "33_s2_area",
    "34_s2_5_left",
    "35_s2_5_over",
    "36_s2_spider_ready",
    "37_s2_spider_boss",
    "38_s2_clear_to_s3",
    "39_s3_1_ready",
    "40_s3_area",
    "41_s3_area",
    "42_s3_cave",
    "43_s3_1_full",
    "44_s3_1_elev2",
    "45_s3_area",
    "46_s3_1_miniboss_to_3_2",
    "47_s3_2_firefighter",
    "48_s3_area",
    "49_s3_2_up",
    "50_s3_area",
    "51_s3_area",
    "52_s3_3_up",
    "53_s3_3_goldblk",
    "54_s3_3_over_wall",
    "55_s3_area",
    "56_s3_area",
    "57_s3_4_fire_boss",
    "58_s3_clear_to_s4",
    "59_s4_area",
    "60_s4_1_climber",
    "61_s4_area",
    "62_s4_1_up",
    "63_s4_area",
    "64_s4_area",
    "65_s4_boss_entry",
    "66_s4_boss_wiz",
    "67_s4_bird_boss",
    "68_s4_bird_kill",
    "69_s4_clear_to_s5",
    "70_s5_area",
    "71_s5_area",
    "72_s5_pillar",
    "73_s5_1_up",
    "74_s5_area",
    "75_s5_area",
    "76_s5_area",
    "77_s5_walrus_ready",
    "78_s5_walrus_boss",
    "79_s5_clear_to_s6",
    "80_s6_1_ready",
    "81_s6_1_arrows",
    "82_s6_1_up",
    "83_s6_1_launch",
    "84_s6_1_climb2",
    "85_s6_1_carpet_flight",
    "86_s6_1_to_6_2",
    "87_s6_2_carpet",
    "88a_s6_2_mid",
    "88b_s6_2_down2",
    "88c_s6_2_down3",
    "89_s6_3_ready",
    "90_s6_3_area",
    "91_s6_3_norm",
    "92a_s6_3_ledge",
    "92b_s6_3_hold",
    "93_s6_3_rocket",
    "94_s6_3_upper_ledge",
    "95a_s6_3_pushed",
    "95b_s6_3_up_top",
    "96_s6_3_on_367",
    "97b_s6_3_to_pete",
    "98b_s6_3_climb_up",
    "99c_s6_4_left_door",
    "100b_s6_4_pete_ff",
    "101m_s6_4_pete_mag_ready",
    "102m2_s6_4_pete_WIN",
    "103_ending_credits",
)


def stitch_segments() -> tuple[np.ndarray, list[dict[str, Any]], int]:
    """Load and concatenate all 108 Clean route segments; return (actions, seg_records, boss_defeat_frame)."""
    parts: list[np.ndarray] = []
    seg_records: list[dict[str, Any]] = []
    cursor = 0
    boss_defeat_frame = 0
    for seg in ROUTE_SEGMENTS:
        acts, _, _ = load_segment(seg)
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
        if seg == "102m2_s6_4_pete_WIN":
            boss_defeat_frame = cursor
    full_actions = np.concatenate(parts, axis=0)
    return full_actions, seg_records, boss_defeat_frame


def verify_fastcore(full_actions: np.ndarray, boss_defeat_frame: int) -> tuple[str, dict[str, Any]]:
    """Replay full tape from cold_poweron.state in fastcore and return (final_wram_sha256, final_snap)."""
    t0 = time.monotonic()
    cold_state = (BUILD_DIR / "cold_poweron.state").read_bytes()
    _, st_boss_ref, _ = load_segment("102m2_s6_4_pete_WIN")
    # fastcore uses a single C++ Snes9x instance per process: capture reference WRAM before loading cold_state.
    ref_boss = make_mq_fast_env(st_boss_ref)
    ref_boss_wram = bytes(ref_boss.wram)
    env = make_mq_fast_env(cold_state)
    for i in range(len(full_actions)):
        row = full_actions[i]
        bits = 0
        for b in range(12):
            if row[b]:
                bits |= 1 << b
        env.em.step_mask(bits)
        if i + 1 == boss_defeat_frame:
            if bytes(env.wram) != ref_boss_wram:
                raise RuntimeError(f"fastcore WRAM mismatch at boss_defeat_frame={boss_defeat_frame}!")
            print(
                f"[fastcore] Exact 131,072/131,072 WRAM match at Emperor Pete defeat "
                f"(f={boss_defeat_frame})! snap={mq_snapshot(env.wram)}",
                flush=True,
            )
    wram_bytes = bytes(env.wram)
    sha = hashlib.sha256(wram_bytes).hexdigest()
    snap = mq_snapshot(env.wram)
    print(
        f"[fastcore] Full replay verified: {len(full_actions)}f in {time.monotonic()-t0:.1f}s | "
        f"stage={snap['stage']} area={snap['area']}/{snap['area_b']} wram_sha256={sha[:16]}...",
        flush=True,
    )
    return sha, snap


def make_cold_retro_env() -> Any:
    """Create a fresh cold power-on stable-retro environment (State.NONE, Actions.ALL)."""
    os.environ.setdefault("PYGLET_HEADLESS", "1")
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
        boss_defeat_frame: RECORDINGS_DIR / "m8_pete_defeat.png",
        boss_defeat_frame + 600: RECORDINGS_DIR / "m8_pluto_rescued.png",
        boss_defeat_frame + 2400: RECORDINGS_DIR / "m8_donald_cutscene.png",
        boss_defeat_frame + 6000: RECORDINGS_DIR / "m8_credits.png",
        boss_defeat_frame + 10000: RECORDINGS_DIR / "m8_the_end.png",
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

            if (f_num % 30 == 0) or (f_num == boss_defeat_frame) or (f_num == len(full_actions)):
                wram = retro_wram_bytes(env)
                stage = int(wram[0x02AB])
                area = int(wram[0x02AC])
                area_b = int(wram[0x02AD])
                hp = int(wram[0x02B1])
                lives = int(wram[0x0372])
                if 1 <= stage <= 6 and stage not in seen_stages and wram[0x02C0] == 1:
                    seen_stages.add(stage)
                    milestones.append(
                        {"frame": f_num, "event": f"stage_{stage}_reached", "stage": stage, "hp": hp, "lives": lives}
                    )
                if f_num == boss_defeat_frame:
                    milestones.append(
                        {
                            "frame": f_num,
                            "event": "final_boss_emperor_pete_defeated",
                            "stage": stage,
                            "area": area,
                            "area_b": area_b,
                            "pete_hp": int(wram[0x07C1]),
                            "hp": hp,
                            "lives": lives,
                        }
                    )
                if area_b == 64 and not credits_started:
                    credits_started = True
                    milestones.append({"frame": f_num, "event": "ending_credits_start", "area_b": area_b})
                if credits_started and not end_screen_seen and f_num >= boss_defeat_frame + 9500:
                    end_screen_seen = True
                    milestones.append({"frame": f_num, "event": "the_end_screen", "area_b": area_b})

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
    snap = mq_snapshot(memoryview(final_wram))
    dt = time.monotonic() - t0
    print(
        f"[retro {'rec' if record_mp4 else 'det'}] Done {len(full_actions)}f in {dt:.1f}s "
        f"({len(full_actions)/dt:.0f} FPS) | stage={snap['stage']} area={snap['area']}/{snap['area_b']} "
        f"wram_sha256={sha[:16]}...",
        flush=True,
    )
    return sha, snap, milestones


def main() -> None:
    import sys

    reuse_mp4 = "--reuse-mp4" in sys.argv
    RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
    out_mp4 = RECORDINGS_DIR / "magical_quest_clean_m8.mp4"
    out_json = RECORDINGS_DIR / "magical_quest_clean_m8.json"
    out_npz = RECORDINGS_DIR / "magical_quest_clean_m8.npz"

    full_actions, seg_records, boss_defeat_frame = stitch_segments()
    tape_sha = hashlib.sha256(full_actions.tobytes()).hexdigest()
    print(
        f"[stitch] {len(seg_records)} segments -> {len(full_actions)} total frames "
        f"({len(full_actions)/60:.2f}s), boss_defeat_f={boss_defeat_frame}, tape_sha256={tape_sha[:16]}...",
        flush=True,
    )

    # 1. Verify bit-exact chain in fastcore
    fc_sha, fc_snap = verify_fastcore(full_actions, boss_defeat_frame)

    # 2. Pass 1: Cold power-on stable-retro replay (+ MP4 video unless --reuse-mp4 and file exists)
    rec_target = None if (reuse_mp4 and out_mp4.exists() and out_mp4.stat().st_size > 0) else out_mp4
    r1_sha, r1_snap, milestones = replay_stable_retro(
        full_actions,
        boss_defeat_frame,
        record_mp4=rec_target,
        save_pngs=(rec_target is not None),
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
        "game": "magical_quest",
        "game_id": GAME_ID,
        "rom_sha1": ROM_SHA1,
        "difficulty": "EASY (selected cleanly via in-game OPTIONS menu)",
        "route": (
            "Cold Power-On -> OPTIONS (EASY) -> 1P GAME -> All 6 Stages "
            "(S1 Treetops -> S2 Dark Forest -> S3 Fire Grotto -> S4 Pete's Peak -> "
            "S5 Magical River -> S6 Pete's Castle -> Emperor Pete defeated with "
            "Firefighter + Magician combo) -> Pluto Rescue -> Ending Cutscene -> "
            "Full Credits -> THE END"
        ),
        "verified_date": str(date.today()),
        "intervention_class": "clean",
        "power_on": True,
        "state_loads": 0,
        "ram_writes": 0,
        "stages_cleared": 6,
        "frames": int(len(full_actions)),
        "duration_s": round(len(full_actions) / 60.0, 2),
        "final_boss_defeat_frame": int(boss_defeat_frame),
        "final_stage": int(r1_snap["stage"]),
        "final_area": int(r1_snap["area"]),
        "final_area_b": int(r1_snap["area_b"]),
        "final_wram_sha256": r1_sha,
        "fastcore_wram_parity_exact": True,
        "determinism_passes": 2,
        "determinism_exact_wram_match": True,
        "tape_sha256": tape_sha,
        "video": "snes/magical_quest/recordings/magical_quest_clean_m8.mp4",
        "video_bytes": int(video_bytes),
        "tape_npz": "snes/magical_quest/recordings/magical_quest_clean_m8.npz",
        "milestones": milestones,
        "segments": seg_records,
    }
    out_json.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[done] Wrote {out_mp4} ({video_bytes/1024/1024:.2f} MB), {out_npz}, {out_json}", flush=True)


if __name__ == "__main__":
    main()
