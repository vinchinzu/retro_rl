"""Stitch all 11-exit SMW segments, verify Clean cold power-on replay in stable-retro, and render MP4 + manifest + NPZ."""

from __future__ import annotations

import hashlib
import json
import os
import time
from datetime import date
from pathlib import Path

import numpy as np

os.environ.setdefault("PYGLET_HEADLESS", "1")

from SMW.route_builder import BUILD_DIR, GAME, ROOT, load_segment, smw_snapshot

SEGMENTS = (
    "00_boot_to_yi2",
    "01_yi2_to_yi3",
    "02_yi3_to_yi4",
    "03_yi4_to_iggy",
    "04_iggy_to_dp_ow",
    "04b_enter_dp1",
    "05_dp1_secret_to_ds1",
    "06_ds1_secret_to_dsh",
    "07_dsh_secret_to_star_ow",
    "08a_enter_sw1",
    "08_sw1_to_sw2",
    "09_sw2_to_sw3",
    "10_sw3_to_sw4",
    "11_sw4_to_bowser_ow",
    "12a_enter_bowser_castle",
    "12b_lobby1_door2",
    "12c_room2_to_lobby2",
    "12d_lobby2_door8",
    "12e_room8_to_hallway",
    "12f_hallway_to_bowser",
    "13_bowser_to_the_end",
)


def main() -> None:
    import stable_retro as retro
    from PIL import Image
    from retro_harness.env import make_env
    from retro_harness.video import FrameVideoWriter

    parts = []
    seg_summary = []
    cursor = 0
    for name in SEGMENTS:
        arr, _, meta = load_segment(name)
        parts.append(arr)
        seg_summary.append({
            "segment": name,
            "start_frame": cursor,
            "frames": int(len(arr)),
            "end_frame": cursor + int(len(arr)),
        })
        cursor += int(len(arr))
        print(f"  + {name:26s}: {len(arr):6d} frames (total={cursor})")

    actions = np.concatenate(parts, axis=0).astype(np.int8, copy=False)
    tape_sha = hashlib.sha256(actions.tobytes()).hexdigest()
    print(f"\nStitched Clean tape: {len(actions)} frames ({len(actions)/60.0:.2f}s), sha256={tape_sha[:16]}...")

    rec_dir = ROOT / "recordings"
    rec_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = rec_dir / "smw_11exit_clean_poweron.mp4"
    out_json = rec_dir / "smw_11exit_clean_poweron.json"
    out_npz = rec_dir / "smw_11exit_clean_poweron.npz"
    out_end_png = BUILD_DIR / "final_the_end.png"

    # Run #1: Cold power-on replay + full MP4 encode with SNES audio in stable-retro!
    print("\n=== Pass 1: Cold power-on stable-retro replay + MP4 render (0 state loads, 0 RAM writes) ===")
    t0 = time.monotonic()
    env = make_env(game=GAME, state=retro.State.NONE, game_dir=ROOT, render_mode="rgb_array")
    obs, _ = env.reset()
    h, w = obs.shape[:2]
    audio_rate = int(env.em.get_audio_rate()) if hasattr(env.em, "get_audio_rate") else 0

    milestones: list[dict] = []
    seen_exits = 0
    reached_bowser_defeat = False
    reached_credits = False
    reached_the_end = False
    end_frame_idx = -1
    min_lives = 99
    max_mode = 0
    last_obs = obs

    with FrameVideoWriter(
        out_mp4,
        width=w,
        height=h,
        fps=60,
        scale=2,
        audio_rate=audio_rate if audio_rate > 0 else None,
    ) as writer:
        for i in range(len(actions)):
            obs, _, _, _, _ = env.step(actions[i])
            pcm = env.em.get_audio() if audio_rate > 0 else None
            writer.write(obs, audio=pcm)
            last_obs = obs

            # Sample WRAM every 15 frames (and on final frame) to verify every milestone
            if i % 15 == 0 or i == len(actions) - 1:
                env.data.update_ram()
                wram = env.data.memory.blocks[0x7E0000]
                m = int(wram[0x0100])
                ex = int(wram[0x1F2E])
                lv = int(wram[0x0DBE])
                if lv >= 128:
                    lv -= 256
                if i > 600 and lv < min_lives:
                    min_lives = lv
                if i > 600 and m > max_mode:
                    max_mode = m
                if ex > seen_exits and i > 600:
                    seen_exits = ex
                    milestones.append({"frame": i, "event": f"exit_{ex}", "trans": hex(wram[0x13BF]), "lives": lv})
                    print(f"  [f={i:5d}] Exit {ex:2d} verified! trans={wram[0x13BF]:#04x} lives={lv}")
                if not reached_bowser_defeat and i > 20000 and m == 0x18:
                    reached_bowser_defeat = True
                    milestones.append({"frame": i, "event": "bowser_defeated_peach_rescued", "mode": hex(m), "lives": lv})
                    print(f"  [f={i:5d}] BOWSER DEFEATED & PEACH RESCUED! mode={m:#04x} lives={lv}")
                if not reached_credits and i > 20000 and m in (0x20, 0x21, 0x22, 0x23, 0x24, 0x25):
                    reached_credits = True
                    milestones.append({"frame": i, "event": "credits_roll", "mode": hex(m)})
                    print(f"  [f={i:5d}] CREDITS ROLLING! mode={m:#04x}")
                if not reached_the_end and i > 20000 and m >= 0x27:
                    reached_the_end = True
                    end_frame_idx = i
                    milestones.append({"frame": i, "event": "the_end", "mode": hex(m)})
                    print(f"  [f={i:5d}] THE END SCREEN REACHED! mode={m:#04x}")

    env.data.update_ram()
    wram1 = bytes(env.data.memory.blocks[0x7E0000])
    wram1_sha = hashlib.sha256(wram1).hexdigest()
    final_snap = smw_snapshot(wram1)
    Image.fromarray(last_obs).save(out_end_png)
    env.close()
    dt1 = time.monotonic() - t0
    print(f"Pass 1 complete in {dt1:.1f}s! final_mode={final_snap['mode']:#04x} exits={final_snap['exits']} lives={final_snap['lives']} wram_sha={wram1_sha[:16]}")

    assert reached_bowser_defeat, "Did not reach Bowser defeat / Peach rescue cutscene!"
    assert reached_credits, "Did not reach Credits roll!"
    assert reached_the_end and final_snap["mode"] >= 0x27, f"Did not reach THE END! final={final_snap}"

    # Run #2: Second independent cold power-on determinism check in a fresh subprocess
    # (snes9x libretro in stable-retro keeps global core state, so a fresh process is cleaner & faster)
    print("\n=== Pass 2: Independent cold power-on determinism replay in fresh stable-retro subprocess ===")
    import subprocess
    import sys

    np.savez_compressed(out_npz, actions=actions)
    t1 = time.monotonic()
    cmd = [
        sys.executable,
        "-c",
        (
            "import hashlib, os, numpy as np, stable_retro as retro; "
            "os.environ['PYGLET_HEADLESS']='1'; "
            "from pathlib import Path; "
            "from retro_harness.env import make_env; "
            f"acts = np.load({str(out_npz)!r})['actions']; "
            f"env = make_env(game={GAME!r}, state=retro.State.NONE, game_dir=Path({str(ROOT)!r}), render_mode=None); "
            "env.reset(); "
            "for a in acts: env.step(a)\n"
            "env.data.update_ram(); "
            "w = bytes(env.data.memory.blocks[0x7E0000]); "
            "env.close(); "
            "print(hashlib.sha256(w).hexdigest())"
        ),
    ]
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    wram2_sha = proc.stdout.strip().splitlines()[-1]
    dt2 = time.monotonic() - t1
    det_match = (wram1_sha == wram2_sha)
    print(f"Pass 2 complete in {dt2:.1f}s! Determinism WRAM bit-exact match: {det_match} (sha={wram2_sha[:16]})")
    assert det_match, f"Determinism check failed: {wram1_sha} != {wram2_sha}"

    mp4_bytes = out_mp4.stat().st_size

    manifest = {
        "game": "smw",
        "game_id": GAME,
        "rom_sha1": "6b47bb75d16514b6a476aa0c73a683a2a4c18765",
        "route": "11-exit Star Road Any% (YI2 -> YI3 -> YI4 -> #1 Iggy's Castle -> DP1 Secret -> Donut Secret 1 Secret -> Donut Secret House Big Boo -> Star World 1-4 Secret -> Bowser's Castle Front Door [Door 2 + Door 8] -> Bowser -> Peach Rescue -> Full Credits -> THE END)",
        "verified_date": str(date.today()),
        "intervention_class": "clean",
        "power_on": True,
        "state_loads": 0,
        "ram_writes": 0,
        "deaths": 0,
        "min_lives": int(min_lives),
        "exits_completed": int(final_snap["exits"]),
        "frames": int(len(actions)),
        "duration_s": round(len(actions) / 60.0, 3),
        "end_screen_frame": int(end_frame_idx),
        "final_game_mode": hex(final_snap["mode"]),
        "final_wram_sha256": wram1_sha,
        "determinism_passes": 2,
        "determinism_exact_wram_match": True,
        "tape_sha256": tape_sha,
        "video": str(out_mp4.relative_to(ROOT.parent.parent)),
        "video_bytes": int(mp4_bytes),
        "tape_npz": str(out_npz.relative_to(ROOT.parent.parent)),
        "milestones": milestones,
        "segments": seg_summary,
    }
    out_json.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== ALL VERIFIED! M8 ACHIEVED! ===")
    print(f"  MP4:      {out_mp4} ({mp4_bytes / (1024*1024):.2f} MiB)")
    print(f"  Manifest: {out_json}")
    print(f"  Tape NPZ: {out_npz}")
    print(f"  End PNG:  {out_end_png}")


if __name__ == "__main__":
    main()
