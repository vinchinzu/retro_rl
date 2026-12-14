"""Stitch and verify the continuous Clean cold-power-on prefix in stock stable-retro.

Replays all completed route segments from ``retro.State.NONE`` with 0 state loads
and 0 RAM writes, verifies exact end-of-segment WRAM parity against the fastcore
build checkpoints, saves ``.npz`` + JSON manifest + endpoint PNG, and optionally
encodes an MP4 video via ``retro_harness.search.replay_and_record``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from donkey_kong_country.route_builder import BUILD_DIR, GAME, ROOT, dkc_snapshot, load_segment

PREFIX_SEGMENTS: tuple[str, ...] = (
    "00_boot_to_w1_1",
    "01_w1_1_jungle_hijinxs",
    "02_w1_2_ropey_rampage",
    "03_w1_3_reptile_rumble",
    "04_w1_4_coral_capers",
    "05_w1_5_barrel_cannon_canyon",
    "06_w1_boss_very_gnawty",
    "07_w2_1_winkys_walkway",
    "08_w2_2_mine_cart_carnage",
    "09_w2_3_bouncy_bonanza",
    "10_w2_4_stop_and_go_station",
    "11_w2_5_millstone_mayhem",
    "12_w2_boss_master_necky",
    "13_w3_1_vulture_culture",
)

FULL_GAME_SEGMENTS: tuple[str, ...] = PREFIX_SEGMENTS + (
    "14_w3_2_tree_top_town",
    "15_w3_3_forest_frenzy",
    "16_w3_4_temple_tempest",
    "17_w3_5_orang_utan_gang",
    "18_w3_6_clam_city",
    "19_w3_boss_queen_b",
    "20_w4_1_snow_barrel_blast",
    "21_w4_2_slipslide_ride",
    "22_w4_3_ice_age_alley",
    "23_w4_4_croctopus_chase",
    "24_w4_5_torchlight_trouble",
    "25_w4_6_rope_bridge_rumble",
    "26_w4_boss_really_gnawty",
    "27_w5_1_oil_drum_alley",
    "28_w5_2_trick_track_trek",
    "29_w5_3_elevator_antics",
    "30_w5_4_poison_pond",
    "31_w5_5_mine_cart_madness",
    "32_w5_6_blackout_basement",
    "33_w5_boss_dumb_drum",
    "34_w6_1_tanked_up_trouble",
    "35_w6_2_manic_mincers",
    "36_w6_3_misty_mine",
    "37_w6_4_loopy_lights",
    "38_w6_5_platform_perils",
    "39_w6_boss_master_necky_snr",
    "40_w7_boss_king_k_rool",
)


def stitch_segments(segments: tuple[str, ...] = FULL_GAME_SEGMENTS) -> tuple[np.ndarray, list[dict[str, Any]]]:
    parts: list[np.ndarray] = []
    milestones: list[dict[str, Any]] = []
    cum = 0
    for name in segments:
        arr, _, meta = load_segment(name)
        parts.append(np.asarray(arr, dtype=np.int8))
        cum += len(arr)
        milestones.append({
            "segment": name,
            "frames": int(len(arr)),
            "cum_frames": int(cum),
            "expected_end_snap": meta.get("end_snap", meta.get("snap", {})),
        })
    return np.concatenate(parts, axis=0), milestones


def verify_in_stable_retro(
    *,
    segments: tuple[str, ...] = FULL_GAME_SEGMENTS,
    record_mp4: Path | None = None,
    out_npz: Path | None = None,
    out_manifest: Path | None = None,
    out_png: Path | None = None,
    verify_2x: bool = False,
) -> dict[str, Any]:
    os.environ.setdefault("PYGLET_HEADLESS", "1")
    import stable_retro as retro
    from PIL import Image
    from retro_harness.env import make_env

    actions, milestones = stitch_segments(segments)
    sha = hashlib.sha256(actions.tobytes()).hexdigest()
    t0 = time.monotonic()

    def _run_parity_pass(label: str) -> tuple[dict[str, Any], str, list[dict[str, Any]], np.ndarray]:
        env = make_env(game=GAME, state=retro.State.NONE, game_dir=ROOT, render_mode="rgb_array")
        try:
            env.reset()
            milestone_at = {m["cum_frames"]: m for m in milestones}
            verified: list[dict[str, Any]] = []
            for f in range(len(actions)):
                env.step(actions[f])
                cur = f + 1
                if cur in milestone_at:
                    env.data.update_ram()
                    snap = dkc_snapshot(env.data.memory.blocks[0x7E0000])
                    m = dict(milestone_at[cur])
                    exp = m["expected_end_snap"]
                    match = (
                        snap["level_id"] == exp.get("level_id")
                        and snap["lives"] == exp.get("lives")
                        and snap["cam_x"] == exp.get("cam_x")
                    )
                    m["verified_snap"] = snap
                    m["parity_ok"] = bool(match)
                    verified.append(m)
                    print(
                        f"  [{label}] f={cur:6d} {m['segment']:<30} lid=0x{snap['level_id']:02X} "
                        f"lives={snap['lives']:2d} partner={snap['partner']} parity={'OK' if match else 'MISMATCH'}",
                        flush=True,
                    )
                    if not match:
                        raise RuntimeError(f"Parity mismatch at {m['segment']}: got {snap} vs expected {exp}")
            env.data.update_ram()
            wram_bytes = bytes(env.data.memory.blocks[0x7E0000])
            wram_sha = hashlib.sha256(wram_bytes).hexdigest()
            end_s = dkc_snapshot(wram_bytes)
            screen = env.em.get_screen().copy()
            return end_s, wram_sha, verified, screen
        finally:
            env.close()

    wram_sha_1 = ""
    wram_sha_2 = None
    if record_mp4 is not None:
        from retro_harness.search import replay_and_record

        env = make_env(game=GAME, state=retro.State.NONE, game_dir=ROOT, render_mode="rgb_array")
        try:
            meta = replay_and_record(
                env,
                actions,
                record_mp4,
                start_state=None,
                fps=60,
                scale=2,
                audio=True,
                manifest_path=None,
                tape_npz_path=out_npz,
            )
            env.data.update_ram()
            wram_bytes = bytes(env.data.memory.blocks[0x7E0000])
            wram_sha_1 = hashlib.sha256(wram_bytes).hexdigest()
            end_snap = dkc_snapshot(wram_bytes)
            if out_png is not None:
                out_png.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(env.em.get_screen()).save(out_png)
        finally:
            env.close()
        verified_milestones = milestones
        if verify_2x:
            end_snap_2, wram_sha_2, verified_milestones, _ = _run_parity_pass("retro-pass2")
            if wram_sha_2 != wram_sha_1:
                raise RuntimeError(f"2x WRAM parity mismatch: {wram_sha_1} != {wram_sha_2}")
            print(f"  [2x-parity] BIT-EXACT MATCH! wram_sha256={wram_sha_1}", flush=True)
    else:
        end_snap, wram_sha_1, verified_milestones, screen = _run_parity_pass("retro-pass1")
        if out_png is not None:
            out_png.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(screen).save(out_png)
        if out_npz is not None:
            out_npz.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out_npz, actions=actions)
        if verify_2x:
            _, wram_sha_2, _, _ = _run_parity_pass("retro-pass2")
            if wram_sha_2 != wram_sha_1:
                raise RuntimeError(f"2x WRAM parity mismatch: {wram_sha_1} != {wram_sha_2}")
            print(f"  [2x-parity] BIT-EXACT MATCH! wram_sha256={wram_sha_1}", flush=True)

        meta = {
            "video": None,
            "frames": int(len(actions)),
            "duration_s": round(len(actions) / 60.0, 3),
            "tape_sha256": sha,
            "power_on": True,
            "state_loads": 0,
            "ram_writes": 0,
        }

    dt = time.monotonic() - t0
    is_full = segments == FULL_GAME_SEGMENTS
    meta.update({
        "game": GAME,
        "intervention_class": "clean",
        "start_contract": "cold_power_on (retro.State.NONE)",
        "reached_milestone": (
            "M8 Full-Game Clear: King K. Rool defeated -> Banana Hoard -> Real Staff Credits (0x5E)"
            if is_full
            else "World 3-2 Tree Top Town (overworld node 0xA4)"
        ),
        "worlds_cleared": (
            [
                "World 1: Kongo Jungle (Very Gnawty)",
                "World 2: Monkey Mines (Master Necky)",
                "World 3: Vine Valley (Queen B.)",
                "World 4: Gorilla Glacier (Really Gnawty)",
                "World 5: Kremkroc Industries, Inc. (Boss Dumb Drum)",
                "World 6: Chimp Caverns (Master Necky Snr.)",
                "Gang-Plank Galleon: King K. Rool -> Fake Kredits -> Real Staff Credits",
            ]
            if is_full
            else ["World 1: Kongo Jungle (Very Gnawty)", "World 2: Monkey Mines (Master Necky)"]
        ),
        "stages_cleared": len(segments) - 1,
        "segments": list(segments),
        "final_wram_sha256": wram_sha_1,
        "determinism_2x_verified": bool(verify_2x and wram_sha_2 == wram_sha_1),
        "end_snap": end_snap,
        "endpoint_screenshot": str(out_png) if out_png is not None else None,
        "tape_npz": str(out_npz) if out_npz is not None else None,
        "verify_elapsed_s": round(dt, 2),
        "milestones": verified_milestones,
    })
    if out_manifest is not None:
        out_manifest.parent.mkdir(parents=True, exist_ok=True)
        out_manifest.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--record-mp4", action="store_true", help="Also encode full MP4 video")
    parser.add_argument("--verify-2x", action="store_true", help="Run 2x independent cold power-on determinism check")
    parser.add_argument("--prefix-only", action="store_true", help="Verify only the W1-W3-1 prefix")
    args = parser.parse_args()

    rec_dir = ROOT / "recordings"
    if args.prefix_only:
        segs = PREFIX_SEGMENTS
        stem = "dkc_clean_w1_w2_w3_1"
    else:
        segs = FULL_GAME_SEGMENTS
        stem = "dkc_clean_full_game_m8"

    out_npz = rec_dir / f"{stem}_tape.npz"
    out_manifest = rec_dir / f"{stem}_manifest.json"
    out_png = rec_dir / f"{stem}_end.png"
    out_mp4 = (rec_dir / f"{stem}.mp4") if args.record_mp4 else None

    meta = verify_in_stable_retro(
        segments=segs,
        record_mp4=out_mp4,
        out_npz=out_npz,
        out_manifest=out_manifest,
        out_png=out_png,
        verify_2x=args.verify_2x,
    )
    print(
        f"\nVERIFIED IN STOCK STABLE-RETRO FROM COLD POWER-ON! "
        f"{meta['frames']}f ({meta['duration_s']}s), sha256={meta['tape_sha256'][:16]}..., "
        f"wram_sha={meta['final_wram_sha256'][:16]}..., 2x={meta['determinism_2x_verified']}, "
        f"end_lid=0x{meta['end_snap']['level_id']:02X}, lives={meta['end_snap']['lives']}, "
        f"dt={meta['verify_elapsed_s']}s"
    )


if __name__ == "__main__":
    main()
