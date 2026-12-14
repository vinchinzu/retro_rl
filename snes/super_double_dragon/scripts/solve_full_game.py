"""Checkpoint-chained Clean full-game solver for Super Double Dragon (SNES).

Starts from cold power-on (``retro.State.NONE``, 0 RAM writes, 0 state loads in
playback) and advances area by area using wave-level micro-segment racing
(8 diverse combat/navigation configs in parallel across 4 ``fastcore`` workers
per chunk), keeping the highest-HP, fewest-deaths pure controller tape.
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from retro_harness.actions import idle_action
from retro_harness.env import make_env
from retro_harness.ram_state import GameMode
from retro_harness.search import SnesFastFactory, race_trials
from retro_harness.segment_runner import configure_headless, save_rgb_png
from super_double_dragon.combat import (
    SegmentTrialResult,
    default_trial_configs,
    extended_trial_configs,
    masks_to_actions,
    trial_worker,
)
from super_double_dragon.menus import boot_to_stage1_script
from super_double_dragon.paths import GAME, GAME_DIR, INTEGRATION_DIR, RECORDINGS_DIR
from super_double_dragon.ram import parse_game_state

CKPT_DIR = RECORDINGS_DIR / "full_run_checkpoints"

# Ordered natural area chain: (name, target_stages, chunk_frames, max_chunks).
SEGMENTS: tuple[tuple[str, frozenset[int], int, int], ...] = (
    ("01_m1_10_to_11", frozenset({0x11}), 2400, 10),
    ("02_m1_11_to_12", frozenset({0x12}), 2400, 8),
    ("03_m1_12_to_13", frozenset({0x13}), 2400, 8),
    ("04_m1_13_to_14", frozenset({0x14}), 2400, 10),
    ("05_m2_14_to_15", frozenset({0x15}), 2400, 10),
    ("06_m2_15_to_16", frozenset({0x16}), 4500, 10),
    ("07_m2_16_to_17", frozenset({0x17}), 2400, 14),
    ("08_m3_17_to_18", frozenset({0x18}), 2400, 10),
    ("09_m3_18_to_19", frozenset({0x19}), 2400, 10),
    ("10_m3_19_to_1a", frozenset({0x1A}), 2400, 10),
    ("11_m3_1a_to_1b", frozenset({0x1B}), 2400, 10),
    ("12_m3_1b_to_1c", frozenset({0x1C}), 2400, 14),
    ("13_m4_1c_to_1d", frozenset({0x1D}), 2400, 14),
    ("14_m5_1d_to_1e", frozenset({0x1E}), 3000, 18),
    ("15_m5_1e_to_1f", frozenset({0x1F}), 3000, 14),
    ("16_m6_1f_to_20", frozenset({0x20}), 2400, 22),
    ("17_m7_20_to_07", frozenset({0x07}), 2000, 55),
)


def _save_state_gz(path: Path, blob: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(blob))


def _load_state_gz(path: Path) -> bytes:
    raw = path.read_bytes()
    return gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw


def _screenshot_state(state_blob: bytes, out_png: Path) -> None:
    env = make_env(GAME, "NONE", GAME_DIR, render_mode="rgb_array")
    try:
        env.reset()
        env.em.set_state(state_blob)
        env.step(np.zeros(12, dtype=np.int8))
        save_rgb_png(env.render(), out_png)
    finally:
        env.close()


def build_boot_checkpoint(ckpt_dir: Path, *, force: bool = False) -> tuple[bytes, np.ndarray]:
    """Boot cleanly from cold power-on (retro.State.NONE) into Mission 1."""
    st_path = ckpt_dir / "00_boot.state"
    npz_path = ckpt_dir / "00_boot.npz"
    if not force and st_path.exists() and npz_path.exists():
        acts = np.load(npz_path)["actions"]
        print(f"[boot] loaded cached {st_path.name} ({len(acts)} frames)", flush=True)
        return _load_state_gz(st_path), acts

    env = make_env(GAME, "NONE", GAME_DIR, render_mode=None)
    try:
        env.reset()
        script = iter(boot_to_stage1_script())
        actions: list[np.ndarray] = []
        entered_at: int | None = None
        for frame in range(3000):
            ram = np.frombuffer(env.data.memory.blocks[0x7E0000], dtype=np.uint8)
            st = parse_game_state(ram, frame=frame)
            if st.mode is GameMode.PLAYING and entered_at is None:
                entered_at = frame
                print(
                    f"[boot] ENTER Mission 1 frame={frame} hp={st.health} lives={st.lives}",
                    flush=True,
                )
                break
            try:
                act = np.asarray(next(script).action, dtype=np.int8)
            except StopIteration:
                act = np.asarray(idle_action(), dtype=np.int8)
            env.step(act)
            actions.append(act)
        if entered_at is None:
            raise RuntimeError("Failed to boot from cold power-on into Mission 1")
        state_blob = env.em.get_state()
        arr = np.stack(actions, axis=0).astype(np.int8)
        _save_state_gz(st_path, state_blob)
        np.savez_compressed(npz_path, actions=arr)
        print(f"[boot] saved {st_path.name} ({len(arr)} frames)", flush=True)
        return state_blob, arr
    finally:
        env.close()


def solve_one_area(
    seg_name: str,
    start_state: bytes,
    targets: frozenset[int],
    factory: SnesFastFactory,
    *,
    chunk_frames: int = 4500,
    max_chunks: int = 8,
    jobs: int = 4,
    stop_on_non_gameplay: bool = False,
) -> tuple[bool, bytes | None, np.ndarray, dict[str, Any]]:
    """Solve one area via chained micro-segment racing across ``jobs`` workers."""
    t0 = time.monotonic()
    state = start_state
    all_masks: list[int] = []
    chosen_cfgs: list[str] = []
    total_lives_lost = 0
    total_credits_used = 0
    reached = False
    last_best: SegmentTrialResult | None = None

    for ch in range(max_chunks):
        cfgs = default_trial_configs(
            max_frames=chunk_frames,
            stall_limit=2400,
            allow_continue=True,
        )
        jobs_list = [(targets, cfg, None, stop_on_non_gameplay) for cfg in cfgs]
        results: list[SegmentTrialResult] = race_trials(
            state, factory, trial_worker, jobs_list, jobs=min(4, jobs)
        )
        results.sort(key=lambda r: r.score, reverse=True)
        best = results[0]
        # Adaptive 2nd pass: if pass 1 lost a life, hit game over, or dropped
        # to low HP without clearing, try 12 extra defensive/phase configs!
        if best.lives_lost > 0 or best.ended_game_over or (not best.reached_target and best.end_hp < 40):
            ext_cfgs = extended_trial_configs(
                max_frames=chunk_frames,
                stall_limit=2400,
                allow_continue=True,
            )
            ext_jobs = [(targets, cfg, None, stop_on_non_gameplay) for cfg in ext_cfgs]
            ext_results: list[SegmentTrialResult] = race_trials(
                state, factory, trial_worker, ext_jobs, jobs=min(4, jobs)
            )
            results.extend(ext_results)
            results.sort(key=lambda r: r.score, reverse=True)
            best = results[0]
        last_best = best
        cleared_n = sum(1 for r in results if r.reached_target)
        print(
            f"  [{seg_name} ch={ch+1}/{max_chunks}] ok={cleared_n}/{len(results)} "
            f"best={best.config_name:9s} f={best.frames:4d} st={best.end_stage:#04x} "
            f"hp={best.end_hp:2d} lv={best.end_lives} cr={best.end_credits} "
            f"lost={best.lives_lost} dmg={best.damage_dealt:3d} k={best.kills} "
            f"pwx={best.end_pwx:4d} pz={best.end_pz:3d} go={int(best.ended_game_over)}",
            flush=True,
        )
        if best.final_state is None or best.ended_game_over:
            break
        all_masks.extend(best.masks)
        chosen_cfgs.append(best.config_name)
        total_lives_lost += best.lives_lost
        total_credits_used += best.credits_used
        state = best.final_state
        if best.reached_target:
            reached = True
            break

    acts = masks_to_actions(all_masks)
    dt = time.monotonic() - t0
    meta = {
        "segment": seg_name,
        "cleared": reached,
        "chunks": len(chosen_cfgs),
        "configs": chosen_cfgs,
        "frames": int(len(acts)),
        "elapsed_s": round(dt, 1),
        "end_stage": last_best.end_stage if last_best else 0,
        "end_hp": last_best.end_hp if last_best else 0,
        "end_lives": last_best.end_lives if last_best else 0,
        "end_credits": last_best.end_credits if last_best else 0,
        "lives_lost": total_lives_lost,
        "credits_used": total_credits_used,
        "end_pwx": last_best.end_pwx if last_best else 0,
        "end_py": last_best.end_py if last_best else 0,
        "end_pz": last_best.end_pz if last_best else 0,
    }
    return reached, state, acts, meta


def solve_segments(
    *,
    ckpt_dir: Path = CKPT_DIR,
    jobs: int = 4,
    force_from: str | None = None,
    stop_after: str | None = None,
) -> dict[str, Any]:
    """Chain clean segments from cold power-on through all listed areas."""
    configure_headless()
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    rom = INTEGRATION_DIR / "rom.sfc"
    factory = SnesFastFactory(rom, skip_dsp=True, idle_loop=0)

    forcing = force_from == "00_boot"
    cur_state, boot_acts = build_boot_checkpoint(ckpt_dir, force=forcing)
    tapes: list[np.ndarray] = [boot_acts]
    summary: list[dict[str, Any]] = [
        {"segment": "00_boot", "frames": int(len(boot_acts)), "cleared": True}
    ]

    for seg_name, targets, chunk_frames, max_chunks in SEGMENTS:
        if force_from == seg_name:
            forcing = True
        st_path = ckpt_dir / f"{seg_name}.state"
        npz_path = ckpt_dir / f"{seg_name}.npz"
        meta_path = ckpt_dir / f"{seg_name}.json"

        if not forcing and st_path.exists() and npz_path.exists() and meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            acts = np.load(npz_path)["actions"]
            cur_state = _load_state_gz(st_path)
            tapes.append(acts)
            summary.append(meta)
            print(
                f"[{seg_name}] cached: f={meta['frames']} hp={meta['end_hp']} "
                f"lv={meta['end_lives']} cr={meta['end_credits']} lost={meta.get('lives_lost', 0)}",
                flush=True,
            )
            if stop_after == seg_name:
                break
            continue

        print(f"[{seg_name}] solving (chunk={chunk_frames}, max_chunks={max_chunks})...", flush=True)
        reached, next_state, acts, meta = solve_one_area(
            seg_name,
            cur_state,
            targets,
            factory,
            chunk_frames=chunk_frames,
            max_chunks=max_chunks,
            jobs=min(4, jobs),
        )
        print(
            f"[{seg_name}] DONE reached={reached} f={meta['frames']} dt={meta['elapsed_s']}s "
            f"st={meta['end_stage']:#04x} hp={meta['end_hp']} lv={meta['end_lives']} "
            f"cr={meta['end_credits']} lost={meta['lives_lost']}",
            flush=True,
        )

        if not reached or next_state is None:
            print(f"[{seg_name}] FAILED! Saving partial state + screenshot.", flush=True)
            if next_state is not None:
                _save_state_gz(ckpt_dir / f"{seg_name}_best_partial.state", next_state)
                _screenshot_state(next_state, ckpt_dir / f"{seg_name}_best_partial.png")
            summary.append(meta)
            break

        _save_state_gz(st_path, next_state)
        np.savez_compressed(npz_path, actions=acts)
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        cur_state = next_state
        tapes.append(acts)
        summary.append(meta)

        if stop_after == seg_name:
            break

    total_frames = sum(len(t) for t in tapes)
    report = {"total_frames": total_frames, "segments": summary}
    (ckpt_dir / "chain_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"Chain finished: total_frames={total_frames}, "
        f"cleared={sum(1 for s in summary if s.get('cleared'))}/{len(summary)}",
        flush=True,
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--force-from", type=str, default=None)
    parser.add_argument("--stop-after", type=str, default=None)
    args = parser.parse_args()
    solve_segments(jobs=min(4, args.jobs), force_from=args.force_from, stop_after=args.stop_after)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
