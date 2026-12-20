"""Shared NES M7 finalization and stall-diagnostic helpers.

Eliminates duplicated cold-boot verification, ending screenshot capture,
manifest generation, and dual-core parity boilerplate across ``nes/*/``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
from PIL import Image

from retro_harness.fastcore.nes import make_nes_env, replay as dual_core_replay
from retro_harness.search import _row_to_mask


def save_rgb_png(rgb: np.ndarray, out_path: str | Path) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(path)
    return path


def dump_stall_png(rom_path: str | Path, state: bytes, out_path: str | Path) -> Path:
    """Render a single frame from ``state`` to ``out_path`` for visual stall diagnosis."""
    env = make_nes_env(rom_path, render=True, audio=False)
    try:
        env.em.set_state(state)
        env.em.step_mask(0)
        rgb = env.render()
        if rgb is None:
            raise RuntimeError("dump_stall_png: render returned None")
        return save_rgb_png(rgb, out_path)
    finally:
        env.close()


def finalize_nes_m7(
    *,
    game_slug: str,
    game_id: str,
    game_dir: str | Path,
    actions: np.ndarray,
    ending_predicate: Callable[[bytes], bool],
    splits: Mapping[str, Any] | list[dict[str, Any]],
    ending_summary_fn: Callable[[bytes], dict[str, Any]] | None = None,
    screenshot_frames: Mapping[str, int] | None = None,
    extra_manifest: Mapping[str, Any] | None = None,
    verify_dual_core: bool = True,
    replay_jobs: int = 2,
) -> dict[str, Any]:
    """Replay ``actions`` from cold power-on, verify ending, write M7 tape/manifest/PNGs, and dual-core verify."""
    gdir = Path(game_dir).resolve()
    rom_path = gdir / "custom_integrations" / game_id / "rom.nes"
    if not rom_path.is_file():
        raise FileNotFoundError(f"missing NES ROM link: {rom_path}")

    tape = np.ascontiguousarray(actions, dtype=np.int8)
    if tape.ndim != 2 or tape.shape[1] != 9:
        raise ValueError(f"NES tape must have shape (N, 9), got {tape.shape}")
    masks = np.array([_row_to_mask(row) for row in tape], dtype=np.uint16)
    n_frames = int(len(tape))

    rec_dir = gdir / "recordings"
    rec_dir.mkdir(parents=True, exist_ok=True)
    tape_path = rec_dir / f"{game_slug}_full_clean_power_on.npz"
    manifest_path = rec_dir / f"{game_slug}_full_clean_power_on.json"
    ending_png = rec_dir / "ending_credits.png"

    targets: dict[int, list[Path]] = {}
    if screenshot_frames:
        for rel_name, frame_idx in screenshot_frames.items():
            f_clamped = max(1, min(n_frames, int(frame_idx)))
            targets.setdefault(f_clamped, []).append(rec_dir / rel_name)
    targets.setdefault(n_frames, []).append(ending_png)

    captured: dict[str, str] = {}
    env = make_nes_env(rom_path, render=False, audio=False)
    try:
        env.reset()
        cursor = 0
        for stop_f in sorted(targets):
            if stop_f > cursor + 1:
                env.em.run_masks(masks[cursor : stop_f - 1], stop_f - 1 - cursor)
                cursor = stop_f - 1
            if stop_f > cursor:
                env.em.set_capture(video=True, audio=False)
                env._render = True
                env.em.step_mask(int(masks[cursor]))
                rgb = env.render()
                env._render = False
                env.em.set_capture(video=False, audio=False)
                cursor = stop_f
                if rgb is not None:
                    for out_p in targets[stop_f]:
                        save_rgb_png(rgb, out_p)
                        captured[out_p.name] = str(out_p.relative_to(gdir))
        if cursor < n_frames:
            env.em.run_masks(masks[cursor:], n_frames - cursor)
        final_ram = env.get_ram().tobytes()
        eval_ram = env.read_ram()
    finally:
        env.close()

    if not ending_predicate(eval_ram):
        raise RuntimeError(
            f"{game_slug}: ending_predicate failed at frame {n_frames} "
            f"(summary={ending_summary_fn(eval_ram) if ending_summary_fn else None})"
        )

    tape_sha = hashlib.sha256(tape.tobytes()).hexdigest()
    final_ram_sha = hashlib.sha256(final_ram).hexdigest()
    np.savez_compressed(tape_path, actions=tape)

    manifest: dict[str, Any] = {
        "game": game_slug,
        "integration": game_id,
        "maturity": "M7",
        "runtime_observation_class": "Bronze",
        "intervention_class": "Clean",
        "start_contract": "cold_power_on",
        "ram_writes": 0,
        "mid_run_loads": 0,
        "frames": n_frames,
        "duration_s": round(n_frames / 60.0, 2),
        "tape": str(tape_path.relative_to(gdir)),
        "tape_sha256": tape_sha,
        "final_ram_sha256": final_ram_sha,
        "ending_verified": True,
        "ending_evidence": {
            "screenshots": captured,
            "ram_summary": ending_summary_fn(eval_ram) if ending_summary_fn else {},
        },
        "splits": splits,
    }
    if extra_manifest:
        manifest.update(extra_manifest)

    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    if verify_dual_core:
        bad = dual_core_replay([str(tape_path)], jobs=max(1, int(replay_jobs)))
        if bad:
            raise RuntimeError(f"{game_slug}: dual-core replay mismatch on {tape_path}")

    return manifest
