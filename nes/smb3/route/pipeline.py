"""Tape stitching, checkpoint persistence, and cold power-on replay for SMB3."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np

os.environ.setdefault("PYGLET_HEADLESS", "1")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from smb3.paths import GAME, GAME_DIR, RECORDINGS_DIR
from retro_harness.env import make_env, reset_obs
from retro_harness.search import RetroGameFactory, replay_and_record
from retro_harness.segment_runner import configure_headless, save_rgb_png

ROUTE_DIR = Path(__file__).resolve().parent
TAPES_DIR = ROUTE_DIR / "tapes"
STATES_DIR = ROUTE_DIR / "states"
SNAPS_DIR = ROUTE_DIR / "snaps"


def factory() -> RetroGameFactory:
    return RetroGameFactory(GAME, game_dir=GAME_DIR, state=None)


def make_smb3_env(*, render_mode: str | None = None):
    import retro

    configure_headless()
    return make_env(GAME, retro.State.NONE, GAME_DIR, render_mode=render_mode)


def save_segment(name: str, actions: np.ndarray, state_bytes: bytes | None = None) -> Path:
    TAPES_DIR.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(actions, dtype=np.int8)
    assert arr.ndim == 2 and arr.shape[1] == 9, f"bad shape {arr.shape}"
    tape_path = TAPES_DIR / f"{name}.npy"
    np.save(tape_path, arr)
    if state_bytes is not None:
        STATES_DIR.mkdir(parents=True, exist_ok=True)
        (STATES_DIR / f"{name}.state").write_bytes(state_bytes)
    return tape_path


def load_tape(name: str) -> np.ndarray:
    return np.load(TAPES_DIR / f"{name}.npy").astype(np.int8, copy=False)


def load_state(name: str) -> bytes:
    return (STATES_DIR / f"{name}.state").read_bytes()


def concat_tapes(names: Sequence[str]) -> np.ndarray:
    parts = [load_tape(n) for n in names]
    if not parts:
        return np.zeros((0, 9), dtype=np.int8)
    return np.concatenate(parts, axis=0).astype(np.int8, copy=False)


def replay_from_power_on(
    names: Sequence[str],
    *,
    save_final_state_as: str | None = None,
    snap_path: Path | None = None,
) -> tuple[bytes, np.ndarray, np.ndarray, int]:
    """Replay stitched tapes cleanly from retro.State.NONE (0 state loads, 0 RAM writes)."""
    actions = concat_tapes(names)
    env = make_smb3_env(render_mode="rgb_array" if snap_path else None)
    try:
        obs, _ = reset_obs(env)
        em = env.em
        for i in range(len(actions)):
            em.set_button_mask(actions[i])
            em.step()
        env.data.update_ram()
        ram = env.get_ram().copy()
        obs = em.get_screen().copy()
        state = em.get_state()
        if save_final_state_as is not None:
            STATES_DIR.mkdir(parents=True, exist_ok=True)
            (STATES_DIR / f"{save_final_state_as}.state").write_bytes(state)
        if snap_path is not None:
            snap_path.parent.mkdir(parents=True, exist_ok=True)
            save_rgb_png(obs, snap_path)
        return state, ram, obs, len(actions)
    finally:
        env.close()


def record_clean_run(
    names: Sequence[str],
    out_mp4: Path,
    manifest_path: Path,
    tape_npz_path: Path,
    *,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    actions = concat_tapes(names)
    env = make_smb3_env(render_mode="rgb_array")
    try:
        return replay_and_record(
            env,
            actions,
            out_mp4,
            start_state=None,
            fps=60,
            scale=2,
            audio=True,
            manifest_path=manifest_path,
            tape_npz_path=tape_npz_path,
            extra_meta=extra_meta,
        )
    finally:
        env.close()
