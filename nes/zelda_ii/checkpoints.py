"""Resumable checkpoint storage and fastcore helpers for Zelda II (NES).

All checkpoints live under ``nes/zelda_ii/recordings/checkpoints/``.
Each checkpoint stores:
- ``<name>.npz``: cumulative Clean action tape from cold power-on (``(N, 9)`` int8)
- ``<name>.state``: fastcore state bytes at frame ``N`` (for fast resuming)
- ``<name>.json``: summary metadata (frames, RAM snapshot, split timings)

Final M7 verification replays the concatenated action tape from cold power-on
with zero mid-run state loads and zero RAM writes.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from retro_harness.fastcore.nes import make_nes_env
from retro_harness.nes_campaign import dump_stall_png
from retro_harness.search import _row_to_mask, chord

from zelda_ii.paths import INTEGRATION_DIR, RECORDINGS_DIR
from zelda_ii.ram import read_snapshot

ROM_PATH = INTEGRATION_DIR / "rom.nes"
CHECKPOINTS_DIR = RECORDINGS_DIR / "checkpoints"
STALL_DIR = RECORDINGS_DIR / "stalls"


def sanitize_nes_row(row: np.ndarray) -> np.ndarray:
    """Return a legal 9-button NES row with no opposing D-pad (L+R or U+D)."""
    arr = np.asarray(row, dtype=np.int8).ravel().copy()
    if len(arr) != 9:
        out = np.zeros(9, dtype=np.int8)
        n = min(9, len(arr))
        out[:n] = arr[:n]
        arr = out
    arr[1] = 0  # NULL bit
    if arr[4] and arr[5]:  # UP + DOWN
        arr[4] = 0
        arr[5] = 0
    if arr[6] and arr[7]:  # LEFT + RIGHT
        arr[6] = 0
        arr[7] = 0
    return arr


class TapeRecorder:
    """Steps a fastcore NES env while recording legal Clean 9-button actions."""

    def __init__(self, env: Any, prefix_actions: np.ndarray | None = None) -> None:
        self.env = env
        self._chunks: list[np.ndarray] = []
        if prefix_actions is not None and len(prefix_actions) > 0:
            self._chunks.append(np.ascontiguousarray(prefix_actions, dtype=np.int8))
        self._buf: list[np.ndarray] = []

    @property
    def frames(self) -> int:
        return sum(len(c) for c in self._chunks) + len(self._buf)

    def step_row(self, row: np.ndarray) -> None:
        legal = sanitize_nes_row(row)
        self.env.em.step_mask(_row_to_mask(legal))
        self._buf.append(legal)

    def step_chord(self, text: str, frames: int = 1) -> None:
        row = sanitize_nes_row(chord(text, system="nes"))
        mask = _row_to_mask(row)
        if frames == 1:
            self.env.em.step_mask(mask)
            self._buf.append(row)
        elif frames > 1:
            self.env.em.run_masks([mask], frames, 0)
            self._buf.extend([row] * frames)

    def step_actions(self, actions: np.ndarray) -> None:
        arr = np.ascontiguousarray(actions, dtype=np.int8)
        if len(arr) == 0:
            return
        # Ensure all rows are legal
        for i in range(len(arr)):
            arr[i] = sanitize_nes_row(arr[i])
        masks = np.array([_row_to_mask(r) for r in arr], dtype=np.uint16)
        self.env.em.run_masks(masks, len(masks), 0)
        if self._buf:
            self._chunks.append(np.stack(self._buf, axis=0))
            self._buf.clear()
        self._chunks.append(arr)

    def idle(self, frames: int = 1) -> None:
        self.step_chord("-", frames=frames)

    def read_ram(self) -> bytes:
        return self.env.read_ram()

    def get_state(self) -> bytes:
        return self.env.em.get_state()

    def set_state(self, state: bytes) -> None:
        self.env.em.set_state(state)

    def to_array(self) -> np.ndarray:
        parts = list(self._chunks)
        if self._buf:
            parts.append(np.stack(self._buf, axis=0))
        if not parts:
            return np.zeros((0, 9), dtype=np.int8)
        return np.ascontiguousarray(np.concatenate(parts, axis=0), dtype=np.int8)

    def dump_png(self, name: str) -> Path:
        """Render current frame using this recorder's own env (avoids dual libretro load)."""
        from retro_harness.nes_campaign import save_rgb_png

        STALL_DIR.mkdir(parents=True, exist_ok=True)
        out = STALL_DIR / f"{name}.png"
        saved = self.get_state()
        self.env.em.set_capture(video=True, audio=False)
        self.env._render = True
        self.env.em.step_mask(0)
        rgb = self.env.render()
        self.env._render = False
        self.env.em.set_capture(video=False, audio=False)
        self.set_state(saved)
        if rgb is None:
            raise RuntimeError("dump_png: render returned None")
        return save_rgb_png(rgb, out)


def checkpoint_paths(name: str) -> tuple[Path, Path, Path]:
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    return (
        CHECKPOINTS_DIR / f"{name}.npz",
        CHECKPOINTS_DIR / f"{name}.state",
        CHECKPOINTS_DIR / f"{name}.json",
    )


def save_checkpoint(
    name: str,
    rec: TapeRecorder,
    *,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Save cumulative tape, fastcore state, and RAM summary for ``name``."""
    npz_p, state_p, json_p = checkpoint_paths(name)
    tape = rec.to_array()
    state = rec.get_state()
    ram = rec.read_ram()
    snap = read_snapshot(ram)

    np.savez_compressed(npz_p, actions=tape)
    state_p.write_bytes(state)
    meta: dict[str, Any] = {
        "name": name,
        "frames": int(len(tape)),
        "duration_s": round(len(tape) / 60.0, 2),
        "tape_sha256": hashlib.sha256(tape.tobytes()).hexdigest(),
        "snapshot": snap.as_dict(),
    }
    if extra:
        meta.update(extra)
    json_p.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def load_checkpoint(name: str) -> tuple[Any, TapeRecorder, dict[str, Any]]:
    """Open a fresh fastcore env restored to checkpoint ``name``."""
    npz_p, state_p, json_p = checkpoint_paths(name)
    if not (npz_p.is_file() and state_p.is_file()):
        raise FileNotFoundError(f"Missing checkpoint {name}: {npz_p}")
    tape = np.load(npz_p)["actions"]
    state = state_p.read_bytes()
    meta = json.loads(json_p.read_text(encoding="utf-8")) if json_p.is_file() else {}
    env = make_nes_env(ROM_PATH, render=False, audio=False)
    env.reset()
    env.em.set_state(state)
    rec = TapeRecorder(env, prefix_actions=tape)
    return env, rec, meta


def open_cold_boot() -> tuple[Any, TapeRecorder]:
    """Open a fresh fastcore env at cold power-on."""
    env = make_nes_env(ROM_PATH, render=False, audio=False)
    env.reset()
    return env, TapeRecorder(env)
