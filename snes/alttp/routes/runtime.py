"""Clean live-session runtime and env factory for ALttP route skills.

Read-only WRAM access only: nothing in this module ever writes emulator RAM.
``save_state`` / ``load_state`` exist solely for planning lookahead and are
counted in ``rollout_restores`` so published clean replays can assert zero
restores and zero RAM writes.
"""

from __future__ import annotations

from collections import Counter
import os
from typing import Any, Sequence

import numpy as np

from alttp.paths import GAME, GAME_DIR
from alttp.ram import AlttpInventory, AlttpSnapshot, read_inventory, read_snapshot
from retro_harness.env import make_env

SNES_BUTTON_COUNT = 12


def make_alttp_env(
    state: str = "NONE",
    region: str = "us",
    *,
    render_mode: str | None = None,
) -> Any:
    """Create a standalone headless ``Zelda3-Snes`` stable-retro environment."""
    if region.lower() != "us":
        raise ValueError(f"unsupported ALttP region {region!r}; only 'us' is integrated")
    return make_env(GAME, state, GAME_DIR, render_mode=render_mode)


def rollout_jobs(jobs: int = 0) -> int:
    """Default parallel worker count leaving headroom on multi-core hosts."""
    if jobs > 0:
        return int(jobs)
    cores = os.cpu_count() or 4
    return max(1, min(28, cores - 4))


class ControllerSession:
    """Live ALttP session recording SNES-12 inputs with read-only WRAM access."""

    def __init__(self, env: Any, *, track_actions: bool = True) -> None:
        self.env = env
        self.track_actions = bool(track_actions)
        self.frame_count: int = 0
        self.rollout_restores: int = 0
        self.action_reasons: Counter[str] = Counter()
        self._actions: list[np.ndarray] = []
        self._cache: AlttpSnapshot | None = None

    @property
    def frame(self) -> int:
        """Alias for ``frame_count`` matching shared route skill protocols."""
        return self.frame_count

    @property
    def state(self) -> AlttpSnapshot:
        """Cached read-only snapshot (populated lazily on first read)."""
        return self.snapshot(refresh=False)

    @property
    def actions(self) -> np.ndarray:
        """Recorded SNES-12 actions as an ``(N, 12)`` ``int8`` array."""
        return self.recorded_actions()

    def recorded_actions(self) -> np.ndarray:
        """Return a copy of all recorded SNES-12 actions, shape ``(N, 12)`` int8."""
        if not self._actions:
            return np.zeros((0, SNES_BUTTON_COUNT), dtype=np.int8)
        return np.stack(self._actions, axis=0).astype(np.int8, copy=True)

    def wram(self) -> bytes:
        """Read-only 128 KiB live WRAM block (``$7E0000..$7FFFFF``)."""
        data = getattr(self.env, "data", None)
        memory = getattr(data, "memory", None)
        blocks = getattr(memory, "blocks", None)
        if blocks is not None and 0x7E0000 in blocks:
            return blocks[0x7E0000]
        return bytes(np.asarray(self.env.get_ram(), dtype=np.uint8))

    def snapshot(self, *, refresh: bool = True) -> AlttpSnapshot:
        """Read an :class:`~alttp.ram.AlttpSnapshot` without modifying RAM."""
        if refresh or self._cache is None:
            ram = np.asarray(self.env.get_ram(), dtype=np.uint8)
            self._cache = read_snapshot(ram)
        return self._cache

    def inventory(self) -> AlttpInventory:
        """Read the save-block :class:`~alttp.ram.AlttpInventory` (read-only)."""
        ram = np.asarray(self.env.get_ram(), dtype=np.uint8)
        return read_inventory(ram)

    def step(
        self,
        action: Sequence[int] | np.ndarray,
        reason: str = "",
    ) -> AlttpSnapshot:
        """Advance one frame, record the SNES-12 action, and return snapshot."""
        row = np.asarray(action, dtype=np.int8)
        if row.shape != (SNES_BUTTON_COUNT,):
            raise ValueError(
                f"expected SNES-12 action of shape ({SNES_BUTTON_COUNT},), got {row.shape}"
            )
        self.env.step(row)
        self.frame_count += 1
        if self.track_actions:
            self._actions.append(row.copy())
        if reason:
            self.action_reasons[reason] += 1
        self._cache = None
        return self.snapshot(refresh=True)

    def step_actions(
        self,
        actions: Sequence[Sequence[int]] | np.ndarray,
        reason: str = "",
    ) -> AlttpSnapshot:
        """Play a sequence of SNES-12 action rows through :meth:`step`."""
        arr = np.asarray(actions, dtype=np.int8)
        if arr.size == 0:
            return self.snapshot(refresh=False)
        if arr.ndim != 2 or arr.shape[1] != SNES_BUTTON_COUNT:
            raise ValueError(
                f"expected actions of shape (N, {SNES_BUTTON_COUNT}), got {arr.shape}"
            )
        snap = self.snapshot(refresh=False)
        for row in arr:
            snap = self.step(row, reason=reason)
        return snap

    def save_state(self) -> bytes:
        """Capture an emulator state blob for planning/search lookahead."""
        em = getattr(self.env, "em", None)
        if em is None:
            raise RuntimeError("save_state requires a stable-retro env with .em")
        return bytes(em.get_state())

    def load_state(self, blob: bytes) -> AlttpSnapshot:
        """Restore an emulator state blob (planning/rollout lookahead only)."""
        em = getattr(self.env, "em", None)
        if em is None:
            raise RuntimeError("load_state requires a stable-retro env with .em")
        em.set_state(blob)
        self.rollout_restores += 1
        self._cache = None
        return self.snapshot(refresh=True)


__all__ = [
    "ControllerSession",
    "SNES_BUTTON_COUNT",
    "make_alttp_env",
    "rollout_jobs",
]
