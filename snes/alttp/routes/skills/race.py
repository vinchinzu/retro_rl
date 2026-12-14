"""Parallel trial runner for parametric ALttP button routines.

Races ``play_fn(session, job)`` across many parameter settings from one live
snapshot in spawned worker emulators and returns the fastest finishing setting.
Nothing writes RAM.
"""

from __future__ import annotations

import multiprocessing
from typing import Any, Callable, Sequence

import numpy as np

from alttp.ram import AlttpSnapshot, read_snapshot
from alttp.routes.runtime import ControllerSession, make_alttp_env, rollout_jobs


class RolloutSession:
    """Lightweight worker session over a live emulator for trial rollouts."""

    def __init__(self, env: Any) -> None:
        self.env = env
        self.frame: int = 0
        self.frame_count: int = 0
        self.state: AlttpSnapshot = read_snapshot(np.asarray(env.get_ram(), dtype=np.uint8))

    def snapshot(self, *, refresh: bool = True) -> AlttpSnapshot:
        if refresh:
            self.state = read_snapshot(np.asarray(self.env.get_ram(), dtype=np.uint8))
        return self.state

    def step(self, action: Sequence[int] | np.ndarray, reason: str = "") -> AlttpSnapshot:
        del reason
        row = np.asarray(action, dtype=np.int8)
        self.env.step(row)
        self.frame += 1
        self.frame_count = self.frame
        self.state = read_snapshot(np.asarray(self.env.get_ram(), dtype=np.uint8))
        return self.state

    def step_actions(
        self,
        actions: Sequence[Sequence[int]] | np.ndarray,
        reason: str = "",
    ) -> AlttpSnapshot:
        for row in np.asarray(actions, dtype=np.int8):
            self.step(row, reason=reason)
        return self.state


_WORKER: dict[str, Any] = {}


def _init(start: bytes) -> None:
    env = make_alttp_env("NONE")
    env.reset()
    _WORKER["env"] = env
    _WORKER["start"] = start


def _trial(task: tuple[Callable[[RolloutSession, Any], None], Any]) -> int | None:
    play_fn, job = task
    env = _WORKER["env"]
    env.em.set_state(_WORKER["start"])
    session = RolloutSession(env)
    try:
        play_fn(session, job)
    except (RuntimeError, TimeoutError):
        return None
    return session.frame


def race(
    session: ControllerSession,
    play_fn: Callable[[RolloutSession, Any], None],
    param_jobs: Sequence[Any],
    *,
    label: str = "race",
    jobs: int = 0,
) -> tuple[Any, int, int]:
    """Run ``play_fn(rollout_session, job)`` in parallel from ``session``'s state.

    Returns ``(best_job, best_frames, num_clears)``. ``play_fn`` must be a
    top-level picklable callable that raises ``RuntimeError`` or
    ``TimeoutError`` when a trial fails.
    """
    job_list = list(param_jobs)
    if not job_list:
        raise ValueError(f"{label}: param_jobs must be non-empty")
    start = session.save_state()
    workers = min(rollout_jobs(jobs), len(job_list))
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(workers, initializer=_init, initargs=(start,)) as pool:
        frames = pool.map(_trial, [(play_fn, job) for job in job_list])
    clears = [(n, idx) for idx, n in enumerate(frames) if n is not None]
    if not clears:
        raise TimeoutError(
            f"{label}: none of {len(job_list)} trials finished from {session.snapshot()}"
        )
    best_frames, best_idx = min(clears)
    return job_list[best_idx], best_frames, len(clears)


__all__ = ["RolloutSession", "race"]
