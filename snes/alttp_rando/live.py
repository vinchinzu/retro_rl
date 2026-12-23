"""Strict live real-time guard, opposing-D-pad guard, and execution telemetry for ALTTP Rando.

Enforces the live execution contract at the emulator boundary:
- zero live state restores (``set_state``, ``em.set_state``, ``restore_from``)
- zero live RAM writes (``data.memory.assign``, ``data.set_value``, direct WRAM mutation)
- zero opposing D-pad frames (``UP+DOWN`` or ``LEFT+RIGHT``)
- continuous committed-frame and per-frame wall-clock latency accounting (60 Hz = 16.67 ms/frame)
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import gc
import time
from typing import Any

import numpy as np

from retro_harness.controls import SNES_DOWN, SNES_LEFT, SNES_RIGHT, SNES_UP

from alttp_rando.tape import has_opposing_dpad, sanitize_snes_action

FPS_NOMINAL: float = 60.0
REALTIME_FRAME_MS: float = 16.67
_MASK_UP_DOWN: int = (1 << SNES_UP) | (1 << SNES_DOWN)
_MASK_LEFT_RIGHT: int = (1 << SNES_LEFT) | (1 << SNES_RIGHT)


class LiveRestoreViolation(RuntimeError):
    """Raised when live-mode execution attempts a state restore, RAM write, or illegal input."""


class OpposingDpadViolation(LiveRestoreViolation):
    """Raised when live-mode execution receives simultaneous UP+DOWN or LEFT+RIGHT."""


class _ReadOnlyWramView(np.ndarray):
    """Zero-copy read-only WRAM view that raises :class:`LiveRestoreViolation` on write."""

    def __new__(cls, raw: Any, guard: "LiveGuardEnv | None" = None) -> "_ReadOnlyWramView":
        arr = np.frombuffer(raw, dtype=np.uint8).view(cls)
        arr.setflags(write=False)
        arr._guard = guard
        return arr

    def __array_finalize__(self, obj: Any) -> None:
        if obj is None:
            return
        self._guard = getattr(obj, "_guard", None)

    def __setitem__(self, key: Any, value: Any) -> None:
        guard = getattr(self, "_guard", None)
        if guard is not None:
            guard._ram_write_violation("wram.__setitem__")
        raise LiveRestoreViolation("LiveGuardEnv: direct WRAM write is forbidden in --live mode")


class _ReadOnlyBlocks(Mapping[int, Any]):
    """Read-only mapping over ``env.data.memory.blocks`` forbidding RAM writes."""

    def __init__(self, blocks: Mapping[int, Any], guard: "LiveGuardEnv") -> None:
        self._blocks = blocks
        self._guard = guard

    def __getitem__(self, key: int) -> Any:
        raw = self._blocks[key]
        if isinstance(raw, bytes):
            return raw
        if isinstance(raw, (bytearray, memoryview, np.ndarray)):
            return _ReadOnlyWramView(raw, self._guard)
        return raw

    def __setitem__(self, key: Any, value: Any) -> None:
        self._guard._ram_write_violation(f"data.memory.blocks[{key!r}]")

    def __iter__(self) -> Iterator[int]:
        return iter(self._blocks)

    def __len__(self) -> int:
        return len(self._blocks)


class _LiveGuardMemory:
    """Proxy around ``env.data.memory`` that allows reads and blocks all writes."""

    def __init__(self, memory: Any, guard: "LiveGuardEnv") -> None:
        self._memory = memory
        self._guard = guard

    @property
    def blocks(self) -> Mapping[int, Any]:
        return _ReadOnlyBlocks(self._memory.blocks, self._guard)

    def assign(self, *args: Any, **kwargs: Any) -> None:
        self._guard._ram_write_violation("data.memory.assign")

    def write(self, *args: Any, **kwargs: Any) -> None:
        self._guard._ram_write_violation("data.memory.write")

    def set_value(self, *args: Any, **kwargs: Any) -> None:
        self._guard._ram_write_violation("data.memory.set_value")

    def __setitem__(self, key: Any, value: Any) -> None:
        self._guard._ram_write_violation("data.memory.__setitem__")

    def __getattr__(self, name: str) -> Any:
        return getattr(self._memory, name)


class _LiveGuardData:
    """Proxy around ``env.data`` that forwards RAM sync/reads and blocks RAM writes."""

    def __init__(self, data: Any, guard: "LiveGuardEnv") -> None:
        self._data = data
        self._guard = guard

    @property
    def memory(self) -> _LiveGuardMemory:
        return _LiveGuardMemory(self._data.memory, self._guard)

    def update_ram(self) -> Any:
        fn = getattr(self._data, "update_ram", None)
        return fn() if callable(fn) else None

    def set_value(self, *args: Any, **kwargs: Any) -> None:
        self._guard._ram_write_violation("data.set_value")

    def __getattr__(self, name: str) -> Any:
        return getattr(self._data, name)


class _LiveGuardEmulator:
    """Proxy around ``env.em`` that blocks state restores & RAM writes while timing steps."""

    def __init__(self, em: Any, guard: "LiveGuardEnv") -> None:
        self._em = em
        self._guard = guard

    def set_state(self, *args: Any, **kwargs: Any) -> None:
        self._guard._state_restore_violation("em.set_state")

    def restore_from(self, *args: Any, **kwargs: Any) -> None:
        self._guard._state_restore_violation("em.restore_from")

    def set_value(self, *args: Any, **kwargs: Any) -> None:
        self._guard._ram_write_violation("em.set_value")

    def write_ram(self, *args: Any, **kwargs: Any) -> None:
        self._guard._ram_write_violation("em.write_ram")

    def step(self, *args: Any, **kwargs: Any) -> Any:
        return self._guard._timed_frame(lambda: self._em.step(*args, **kwargs), frames=1)

    def step_mask(self, mask: int, *args: Any, **kwargs: Any) -> Any:
        checked = self._guard._guard_mask(int(mask))
        return self._guard._timed_frame(
            lambda: self._em.step_mask(checked, *args, **kwargs), frames=1
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._em, name)


def _stall_bucket(ms: float) -> str:
    if ms <= 8.0:
        return "le_8ms"
    if ms <= REALTIME_FRAME_MS:
        return "8_to_16_67ms"
    if ms <= 50.0:
        return "16_67_to_50ms"
    if ms <= 200.0:
        return "50_to_200ms"
    return "gt_200ms"


def _empty_stall_histogram() -> dict[str, int]:
    return {
        "le_8ms": 0,
        "8_to_16_67ms": 0,
        "16_67_to_50ms": 0,
        "50_to_200ms": 0,
        "gt_200ms": 0,
    }


class LiveGuardEnv:
    """Strict live-mode emulator wrapper forbidding state restores, RAM writes, and opposing D-pad.

    Tracks committed frames, per-frame wall-clock cadence (``max_frame_stall_ms``,
    ``dropped_realtime_frames``, ``stall_histogram``), and optionally paces frames
    to true 60 Hz (``pace_realtime=True``).
    """

    def __init__(
        self,
        env: Any,
        *,
        clock: Callable[[], float] | None = None,
        sleep: Callable[[float], None] | None = None,
        pace_realtime: bool = False,
        realtime_frame_ms: float = REALTIME_FRAME_MS,
        strict_dpad: bool = True,
    ) -> None:
        if isinstance(env, LiveGuardEnv):
            env = env._env
        self._env = env
        self._clock: Callable[[], float] = clock if clock is not None else time.perf_counter
        self._sleep: Callable[[float], None] = sleep if sleep is not None else time.sleep
        self.pace_realtime: bool = bool(pace_realtime)
        self.realtime_frame_ms: float = float(realtime_frame_ms)
        self.strict_dpad: bool = bool(strict_dpad)

        self.committed_frames: int = 0
        self.state_restores_blocked: int = 0
        self.ram_writes_blocked: int = 0
        self.opposing_dpad_blocked: int = 0
        self.opposing_dpad_sanitized: int = 0

        self.max_frame_stall_ms: float = 0.0
        self.dropped_realtime_frames: int = 0
        self.last_frame_ms: float = 0.0
        self.stall_histogram: dict[str, int] = _empty_stall_histogram()
        self.paced_sleep_s: float = 0.0
        self._last_frame_ts: float | None = None
        self._step_max_frame_stall_ms: float = 0.0
        self._step_dropped_realtime_frames: int = 0
        self._step_start_frames: int = 0
        self._timing_suspended_depth: int = 0
        self._suspend_start_ts: float | None = None
        self.suspended_wall_s: float = 0.0
        self._em_proxy = _LiveGuardEmulator(env.em, self) if hasattr(env, "em") else None
        self._data_proxy = _LiveGuardData(env.data, self) if hasattr(env, "data") else None
        self.gc_frozen_objects: int = 0
        if self.pace_realtime:
            self.freeze_heap()

    def freeze_heap(self) -> int:
        """Freeze setup-time Python objects out of cyclic GC to avoid mid-run stalls."""
        gc.collect()
        gc.freeze()
        self.gc_frozen_objects = gc.get_freeze_count()
        return self.gc_frozen_objects

    def _state_restore_violation(self, op: str) -> None:
        self.state_restores_blocked += 1
        raise LiveRestoreViolation(f"LiveGuardEnv: {op}() is forbidden in --live mode")

    def _ram_write_violation(self, op: str) -> None:
        self.ram_writes_blocked += 1
        raise LiveRestoreViolation(f"LiveGuardEnv: {op}() RAM write is forbidden in --live mode")

    def pause_timing(self) -> None:
        """Pause inter-frame stall timing during offline I/O (e.g. tape save)."""
        if self._timing_suspended_depth == 0:
            self._suspend_start_ts = self._clock()
        self._timing_suspended_depth += 1

    def resume_timing(self) -> None:
        """Resume inter-frame stall timing, excluding the paused interval from cadence."""
        if self._timing_suspended_depth <= 0:
            return
        self._timing_suspended_depth -= 1
        if self._timing_suspended_depth == 0 and self._suspend_start_ts is not None:
            paused_s = max(0.0, self._clock() - self._suspend_start_ts)
            self.suspended_wall_s += paused_s
            if self._last_frame_ts is not None:
                self._last_frame_ts += paused_s
            self._suspend_start_ts = None

    @contextmanager
    def suspend_timing(self) -> Iterator[None]:
        """Context manager excluding offline debug/tape I/O from frame-stall accounting."""
        self.pause_timing()
        try:
            yield
        finally:
            self.resume_timing()

    def _guard_action(self, action: Any) -> Any:
        if has_opposing_dpad(action):
            if self.strict_dpad:
                self.opposing_dpad_blocked += 1
                raise OpposingDpadViolation(
                    "LiveGuardEnv: opposing D-pad input (UP+DOWN or LEFT+RIGHT) is forbidden"
                )
            self.opposing_dpad_sanitized += 1
            return sanitize_snes_action(action)
        return action

    def _guard_mask(self, mask: int) -> int:
        ud = (mask & _MASK_UP_DOWN) == _MASK_UP_DOWN
        lr = (mask & _MASK_LEFT_RIGHT) == _MASK_LEFT_RIGHT
        if ud or lr:
            if self.strict_dpad:
                self.opposing_dpad_blocked += 1
                raise OpposingDpadViolation(
                    "LiveGuardEnv: opposing D-pad bitmask (UP+DOWN or LEFT+RIGHT) is forbidden"
                )
            self.opposing_dpad_sanitized += 1
            if ud:
                mask &= ~_MASK_UP_DOWN
            if lr:
                mask &= ~_MASK_LEFT_RIGHT
        return mask

    def _timed_frame(self, fn: Callable[[], Any], *, frames: int = 1) -> Any:
        t0 = self._clock()
        out = fn()
        t1 = self._clock()
        if frames > 0:
            step_ms = max(0.0, (t1 - t0) * 1000.0)
            if self._last_frame_ts is not None and self._timing_suspended_depth == 0:
                cadence_ms = max(0.0, (t1 - self._last_frame_ts) * 1000.0)
                frame_ms = max(step_ms, cadence_ms)
            else:
                frame_ms = step_ms
            per_frame_ms = frame_ms / frames if frames > 1 else frame_ms
            self.committed_frames += frames
            self.last_frame_ms = frame_ms
            self.stall_histogram[_stall_bucket(per_frame_ms)] += frames
            if frame_ms > self.max_frame_stall_ms:
                self.max_frame_stall_ms = frame_ms
            if frame_ms > self._step_max_frame_stall_ms:
                self._step_max_frame_stall_ms = frame_ms
            if per_frame_ms > self.realtime_frame_ms:
                self.dropped_realtime_frames += frames
                self._step_dropped_realtime_frames += frames

            if self.pace_realtime and self._timing_suspended_depth == 0:
                target_period_s = frames / FPS_NOMINAL
                base_ts = self._last_frame_ts if self._last_frame_ts is not None else t0
                due_ts = base_ts + target_period_s
                rem_s = due_ts - t1
                if rem_s > 0.0:
                    self._sleep(rem_s)
                    self.paced_sleep_s += rem_s
                    self._last_frame_ts = due_ts
                else:
                    self._last_frame_ts = t1
            else:
                self._last_frame_ts = t1
        return out

    def realtime_report(self) -> dict[str, Any]:
        """Return a structured real-time cadence & guard report."""
        return {
            "committed_frames": self.committed_frames,
            "dropped_realtime_frames": self.dropped_realtime_frames,
            "max_frame_stall_ms": round(self.max_frame_stall_ms, 3),
            "pace_realtime": self.pace_realtime,
            "paced_sleep_s": round(self.paced_sleep_s, 4),
            "stall_histogram": dict(self.stall_histogram),
            "state_restores_blocked": self.state_restores_blocked,
            "ram_writes_blocked": self.ram_writes_blocked,
            "opposing_dpad_blocked": self.opposing_dpad_blocked,
            "opposing_dpad_sanitized": self.opposing_dpad_sanitized,
            "gc_frozen_objects": self.gc_frozen_objects,
        }

    def begin_step_metrics(self) -> None:
        """Reset per-step latency counters while preserving continuous frame cadence."""
        self._step_max_frame_stall_ms = 0.0
        self._step_dropped_realtime_frames = 0
        self._step_start_frames = self.committed_frames

    @property
    def step_max_frame_stall_ms(self) -> float:
        return self._step_max_frame_stall_ms

    @property
    def step_dropped_realtime_frames(self) -> int:
        return self._step_dropped_realtime_frames

    @property
    def step_committed_frames(self) -> int:
        return max(0, self.committed_frames - self._step_start_frames)

    @property
    def em(self) -> Any:
        if self._em_proxy is None:
            raise AttributeError("underlying env has no 'em' attribute")
        return self._em_proxy

    @property
    def data(self) -> Any:
        if self._data_proxy is None:
            raise AttributeError("underlying env has no 'data' attribute")
        return self._data_proxy

    @property
    def wram(self) -> Any:
        raw = getattr(self._env, "wram")
        return _ReadOnlyWramView(raw, self)

    def step(self, action: Any) -> Any:
        checked = self._guard_action(action)
        return self._timed_frame(lambda: self._env.step(checked), frames=1)

    def reset(self, *args: Any, **kwargs: Any) -> Any:
        self._last_frame_ts = None
        return self._env.reset(*args, **kwargs)

    @property
    def unwrapped(self) -> "LiveGuardEnv":
        """Prevent callers (e.g. ``alttp.ram.assign_u8``) from bypassing the guard."""
        return self

    def get_ram(self) -> Any:
        raw = self._env.get_ram()
        if hasattr(raw, "copy"):
            arr = raw.copy()
            if hasattr(arr, "setflags"):
                arr.setflags(write=False)
            return arr
        return bytes(raw)

    def get_state(self) -> bytes:
        return self._env.get_state()

    def set_state(self, *args: Any, **kwargs: Any) -> None:
        self._state_restore_violation("env.set_state")

    def restore_from(self, *args: Any, **kwargs: Any) -> None:
        self._state_restore_violation("env.restore_from")

    def set_value(self, *args: Any, **kwargs: Any) -> None:
        self._ram_write_violation("env.set_value")

    def write_ram(self, *args: Any, **kwargs: Any) -> None:
        self._ram_write_violation("env.write_ram")

    def close(self) -> Any:
        fn = getattr(self._env, "close", None)
        return fn() if callable(fn) else None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._env, name)


def is_live_guarded_env(env: Any) -> bool:
    """Return True when ``env`` is wrapped in :class:`LiveGuardEnv`."""
    return isinstance(env, LiveGuardEnv)


@dataclass
class StepCostTelemetry:
    """Per-step execution cost breakdown."""

    controller_wall_s: float = 0.0
    search_wall_s: float = 0.0
    simulated_frames: int = 0
    state_restores: int = 0
    committed_frames: int = 0
    max_frame_stall_ms: float = 0.0
    dropped_realtime_frames: int = 0

    @property
    def total_wall_s(self) -> float:
        return self.controller_wall_s + self.search_wall_s

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FailureDiagnostic:
    """Structured failure diagnostic emitted on unsuccessful ALTTP Rando steps."""

    step_id: str
    kind: str
    target_location: str | None
    from_region: str
    to_region: str
    edge_key: str
    hp: int
    max_hp: int
    failure_class: str
    detail: str = ""
    seed_id: str = ""
    frame: int | None = None
    tape_boundary: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def classify_failure(detail: str, *, kind: str = "") -> str:
    """Map a step failure detail string onto a canonical failure class."""
    d = (detail or "").strip().lower()
    if not d:
        return f"{kind}_failed" if kind else "unknown_failure"
    if "opposing" in d:
        return "opposing_dpad_violation"
    if "live_restore" in d or "liverestoreviolation" in d:
        return "live_restore_violation"
    if "timeout" in d or "deadline" in d or "max_frames" in d:
        return "timeout_or_deadline"
    if "died" in d or "death" in d or "game_over" in d:
        return "link_died"
    if "no_path" in d or "unreachable" in d or "blocked" in d:
        return "navigation_blocked"
    if "unsupported" in d or "unimplemented" in d:
        return "unsupported_check"
    if "stall" in d:
        return "navigation_stalled"
    if "chest" in d or "check" in d:
        return "check_pickup_failed"
    if "boss" in d or "ganon" in d:
        return "boss_failed"
    return d.split(":", 1)[0]


def build_failure_diagnostic(
    *,
    step_id: str,
    kind: str,
    target_location: str | None,
    from_region: str,
    to_region: str,
    edge_key: str,
    hp: int,
    max_hp: int,
    detail: str,
    seed_id: str = "",
    frame: int | None = None,
    tape_boundary: int | None = None,
) -> FailureDiagnostic:
    """Build a populated :class:`FailureDiagnostic`."""
    return FailureDiagnostic(
        step_id=str(step_id),
        kind=str(kind),
        target_location=target_location,
        from_region=str(from_region),
        to_region=str(to_region),
        edge_key=str(edge_key),
        hp=int(hp),
        max_hp=int(max_hp),
        failure_class=classify_failure(detail, kind=kind),
        detail=str(detail),
        seed_id=str(seed_id),
        frame=int(frame) if frame is not None else None,
        tape_boundary=int(tape_boundary) if tape_boundary is not None else None,
    )


def _field(step: Any, name: str, default: Any = None) -> Any:
    if isinstance(step, Mapping):
        return step.get(name, default)
    return getattr(step, name, default)


def summarize_execution_costs(
    steps: Sequence[Any],
    *,
    live_mode: bool,
) -> dict[str, Any]:
    """Aggregate execution latency, compliance, and wall-time metrics across steps."""
    controller_wall_s = 0.0
    search_wall_s = 0.0
    simulated_frames = 0
    state_restores = 0
    committed_frames = 0
    total_wall_s = 0.0
    max_step_wall_s = 0.0
    max_frame_stall_ms = 0.0
    dropped_realtime_frames = 0
    stalled_steps = 0
    step_stall_histogram = _empty_stall_histogram()

    for step in steps:
        ctrl = max(0.0, float(_field(step, "controller_wall_s", 0.0) or 0.0))
        srch = max(0.0, float(_field(step, "search_wall_s", 0.0) or 0.0))
        raw_wall = _field(step, "wall_s", None)
        step_wall = (
            max(0.0, float(raw_wall))
            if raw_wall is not None and float(raw_wall) > 0.0
            else (ctrl + srch)
        )
        if ctrl == 0.0 and srch == 0.0 and step_wall > 0.0:
            ctrl = step_wall
        elif step_wall < ctrl + srch:
            step_wall = ctrl + srch

        sim_f = max(0, int(_field(step, "simulated_frames", 0) or 0))
        restores = max(0, int(_field(step, "state_restores", 0) or 0))
        stall_ms = max(0.0, float(_field(step, "max_frame_stall_ms", 0.0) or 0.0))
        step_dropped = max(0, int(_field(step, "dropped_realtime_frames", 0) or 0))
        explicit_committed = _field(step, "committed_frames", None)
        step_committed = (
            max(0, int(explicit_committed))
            if explicit_committed is not None
            else max(0, int(_field(step, "frames", 0) or 0))
        )

        controller_wall_s += ctrl
        search_wall_s += srch
        simulated_frames += sim_f
        state_restores += restores
        committed_frames += step_committed
        total_wall_s += step_wall
        if step_wall > max_step_wall_s:
            max_step_wall_s = step_wall
        if stall_ms > max_frame_stall_ms:
            max_frame_stall_ms = stall_ms
        if stall_ms > REALTIME_FRAME_MS:
            stalled_steps += 1
        step_stall_histogram[_stall_bucket(stall_ms)] += 1
        dropped_realtime_frames += step_dropped

    gameplay_s = committed_frames / FPS_NOMINAL
    if total_wall_s > 0.0:
        realtime_ratio = gameplay_s / total_wall_s
    elif committed_frames > 0:
        realtime_ratio = 1.0
    else:
        realtime_ratio = 0.0

    live_compliant = bool(
        live_mode
        and state_restores == 0
        and search_wall_s == 0.0
        and simulated_frames == 0
        and dropped_realtime_frames == 0
        and max_frame_stall_ms <= REALTIME_FRAME_MS
        and (committed_frames == 0 or realtime_ratio >= 0.95)
    )

    return {
        "controller_wall_s": round(controller_wall_s, 4),
        "search_wall_s": round(search_wall_s, 4),
        "simulated_frames": int(simulated_frames),
        "state_restores": int(state_restores),
        "committed_frames": int(committed_frames),
        "gameplay_s": round(gameplay_s, 4),
        "total_wall_s": round(total_wall_s, 4),
        "realtime_ratio": round(realtime_ratio, 4),
        "max_step_wall_s": round(max_step_wall_s, 4),
        "max_frame_stall_ms": round(max_frame_stall_ms, 3),
        "dropped_realtime_frames": int(dropped_realtime_frames),
        "stalled_steps": int(stalled_steps),
        "step_stall_histogram": step_stall_histogram,
        "live_compliant": live_compliant,
    }


__all__ = [
    "FPS_NOMINAL",
    "FailureDiagnostic",
    "LiveGuardEnv",
    "LiveRestoreViolation",
    "OpposingDpadViolation",
    "REALTIME_FRAME_MS",
    "StepCostTelemetry",
    "build_failure_diagnostic",
    "classify_failure",
    "is_live_guarded_env",
    "summarize_execution_costs",
]
