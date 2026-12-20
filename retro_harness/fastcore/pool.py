"""Persistent spawn worker pool for rollout searches.

Spawning 28 Python workers + loading the ROM costs ~1.5-2.0s per search; over
a 200-room PRKD build or batch factory sweep that adds 5+ minutes of pure
startup overhead. :class:`SearchPool` keeps one ``spawn`` pool alive per
``(factory_key, jobs)`` for the lifetime of the process and passes per-search
configuration through a tiny shared-memory file (``/dev/shm``) read once per
worker per search.

Set ``FASTCORE_PERSIST_POOL=0`` to disable reuse (always spawn a fresh pool).
"""

from __future__ import annotations

import atexit
import mmap
import multiprocessing
import os
import pickle
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

_WORKER: dict[str, Any] = {}
_POOLS: dict[tuple[Any, int], Any] = {}
_POOL_FAST_SIZES: dict[int, int] = {}
_CTX_SEQ = 0


def _shm_root() -> Path:
    return Path("/dev/shm") if Path("/dev/shm").is_dir() else Path(tempfile.gettempdir())


def _worker_init(env_factory: Callable[[], Any]) -> None:
    env = env_factory()
    env.reset()
    _WORKER.clear()
    _WORKER["env"] = env
    _WORKER["ctx_id"] = -1
    _WORKER["ctx"] = None


def _worker_fast_state_size() -> int:
    env = _WORKER.get("env")
    em = getattr(env, "em", None)
    return int(getattr(em, "fast_state_size", 0) or 0)


def worker_env() -> Any:
    """The persistent search emulator owned by this worker process."""
    return _WORKER["env"]


def worker_ctx(ctx_id: int, ctx_path: str, build_fn: Callable[[Any], Any] | None = None) -> Any:
    """Return this search's cached per-worker context, loading it once from ``ctx_path``."""
    if _WORKER.get("ctx_id") != ctx_id:
        data = pickle.loads(Path(ctx_path).read_bytes())
        _WORKER["ctx"] = build_fn(data) if build_fn is not None else data
        _WORKER["ctx_id"] = ctx_id
    return _WORKER["ctx"]


def _close_pool(pool: Any) -> None:
    _POOL_FAST_SIZES.pop(id(pool), None)
    try:
        pool.terminate()
        pool.join()
    except Exception:
        pass


def shutdown_pools() -> None:
    """Terminate all cached worker pools (registered with ``atexit``)."""
    for pool in list(_POOLS.values()):
        _close_pool(pool)
    _POOLS.clear()
    _POOL_FAST_SIZES.clear()


atexit.register(shutdown_pools)


def rollout_jobs(requested: int = 0) -> int:
    """Worker count for a search: ``requested``, or cpu_count - 4 when 0.

    ``RETRO_MAX_JOBS`` caps both, so several searches can share a machine. Use
    one count everywhere: :func:`get_pool` respawns its workers when it changes.
    """
    jobs = int(requested) if requested > 0 else (os.cpu_count() or 8) - 4
    cap = int(os.environ.get("RETRO_MAX_JOBS") or 0)
    return max(1, min(jobs, cap) if cap > 0 else jobs)


def _persist_enabled() -> bool:
    return os.environ.get("FASTCORE_PERSIST_POOL", "1") != "0"


def get_pool(key: Any, jobs: int, env_factory: Callable[[], Any]) -> tuple[Any, bool]:
    """Return ``(pool, owned)``; when ``owned`` is True the caller must close it."""
    if not _persist_enabled():
        pool = multiprocessing.get_context("spawn").Pool(jobs, initializer=_worker_init, initargs=(env_factory,))
        return pool, True
    pool_key = (key, jobs)
    pool = _POOLS.get(pool_key)
    if pool is not None:
        return pool, False
    # Keep at most one active persistent pool so varying job counts never leak idle workers.
    shutdown_pools()
    pool = multiprocessing.get_context("spawn").Pool(jobs, initializer=_worker_init, initargs=(env_factory,))
    _POOLS[pool_key] = pool
    return pool, False


def pool_fast_state_size(pool: Any, fallback: int) -> int:
    """Query and cache the worker's raw snapshot size, or return ``fallback``."""
    if pool is None or not hasattr(pool, "apply"):
        return fallback
    pid = id(pool)
    cached = _POOL_FAST_SIZES.get(pid)
    if cached is not None:
        return cached
    try:
        sz = int(pool.apply(_worker_fast_state_size, ()) or 0)
    except Exception:
        sz = 0
    val = sz if sz > 0 else fallback
    if pool in _POOLS.values():
        _POOL_FAST_SIZES[pid] = val
    return val


def make_state_slots(start: bytes, count: int, pool: Any = None, *, env: Any = None) -> tuple[Any, int]:
    """Create compact :class:`StateSlots` sized for raw snapshots when available.

    Returns ``(slots, root_slot)``. When ``fast_state_size < len(start)``, the
    two banks allocate ``fast_state_size`` per slot (~29% less shared memory)
    and ``start`` lives once in the tail seed region (``root_slot = StateSlots.SEED``).
    """
    from retro_harness.fastcore import StateSlots

    fast_sz = int(getattr(getattr(env, "em", None), "fast_state_size", 0) or 0)
    if fast_sz <= 0:
        fast_sz = pool_fast_state_size(pool, len(start))
    if 0 < fast_sz < len(start):
        slots = StateSlots.create(fast_sz, count, seed=start)
        return slots, StateSlots.SEED
    slots = StateSlots.create(max(len(start), fast_sz), count)
    return slots, slots.put(0, start)


class SearchContext:
    """Context manager publishing one search's config in ``/dev/shm`` for persistent workers."""

    def __init__(self, payload: Any) -> None:
        global _CTX_SEQ
        root = _shm_root()
        for old in root.glob("fastcore-ctx-*"):
            parts = old.name.split("-")
            if len(parts) >= 4:
                try:
                    os.kill(int(parts[2]), 0)
                except ProcessLookupError:
                    old.unlink(missing_ok=True)
                except (PermissionError, ValueError):
                    pass
        _CTX_SEQ += 1
        self.ctx_id = _CTX_SEQ
        self.path = str(root / f"fastcore-ctx-{os.getpid()}-{self.ctx_id}.pkl")
        self._payload = payload

    def __enter__(self) -> tuple[int, str]:
        Path(self.path).write_bytes(pickle.dumps(self._payload, protocol=pickle.HIGHEST_PROTOCOL))
        return self.ctx_id, self.path

    def __exit__(self, *_exc: Any) -> None:
        try:
            os.unlink(self.path)
        except OSError:
            pass


class VisitedTable:
    """Lock-free ``/dev/shm`` open-addressing 64-bit hash set (0 = empty).

    Coordinator inserts newly expanded hashes between steps; workers probe
    read-only before calling ``slots.save()`` so revisits skip both snapshot
    writes and IPC traffic with zero locks and exact worker-count invariance.
    """

    def __init__(self, path: str, capacity: int, *, create: bool) -> None:
        self.path = path
        self.capacity = capacity
        self.mask = capacity - 1
        self._owner = create
        self._count = 0
        self._limit = (capacity * 7) // 10
        flags = os.O_RDWR | os.O_CREAT | os.O_TRUNC if create else os.O_RDONLY
        self._fd = os.open(path, flags, 0o600)
        nbytes = capacity * 8
        if create:
            os.ftruncate(self._fd, nbytes)
        self._mm = mmap.mmap(self._fd, nbytes, access=mmap.ACCESS_WRITE if create else mmap.ACCESS_READ)
        self._view = memoryview(self._mm).cast("Q")

    @classmethod
    def create(cls, min_entries: int) -> "VisitedTable":
        root = _shm_root()
        for old in root.glob("fastcore-dedup-*"):
            parts = old.name.split("-")
            if len(parts) >= 4:
                try:
                    os.kill(int(parts[2]), 0)
                except ProcessLookupError:
                    old.unlink(missing_ok=True)
                except (PermissionError, ValueError):
                    pass
        cap = 1 << max(14, (max(1, min_entries) * 2).bit_length())
        cap = min(cap, 1 << 22)
        path = str(root / f"fastcore-dedup-{os.getpid()}-{time.monotonic_ns()}.bin")
        return cls(path, cap, create=True)

    def contains(self, h: int) -> bool:
        view, mask = self._view, self.mask
        idx = h & mask
        while True:
            cur = view[idx]
            if cur == h:
                return True
            if cur == 0:
                return False
            idx = (idx + 1) & mask

    def add(self, h: int) -> bool:
        if h == 0 or self._count >= self._limit:
            return False
        view, mask = self._view, self.mask
        idx = h & mask
        while True:
            cur = view[idx]
            if cur == h:
                return False
            if cur == 0:
                view[idx] = h
                self._count += 1
                return True
            idx = (idx + 1) & mask

    def close(self) -> None:
        if self._fd < 0:
            return
        fd = self._fd
        self._fd = -1
        try:
            self._view.release()
        except Exception:
            pass
        try:
            self._mm.close()
        except Exception:
            pass
        try:
            os.close(fd)
        except OSError:
            pass
        if self._owner:
            try:
                os.unlink(self.path)
            except OSError:
                pass

    def __del__(self) -> None:
        self.close()


__all__ = [
    "SearchContext",
    "VisitedTable",
    "get_pool",
    "rollout_jobs",
    "make_state_slots",
    "pool_fast_state_size",
    "shutdown_pools",
    "worker_ctx",
    "worker_env",
]
