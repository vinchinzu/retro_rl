"""Segment storage, closed-loop policy runner, and token-first Failure Pack capture.

Consolidates per-game ``route_builder.py`` boilerplate: saving/chaining
``actions.npy`` + ``end.state`` + ``meta.json``, caching cold power-on states,
and dumping diagnostic PNGs + RAM diffs when a policy dies or stalls.
"""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from retro_harness.search import _normalize_action, _read_ram_view, action_to_chord, read_ram


class SegmentStore:
    """Disk-backed store for chained Clean route segments under ``build_dir``."""

    def __init__(self, build_dir: str | Path) -> None:
        self.build_dir = Path(build_dir)

    def segment_dir(self, name: str) -> Path:
        return self.build_dir / name

    def save(
        self,
        name: str,
        actions: np.ndarray,
        end_state: bytes,
        meta: dict[str, Any] | None = None,
    ) -> Path:
        seg_dir = self.segment_dir(name)
        seg_dir.mkdir(parents=True, exist_ok=True)
        arr = np.asarray(actions, dtype=np.int8)
        np.save(seg_dir / "actions.npy", arr)
        (seg_dir / "end.state").write_bytes(end_state)
        full_meta: dict[str, Any] = {"name": name, "frames": int(len(arr))}
        if meta:
            full_meta.update(meta)
        (seg_dir / "meta.json").write_text(json.dumps(full_meta, indent=2) + "\n", encoding="utf-8")
        return seg_dir

    def load(self, name: str) -> tuple[np.ndarray, bytes, dict[str, Any]]:
        seg_dir = self.segment_dir(name)
        return (
            np.load(seg_dir / "actions.npy"),
            (seg_dir / "end.state").read_bytes(),
            json.loads((seg_dir / "meta.json").read_text(encoding="utf-8")),
        )

    def exists(self, name: str) -> bool:
        seg_dir = self.segment_dir(name)
        return all((seg_dir / f).is_file() for f in ("actions.npy", "end.state", "meta.json"))

    def list_segments(self) -> list[str]:
        if not self.build_dir.is_dir():
            return []
        return sorted(d.name for d in self.build_dir.iterdir() if d.is_dir() and self.exists(d.name))

    def chain_actions(self, names: Sequence[str]) -> np.ndarray:
        if not names:
            return np.zeros((0, 0), dtype=np.int8)
        parts = [np.load(self.segment_dir(name) / "actions.npy") for name in names]
        return np.concatenate(parts, axis=0).astype(np.int8, copy=False)

    def cold_poweron_state(
        self,
        env_factory: Callable[[], Any],
        cache_name: str = "cold_poweron.state",
    ) -> bytes:
        cache_path = self.build_dir / cache_name
        if cache_path.is_file():
            return cache_path.read_bytes()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        env = env_factory()
        try:
            env.reset()
            state = env.em.get_state()
        finally:
            env.close()
        cache_path.write_bytes(state)
        return state


@dataclass(frozen=True)
class FailurePack:
    """Compact diagnostic artifact saved when a policy run dies, stalls, or times out."""

    out_dir: Path
    reason: str
    fail_frame: int
    json_path: Path
    state_path: Path | None
    images: dict[str, Path]
    snapshot_t60: dict[str, Any]
    snapshot_t15: dict[str, Any]
    snapshot_fail: dict[str, Any]
    top_changed_ram_offsets: list[tuple[str, int, int, int]]
    recent_actions: list[str]


def _pick_nearest(entries: Sequence[tuple[Any, ...]], target_frame: int) -> tuple[Any, ...]:
    best = entries[0]
    best_dist = abs(int(best[0]) - target_frame)
    for item in entries:
        dist = abs(int(item[0]) - target_frame)
        if dist < best_dist or (dist == best_dist and int(item[0]) <= target_frame):
            best, best_dist = item, dist
    return best


def _top_changed_ram_offsets(
    ram_t60: bytes,
    ram_t15: bytes,
    ram_fail: bytes,
    *,
    top_k: int = 16,
) -> list[tuple[str, int, int, int]]:
    a60 = np.frombuffer(ram_t60, dtype=np.uint8)
    a15 = np.frombuffer(ram_t15, dtype=np.uint8)
    af = np.frombuffer(ram_fail, dtype=np.uint8)
    n = min(len(a60), len(a15), len(af))
    if n == 0:
        return []
    diff = np.abs(af[:n].astype(np.int16) - a60[:n].astype(np.int16))
    changed = np.flatnonzero(diff > 0)
    if len(changed) == 0:
        return []
    picked = changed[np.lexsort((changed, -diff[changed]))[:top_k]]
    return [(f"0x{int(i):04X}", int(a60[i]), int(a15[i]), int(af[i])) for i in picked]


def _save_png(rgb: np.ndarray, path: Path) -> bool:
    try:
        from PIL import Image

        arr = np.asarray(rgb, dtype=np.uint8)
        if arr.ndim < 2 or arr.size == 0:
            return False
        Image.fromarray(arr).save(path)
        return True
    except Exception:
        return False


def capture_failure_pack(
    out_dir: str | Path,
    history: Sequence[tuple[int, bytes, np.ndarray | None, np.ndarray | None]],
    *,
    reason: str = "failed",
    snapshot_fn: Callable[[bytes], dict[str, Any]] | None = None,
    render_fn: Callable[[bytes], np.ndarray | None] | None = None,
    end_state: bytes | None = None,
    state_ring: Sequence[tuple[int, bytes]] | None = None,
    system: str | None = None,
    top_k_ram: int = 16,
) -> FailurePack:
    """Write a token-first Failure Pack (PNGs, ``failure.state``, ``failure_pack.json``)."""
    if not history:
        raise ValueError("capture_failure_pack: history must be non-empty")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    entry_fail = history[-1]
    fail_frame = int(entry_fail[0])
    entry_t60 = _pick_nearest(history, fail_frame - 60)
    entry_t15 = _pick_nearest(history, fail_frame - 15)

    snap_t60 = dict(snapshot_fn(entry_t60[1])) if snapshot_fn is not None else {}
    snap_t15 = dict(snapshot_fn(entry_t15[1])) if snapshot_fn is not None else {}
    snap_fail = dict(snapshot_fn(entry_fail[1])) if snapshot_fn is not None else {}

    top_ram = _top_changed_ram_offsets(entry_t60[1], entry_t15[1], entry_fail[1], top_k=top_k_ram)
    recent_actions = [
        action_to_chord(e[2], system=system) if e[2] is not None else "-"
        for e in history[-60:]
    ]

    state_path: Path | None = None
    if end_state is not None:
        state_path = out_path / "failure.state"
        state_path.write_bytes(end_state)

    def _state_near(f: int) -> bytes | None:
        return _pick_nearest(state_ring, f)[1] if state_ring else None

    images: dict[str, Path] = {}
    targets = (
        ("t_minus_60", "t_minus_60.png", entry_t60, _state_near(int(entry_t60[0]))),
        ("t_minus_15", "t_minus_15.png", entry_t15, _state_near(int(entry_t15[0]))),
        ("t_fail", "t_fail.png", entry_fail, end_state or _state_near(fail_frame)),
    )
    for tag, filename, entry, state_blob in targets:
        rgb = entry[3]
        if rgb is None and render_fn is not None and state_blob is not None:
            rgb = render_fn(state_blob)
        if rgb is not None and _save_png(rgb, out_path / filename):
            images[tag] = out_path / filename

    payload: dict[str, Any] = {
        "reason": reason,
        "fail_frame": fail_frame,
        "t60_frame": int(entry_t60[0]),
        "t15_frame": int(entry_t15[0]),
        "snapshot_t60": snap_t60,
        "snapshot_t15": snap_t15,
        "snapshot_fail": snap_fail,
        "top_changed_ram_offsets": [list(item) for item in top_ram],
        "recent_actions": recent_actions,
        "images": {k: v.name for k, v in images.items()},
        "state_file": state_path.name if state_path is not None else None,
    }
    json_path = out_path / "failure_pack.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return FailurePack(
        out_dir=out_path, reason=reason, fail_frame=fail_frame, json_path=json_path,
        state_path=state_path, images=images, snapshot_t60=snap_t60,
        snapshot_t15=snap_t15, snapshot_fail=snap_fail,
        top_changed_ram_offsets=top_ram, recent_actions=recent_actions,
    )


@dataclass(frozen=True)
class PolicyRunResult:
    """Result of a single-threaded closed-loop :func:`run_policy` execution."""

    done: bool
    dead: bool
    stalled: bool
    reason: str
    frames: int
    actions: np.ndarray
    best_score: float
    final_score: float
    end_state: bytes
    failure_pack: FailurePack | None = None


def _grab_screen(env: Any) -> np.ndarray | None:
    for owner, attr in ((getattr(env, "em", None), "get_screen"), (env, "render")):
        fn = getattr(owner, attr, None)
        if callable(fn):
            try:
                screen = fn()
                if screen is not None:
                    return np.asarray(screen, dtype=np.uint8).copy()
            except Exception:
                pass
    return None


def run_policy(
    env: Any,
    start_state: bytes,
    policy_fn: Callable[[bytes | memoryview, int, Any], np.ndarray | int | str],
    eval_fn: Callable[[bytes, int, Any], tuple[float, bool, bool]],
    *,
    max_frames: int = 1800,
    stall_frames: int = 180,
    check_every: int = 1,
    system: str = "snes",
    user_ctx: Any = None,
    failure_pack_dir: str | Path | None = None,
    snapshot_fn: Callable[[bytes], dict[str, Any]] | None = None,
    render_fn: Callable[[bytes], np.ndarray | None] | None = None,
    capture_rgb: bool = False,
    capture_states: bool = False,
    history_len: int = 65,
    min_progress_delta: float = 1e-6,
) -> PolicyRunResult:
    """Run closed-loop ``policy_fn`` from ``start_state`` with stall/death abort and Failure Pack."""
    if env.em.set_state(start_state) is False:
        raise RuntimeError("run_policy: failed to restore start_state")

    n_btn = 12 if system.lower() == "snes" else 9
    em = env.em
    step_mask = getattr(em, "step_mask", None)
    use_mask = callable(step_mask)
    check_stride = max(1, int(check_every))
    ring_cap = max(int(history_len), 65)
    save_states = capture_states or (failure_pack_dir is not None and render_fn is not None)

    history: deque[tuple[int, bytes, np.ndarray | None, np.ndarray | None]] = deque(maxlen=ring_cap)
    state_ring: deque[tuple[int, bytes]] = deque(maxlen=ring_cap)
    history.append((0, read_ram(env), np.zeros(n_btn, dtype=np.int8), _grab_screen(env) if capture_rgb else None))
    if save_states:
        state_ring.append((0, start_state))

    played: list[np.ndarray] = []
    done = dead = stalled = False
    reason = "max_frames"
    best_score = final_score = float("-inf")
    last_progress_frame = frames_run = 0

    for frame in range(1, max_frames + 1):
        row, mask = _normalize_action(policy_fn(_read_ram_view(env), frame - 1, user_ctx), system=system, n_btn=n_btn)
        played.append(row)
        if use_mask:
            step_mask(mask)
        else:
            em.set_button_mask(row)
            em.step()

        frames_run = frame
        ram = read_ram(env)
        history.append((frame, ram, row, _grab_screen(env) if capture_rgb else None))
        if save_states and (capture_states or frame % 5 == 0):
            state_ring.append((frame, em.get_state()))

        if frame % check_stride == 0 or frame == max_frames:
            score, is_done, is_dead = eval_fn(ram, frame, user_ctx)
            final_score = float(score)
            if final_score > best_score + min_progress_delta:
                best_score, last_progress_frame = final_score, frame
            if is_done:
                done, reason = True, "done"
                break
            if is_dead:
                dead, reason = True, "dead"
                break
            if stall_frames > 0 and (frame - last_progress_frame) >= stall_frames:
                stalled, reason = True, "stalled"
                break

    end_state = em.get_state()
    if save_states:
        state_ring.append((frames_run, end_state))
    actions = np.stack(played).astype(np.int8, copy=False) if played else np.zeros((0, n_btn), dtype=np.int8)

    pack = None
    if not done and failure_pack_dir is not None:
        pack = capture_failure_pack(
            failure_pack_dir, list(history), reason=reason, snapshot_fn=snapshot_fn,
            render_fn=render_fn, end_state=end_state,
            state_ring=list(state_ring) if save_states else None, system=system,
        )

    return PolicyRunResult(
        done=done, dead=dead, stalled=stalled, reason=reason, frames=frames_run,
        actions=actions, best_score=best_score, final_score=final_score,
        end_state=end_state, failure_pack=pack,
    )


__all__ = ["FailurePack", "PolicyRunResult", "SegmentStore", "capture_failure_pack", "run_policy"]
