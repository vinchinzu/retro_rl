"""Guide polylines, shifted-input reference following, and Clean tape polishing.

Promoted and generalized from ``super_metroid``'s ``routes/skills/beam.py``,
``tas_follow.py``, and ``polish.py`` so any NES or SNES game can score 2D
navigation along a :class:`GuidePolyline`, follow a reference trace under lag
via :func:`follow_reference_trace`, and trim tapes via :func:`polish_tape`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from retro_harness.search import _row_to_mask, chord_cycle, expand_chords, read_ram


@dataclass(frozen=True)
class GuidePolyline:
    """Piecewise-linear 2D guide curve with arclength projection and tube scoring."""

    points: tuple[tuple[float, float], ...]
    cum_lengths: tuple[float, ...] = field(init=False)
    total_length: float = field(init=False)

    def __post_init__(self) -> None:
        pts = tuple((float(p[0]), float(p[1])) for p in self.points)
        if len(pts) < 2:
            raise ValueError("GuidePolyline requires at least 2 points")
        object.__setattr__(self, "points", pts)
        cum = [0.0]
        for (ax, ay), (bx, by) in zip(pts, pts[1:]):
            cum.append(cum[-1] + math.hypot(bx - ax, by - ay))
        object.__setattr__(self, "cum_lengths", tuple(cum))
        object.__setattr__(self, "total_length", cum[-1])

    def project(
        self,
        x: float,
        y: float,
        *,
        seg_hint: int | None = None,
        lookback: int = 1,
        lookahead: int = 3,
    ) -> tuple[float, float, int]:
        """Project ``(x, y)`` onto the polyline -> ``(s_along, lateral_dist, seg_idx)``."""
        n_segs = len(self.points) - 1
        if seg_hint is None:
            lo, hi = 0, n_segs
        else:
            c = max(0, min(n_segs - 1, int(seg_hint)))
            lo, hi = max(0, c - lookback), min(n_segs, c + lookahead + 1)

        best_along, best_dist, best_seg = 0.0, float("inf"), lo
        fx, fy, pts, cum = float(x), float(y), self.points, self.cum_lengths
        for j in range(lo, hi):
            ax, ay = pts[j]
            bx, by = pts[j + 1]
            dx, dy = bx - ax, by - ay
            len2 = dx * dx + dy * dy
            t = 0.0 if len2 <= 1e-12 else max(0.0, min(1.0, ((fx - ax) * dx + (fy - ay) * dy) / len2))
            dist = math.hypot(fx - (ax + t * dx), fy - (ay + t * dy))
            along = cum[j] + t * (math.sqrt(len2) if len2 > 1e-12 else 0.0)
            if dist < best_dist - 1e-9 or (abs(dist - best_dist) <= 1e-9 and along > best_along):
                best_along, best_dist, best_seg = along, dist, j
        return best_along, best_dist, best_seg

    def ascending_mask(self, min_rise: float = 8.0, *, y_down: bool = True) -> tuple[bool, ...]:
        """Per-segment mask: True when segment ``i`` climbs upward by more than ``min_rise``."""
        pts = self.points
        if y_down:
            return tuple(pts[i + 1][1] < pts[i][1] - min_rise for i in range(len(pts) - 1))
        return tuple(pts[i + 1][1] > pts[i][1] + min_rise for i in range(len(pts) - 1))

    def progress_score(
        self,
        x: float,
        y: float,
        *,
        tube: float = 48.0,
        off_tube_penalty: float = 2.0,
        lateral_weight: float = 0.35,
        seg_hint: int | None = None,
    ) -> float:
        """Arclength progress score with mild in-tube guidance and sharp off-tube penalty."""
        along, dist, _ = self.project(x, y, seg_hint=seg_hint)
        if dist <= tube:
            return along - lateral_weight * dist
        return along - lateral_weight * tube - off_tube_penalty * (dist - tube)


@dataclass(frozen=True)
class FollowResult:
    """Result of :func:`follow_reference_trace`."""

    done: bool
    frames: int
    actions: np.ndarray
    furthest_tau: int
    final_cost: float
    end_state: bytes | None
    stop_reason: str


def _fit_width(arr: np.ndarray, n_btn: int) -> np.ndarray:
    if arr.shape[1] == n_btn:
        return arr
    out = np.zeros((len(arr), n_btn), dtype=np.int8)
    w = min(n_btn, arr.shape[1])
    out[:, :w] = arr[:, :w]
    return out


def follow_reference_trace(
    env: Any,
    start_state: bytes,
    ref_actions: np.ndarray,
    ref_poses: Sequence[Any],
    read_pose_fn: Callable[[bytes], Any],
    pose_cost_fn: Callable[[Any, Any], float],
    done_fn: Callable[[bytes, int], bool] | None = None,
    dead_fn: Callable[[bytes, int], bool] | None = None,
    *,
    shifts: Sequence[int] = (-4, -2, -1, 0, 1, 2, 4),
    fallback_chords: Sequence[str] = (),
    chunk: int = 4,
    beam_width: int = 8,
    max_frames: int | None = None,
    stall_frames: int = 120,
    start_tau: int | None = None,
    tau_lookback: int = 6,
    tau_lookahead: int = 8,
    advance_weight: float = 0.8,
    cost_weight: float = 0.25,
    max_cost_cap: float = 150.0,
    system: str = "snes",
    bucket_fn: Callable[[Any], Any] | None = None,
) -> FollowResult:
    """Follow a reference action+pose trace using shifted reference slices and fallback chords."""
    ref_arr = np.asarray(ref_actions, dtype=np.int8)
    n_ref_act, n_poses = len(ref_arr), len(ref_poses)
    if n_ref_act == 0 or n_poses == 0:
        raise ValueError("follow_reference_trace: ref_actions and ref_poses must be non-empty")

    n_btn = int(ref_arr.shape[1]) if ref_arr.ndim == 2 else (12 if system.lower() == "snes" else 9)
    chunk_n = max(1, int(chunk))
    frame_limit = int(max_frames) if max_frames is not None else n_ref_act + 60
    em = env.em
    step_mask = getattr(em, "step_mask", None)
    use_mask = callable(step_mask)

    if em.set_state(start_state) is False:
        raise RuntimeError("follow_reference_trace: failed to restore start_state")

    if start_tau is None:
        init_pose = read_pose_fn(read_ram(env))
        tau0 = min(range(min(n_poses, 32)), key=lambda j: float(pose_cost_fn(init_pose, ref_poses[j])))
    else:
        tau0 = max(0, min(n_poses - 1, int(start_tau)))

    fallback_moves: list[tuple[np.ndarray, tuple[int, ...]]] = []
    for text in fallback_chords:
        cyc = chord_cycle(text, system=system)
        arr = _fit_width(cyc[np.arange(chunk_n) % len(cyc)].astype(np.int8, copy=False), n_btn)
        fallback_moves.append((arr, tuple(_row_to_mask(r) for r in arr)))

    # Node: (state_blob, tau, chunks_tuple, last_cost, frames_so_far)
    frontier: list[tuple[bytes, int, tuple[np.ndarray, ...], float, int]] = [(start_state, tau0, (), 0.0, 0)]
    best_overall = frontier[0]
    furthest_tau, furthest_frame, stop_reason = tau0, 0, "max_frames"

    for _ in range(max(1, (frame_limit + chunk_n - 1) // chunk_n)):
        candidates: list[tuple[float, Any, bytes, int, tuple[np.ndarray, ...], float, int]] = []
        winner: tuple[int, float, tuple[np.ndarray, ...], bytes, int] | None = None

        for blob, tau, chunks, _prev_cost, frames_so_far in frontier:
            step_len = min(chunk_n, frame_limit - frames_so_far)
            if step_len <= 0:
                continue

            moves: list[tuple[np.ndarray, tuple[int, ...], bytes]] = []
            seen_sigs: set[bytes] = set()
            for shift in shifts:
                idx = tau + int(shift)
                if 0 <= idx < n_ref_act:
                    arr = ref_arr[[min(idx + m, n_ref_act - 1) for m in range(step_len)]]
                    sig = arr.tobytes()
                    if sig not in seen_sigs:
                        seen_sigs.add(sig)
                        moves.append((arr, tuple(_row_to_mask(r) for r in arr), sig))
            for fb_arr, fb_masks in fallback_moves:
                arr = fb_arr[:step_len]
                sig = arr.tobytes()
                if sig not in seen_sigs:
                    seen_sigs.add(sig)
                    moves.append((arr, fb_masks[:step_len], sig))

            for move_arr, move_masks, sig in moves:
                if em.set_state(blob) is False:
                    continue
                is_dead = is_done = False
                ran, ram = 0, b""
                for m in range(step_len):
                    if use_mask:
                        step_mask(move_masks[m])
                    else:
                        em.set_button_mask(move_arr[m])
                        em.step()
                    ran = m + 1
                    ram = read_ram(env)
                    cur_f = frames_so_far + ran
                    if dead_fn is not None and dead_fn(ram, cur_f):
                        is_dead = True
                        break
                    if done_fn is not None and done_fn(ram, cur_f):
                        is_done = True
                        break
                if is_dead:
                    continue

                live_pose = read_pose_fn(ram)
                win_lo, win_hi = max(0, tau - tau_lookback), min(n_poses, tau + step_len + tau_lookahead + 1)
                best_tau = min(
                    range(win_lo, win_hi),
                    key=lambda j: (float(pose_cost_fn(live_pose, ref_poses[j])) - advance_weight * (j - tau), -j),
                )
                pose_c = float(pose_cost_fn(live_pose, ref_poses[best_tau]))
                c_state, c_chunks, c_frames = em.get_state(), chunks + (move_arr[:ran],), frames_so_far + ran

                if is_done:
                    if winner is None or c_frames < winner[0] or (c_frames == winner[0] and pose_c < winner[1]):
                        winner = (c_frames, pose_c, c_chunks, c_state, best_tau)
                    continue

                rank_score = float(best_tau) - min(pose_c, max_cost_cap) * cost_weight
                bkey = (best_tau, bucket_fn(live_pose)) if bucket_fn is not None else (best_tau, sig)
                candidates.append((rank_score, bkey, c_state, best_tau, c_chunks, pose_c, c_frames))

        if winner is not None:
            w_f, w_c, w_chunks, w_st, w_tau = winner
            return FollowResult(
                done=True, frames=w_f, actions=np.concatenate(w_chunks, axis=0).astype(np.int8, copy=False),
                furthest_tau=max(furthest_tau, w_tau), final_cost=w_c, end_state=w_st, stop_reason="done",
            )
        if not candidates:
            stop_reason = "dead"
            break

        candidates.sort(key=lambda item: item[0], reverse=True)
        next_frontier: list[tuple[bytes, int, tuple[np.ndarray, ...], float, int]] = []
        seen_buckets: set[Any] = set()
        for _sc, bkey, c_st, c_tau, c_chunks, c_cost, c_f in candidates:
            if bkey in seen_buckets:
                continue
            seen_buckets.add(bkey)
            next_frontier.append((c_st, c_tau, c_chunks, c_cost, c_f))
            if len(next_frontier) >= beam_width:
                break
        frontier = next_frontier or [(candidates[0][2], candidates[0][3], candidates[0][4], candidates[0][5], candidates[0][6])]

        top = frontier[0]
        if top[1] > best_overall[1] or (top[1] == best_overall[1] and top[3] < best_overall[3]):
            best_overall = top

        reach_tau = max(n[1] for n in frontier)
        cur_max_f = max(n[4] for n in frontier)
        if reach_tau > furthest_tau:
            furthest_tau, furthest_frame = reach_tau, cur_max_f
        elif stall_frames > 0 and (cur_max_f - furthest_frame) >= stall_frames:
            stop_reason = "stalled"
            break

        if done_fn is None and reach_tau >= n_poses - 1:
            end_node = max(frontier, key=lambda n: (n[1], -n[3]))
            return FollowResult(
                done=True, frames=end_node[4],
                actions=np.concatenate(end_node[2], axis=0).astype(np.int8, copy=False),
                furthest_tau=end_node[1], final_cost=end_node[3], end_state=end_node[0], stop_reason="end_of_ref",
            )

    best_actions = (
        np.concatenate(best_overall[2], axis=0).astype(np.int8, copy=False)
        if best_overall[2]
        else np.zeros((0, n_btn), dtype=np.int8)
    )
    return FollowResult(
        done=False, frames=best_overall[4], actions=best_actions,
        furthest_tau=furthest_tau, final_cost=best_overall[3],
        end_state=best_overall[0], stop_reason=stop_reason,
    )


@dataclass(frozen=True)
class PolishResult:
    """Result of :func:`polish_tape`."""

    actions: np.ndarray
    passed: bool
    score: float
    original_frames: int
    polished_frames: int
    frames_saved: int
    evals_run: int


def _contiguous_runs(actions: np.ndarray, min_run_len: int) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    n, i = len(actions), 0
    while i < n:
        j = i + 1
        while j < n and np.array_equal(actions[j], actions[i]):
            j += 1
        if j - i >= min_run_len:
            runs.append((i, j))
        i = j
    return runs


def _is_better_polish(cand_len: int, cand_score: float, best_len: int, best_score: float, tol: float) -> bool:
    return (cand_len < best_len and cand_score >= best_score - tol) or (
        cand_len == best_len and cand_score > best_score + 1e-9
    )


def polish_tape(
    env: Any,
    start_state: bytes,
    actions: np.ndarray,
    eval_tape_fn: Callable[[Any, bytes, np.ndarray], tuple[bool, float]],
    *,
    min_run_len: int = 2,
    max_trim_per_run: int | None = None,
    score_tolerance: float = 0.0,
    window_chords: Sequence[str] = (),
    window_frames: int = 16,
    window_stride: int = 8,
    system: str = "snes",
    max_evals: int = 200,
) -> PolishResult:
    """Shorten a passing action tape via binary/greedy run trims and optional chord windows."""
    seq = np.asarray(actions, dtype=np.int8).copy()
    orig_len, evals_run = len(seq), 1
    base_passed, best_score = eval_tape_fn(env, start_state, seq)
    best_score = float(best_score)
    if not base_passed or orig_len == 0:
        return PolishResult(seq, bool(base_passed), best_score, orig_len, orig_len, 0, evals_run)

    def _try(cand: np.ndarray) -> tuple[bool, float]:
        nonlocal evals_run
        evals_run += 1
        ok, sc = eval_tape_fn(env, start_state, cand)
        return bool(ok), float(sc)

    # Pass 1: back-to-front binary + greedy trim of contiguous repeated runs.
    for i, j in reversed(_contiguous_runs(seq, max(2, int(min_run_len)))):
        if evals_run >= max_evals:
            break
        cap = (j - i) if max_trim_per_run is None else min(j - i, int(max_trim_per_run))
        lo, hi, best_trim, best_sc = 0, cap, 0, best_score
        while lo < hi and evals_run < max_evals:
            mid = (lo + hi + 1) // 2
            cand = np.concatenate([seq[: j - mid], seq[j:]], axis=0)
            ok, sc = _try(cand)
            if ok and _is_better_polish(len(cand), sc, len(seq), best_score, score_tolerance):
                lo, best_trim, best_sc = mid, mid, sc
            else:
                hi = mid - 1
        for extra in range(min(cap, best_trim + 3), best_trim, -1):
            if evals_run >= max_evals:
                break
            cand = np.concatenate([seq[: j - extra], seq[j:]], axis=0)
            ok, sc = _try(cand)
            if ok and _is_better_polish(len(cand), sc, len(seq), best_score, score_tolerance):
                best_trim, best_sc = extra, sc
                break
        if best_trim > 0:
            seq, best_score = np.concatenate([seq[: j - best_trim], seq[j:]], axis=0), best_sc

    # Pass 2: optional local shortcut windows replaced by shorter chord sequences.
    if window_chords and evals_run < max_evals and len(seq) >= 4:
        w_len, stride = max(4, int(window_frames)), max(1, int(window_stride))
        n_btn = seq.shape[1] if seq.ndim == 2 else (12 if system.lower() == "snes" else 9)
        for i in range(max(0, len(seq) - w_len), -1, -stride):
            if evals_run >= max_evals:
                break
            j = min(len(seq), i + w_len)
            span = j - i
            if span < 3:
                continue
            improved = False
            for cand_len in sorted({max(1, span - d) for d in (4, 2, 1) if span - d >= 1}):
                if evals_run >= max_evals or improved:
                    break
                for chord_text in window_chords:
                    if evals_run >= max_evals:
                        break
                    rep = _fit_width(expand_chords([chord_text], cand_len, system=system)[:cand_len], n_btn)
                    cand = np.concatenate([seq[:i], rep, seq[j:]], axis=0)
                    ok, sc = _try(cand)
                    if ok and _is_better_polish(len(cand), sc, len(seq), best_score, score_tolerance):
                        seq, best_score, improved = cand, sc, True
                        break

    return PolishResult(seq, True, best_score, orig_len, len(seq), orig_len - len(seq), evals_run)


__all__ = ["FollowResult", "GuidePolyline", "PolishResult", "follow_reference_trace", "polish_tape"]
