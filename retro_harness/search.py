"""Game-agnostic parallel beam search, parameter race, and tape capture.

Promoted from ``super_metroid``'s ``routes/skills/beam.py`` and ``race.py`` on
top of :mod:`retro_harness.fastcore` and :mod:`retro_harness.fastcore.pool`.

Works for any SNES ROM (via :class:`SnesFastFactory`, running on the headless
``fastcore`` C++ Snes9x core with ``/dev/shm`` :class:`StateSlots`), any
NES ROM (via :class:`NesFastFactory`, on the fceumm search core whose states and
tapes are stable-retro's), any other libretro core (via :class:`LibretroFastFactory`),
and any ``stable-retro`` integration (via :class:`RetroGameFactory`).

``jobs=0`` uses :func:`retro_harness.fastcore.pool.rollout_jobs` workers; the
result of a search does not depend on the count.

Nothing writes RAM during playback: searches produce pure controller action
tapes (``np.ndarray`` of shape ``(N, 12)`` for SNES or ``(N, 9)`` for NES) that
can be replayed from cold power-on via :func:`replay_and_record`.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from retro_harness.fastcore import StateSlots, available as fastcore_available, make_fast_env
from retro_harness.fastcore.pool import (
    SearchContext,
    get_pool,
    make_state_slots,
    rollout_jobs,
    worker_ctx,
    worker_env,
)

SNES_BUTTONS = ("B", "Y", "SELECT", "START", "UP", "DOWN", "LEFT", "RIGHT", "A", "X", "L", "R")
NES_BUTTONS = ("B", "NULL", "SELECT", "START", "UP", "DOWN", "LEFT", "RIGHT", "A")
_SHORT = {"U": "UP", "D": "DOWN", "L": "LEFT", "R": "RIGHT", "SE": "SELECT", "ST": "START", "l": "L", "r": "R"}
_TO_SHORT = {v: k for k, v in _SHORT.items()}


def chord(text: str, *, system: str = "snes") -> np.ndarray:
    """Convert ``"R+B+A"`` into a button row (SNES-12 or NES-9); ``"-"`` is idle."""
    names = SNES_BUTTONS if system.lower() == "snes" else NES_BUTTONS
    row = np.zeros(len(names), dtype=np.int8)
    if text in ("", "-"):
        return row
    for part in text.split("+"):
        token = _SHORT.get(part, part)
        if token != "NULL":
            row[names.index(token)] = 1
    return row


def action_to_chord(row: np.ndarray | Sequence[int], *, system: str | None = None) -> str:
    """Convert a button row back into a compact chord string (inverse of :func:`chord`)."""
    arr = np.asarray(row).ravel()
    names = (
        (NES_BUTTONS if len(arr) <= len(NES_BUTTONS) else SNES_BUTTONS)
        if system is None
        else (SNES_BUTTONS if system.lower() == "snes" else NES_BUTTONS)
    )
    parts = [
        _TO_SHORT.get(name, name)
        for i, name in enumerate(names)
        if i < len(arr) and name != "NULL" and int(arr[i])
    ]
    return "+".join(parts) if parts else "-"


def chord_cycle(text: str, *, system: str = "snes") -> np.ndarray:
    """Convert ``"R+A/R/R"`` into a 2D cycle of button rows played one per frame."""
    return np.stack([chord(part, system=system) for part in text.split("/")])


def expand_chords(chords: Sequence[str], chunk: int, *, system: str = "snes") -> np.ndarray:
    """Expand a chord sequence played for ``chunk`` frames each into ``(N, B)`` int8 actions."""
    if not chords:
        return np.zeros((0, 12 if system.lower() == "snes" else 9), dtype=np.int8)
    rows: list[np.ndarray] = []
    for text in chords:
        cyc = chord_cycle(text, system=system)
        rows.append(np.repeat(cyc, chunk, axis=0) if len(cyc) == 1 else cyc[np.arange(chunk) % len(cyc)])
    return np.concatenate(rows, axis=0).astype(np.int8, copy=False)


def _row_to_mask(row: np.ndarray | Sequence[int]) -> int:
    bits = 0
    for i, v in enumerate(row):
        if int(v):
            bits |= 1 << i
    return bits


def _mask_to_row(mask: int, n_btn: int) -> np.ndarray:
    return np.array([(mask >> i) & 1 for i in range(n_btn)], dtype=np.int8)


def _normalize_action(
    act: np.ndarray | int | str | Sequence[int],
    *,
    system: str = "snes",
    n_btn: int | None = None,
) -> tuple[np.ndarray, int]:
    """Normalize a button row, bitmask int, or chord string into ``(row, mask)``."""
    width = (12 if system.lower() == "snes" else 9) if n_btn is None else int(n_btn)
    if isinstance(act, str):
        raw = chord(act, system=system)
    elif isinstance(act, (int, np.integer)):
        mask = int(act)
        return _mask_to_row(mask, width), mask
    else:
        raw = np.asarray(act, dtype=np.int8).ravel()
    if len(raw) == width:
        row = raw
    else:
        row = np.zeros(width, dtype=np.int8)
        n = min(width, len(raw))
        row[:n] = raw[:n]
    return row, _row_to_mask(row)


def _step_cycle_fast(
    env: Any,
    masks_or_rows: Sequence[int] | np.ndarray | Sequence[np.ndarray],
    steps: int,
    *,
    offset: int = 0,
    num_buttons: int | None = None,
) -> None:
    """Step ``steps`` frames in one C call (``em.run_masks``), else per frame by ``step_mask`` or ``set_button_mask``."""
    if steps <= 0 or len(masks_or_rows) == 0:
        return
    clen = len(masks_or_rows)
    em = env.em
    run_masks = getattr(em, "run_masks", None)
    if run_masks is not None:
        if not isinstance(masks_or_rows[0], (int, np.integer)):
            masks_or_rows = [_row_to_mask(r) for r in masks_or_rows]
        run_masks(masks_or_rows, steps, offset)
        return
    step_mask = getattr(em, "step_mask", None)
    is_ints = isinstance(masks_or_rows[0], (int, np.integer))

    if callable(step_mask):
        masks = [int(m) for m in masks_or_rows] if is_ints else [_row_to_mask(r) for r in masks_or_rows]
        if clen == 1:
            m0 = masks[0]
            for _ in range(steps):
                step_mask(m0)
        else:
            for j in range(steps):
                step_mask(masks[(offset + j) % clen])
        return

    if is_ints:
        n_btn = int(num_buttons if num_buttons is not None else getattr(env, "num_buttons", 12))
        rows: Any = [_mask_to_row(int(m), n_btn) for m in masks_or_rows]
    else:
        rows = masks_or_rows

    if clen == 1:
        em.set_button_mask(rows[0])
        for _ in range(steps):
            em.step()
    else:
        for j in range(steps):
            em.set_button_mask(rows[(offset + j) % clen])
            em.step()


class SnesFastFactory:
    """Picklable worker factory for any SNES ROM via ``fastcore``."""

    def __init__(self, rom_path: str | Path, *, skip_dsp: bool = True, idle_loop: int = 0) -> None:
        self.rom_path = str(Path(rom_path).resolve())
        self.skip_dsp = bool(skip_dsp)
        self.idle_loop = int(idle_loop)

    def pool_key(self) -> tuple[Any, ...]:
        return ("snes_fast", self.rom_path, self.skip_dsp, self.idle_loop)

    def __call__(self) -> Any:
        if not fastcore_available():
            raise RuntimeError("fastcore library is not available")
        return make_fast_env(self.rom_path, skip_dsp=self.skip_dsp, idle_loop=self.idle_loop)


class LibretroFastFactory:
    """Picklable worker factory wrapping :func:`retro_harness.libretro.make_libretro_env`."""

    def __init__(
        self,
        backend: str,
        rom_path: str | Path,
        *,
        core_path: str | Path | None = None,
        options: Mapping[str, str] | None = None,
        render: bool = False,
        audio: bool = False,
        boot_idle_frames: int | None = None,
    ) -> None:
        self.backend = str(backend)
        self.rom_path = str(Path(rom_path).resolve())
        self.core_path = str(Path(core_path).resolve()) if core_path is not None else None
        self.options = dict(options) if options is not None else None
        self.render = bool(render)
        self.audio = bool(audio)
        self.boot_idle_frames = boot_idle_frames

    def pool_key(self) -> tuple[Any, ...]:
        opts_key = tuple(sorted(self.options.items())) if self.options else ()
        return ("libretro", self.backend, self.rom_path, self.core_path, opts_key, self.render, self.audio, self.boot_idle_frames)

    def __call__(self) -> Any:
        from retro_harness.libretro import make_libretro_env

        return make_libretro_env(
            self.rom_path, backend=self.backend, core_path=self.core_path,
            options=self.options, render=self.render, audio=self.audio,
            boot_idle_frames=self.boot_idle_frames,
        )


class RetroGameFactory:
    """Picklable worker factory for any ``stable-retro`` game (NES or SNES)."""

    def __init__(self, game: str, *, game_dir: str | Path | None = None, state: str | None = None) -> None:
        self.game = str(game)
        self.game_dir = str(Path(game_dir).resolve()) if game_dir is not None else None
        self.state = state

    def pool_key(self) -> tuple[Any, ...]:
        return ("retro", self.game, self.game_dir, self.state)

    def __call__(self) -> Any:
        import retro
        from retro_harness.env import add_custom_integrations, make_env

        if self.game_dir is not None:
            add_custom_integrations(Path(self.game_dir))
        st = retro.State.NONE if self.state is None else self.state
        return make_env(game=self.game, state=st, game_dir=self.game_dir, render_mode=None)


class NesFastFactory:
    """Picklable NES worker factory: :func:`retro_harness.fastcore.nes.make_nes_env`.

    Same emulation, power-on and save states as :class:`RetroGameFactory`, so
    states and tapes move freely between the two. Name the ROM by ``game`` and
    ``game_dir`` (its linked ``rom.nes``) or by ``rom_path``.
    """

    def __init__(
        self,
        game: str | None = None,
        *,
        game_dir: str | Path | None = None,
        rom_path: str | Path | None = None,
        render: bool = False,
        audio: bool = False,
    ) -> None:
        if rom_path is None:
            if game is None or game_dir is None:
                raise ValueError("NesFastFactory needs rom_path, or game and game_dir")
            rom_path = Path(game_dir) / "custom_integrations" / game / "rom.nes"
        self.rom_path = str(Path(rom_path).resolve())
        self.render = bool(render)
        self.audio = bool(audio)

    def pool_key(self) -> tuple[Any, ...]:
        return ("nes_fast", self.rom_path, self.render, self.audio)

    def __call__(self) -> Any:
        from retro_harness.fastcore.nes import make_nes_env

        if not Path(self.rom_path).is_file():
            raise FileNotFoundError(f"{self.rom_path}: no ROM; run the game's scripts/setup_rom.py")
        return make_nes_env(self.rom_path, render=self.render, audio=self.audio)


def read_ram(env: Any) -> bytes:
    """Read primary RAM bytes from ``FastEnv``, ``LibretroEnv``, or ``RetroEnv`` without video overhead."""
    fast_read = getattr(env, "read_ram", None)
    if fast_read is not None:
        return fast_read()
    wram = getattr(env, "wram", None)
    if wram is not None:
        return bytes(wram)
    env.data.update_ram()
    return env.get_ram().tobytes()


def _read_ram_view(env: Any) -> bytes | memoryview:
    """Like :func:`read_ram`, without the copy where RAM is one live block."""
    wram = getattr(env, "wram", None)
    if wram is not None and (getattr(env, "system", "snes") != "nes" or env.sram is None):
        return wram
    return read_ram(env)


@dataclass(frozen=True)
class SearchResult:
    """Result of :func:`beam_search` or :func:`policy_beam_search`."""

    found: bool
    frames: int
    chords: tuple[str, ...]
    actions: np.ndarray
    best_score: float
    final_state: bytes | None
    elapsed_s: float
    steps_run: int
    stop_reason: str = "exhausted"
    total_frames_simulated: int = 0


def _step_chord_rows(env: Any, cyc: np.ndarray, chunk: int) -> None:
    _step_cycle_fast(env, cyc, chunk)


def _build_beam_worker_ctx(payload: dict[str, Any]) -> dict[str, Any]:
    slots = StateSlots(
        payload["slots_path"], payload["slot_size"], payload["slot_count"],
        create=False, seed_size=payload["seed_size"],
    )
    cycles = [chord_cycle(c, system=payload["system"]) for c in payload["chords"]]
    return {
        "slots": slots,
        "cycles": cycles,
        "cycle_masks": [np.array([_row_to_mask(row) for row in cyc], dtype=np.uint16) for cyc in cycles],
        "system": payload["system"],
        "chunk": payload["chunk"],
        "eval_fn": payload["eval_fn"],
        "policy_fn": payload.get("policy_fn"),
        "user_ctx": payload["user_ctx"],
        "early_check_every": payload["early_check_every"],
    }


def _eval_chord_branch(
    env: Any,
    seq: Any,
    chunk: int,
    start_frame: int,
    early_every: int,
    eval_fn: Any,
    user_ctx: Any,
) -> tuple[float, Any, bool, bool, int]:
    ran, done, dead, score, bucket = 0, False, False, float("-inf"), None
    if early_every > 0 and early_every < chunk:
        while ran < chunk:
            step_n = min(early_every, chunk - ran)
            _step_cycle_fast(env, seq, step_n, offset=ran)
            ran += step_n
            score, bucket, done, dead = eval_fn(read_ram(env), start_frame + ran, user_ctx)
            if done or dead:
                break
    else:
        _step_cycle_fast(env, seq, chunk)
        ran = chunk
        score, bucket, done, dead = eval_fn(read_ram(env), start_frame + ran, user_ctx)
    return float(score), bucket, bool(done), bool(dead), ran


def _beam_tasks(parents: int, branches: int, tasks: int) -> list[list[tuple[int, int, int]]]:
    """Split every (parent, branch) pair into ``tasks`` even runs of ``(parent, first, end)`` spans.

    One task per parent would leave workers idle whenever the beam is narrower
    than the pool. The runs stay in order, so the result does not depend on ``tasks``.
    """
    total = parents * branches
    tasks = max(1, min(tasks, total))
    out: list[list[tuple[int, int, int]]] = []
    for k in range(tasks):
        at, end = total * k // tasks, total * (k + 1) // tasks
        spans = []
        while at < end:
            parent, first = divmod(at, branches)
            stop = min(branches, first + end - at)
            spans.append((parent, first, stop))
            at += stop - first
        out.append(spans)
    return out


def _beam_expand_worker(
    task: tuple[tuple[int, str], list[tuple[int, int, int, int, int, int]]],
) -> list[tuple[int, int, float, Any, bool, bool, int, np.ndarray | None]]:
    ctx_info, spans = task
    env = worker_env()
    ctx = worker_ctx(ctx_info[0], ctx_info[1], _build_beam_worker_ctx)
    slots: StateSlots = ctx["slots"]
    chunk, eval_fn, policy_fn, user_ctx = ctx["chunk"], ctx["eval_fn"], ctx["policy_fn"], ctx["user_ctx"]
    early_every, system = ctx["early_check_every"], ctx["system"]
    em = env.em
    step_mask = getattr(em, "step_mask", None)
    use_masks = callable(step_mask)
    n_btn = 12 if system.lower() == "snes" else 9

    out: list[tuple[int, int, float, Any, bool, bool, int, np.ndarray | None]] = []
    offset_b = 0 if policy_fn is None else 1  # branch 0 is the policy

    for parent_idx, src_slot, dst_base, start_frame, first, stop in spans:
        for b_idx in range(first, stop):
            slots.load(env, src_slot)
            if b_idx >= offset_b:
                seq = ctx["cycle_masks" if use_masks else "cycles"][b_idx - offset_b]
                score, bucket, done, dead, ran = _eval_chord_branch(
                    env, seq, chunk, start_frame, early_every, eval_fn, user_ctx
                )
                tape = None
            else:
                played: list[np.ndarray] = []
                ran, done, dead, score, bucket = 0, False, False, float("-inf"), None
                for j in range(chunk):
                    act = policy_fn(_read_ram_view(env), start_frame + j, user_ctx)
                    row, mask = _normalize_action(act, system=system, n_btn=n_btn)
                    played.append(row)
                    if use_masks:
                        step_mask(mask)
                    else:
                        em.set_button_mask(row)
                        em.step()
                    ran = j + 1
                    if early_every > 0 and early_every < chunk and (ran % early_every == 0 or ran == chunk):
                        score, bucket, done, dead = eval_fn(read_ram(env), start_frame + ran, user_ctx)
                        if done or dead:
                            break
                if not (early_every > 0 and early_every < chunk):
                    score, bucket, done, dead = eval_fn(read_ram(env), start_frame + ran, user_ctx)
                tape = np.stack(played).astype(np.int8, copy=False) if played else np.zeros((0, n_btn), dtype=np.int8)
            if not dead:
                slots.save(env, dst_base + b_idx)
            out.append((parent_idx, b_idx, float(score), bucket, bool(done), bool(dead), ran, tape))
    return out


def _run_beam(
    start_state: bytes,
    factory: Any,
    eval_fn: Callable[[bytes, int, Any], tuple[float, Any, bool, bool]],
    chords: Sequence[str],
    *,
    policy_fn: Callable[[bytes | memoryview, int, Any], np.ndarray | int | str] | None = None,
    system: str = "snes",
    chunk: int = 8,
    width: int = 12,
    max_steps: int = 200,
    jobs: int = 0,
    user_ctx: Any = None,
    early_check_every: int = 0,
    stop_on_first: bool = True,
    max_per_bucket: int = 2,
    max_wall_s: float = 0.0,
    max_total_frames: int = 0,
    stall_steps: int = 0,
    log_every: int = 0,
) -> SearchResult:
    t0 = time.monotonic()
    chords_tuple = tuple(chords)
    has_policy = policy_fn is not None
    n_branches = (1 if has_policy else 0) + len(chords_tuple)
    if n_branches == 0:
        raise ValueError("chords must be non-empty")
    n_btn = 12 if system.lower() == "snes" else 9
    chord_expanded = [expand_chords([c], int(chunk), system=system) for c in chords_tuple]

    pool_key = factory.pool_key() if hasattr(factory, "pool_key") else repr(factory)
    n_jobs = rollout_jobs(jobs)
    pool, owned = get_pool(pool_key, n_jobs, factory)
    slots, root_slot = make_state_slots(start_state, max(width * n_branches, width), pool=pool)
    # Node: (slot_idx, labels_tuple, chunks_tuple, frames_run, score)
    frontier: list[tuple[int, tuple[str, ...], tuple[np.ndarray, ...], int, float]] = [
        (root_slot, (), (), 0, float("-inf"))
    ]
    best_node = frontier[0]
    best_state_bytes: bytes | None = None
    found, steps_run, stop_reason = False, 0, "exhausted"
    total_frames_simulated, best_tracked, stalled_layers = 0, float("-inf"), 0

    payload = {
        "slots_path": slots.path, "slot_size": slots.size, "slot_count": slots.count,
        "seed_size": slots.seed_size, "system": system, "chords": chords_tuple,
        "chunk": int(chunk), "eval_fn": eval_fn, "policy_fn": policy_fn,
        "user_ctx": user_ctx, "early_check_every": int(early_check_every),
    }

    try:
        with SearchContext(payload) as ctx_info:
            for step_i in range(max_steps):
                if max_wall_s > 0.0 and (time.monotonic() - t0) >= max_wall_s:
                    if not found:
                        stop_reason = "wall_budget"
                    break
                if max_total_frames > 0 and total_frames_simulated >= max_total_frames:
                    if not found:
                        stop_reason = "frame_budget"
                    break

                steps_run = step_i + 1
                write_bank = (step_i + 1) % 2
                tasks = [
                    (ctx_info, [
                        (p, frontier[p][0], slots.slot(write_bank, p * n_branches), frontier[p][3], first, stop)
                        for p, first, stop in spans
                    ])
                    for spans in _beam_tasks(len(frontier), n_branches, n_jobs)
                ]
                candidates: list[tuple[float, Any, int, tuple[str, ...], tuple[np.ndarray, ...], int]] = []
                winner: tuple[float, int, tuple[str, ...], tuple[np.ndarray, ...], int] | None = None
                for batch in pool.map(_beam_expand_worker, tasks, chunksize=1):
                    for parent_idx, b_idx, score, bucket, done, dead, ran, policy_tape in batch:
                        total_frames_simulated += ran
                        if dead:
                            continue
                        _ps, p_labels, p_chunks, p_frames, _ = frontier[parent_idx]
                        child_slot = slots.slot(write_bank, parent_idx * n_branches + b_idx)
                        if has_policy and b_idx == 0:
                            label = "<policy>"
                            chunk_arr = policy_tape if policy_tape is not None else np.zeros((0, n_btn), dtype=np.int8)
                        else:
                            ci = b_idx - (1 if has_policy else 0)
                            label = chords_tuple[ci]
                            chunk_arr = chord_expanded[ci][:ran]
                        c_labels = p_labels + (label,)
                        c_chunks = p_chunks + (chunk_arr,)
                        c_frames = p_frames + ran
                        if done and (
                            winner is None or c_frames < winner[4] or (c_frames == winner[4] and score > winner[0])
                        ):
                            winner = (score, child_slot, c_labels, c_chunks, c_frames)
                        candidates.append((score, bucket, child_slot, c_labels, c_chunks, c_frames))

                if winner is not None:
                    w_score, w_slot, w_labels, w_chunks, w_frames = winner
                    if not found or w_frames < best_node[3] or (w_frames == best_node[3] and w_score > best_node[4]):
                        best_node = (w_slot, w_labels, w_chunks, w_frames, w_score)
                        best_state_bytes = bytes(slots.mm[w_slot * slots.stride : w_slot * slots.stride + slots.size])
                    found, stop_reason = True, "goal"
                    if stop_on_first:
                        break
                if not candidates:
                    break

                candidates.sort(key=lambda item: item[0], reverse=True)
                next_frontier: list[tuple[int, tuple[str, ...], tuple[np.ndarray, ...], int, float]] = []
                bucket_counts: dict[Any, int] = {}
                for score, bucket, c_slot, c_labels, c_chunks, c_frames in candidates:
                    if bucket is not None:
                        cnt = bucket_counts.get(bucket, 0)
                        if cnt >= max_per_bucket:
                            continue
                        bucket_counts[bucket] = cnt + 1
                    next_frontier.append((c_slot, c_labels, c_chunks, c_frames, score))
                    if len(next_frontier) >= width:
                        break
                if not next_frontier:
                    top = candidates[0]
                    next_frontier.append((top[2], top[3], top[4], top[5], top[0]))

                frontier = next_frontier
                layer_best = frontier[0][4]
                if layer_best > best_tracked + 1e-6:
                    best_tracked, stalled_layers = layer_best, 0
                else:
                    stalled_layers += 1

                if not found and layer_best > best_node[4]:
                    best_node = frontier[0]
                    bs = best_node[0]
                    best_state_bytes = bytes(slots.mm[bs * slots.stride : bs * slots.stride + slots.size])

                if log_every > 0 and (steps_run % log_every == 0):
                    tag = "policy-beam" if has_policy else "beam"
                    print(
                        f"[{tag}] step={steps_run}/{max_steps} best={best_node[4]:.2f} "
                        f"frontier={len(frontier)} frames={total_frames_simulated} dt={time.monotonic() - t0:.1f}s",
                        flush=True,
                    )

                if not found:
                    if max_wall_s > 0.0 and (time.monotonic() - t0) >= max_wall_s:
                        stop_reason = "wall_budget"
                        break
                    if max_total_frames > 0 and total_frames_simulated >= max_total_frames:
                        stop_reason = "frame_budget"
                        break
                    if stall_steps > 0 and stalled_layers >= stall_steps:
                        stop_reason = "stalled"
                        break
    finally:
        slots.close()
        if owned:
            pool.close()
            pool.join()

    actions = (
        np.concatenate(best_node[2], axis=0).astype(np.int8, copy=False)[: best_node[3]]
        if best_node[2]
        else np.zeros((0, n_btn), dtype=np.int8)
    )
    return SearchResult(
        found=found, frames=best_node[3], chords=best_node[1], actions=actions,
        best_score=best_node[4], final_state=best_state_bytes,
        elapsed_s=time.monotonic() - t0, steps_run=steps_run,
        stop_reason=stop_reason, total_frames_simulated=total_frames_simulated,
    )


def beam_search(
    start_state: bytes,
    factory: Any,
    eval_fn: Callable[[bytes, int, Any], tuple[float, Any, bool, bool]],
    chords: Sequence[str],
    *,
    system: str = "snes",
    chunk: int = 8,
    width: int = 12,
    max_steps: int = 200,
    jobs: int = 0,
    user_ctx: Any = None,
    early_check_every: int = 0,
    stop_on_first: bool = True,
    max_per_bucket: int = 2,
    max_wall_s: float = 0.0,
    max_total_frames: int = 0,
    stall_steps: int = 0,
    log_every: int = 0,
) -> SearchResult:
    """Parallel beam search from ``start_state`` over ``chords`` with optional budget/stall caps."""
    return _run_beam(
        start_state, factory, eval_fn, chords, policy_fn=None, system=system, chunk=chunk,
        width=width, max_steps=max_steps, jobs=jobs, user_ctx=user_ctx,
        early_check_every=early_check_every, stop_on_first=stop_on_first,
        max_per_bucket=max_per_bucket, max_wall_s=max_wall_s,
        max_total_frames=max_total_frames, stall_steps=stall_steps, log_every=log_every,
    )


def policy_beam_search(
    start_state: bytes,
    factory: Any,
    policy_fn: Callable[[bytes | memoryview, int, Any], np.ndarray | int | str],
    eval_fn: Callable[[bytes, int, Any], tuple[float, Any, bool, bool]],
    override_chords: Sequence[str] = (),
    *,
    system: str = "snes",
    chunk: int = 8,
    width: int = 12,
    max_steps: int = 200,
    jobs: int = 0,
    user_ctx: Any = None,
    early_check_every: int = 0,
    stop_on_first: bool = True,
    max_per_bucket: int = 2,
    max_wall_s: float = 0.0,
    max_total_frames: int = 0,
    stall_steps: int = 0,
    log_every: int = 0,
) -> SearchResult:
    """Policy-guided parallel beam search: branch 0 runs ``policy_fn``, branches 1..K play ``override_chords``."""
    return _run_beam(
        start_state, factory, eval_fn, override_chords, policy_fn=policy_fn, system=system, chunk=chunk,
        width=width, max_steps=max_steps, jobs=jobs, user_ctx=user_ctx,
        early_check_every=early_check_every, stop_on_first=stop_on_first,
        max_per_bucket=max_per_bucket, max_wall_s=max_wall_s,
        max_total_frames=max_total_frames, stall_steps=stall_steps, log_every=log_every,
    )


def _race_worker(task: tuple[Any, Any, tuple[int, str]]) -> Any:
    fn, job, ctx_info = task
    env = worker_env()
    start = worker_ctx(ctx_info[0], ctx_info[1])
    if env.em.set_state(start) is False:
        raise RuntimeError("race_trials: restore failed")
    env.data.update_ram()
    return fn(env, job)


def race_trials(
    start_state: bytes,
    factory: Any,
    fn: Callable[[Any, Any], Any],
    jobs_list: Sequence[Any],
    *,
    jobs: int = 0,
) -> list[Any]:
    """Run ``fn(env, job)`` in parallel worker emulators restored to ``start_state``."""
    pool_key = factory.pool_key() if hasattr(factory, "pool_key") else repr(factory)
    pool, owned = get_pool(pool_key, rollout_jobs(jobs), factory)
    try:
        with SearchContext(start_state) as ctx_info:
            return pool.map(_race_worker, [(fn, job, ctx_info) for job in jobs_list], chunksize=1)
    finally:
        if owned:
            pool.close()
            pool.join()


def _race_params_worker(env: Any, item: tuple[Callable[[Any, Any], Any], Any]) -> Any:
    rollout_fn, param = item
    try:
        return rollout_fn(env, param)
    except (RuntimeError, TimeoutError):
        return None


def _default_race_rank(res: Any) -> tuple[bool, float, int]:
    if res is None or res is False:
        return (False, float("-inf"), 10**9)
    if isinstance(res, bool):
        return (res, 1.0 if res else float("-inf"), 0)
    if isinstance(res, (int, float, np.number)):
        return (True, float(res), 0)
    if isinstance(res, dict):
        passed = bool(res.get("passed", res.get("done", res.get("found", res.get("ok", True)))))
        return (passed, float(res.get("score", res.get("best_score", 0.0))), int(res.get("frames", 0)))
    if isinstance(res, tuple) and len(res) >= 2 and isinstance(res[0], (bool, np.bool_)):
        frames = int(res[2]) if len(res) >= 3 and isinstance(res[2], (int, np.integer)) else 0
        return (bool(res[0]), float(res[1]), frames)
    for attr in ("passed", "done", "found", "ok"):
        if hasattr(res, attr):
            return (
                bool(getattr(res, attr)),
                float(getattr(res, "score", getattr(res, "best_score", 0.0))),
                int(getattr(res, "frames", 0)),
            )
    return (True, 0.0, 0)


def race_params(
    start_state: bytes,
    factory: Any,
    rollout_fn: Callable[[Any, Any], Any],
    param_grid: Sequence[Any],
    *,
    jobs: int = 0,
    key_fn: Callable[[Any], tuple[bool, float, int]] | None = None,
    require_pass: bool = False,
) -> tuple[Any, Any, list[tuple[Any, Any]]]:
    """Evaluate ``rollout_fn(env, param)`` over ``param_grid``; returns ``(best_param, best_result, all_results)``."""
    params = list(param_grid)
    if not params:
        return None, None, []
    results = race_trials(start_state, factory, _race_params_worker, [(rollout_fn, p) for p in params], jobs=jobs)
    all_results = list(zip(params, results))
    rank_fn = _default_race_rank if key_fn is None else key_fn

    best_param, best_result, best_key = None, None, None
    for param, res in all_results:
        if res is None:
            continue
        passed, score, frames = rank_fn(res)
        if require_pass and not passed:
            continue
        cand_key = (1 if passed else 0, float(score), -int(frames))
        if best_key is None or cand_key > best_key:
            best_key, best_param, best_result = cand_key, param, res
    return best_param, best_result, all_results


def replay_and_record(
    env: Any,
    actions: np.ndarray,
    out_mp4: str | Path,
    *,
    start_state: bytes | None = None,
    fps: int | float = 60,
    scale: int = 2,
    audio: bool = True,
    manifest_path: str | Path | None = None,
    tape_npz_path: str | Path | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Replay ``actions`` cleanly through ``env`` and encode an MP4 (plus optional manifest/npz)."""
    from retro_harness.video import FrameVideoWriter

    obs, _ = env.reset()
    if start_state is not None:
        if env.em.set_state(start_state) is False:
            raise RuntimeError("replay_and_record: failed to restore start_state")
        obs = env.em.get_screen()

    h, w = obs.shape[:2]
    audio_rate = int(env.em.get_audio_rate()) if audio and hasattr(env.em, "get_audio_rate") else 0
    arr = np.asarray(actions, dtype=np.int8)
    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    with FrameVideoWriter(
        out_mp4, width=w, height=h, fps=fps, scale=scale,
        audio_rate=audio_rate if audio and audio_rate > 0 else None, footer=True,
    ) as writer:
        for i in range(len(arr)):
            obs, _, _, _, _ = env.step(arr[i])
            pcm = env.em.get_audio() if audio and audio_rate > 0 else None
            writer.write(obs, audio=pcm, action=arr[i])

    sha = hashlib.sha256(arr.tobytes()).hexdigest()
    if tape_npz_path is not None:
        tp = Path(tape_npz_path)
        tp.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(tp, actions=arr)

    meta: dict[str, Any] = {
        "video": str(out_mp4), "frames": int(len(arr)), "duration_s": round(len(arr) / float(fps), 3),
        "tape_sha256": sha, "power_on": start_state is None, "state_loads": 0, "ram_writes": 0,
    }
    if extra_meta:
        meta.update(extra_meta)
    if manifest_path is not None:
        mp = Path(manifest_path)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


__all__ = [
    "LibretroFastFactory", "NES_BUTTONS", "NesFastFactory", "RetroGameFactory", "SNES_BUTTONS",
    "SearchResult", "SnesFastFactory", "action_to_chord", "beam_search", "chord", "chord_cycle",
    "expand_chords", "policy_beam_search", "race_params", "race_trials", "read_ram", "replay_and_record",
]
