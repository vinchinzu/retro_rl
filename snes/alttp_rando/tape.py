"""Bank, verify, fork, and replay committed SNES-12 power-on tapes for ALTTP Rando."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from typing import Any

import numpy as np

from retro_harness.controls import SNES_DOWN, SNES_LEFT, SNES_RIGHT, SNES_UP

TAPE_VERSION = 1
SNES_NUM_BUTTONS = 12


def compute_file_sha256(path: Path | str) -> str:
    """Return the hex SHA-256 digest of a file on disk."""
    h = sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_env_wram_bytes(env: Any) -> bytes:
    """Read raw 128 KiB ``$7E/$7F`` WRAM bytes from an emulator without mutating state.

    Handles direct 128 KiB ``env.wram``, ``env.data.memory.blocks[0x7E0000]``, and
    concatenated ``env.get_ram()`` buffers (both vanilla 144 KiB ``0x24000`` and
    ALTTPR 32 KiB SRAM 168 KiB ``0x2A000``, where bank ``$7E/$7F`` sits at the tail
    128 KiB ``raw[-0x20000:]``).
    """
    wram = getattr(env, "wram", None)
    if wram is not None:
        raw = bytes(wram)
        return raw[-0x20000:] if len(raw) > 0x20000 else raw
    data = getattr(env, "data", None)
    memory = getattr(data, "memory", None)
    blocks = getattr(memory, "blocks", None)
    if blocks is not None and 0x7E0000 in blocks:
        b7e = bytes(blocks[0x7E0000])
        if len(b7e) >= 0x20000:
            return b7e[:0x20000]
        if 0x7F0000 in blocks:
            return (b7e + bytes(blocks[0x7F0000]))[:0x20000]
        return b7e
    get_ram = getattr(env, "get_ram", None)
    if callable(get_ram):
        raw_obj = get_ram()
        raw = raw_obj.tobytes() if hasattr(raw_obj, "tobytes") else bytes(raw_obj)
        return raw[-0x20000:] if len(raw) > 0x20000 else raw
    raise AttributeError(f"Cannot read WRAM/RAM bytes from {type(env).__name__}")


def ram_digest(env: Any) -> str:
    """Return the SHA-256 hex digest of the emulator's current WRAM/RAM."""
    return sha256(read_env_wram_bytes(env)).hexdigest()


def has_opposing_dpad(action: np.ndarray | Sequence[int]) -> bool:
    """Return True if a single SNES-12 action presses UP+DOWN or LEFT+RIGHT."""
    arr = np.asarray(action)
    if arr.size < SNES_NUM_BUTTONS:
        return False
    return bool(
        (int(arr[SNES_UP]) and int(arr[SNES_DOWN]))
        or (int(arr[SNES_LEFT]) and int(arr[SNES_RIGHT]))
    )


def opposing_dpad_frames(actions: np.ndarray | Sequence[np.ndarray]) -> int:
    """Count SNES-12 frames that press UP+DOWN or LEFT+RIGHT simultaneously."""
    arr = np.asarray(actions)
    if arr.size == 0:
        return 0
    if arr.ndim == 1:
        return 1 if has_opposing_dpad(arr) else 0
    return int(
        np.count_nonzero(
            (arr[:, SNES_UP] & arr[:, SNES_DOWN])
            | (arr[:, SNES_LEFT] & arr[:, SNES_RIGHT])
        )
    )


def sanitize_snes_action(action: np.ndarray | Sequence[int]) -> np.ndarray:
    """Return a clean uint8 SNES-12 copy with any opposing D-pad pairs cleared."""
    arr = np.asarray(action, dtype=np.uint8).reshape(SNES_NUM_BUTTONS).copy()
    arr[arr > 1] = 1
    if arr[SNES_UP] and arr[SNES_DOWN]:
        arr[SNES_UP] = 0
        arr[SNES_DOWN] = 0
    if arr[SNES_LEFT] and arr[SNES_RIGHT]:
        arr[SNES_LEFT] = 0
        arr[SNES_RIGHT] = 0
    return arr


def compute_tape_sha256(
    actions: np.ndarray,
    *,
    rom_sha256: str,
    seed_id: str,
    boot_frames: int,
    mode: str,
    step_boundaries: Sequence[int],
    boundaries: Sequence[dict[str, Any]],
) -> str:
    """Compute a deterministic integrity hash over tape inputs and boundary headers."""
    arr = np.asarray(actions, dtype=np.uint8).reshape(-1, SNES_NUM_BUTTONS)
    header = {
        "version": TAPE_VERSION,
        "rom_sha256": str(rom_sha256),
        "seed_id": str(seed_id),
        "boot_frames": int(boot_frames),
        "mode": str(mode),
        "step_boundaries": [int(b) for b in step_boundaries],
        "boundaries": [
            {
                "end_frame": int(b["end_frame"]),
                "ram_sha256": str(b["ram_sha256"]),
            }
            for b in boundaries
        ],
    }
    h = sha256()
    h.update(json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    h.update(b"\x00")
    h.update(arr.tobytes())
    return h.hexdigest()


class RouteTape:
    """Committed SNES-12 frame tape with boundary RAM digests and forkable checkpoints.

    Serialized ``.npz`` archives contain:
    - ``actions``: ``uint8`` array of shape ``(N, 12)`` with values in ``{0, 1}``
    - ``step_boundaries``: ``int64`` 1D array of boundary end-frame offsets
    - ``step_meta``: JSON string holding version, digests, boundaries, checkpoint, and fork snapshots
    - ``rom_sha256``, ``tape_sha256``, ``seed_id``, ``boot_frames``, ``mode`` scalars
    """

    def __init__(
        self,
        path: Path | str,
        rom: Path | str | None = None,
        *,
        rom_sha256: str | None = None,
        seed_id: str = "",
        boot_frames: int = 0,
        mode: str = "open",
    ) -> None:
        self.path = Path(path)
        if rom_sha256 is not None:
            self.rom_sha256 = str(rom_sha256)
        elif rom is not None:
            self.rom_sha256 = compute_file_sha256(Path(rom))
        else:
            self.rom_sha256 = ""
        self.tape_sha256: str = ""
        self.seed_id: str = str(seed_id)
        self.boot_frames: int = int(boot_frames)
        self.mode: str = str(mode)
        self.frames: list[np.ndarray] = []
        self.boundaries: list[dict[str, Any]] = []
        self.checkpoint: dict[str, Any] = {}
        self.step_checkpoints: list[dict[str, Any]] = []

    @property
    def step_boundaries(self) -> list[int]:
        """Return boundary end-frame indices."""
        return [int(b["end_frame"]) for b in self.boundaries]

    def action_array(self) -> np.ndarray:
        """Return all banked frames as a ``(N, 12)`` ``uint8`` ndarray."""
        if not self.frames:
            return np.zeros((0, SNES_NUM_BUTTONS), dtype=np.uint8)
        return np.asarray(self.frames, dtype=np.uint8).reshape(-1, SNES_NUM_BUTTONS)

    def append(self, action: np.ndarray | Sequence[int]) -> None:
        """Bank a single SNES-12 action frame."""
        arr = np.asarray(action, dtype=np.uint8).reshape(SNES_NUM_BUTTONS).copy()
        if np.any(arr > 1):
            raise ValueError(f"Action values must be 0 or 1, got max={int(arr.max())}")
        self.frames.append(arr)

    def extend(self, actions: np.ndarray | Sequence[np.ndarray]) -> None:
        """Bank a sequence or ``(K, 12)`` array of SNES-12 action frames."""
        arr = np.asarray(actions, dtype=np.uint8)
        if arr.size == 0:
            return
        arr = arr.reshape(-1, SNES_NUM_BUTTONS)
        if np.any(arr > 1):
            raise ValueError("Action values must be 0 or 1")
        for row in arr:
            self.frames.append(row.copy())

    def load(self, *, verify_rom: bool = True) -> None:
        """Load and validate an existing ``.npz`` tape archive."""
        with np.load(self.path, allow_pickle=False) as tape:
            if "step_meta" in tape:
                meta = json.loads(str(tape["step_meta"].item()))
            elif "metadata" in tape:
                meta = json.loads(str(tape["metadata"].item()))
            else:
                raise ValueError("Tape archive missing 'step_meta' JSON payload")
            frames = tape["actions"]
            stored_boundaries = (
                [int(x) for x in tape["step_boundaries"].tolist()]
                if "step_boundaries" in tape
                else None
            )

        if int(meta.get("version", 0)) != TAPE_VERSION:
            raise ValueError(f"Unsupported tape version: {meta.get('version')}")
        file_rom_sha = str(meta.get("rom_sha256", ""))
        if verify_rom and self.rom_sha256 and file_rom_sha != self.rom_sha256:
            raise ValueError(
                f"Tape ROM SHA-256 mismatch: expected {self.rom_sha256}, got {file_rom_sha}"
            )
        if not self.rom_sha256:
            self.rom_sha256 = file_rom_sha

        if (
            frames.dtype != np.uint8
            or frames.ndim != 2
            or frames.shape[1] != SNES_NUM_BUTTONS
            or bool(np.any(frames > 1))
        ):
            raise ValueError("Invalid SNES-12 action array")

        boundaries = list(meta.get("boundaries", ()))
        counts = [int(boundary["end_frame"]) for boundary in boundaries]
        if not counts or counts != sorted(counts) or counts[0] < 0 or counts[-1] != len(frames):
            raise ValueError("Invalid tape frame boundaries")
        if stored_boundaries is not None and stored_boundaries != counts:
            raise ValueError("step_boundaries array does not match boundary metadata")

        seed_id = str(meta.get("seed_id", ""))
        boot_frames = int(meta.get("boot_frames", 0))
        mode = str(meta.get("mode", "open"))
        expected_tape_sha = compute_tape_sha256(
            frames,
            rom_sha256=file_rom_sha,
            seed_id=seed_id,
            boot_frames=boot_frames,
            mode=mode,
            step_boundaries=counts,
            boundaries=boundaries,
        )
        stored_tape_sha = str(meta.get("tape_sha256", ""))
        if stored_tape_sha and stored_tape_sha != expected_tape_sha:
            raise ValueError(
                f"Tape integrity SHA-256 mismatch: expected {expected_tape_sha}, got {stored_tape_sha}"
            )

        self.seed_id = seed_id
        self.boot_frames = boot_frames
        self.mode = mode
        self.tape_sha256 = stored_tape_sha or expected_tape_sha
        self.boundaries = boundaries
        self.frames = [row.copy() for row in frames]
        self.checkpoint = dict(meta.get("checkpoint", {}))
        self.step_checkpoints = list(meta.get("step_checkpoints", ()))

    def _compact_checkpoint(self, end_frame: int, checkpoint: dict[str, Any]) -> dict[str, Any]:
        """Store a compact forkable snapshot without duplicating the full ``steps`` log."""
        steps = checkpoint.get("steps", ())
        return {
            "end_frame": int(end_frame),
            "world": deepcopy(checkpoint.get("world", {})),
            "location": deepcopy(checkpoint.get("location", {})),
            "total_frames": int(checkpoint.get("total_frames", end_frame)),
            "checks": deepcopy(list(checkpoint.get("checks", ()))),
            "items": deepcopy(list(checkpoint.get("items", ()))),
            "step_count": len(steps),
        }

    def load_checkpoint_at(self, boundary_index: int) -> dict[str, Any] | None:
        """Reconstruct a full checkpoint dict at ``boundary_index``, if stored."""
        if boundary_index < 0 or boundary_index >= len(self.boundaries):
            raise IndexError(f"boundary_index out of range: {boundary_index}")
        end_frame = int(self.boundaries[boundary_index]["end_frame"])
        for snap in self.step_checkpoints:
            if int(snap["end_frame"]) == end_frame:
                step_count = int(snap.get("step_count", 0))
                return {
                    "world": deepcopy(snap.get("world", {})),
                    "location": deepcopy(snap.get("location", {})),
                    "steps": deepcopy(list(self.checkpoint.get("steps", ()))[:step_count]),
                    "total_frames": int(snap.get("total_frames", end_frame)),
                    "checks": deepcopy(list(snap.get("checks", ()))),
                    "items": deepcopy(list(snap.get("items", ()))),
                }
        if boundary_index == len(self.boundaries) - 1 and self.checkpoint:
            return deepcopy(self.checkpoint)
        return None

    def _write_npz(self) -> None:
        actions_arr = self.action_array()
        boundary_frames = self.step_boundaries
        self.tape_sha256 = compute_tape_sha256(
            actions_arr,
            rom_sha256=self.rom_sha256,
            seed_id=self.seed_id,
            boot_frames=self.boot_frames,
            mode=self.mode,
            step_boundaries=boundary_frames,
            boundaries=self.boundaries,
        )
        meta: dict[str, Any] = {
            "version": TAPE_VERSION,
            "rom_sha256": self.rom_sha256,
            "tape_sha256": self.tape_sha256,
            "seed_id": self.seed_id,
            "boot_frames": int(self.boot_frames),
            "mode": self.mode,
            "boundaries": self.boundaries,
            "checkpoint": self.checkpoint,
        }
        if self.step_checkpoints:
            meta["step_checkpoints"] = self.step_checkpoints

        self.path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=self.path.parent, suffix=".npz", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            np.savez_compressed(
                tmp_path,
                actions=actions_arr,
                step_boundaries=np.asarray(boundary_frames, dtype=np.int64),
                step_meta=json.dumps(meta),
                rom_sha256=self.rom_sha256,
                tape_sha256=self.tape_sha256,
                seed_id=self.seed_id,
                boot_frames=np.int64(self.boot_frames),
                mode=self.mode,
            )
            tmp_path.replace(self.path)
        finally:
            tmp_path.unlink(missing_ok=True)

    def save(
        self,
        env: Any,
        checkpoint: dict[str, Any],
        *,
        events: Sequence[str] | None = None,
        save_fork_checkpoint: bool = False,
    ) -> None:
        """Record a RAM boundary digest at the current tip and atomically save ``.npz``."""
        boundary: dict[str, Any] = {
            "end_frame": len(self.frames),
            "ram_sha256": ram_digest(env),
        }
        if events:
            boundary["events"] = [str(ev) for ev in events]
        self.boundaries.append(boundary)
        self.checkpoint = deepcopy(checkpoint)
        if save_fork_checkpoint:
            self.step_checkpoints.append(self._compact_checkpoint(len(self.frames), checkpoint))
        self._write_npz()

    def fork(
        self,
        dest_path: Path | str,
        *,
        boundary_index: int | None = None,
        checkpoint: dict[str, Any] | None = None,
    ) -> RouteTape:
        """Write an independent tape forked at ``boundary_index`` (default: tip)."""
        idx = len(self.boundaries) - 1 if boundary_index is None else int(boundary_index)
        if idx < 0 or idx >= len(self.boundaries):
            raise IndexError(f"boundary_index out of range: {idx}")
        fork_ckpt = checkpoint if checkpoint is not None else self.load_checkpoint_at(idx)
        if fork_ckpt is None:
            raise ValueError(
                f"No forkable checkpoint stored at boundary {idx} "
                f"(end_frame={self.boundaries[idx]['end_frame']})"
            )
        end_frame = int(self.boundaries[idx]["end_frame"])
        forked = RouteTape(
            dest_path,
            rom_sha256=self.rom_sha256,
            seed_id=self.seed_id,
            boot_frames=min(self.boot_frames, end_frame),
            mode=self.mode,
        )
        forked.frames = [row.copy() for row in self.frames[:end_frame]]
        forked.boundaries = [deepcopy(b) for b in self.boundaries[: idx + 1]]
        forked.checkpoint = deepcopy(fork_ckpt)
        forked.step_checkpoints = [
            deepcopy(c) for c in self.step_checkpoints if int(c["end_frame"]) <= end_frame
        ]
        forked._write_npz()
        return forked

    def find_boundary_for_step(self, step_count: int) -> int:
        """Return boundary index whose checkpoint has ``step_count`` completed steps."""
        target = int(step_count)
        if target < 0:
            raise ValueError(f"step_count must be >= 0, got {target}")
        end_to_idx = {int(b["end_frame"]): idx for idx, b in enumerate(self.boundaries)}
        best_idx: int | None = None
        best_steps = -1
        for snap in self.step_checkpoints:
            sc = int(snap.get("step_count", -1))
            ef = int(snap.get("end_frame", -1))
            idx = end_to_idx.get(ef)
            if idx is None:
                continue
            if sc == target:
                return idx
            if sc < target and sc > best_steps:
                best_steps = sc
                best_idx = idx
        if target == len(self.checkpoint.get("steps", ())) and self.boundaries:
            return len(self.boundaries) - 1
        if best_idx is not None:
            return best_idx
        raise ValueError(f"No forkable checkpoint found at or before step {target}")

    def find_last_failed_step_index(self) -> int | None:
        """Return the 1-based ``step_index`` of the most recent failed step."""
        steps = self.checkpoint.get("steps", ())
        for idx in range(len(steps) - 1, -1, -1):
            st = steps[idx]
            if isinstance(st, dict) and not bool(st.get("success", True)):
                return int(st.get("step_index", idx + 1))
        return None

    def replay(
        self,
        env: Any,
        *,
        on_frame: Callable[[int, Any], None] | None = None,
        stop_boundary: int | None = None,
    ) -> None:
        """Replay from power-on and assert every boundary RAM digest matches."""
        env.reset()
        limit = len(self.boundaries) if stop_boundary is None else int(stop_boundary) + 1
        if limit < 0 or limit > len(self.boundaries):
            raise IndexError(f"stop_boundary out of range: {stop_boundary}")
        start = 0
        for boundary in self.boundaries[:limit]:
            end = int(boundary["end_frame"])
            for index in range(start, end):
                env.step(self.frames[index])
                if on_frame is not None:
                    on_frame(index + 1, env)
            if ram_digest(env) != str(boundary["ram_sha256"]):
                raise ValueError(f"Replay diverged at frame {end}")
            start = end

    def extract_step_repro(
        self,
        env: Any,
        step_index: int,
        out_dir: Path | str,
        *,
        rom_path: Path | None = None,
        spoiler_path: Path | None = None,
    ) -> dict[str, Any]:
        """Replay to entry boundary of ``step_index`` (1-based), dump ``.state``, and emit a 1-step repro command."""
        steps = list(self.checkpoint.get("steps", ()))
        if step_index == -1:
            last_fail = self.find_last_failed_step_index()
            if last_fail is None:
                raise ValueError("Tape has no failed steps to reproduce")
            step_index = last_fail
        if step_index < 1 or step_index > len(steps):
            raise ValueError(f"step_index {step_index} out of range 1..{len(steps)}")
        step_rec = steps[step_index - 1]
        entry_boundary = self.find_boundary_for_step(step_index - 1)
        self.replay(env, stop_boundary=entry_boundary)
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        state_path = out_path / f"{self.path.stem}_step{step_index}_entry.state"
        em = getattr(env, "em", env)
        get_state = getattr(em, "get_state", None) or getattr(env, "get_state", None)
        if not callable(get_state):
            raise AttributeError("Environment does not support get_state() for repro extraction")
        state_path.write_bytes(get_state())

        rom_arg = str(rom_path) if rom_path is not None else "<ROM>"
        cmd_parts = [
            "QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy",
            "uv run python -m alttp_rando",
            f"--rom {rom_arg}",
            f"--state {state_path}",
            "--steps 1",
        ]
        if spoiler_path is not None:
            cmd_parts.append(f"--spoiler {spoiler_path}")
        repro_cmd = " ".join(cmd_parts)
        info = {
            "tape_path": str(self.path),
            "seed_id": self.seed_id,
            "step_index": int(step_index),
            "entry_boundary": int(entry_boundary),
            "entry_frame": int(self.boundaries[entry_boundary]["end_frame"]),
            "state_path": str(state_path),
            "step_id": str(step_rec.get("step_id", "")),
            "kind": str(step_rec.get("kind", "")),
            "target_location": step_rec.get("target_location"),
            "from_region": str(step_rec.get("from_region", "")),
            "to_region": str(step_rec.get("to_region", "")),
            "edge_key": str(step_rec.get("edge_key", "")),
            "detail": str(step_rec.get("detail", "")),
            "command": repro_cmd,
        }
        meta_path = out_path / f"{self.path.stem}_step{step_index}_repro.json"
        meta_path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        info["repro_json"] = str(meta_path)
        return info


__all__ = [
    "RouteTape",
    "SNES_NUM_BUTTONS",
    "TAPE_VERSION",
    "compute_file_sha256",
    "compute_tape_sha256",
    "has_opposing_dpad",
    "opposing_dpad_frames",
    "ram_digest",
    "read_env_wram_bytes",
    "sanitize_snes_action",
]
