"""Per-frame telemetry trace for an ALttP Clean master tape.

A single guarded power-on pass produces:
  - ``recordings/review/<stem_name>/telemetry.npz`` (per-frame WRAM & pad arrays)
  - ``recordings/review/<stem_name>/splits.json``   (ALttP NMG split scan)
  - ``recordings/review/<stem_name>/leg_<id>_leave.state`` (per-leg checkpoints)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, Callable

import numpy as np

from alttp.paths import GAME_DIR
from alttp.ram import (
    DARK_WORLD_FLAG,
    EQUIP_SWORD,
    INDOORS,
    LINK_HP,
    LINK_ITEM_LAMP,
    LINK_LAYER,
    LINK_MAX_HP,
    LINK_X,
    LINK_Y,
    MODULE,
    NUM_KEYS,
    ROOM_ID,
    SCREEN_ID,
    SRAM_PROGRESS,
    SUBMODULE,
    wram_index,
)
from alttp.splice.assemble import (
    BOOTS_ADDR,
    CRYSTALS_ADDR,
    GAME_MODE_INDOORS,
    GAME_MODE_OVERWORLD,
    PENDANTS_ADDR,
    load_actions_array,
    tape_sha256,
)
from alttp.splice.benchmark import scan_master_splits

REVIEW_DIR = GAME_DIR / "recordings" / "review"

_COLUMN_DTYPES: dict[str, str] = {
    "mode": "u1",
    "sub": "u1",
    "indoors": "u1",
    "room_id": "u2",
    "screen_id": "u1",
    "dark_world": "u1",
    "layer": "u1",
    "x": "u2",
    "y": "u2",
    "hp": "u1",
    "max_hp": "u1",
    "keys": "u1",
    "pendants": "u1",
    "crystals": "u1",
    "progress": "u1",
    "sword": "u1",
    "lamp": "u1",
    "boots": "u1",
    "pad": "u2",
}


def review_dir(stem: Path | str) -> Path:
    p = Path(stem)
    if p.suffix in (".json", ".npz"):
        p = p.with_suffix("")
    return REVIEW_DIR / p.name


def pack_pad_masks(actions: np.ndarray) -> np.ndarray:
    """Pack ``(N, 12)`` binary button rows into ``uint16`` bitmasks."""
    if len(actions) == 0:
        return np.zeros(0, dtype=np.uint16)
    weights = (1 << np.arange(12, dtype=np.uint16))
    return (actions.astype(np.uint16) * weights).sum(axis=1, dtype=np.uint16)


@dataclass
class Telemetry:
    """Per-frame columns of one traced ALttP master tape (index ``i`` = after input ``i``)."""

    cols: dict[str, np.ndarray]
    actions: np.ndarray
    legs: list[dict[str, Any]]
    splits: dict[str, Any]
    report: dict[str, Any]
    stem: str

    def __len__(self) -> int:
        return len(self.cols["mode"])

    def __getattr__(self, name: str) -> np.ndarray:
        cols = self.__dict__.get("cols", {})
        if name in cols:
            return cols[name]
        raise AttributeError(name)

    @cached_property
    def video_start(self) -> int:
        """First frame of live gameplay (mode 0x07 or 0x09), or 0."""
        live = np.nonzero((self.cols["mode"] == GAME_MODE_INDOORS) | (self.cols["mode"] == GAME_MODE_OVERWORLD))[0]
        return int(live[0]) if len(live) else 0

    def leg_bounds(self) -> list[tuple[int, int, dict[str, Any]]]:
        """``(start_frame, end_frame, leg_record)`` clipped to traced length."""
        out: list[tuple[int, int, dict[str, Any]]] = []
        n = len(self)
        for leg in self.legs:
            s = int(leg["start_frame"])
            e = min(int(leg["end_frame"]), n)
            if s < n and e > s:
                out.append((s, e, leg))
        return out

    def leg_span(self, leg_id: str) -> tuple[int, int]:
        for s, e, leg in self.leg_bounds():
            if str(leg["leg_id"]) == leg_id:
                return s, e
        raise KeyError(f"leg {leg_id!r} not in traced tape")

    def locate(self, index: int) -> tuple[dict[str, Any], int]:
        """Return ``(leg_record, offset_inside_leg)`` for frame ``index``."""
        bounds = self.leg_bounds()
        if bounds and 0 <= index < len(self):
            for s, e, leg in bounds:
                if s <= index < e:
                    return leg, index - s
            s, _e, leg = bounds[-1]
            return leg, index - s
        return {"leg_id": "unknown", "name": "unknown", "mode": "unknown"}, max(0, index)


def load_tape_pair(stem: Path | str) -> tuple[dict[str, Any], np.ndarray]:
    p = Path(stem)
    if p.suffix in (".json", ".npz"):
        p = p.with_suffix("")
    report = json.loads(p.with_suffix(".json").read_text()) if p.with_suffix(".json").is_file() else {}
    actions = load_actions_array(p.with_suffix(".npz"))
    return report, actions


def _u8(ram: np.ndarray, offset: int) -> int:
    idx = wram_index(offset)
    return int(ram[idx]) if 0 <= idx < len(ram) else 0


def _u16(ram: np.ndarray, offset: int) -> int:
    idx = wram_index(offset)
    if 0 <= idx and idx + 1 < len(ram):
        return int(ram[idx]) | (int(ram[idx + 1]) << 8)
    return 0


def trace(
    stem: Path | str,
    *,
    max_frames: int | None = None,
    save_checkpoints: bool = True,
    env_factory: Callable[[], Any] | None = None,
) -> Telemetry:
    """Single power-on pass writing ``telemetry.npz``, ``splits.json``, and leg checkpoints."""
    p = Path(stem)
    if p.suffix in (".json", ".npz"):
        p = p.with_suffix("")
    report, actions = load_tape_pair(p)
    if max_frames is not None and max_frames > 0:
        actions = actions[:max_frames]
    total = len(actions)
    digest = tape_sha256(actions)

    cols = {name: np.zeros(total, dtype=dtype) for name, dtype in _COLUMN_DTYPES.items()}
    cols["pad"] = pack_pad_masks(actions)

    def on_frame(frame_no: int, ram: np.ndarray, _env: Any) -> None:
        i = frame_no - 1
        cols["mode"][i] = _u8(ram, MODULE)
        cols["sub"][i] = _u8(ram, SUBMODULE)
        cols["indoors"][i] = 1 if _u8(ram, INDOORS) else 0
        cols["room_id"][i] = _u16(ram, ROOM_ID)
        cols["screen_id"][i] = _u8(ram, SCREEN_ID)
        cols["dark_world"][i] = 1 if _u8(ram, DARK_WORLD_FLAG) else 0
        cols["layer"][i] = _u8(ram, LINK_LAYER)
        cols["x"][i] = _u16(ram, LINK_X)
        cols["y"][i] = _u16(ram, LINK_Y)
        cols["hp"][i] = _u8(ram, LINK_HP)
        cols["max_hp"][i] = _u8(ram, LINK_MAX_HP)
        cols["keys"][i] = _u8(ram, NUM_KEYS)
        cols["pendants"][i] = _u8(ram, PENDANTS_ADDR)
        cols["crystals"][i] = _u8(ram, CRYSTALS_ADDR)
        cols["progress"][i] = _u8(ram, SRAM_PROGRESS)
        cols["sword"][i] = _u8(ram, EQUIP_SWORD)
        cols["lamp"][i] = _u8(ram, LINK_ITEM_LAMP)
        cols["boots"][i] = _u8(ram, BOOTS_ADDR)

    out_dir = review_dir(p)
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = scan_master_splits(
        p,
        save_checkpoints=save_checkpoints,
        checkpoint_dir=out_dir,
        max_frames=max_frames,
        env_factory=env_factory,
        on_frame=on_frame,
    )

    np.savez_compressed(out_dir / "telemetry.npz", **cols)
    (out_dir / "splits.json").write_text(json.dumps(splits, indent=2) + "\n")
    meta = {
        "stem": str(p),
        "tape_sha256": digest,
        "full_tape_sha256": report.get("tape_sha256"),
        "frames": total,
        "max_frames": max_frames,
    }
    (out_dir / "telemetry.json").write_text(json.dumps(meta, indent=2) + "\n")
    return load(p)


def load(stem: Path | str) -> Telemetry:
    """Load cached telemetry for ``stem``."""
    p = Path(stem)
    if p.suffix in (".json", ".npz"):
        p = p.with_suffix("")
    out_dir = review_dir(p)
    meta_path = out_dir / "telemetry.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"no telemetry for {p.name}; run `review trace {p}`")
    meta = json.loads(meta_path.read_text())
    report, actions = load_tape_pair(p)
    if report.get("tape_sha256") and meta.get("full_tape_sha256") and meta["full_tape_sha256"] != report["tape_sha256"]:
        raise ValueError(f"telemetry for {p.name} is stale; re-run `review trace`")
    splits = json.loads((out_dir / "splits.json").read_text())
    with np.load(out_dir / "telemetry.npz", allow_pickle=False) as data:
        cols = {k: data[k] for k in data.files}
    n = len(cols["mode"])
    return Telemetry(cols, actions[:n], list(report.get("legs", [])), splits, report, str(p))


__all__ = [
    "REVIEW_DIR",
    "Telemetry",
    "load",
    "load_tape_pair",
    "pack_pad_masks",
    "review_dir",
    "trace",
]
