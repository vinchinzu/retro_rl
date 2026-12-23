"""ALttP NMG split definitions and power-on RAM milestone scanner."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Callable, Mapping

import numpy as np

from alttp.paths import GAME_DIR
from alttp.ram import (
    DARK_WORLD_FLAG,
    DUNGEON_ID,
    EQUIP_SWORD,
    INDOORS,
    LINK_ABILITY,
    MODULE,
    ROOM_ID,
    SRAM_PROGRESS,
    SRAM_PROGRESS_FLAGS,
    SUBMODULE,
    wram_index,
)
from alttp.splice.assemble import (
    BOOTS_ADDR,
    CRYSTALS_ADDR,
    FPS,
    GAME_MODE_INDOORS,
    GAME_MODE_OVERWORLD,
    PENDANTS_ADDR,
    guard_clean_replay,
    load_actions_array,
    prepare_power_on_env,
    tape_sha256,
)

DEFAULT_CHECKPOINT_DIR = GAME_DIR / "recordings" / "splice_checkpoints"

# Pendant bitmasks ($F374)
PENDANT_WISDOM = 0x01   # Tower of Hera (Red)
PENDANT_POWER = 0x02    # Desert Palace (Blue)
PENDANT_COURAGE = 0x04  # Eastern Palace (Green)

# Crystal bitmasks ($F37A)
CRYSTAL_MISERY_MIRE = 0x01       # Crystal 6
CRYSTAL_PALACE_OF_DARKNESS = 0x02  # Crystal 1
CRYSTAL_ICE_PALACE = 0x04        # Crystal 5
CRYSTAL_TURTLE_ROCK = 0x08       # Crystal 7
CRYSTAL_SWAMP_PALACE = 0x10      # Crystal 2
CRYSTAL_THIEVES_TOWN = 0x20      # Crystal 4
CRYSTAL_SKULL_WOODS = 0x40       # Crystal 3
ALL_CRYSTALS = 0x7F


def format_rta(seconds: float | None, *, signed: bool = False) -> str:
    """Format seconds as ``H:MM:SS.cc`` or ``MM:SS.cc``."""
    if seconds is None:
        return "—"
    sign = ""
    if seconds < 0:
        sign = "-"
        seconds = -seconds
    elif signed:
        sign = "+"
    total_cs = int(round(seconds * 100))
    cs = total_cs % 100
    total_s = total_cs // 100
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    if h > 0:
        return f"{sign}{h}:{m:02d}:{s:02d}.{cs:02d}"
    return f"{sign}{m:02d}:{s:02d}.{cs:02d}"


def _u8(ram: np.ndarray, offset: int) -> int:
    idx = wram_index(offset)
    return int(ram[idx]) if 0 <= idx < len(ram) else 0


def _u16(ram: np.ndarray, offset: int) -> int:
    idx = wram_index(offset)
    if 0 <= idx and idx + 1 < len(ram):
        return int(ram[idx]) | (int(ram[idx + 1]) << 8)
    return 0


@dataclass(frozen=True)
class NmgSplit:
    """One ALttP NMG split milestone and its RAM predicate."""

    split_id: str
    label: str
    predicate: Callable[[np.ndarray], bool]
    category: str = "dungeon"


def _sanctuary_done(ram: np.ndarray) -> bool:
    return (
        _u8(ram, SRAM_PROGRESS) >= 2
        and bool(_u8(ram, SRAM_PROGRESS_FLAGS) & 0x04)
        and bool(_u8(ram, INDOORS))
        and (_u16(ram, ROOM_ID) & 0xFF) == 0x12
        and _u8(ram, MODULE) == GAME_MODE_INDOORS
        and _u8(ram, SUBMODULE) == 0
    )


def _ganons_tower_done(ram: np.ndarray) -> bool:
    return (
        (_u8(ram, CRYSTALS_ADDR) & ALL_CRYSTALS) == ALL_CRYSTALS
        and bool(_u8(ram, INDOORS))
        and _u16(ram, ROOM_ID) == 0x0000
    )


NMG_SPLITS: tuple[NmgSplit, ...] = (
    NmgSplit("hyrule_castle_sanctuary", "Hyrule Castle / Sanctuary", _sanctuary_done, "opening"),
    NmgSplit("eastern_palace", "Eastern Palace", lambda r: bool(_u8(r, PENDANTS_ADDR) & PENDANT_COURAGE)),
    NmgSplit("pegasus_boots", "Pegasus Boots", lambda r: _u8(r, BOOTS_ADDR) >= 1 or bool(_u8(r, LINK_ABILITY) & 0x04), "item"),
    NmgSplit("desert_palace", "Desert Palace", lambda r: bool(_u8(r, PENDANTS_ADDR) & PENDANT_POWER)),
    NmgSplit("tower_of_hera", "Tower of Hera", lambda r: bool(_u8(r, PENDANTS_ADDR) & PENDANT_WISDOM)),
    NmgSplit("master_sword", "Master Sword", lambda r: _u8(r, EQUIP_SWORD) >= 2, "item"),
    NmgSplit("agahnim", "Agahnim", lambda r: _u8(r, SRAM_PROGRESS) >= 3, "boss"),
    NmgSplit("palace_of_darkness", "Palace of Darkness", lambda r: bool(_u8(r, CRYSTALS_ADDR) & CRYSTAL_PALACE_OF_DARKNESS)),
    NmgSplit("swamp_palace", "Swamp Palace", lambda r: bool(_u8(r, CRYSTALS_ADDR) & CRYSTAL_SWAMP_PALACE)),
    NmgSplit("skull_woods", "Skull Woods", lambda r: bool(_u8(r, CRYSTALS_ADDR) & CRYSTAL_SKULL_WOODS)),
    NmgSplit("thieves_town", "Thieves' Town", lambda r: bool(_u8(r, CRYSTALS_ADDR) & CRYSTAL_THIEVES_TOWN)),
    NmgSplit("ice_palace", "Ice Palace", lambda r: bool(_u8(r, CRYSTALS_ADDR) & CRYSTAL_ICE_PALACE)),
    NmgSplit("misery_mire", "Misery Mire", lambda r: bool(_u8(r, CRYSTALS_ADDR) & CRYSTAL_MISERY_MIRE)),
    NmgSplit("turtle_rock", "Turtle Rock", lambda r: bool(_u8(r, CRYSTALS_ADDR) & CRYSTAL_TURTLE_ROCK)),
    NmgSplit("ganons_tower", "Ganon's Tower", _ganons_tower_done),
    NmgSplit("ganon", "Ganon", lambda r: _u8(r, MODULE) == 0x19, "boss"),
    NmgSplit("credits", "Credits", lambda r: _u8(r, MODULE) == 0x1A, "ending"),
)

NMG_SPLIT_BY_ID: dict[str, NmgSplit] = {s.split_id: s for s in NMG_SPLITS}


def checkpoint_dir_for(digest: str) -> Path:
    return DEFAULT_CHECKPOINT_DIR / digest


def save_checkpoint(path: Path, state: bytes) -> None:
    """Atomically persist a compressed save-state checkpoint."""
    from retro_harness.env import write_state_bytes

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        write_state_bytes(tmp_path, state)
        tmp_path.replace(path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _resolve_tape_and_ledger(stem_or_tape: Path | str) -> tuple[Path, dict[str, Any] | None]:
    p = Path(stem_or_tape)
    if p.suffix == ".npz":
        ledger_path = p.with_suffix(".json")
        ledger = json.loads(ledger_path.read_text()) if ledger_path.is_file() else None
        return p, ledger
    if p.suffix == ".json":
        p = p.with_suffix("")
    npz_path = p.with_suffix(".npz")
    json_path = p.with_suffix(".json")
    if not npz_path.is_file():
        alt = GAME_DIR / "recordings" / p
        if alt.with_suffix(".npz").is_file():
            npz_path = alt.with_suffix(".npz")
            json_path = alt.with_suffix(".json")
    ledger = json.loads(json_path.read_text()) if json_path.is_file() else None
    return npz_path, ledger


def scan_master_splits(
    stem_or_tape: Path | str,
    *,
    save_checkpoints: bool = False,
    checkpoint_dir: Path | None = None,
    max_frames: int | None = None,
    env_factory: Callable[[], Any] | None = None,
    on_frame: Callable[[int, np.ndarray, Any], None] | None = None,
) -> dict[str, Any]:
    """Replay a tape from power-on and detect all ALttP NMG split timestamps."""
    npz_path, ledger = _resolve_tape_and_ledger(stem_or_tape)
    actions = load_actions_array(npz_path)
    if max_frames is not None and max_frames > 0:
        actions = actions[:max_frames]
    digest = tape_sha256(actions)

    legs: list[dict[str, Any]] = list(ledger.get("legs", [])) if ledger else []
    leg_end_map: dict[int, list[str]] = {}
    for leg in legs:
        end_f = int(leg["end_frame"])
        if end_f <= len(actions):
            leg_end_map.setdefault(end_f, []).append(str(leg["leg_id"]))

    ckpt_dir = checkpoint_dir or checkpoint_dir_for(digest)
    ckpt_meta: dict[str, str] = {}
    checkpoints_written = 0

    env = env_factory() if env_factory is not None else prepare_power_on_env()
    counters = {"state_loads": 0, "ram_writes": 0}
    restore = guard_clean_replay(env, counters)

    first_control_frame: int | None = None
    splits_abs: dict[str, int] = {}
    split_order: list[str] = []

    try:
        for idx, action in enumerate(actions):
            env.step(action)
            frame_no = idx + 1
            ram = np.asarray(env.get_ram(), dtype=np.uint8)
            if on_frame is not None:
                on_frame(frame_no, ram, env)

            if first_control_frame is None:
                mode = int(ram[MODULE])
                sub = int(ram[SUBMODULE])
                if mode in (GAME_MODE_INDOORS, GAME_MODE_OVERWORLD) and sub == 0:
                    first_control_frame = frame_no

            if first_control_frame is not None:
                for split in NMG_SPLITS:
                    if split.split_id not in splits_abs and split.predicate(ram):
                        splits_abs[split.split_id] = frame_no
                        split_order.append(split.split_id)

            if save_checkpoints and frame_no in leg_end_map:
                em = getattr(env, "em", None)
                if em is not None and hasattr(em, "get_state"):
                    state_bytes = em.get_state()
                    prefix_hash = tape_sha256(actions[:frame_no])
                    for leg_id in leg_end_map[frame_no]:
                        save_checkpoint(ckpt_dir / f"leg_{leg_id}_leave.state", state_bytes)
                        ckpt_meta[leg_id] = prefix_hash
                        checkpoints_written += 1

        if save_checkpoints and ckpt_meta:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            (ckpt_dir / "checkpoint_meta.json").write_text(
                json.dumps(
                    {"tape_sha256": digest, "leg_prefix_sha256": ckpt_meta},
                    indent=2,
                )
                + "\n"
            )
    finally:
        restore()
        env.close()

    rta_origin = first_control_frame or 0
    splits_out: dict[str, dict[str, Any]] = {}
    prev_abs = 0
    for sid in split_order:
        abs_f = splits_abs[sid]
        seg_f = abs_f - prev_abs
        rta_f = max(0, abs_f - rta_origin)
        splits_out[sid] = {
            "label": NMG_SPLIT_BY_ID[sid].label,
            "abs_frame": abs_f,
            "abs_seconds": round(abs_f / FPS, 3),
            "abs_clock": format_rta(abs_f / FPS),
            "rta_frames": rta_f,
            "rta_seconds": round(rta_f / FPS, 3),
            "rta_clock": format_rta(rta_f / FPS),
            "segment_frames": seg_f,
            "segment_seconds": round(seg_f / FPS, 3),
        }
        prev_abs = abs_f

    return {
        "schema_version": 1,
        "kind": "alttp_nmg_splits",
        "source": str(npz_path),
        "tape_sha256": digest,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_frames": int(len(actions)),
        "total_clock": format_rta(len(actions) / FPS),
        "first_control_frame": first_control_frame,
        "splits_reached": len(split_order),
        "splits_total": len(NMG_SPLITS),
        "split_order": split_order,
        "splits": splits_out,
        "checkpoints_written": checkpoints_written,
        "state_loads": counters["state_loads"],
        "ram_writes": counters["ram_writes"],
    }


def format_benchmark_report(scan: Mapping[str, Any]) -> str:
    """Format an ALttP NMG split scan as concise Markdown."""
    lines = [
        f"# ALttP NMG Benchmark — `{Path(str(scan['source'])).name}`",
        "",
        f"- **Total frames:** `{scan['total_frames']:,}` (`{scan['total_clock']}` @ 60 fps)",
        f"- **Splits reached:** `{scan['splits_reached']}/{scan['splits_total']}`",
        f"- **Clean scan:** `{scan['state_loads']}L / {scan['ram_writes']}W`",
        "",
        "| # | Split | Abs Frame | Time (Power-On) | Segment | Status |",
        "|---:|---|---:|---:|---:|---|",
    ]
    splits = scan.get("splits", {})
    for idx, spec in enumerate(NMG_SPLITS, start=1):
        hit = splits.get(spec.split_id)
        if hit:
            lines.append(
                f"| {idx} | {spec.label} | {hit['abs_frame']:,} | {hit['abs_clock']} "
                f"| {format_rta(hit['segment_seconds'])} | REACHED |"
            )
        else:
            lines.append(f"| {idx} | {spec.label} | — | — | — | pending |")
    return "\n".join(lines) + "\n"


__all__ = [
    "ALL_CRYSTALS",
    "DEFAULT_CHECKPOINT_DIR",
    "NMG_SPLITS",
    "NMG_SPLIT_BY_ID",
    "NmgSplit",
    "checkpoint_dir_for",
    "format_benchmark_report",
    "format_rta",
    "save_checkpoint",
    "scan_master_splits",
]
