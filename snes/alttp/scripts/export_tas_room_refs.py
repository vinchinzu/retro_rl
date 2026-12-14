#!/usr/bin/env python3
"""Export per-crossing room/overworld-screen slices & leg_plan.json from an ALttP oracle dump.

Parses ``series.jsonl`` (from ``snes/alttp/tas/oracle/run_lsnes_alttp.sh`` with
``SERIES_STRIDE=1``) into one compact JSON slice per room/overworld-screen
crossing plus a master ``leg_plan.json`` (``schema_kind: "alttp_route_plan"``,
``schema_version: 1``) with simplified ``(x, y)`` guide polylines and loadout
progression.

CLI::

    PYTHONPATH=".:snes:nes" uv run python snes/alttp/scripts/export_tas_room_refs.py
    PYTHONPATH=".:snes:nes" uv run python snes/alttp/scripts/export_tas_room_refs.py \
      --series snes/alttp/recordings/tas_oracle/cal_statue_100/series.jsonl \
      --out snes/alttp/tas/slices/cal_statue_100
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from alttp.paths import RECORDINGS_DIR
from alttp.tas.breakdown import extract_guide
from alttp.tas.catalog import SLICE_DIR

MOVIE = "cal_statue_100.lsmv"

FIELDS: tuple[str, ...] = (
    "frame",
    "mode",
    "sub",
    "indoors",
    "room_id",
    "screen_id",
    "dark_world",
    "dungeon_id",
    "floor",
    "layer",
    "x",
    "x_sub",
    "y",
    "y_sub",
    "dir",
    "link_state",
    "hp",
    "max_hp",
    "sword",
    "lamp",
    "boots",
    "gloves",
    "flippers",
    "pearl",
    "bow",
    "keys",
    "big_key",
    "pendants",
    "crystals",
    "progress",
    "progress_flags",
    "follower",
    "frame_counter",
    "room_flags",
    "pad",
)

LOADOUT_FIELDS: tuple[str, ...] = (
    "sword",
    "lamp",
    "boots",
    "gloves",
    "flippers",
    "pearl",
    "bow",
    "keys",
    "big_key",
    "pendants",
    "crystals",
    "progress",
    "progress_flags",
    "follower",
    "hp",
    "max_hp",
)

_GAMEPLAY_MODES = frozenset({0x07, 0x09})
_ENDING_MODES = frozenset({0x19, 0x1A})


def location_key(row: dict[str, int]) -> tuple[int, int, int]:
    """Return canonical ``(indoors, dark_world, room_or_screen_id)`` key."""
    indoors = 1 if row["indoors"] else 0
    dw = 1 if row["dark_world"] else 0
    loc_id = int(row["room_id"]) if indoors else int(row["screen_id"])
    return (indoors, dw, loc_id)


def _loadout(row: dict[str, int]) -> dict[str, int]:
    return {k: int(row.get(k, 0)) for k in LOADOUT_FIELDS}


def _loadout_gains(start: dict[str, int], end: dict[str, int]) -> dict[str, Any]:
    gains: dict[str, Any] = {}
    for k in (
        "sword",
        "lamp",
        "boots",
        "gloves",
        "flippers",
        "pearl",
        "bow",
        "big_key",
        "pendants",
        "crystals",
        "progress",
        "follower",
    ):
        if end[k] != start[k]:
            gains[k] = {"from": start[k], "to": end[k]}
    return gains


def _pose_point(row: dict[str, int]) -> dict[str, int]:
    return {
        "frame": int(row["frame"]),
        "x": int(row["x"]),
        "y": int(row["y"]),
        "dir": int(row["dir"]),
        "layer": int(row["layer"]),
        "floor": int(row["floor"]),
        "mode": int(row["mode"]),
        "sub": int(row["sub"]),
    }


def segment_series(
    rows: Iterable[dict[str, int]],
    *,
    min_frame: int = 0,
    max_frame: int | None = None,
) -> list[tuple[tuple[int, int, int], list[dict[str, int]]]]:
    """Segment a frame stream into contiguous room/overworld-screen crossings.

    A crossing begins when gameplay is active (``mode in (7, 9) and sub == 0``)
    and ``location_key`` changes. Transition/menu/text frames stay attached to
    the crossing that owns them so consecutive slices partition gameplay cleanly.
    """
    crossings: list[tuple[tuple[int, int, int], list[dict[str, int]]]] = []
    cur_key: tuple[int, int, int] | None = None
    cur_rows: list[dict[str, int]] = []

    for row in rows:
        frame = int(row["frame"])
        if frame < min_frame:
            continue
        if max_frame is not None and frame > max_frame:
            break
        mode = int(row["mode"])
        sub = int(row["sub"])

        if cur_key is None:
            if mode in _GAMEPLAY_MODES and sub == 0:
                cur_key = location_key(row)
                cur_rows = [row]
            continue

        if mode in _ENDING_MODES:
            # Stop cleanly when Triforce room / credits begin.
            break

        if mode in _GAMEPLAY_MODES and sub == 0:
            key = location_key(row)
            if key != cur_key:
                crossings.append((cur_key, cur_rows))
                cur_key = key
                cur_rows = [row]
                continue

        cur_rows.append(row)

    if cur_key is not None and cur_rows:
        crossings.append((cur_key, cur_rows))
    return crossings


def _iter_series_jsonl(path: Path) -> Iterable[dict[str, int]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def slice_filename(leg_index: int, key: tuple[int, int, int], *, width: int = 3) -> str:
    indoors, dw, loc_id = key
    kind = "in" if indoors else "ow"
    world = "dw" if dw else "lw"
    tag = f"r{loc_id:04x}" if indoors else f"s{loc_id:02x}"
    return f"{leg_index:0{width}d}_{kind}_{world}_{tag}.json"


def export_slices(
    series_path: Path,
    out_dir: Path,
    *,
    movie: str = MOVIE,
    step_px: float = 24.0,
    simplify_eps: float = 4.0,
    min_frame: int = 0,
    max_frame: int | None = None,
    clean_existing: bool = True,
) -> dict[str, Any]:
    """Slice ``series.jsonl`` into per-crossing JSONs and ``leg_plan.json``."""
    crossings = segment_series(
        _iter_series_jsonl(series_path),
        min_frame=min_frame,
        max_frame=max_frame,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    if clean_existing:
        for old in out_dir.glob("*.json"):
            old.unlink()

    width = max(3, len(str(max(0, len(crossings) - 1))))
    legs: list[dict[str, Any]] = []

    for idx, (key, rows) in enumerate(crossings):
        indoors, dw, loc_id = key
        first = rows[0]
        last = rows[-1]
        active_rows = [
            r for r in rows if int(r["mode"]) in _GAMEPLAY_MODES and int(r["sub"]) == 0
        ]
        last_active = active_rows[-1] if active_rows else last

        entry = _pose_point(first)
        exit_info = _pose_point(last_active)
        if idx + 1 < len(crossings):
            nxt_key, nxt_rows = crossings[idx + 1]
            exit_info["next_indoors"] = bool(nxt_key[0])
            exit_info["next_dark_world"] = bool(nxt_key[1])
            exit_info["next_room_id"] = int(nxt_rows[0]["room_id"])
            exit_info["next_screen_id"] = int(nxt_rows[0]["screen_id"])
        else:
            exit_info["next_indoors"] = None
            exit_info["next_dark_world"] = None
            exit_info["next_room_id"] = None
            exit_info["next_screen_id"] = None

        loadout_start = _loadout(first)
        loadout_end = _loadout(last)
        gains = _loadout_gains(loadout_start, loadout_end)
        guide = [[x, y] for x, y in extract_guide(rows, step_px=step_px, simplify_eps=simplify_eps)]

        room_id = int(first["room_id"])
        screen_id = int(first["screen_id"])
        fname = slice_filename(idx, key, width=width)

        slice_payload: dict[str, Any] = {
            "schema_kind": "alttp_tas_slice",
            "schema_version": 1,
            "movie": movie,
            "leg_index": idx,
            "indoors": bool(indoors),
            "dark_world": bool(dw),
            "room_id": room_id,
            "room_hex": f"0x{room_id:04X}",
            "screen_id": screen_id,
            "screen_hex": f"0x{screen_id:02X}",
            "dungeon_id": int(first["dungeon_id"]),
            "floor": int(first["floor"]),
            "start_frame": int(first["frame"]),
            "end_frame": int(last["frame"]),
            "num_frames": len(rows),
            "active_frames": len(active_rows),
            "entry": entry,
            "exit": exit_info,
            "loadout_start": loadout_start,
            "loadout_end": loadout_end,
            "gains": gains,
            "guide": guide,
            "fields": list(FIELDS),
            "frames": [[int(r.get(name, 0)) for name in FIELDS] for r in rows],
        }
        slice_text = json.dumps(slice_payload, separators=(",", ":"))
        (out_dir / fname).write_text(
            slice_text.replace("],[", "],\n[") + "\n", encoding="utf-8"
        )

        legs.append(
            {
                "leg_index": idx,
                "slice_file": fname,
                "indoors": bool(indoors),
                "dark_world": bool(dw),
                "room_id": room_id,
                "room_hex": f"0x{room_id:04X}",
                "screen_id": screen_id,
                "screen_hex": f"0x{screen_id:02X}",
                "dungeon_id": int(first["dungeon_id"]),
                "floor": int(first["floor"]),
                "start_frame": int(first["frame"]),
                "end_frame": int(last["frame"]),
                "num_frames": len(rows),
                "active_frames": len(active_rows),
                "entry": entry,
                "exit": exit_info,
                "guide": guide,
                "loadout_start": loadout_start,
                "loadout_end": loadout_end,
                "gains": gains,
            }
        )

    plan: dict[str, Any] = {
        "schema_kind": "alttp_route_plan",
        "schema_version": 1,
        "movie": movie,
        "series_path": str(series_path),
        "num_legs": len(legs),
        "first_frame": legs[0]["start_frame"] if legs else 0,
        "last_frame": legs[-1]["end_frame"] if legs else 0,
        "legs": legs,
    }
    (out_dir / "leg_plan.json").write_text(
        json.dumps(plan, indent=2) + "\n", encoding="utf-8"
    )
    return plan


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--series",
        type=Path,
        default=RECORDINGS_DIR / "tas_oracle" / "cal_statue_100" / "series.jsonl",
        help="Oracle series.jsonl input path",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=SLICE_DIR / "cal_statue_100",
        help="Output directory for per-crossing JSON slices and leg_plan.json",
    )
    parser.add_argument("--movie", default=MOVIE, help="Movie filename recorded in metadata")
    parser.add_argument("--step-px", type=float, default=24.0, help="Minimum spacing for guide waypoints")
    parser.add_argument("--simplify-eps", type=float, default=4.0, help="RDP simplification epsilon")
    parser.add_argument("--min-frame", type=int, default=0, help="Ignore frames before this")
    parser.add_argument("--max-frame", type=int, default=None, help="Stop after this frame")
    args = parser.parse_args(argv)

    plan = export_slices(
        args.series,
        args.out,
        movie=args.movie,
        step_px=args.step_px,
        simplify_eps=args.simplify_eps,
        min_frame=args.min_frame,
        max_frame=args.max_frame,
    )
    print(
        f"Exported {plan['num_legs']} crossing slices + leg_plan.json to {args.out} "
        f"(frames {plan['first_frame']}..{plan['last_frame']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
