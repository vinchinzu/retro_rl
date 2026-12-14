"""Break down ALttP TAS crossing traces into phases, events, and guide polylines.

Analyzes per-crossing JSON slices produced by
``snes/alttp/scripts/export_tas_room_refs.py`` (from native lsnes WRAM oracle
dumps). Extracts semantic phases, combat/item/flag events, and simplified
``(x, y)`` guide polylines for navigation skills.

CLI::

    uv run python -m alttp.tas.breakdown cal_statue_100/000_in_lw_r0104.json --guide
    uv run python -m alttp.tas.breakdown cal_statue_100 --limit 10
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from alttp.ram import LINK_ACTION_HOLD_UP_ITEM
from alttp.tas.catalog import SLICE_DIR

SNES12_BUTTONS: tuple[str, ...] = (
    "B",
    "Y",
    "SELECT",
    "START",
    "UP",
    "DOWN",
    "LEFT",
    "RIGHT",
    "A",
    "X",
    "L",
    "R",
)

_PAD_B = 1 << 0
_PAD_Y = 1 << 1
_PAD_A = 1 << 8

_GAMEPLAY_MODES = frozenset({0x07, 0x09})
_TEXT_MENU_MODE = 0x0E

_TRACKED_LOADOUT: tuple[str, ...] = (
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
    "follower",
)


def pad_names(pad: int) -> tuple[str, ...]:
    """Decode an SNES-12 ``BYsSudlrAXLR`` bitmask into pressed button names."""
    mask = int(pad)
    return tuple(name for i, name in enumerate(SNES12_BUTTONS) if mask & (1 << i))


@dataclass(frozen=True)
class AlttpTasEvent:
    """One semantic event inside an ALttP TAS crossing slice."""

    frame: int
    kind: str
    x: int
    y: int
    detail: str = ""


@dataclass(frozen=True)
class AlttpTasPhase:
    """One contiguous semantic segment of an ALttP crossing."""

    kind: str  # move | text_box | hold_up | transition | wait
    start: int
    end: int
    start_xy: tuple[int, int]
    end_xy: tuple[int, int]
    techniques: tuple[str, ...] = ()

    @property
    def frames(self) -> int:
        return self.end - self.start


@dataclass(frozen=True)
class CrossingBreakdown:
    """Structured analysis of a single ALttP room or overworld-screen crossing."""

    source: str
    leg_index: int
    indoors: bool
    dark_world: bool
    room_id: int
    screen_id: int
    active_frames: int
    total_frames: int
    text_frames: int
    transition_frames: int
    move_frames: int
    start_xy: tuple[int, int]
    exit_xy: tuple[int, int]
    techniques: frozenset[str]
    events: tuple[AlttpTasEvent, ...]
    phases: tuple[AlttpTasPhase, ...]

    def format_summary(self) -> str:
        loc = f"room=0x{self.room_id:04X}" if self.indoors else f"screen=0x{self.screen_id:02X}"
        world = "DW" if self.dark_world else "LW"
        kind = "IN" if self.indoors else "OW"
        techs = ", ".join(sorted(self.techniques)) or "none"
        lines = [
            f"=== {self.source} (leg {self.leg_index:03d} {kind}/{world} {loc}) ===",
            f"  frames: total={self.total_frames}f  active={self.active_frames}f  "
            f"(move={self.move_frames}f, text={self.text_frames}f, trans={self.transition_frames}f)",
            f"  path  : {self.start_xy} -> {self.exit_xy}",
            f"  tech  : {techs}",
            "  phases:",
        ]
        for ph in self.phases:
            extra = f" [{', '.join(ph.techniques)}]" if ph.techniques else ""
            lines.append(
                f"    {ph.start:4d}..{ph.end:4d} ({ph.frames:3d}f) {ph.kind:<11s} "
                f"{ph.start_xy} -> {ph.end_xy}{extra}"
            )
        if self.events:
            lines.append("  key events:")
            for ev in self.events[:25]:
                det = f" ({ev.detail})" if ev.detail else ""
                lines.append(f"    f={ev.frame:4d}: {ev.kind:<16s} @ ({ev.x:4d},{ev.y:4d}){det}")
            if len(self.events) > 25:
                lines.append(f"    ... ({len(self.events) - 25} more events)")
        return "\n".join(lines)


def resolve_slice_path(spec: str | Path) -> Path:
    """Resolve a slice file or folder path relative to ``alttp/tas/slices``."""
    p = Path(spec)
    if p.exists():
        return p
    cand = SLICE_DIR / p
    if cand.exists():
        return cand
    if cand.with_suffix(".json").exists():
        return cand.with_suffix(".json")
    raise FileNotFoundError(f"ALttP TAS slice not found: {spec}")


def load_slice(path: str | Path) -> tuple[dict[str, Any], list[dict[str, int]]]:
    """Load an ALttP crossing slice JSON as ``(meta, rows)``."""
    resolved = resolve_slice_path(path)
    data = json.loads(resolved.read_text(encoding="utf-8"))
    fields = data["fields"]
    rows = [dict(zip(fields, row)) for row in data["frames"]]
    return data, rows


def _point_segment_dist(
    p: tuple[int, int], a: tuple[int, int], b: tuple[int, int]
) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    if dx == 0 and dy == 0:
        return math.hypot(p[0] - a[0], p[1] - a[1])
    t = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy)))
    proj_x = a[0] + t * dx
    proj_y = a[1] + t * dy
    return math.hypot(p[0] - proj_x, p[1] - proj_y)


def _rdp_simplify(pts: list[tuple[int, int]], eps: float) -> list[tuple[int, int]]:
    """Iterative Ramer-Douglas-Peucker polyline simplification."""
    n = len(pts)
    if n <= 2 or eps <= 0.0:
        return pts
    keep = [False] * n
    keep[0] = True
    keep[-1] = True
    stack: list[tuple[int, int]] = [(0, n - 1)]
    while stack:
        lo, hi = stack.pop()
        if hi - lo <= 1:
            continue
        a, b = pts[lo], pts[hi]
        best_idx = -1
        best_dist = -1.0
        for i in range(lo + 1, hi):
            d = _point_segment_dist(pts[i], a, b)
            if d > best_dist:
                best_dist = d
                best_idx = i
        if best_dist > eps and best_idx >= 0:
            keep[best_idx] = True
            stack.append((lo, best_idx))
            stack.append((best_idx, hi))
    return [pt for pt, k in zip(pts, keep) if k]


def extract_guide(
    rows: Sequence[dict[str, int]],
    *,
    step_px: float = 24.0,
    simplify_eps: float = 4.0,
    skip_text: bool = True,
) -> tuple[tuple[int, int], ...]:
    """Extract a simplified ``(x, y)`` guide polyline from crossing rows.

    Filters to active gameplay frames (``mode in (7, 9) and sub == 0``),
    samples waypoints separated by at least ``step_px`` pixels, preserves
    the entry and exit coordinates, and simplifies colinear runs with RDP.
    """
    active = [
        r for r in rows
        if (not skip_text) or (r.get("mode", 0) in _GAMEPLAY_MODES and r.get("sub", 0) == 0)
    ]
    if not active:
        active = list(rows)
    if not active:
        return ()

    sampled: list[tuple[int, int]] = []
    last_xy: tuple[int, int] | None = None
    for r in active:
        xy = (int(r["x"]), int(r["y"]))
        if last_xy is None:
            sampled.append(xy)
            last_xy = xy
        elif math.hypot(xy[0] - last_xy[0], xy[1] - last_xy[1]) >= step_px:
            sampled.append(xy)
            last_xy = xy
    final_xy = (int(active[-1]["x"]), int(active[-1]["y"]))
    if not sampled or sampled[-1] != final_xy:
        sampled.append(final_xy)

    simplified = _rdp_simplify(sampled, simplify_eps)
    return tuple(simplified)


def guide_from_slice(
    path: str | Path,
    *,
    step_px: float = 24.0,
    simplify_eps: float = 4.0,
    skip_text: bool = True,
) -> tuple[tuple[int, int], ...]:
    """Load a slice JSON and extract its simplified ``(x, y)`` guide polyline."""
    _, rows = load_slice(path)
    return extract_guide(rows, step_px=step_px, simplify_eps=simplify_eps, skip_text=skip_text)


def _classify_frame(row: dict[str, int], prev_xy: tuple[int, int] | None) -> str:
    mode = row.get("mode", 0)
    sub = row.get("sub", 0)
    if mode == _TEXT_MENU_MODE:
        return "text_box"
    if mode not in _GAMEPLAY_MODES or sub != 0:
        return "transition"
    if row.get("link_state", 0) == LINK_ACTION_HOLD_UP_ITEM:
        return "hold_up"
    xy = (row["x"], row["y"])
    if prev_xy is not None and xy == prev_xy:
        return "wait"
    return "move"


def breakdown_slice(path: str | Path) -> CrossingBreakdown:
    """Decompose an ALttP crossing slice into phases, techniques, and events."""
    resolved = resolve_slice_path(path)
    meta, rows = load_slice(resolved)
    if not rows:
        raise ValueError(f"slice {resolved} has no frames")

    events: list[AlttpTasEvent] = []
    techniques: set[str] = set()
    raw_labels: list[str] = []

    prev = rows[0]
    prev_pad = 0
    prev_xy: tuple[int, int] | None = None
    in_text = False

    for i, r in enumerate(rows):
        label = _classify_frame(r, prev_xy)
        raw_labels.append(label)
        mode = r.get("mode", 0)
        sub = r.get("sub", 0)
        pad = r.get("pad", 0)
        new_pad = pad & ~prev_pad

        if label == "text_box" and not in_text:
            in_text = True
            techniques.add("text_box")
            events.append(AlttpTasEvent(i, "text_box", r["x"], r["y"]))
        elif label != "text_box":
            in_text = False

        if mode in _GAMEPLAY_MODES and sub == 0:
            if (new_pad & _PAD_B) and r.get("sword", 0) > 0:
                techniques.add("sword_slash")
                events.append(AlttpTasEvent(i, "sword_slash", r["x"], r["y"]))
            if new_pad & _PAD_Y:
                techniques.add("item_use")
                events.append(AlttpTasEvent(i, "item_use", r["x"], r["y"]))
            if (new_pad & _PAD_A) and r.get("boots", 0) > 0 and r.get("link_state", 0) != LINK_ACTION_HOLD_UP_ITEM:
                techniques.add("dash_input")

        if i > 0:
            if r.get("hp", 0) < prev.get("hp", 0):
                techniques.add("damage_taken")
                events.append(
                    AlttpTasEvent(i, "damage", r["x"], r["y"], f"{prev['hp']}->{r['hp']}")
                )
            if r.get("layer", 0) != prev.get("layer", 0) and mode in _GAMEPLAY_MODES and sub == 0:
                techniques.add("layer_change")
                events.append(
                    AlttpTasEvent(i, "layer_change", r["x"], r["y"], f"{prev['layer']}->{r['layer']}")
                )
            if (
                meta.get("indoors")
                and r.get("room_id") == prev.get("room_id")
                and r.get("room_flags", 0) != prev.get("room_flags", 0)
            ):
                diff = r["room_flags"] ^ prev["room_flags"]
                techniques.add("room_flag")
                events.append(
                    AlttpTasEvent(
                        i,
                        "room_flag",
                        r["x"],
                        r["y"],
                        f"0x{prev['room_flags']:04X}->0x{r['room_flags']:04X} (xor=0x{diff:04X})",
                    )
                )
            for key in _TRACKED_LOADOUT:
                if r.get(key) != prev.get(key):
                    techniques.add(f"gain_{key}")
                    events.append(
                        AlttpTasEvent(i, f"{key}_change", r["x"], r["y"], f"{prev.get(key)}->{r.get(key)}")
                    )

        prev = r
        prev_pad = pad
        prev_xy = (r["x"], r["y"])

    # Collapse contiguous frame labels, merging tiny (<6f) wait blips into move.
    spans: list[list[Any]] = []
    for i, kind in enumerate(raw_labels):
        if spans and spans[-1][0] == kind:
            spans[-1][2] = i + 1
        else:
            spans.append([kind, i, i + 1])

    merged: list[list[Any]] = []
    for span in spans:
        if (
            merged
            and span[0] == "wait"
            and merged[-1][0] == "move"
            and (span[2] - span[1]) < 6
        ):
            merged[-1][2] = span[2]
        elif (
            merged
            and span[0] == merged[-1][0]
        ):
            merged[-1][2] = span[2]
        else:
            merged.append(span)

    phases: list[AlttpTasPhase] = []
    for kind, a, b in merged:
        sxy = (rows[a]["x"], rows[a]["y"])
        exy = (rows[b - 1]["x"], rows[b - 1]["y"])
        ph_techs = tuple(sorted({ev.kind for ev in events if a <= ev.frame < b}))
        phases.append(AlttpTasPhase(kind, a, b, sxy, exy, ph_techs))

    active_rows = [
        r for r in rows if r.get("mode", 0) in _GAMEPLAY_MODES and r.get("sub", 0) == 0
    ]
    active_f = len(active_rows)
    last_active = active_rows[-1] if active_rows else rows[-1]
    text_f = sum(1 for lbl in raw_labels if lbl in ("text_box", "hold_up"))
    trans_f = sum(1 for lbl in raw_labels if lbl == "transition")
    move_f = sum(1 for lbl in raw_labels if lbl == "move")

    try:
        src = str(resolved.relative_to(SLICE_DIR))
    except ValueError:
        src = resolved.name

    return CrossingBreakdown(
        source=src,
        leg_index=int(meta.get("leg_index", 0)),
        indoors=bool(meta.get("indoors", False)),
        dark_world=bool(meta.get("dark_world", False)),
        room_id=int(meta.get("room_id", 0)),
        screen_id=int(meta.get("screen_id", 0)),
        active_frames=active_f,
        total_frames=len(rows),
        text_frames=text_f,
        transition_frames=trans_f,
        move_frames=move_f,
        start_xy=(rows[0]["x"], rows[0]["y"]),
        exit_xy=(last_active["x"], last_active["y"]),
        techniques=frozenset(techniques),
        events=tuple(events),
        phases=tuple(phases),
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Break down ALttP TAS crossing slices into phases, events, and guides."
    )
    parser.add_argument("target", help="Slice file or folder under snes/alttp/tas/slices/")
    parser.add_argument("--guide", action="store_true", help="Print extracted (x, y) guide polyline")
    parser.add_argument("--limit", type=int, default=0, help="Max slices to print when target is a dir")
    args = parser.parse_args(argv)

    p = resolve_slice_path(args.target)
    if p.is_dir():
        files = [f for f in sorted(p.glob("*.json")) if f.name != "leg_plan.json"]
        if args.limit > 0:
            files = files[: args.limit]
    else:
        files = [p]

    for f in files:
        bd = breakdown_slice(f)
        print(bd.format_summary())
        if args.guide:
            print("  guide :", guide_from_slice(f))
        print()


__all__ = [
    "AlttpTasEvent",
    "AlttpTasPhase",
    "CrossingBreakdown",
    "SNES12_BUTTONS",
    "breakdown_slice",
    "extract_guide",
    "guide_from_slice",
    "load_slice",
    "pad_names",
    "resolve_slice_path",
]

if __name__ == "__main__":
    main()
