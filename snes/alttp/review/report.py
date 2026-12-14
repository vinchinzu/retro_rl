"""Markdown review report and findings writer for traced ALttP Clean tapes."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

from alttp.ram import ROOM_LABELS
from alttp.review.findings import Finding, find_all, location_visits
from alttp.review.telemetry import Telemetry, review_dir
from alttp.splice.assemble import FPS
from alttp.splice.benchmark import NMG_SPLITS, format_rta

# Extended ALttP indoor room labels (base room id -> display name).
INDOOR_ROOM_NAMES: dict[int, str] = {
    **{k: v.replace("_", " ").title() for k, v in ROOM_LABELS.items()},
    0x00: "Ganon's Arena",
    0x04: "Link's House",
    0x05: "Sahasrahla's Hut",
    0x12: "Sanctuary",
    0x2F: "Kakariko Well",
    0x55: "Hyrule Castle Secret Passage",
    0x61: "Hyrule Castle Main Hall",
    0x77: "Tower of Hera Entrance",
    0x80: "Zelda's Cell",
    0x84: "Desert Palace Main",
    0x89: "Eastern Palace Big Key Room",
    0x99: "Eastern Palace Dark Room",
    0xA8: "Eastern Palace Stalfos Spawn",
    0xA9: "Eastern Palace Big Chest Room",
    0xAA: "Eastern Palace East Hall",
    0xB8: "Eastern Palace Map Room",
    0xB9: "Eastern Palace Cannonball Room",
    0xBA: "Eastern Palace Dark Eyegore",
    0xC8: "Eastern Palace Armos Knights",
    0xC9: "Eastern Palace Lobby",
    0xD8: "Eastern Palace Stalfos Room",
    0xD9: "Eastern Palace Compass Room",
    0xDA: "Eastern Palace Pot Switch Room",
}

# Light World / Dark World overworld screen labels.
OVERWORLD_SCREEN_NAMES: dict[int, str] = {
    0x00: "Lost Woods",
    0x03: "Death Mountain West",
    0x05: "Death Mountain East",
    0x11: "Kakariko North Field",
    0x12: "Sanctuary West",
    0x13: "Sanctuary Courtyard",
    0x14: "Graveyard",
    0x15: "River Bend",
    0x16: "Witch's Hut",
    0x18: "Kakariko NW",
    0x19: "Kakariko NE",
    0x1B: "Hyrule Castle Grounds",
    0x1E: "Eastern Palace Grounds",
    0x20: "Kakariko SW",
    0x21: "Kakariko SE",
    0x22: "Smithy",
    0x2A: "Haunted Grove",
    0x2B: "Central Hyrule",
    0x2C: "Link's House Exterior",
    0x2D: "Eastern Bridge",
    0x2E: "Eastern Ruins South",
    0x30: "Desert of Mystery",
    0x35: "Lake Hylia",
    0x5B: "Pyramid of Power",
}


def location_name(indoors: bool, location_id: int, dark_world: bool = False) -> str:
    """Human-readable label for an ALttP indoor room or overworld screen."""
    if indoors:
        base = location_id & 0xFF
        name = INDOOR_ROOM_NAMES.get(base)
        return f"{name} (0x{location_id:02X})" if name else f"Room 0x{location_id:02X}"
    prefix = "DW" if dark_world else "OW"
    name = OVERWORLD_SCREEN_NAMES.get(location_id & 0xFF)
    return f"{prefix} {name} (0x{location_id:02X})" if name else f"{prefix} Screen 0x{location_id:02X}"


def clock(frames: float) -> str:
    return format_rta(frames / FPS)


def signed_seconds(frames: float | None) -> str:
    if frames is None:
        return "—"
    return f"{frames / FPS:+.2f}s"


def leg_table(
    t: Telemetry,
    findings: Sequence[Finding],
    base: Telemetry | None = None,
) -> list[dict[str, Any]]:
    base_by_id = {str(l["leg_id"]): l for l in (base.legs if base else [])}
    by_leg: dict[str, list[Finding]] = defaultdict(list)
    for f in findings:
        by_leg[f.leg_id].append(f)

    rows: list[dict[str, Any]] = []
    for start, end, leg in t.leg_bounds():
        lid = str(leg["leg_id"])
        frames = end - start
        other = base_by_id.get(lid)
        other_f = int(other["frames"]) if other else None
        own = by_leg.get(lid, [])
        rows.append({
            "leg_id": lid,
            "name": str(leg.get("name", lid)),
            "mode": str(leg.get("mode", "")),
            "frames": frames,
            "base_frames": other_f,
            "delta_frames": None if other_f is None else frames - other_f,
            "pauses": sum(1 for f in own if f.kind == "pause"),
            "pause_frames": sum(f.cost for f in own if f.kind == "pause"),
            "dithers": sum(1 for f in own if f.kind == "dither"),
            "damage_hits": sum(1 for f in own if f.kind == "damage"),
            "hp_end": int(t.hp[end - 1]) if end > 0 else 0,
            "max_hp_end": int(t.max_hp[end - 1]) if end > 0 else 0,
        })
    return rows


def markdown(
    t: Telemetry,
    findings: Sequence[Finding],
    base: Telemetry | None = None,
    *,
    title: str = "",
    base_label: str = "baseline",
    top: int = 30,
) -> str:
    """Render a full Markdown review report for one traced ALttP master tape."""
    proof = (t.report or {}).get("proof") or {}
    clean_str = (
        f"CLEAN ({proof.get('state_loads', 0)}L/{proof.get('ram_writes', 0)}W/{proof.get('deaths', 0)}D)"
        if proof.get("success")
        else "UNVERIFIED"
    )
    delta_total = None if base is None else len(t) - len(base)
    out = [
        f"# ALttP Run Review — {title or Path(t.stem).name}",
        "",
        f"- **Frames traced:** `{len(t):,}` (`{clock(len(t))}` @ 60 fps) · **Proof:** `{clean_str}`",
        f"- **Baseline:** `{Path(base.stem).name if base else 'none'}`"
        + (f" (`{signed_seconds(delta_total)}` / `{delta_total:+d}f`)" if delta_total is not None else ""),
        "",
        "## NMG Splits",
        "",
        f"| Split | Time | Segment | vs {base_label} | Status |",
        "|---|---:|---:|---:|---|",
    ]
    ours = t.splits.get("splits", {})
    theirs = base.splits.get("splits", {}) if base else {}
    for spec in NMG_SPLITS:
        hit = ours.get(spec.split_id)
        if not hit:
            continue
        other = theirs.get(spec.split_id)
        d_f = None if other is None else int(hit["abs_frame"]) - int(other["abs_frame"])
        out.append(
            f"| {spec.label} | {hit['abs_clock']} | {format_rta(hit['segment_seconds'])} "
            f"| {signed_seconds(d_f)} | REACHED |"
        )
    if not ours:
        out.append("| *(no NMG splits reached yet)* | — | — | — | — |")

    legs = leg_table(t, findings, base)
    if legs:
        out += [
            "",
            "## Route Legs",
            "",
            f"| Leg | Mode | Frames | Time | vs {base_label} | Pauses | Dithers | Hits | End HP |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in legs:
            out.append(
                f"| `{row['leg_id']}` | {row['mode']} | {row['frames']:,} | {clock(row['frames'])} "
                f"| {signed_seconds(row['delta_frames'])} | {row['pauses']} | {row['dithers']} "
                f"| {row['damage_hits']} | {row['hp_end']}/{row['max_hp_end']} |"
            )

    counts: dict[str, int] = defaultdict(int)
    costs: dict[str, int] = defaultdict(int)
    for f in findings:
        counts[f.kind] += 1
        costs[f.kind] += f.cost
    out += [
        "",
        "## Findings Summary",
        "",
        "| Kind | Count | Total Cost |",
        "|---|---:|---:|",
        f"| pause (>90f) | {counts['pause']} | {costs['pause'] / FPS:.1f}s ({costs['pause']}f) |",
        f"| dither | {counts['dither']} | {costs['dither'] / FPS:.1f}s ({costs['dither']}f) |",
        f"| damage | {counts['damage']} | {costs['damage'] / (15 * 8):.1f} hearts |",
    ]

    ranked = sorted(findings, key=lambda f: -f.cost)[:top]
    out += [
        "",
        f"## Top {len(ranked)} Moments",
        "",
        "| Time | Location | Leg+Offset | Kind | Detail |",
        "|---:|---|---|---|---|",
    ]
    for f in ranked:
        loc = location_name(f.indoors, f.location_id, f.dark_world)
        out.append(
            f"| {clock(f.start)} | {loc} | `{f.leg_id}+{f.offset}` | {f.kind} | {f.detail} |"
        )
    if not ranked:
        out.append("| — | — | — | — | No findings detected |")

    visits = [v for v in location_visits(t) if v.frames >= 60]
    top_visits = sorted(visits, key=lambda v: -v.frames)[:15]
    if top_visits:
        out += [
            "",
            "## Longest Room / Screen Visits",
            "",
            "| Start | Location | Frames | Duration |",
            "|---:|---|---:|---:|",
        ]
        for v in top_visits:
            out.append(
                f"| {clock(v.start)} | {location_name(v.indoors, v.location_id, v.dark_world)} "
                f"| {v.frames:,} | {clock(v.frames)} |"
            )

    return "\n".join(out) + "\n"


def write_report(
    t: Telemetry,
    base: Telemetry | None = None,
    *,
    out: Path | None = None,
    title: str = "",
    base_label: str = "baseline",
    top: int = 30,
) -> tuple[Path, Path]:
    """Run findings, write ``findings.json`` and Markdown review report."""
    found = find_all(t)
    out_dir = review_dir(t.stem)
    out_dir.mkdir(parents=True, exist_ok=True)
    findings_path = out_dir / "findings.json"
    findings_path.write_text(json.dumps([f.to_dict() for f in found], indent=2) + "\n")
    md_path = out or (out_dir / "review.md")
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(markdown(t, found, base, title=title, base_label=base_label, top=top))
    return md_path, findings_path


__all__ = [
    "INDOOR_ROOM_NAMES",
    "OVERWORLD_SCREEN_NAMES",
    "clock",
    "leg_table",
    "location_name",
    "markdown",
    "signed_seconds",
    "write_report",
]
