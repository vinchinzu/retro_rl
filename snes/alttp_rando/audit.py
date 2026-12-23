"""Trajectory, HP/damage, and passed-check audit for ALTTP Rando tapes & progress JSONs."""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

DEFAULT_LOW_HP_THRESHOLD = 16  # 2 hearts (ALTTP stores HP in 1/8-heart units; 1 heart = 8)


@dataclass(frozen=True)
class StepAuditRow:
    """Resource, HP, and check breakdown for one recorded step."""

    step_index: int
    step_id: str
    kind: str
    target_location: str | None
    from_region: str
    to_region: str
    edge_key: str
    success: bool
    frames: int
    hp_before: int | None
    hp_after: int | None
    hp_lost: int
    hp_gained: int
    predicted_damage: int
    checks_gained: tuple[str, ...] = ()
    items_gained: tuple[str, ...] = ()
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["checks_gained"] = list(self.checks_gained)
        d["items_gained"] = list(self.items_gained)
        return d


@dataclass(frozen=True)
class PassedCheckEvent:
    """A reachable uncollected check in a region Link left without collecting."""

    step_index: int
    region: str
    location: str
    expected_item: str | None = None
    hp_before: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EdgeDamageSummary:
    """Aggregated HP loss vs predicted damage on one directed edge."""

    edge_key: str
    from_region: str
    to_region: str
    visits: int
    damaged_visits: int
    losses: tuple[int, ...]
    mean_loss: float
    p80_loss: float
    max_loss: int
    predicted_damage: int

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["losses"] = list(self.losses)
        return d


@dataclass
class TapeAuditReport:
    """Complete trajectory & resource audit for an ALTTP Rando tape or progress file."""

    source_path: str
    total_steps: int
    successful_steps: int
    failed_steps: int
    total_frames: int
    low_hp_threshold: int
    steps_below_low_hp: int
    damaged_crossings: int
    total_predicted_damage: int
    total_actual_damage: int
    refill_steps: int
    refill_successes: int
    save_quit_steps: int
    checks_gained: list[str] = field(default_factory=list)
    items_gained: list[str] = field(default_factory=list)
    passed_checks: list[PassedCheckEvent] = field(default_factory=list)
    edge_damage: list[EdgeDamageSummary] = field(default_factory=list)
    steps: list[StepAuditRow] = field(default_factory=list)

    @property
    def pass_rate(self) -> float:
        return (self.successful_steps / self.total_steps) if self.total_steps > 0 else 0.0

    @property
    def pct_steps_below_low_hp(self) -> float:
        return (100.0 * self.steps_below_low_hp / self.total_steps) if self.total_steps > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_path": self.source_path,
            "total_steps": self.total_steps,
            "successful_steps": self.successful_steps,
            "failed_steps": self.failed_steps,
            "pass_rate": round(self.pass_rate, 4),
            "total_frames": self.total_frames,
            "low_hp_threshold": self.low_hp_threshold,
            "steps_below_low_hp": self.steps_below_low_hp,
            "pct_steps_below_low_hp": round(self.pct_steps_below_low_hp, 2),
            "damaged_crossings": self.damaged_crossings,
            "total_predicted_damage": self.total_predicted_damage,
            "total_actual_damage": self.total_actual_damage,
            "refill_steps": self.refill_steps,
            "refill_successes": self.refill_successes,
            "save_quit_steps": self.save_quit_steps,
            "checks_gained_count": len(self.checks_gained),
            "checks_gained": list(self.checks_gained),
            "items_gained_count": len(self.items_gained),
            "items_gained": list(self.items_gained),
            "passed_checks_count": len(self.passed_checks),
            "passed_checks": [p.to_dict() for p in self.passed_checks],
            "edge_damage": [e.to_dict() for e in self.edge_damage],
            "steps": [s.to_dict() for s in self.steps],
        }

    def format_summary(self, *, top_edges: int = 10) -> str:
        lines = [
            f"ALTTP Rando Audit: {self.source_path}",
            f"  Steps: {self.total_steps} ({self.successful_steps} ok, {self.failed_steps} fail, "
            f"pass_rate={self.pass_rate * 100.0:.1f}%), frames={self.total_frames}",
            f"  Low HP (<{self.low_hp_threshold}): {self.steps_below_low_hp}/{self.total_steps} "
            f"({self.pct_steps_below_low_hp:.1f}%)",
            f"  Damage: actual={self.total_actual_damage} vs predicted={self.total_predicted_damage} "
            f"(damaged_crossings={self.damaged_crossings})",
            f"  Checks gained: {len(self.checks_gained)}, Items gained: {len(self.items_gained)}, "
            f"Passed reachable checks: {len(self.passed_checks)}",
            f"  Refills: {self.refill_successes}/{self.refill_steps}, Save&Quit: {self.save_quit_steps}",
        ]
        if self.passed_checks:
            lines.append("  Passed reachable checks:")
            for ev in self.passed_checks[:15]:
                item_s = f" ({ev.expected_item})" if ev.expected_item else ""
                lines.append(
                    f"    step {ev.step_index}: {ev.location}{item_s} in {ev.region} (hp={ev.hp_before})"
                )
        damaged_edges = [e for e in self.edge_damage if e.damaged_visits > 0]
        if damaged_edges and top_edges > 0:
            lines.append(f"  Top damaged edges (top {min(top_edges, len(damaged_edges))}):")
            for e in damaged_edges[:top_edges]:
                lines.append(
                    f"    {e.edge_key}: visits={e.visits} mean={e.mean_loss:.1f} "
                    f"p80={e.p80_loss:.1f} max={e.max_loss} pred={e.predicted_damage} "
                    f"losses={list(e.losses)}"
                )
        return "\n".join(lines)


def _percentile(values: Sequence[int | float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    pos = max(0.0, min(1.0, q)) * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (pos - lo) * (ordered[hi] - ordered[lo])


def _load_source_payload(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Return ``(steps, world_dict)`` from a ``.npz`` tape or ``*_progress.json`` file."""
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as data:
            meta_key = "step_meta" if "step_meta" in data else "metadata"
            meta = json.loads(str(data[meta_key].item()))
        ckpt = meta.get("checkpoint") or {}
        steps = list(ckpt.get("steps") or ())
        world_dict = ckpt.get("world") if isinstance(ckpt.get("world"), Mapping) else None
        return steps, dict(world_dict) if world_dict is not None else None
    payload = json.loads(path.read_text(encoding="utf-8"))
    steps = list(payload.get("steps") or ())
    world_dict = payload.get("world") if isinstance(payload.get("world"), Mapping) else None
    return steps, dict(world_dict) if world_dict is not None else None


def _load_spoiler_locations(spoiler_path: Path | None) -> dict[str, str]:
    if spoiler_path is None or not spoiler_path.is_file():
        return {}
    try:
        from alttp_rando.seed import parse_spoiler

        parsed = parse_spoiler(spoiler_path)
        locs = getattr(parsed, "locations", None)
        if isinstance(locs, Mapping):
            return {str(k): str(v) for k, v in locs.items()}
    except Exception:
        pass
    try:
        raw = json.loads(spoiler_path.read_text(encoding="utf-8"))
        out: dict[str, str] = {}
        if isinstance(raw, Mapping):
            for section, val in raw.items():
                if section in ("meta", "playthrough", "paths", "Shops", "Special"):
                    continue
                if isinstance(val, Mapping):
                    for loc, item in val.items():
                        if isinstance(item, str):
                            clean_loc = str(loc).split(":", 1)[0].strip()
                            out[clean_loc] = item.split(":", 1)[0].strip()
        return out
    except Exception:
        return {}


def audit_steps(
    steps: Sequence[Mapping[str, Any]],
    *,
    source_path: str = "<memory>",
    low_hp_threshold: int = DEFAULT_LOW_HP_THRESHOLD,
    spoiler_locations: Mapping[str, str] | None = None,
    region_checks: Mapping[str, Sequence[str]] | None = None,
) -> TapeAuditReport:
    """Audit a sequence of ALTTP Rando step dicts for pass rate, HP/damage, and passed checks."""
    spoiler_map = dict(spoiler_locations or {})
    region_to_checks: dict[str, tuple[str, ...]] = {
        str(reg): tuple(str(c) for c in chks)
        for reg, chks in (region_checks or {}).items()
    }

    steps_list = [s for s in steps if isinstance(s, Mapping)]
    rows: list[StepAuditRow] = []
    checks_collected_ordered: list[str] = []
    checks_collected_set: set[str] = set()
    items_gained_ordered: list[str] = []
    passed_checks: list[PassedCheckEvent] = []
    flagged_passed: set[tuple[str, str]] = set()

    edge_losses: dict[str, list[int]] = defaultdict(list)
    edge_regions: dict[str, tuple[str, str]] = {}
    edge_pred: dict[str, int] = {}

    total_steps = 0
    successful_steps = 0
    failed_steps = 0
    total_frames = 0
    steps_below_low_hp = 0
    damaged_crossings = 0
    total_predicted_damage = 0
    total_actual_damage = 0
    refill_steps = 0
    refill_successes = 0
    save_quit_steps = 0

    for pos, s in enumerate(steps_list):
        step_index = int(s.get("step_index", pos + 1))
        step_id = str(s.get("step_id") or f"step_{step_index}")
        kind = str(s.get("kind") or "")
        target_loc = str(s["target_location"]) if s.get("target_location") else None
        from_region = str(s.get("from_region") or "")
        to_region = str(s.get("to_region") or "")
        edge_key = str(s.get("edge_key") or f"{from_region}->{to_region}")
        success = bool(s.get("success", False))
        frames = max(0, int(s.get("frames", 0) or 0))
        hp_before = int(s["hp_before"]) if s.get("hp_before") is not None else None
        hp_after = int(s["hp_after"]) if s.get("hp_after") is not None else None
        predicted_dmg = max(0, int(s.get("predicted_damage", 0) or 0))
        gained_checks = tuple(str(c) for c in (s.get("checks_gained") or ()))
        gained_items = tuple(str(it) for it in (s.get("items_gained") or ()))
        detail = str(s.get("detail") or s.get("reason") or "")

        total_steps += 1
        total_frames += frames
        if success:
            successful_steps += 1
        else:
            failed_steps += 1

        if hp_before is not None and hp_before < low_hp_threshold:
            steps_below_low_hp += 1

        if kind == "refill":
            refill_steps += 1
            if success:
                refill_successes += 1
        elif kind == "save_quit":
            save_quit_steps += 1

        if hp_before is not None and hp_after is not None:
            hp_lost = max(0, hp_before - hp_after)
            hp_gained = max(0, hp_after - hp_before)
        else:
            hp_lost = 0
            hp_gained = 0

        if success and kind != "refill":
            edge_losses[edge_key].append(hp_lost)
            edge_regions[edge_key] = (from_region, to_region)
            edge_pred[edge_key] = max(edge_pred.get(edge_key, 0), predicted_dmg)
            if hp_lost > 0:
                damaged_crossings += 1
                total_actual_damage += hp_lost
                total_predicted_damage += predicted_dmg

        # Update collected checks/items before checking what was left behind in from_region.
        for chk in gained_checks:
            if chk not in checks_collected_set:
                checks_collected_set.add(chk)
                checks_collected_ordered.append(chk)
        items_gained_ordered.extend(gained_items)

        # Detect reachable uncollected checks left behind when leaving from_region.
        leaving_region = bool(from_region and to_region and from_region != to_region)
        if success and leaving_region:
            next_step = steps_list[pos + 1] if pos + 1 < len(steps_list) else None
            next_target = (
                str(next_step.get("target_location"))
                if (next_step is not None and next_step.get("target_location"))
                else None
            )
            step_reachable = s.get("reachable_checks_in_region") or s.get("reachable_checks")
            candidates: Sequence[str] = (
                [str(c) for c in step_reachable]
                if isinstance(step_reachable, (list, tuple))
                else region_to_checks.get(from_region, ())
            )
            for loc in candidates:
                if loc in checks_collected_set or loc == target_loc or loc == next_target:
                    continue
                if (from_region, loc) in flagged_passed:
                    continue
                flagged_passed.add((from_region, loc))
                passed_checks.append(
                    PassedCheckEvent(
                        step_index=step_index,
                        region=from_region,
                        location=loc,
                        expected_item=spoiler_map.get(loc),
                        hp_before=hp_before,
                    )
                )

        rows.append(
            StepAuditRow(
                step_index=step_index,
                step_id=step_id,
                kind=kind,
                target_location=target_loc,
                from_region=from_region,
                to_region=to_region,
                edge_key=edge_key,
                success=success,
                frames=frames,
                hp_before=hp_before,
                hp_after=hp_after,
                hp_lost=hp_lost,
                hp_gained=hp_gained,
                predicted_damage=predicted_dmg,
                checks_gained=gained_checks,
                items_gained=gained_items,
                detail=detail,
            )
        )

    edge_summaries: list[EdgeDamageSummary] = []
    for ekey, losses in edge_losses.items():
        from_r, to_r = edge_regions[ekey]
        damaged = [x for x in losses if x > 0]
        mean_loss = sum(losses) / len(losses) if losses else 0.0
        p80_loss = _percentile(losses, 0.80)
        edge_summaries.append(
            EdgeDamageSummary(
                edge_key=ekey,
                from_region=from_r,
                to_region=to_r,
                visits=len(losses),
                damaged_visits=len(damaged),
                losses=tuple(losses),
                mean_loss=round(mean_loss, 2),
                p80_loss=round(p80_loss, 2),
                max_loss=max(losses) if losses else 0,
                predicted_damage=edge_pred.get(ekey, 0),
            )
        )
    edge_summaries.sort(key=lambda e: (-sum(e.losses), -e.max_loss, e.edge_key))

    return TapeAuditReport(
        source_path=source_path,
        total_steps=total_steps,
        successful_steps=successful_steps,
        failed_steps=failed_steps,
        total_frames=total_frames,
        low_hp_threshold=int(low_hp_threshold),
        steps_below_low_hp=steps_below_low_hp,
        damaged_crossings=damaged_crossings,
        total_predicted_damage=total_predicted_damage,
        total_actual_damage=total_actual_damage,
        refill_steps=refill_steps,
        refill_successes=refill_successes,
        save_quit_steps=save_quit_steps,
        checks_gained=checks_collected_ordered,
        items_gained=items_gained_ordered,
        passed_checks=passed_checks,
        edge_damage=edge_summaries,
        steps=rows,
    )


def audit_tape_or_progress(
    path: str | Path,
    *,
    spoiler_path: str | Path | None = None,
    low_hp_threshold: int = DEFAULT_LOW_HP_THRESHOLD,
    region_checks: Mapping[str, Sequence[str]] | None = None,
) -> TapeAuditReport:
    """Audit a banked ``.npz`` RouteTape or ``*_progress.json`` file."""
    src = Path(path)
    steps, _world_dict = _load_source_payload(src)
    spoiler_map = _load_spoiler_locations(Path(spoiler_path) if spoiler_path is not None else None)
    return audit_steps(
        steps,
        source_path=str(src),
        low_hp_threshold=low_hp_threshold,
        spoiler_locations=spoiler_map,
        region_checks=region_checks,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m alttp_rando.audit",
        description="Audit step pass rate, HP/damage per edge, low-HP exposure, checks gained, and passed checks.",
    )
    parser.add_argument("paths", nargs="+", type=Path, help="One or more .npz tape or *_progress.json paths.")
    parser.add_argument("--spoiler", default=None, type=Path, help="Optional spoiler.json path.")
    parser.add_argument(
        "--low-hp-threshold",
        type=int,
        default=DEFAULT_LOW_HP_THRESHOLD,
        help=f"Low-HP threshold in 1/8-heart units (default: {DEFAULT_LOW_HP_THRESHOLD} = 2 hearts).",
    )
    parser.add_argument("--top-edges", type=int, default=10, help="Number of top damaged edges to print.")
    parser.add_argument("--json", action="store_true", help="Output JSON instead of human-readable text.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    audits = [
        audit_tape_or_progress(
            p,
            spoiler_path=args.spoiler,
            low_hp_threshold=args.low_hp_threshold,
        )
        for p in args.paths
    ]
    if args.json:
        payload = audits[0].to_dict() if len(audits) == 1 else [a.to_dict() for a in audits]
        print(json.dumps(payload, indent=2))
    else:
        for i, audit in enumerate(audits):
            if i > 0:
                print()
            print(audit.format_summary(top_edges=args.top_edges))
    return 0


__all__ = [
    "DEFAULT_LOW_HP_THRESHOLD",
    "EdgeDamageSummary",
    "PassedCheckEvent",
    "StepAuditRow",
    "TapeAuditReport",
    "audit_steps",
    "audit_tape_or_progress",
    "build_parser",
    "main",
]


if __name__ == "__main__":
    sys.exit(main())
