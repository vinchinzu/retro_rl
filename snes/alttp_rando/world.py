"""Online blind world-graph tracker, execution statistics, and goal planner."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from alttp_rando.logic import AlttpLogicIndex, LocationDef
from alttp_rando.state import WorldPerception

LOW_HP_THRESHOLD = 16  # 2 hearts (each full heart = 8 HP units)

# Checks that cross guarded castle grounds or combat interiors: defer while swordless.
_SWORDLESS_COMBAT_CHECKS: frozenset[str] = frozenset(
    {
        "Secret Passage",
        "Link's Uncle",
        "Hyrule Castle - Map Chest",
        "Hyrule Castle - Boomerang Chest",
        "Hyrule Castle - Zelda's Chest",
        "Sewers - Dark Cross",
        "Sewers - Secret Room - Left",
        "Sewers - Secret Room - Middle",
        "Sewers - Secret Room - Right",
    }
)

# Zero-combat checks with bombable interior walls: defer slightly when inv.bombs == 0.
_BOMB_WALL_CHECKS: frozenset[str] = frozenset(
    {
        "Chicken House",
        "Blind's Hideout - Top",
        "Kakariko Well - Top",
        "Aginah's Cave",
        "Ice Rod Cave",
    }
)

# High-density zero-combat Light World clusters preferred early in blind mode.
_ZERO_COMBAT_LW_REGIONS: frozenset[str] = frozenset(
    {
        "links_house",
        "sanctuary",
        "kakariko",
        "south_light_world",
        "eastern_overworld",
        "lost_woods",
    }
)

# Priority hub bonuses (negative = preferred): Sanctuary is an instant 0-combat
# S&Q hub adjacent to the Kakariko Well + Tavern cluster.
_REGION_HUB_BONUS: dict[str, float] = {
    "links_house": -6.0,
    "sanctuary": -5.0,
    "kakariko": -2.4,
    "lost_woods": -1.4,
    "eastern_overworld": -1.2,
    "south_light_world": -0.6,
}

# Preferred within-region check order (negative = earlier) so high-reliability
# zero-combat rooms (Kakariko Well, Tavern) run before harder interiors.
_CHECK_ORDER_BONUS: dict[str, float] = {
    "Link's House": -2.0,
    "Sanctuary": -2.0,
    "Kakariko Well - Bottom": -1.6,
    "Kakariko Well - Left": -1.5,
    "Kakariko Well - Middle": -1.5,
    "Kakariko Well - Right": -1.5,
    "Kakariko Tavern": -1.2,
    "Lost Woods Hideout": -0.6,
    "Mushroom": -0.5,
}


@dataclass(frozen=True)
class GoalStep:
    """One executable macro-step planned for ``alttp_rando.skills``."""

    step_id: str
    kind: str  # "collect_check" | "travel" | "save_quit" | "refill" | "dungeon_clear" | "beat_ganon"
    target_location: str | None
    from_region: str
    to_region: str
    screen_id: int | None = None
    room_id: int | None = None
    edge_key: str = ""
    expected_item: str | None = None
    max_frames: int = 3600

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ExplorationPlan:
    """Ordered sequence of ``GoalStep``s emitted by blind or spoiler planners."""

    steps: tuple[GoalStep, ...] = ()
    reason: str = ""
    source: str = "blind"  # "blind" | "spoiler"

    @property
    def is_empty(self) -> bool:
        return len(self.steps) == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "steps": [s.to_dict() for s in self.steps],
            "reason": self.reason,
            "source": self.source,
        }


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


@dataclass
class EdgeStats:
    """Empirical reliability, timing, and HP-loss stats for one edge/check."""

    edge_key: str
    attempts: int = 0
    passes: int = 0
    total_frames: int = 0
    hp_losses: list[int] = field(default_factory=list)

    @property
    def success_rate(self) -> float:
        return (self.passes / self.attempts) if self.attempts > 0 else 1.0

    @property
    def mean_frames(self) -> float:
        return (self.total_frames / self.attempts) if self.attempts > 0 else 0.0

    @property
    def mean_hp_loss(self) -> float:
        return (sum(self.hp_losses) / len(self.hp_losses)) if self.hp_losses else 0.0

    @property
    def p80_hp_loss(self) -> float:
        return _percentile(self.hp_losses, 0.80)

    def risk_penalty(self) -> float:
        if self.attempts == 0:
            return 0.0
        fail_rate = 1.0 - self.success_rate
        return fail_rate * 10.0 + (self.p80_hp_loss / 8.0) * 1.5

    def record(self, *, ok: bool, frames: int, hp_loss: int = 0) -> None:
        self.attempts += 1
        if ok:
            self.passes += 1
        self.total_frames += max(0, int(frames))
        self.hp_losses.append(max(0, int(hp_loss)))

    def merge(self, other: EdgeStats) -> None:
        self.attempts += other.attempts
        self.passes += other.passes
        self.total_frames += other.total_frames
        self.hp_losses.extend(other.hp_losses)

    def to_dict(self) -> dict[str, Any]:
        return {
            "edge_key": self.edge_key,
            "attempts": self.attempts,
            "passes": self.passes,
            "total_frames": self.total_frames,
            "hp_losses": list(self.hp_losses),
            "mean_hp_loss": round(self.mean_hp_loss, 2),
            "p80_hp_loss": round(self.p80_hp_loss, 2),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EdgeStats:
        return cls(
            edge_key=str(data["edge_key"]),
            attempts=int(data.get("attempts", 0)),
            passes=int(data.get("passes", 0)),
            total_frames=int(data.get("total_frames", 0)),
            hp_losses=[int(v) for v in data.get("hp_losses", ())],
        )


class ExecutionStats:
    """Pooled per-edge reliability and damage model (supports ``--stats-from``)."""

    def __init__(self, edges: Mapping[str, EdgeStats] | None = None) -> None:
        self.edges: dict[str, EdgeStats] = dict(edges) if edges else {}

    def record_step(
        self,
        edge_key: str,
        *,
        ok: bool,
        frames: int,
        hp_loss: int = 0,
    ) -> None:
        if not edge_key:
            return
        entry = self.edges.get(edge_key)
        if entry is None:
            entry = EdgeStats(edge_key=edge_key)
            self.edges[edge_key] = entry
        entry.record(ok=ok, frames=frames, hp_loss=hp_loss)

    def mean_hp_loss(self, edge_key: str) -> float:
        entry = self.edges.get(edge_key)
        return entry.mean_hp_loss if entry is not None else 0.0

    def p80_hp_loss(self, edge_key: str) -> float:
        entry = self.edges.get(edge_key)
        return entry.p80_hp_loss if entry is not None else 0.0

    def success_rate(self, edge_key: str) -> float:
        entry = self.edges.get(edge_key)
        return entry.success_rate if entry is not None else 1.0

    def risk_penalty(self, edge_key: str) -> float:
        entry = self.edges.get(edge_key)
        return entry.risk_penalty() if entry is not None else 0.0

    def penalty_map(self) -> dict[str, float]:
        return {k: e.risk_penalty() for k, e in self.edges.items()}

    def merge(self, other: ExecutionStats) -> None:
        for key, stat in other.edges.items():
            if key in self.edges:
                self.edges[key].merge(stat)
            else:
                self.edges[key] = EdgeStats(
                    edge_key=stat.edge_key,
                    attempts=stat.attempts,
                    passes=stat.passes,
                    total_frames=stat.total_frames,
                    hp_losses=list(stat.hp_losses),
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "edges": {k: v.to_dict() for k, v in sorted(self.edges.items())},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExecutionStats:
        stats = cls()
        raw_edges = data.get("edges")
        if isinstance(raw_edges, Mapping):
            for key, val in raw_edges.items():
                if isinstance(val, Mapping):
                    item = dict(val)
                    item.setdefault("edge_key", key)
                    stats.edges[str(key)] = EdgeStats.from_dict(item)
        raw_steps = data.get("steps")
        if isinstance(raw_steps, list) and not stats.edges:
            for st in raw_steps:
                if not isinstance(st, Mapping):
                    continue
                ek = str(st.get("edge_key") or st.get("target_location") or "")
                if not ek:
                    continue
                hp_before = st.get("hp_start", st.get("hp_before"))
                hp_after = st.get("hp_end", st.get("hp_after"))
                loss = 0
                if hp_before is not None and hp_after is not None:
                    loss = max(0, int(hp_before) - int(hp_after))
                stats.record_step(
                    ek,
                    ok=bool(st.get("ok", st.get("success", False))),
                    frames=int(st.get("frames", 0)),
                    hp_loss=loss,
                )
        return stats

    def save(self, path: Path | str) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> ExecutionStats:
        p = Path(path)
        if p.suffix == ".npz":
            with np.load(p, allow_pickle=False) as z:
                raw_meta = z["step_meta"].item() if "step_meta" in z else z["metadata"].item()
                data = json.loads(raw_meta)
                if isinstance(data, list):
                    return cls.from_dict({"steps": data})
                if isinstance(data, Mapping):
                    if "execution_stats" in data:
                        return cls.from_dict(data["execution_stats"])
                    if "checkpoint" in data and isinstance(data["checkpoint"], Mapping):
                        return cls.from_dict(data["checkpoint"])
                    return cls.from_dict(data)
            return cls()
        payload = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(payload, Mapping) and "execution_stats" in payload:
            return cls.from_dict(payload["execution_stats"])
        return cls.from_dict(payload if isinstance(payload, Mapping) else {})

    @classmethod
    def from_files(cls, paths: Sequence[Path | str]) -> ExecutionStats:
        merged = cls()
        for path in paths:
            merged.merge(cls.load(path))
        return merged


@dataclass
class BlindWorldGraph:
    """Online discovered state of regions, checks, prizes, and failed/banned edges."""

    visited_regions: set[str] = field(default_factory=set)
    collected_checks: set[str] = field(default_factory=set)
    observed_prizes: dict[str, str] = field(default_factory=dict)
    observed_medallions: dict[str, str] = field(default_factory=dict)
    failed_edges: dict[str, int] = field(default_factory=dict)
    banned_edges: set[str] = field(default_factory=set)
    max_retries: int = 2
    step_counter: int = 0

    def observe_perception(self, perception: WorldPerception) -> None:
        if perception.current_region:
            self.visited_regions.add(perception.current_region)
        self.collected_checks.update(perception.collected_checks)

    def observe_step_result(
        self,
        step: GoalStep,
        ok: bool,
        *,
        checks_gained: Collection[str] = (),
        items_gained: Collection[str] = (),
    ) -> None:
        self.step_counter += 1
        self.collected_checks.update(checks_gained)
        if step.to_region and ok:
            self.visited_regions.add(step.to_region)
        ek = step.edge_key or (f"{step.from_region}->{step.to_region}")
        if ok:
            self.failed_edges.pop(ek, None)
        else:
            count = self.failed_edges.get(ek, 0) + 1
            self.failed_edges[ek] = count
            if count >= self.max_retries:
                self.banned_edges.add(ek)
        if items_gained:
            self.reset_failures_on_inventory_gain()

    def ban_edge(self, edge_key: str) -> None:
        if edge_key:
            self.banned_edges.add(str(edge_key))

    def is_edge_banned(self, edge_key: str) -> bool:
        if edge_key in self.banned_edges:
            return True
        return self.failed_edges.get(edge_key, 0) >= self.max_retries

    def reset_failures_on_inventory_gain(self) -> None:
        """Clear transient edge failure counts after gaining a new item."""
        self.failed_edges.clear()

    def effective_banned_edges(self, *, max_retries: int | None = None) -> frozenset[str]:
        limit = self.max_retries if max_retries is None else int(max_retries)
        out = set(self.banned_edges)
        for ek, cnt in self.failed_edges.items():
            if cnt >= limit:
                out.add(ek)
        return frozenset(out)

    def to_dict(self) -> dict[str, Any]:
        return {
            "visited_regions": sorted(self.visited_regions),
            "collected_checks": sorted(self.collected_checks),
            "observed_prizes": dict(self.observed_prizes),
            "observed_medallions": dict(self.observed_medallions),
            "failed_edges": dict(self.failed_edges),
            "banned_edges": sorted(self.banned_edges),
            "max_retries": self.max_retries,
            "step_counter": self.step_counter,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BlindWorldGraph:
        return cls(
            visited_regions=set(data.get("visited_regions", ())),
            collected_checks=set(data.get("collected_checks", ())),
            observed_prizes=dict(data.get("observed_prizes", {})),
            observed_medallions=dict(data.get("observed_medallions", {})),
            failed_edges={str(k): int(v) for k, v in data.get("failed_edges", {}).items()},
            banned_edges=set(data.get("banned_edges", ())),
            max_retries=int(data.get("max_retries", 2)),
            step_counter=int(data.get("step_counter", 0)),
        )


def _discover_supported_checks() -> frozenset[str] | None:
    try:
        from alttp_rando import skills as skills_mod

        fn = getattr(skills_mod, "supported_checks", None)
        if callable(fn):
            supported = frozenset(fn())
            return supported if supported else None
    except Exception:
        return None
    return None


def build_steps_for_location(
    perception: WorldPerception,
    loc: LocationDef,
    logic: AlttpLogicIndex,
    *,
    step_prefix: str = "step",
    expected_item: str | None = None,
    banned_edges: Collection[str] = (),
    edge_penalties: Mapping[str, float] | None = None,
) -> tuple[GoalStep, ...]:
    """Build travel (or S&Q) + collect_check steps to reach and open ``loc``."""
    steps: list[GoalStep] = []
    cur_region = perception.current_region
    if cur_region != loc.region:
        direct_path = logic.shortest_region_path(
            cur_region,
            loc.region,
            perception.inventory,
            banned_edges=banned_edges,
            edge_penalties=edge_penalties,
        )
        sq_path = logic.shortest_region_path(
            logic.start_region,
            loc.region,
            perception.inventory,
            banned_edges=banned_edges,
            edge_penalties=edge_penalties,
        )
        direct_cost = logic.region_distance(
            cur_region,
            loc.region,
            perception.inventory,
            banned_edges=banned_edges,
            edge_penalties=edge_penalties,
        )
        sq_cost = 2.0 + logic.region_distance(
            logic.start_region,
            loc.region,
            perception.inventory,
            banned_edges=banned_edges,
            edge_penalties=edge_penalties,
        )
        if direct_path is None and sq_path is not None:
            steps.append(
                GoalStep(
                    step_id=f"{step_prefix}_sq",
                    kind="save_quit",
                    target_location=None,
                    from_region=cur_region,
                    to_region=logic.start_region,
                    screen_id=0x2C,
                    room_id=0x104,
                    edge_key=f"{cur_region}->save_quit",
                    max_frames=1800,
                )
            )
            cur_region = logic.start_region
            chosen_path = sq_path
        elif sq_path is not None and sq_cost + 2.5 < direct_cost and cur_region != logic.start_region:
            steps.append(
                GoalStep(
                    step_id=f"{step_prefix}_sq",
                    kind="save_quit",
                    target_location=None,
                    from_region=cur_region,
                    to_region=logic.start_region,
                    screen_id=0x2C,
                    room_id=0x104,
                    edge_key=f"{cur_region}->save_quit",
                    max_frames=1800,
                )
            )
            cur_region = logic.start_region
            chosen_path = sq_path
        else:
            chosen_path = direct_path

        if chosen_path is None:
            return ()
        for i, (src, dst) in enumerate(zip(chosen_path, chosen_path[1:])):
            dst_reg = logic.region(dst)
            steps.append(
                GoalStep(
                    step_id=f"{step_prefix}_tr{i}",
                    kind="travel",
                    target_location=None,
                    from_region=src,
                    to_region=dst,
                    screen_id=dst_reg.default_screen if dst_reg else None,
                    room_id=dst_reg.rooms[0] if (dst_reg and dst_reg.rooms) else None,
                    edge_key=f"{src}->{dst}",
                    max_frames=3600,
                )
            )

    steps.append(
        GoalStep(
            step_id=f"{step_prefix}_chk",
            kind="collect_check",
            target_location=loc.name,
            from_region=loc.region,
            to_region=loc.region,
            screen_id=loc.screen_id,
            room_id=loc.room_id,
            edge_key=loc.edge_key,
            expected_item=expected_item,
            max_frames=3600,
        )
    )
    return tuple(steps)


def choose_next_goal(
    perception: WorldPerception,
    world: BlindWorldGraph,
    logic: AlttpLogicIndex,
    stats: ExecutionStats | None = None,
    *,
    supported_checks: Collection[str] | None = None,
    max_retries: int | None = None,
) -> ExplorationPlan:
    """Choose the next blind exploration/check/refill/Ganon plan."""
    world.observe_perception(perception)
    banned = world.effective_banned_edges(max_retries=max_retries)
    penalties = stats.penalty_map() if stats is not None else {}

    if logic.can_beat_ganon(perception.inventory) and "beat_ganon" not in banned:
        return ExplorationPlan(
            steps=(
                GoalStep(
                    step_id=f"s{world.step_counter}_ganon",
                    kind="beat_ganon",
                    target_location="Ganon",
                    from_region=perception.current_region,
                    to_region="ganons_tower",
                    screen_id=0x5B,
                    room_id=0x00,
                    edge_key="beat_ganon",
                    max_frames=18000,
                ),
            ),
            reason="all Ganon requirements met",
            source="blind",
        )

    if (
        perception.hp > 0
        and perception.max_hp >= 24
        and perception.hp <= LOW_HP_THRESHOLD
        and f"{perception.current_region}:refill" not in banned
    ):
        return ExplorationPlan(
            steps=(
                GoalStep(
                    step_id=f"s{world.step_counter}_refill",
                    kind="refill",
                    target_location=None,
                    from_region=perception.current_region,
                    to_region=perception.current_region,
                    screen_id=perception.screen_id,
                    room_id=perception.room_id if perception.indoors else None,
                    edge_key=f"{perception.current_region}:refill",
                    max_frames=1800,
                ),
            ),
            reason=f"low hp ({perception.hp}/{perception.max_hp})",
            source="blind",
        )

    reachable = logic.uncollected_reachable_checks(perception, banned_edges=banned)
    if not reachable:
        return ExplorationPlan(steps=(), reason="no_reachable_checks", source="blind")

    active_supported = (
        frozenset(supported_checks)
        if supported_checks is not None
        else _discover_supported_checks()
    )

    # Count uncollected supported reachable checks per region for density bonus.
    region_density: dict[str, int] = {}
    for name in reachable:
        if active_supported is not None and name not in active_supported:
            continue
        loc_d = logic.location(name)
        if loc_d is not None and loc_d.edge_key not in banned:
            region_density[loc_d.region] = region_density.get(loc_d.region, 0) + 1

    swordless = perception.inventory.sword == 0
    bombless = perception.inventory.bombs == 0

    scored: list[tuple[tuple[int, int, float, int, str], LocationDef]] = []
    for name in reachable:
        loc = logic.location(name)
        if loc is None or loc.edge_key in banned:
            continue
        is_supported = 0 if (active_supported is None or name in active_supported) else 1
        combat_defer = 1 if (swordless and (name in _SWORDLESS_COMBAT_CHECKS or loc.region in ("hyrule_castle_courtyard", "hyrule_castle"))) else 0
        same_room = -1.5 if (loc.room_id is not None and perception.indoors and perception.room_id == loc.room_id) else 0.0
        same_region = -0.8 if loc.region == perception.current_region else 0.0
        travel = logic.region_distance(
            perception.current_region,
            loc.region,
            perception.inventory,
            banned_edges=banned,
            edge_penalties=penalties,
        )
        if math.isinf(travel):
            # Allow S&Q fallback via start_region if reachable from Link's House.
            sq_travel = logic.region_distance(
                logic.start_region,
                loc.region,
                perception.inventory,
                banned_edges=banned,
                edge_penalties=penalties,
            )
            if math.isinf(sq_travel):
                continue
            travel = 2.0 + sq_travel
        zero_combat_bonus = _REGION_HUB_BONUS.get(loc.region, 0.0) + _CHECK_ORDER_BONUS.get(name, 0.0)
        density_bonus = -0.35 * min(6, region_density.get(loc.region, 0))
        bomb_defer = 4.0 if (bombless and name in _BOMB_WALL_CHECKS) else 0.0
        edge_risk = stats.risk_penalty(loc.edge_key) if stats is not None else 0.0
        fail_bias = world.failed_edges.get(loc.edge_key, 0) * 5.0
        score = (
            travel
            + same_room
            + same_region
            + zero_combat_bonus
            + density_bonus
            + bomb_defer
            + edge_risk
            + fail_bias
            + loc.priority * 0.4
        )
        scored.append(((is_supported, combat_defer, score, loc.priority, loc.name), loc))

    if not scored:
        return ExplorationPlan(steps=(), reason="all_reachable_checks_banned", source="blind")

    scored.sort(key=lambda pair: pair[0])
    _, best_loc = scored[0]
    steps = build_steps_for_location(
        perception,
        best_loc,
        logic,
        step_prefix=f"s{world.step_counter}",
        banned_edges=banned,
        edge_penalties=penalties,
    )
    if not steps:
        return ExplorationPlan(steps=(), reason="no_legal_path", source="blind")
    return ExplorationPlan(
        steps=steps,
        reason=f"blind_nearest:{best_loc.name}",
        source="blind",
    )


__all__ = [
    "BlindWorldGraph",
    "EdgeStats",
    "ExecutionStats",
    "ExplorationPlan",
    "GoalStep",
    "LOW_HP_THRESHOLD",
    "build_steps_for_location",
    "choose_next_goal",
]
