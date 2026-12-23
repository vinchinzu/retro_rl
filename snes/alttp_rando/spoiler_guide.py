"""Spoiler-guided progression planner for ALTTPR Clean live execution.

Reads an official ALTTPR ``spoiler.json`` (or ``alttp_rando.seed.SpoilerData``)
to follow playthrough spheres and item locations cleanly through the exact same
live runner used by blind exploration.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
import json
import math
from pathlib import Path
from typing import Any

from alttp_rando.logic import AlttpLogicIndex, strip_player_suffix
from alttp_rando.state import WorldPerception
from alttp_rando.world import (
    BlindWorldGraph,
    ExecutionStats,
    ExplorationPlan,
    GoalStep,
    LOW_HP_THRESHOLD,
    build_steps_for_location,
    choose_next_goal as blind_choose_next_goal,
)

# Meta/non-location top-level keys in official alttpr.com spoiler.json files.
_META_SECTIONS: frozenset[str] = frozenset(
    {
        "meta",
        "playthrough",
        "shops",
        "Special",
        "Bosses",
        "prizes",
        "medallions",
        "entrances",
        "drops",
        "locations",
        "settings",
    }
)


def _clean_item(raw: Any) -> str:
    return strip_player_suffix(str(raw or ""))


def _extract_spoiler_payload(
    spoiler_path_or_data: Path | str | Mapping[str, Any] | Any,
    logic: AlttpLogicIndex,
) -> tuple[
    dict[str, str],
    tuple[tuple[int, dict[str, str]], ...],
    dict[str, str],
    dict[str, str],
    dict[str, Any],
]:
    """Normalize ``Path``, ``SpoilerData``, or raw ALTTPR spoiler JSON."""
    raw_obj: Any = spoiler_path_or_data
    if isinstance(raw_obj, (Path, str)):
        p = Path(raw_obj)
        try:
            from alttp_rando.seed import parse_spoiler  # type: ignore[attr-defined]

            raw_obj = parse_spoiler(p)
        except Exception:
            raw_obj = json.loads(p.read_text(encoding="utf-8"))

    locations: dict[str, str] = {}
    spheres: list[tuple[int, dict[str, str]]] = []
    prizes: dict[str, str] = {}
    medallions: dict[str, str] = {}
    settings: dict[str, Any] = {}

    # Case 1: SpoilerData-like object from alttp_rando.seed.parse_spoiler
    if not isinstance(raw_obj, Mapping) and hasattr(raw_obj, "locations"):
        raw_locs = getattr(raw_obj, "locations", {}) or {}
        if isinstance(raw_locs, Mapping):
            for k, v in raw_locs.items():
                locations[logic.canonical_location_name(str(k))] = _clean_item(v)
        raw_spheres = getattr(raw_obj, "playthrough", None) or getattr(raw_obj, "spheres", None) or ()
        if isinstance(raw_spheres, Mapping):
            items_iter = sorted(
                raw_spheres.items(),
                key=lambda kv: int(kv[0]) if str(kv[0]).isdigit() else 9999,
            )
            for k, mapping in items_iter:
                if str(k).isdigit() and isinstance(mapping, Mapping):
                    sphere_dict: dict[str, str] = {}
                    for sec_val in mapping.values():
                        if isinstance(sec_val, Mapping):
                            for loc_k, item_v in sec_val.items():
                                sphere_dict[logic.canonical_location_name(str(loc_k))] = _clean_item(item_v)
                    if not sphere_dict:
                        for loc_k, item_v in mapping.items():
                            if isinstance(item_v, str):
                                sphere_dict[logic.canonical_location_name(str(loc_k))] = _clean_item(item_v)
                    if sphere_dict:
                        spheres.append((int(k), sphere_dict))
        elif isinstance(raw_spheres, (list, tuple)):
            for idx, entry in enumerate(raw_spheres):
                if isinstance(entry, Mapping):
                    sphere_dict = {
                        logic.canonical_location_name(str(k)): _clean_item(v)
                        for k, v in entry.items()
                        if isinstance(v, str)
                    }
                    if sphere_dict:
                        spheres.append((idx, sphere_dict))
        raw_prizes = getattr(raw_obj, "prizes", {}) or {}
        if isinstance(raw_prizes, Mapping):
            prizes = {str(k): _clean_item(v) for k, v in raw_prizes.items()}
        raw_med = getattr(raw_obj, "medallions", {}) or {}
        if isinstance(raw_med, Mapping):
            medallions = {str(k): _clean_item(v) for k, v in raw_med.items()}
        raw_settings = getattr(raw_obj, "settings", {}) or {}
        if isinstance(raw_settings, Mapping):
            settings = dict(raw_settings)
        return locations, tuple(spheres), prizes, medallions, settings

    if not isinstance(raw_obj, Mapping):
        return locations, (), prizes, medallions, settings

    # Case 2: Raw ALTTPR spoiler.json dict (either top-level or nested under "spoiler")
    root = raw_obj.get("spoiler", raw_obj) if isinstance(raw_obj.get("spoiler"), Mapping) else raw_obj

    if isinstance(root.get("meta"), Mapping):
        settings = dict(root["meta"])
    elif isinstance(root.get("settings"), Mapping):
        settings = dict(root["settings"])

    # Flat "locations" mapping if provided
    if isinstance(root.get("locations"), Mapping):
        for loc_k, item_v in root["locations"].items():
            locations[logic.canonical_location_name(str(loc_k))] = _clean_item(item_v)

    # Standard alttpr.com regional sections ("Light World", "Hyrule Castle", "Eastern Palace", ...)
    for sec_name, sec_val in root.items():
        if sec_name in _META_SECTIONS or not isinstance(sec_val, Mapping):
            continue
        for loc_k, item_v in sec_val.items():
            if not isinstance(item_v, str):
                continue
            clean_loc = strip_player_suffix(str(loc_k))
            clean_val = _clean_item(item_v)
            if clean_loc.endswith(" - Prize"):
                prizes[clean_loc[: -len(" - Prize")]] = clean_val
            else:
                locations[logic.canonical_location_name(clean_loc)] = clean_val

    special = root.get("Special")
    if isinstance(special, Mapping):
        for k, v in special.items():
            if "Medallion" in str(k):
                medallions[str(k)] = _clean_item(v)
    if isinstance(root.get("medallions"), Mapping):
        for k, v in root["medallions"].items():
            medallions[str(k)] = _clean_item(v)
    if isinstance(root.get("prizes"), Mapping):
        for k, v in root["prizes"].items():
            prizes[str(k)] = _clean_item(v)

    playthrough = root.get("playthrough")
    if isinstance(playthrough, Mapping):
        ordered = sorted(
            ((int(k), v) for k, v in playthrough.items() if str(k).isdigit()),
            key=lambda kv: kv[0],
        )
        for sphere_idx, sphere_body in ordered:
            if not isinstance(sphere_body, Mapping):
                continue
            sphere_locs: dict[str, str] = {}
            for sec_k, sec_v in sphere_body.items():
                if isinstance(sec_v, Mapping):
                    for loc_k, item_v in sec_v.items():
                        if isinstance(item_v, str):
                            cname = logic.canonical_location_name(str(loc_k))
                            citem = _clean_item(item_v)
                            sphere_locs[cname] = citem
                            locations.setdefault(cname, citem)
                elif isinstance(sec_v, str):
                    cname = logic.canonical_location_name(str(sec_k))
                    citem = _clean_item(sec_v)
                    sphere_locs[cname] = citem
                    locations.setdefault(cname, citem)
            if sphere_locs:
                spheres.append((sphere_idx, sphere_locs))

    return locations, tuple(spheres), prizes, medallions, settings


class SpoilerGuide:
    """Progression-optimal planner backed by a seed's ``spoiler.json``."""

    def __init__(
        self,
        spoiler_path_or_data: Path | str | Mapping[str, Any] | Any,
        *,
        logic: AlttpLogicIndex | None = None,
    ) -> None:
        self.logic = logic or AlttpLogicIndex()
        (
            self.locations,
            self.playthrough_spheres,
            self.prizes,
            self.medallions,
            self.settings,
        ) = _extract_spoiler_payload(spoiler_path_or_data, self.logic)

    def expected_item(self, location_name: str) -> str | None:
        canon = self.logic.canonical_location_name(location_name)
        return self.locations.get(canon)

    def choose_next_goal(
        self,
        perception: WorldPerception,
        world: BlindWorldGraph,
        logic: AlttpLogicIndex | None = None,
        stats: ExecutionStats | None = None,
        *,
        supported_checks: Collection[str] | None = None,
    ) -> ExplorationPlan:
        """Select the next clean progression goal from playthrough spheres."""
        idx = logic or self.logic
        world.observe_perception(perception)
        if self.prizes:
            world.observed_prizes.update(self.prizes)
        if self.medallions:
            world.observed_medallions.update(self.medallions)

        banned = world.effective_banned_edges()
        penalties = stats.penalty_map() if stats is not None else {}

        goal_mode = str(self.settings.get("goal", "ganon"))
        if idx.can_beat_ganon(perception.inventory, goal=goal_mode) and "beat_ganon" not in banned:
            return ExplorationPlan(
                steps=(
                    GoalStep(
                        step_id=f"sp{world.step_counter}_ganon",
                        kind="beat_ganon",
                        target_location="Ganon",
                        from_region=perception.current_region,
                        to_region="ganons_tower",
                        screen_id=0x5B,
                        room_id=0x00,
                        edge_key="beat_ganon",
                        expected_item="Triforce",
                        max_frames=18000,
                    ),
                ),
                reason="spoiler_ready_for_ganon",
                source="spoiler",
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
                        step_id=f"sp{world.step_counter}_refill",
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
                reason=f"spoiler_low_hp:{perception.hp}/{perception.max_hp}",
                source="spoiler",
            )

        reachable = set(idx.uncollected_reachable_checks(perception, banned_edges=banned))
        if not reachable:
            return ExplorationPlan(steps=(), reason="no_reachable_checks", source="spoiler")

        if supported_checks is None:
            try:
                from alttp_rando import skills as skills_mod

                fn = getattr(skills_mod, "supported_checks", None)
                active_supported: frozenset[str] | None = (
                    frozenset(fn()) if callable(fn) else None
                )
                if active_supported is not None and len(active_supported) == 0:
                    active_supported = None
            except Exception:
                active_supported = None
        else:
            active_supported = frozenset(supported_checks)

        # 1. Earliest incomplete playthrough sphere containing a reachable uncollected check.
        for sphere_idx, sphere_map in self.playthrough_spheres:
            candidates: list[tuple[tuple[int, float, str], str, str]] = []
            for loc_name, item_name in sphere_map.items():
                if loc_name not in reachable or loc_name in perception.collected_checks:
                    continue
                loc_def = idx.location(loc_name)
                if loc_def is None or loc_def.edge_key in banned:
                    continue
                sup_rank = 0 if (active_supported is None or loc_name in active_supported) else 1
                dist = idx.region_distance(
                    perception.current_region,
                    loc_def.region,
                    perception.inventory,
                    banned_edges=banned,
                    edge_penalties=penalties,
                )
                if math.isinf(dist):
                    sq_dist = idx.region_distance(
                        idx.start_region,
                        loc_def.region,
                        perception.inventory,
                        banned_edges=banned,
                        edge_penalties=penalties,
                    )
                    if math.isinf(sq_dist):
                        continue
                    dist = 2.0 + sq_dist
                candidates.append(((sup_rank, dist, loc_name), loc_name, item_name))
            if candidates:
                candidates.sort(key=lambda row: row[0])
                _, chosen_name, chosen_item = candidates[0]
                loc_def = idx.location(chosen_name)
                assert loc_def is not None
                steps = build_steps_for_location(
                    perception,
                    loc_def,
                    idx,
                    step_prefix=f"sp{world.step_counter}",
                    expected_item=chosen_item,
                    banned_edges=banned,
                    edge_penalties=penalties,
                )
                if steps:
                    return ExplorationPlan(
                        steps=steps,
                        reason=f"spoiler_sphere_{sphere_idx}:{chosen_name}->{chosen_item}",
                        source="spoiler",
                    )

        # 2. Fallback to nearest reachable check annotated with spoiler item.
        fallback = blind_choose_next_goal(
            perception,
            world,
            idx,
            stats,
            supported_checks=active_supported,
        )
        if fallback.is_empty:
            return ExplorationPlan(steps=(), reason=fallback.reason, source="spoiler")
        annotated = tuple(
            GoalStep(
                step_id=st.step_id,
                kind=st.kind,
                target_location=st.target_location,
                from_region=st.from_region,
                to_region=st.to_region,
                screen_id=st.screen_id,
                room_id=st.room_id,
                edge_key=st.edge_key,
                expected_item=(
                    self.expected_item(st.target_location)
                    if st.target_location is not None
                    else st.expected_item
                ),
                max_frames=st.max_frames,
            )
            for st in fallback.steps
        )
        return ExplorationPlan(
            steps=annotated,
            reason=f"spoiler_fallback:{fallback.reason}",
            source="spoiler",
        )


__all__ = ["SpoilerGuide"]
