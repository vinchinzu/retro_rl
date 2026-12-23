"""Data-driven ALTTPR No-Glitches Open-mode region and check logic engine."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from heapq import heappop, heappush
import json
import math
from pathlib import Path
from typing import Any

from alttp_rando.state import AlttpRandoInventory, WorldPerception

_DATA_DIR = Path(__file__).resolve().parent / "data"

# Canonical aliases between ALTTPR spoiler JSON naming and z3-json-data naming.
LOCATION_ALIASES: dict[str, str] = {
    "mini moldorm cave - npc": "Mini Moldorm Cave - Generous Guy",
    "hype cave - npc": "Hype Cave - Generous Guy",
    "dam": "Floodgate Chest",
    "links house": "Link's House",
    "links uncle": "Link's Uncle",
    "blinds hideout - top": "Blind's Hideout - Top",
    "blinds hideout - left": "Blind's Hideout - Left",
    "blinds hideout - right": "Blind's Hideout - Right",
    "blinds hideout - far left": "Blind's Hideout - Far Left",
    "blinds hideout - far right": "Blind's Hideout - Far Right",
    "sahasrahlas hut - left": "Sahasrahla's Hut - Left",
    "sahasrahlas hut - middle": "Sahasrahla's Hut - Middle",
    "sahasrahlas hut - right": "Sahasrahla's Hut - Right",
    "aginahs cave": "Aginah's Cave",
    "zoras ledge": "Zora's Ledge",
    "kings tomb": "King's Tomb",
    "pegasus rocks": "Bonk Rock Cave",
    "hyrule castle - zeldas cell": "Hyrule Castle - Zelda's Chest",
    "hyrule castle - zelda's cell": "Hyrule Castle - Zelda's Chest",
    "hyrule castle - zeldas chest": "Hyrule Castle - Zelda's Chest",
    "eastern palace - armos knights": "Eastern Palace - Boss",
    "desert palace - lanmolas": "Desert Palace - Boss",
    "tower of hera - moldorm": "Tower of Hera - Boss",
    "palace of darkness - helmasaur king": "Palace of Darkness - Boss",
    "swamp palace - arrghus": "Swamp Palace - Boss",
    "skull woods - mothula": "Skull Woods - Boss",
    "thieves town - blind": "Thieves' Town - Boss",
    "thieves' town - blind": "Thieves' Town - Boss",
    "ice palace - kholdstare": "Ice Palace - Boss",
    "misery mire - vitreous": "Misery Mire - Boss",
    "turtle rock - trinexx": "Turtle Rock - Boss",
}


def strip_player_suffix(name: str) -> str:
    """Strip multiworld `:1` player suffixes from ALTTPR spoiler names."""
    text = str(name).strip()
    if ":" in text:
        head, tail = text.rsplit(":", 1)
        if tail.isdigit():
            return head.strip()
    return text


def eval_requirement(
    req: Any,
    inv: AlttpRandoInventory,
    *,
    extra_flags: Collection[str] = (),
) -> bool:
    """Evaluate a JSON requirement AST against ``AlttpRandoInventory``."""
    if req is None or req is True:
        return True
    if req is False:
        return False
    if isinstance(req, str):
        return (req in extra_flags) or inv.has(req)
    if isinstance(req, (list, tuple)):
        return all(eval_requirement(item, inv, extra_flags=extra_flags) for item in req)
    if isinstance(req, Mapping):
        if "all" in req:
            return all(
                eval_requirement(item, inv, extra_flags=extra_flags)
                for item in req["all"]
            )
        if "any" in req:
            return any(
                eval_requirement(item, inv, extra_flags=extra_flags)
                for item in req["any"]
            )
        if "not" in req:
            return not eval_requirement(req["not"], inv, extra_flags=extra_flags)
        if "crystals" in req:
            return inv.crystal_count >= int(req["crystals"])
        if "pendants" in req:
            return inv.pendant_count >= int(req["pendants"])
        if "keys" in req:
            dungeon, count = req["keys"]
            return int(inv.dungeon_keys.get(str(dungeon), 0)) >= int(count)
    return False


@dataclass(frozen=True)
class RegionExit:
    """Directed transition between two regions."""

    from_region: str
    to_region: str
    requires: tuple[Any, ...] = ()
    cost: float = 1.0

    @property
    def edge_key(self) -> str:
        return f"{self.from_region}->{self.to_region}"


@dataclass(frozen=True)
class RegionDef:
    """Static definition of a Light World, Dark World, or dungeon region."""

    id: str
    name: str
    world: str
    default_screen: int
    screens: tuple[int, ...] = ()
    rooms: tuple[int, ...] = ()
    exits: tuple[RegionExit, ...] = ()


@dataclass(frozen=True)
class LocationDef:
    """Static definition of one ALTTPR check location."""

    name: str
    region: str
    screen_id: int
    room_id: int | None
    check: Mapping[str, Any]
    requires: tuple[Any, ...] = ()
    priority: int = 5
    dungeon: str | None = None

    @property
    def edge_key(self) -> str:
        return f"{self.region}:{self.name}"


class AlttpLogicIndex:
    """No-Glitches ALTTPR region & check reachability index."""

    def __init__(
        self,
        *,
        regions_path: Path | None = None,
        locations_path: Path | None = None,
    ) -> None:
        r_path = regions_path or (_DATA_DIR / "regions.json")
        l_path = locations_path or (_DATA_DIR / "locations.json")
        reg_raw = json.loads(r_path.read_text(encoding="utf-8"))
        loc_raw = json.loads(l_path.read_text(encoding="utf-8"))

        self.start_region: str = str(reg_raw.get("start_region", "links_house"))
        self._regions: dict[str, RegionDef] = {}
        for item in reg_raw.get("regions", ()):
            rid = str(item["id"])
            exits = tuple(
                RegionExit(
                    from_region=rid,
                    to_region=str(ex["to"]),
                    requires=tuple(ex.get("requires", ())),
                    cost=float(ex.get("cost", 1.0)),
                )
                for ex in item.get("exits", ())
            )
            self._regions[rid] = RegionDef(
                id=rid,
                name=str(item.get("name", rid)),
                world=str(item.get("world", "light")),
                default_screen=int(item.get("default_screen", 0x2C)),
                screens=tuple(int(s) for s in item.get("screens", ())),
                rooms=tuple(int(r) for r in item.get("rooms", ())),
                exits=exits,
            )

        self._locations: dict[str, LocationDef] = {}
        self._locations_by_lower: dict[str, str] = {}
        self._locations_by_region: dict[str, list[LocationDef]] = {}
        for item in loc_raw.get("locations", ()):
            loc = LocationDef(
                name=str(item["name"]),
                region=str(item["region"]),
                screen_id=int(item.get("screen_id", 0x2C)),
                room_id=None if item.get("room_id") is None else int(item["room_id"]),
                check=dict(item.get("check", {})),
                requires=tuple(item.get("requires", ())),
                priority=int(item.get("priority", 5)),
                dungeon=None if item.get("dungeon") is None else str(item["dungeon"]),
            )
            self._locations[loc.name] = loc
            self._locations_by_lower[loc.name.lower()] = loc.name
            self._locations_by_region.setdefault(loc.region, []).append(loc)

    @property
    def regions(self) -> Mapping[str, RegionDef]:
        return self._regions

    @property
    def locations(self) -> Mapping[str, LocationDef]:
        return self._locations

    def region(self, region_id: str) -> RegionDef | None:
        return self._regions.get(region_id)

    def location(self, name: str) -> LocationDef | None:
        canon = self.canonical_location_name(name)
        return self._locations.get(canon)

    def canonical_location_name(self, raw_name: str) -> str:
        """Resolve multiworld suffixes and spoiler aliases to canonical location name."""
        clean = strip_player_suffix(raw_name)
        if clean in self._locations:
            return clean
        low = clean.lower()
        if low in self._locations_by_lower:
            return self._locations_by_lower[low]
        alias = LOCATION_ALIASES.get(low)
        if alias is not None and alias in self._locations:
            return alias
        return clean

    def locations_in_region(self, region_id: str) -> tuple[LocationDef, ...]:
        return tuple(self._locations_by_region.get(region_id, ()))

    def accessible_regions(
        self,
        inv: AlttpRandoInventory,
        *,
        start_region: str | None = None,
        banned_edges: Collection[str] = (),
        extra_flags: Collection[str] = (),
    ) -> frozenset[str]:
        """BFS all regions reachable from ``start_region`` under ``inv``."""
        root = start_region or self.start_region
        if root not in self._regions:
            return frozenset()
        visited: set[str] = {root}
        queue: list[str] = [root]
        while queue:
            cur = queue.pop(0)
            reg = self._regions.get(cur)
            if reg is None:
                continue
            for ex in reg.exits:
                if ex.to_region in visited or ex.edge_key in banned_edges:
                    continue
                if eval_requirement(ex.requires, inv, extra_flags=extra_flags):
                    visited.add(ex.to_region)
                    queue.append(ex.to_region)
        return frozenset(visited)

    def shortest_region_path(
        self,
        from_region: str,
        to_region: str,
        inv: AlttpRandoInventory,
        *,
        banned_edges: Collection[str] = (),
        edge_penalties: Mapping[str, float] | None = None,
        extra_flags: Collection[str] = (),
    ) -> tuple[str, ...] | None:
        """Dijkstra shortest legal region path from ``from_region`` to ``to_region``."""
        if from_region == to_region:
            return (from_region,)
        if from_region not in self._regions or to_region not in self._regions:
            return None
        heap: list[tuple[float, str, tuple[str, ...]]] = [(0.0, from_region, (from_region,))]
        best: dict[str, float] = {from_region: 0.0}
        penalties = edge_penalties or {}
        while heap:
            cost, cur, path = heappop(heap)
            if cur == to_region:
                return path
            if cost > best.get(cur, math.inf):
                continue
            reg = self._regions.get(cur)
            if reg is None:
                continue
            for ex in reg.exits:
                if ex.edge_key in banned_edges:
                    continue
                if not eval_requirement(ex.requires, inv, extra_flags=extra_flags):
                    continue
                ncost = cost + ex.cost + float(penalties.get(ex.edge_key, 0.0))
                if ncost < best.get(ex.to_region, math.inf):
                    best[ex.to_region] = ncost
                    heappush(heap, (ncost, ex.to_region, path + (ex.to_region,)))
        return None

    def region_distance(
        self,
        from_region: str,
        to_region: str,
        inv: AlttpRandoInventory,
        *,
        banned_edges: Collection[str] = (),
        edge_penalties: Mapping[str, float] | None = None,
        extra_flags: Collection[str] = (),
    ) -> float:
        """Return total weighted region cost, or ``math.inf`` if unreachable."""
        path = self.shortest_region_path(
            from_region,
            to_region,
            inv,
            banned_edges=banned_edges,
            edge_penalties=edge_penalties,
            extra_flags=extra_flags,
        )
        if path is None:
            return math.inf
        total = 0.0
        penalties = edge_penalties or {}
        for src, dst in zip(path, path[1:]):
            reg = self._regions[src]
            match = next((e for e in reg.exits if e.to_region == dst), None)
            total += (match.cost if match else 1.0) + float(penalties.get(f"{src}->{dst}", 0.0))
        return total

    def accessible_checks(
        self,
        inv: AlttpRandoInventory,
        collected: Collection[str] = (),
        *,
        start_region: str | None = None,
        banned_edges: Collection[str] = (),
        extra_flags: Collection[str] = (),
    ) -> tuple[str, ...]:
        """Return all currently reachable uncollected check names."""
        roots = {self.start_region}
        if start_region and start_region in self._regions:
            roots.add(start_region)
        reachable_regions: set[str] = set()
        for r in roots:
            reachable_regions.update(
                self.accessible_regions(
                    inv,
                    start_region=r,
                    banned_edges=banned_edges,
                    extra_flags=extra_flags,
                )
            )
        collected_set = set(collected)
        out: list[str] = []
        for name, loc in self._locations.items():
            if name in collected_set:
                continue
            if loc.region not in reachable_regions:
                continue
            if loc.edge_key in banned_edges:
                continue
            if eval_requirement(loc.requires, inv, extra_flags=extra_flags):
                out.append(name)
        return tuple(out)

    def uncollected_reachable_checks(
        self,
        perception: WorldPerception,
        *,
        banned_edges: Collection[str] = (),
        extra_flags: Collection[str] = (),
    ) -> tuple[str, ...]:
        """Convenience wrapper returning reachable uncollected checks from live perception."""
        return self.accessible_checks(
            perception.inventory,
            perception.collected_checks,
            start_region=perception.current_region,
            banned_edges=banned_edges,
            extra_flags=extra_flags,
        )

    def can_beat_ganon(
        self,
        inv: AlttpRandoInventory,
        *,
        goal: str = "ganon",
        crystals_required: int = 7,
    ) -> bool:
        """Check No-Glitches ALTTPR Ganon defeat eligibility."""
        if goal == "pedestal":
            return inv.has("all_pendants")
        if inv.crystal_count < int(crystals_required):
            return False
        if not inv.moon_pearl:
            return False
        if inv.sword < 2:  # Master Sword+ required for Ganon
            return False
        if not (inv.bow and inv.silver_arrows):
            return False
        if not (inv.lamp or inv.fire_rod):
            return False
        if goal != "fast_ganon":
            # Standard Ganon requires GT access (DM + 7 crystals + Moon Pearl).
            if not (inv.gloves >= 1 and inv.lamp):
                return False
        return True


def iter_known_location_names(logic: AlttpLogicIndex | None = None) -> Iterable[str]:
    idx = logic or AlttpLogicIndex()
    return idx.locations.keys()


__all__ = [
    "AlttpLogicIndex",
    "LOCATION_ALIASES",
    "LocationDef",
    "RegionDef",
    "RegionExit",
    "eval_requirement",
    "iter_known_location_names",
    "strip_player_suffix",
]
