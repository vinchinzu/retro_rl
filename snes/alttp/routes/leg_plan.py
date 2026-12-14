"""ADR-0010 ordered room/overworld-screen route leg plan for ALttP.

Schema: ``("alttp_route_plan", 1)``. Each leg describes one indoor room or
overworld screen crossing with entry/exit loadouts, guide waypoints, and
reference frame bounds.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Mapping

from alttp.ram import AlttpInventory, AlttpSnapshot

SCHEMA_KIND = "alttp_route_plan"
SCHEMA_VERSION = 1

_SNAPSHOT_ALIASES: dict[str, str] = {
    "sword": "sword_level",
    "sword_level": "sword_level",
    "lamp": "lamp_level",
    "lamp_level": "lamp_level",
    "keys": "num_keys",
    "num_keys": "num_keys",
    "hp": "hp",
    "max_hp": "max_hp",
    "follower": "follower",
}

_INVENTORY_ALIASES: dict[str, str] = {
    "sword": "sword",
    "sword_level": "sword",
    "lamp": "lamp",
    "lamp_level": "lamp",
    "keys": "keys",
    "num_keys": "keys",
    "hp": "hp",
    "max_hp": "max_hp",
    "bow": "bow",
    "boomerang": "boomerang",
    "hookshot": "hookshot",
    "bombs": "bombs",
    "powder": "powder",
    "fire_rod": "fire_rod",
    "ice_rod": "ice_rod",
    "bombos": "bombos",
    "ether": "ether",
    "quake": "quake",
    "hammer": "hammer",
    "flute": "flute",
    "net": "net",
    "book": "book",
    "somaria": "somaria",
    "byrna": "byrna",
    "cape": "cape",
    "mirror": "mirror",
    "gloves": "gloves",
    "boots": "boots",
    "flippers": "flippers",
    "pearl": "pearl",
    "shield": "shield",
    "armor": "armor",
    "bottle_1": "bottle_1",
    "bottle_2": "bottle_2",
    "bottle_3": "bottle_3",
    "bottle_4": "bottle_4",
    "rupees": "rupees",
    "compass": "compass",
    "big_key": "big_key",
    "dungeon_map": "dungeon_map",
    "heart_pieces": "heart_pieces",
    "magic": "magic",
    "pendants": "pendants",
    "arrows": "arrows",
    "ability": "ability",
    "crystals": "crystals",
}

_MASK_FIELDS: dict[str, str] = {
    "big_key_mask": "big_key",
    "pendants_mask": "pendants",
    "crystals_mask": "crystals",
    "compass_mask": "compass",
    "dungeon_map_mask": "dungeon_map",
    "ability_mask": "ability",
}

_MIN_FIELDS: dict[str, str] = {
    "min_hp": "hp",
    "min_keys": "keys",
    "min_rupees": "rupees",
    "min_bombs": "bombs",
    "min_arrows": "arrows",
}


def _parse_int(value: Any) -> int:
    if isinstance(value, str):
        return int(value, 0)
    return int(value)


def _parse_opt_int(value: Any) -> int | None:
    if value is None:
        return None
    return _parse_int(value)


@dataclass(frozen=True)
class RouteLeg:
    """One ordered room or overworld-screen crossing in an ALttP route plan."""

    leg_index: int
    from_indoors: bool
    from_room: int | None
    from_screen: int | None
    to_indoors: bool
    to_room: int | None
    to_screen: int | None
    from_name: str
    split_id: str
    reference_frames: tuple[int, int] = (0, 0)
    guide: tuple[tuple[int, int], ...] = ()
    loadout_on_entry: dict[str, Any] = field(default_factory=dict)
    loadout_on_exit: dict[str, Any] = field(default_factory=dict)

    @property
    def origin(self) -> tuple[bool, int | None, int | None]:
        return (self.from_indoors, self.from_room, self.from_screen)

    @property
    def destination(self) -> tuple[bool, int | None, int | None]:
        return (self.to_indoors, self.to_room, self.to_screen)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RouteLeg:
        ref = data.get("reference_frames", (0, 0))
        if len(ref) != 2:
            raise ValueError(f"leg {data.get('leg_index')}: reference_frames must have 2 ints")
        guide_raw = data.get("guide", ())
        guide = tuple((int(pt[0]), int(pt[1])) for pt in guide_raw)
        return cls(
            leg_index=int(data["leg_index"]),
            from_indoors=bool(data["from_indoors"]),
            from_room=_parse_opt_int(data.get("from_room")),
            from_screen=_parse_opt_int(data.get("from_screen")),
            to_indoors=bool(data["to_indoors"]),
            to_room=_parse_opt_int(data.get("to_room")),
            to_screen=_parse_opt_int(data.get("to_screen")),
            from_name=str(data["from_name"]),
            split_id=str(data["split_id"]),
            reference_frames=(int(ref[0]), int(ref[1])),
            guide=guide,
            loadout_on_entry=dict(data.get("loadout_on_entry", {})),
            loadout_on_exit=dict(data.get("loadout_on_exit", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "leg_index": self.leg_index,
            "from_indoors": self.from_indoors,
            "from_room": self.from_room,
            "from_screen": self.from_screen,
            "to_indoors": self.to_indoors,
            "to_room": self.to_room,
            "to_screen": self.to_screen,
            "from_name": self.from_name,
            "split_id": self.split_id,
            "reference_frames": [self.reference_frames[0], self.reference_frames[1]],
            "guide": [[x, y] for x, y in self.guide],
            "loadout_on_entry": dict(self.loadout_on_entry),
            "loadout_on_exit": dict(self.loadout_on_exit),
        }


@dataclass(frozen=True)
class LegPlan:
    """Versioned ALttP route plan (ADR-0010, schema ``alttp_route_plan`` v1)."""

    route_id: str
    legs: tuple[RouteLeg, ...]
    schema_kind: str = SCHEMA_KIND
    schema_version: int = SCHEMA_VERSION
    source: dict[str, Any] = field(default_factory=dict)
    final_loadout: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LegPlan:
        kind = str(data.get("schema_kind", ""))
        version = int(data.get("schema_version", 0))
        if (kind, version) != (SCHEMA_KIND, SCHEMA_VERSION):
            raise ValueError(
                f"unsupported ALttP leg plan schema ({kind!r}, {version}); "
                f"expected ({SCHEMA_KIND!r}, {SCHEMA_VERSION})"
            )
        legs = tuple(RouteLeg.from_dict(item) for item in data.get("legs", ()))
        plan = cls(
            route_id=str(data["route_id"]),
            legs=legs,
            schema_kind=kind,
            schema_version=version,
            source=dict(data.get("source", {})),
            final_loadout=dict(data.get("final_loadout", {})),
        )
        plan.require_valid()
        return plan

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_kind": self.schema_kind,
            "schema_version": self.schema_version,
            "route_id": self.route_id,
            "source": dict(self.source),
            "legs": [leg.to_dict() for leg in self.legs],
            "final_loadout": dict(self.final_loadout),
        }

    @classmethod
    def load(cls, path: str | Path) -> LegPlan:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)

    def save(self, path: str | Path) -> Path:
        self.require_valid()
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return output

    def validate(self) -> list[str]:
        """Return validation failure messages (empty list when valid)."""
        errors: list[str] = []
        if (self.schema_kind, self.schema_version) != (SCHEMA_KIND, SCHEMA_VERSION):
            errors.append(
                f"invalid schema ({self.schema_kind!r}, {self.schema_version})"
            )
        if not self.legs:
            errors.append("leg plan needs at least one leg")
            return errors

        seen_splits: set[str] = set()
        for idx, leg in enumerate(self.legs):
            if leg.leg_index != idx:
                errors.append(f"leg {idx}: leg_index={leg.leg_index}, expected {idx}")
            if leg.split_id in seen_splits:
                errors.append(f"leg {idx}: duplicate split_id {leg.split_id!r}")
            seen_splits.add(leg.split_id)

            if leg.from_indoors and leg.from_room is None:
                errors.append(f"leg {idx}: from_indoors=True requires from_room")
            if not leg.from_indoors and leg.from_screen is None:
                errors.append(f"leg {idx}: from_indoors=False requires from_screen")
            if leg.to_indoors and leg.to_room is None:
                errors.append(f"leg {idx}: to_indoors=True requires to_room")
            if not leg.to_indoors and leg.to_screen is None:
                errors.append(f"leg {idx}: to_indoors=False requires to_screen")

            start_f, end_f = leg.reference_frames
            if start_f < 0 or end_f < start_f:
                errors.append(
                    f"leg {idx}: invalid reference_frames ({start_f}, {end_f})"
                )

            if idx + 1 < len(self.legs):
                nxt = self.legs[idx + 1]
                if leg.to_indoors != nxt.from_indoors:
                    errors.append(
                        f"discontinuity at leg {idx}->{idx + 1}: "
                        f"to_indoors={leg.to_indoors} != from_indoors={nxt.from_indoors}"
                    )
                elif leg.to_indoors and leg.to_room != nxt.from_room:
                    errors.append(
                        f"discontinuity at leg {idx}->{idx + 1}: "
                        f"to_room={leg.to_room!r} != from_room={nxt.from_room!r}"
                    )
                elif not leg.to_indoors and leg.to_screen != nxt.from_screen:
                    errors.append(
                        f"discontinuity at leg {idx}->{idx + 1}: "
                        f"to_screen={leg.to_screen!r} != from_screen={nxt.from_screen!r}"
                    )
                if end_f > 0 and nxt.reference_frames[0] > 0 and end_f > nxt.reference_frames[0]:
                    errors.append(
                        f"leg {idx}->{idx + 1}: overlapping reference_frames "
                        f"{leg.reference_frames} vs {nxt.reference_frames}"
                    )
        return errors

    def require_valid(self) -> None:
        errors = self.validate()
        if errors:
            raise ValueError(f"{self.route_id}: " + "; ".join(errors))


def _read_attr(
    snap_or_inv: AlttpSnapshot | AlttpInventory,
    canonical: str,
) -> tuple[bool, int]:
    if isinstance(snap_or_inv, AlttpInventory):
        attr = _INVENTORY_ALIASES.get(canonical)
        if attr is None or not hasattr(snap_or_inv, attr):
            return False, 0
        return True, int(getattr(snap_or_inv, attr))
    attr = _SNAPSHOT_ALIASES.get(canonical)
    if attr is None or not hasattr(snap_or_inv, attr):
        return False, 0
    return True, int(getattr(snap_or_inv, attr))


def check_loadout(
    expected: Mapping[str, Any],
    snap_or_inv: AlttpSnapshot | AlttpInventory,
) -> list[str]:
    """Validate an ALttP loadout expectation against a snapshot or inventory.

    Returns a list of mismatch descriptions (empty list means all checks pass).
    Supports exact integer fields (``sword``, ``lamp``, ``keys``, ``bow``, ...),
    bitmask fields (``big_key_mask``, ``pendants_mask``, ``crystals_mask``,
    ``compass_mask``, ``dungeon_map_mask``, ``ability_mask``), and minimum
    thresholds (``min_hp``, ``min_keys``, ``min_rupees``, ``min_bombs``,
    ``min_arrows``).
    """
    failures: list[str] = []
    for key, raw_want in expected.items():
        want = _parse_int(raw_want)
        if key in _MASK_FIELDS:
            target = _MASK_FIELDS[key]
            ok, got = _read_attr(snap_or_inv, target)
            if not ok:
                failures.append(f"{key}: unavailable on {type(snap_or_inv).__name__}")
            elif (got & want) != want:
                failures.append(f"{key}=0x{got:X}, missing bits 0x{want:X}")
            continue
        if key in _MIN_FIELDS:
            target = _MIN_FIELDS[key]
            ok, got = _read_attr(snap_or_inv, target)
            if not ok:
                failures.append(f"{key}: unavailable on {type(snap_or_inv).__name__}")
            elif got < want:
                failures.append(f"{target}={got}, expected >= {want}")
            continue
        ok, got = _read_attr(snap_or_inv, key)
        if not ok:
            failures.append(f"{key}: unavailable on {type(snap_or_inv).__name__}")
        elif got != want:
            failures.append(f"{key}={got}, expected {want}")
    return failures


__all__ = [
    "LegPlan",
    "RouteLeg",
    "SCHEMA_KIND",
    "SCHEMA_VERSION",
    "check_loadout",
]
