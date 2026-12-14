"""Candidate ship-roster cache parser for shipyard snapshots.

This is intentionally separate from ``uwnh_state.py`` because the layout is
useful for reverse-engineering, but not fully promoted as a canonical RAM
schema yet.
"""

from __future__ import annotations

from dataclasses import dataclass


SLOT_LAYOUTS = (
    # Hermes II is already present in the first observed shipyard roster slot.
    {"name_start": 0x6BD7, "name_size": 18, "stats_start": 0x6BE9, "stats_size": 7},
    # The second slot is empty before purchase and becomes "NZ" afterward.
    {"name_start": 0x6BF0, "name_size": 18, "stats_start": 0x6C02, "stats_size": 8},
)


@dataclass(slots=True)
class ShipRosterSlotCandidate:
    slot_index: int
    start: int
    raw_name: bytes
    raw_stats: bytes
    name: str
    type_id_candidate: int
    durability_candidate: int
    crew_candidate: int
    guns_candidate: int
    cargo_candidate: int

    @property
    def present(self) -> bool:
        return bool(self.name) and self.type_id_candidate not in (0x00, 0xFF)


def decode_ship_name(raw: bytes) -> str:
    """Decode the shipyard roster's in-RAM name markup into plain text.

    The observed roster strings use ``0x1B`` control sequences before some
    letters. For the current reverse-engineering pass, dropping those two-byte
    sequences recovers readable names such as ``Hermes II`` and ``NZ``.
    """

    chars: list[str] = []
    index = 0
    while index < len(raw):
        byte = raw[index]
        if byte == 0x1B and index + 1 < len(raw):
            index += 2
            continue
        if byte == 0x00:
            index += 1
            continue
        if 32 <= byte < 127:
            chars.append(chr(byte))
        index += 1
    return "".join(chars).strip()


def _parse_stat_blob(raw_stats: bytes) -> tuple[int, int, int, int, int]:
    if len(raw_stats) >= 8:
        return (
            raw_stats[0],
            raw_stats[1],
            int.from_bytes(raw_stats[2:4], "big"),
            int.from_bytes(raw_stats[4:6], "big"),
            int.from_bytes(raw_stats[6:8], "big"),
        )
    padded = raw_stats.ljust(7, b"\x00")
    return (
        padded[0],
        padded[1],
        padded[2],
        padded[3],
        int.from_bytes(padded[4:6], "big"),
    )


def parse_ship_roster_candidates(ram: bytes, max_slots: int | None = None) -> list[ShipRosterSlotCandidate]:
    """Parse the candidate ship-roster cache from a raw RAM block."""

    slots: list[ShipRosterSlotCandidate] = []
    layouts = SLOT_LAYOUTS if max_slots is None else SLOT_LAYOUTS[:max_slots]
    for slot_index, layout in enumerate(layouts):
        start = layout["name_start"]
        raw_name = ram[start : start + layout["name_size"]]
        stats_start = layout["stats_start"]
        raw_stats = ram[stats_start : stats_start + layout["stats_size"]]
        type_id, durability, crew, guns, cargo = _parse_stat_blob(raw_stats)
        slots.append(
            ShipRosterSlotCandidate(
                slot_index=slot_index,
                start=start,
                raw_name=raw_name,
                raw_stats=raw_stats,
                name=decode_ship_name(raw_name),
                type_id_candidate=type_id,
                durability_candidate=durability,
                crew_candidate=crew,
                guns_candidate=guns,
                cargo_candidate=cargo,
            )
        )
    return slots
