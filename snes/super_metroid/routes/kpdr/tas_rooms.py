"""KPDR rooms that follow the 100% movie's room traces from the live entry.

The 4010M movie carries this route's items through the Warehouse, Hi-Jump and
Speed rooms (Morph, Bombs and Charge, then Varia, Hi-Jump and Speed), so
:mod:`super_metroid.routes.skills.tas_follow` can track its inputs and adapt
them to the entry we actually have. A leg falls back to the older controller
when the search loses the movie, so a new arrival cannot stop a build.

Slices come from ``scripts/export/tas_room_refs.py`` (see each leg's folder).
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any

from super_metroid.paths import TAS_SLICE_DIR
from super_metroid.routes.runtime import ControllerSession

_FINISH_CHORDS = (
    "-", "L", "R", "L+B", "R+B", "A", "L+A", "R+A", "L+B+A", "R+B+A", "U", "D",
    "L+B+l", "R+B+r", "X", "L+B+X", "R+B+X",
)


@dataclass(frozen=True)
class TasLeg:
    """One room: the slice to follow, where it leads, and what to do if lost."""

    slices: str  # folder under ``tas/slices``
    room: int
    dest: int
    fallback: tuple[str, str]  # (module, function) of the older controller
    max_frames: int = 900
    # Follow to this trace state, then search plain chords to the door: for a
    # stretch where the movie waits on an enemy that our run has elsewhere.
    chords_after: int | None = None
    width: int = 300
    per_cell: int = 24


def finish_spec(ref: Any, start: int):
    """A chord leg along the movie's own line from trace state ``start`` to its door."""
    from super_metroid.routes.skills.beam import BeamSpec

    line = [ref.states[i] for i in range(start, len(ref.states), 6)] + [ref.states[-1]]
    end = ref.states[-1]
    return BeamSpec(
        room=ref.room, guide=tuple((int(s.x), int(s.y)) for s in line), chords=_FINISH_CHORDS,
        goal="door", goal_x=(int(end.x) - 40, int(end.x) + 40),
        goal_y=(int(end.y) - 40, int(end.y) + 40), chunk=3, width=300, max_frames=700,
        energy_weight=4.0,
    )


def leg_steps(ref: Any, leg: TasLeg) -> tuple:
    from super_metroid.routes.skills.tas_follow import Finish, Follow

    search = dict(width=leg.width, per_cell=leg.per_cell, max_frames=leg.max_frames)
    if leg.chords_after is None:
        return (Follow(**search),)
    return (
        Follow(goal=leg.chords_after, **search),
        Finish((finish_spec(ref, leg.chords_after),), seeds=4, kept=3),
    )


def play_tas_leg(session: ControllerSession, leg: TasLeg, label: str) -> object:
    """Follow the movie through ``leg.room``; the older controller if it is lost."""
    from super_metroid.routes.skills.tas_follow import TasRoom, play_tas_room

    if session.state.room_id != leg.room:
        raise RuntimeError(f"{label} requires room 0x{leg.room:04X}, in 0x{session.state.room_id:04X}")
    ref = TasRoom.load(leg.room, TAS_SLICE_DIR / leg.slices)
    try:
        return play_tas_room(session, ref, leg_steps(ref, leg), dest=leg.dest, label=label)
    except TimeoutError as error:
        module, func = leg.fallback
        print(f"[{label}] {error}; falling back to {func}", flush=True)
        return getattr(importlib.import_module(module), func)(session)


_FROM_KRAID = "super_metroid.routes.kpdr.kraid.from_kraid"

EYE_TO_BABY = TasLeg(
    "warehouse_out_4010M", 0xA56B, 0xA521, (_FROM_KRAID, "play_eye_to_baby_return"),
)
BABY_RETURN = TasLeg(
    "warehouse_out_4010M", 0xA521, 0xA4DA, (_FROM_KRAID, "play_baby_kraid_return_clean"),
    max_frames=1200,
)
KIHUNTER_RETURN = TasLeg(
    "warehouse_out_4010M", 0xA4DA, 0xA471, (_FROM_KRAID, "play_kihunter_return_clean"),
)
ZEELA_TO_ETANK = TasLeg(
    "warehouse_out_4010M", 0xA471, 0xA4B1, (_FROM_KRAID, "play_zeela_to_etank_clean"),
    chords_after=60,
)


def play_eye_to_baby_tas(session: ControllerSession) -> object:
    return play_tas_leg(session, EYE_TO_BABY, "eye_to_baby_tas")


def play_baby_kraid_return_tas(session: ControllerSession) -> object:
    """Baby Kraid Room westbound: the movie's shots open the gray door."""
    return play_tas_leg(session, BABY_RETURN, "baby_kraid_return_tas")


def play_kihunter_return_tas(session: ControllerSession) -> object:
    return play_tas_leg(session, KIHUNTER_RETURN, "kihunter_return_tas")


def play_zeela_to_etank_tas(session: ControllerSession) -> object:
    return play_tas_leg(session, ZEELA_TO_ETANK, "zeela_to_etank_tas")
