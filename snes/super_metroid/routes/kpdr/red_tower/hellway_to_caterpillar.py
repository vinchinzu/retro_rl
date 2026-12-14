"""Hellway → Caterpillar reactive return (K5 hop 13).

The movement cadence comes from the human ``speed_to_wave_ice_moat`` tape
hop 29, but is intentionally state-reactive instead of replaying its fragile
1,370-frame open-loop body.  Hold right/run/beam and pulse jump through the
enemy platforms; once the right door seat is reached, land and use the shared
door-exit primitive.
"""

from __future__ import annotations

from dataclasses import replace

from super_metroid.ram import SuperMetroidState
from super_metroid.routes.controller_common import (
    ensure_beam_ready,
    hold,
    play_run_shoot_exit,
    require_room,
    select_weapon,
    unmorph,
    wait_ordinary_room,
)
from super_metroid.routes.kpdr.rooms import ROOM_RED_TOWER
from super_metroid.routes.runtime import ControllerSession
from super_metroid.routes.skills.beam import BeamSpec, play_beam

ROOM_HELLWAY = 0xA2F7
ROOM_CATERPILLAR = 0xA322

_DOOR_SEAT_X = 690
_DOOR_SEAT_X_MAX = 800
_TRAVERSE_BUDGET = 2200
_JUMP_PERIOD = 36
_JUMP_HOLD = 24


def _in_right_door_band(x: int) -> bool:
    """True ordinary Hellway right-door band, not a Red Tower slot underflow."""
    return _DOOR_SEAT_X < int(x) < _DOOR_SEAT_X_MAX


def play_hellway_to_caterpillar(session: ControllerSession) -> SuperMetroidState:
    """Cross Hellway right and settle in Caterpillar from the natural K5 pin.

    Public policy: jump the platforms (ceiling-spike d-boosts are optional).
    Do not fall into the floor Samus Eaters.
    https://wiki.supermetroid.run/Hellway

    Dual pins: product tape leave ~(42,153) p29 **2218f** ×2; Ice-climb
    ordinary left-door ~(39,139) p11 **2110f** ×2. Zero-settle the Ice
    pin — idle drops the airborne seat into a plant.
    """
    require_room(session, ROOM_HELLWAY, "hellway_to_caterpillar")

    for frame in range(_TRAVERSE_BUDGET):
        state = session.state
        if int(state.room_id) != ROOM_HELLWAY:
            break
        x = int(state.samus_x)
        if x > 20000:
            # Door-slot fire: room_id flipped, Samus still in the Red Tower
            # slot. RIGHT underflows x to 65522 (>690) and a plant eats the hop.
            hold(session, 1, "RIGHT", reason="hellway_to_caterpillar_door_remap")
            continue
        if _in_right_door_band(x):
            # Human tape reaches this door airborne. Landing makes beam volleys
            # and the crossing deterministic across the two natural dual pins.
            hold(session, 80, reason="hellway_to_caterpillar_door_land")
            return play_run_shoot_exit(
                session,
                from_room=ROOM_HELLWAY,
                to_room=ROOM_CATERPILLAR,
                direction="RIGHT",
                label="hellway_to_caterpillar",
                run_frames=0,
                shoot_frames=24,
                spin_frames=16,
                hold_frames=240,
                settle_frames=200,
            )

        buttons = ["RIGHT", "B", "X"]
        if frame % _JUMP_PERIOD < _JUMP_HOLD:
            buttons.append("A")
        hold(session, 1, *buttons, reason="hellway_to_caterpillar_traverse")

    raise TimeoutError(f"hellway_to_caterpillar: traverse timeout: {session.state}")


# Right door cap, block (6, 46) of the 48-wide room: gone once it has been shot.
_EAST_DOOR_WORD = 0x10002 + 2 * (6 * 48 + 46)
_HELLWAY_EAST = BeamSpec(
    room=ROOM_HELLWAY, guide=((40, 139), (200, 139), (340, 139), (480, 139), (620, 139), (720, 139), (790, 139)),
    chords=("R+B", "R+B+A", "R+A", "R", "R+B+X", "R+X", "R+B+A+X", "X", "A", "-"),
    goal="door", goal_x=(690, 800), goal_y=(60, 230), chunk=3, width=200, per_cell=30, tube=96.0,
    max_frames=900, watch=((_EAST_DOOR_WORD, 0x1000),), reward=((_EAST_DOOR_WORD, 0x1000, 0, 60.0),),
    smooth=True,
)


def play_hellway_east_search(session: ControllerSession) -> SuperMetroidState:
    """Cross Hellway east to the Caterpillar Room by beam search from the live entry."""
    label = "hellway_east_search"
    require_room(session, ROOM_HELLWAY, label)
    unmorph(session)
    if int(session.state.selected_item) != 0:
        select_weapon(session, 0)
    play_beam(session, _HELLWAY_EAST, label=label)
    return wait_ordinary_room(session, ROOM_CATERPILLAR, settle_frames=280, label=label)


# Turn into a left-facing spin before a ceiling collision. RIGHT + jump
# during knockback sends Samus forward. The door-cap reward keeps the exit shot.
_HELLWAY_EAST_BOOST = replace(
    _HELLWAY_EAST,
    guide=((39, 127), (119, 40), (260, 125), (420, 47), (565, 123), (715, 139), (754, 139)),
    chords=(
        "R+B", "R+B+A", "L+A", "L", "A", "R+A", "R", "R+B+X",
        "R+B+A+X", "L+A+X", "X", "R+l", "R+r", "-",
    ),
    goal_y=(138, 141),
    goal_grounded=True,
    width=140,
    per_cell=20,
    energy_weight=0.25,
    speed_weight=2.0,
    tube=110,
    max_frames=400,
    chunk=4,
    watch=(*_HELLWAY_EAST.watch, (0x18A8, 8), (0x18AA, 1)),
)


def play_hellway_east_boost(session: ControllerSession) -> SuperMetroidState:
    """Use the ceiling spikes for forward boosts and settle in Caterpillar."""
    label = "hellway_east_boost"
    require_room(session, ROOM_HELLWAY, label)
    ensure_beam_ready(session, label=label)
    play_beam(session, _HELLWAY_EAST_BOOST, label=label)
    return wait_ordinary_room(session, ROOM_CATERPILLAR, settle_frames=280, label=label)


_HELLWAY_WEST_GUIDE = (
    (728, 153), (620, 139), (480, 139), (340, 139), (200, 139), (50, 139),
)
_HELLWAY_WEST_CHORDS = (
    "L+B", "L+B+A", "L+A", "L", "R+B", "A", "U", "L+X", "L+B+X", "-",
)


def play_hellway_to_red_tower_search(session: ControllerSession) -> SuperMetroidState:
    """Cross Hellway west to Red Tower (0xA253) via live beam search (r155)."""
    label = "hellway_to_red_tower_search"
    require_room(session, ROOM_HELLWAY, label)
    unmorph(session)
    if int(session.state.selected_item) != 0:
        select_weapon(session, 0)
    play_beam(session, BeamSpec(
        room=ROOM_HELLWAY, guide=_HELLWAY_WEST_GUIDE, chords=_HELLWAY_WEST_CHORDS,
        goal="region", goal_x=(28, 80), goal_y=(120, 155), goal_grounded=True,
        chunk=4, width=100, per_cell=16, tube=64.0, max_frames=450,
    ), label=label)
    for frame in range(180):
        if int(session.state.room_id) == ROOM_RED_TOWER:
            break
        phase = frame % 16
        if phase < 4:
            hold(session, 1, "LEFT", "X", reason=f"{label}_door_shot")
        elif phase < 12:
            hold(session, 1, "LEFT", "B", reason=f"{label}_door_push")
        else:
            hold(session, 1, "LEFT", "B", "A", reason=f"{label}_door_spin")
    else:
        raise TimeoutError(f"{label}: Red Tower door missed: {session.state}")
    return wait_ordinary_room(session, ROOM_RED_TOWER, settle_frames=280, label=label)


__all__ = [
    "ROOM_CATERPILLAR",
    "ROOM_HELLWAY",
    "_in_right_door_band",
    "play_hellway_east_boost",
    "play_hellway_east_search",
    "play_hellway_to_caterpillar",
    "play_hellway_to_red_tower_search",
]
