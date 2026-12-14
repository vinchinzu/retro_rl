"""Powered Wrecked Ship to the Gravity Suit and out (rows 141-149) as searched legs.

Every room searches from its live snapshot: a guide line through the room, a
goal box and the blocks to open (:mod:`~super_metroid.routes.skills.beam`). The
only fixed things are room geometry. Nothing replays a tape or counts frames, so
a change upstream re-plans a leg instead of desyncing it. The forced waits (doors,
the Chozo statue ride, the suit message and sequence) are read from RAM.
"""

from __future__ import annotations

from super_metroid.ram import SuperMetroidState, read_wram_u16
from super_metroid.routes.controller_common import (
    hold,
    require_room,
    wait_item_box,
    wait_ordinary_room,
)
from super_metroid.routes.kpdr.room_ids import (
    ROOM_BOWLING,
    ROOM_GRAVITY,
    ROOM_HOMING_GEEMER,
    ROOM_PANCAKES,
    ROOM_WEST_OCEAN,
    ROOM_WS_ATTIC,
    ROOM_WS_BASEMENT,
    ROOM_WS_MAIN,
)
from super_metroid.routes.runtime import ControllerSession
from super_metroid.routes.skills.beam import (
    BeamSpec,
    ClearSpec,
    clear_room,
    play_beam,
    play_climb,
)

GRAVITY_MASK = 0x0020
_LEVEL_DATA = 0x10002
# Bomb count and the first two bomb timers: a bomb laid early is a new node.
_BOMB_COUNT = 0x0CD2
_BOMB_WATCH = ((_BOMB_COUNT, 1), (0x0C86, 6), (0x0C88, 6))
_BOMB_X = 0x0B6E  # x of the first bomb (projectile slot 5)
_DOOR_SETTLE = 320


def _blocks(width: int, cells: tuple[tuple[int, int], ...], points: float):
    """``(watch, reward)`` words for blocks that earn ``points`` once opened."""
    words = tuple(_LEVEL_DATA + 2 * (row * width + col) for col, row in cells)
    return (
        tuple((word, 0x1000) for word in words),
        tuple((word, 0x1000, 0, points) for word in words),
    )


def _open_words(width: int, cells: tuple[tuple[int, int], ...]):
    """Goal words: every one of these blocks has become air."""
    watch, _reward = _blocks(width, cells, 0.0)
    return tuple((word, div, 0) for word, div in watch)


def _enter(session: ControllerSession, room: int, label: str) -> None:
    require_room(session, room, label)
    state = session.state
    if state.game_state != 8 or state.door_transition:
        raise RuntimeError(f"{label}: entry must have settled: {state}")
    if state.selected_item:
        hold(session, 1, "Y", reason=f"{label}_item_cancel")


def _through_door(
    session: ControllerSession, spec: BeamSpec, dest: int, label: str
) -> SuperMetroidState:
    play_beam(session, spec, label=label)
    return wait_ordinary_room(session, dest, settle_frames=_DOOR_SETTLE, label=label)


# ------------------------------------------------------- Basement (powered)
_BASEMENT_WIDTH = 80
# The two-block bomb wall in the one-block tunnel, and the hatch cap.
_TUNNEL_WATCH, _TUNNEL_OPEN = _blocks(_BASEMENT_WIDTH, ((66, 12),), 80.0)
_HATCH_WATCH, _HATCH_OPEN = _blocks(_BASEMENT_WIDTH, ((38, 2),), 60.0)

BASEMENT_TUNNEL = BeamSpec(
    room=ROOM_WS_BASEMENT,
    guide=((1240, 139), (1180, 150), (1150, 190), (1120, 200), (1080, 200),
           (1030, 200), (990, 200), (930, 196)),
    chords=("-", "L", "L+B", "L+A", "L+A+B", "D", "X", "L+X", "A", "U"),
    goal_x=(880, 985), goal_y=(150, 215),
    chunk=3, width=200, per_cell=100, tube=56.0, max_frames=600,
    watch=_BOMB_WATCH + _TUNNEL_WATCH,
    # Worth waiting for only beside the wall: lay it on arrival, not later.
    reward=_TUNNEL_OPEN + ((_BOMB_X, 8, 136, 40.0),), smooth=True,
    max_drop=96,  # the footing rule also lets a grounded Samus wait for the fuse
)
BASEMENT_HATCH = BeamSpec(
    room=ROOM_WS_BASEMENT,
    guide=((985, 190), (900, 150), (820, 130), (730, 100), (670, 80), (640, 60), (640, 20)),
    chords=("-", "L", "L+B", "L+A", "L+A+B", "A", "R", "R+A", "U", "U+X", "U+A", "U+A+X",
            "L+X", "L+A+X", "r+L+A+X", "X"),
    goal="door", goal_x=(590, 690), goal_y=(0, 80),
    chunk=3, width=250, per_cell=40, tube=80.0, max_frames=700,
    watch=_HATCH_WATCH, reward=_HATCH_OPEN, smooth=True,
)


def play_basement_to_main(session: ControllerSession) -> SuperMetroidState:
    """Phantoon door to the Main Shaft: bomb the tunnel, jump up through the hatch."""
    label = "gravity_basement"
    _enter(session, ROOM_WS_BASEMENT, label)
    play_beam(session, BASEMENT_TUNNEL, label=f"{label}_tunnel")
    return _through_door(session, BASEMENT_HATCH, ROOM_WS_MAIN, f"{label}_hatch")


# ------------------------------------------------------- Main Shaft (powered)
_SHAFT_WIDTH = 96
# Up the right column, left along a one-block tunnel, up through the left column.
# Wave shots open both columns through the walls before Samus morphs; the tunnel
# has no room to stand and shoot.
_PIT_WATCH, _PIT_OPEN = _blocks(
    _SHAFT_WIDTH,
    ((76, 111), (76, 109), (74, 110), (74, 109), (68, 109), (67, 107), (67, 106)), 60.0,
)
_PIT_EXIT_OPEN = _open_words(_SHAFT_WIDTH, ((68, 109), (67, 107), (67, 106)))
# "D+A" morphs without cutting the jump: the only way into the one-block tunnel.
_PIT_CHORDS = ("-", "L", "R", "A", "L+A", "R+A", "D", "D+A", "D+L+A", "U", "X", "U+X",
               "U+A", "U+A+X", "r+X", "r+R+X", "r+L+X", "L+X", "R+X", "A+X")
# Shoot the pit open, climb into the alcove and morph-jump into the tunnel.
SHAFT_PIT = BeamSpec(
    room=ROOM_WS_MAIN,
    guide=((1148, 1976), (1180, 1900), (1215, 1862), (1225, 1830), (1222, 1795), (1200, 1772),
           (1189, 1753), (1140, 1752)),
    chords=_PIT_CHORDS, goal_x=(1110, 1172), goal_y=(1744, 1763),
    chunk=2, width=260, per_cell=60, tube=64.0, max_frames=600,
    watch=_PIT_WATCH, reward=_PIT_OPEN, goal_words=_PIT_EXIT_OPEN, smooth=True,
)
SHAFT_PIT_OUT = BeamSpec(
    room=ROOM_WS_MAIN,
    guide=((1150, 1752), (1100, 1752), (1096, 1725), (1096, 1690), (1096, 1665)),
    chords=_PIT_CHORDS, goal_x=(1050, 1240), goal_y=(1600, 1690), goal_grounded=True,
    chunk=3, width=200, per_cell=60, tube=56.0, max_frames=400,
    watch=_PIT_WATCH, reward=_PIT_OPEN, smooth=True,
)
_CLIMB_CHORDS = ("-", "L", "R", "A", "L+A", "R+A", "L+B", "R+B", "L+A+B", "R+A+B", "U+X",
                 "U+A+X", "X")
_CLIMB = dict(
    room=ROOM_WS_MAIN, chords=_CLIMB_CHORDS, goal_grounded=True, chunk=3, width=320,
    per_cell=40, tube=80.0, max_frames=900, extra_frames=15, smooth=True,
    max_drop=40, miss_cost=60.0, footing_quota=0.25,
)
SHAFT_LOWER = BeamSpec(
    guide=((1096, 1668), (1096, 1590), (1135, 1590), (1200, 1540), (1232, 1480), (1180, 1436),
           (1100, 1390), (1060, 1310), (1090, 1262), (1130, 1258)),
    goal_x=(1064, 1190), goal_y=(1225, 1268), **_CLIMB,
)
SHAFT_MIDDLE = BeamSpec(
    guide=((1130, 1258), (1190, 1200), (1170, 1135), (1100, 1070), (1052, 1030), (1120, 990),
           (1190, 900), (1221, 830), (1150, 780), (1070, 700), (1070, 640), (1110, 650)),
    goal_x=(1055, 1230), goal_y=(615, 665), **_CLIMB,
)
# A shot-block band across the shaft: in through the one-block hole at its right
# end (col 76), along it, out through the one at its left end (col 67).
_BAND = ((76, 34), (67, 29)) + tuple(
    (col, row) for row in (30, 32) for col in (67, 69, 71, 73, 75)
)
_BARRIER_WATCH, _BARRIER_OPEN = _blocks(_SHAFT_WIDTH, _BAND, 30.0)
_BAND_KW = {
    **_CLIMB, "watch": _BARRIER_WATCH, "reward": _BARRIER_OPEN,
    "chords": _CLIMB_CHORDS + ("L+X", "r+X", "r+L+X"),
}
SHAFT_BARRIER_IN = BeamSpec(
    guide=((1110, 650), (1170, 610), (1224, 590), (1224, 540), (1215, 505)),
    goal_x=(1130, 1232), goal_y=(490, 532), **_BAND_KW,
)
SHAFT_BARRIER_OUT = BeamSpec(
    guide=((1215, 505), (1150, 505), (1082, 500), (1080, 450), (1090, 425), (1140, 410),
           (1190, 385), (1235, 365), (1190, 300), (1140, 283)),
    goal_x=(1064, 1235), goal_y=(250, 292), **_BAND_KW,
)
_ATTIC_HATCH_WATCH, _ATTIC_HATCH_OPEN = _blocks(_SHAFT_WIDTH, ((70, 2),), 60.0)
SHAFT_TOP = BeamSpec(
    guide=((1140, 283), (1160, 220), (1150, 160), (1100, 175), (1080, 150), (1086, 105),
           (1130, 80), (1152, 60), (1152, 20)),
    goal="door", goal_x=(1100, 1215), goal_y=(0, 70),
    **{**_CLIMB, "goal_grounded": False, "watch": _ATTIC_HATCH_WATCH,
       "reward": _ATTIC_HATCH_OPEN},
)


def play_main_to_attic(session: ControllerSession) -> SuperMetroidState:
    """Floor hatch to the Attic hatch: shoot through the pit, then wall-kick up."""
    label = "gravity_shaft"
    _enter(session, ROOM_WS_MAIN, label)
    play_beam(session, SHAFT_PIT, label=f"{label}_pit")
    play_beam(session, SHAFT_PIT_OUT, label=f"{label}_pit_out")
    climb = (SHAFT_LOWER, SHAFT_MIDDLE, SHAFT_BARRIER_IN, SHAFT_BARRIER_OUT, SHAFT_TOP)
    play_climb(session, climb, label=label)
    return wait_ordinary_room(session, ROOM_WS_ATTIC, settle_frames=_DOOR_SETTLE, label=label)


# ------------------------------------------------------- Attic
# The left door is gray until every Kihunter and Atomic is dead; Coverns do not count.
# Reserve: the Red Tower descent downstream asks for five Missiles, and the way back
# there spends two Power Bombs. One Super stays too: the replayed rows back press
# Select a fixed number of times, so an empty weapon slot lands them on the wrong
# item (no Power Bomb in the Kihunter Room).
ATTIC_CLEAR = ClearSpec(
    room=ROOM_WS_ATTIC, targets=(0xEB3F, 0xE9FF), exit_x=0, reserve=(5, 1, 2), keep=(0, 1, 0),
)


def play_attic_to_ocean(session: ControllerSession) -> SuperMetroidState:
    """Clear the Attic in whatever order the search finds best and leave west."""
    label = "gravity_attic"
    _enter(session, ROOM_WS_ATTIC, label)
    clear_room(session, ATTIC_CLEAR, label=label)
    return wait_ordinary_room(session, ROOM_WEST_OCEAN, settle_frames=_DOOR_SETTLE, label=label)


# ------------------------------------------------------- West Ocean
_OCEAN_WIDTH = 128
_OCEAN_WATCH, _OCEAN_OPEN = _blocks(_OCEAN_WIDTH, ((21, 38),), 60.0)
# Down the hillside to the shot block over the one-block shaft at column 21.
OCEAN_HILL = BeamSpec(
    room=ROOM_WEST_OCEAN,
    guide=((2008, 139), (1923, 155), (1863, 50), (1789, 72), (1589, 359), (1568, 443),
           (1454, 380), (1340, 433), (1235, 411), (955, 465), (823, 427), (734, 475),
           (605, 477), (498, 552), (400, 556), (344, 590)),
    chords=("-", "L", "L+B", "L+B+A", "L+A", "A", "R", "R+B", "R+A", "D", "L+X"),
    goal_x=(322, 366), goal_y=(560, 608), goal_grounded=True,
    chunk=4, width=160, per_cell=24, tube=80.0, max_frames=700, smooth=True,
)
# Open the block, drop as a ball, bomb-jump out of the dip and take the door.
OCEAN_TUNNEL = BeamSpec(
    room=ROOM_WEST_OCEAN,
    guide=((344, 590), (344, 645), (368, 660), (440, 662), (456, 648), (540, 646), (650, 662),
           (720, 650), (768, 648)),
    chords=("-", "L", "R", "R+B", "A", "R+A", "R+B+A", "D", "D+A", "U", "X", "L+X", "R+X",
            "l+X", "D+X"),
    goal="door", goal_x=(720, 800), goal_y=(590, 690),
    chunk=3, width=240, per_cell=60, tube=48.0, max_frames=800,
    watch=_BOMB_WATCH + _OCEAN_WATCH, reward=_OCEAN_OPEN, max_drop=400, smooth=True,
)


def play_ocean_to_pancakes(session: ControllerSession) -> SuperMetroidState:
    """West Ocean from the Attic door, under the hill, to Pancakes and Wavers."""
    label = "gravity_ocean"
    _enter(session, ROOM_WEST_OCEAN, label)
    play_beam(session, OCEAN_HILL, label=f"{label}_hill")
    return _through_door(session, OCEAN_TUNNEL, ROOM_PANCAKES, f"{label}_tunnel")


# ------------------------------------------------------- Bowling approach
# "U" because West Ocean may hand over a morphed Samus.
_RIGHT_CHORDS = ("-", "R", "R+B", "R+B+A", "R+A", "A", "L", "U", "R+X", "R+B+X", "r+X", "l+X",
                 "X", "r+R+X", "r+R+B+X")
PANCAKES_DOOR = BeamSpec(
    room=ROOM_PANCAKES,
    guide=((40, 139), (96, 120), (140, 150), (190, 150), (235, 175), (290, 150), (350, 150),
           (420, 139), (500, 139)),
    chords=_RIGHT_CHORDS, goal="door", goal_x=(470, 540), goal_y=(60, 200),
    chunk=4, width=140, per_cell=20, tube=72.0, max_frames=700, smooth=True,
)
GEEMER_DOOR = BeamSpec(
    room=ROOM_HOMING_GEEMER, guide=((40, 139), (120, 139), (248, 139)),
    chords=_RIGHT_CHORDS, goal="door", goal_x=(200, 290), goal_y=(60, 200),
    chunk=4, width=100, per_cell=20, tube=64.0, max_frames=500, smooth=True,
)


def play_pancakes_to_geemer(session: ControllerSession) -> SuperMetroidState:
    label = "gravity_pancakes"
    _enter(session, ROOM_PANCAKES, label)
    return _through_door(session, PANCAKES_DOOR, ROOM_HOMING_GEEMER, label)


def play_geemer_to_bowling(session: ControllerSession) -> SuperMetroidState:
    label = "gravity_geemer"
    _enter(session, ROOM_HOMING_GEEMER, label)
    return _through_door(session, GEEMER_DOOR, ROOM_BOWLING, label)


# ------------------------------------------------------- Bowling Alley
# Samus's movement handler while the Chozo statue carries her.
_STATE_HANDLER, _HANDLER_NORMAL, _HANDLER_CARRIED = 0x0A42, 0xE695, 0xE713
# The floor is all spikes: three hits, each followed by a run along them while
# Samus is still invulnerable, then a jump into the next. The timer has to tell
# paths apart, and a hit has to rank cheaply, or the search dies at the first
# spikes. The budget stops a fourth hit; the rows after the suit need that energy.
_INVULNERABLE = 0x18A8
BOWLING_GRAB = BeamSpec(
    room=ROOM_BOWLING,
    guide=((40, 395), (83, 373), (160, 430), (297, 443), (394, 330), (518, 373), (594, 443),
           (689, 443), (782, 320), (955, 440), (1047, 443), (1116, 330), (1190, 362)),
    chords=("-", "R", "R+B", "R+B+A", "R+A", "A", "L", "L+A", "D", "D+A", "D+R", "D+R+A",
            "D+L", "U"),
    goal_x=(1140, 1245), goal_y=(300, 400),
    goal_words=((_STATE_HANDLER, 1, _HANDLER_CARRIED),),
    chunk=3, width=240, per_cell=40, tube=96.0, max_frames=900, smooth=True,
    watch=((_INVULNERABLE, 16),), energy_weight=4.0, max_damage=90,
)
BOWLING_EXIT = BeamSpec(
    room=ROOM_BOWLING, guide=((308, 640), (302, 690), (302, 650), (280, 642), (250, 642)),
    chords=("-", "L", "L+B", "L+A", "L+B+A", "A", "R", "R+A", "U", "U+A", "X", "L+X"),
    goal="door", goal_x=(220, 300), goal_y=(600, 700),
    chunk=3, width=200, per_cell=50, tube=72.0, max_frames=500, smooth=True,
)


def play_bowling_to_gravity(session: ControllerSession) -> SuperMetroidState:
    """Jump into the statue's hand, ride it down (forced), then take the door."""
    label = "gravity_bowling"
    _enter(session, ROOM_BOWLING, label)
    play_beam(session, BOWLING_GRAB, label=f"{label}_grab")
    grabbed = session.frame
    for _ in range(2_600):
        if read_wram_u16(session.env, _STATE_HANDLER) != _HANDLER_CARRIED:
            break
        hold(session, 1, reason=f"{label}_ride")
    else:
        raise TimeoutError(f"{label}: the statue never let go: {session.state}")
    print(f"[{label}] forced wait: statue ride {session.frame - grabbed}f", flush=True)
    return _through_door(session, BOWLING_EXIT, ROOM_GRAVITY, f"{label}_exit")


# ------------------------------------------------------- Gravity Suit
GRAVITY_PICKUP = BeamSpec(
    room=ROOM_GRAVITY, guide=((216, 132), (170, 139), (140, 120), (127, 135)), goal="item",
    goal_items=GRAVITY_MASK, goal_x=(0, 255), goal_y=(0, 255),
    chords=("-", "L", "L+B", "L+A", "L+B+A", "A", "R", "R+A", "X", "L+X", "D", "D+L"),
    chunk=3, width=200, per_cell=30, tube=80.0, max_frames=500, smooth=True,
)


def play_gravity_collect(session: ControllerSession) -> SuperMetroidState:
    """Take the Gravity Suit and return once Samus is hers to move again."""
    label = "gravity_suit"
    _enter(session, ROOM_GRAVITY, label)
    play_beam(session, GRAVITY_PICKUP, label=label)
    picked = session.frame
    closed = wait_item_box(session, label=label)
    print(f"[{label}] forced waits: message box {closed - picked}f, "
          f"suit sequence {session.frame - closed}f", flush=True)
    return session.state


GRAVITY_DOOR = BeamSpec(
    room=ROOM_GRAVITY, guide=((120, 136), (80, 139), (0, 139)), goal="door",
    goal_x=(0, 80), goal_y=(60, 200),
    chords=("-", "L", "L+B", "L+A", "L+B+A", "A", "R", "X", "L+X", "U"),
    chunk=3, width=100, per_cell=20, tube=64.0, max_frames=400, smooth=True,
)


def play_gravity_to_ocean(session: ControllerSession) -> SuperMetroidState:
    """Leave the suit room west into West Ocean."""
    label = "gravity_exit"
    _enter(session, ROOM_GRAVITY, label)
    return _through_door(session, GRAVITY_DOOR, ROOM_WEST_OCEAN, label)


__all__ = [
    "play_attic_to_ocean",
    "play_basement_to_main",
    "play_bowling_to_gravity",
    "play_geemer_to_bowling",
    "play_gravity_collect",
    "play_gravity_to_ocean",
    "play_main_to_attic",
    "play_ocean_to_pancakes",
    "play_pancakes_to_geemer",
]
