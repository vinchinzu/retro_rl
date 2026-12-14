"""Main Street (row 200) as a searched climb: from the tube elevator floor to Mt. Everest.

Replaces the human tape slice. Gravity Suit and Hi-Jump are on, so the water
costs nothing; each leg is a beam climb between two seats
(:mod:`~super_metroid.routes.skills.beam`) with falls dropped and wasted jumps
charged. Only room geometry is fixed here. Nothing writes RAM.
"""

from __future__ import annotations

from super_metroid.ram import SuperMetroidState
from super_metroid.routes.controller_common import hold, require_room, wait_ordinary_room
from super_metroid.routes.runtime import ControllerSession
from super_metroid.routes.skills.beam import BeamSpec, play_climb

ROOM_MAIN_STREET = 0xCFC9
ROOM_EVEREST = 0xD0B9
_CHORDS = ("-", "L", "R", "A", "L+A", "R+A", "L+B", "R+B", "L+A+B", "R+A+B", "U+X", "U+A+X", "X")
_CLIMB = dict(
    room=ROOM_MAIN_STREET, chords=_CHORDS, goal_grounded=True, chunk=3, width=300, per_cell=40, tube=90.0,
    max_frames=900, extra_frames=15, smooth=True, max_drop=48, miss_cost=60.0, footing_quota=0.25,
    energy_weight=8.0,
)
# Seats (where each leg lands) come from the grounded frames of the human climb.
MAIN_STREET_CLIMB = (
    BeamSpec(
        guide=((395, 1979), (320, 1915), (230, 1890), (190, 1825), (185, 1735), (240, 1640), (270, 1560),
               (255, 1499)),
        goal_x=(140, 300), goal_y=(1480, 1560), **_CLIMB,
    ),
    BeamSpec(
        guide=((255, 1499), (200, 1440), (150, 1380), (105, 1295), (150, 1240), (200, 1190), (250, 1130),
               (254, 1115)),
        goal_x=(170, 300), goal_y=(1095, 1130), **_CLIMB,
    ),
    BeamSpec(
        guide=((254, 1115), (250, 1040), (215, 955), (140, 920), (80, 854), (130, 790), (195, 740),
               (210, 700), (219, 651)),
        goal_x=(160, 260), goal_y=(620, 665), **_CLIMB,
    ),
    BeamSpec(
        guide=((219, 651), (185, 580), (130, 560), (150, 480), (210, 430), (265, 427)),
        goal_x=(190, 310), goal_y=(400, 450), **_CLIMB,
    ),
    BeamSpec(
        guide=((265, 427), (245, 340), (240, 250), (260, 160), (330, 139), (420, 139), (495, 139)),
        goal="door", goal_x=(465, 520), goal_y=(90, 180),
        **{**_CLIMB, "goal_grounded": False, "chords": _CHORDS + ("R+X", "R+B+X")},
    ),
)


def play_main_street_searched(session: ControllerSession) -> SuperMetroidState:
    """Row 200: climb Main Street and leave by the top east hatch."""
    label = "main_street"
    require_room(session, ROOM_MAIN_STREET, label)
    state = session.state
    if state.game_state != 8 or state.door_transition:
        raise RuntimeError(f"{label}: entry must have settled: {state}")
    if state.selected_item:
        hold(session, 1, "Y", reason=f"{label}_item_cancel")
    play_climb(session, MAIN_STREET_CLIMB, label=label)
    return wait_ordinary_room(session, ROOM_EVEREST, settle_frames=340, label=label)


__all__ = ["MAIN_STREET_CLIMB", "play_main_street_searched"]
