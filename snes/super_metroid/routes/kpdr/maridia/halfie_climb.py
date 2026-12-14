"""Restore-free wall jumps and Full Halfie shinespark for early Maridia.

:func:`play_etank_halfie_chain` takes the Botwoon Energy Tank on the way: a
searched mid-air morph into the item tunnel, a searched return west and a raced
short charge that runs through the speed blocks into Halfie Climb.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from super_metroid.combat.enemies import list_enemies
from super_metroid.ram import SuperMetroidState, read_wram_u16
from super_metroid.routes.controller_common import (
    hold,
    hold_until,
    require_room,
    select_weapon,
    wait_ordinary_room,
    wait_until,
)
from super_metroid.routes.kpdr.wave.searched import wait_message
from super_metroid.routes.runtime import ControllerSession
from super_metroid.routes.skills.beam import BeamHit, BeamSpec, beam_search, play_beam
from super_metroid.routes.skills.race import race
from super_metroid.routes.skills.shinespark import SPARK_POSES
from super_metroid.routes.skills.shinespark_plans import short_charge_plan

ROOM_BOTWOON_ETANK = 0xD7E4
ROOM_HALFIE_CLIMB = 0xD913
ROOM_COLOSSEUM = 0xD72A
ROOM_PRECIOUS = 0xD78F
ROOM_DRAYGON = 0xDA60

_POSE_LATCH_RIGHT = 83
_POSE_LATCH_LEFT = 84
_PLM_HEADERS = 0x1C37
_PLM_INSTRUCTIONS = 0x1D27
_PLM_TIMERS = 0xDE1C
_DRAYGON_EYE_PLM = 0xDB48
_DRAYGON_EYE_OPEN = 0xD97D


def play_halfie_climb_walljump(session: ControllerSession) -> SuperMetroidState:
    """Climb Halfie Climb Room (0xD913) to Colosseum (0xD72A) via single-wall jumps.

    Requires Gravity + Hi-Jump (no Grapple, no Space Jump). Runs right to x=112
    (well clear of the x=219 floor spikes), spin-jumps onto the right vertical
    shaft wall (x=187 lower / x=175 upper), chains 5 single-wall kicks to the
    y=139 exit ledge, and shoots through the blue door into Colosseum.
    """
    label = "halfie_climb_wj"
    require_room(session, ROOM_HALFIE_CLIMB, label)

    # 1) Approach the vertical shaft bottom (stop left of the x=219 spike pit).
    for _ in range(70):
        s = session.state
        if s.samus_x >= 112:
            break
        hold(session, 1, "RIGHT", "B", reason=f"{label}_approach")

    # 2) Initial spin-jump up-right onto the right shaft wall.
    hold(session, 24, "RIGHT", "B", "A", reason=f"{label}_init_jump")

    prev_x = -1
    wall_touch = 0
    for f in range(800):
        s = session.state
        if s.room_id == ROOM_COLOSSEUM:
            return wait_ordinary_room(session, ROOM_COLOSSEUM, settle_frames=320, label=label)

        # Top-right exit ledge (y <= 155, x >= 165): dash right and shoot blue door!
        if s.samus_y <= 155 and s.samus_x >= 165:
            if f % 8 == 3:
                hold(session, 1, "RIGHT", "B", "X", reason=f"{label}_door_shoot")
            else:
                hold(session, 1, "RIGHT", "B", reason=f"{label}_door_run")
            continue

        # Grounded recovery if Samus lands on a ledge or bottom floor.
        if s.vertical_direction == 0 and s.velocity_y == 0:
            if s.samus_x > 160 and s.samus_y > 580:
                hold(session, 18, "LEFT", "B", "A", reason=f"{label}_escape_pit")
            else:
                hold(session, 20, "RIGHT", "B", "A", reason=f"{label}_rejump")
            wall_touch = 0
            prev_x = -1
            continue

        # Live right-wall contact detection (tracks x=187 lower wall & x=175 upper wall).
        wall_touch = wall_touch + 1 if (s.samus_x == prev_x and s.samus_x >= 165) else 0
        prev_x = s.samus_x
        if s.pose == _POSE_LATCH_RIGHT or wall_touch >= 2:
            if s.pose != _POSE_LATCH_RIGHT:
                hold(session, 2, "LEFT", reason=f"{label}_latch_r")
            hold(session, 2, "LEFT", "A", reason=f"{label}_kick_r")
            hold(session, 16, "RIGHT", "B", "A", reason=f"{label}_return_r")
            wall_touch = 0
            prev_x = -1
        elif s.pose == _POSE_LATCH_LEFT:
            hold(session, 2, "RIGHT", "A", reason=f"{label}_kick_l")
            hold(session, 16, "RIGHT", "B", "A", reason=f"{label}_return_l")
            wall_touch = 0
            prev_x = -1
        else:
            hold(session, 1, "RIGHT", "B", "A", reason=f"{label}_steer_r")

    raise TimeoutError(f"{label}: failed to reach Colosseum 0xD72A: {session.state}")


def play_precious_room_direct(session: ControllerSession) -> SuperMetroidState:
    """Bomb through the floor, then open Draygon's eye door with one Super."""
    label = "precious_room_direct"
    require_room(session, ROOM_PRECIOUS, label)
    if session.state.super_missiles < 1:
        raise RuntimeError(f"{label}: need one Super for the eye door")
    if session.state.selected_item:
        hold(session, 1, "Y", reason=f"{label}_beam")
    for _ in range(180):
        s = session.state
        if s.samus_y >= 340 and s.velocity_y == 0:
            break
        if s.samus_y < 185:
            hold(session, 1, "RIGHT", "B", reason=f"{label}_step_off")
        elif s.samus_x > 115:
            hold(session, 1, "LEFT", "B", reason=f"{label}_align_l")
        elif s.samus_x < 98:
            hold(session, 1, "RIGHT", "B", reason=f"{label}_align_r")
        else:
            hold(session, 1, reason=f"{label}_fall")

    # Morph & break floor bomb-blocks at y=347 -> drop to y=491 -> roll right off ledge to y=651.
    hold(session, 2, "DOWN", reason=f"{label}_m1")
    hold(session, 2, reason=f"{label}_m1s")
    hold(session, 2, "DOWN", reason=f"{label}_m2")
    hold(session, 2, reason=f"{label}_m2s")
    hold(session, 2, "X", reason=f"{label}_bomb")
    for _ in range(120):
        s = hold(session, 1, reason=f"{label}_wait_bomb")
        if s.samus_y >= 480:
            break
    for _ in range(120):
        s = hold(session, 1, "RIGHT", reason=f"{label}_roll_r") if session.state.samus_y < 600 else hold(session, 1, reason=f"{label}_drop_bot")
        if s.samus_y >= 635 and s.velocity_y == 0:
            break
    hold(session, 2, "UP", reason=f"{label}_u1")
    hold(session, 2, reason=f"{label}_u1s")
    hold(session, 2, "UP", reason=f"{label}_u2")
    hold(session, 2, reason=f"{label}_u2s")

    # Wait within projectile range for the eye to open. Once the Super kills
    # it, the remaining shell takes a beam shot.
    select_weapon(session, 2)
    hold_until(session, lambda s: s.samus_x <= 78, "LEFT", "B", timeout=180, reason=f"{label}_to_eye")
    eye_slot = next(
        (
            offset for offset in range(0, 0x50, 2)
            if read_wram_u16(session.env, _PLM_HEADERS + offset) == _DRAYGON_EYE_PLM
        ),
        None,
    )
    if eye_slot is None:
        raise RuntimeError(f"{label}: missing Draygon eye door")
    wait_until(
        session,
        lambda _: (
            read_wram_u16(session.env, _PLM_INSTRUCTIONS + eye_slot) == _DRAYGON_EYE_OPEN
            and read_wram_u16(session.env, _PLM_TIMERS + eye_slot) >= 8
        ),
        timeout=300,
        reason=f"{label}_eye_open",
    )
    hold(session, 1, "LEFT", "X", reason=f"{label}_shoot_eye")
    hold(session, 8, "LEFT", "B", reason=f"{label}_projectile_travel")
    hold(session, 1, "Y", reason=f"{label}_beam")
    for frame in range(200):
        if session.state.room_id == ROOM_DRAYGON:
            return wait_ordinary_room(session, ROOM_DRAYGON, settle_frames=320, label=label)
        names = ("LEFT", "X") if frame % 8 == 3 else ("LEFT", "B")
        hold(session, 1, *names, reason=f"{label}_enter")
    raise TimeoutError(f"{label}: failed to enter Draygon's Room 0xDA60: {session.state}")


# ------------------------------------------------------- Botwoon Energy Tank
# The item ends a one-block tunnel (row 5) that starts at x=704: only a ball
# morphed in mid-air gets in. Damage costs nothing before a tank that refills.
ETANK_PICKUP = BeamSpec(
    room=ROOM_BOTWOON_ETANK,
    guide=((43, 139), (110, 154), (480, 155), (590, 150), (650, 110), (704, 88),
           (760, 88), (810, 88)),
    chords=("-", "R", "R+B", "R+A", "R+B+A", "A", "D", "D+A", "D+R", "D+R+A", "L", "L+A",
            "R+X", "R+B+X"),
    goal="energy", goal_x=(0, 1791), goal_y=(0, 255),
    chunk=3, width=300, per_cell=60, tube=64.0, max_frames=600, energy_weight=1.0,
    smooth=True,
)
# Out of the tunnel and west to a standing seat on the flat floor; east of
# about x=500 the boost cannot build before the sand. The search guide is added
# per seat window (:func:`_back_spec`).
ETANK_BACK = BeamSpec(
    room=ROOM_BOTWOON_ETANK,
    guide=((798, 89), (704, 89), (640, 140), (500, 155)),
    chords=("-", "L", "L+B", "A", "L+A", "L+B+A", "U", "D", "R"),
    goal_x=(456, 500), goal_y=(150, 157), goal_grounded=True,
    chunk=3, width=300, per_cell=60, tube=70.0, max_frames=600, extra_frames=45,
    energy_weight=2.0,
)
# Four Puyos hop between x=240 and 640 and any hit before the boost is on ends
# the run. The eastern windows are quickest but rarely clear; from the western
# one the boost is on before Samus reaches them (about a third of its run-ups
# clear, some 110f slower). All are raced and the fastest clear one is played.
_SEAT_WINDOWS = ((456, 500), (380, 440), (60, 140))
_SEAT_PX = 8
_POSES_PER_SEAT = 2
_TURN_TAPS = (1, 2, 4)
_PLANT_FRAMES = tuple(range(0, 15, 2))
# One shot from here: the blue door has to finish opening before a full-speed
# Samus arrives, and a shot from past about x=1220 is too late.
_DOOR_SHOT_X = 1160
_SAND_X = 740  # the boost must be on before Samus is this far onto the sand
_SAND_SUNK_Y = 200


def _run_up(session: ControllerSession, job: tuple[np.ndarray, int, int, bool]) -> None:
    """Walk to the seat, turn east, short charge and run boosted into Halfie."""
    back, tap, plant, stutter = job
    label = "full_halfie_run_up"
    for action in back:
        session.step(action, label)
    hold(session, tap, "RIGHT", reason=f"{label}_turn")
    if plant:
        hold(session, plant, reason=f"{label}_phase")
    for names in short_charge_plan(stutter=stutter):
        hold(session, 1, *names, reason=f"{label}_charge")
    boosted = fired = False
    for _ in range(600):
        state = session.state
        if state.game_state == 8 and not state.door_transition:
            if state.room_id == ROOM_HALFIE_CLIMB:
                if not state.speed_boosting:
                    raise RuntimeError(f"{label}: entered Halfie without full boost")
                return
            boosted = boosted or state.speed_boosting
            lost = boosted and not state.speed_boosting
            late = not boosted and state.samus_x > _SAND_X
            if lost or late or state.samus_y > _SAND_SUNK_Y:
                raise RuntimeError(f"{label}: lost the run: {state}")
        fire = not fired and state.samus_x >= _DOOR_SHOT_X
        fired = fired or fire
        hold(session, 1, "RIGHT", "B", *(("X",) if fire else ()), reason=label)
    raise TimeoutError(f"{label}: failed to enter Halfie Climb: {session.state}")


def _seats(hits: list[BeamHit]) -> list[BeamHit]:
    """Walks back to seats spread over the whole seat window (``hits`` fastest first).

    The quickest seats all sit at its east end, where a Puyo over the sand can
    reach Samus before her boost is on; the west ones boost sooner.
    """
    spots: dict[int, dict[int, BeamHit]] = {}
    for hit in hits:
        poses = spots.setdefault(int(hit.features["x"]) // _SEAT_PX, {})
        if len(poses) < _POSES_PER_SEAT:
            poses.setdefault(hit.features["pose"], hit)
    return [hit for _spot, poses in sorted(spots.items()) for hit in poses.values()]


def _back_spec(window: tuple[int, int]) -> BeamSpec:
    return replace(ETANK_BACK, goal_x=window, guide=ETANK_BACK.guide + ((window[0] - 36, 155),))


def play_botwoon_etank_to_halfie(session: ControllerSession) -> SuperMetroidState:
    """Take the Energy Tank from the left door, leave boosted into Halfie Climb.

    Requires Gravity, Morph, Speed Booster and Wave Beam, and the tank not yet
    taken. The item message box is the one forced wait.
    """
    label = "full_halfie_etank"
    require_room(session, ROOM_BOTWOON_ETANK, label)
    env = getattr(session, "env", None)
    if env is None:
        raise RuntimeError(f"{label}: needs a session with an emulator (.env)")
    if session.state.selected_item:
        hold(session, 1, "Y", reason=f"{label}_beam")
    capacity = session.state.max_health + 100
    play_beam(session, replace(ETANK_PICKUP, goal_items=capacity), label=f"{label}_pickup")
    wait_message(session, label=label, held=("LEFT",))
    start = env.em.get_state()
    seats = [
        seat
        for window in _SEAT_WINDOWS
        for seat in _seats(beam_search(start, _back_spec(window), keep=6000))
    ]
    if not seats:
        raise TimeoutError(f"{label}: no way back to the run-up: {session.state}")
    jobs = [
        (seat.actions, tap, plant, stutter)
        for seat in seats
        for tap in _TURN_TAPS
        for plant in _PLANT_FRAMES
        for stutter in (False, True)
    ]
    job, frames, clears = race(session, _run_up, jobs, label=label)
    back, tap, plant, stutter = job
    print(
        f"[{label}] {clears}/{len(jobs)} run-ups reach Halfie boosted; walk back {len(back)}f, "
        f"turn {tap}f, phase wait {plant}f, {'stutter' if stutter else 'plain'} charge, {frames}f",
        flush=True,
    )
    _run_up(session, job)
    return session.state


def play_etank_halfie_chain(session: ControllerSession) -> SuperMetroidState:
    """:func:`play_full_halfie_chain` with the Botwoon Energy Tank on the way (r206–208)."""
    play_botwoon_etank_to_halfie(session)
    play_halfie_charge_to_colosseum(session)
    return play_colosseum_spark_to_precious(session)


def play_halfie_charge_to_colosseum(session: ControllerSession) -> SuperMetroidState:
    """Store the carried boost and wall-jump to Colosseum with the charge active."""
    label = "full_halfie_climb"
    require_room(session, ROOM_HALFIE_CLIMB, label)
    store_x, frames, clears = race(session, _carry_charge_into_colosseum, list(_STORE_XS), label=label)
    print(
        f"[{label}] {clears}/{len(_STORE_XS)} crouch spots reach the Colosseum; "
        f"x={store_x}, {frames}f",
        flush=True,
    )
    _carry_charge_into_colosseum(session, store_x)
    return session.state


def play_full_halfie_chain(session: ControllerSession) -> SuperMetroidState:
    """Carry Speed Booster through Halfie, then spark across Colosseum (r206–208).

    Requires Gravity, Hi-Jump, Speed Booster, Wave Beam, a Super and enough
    energy for the ceiling spark. The chain uses no Grapple or Space Jump.
    """
    require_room(session, ROOM_BOTWOON_ETANK, "full_halfie")
    _carry_speed_into_halfie(session)
    _carry_charge_into_colosseum(session)
    return play_colosseum_spark_to_precious(session)


# Where the old slow entry crouches. A faster entry slides further after the
# crouch, so :func:`play_etank_halfie_chain` races this from the live entry.
_STORE_X = 145
_STORE_XS = tuple(range(100, 150, 2))


def _carry_speed_into_halfie(session: ControllerSession) -> None:
    label = "full_halfie_r206"
    if session.state.selected_item:
        hold(session, 1, "Y", reason=f"{label}_beam")
    # Turn back from the door and settle on the last ledge, leaving enough
    # runway to get four boost ticks before crossing the open door.
    for frame in range(300):
        if session.state.samus_x >= 1740:
            break
        # Clear any patrolling enemy on the early runway so it cannot break Speed Booster before the sand.
        shoot = 20 <= frame <= 65 and frame % 12 == 0 and not (session.state.equipped_beams & 0x0004)
        hold(session, 1, "RIGHT", "B", *(("X",) if shoot else ()), reason=f"{label}_cross")
    for _ in range(90):
        if session.state.samus_x <= 1632:
            break
        hold(session, 1, "LEFT", "B", reason=f"{label}_back")
    hold(session, 8, reason=f"{label}_stop")
    hold(session, 1, "RIGHT", "X", reason=f"{label}_face")
    hold(session, 6, reason=f"{label}_settle")
    for frame, names in enumerate(short_charge_plan(stutter=True)):
        # Fire early enough that Wave+Ice (no Spazer) opens the blue hatch before f=84.
        if frame == 45:
            names += ("X",)
        hold(session, 1, *names, reason=f"{label}_short_charge")
    for _ in range(274):
        state = session.state
        if state.room_id == ROOM_HALFIE_CLIMB and state.game_state == 8 and not state.door_transition:
            if not state.speed_boosting:
                raise RuntimeError(f"{label}: entered Halfie without full boost")
            return
        hold(session, 1, "RIGHT", "B", reason=f"{label}_enter")
    raise TimeoutError(f"{label}: failed to enter Halfie Climb: {session.state}")


def _carry_charge_into_colosseum(session: ControllerSession, store_x: int = _STORE_X) -> None:
    """Crouch-store the carried boost at ``store_x`` and wall-kick up to the Colosseum."""
    label = "full_halfie_r207"
    for _ in range(40):
        if session.state.samus_x >= store_x:
            break
        hold(session, 1, "RIGHT", "B", reason=f"{label}_approach")
    state = hold(session, 1, "DOWN", reason=f"{label}_store")
    if not state.shinesparking:
        raise RuntimeError(f"{label}: crouch did not store a shinespark")
    for _ in range(12):
        hold(session, 1, "RIGHT", "B", reason=f"{label}_stand")
        if session.state.pose == 9 and session.state.samus_x >= 149:
            break
    hold(session, 22, "RIGHT", "B", "A", reason=f"{label}_jump")
    prev_x = -1
    fired = False
    for _ in range(260):
        state = session.state
        if state.room_id == ROOM_COLOSSEUM:
            state = wait_ordinary_room(session, ROOM_COLOSSEUM, settle_frames=320, label=label)
            if state.shinespark_timer < 12:
                raise RuntimeError(f"{label}: only {state.shinespark_timer} charge frames left in Colosseum")
            return
        if state.door_transition:
            hold(session, 1, reason=f"{label}_door_wait")
            continue
        if state.samus_y <= 155 and state.samus_x >= 165:
            names = ("RIGHT", "B") if fired else ("RIGHT", "B", "X")
            hold(session, 1, *names, reason=f"{label}_run_door")
            fired = True
            continue
        at_wall = state.samus_x == prev_x and state.samus_x >= 165
        prev_x = state.samus_x
        if state.pose == _POSE_LATCH_RIGHT or at_wall:
            if state.pose != _POSE_LATCH_RIGHT:
                hold(session, 2, "LEFT", reason=f"{label}_latch")
            hold(session, 1, "LEFT", "A", reason=f"{label}_kick")
            if state.samus_y <= 205 and not fired:
                # Shoot during the final kick so the hatch opens before landing.
                hold(session, 5, "RIGHT", "B", "A", reason=f"{label}_return")
                hold(session, 1, "RIGHT", "B", "A", "X", reason=f"{label}_shoot_door")
                hold(session, 5, "RIGHT", "B", "A", reason=f"{label}_return")
                fired = True
            else:
                hold(session, 11, "RIGHT", "B", "A", reason=f"{label}_return")
            prev_x = -1
        else:
            hold(session, 1, "RIGHT", "B", "A", reason=f"{label}_steer")
    raise TimeoutError(f"{label}: failed to reach Colosseum: {session.state}")


def play_colosseum_spark_to_precious(session: ControllerSession) -> SuperMetroidState:
    """Spend the carried charge across Colosseum and one Super at the east hatch."""
    label = "full_halfie_r208"
    require_room(session, ROOM_COLOSSEUM, label)
    # A full spark costs 127 energy and cuts out at 29. The corridor is at
    # y=102–109, between the ceiling overhangs and the tops of the pillars.
    if session.state.health < 157 or session.state.super_missiles < 1:
        raise RuntimeError(f"{label}: need 157 energy and one Super at Colosseum entry")
    hold(session, 3, "RIGHT", "B", reason=f"{label}_run")
    hold(session, 7, "RIGHT", "B", "A", reason=f"{label}_jump")
    state = hold(session, 1, "R", reason=f"{label}_unspin")
    if not (102 <= state.samus_y <= 109 and state.pose in SPARK_POSES):
        raise RuntimeError(f"{label}: missed spark corridor: {state}")
    hold(session, 1, "A", reason=f"{label}_activate")
    for _ in range(220):
        if session.state.pose not in SPARK_POSES:
            break
        hold(session, 1, "RIGHT", "A", reason=f"{label}_spark")
    if session.state.samus_x < 1740 or session.state.pose in SPARK_POSES:
        raise RuntimeError(f"{label}: spark failed to clear the corridor: {session.state}")

    # Drop left of the y=336 overhang, then hop right onto the green door ledge.
    for _ in range(220):
        s = session.state
        if s.samus_y == 395 and s.samus_x >= 1720 and s.velocity_y == 0:
            break
        if s.samus_y < 355:
            if s.samus_x > 1705:
                hold(session, 1, "LEFT", "B", reason=f"{label}_shaft_left")
            elif s.samus_x < 1690:
                hold(session, 1, "RIGHT", "B", reason=f"{label}_shaft_right")
            else:
                hold(session, 1, reason=f"{label}_shaft_fall")
        elif s.samus_y >= 402:
            hold(session, 14, "RIGHT", "B", "A", reason=f"{label}_hop_out")
        else:
            hold(session, 1, "RIGHT", "B", reason=f"{label}_land_door")
    else:
        raise TimeoutError(f"{label}: missed the green door ledge: {session.state}")

    # Step up to the green door and clear any Sciser directly ahead with beam
    # so it cannot intercept the Super Missile.
    for _ in range(30):
        if session.state.samus_x >= 1750:
            break
        hold(session, 1, "RIGHT", "B", reason=f"{label}_approach_door")
    for frame in range(24):
        s = session.state
        blocker = any(
            int(s.samus_x) - 6 <= int(e.x) <= 1768
            and abs(int(e.y) - int(s.samus_y)) <= 28
            for e in list_enemies(session)
        )
        if not blocker:
            break
        if int(s.selected_item) != 0:
            hold(session, 1, "Y", reason=f"{label}_beam_clear")
        elif frame % 2 == 0:
            hold(session, 1, "RIGHT", "X", reason=f"{label}_clear_sciser")
        else:
            hold(session, 1, "RIGHT", reason=f"{label}_clear_sciser_wait")

    select_weapon(session, 2)
    if session.state.selected_item != 2:
        raise RuntimeError(
            f"{label}: expected a Super selected, got slot {session.state.selected_item}"
        )
    hold(session, 1, "RIGHT", "X", reason=f"{label}_shoot_green")
    for _ in range(150):
        if session.state.room_id == ROOM_PRECIOUS:
            return wait_ordinary_room(session, ROOM_PRECIOUS, settle_frames=320, label=label)
        hold(session, 1, "RIGHT", "B", reason=f"{label}_enter")
    raise TimeoutError(f"{label}: failed to reach Precious Room 0xD78F: {session.state}")


__all__ = [
    "play_botwoon_etank_to_halfie",
    "play_colosseum_spark_to_precious",
    "play_etank_halfie_chain",
    "play_full_halfie_chain",
    "play_halfie_charge_to_colosseum",
    "play_halfie_climb_walljump",
    "play_precious_room_direct",
]
