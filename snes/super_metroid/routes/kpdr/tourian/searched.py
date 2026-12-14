"""Tourian after the Metroid rooms (rows 320-327) as searched legs.

Replaces the human tape slices between Metroid Room 4 and Rinka Shaft. Each
traversal searches from its live snapshot
(:func:`~super_metroid.routes.skills.beam.play_door_leg`); only room geometry is
fixed here. Nothing writes RAM.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import numpy as np

from super_metroid.plm import snapshot_plms
from super_metroid.ram import SuperMetroidState, read_wram_u16
from super_metroid.routes.controller_common import MORPH_POSES, hold, require_room, wait_ordinary_room
from super_metroid.routes.kpdr.tourian.metroid_rooms import drain_by_big_boy
from super_metroid.routes.runtime import ControllerSession
from super_metroid.routes.skills.beam import BeamSpec, beam_search, play_beam, play_door_leg, smooth_actions
from super_metroid.routes.skills.race import RolloutSession, race

ROOM_HOPPER = 0xDC19
ROOM_DUST_TORIZO = 0xDC65
ROOM_BIG_BOY = 0xDCB1
ROOM_SEAWEED = 0xDCFF
ROOM_RECHARGE = 0xDD2E
ROOM_EYE_DOOR = 0xDDC4
ROOM_RINKA = 0xDDF3
_ITEM_SUPER = 2

_DOOR_SETTLE = 340
# Space Jump and Screw Attack are on: a jump chord held in a spin flies, and the
# shots open the blue hatches.
_EAST = ("-", "R", "R+B", "R+A", "R+A+B", "A", "L", "L+A", "D", "R+X", "R+A+X", "R+B+X", "R+A+B+X", "X")
_WEST = ("-", "L", "L+B", "L+A", "L+A+B", "A", "R", "R+A", "D", "L+X", "L+A+X", "L+B+X", "L+A+B+X", "X")


def _door(
    room: int, guide: tuple[tuple[int, int], ...], chords: tuple[str, ...], goal_x: tuple[int, int],
    goal_y: tuple[int, int] = (100, 180), *, tube: float = 70.0, max_frames: int = 600, max_damage: int = 0,
) -> BeamSpec:
    return BeamSpec(
        room=room, guide=guide, chords=chords, goal="door", goal_x=goal_x, goal_y=goal_y,
        chunk=3, width=250, per_cell=40, tube=tube, max_frames=max_frames, max_damage=max_damage,
        energy_weight=12.0, smooth=True,
    )


# Hopper Room: fall in from the ceiling hatch and go west, low past the
# Sidehoppers or high over them. One hit is allowed.
HOPPER_WEST = (
    _door(ROOM_HOPPER, ((361, 95), (350, 139), (300, 150), (200, 150), (100, 139), (20, 139)),
          _WEST, (-10, 30), max_damage=30),
    _door(ROOM_HOPPER, ((361, 95), (320, 80), (220, 70), (120, 80), (60, 120), (20, 139)),
          _WEST, (-10, 30), max_damage=30),
)
# Dust Torizo Room: a straight corridor with a dip around the statue.
DUST_WEST = (
    _door(ROOM_DUST_TORIZO, ((471, 142), (400, 150), (300, 150), (200, 150), (120, 130), (60, 132), (20, 139)),
          _WEST, (-10, 30)),
)
# Big Boy Room after the drain: west over the mid-room pillar and up the shot
# block stairs to the hatch, high or along the floor.
_STAIRS = _WEST + ("L+r+X", "r+X", "U+X", "L+A+U+X")
BIG_BOY_EXIT = (
    _door(ROOM_BIG_BOY, ((435, 179), (365, 150), (300, 110), (230, 140), (150, 180), (101, 180), (80, 160),
                         (57, 139), (20, 110)),
          _STAIRS, (-10, 30), (60, 180), max_frames=800),
    _door(ROOM_BIG_BOY, ((435, 179), (365, 130), (300, 100), (200, 100), (120, 110), (70, 125), (20, 110)),
          _STAIRS, (-10, 30), (60, 180), max_frames=800),
)
# Seaweed Room, east hatch down the shaft to the Recharge hatch at the bottom left.
SEAWEED_DOWN = (
    _door(ROOM_SEAWEED, ((216, 125), (170, 145), (157, 220), (157, 390), (137, 440), (95, 443), (71, 390),
                         (20, 395)),
          _WEST + ("L+D", "R+D"), (-10, 30), (360, 430), max_frames=700),
)


# Tourian Recharge: the Missile station faces the door, the Energy station is
# beyond it and is used from its far side. Both legs hop the stations.
STATION_ENERGY_SEAT = BeamSpec(
    room=ROOM_RECHARGE, guide=((165, 171), (150, 105), (100, 110), (55, 140), (72, 171)),
    chords=_WEST + ("R+A+B",), goal_x=(56, 79), goal_y=(165, 176), goal_grounded=True,
    chunk=3, width=250, per_cell=40, tube=70.0, max_frames=400, smooth=True,
)
RECHARGE_EXIT = (
    _door(ROOM_RECHARGE, ((75, 171), (95, 125), (150, 110), (200, 140), (236, 139)), _EAST, (225, 260)),
)


# Seaweed Room, bottom west hatch east through the seaweed to just short of the
# red hatch, beam selected so shots clear the way. A beam cannot wait out an
# opening hatch, so the Super and the hops after it are raced.
SEAWEED_APPROACH = BeamSpec(
    room=ROOM_SEAWEED, guide=((39, 395), (100, 398), (125, 420), (140, 443), (140, 400), (150, 388), (170, 403)),
    chords=_EAST + ("D+X", "U+R+X", "R+D+X"), goal_x=(158, 190), goal_y=(380, 420),
    chunk=3, width=300, per_cell=40, tube=60.0, max_frames=500, smooth=True,
)
_HATCH_RUNS = tuple(
    (fire, hop_at, hop) for fire in range(160, 224, 3)
    for hop_at, hop in ((0, 0), *((x, n) for x in (175, 190, 205, 215, 222) for n in (2, 8, 14, 20, 28)))
)
# Eye Door Room, west hatch to just short of the Gadora. No shots: a Super is
# already selected for the eye.
_FLY_EAST = ("-", "R", "R+B", "R+A", "R+A+B", "A", "L", "L+A", "D")
EYE_APPROACH = tuple(
    BeamSpec(room=ROOM_EYE_DOOR, guide=guide, chords=_FLY_EAST, goal_x=(864, 892), goal_y=(110, 165),
             chunk=3, width=250, per_cell=40, tube=75.0, max_frames=700, energy_weight=12.0, smooth=True)
    for guide in (
        ((39, 141), (140, 100), (300, 100), (450, 110), (600, 105), (750, 100), (878, 139)),
        ((39, 141), (140, 90), (238, 70), (343, 70), (470, 120), (560, 105), (677, 70), (760, 95), (878, 139)),
    )
)
# After the kill: onto the ledge before the hatch while the body falls away,
# then through the blue shell it leaves.
EYE_LEDGE = BeamSpec(
    room=ROOM_EYE_DOOR, guide=((930, 150), (945, 110), (975, 139)), chords=_FLY_EAST + ("L+B",),
    goal_x=(955, 992), goal_y=(130, 148), goal_grounded=True, chunk=3, width=200, per_cell=40, tube=80.0,
    max_frames=240, smooth=True,
)
EYE_EXIT = _door(ROOM_EYE_DOOR, ((975, 139), (1000, 139), (1020, 139)), _EAST, (985, 1040), (100, 180),
                 max_frames=240)
# The Gadora wakes as Samus nears it. Race where to stand, how long to jump and
# how many frames into the open eye to fire.
_GADORA_BODY = 0xDB56
_GADORA_OPEN = 0xD846
_GADORA_DYING = frozenset({0xD8D7, 0xD8DB, 0xC4B8})
_EYE_SHOTS = tuple(
    (stand, jump, lag) for stand in (892, 905, 920, 940) for jump in (0, 6, 12, 20) for lag in range(0, 40, 2)
)


def _plm(session: ControllerSession, plm_id: int) -> int | None:
    """Instruction pointer of the first live PLM ``plm_id``, or None."""
    for plm in snapshot_plms(session.env.get_ram()):
        if plm["id"] == plm_id:
            return plm["inst"]
    return None


def _eye_dead(session: ControllerSession) -> bool:
    inst = _plm(session, _GADORA_BODY)
    return inst is None or inst in _GADORA_DYING


def _shoot_eye(session: ControllerSession, shot: tuple[int, int, int]) -> None:
    """One race trial: walk to ``stand``, then jump and fire on the open eye."""
    stand, jump, lag = shot
    opened = None
    for frame in range(300):
        if _eye_dead(session):
            return
        if opened is None and _plm(session, _GADORA_BODY) == _GADORA_OPEN:
            opened = frame
        keys = ("RIGHT",) if session.state.samus_x < stand else ()
        if opened is not None:
            age = frame - opened
            keys += ("A",) if age < jump else ()
            keys += ("X",) if age == lag else ()
            if age > lag + 40:
                break
        hold(session, 1, *keys, reason="tourian_eye")
    raise TimeoutError("tourian_eye: missed")


def _select_running(session: ControllerSession, item: int, direction: str, label: str) -> None:
    """Tap Select on alternate frames, without giving up the run, until ``item`` is chosen."""
    for frame in range(24):
        if session.state.selected_item == item:
            return
        hold(session, 1, direction, "B", *(("SELECT",) if frame % 2 == 0 else ()), reason=label)
    raise RuntimeError(f"{label}: could not select item {item}: {session.state}")


def _runs_east(session: ControllerSession) -> bool:
    start = session.state.samus_x
    for _ in range(24):
        state = hold(session, 1, "RIGHT", "B", reason="door_leg_ready")
    return state.samus_x >= start + 16


def _use_station(
    session: ControllerSession, toward: str, full: Callable[[SuperMetroidState], bool], label: str,
) -> None:
    """Hold into the station until its stock is full; the access animation is forced."""
    for _ in range(480):
        if full(session.state):
            return
        hold(session, 1, toward, reason=label)
    raise TimeoutError(f"{label}: the station never filled: {session.state}")


def _runs_west(session: ControllerSession) -> bool:
    """Whether Samus makes ground west from the settle: a hatch can close on her."""
    start = session.state.samus_x
    for _ in range(24):
        state = hold(session, 1, "LEFT", "B", reason="door_leg_ready")
    return state.samus_x <= start - 16


def _enter(session: ControllerSession, room: int, label: str) -> None:
    require_room(session, room, label)
    state = session.state
    if state.game_state != 8 or state.door_transition:
        raise RuntimeError(f"{label}: entry must have settled: {state}")
    if state.selected_item:
        hold(session, 1, "Y", reason=f"{label}_item_cancel")


def play_hopper_room_searched(session: ControllerSession) -> SuperMetroidState:
    """Row 320: west through the Hopper Room."""
    _enter(session, ROOM_HOPPER, "hopper")
    return play_door_leg(session, HOPPER_WEST, ROOM_DUST_TORIZO, label="hopper", settle_frames=_DOOR_SETTLE,
                         ready=_runs_west)


def play_dust_torizo_searched(session: ControllerSession) -> SuperMetroidState:
    """Row 321: west through the Dust Torizo Room into Big Boy's room."""
    _enter(session, ROOM_DUST_TORIZO, "dust_torizo")
    return play_door_leg(session, DUST_WEST, ROOM_BIG_BOY, label="dust_torizo", settle_frames=_DOOR_SETTLE,
                         keep=24, ready=_runs_west)


def play_big_boy_searched(session: ControllerSession) -> SuperMetroidState:
    """Rows 322-323: the Baby's drain, then a searched way out west."""
    _enter(session, ROOM_BIG_BOY, "big_boy")
    if not drain_by_big_boy(session, "big_boy"):
        raise RuntimeError(f"big_boy: left the room before the drain ended: {session.state}")
    return play_door_leg(session, BIG_BOY_EXIT, ROOM_SEAWEED, label="big_boy_exit",
                         settle_frames=_DOOR_SETTLE, keep=12, ready=_runs_west)


# Baby skip. The Baby leaves Samus alone while it has a Sidehopper to eat: stand
# west until the Hopper under it starts east and wait far east of it. The screen
# edge at x 512 holds Samus until the Baby lifts off, so the dash west starts
# during the meal and a search takes over: first to the shot-block wall without
# being caught, then through it, shooting it open before she gets there.
_BABY_SLOT = 0x0F78
_BABY_AI = 0x0FA8
_HOPPER_SLOT = 0x0FB8
_SHOTS_LIVE = 0x0CCE
_BAIT_X = 600  # standing here wakes the Hopper and sends it east
_HOPPER_AWAY_X = 540
_LURE_X = 762  # the screen lock stops Samus just past this until the Baby moves
_DASH_STARTS = (404, 396, 412, 388, 420)  # frames into the meal, tried in this order
_DASH_LEAD = 51  # frames of dash before the search takes over
_DASH_RUNUP = 14  # the turn west takes some: a standstill after this is a step
_WALL_HOP_X, _WALL_HOP = 650, 6  # the floor step just west of the wait
_BIG_BOY_WIDTH = 64
_WALL_BLOCKS = tuple(
    0x10002 + 2 * (row * _BIG_BOY_WIDTH + col)
    for col, row in ((4, 6), (5, 6), (6, 6), (5, 7), (6, 7), (5, 8), (6, 8), (4, 9), (5, 9), (6, 9))
)
_BABY_CHORDS = ("-", "L", "L+B", "L+A", "L+A+B", "A", "R", "R+A", "R+B", "D", "L+X", "L+A+X", "L+B+X",
                "L+A+B+X", "X", "L+r+X", "L+l+X", "D+X")
# Where the Baby is and what it is doing separate otherwise equal paths.
_BABY_WATCH = ((_BABY_SLOT + 2, 24), (_BABY_SLOT + 6, 24), (_BABY_AI, 1))
BABY_TO_WALL = BeamSpec(
    room=ROOM_BIG_BOY, guide=((723, 114), (640, 150), (540, 110), (420, 140), (300, 120), (210, 130)),
    chords=_BABY_CHORDS, goal_x=(180, 260), goal_y=(40, 200), chunk=3, width=450, per_cell=50, tube=140.0,
    speed_weight=8.0, energy_weight=3.0, max_damage=60, max_frames=300, watch=_BABY_WATCH,
)
# A shot pays off only when its block breaks, so shots in flight earn points too.
BABY_THROUGH_WALL = BeamSpec(
    room=ROOM_BIG_BOY, guide=((240, 130), (180, 130), (120, 125), (90, 125), (57, 120), (16, 120)),
    chords=_BABY_CHORDS, goal="door", goal_x=(-10, 40), goal_y=(60, 200), chunk=2, width=400, per_cell=60,
    tube=140.0, speed_weight=4.0, energy_weight=4.0, max_damage=40, max_frames=220,
    watch=_BABY_WATCH + ((_SHOTS_LIVE, 1),) + tuple((word, 0x1000) for word in _WALL_BLOCKS),
    reward=tuple((word, 0x1000, 0, 40.0) for word in _WALL_BLOCKS)
    + ((_SHOTS_LIVE, 1, 1, 25.0), (_SHOTS_LIVE, 1, 2, 35.0), (_SHOTS_LIVE, 1, 3, 40.0)),
)
# (damage budget, energy weight) passes through the wall: one that spares the
# recharge trip, then any graze Samus survives (the recharge follows anyway).
# A heavy energy weight prunes the grazing paths the second pass needs.
_WALL_PASSES = ((39, 4.0), (200, 0.5))
_WALL_STARTS = 3  # first-leg arrivals tried per pass
# Energy that still lets Mother Brain's rainbow leave Samus alive without a recharge.
SKIP_RECHARGE_ENERGY = 460


def _bait_and_dash(session: ControllerSession, go: int) -> None:
    """Bait the Baby, wait, and dash west from ``go`` frames into its meal for ``_DASH_LEAD`` frames."""
    label = "baby_skip"
    phase, previous, still, hop, meal, stepped, started = "bait", None, 0, 0, None, None, 0
    for frame in range(2400):
        state = session.state
        if state.room_id != ROOM_BIG_BOY or state.health <= 1:
            raise RuntimeError(f"{label}: the Baby caught Samus: {state}")
        if meal is not None and frame >= meal + go + _DASH_LEAD:
            return
        still = still + 1 if state.samus_x == previous else 0
        previous = state.samus_x
        baby_x = read_wram_u16(session.env, _BABY_SLOT + 2)
        baby_y = read_wram_u16(session.env, _BABY_SLOT + 6)
        hopper_x = read_wram_u16(session.env, _HOPPER_SLOT + 2)
        if meal is None and phase == "wait" and abs(baby_x - hopper_x) < 8 and baby_y > 130:
            meal = frame
        keys: tuple[str, ...] = ()
        if phase == "bait":
            if state.samus_x > _BAIT_X:
                keys = ("LEFT", "B") if state.samus_x > _BAIT_X + 30 else ("LEFT",)
            elif hopper_x > _HOPPER_AWAY_X:
                phase, hop = "lure", 0
        if phase == "lure":
            if state.samus_x < _LURE_X:
                keys = ("RIGHT", "B")
            else:
                phase = "wait"
        if phase == "wait" and meal is not None and frame - meal >= go:
            phase, hop, still, started = "dash", 0, 0, frame
        if phase == "dash":
            keys = ("LEFT", "B")
            if stepped is None and state.samus_x <= _WALL_HOP_X:
                stepped = frame
            if stepped is not None and frame - stepped < _WALL_HOP:
                keys += ("A",)
            if still >= 3 and state.vertical_direction == 0 and not hop and frame - started > _DASH_RUNUP:
                hop = 22  # stopped on the ground by the screen edge or a step
            if hop:
                keys = ("LEFT", "B") + (("A",) if hop > 4 else ())
                hop -= 1
        elif keys:
            if still >= 4 and not hop:
                hop = 24  # a step in the floor: running spin jump
            if hop:
                keys += ("A",) if hop > 6 else ()
                hop -= 1
        hold(session, 1, *keys, reason=label)
    raise TimeoutError(f"{label}: the Baby never settled on the Hopper: {session.state}")


def _walks_on(session: ControllerSession) -> bool:
    """Whether Samus gets clear of the hatch: she lands from the escape in a spin, so give her a second."""
    start = session.state.samus_x
    for _ in range(60):
        state = hold(session, 1, "LEFT", "B", reason="door_leg_ready")
    return state.samus_x <= start - 24


def _escape_from(env: object, dash_start: bytes, label: str) -> tuple[int, int, np.ndarray] | None:
    """Best ``(settled frames, energy, buttons)`` from the end of a dash, or None."""
    em = env.em
    near = beam_search(dash_start, BABY_TO_WALL, keep=40)
    chosen, seen = [], set()
    for hit in near:
        kind = (int(hit.features["y"]) // 30, hit.features["pose"])
        if kind not in seen:
            seen.add(kind)
            chosen.append(hit)
    print(f"[{label}] {len(near)} arrivals short of the wall", flush=True)
    for budget, weight in _WALL_PASSES:
        for hit in chosen[:_WALL_STARTS]:
            em.set_state(dash_start)
            for action in hit.actions:
                env.step(action)
            at_wall = em.get_state()
            best = None
            through = replace(BABY_THROUGH_WALL, max_damage=budget, energy_weight=weight)
            exits = beam_search(at_wall, through, keep=8)
            print(f"[{label}] through the wall within {budget} damage: {len(exits)} ways", flush=True)
            for out in exits:
                em.set_state(at_wall)
                env.data.update_ram()
                trial = RolloutSession(env)
                for action in out.actions:
                    trial.step(action, label)
                try:
                    wait_ordinary_room(trial, ROOM_SEAWEED, settle_frames=_DOOR_SETTLE, label=label)
                except (RuntimeError, TimeoutError):
                    continue
                found = (len(hit.actions) + trial.frame, trial.state.health)
                if _walks_on(trial) and (best is None or found[0] < best[0]):
                    best = (*found, np.concatenate([hit.actions, out.actions]))
            if best is not None:
                return best
    return None


def play_big_boy_skip(session: ControllerSession) -> SuperMetroidState:
    """Rows 322-323 without the drain: bait the Baby, dash, then search the way out.

    An entry no dash escapes from takes the drain instead. Not in any route
    profile: one hand-run search escaped from the V11 row-322 entry, but this
    skill failed all five dash timings from the next entry it met, after more
    than half an hour of searching beside another build.
    """
    label = "baby_skip"
    _enter(session, ROOM_BIG_BOY, label)
    env = session.env
    start = env.em.get_state()
    energy = session.state.health
    for go in _DASH_STARTS:
        env.em.set_state(start)
        env.data.update_ram()
        trial = RolloutSession(env)
        pressed: list[np.ndarray] = []
        step = trial.step

        def record(action: np.ndarray, reason: str, step=step, pressed=pressed) -> SuperMetroidState:
            pressed.append(np.array(action))
            return step(action, reason)

        trial.step = record
        try:
            _bait_and_dash(trial, go)
        except (RuntimeError, TimeoutError):
            continue
        found = _escape_from(env, env.em.get_state(), label)
        if found is None:
            print(f"[{label}] no way out from a dash {go}f into the meal", flush=True)
            continue
        settled, left, actions = found
        env.em.set_state(start)
        env.data.update_ram()
        for action in (*pressed, *actions):
            session.step(action, label)
        state = wait_ordinary_room(session, ROOM_SEAWEED, settle_frames=_DOOR_SETTLE, label=label)
        print(f"[{label}] dash {go}f into the meal (the Baby sets the wait), out in "
              f"{len(pressed) + settled}f; energy {energy} -> {left}", flush=True)
        return state
    env.em.set_state(start)
    env.data.update_ram()
    print(f"[{label}] no dash escapes from this entry: taking the drain", flush=True)
    return play_big_boy_searched(session)


def play_seaweed_to_eye_after_skip(session: ControllerSession) -> SuperMetroidState:
    """Rows 324-326 after the skip: straight to the red hatch, or recharge if the Baby cost too much."""
    if session.state.health >= SKIP_RECHARGE_ENERGY:
        return play_seaweed_to_eye_direct(session)
    print(f"[seaweed] {session.state.health} energy is short of {SKIP_RECHARGE_ENERGY}: recharging", flush=True)
    play_seaweed_to_recharge_searched(session)
    play_tourian_recharge_searched(session)
    return play_seaweed_to_eye_searched(session)


def play_seaweed_to_recharge_searched(session: ControllerSession) -> SuperMetroidState:
    """Row 324: down the Seaweed Room to the Recharge hatch."""
    _enter(session, ROOM_SEAWEED, "seaweed_down")
    return play_door_leg(session, SEAWEED_DOWN, ROOM_RECHARGE, label="seaweed_down", settle_frames=_DOOR_SETTLE)


def play_tourian_recharge_searched(session: ControllerSession) -> SuperMetroidState:
    """Row 325: Missiles if short, energy, and back to the Seaweed Room."""
    label = "tourian_recharge"
    _enter(session, ROOM_RECHARGE, label)
    if session.state.pose in MORPH_POSES:
        hold(session, 2, "UP", reason=f"{label}_unmorph")
        hold(session, 8, reason=f"{label}_unmorph")
    if session.state.missiles < session.state.max_missiles:
        print(f"[{label}] {session.state.missiles}/{session.state.max_missiles} Missiles: using the station",
              flush=True)
        _use_station(session, "LEFT", lambda st: st.missiles >= st.max_missiles, f"{label}_missiles")
    play_beam(session, STATION_ENERGY_SEAT, label=f"{label}_to_energy")
    _use_station(session, "RIGHT", lambda st: st.health >= st.max_health, f"{label}_energy")
    return play_door_leg(session, RECHARGE_EXIT, ROOM_SEAWEED, label=f"{label}_exit",
                         settle_frames=_DOOR_SETTLE)


def _red_hatch(session: ControllerSession, run: tuple[int, int, int]) -> None:
    """Run east selecting a Super, fire it at ``fire``, hop ``hop`` frames at ``hop_at``, and go through."""
    fire, hop_at, hop = run
    fired = False
    for frame in range(240):
        state = session.state
        if state.room_id != ROOM_SEAWEED or state.game_state != 8 or state.door_transition:
            wait_ordinary_room(session, ROOM_EYE_DOOR, settle_frames=_DOOR_SETTLE, label="seaweed_hatch")
            return
        keys: tuple[str, ...] = ("RIGHT", "B")
        if hop and state.samus_x >= hop_at:
            keys += ("A",)
            hop -= 1
        if state.selected_item != _ITEM_SUPER:
            keys += ("SELECT",) if frame % 2 == 0 else ()
        elif not fired and state.samus_x >= fire:
            keys += ("X",)
            fired = True
        hold(session, 1, *keys, reason="seaweed_hatch")
    raise TimeoutError(f"seaweed_hatch: the hatch stayed shut: {session.state}")


def _red_hatch_trial(session: ControllerSession, run: tuple[int, int, int]) -> None:
    _red_hatch(session, run)
    if not _runs_east(session):
        raise RuntimeError("seaweed_hatch: stuck in the next room's hatch")


def play_seaweed_to_eye_searched(session: ControllerSession) -> SuperMetroidState:
    """Row 326: east along the bottom of the Seaweed Room through the red hatch."""
    label = "seaweed_east"
    _enter(session, ROOM_SEAWEED, label)
    play_beam(session, SEAWEED_APPROACH, label=label)
    run, frames, cleared = race(session, _red_hatch_trial, list(_HATCH_RUNS), label=label)
    print(f"[{label}] {cleared}/{len(_HATCH_RUNS)} hatch runs pass; fire at x {run[0]}, "
          f"hop {run[2]}f at x {run[1]} -> {frames - 24}f", flush=True)
    _red_hatch(session, run)
    return session.state


# Straight from Big Boy's hatch down to the red hatch, when Samus needs no
# recharge (the Baby skip leaves her energy and ammo).
SEAWEED_PAST_RECHARGE = BeamSpec(
    room=ROOM_SEAWEED, guide=((216, 139), (170, 145), (157, 220), (157, 330), (150, 385), (172, 400)),
    chords=_EAST + _WEST[1:5] + ("L+D", "R+D", "D+X"), goal_x=(150, 190), goal_y=(380, 420),
    goal_grounded=True, chunk=3, width=300, per_cell=40, tube=70.0, max_frames=500, smooth=True,
)


def play_seaweed_to_eye_direct(session: ControllerSession) -> SuperMetroidState:
    """Rows 324-326 without the Recharge room: down the Seaweed Room and out the red hatch."""
    label = "seaweed_direct"
    _enter(session, ROOM_SEAWEED, label)
    play_beam(session, SEAWEED_PAST_RECHARGE, label=label)
    run, frames, cleared = race(session, _red_hatch_trial, list(_HATCH_RUNS), label=label)
    print(f"[{label}] {cleared}/{len(_HATCH_RUNS)} hatch runs pass; fire at x {run[0]}, "
          f"hop {run[2]}f at x {run[1]} -> {frames - 24}f", flush=True)
    _red_hatch(session, run)
    return session.state


def play_eye_door_searched(session: ControllerSession) -> SuperMetroidState:
    """Row 327: cross to the Gadora, one Super in the eye, through its hatch."""
    label = "eye_door"
    _enter(session, ROOM_EYE_DOOR, label)
    _select_running(session, _ITEM_SUPER, "RIGHT", label)
    start = session.env.em.get_state()
    found = []
    for number, spec in enumerate(EYE_APPROACH, start=1):
        for hit in beam_search(start, spec, keep=1, log=lambda line, n=number: print(f"[{label}_{n}]{line}", flush=True)):
            found.append((hit.frames, number, spec, hit.actions))
    if not found:
        raise TimeoutError(f"{label}: no way to the eye from {session.state}")
    _frames, _number, spec, actions = min(found, key=lambda f: f[:2])
    for action in smooth_actions(session.env, start, spec, actions):
        session.step(action, f"{label}_approach")
    shot, frames, cleared = race(session, _shoot_eye, list(_EYE_SHOTS), label=f"{label}_shot")
    print(f"[{label}] {cleared}/{len(_EYE_SHOTS)} shots kill the eye; stand {shot[0]}, jump {shot[1]}, "
          f"fire {shot[2]}f into the open eye -> {frames}f", flush=True)
    _shoot_eye(session, shot)
    hold(session, 1, "Y", reason=f"{label}_beam")
    play_beam(session, EYE_LEDGE, label=f"{label}_ledge")
    waited = 0
    while _plm(session, _GADORA_BODY) is not None:
        if waited >= 240:
            raise TimeoutError(f"{label}: the Gadora's body never fell away: {session.state}")
        hold(session, 1, reason=f"{label}_shell")
        waited += 1
    print(f"[{label}] waited {waited}f on the ledge for the Gadora's body to fall away", flush=True)
    return play_door_leg(session, (EYE_EXIT,), ROOM_RINKA, label=f"{label}_exit", settle_frames=_DOOR_SETTLE,
                         ready=_runs_east)
