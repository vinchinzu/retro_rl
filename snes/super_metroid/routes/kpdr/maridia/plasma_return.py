"""Restore-free reactive Maridia return controllers (r225-r235): Plasma Tutorial -> Warehouse Entrance.

Provides:
- Live WRAM ``0xF345`` enemy-drop scanner (``scan_enemy_drops`` / ``collect_drops``)
- State-driven Super drop collection across ``r225`` (Plasma Tutorial) and ``r226`` (Kassiuz)
- Zero-overhead ``r227`` (Plasma Spark) reliable wrapper with en-route Hiru harvest (``s8``, ``s7``)
  and bounded Kassiuz ``s2`` bounce fallback when arriving at ``S == 0``
- Direct Maridia exit controllers (``r228``-``r235``), collapsing ``r232``-``r234`` Crab Hole
  (skipping the ``0xD08A`` Crab Tunnel detour), retiring the static ``r230`` West Sand override,
  and adding a bounded Zebbo ``S == 0`` fallback for ``r235`` Boyon Gate Hall.
"""

from __future__ import annotations

from super_metroid.combat.enemies.scan import list_enemies
from super_metroid.ram import SuperMetroidState, read_wram_u16
from super_metroid.routes.controller_common import (
    CROUCH_POSES,
    beam_door_exit,
    ensure_beam_ready,
    fast_select_weapon,
    fly_gates,
    hold,
    hold_until,
    is_morph,
    moonwalk_steer,
    morph_pose_confirmed,
    require_room,
    stand_fully,
    wait_ordinary_room,
)
from super_metroid.routes.kpdr.maridia.post_draygon import (
    FALLING,
    ROOM_BOYON_GATE,
    ROOM_KASSIUZ,
    ROOM_PLASMA_SPARK,
    ROOM_PLASMA_TUTORIAL,
    ROOM_TOILET_BOWL,
    _drop_to_plasma_hatch,
    _fly,
    _glide,
    play_boyon_gate_with_super,
    play_plasma_spark_return,
)
from super_metroid.routes.kpdr.room_ids import ROOM_WAREHOUSE
from super_metroid.routes.runtime import ControllerSession

ROOM_OASIS = 0xD48E
ROOM_WEST_SAND = 0xD461
ROOM_LONELY_CRAB = 0xD252
ROOM_CRAB_HOLE = 0xD21C

# Enemy-projectile drop slots (WRAM Bank $7E, 18 slots, stride 2 bytes).
_EPROJ_ID = 0x1997
_EPROJ_PRE = 0x1A03
_EPROJ_X = 0x1A4B
_EPROJ_Y = 0x1A93
_EPROJ_INSTR = 0x1B47
_EPROJ_DROP_ID = 0xF345
_PRE_PENDING = 0xEFDF
_INSTR_COLLECTED = 0xECA7


def classify_drop_instr(instr: int) -> str:
    """Decode a Super Metroid ``0xF345`` drop projectile instruction pointer."""
    if 0xEDDD <= instr <= 0xEDEA:
        return "S"
    if 0xEDEB <= instr <= 0xEE0F:
        return "PB"
    if 0xEDB9 <= instr <= 0xEDDC:
        return "M"
    if 0xEDA3 <= instr <= 0xEDB8:
        return "bE"
    if 0xED8D <= instr <= 0xEDA2:
        return "sE"
    return f"0x{instr:04X}"


def scan_enemy_drops(env) -> tuple[bool, list[tuple[int, int, int, str]]]:
    """Return ``(has_pending_smoke, [(slot, x, y, kind), ...])`` for live ``0xF345`` drops."""
    pending = False
    drops: list[tuple[int, int, int, str]] = []
    for slot in range(18):
        if read_wram_u16(env, _EPROJ_ID + 2 * slot) != _EPROJ_DROP_ID:
            continue
        pre = read_wram_u16(env, _EPROJ_PRE + 2 * slot)
        instr = read_wram_u16(env, _EPROJ_INSTR + 2 * slot)
        if instr == _INSTR_COLLECTED:
            continue
        if pre == _PRE_PENDING or instr < 0xED8D:
            pending = True
            continue
        x = read_wram_u16(env, _EPROJ_X + 2 * slot)
        y = read_wram_u16(env, _EPROJ_Y + 2 * slot)
        drops.append((slot, x, y, classify_drop_instr(instr)))
    return pending, drops


def collect_drops(
    session: ControllerSession,
    *,
    want_kinds: tuple[str, ...],
    label: str,
    max_frames: int = 65,
    x_bounds: tuple[int, int] = (24, 232),
    y_bounds: tuple[int, int] = (64, 960),
) -> bool:
    """Wait for pending smoke to resolve and collect any matching ``0xF345`` drops in bounds."""
    env = session.env
    room0 = session.state.room_id
    got = False
    for _ in range(max_frames):
        st = session.state
        if st.room_id != room0 or st.health <= 0:
            break
        pending, drops = scan_enemy_drops(env)
        wanted = [
            d for d in drops
            if d[3] in want_kinds
            and x_bounds[0] <= d[1] <= x_bounds[1]
            and y_bounds[0] <= d[2] <= y_bounds[1]
        ]
        if wanted:
            _, dx, dy, _ = min(wanted, key=lambda d: abs(d[1] - st.samus_x) + abs(d[2] - st.samus_y))
            btns = list(moonwalk_steer(st, dx, tol=3, dash=abs(dx - st.samus_x) > 12))
            if dy < st.samus_y - 12 and (
                st.vertical_direction == 0 or (st.vertical_direction == 1 and st.samus_y > dy - 6)
            ):
                btns.append("A")
            hold(session, 1, *btns, reason=f"{label}_grab")
            got = True
            continue
        if not pending:
            return got
        hold(session, 1, reason=f"{label}_wait")
    return got


def _normalize_entry_if_needed(session: ControllerSession, *, label: str) -> None:
    """Stand and select beam ONLY when arriving morphed, crouched, or with a secondary weapon."""
    st = session.state
    if is_morph(st.pose) or st.pose in CROUCH_POSES:
        stand_fully(session, label=f"{label}_stand")
    if session.state.selected_item != 0:
        ensure_beam_ready(session, label=f"{label}_beam")


def _shoot_slot_and_grab(
    session: ControllerSession,
    slot: int,
    *,
    label: str,
    want_e: bool = False,
    max_shoot: int = 55,
    x_bounds: tuple[int, int] = (24, 232),
    y_bounds: tuple[int, int] = (64, 960),
) -> bool:
    killed = False
    for f in range(max_shoot):
        en = next((e for e in list_enemies(session) if e.slot == slot), None)
        if en is None:
            killed = True
            break
        st = session.state
        dx = en.x - st.samus_x
        dy = en.y - st.samus_y
        adx = abs(dx)
        aim_left = dx < 0
        if st.vertical_direction == 0 and st.facing_left != aim_left:
            hold(session, 1, "LEFT" if aim_left else "RIGHT", reason=f"{label}_face")
            continue
        if adx <= 18 and dy < -10:
            aim: tuple[str, ...] = ("UP",)
        elif -18 <= dy <= 10:
            aim = ()
        elif dy > 10 and adx > dy + 26:
            aim = ("DOWN",)
        elif dy > 6:
            aim = ("L",)
        else:
            aim = ("R",)
        hold(session, 1, *aim, *(("X",) if f % 4 == 0 else ()), reason=f"{label}_shot")
    stand_fully(session, label=f"{label}_stand")
    if killed:
        kinds = ["S"]
        if session.state.power_bombs < session.state.max_power_bombs:
            kinds.append("PB")
        if want_e and session.state.health < 300:
            kinds.append("bE")
        collect_drops(
            session,
            want_kinds=tuple(kinds),
            label=f"{label}_drop",
            max_frames=50,
            x_bounds=x_bounds,
            y_bounds=y_bounds,
        )
    return killed


def _land_on(
    session: ControllerSession,
    x_lo: int,
    x_hi: int,
    y_lo: int,
    y_hi: int,
    guide_x: int,
    *,
    label: str,
    timeout: int = 120,
) -> bool:
    last_y, stall = -1, 0
    for _ in range(timeout):
        st = session.state
        if st.samus_y > y_hi + 20:
            return False
        if x_lo <= st.samus_x <= x_hi and y_lo <= st.samus_y <= y_hi and st.vertical_direction == 0:
            return True
        stall = stall + 1 if (st.vertical_direction == 0 and st.samus_y == last_y) else 0
        last_y = st.samus_y
        keys = moonwalk_steer(st, guide_x, tol=4, dash=abs(guide_x - st.samus_x) > 18)
        if stall >= 8:
            hold(session, 4, *(keys or ("LEFT",)), "A", reason=f"{label}_hop")
            stall = 0
            continue
        hold(session, 1, *keys, reason=label)
    return False


def _drop_to_kassiuz_bottom_sill(session: ControllerSession, *, label: str) -> None:
    """Fast free-fall down Kassiuz shafts onto the bottom-west door sill (x<=58, y=907)."""
    last_y, stall = -1, 0
    for _ in range(280):
        st = session.state
        y = st.samus_y
        if y >= 895 and st.vertical_direction == 0:
            break
        stall = stall + 1 if (st.vertical_direction == 0 and y == last_y) else 0
        last_y = y
        if y < 340:
            gx = 160
        elif y < 605:
            gx = 88
        else:
            gx = 46
        keys = moonwalk_steer(st, gx, tol=5, dash=True)
        if stall >= 6:
            hold(session, 4, *(keys or ("LEFT",)), "A", reason=f"{label}_dhop")
            stall = 0
            continue
        hold(session, 1, *keys, reason=f"{label}_drop")
    if session.state.samus_y > 910:
        fly_gates(session, [(48, 900)], label=f"{label}_sill", fall_speed=1, allowed_rooms=(ROOM_KASSIUZ,))
        for _ in range(30):
            if session.state.vertical_direction == 0 and session.state.samus_y <= 910:
                break
            hold(session, 1, *moonwalk_steer(session.state, 46, tol=4, dash=False), reason=f"{label}_sill_land")


def _exit_kassiuz_bottom_west(session: ControllerSession, *, label: str) -> SuperMetroidState:
    """Exit Kassiuz bottom-west door grounded into 0xD340 (728,395)."""
    prev_x, stall = -1, 0
    for f in range(180):
        st = session.state
        if st.room_id == ROOM_PLASMA_SPARK or st.game_state != 8 or st.door_transition:
            return wait_ordinary_room(session, ROOM_PLASMA_SPARK, settle_frames=280, label=label)
        if st.vertical_direction == 0 and not st.facing_left:
            hold(session, 1, "LEFT", reason=f"{label}_turn")
            continue
        stall = stall + 1 if st.samus_x == prev_x else 0
        prev_x = st.samus_x
        if stall >= 8:
            hold(session, 2, "L", "X", reason=f"{label}_clear_l")
            hold(session, 3, "L", reason=f"{label}_clear_w")
            hold(session, 2, "L", "X", reason=f"{label}_clear_l2")
            if session.state.samus_x == prev_x:
                hold(session, 5, "LEFT", "B", "A", reason=f"{label}_clear_hop")
            stall = 0
            continue
        shoot = (880 <= st.samus_y <= 920) and (f % 6 == 0)
        hold(session, 1, "LEFT", "B", *(("X",) if shoot else ()), reason=f"{label}_exit")
    raise TimeoutError(f"{label}: missed bottom-west door at ({session.state.samus_x},{session.state.samus_y})")


def play_plasma_tutorial_return(session: ControllerSession) -> SuperMetroidState:
    """r225 (0xD27E -> 0xD387): sweep Puyos with Plasma and collect any S / PB drops before exiting west."""
    label = "plasma_tutorial_return"
    require_room(session, ROOM_PLASMA_TUTORIAL, label)
    _normalize_entry_if_needed(session, label=label)
    ensure_beam_ready(session, label=label)
    want_s = session.state.super_missiles < 2
    want_pb = session.state.power_bombs < session.state.max_power_bombs

    for f in range(95):
        st = session.state
        if st.room_id == ROOM_KASSIUZ or st.game_state != 8 or st.door_transition:
            return wait_ordinary_room(session, ROOM_KASSIUZ, settle_frames=280, label=label)
        if not list_enemies(session):
            break
        if st.vertical_direction == 0 and not st.facing_left:
            hold(session, 1, "LEFT", reason=f"{label}_turn")
            continue
        if st.samus_x <= 136:
            hold(session, 1, "L", *(("X",) if f % 4 == 0 else ()), reason=f"{label}_shoot")
        else:
            hold(session, 1, "LEFT", "B", "L", *(("X",) if f % 5 == 0 else ()), reason=f"{label}_run")

    if want_s or want_pb:
        kinds: list[str] = []
        if session.state.super_missiles < 2:
            kinds.append("S")
        if session.state.power_bombs < session.state.max_power_bombs:
            kinds.append("PB")
        if kinds:
            collect_drops(
                session,
                want_kinds=tuple(kinds),
                label=label,
                max_frames=70,
                x_bounds=(40, 200),
                y_bounds=(90, 175),
            )
    stand_fully(session, label=f"{label}_stand")
    return beam_door_exit(
        session,
        ROOM_KASSIUZ,
        "LEFT",
        label=label,
        shoot_y=(96, 152),
        allowed_rooms=(ROOM_PLASMA_TUTORIAL, ROOM_KASSIUZ),
    )


def play_kassiuz_return(session: ControllerSession, *, min_supers: int = 1) -> SuperMetroidState:
    """r226 (0xD387 -> 0xD340): fast free-fall when S >= min_supers, else harvest up to 3 Hirus en route."""
    label = "kassiuz_return"
    require_room(session, ROOM_KASSIUZ, label)
    _normalize_entry_if_needed(session, label=label)
    ensure_beam_ready(session, label=label)

    if session.state.super_missiles < min_supers:
        fly_gates(session, [(120, 128)], label=f"{label}_to_s0", fall_speed=1, x_tol=12, allowed_rooms=(ROOM_KASSIUZ,))
        if _land_on(session, 80, 130, 164, 178, guide_x=114, label=f"{label}_land0", timeout=45):
            _shoot_slot_and_grab(session, 0, label=f"{label}_s0", x_bounds=(64, 152), y_bounds=(64, 225))

    if session.state.super_missiles < min_supers:
        if _land_on(session, 128, 176, 448, 468, guide_x=156, label=f"{label}_to_s1"):
            _shoot_slot_and_grab(session, 1, label=f"{label}_s1", x_bounds=(112, 200), y_bounds=(380, 500))

    if session.state.super_missiles < min_supers:
        if _land_on(session, 80, 128, 688, 708, guide_x=104, label=f"{label}_to_s2"):
            _shoot_slot_and_grab(session, 2, label=f"{label}_s2", x_bounds=(64, 152), y_bounds=(620, 740))

    _drop_to_kassiuz_bottom_sill(session, label=label)
    return _exit_kassiuz_bottom_west(session, label=label)


def play_plasma_spark_return_reliable(
    session: ControllerSession,
    *,
    max_refarm_cycles: int = 12,
) -> SuperMetroidState:
    """r227 (0xD340 -> 0xD408): zero-overhead when S>=1; en-route s8/s7 Hiru harvest + bounded Kassiuz bounce when S==0."""
    label = "plasma_spark_return_reliable"
    require_room(session, ROOM_PLASMA_SPARK, label)
    _normalize_entry_if_needed(session, label=label)
    if session.state.super_missiles >= 1:
        return play_plasma_spark_return(session)
    ensure_beam_ready(session, label=label)

    for cycle in range(max_refarm_cycles + 1):
        if session.state.super_missiles >= 1:
            return play_plasma_spark_return(session)

        # S == 0: climb east shaft up to band floor and harvest s8 Hiru EN ROUTE (zero backtracking!).
        _fly(session, ((646, None), (584, 218), (632, 212)), label=f"{label}_s8_up", fall_speed=1)
        if _land_on(session, 588, 660, 210, 232, guide_x=632, label=f"{label}_s8_land", timeout=40):
            _shoot_slot_and_grab(session, 8, label=f"{label}_s8", want_e=True, x_bounds=(560, 690), y_bounds=(140, 260))

        if session.state.super_missiles >= 1:
            _fly(session, ((700, 205), (695, 120), (400, 110)), label=f"{label}_cont_s8", fall_speed=1)
            break

        # Still S == 0: climb notch to top corridor and harvest s7 Hiru (480,172) EN ROUTE.
        _fly(session, ((700, 205), (695, 120), (464, 120)), label=f"{label}_s7_up", fall_speed=1)
        if _land_on(session, 448, 508, 148, 166, guide_x=464, label=f"{label}_s7_land", timeout=50):
            _shoot_slot_and_grab(session, 7, label=f"{label}_s7", want_e=True, x_bounds=(430, 520), y_bounds=(90, 190))

        if session.state.super_missiles >= 1:
            _fly(session, ((400, 110),), label=f"{label}_cont_s7", fall_speed=1)
            break

        if cycle >= max_refarm_cycles:
            raise RuntimeError(f"{label}: still S=0 after {max_refarm_cycles} refarm cycles")

        # Bounded Kassiuz s2 bounce: drop down notch c41 (x=668) into r12..14 corridor (y=192..239),
        # cross west over r15 c37..40 (x=592..655) into open shaft c34..36 (x=560), then drop to r22..25 -> 0xD387!
        _fly(session, ((668, 118),), label=f"{label}_back_notch", fall_speed=1)
        for _ in range(80):
            st = session.state
            if st.samus_y >= 198:
                break
            hold(session, 1, *moonwalk_steer(st, 668, tol=4, dash=False), reason=f"{label}_bn_drop")
        gates = [(684, 212), (616, 212), (560, 214)] if (session.state.samus_x >= 655 and session.state.samus_y >= 232) else [(616, 212), (560, 214)]
        fly_gates(session, gates, label=f"{label}_bn_shaft", fall_speed=1, x_tol=10, timeout=260, allowed_rooms=(ROOM_PLASMA_SPARK,))
        for _ in range(320):
            st = session.state
            if 350 <= st.samus_y <= 405 and st.samus_x >= 655 and st.vertical_direction == 0:
                break
            if st.samus_y > 406:
                # Fell below r26 (y=395) in c34..39 shaft: fly_gates advances to (675,382) the EXACT frame y<=382 (never re-ascends shaft!).
                fly_gates(session, [(572, 382), (675, 382)], label=f"{label}_back_rec", fall_speed=1, x_tol=16, timeout=360, allowed_rooms=(ROOM_PLASMA_SPARK,))
                continue
            if st.samus_y < 325:
                if st.samus_x > 584:
                    rg = [(684, 212), (616, 212), (560, 214)] if (st.samus_x >= 655 and st.samus_y >= 232) else [(560, 214)]
                    fly_gates(session, rg, label=f"{label}_bn_re", fall_speed=1, x_tol=10, timeout=220, allowed_rooms=(ROOM_PLASMA_SPARK,))
                    continue
                keys = ("LEFT",) if st.samus_x > 564 else ("RIGHT",) if st.samus_x < 554 else ()
                hold(session, 1, *keys, reason=f"{label}_back_shaft")
                continue
            hold(session, 1, "RIGHT", "B", reason=f"{label}_back_east")
        beam_door_exit(
            session, ROOM_KASSIUZ, "RIGHT", label=f"{label}_bin",
            shoot_y=(360, 415), allowed_rooms=(ROOM_PLASMA_SPARK, ROOM_KASSIUZ),
        )
        fly_gates(session, [(160, 680), (104, 680)], label=f"{label}_rf2_up", fall_speed=1, x_tol=10, allowed_rooms=(ROOM_KASSIUZ,))
        if _land_on(session, 80, 132, 688, 708, guide_x=104, label=f"{label}_rf2_land", timeout=40):
            _shoot_slot_and_grab(session, 2, label=f"{label}_rf2", want_e=True, x_bounds=(64, 152), y_bounds=(620, 740))
        _drop_to_kassiuz_bottom_sill(session, label=f"{label}_rf2_drop")
        _exit_kassiuz_bottom_west(session, label=f"{label}_bout")

    if session.state.super_missiles < 1:
        raise RuntimeError(f"{label}: reached west shaft with S=0")

    _drop_to_plasma_hatch(session, label)
    hold(session, 1, "A", reason=f"{label}_pit_jump")
    hold_until(session, lambda s: s.vertical_direction == FALLING, "A", timeout=60, reason=f"{label}_pit_jump")
    hold_until(session, lambda s: s.samus_y >= 620, "DOWN", timeout=60, reason=f"{label}_aim_down")
    ammo = session.state.super_missiles
    hold_until(session, lambda s: s.super_missiles < ammo, "DOWN", "X", timeout=8, reason=f"{label}_open_hatch")
    for _ in range(160):
        st = session.state
        if st.room_id == ROOM_TOILET_BOWL or st.game_state != 8 or st.door_transition:
            return wait_ordinary_room(session, ROOM_TOILET_BOWL, settle_frames=280, label=label)
        hold(session, 1, "DOWN", reason=f"{label}_fall_hatch")
    raise TimeoutError(f"{label}: missed bottom hatch: {session.state}")


def play_toilet_bowl_drop(session: ControllerSession) -> SuperMetroidState:
    """r228 (0xD408 -> 0xD48E): straight vertical drop down Maridia tube."""
    label = "toilet_bowl_drop"
    require_room(session, ROOM_TOILET_BOWL, label)
    for _ in range(420):
        st = session.state
        if st.room_id == ROOM_OASIS or st.game_state != 8 or st.door_transition:
            return wait_ordinary_room(session, ROOM_OASIS, settle_frames=280, label=label)
        keys = ("LEFT",) if st.samus_x > 132 else ("RIGHT",) if st.samus_x < 124 else ()
        hold(session, 1, *keys, reason=label)
    raise TimeoutError(f"{label}: missed bottom door at ({session.state.samus_x},{session.state.samus_y})")


def play_oasis_to_west_sand(session: ControllerSession) -> SuperMetroidState:
    """r229 (0xD48E -> 0xD461): drop around r8 block, through r14 chute, bomb r21 c4..5, exit west."""
    label = "oasis_to_west_sand"
    require_room(session, ROOM_OASIS, label)
    bombed = False
    for f in range(360):
        st = session.state
        if st.room_id == ROOM_WEST_SAND or st.game_state != 8 or st.door_transition:
            return wait_ordinary_room(session, ROOM_WEST_SAND, settle_frames=280, label=label)
        y = st.samus_y
        if y < 140:
            keys = ("LEFT",) if st.samus_x > 84 else ("RIGHT",) if st.samus_x < 72 else ()
            hold(session, 1, *keys, reason=f"{label}_top")
            continue
        if y < 240:
            keys = ("LEFT",) if st.samus_x > 132 else ("RIGHT",) if st.samus_x < 124 else ()
            hold(session, 1, *keys, reason=f"{label}_chute")
            continue
        if y < 345:
            if not is_morph(st.pose):
                morph_pose_confirmed(session, label=f"{label}_morph")
                continue
            if st.selected_item != 0:
                fast_select_weapon(session, 0, label=f"{label}_beam")
                continue
            if abs(st.samus_x - 80) > 6:
                hold(session, 1, "LEFT" if st.samus_x > 80 else "RIGHT", reason=f"{label}_roll_b")
                continue
            hold(session, 1, *(("X",) if (not bombed or f % 24 == 0) else ()), reason=f"{label}_bomb")
            bombed = True
            continue
        break
    stand_fully(session, label=f"{label}_stand")
    ensure_beam_ready(session, label=f"{label}_exit_beam")
    return beam_door_exit(
        session, ROOM_WEST_SAND, "LEFT", label=label, shoot_y=(350, 412),
        allowed_rooms=(ROOM_OASIS, ROOM_WEST_SAND),
    )


def play_west_sand_direct(session: ControllerSession) -> SuperMetroidState:
    """r230 (0xD461 -> 0xD252): Gravity + Space Jump glide west over quicksand (retires static override)."""
    label = "west_sand_direct"
    require_room(session, ROOM_WEST_SAND, label)
    _normalize_entry_if_needed(session, label=label)
    ensure_beam_ready(session, label=label)
    _glide(
        session,
        target_x=48,
        cruise_y=126,
        done=lambda s: s.samus_x <= 72 or s.room_id == ROOM_LONELY_CRAB or s.door_transition != 0,
        label=f"{label}_glide",
        hop=10,
        timeout=560,
    )
    return beam_door_exit(
        session, ROOM_LONELY_CRAB, "LEFT", label=label, shoot_y=(96, 154), keep_y=128,
        allowed_rooms=(ROOM_WEST_SAND, ROOM_LONELY_CRAB),
    )


def play_lonely_crab_direct(session: ControllerSession) -> SuperMetroidState:
    """r231 (0xD252 -> 0xD21C): sprint west, 1-shotting ceiling Sciser if PB < max."""
    label = "lonely_crab_direct"
    require_room(session, ROOM_LONELY_CRAB, label)
    _normalize_entry_if_needed(session, label=label)
    ensure_beam_ready(session, label=label)
    if session.state.power_bombs < session.state.max_power_bombs:
        for f in range(45):
            st = session.state
            if st.room_id == ROOM_CRAB_HOLE or st.door_transition:
                return wait_ordinary_room(session, ROOM_CRAB_HOLE, settle_frames=280, label=label)
            if not list_enemies(session):
                break
            if st.vertical_direction == 0 and not st.facing_left:
                hold(session, 1, "LEFT", reason=f"{label}_turn")
                continue
            hold(session, 1, "LEFT", "B", "R", *(("X",) if f % 4 == 0 else ()), reason=f"{label}_shoot")
        if session.state.power_bombs < session.state.max_power_bombs:
            collect_drops(
                session, want_kinds=("PB",), label=f"{label}_pb",
                max_frames=45, x_bounds=(40, 210), y_bounds=(80, 165),
            )
    return beam_door_exit(
        session, ROOM_CRAB_HOLE, "LEFT", label=label, shoot_y=(96, 152),
        allowed_rooms=(ROOM_LONELY_CRAB, ROOM_CRAB_HOLE),
    )


def play_crab_hole_direct(session: ControllerSession) -> SuperMetroidState:
    """r232-234 collapsed (0xD21C -> 0xCF80): skip Crab Tunnel detour, drop morph chute, top PB if needed, exit west."""
    label = "crab_hole_direct"
    require_room(session, ROOM_CRAB_HOLE, label)
    _normalize_entry_if_needed(session, label=label)
    ensure_beam_ready(session, label=label)
    for _ in range(280):
        st = session.state
        if st.room_id == ROOM_BOYON_GATE or st.game_state != 8 or st.door_transition:
            return wait_ordinary_room(session, ROOM_BOYON_GATE, settle_frames=280, label=label)
        y = st.samus_y
        if y < 170:
            hold(session, 1, *moonwalk_steer(st, 168, tol=6, dash=True), reason=f"{label}_ledge")
            continue
        if y < 325:
            if not is_morph(st.pose):
                morph_pose_confirmed(session, label=f"{label}_morph")
                continue
            keys = ("LEFT",) if st.samus_x > 130 else ("RIGHT",) if st.samus_x < 126 else ()
            hold(session, 1, *keys, reason=f"{label}_chute")
            continue
        break
    stand_fully(session, label=f"{label}_stand")
    if session.state.power_bombs < session.state.max_power_bombs:
        for _ in range(50):
            if session.state.vertical_direction == 0 and session.state.samus_y >= 390:
                break
            hold(session, 1, reason=f"{label}_land")
        for f in range(45):
            en = next((e for e in list_enemies(session) if e.slot == 3), None)
            if en is None:
                break
            st = session.state
            aim_left = en.x < st.samus_x
            if st.vertical_direction == 0 and st.facing_left != aim_left:
                hold(session, 1, "LEFT" if aim_left else "RIGHT", reason=f"{label}_s3_face")
                continue
            hold(session, 1, "L", *(("X",) if f % 4 == 0 else ()), reason=f"{label}_s3_shoot")
        collect_drops(
            session, want_kinds=("PB",), label=f"{label}_s3_pb",
            max_frames=45, x_bounds=(40, 210), y_bounds=(340, 455),
        )
    fly_gates(session, [(38, 384)], label=f"{label}_sill", fall_speed=1, x_tol=8, allowed_rooms=(ROOM_CRAB_HOLE,))
    return beam_door_exit(
        session, ROOM_BOYON_GATE, "LEFT", label=label, shoot_y=(352, 412), keep_y=392,
        allowed_rooms=(ROOM_CRAB_HOLE, ROOM_BOYON_GATE),
    )


def play_boyon_gate_reliable(
    session: ControllerSession,
    *,
    min_energy: int = 215,
    target_energy: int = 255,
    max_farm_frames: int = 3600,
) -> SuperMetroidState:
    """r235 (0xCF80 -> 0xA6A1): zero-overhead when S>=1 and E>=min_energy; bounded Zebbo S/HP refill otherwise."""
    label = "boyon_gate_reliable"
    require_room(session, ROOM_BOYON_GATE, label)
    _normalize_entry_if_needed(session, label=label)
    if session.state.super_missiles >= 1 and session.state.health >= min_energy:
        return play_boyon_gate_with_super(session)

    ensure_beam_ready(session, label=f"{label}_beam")
    # Fly onto flat solid perch c40 (x=640..646, y=139), strictly >=34px from s8 pipe x=680 so s8 spawns non-stop!
    fly_gates(session, [(776, 100), (644, 104)], label=f"{label}_to_pipe", fall_speed=2, x_tol=8, timeout=300, allowed_rooms=(ROOM_BOYON_GATE,))
    for _ in range(45):
        if session.state.vertical_direction == 0 and 640 <= session.state.samus_x <= 646 and session.state.samus_y <= 146:
            break
        hold(session, 1, *moonwalk_steer(session.state, 643, tol=3, dash=False), reason=f"{label}_land")

    want_e = min(target_energy, session.state.max_health)
    extra_hp_frames = 0
    for f in range(max_farm_frames):
        st = session.state
        if st.super_missiles >= 1 and (st.health >= want_e or extra_hp_frames >= 220):
            break
        if st.super_missiles >= 1:
            extra_hp_frames += 1
        if st.health <= 0:
            raise RuntimeError(f"{label}: Samus died farming Zebbo")
        # Scan drops BEFORE pit recovery so drops inside c42 pipe (x=680, y~155..185) are grabbed instead of aborted!
        _, drops = scan_enemy_drops(session.env)
        kinds = []
        if st.super_missiles < 1:
            kinds.append("S")
        if st.health < want_e:
            kinds.extend(("bE", "sE"))
        if st.power_bombs < st.max_power_bombs:
            kinds.append("PB")
        want = [
            d for d in drops
            if d[3] in kinds
            and 636 <= d[1] <= 712 and 64 <= d[2] <= 192
        ]
        if want:
            _, dx, dy, _ = min(want, key=lambda d: abs(d[1] - st.samus_x) + abs(d[2] - st.samus_y))
            btns = list(moonwalk_steer(st, dx, tol=3, dash=abs(dx - st.samus_x) > 12))
            cross_pit = st.samus_y > 146 and abs(dx - st.samus_x) > 14
            if (dy < st.samus_y - 10 or cross_pit) and (
                st.vertical_direction == 0 or (st.vertical_direction == 1 and st.samus_y > min(dy - 6, 112))
            ):
                btns.append("A")
            hold(session, 1, *btns, reason=f"{label}_zgrab")
            continue
        if st.samus_y > 146:
            if st.vertical_direction == 0:
                hold(session, 1, reason=f"{label}_zrel")
                hold(session, 12, "A", reason=f"{label}_zup_pit")
            elif st.samus_y > 126:
                hold(session, 1, "A", reason=f"{label}_zrise")
            else:
                hold(session, 1, *moonwalk_steer(st, 643, tol=3, dash=False), reason=f"{label}_zair")
            continue
        if st.samus_x < 636:
            # Never get trapped west of tall r8 c37..38 wall (x=592..623): fly cleanly over it back to c40..41!
            fly_gates(session, [(610, 90), (644, 100)], label=f"{label}_zover", fall_speed=2, x_tol=8, timeout=160, allowed_rooms=(ROOM_BOYON_GATE,))
            continue
        if abs(st.samus_x - 643) > 3:
            hold(session, 1, *moonwalk_steer(st, 643, tol=3, dash=False), reason=f"{label}_zpos")
            continue
        zebs = [e for e in list_enemies(session) if e.enemy_id == 0xF1D3 and e.y < 185 and 636 <= e.x <= 720]
        if zebs:
            z = min(zebs, key=lambda e: abs(e.x - st.samus_x))
            dx = z.x - st.samus_x
            dy = z.y - st.samus_y
            if abs(dx) <= 22 and dy < -10:
                hold(session, 1, "UP", *(("X",) if f % 4 == 0 else ()), reason=f"{label}_zup")
                continue
            aim_left = dx < 0
            if st.vertical_direction == 0 and st.facing_left != aim_left:
                hold(session, 1, "LEFT" if aim_left else "RIGHT", reason=f"{label}_zface")
                continue
            aim: tuple[str, ...] = ("R",) if dy < -14 else (("L",) if dy > 14 else ())
            hold(session, 1, *aim, *(("X",) if f % 4 == 0 else ()), reason=f"{label}_zshoot")
        else:
            hold(session, 1, reason=f"{label}_zwait")

    if session.state.super_missiles < 1:
        raise RuntimeError(
            f"{label}: Zebbo farm did not yield S>=1 in {max_farm_frames}f at ({session.state.samus_x},{session.state.samus_y})"
        )

    # Clear r8 c37..38 tall wall (x=592..623, top y=128 -> fly at y<=92!) before heading west into tunnel x=430!
    fly_gates(session, [(646, 90), (540, 92), (430, 114)], label=f"{label}_exit_farm", fall_speed=2, x_tol=14, timeout=300, allowed_rooms=(ROOM_BOYON_GATE,))
    for _ in range(40):
        if session.state.vertical_direction == 0:
            break
        hold(session, 1, *moonwalk_steer(session.state, 410, tol=8, dash=False), reason=f"{label}_land_tun")
    for _ in range(100):
        st = session.state
        dx = 378 - st.samus_x
        seated = abs(dx) <= 3 and st.vertical_direction == 0
        if seated and st.facing_right and st.movement_type == 0 and st.selected_item == 2:
            break
        if st.selected_item != 2:
            fast_select_weapon(session, 2, label=f"{label}_sel_s")
            continue
        keys = ("LEFT",) if dx < -3 else (("RIGHT",) if dx > 3 or (seated and st.facing_left) else ())
        hold(session, 1, *keys, reason=f"{label}_line_up")
    ammo = session.state.super_missiles
    hold(session, 1, "UP", reason=f"{label}_aim")
    for _ in range(12):
        if session.state.super_missiles < ammo:
            break
        hold(session, 1, "UP", "X", reason=f"{label}_gshot")
    for _ in range(100):
        if session.state.samus_x <= 265:
            break
        hold(session, 1, "LEFT", "B", reason=f"{label}_cross")
    fly_gates(session, [(92, 130)], label=f"{label}_sand", fall_speed=1, x_tol=10, timeout=220, allowed_rooms=(ROOM_BOYON_GATE,))
    for _ in range(180):
        st = session.state
        if st.samus_y >= 350:
            break
        keys = ("RIGHT",) if st.samus_x < 86 else ("LEFT",) if st.samus_x > 90 else ()
        hold(session, 1, *keys, reason=f"{label}_drop")
    ensure_beam_ready(session, label=f"{label}_end_beam")
    return beam_door_exit(
        session, ROOM_WAREHOUSE, "RIGHT", label=label,
        shoot_y=(375, 412), allowed_rooms=(ROOM_BOYON_GATE, ROOM_WAREHOUSE),
    )


__all__ = [
    "ROOM_CRAB_HOLE",
    "ROOM_LONELY_CRAB",
    "ROOM_OASIS",
    "ROOM_WEST_SAND",
    "classify_drop_instr",
    "collect_drops",
    "play_boyon_gate_reliable",
    "play_crab_hole_direct",
    "play_kassiuz_return",
    "play_lonely_crab_direct",
    "play_oasis_to_west_sand",
    "play_plasma_spark_return_reliable",
    "play_plasma_tutorial_return",
    "play_toilet_bowl_drop",
    "play_west_sand_direct",
    "scan_enemy_drops",
]
