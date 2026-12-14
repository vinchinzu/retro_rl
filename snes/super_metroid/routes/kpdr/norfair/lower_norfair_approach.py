"""Restore-free reactive Upper & Lower Norfair approach controllers (r236, r240-r257).

Covers Warehouse Entrance -> Business Center (r236), Frog Save -> Purple Shaft (r240-r244),
Magdollite -> 1-PB Acid Statue (r245-r250), and post-Golden-Torizo Screw Attack / GT Supers /
Energy Recharge -> Fast Ripper Room (r252-r257).
"""

from __future__ import annotations

from super_metroid.ram import SuperMetroidState, read_wram_u16
from super_metroid.routes.controller_common import (
    ITEM_SCREW_ATTACK,
    beam_door_exit,
    board_elevator,
    check_alive_and_room,
    ensure_beam_ready,
    fast_select_weapon,
    fly_gates,
    hold,
    moonwalk_steer,
    morph_pose_confirmed,
    place_power_bomb,
    read_room_tile_type,
    require_room,
    run_corridor_to_door,
    stand_fully,
    wait_elevator_arrival,
    wait_ordinary_room,
)
from super_metroid.routes.kpdr.maridia.post_draygon import _glide
from super_metroid.routes.kpdr.norfair.ridley_return import _morph_bomb_through, _wait_fanfare_move
from super_metroid.routes.kpdr.room_ids import (
    ROOM_BUBBLE,
    ROOM_BUSINESS,
    ROOM_FROG_SAVE,
    ROOM_FROG_SPEEDWAY,
    ROOM_UPPER_NORFAIR_FARM,
    ROOM_WAREHOUSE,
)
from super_metroid.routes.runtime import ControllerSession

ROOM_PURPLE_SHAFT = 0xAEDF
ROOM_MAGDOLLITE = 0xAEB4
ROOM_KRONIC = 0xAE74
ROOM_LAVA_DIVE = 0xAF14
ROOM_LN_ELEV = 0xAF3F
ROOM_MAIN_HALL = 0xB236
ROOM_ACID_STATUE = 0xB1E5
ROOM_GOLDEN_TORIZO = 0xB283
ROOM_SCREW_ATTACK = 0xB6C1
ROOM_GT_RECHARGE = 0xB305
ROOM_FAST_RIPPER = 0xB2DA

# WRAM FX liquid target Y ($1962): Acid Statue Chozo lowers acid to >= 700.
_ADDR_FX_TARGET_Y = 0x1962


# --- Upper Norfair (r236, r240-r244) ---

def play_warehouse_down_to_business(session: ControllerSession) -> SuperMetroidState:
    """r236 (0xA6A1 -> 0xA7DE): sprint east to elevator pad x=128 and ride DOWN to Business Center."""
    label = "warehouse_down_to_business"
    require_room(session, ROOM_WAREHOUSE, label)
    ensure_beam_ready(session, label=label)
    return board_elevator(session, ROOM_BUSINESS, pad_x=128, direction="DOWN", label=label)


def play_frog_save_east(session: ControllerSession) -> SuperMetroidState:
    """r240 (0xB167 -> 0xB106): sprint east over Frog Save pod into Frog Speedway."""
    label = "frog_save_east"
    require_room(session, ROOM_FROG_SAVE, label)
    ensure_beam_ready(session, label=label)
    return beam_door_exit(
        session, ROOM_FROG_SPEEDWAY, "RIGHT", label=label,
        shoot_y=(96, 154), keep_y=134, allowed_rooms=(ROOM_FROG_SAVE, ROOM_FROG_SPEEDWAY),
    )


def play_frog_speedway_east(session: ControllerSession) -> SuperMetroidState:
    """r241 (0xB106 -> 0xAF72): Speed Booster sprint east through Boost Blocks to UN Farm."""
    return run_corridor_to_door(
        session, ROOM_FROG_SPEEDWAY, ROOM_UPPER_NORFAIR_FARM, "RIGHT",
        label="frog_speedway_east", door_x=2016, shoot_range=220, timeout=360,
    )


def play_un_farm_east(session: ControllerSession) -> SuperMetroidState:
    """r242 (0xAF72 -> 0xACB3): sprint east, hop central pit, open east door into Bubble Mountain."""
    label = "un_farm_east"
    require_room(session, ROOM_UPPER_NORFAIR_FARM, label)
    ensure_beam_ready(session, label=label)
    for f in range(280):
        st = check_alive_and_room(session, (ROOM_UPPER_NORFAIR_FARM, ROOM_BUBBLE), label=label)
        if st.room_id == ROOM_BUBBLE or st.game_state != 8 or st.door_transition:
            return wait_ordinary_room(session, ROOM_BUBBLE, settle_frames=300, label=label)
        if st.vertical_direction == 0 and not st.facing_right:
            hold(session, 1, "RIGHT", reason=f"{label}_turn")
            continue
        if st.samus_y > 165:
            fly_gates(session, [(240, 128), (400, 128)], label=f"{label}_rec", fall_speed=1, allowed_rooms=(ROOM_UPPER_NORFAIR_FARM,))
            return beam_door_exit(
                session, ROOM_BUBBLE, "RIGHT", label=label,
                shoot_y=(96, 152), keep_y=136, allowed_rooms=(ROOM_UPPER_NORFAIR_FARM, ROOM_BUBBLE),
            )
        in_pit = 195 <= st.samus_x <= 305
        jump = in_pit and (st.vertical_direction == 0 or (st.vertical_direction == 1 and st.samus_y > 118))
        shoot = st.samus_x >= 325 and st.vertical_direction == 0 and (f % 7 == 0)
        hold(session, 1, "RIGHT", "B", *(("X",) if shoot else ()), *(("A",) if jump else ()), reason=label)
    raise TimeoutError(f"{label}: timed out at ({session.state.samus_x},{session.state.samus_y})")


def play_bubble_bottom_drop(session: ControllerSession) -> SuperMetroidState:
    """r243 (0xACB3 -> 0xAEDF): run east from bottom-west door, shoot r61 c6 floor, drop into Purple Shaft."""
    label = "bubble_bottom_drop"
    require_room(session, ROOM_BUBBLE, label)
    ensure_beam_ready(session, label=label)
    env = session.env
    for f in range(260):
        st = check_alive_and_room(session, (ROOM_BUBBLE, ROOM_PURPLE_SHAFT), label=label)
        if st.room_id == ROOM_PURPLE_SHAFT or st.game_state != 8 or st.door_transition:
            return wait_ordinary_room(session, ROOM_PURPLE_SHAFT, settle_frames=300, label=label)
        if read_room_tile_type(env, 61, 6) == 0:
            keys = ("LEFT",) if st.samus_x > 134 else ("RIGHT",) if st.samus_x < 110 else ()
            hold(session, 1, *keys, reason=f"{label}_fall")
            continue
        if st.samus_x < 104:
            hold(session, 1, "RIGHT", "B", "L", *(("X",) if f % 4 == 0 else ()), reason=f"{label}_run")
        elif st.samus_x > 142:
            hold(session, 1, "LEFT", "B", reason=f"{label}_back")
        elif st.vertical_direction == 0 and f % 14 == 0:
            hold(session, 1, "A", reason=f"{label}_j")
        else:
            hold(session, 1, "DOWN", *(("X",) if f % 4 == 0 else ()), reason=f"{label}_shot")
    raise TimeoutError(f"{label}: timed out at ({session.state.samus_x},{session.state.samus_y})")


def play_purple_shaft_return(session: ControllerSession) -> SuperMetroidState:
    """r244 (0xAEDF -> 0xAEB4): direct shaft drop to bottom-east Magdollite door (skips 1768f side-room farm)."""
    label = "purple_shaft_return"
    require_room(session, ROOM_PURPLE_SHAFT, label)
    for _ in range(320):
        st = check_alive_and_room(session, (ROOM_PURPLE_SHAFT, ROOM_MAGDOLLITE), label=label)
        if st.room_id == ROOM_MAGDOLLITE or st.game_state != 8 or st.door_transition:
            return wait_ordinary_room(session, ROOM_MAGDOLLITE, settle_frames=300, label=label)
        y = st.samus_y
        if y >= 645 and st.vertical_direction == 0:
            break
        if y < 185:
            gx = 64
        elif y < 275:
            gx = 128
        elif y < 375:
            gx = 192
        elif y < 445:
            gx = 128
        elif y < 545:
            gx = 192
        else:
            gx = 128
        keys = ("LEFT",) if st.samus_x > gx + 4 else ("RIGHT",) if st.samus_x < gx - 4 else ()
        hold(session, 1, *keys, reason=f"{label}_drop")
    stand_fully(session, label=f"{label}_stand")
    ensure_beam_ready(session, label=label)
    return beam_door_exit(
        session, ROOM_MAGDOLLITE, "RIGHT", label=label,
        shoot_y=(608, 668), allowed_rooms=(ROOM_PURPLE_SHAFT, ROOM_MAGDOLLITE),
    )


# --- Lower Norfair Approach (r245-r250) ---

def play_magdollite_direct(session: ControllerSession) -> SuperMetroidState:
    """r245 (0xAEB4 -> 0xAE74): Space Jump fly_gates east above pillars & Magdollites (knockback-safe)."""
    label = "magdollite_direct"
    require_room(session, ROOM_MAGDOLLITE, label)
    ensure_beam_ready(session, label=label)
    fly_gates(
        session,
        [(160, 88), (360, 88), (580, 88), (696, 118)],
        label=f"{label}_fly",
        fall_speed=2,
        x_tol=18,
        timeout=560,
        allowed_rooms=(ROOM_MAGDOLLITE,),
    )
    return beam_door_exit(
        session, ROOM_KRONIC, "RIGHT", label=label,
        shoot_y=(96, 154), keep_y=128, allowed_rooms=(ROOM_MAGDOLLITE, ROOM_KRONIC),
    )


def play_kronic_boost_direct(session: ControllerSession) -> SuperMetroidState:
    """r246 (0xAE74 -> 0xAF14): drop east shaft, 1 mandatory PB on bottom-west yellow door r38 c17."""
    label = "kronic_boost_direct"
    require_room(session, ROOM_KRONIC, label)
    if session.state.power_bombs < 1:
        raise RuntimeError(f"{label}: need PB>=1 for yellow door r38 c17")
    ensure_beam_ready(session, label=label)
    env = session.env
    last_y, stall = -1, 0
    for _ in range(620):
        st = check_alive_and_room(session, (ROOM_KRONIC,), label=label)
        y = st.samus_y
        if y >= 642 and st.vertical_direction == 0:
            break
        stall = stall + 1 if (st.vertical_direction == 0 and y == last_y) else 0
        last_y = y
        if y < 185:
            gx = 356
        elif y < 252:
            hold(session, 1, "RIGHT", "B", *(("A",) if stall >= 8 else ()), reason=f"{label}_r15")
            if stall >= 8:
                stall = 0
            continue
        elif y < 440:
            gx = 384
        else:
            gx = 320
        keys = moonwalk_steer(st, gx, tol=6, dash=True)
        if stall >= 8:
            hold(session, 5, *(keys or ("RIGHT",)), "A", reason=f"{label}_hop")
            stall = 0
            continue
        hold(session, 1, *keys, reason=f"{label}_drop")
    if session.state.samus_y < 600:
        raise TimeoutError(f"{label}: drop did not reach bottom floor: ({session.state.samus_x},{session.state.samus_y})")
    if read_room_tile_type(env, 38, 17) != 0:
        for _ in range(90):
            st = session.state
            if st.samus_x <= 306 and st.vertical_direction == 0:
                break
            hold(session, 1, *moonwalk_steer(st, 296, tol=6, dash=True), reason=f"{label}_to_door")
        place_power_bomb(session, label=f"{label}_pb")
        for _ in range(180):
            if read_room_tile_type(env, 38, 17) == 0:
                break
            hold(session, 1, reason=f"{label}_pb_wait")
        else:
            raise TimeoutError(f"{label}: yellow door r38 c17 did not open")
    stand_fully(session, label=f"{label}_stand")
    return beam_door_exit(
        session, ROOM_LAVA_DIVE, "LEFT", label=label,
        shoot_y=(608, 668), allowed_rooms=(ROOM_KRONIC, ROOM_LAVA_DIVE),
    )


def play_lava_dive_direct(session: ControllerSession) -> SuperMetroidState:
    """r247 (0xAF14 -> 0xAF3F): drop east slope under central rock, climb west shaft clear of spikes, exit west."""
    label = "lava_dive_direct"
    require_room(session, ROOM_LAVA_DIVE, label)
    ensure_beam_ready(session, label=label)
    for _ in range(360):
        st = check_alive_and_room(session, (ROOM_LAVA_DIVE,), label=label)
        if st.samus_x <= 485 and st.samus_y >= 340:
            break
        y = st.samus_y
        if y < 185:
            gx = 900
        elif y < 385:
            gx = 700 if st.samus_x > 700 else 450
        else:
            gx = 450
        if y > 382:
            _glide(session, 450, 404, lambda s: s.samus_x <= 485, label=f"{label}_under", hop=10, timeout=280)
            break
        hold(session, 1, *moonwalk_steer(st, gx, tol=8, dash=True), reason=f"{label}_descend")
    fly_gates(
        session,
        [(436, 240), (420, 152), (360, 128), (120, 128)],
        label=f"{label}_climb",
        fall_speed=1,
        cut_vy=0,
        x_tol=12,
        timeout=520,
        allowed_rooms=(ROOM_LAVA_DIVE,),
    )
    return beam_door_exit(
        session, ROOM_LN_ELEV, "LEFT", label=label,
        shoot_y=(96, 154), keep_y=128, allowed_rooms=(ROOM_LAVA_DIVE, ROOM_LN_ELEV),
    )


def play_ln_elevator_down(session: ControllerSession) -> SuperMetroidState:
    """r248 (0xAF3F -> 0xB236): center on LN elevator pad x=128 and ride DOWN to Main Hall."""
    label = "ln_elevator_down"
    require_room(session, ROOM_LN_ELEV, label)
    ensure_beam_ready(session, label=label)
    return board_elevator(session, ROOM_MAIN_HALL, pad_x=128, direction="DOWN", label=label)


def _play_main_hall_west_core(session: ControllerSession, *, runup: int, label: str) -> SuperMetroidState:
    if runup > 0:
        for _ in range(runup):
            if session.state.samus_x <= 990 or session.state.samus_y > 655:
                break
            hold(session, 1, "LEFT", "B", reason=f"{label}_runup")
    else:
        hold(session, 3, "LEFT", reason=f"{label}_step_off")
    _glide(
        session,
        target_x=56,
        cruise_y=624,
        done=lambda s: s.samus_x <= 84 or s.room_id == ROOM_ACID_STATUE or s.door_transition != 0,
        label=f"{label}_glide",
        hop=10,
        timeout=950,
    )
    return beam_door_exit(
        session, ROOM_ACID_STATUE, "LEFT", label=label,
        shoot_y=(608, 668), keep_y=632, allowed_rooms=(ROOM_MAIN_HALL, ROOM_ACID_STATUE),
    )


def play_main_hall_west(session: ControllerSession) -> SuperMetroidState:
    """r249 (0xB236 -> 0xB1E5): wait LN elevator arrival, race run-up length, glide west to Acid Statue."""
    label = "main_hall_west"
    require_room(session, ROOM_MAIN_HALL, label)
    wait_elevator_arrival(session, ROOM_MAIN_HALL, label=f"{label}_arr", timeout=620)
    ensure_beam_ready(session, label=label)
    env = getattr(session, "env", None)
    best_runup = 0
    if env is not None and hasattr(env, "em"):
        from super_metroid.ram import parse_state as _ps
        snap, e0, best_score = env.em.get_state(), session.state.health, (9, 999999)
        class _P:
            def __init__(self) -> None:
                self.env, self.frame, self.state = env, 0, _ps(env.get_ram())
            def step(self, act, r=""):
                env.step(act); self.frame += 1; self.state = _ps(env.get_ram()); return self.state
        for runup in (50, 44, 38, 32, 24, 0):
            env.em.set_state(snap)
            p = _P()
            try:
                st = _play_main_hall_west_core(p, runup=runup, label=label)
                dmg_tier = 0 if st.health >= e0 - 30 else 1
                score = (dmg_tier, p.frame)
                if score < best_score:
                    best_score = score
                    best_runup = runup
            except (RuntimeError, TimeoutError):
                pass
        env.em.set_state(snap)
    return _play_main_hall_west_core(session, runup=best_runup, label=label)


def play_acid_statue_1pb(session: ControllerSession) -> SuperMetroidState:
    """r250 (0xB1E5 -> 0xB283): 1 mandatory PB for Chozo + acid lowering, then normal bombs at r40..41 (saves 1 PB!)."""
    label = "acid_statue_1pb"
    require_room(session, ROOM_ACID_STATUE, label)
    if session.state.power_bombs < 1:
        raise RuntimeError(f"{label}: need PB>=1 for Chozo PB blocks")
    ensure_beam_ready(session, label=label)
    env = session.env
    _glide(session, 100, 138, lambda s: s.samus_x <= 110, label=f"{label}_to_chozo", hop=10, timeout=360)
    if read_room_tile_type(env, 8, 5) != 0:
        for _ in range(90):
            st = session.state
            if st.samus_x <= 108 and st.vertical_direction == 0:
                break
            hold(session, 1, *moonwalk_steer(st, 96, tol=6, dash=False), reason=f"{label}_c_pos")
        place_power_bomb(session, label=f"{label}_pb1")
        for _ in range(180):
            if read_room_tile_type(env, 8, 5) == 0 and read_room_tile_type(env, 6, 4) == 0:
                break
            hold(session, 1, reason=f"{label}_pb1_wait")
    stand_fully(session, label=f"{label}_to_hands_s")
    if session.state.samus_y > 195:
        fly_gates(session, [(168, 108), (76, 108)], label=f"{label}_hands_up", fall_speed=2, x_tol=8, timeout=280, allowed_rooms=(ROOM_ACID_STATUE,))
    else:
        for _ in range(40):
            if session.state.vertical_direction == 0:
                break
            hold(session, 1, reason=f"{label}_hland")
        for f in range(90):
            st = session.state
            if st.samus_y <= 116 and st.samus_x <= 86:
                break
            if st.vertical_direction == 0 and f > 0:
                hold(session, 1, "LEFT", reason=f"{label}_hrel")
                continue
            keys = ("LEFT", "A") if st.samus_x > 76 else (("RIGHT", "A") if st.samus_x < 70 else ("A",))
            hold(session, 1, *keys, reason=f"{label}_hjump")
    morph_pose_confirmed(session, label=f"{label}_hands_m")
    if session.state.samus_y > 145:
        stand_fully(session, label=f"{label}_hands_rec_s")
        fly_gates(session, [(168, 108), (76, 108)], label=f"{label}_hands_rec", fall_speed=2, x_tol=8, timeout=280, allowed_rooms=(ROOM_ACID_STATUE,))
        morph_pose_confirmed(session, label=f"{label}_hands_rec_m")
    for _ in range(120):
        st = session.state
        if 73 <= st.samus_x <= 78 and st.vertical_direction == 0 and st.samus_y <= 145:
            break
        hold(session, 1, "LEFT" if st.samus_x > 76 else "RIGHT", reason=f"{label}_hands_roll")
    # Acid Statue Chozo only grabs right-facing Morph Ball (0x1D/0x1E), never left-facing (0x1F/0x41).
    if session.state.pose in (0x1F, 0x41):
        hold(session, 1, "RIGHT", reason=f"{label}_hands_face_r")
    hold(session, 4, reason=f"{label}_hands_settle")
    for _ in range(1100):
        if read_room_tile_type(env, 29, 12) == 0 and read_wram_u16(env, _ADDR_FX_TARGET_Y) >= 700:
            break
        hold(session, 1, reason=f"{label}_acid_wait")
    else:
        raise TimeoutError(
            f"{label}: Chozo acid did not lower (fx_ty={read_wram_u16(env, _ADDR_FX_TARGET_Y)}) at ({session.state.samus_x},{session.state.samus_y})"
        )
    hold(session, 40, "RIGHT", reason=f"{label}_leave_hands")
    stand_fully(session, label=f"{label}_unm")
    for _ in range(360):
        st = check_alive_and_room(session, (ROOM_ACID_STATUE,), label=label)
        if st.samus_y >= 565:
            break
        gx = 200 if st.samus_y >= 340 else 216
        hold(session, 1, *moonwalk_steer(st, gx, tol=4, dash=True), reason=f"{label}_chute")
    # Bottom clear: when PB>=3 (preserving PB>=2 for Red Kihunter + Wasteland),
    # 1 PB at x=118 clears both r40..41 c7 and r41 c10 at once (-243f); otherwise 0-PB bombs.
    if session.state.power_bombs >= 3:
        for _ in range(60):
            st = session.state
            if abs(st.samus_x - 118) <= 8 and st.vertical_direction == 0:
                break
            hold(session, 1, *moonwalk_steer(st, 118, tol=6, dash=True), reason=f"{label}_b0_pos")
        place_power_bomb(session, label=f"{label}_pb2")
        for _ in range(160):
            st = session.state
            if st.samus_y >= 660 and read_room_tile_type(env, 41, 10) == 0:
                break
            btns = ("LEFT",) if st.samus_x > 122 else (("RIGHT",) if st.samus_x < 114 else ())
            hold(session, 1, *btns, reason=f"{label}_pb2_wait")
        for _ in range(120):
            if session.state.samus_x >= 224:
                break
            hold(session, 1, "RIGHT", reason=f"{label}_pb2_roll")
    else:
        morph_pose_confirmed(session, label=f"{label}_b0_m")
        if session.state.selected_item != 0:
            fast_select_weapon(session, 0, label=f"{label}_b0_beam")
        for f in range(360):
            st = session.state
            if st.samus_y >= 660:
                break
            if abs(st.samus_x - 118) > 5:
                hold(session, 1, "LEFT" if st.samus_x > 118 else "RIGHT", reason=f"{label}_b0_pos")
            else:
                hold(session, 1, *(("X",) if f % 44 == 0 else ()), reason=f"{label}_b0_bomb")
        _morph_bomb_through(session, tile_row=41, tile_col=10, approach_x=152, direction="RIGHT", pass_x=224, label=f"{label}_b2")
    stand_fully(session, label=f"{label}_exit_stand")
    ensure_beam_ready(session, label=label)
    _glide(
        session,
        target_x=712,
        cruise_y=624,
        done=lambda s: s.samus_x >= 690 or s.room_id == ROOM_GOLDEN_TORIZO or s.door_transition != 0,
        label=f"{label}_east",
        hop=10,
        timeout=520,
    )
    return beam_door_exit(
        session, ROOM_GOLDEN_TORIZO, "RIGHT", label=label,
        shoot_y=(608, 668), keep_y=632, allowed_rooms=(ROOM_ACID_STATUE, ROOM_GOLDEN_TORIZO),
    )


# --- Post-Golden-Torizo: Screw Attack, GT Supers, Recharge (r252-r257) ---

def play_screw_attack_pickup_and_exit(session: ControllerSession) -> SuperMetroidState:
    """r252+253 collapsed (0xB6C1 -> 0xB283): grab Screw Attack, wait fanfare, exit west to GT room."""
    label = "screw_attack_pickup"
    require_room(session, ROOM_SCREW_ATTACK, label)
    ensure_beam_ready(session, label=label)
    for _ in range(180):
        st = session.state
        if st.collected_items & ITEM_SCREW_ATTACK:
            break
        if st.vertical_direction == 0 and not st.facing_right:
            hold(session, 1, "RIGHT", reason=f"{label}_turn")
            continue
        jump = st.samus_x >= 145 and (st.vertical_direction == 0 or (st.vertical_direction == 1 and st.samus_y > 626))
        hold(session, 1, "RIGHT", "B", *(("A",) if jump else ()), reason=f"{label}_grab")
    else:
        raise TimeoutError(f"{label}: did not collect Screw Attack at ({session.state.samus_x},{session.state.samus_y})")
    _wait_fanfare_move(session, "LEFT", label=label, min_wait=330, max_wait=460)
    return beam_door_exit(
        session, ROOM_GOLDEN_TORIZO, "LEFT", label=label,
        shoot_y=(608, 672), keep_y=646, allowed_rooms=(ROOM_SCREW_ATTACK, ROOM_GOLDEN_TORIZO),
    )


def play_gt_supers_pickup(session: ControllerSession) -> SuperMetroidState:
    """r254 (0xB283 -> 0xB6C1): Space Jump + Screw Attack up right ceiling to r8 c21 GT Supers (maxS=10), exit east."""
    label = "gt_supers_pickup"
    require_room(session, ROOM_GOLDEN_TORIZO, label)
    ensure_beam_ready(session, label=label)
    max_s0 = session.state.max_super_missiles
    fly_gates(
        session,
        [(430, 210), (416, 155), (416, 118), (372, 118)],
        label=f"{label}_up",
        fall_speed=2,
        x_tol=12,
        timeout=380,
        allowed_rooms=(ROOM_GOLDEN_TORIZO,),
        stop_when=lambda s: s.max_super_missiles > max_s0,
    )
    for f in range(140):
        if session.state.max_super_missiles > max_s0:
            break
        st = session.state
        if st.samus_y > 146:
            fly_gates(session, [(376, 118)], label=f"{label}_reup", fall_speed=2, x_tol=10, timeout=140, allowed_rooms=(ROOM_GOLDEN_TORIZO,))
            continue
        if st.vertical_direction == 0 and not st.facing_left:
            hold(session, 1, "LEFT", reason=f"{label}_face")
            continue
        if f % 18 < 6:
            hold(session, 1, "LEFT", "B", "A", reason=f"{label}_jtouch")
        elif f % 18 in (8, 12):
            hold(session, 1, "LEFT", "X", reason=f"{label}_shot")
        else:
            hold(session, 1, "LEFT", reason=f"{label}_push")
    if session.state.max_super_missiles <= max_s0:
        raise RuntimeError(f"{label}: did not collect GT Supers at ({session.state.samus_x},{session.state.samus_y})")
    _wait_fanfare_move(session, "RIGHT", label=label, min_wait=330, max_wait=460)
    for _ in range(180):
        st = session.state
        if st.samus_y >= 380 and st.vertical_direction == 0:
            break
        gx = 420 if st.samus_y < 190 else 448
        hold(session, 1, *moonwalk_steer(st, gx, tol=6, dash=True), reason=f"{label}_drop")
    return beam_door_exit(
        session, ROOM_SCREW_ATTACK, "RIGHT", label=label,
        shoot_y=(352, 412), allowed_rooms=(ROOM_GOLDEN_TORIZO, ROOM_SCREW_ATTACK),
    )


def play_screw_attack_to_recharge(session: ControllerSession) -> SuperMetroidState:
    """r255 (0xB6C1 -> 0xB305): Screw Attack Space Jump through r34 ceiling to middle-east Recharge door."""
    label = "screw_to_recharge"
    require_room(session, ROOM_SCREW_ATTACK, label)
    ensure_beam_ready(session, label=label)
    fly_gates(session, [(128, 388), (190, 388)], label=f"{label}_up", fall_speed=1, x_tol=10, allowed_rooms=(ROOM_SCREW_ATTACK,))
    return beam_door_exit(
        session, ROOM_GT_RECHARGE, "RIGHT", label=label,
        shoot_y=(352, 412), keep_y=388, allowed_rooms=(ROOM_SCREW_ATTACK, ROOM_GT_RECHARGE),
    )


def play_gt_recharge_roundtrip(session: ControllerSession) -> SuperMetroidState:
    """r256 (0xB305 -> 0xB6C1): refill health at GT Energy Recharge station and exit west."""
    label = "gt_recharge"
    require_room(session, ROOM_GT_RECHARGE, label)
    ensure_beam_ready(session, label=label)
    for _ in range(200):
        st = session.state
        if st.health >= st.max_health:
            break
        if abs(st.samus_x - 128) > 3:
            hold(session, 1, *moonwalk_steer(st, 128, tol=3, dash=abs(128 - st.samus_x) > 16), reason=f"{label}_pad")
        else:
            hold(session, 1, reason=f"{label}_fill")
    x0 = session.state.samus_x
    for _ in range(260):
        st = hold(session, 1, "LEFT", reason=f"{label}_unlock")
        if abs(st.samus_x - x0) >= 2:
            break
    return beam_door_exit(
        session, ROOM_SCREW_ATTACK, "LEFT", label=label,
        shoot_y=(96, 152), keep_y=136, allowed_rooms=(ROOM_GT_RECHARGE, ROOM_SCREW_ATTACK),
    )


def play_screw_attack_to_fast_ripper(session: ControllerSession) -> SuperMetroidState:
    """r257 (0xB6C1 -> 0xB2DA): Screw Attack Space Jump up through r10 ceiling to top-east Fast Ripper door."""
    label = "screw_to_fast_ripper"
    require_room(session, ROOM_SCREW_ATTACK, label)
    ensure_beam_ready(session, label=label)
    fly_gates(session, [(128, 128), (190, 128)], label=f"{label}_up", fall_speed=1, x_tol=10, allowed_rooms=(ROOM_SCREW_ATTACK,))
    return beam_door_exit(
        session, ROOM_FAST_RIPPER, "RIGHT", label=label,
        shoot_y=(96, 152), keep_y=132, allowed_rooms=(ROOM_SCREW_ATTACK, ROOM_FAST_RIPPER),
    )


__all__ = [
    "ROOM_ACID_STATUE",
    "ROOM_FAST_RIPPER",
    "ROOM_GOLDEN_TORIZO",
    "ROOM_GT_RECHARGE",
    "ROOM_KRONIC",
    "ROOM_LAVA_DIVE",
    "ROOM_LN_ELEV",
    "ROOM_MAGDOLLITE",
    "ROOM_MAIN_HALL",
    "ROOM_PURPLE_SHAFT",
    "ROOM_SCREW_ATTACK",
    "play_acid_statue_1pb",
    "play_bubble_bottom_drop",
    "play_frog_save_east",
    "play_frog_speedway_east",
    "play_gt_recharge_roundtrip",
    "play_gt_supers_pickup",
    "play_kronic_boost_direct",
    "play_lava_dive_direct",
    "play_ln_elevator_down",
    "play_magdollite_direct",
    "play_main_hall_west",
    "play_purple_shaft_return",
    "play_screw_attack_pickup_and_exit",
    "play_screw_attack_to_fast_ripper",
    "play_screw_attack_to_recharge",
    "play_un_farm_east",
    "play_warehouse_down_to_business",
]
