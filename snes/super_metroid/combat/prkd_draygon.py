"""PRKD Clean reactive Draygon shinespark + Blue Suit skill (0xDA60 -> 0xD78F).

Unlike KPDR (which exits bottom-left into Space Jump Room 0xD9AA), PRKD skips
Space Jump and Plasma Beam entirely and exits Draygon's Room back through the
top-right door ``(472, 139)`` into The Precious Room ``0xD78F`` without Space
Jump.

Strictly Clean: zero RAM writes, zero save/restore in gameplay, reactive to
Draygon's Bank $A5 AI pointers and Samus physics RAM.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from super_metroid.combat import draygon as base
from super_metroid.ram import read_bank7e_wram
from super_metroid.routes.runtime import ControllerSession, hold
from super_metroid.routes.skills.shinespark import SPARK_POSES
from super_metroid.routes.skills.shinespark_plans import short_charge_plan

ROOM_DRAYGON = base.ROOM_DRAYGON
ROOM_PRECIOUS = 0xD78F
TOP_RIGHT_LEDGE_Y = 139
TOP_RIGHT_OVERHANG_X = 400


@dataclass(frozen=True)
class DraygonPrkdConfig:
    """Configuration for the PRKD Draygon kill + top-right exit."""

    break_br_turret: bool = False
    min_exit_missiles: int = 5
    low_hp_fallback: int = 75
    swoop_target_y: int = 345
    intro_spark_frame: int = 1365
    max_fight_frames: int = 8500
    spark_plan: tuple[tuple[int, int], ...] = ((4, 0),)
    keep_supers: int = 0
    seek_bluesuit: bool = False
    bluesuit_trigger_dist: float = 38.0
    exit_spark_min_hp: int = 58


@dataclass(frozen=True)
class DraygonPrkdResult:
    """Measured outcome of a PRKD Draygon fight and top-right exit to 0xD78F."""

    start_frame: int
    kill_frame: int | None
    boss_bit_frame: int | None
    exit_frame: int
    sparks: int
    spark_damages: tuple[int, ...]
    blue_suit_acquired: bool
    exit_blue_suit: bool
    exit_method: str
    final_health: int
    min_health: int
    missiles: int
    supers: int
    power_bombs: int
    rollout_restores: int = 0


def has_blue_suit(env: object) -> bool:
    """Return True when permanent/active Blue Suit speed counter ($7E:0B3F) == 4."""
    return int(env.get_ram()[0x0B3F]) == 4


def blue_suit_store_spark(session: ControllerSession) -> bool:
    """Instant zero-runway ``blueSuitShinecharge`` when ``$0B3F == 4``."""
    env = session.env
    if not has_blue_suit(env):
        return False
    base._unmorph_upright(session)
    for _ in range(45):
        st = session.state
        if st.samus_y == base.DRAYGON_FLOOR_Y and st.vertical_direction == 0:
            break
        hold(session, 1, reason="draygon_bs_land")
    hold(session, 2, "DOWN", reason="draygon_bs_crouch")
    hold(session, 2, "UP", reason="draygon_bs_stand")
    return base._u16(env.get_ram(), 0x0A68) > 0


def _try_bluesuit_grab_step(
    session: ControllerSession,
    *,
    trigger_dist: float = 38.0,
) -> bool:
    """Execute one reactive step during Draygon's ``chase`` (0x8E19) to acquire Blue Suit.

    Holds position while armed with a stored shinespark until Draygon closes
    within ``trigger_dist`` px, then presses ``A`` from a standing pose to enter
    shinespark windup (``pose=199/200``, ``$0B3F=4``). When Draygon grabs Samus
    during windup, mashing out locks permanent Blue Suit (``$0B3F == 4``).
    """
    env = session.env
    ram = env.get_ram()
    dx, dy = base._s16(ram, 0x0F7A), base._s16(ram, 0x0F7E)
    sx, sy = session.state.samus_x, session.state.samus_y
    sp = base._u16(ram, 0x0A68)
    dist = math.hypot(dx - sx, dy - sy)
    if sp > 0 and dist <= trigger_dist and session.state.pose not in SPARK_POSES:
        # Stand neutral if moving horizontally so A starts windup instead of spin-jump.
        if session.state.pose in (9, 10, 11, 12):
            hold(session, 1, reason="draygon_bs_brake")
        else:
            hold(session, 1, "A", reason="draygon_bs_windup")
        return True
    if sp > 0 and session.state.pose in SPARK_POSES:
        hold(session, 1, reason="draygon_bs_hold_windup")
        return True
    if dist > 60:
        hold(session, 1, "RIGHT" if dx > sx else "LEFT", reason="draygon_bs_approach")
    else:
        hold(session, 1, reason="draygon_bs_wait_grab")
    return False


def _short_charge_floor_post_kill(session: ControllerSession, direction: str = "RIGHT") -> bool:
    """Short-charge on the empty arena floor after Draygon's HP hits 0."""
    env = session.env
    base._unmorph_upright(session)
    for _ in range(120):
        st = session.state
        if st.samus_y == base.DRAYGON_FLOOR_Y and st.vertical_direction == 0:
            break
        hold(
            session,
            1,
            *(("LEFT", "B") if st.samus_x > 406 else (("RIGHT", "B") if st.samus_x < 78 else ())),
            reason="draygon_exit_land",
        )
    if direction == "RIGHT":
        for _ in range(120):
            if session.state.samus_x <= 215:
                break
            hold(session, 1, "LEFT", "B", reason="draygon_exit_runway")
    else:
        for _ in range(120):
            if session.state.samus_x >= 265:
                break
            hold(session, 1, "RIGHT", "B", reason="draygon_exit_runway")
    base._brake_and_face(session, direction, max_wait=24)
    for btns in short_charge_plan(stutter=True, direction=direction, store_on_last=True):
        hold(session, 1, *btns, reason="draygon_exit_short_charge")
    timer = base._u16(env.get_ram(), 0x0A68)
    hold(session, 4, "UP", reason="draygon_exit_store_stand")
    return timer > 0 and base._u16(env.get_ram(), 0x0A68) > 0


def _launch_vertical_spark_to_top_right(session: ControllerSession) -> bool:
    """Position strictly left of the x=400 overhang, vertical spark UP, land on y=139 ledge."""
    env = session.env
    # Walk (NO B, preserving stored spark & Blue Suit!) into [340, 362] so braking stops <= 382.
    for _ in range(140):
        sx = session.state.samus_x
        if 340 <= sx <= 362:
            break
        hold(session, 1, "RIGHT" if sx < 340 else "LEFT", reason="draygon_vspark_pos")
    base._brake_and_face(session, "RIGHT", max_wait=16)
    if session.state.samus_x >= TOP_RIGHT_OVERHANG_X - 10:
        for _ in range(60):
            if session.state.samus_x <= 372:
                break
            hold(session, 1, "LEFT", reason="draygon_vspark_backup")
        base._brake_and_face(session, "RIGHT", max_wait=12)
    if base._u16(env.get_ram(), 0x0A68) == 0:
        return False
    hold(session, 2, "A", reason="draygon_vspark_trigger")
    for _ in range(25):
        if session.state.pose in (203, 204):
            break
        hold(session, 1, "UP", reason="draygon_vspark_up")
    for _ in range(120):
        if session.state.pose not in SPARK_POSES:
            break
        hold(session, 1, reason="draygon_vspark_cruise")
    for _ in range(140):
        st = session.state
        if st.samus_x >= 445 and st.samus_y == TOP_RIGHT_LEDGE_Y and st.vertical_direction == 0:
            return True
        hold(session, 1, "RIGHT", reason="draygon_vspark_drift_ledge")
    return session.state.samus_x >= 400 and session.state.samus_y <= 155


def _climb_to_top_right_walljump(session: ControllerSession) -> bool:
    """Low-HP fallback (no Space Jump): wall-jump up the right shaft and around the x=400 overhang."""
    # Move near the right wall x~445, jump up and wall-jump left-right to get around x=400, y=208.
    for _ in range(120):
        st = session.state
        if st.samus_y == base.DRAYGON_FLOOR_Y and st.vertical_direction == 0:
            break
        hold(session, 1, reason="draygon_wj_land")
    for attempt in range(8):
        if session.state.samus_x >= 405 and session.state.samus_y <= 155:
            return True
        for _ in range(90):
            if session.state.samus_x >= 398 or session.state.samus_y < 400:
                break
            hold(session, 1, "RIGHT", "B", reason="draygon_wj_approach")
        # Jump up-right into right wall x=456
        hold(session, 26, "RIGHT", "B", "A", reason="draygon_wj_start")
        # Alternate kicks up the right wall and then left around the y=208 overhang, then off x=400!
        for _ in range(120):
            st = session.state
            if st.samus_x >= 405 and st.samus_y <= 155 and st.vertical_direction == 0:
                return True
            if st.samus_y <= 215 and st.samus_x <= 395:
                # We are left of the overhang near y=160..215: drift right onto the ledge or kick off x=392!
                if st.samus_y <= 155:
                    hold(session, 1, "RIGHT", reason="draygon_wj_land_ledge")
                elif st.samus_x >= 382:
                    hold(session, 1, "LEFT", "A", reason="draygon_wj_ledge_kick")
                    hold(session, 14, "RIGHT", "A", reason="draygon_wj_ledge_over")
                else:
                    hold(session, 1, "RIGHT", "A", reason="draygon_wj_to_overhang")
            elif st.samus_x >= 446:
                hold(session, 2, "LEFT", "A", reason="draygon_wj_kick_left")
                if st.samus_y > 235:
                    hold(session, 14, "RIGHT", reason="draygon_wj_back_right")
                else:
                    hold(session, 22, "LEFT", reason="draygon_wj_clear_overhang")
            elif st.samus_y >= 435 and st.vertical_direction == 0:
                break
            else:
                hold(session, 1, "RIGHT", reason="draygon_wj_air")
    return session.state.samus_x >= 400 and session.state.samus_y <= 155


def exit_draygon_to_precious(
    session: ControllerSession,
    *,
    spark_min_hp: int = 58,
) -> tuple[int, str, int]:
    """Climb to the top-right door during Draygon's death wait and settle in 0xD78F.

    Returns ``(boss_bit_frame, exit_method, min_health)``.
    """
    env = session.env
    min_health = session.state.health
    exit_method = "none"

    # Climb to top-right ledge (447, 139) DURING Draygon's ~638f death animation!
    on_ledge = session.state.samus_x >= 400 and session.state.samus_y <= 155
    if not on_ledge:
        if has_blue_suit(env) and session.state.health >= spark_min_hp:
            if base._u16(env.get_ram(), 0x0A68) == 0:
                blue_suit_store_spark(session)
            if _launch_vertical_spark_to_top_right(session):
                on_ledge = True
                exit_method = "bluesuit_vertical_spark"
        if not on_ledge and session.state.health >= spark_min_hp:
            if base._u16(env.get_ram(), 0x0A68) > 45 or _short_charge_floor_post_kill(session, "RIGHT"):
                if _launch_vertical_spark_to_top_right(session):
                    on_ledge = True
                    exit_method = "vertical_shinespark"
        if not on_ledge:
            if _climb_to_top_right_walljump(session):
                on_ledge = True
                exit_method = "walljump_climb"
    else:
        exit_method = "already_on_ledge"

    min_health = min(min_health, session.state.health)
    if not on_ledge:
        raise RuntimeError(
            f"prkd_draygon failed to reach top-right ledge (x>=400, y<=155): {session.state}"
        )

    # Wait on top-right ledge for boss bit $7E:D82C bit 0 to unlock the gray door.
    boss_bit_frame: int | None = None
    for _ in range(1000):
        min_health = min(min_health, session.state.health)
        if session.state.health <= 0:
            raise RuntimeError(f"prkd_draygon died during death wait at frame {session.frame}")
        if base._draygon_defeated(env):
            boss_bit_frame = session.frame
            break
        if session.state.samus_x < 448:
            hold(session, 1, "RIGHT", reason="draygon_ledge_pos")
        else:
            hold(session, 1, reason="draygon_ledge_wait")
    if boss_bit_frame is None:
        raise RuntimeError("prkd_draygon: $7E:D82C bit 0 did not set after Draygon defeat")

    base._select_item(session, 0)
    base._unmorph_upright(session)
    for k in range(360):
        min_health = min(min_health, session.state.health)
        st = session.state
        if st.room_id == ROOM_PRECIOUS and st.game_state == 8 and not st.door_transition:
            return boss_bit_frame, exit_method, min_health
        if st.room_id == ROOM_PRECIOUS:
            hold(session, 1, reason="draygon_precious_settle")
        else:
            # Walk/shoot right into the top-right door (avoid B if preserving Blue Suit).
            if has_blue_suit(env):
                hold(session, 1, "RIGHT", *(["X"] if k % 6 == 0 else []), reason="draygon_precious_door_bs")
            else:
                hold(session, 1, "RIGHT", "X" if k % 6 == 0 else "B", reason="draygon_precious_door")
    raise TimeoutError(f"prkd_draygon failed to settle in 0xD78F: {session.state}")


def play_draygon_prkd_fight_and_exit(
    session: ControllerSession,
    *,
    config: DraygonPrkdConfig = DraygonPrkdConfig(),
) -> DraygonPrkdResult:
    """Defeat Draygon cleanly (optional Blue Suit acquisition) and exit top-right to 0xD78F."""
    if session.state.room_id != ROOM_DRAYGON:
        raise RuntimeError(f"prkd_draygon expected room 0x{ROOM_DRAYGON:04X}, got 0x{session.state.room_id:04X}")

    env, start_frame, min_health = session.env, session.frame, session.state.health
    blue_suit_acquired = False

    base._clear_intro_turrets(
        session,
        break_br=config.break_br_turret,
        min_missiles_keep=config.min_exit_missiles,
        keep_supers=config.keep_supers,
    )
    while session.state.samus_x < 400 and base._u16(env.get_ram(), 0x0FA4) < 1470:
        if (
            base._turret_shot_near(env.get_ram(), session.state.samus_x, session.state.samus_y, dist=60)
            and session.state.vertical_direction == 0
        ):
            hold(session, 12, "RIGHT", "B", "A", reason="draygon_intro_right_hop")
        else:
            hold(session, 1, "RIGHT", "B", reason="draygon_intro_right_run")
        min_health = min(min_health, session.state.health)
    base._brake_and_face(session, "LEFT")
    while (
        base._u16(env.get_ram(), 0x0FA4) < (config.intro_spark_frame + 16)
        and base._u16(env.get_ram(), 0x0FA8) in base.INTRO_AI_FUNCS
    ):
        if (
            base._turret_shot_near(env.get_ram(), session.state.samus_x, session.state.samus_y, dist=70)
            and session.state.vertical_direction == 0
        ):
            hold(session, 12, "A", reason="draygon_intro_spark_dodge")
        else:
            hold(session, 1, reason="draygon_intro_spark_wait")
        min_health = min(min_health, session.state.health)

    spark_damages: list[int] = []
    tick, kill_frame = 0, None
    while (session.frame - start_frame) < config.max_fight_frames and session.state.health > 0:
        tick += 1
        min_health = min(min_health, session.state.health)
        ram = env.get_ram()
        if has_blue_suit(env):
            blue_suit_acquired = True
        bhp, ai = base._u16(ram, 0x0F8C), base._u16(ram, 0x0FA8)
        phase = base.classify_draygon_phase(ai)
        dx, dy, sx = base._s16(ram, 0x0F7A), base._s16(ram, 0x0F7E), session.state.samus_x
        if bhp == 0 or base._draygon_defeated(env):
            kill_frame = session.frame
            break
        if phase == "grab" or session.state.pose in base._GRAB_ALL_POSES:
            base._handle_grab(session)
            if has_blue_suit(env):
                blue_suit_acquired = True
            continue
        if config.seek_bluesuit and not blue_suit_acquired and phase == "chase" and base._u16(ram, 0x0A68) > 0:
            _try_bluesuit_grab_step(session, trigger_dist=config.bluesuit_trigger_dist)
            continue
        if session.state.missiles < config.min_exit_missiles and bhp <= 2100:
            base._charge_beam_fallback_step(session, tick, hold_kill=True)
            continue
        if session.state.health <= (52 if bhp <= 2000 else config.low_hp_fallback):
            base._charge_beam_fallback_step(session, tick, hold_kill=False)
            continue
        if phase in ("goop_l", "goop_r", "chase"):
            base._unmorph_upright(session)
            sp_now = base._u16(ram, 0x0A68)
            need_bs_charge = (
                config.seek_bluesuit
                and not blue_suit_acquired
                and phase in ("goop_l", "goop_r")
                and sp_now < 80
                and base._count_goop_projs(ram) == 0
            )
            if need_bs_charge:
                if not base._do_short_charge(session, "RIGHT" if sx <= 240 else "LEFT"):
                    continue
            elif phase in ("goop_l", "goop_r") and base._count_goop_projs(ram) == 0 and abs(dx - sx) >= 130:
                if has_blue_suit(env):
                    if not blue_suit_store_spark(session):
                        continue
                elif not base._do_short_charge(session, "RIGHT" if sx <= 240 else "LEFT"):
                    continue
            else:
                base._pop_goop_step(session, tick, collect_drops=True)
                continue
        if phase in ("swoop_lr_desc", "swoop_rl_desc", "goop_leave"):
            if dy >= 285 and abs(dx - sx) < 160:
                base._morph_dodge_swoop(session)
            elif phase == "swoop_lr_desc" and sx < 240:
                hold(session, 1, "RIGHT", "B", reason="draygon_swoop_pos")
            elif phase == "swoop_rl_desc" and sx > 240:
                hold(session, 1, "LEFT", "B", reason="draygon_swoop_pos")
            else:
                hold(session, 1, reason="draygon_swoop_wait")
            continue
        if phase in ("swoop_lr_asc", "swoop_rl_asc"):
            if dy >= 300 and abs(dx - sx) < 110:
                base._morph_dodge_swoop(session)
                continue
            if not (95 <= dy <= 345 and abs(dx - sx) >= 100 and base._count_goop_projs(ram) == 0):
                hold(session, 1, reason="draygon_asc_wait")
                continue
        if 0 < base._u16(env.get_ram(), 0x0A68) <= 32:
            hold(session, 1, reason="draygon_spark_expire")
            continue
        if base._u16(env.get_ram(), 0x0A68) == 0:
            if base._count_goop_projs(env.get_ram()) > 0:
                base._pop_goop_step(session, tick, collect_drops=True)
                continue
            if has_blue_suit(env):
                if not blue_suit_store_spark(session):
                    continue
            elif not base._do_short_charge(session, base.choose_short_charge_direction(phase, sx)):
                continue

        goop_tick, open_frames = 0, 0
        y_off, delay = (
            config.spark_plan[len(spark_damages)]
            if len(spark_damages) < len(config.spark_plan)
            else (0, 0)
        )
        for _ in range(165):
            min_health = min(min_health, session.state.health)
            ram = env.get_ram()
            if has_blue_suit(env):
                blue_suit_acquired = True
            if base._u16(ram, 0x0F8C) == 0:
                break
            ai = base._u16(ram, 0x0FA8)
            phase, timer = base.classify_draygon_phase(ai), base._u16(ram, 0x0A68)
            if phase == "grab" or session.state.pose in base._GRAB_ALL_POSES:
                base._handle_grab(session)
                if has_blue_suit(env):
                    blue_suit_acquired = True
                break
            if config.seek_bluesuit and not blue_suit_acquired and phase == "chase" and timer > 0:
                _try_bluesuit_grab_step(session, trigger_dist=config.bluesuit_trigger_dist)
                continue
            if timer <= 32:
                break
            dx, dy, sx = base._s16(ram, 0x0F7A), base._s16(ram, 0x0F7E), session.state.samus_x
            if phase == "intro":
                hold(session, 1, *(("RIGHT", "B") if sx < 385 else ()), reason="draygon_armed_intro")
                continue
            if phase == "swoop_lr_desc" and sx < 375 and dx < sx - 80:
                hold(session, 1, "RIGHT", "B", reason="draygon_armed_pos")
                continue
            if phase == "swoop_rl_desc" and sx > 110 and dx > sx + 80:
                hold(session, 1, "LEFT", "B", reason="draygon_armed_pos")
                continue
            goop_phase, near_goop = 0, False
            if phase in ("goop_r", "goop_l"):
                goop_phase = base._u16(read_bank7e_wram(env), 0x781A)
                if (
                    phase == "goop_r"
                    and sx > 155
                    and dx > sx + 90
                    and not base._goop_near(ram, sx, base.DRAYGON_FLOOR_Y, 70, 90)
                ):
                    hold(session, 1, "LEFT", "B", reason="draygon_armed_goop_pos")
                    continue
                if (
                    phase == "goop_l"
                    and sx < 325
                    and dx < sx - 90
                    and not base._goop_near(ram, sx, base.DRAYGON_FLOOR_Y, 70, 90)
                ):
                    hold(session, 1, "RIGHT", "B", reason="draygon_armed_goop_pos")
                    continue
                near_goop = base._goop_near(ram, sx + (20 if phase == "goop_r" else -20), 395, 70, 80)
            # When seeking Blue Suit before acquiring it, hold spark during goop so we catch chase->grab!
            skip_goop_spark = config.seek_bluesuit and not blue_suit_acquired and phase in ("goop_r", "goop_l")
            window = (
                None
                if skip_goop_spark
                else base.select_shinespark_window(
                    phase, sx, dx, dy, timer, goop_phase, near_goop, swoop_target_y=config.swoop_target_y
                )
            )
            if window is not None and open_frames < delay:
                open_frames += 1
                hold(session, 1, reason="draygon_spark_hold")
                continue
            if window is not None:
                spark_damages.append(base._launch_horizontal_spark(session, window[0], window[1] + y_off))
                min_health = min(min_health, session.state.health)
                break
            if phase in ("swoop_lr_desc", "swoop_rl_desc") and dy >= 300 and abs(dx - sx) < 135:
                base._morph_dodge_swoop(session)
                break
            if phase in ("goop_r", "goop_l"):
                if (
                    config.seek_bluesuit
                    and not blue_suit_acquired
                    and timer < 80
                    and base._count_goop_projs(ram) == 0
                ):
                    break
                goop_tick += 1
                base._pop_goop_step(session, goop_tick, collect_drops=True)
                continue
            if dy >= 305 and abs(dx - sx) < 125 and phase in ("swoop_lr_asc", "swoop_rl_asc", "goop_leave"):
                base._morph_dodge_swoop(session)
                break
            if ai in (base.SWOOP_LR_ASC_FUNCS | {0x8C33}) and sx > 115:
                hold(session, 1, "LEFT", "B", reason="draygon_armed_prepos")
            elif ai in (base.SWOOP_RL_ASC_FUNCS | {0x8DB2, 0x9154}) and sx < 375:
                hold(session, 1, "RIGHT", "B", reason="draygon_armed_prepos")
            else:
                hold(session, 1, reason="draygon_armed_wait")

    if session.state.health <= 0:
        raise RuntimeError(f"prkd_draygon died at frame {session.frame} (boss_hp={base._enemy0_hp(env)})")
    if kill_frame is None and base._enemy0_hp(env) > 0 and not base._draygon_defeated(env):
        raise TimeoutError(f"prkd_draygon timed out at frame {session.frame} (boss_hp={base._enemy0_hp(env)})")

    boss_bit_frame, exit_method, exit_min_hp = exit_draygon_to_precious(
        session, spark_min_hp=config.exit_spark_min_hp
    )
    min_health = min(min_health, exit_min_hp)
    st = session.state
    return DraygonPrkdResult(
        start_frame=start_frame,
        kill_frame=kill_frame,
        boss_bit_frame=boss_bit_frame,
        exit_frame=session.frame,
        sparks=len(spark_damages),
        spark_damages=tuple(spark_damages),
        blue_suit_acquired=blue_suit_acquired,
        exit_blue_suit=has_blue_suit(env),
        exit_method=exit_method,
        final_health=st.health,
        min_health=min_health,
        missiles=st.missiles,
        supers=st.super_missiles,
        power_bombs=st.power_bombs,
        rollout_restores=0,
    )


def play_draygon_prkd_bluesuit(session: ControllerSession) -> DraygonPrkdResult:
    """PRKD Draygon skill with reactive Blue Suit grab acquisition (``canBlueSuit``)."""
    return play_draygon_prkd_fight_and_exit(
        session,
        config=DraygonPrkdConfig(seek_bluesuit=True, spark_plan=((4, 0),)),
    )


def play_draygon_prkd_shinespark(session: ControllerSession) -> DraygonPrkdResult:
    """PRKD Draygon fast reactive shinespark kill + top-right shinespark exit."""
    return play_draygon_prkd_fight_and_exit(
        session,
        config=DraygonPrkdConfig(seek_bluesuit=False, spark_plan=((4, 0),)),
    )
