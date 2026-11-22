"""Phantoon seat/window helpers.

Product spine fight is ``phantoon_doppler.play_phantoon_doppler_fight``.
This file is shared seat + open-eye geometry used by that recipe.

Public policy (https://wiki.supermetroid.run/Phantoon): eye opens after
1 / 6 / 11 s (fast/mid/slow), left or right. Round-1 has 6 positions;
later rounds another 6.

Traps:
- Super Missile enrages Phantoon (flame-wave counter). Super-spray is a
  scaffold, not a hit.
- Ice is equipped (0x1007). Ice charge can change hide behavior. Measure.
- Invisible / closed eye = no damage. Stock RAM may lack a dedicated eye
  flag — log enemy0 x/y/hp/spritemap every distinct map.
- Flame droplets: do not stand under the body.
- Jump into a wall can climb out (Spore lesson).

HP 2500. Missile 100; Super 600 but enrages.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from super_metroid.combat.primitives import (
    ADDR_PROJ_ID,
    ADDR_PROJ_ILIST,
    ADDR_PROJ_X,
    ADDR_PROJ_Y,
    N_ENEMY_PROJECTILES,
    PICKUP_PROJ_ID,
    ensure_weapon,
    settle_standing,
)
from super_metroid.ram import GameplayPhase, SuperMetroidState, read_bank7e_wram
from super_metroid.routes.controller_common import is_morph, unmorph
from super_metroid.routes.runtime import ControllerSession, hold

ROOM_PHANTOON = 0xCD13
WEAPON_BEAM = 0
WEAPON_MISSILES = 1
WEAPON_SUPERS = 2
# Wrecked Ship boss bits ($7E:D82B); bit 0 = Phantoon. Low-WRAM
# env.get_ram() is 8 KiB and never contains this byte.
ADDR_WS_BOSS_BITS = 0xD82B
PHANTOON_BOSS_BIT = 0x01

# Left-corner floor seat (door-enter pin lands ~(39,124) p81 and falls in).
SEAT_X = 32
SEAT_X_MIN = 16
SEAT_X_MAX = 56
FLOOR_Y_MIN = 160
FLOOR_Y_MAX = 210

# Measured open-eye body maps (dump v3). 0xDEDD is intro/figure-8 closed.
VULNERABLE_SPRITEMAPS: frozenset[int] = frozenset({0xDEF1, 0xDEE7})

# Beam charge counter ($7E:0CD0). Full charge is 60; glow continues to 120.
ADDR_BEAM_CHARGE = 0x0CD0
CHARGE_FULL = 60

ADDR_ENEMY0_ID = 0x0F78
ADDR_ENEMY0_ILIST = 0x0F92
ADDR_ENEMY0_ITIMER = 0x0F94
ADDR_ENEMY0_PALETTE = 0x0F96
ADDR_ENEMY0_AI0 = 0x0FA8
ADDR_ENEMY0_AI1 = 0x0FAA
ADDR_ENEMY0_AI2 = 0x0FAC
ADDR_ENEMY0_FUNC = 0x0FB2
ENEMY_SLOT = 0x40
# Eye / tentacles / mouth are slots 1–3 (PJBoy bank $A7).
ADDR_EYE_ID = ADDR_ENEMY0_ID + ENEMY_SLOT
ADDR_EYE_X = 0x0F7A + ENEMY_SLOT
ADDR_EYE_Y = 0x0F7E + ENEMY_SLOT
ADDR_EYE_HP = 0x0F8C + ENEMY_SLOT
ADDR_EYE_SPRITEMAP = 0x0F8E + ENEMY_SLOT
ADDR_EYE_ILIST = 0x0F92 + ENEMY_SLOT

# Body IL ranges (current pointer walks through the list).
IL_BODY_INVULN = (0xCC41, 0xCC47)
IL_BODY_FULL = (0xCC47, 0xCC4D)
IL_BODY_EYE_HIT = (0xCC4D, 0xCC53)
# Eye slot IL: open anim + looking-around eyeball = damage window.
IL_EYE_OPEN = (0xCC53, 0xCC7B)
IL_EYE_LOOK = (0xCC9D, 0xCCD7)

# Body function ($0FB2) — figure-8 / flame-rain vulnerable windows.
FUNC_FIG8_VULN = 0xD60D
FUNC_FIG8_SWOOP_TRIG = 0xD65C
FUNC_SWOOP_OPAQUE = 0xD678
FUNC_RAIN_MAKE_VULN = 0xD767
FUNC_RAIN_VULN = 0xD788
VULNERABLE_FUNCS = frozenset(
    {
        FUNC_FIG8_VULN,
        FUNC_FIG8_SWOOP_TRIG,
        FUNC_SWOOP_OPAQUE,
        FUNC_RAIN_MAKE_VULN,
        FUNC_RAIN_VULN,
    }
)
RAIN_VULN_FUNCS = frozenset({FUNC_RAIN_MAKE_VULN, FUNC_RAIN_VULN})
# Flame-rain cycle after a fig-8 (skip-rain dump). Standing through D82A died.
FUNC_RAIN_START = 0xD82A
FUNC_RAIN_MOVE = 0xD73F
FUNC_RAIN_HIDE = 0xD7D5
FUNC_RAIN_NEXT = 0xD7F7
RAIN_PHASE_FUNCS = RAIN_VULN_FUNCS | frozenset(
    {FUNC_RAIN_START, FUNC_RAIN_MOVE, FUNC_RAIN_HIDE, FUNC_RAIN_NEXT}
)

# Knockback / hit-stun only. Pose 81 is ordinary falling — keep jump held.
HURT_POSES = frozenset({83, 84, 109, 143, 158, 159, 160})


@dataclass(frozen=True)
class PhantoonStrategy:
    """Left-corner seat and open-eye geometry. Seat fields are the living ones."""

    seat_x: int = SEAT_X
    seat_x_min: int = SEAT_X_MIN
    seat_x_max: int = SEAT_X_MAX
    floor_y_min: int = FLOOR_Y_MIN
    floor_y_max: int = FLOOR_Y_MAX
    weapon: int = WEAPON_MISSILES
    shots_per_window: int = 2
    min_shots_to_fire: int = 1
    charge_full: int = CHARGE_FULL
    fire_standoff: int = 48
    fire_close_x: int = 16
    kite_x_max: int = 130
    skip_enemy_x: int = 155
    right_seat_x_min: int = 180
    right_seat_x: int = 220
    # Room wall is x≈219 — x≥230 is not reachable. Jump from the wall.
    right_jump_x: int = 216
    jump_hold_frames: int = 36
    charge_hold_frames: int = 70
    fire_release_frames: int = 2
    height_slop: int = 80
    # W1 charge chip was dy=41 (y=149 vs eye 108). W2 miss was dy=78 (y=174
    # vs eye 96) — still the floor hop. Release only in this band.
    release_dy_min: int = 28
    release_dy_max: int = 56
    max_fight_frames: int = 20_000
    boss_bit_grace_frames: int = 1_200
    window_timeout: int = 480


def _ram(env: Any) -> Any:
    if env is None:
        return None
    try:
        return env.get_ram()
    except Exception:
        return None


def _u16(ram: Any, address: int) -> int:
    if ram is None or len(ram) < address + 2:
        return 0
    return int(ram[address]) | (int(ram[address + 1]) << 8)


def _in_il(value: int, span: tuple[int, int]) -> bool:
    return span[0] <= value < span[1]


def enemy_extra(env: Any) -> dict[str, object]:
    """Phantoon body + eye-slot words (instruction list / function / AI)."""
    ram = _ram(env)
    func = _u16(ram, ADDR_ENEMY0_FUNC)
    body_il = _u16(ram, ADDR_ENEMY0_ILIST)
    eye_il = _u16(ram, ADDR_EYE_ILIST)
    return {
        "id": f"0x{_u16(ram, ADDR_ENEMY0_ID):04X}",
        "ilist": f"0x{body_il:04X}",
        "timer": _u16(ram, ADDR_ENEMY0_ITIMER),
        "palette": f"0x{_u16(ram, ADDR_ENEMY0_PALETTE):04X}",
        "ai0": f"0x{_u16(ram, ADDR_ENEMY0_AI0):04X}",
        "ai1": f"0x{_u16(ram, ADDR_ENEMY0_AI1):04X}",
        "ai2": f"0x{_u16(ram, ADDR_ENEMY0_AI2):04X}",
        "func": f"0x{func:04X}",
        "charge": _u16(ram, ADDR_BEAM_CHARGE),
        "eye_id": f"0x{_u16(ram, ADDR_EYE_ID):04X}",
        "eye_x": _u16(ram, ADDR_EYE_X),
        "eye_y": _u16(ram, ADDR_EYE_Y),
        "eye_hp": _u16(ram, ADDR_EYE_HP),
        "eye_spritemap": f"0x{_u16(ram, ADDR_EYE_SPRITEMAP):04X}",
        "eye_ilist": f"0x{eye_il:04X}",
        "func_vuln": func in VULNERABLE_FUNCS,
        "eye_il_open": _in_il(eye_il, IL_EYE_OPEN) or _in_il(eye_il, IL_EYE_LOOK),
        "body_eye_hit": _in_il(body_il, IL_BODY_EYE_HIT),
    }


def eye_open(state: SuperMetroidState, env: Any = None) -> bool:
    """True during a measured open-eye damage window.

    Stock enemy0 spritemap is the *body* (often 0xDEDD through intro). The
    eye is slot 1; function $0FB2 and the eye instruction list are the
    live flags. ``env`` is required for the live check; without it, fall
    back to the measured body spritemap set.
    """
    if env is not None:
        extra = enemy_extra(env)
        if extra["func_vuln"] or extra["eye_il_open"] or extra["body_eye_hit"]:
            return True
        return False
    return int(state.enemy0_spritemap) in VULNERABLE_SPRITEMAPS


def seated(state: SuperMetroidState, strategy: PhantoonStrategy | None = None) -> bool:
    """Standing/crouching in the left-corner floor seat (not morph, not air)."""
    strat = strategy or PhantoonStrategy()
    if is_morph(int(state.pose)):
        return False
    if int(state.pose) in (81, 82, 164):
        return False
    return (
        strat.seat_x_min <= int(state.samus_x) <= strat.seat_x_max
        and strat.floor_y_min <= int(state.samus_y) <= strat.floor_y_max
    )


def eye_ilist_open(ilist: int) -> bool:
    """True when the eye-slot instruction list is the open/look window."""
    return _in_il(int(ilist), IL_EYE_OPEN) or _in_il(int(ilist), IL_EYE_LOOK)


def func_vulnerable(func: int) -> bool:
    """True when body function $0FB2 is a damage window."""
    return int(func) in VULNERABLE_FUNCS


def rain_vulnerable(func: int) -> bool:
    """True on flame-rain vuln ($D767 / $D788). Do not jump under the body."""
    return int(func) in RAIN_VULN_FUNCS


def rain_phase(func: int) -> bool:
    """True on the flame-rain cycle (D82A…). Morph in a corner; do not stand."""
    return int(func) in RAIN_PHASE_FUNCS


# Only rain (48, 96). (56, 113) jumped p83; (88, 64) crossed the body.
RAIN_FIRE_X_MAX = 56
RAIN_FIRE_Y_MIN = 88
RAIN_FIRE_Y_MAX = 104


def rain_charge_ok(
    enemy_x: int,
    enemy_y: int = 96,
    *,
    max_x: int = RAIN_FIRE_X_MAX,
) -> bool:
    """True only for rain park ≈(48, 96). Skip (56, 113) and (53, 82)."""
    return (
        0 < int(enemy_x) <= max_x
        and RAIN_FIRE_Y_MIN <= int(enemy_y) <= RAIN_FIRE_Y_MAX
    )


def charge_window_ok(
    func: int,
    enemy_x: int,
    enemy_y: int = 96,
    *,
    skip_x: int = 155,
) -> bool:
    """W1 left fig-8 (~120) or rain (48, 96). Skip (53, 82) and x=219."""
    if right_park(enemy_x, skip_x=skip_x):
        return False
    if rain_phase(func):
        return rain_vulnerable(func) and rain_charge_ok(enemy_x, enemy_y)
    # W1 fig-8 only (~120). Skip (53, 82) and (83, 64) from the left seat.
    return 100 <= int(enemy_x) < skip_x


def right_park(enemy_x: int, *, skip_x: int = 155) -> bool:
    """True when the eye is on the right half (measured W2 fig-8 (203, 83))."""
    return int(enemy_x) >= skip_x


def _dead(session: ControllerSession) -> bool:
    st = session.state
    return int(st.health) == 0 or st.phase is GameplayPhase.DEATH_OR_GAME_OVER


def _face_right(session: ControllerSession) -> None:
    if session.state.facing == 8:
        return
    hold(session, 1, "RIGHT", reason="phan_face")


def _flame_snipe_tap(session: ControllerSession, strategy: PhantoonStrategy) -> None:
    """Uncharged UP taps from the living seat (the policy that lived at 99)."""
    st = session.state
    if is_morph(int(st.pose)):
        try:
            unmorph(session)
        except Exception:
            hold(session, 1, reason="phan_farm_idle")
        return
    if int(st.selected_item) != WEAPON_BEAM:
        try:
            ensure_weapon(session, WEAPON_BEAM)
        except RuntimeError:
            hold(session, 1, reason="phan_farm_idle")
        return
    if int(st.samus_y) < strategy.floor_y_min:
        hold(session, 1, reason="phan_fall_in")
        return
    if int(st.pose) in HURT_POSES:
        hold(session, 1, reason="phan_hurt")
        return
    # Never A on skip — leftover jump poses idle until they land.
    if int(st.pose) in (21, 22, 25, 43, 44, 81, 82):
        hold(session, 1, reason="phan_farm_land")
        return
    if int(st.samus_x) > strategy.seat_x_max:
        hold(session, 1, "LEFT", reason="phan_farm_left")
        return
    names = ["RIGHT"] if int(st.facing) != 8 else ["UP"]
    if session.frame % 8 < 2:
        names.append("X")
    hold(session, 1, *names, reason="phan_farm_snipe")


def _rain_corner_wait(session: ControllerSession, strategy: PhantoonStrategy) -> None:
    """Skip-right / rain: pose-3 UP+tap X (living seat). Do not sit-charge."""
    _flame_snipe_tap(session, strategy)


def _go_to_seat(session: ControllerSession, strategy: PhantoonStrategy) -> None:
    """Land from the door-fall pin and park in the left-corner floor seat."""
    if session.state.samus_y < strategy.floor_y_min:
        for _ in range(180):
            if session.state.samus_y >= strategy.floor_y_min or _dead(session):
                break
            hold(session, 1, reason="phan_fall_in")
    settle_standing(
        session,
        min_y=strategy.floor_y_min,
        max_frames=80,
        reason="phan_land",
    )
    if is_morph(session.state.pose):
        try:
            unmorph(session)
        except Exception:
            return
    if seated(session.state, strategy) or _dead(session) or session.state.enemy0_hp == 0:
        if seated(session.state, strategy):
            _face_right(session)
            try:
                ensure_weapon(session, strategy.weapon)
            except RuntimeError:
                pass
        return

    for _ in range(90):
        st = session.state
        if _dead(session) or seated(st, strategy) or st.enemy0_hp == 0:
            break
        if st.samus_y < strategy.floor_y_min:
            hold(session, 1, reason="phan_fall_in")
            continue
        if is_morph(st.pose):
            try:
                unmorph(session)
            except Exception:
                return
            continue
        if st.samus_x < strategy.seat_x_min:
            hold(session, 1, "RIGHT", reason="phan_seat_right")
        elif st.samus_x > strategy.seat_x_max:
            hold(session, 1, "LEFT", reason="phan_seat_left")
        else:
            hold(session, 1, reason="phan_seat_idle")
    if not _dead(session) and session.state.enemy0_hp > 0:
        _face_right(session)
        try:
            ensure_weapon(session, strategy.weapon)
        except RuntimeError:
            pass


def _boss_bit_set(session: ControllerSession) -> bool:
    """True when Wrecked Ship ``$7E:D82B`` bit 0 (Phantoon) is set."""
    env = getattr(session, "env", None)
    if env is not None:
        try:
            ram = read_bank7e_wram(env)
            return bool(int(ram[ADDR_WS_BOSS_BITS]) & PHANTOON_BOSS_BIT)
        except Exception:
            pass
    bits = getattr(session.state, "boss_bits", ())
    return len(bits) > 3 and bool(int(bits[3]) & PHANTOON_BOSS_BIT)


# ---------------------------------------------------------------------------
# Clean reactive Phantoon fight (right-wall curtain + short-beam dash + drops)
# ---------------------------------------------------------------------------

CLEAN_RIGHT_WALL_X = 216
CLEAN_RIGHT_WALL_ANCHOR = 217
PHANTOON_IGNORED_PROJ_ID = 0xF345
QUIET_PRECHARGE_FUNCS: frozenset[int] = frozenset(
    {0xD6B9, 0xD6D4, 0xD72D, FUNC_RAIN_MOVE, FUNC_RAIN_HIDE, FUNC_RAIN_NEXT}
)


@dataclass(frozen=True)
class CleanPhantoonConfig:
    """Tuning parameters for the Clean reactive Phantoon fight."""

    dash_chg: int = 44
    dash_max_adx: int = 150
    dash_min_hp: int = 45
    missile_reserve: int = 2
    tap_mod: int = 4
    hold_charge_threshold: int = 50
    grab_max_dx: int = 52
    grab_flame_y: int = 115
    short_beam_range: int = 90
    max_fight_frames: int = 16_000
    boss_bit_grace_frames: int = 1_500


@dataclass(frozen=True)
class PhantoonCleanResult:
    """Outcome summary of :func:`play_phantoon_clean_fight`."""

    outcome: str
    frames: int
    kill_frame: int | None
    health: int
    missiles: int
    super_missiles: int
    power_bombs: int
    hits_landed: int
    damage_taken_events: int
    heal_events: int


def read_phantoon_projectiles(
    env: Any,
) -> tuple[tuple[tuple[int, int, int], ...], tuple[tuple[int, int, int], ...]]:
    """Split live enemy projectiles into ``(flames, pickups)`` from WRAM.

    Pickups use projectile header ``0xF337`` (``PICKUP_PROJ_ID``); separating
    them from active Phantoon flames (``0x9C29``, ``0x9C37``) prevents treating
    health/missile drops as hazards.
    """
    ram = _ram(env)
    need = ADDR_PROJ_ILIST + N_ENEMY_PROJECTILES * 2
    if ram is None or len(ram) < need:
        return (), ()
    flames: list[tuple[int, int, int]] = []
    pickups: list[tuple[int, int, int]] = []
    for slot in range(N_ENEMY_PROJECTILES):
        pid = _u16(ram, ADDR_PROJ_ID + slot * 2)
        if not pid or pid == PHANTOON_IGNORED_PROJ_ID:
            continue
        px = _u16(ram, ADDR_PROJ_X + slot * 2)
        py = _u16(ram, ADDR_PROJ_Y + slot * 2)
        if pid == PICKUP_PROJ_ID:
            ilist = _u16(ram, ADDR_PROJ_ILIST + slot * 2)
            pickups.append((ilist, px, py))
        else:
            flames.append((pid, px, py))
    return tuple(flames), tuple(pickups)


def clean_phantoon_step_action(
    state: SuperMetroidState,
    *,
    func: int,
    func_vuln: bool,
    charge: int,
    eye_x: int,
    eye_y: int,
    flames: tuple[tuple[int, int, int], ...],
    pickups: tuple[tuple[int, int, int], ...],
    fight_frame: int,
    last_shot_frame: int,
    a_prev: bool,
    config: CleanPhantoonConfig | None = None,
) -> tuple[tuple[str, ...], str, bool]:
    """Pure one-frame reactive decision for the Clean Phantoon fight.

    Returns ``(buttons, reason, fired_ammo_shot)``. Designed for No-Long-Beam
    Charge+Wave+Ice+Spazer + Missiles/Supers with zero state loads or assist.
    """
    cfg = config or CleanPhantoonConfig()
    tap_fire = (fight_frame % cfg.tap_mod) < 2
    sx = int(state.samus_x)
    sy = int(state.samus_y)
    sel = int(state.selected_item)
    ehp = int(state.enemy0_hp)
    ex0 = int(state.enemy0_x)
    ey0 = int(state.enemy0_y)
    vdir = int(state.vertical_direction)

    # Death explosion: keep UP+X curtain up until $D82B bit 0 sets so lingering
    # flames cannot kill Samus post-kill, and leave Beam selected for exit.
    if ehp == 0:
        if sel != WEAPON_BEAM:
            return ("Y",), "phan_clean_death_cancel", False
        if flames:
            return (("UP", "X") if tap_fire else ("UP",)), "phan_clean_death_curtain", False
        return (), "phan_clean_death_wait", False

    if not func_vuln and sel != WEAPON_BEAM:
        return ("Y",), "phan_clean_cancel_beam", False

    # === VULNERABLE OPEN-EYE WINDOW ===
    if func_vuln:
        tx_eye = int(eye_x) or ex0
        ty_eye = int(eye_y) or ey0
        adx = abs(tx_eye - sx)
        gun_y = sy - 20

        want_super = ehp <= 600 and int(state.super_missiles) > 0
        use_charged = (not want_super) and sel == WEAPON_BEAM and charge >= CHARGE_FULL
        use_msl = (
            (not want_super)
            and (not use_charged)
            and (
                int(state.missiles) > cfg.missile_reserve
                or (ehp <= 400 and int(state.missiles) > 0)
            )
        )

        # Without Long Beam, Charge+Wave+Ice+Spazer dissipates past ~90 px.
        # Safely dash into short-beam range only when floor and boss body clear.
        if (
            (not want_super)
            and (not use_msl)
            and sel == WEAPON_BEAM
            and charge >= cfg.dash_chg
            and 74 < adx <= cfg.dash_max_adx
            and int(state.health) >= cfg.dash_min_hp
        ):
            tx = max(38, min(218, tx_eye + 62 if sx > tx_eye else tx_eye - 62))
            lo, hi = min(sx, tx), max(sx, tx)
            path_blocked = any(lo - 14 <= fx <= hi + 14 and fy > 136 for _, fx, fy in flames)
            body_blocked = ty_eye > 115 and lo - 22 <= tx_eye <= hi + 22
            if not path_blocked and not body_blocked:
                direction = "RIGHT" if tx > sx else "LEFT"
                return (direction, "B", "X"), "phan_clean_dash_range", False

        if use_msl or want_super or charge < cfg.dash_chg:
            if sx < CLEAN_RIGHT_WALL_X:
                if sel != WEAPON_BEAM and not use_msl and not want_super:
                    return ("Y",), "phan_clean_vuln_cancel", False
                btns = ("RIGHT", "B", "X") if (sel == WEAPON_BEAM and charge >= 15) else ("RIGHT", "B")
                return btns, "phan_clean_vuln_wall", False

        if adx < 42:
            if want_super:
                if sel != WEAPON_SUPERS:
                    return (("UP", "SELECT") if fight_frame % 2 == 0 else ("UP",)), "phan_clean_up_sel_super", False
                if fight_frame - last_shot_frame >= 11:
                    return ("UP", "X"), "phan_clean_up_super", True
                return ("UP",), "phan_clean_up_super_wait", False
            if use_charged:
                return ("UP",), "phan_clean_up_release", False
            if use_msl:
                if sel != WEAPON_MISSILES:
                    return (("UP", "SELECT") if fight_frame % 2 == 0 else ("UP",)), "phan_clean_up_sel_msl", False
                if fight_frame - last_shot_frame >= 10:
                    return ("UP", "X"), "phan_clean_up_msl", True
                return ("UP",), "phan_clean_up_msl_wait", False
            if sel != WEAPON_BEAM:
                return ("Y",), "phan_clean_up_cancel", False
            return ("UP", "X"), "phan_clean_up_charge", False

        want_face = 8 if tx_eye > sx else 4
        if int(state.facing) != want_face:
            turn = "RIGHT" if want_face == 8 else "LEFT"
            btns = (turn, "X") if (sel == WEAPON_BEAM and charge >= 15) else (turn,)
            return btns, "phan_clean_face_eye", False

        if ty_eye < 82 and adx < 120:
            aim_r = True
            target_gun_y = ty_eye + adx
            aligned = abs(gun_y - target_gun_y) <= 18
        else:
            aim_r = False
            target_gun_y = ty_eye
            aligned = abs(gun_y - ty_eye) <= 16

        if (not want_super) and (not use_charged) and (not use_msl):
            if sel != WEAPON_BEAM:
                return ("Y",), "phan_clean_chg_cancel", False
            if charge < 52:
                flame_vc = any(abs(fx - sx) < 26 and fy > 130 for _, fx, fy in flames)
                if flame_vc and charge < 25:
                    return (("UP", "X") if tap_fire else ("UP",)), "phan_clean_chg_guard", False
                return ("X",), "phan_clean_chg_hold", False
            grounded = sy >= 186 and vdir == 0
            need_jump = (gun_y > target_gun_y + 4) and ((grounded and not a_prev) or vdir == 1)
            btns_l = ["X"]
            if need_jump:
                btns_l.append("A")
            if aim_r:
                btns_l.append("R")
            return tuple(btns_l), "phan_clean_chg_prehop", False

        flame_over_head = any(abs(fx - sx) < 26 and 120 < fy < 185 for _, fx, fy in flames)
        if flame_over_head and sy >= 186 and not use_charged:
            if sel == WEAPON_BEAM and tap_fire:
                return ("UP", "X"), "phan_clean_head_guard", False
            return (), "phan_clean_head_wait", False

        grounded = sy >= 186 and vdir == 0
        need_jump = (gun_y > target_gun_y + 4) and ((grounded and not a_prev) or vdir == 1)
        btns_l = []
        if need_jump:
            btns_l.append("A")
        if aim_r:
            btns_l.append("R")

        if want_super:
            if sel != WEAPON_SUPERS:
                if fight_frame % 2 == 0:
                    btns_l.append("SELECT")
                return tuple(btns_l), "phan_clean_sel_super", False
            if aligned and fight_frame - last_shot_frame >= 11:
                btns_l.append("X")
                return tuple(btns_l), "phan_clean_fire_super", True
            return tuple(btns_l), "phan_clean_aim_super", False

        if use_charged:
            in_range = adx <= cfg.short_beam_range
            lo_x, hi_x = min(sx, tx_eye), max(sx, tx_eye)
            flame_blocking = any(
                lo_x + 8 < fx < hi_x - 8 and abs(fy - (sy - 16)) < 22
                for _, fx, fy in flames
            )
            if aligned and in_range and not flame_blocking:
                return tuple(btns_l), "phan_clean_release_charged", False
            btns_l.append("X")
            return tuple(btns_l), "phan_clean_hold_charged", False

        if sel != WEAPON_MISSILES:
            if fight_frame % 2 == 0:
                btns_l.append("SELECT")
            return tuple(btns_l), "phan_clean_sel_msl", False
        if aligned and fight_frame - last_shot_frame >= 10:
            btns_l.append("X")
            return tuple(btns_l), "phan_clean_fire_msl", True
        return tuple(btns_l), "phan_clean_aim_msl", False

    # === EYE CLOSED: SAFE DROP HARVEST + PINNED RIGHT-WALL DEFENSE ===
    if pickups and sy >= 186:
        cand = [p for p in pickups if abs(p[1] - CLEAN_RIGHT_WALL_ANCHOR) <= cfg.grab_max_dx and p[2] >= 165]
        if cand:
            px_t = min(cand, key=lambda p: abs(p[1] - sx))[1]
            lo, hi = min(sx, px_t), max(sx, px_t)
            path_flames = any(lo - 22 <= fx <= hi + 22 and fy > cfg.grab_flame_y for _, fx, fy in flames)
            body_danger = ey0 > 120 and lo - 28 <= ex0 <= hi + 28
            if not path_flames and not body_danger and abs(px_t - sx) > 5:
                direction = "RIGHT" if px_t > sx else "LEFT"
                btns = (direction, "B", "X") if charge >= 15 else (direction, "B")
                return btns, "phan_clean_grab_drop", False

    if sx < CLEAN_RIGHT_WALL_X:
        ahead = any(sx < fx <= sx + 34 and fy >= 152 for _, fx, fy in flames)
        over = any(abs(fx - sx) < 22 and 115 < fy < 180 for _, fx, fy in flames)
        if over and charge < 40:
            return (("UP", "X") if tap_fire else ("UP",)), "phan_clean_retreat_up", False
        if ahead and charge < 40:
            return (("RIGHT", "X") if tap_fire else ("RIGHT",)), "phan_clean_retreat_shot", False
        btns = ("RIGHT", "B", "X") if charge >= 15 else ("RIGHT", "B")
        return btns, "phan_clean_retreat_wall", False

    if int(state.facing) != 4:
        btns = ("LEFT", "X") if charge >= 15 else ("LEFT",)
        return btns, "phan_clean_wall_face", False

    flame_overhead = any(abs(fx - sx) < 30 and 50 < fy < 170 for _, fx, fy in flames)
    flame_low_side = any(18 <= abs(fx - sx) <= 58 and fy >= 156 for _, fx, fy in flames)
    flame_near = any(abs(fx - sx) < 56 and fy > 50 for _, fx, fy in flames)
    flame_danger = any(abs(fx - sx) < 34 and fy > 105 for _, fx, fy in flames)
    rain_quiet = func in QUIET_PRECHARGE_FUNCS

    if flame_low_side and not flame_overhead and charge < 50:
        return (("X",) if tap_fire else ()), "phan_clean_clear_low", False
    if (not flame_near) or (
        (not flame_danger)
        and (charge >= cfg.hold_charge_threshold or (rain_quiet and not flame_overhead))
    ):
        return ("UP", "X"), "phan_clean_precharge", False
    return (("UP", "X") if tap_fire else ("UP",)), "phan_clean_curtain", False


def play_phantoon_clean_fight(
    session: ControllerSession,
    *,
    config: CleanPhantoonConfig | None = None,
) -> PhantoonCleanResult:
    """Clean reactive Phantoon fight (zero state loads, zero assist).

    Holds the right wall with an ``UP+X`` flame curtain and low-flame horizontal
    clearing, harvests safe nearby ``0xF337`` drops, safely dashes into short-
    beam range (no Long Beam) for 300-dmg charged shots while checking flame
    line-of-sight, mixes 100-dmg Missiles (with reserve) and <=600 HP Super
    finishers, and keeps the curtain active through the death explosion until
    Wrecked Ship boss bit ``$7E:D82B & 1`` is set.
    """
    cfg = config or CleanPhantoonConfig()
    env = getattr(session, "env", None)
    st0 = session.state
    last_hp = int(st0.health)
    last_ehp = int(st0.enemy0_hp)
    hits = 0
    dmgs = 0
    heals = 0
    last_shot_frame = -99
    a_prev = False
    kill_frame: int | None = None
    death_frames = 0

    for fight_frame in range(cfg.max_fight_frames):
        st = session.state
        if int(st.room_id) != ROOM_PHANTOON:
            return PhantoonCleanResult(
                outcome="left_room",
                frames=fight_frame,
                kill_frame=kill_frame,
                health=int(st.health),
                missiles=int(st.missiles),
                super_missiles=int(st.super_missiles),
                power_bombs=int(st.power_bombs),
                hits_landed=hits,
                damage_taken_events=dmgs,
                heal_events=heals,
            )
        if _dead(session):
            return PhantoonCleanResult(
                outcome="samus_died",
                frames=fight_frame,
                kill_frame=kill_frame,
                health=0,
                missiles=int(st.missiles),
                super_missiles=int(st.super_missiles),
                power_bombs=int(st.power_bombs),
                hits_landed=hits,
                damage_taken_events=dmgs,
                heal_events=heals,
            )

        if int(st.door_transition) != 0 or int(st.game_state) != 8:
            a_prev = False
            hold(session, 1, reason="phan_clean_door_settle")
            continue

        if is_morph(int(st.pose)):
            a_prev = False
            try:
                unmorph(session)
            except Exception:
                hold(session, 1, reason="phan_clean_unmorph_idle")
            continue

        if int(st.health) != last_hp:
            if int(st.health) < last_hp:
                dmgs += 1
            else:
                heals += 1
            last_hp = int(st.health)
        if int(st.enemy0_hp) != last_ehp:
            if int(st.enemy0_hp) < last_ehp:
                hits += 1
            last_ehp = int(st.enemy0_hp)

        if int(st.enemy0_hp) == 0:
            if kill_frame is None:
                kill_frame = fight_frame
            if _boss_bit_set(session):
                return PhantoonCleanResult(
                    outcome="phantoon_defeated",
                    frames=fight_frame,
                    kill_frame=kill_frame,
                    health=int(st.health),
                    missiles=int(st.missiles),
                    super_missiles=int(st.super_missiles),
                    power_bombs=int(st.power_bombs),
                    hits_landed=hits,
                    damage_taken_events=dmgs,
                    heal_events=heals,
                )
            death_frames += 1
            if death_frames > cfg.boss_bit_grace_frames:
                return PhantoonCleanResult(
                    outcome="boss_bit_timeout",
                    frames=fight_frame,
                    kill_frame=kill_frame,
                    health=int(st.health),
                    missiles=int(st.missiles),
                    super_missiles=int(st.super_missiles),
                    power_bombs=int(st.power_bombs),
                    hits_landed=hits,
                    damage_taken_events=dmgs,
                    heal_events=heals,
                )

        extra = enemy_extra(env) if env is not None else {}
        fn = int(str(extra.get("func", "0x0")), 16) if extra else 0
        fv = bool(extra.get("func_vuln", False)) if extra else eye_open(st)
        chg = int(extra.get("charge", 0)) if extra else 0
        ex_x = int(extra.get("eye_x", 0)) if extra else int(st.enemy0_x)
        ex_y = int(extra.get("eye_y", 0)) if extra else int(st.enemy0_y)
        flames, pickups = read_phantoon_projectiles(env)

        btns, reason, fired_ammo = clean_phantoon_step_action(
            st,
            func=fn,
            func_vuln=fv,
            charge=chg,
            eye_x=ex_x,
            eye_y=ex_y,
            flames=flames,
            pickups=pickups,
            fight_frame=fight_frame,
            last_shot_frame=last_shot_frame,
            a_prev=a_prev,
            config=cfg,
        )
        if fired_ammo:
            last_shot_frame = fight_frame
        a_prev = "A" in btns
        hold(session, 1, *btns, reason=reason)

    st = session.state
    return PhantoonCleanResult(
        outcome="timeout",
        frames=cfg.max_fight_frames,
        kill_frame=kill_frame,
        health=int(st.health),
        missiles=int(st.missiles),
        super_missiles=int(st.super_missiles),
        power_bombs=int(st.power_bombs),
        hits_landed=hits,
        damage_taken_events=dmgs,
        heal_events=heals,
    )


__all__ = [
    "CHARGE_FULL",
    "CLEAN_RIGHT_WALL_ANCHOR",
    "CLEAN_RIGHT_WALL_X",
    "FLOOR_Y_MAX",
    "FLOOR_Y_MIN",
    "ADDR_WS_BOSS_BITS",
    "PHANTOON_BOSS_BIT",
    "PHANTOON_IGNORED_PROJ_ID",
    "QUIET_PRECHARGE_FUNCS",
    "ROOM_PHANTOON",
    "SEAT_X",
    "SEAT_X_MAX",
    "SEAT_X_MIN",
    "VULNERABLE_SPRITEMAPS",
    "WEAPON_BEAM",
    "WEAPON_MISSILES",
    "WEAPON_SUPERS",
    "CleanPhantoonConfig",
    "PhantoonCleanResult",
    "PhantoonStrategy",
    "charge_window_ok",
    "clean_phantoon_step_action",
    "enemy_extra",
    "eye_ilist_open",
    "eye_open",
    "func_vulnerable",
    "play_phantoon_clean_fight",
    "rain_charge_ok",
    "rain_phase",
    "rain_vulnerable",
    "read_phantoon_projectiles",
    "right_park",
    "seated",
]
