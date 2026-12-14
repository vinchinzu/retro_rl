"""Mother Brain development fight and the Clean post-Rainbow closeout."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from types import SimpleNamespace

import numpy as np

from retro_harness.actions import snes_action
from super_metroid.combat.features import (
    boss_defeated_in_state,
    features_from_state,
    mother_brain_catalog,
)
from super_metroid.combat.primitives import spray_action, ensure_weapon
from super_metroid.ram import (
    ADDR_ENEMY0_HP,
    ADDR_EVENT_FLAGS,
    ADDR_HEALTH,
    ADDR_SAMUS_X,
    BOMBS_MASK,
    EVENT_MOTHER_BRAIN_DEFEATED,
    MORPH_BALL_MASK,
    VARIA_MASK,
    GameplayPhase,
    SuperMetroidState,
    read_wram_u8,
    read_wram_u16,
)
from super_metroid.routes.controller_common import (
    CROUCH_POSES,
    fast_select_weapon,
    is_morph,
    morph_pose_confirmed,
    signed_vertical_velocity as _signed_vy,
    stand_fully,
)
from super_metroid.routes.runtime import ControllerSession, hold

ROOM_MOTHER_BRAIN = 0xDD58
WEAPON_MISSILES = 1
WEAPON_SUPERS = 2
PHASE_MB1 = "mb1"
PHASE_MB2 = "mb2"
PHASE_MB3 = "mb3"
ROOM_FIRST_ESCAPE = 0xDE4D
HYPER_BEAM_EQUIPPED = 0x1009
ENEMY_SLOT_SIZE = 0x40
ENEMY_ID_BASE = 0x0F78
BABY_METROID_ENEMY_ID = 0xECBF
ADDR_CHARGE_COUNTER = 0x0CD0
SPACE_JUMP_MASK = 0x0200
MB_REQUIRED_BEAMS = 0x100B  # Charge + Plasma + Ice + Wave
MB_RAINBOW_KNEEL_POSE = 0x00E9  # 233
MB_MIN_SURVIVAL_HP = 340
MB_MIN_AMMO_EQ = 38
# MB2 lookahead dodge: frames rolled ahead, and the macros tried when the default
# controller would be hit within them (each keeps the beam charging).
MB2_LOOK_FRAMES = 40
MB2_DODGE_COMMIT = 4
MB2_DODGES: tuple[tuple[tuple[str, ...], ...], ...] = (
    (("LEFT", "B", "A", "X"),) * 10,
    (("RIGHT", "B", "A", "X"),) * 10,
    (("A", "X"),) * 10,
    (("A", "X"),) * 5 + (("X",),) * 3 + (("A", "X"),) * 4,
    (("DOWN", "X"),) * 10,
    (("LEFT", "B", "X"),) * 10,
    (("RIGHT", "B", "X"),) * 10,
    (("X",),) * 10,
)


class _LookaheadSession:
    """Bare session over the live emulator for save/restore lookahead (the caller restores)."""

    def __init__(self, env: object) -> None:
        from super_metroid.ram import parse_state

        self._parse = parse_state
        self.env, self.frame = env, 0
        self.state = parse_state(env.get_ram())  # type: ignore[attr-defined]

    def step(self, action: object, reason: str = "") -> SuperMetroidState:
        self.env.step(action)  # type: ignore[attr-defined]
        self.frame += 1
        self.state = self._parse(self.env.get_ram())  # type: ignore[attr-defined]
        return self.state
MB_V8_ENTRY_DELAY = 10
MB_V8_FAST_ENTRY_DELAY = 6
_RINKA_ENEMY_ID = 0xD23F
_GLASS_PLM_ID = 0xD6DE

# MB2 live enemy-projectile classification ($1997..$19B9, 18 slots).
MB2_BOMB_PIDS = frozenset({0xCB59, 0x9650, 0x966C, 0x967A, 0xA17B})
MB2_RING_PIDS = frozenset({0xCB4B})
MB2_LASER_CHARGE_PID = 0xCB67
MB2_LASER_BEAM_PID = 0xCB75
MB2_BENIGN_PIDS = frozenset({0x0000, 0xE509, 0xCB91, 0xCB2F, 0xCB3D})


@dataclass(frozen=True)
class MB2ThreatPlan:
    """Classified live projectile evasion plan for Mother Brain Phase 2."""

    want_high: bool
    want_low: bool
    has_laser_beam: bool
    has_laser_charge: bool
    bomb_threat: bool
    ring_threat: bool


def check_mother_brain_phase12_entry(state: SuperMetroidState) -> list[str]:
    """Return entry/resource guard failure reasons for Mother Brain Phase 1 & 2."""
    failures: list[str] = []
    if state.room_id != ROOM_MOTHER_BRAIN:
        failures.append(f"expected room 0x{ROOM_MOTHER_BRAIN:04X}, got 0x{state.room_id:04X}")
    if state.health <= 0 or state.phase is GameplayPhase.DEATH_OR_GAME_OVER:
        failures.append(f"samus not alive (E={state.health}, phase={state.phase.value})")
    if state.game_state != 8:
        failures.append(f"expected ordinary game_state=8, got {state.game_state}")
    req_items = VARIA_MASK | MORPH_BALL_MASK | BOMBS_MASK | SPACE_JUMP_MASK
    if (state.equipped_items & req_items) != req_items:
        failures.append(
            f"missing required items (need 0x{req_items:04X}, got 0x{state.equipped_items:04X})"
        )
    if (state.equipped_beams & MB_REQUIRED_BEAMS) != MB_REQUIRED_BEAMS:
        failures.append(
            f"missing required beams (need 0x{MB_REQUIRED_BEAMS:04X}, got 0x{state.equipped_beams:04X})"
        )
    ammo_eq = state.missiles + 3 * state.super_missiles
    if ammo_eq < MB_MIN_AMMO_EQ:
        failures.append(
            f"insufficient MB1 ammo: M={state.missiles}, S={state.super_missiles} "
            f"(eq={ammo_eq} < {MB_MIN_AMMO_EQ})"
        )
    total_hp = state.health + state.reserve_health
    if total_hp < MB_MIN_SURVIVAL_HP:
        failures.append(
            f"insufficient survival energy for Rainbow Beam: E={state.health}, "
            f"R={state.reserve_health} (total={total_hp} < {MB_MIN_SURVIVAL_HP})"
        )
    return failures


def choose_mb1_weapon(glass_hits: int, mb_hp: int, missiles: int, supers: int) -> int:
    """Choose Missiles (1) for glass / low-HP finish or Supers (2) for MB1 damage."""
    if glass_hits < 6 and mb_hp == 3000 and missiles > 0:
        return WEAPON_MISSILES
    if supers > 0 and mb_hp >= 250:
        return WEAPON_SUPERS
    if missiles > 0:
        return WEAPON_MISSILES
    if supers > 0:
        return WEAPON_SUPERS
    raise RuntimeError(f"Out of ammo on MB1 (glass_hits={glass_hits}, mb_hp={mb_hp})")


def classify_mb2_threats(
    projs: tuple[tuple[int, int, int], ...] | list[tuple[int, int, int]],
    samus_x: int,
    laser_chg_frames: int,
    *,
    samus_y: int = 195,
) -> MB2ThreatPlan:
    """Classify active MB2 ``(pid, px, py)`` projectiles into high/low evasion targets."""
    laser_beams = [(px, py) for pid, px, py in projs if pid == MB2_LASER_BEAM_PID]
    has_laser_chg = any(pid == MB2_LASER_CHARGE_PID for pid, _, _ in projs)
    laser_wants_low = False
    laser_wants_high = False
    if laser_beams:
        rb_x, rb_y = max(laser_beams, key=lambda t: t[0])
        lb_x, lb_y = min(laser_beams, key=lambda t: t[0])
        if rb_x > lb_x + 10:
            y_at_s = rb_y + ((rb_y - lb_y) / (rb_x - lb_x)) * max(0, samus_x - rb_x)
            if y_at_s < 145.0:
                laser_wants_low = True
            else:
                laser_wants_high = True
        else:
            # First frames of laser spawn at MB2 eye (~100,100) aimed at Samus's current y:
            # immediately jump opposite Samus's current height instead of waiting for slope!
            if samus_y >= 130:
                laser_wants_high = True
            else:
                laser_wants_low = True
    elif has_laser_chg:
        # Bait laser LOW on the floor during charge so frame-0 jump clears it by 80+ px.
        laser_wants_low = True

    bomb_threat = any(pid in MB2_BOMB_PIDS and 85 <= px <= samus_x + 42 for pid, px, _ in projs)
    rings = [(px, py) for pid, px, py in projs if pid in MB2_RING_PIDS and 95 <= px <= samus_x + 28]
    ring_high_only = bool(rings) and all(px >= 145 and py < 105 for px, py in rings)
    ring_threat = bool(rings) and not ring_high_only
    want_low = (laser_wants_low and not bomb_threat and not ring_threat) or (
        ring_high_only and not bomb_threat and not laser_wants_high
    )
    want_high = (not want_low) and (laser_wants_high or bomb_threat or ring_threat)
    return MB2ThreatPlan(
        want_high=want_high,
        want_low=want_low,
        has_laser_beam=bool(laser_beams),
        has_laser_charge=has_laser_chg,
        bomb_threat=bomb_threat,
        ring_threat=ring_threat,
    )


def choose_mb2_action(
    state: SuperMetroidState,
    *,
    head_xy: tuple[int, int],
    charge: int,
    plan: MB2ThreatPlan,
    can_fire: bool,
    jump_held: bool,
) -> tuple[tuple[str, ...], bool, str]:
    """Return ``(buttons, next_jump_held, reason)`` for one MB2 combat frame."""
    hx, hy = head_xy
    svy = _signed_vy(state)

    if plan.want_high:
        # Never break spin into a midair shot while bombs or rings are active below.
        if (
            can_fire
            and charge >= 60
            and state.facing_left
            and state.samus_y <= 84
            and not plan.bomb_threat
            and not plan.ring_threat
            and not plan.has_laser_beam
            and abs((state.samus_y - 16) - hy) <= 26
        ):
            return ("LEFT",), False, "mb2_air_fire"
        # From crouch on floor, stand 1f before spin-jumping so A initiates a real Space Jump.
        if state.vertical_direction == 0 and state.pose in CROUCH_POSES:
            return ("UP", "X"), False, "mb2_stand_jump"
        # On ground takeoff, take a 1-frame runup; jump RIGHT if drifted near MB2 (x<215).
        if state.vertical_direction == 0:
            want_r = state.samus_x < 215
            takeoff_dir = "RIGHT" if want_r else "LEFT"
            wrong_face = (want_r and not state.facing_right) or ((not want_r) and not state.facing_left)
            if wrong_face:
                return (takeoff_dir, "X"), False, "mb2_turn_jump"
            if state.movement_type != 1 or jump_held:
                return (takeoff_dir, "B", "X"), False, "mb2_runup"
            return (takeoff_dir, "B", "X", "A"), True, "mb2_dodge_high"
        # In air: keep high (y <= 68) near x=216..235; Space Jump window requires falling svy >= 2.
        steer = "RIGHT" if state.samus_x < 216 else "LEFT"
        want_up = state.samus_y > 62
        want_a = (
            (state.vertical_direction == 1 and state.samus_y > 46)
            or (svy >= 2 and not jump_held)
        ) if want_up else False
        btns = (steer, "X", "A") if want_a else (steer, "X")
        return btns, want_a, "mb2_dodge_high"

    if state.samus_x < 230:
        if state.vertical_direction == 0 and not state.facing_right:
            return ("RIGHT", "X"), False, "mb2_turn_r"
        return ("RIGHT", "X"), False, "mb2_pos_r"
    if not state.facing_left:
        return ("LEFT", "X"), False, "mb2_face_l"
    if (
        can_fire
        and charge >= 60
        and not plan.has_laser_beam
        and (state.vertical_direction == 0 or abs((state.samus_y - 16) - hy) <= 24)
    ):
        aim = "LEFT" if abs((state.samus_y - 16) - hy) <= 24 else "R"
        return (aim,), False, "mb2_fire"
    if plan.want_low and state.vertical_direction == 0:
        return ("DOWN", "X"), False, "mb2_duck_chg"
    return ("R", "X"), False, "mb2_chg"


def play_mother_brain_phase12(session: ControllerSession, *, dodge_lookahead: bool = False) -> SuperMetroidState:
    """Mother Brain (0xDD58) restore-free Phase 1 & 2 through Rainbow Kneel (pose 233).

    Uses reactive Ice Zebetite Skip (zero pause menu, Screw Attack on), two
    ``r09`` bomb-bounce morph tunnels, dry-ledge Glass + MB1 short-hop kills,
    zero-restore Charge+Plasma+Wave+Ice MB2 with live projectile/laser evasion,
    and post-MB2 lingering-threat dodge until Rainbow Kneel (``pose == 0xE9``)
    for handoff to :func:`play_mother_brain_closeout`.
    """
    label = "mother_brain_phase12"
    env = session.env
    failures = check_mother_brain_phase12_entry(session.state)
    if failures:
        raise RuntimeError(f"{label}: entry guard failed: {'; '.join(failures)}")

    def _u16(ram: object, off: int) -> int:
        return int(ram[off]) | (int(ram[off + 1]) << 8)  # type: ignore[index]

    def _mb_hp() -> int:
        return read_wram_u16(env, ENEMY_ID_BASE + ENEMY_SLOT_SIZE + 0x14)

    def _mb_head() -> tuple[int, int]:
        base = ENEMY_ID_BASE + ENEMY_SLOT_SIZE
        return (read_wram_u16(env, base + 2), read_wram_u16(env, base + 6))

    def _glass_hits() -> int:
        for slot in range(39, -1, -1):
            if read_wram_u16(env, 0x1C37 + 2 * slot) == _GLASS_PLM_ID:
                return read_wram_u16(env, 0x1DC7 + 2 * slot)
        return 99

    def _rinka_near_zeb1() -> tuple[int, int, int, int] | None:
        ram = env.get_ram()  # type: ignore[attr-defined]
        best: tuple[int, int, int, int] | None = None
        for slot in range(16):
            b = ENEMY_ID_BASE + slot * ENEMY_SLOT_SIZE
            if _u16(ram, b) == _RINKA_ENEMY_ID and _u16(ram, b + 0x14) > 0:
                rx, ry = _u16(ram, b + 2), _u16(ram, b + 6)
                frz, props = _u16(ram, b + 0x26), _u16(ram, b + 0x0E)
                if 805 <= rx <= 845 and 145 <= ry <= 185:
                    cand = (rx, ry, frz, props)
                    if slot == 3 or best is None:
                        best = cand
                        if slot == 3:
                            return best
        return best

    def _all_rinkas() -> list[tuple[int, int, int]]:
        ram = env.get_ram()  # type: ignore[attr-defined]
        out: list[tuple[int, int, int]] = []
        for slot in range(16):
            b = ENEMY_ID_BASE + slot * ENEMY_SLOT_SIZE
            if _u16(ram, b) == _RINKA_ENEMY_ID and _u16(ram, b + 0x14) > 0:
                out.append((_u16(ram, b + 2), _u16(ram, b + 6), _u16(ram, b + 0x0E)))
        return out

    def _active_projs() -> list[tuple[int, int, int]]:
        ram = env.get_ram()  # type: ignore[attr-defined]
        out: list[tuple[int, int, int]] = []
        for j in range(18):
            pid = _u16(ram, 0x1997 + 2 * j)
            if pid in MB2_BENIGN_PIDS:
                continue
            out.append((pid, _u16(ram, 0x1A4B + 2 * j), _u16(ram, 0x1A93 + 2 * j)))
        return out

    def _check_alive(phase: str) -> SuperMetroidState:
        st = session.state
        if st.room_id != ROOM_MOTHER_BRAIN:
            raise RuntimeError(f"{label}[{phase}]: left Mother Brain room (0x{st.room_id:04X})")
        if st.health <= 0 or st.phase is GameplayPhase.DEATH_OR_GAME_OVER:
            raise RuntimeError(f"{label}[{phase}]: Samus died at ({st.samus_x},{st.samus_y})")
        return st

    def _fast_select(target: int, tag: str) -> None:
        fast_select_weapon(session, target, label=f"{label}_{tag}")

    def _morph(tag: str) -> None:
        morph_pose_confirmed(session, label=f"{label}_{tag}", attempts=6)

    def _unmorph(tag: str) -> None:
        stand_fully(session, label=f"{label}_{tag}", attempts=12)

    _fast_select(0, "init")
    if is_morph(session.state.pose) or session.state.pose in CROUCH_POSES:
        _unmorph("init")

    # === Phase 1: Reactive Ice Zebetite Skip past Zeb1 (x=824) ===
    for attempt in range(6):
        s = _check_alive("p1_zeb_skip")
        if s.samus_x < 810:
            break
        # On retries, ensure we are standing unmorphed east of Zeb1 and reset onto ledge if low.
        if attempt > 0 and s.samus_y > 165:
            jump_h = False
            for _ in range(90):
                s = _check_alive("p1_reset")
                if s.samus_x >= 942 and s.samus_y <= 145 and s.vertical_direction == 0:
                    break
                svy = _signed_vy(s)
                want_a = (
                    (s.vertical_direction == 1 and s.samus_y > 95)
                    or (s.vertical_direction == 0 and not jump_h)
                    or (svy >= 2 and not jump_h)
                ) if s.samus_y > 130 else False
                hold(session, 1, "RIGHT", *(("A",) if want_a else ()), reason=f"{label}_p1_reset")
                jump_h = want_a
        if session.state.samus_x > 870:
            for _ in range(90):
                s = _check_alive("p1_run")
                if s.samus_x <= 942:
                    break
                if s.vertical_direction == 0 and not s.facing_left:
                    hold(session, 1, "LEFT", reason=f"{label}_p1_turn")
                else:
                    hold(session, 1, "LEFT", "B", reason=f"{label}_p1_run")
            hold(session, 1, "LEFT", "R", "A", reason=f"{label}_p1_j1")
        for f in range(160):
            s = _check_alive("p1_bump")
            if s.invincibility_timer > 50:
                break
            want_a = (
                (s.vertical_direction == 1 and s.samus_y > 82)
                or (s.vertical_direction == 0 and f % 2 == 0)
            )
            btns = (
                ("R", "A")
                if (s.samus_x <= 840 and s.vertical_direction == 0 and want_a)
                else ("LEFT", "R", *(("A",) if want_a else ()))
            )
            hold(session, 1, *btns, reason=f"{label}_p1_bump")
        hold(session, 5, reason=f"{label}_p1_kb")
        for _ in range(28):
            if _check_alive("p1_drift").samus_x <= 837:
                break
            hold(session, 1, "LEFT", reason=f"{label}_p1_drift")
        hold(session, 1, reason=f"{label}_p1_gap")
        froze = False
        for _ in range(32):
            s = _check_alive("p1_freeze")
            r3 = _rinka_near_zeb1()
            if r3 is not None and r3[2] > 0:
                froze = True
                break
            if s.samus_y >= 145 and r3 is not None and (r3[3] & 0x0400) == 0:
                hold(session, 1, "DOWN", "RIGHT", reason=f"{label}_p1_aim")
                hold(session, 1, "DOWN", "RIGHT", "X", reason=f"{label}_p1_shoot")
                r3_now = _rinka_near_zeb1()
                if r3_now is not None and r3_now[2] > 0:
                    froze = True
                    break
            else:
                hold(session, 1, "DOWN", reason=f"{label}_p1_fall")
        if froze:
            hold(session, 2, "LEFT", reason=f"{label}_p1_stand")
            hold(session, 5, "A", reason=f"{label}_p1_hop")
            hold(session, 1, "B", "DOWN", "A", reason=f"{label}_p1_da")
            for _ in range(42):
                if _check_alive("p1_clip").samus_x < 805:
                    break
                hold(session, 1, "B", "LEFT", reason=f"{label}_p1_clip")
    if session.state.samus_x >= 810:
        s = session.state
        raise TimeoutError(
            f"{label}[p1_zeb_skip]: failed to clip past Zeb1 after 6 attempts at "
            f"({s.samus_x},{s.samus_y}) E={s.health}"
        )

    # === Phase 2: Two r09 bomb-bounce morph tunnels + dry ledge alignment ===
    def _cross_r09_tunnel(wait_x: int, exit_x: int, tag: str) -> None:
        jump_held = False
        bomb_cd = 0
        for _ in range(580):
            s = _check_alive(tag)
            if s.samus_x <= exit_x:
                _unmorph(tag)
                return
            if is_morph(s.pose):
                if s.selected_item != 0:
                    _fast_select(0, tag)
                if s.samus_y <= 156:
                    hold(session, 1, "LEFT", reason=f"{label}_{tag}_roll")
                elif s.samus_y > 176:
                    _unmorph(tag)
                else:
                    if bomb_cd <= 0 and s.vertical_direction == 0 and s.samus_x <= wait_x + 6:
                        hold(session, 2, "LEFT", "X", reason=f"{label}_{tag}_bomb")
                        bomb_cd = 52
                    else:
                        bomb_cd -= 1
                        steer = (
                            ("LEFT",) if s.samus_x > wait_x - 2
                            else ("RIGHT",) if s.samus_x < wait_x - 6
                            else ("LEFT",)
                        )
                        hold(session, 1, *steer, reason=f"{label}_{tag}_wait")
                continue
            if abs(s.samus_x - wait_x) <= 10 and 148 <= s.samus_y <= 162 and s.vertical_direction == 0:
                _morph(tag)
                bomb_cd = 0
                jump_held = False
                continue
            svy = _signed_vy(s)
            steer = ("LEFT",) if s.samus_x > wait_x + 4 else ("RIGHT",) if s.samus_x < wait_x - 4 else ()
            want_up = s.samus_y > 142 if abs(s.samus_x - wait_x) < 40 else s.samus_y > 102
            want_a = (
                (s.vertical_direction == 1)
                or (s.vertical_direction == 0 and not jump_held)
                or (svy >= 2 and not jump_held)
            ) if want_up else False
            if want_a and s.vertical_direction == 0 and steer and s.pose not in (137, 138):
                want_r = "RIGHT" in steer
                if (want_r and not s.facing_right) or ((not want_r) and not s.facing_left):
                    hold(session, 1, *steer, reason=f"{label}_{tag}_turn")
                    jump_held = False
                    continue
                if s.movement_type == 0:
                    hold(session, 1, *steer, "B", reason=f"{label}_{tag}_runup")
                    jump_held = False
                    continue
            btns = list(steer)
            if steer and abs(s.samus_x - wait_x) > 30 and s.pose not in (137, 138):
                btns.append("B")
            if want_a:
                btns.append("A")
            hold(session, 1, *btns, reason=f"{label}_{tag}_fly")
            jump_held = want_a
        s = session.state
        raise TimeoutError(f"{label}[{tag}]: timed out at ({s.samus_x},{s.samus_y}) pose={s.pose}")

    def _align_dry_ledge() -> None:
        jump_held = False
        for _ in range(260):
            s = _check_alive("p2_ledge")
            if 192 <= s.samus_x <= 204 and s.samus_y <= 159 and s.vertical_direction == 0:
                if not s.facing_left:
                    hold(session, 1, "LEFT", reason=f"{label}_ledge_fl")
                return
            svy = _signed_vy(s)
            steer = ("LEFT",) if s.samus_x > 202 else ("RIGHT",) if s.samus_x < 194 else ()
            want_up = s.samus_y > 158
            want_a = (
                (s.vertical_direction == 1)
                or (s.vertical_direction == 0 and not jump_held)
                or (svy >= 2 and not jump_held)
            ) if want_up else False
            hold(session, 1, *steer, *(("A",) if want_a else ()), reason=f"{label}_align")
            jump_held = want_a

    _cross_r09_tunnel(648, 616, "p2_tun1")
    _cross_r09_tunnel(264, 236, "p2_tun2")
    _align_dry_ledge()

    # === Phase 3: Glass (6M) + MB1 (3,000 HP) from dry ledge (195..201, 155) ===
    last_shot_f = -99
    for f in range(2600):
        s = _check_alive("p3_mb1")
        hp = _mb_hp()
        if hp == 0:
            break
        if s.samus_y > 162 or s.samus_x < 188 or s.samus_x > 210:
            _align_dry_ledge()
            continue
        want_sel = choose_mb1_weapon(_glass_hits(), hp, s.missiles, s.super_missiles)
        if s.selected_item != want_sel:
            _fast_select(want_sel, "p3_sel")
            continue
        if not s.facing_left:
            hold(session, 1, "LEFT", reason=f"{label}_p3_fl")
            continue
        blocking = any(
            125 <= rx <= s.samus_x + 8 and abs(ry - (s.samus_y - 10)) <= 20
            for rx, ry, _ in _all_rinkas()
        )
        cooldown = 10 if want_sel == WEAPON_MISSILES else 19
        if s.vertical_direction == 0:
            if f - last_shot_f >= cooldown - 6:
                hold(session, 1, "A", reason=f"{label}_p3_hop")
            else:
                steer = ("LEFT",) if s.samus_x > 201 else ("RIGHT",) if s.samus_x < 195 else ()
                hold(session, 1, *steer, reason=f"{label}_p3_wait")
        else:
            if 108 <= s.samus_y <= 132 and f - last_shot_f >= cooldown and not blocking:
                hold(session, 2, "X", reason=f"{label}_p3_fire")
                last_shot_f = f
            else:
                want_a = s.vertical_direction == 1 and s.samus_y > 116
                hold(session, 1, *(("A",) if want_a else ()), reason=f"{label}_p3_air")
    else:
        s = session.state
        raise TimeoutError(
            f"{label}[p3_mb1]: timed out (hp={_mb_hp()}, gh={_glass_hits()}, "
            f"M={s.missiles}, S={s.super_missiles}, E={s.health})"
        )

    # === Phase 4: MB2 (18,000 HP) zero-restore charged fight + Rainbow Kneel ===
    _fast_select(0, "p4_beam")
    for f in range(1800):
        s = _check_alive("p4_wait_spawn")
        if _mb_hp() > 3000:
            break
        if s.samus_y > 162:
            svy = _signed_vy(s)
            want_a = (
                s.vertical_direction == 1
                or (s.vertical_direction == 0 and f % 2 == 0)
                or (svy >= 2 and f % 2 == 0)
            )
            steer = ("LEFT",) if s.samus_x > 202 else ("RIGHT",) if s.samus_x < 194 else ()
            hold(session, 1, *steer, "X", *(("A",) if want_a else ()), reason=f"{label}_p4_up")
        else:
            steer = ("LEFT",) if s.samus_x > 203 else ("RIGHT",) if s.samus_x < 193 else ()
            hold(session, 1, *steer, "X", reason=f"{label}_p4_wait")
    else:
        raise TimeoutError(f"{label}[p4_wait_spawn]: MB2 did not spawn (hp={_mb_hp()})")

    # Drop right onto drained floor (x>=228, y=195) while pre-charging X.
    for _ in range(420):
        s = _check_alive("p4_drop")
        if s.samus_y >= 190 and s.samus_x >= 228 and s.vertical_direction == 0:
            break
        steer = ("RIGHT",) if s.samus_x < 232 else ()
        hold(session, 1, *steer, "X", reason=f"{label}_p4_drop")

    def _mb2_default(s: SuperMetroidState, mem: tuple[bool, int], f: int) -> tuple[tuple[str, ...], int, tuple[bool, int], str]:
        projs = _active_projs()
        plan = classify_mb2_threats(projs, s.samus_x, mem[1], samus_y=s.samus_y)
        chg_f = mem[1] + 1 if plan.has_laser_charge else (mem[1] if plan.has_laser_beam else 0)
        btns, held, why = choose_mb2_action(
            s,
            head_xy=_mb_head(),
            charge=read_wram_u16(env, ADDR_CHARGE_COUNTER),
            plan=plan,
            can_fire=f >= 280,
            jump_held=mem[0],
        )
        return btns, (2 if why in ("mb2_fire", "mb2_air_fire") else 1), (held, chg_f), why

    def _mb2_rollout(first: tuple[tuple[str, ...], ...], mem: tuple[bool, int], f0: int) -> tuple[int, int]:
        """Energy lost and MB2 damage dealt over the horizon: ``first`` frames, then the default."""
        probe = _LookaheadSession(env)
        e0, hp0, k = probe.state.health, _mb_hp(), 0
        for btns in first:
            hold(probe, 1, *btns, reason="mb2_look")
            mem, k = ("A" in btns, mem[1]), k + 1
        while k < MB2_LOOK_FRAMES and probe.state.health > 0 and _mb_hp() > 0:
            btns, n, mem, _why = _mb2_default(probe.state, mem, f0 + k)
            hold(probe, n, *btns, reason="mb2_look")
            k += n
        return e0 - max(0, probe.state.health), hp0 - _mb_hp()

    mem: tuple[bool, int] = (False, 0)
    dodges = 0
    for f in range(4800):
        s = _check_alive("p4_mb2")
        if _mb_hp() == 0:
            break
        if dodge_lookahead and _active_projs():
            snap = env.em.get_state()
            base_loss, _ = _mb2_rollout((), mem, f)
            env.em.set_state(snap)
            if base_loss > 0:
                best: tuple[tuple[int, int], tuple[tuple[str, ...], ...]] | None = None
                for macro in MB2_DODGES:
                    loss, dealt = _mb2_rollout(macro, mem, f)
                    env.em.set_state(snap)
                    if best is None or (loss, -dealt) < best[0]:
                        best = ((loss, -dealt), macro)
                if best is not None and best[0][0] < base_loss:
                    dodges += 1
                    for btns in best[1][:MB2_DODGE_COMMIT]:
                        hold(session, 1, *btns, reason=f"{label}_mb2_lookahead_dodge")
                        mem = ("A" in btns, mem[1])
                    continue
        btns, n, mem, why = _mb2_default(s, mem, f)
        hold(session, n, *btns, reason=f"{label}_{why}")
    else:
        s = session.state
        raise TimeoutError(f"{label}[p4_mb2]: timed out with MB2 hp={_mb_hp()}, E={s.health}")

    if dodge_lookahead:
        print(f"[{label}] MB2 down with E={session.state.health}; {dodges} lookahead dodges", flush=True)
    laser_chg_f = mem[1]
    # Post-MB2: keep dodging ANY lingering in-flight laser/bomb/ring until clear, then settle for Rainbow Kneel.
    jump_held = False
    for f in range(1800):
        s = _check_alive("p4_rainbow")
        if s.pose == MB_RAINBOW_KNEEL_POSE and s.game_state == 8:
            return s
        projs = _active_projs()
        if f < 220 and projs:
            plan = classify_mb2_threats(projs, s.samus_x, laser_chg_f, samus_y=s.samus_y)
            if plan.has_laser_charge:
                laser_chg_f += 1
            elif not plan.has_laser_beam:
                laser_chg_f = 0
            if plan.want_high:
                svy = _signed_vy(s)
                want_a = (
                    (s.vertical_direction == 1 and s.samus_y > 46)
                    or (s.vertical_direction == 0 and not jump_held)
                    or (svy >= 2 and not jump_held)
                ) if s.samus_y > 58 else False
                steer = "RIGHT" if s.samus_x < 226 else "LEFT"
                hold(session, 1, steer, *(("A",) if want_a else ()), reason=f"{label}_post_high")
                jump_held = want_a
                continue
            if plan.want_low and s.vertical_direction == 0:
                jump_held = False
                hold(session, 1, "DOWN", reason=f"{label}_post_low")
                continue
        jump_held = False
        steer = ("RIGHT",) if s.samus_x < 210 else ("LEFT",) if s.samus_x > 234 else ()
        hold(session, 1, *steer, reason=f"{label}_wait_rainbow")
    s = session.state
    raise TimeoutError(
        f"{label}[p4_rainbow]: Rainbow kneel (pose 0x{MB_RAINBOW_KNEEL_POSE:02X}) not reached: "
        f"pose={s.pose}, E={s.health}, xy=({s.samus_x},{s.samus_y})"
    )


def play_mother_brain_phase12_v8_entry(session: ControllerSession) -> SuperMetroidState:
    """:func:`play_mother_brain_phase12` after the searched V8 post-G4 entry delay.

    The fight depends on the arrival RNG: from the V8 r328 leave a save/restore
    sweep of 0..47 idle frames cleared only at 10 and 12 (10 is faster). A
    changed predecessor needs a new sweep.
    """
    hold(session, MB_V8_ENTRY_DELAY, reason="mother_brain_phase12_entry_delay")
    return play_mother_brain_phase12(session)


def play_mother_brain_phase12_v8_fast_entry(session: ControllerSession) -> SuperMetroidState:
    """Same fight, delay searched for the faster V8 Metroid-room line.

    From that line's r328 leave a 0..143 sweep cleared at 0, 1, 2, 5, 6 and 16.
    """
    hold(session, MB_V8_FAST_ENTRY_DELAY, reason="mother_brain_phase12_entry_delay")
    return play_mother_brain_phase12(session)


def _lookahead_hyper_kill(
    session: ControllerSession, hp_address: int, *,
    horizon: int = 40, home: int = 160, health_weight: float = 0.2, timeout_frames: int = 2200,
) -> int:
    """Play each Hyper shot along the soonest-hitting input; return lookahead restores."""
    env = session.env
    options = []
    for phase, steer, steps, aim, jump in product(
        (0, 1), ((), ("LEFT",), ("RIGHT",)), (3, 10), ((), ("R",), ("UP",)), (0, 8, 24)
    ):
        if not steer and steps != 3:
            continue
        options.append([snes_action(
            *(steer if i < steps else ()), *aim, *(("A",) if i < jump else ()),
            *(("X",) if i % 2 == phase else ()), dtype=np.int8,
        ) for i in range(horizon)])
    restores = spent = 0
    hp = read_wram_u16(env, hp_address)
    while hp:
        if spent >= timeout_frames:
            raise TimeoutError("Hyper Beam did not defeat Mother Brain")
        snapshot = env.em.get_state()
        health = read_wram_u16(env, ADDR_HEALTH)
        best = None  # (rank, frames to use, inputs, hit)
        for inputs in options:
            env.em.set_state(snapshot)
            restores += 1
            # Once some candidate hits, only look slightly past that frame.
            limit = horizon if best is None or best[0][0] else min(horizon, best[1] + 4)
            hit = 0
            for i, action in enumerate(inputs[:limit]):
                env.step(action)
                if read_wram_u16(env, hp_address) < hp:
                    hit = i + 1
                    break
            left = read_wram_u16(env, ADDR_HEALTH)
            if left == 0:
                continue
            used = hit or horizon
            cost = used + health_weight * (health - left) + 0.08 * abs(read_wram_u16(env, ADDR_SAMUS_X) - home)
            rank = (0 if hit else 1, cost)
            if best is None or rank < best[0]:
                best = (rank, used, inputs, hit)
        env.em.set_state(snapshot)
        if best is None:
            raise RuntimeError("no Mother Brain lookahead candidate survives")
        for action in best[2][: best[1] if best[3] else 6]:
            session.step(action, "mother_brain_closeout_lookahead")
            spent += 1
            if session.state.health <= 0 or session.state.phase is GameplayPhase.DEATH_OR_GAME_OVER:
                raise RuntimeError("Samus died during Mother Brain closeout")
            if read_wram_u16(env, hp_address) == 0:
                break
        hp = read_wram_u16(env, hp_address)
    return restores


def play_mother_brain_closeout_close(session: ControllerSession) -> SimpleNamespace:
    """:func:`play_mother_brain_closeout` with the close-range lookahead MB3 kill."""
    return play_mother_brain_closeout(session, lookahead=True)


def play_mother_brain_closeout(session: ControllerSession, *, lookahead: bool = False) -> SimpleNamespace | None:
    """From the Rainbow kneel or later, defeat MB3 and enter the escape."""
    env = session.env
    restores = 0
    if session.state.room_id != ROOM_MOTHER_BRAIN:
        raise RuntimeError("Mother Brain closeout requires the Mother Brain room")

    event_byte, event_bit = divmod(EVENT_MOTHER_BRAIN_DEFEATED, 8)

    def defeated() -> bool:
        return bool(read_wram_u8(env, ADDR_EVENT_FLAGS + event_byte) & (1 << event_bit))

    def step(*buttons: str) -> None:
        hold(session, 1, *buttons, reason="mother_brain_closeout")
        if session.state.health <= 0 or session.state.phase is GameplayPhase.DEATH_OR_GAME_OVER:
            raise RuntimeError("Samus died during Mother Brain closeout")

    if not defeated():
        for _ in range(8500):
            state = session.state
            if (
                state.equipped_beams == HYPER_BEAM_EQUIPPED
                and state.pose not in (0xE9, 0xEB)
                and all(
                    read_wram_u16(env, ENEMY_ID_BASE + slot * ENEMY_SLOT_SIZE)
                    != BABY_METROID_ENEMY_ID
                    for slot in range(16)
                )
            ):
                break
            step()
        else:
            raise TimeoutError("Mother Brain closeout is waiting for Hyper Beam")

        # The head is in slot 1. Aim diagonally up-left from the crater lip.
        hp_address = ADDR_ENEMY0_HP + ENEMY_SLOT_SIZE
        if lookahead:
            restores = _lookahead_hyper_kill(session, hp_address)
        for frame in range(2500):
            if read_wram_u16(env, hp_address) == 0:
                break
            state = session.state
            if state.samus_x < 231:
                step("RIGHT")
            elif not state.facing_left:
                step("LEFT")
            else:
                step("R", "X") if frame % 3 == 0 else step("R")
        else:
            raise TimeoutError("Hyper Beam did not defeat Mother Brain")

        for _ in range(1800):
            if defeated():
                break
            step()
        else:
            raise TimeoutError("Mother Brain defeat did not start the escape")

    # Let the death sequence clear the floor, then jump onto the west hatch.
    for _ in range(30):
        step()
    fall_frames = 0
    jump_held = False
    for frame in range(1200):
        state = session.state
        if state.room_id == ROOM_FIRST_ESCAPE and state.phase is GameplayPhase.ORDINARY_GAMEPLAY:
            return SimpleNamespace(fight=SimpleNamespace(rollout_restores=restores)) if lookahead else None
        if state.phase is not GameplayPhase.ORDINARY_GAMEPLAY:
            step()
            continue
        fall_frames = fall_frames + 1 if state.vertical_direction == 2 else 0
        x, y = state.samus_x, state.samus_y
        jump = x < 95 and y > 142 and (
            (state.vertical_direction == 0 and not jump_held)
            or state.vertical_direction == 1
            or (fall_frames >= 2 and not jump_held)
        )
        fire = x < 85 and y <= 155 and frame % 10 == 0
        step("LEFT", *(("A",) if jump else ()), *(("X",) if fire else ()))
        jump_held = jump
    raise TimeoutError("Mother Brain closeout did not reach the first escape room")


@dataclass(frozen=True)
class MotherBrainStrategy:
    """Tunable spray parameters for the three Mother Brain phases."""

    fire_period: int = 3
    max_fight_frames: int = 30_000
    weapon: int = WEAPON_MISSILES
    # HP values are the catalog's phase maxima; they label observed phases,
    # not progression state and are not written back to the emulator.
    phase_thresholds: tuple[int, int] = (3_000, 18_000)


@dataclass(frozen=True)
class MotherBrainEvidence:
    """Measured result of one development-only Mother Brain attempt."""

    start_frame: int
    body_zero_frame: int | None
    boss_bit_frame: int | None
    event_frame: int | None
    end_frame: int
    peak_body_hp: int
    min_body_hp: int
    action_frames: int
    final_body_hp: int
    boss_bit_set: bool
    event_set: bool
    phase_timeline: tuple[dict[str, object], ...]
    outcome: str

    def to_dict(self) -> dict[str, object]:
        return {
            "start_frame": self.start_frame,
            "body_zero_frame": self.body_zero_frame,
            "boss_bit_frame": self.boss_bit_frame,
            "event_frame": self.event_frame,
            "end_frame": self.end_frame,
            "peak_body_hp": self.peak_body_hp,
            "min_body_hp": self.min_body_hp,
            "action_frames": self.action_frames,
            "final_body_hp": self.final_body_hp,
            "boss_bit_set": self.boss_bit_set,
            "event_set": self.event_set,
            "phase_timeline": list(self.phase_timeline),
            "outcome": self.outcome,
        }


def mother_brain_phase(
    state: SuperMetroidState,
    strategy: MotherBrainStrategy = MotherBrainStrategy(),
) -> str:
    """Return the phase label implied by the observed enemy HP."""
    first, second = strategy.phase_thresholds
    hp = int(state.enemy0_hp)
    if hp <= first:
        return PHASE_MB1
    if hp <= second:
        return PHASE_MB2
    return PHASE_MB3


def _boss_bit_set(state: SuperMetroidState) -> bool:
    catalog = mother_brain_catalog()
    index = catalog.boss_area_index
    return bool(
        index is not None
        and index < len(state.boss_bits)
        and state.boss_bits[index] & catalog.boss_bit_mask
    )


def _event_set(state: SuperMetroidState) -> bool:
    event_id = mother_brain_catalog().defeat_event_id
    if event_id is None:
        return False
    byte_index = event_id >> 3
    return bool(
        byte_index < len(state.event_flags)
        and state.event_flags[byte_index] & (1 << (event_id & 7))
    )


def fight_mother_brain_action(
    state: SuperMetroidState,
    frame_index: int,
    strategy: MotherBrainStrategy = MotherBrainStrategy(),
) -> tuple[str, ...]:
    """Return one pure spray action, or no action after defeat/event."""
    catalog = mother_brain_catalog()
    if boss_defeated_in_state(state, catalog) or state.enemy0_hp == 0:
        return ()
    features = features_from_state(state, catalog)
    if features.enemy_defeated:
        return ()
    # Phase classification is retained for evidence and future phase-specific
    # policies; this first scaffold uses one spray policy for all phases.
    mother_brain_phase(state, strategy)
    return spray_action(
        frame_index,
        face="RIGHT",
        fire_period=strategy.fire_period,
        fire_hold_frames=1,
        jump_period=0,
        dash_when_not_jumping=True,
        fire_button="X",
    )


def play_mother_brain_fight(
    session: ControllerSession,
    *,
    strategy: MotherBrainStrategy = MotherBrainStrategy(),
) -> MotherBrainEvidence:
    """Run a bounded fight from an already-entered Mother Brain room.

    This is developmentOnly evidence.  It does not implement rainbow-beam or
    hyper-beam special handling, and it does not initiate the escape.
    """
    catalog = mother_brain_catalog()
    start = session.frame
    if session.state.room_id != ROOM_MOTHER_BRAIN:
        raise RuntimeError(
            f"Mother Brain fight expected room 0x{ROOM_MOTHER_BRAIN:04X}, "
            f"got 0x{session.state.room_id:04X}"
        )

    ensure_weapon(session, strategy.weapon)
    initial_hp = int(session.state.enemy0_hp)
    peak_hp = initial_hp
    min_hp = initial_hp
    body_zero_frame: int | None = start if initial_hp == 0 else None
    boss_bit_frame: int | None = start if _boss_bit_set(session.state) else None
    event_frame: int | None = start if _event_set(session.state) else None
    phase_timeline: list[dict[str, object]] = []
    previous_phase: str | None = None
    prev_hp = initial_hp

    for index in range(strategy.max_fight_frames):
        state = session.state
        phase = mother_brain_phase(state, strategy)
        if phase != previous_phase:
            phase_timeline.append({"phase": phase, "frame": session.frame, "hp": int(state.enemy0_hp)})
            previous_phase = phase
        if boss_defeated_in_state(state, catalog):
            boss_bit_frame = boss_bit_frame or session.frame
            if _event_set(state):
                event_frame = event_frame or session.frame
            break
        if state.enemy0_hp == 0 or body_zero_frame is not None:
            break

        names = fight_mother_brain_action(state, index, strategy)
        hold(session, 1, *names, reason="fight_mother_brain" if names else "fight_mother_brain_idle")
        post = session.state
        hp = int(post.enemy0_hp)
        if 0 <= hp <= catalog.phases[-1].max_hp:
            peak_hp = max(peak_hp, hp)
            min_hp = min(min_hp, hp)
        if body_zero_frame is None and hp == 0 and prev_hp > 0:
            body_zero_frame = session.frame
            min_hp = 0
        if boss_bit_frame is None and _boss_bit_set(post):
            boss_bit_frame = session.frame
        if event_frame is None and _event_set(post):
            event_frame = session.frame
        prev_hp = hp
        if body_zero_frame is not None or boss_bit_frame is not None:
            break

    final_hp = int(session.state.enemy0_hp)
    boss_set = _boss_bit_set(session.state)
    event_set = _event_set(session.state)
    if event_set:
        outcome = "mother_brain_defeated_event_set"
    elif boss_set:
        outcome = "mother_brain_defeated"
    elif body_zero_frame is not None:
        outcome = "mother_brain_body_zero_no_event"
    else:
        outcome = "timeout"

    return MotherBrainEvidence(
        start_frame=start,
        body_zero_frame=body_zero_frame,
        boss_bit_frame=boss_bit_frame,
        event_frame=event_frame,
        end_frame=session.frame,
        peak_body_hp=peak_hp,
        min_body_hp=min_hp,
        action_frames=session.frame - start,
        final_body_hp=final_hp,
        boss_bit_set=boss_set,
        event_set=event_set,
        phase_timeline=tuple(phase_timeline),
        outcome=outcome,
    )
