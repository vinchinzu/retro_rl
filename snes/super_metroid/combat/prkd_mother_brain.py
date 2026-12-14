"""PRKD Mother Brain skill: Ice Zeb Skip, standing-R MB1, No-Plasma MB2, and MB3 exit.

Works cleanly with the PRKD late-game loadout (Varia, Gravity, Hi-Jump, Speed,
Morph, Bombs; Charge+Wave+Ice+Spazer — NO Plasma Beam, NO Space Jump, NO Screw
Attack) and uses zero RAM writes (read-only WRAM + save/restore lookahead only).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from retro_harness.actions import snes_action
from super_metroid.combat import mother_brain
from super_metroid.ram import (
    BOMBS_MASK,
    MORPH_BALL_MASK,
    VARIA_MASK,
    GameplayPhase,
    SuperMetroidState,
)
from super_metroid.routes.controller_common import (
    CROUCH_POSES,
    fast_select_weapon,
    is_morph,
    morph_pose_confirmed,
    stand_fully,
)
from super_metroid.routes.runtime import ControllerSession, hold
from super_metroid.routes.skills import race

ROOM_MOTHER_BRAIN = mother_brain.ROOM_MOTHER_BRAIN
ROOM_FIRST_ESCAPE = mother_brain.ROOM_FIRST_ESCAPE
MB_RAINBOW_KNEEL_POSE = mother_brain.MB_RAINBOW_KNEEL_POSE

HI_JUMP_MASK = 0x0100
CHARGE_MASK = 0x1000
ICE_MASK = 0x0002
PRKD_MB_REQUIRED_ITEMS = VARIA_MASK | MORPH_BALL_MASK | BOMBS_MASK | HI_JUMP_MASK
PRKD_MB_REQUIRED_BEAMS = CHARGE_MASK | ICE_MASK
PRKD_MB_MIN_AMMO_EQ = 36
PRKD_MB_MIN_SURVIVAL_HP = 330

_RINKA_ENEMY_ID = 0xD23F
_GLASS_PLM_ID = 0xD6DE
_ENEMY_ID_BASE = 0x0F78
_ENEMY_SLOT_SIZE = 0x40
_MB_TARGET_X = 212
_MB2_LOOK_HORIZON = 64
_MB2_DODGE_COMMIT = 5

# No-Space-Jump MB2 evasion macros (ordered cheapest/lowest-airtime first; keep X held).
PRKD_MB2_DODGES: tuple[tuple[tuple[str, ...], ...], ...] = (
    (("DOWN", "X"),) * 16,
    (("R", "X"),) * 14,
    (("R",),) * 2 + (("R", "X"),) * 12,
    (("LEFT",),) * 2 + (("LEFT", "X"),) * 12,
    (("RIGHT", "X"),) * 14,
    (("LEFT", "X"),) * 14,
    (("RIGHT", "B", "X"),) * 14,
    (("LEFT", "B", "X"),) * 14,
    (("A", "X"),) * 8 + (("X",),) * 10,
    (("A", "X"),) * 16,
    (("A", "X"),) * 24,
    (("UP", "X"),) * 2 + (("A", "X"),) * 20,
    (("DOWN", "X"),) * 6 + (("UP", "X"),) * 2 + (("A", "X"),) * 18,
    (("RIGHT", "A", "X"),) * 18,
    (("LEFT", "A", "X"),) * 18,
    (("RIGHT", "B", "A", "X"),) * 18,
    (("LEFT", "B", "A", "X"),) * 18,
)

_ACT_CACHE: dict[tuple[str, ...], np.ndarray] = {}


def _act(*buttons: str) -> np.ndarray:
    arr = _ACT_CACHE.get(buttons)
    if arr is None:
        arr = snes_action(*buttons, dtype=np.int8)
        _ACT_CACHE[buttons] = arr
    return arr


_DODGE_ACTS: tuple[tuple[np.ndarray, ...], ...] = tuple(
    tuple(_act(*b) for b in macro) for macro in PRKD_MB2_DODGES
)


@dataclass(frozen=True)
class PRKDMotherBrainResult:
    """Per-stage verified telemetry for a PRKD Mother Brain clear."""

    zeb1_frames: int
    zeb1_hp: int
    stage1_frames: int
    stage1_hp: int
    mb1_frames: int
    mb1_hp: int
    mb1_missiles_left: int
    mb1_supers_left: int
    mb2_frames: int
    mb2_hp_pre_rainbow: int
    mb2_dodges: int
    mb2_shots: int
    rainbow_frames: int
    rainbow_hp: int
    mb3_frames: int
    final_hp: int
    total_frames: int

    def to_dict(self) -> dict[str, int]:
        return {
            "zeb1_frames": self.zeb1_frames,
            "zeb1_hp": self.zeb1_hp,
            "stage1_frames": self.stage1_frames,
            "stage1_hp": self.stage1_hp,
            "mb1_frames": self.mb1_frames,
            "mb1_hp": self.mb1_hp,
            "mb1_missiles_left": self.mb1_missiles_left,
            "mb1_supers_left": self.mb1_supers_left,
            "mb2_frames": self.mb2_frames,
            "mb2_hp_pre_rainbow": self.mb2_hp_pre_rainbow,
            "mb2_dodges": self.mb2_dodges,
            "mb2_shots": self.mb2_shots,
            "rainbow_frames": self.rainbow_frames,
            "rainbow_hp": self.rainbow_hp,
            "mb3_frames": self.mb3_frames,
            "final_hp": self.final_hp,
            "total_frames": self.total_frames,
        }


def check_prkd_mother_brain_entry(state: SuperMetroidState) -> list[str]:
    """Return entry/resource guard failure reasons for PRKD Mother Brain."""
    failures: list[str] = []
    if state.room_id != ROOM_MOTHER_BRAIN:
        failures.append(f"expected room 0x{ROOM_MOTHER_BRAIN:04X}, got 0x{state.room_id:04X}")
    if state.health <= 0 or state.phase is GameplayPhase.DEATH_OR_GAME_OVER:
        failures.append(f"samus not alive (E={state.health}, phase={state.phase.value})")
    if state.game_state != 8:
        failures.append(f"expected ordinary game_state=8, got {state.game_state}")
    if (state.equipped_items & PRKD_MB_REQUIRED_ITEMS) != PRKD_MB_REQUIRED_ITEMS:
        failures.append(
            f"missing required items (need 0x{PRKD_MB_REQUIRED_ITEMS:04X}, got 0x{state.equipped_items:04X})"
        )
    if (state.equipped_beams & PRKD_MB_REQUIRED_BEAMS) != PRKD_MB_REQUIRED_BEAMS:
        failures.append(
            f"missing required beams (need 0x{PRKD_MB_REQUIRED_BEAMS:04X}, got 0x{state.equipped_beams:04X})"
        )
    ammo_eq = state.missiles + 3 * state.super_missiles
    if ammo_eq < PRKD_MB_MIN_AMMO_EQ:
        failures.append(
            f"insufficient MB1 ammo: M={state.missiles}, S={state.super_missiles} "
            f"(eq={ammo_eq} < {PRKD_MB_MIN_AMMO_EQ})"
        )
    total_hp = state.health + state.reserve_health
    if total_hp < PRKD_MB_MIN_SURVIVAL_HP:
        failures.append(
            f"insufficient survival energy for Rainbow Beam: E={state.health}, "
            f"R={state.reserve_health} (total={total_hp} < {PRKD_MB_MIN_SURVIVAL_HP})"
        )
    return failures


def _wram7e(env: Any) -> Any:
    return env.data.memory.blocks[0x7E0000]


def _u16(ram: Any, off: int) -> int:
    return int(ram[off]) | (int(ram[off + 1]) << 8)


def _mb_hp(env: Any) -> int:
    return _u16(_wram7e(env), _ENEMY_ID_BASE + _ENEMY_SLOT_SIZE + 0x14)


def _glass_hits(env: Any) -> int:
    ram = _wram7e(env)
    for slot in range(39, -1, -1):
        if _u16(ram, 0x1C37 + 2 * slot) == _GLASS_PLM_ID:
            return _u16(ram, 0x1DC7 + 2 * slot)
    return 99


def _rinka_near_zeb1(env: Any) -> tuple[int, int, int, int] | None:
    ram = _wram7e(env)
    best: tuple[int, int, int, int] | None = None
    for slot in range(16):
        b = _ENEMY_ID_BASE + slot * _ENEMY_SLOT_SIZE
        if _u16(ram, b) == _RINKA_ENEMY_ID and _u16(ram, b + 0x14) > 0:
            rx, ry = _u16(ram, b + 2), _u16(ram, b + 6)
            frz, props = _u16(ram, b + 0x26), _u16(ram, b + 0x0E)
            if 805 <= rx <= 845 and 145 <= ry <= 185:
                cand = (rx, ry, frz, props)
                if slot == 3:
                    return cand
                if best is None:
                    best = cand
    return best


def _active_mb2_projs(env: Any) -> list[tuple[int, int, int]]:
    ram = _wram7e(env)
    out: list[tuple[int, int, int]] = []
    for j in range(18):
        pid = _u16(ram, 0x1997 + 2 * j)
        if pid not in mother_brain.MB2_BENIGN_PIDS:
            out.append((pid, _u16(ram, 0x1A4B + 2 * j), _u16(ram, 0x1A93 + 2 * j)))
    return out


def _read_mb2_fast(env: Any) -> tuple[int, int, int, int, int, int, int, int, int, int]:
    """Read (sx, sy, health, vdir, pose, face, charge, mb_hp, hx, hy) directly from 7E WRAM."""
    ram = _wram7e(env)
    return (
        _u16(ram, 0x0AF6),
        _u16(ram, 0x0AFA),
        _u16(ram, 0x09C2),
        _u16(ram, 0x0B36),
        _u16(ram, 0x0A1C),
        int(ram[0x0A1E]),
        _u16(ram, 0x0CD0),
        _u16(ram, 0x0FCC),
        _u16(ram, 0x0FBA),
        _u16(ram, 0x0FBE),
    )


def _check_alive(session: ControllerSession, phase: str) -> SuperMetroidState:
    st = session.state
    if st.room_id != ROOM_MOTHER_BRAIN:
        raise RuntimeError(f"prkd_mother_brain[{phase}]: left 0xDD58 (0x{st.room_id:04X})")
    if st.health <= 0 or st.phase is GameplayPhase.DEATH_OR_GAME_OVER:
        raise RuntimeError(f"prkd_mother_brain[{phase}]: Samus died at ({st.samus_x},{st.samus_y})")
    return st


def _align_dry_ledge(session: ControllerSession, tag: str = "ledge") -> None:
    """Stand on the dry ledge (x=191..198, y=155) facing left and aiming up-left (R)."""
    for f in range(200):
        s = _check_alive(session, tag)
        if 191 <= s.samus_x <= 198 and s.samus_y <= 159 and s.vertical_direction == 0:
            hold(session, 1, "LEFT", "R", reason=f"prkd_mb_{tag}_aim")
            return
        steer = ("LEFT",) if s.samus_x > 197 else ("RIGHT",) if s.samus_x < 192 else ()
        want_a = (
            (s.vertical_direction == 0 and (s.samus_y > 158 or s.samus_x > 218) and f % 2 == 0)
            or (s.vertical_direction == 1 and s.samus_y > 136)
        )
        hold(session, 1, *steer, *(("A",) if want_a else ()), reason=f"prkd_mb_{tag}_align")
    s = session.state
    raise TimeoutError(f"prkd_mother_brain[{tag}]: could not reach dry ledge from ({s.samus_x},{s.samus_y})")


def _try_midair_morph_tunnel(
    session: ControllerSession,
    *,
    edge_x: int,
    exit_x: int,
    tag: str,
) -> bool:
    """Search a clean mid-air morph jump through a 1-tile row-9 wall gap."""
    env = session.env
    snap = env.em.get_state()
    best: tuple[int, int, int, int, int] | None = None
    for jump_x in range(edge_x + 1, edge_x + 16, 3):
        for a_hold in (4, 2, 6, 8):
            for morph_delay in (8, 6, 10, 4, 12, 2):
                env.em.set_state(snap)
                probe = race.RolloutSession(env)
                e0 = probe.state.health
                for _ in range(55):
                    if probe.state.samus_x <= jump_x:
                        break
                    hold(probe, 1, "LEFT", "B", reason="probe_run")
                hold(probe, a_hold, "LEFT", "A", reason="probe_jump")
                if morph_delay:
                    hold(probe, morph_delay, "LEFT", reason="probe_coast")
                hold(probe, 2, "DOWN", reason="probe_m1")
                hold(probe, 1, reason="probe_m0")
                hold(probe, 2, "DOWN", reason="probe_m2")
                for _ in range(36):
                    hold(probe, 1, "LEFT", reason="probe_roll")
                    if probe.state.health <= 0:
                        break
                    if probe.state.samus_x <= exit_x:
                        cand = (e0 - probe.state.health, probe.frame, jump_x, a_hold, morph_delay)
                        if best is None or cand < best:
                            best = cand
                        break
                if best is not None and best[0] == 0:
                    break
            if best is not None and best[0] == 0:
                break
        if best is not None and best[0] == 0:
            break
    env.em.set_state(snap)
    if best is None:
        return False
    _, _, jump_x, a_hold, morph_delay = best
    for _ in range(55):
        if _check_alive(session, tag).samus_x <= jump_x:
            break
        hold(session, 1, "LEFT", "B", reason=f"prkd_mb_{tag}_run")
    hold(session, a_hold, "LEFT", "A", reason=f"prkd_mb_{tag}_jump")
    if morph_delay:
        hold(session, morph_delay, "LEFT", reason=f"prkd_mb_{tag}_coast")
    hold(session, 2, "DOWN", reason=f"prkd_mb_{tag}_m1")
    hold(session, 1, reason=f"prkd_mb_{tag}_m0")
    hold(session, 2, "DOWN", reason=f"prkd_mb_{tag}_m2")
    for _ in range(40):
        hold(session, 1, "LEFT", reason=f"prkd_mb_{tag}_roll")
        if _check_alive(session, tag).samus_x <= exit_x:
            break
    stand_fully(session, label=f"prkd_mb_{tag}_unm", attempts=10)
    return session.state.samus_x <= exit_x


def _cross_tunnel_bomb_fallback(
    session: ControllerSession,
    *,
    wait_x: int,
    exit_x: int,
    tag: str,
) -> None:
    """No-Space-Jump 1-bomb bounce fallback through a 1-tile row-9 morph tunnel."""
    bomb_cd = 0
    for _ in range(480):
        s = _check_alive(session, tag)
        if s.samus_x <= exit_x:
            stand_fully(session, label=f"prkd_mb_{tag}_unm", attempts=12)
            return
        if is_morph(s.pose):
            if s.selected_item != 0:
                fast_select_weapon(session, 0, label=f"prkd_mb_{tag}_sel")
            if s.samus_y <= 156:
                hold(session, 1, "LEFT", reason=f"prkd_mb_{tag}_roll")
            elif s.samus_y > 176:
                stand_fully(session, label=f"prkd_mb_{tag}_unm_low", attempts=12)
            elif bomb_cd <= 0 and s.vertical_direction == 0 and s.samus_x <= wait_x + 6:
                hold(session, 2, "LEFT", "X", reason=f"prkd_mb_{tag}_bomb")
                bomb_cd = 52
            else:
                bomb_cd -= 1
                steer = (
                    ("LEFT",) if s.samus_x > wait_x - 2
                    else ("RIGHT",) if s.samus_x < wait_x - 6
                    else ("LEFT",)
                )
                hold(session, 1, *steer, reason=f"prkd_mb_{tag}_wait")
            continue
        if abs(s.samus_x - wait_x) <= 10 and 148 <= s.samus_y <= 162 and s.vertical_direction == 0:
            morph_pose_confirmed(session, label=f"prkd_mb_{tag}_morph", attempts=6)
            bomb_cd = 0
            continue
        steer = ("LEFT",) if s.samus_x > wait_x + 3 else ("RIGHT",) if s.samus_x < wait_x - 3 else ()
        need_jump = (
            (s.vertical_direction == 0 and (s.samus_y > 165 or abs(s.samus_x - wait_x) > 36))
            or (s.vertical_direction == 1 and s.samus_y > 132)
        )
        btns = list(steer)
        if steer and abs(s.samus_x - wait_x) > 28:
            btns.append("B")
        if need_jump:
            btns.append("A")
        hold(session, 1, *btns, reason=f"prkd_mb_{tag}_move")
    s = session.state
    raise TimeoutError(f"prkd_mother_brain[{tag}]: fallback timed out at ({s.samus_x},{s.samus_y})")


def play_zeb1_skip(session: ControllerSession) -> SuperMetroidState:
    """Stage 1a (`canZebSkip`): Reactive Ice Zebetite Skip past Zeb1 (x < 805), 0 ammo spent."""
    env = session.env
    fast_select_weapon(session, 0, label="prkd_mb_z_init")
    if is_morph(session.state.pose) or session.state.pose in CROUCH_POSES:
        stand_fully(session, label="prkd_mb_z_stand", attempts=12)

    for attempt in range(4):
        s = _check_alive(session, "zeb1_skip")
        if s.samus_x < 805:
            return s
        if attempt == 0 and s.samus_x > 870:
            for _ in range(90):
                s = _check_alive(session, "zeb1_run")
                if s.samus_x <= 942:
                    break
                if s.vertical_direction == 0 and not s.facing_left:
                    hold(session, 1, "LEFT", reason="prkd_mb_z_turn")
                else:
                    hold(session, 1, "LEFT", "B", reason="prkd_mb_z_run")
            hold(session, 1, "LEFT", "R", "A", reason="prkd_mb_z_j1")
        for f in range(160):
            s = _check_alive(session, "zeb1_bump")
            if s.samus_x < 805:
                return s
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
            hold(session, 1, *btns, reason="prkd_mb_z_bump")
        if session.state.invincibility_timer <= 50:
            continue
        hold(session, 5, reason="prkd_mb_z_kb")
        for _ in range(28):
            if _check_alive(session, "zeb1_drift").samus_x <= 837:
                break
            hold(session, 1, "LEFT", reason="prkd_mb_z_drift")
        hold(session, 1, reason="prkd_mb_z_gap")
        froze = False
        for _ in range(36):
            s = _check_alive(session, "zeb1_freeze")
            r3 = _rinka_near_zeb1(env)
            if r3 is not None and r3[2] > 0:
                froze = True
                break
            if s.samus_y >= 145 and r3 is not None and (r3[3] & 0x0400) == 0:
                hold(session, 1, "DOWN", "RIGHT", reason="prkd_mb_z_aim")
                hold(session, 1, "DOWN", "RIGHT", "X", reason="prkd_mb_z_shoot")
                r3_now = _rinka_near_zeb1(env)
                if r3_now is not None and r3_now[2] > 0:
                    froze = True
                    break
            else:
                hold(session, 1, "DOWN", reason="prkd_mb_z_fall")
        if froze:
            hold(session, 2, "LEFT", reason="prkd_mb_z_stand")
            hold(session, 5, "A", reason="prkd_mb_z_hop")
            hold(session, 1, "B", "DOWN", "A", reason="prkd_mb_z_da")
            for _ in range(42):
                if _check_alive(session, "zeb1_clip").samus_x < 805:
                    return session.state
                hold(session, 1, "B", "LEFT", reason="prkd_mb_z_clip")
        for _ in range(40):
            s = _check_alive(session, "zeb1_rec")
            if s.invincibility_timer <= 5:
                break
            hold(session, 1, *(("LEFT",) if s.samus_x > 838 else ()), reason="prkd_mb_z_rec")

    s = session.state
    raise TimeoutError(
        f"prkd_mother_brain[zeb1_skip]: failed to clip past Zeb1 at ({s.samus_x},{s.samus_y}) E={s.health}"
    )


def play_zeb_skip_to_mb_ledge(session: ControllerSession) -> tuple[int, int]:
    """Stage 1: Ice Zeb1 Skip + dual mid-air morph tunnels -> MB1 dry ledge (0 ammo spent).

    Returns ``(zeb1_frames, zeb1_hp)`` for telemetry; session ends aligned on the dry ledge.
    """
    f0 = session.frame
    play_zeb1_skip(session)
    zeb1_frames = session.frame - f0
    zeb1_hp = session.state.health

    # Run onto platform 1 (cols 43..47, x=688..767, y=139), then mid-air morph through tun1 (col 39).
    for _ in range(90):
        s = _check_alive(session, "to_plat1")
        if s.samus_x <= 725 and s.vertical_direction == 0:
            break
        hold(session, 1, "LEFT", "B", reason="prkd_mb_to_plat1")
    if not _try_midair_morph_tunnel(session, edge_x=688, exit_x=616, tag="tun1"):
        _cross_tunnel_bomb_fallback(session, wait_x=648, exit_x=616, tag="tun1_fb")

    # Cross platform 2 (496..575) -> Hi-Jump through col 27 gap -> land on platform 3 (304..383, y=139).
    for _ in range(280):
        s = _check_alive(session, "to_plat3")
        if s.samus_x <= 345 and s.samus_y <= 145 and s.vertical_direction == 0:
            break
        want_a = False
        if s.vertical_direction == 0:
            if s.samus_y > 165 or (590 <= s.samus_x <= 622) or (496 <= s.samus_x <= 520):
                want_a = True
        elif s.vertical_direction == 1:
            if 385 <= s.samus_x <= 525 and s.samus_y > 96:
                want_a = True
            elif s.samus_y > 132:
                want_a = True
        hold(session, 1, "LEFT", "B", *(("A",) if want_a else ()), reason="prkd_mb_to_plat3")

    if not _try_midair_morph_tunnel(session, edge_x=304, exit_x=236, tag="tun2"):
        _cross_tunnel_bomb_fallback(session, wait_x=264, exit_x=236, tag="tun2_fb")

    _align_dry_ledge(session, "ledge")
    return zeb1_frames, zeb1_hp


def _verify_standing_r_shot(env: Any, *, expect_glass: bool) -> bool:
    """Confirm via 22f save/restore lookahead that a standing-R shot hits Glass or MB1."""
    snap = env.em.get_state()
    gh0 = _glass_hits(env)
    hp0 = _mb_hp(env)
    hit = False
    a_rx = _act("R", "X")
    a_r = _act("R")
    for i in range(22):
        env.em.set_button_mask(a_rx if i < 2 else a_r, 0)
        env.em.step()
        if expect_glass:
            if _glass_hits(env) > gh0:
                hit = True
                break
        elif _mb_hp(env) < hp0:
            hit = True
            break
    env.em.set_state(snap)
    return hit


def play_mb1_standing_r(session: ControllerSession) -> SuperMetroidState:
    """Stage 2a: 100%-accurate standing-R Glass + MB1 kill from dry ledge -> MB2 floor ready."""
    env = session.env
    _align_dry_ledge(session, "mb1_start")
    last_shot = -99

    for _ in range(1800):
        s = _check_alive(session, "mb1")
        hp = _mb_hp(env)
        if hp == 0:
            break
        if s.samus_y > 162 or s.samus_x < 188 or s.samus_x > 205:
            _align_dry_ledge(session, "mb1_realign")
            continue
        gh = _glass_hits(env)
        if gh < 6 and hp == 3000 and s.missiles > 0:
            want_sel, expect_glass = mother_brain.WEAPON_MISSILES, True
        elif s.super_missiles > 0 and hp >= 250 and (s.missiles < 14 or hp <= 300 * s.super_missiles):
            want_sel, expect_glass = mother_brain.WEAPON_SUPERS, False
        elif s.missiles > 0:
            want_sel, expect_glass = mother_brain.WEAPON_MISSILES, False
        elif s.super_missiles > 0:
            want_sel, expect_glass = mother_brain.WEAPON_SUPERS, False
        else:
            raise RuntimeError(f"prkd_mother_brain[mb1]: out of ammo (gh={gh}, mb_hp={hp})")

        if s.selected_item != want_sel:
            fast_select_weapon(session, want_sel, label="prkd_mb_mb1_sel")
            hold(session, 1, "LEFT", "R", reason="prkd_mb_mb1_aim")
            continue
        if not s.facing_left:
            hold(session, 1, "LEFT", "R", reason="prkd_mb_mb1_fl")
            continue

        cooldown = 9 if want_sel == mother_brain.WEAPON_MISSILES else 19
        if session.frame - last_shot >= cooldown and _verify_standing_r_shot(env, expect_glass=expect_glass):
            hold(session, 2, "R", "X", reason="prkd_mb_mb1_fire")
            last_shot = session.frame
        else:
            hold(session, 1, "R", reason="prkd_mb_mb1_wait")
    else:
        s = session.state
        raise TimeoutError(
            f"prkd_mother_brain[mb1]: timed out (hp={_mb_hp(env)}, M={s.missiles}, S={s.super_missiles}, E={s.health})"
        )

    # Switch back to Charge Beam, pre-charge during MB2 rise, then drop onto floor at x >= 210.
    fast_select_weapon(session, 0, label="prkd_mb_mb2_beam")
    for _ in range(1800):
        s = _check_alive(session, "mb2_wait_spawn")
        if _mb_hp(env) > 3000:
            break
        steer = ("LEFT",) if s.samus_x > 203 else ("RIGHT",) if s.samus_x < 193 else ()
        hold(session, 1, *steer, "X", reason="prkd_mb_mb2_spawn_wait")
    else:
        raise TimeoutError(f"prkd_mother_brain[mb2_wait_spawn]: MB2 did not spawn (hp={_mb_hp(env)})")

    for _ in range(420):
        s = _check_alive(session, "mb2_drop")
        if s.samus_y >= 190 and s.samus_x >= 210 and s.vertical_direction == 0:
            break
        steer = ("RIGHT",) if s.samus_x < 214 else ()
        hold(session, 1, *steer, "X", reason="prkd_mb_mb2_drop")
    return session.state


def _mb2_reactive_act(
    sx: int,
    sy: int,
    vdir: int,
    pose: int,
    face: int,
    projs: list[tuple[int, int, int]],
) -> np.ndarray:
    """No-Space-Jump reactive baseline action for one MB2 frame (preserves X charge)."""
    if projs:
        plan = mother_brain.classify_mb2_threats(projs, sx, 0, samus_y=sy)
        if plan.want_high:
            if vdir == 0:
                if pose in CROUCH_POSES:
                    return _act("UP", "X")
                return _act("A", "X")
            steer = ("RIGHT",) if sx < 200 else ("LEFT",) if sx > 232 else ()
            if vdir == 1 and sy > 80:
                return _act(*steer, "A", "X")
            return _act(*steer, "X")
        if plan.want_low and vdir == 0:
            return _act("DOWN", "X")
    if vdir == 0:
        if sx < _MB_TARGET_X - 6:
            return _act("RIGHT", "X")
        if sx > _MB_TARGET_X + 14:
            return _act("LEFT", "X")
        if face != 4:
            return _act("LEFT", "X")
        return _act("R", "X")
    if sx < _MB_TARGET_X - 6:
        return _act("RIGHT", "X")
    if sx > _MB_TARGET_X + 18:
        return _act("LEFT", "X")
    return _act("X")


def _mb2_rollout_fast(
    env: Any,
    macro_acts: tuple[np.ndarray, ...],
    *,
    horizon: int = _MB2_LOOK_HORIZON,
) -> tuple[int, int, int, int]:
    """Simulate ``macro_acts`` then reactive baseline for ``horizon`` frames; return (loss, dealt, air, sx)."""
    sx, sy, e0, vdir, pose, face, _, hp0, _, _ = _read_mb2_fast(env)
    k = 0
    air = 0
    for action in macro_acts:
        if k >= horizon:
            break
        env.em.set_button_mask(action, 0)
        env.em.step()
        sx, sy, e, vdir, pose, face, _, mhp, _, _ = _read_mb2_fast(env)
        if vdir != 0:
            air += 1
        k += 1
        if e <= 0 or mhp == 0:
            break
    while k < horizon:
        sx, sy, e, vdir, pose, face, _, mhp, _, _ = _read_mb2_fast(env)
        if e <= 0 or mhp == 0:
            break
        action = _mb2_reactive_act(sx, sy, vdir, pose, face, _active_mb2_projs(env))
        env.em.set_button_mask(action, 0)
        env.em.step()
        if vdir != 0:
            air += 1
        k += 1
    sx, _, e, _, _, _, _, mhp, _, _ = _read_mb2_fast(env)
    loss = (e0 - max(0, e)) + (1000 if e <= 0 else 0)
    return loss, hp0 - mhp, air, sx


def _find_mb2_hitting_shot(env: Any, vdir: int) -> tuple[str, tuple[np.ndarray, ...]] | tuple[None, None]:
    """Return the shortest damage-free shot pattern that actually deals MB2 damage."""
    snap = env.em.get_state()
    _, _, e0, _, _, _, _, hp0, _, _ = _read_mb2_fast(env)
    if vdir == 0:
        patterns: tuple[tuple[str, tuple[np.ndarray, ...]], ...] = (
            ("R", (_act("R"), _act("R"))),
            ("LEFT", (_act("LEFT"), _act("LEFT"))),
            ("DR", (_act("DOWN", "R", "X"), _act("DOWN", "R"), _act("DOWN", "R"))),
            ("hop_L", (_act("A", "X"),) * 5 + (_act("LEFT"), _act("LEFT"))),
            ("hop_R", (_act("A", "X"),) * 5 + (_act("R"), _act("R"))),
        )
    else:
        patterns = (
            ("air_R", (_act("R"), _act("R"))),
            ("air_L", (_act("LEFT"), _act("LEFT"))),
        )
    a_hold = _act("R", "X")
    for name, pat in patterns:
        env.em.set_state(snap)
        safe = True
        hit = False
        for action in pat:
            env.em.set_button_mask(action, 0)
            env.em.step()
            if _read_mb2_fast(env)[2] < e0:
                safe = False
                break
        if not safe:
            continue
        for _ in range(24):
            env.em.set_button_mask(a_hold, 0)
            env.em.step()
            st = _read_mb2_fast(env)
            if st[2] < e0:
                safe = False
                break
            if st[7] < hp0:
                hit = True
                break
        if hit and safe:
            env.em.set_state(snap)
            return name, pat
    env.em.set_state(snap)
    return None, None


def play_mb2_no_plasma(session: ControllerSession) -> tuple[int, int, int, int]:
    """Stage 2b (`boss.mother_brain_no_plasma`): Defeat 18,000 HP MB2 -> Rainbow Kneel (pose 0xE9).

    Returns ``(mb2_frames, mb2_hp_pre_rainbow, dodges, shots)``.
    """
    env = session.env
    f0 = session.frame
    dodges = 0
    shots = 0
    shot_cd = 0
    check_cd = 0
    prev_n_projs = 0

    for _ in range(12_000):
        _check_alive(session, "mb2")
        if _mb_hp(env) == 0:
            break
        projs = _active_mb2_projs(env)
        has_laser = any(
            pid in (mother_brain.MB2_LASER_BEAM_PID, mother_brain.MB2_LASER_CHARGE_PID)
            for pid, _, _ in projs
        )
        if len(projs) != prev_n_projs or has_laser:
            check_cd = 0
        prev_n_projs = len(projs)

        if projs and check_cd <= 0:
            snap = env.em.get_state()
            base_loss, _, _, _ = _mb2_rollout_fast(env, ())
            env.em.set_state(snap)
            if base_loss > 0:
                best: tuple[tuple[int, int, int, int], int] | None = None
                for idx, m_acts in enumerate(_DODGE_ACTS):
                    loss, dealt, air, fx = _mb2_rollout_fast(env, m_acts)
                    env.em.set_state(snap)
                    key = (loss, -dealt, air // 15, abs(fx - _MB_TARGET_X))
                    if best is None or key < best[0]:
                        best = (key, idx)
                if best is not None and best[0][0] < base_loss:
                    dodges += 1
                    for btns in PRKD_MB2_DODGES[best[1]][:_MB2_DODGE_COMMIT]:
                        hold(session, 1, *btns, reason="prkd_mb_mb2_dodge")
                    check_cd = 0
                    continue
            else:
                check_cd = 2
        else:
            check_cd = max(0, check_cd - 1)

        sx, sy, _, vdir, pose, face, charge, _, _, _ = _read_mb2_fast(env)
        if shot_cd > 0:
            shot_cd -= 1
        elif (session.frame - f0) >= 850 and charge >= 60 and face == 4 and (vdir == 0 or sy <= 175):
            name, pat = _find_mb2_hitting_shot(env, vdir)
            if pat is not None:
                for action in pat:
                    session.step(action, f"prkd_mb_mb2_fire_{name}")
                shots += 1
                shot_cd = 4
                continue
            shot_cd = 5

        action = _mb2_reactive_act(sx, sy, vdir, pose, face, projs)
        session.step(action, "prkd_mb_mb2_react")
    else:
        s = session.state
        raise TimeoutError(f"prkd_mother_brain[mb2]: timed out (hp={_mb_hp(env)}, E={s.health})")

    mb2_frames = session.frame - f0
    mb2_hp_pre_rainbow = session.state.health

    # Post-MB2: keep dodging any lingering projectiles until Rainbow Kneel (pose == 0xE9).
    for f in range(1800):
        s = _check_alive(session, "rainbow")
        if s.pose == MB_RAINBOW_KNEEL_POSE and s.game_state == 8:
            return mb2_frames, mb2_hp_pre_rainbow, dodges, shots
        if f < 240 and _active_mb2_projs(env):
            snap = env.em.get_state()
            base_loss, _, _, _ = _mb2_rollout_fast(env, ())
            env.em.set_state(snap)
            if base_loss > 0:
                best_post: tuple[tuple[int, int], int] | None = None
                for idx, m_acts in enumerate(_DODGE_ACTS):
                    loss, _, _, fx = _mb2_rollout_fast(env, m_acts)
                    env.em.set_state(snap)
                    key = (loss, abs(fx - 220))
                    if best_post is None or key < best_post[0]:
                        best_post = (key, idx)
                if best_post is not None and best_post[0][0] < base_loss:
                    for btns in PRKD_MB2_DODGES[best_post[1]][:_MB2_DODGE_COMMIT]:
                        hold(session, 1, *btns, reason="prkd_mb_post_dodge")
                    continue
        steer = ("RIGHT",) if s.samus_x < 210 else ("LEFT",) if s.samus_x > 234 else ()
        hold(session, 1, *steer, reason="prkd_mb_wait_rainbow")

    s = session.state
    raise TimeoutError(
        f"prkd_mother_brain[rainbow]: Rainbow kneel (0x{MB_RAINBOW_KNEEL_POSE:02X}) not reached: "
        f"pose={s.pose}, E={s.health}, xy=({s.samus_x},{s.samus_y})"
    )


def play_prkd_mother_brain_full(
    session: ControllerSession,
    *,
    closeout_lookahead: bool = True,
) -> PRKDMotherBrainResult:
    """Full Clean leg 194 (`0xDD58 -> 0xDE4D`): Zeb Skip + MB1 + No-Plasma MB2 + MB3 exit."""
    failures = check_prkd_mother_brain_entry(session.state)
    if failures:
        raise RuntimeError(f"prkd_mother_brain: entry guard failed: {'; '.join(failures)}")

    start_f = session.frame
    zeb1_frames, zeb1_hp = play_zeb_skip_to_mb_ledge(session)
    stage1_frames = session.frame - start_f
    stage1_hp = session.state.health

    mb1_f0 = session.frame
    play_mb1_standing_r(session)
    mb1_frames = session.frame - mb1_f0
    mb1_hp = session.state.health
    mb1_m = session.state.missiles
    mb1_s = session.state.super_missiles

    mb2_frames, mb2_hp_pre_rainbow, dodges, shots = play_mb2_no_plasma(session)
    rainbow_frames = session.frame - start_f
    rainbow_hp = session.state.health

    mb3_f0 = session.frame
    mother_brain.play_mother_brain_closeout(session, lookahead=closeout_lookahead)
    mb3_frames = session.frame - mb3_f0

    return PRKDMotherBrainResult(
        zeb1_frames=zeb1_frames,
        zeb1_hp=zeb1_hp,
        stage1_frames=stage1_frames,
        stage1_hp=stage1_hp,
        mb1_frames=mb1_frames,
        mb1_hp=mb1_hp,
        mb1_missiles_left=mb1_m,
        mb1_supers_left=mb1_s,
        mb2_frames=mb2_frames,
        mb2_hp_pre_rainbow=mb2_hp_pre_rainbow,
        mb2_dodges=dodges,
        mb2_shots=shots,
        rainbow_frames=rainbow_frames,
        rainbow_hp=rainbow_hp,
        mb3_frames=mb3_frames,
        final_hp=session.state.health,
        total_frames=session.frame - start_f,
    )
