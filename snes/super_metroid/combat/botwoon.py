"""Botwoon boss fight controllers (development scaffold + Clean reactive skill).

The Clean reactive fight (``play_botwoon_clean_fight`` /
``play_botwoon_clean_fight_and_exit``) runs restore-free from live WRAM:
- Anchors on the right arena wall (``x ≈ 234``, facing left), where Botwoon's
  slithering body segments (projectile ``0xEBA0`` with ``il != 0xE8F7``) do
  not overlap Samus on the floor.
- Pre-charges Spazer+Wave+Ice Beam during intro and behind-wall hidden gaps
  (``$0F86 & 0x0400 != 0``), releasing aligned 300-dmg shots on emergence.
- Mixes Supers (above ``super_reserve``) and rapid-fire Missiles (above
  ``missile_reserve``) during stationary peeks (``$0FB2`` in
  ``0x9E7D/0x9EE0/0x9F7A``) and slow slithers, with velocity-led multi-angle
  aiming (``UP`` / ``R`` / horizontal / ``L``) and pose-verified firing.
- Predicts live spit trajectories (``0xEC48``) to crouch or hop cleanly while
  staying clear of overhead head/body hazards.
- After ``enemy0_hp == 0``, clears the falling dying corpse, harvests floating
  ``0xF337`` energy/ammo drops while the east wall (col 15) is still closed,
  stages at the wall, and sprints through the east steps to settled
  Botwoon Energy Tank Room (``0xD7E4``) after verifying ``$7E:D82C & 0x02``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from super_metroid.combat.features import (
    boss_defeated_in_state,
    botwoon_catalog,
    features_from_state,
)
from super_metroid.combat.primitives import (
    ADDR_PROJ_ID,
    ADDR_PROJ_ILIST,
    ADDR_PROJ_X,
    ADDR_PROJ_Y,
    N_ENEMY_PROJECTILES,
    PICKUP_PROJ_ID,
    ensure_weapon,
    range_kite_action,
)
from super_metroid.ram import (
    GameplayPhase,
    SuperMetroidState,
    read_wram_u8,
    read_wram_u16,
)
from super_metroid.routes.controller_common import is_morph, require_room, unmorph
from super_metroid.routes.runtime import ControllerSession, hold

ROOM_BOTWOON = 0xD95E
ROOM_BOTWOON_ETANK = 0xD7E4
WEAPON_BEAM = 0
WEAPON_MISSILES = 1
WEAPON_SUPERS = 2

# Maridia boss bits ($7E:D82C); bit 1 (0x02) = Botwoon.
ADDR_MARIDIA_BOSS_BITS = 0xD82C
BOTWOON_BOSS_BIT = 0x02
# Bank $7F:0002 room tilemap (32x16 tiles in 0xD95E); col 15 row 11 is the
# breakable east arena wall at floor height.
ADDR_BOTWOON_WALL_TILE = 0x10002 + (11 * 32 + 15) * 2

# Low-WRAM combat telemetry addresses.
ADDR_BEAM_CHARGE = 0x0CD0
ADDR_ENEMY0_X = 0x0F7A
ADDR_ENEMY0_Y = 0x0F7E
ADDR_ENEMY0_PROPS = 0x0F86
ADDR_ENEMY0_HP = 0x0F8C
ADDR_ENEMY0_AI2 = 0x0FAC
ADDR_ENEMY0_AI3 = 0x0FAE
ADDR_ENEMY0_FUNC = 0x0FB2

BOTWOON_INVULN_PROP_MASK = 0x0400
BOTWOON_MAX_HP = 3000
CHARGE_FULL = 60

# Botwoon enemy-projectile headers & instruction lists.
PROJ_BOTWOON_BODY = 0xEBA0
BODY_HIDDEN_ILIST = 0xE8F7
PROJ_BOTWOON_SPIT = 0xEC48
PICKUP_SPENT_ILIST = 0xECA7

# Stationary peek/spit AI functions ($0FB2).
BOTWOON_PEEK_FUNCS: frozenset[int] = frozenset({0x9E7D, 0x9EE0, 0x9F7A})

BOTWOON_FLOOR_Y = 187
BOTWOON_WALL_X = 234


# ---------------------------------------------------------------------------
# Legacy development scaffold (preserved for BossStrategy wrapper + tests)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BotwoonStrategy:
    """Tunable range-kite parameters for Botwoon's long body."""

    min_range: int = 110
    max_range: int = 220
    jump_range: int = 140
    fire_period: int = 3
    jump_period: int = 48
    jump_hold_frames: int = 18
    max_fight_frames: int = 12_000
    weapon: int = WEAPON_SUPERS


@dataclass(frozen=True)
class BotwoonEvidence:
    """Measured result of one development-only Botwoon fight attempt."""

    start_frame: int
    defeat_frame: int | None
    boss_bit_frame: int | None
    end_frame: int
    peak_enemy_hp: int
    min_enemy_hp: int
    action_frames: int
    final_enemy_hp: int
    boss_bit_set: bool
    outcome: str

    def to_dict(self) -> dict[str, object]:
        return {
            "start_frame": self.start_frame,
            "defeat_frame": self.defeat_frame,
            "boss_bit_frame": self.boss_bit_frame,
            "end_frame": self.end_frame,
            "peak_enemy_hp": self.peak_enemy_hp,
            "min_enemy_hp": self.min_enemy_hp,
            "action_frames": self.action_frames,
            "final_enemy_hp": self.final_enemy_hp,
            "boss_bit_set": self.boss_bit_set,
            "outcome": self.outcome,
        }


def fight_botwoon_action(
    state: SuperMetroidState,
    frame_index: int,
    strategy: BotwoonStrategy = BotwoonStrategy(),
) -> tuple[str, ...]:
    """Return one pure, RAM-driven facing spray action for Botwoon."""
    catalog = botwoon_catalog()
    features = features_from_state(state, catalog)
    if features.enemy_defeated or state.enemy0_hp == 0:
        return ()

    return range_kite_action(
        state.samus_x,
        features.enemy_x,
        min_range=strategy.min_range,
        max_range=strategy.max_range,
        jump_range=strategy.jump_range,
        frame_index=frame_index,
        jump_period=strategy.jump_period,
        jump_hold_frames=strategy.jump_hold_frames,
        fire_period=strategy.fire_period,
        fire_button="X",
    )


def play_botwoon_fight(
    session: ControllerSession,
    *,
    strategy: BotwoonStrategy = BotwoonStrategy(),
) -> BotwoonEvidence:
    """Fight Botwoon until HP zero, the boss bit, or a bounded timeout."""
    catalog = botwoon_catalog()
    start = session.frame
    if session.state.room_id != ROOM_BOTWOON:
        raise RuntimeError(
            f"Botwoon fight expected room 0x{ROOM_BOTWOON:04X}, "
            f"got 0x{session.state.room_id:04X}"
        )

    ensure_weapon(session, strategy.weapon)
    initial_hp = session.state.enemy0_hp
    peak_hp = initial_hp
    min_hp = initial_hp
    defeat_frame: int | None = start if initial_hp == 0 else None
    boss_bit_frame: int | None = None
    prev_hp = initial_hp

    for index in range(strategy.max_fight_frames):
        state = session.state
        if boss_defeated_in_state(state, catalog):
            boss_bit_frame = session.frame
            break
        if defeat_frame is not None:
            break

        names = fight_botwoon_action(state, index, strategy)
        if names:
            hold(session, 1, *names, reason="fight_botwoon")
        else:
            hold(session, 1, reason="fight_botwoon_idle")

        post = session.state
        hp = post.enemy0_hp
        if 0 <= hp <= catalog.max_hp:
            peak_hp = max(peak_hp, hp)
            min_hp = min(min_hp, hp)
        if defeat_frame is None and hp == 0 and prev_hp > 0:
            defeat_frame = session.frame
            min_hp = 0
        if boss_bit_frame is None and boss_defeated_in_state(post, catalog):
            boss_bit_frame = session.frame
        if boss_bit_frame is not None or defeat_frame is not None:
            break
        prev_hp = hp

    final_hp = session.state.enemy0_hp
    boss_set = boss_defeated_in_state(session.state, catalog)
    if boss_set:
        outcome = "botwoon_defeated"
    elif defeat_frame is not None:
        outcome = "botwoon_body_zero_no_boss_bit"
    else:
        outcome = "botwoon_timeout"

    return BotwoonEvidence(
        start_frame=start,
        defeat_frame=defeat_frame,
        boss_bit_frame=boss_bit_frame,
        end_frame=session.frame,
        peak_enemy_hp=peak_hp,
        min_enemy_hp=min_hp,
        action_frames=session.frame - start,
        final_enemy_hp=final_hp,
        boss_bit_set=boss_set,
        outcome=outcome,
    )


# ---------------------------------------------------------------------------
# Clean reactive Botwoon fight + post-kill drop harvest + east-door exit
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BotwoonCleanConfig:
    """Tunable parameters for the Clean reactive right-wall Botwoon skill."""

    wall_x: int = BOTWOON_WALL_X
    wall_tol: int = 3
    super_reserve: int = 2
    missile_reserve: int = 4
    fire_cd_missile: int = 9
    fire_cd_super: int = 16
    charge_full: int = CHARGE_FULL
    lead_scale_beam: float = 0.45
    lead_scale_ammo: float = 0.45
    proj_speed_beam: float = 5.5
    proj_speed_ammo: float = 6.0
    aim_tol_h: int = 16
    aim_tol_up: int = 20
    aim_tol_diag: int = 17
    ammo_max_speed: float = 3.6
    prehop_charge: int = 48
    harvest_until_dt: int = 310
    corpse_avoid_until_dt: int = 195
    max_fight_frames: int = 5_500


@dataclass(frozen=True)
class BotwoonRamSnapshot:
    """One-frame read-only WRAM snapshot for Botwoon combat and exit."""

    boss_x: int
    boss_y: int
    props: int
    vulnerable: bool
    boss_hp: int
    ai2: int
    ai3: int
    func: int
    peeking: bool
    charge: int
    body_segments: tuple[tuple[int, int], ...]
    spits: tuple[tuple[int, int, int], ...]
    pickups: tuple[tuple[int, int, int], ...]
    boss_bit: bool = False
    wall_open: bool = False


@dataclass(frozen=True)
class BotwoonCleanResult:
    """Measured outcome of :func:`play_botwoon_clean_fight`."""

    outcome: str
    frames: int
    kill_frame: int | None
    health: int
    min_health: int
    missiles: int
    super_missiles: int
    power_bombs: int
    hits_landed: int
    damage_taken_events: int
    boss_bit_set: bool


@dataclass
class _BotwoonStepMemory:
    """Mutable per-fight kinematic and input memory (no save/restore)."""

    prev_bx: int = 128
    prev_by: int = 128
    prev_spits: dict[int, tuple[int, int]] | None = None
    spit_vel: dict[int, tuple[float, float]] | None = None
    last_shot_frame: int = -99
    kill_frame: int | None = None
    a_prev: bool = False
    select_prev: bool = False
    prev_aim: tuple[str, ...] | None = None
    aim_count: int = 0

    def __post_init__(self) -> None:
        if self.prev_spits is None:
            self.prev_spits = {}
        if self.spit_vel is None:
            self.spit_vel = {}


def _u16_buf(ram: Any, address: int) -> int:
    if ram is None or len(ram) < address + 2:
        return 0
    return int(ram[address]) | (int(ram[address + 1]) << 8)


def botwoon_boss_bit_set(session: ControllerSession) -> bool:
    """True when Maridia ``$7E:D82C`` bit 1 (Botwoon) is set."""
    env = getattr(session, "env", None)
    if env is not None:
        try:
            return bool(read_wram_u8(env, ADDR_MARIDIA_BOSS_BITS) & BOTWOON_BOSS_BIT)
        except Exception:
            pass
    bits = getattr(session.state, "boss_bits", ())
    return len(bits) > 4 and bool(int(bits[4]) & BOTWOON_BOSS_BIT)


def read_botwoon_ram(env: Any, *, check_post_kill: bool = False) -> BotwoonRamSnapshot:
    """Read live Botwoon head, body, spit, and pickup WRAM (read-only).

    Reads only low 8 KiB WRAM during active combat; uses zero-copy selective
    peeks for ``$7E:D82C`` and the col-15 east wall tile only after kill.
    """
    ram = env.get_ram() if env is not None else None
    bx = _u16_buf(ram, ADDR_ENEMY0_X)
    by = _u16_buf(ram, ADDR_ENEMY0_Y)
    props = _u16_buf(ram, ADDR_ENEMY0_PROPS)
    bhp = _u16_buf(ram, ADDR_ENEMY0_HP)
    ai2 = _u16_buf(ram, ADDR_ENEMY0_AI2)
    ai3 = _u16_buf(ram, ADDR_ENEMY0_AI3)
    func = _u16_buf(ram, ADDR_ENEMY0_FUNC)
    charge = _u16_buf(ram, ADDR_BEAM_CHARGE)

    body: list[tuple[int, int]] = []
    spits: list[tuple[int, int, int]] = []
    pickups: list[tuple[int, int, int]] = []
    need = ADDR_PROJ_ILIST + N_ENEMY_PROJECTILES * 2
    if ram is not None and len(ram) >= need:
        for slot in range(N_ENEMY_PROJECTILES):
            pid = _u16_buf(ram, ADDR_PROJ_ID + slot * 2)
            if not pid:
                continue
            px = _u16_buf(ram, ADDR_PROJ_X + slot * 2)
            py = _u16_buf(ram, ADDR_PROJ_Y + slot * 2)
            if px == 0 and py == 0:
                continue
            il = _u16_buf(ram, ADDR_PROJ_ILIST + slot * 2)
            if pid == PROJ_BOTWOON_BODY:
                if il != BODY_HIDDEN_ILIST:
                    body.append((px, py))
            elif pid == PROJ_BOTWOON_SPIT:
                spits.append((slot, px, py))
            elif pid == PICKUP_PROJ_ID:
                if il != PICKUP_SPENT_ILIST and 0xED80 <= il <= 0xEE00:
                    pickups.append((il, px, py))

    boss_bit = False
    wall_open = False
    if env is not None and (check_post_kill or bhp == 0):
        try:
            boss_bit = bool(read_wram_u8(env, ADDR_MARIDIA_BOSS_BITS) & BOTWOON_BOSS_BIT)
            wall_tile = read_wram_u16(env, ADDR_BOTWOON_WALL_TILE)
            wall_open = ((wall_tile >> 12) & 0xF) == 0
        except Exception:
            pass

    return BotwoonRamSnapshot(
        boss_x=bx,
        boss_y=by,
        props=props,
        vulnerable=bhp > 0 and (props & BOTWOON_INVULN_PROP_MASK) == 0,
        boss_hp=bhp,
        ai2=ai2,
        ai3=ai3,
        func=func,
        peeking=func in BOTWOON_PEEK_FUNCS,
        charge=charge,
        body_segments=tuple(body),
        spits=tuple(spits),
        pickups=tuple(pickups),
        boss_bit=boss_bit,
        wall_open=wall_open,
    )


def _pickup_priority(
    il: int, health: int, max_health: int, missiles: int, max_missiles: int, supers: int, max_supers: int
) -> float:
    if 0xEDE1 <= il <= 0xEDF5:
        return 5.0 if supers < max_supers else 0.05
    if 0xEDA3 <= il <= 0xEDB5:
        return 4.0 if health < max_health else 0.05
    if 0xEDB9 <= il <= 0xEDCF:
        return 2.5 if missiles < max_missiles else 0.05
    if 0xED8D <= il <= 0xED9F:
        return 1.5 if health < max_health else 0.05
    return 0.5


def _pose_matches_aim(pose: int, aim_btns: tuple[str, ...]) -> bool:
    if aim_btns == ("UP",):
        return pose in (3, 4, 21, 22, 41, 42, 61, 62, 103, 104)
    if aim_btns == ("R",):
        return pose in (5, 6, 11, 12, 23, 24, 43, 44, 63, 64, 105, 106, 113, 114, 137, 138)
    if aim_btns == ("L",):
        return pose in (7, 8, 13, 14, 25, 26, 45, 46, 65, 66, 107, 108, 115, 116)
    if aim_btns == ():
        return pose in (1, 2, 9, 10, 19, 20, 27, 28, 39, 40, 49, 50, 81, 82, 135, 136)
    return False


def _aim_left_from_wall(
    sx: int, sy: int, tx: float, ty: float, grounded: bool, cfg: BotwoonCleanConfig, *, is_beam: bool
) -> tuple[str, ...] | None:
    """Return aim buttons for left-facing shots from the right wall."""
    adx = sx - tx
    if is_beam and math.hypot(adx, ty - (sy - 12)) > 218.0:
        return None
    if abs(tx - sx) <= cfg.aim_tol_up and ty < sy - 16:
        return ("UP",)
    if adx < 6:
        return None
    tol_h = cfg.aim_tol_h + (4 if is_beam else 0)
    if abs(ty - (sy - 8)) <= tol_h:
        return ()
    tol_d = cfg.aim_tol_diag + (4 if is_beam else 0)
    if ty < sy - 14 and abs(ty - ((sy - 7) - adx)) <= tol_d:
        return ("R",)
    if not grounded and ty > sy and abs(ty - ((sy - 15) + adx)) <= tol_d:
        return ("L",)
    return None


def _desired_jump_y_and_aim(sx: int, tx: float, ty: float) -> tuple[float | None, tuple[str, ...]]:
    adx = sx - tx
    if abs(tx - sx) <= 18 and ty < BOTWOON_FLOOR_Y - 16:
        return float(BOTWOON_FLOOR_Y), ("UP",)
    if adx < 8:
        return None, ()
    y_horiz, y_diag = ty + 8.0, ty + 7.0 + adx
    cands = [
        c for c in ((y_horiz, ()), (y_diag, ("R",)))
        if 78.0 <= c[0] <= float(BOTWOON_FLOOR_Y)
    ]
    return max(cands, key=lambda c: c[0]) if cands else (None, ())


def _sky_clear_at_wall(
    sx: int, sy: int, target_y: float, snap: BotwoonRamSnapshot, bvx: float, bvy: float, spit_vel: dict[int, tuple[float, float]]
) -> bool:
    """True when rising along the right wall avoids head, body, and spits."""
    y_lo, y_hi = min(sy, target_y) - 24, max(sy, target_y) + 12
    if snap.vulnerable:
        bx, by = float(snap.boss_x), float(snap.boss_y)
        for k in (0, 4, 8):
            if abs(bx + bvx * k - sx) < 34 and y_lo <= by + bvy * k <= y_hi:
                return False
    if any(abs(px - sx) < 28 and y_lo <= py <= y_hi for px, py in snap.body_segments):
        return False
    for slot, px, py in snap.spits:
        vx, vy = spit_vel.get(slot, (0.0, 0.0))
        for k in (0, 4, 8):
            if abs(px + vx * k - sx) < 22 and y_lo <= py + vy * k <= y_hi:
                return False
    return True


def _spit_threat_at(
    sx: int, sy: int, snap: BotwoonRamSnapshot, spit_vel: dict[int, tuple[float, float]]
) -> tuple[str, float] | None:
    """Predict if any live spit intersects Samus within 26 frames."""
    best_t = 999.0
    threat: tuple[float, float] | None = None
    for slot, px, py in snap.spits:
        vx, vy = spit_vel.get(slot, (0.0, 0.0))
        for t in range(0, 26):
            hx, hy = px + vx * t, py + vy * t
            if abs(hx - sx) < 18 and abs(hy - sy) < 25:
                if t < best_t:
                    best_t, threat = float(t), (vy, hy)
                break
    if threat is None:
        return None
    vy, hy = threat
    return ("crouch", best_t) if (hy <= BOTWOON_FLOOR_Y - 12 and abs(vy) < 1.2) else ("jump", best_t)


def _hop_align_buttons(
    sx: int, sy: int, lead_x: float, lead_y: float, grounded: bool, vdir: int,
    snap: BotwoonRamSnapshot, bvx: float, bvy: float, mem: _BotwoonStepMemory,
    base_btns: list[str],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    want_y, pre_aim = _desired_jump_y_and_aim(sx, lead_x, lead_y)
    btns = list(base_btns)
    if (
        want_y is not None
        and want_y < sy - 10
        and _sky_clear_at_wall(sx, sy, want_y, snap, bvx, bvy, mem.spit_vel or {})
    ):
        if (grounded and not mem.a_prev) or (vdir == 1 and sy > want_y + 4):
            btns.append("A")
        btns.extend(pre_aim)
    return tuple(dict.fromkeys(btns)), pre_aim


def _post_kill_step(
    state: SuperMetroidState, snap: BotwoonRamSnapshot, mem: _BotwoonStepMemory,
    fight_frame: int, cfg: BotwoonCleanConfig, grounded: bool,
) -> tuple[tuple[str, ...], str]:
    sx, sy = int(state.samus_x), int(state.samus_y)
    sel, facing, vdir = int(state.selected_item), int(state.facing), int(state.vertical_direction)
    if mem.kill_frame is None:
        mem.kill_frame = fight_frame
    dt = fight_frame - mem.kill_frame
    mem.select_prev = False
    if sel != WEAPON_BEAM:
        mem.a_prev = False
        return ("Y",), "botwoon_post_kill_beam"
    if snap.wall_open:
        btns: list[str] = ["RIGHT", "B"]
        need_jump = (
            grounded and (
                (256 <= sx <= 290 and sy >= 180)
                or (340 <= sx <= 375 and sy >= 164)
                or (410 <= sx <= 452 and sy >= 148)
            )
        ) or (vdir == 1 and ((sx < 370 and sy > 140) or (sx >= 370 and sy > 122)))
        if need_jump and (not grounded or not mem.a_prev):
            btns.append("A")
        if sx >= 340 and sy <= 165 and fight_frame % 7 == 0:
            btns.append("X")
        mem.a_prev = "A" in btns
        return tuple(btns), "botwoon_exit_east"
    if dt < cfg.corpse_avoid_until_dt:
        mem.a_prev = False
        if snap.boss_x >= 195 and sx > 176:
            return ("LEFT", "B"), "botwoon_avoid_corpse"
        if snap.boss_x < 195 and sx < 230:
            return ("RIGHT", "B"), "botwoon_avoid_corpse"
        return (), "botwoon_avoid_corpse"
    need_more = (
        int(state.health) < int(state.max_health)
        or int(state.super_missiles) < int(state.max_super_missiles)
        or int(state.missiles) < int(state.max_missiles)
    )
    if snap.pickups and dt < cfg.harvest_until_dt and need_more:
        _, px, py = max(
            snap.pickups,
            key=lambda p: _pickup_priority(
                p[0], int(state.health), int(state.max_health),
                int(state.missiles), int(state.max_missiles),
                int(state.super_missiles), int(state.max_super_missiles),
            ) * 100.0 - abs(p[1] - sx) - abs(p[2] - sy) * 0.5,
        )
        btns = ["RIGHT", "B"] if px > sx + 5 else (["LEFT", "B"] if px < sx - 5 else [])
        if py < sy - 18 and abs(px - sx) < 34 and ((grounded and not mem.a_prev) or (not grounded and vdir == 1 and sy > py)):
            btns.append("A")
        mem.a_prev = "A" in btns
        return tuple(btns), "botwoon_harvest_drop"
    mem.a_prev = False
    if sx < cfg.wall_x:
        return ("RIGHT", "B"), "botwoon_stage_wall"
    return (("RIGHT",) if facing != 8 else ()), "botwoon_stage_wall"


def clean_botwoon_step_action(
    state: SuperMetroidState,
    snap: BotwoonRamSnapshot,
    mem: _BotwoonStepMemory,
    fight_frame: int,
    config: BotwoonCleanConfig | None = None,
) -> tuple[tuple[str, ...], str]:
    """Pure one-frame reactive decision for Clean Botwoon fight and exit."""
    cfg = config or BotwoonCleanConfig()
    sx, sy = int(state.samus_x), int(state.samus_y)
    sel, facing, pose = int(state.selected_item), int(state.facing), int(state.pose)
    vdir = int(state.vertical_direction)
    grounded = vdir == 0 and int(state.velocity_y) == 0 and sy >= 150

    bx, by = snap.boss_x, snap.boss_y
    bvx = max(-6.0, min(6.0, float(bx - mem.prev_bx)))
    bvy = max(-6.0, min(6.0, float(by - mem.prev_by)))
    mem.prev_bx, mem.prev_by = bx, by

    assert mem.prev_spits is not None and mem.spit_vel is not None
    cur_spits: dict[int, tuple[int, int]] = {}
    for slot, px, py in snap.spits:
        cur_spits[slot] = (px, py)
        if slot in mem.prev_spits:
            svx, svy = float(px - mem.prev_spits[slot][0]), float(py - mem.prev_spits[slot][1])
            if abs(svx) < 12 and abs(svy) < 12:
                mem.spit_vel[slot] = (svx, svy)
        else:
            mem.spit_vel[slot] = (0.0, 0.0)
    mem.prev_spits = cur_spits

    if snap.boss_hp == 0:
        return _post_kill_step(state, snap, mem, fight_frame, cfg, grounded)

    chg = snap.charge
    has_charged = sel == WEAPON_BEAM and chg >= cfg.charge_full
    wall_min_x = cfg.wall_x - cfg.wall_tol

    spit_threat = _spit_threat_at(sx, sy, snap, mem.spit_vel)
    if spit_threat is not None:
        action_kind, t_hit = spit_threat
        if action_kind == "jump" and t_hit <= 18 and _sky_clear_at_wall(sx, sy, 125.0, snap, bvx, bvy, mem.spit_vel):
            btns = ["A"] if ((grounded and not mem.a_prev) or (vdir == 1 and sy > 125)) else []
            if sel == WEAPON_BEAM and chg >= 10:
                btns.append("X")
            mem.a_prev, mem.select_prev = ("A" in btns), False
            return tuple(btns), "botwoon_dodge_spit_jump"
        if action_kind == "crouch" and grounded:
            btns = ["DOWN", "X"] if (sel == WEAPON_BEAM and chg >= 10) else ["DOWN"]
            mem.a_prev, mem.select_prev = False, False
            return tuple(btns), "botwoon_dodge_spit_crouch"

    if sx < wall_min_x:
        path_blocked = (
            (snap.vulnerable and sx < bx < sx + 48 and by > 148)
            or any(sx < px < sx + 38 and py > 148 for px, py in snap.body_segments)
            or any(sx < px < sx + 38 and py > 152 for _, px, py in snap.spits)
        )
        btns = ["RIGHT", "B", "A"] if (path_blocked and grounded and not mem.a_prev) else ["RIGHT", "B"]
        mem.a_prev, mem.select_prev, mem.prev_aim, mem.aim_count = ("A" in btns), False, None, 0
        return tuple(btns), "botwoon_to_right_wall"

    if facing != 4:
        mem.select_prev, mem.prev_aim, mem.aim_count = False, None, 0
        if has_charged and sx >= cfg.wall_x - 1 and grounded and not mem.a_prev:
            mem.a_prev = True
            return ("LEFT", "A", "X"), "botwoon_wall_turn_charged"
        mem.a_prev = False
        return ("LEFT",), "botwoon_wall_face_left"

    if not snap.vulnerable:
        mem.prev_aim, mem.aim_count, mem.select_prev, mem.a_prev = None, 0, False, False
        if sel != WEAPON_BEAM:
            return ("Y",), "botwoon_hide_beam"
        pre_aim = _aim_left_from_wall(sx, sy, float(bx), float(by), grounded, cfg, is_beam=True)
        return (*(pre_aim or ()), "X"), "botwoon_hide_precharge"

    boss_speed = math.hypot(bvx, bvy)
    want_super = int(state.super_missiles) > cfg.super_reserve and snap.boss_hp >= 200 and (snap.peeking or boss_speed <= cfg.ammo_max_speed)
    want_missile = (not want_super) and int(state.missiles) > cfg.missile_reserve and (snap.peeking or boss_speed <= cfg.ammo_max_speed)
    use_beam_now = has_charged or (not want_super and not want_missile)

    if snap.peeking:
        lead_x, lead_y = float(bx), float(by)
    else:
        spd = cfg.proj_speed_beam if use_beam_now else cfg.proj_speed_ammo
        lsc = cfg.lead_scale_beam if use_beam_now else cfg.lead_scale_ammo
        t_flight = min(14.0, (math.hypot(bx - sx, by - (sy - 12)) / spd) * lsc)
        lead_x, lead_y = bx + bvx * t_flight, by + bvy * t_flight

    aim = _aim_left_from_wall(sx, sy, lead_x, lead_y, grounded, cfg, is_beam=use_beam_now)

    if has_charged:
        mem.select_prev = False
        if aim is not None:
            ready_pose = _pose_matches_aim(pose, aim) or (mem.prev_aim == aim and mem.aim_count >= 1)
            mem.a_prev = False
            if ready_pose:
                mem.prev_aim, mem.aim_count, mem.last_shot_frame = None, 0, fight_frame
                return aim, "botwoon_release_charged"
            mem.aim_count = mem.aim_count + 1 if mem.prev_aim == aim else 1
            mem.prev_aim = aim
            return (*aim, "X"), "botwoon_preaim_charged"
        out_btns, pre_aim = _hop_align_buttons(sx, sy, lead_x, lead_y, grounded, vdir, snap, bvx, bvy, mem, ["X"])
        if out_btns == ("X",) and abs(lead_x - sx) <= cfg.aim_tol_up:
            out_btns = ("X", "UP")
        mem.a_prev = "A" in out_btns
        mem.prev_aim, mem.aim_count = (pre_aim, 1) if pre_aim else (None, 0)
        return out_btns, "botwoon_hop_align_charged"

    desired_sel = WEAPON_SUPERS if want_super else (WEAPON_MISSILES if want_missile else WEAPON_BEAM)
    if sel != desired_sel:
        mem.prev_aim, mem.aim_count, mem.a_prev = None, 0, False
        if desired_sel == WEAPON_BEAM:
            mem.select_prev = False
            return ("Y",), "botwoon_sel_beam"
        btns = ["SELECT"] if not mem.select_prev else []
        mem.select_prev = not mem.select_prev
        if aim is not None:
            btns.extend(aim)
        return tuple(btns), f"botwoon_sel_w{desired_sel}"
    mem.select_prev = False

    if desired_sel in (WEAPON_MISSILES, WEAPON_SUPERS):
        cd = cfg.fire_cd_super if desired_sel == WEAPON_SUPERS else cfg.fire_cd_missile
        if aim is not None:
            ready_pose = _pose_matches_aim(pose, aim) or (mem.prev_aim == aim and mem.aim_count >= 1)
            btns = list(aim)
            if ready_pose and fight_frame - mem.last_shot_frame >= cd:
                btns.append("X")
                mem.last_shot_frame = fight_frame
            mem.aim_count = mem.aim_count + 1 if mem.prev_aim == aim else 1
            mem.prev_aim, mem.a_prev = aim, False
            return tuple(btns), f"botwoon_fire_w{desired_sel}"
        out_btns, pre_aim = _hop_align_buttons(sx, sy, lead_x, lead_y, grounded, vdir, snap, bvx, bvy, mem, [])
        mem.a_prev = "A" in out_btns
        mem.prev_aim, mem.aim_count = (pre_aim, 1) if pre_aim else (None, 0)
        return out_btns, f"botwoon_hop_align_w{desired_sel}"

    if aim is not None:
        mem.aim_count = mem.aim_count + 1 if mem.prev_aim == aim else 1
        mem.prev_aim, mem.a_prev = aim, False
        return ("X", *aim), "botwoon_charge_beam"
    mem.prev_aim, mem.aim_count = None, 0
    if chg >= cfg.prehop_charge:
        out_btns, _ = _hop_align_buttons(sx, sy, lead_x, lead_y, grounded, vdir, snap, bvx, bvy, mem, ["X"])
        mem.a_prev = "A" in out_btns
        return out_btns, "botwoon_charge_beam"
    mem.a_prev = False
    return ("X",), "botwoon_charge_beam"


def play_botwoon_clean_fight(
    session: ControllerSession,
    *,
    config: BotwoonCleanConfig | None = None,
) -> BotwoonCleanResult:
    """Run the Clean reactive Botwoon fight, drop harvest, and exit to ``0xD7E4``."""
    cfg = config or BotwoonCleanConfig()
    require_room(session, ROOM_BOTWOON, "botwoon_clean")
    env = getattr(session, "env", None)
    start_frame = session.frame
    st0 = session.state
    min_hp = int(st0.health)
    prev_hp = int(st0.health)
    prev_bhp = int(st0.enemy0_hp) or BOTWOON_MAX_HP
    hits = 0
    dmgs = 0
    snap0 = read_botwoon_ram(env) if env is not None else None
    mem = _BotwoonStepMemory(
        prev_bx=snap0.boss_x if snap0 is not None else int(st0.enemy0_x),
        prev_by=snap0.boss_y if snap0 is not None else int(st0.enemy0_y),
    )

    for fight_frame in range(cfg.max_fight_frames):
        st = session.state
        elapsed = session.frame - start_frame
        if int(st.health) <= 0 or st.phase is GameplayPhase.DEATH_OR_GAME_OVER:
            return BotwoonCleanResult(
                outcome="samus_died",
                frames=elapsed,
                kill_frame=mem.kill_frame,
                health=0,
                min_health=0,
                missiles=int(st.missiles),
                super_missiles=int(st.super_missiles),
                power_bombs=int(st.power_bombs),
                hits_landed=hits,
                damage_taken_events=dmgs,
                boss_bit_set=botwoon_boss_bit_set(session),
            )
        if (
            int(st.room_id) == ROOM_BOTWOON_ETANK
            and int(st.game_state) == 8
            and int(st.door_transition) == 0
        ):
            bit_set = botwoon_boss_bit_set(session)
            return BotwoonCleanResult(
                outcome="botwoon_cleared" if bit_set else "exited_without_boss_bit",
                frames=elapsed,
                kill_frame=mem.kill_frame,
                health=int(st.health),
                min_health=min_hp,
                missiles=int(st.missiles),
                super_missiles=int(st.super_missiles),
                power_bombs=int(st.power_bombs),
                hits_landed=hits,
                damage_taken_events=dmgs,
                boss_bit_set=bit_set,
            )
        if (
            int(st.room_id) != ROOM_BOTWOON
            or int(st.door_transition) != 0
            or int(st.game_state) != 8
        ):
            mem.a_prev = False
            mem.select_prev = False
            hold(session, 1, "RIGHT", "B", reason="botwoon_door_wait")
            continue

        if is_morph(int(st.pose)):
            mem.a_prev = False
            mem.select_prev = False
            try:
                unmorph(session)
            except Exception:
                hold(session, 1, reason="botwoon_unmorph")
            continue

        if int(st.health) < min_hp:
            min_hp = int(st.health)
        if int(st.health) < prev_hp:
            dmgs += 1
        prev_hp = int(st.health)

        snap = read_botwoon_ram(env, check_post_kill=(mem.kill_frame is not None))
        if snap.boss_hp < prev_bhp:
            hits += 1
            prev_bhp = snap.boss_hp

        btns, reason = clean_botwoon_step_action(st, snap, mem, fight_frame, cfg)
        if btns:
            hold(session, 1, *btns, reason=reason)
        else:
            hold(session, 1, reason=reason)

    st = session.state
    return BotwoonCleanResult(
        outcome="timeout",
        frames=session.frame - start_frame,
        kill_frame=mem.kill_frame,
        health=int(st.health),
        min_health=min_hp,
        missiles=int(st.missiles),
        super_missiles=int(st.super_missiles),
        power_bombs=int(st.power_bombs),
        hits_landed=hits,
        damage_taken_events=dmgs,
        boss_bit_set=botwoon_boss_bit_set(session),
    )


def play_botwoon_clean_fight_and_exit(
    session: ControllerSession,
    *,
    config: BotwoonCleanConfig | None = None,
) -> SuperMetroidState:
    """Clean reactive Botwoon fight + drop harvest + settled exit to ``0xD7E4``."""
    result = play_botwoon_clean_fight(session, config=config)
    if result.outcome != "botwoon_cleared" or not result.boss_bit_set:
        raise RuntimeError(
            f"botwoon_clean: failed ({result.outcome}, frames={result.frames}, "
            f"hits={result.hits_landed}, boss_bit={result.boss_bit_set}): {session.state}"
        )
    return session.state


# Ammo the fight stops spending at. With the defaults (4 Missiles, 2 Supers) a
# slow-drop entry reaches Draygon too short to clear a turret, and the rooms
# after her farm for a Super.
STOCKED_MISSILE_RESERVE = 8
STOCKED_SUPER_RESERVE = 3


def play_botwoon_stocked(session: ControllerSession) -> SuperMetroidState:
    """Botwoon: race reserve/cooldown configs from live state for fastest clear meeting post-Botwoon ammo."""
    st0 = session.state
    env = getattr(session, "env", None)
    base_cfg = BotwoonCleanConfig(
        missile_reserve=min(STOCKED_MISSILE_RESERVE, st0.missiles),
        super_reserve=min(STOCKED_SUPER_RESERVE, st0.super_missiles),
    )
    if env is None or not hasattr(env, "em"):
        return play_botwoon_clean_fight_and_exit(session, config=base_cfg)

    from super_metroid.ram import parse_state as _parse_state

    class _Probe:
        def __init__(self) -> None:
            self.env = env
            self.frame = 0
            self.state = _parse_state(env.get_ram())

        def step(self, action: Any, reason: str = "") -> SuperMetroidState:
            env.step(action)
            self.frame += 1
            self.state = _parse_state(env.get_ram())
            return self.state

    raw_cands = [
        BotwoonCleanConfig(super_reserve=min(s, st0.super_missiles), missile_reserve=min(m, st0.missiles),
                           fire_cd_missile=cdm, fire_cd_super=cds, ammo_max_speed=ams, max_fight_frames=3600)
        for s, m, cdm, cds, ams in (
            (0, 4, 6, 12, 5.0),
            (0, 2, 6, 12, 5.0),
            (1, 4, 6, 12, 5.0),
            (2, 2, 6, 12, 5.0),
            (2, 0, 9, 16, 3.6),
            (1, 4, 9, 16, 3.6),
            (0, 0, 6, 12, 5.0),
        )
    ] + [base_cfg]

    snap = env.em.get_state()
    best_cfg = base_cfg
    best_rank = (9, 999999)
    for cfg in raw_cands:
        env.em.set_state(snap)
        probe = _Probe()
        res = play_botwoon_clean_fight(probe, config=cfg)
        if res.outcome != "botwoon_cleared" or not res.boss_bit_set:
            continue
        # Tier 0: ideal stock (S>=4, M>=8, PB>=2); Tier 1: strong stock (S>=3, M>=4, PB>=2);
        # Tier 2: minimal stock (S>=2, M>=3, PB>=2); Tier 3: any clear.
        if res.super_missiles >= 4 and res.missiles >= 8 and res.power_bombs >= 2:
            tier = 0
        elif res.super_missiles >= 3 and res.missiles >= 4 and res.power_bombs >= 2:
            tier = 1
        elif res.super_missiles >= 2 and res.missiles >= 3 and res.power_bombs >= 2:
            tier = 2
        else:
            tier = 3
        eff_frames = res.frames + (0 if tier == 0 else (200 if tier == 1 else (900 if tier == 2 else 4000)))
        rank = (0 if tier <= 2 else 1, eff_frames)
        if rank < best_rank:
            best_rank = rank
            best_cfg = cfg
    env.em.set_state(snap)
    return play_botwoon_clean_fight_and_exit(session, config=best_cfg)

__all__ = [
    "ADDR_BEAM_CHARGE",
    "ADDR_BOTWOON_WALL_TILE",
    "ADDR_ENEMY0_AI2",
    "ADDR_ENEMY0_AI3",
    "ADDR_ENEMY0_FUNC",
    "ADDR_ENEMY0_HP",
    "ADDR_ENEMY0_PROPS",
    "ADDR_ENEMY0_X",
    "ADDR_ENEMY0_Y",
    "ADDR_MARIDIA_BOSS_BITS",
    "BODY_HIDDEN_ILIST",
    "BOTWOON_BOSS_BIT",
    "BOTWOON_FLOOR_Y",
    "BOTWOON_INVULN_PROP_MASK",
    "BOTWOON_MAX_HP",
    "BOTWOON_PEEK_FUNCS",
    "BOTWOON_WALL_X",
    "CHARGE_FULL",
    "PICKUP_SPENT_ILIST",
    "PROJ_BOTWOON_BODY",
    "PROJ_BOTWOON_SPIT",
    "ROOM_BOTWOON",
    "ROOM_BOTWOON_ETANK",
    "WEAPON_BEAM",
    "WEAPON_MISSILES",
    "WEAPON_SUPERS",
    "BotwoonCleanConfig",
    "BotwoonCleanResult",
    "BotwoonEvidence",
    "BotwoonRamSnapshot",
    "BotwoonStrategy",
    "botwoon_boss_bit_set",
    "clean_botwoon_step_action",
    "fight_botwoon_action",
    "play_botwoon_clean_fight",
    "play_botwoon_clean_fight_and_exit",
    "play_botwoon_fight",
    "play_botwoon_stocked",
    "read_botwoon_ram",
]
