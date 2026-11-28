"""Lower Norfair Ridley (``0xB32E``): fight helpers and the r271 autopilot.

``play_ridley_fight`` is the old development-only Super-spray scaffold.
``play_ridley_autopilot`` (bottom of this file) is the restore-free live-state
dispatcher used by ``norfair.ridley_autopilot``. Neither warps, places Samus,
or writes RAM; the autopilot reads RAM and ROM bytes only.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from retro_harness.actions import snes_action
from super_metroid.combat.features import (
    boss_defeated_in_state,
    features_from_state,
    ridley_catalog,
)
from super_metroid.combat.primitives import ensure_weapon, range_kite_action
from super_metroid.ram import SuperMetroidState, parse_env_state, read_wram_u16
from super_metroid.routes.runtime import ControllerSession, hold

ROOM_RIDLEY = 0xB32E
ROOM_RIDLEY_TANK = 0xB698
WEAPON_MISSILES = 1
WEAPON_SUPERS = 2

BEAM_PLASMA_BIT = 0x0008
DROP_SMALL_ENERGY = 2
DROP_BIG_ENERGY = 4
DROP_POWER_BOMB = 6
DROP_MISSILE = 8
DROP_SUPER_MISSILE = 10
RIDLEY_DROP_TABLE: tuple[int, ...] = (50, 50, 50, 0, 50, 55)


@dataclass(frozen=True)
class RidleyStrategy:
    """Tunable Super/Missile spray and range-kite parameters."""

    min_range: int = 100
    max_range: int = 220
    jump_range: int = 170
    jump_hold_frames: int = 16
    jump_period: int = 48
    fire_period: int = 3
    max_fight_frames: int = 30_000
    weapon: int = WEAPON_SUPERS


@dataclass(frozen=True)
class RidleyEvidence:
    """Measured result of one development-only Ridley fight attempt."""

    start_frame: int
    body_zero_frame: int | None
    boss_bit_frame: int | None
    end_frame: int
    peak_body_hp: int
    min_body_hp: int
    action_frames: int
    final_body_hp: int
    boss_bit_set: bool
    outcome: str

    def to_dict(self) -> dict[str, object]:
        return {
            "start_frame": self.start_frame,
            "body_zero_frame": self.body_zero_frame,
            "boss_bit_frame": self.boss_bit_frame,
            "end_frame": self.end_frame,
            "peak_body_hp": self.peak_body_hp,
            "min_body_hp": self.min_body_hp,
            "action_frames": self.action_frames,
            "final_body_hp": self.final_body_hp,
            "boss_bit_set": self.boss_bit_set,
            "outcome": self.outcome,
        }


def fight_ridley_action(
    state: SuperMetroidState,
    frame_index: int,
    strategy: RidleyStrategy = RidleyStrategy(),
) -> tuple[str, ...]:
    """Return one pure, RAM-driven Super/Missile spray action for Ridley.

    The selected weapon is controlled by the caller. ``X`` therefore does
    not grant ammo or change inventory state.
    """
    catalog = ridley_catalog()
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


def play_ridley_fight(
    session: ControllerSession,
    *,
    strategy: RidleyStrategy = RidleyStrategy(),
) -> RidleyEvidence:
    """Fight Ridley until HP zero, the boss bit, or a bounded timeout.

    The session must already be in room ``0xB32E``. This is developmentOnly
    evidence until the room is reached naturally from the continuous chain.
    """
    catalog = ridley_catalog()
    start = session.frame
    if session.state.room_id != ROOM_RIDLEY:
        raise RuntimeError(
            f"Ridley fight expected room 0x{ROOM_RIDLEY:04X}, "
            f"got 0x{session.state.room_id:04X}"
        )

    ensure_weapon(session, strategy.weapon)
    initial_hp = session.state.enemy0_hp
    peak_hp = initial_hp
    min_hp = initial_hp
    body_zero_frame: int | None = None
    boss_bit_frame: int | None = None
    prev_hp = initial_hp
    if initial_hp == 0:
        body_zero_frame = start

    for index in range(strategy.max_fight_frames):
        state = session.state
        if boss_defeated_in_state(state, catalog):
            boss_bit_frame = session.frame
            break
        if body_zero_frame is not None:
            break

        names = fight_ridley_action(state, index, strategy)
        if names:
            hold(session, 1, *names, reason="fight_ridley")
        else:
            hold(session, 1, reason="fight_ridley_idle")

        post = session.state
        hp = post.enemy0_hp
        if 0 <= hp <= catalog.max_hp:
            peak_hp = max(peak_hp, hp)
            min_hp = min(min_hp, hp)
        if body_zero_frame is None and hp == 0 and prev_hp > 0:
            body_zero_frame = session.frame
            min_hp = 0
        if boss_bit_frame is None and boss_defeated_in_state(post, catalog):
            boss_bit_frame = session.frame
        if boss_bit_frame is not None or body_zero_frame is not None:
            break
        prev_hp = hp

    final_hp = session.state.enemy0_hp
    boss_set = boss_defeated_in_state(session.state, catalog)
    if boss_set:
        outcome = "ridley_defeated"
    elif body_zero_frame is not None:
        outcome = "ridley_body_zero_no_boss_bit"
    else:
        outcome = "timeout"

    return RidleyEvidence(
        start_frame=start,
        body_zero_frame=body_zero_frame,
        boss_bit_frame=boss_bit_frame,
        end_frame=session.frame,
        peak_body_hp=peak_hp,
        min_body_hp=min_hp,
        action_frames=session.frame - start,
        final_body_hp=final_hp,
        boss_bit_set=boss_set,
        outcome=outcome,
    )


def _xba16(value: int) -> int:
    return ((value & 0xFF) << 8) | ((value >> 8) & 0xFF)


def sm_rng_step(seed: int) -> int:
    """Exact 16-bit Super Metroid PRNG step (`$80:8111`, `$05E5`)."""
    lo = seed & 0xFF
    hi = (seed >> 8) & 0xFF
    p_lo = lo * 5
    p_hi = (hi * 5) & 0xFF
    s_hi = p_hi + ((p_lo >> 8) & 0xFF) + 1
    carry = 1 if s_hi > 0xFF else 0
    val = ((s_hi & 0xFF) << 8) | (p_lo & 0xFF)
    return (val + 0x0011 + carry) & 0xFFFF


def sim_c538_duration(
    rx: int,
    rx_sub: int,
    ry: int,
    ry_sub: int,
    vx_u16: int,
    vy_u16: int,
    *,
    half_x: int = 8,
    half_y: int = 8,
    flip_vy_on_grab: bool = False,
) -> int:
    """Simulate ROM `$A6:C538 -> $C601/$D526/$A9:EF06` carry frames to `0xC551`.

    Uses read-only Ridley position (`$0F7A..$0F80`), velocity (`$0FAA/$0FAC`),
    and hitbox extents (`$0F82/$0F84`) to count how many frames Ridley takes to
    reach the death-explosion anchor `(128, 328)` before `0xC551` begins.
    """
    vx = vx_u16 - 0x10000 if vx_u16 >= 0x8000 else vx_u16
    vy = vy_u16 - 0x10000 if vy_u16 >= 0x8000 else vy_u16
    if flip_vy_on_grab:
        vy = -vy
    x32 = (rx << 16) | (rx_sub & 0xFFFF)
    y32 = (ry << 16) | (ry_sub & 0xFFFF)
    rad_x = 4 + half_x + 1
    rad_y = 4 + half_y + 1
    for t in range(1, 260):
        ix = x32 >> 16
        iy = y32 >> 16
        dx = ix - 128
        if dx < 0:
            q = max(1, (-dx) // 16)
            vx = min(0x500, vx + (0x18 + 2 * q if vx < 0 else q))
        elif dx > 0:
            q = max(1, dx // 16)
            vx = max(-0x500, vx - (0x18 + 2 * q if vx >= 0 else q))
        dy = iy - 328
        if dy < 0:
            q = max(1, (-dy) // 16)
            vy = min(0x500, vy + (0x18 + 2 * q if vy < 0 else q))
        elif dy > 0:
            q = max(1, dy // 16)
            vy = max(-0x500, vy - (0x18 + 2 * q if vy >= 0 else q))
        if abs(ix - 128) < rad_x and abs(iy - 328) < rad_y:
            return t
        x32 += vx << 8
        y32 += vy << 8
    return 115


def _advance_c551_to_drop_spawn(rng_at_c551: int) -> int:
    """Advance `$05E5` across `0xC551 -> 0xC600` (`$88:B44E` HDMA XBA + `$80:8111`)."""
    r = rng_at_c551 & 0xFFFF
    for _ in range(192):
        r = sm_rng_step(_xba16(r))
    r = _xba16(r)
    for _ in range(13):
        r = sm_rng_step(r)
    for _ in range(291):
        r = sm_rng_step(_xba16(r))
    return r


def _roll_ridley_drop_kind(
    rng: int,
    *,
    energy: int,
    max_energy: int,
    reserve: int,
    max_reserve: int,
    missiles: int,
    max_missiles: int,
    supers: int,
    max_supers: int,
    power_bombs: int,
    max_power_bombs: int,
    low_energy_flag: bool = False,
) -> tuple[int, int]:
    """Exact ROM `$86:F106` dynamic drop-weight roll for one Ridley death drop.

    Hysteresis verified at `$86:F136..$F14B`: `E + R < 30` sets `$0E1A = 1`
    (100% energy drops, zero PB/Super), `E + R >= 50` clears `$0E1A = 0`, and
    `30 <= E + R < 50` preserves the previous `$0E1A` flag.
    """
    while True:
        rng = sm_rng_step(rng)
        roll = rng & 0xFF
        if roll != 0:
            break
    total_e = energy + reserve
    low_e = True if total_e < 30 else (False if total_e >= 50 else low_energy_flag)
    if low_e:
        w12, mask16, rem14 = 100, 0x03, 0xFF
    else:
        w12, mask16, rem14 = 0, 0x08, 0xFF
        if not (energy == max_energy and reserve == max_reserve):
            w12 += 100
            mask16 |= 0x03
        if missiles != max_missiles:
            w12 += 50
            mask16 |= 0x04
        if supers != max_supers:
            rem14 -= 50
            mask16 |= 0x10
        if power_bombs != max_power_bombs:
            rem14 -= 55
            mask16 |= 0x20

    acc = 0
    chosen = 3
    found = False
    if w12 != 0:
        mt = mask16
        for idx in range(4):
            bit = mt & 1
            mt >>= 1
            if bit:
                inc = (rem14 * RIDLEY_DROP_TABLE[idx]) // w12
                if acc + inc >= roll:
                    chosen, found = idx, True
                    break
                acc += inc
    if not found:
        mt = mask16 >> 4
        for idx in (4, 5):
            bit = mt & 1
            mt >>= 1
            if bit:
                if acc + RIDLEY_DROP_TABLE[idx] >= roll:
                    chosen, found = idx, True
                    break
                acc += RIDLEY_DROP_TABLE[idx]
    kind_map = {
        0: DROP_SMALL_ENERGY,
        1: DROP_BIG_ENERGY,
        2: DROP_MISSILE,
        3: 0,
        4: DROP_SUPER_MISSILE,
        5: DROP_POWER_BOMB,
    }
    return rng, kind_map[chosen]


def predict_c551_drops(
    rng_at_c551: int,
    *,
    energy: int,
    max_energy: int,
    reserve: int = 0,
    max_reserve: int = 0,
    missiles: int = 19,
    max_missiles: int = 20,
    supers: int = 3,
    max_supers: int = 10,
    power_bombs: int = 0,
    max_power_bombs: int = 5,
    low_energy_flag: bool = False,
) -> list[tuple[int, int, int]]:
    """Predict all 16 `(drop_kind, x, y)` Ridley death drops at `0xC600` (`$A0:B9A5`)."""
    r = _advance_c551_to_drop_spawn(rng_at_c551)
    drops: list[tuple[int, int, int]] = []
    for _ in range(16):
        r = sm_rng_step(r)
        dx = (r & 0x7F) + 0x40
        dy = ((r & 0x3F00) >> 8) + 0x140
        r, kind = _roll_ridley_drop_kind(
            r,
            energy=energy,
            max_energy=max_energy,
            reserve=reserve,
            max_reserve=max_reserve,
            missiles=missiles,
            max_missiles=max_missiles,
            supers=supers,
            max_supers=max_supers,
            power_bombs=power_bombs,
            max_power_bombs=max_power_bombs,
            low_energy_flag=low_energy_flag,
        )
        drops.append((kind, dx, dy))
    return drops


def ensure_plasma_equipped(env: Any, actions: list[Any]) -> int:
    """Legally equip Plasma (`0x0008`) via Pause Equipment Screen if collected but unequipped.

    Returns 0 frames when Plasma is already equipped (or not collected), and
    performs zero RAM writes or state loads.
    """
    collected = read_wram_u16(env, 0x09A8)
    equipped = read_wram_u16(env, 0x09A6)
    if not (collected & BEAM_PLASMA_BIT) or (equipped & BEAM_PLASMA_BIT):
        return 0
    start_len = len(actions)

    def step(*btns: str) -> None:
        act = snes_action(*btns)
        env.step(act)
        actions.append(act)

    for _ in range(90):
        if parse_env_state(env, mode="nav").game_state == 15:
            break
        step("START")
    for _ in range(10):
        step()
    for _ in range(80):
        if read_wram_u16(env, 0x0727) == 1:
            break
        step("R")
    for _ in range(12):
        step()
    for _ in range(40):
        col = read_wram_u16(env, 0x0755) & 0xFF
        if col == 1:
            break
        for _ in range(4):
            step("RIGHT" if col < 1 else "LEFT")
        for _ in range(4):
            step()
    for _ in range(40):
        row = read_wram_u16(env, 0x0756) & 0xFF
        if row == 4:
            break
        for _ in range(4):
            step("DOWN" if row < 4 else "UP")
        for _ in range(4):
            step()
    for _ in range(16):
        if read_wram_u16(env, 0x09A6) & BEAM_PLASMA_BIT:
            break
        step("A")
    for _ in range(6):
        step()
    for _ in range(30):
        if parse_env_state(env, mode="nav").game_state != 15:
            break
        step("START")
    for _ in range(120):
        if parse_env_state(env, mode="nav").game_state == 8:
            break
        step()
    return len(actions) - start_len


# ============================================================================
# r271 autopilot: live-state dispatcher (fast path, reactive fight, death/drops,
# exit). Measured facts are in docs/research/v8_plasma_ridley/HANDOFF.md.
# ============================================================================

AI_INTRO_MAX = 0xB000
AI_GRAB_CHAIN = frozenset({0xBBC4, 0xBBF1, 0xBC2E})
AI_DEATH = (0xC538, 0xC551, 0xC588, 0xC5A8, 0xC5C8, 0xC5DA, 0xC600)
AI_HOVER = frozenset({0xB70E, 0xB7B9, 0xB6A7, 0xB321})
AI_DESCENT = frozenset({0xB6DD, 0xB2F3})
AI_OPENER = frozenset({0xA455, 0xA478, 0xA354, 0xB2F3})
FIREBALL_IDS = frozenset({0x9642, 0x9650, 0x965E, 0x966C, 0x967A, 0x9688, 0x9696})
DROP_IDS = frozenset({0xF337, 0xF345})
DROP_SPENT_ILIST = 0xECA7
UP_POSES = frozenset({3, 4, 21, 22, 23, 24})
DIAG_UP_POSES = frozenset({5, 6, 11, 12, 17, 18, 29, 30, 105, 106, 117, 118, 133, 134, 141, 142})
CROUCH_POSES = frozenset({39, 40, 53, 54, 113, 114, 43, 44, 71, 72, 111, 112, 133, 134})
GRABBED_POSES = frozenset({164, 165})
MV_MOONWALK, MV_TURN, MV_SPIN = 16, 14, 3
FLOOR_Y, CROUCH_Y = 411, 416
FLOOR_LO, FLOOR_HI = 70, 206          # walkable floor is x 60..212 (lava beyond)
TAIL_TIP_HALF, TAIL_SEG_HALF, FIREBALL_HALF = 14, 9, 8
RUN_V, TURN_COST = 2.5, 3
FAST_TAPE = (
    Path(__file__).resolve().parents[1]
    / "recordings/speed_benchmarks/v8_plasma_ridley_overrides/v8_ridley_prechg_6S_pb5.npz"
)
FAST_PATH_FINGERPRINT: tuple[tuple[str, int], ...] = (
    ("samus_x", 0x0AF6), ("samus_x_sub", 0x0AF8), ("samus_y", 0x0AFA), ("samus_y_sub", 0x0AFC),
    ("pose", 0x0A1C), ("facing", 0x0A1E), ("vx", 0x0B42), ("vx_sub", 0x0B44), ("vy", 0x0B2E),
    ("vy_sub", 0x0B2C), ("energy", 0x09C2), ("missiles", 0x09C6), ("supers", 0x09CA),
    ("power_bombs", 0x09CE), ("selected", 0x09D2), ("beams", 0x09A6), ("items", 0x09A2),
    ("charge", 0x0CD0), ("rng", 0x05E5), ("ridley_x", 0x0F7A), ("ridley_y", 0x0F7E),
    ("ridley_ai", 0x0FA8), ("ridley_hp", 0x0F8C), ("ridley_timer", 0x0F90),
)


@lru_cache(maxsize=1)
def _rom() -> bytes:
    from super_metroid.paths import SHARED_ROM

    return SHARED_ROM.read_bytes()


def _rom_u16(bank: int, addr: int) -> int:
    off = ((bank & 0x7F) << 15) | (addr & 0x7FFF)
    rom = _rom()
    return rom[off] | (rom[off + 1] << 8)


def _s16(v: int) -> int:
    return v - 0x10000 if v >= 0x8000 else v


@lru_cache(maxsize=4096)
def enemy_hitboxes(bank: int, spritemap: int) -> tuple[tuple[int, int, int, int], ...]:
    """(left, top, right, bottom) hurt boxes of an extended spritemap, relative to the enemy.

    Static ROM read. Ridley's `$0F82/$0F84` radius is 8x8; his real body is these boxes.
    """
    n = _rom_u16(bank, spritemap)
    if not 0 < n <= 32:
        return ()
    out = []
    for i in range(n):
        e = spritemap + 2 + 8 * i
        ex, ey, hb = _s16(_rom_u16(bank, e)), _s16(_rom_u16(bank, e + 2)), _rom_u16(bank, e + 6)
        k = _rom_u16(bank, hb) if hb >= 0x8000 else 0
        for j in range(k if 0 < k <= 16 else 0):
            h = hb + 2 + 12 * j
            left, top, right, bot = (_s16(_rom_u16(bank, h + 2 * q)) for q in range(4))
            out.append((ex + left, ey + top, ex + right, ey + bot))
    return tuple(out)


def ridley_fingerprint(env: Any) -> dict[str, int]:
    """Exact read-only fingerprint compared before the benchmark fast path engages."""
    return {name: read_wram_u16(env, addr) for name, addr in FAST_PATH_FINGERPRINT}


def ridley_bit_set(env: Any) -> bool:
    from super_metroid.ram import read_bank7e_wram

    return bool(read_bank7e_wram(env)[0xD82A] & 1)


@dataclass(frozen=True)
class AutopilotPlan:
    """One reactive strategy. The dispatcher picks and switches these from live state."""

    name: str = "safe"
    opener_supers: int = 0
    head_off: int = 40       # hover stance: head side, outside the pogo grab
    far_off: int = 64        # beyond the tail post when the head side is lava
    stance: str = "head"
    margin: int = 6          # danger-field clearance (px)
    horizon: int = 10        # linear prediction frames
    soft_lo: int = 92
    soft_hi: int = 180
    commit_frames: int = 10
    grab_half: int = 20
    cheap_turn_chg: int = 10
    intro_x: int = 168
    spin_escape: bool = False   # measured worse on the quick matrix (2026-11-24)
    escape_lead: int = 4     # spin out when the floor is unsafe within this many frames
    spin_hold: int = 6       # frames A is held (short, low arc under hover height)


PLANS: dict[str, AutopilotPlan] = {
    "ammo_rich": AutopilotPlan("ammo_rich", opener_supers=6),
    "safe": AutopilotPlan("safe"),
    "charge_only": AutopilotPlan("charge_only", opener_supers=0),
    "low_health": AutopilotPlan("low_health", margin=10, horizon=16, stance="tail", far_off=72),
}


def choose_plan(state: SuperMetroidState, *, energy_floor: int = 120, super_reserve: int = 3) -> AutopilotPlan:
    """Strategy from live resources (pure; unit-tested)."""
    if state.health < energy_floor:
        return PLANS["low_health"]
    spare = state.super_missiles - super_reserve
    if spare >= 3:
        return AutopilotPlan("ammo_rich", opener_supers=min(6, spare))
    return PLANS["charge_only"]


@dataclass
class RidleyObs:
    ai: int
    hp: int
    inv: int
    rx: int
    ry: int
    tail: list
    proj: list
    chg: int
    cd: int
    boxes: tuple


def observe_ridley(env: Any) -> RidleyObs:
    from super_metroid.ram import read_bank7e_wram

    w = read_bank7e_wram(env)
    tail = [(int(w[b]) | (int(w[b + 1]) << 8), int(w[b + 2]) | (int(w[b + 3]) << 8))
            for b in (0x202C + 0x14 * i for i in range(7))]
    proj = []
    for s in range(18):
        pid = read_wram_u16(env, 0x1997 + 2 * s)
        if pid and pid not in DROP_IDS:
            proj.append((pid, read_wram_u16(env, 0x1A4B + 2 * s), read_wram_u16(env, 0x1A93 + 2 * s)))
    return RidleyObs(
        ai=read_wram_u16(env, 0x0FA8), hp=read_wram_u16(env, 0x0F8C), inv=read_wram_u16(env, 0x0FA0),
        rx=read_wram_u16(env, 0x0F7A), ry=read_wram_u16(env, 0x0F7E), tail=tail, proj=proj,
        chg=read_wram_u16(env, 0x0CD0), cd=read_wram_u16(env, 0x0CCC),
        boxes=enemy_hitboxes(read_wram_u16(env, 0x0FA6) & 0xFF, read_wram_u16(env, 0x0F8E)),
    )


def ridley_drops(env: Any) -> list[tuple[int, int, int]]:
    """Live death drops as (kind, x, y); kind 2/4 energy, 6 PB, 8 missile, 10 super."""
    out = []
    for s in range(18):
        if read_wram_u16(env, 0x1997 + 2 * s) not in DROP_IDS:
            continue
        if read_wram_u16(env, 0x1B47 + 2 * s) == DROP_SPENT_ILIST:
            continue
        x, y = read_wram_u16(env, 0x1A4B + 2 * s), read_wram_u16(env, 0x1A93 + 2 * s)
        if x or y:
            out.append((read_wram_u16(env, 0x1AFF + 2 * s), x, y))
    return out


@dataclass
class ReactiveFighter:
    """Grounded danger-field turret: ROM hurt boxes, tail post/tip, fireballs, pogo grab."""

    plan: AutopilotPlan
    prev: RidleyObs | None = None
    tail_side: int = 0
    commit_x: int | None = None
    commit_t: int = 0
    pending: str | None = None
    supers_fired: int = 0
    sel_toggle: bool = False
    prev_x: bool = False
    opener_open: bool = True
    chg: int = 0
    imminent: float = 99.0
    spin_t: int = 0
    spin_dir: str = "RIGHT"
    fall: int = 0

    def hazards(self, o: RidleyObs) -> list[tuple[float, float, int, int, float, float]]:
        p = self.prev
        bvx, bvy = ((o.rx - p.rx), (o.ry - p.ry)) if p else (0, 0)
        out: list[tuple[float, float, int, int, float, float]] = []
        if o.ai not in AI_DEATH:
            for l, t, r, b in o.boxes:
                out.append((o.rx + (l + r) / 2, o.ry + (t + b) / 2, bvx, bvy, (r - l) / 2, (b - t) / 2))
        if o.ai in AI_HOVER and o.ry >= 250 and self.tail_side:
            out.append((o.rx + self.tail_side * 27, 400, bvx, 0, 10, 30))      # pogo tail post
            out.append((o.rx, 400, bvx, 0, self.plan.grab_half - 5, 30))       # pogo bottom grab
        for i, (tx, ty) in enumerate(o.tail):
            if not (0 < tx < 300 and 0 < ty < 480):
                continue
            vx = vy = 0
            if p and 0 < p.tail[i][0] < 300 and 0 < p.tail[i][1] < 480:
                vx, vy = tx - p.tail[i][0], ty - p.tail[i][1]
            half = TAIL_TIP_HALF if i == 6 else TAIL_SEG_HALF
            out.append((tx, ty, vx, vy, half, half))
        for pid, x, y in o.proj:
            if pid not in FIREBALL_IDS:
                continue
            vx = vy = 0
            for pid2, x2, y2 in (p.proj if p else ()):
                if pid2 == pid and abs(x - x2) + abs(y - y2) < 12:
                    vx, vy = x - x2, y - y2
                    break
            out.append((x, y, vx, vy, FIREBALL_HALF, FIREBALL_HALF))
        return out

    @staticmethod
    def clearance(objs, x: float, y: float, t: int, hy: int = 21) -> float:
        best = 999.0
        for ox, oy, vx, vy, hw, hh in objs:
            c = max(abs(ox + vx * t - x) - (hw + 5), abs(oy + vy * t - y) - (hh + hy))
            best = min(best, c)
        return best

    def path_worst(self, objs, sx: int, face: int, x: int) -> float:
        d = x - sx
        same = d == 0 or (face != 0 and (d > 0) == (face > 0))
        worst = 999.0
        for t in range(self.plan.horizon + 1):
            reach = RUN_V * t if same else max(0, RUN_V * (t - TURN_COST))
            worst = min(worst, self.clearance(objs, sx + max(-reach, min(reach, d)), FLOOR_Y, t))
        return worst

    def floor_choice(self, objs, st: SuperMetroidState, pref: int) -> tuple[int, float]:
        face = 0 if st.movement_type in (MV_MOONWALK, MV_TURN) else (-1 if st.facing_left else 1)
        best = None
        for x in range(FLOOR_LO, FLOOR_HI + 1, 2):
            worst = self.path_worst(objs, st.samus_x, face, x)
            safe = worst >= self.plan.margin
            key = (safe, 0 if safe else min(worst, 40), -abs(x - pref))
            if best is None or key > best[0]:
                best = (key, x, worst)
        tx, worst = best[1], best[2]
        if self.commit_x is not None and self.commit_t > 0:
            self.commit_t -= 1
            old = self.path_worst(objs, st.samus_x, face, self.commit_x)
            if old >= min(worst, self.plan.margin) - 2:
                tx, worst = self.commit_x, old
        if tx != self.commit_x:
            self.commit_x, self.commit_t = tx, self.plan.commit_frames
        return tx, worst

    def move(self, st: SuperMetroidState, tx: int) -> tuple[str, ...]:
        sx = st.samus_x
        if abs(sx - tx) <= 2:
            return ("X",)
        d = "LEFT" if tx < sx else "RIGHT"
        if (d == "LEFT") == bool(st.facing_left) and st.movement_type != MV_MOONWALK:
            return (d, "B", "X") if abs(sx - tx) > 24 and 96 <= sx <= 180 else (d, "X")
        if self.chg < self.plan.cheap_turn_chg or self.imminent < 2 or (abs(sx - tx) > 30 and self.chg < 40):
            return (d,)          # release (fires what is charged), turn and run
        return (d, "X")          # moonwalk keeps the charge

    def shot_aim(self, st: SuperMetroidState, o: RidleyObs, crouched: bool) -> str | None:
        sx, sy = st.samus_x, (CROUCH_Y if crouched else st.samus_y)
        face = -1 if st.facing_left else 1
        if st.movement_type == MV_MOONWALK:
            face = -face
        boxes = [(o.rx + l - 4, o.ry + t - 4, o.rx + r + 4, o.ry + b + 4) for l, t, r, b in o.boxes]

        def ray(gx: float, gy: float, dx: float, dy: float) -> bool:
            for k in range(60):
                px, py = gx + dx * 4 * k, gy + dy * 4 * k
                if px < 0 or px > 256 or py < 0:
                    return False
                if any(a <= px <= c and b <= py <= e for a, b, c, e in boxes):
                    return True
            return False

        if boxes and not crouched and ray(sx, sy - 30, 0, -1):
            return "UP"
        if boxes and ray(sx + face * 10, sy - (12 if crouched else 22), face * 0.7071, -0.7071):
            return "DIAG"
        if boxes and ray(sx + face * 12, sy - (4 if crouched else 12), face, 0):
            return "H"
        return None

    def intro(self, st: SuperMetroidState, o: RidleyObs, opener: bool) -> tuple[str, ...]:
        sx, tx = st.samus_x, self.plan.intro_x
        beam = st.selected_item == 0
        if st.vertical_direction != 0:
            d = "LEFT" if sx > tx + 2 else ("RIGHT" if sx < tx - 2 else None)
            return ((d,) if d else ()) + (("X",) if beam else ())
        vulnerable = o.ai in AI_OPENER
        if abs(sx - tx) > 3 and not vulnerable:
            return ("LEFT" if sx > tx else "RIGHT",) + (("X",) if beam else ())
        if not st.facing_left and beam and o.chg < 4:
            return ("LEFT",)
        if not vulnerable:
            return ("X",) if beam else ("Y",)
        if beam and o.chg >= 60:
            aim = self.shot_aim(st, o, False)
            if aim in ("H", "DIAG"):
                return ("R",) if aim == "DIAG" else ()
            return ("X",)
        if not opener:
            return ("X",) if beam else ("Y",)
        if st.selected_item != 2:
            self.sel_toggle = not self.sel_toggle
            return ("SELECT",) if self.sel_toggle else ()
        aim = self.shot_aim(st, o, False)
        if aim is None or o.cd != 0 or self.prev_x:
            self.prev_x = False
            return ()
        self.prev_x = True
        self.supers_fired += 1
        return {"UP": ("UP", "X"), "DIAG": ("R", "X"), "H": ("X",)}[aim]

    def decide(self, st: SuperMetroidState, o: RidleyObs, *, fire: bool = True) -> tuple[str, ...]:
        self.chg = o.chg
        sx = st.samus_x
        if st.pose in GRABBED_POSES:
            if st.selected_item != 0:
                return ("Y",)
            return ("UP",) if o.chg >= 60 and fire else ("UP", "X")
        self.fall = self.fall + 1 if st.vertical_direction == 2 else 0
        if st.samus_y > 413 or (self.fall > 0 and not FLOOR_LO - 8 <= sx <= FLOOR_HI + 8):
            # knocked or thrown into a lava pit: leave it before anything else
            d = "RIGHT" if sx < 136 else "LEFT"
            if st.vertical_direction == 0 and sx < 50:
                return ("RIGHT",)
            if st.vertical_direction == 0 and sx > 220:
                return ("LEFT",)
            return _space_jump_buttons(st, d, self.fall) if st.vertical_direction != 0 else (d, "A")
        opener = (fire and self.supers_fired < self.plan.opener_supers and st.super_missiles > 0
                  and o.ai in AI_OPENER and self.opener_open)
        if o.ai < AI_INTRO_MAX or opener:
            return self.intro(st, o, opener)
        self.opener_open = False
        if st.selected_item != 0:
            return ("Y",)
        xs = [x for x, _ in o.tail if 0 < x < 300]
        if xs:
            self.tail_side = 1 if sum(xs) / len(xs) > o.rx else -1
        hover = o.ai in AI_HOVER or o.ai in AI_DESCENT
        head_x = o.rx - self.tail_side * self.plan.head_off
        far_x = o.rx + self.tail_side * self.plan.far_off
        first, second = (head_x, far_x) if self.plan.stance == "head" else (far_x, head_x)
        lo, hi = self.plan.soft_lo, self.plan.soft_hi
        pref = first if lo <= first <= hi else (second if lo <= second <= hi else max(lo, min(hi, first)))
        objs = self.hazards(o)
        tx, worst = self.floor_choice(objs, st, pref)
        if st.vertical_direction != 0:
            if st.movement_type == MV_SPIN:
                self.spin_t += 1
                d = self.spin_dir if self.spin_t < 40 else ("LEFT" if sx > tx else "RIGHT")
                return (d, "A") if self.spin_t <= self.plan.spin_hold else (d,)
            d = "LEFT" if sx > tx + 2 else ("RIGHT" if sx < tx - 2 else None)
            return (d, "X") if d else ("X",)
        self.spin_t = 0
        if self.plan.spin_escape and worst < 0:
            soon = min(self.clearance(objs, sx, FLOOR_Y, t) for t in range(self.plan.escape_lead + 1))
            if soon < 0:
                left = min(self.clearance(objs, sx - 36, FLOOR_Y - 30, t) for t in range(8))
                right = min(self.clearance(objs, sx + 36, FLOOR_Y - 30, t) for t in range(8))
                if sx < FLOOR_LO + 30:
                    left = -99
                if sx > FLOOR_HI - 30:
                    right = -99
                self.spin_dir = "LEFT" if left > right else "RIGHT"
                return (self.spin_dir, "A")
        crouched = st.pose in CROUCH_POSES
        h = self.plan.horizon
        stand_c = min(self.clearance(objs, sx, FLOOR_Y, t) for t in range(h + 1))
        crouch_c = min(self.clearance(objs, sx, CROUCH_Y, t, hy=16) for t in range(h + 1))
        self.imminent = min(self.clearance(objs, sx, FLOOR_Y, t) for t in range(4))
        want_crouch = worst < self.plan.margin and stand_c < self.plan.margin <= crouch_c
        if fire and o.chg >= 60 and o.inv <= 4 and o.ai not in AI_DEATH:
            aim = self.shot_aim(st, o, crouched or want_crouch)
            if aim == "UP":
                if st.pose in UP_POSES:
                    return ("UP",)
                if not crouched and abs(sx - tx) <= 8:
                    self.pending = "UP"
                    return ("UP", "X")
            elif aim == "DIAG":
                if st.pose in DIAG_UP_POSES or crouched:
                    return ("R",)
                self.pending = "DIAG"
                return ("R", "X")
            elif aim == "H":
                return ("DOWN",) if want_crouch and not crouched else ()
        if self.pending == "UP" and st.pose in UP_POSES and fire:
            self.pending = None
            return ("UP",)
        if self.pending == "DIAG" and st.pose in DIAG_UP_POSES and fire:
            self.pending = None
            return ("R",)
        self.pending = None
        if want_crouch:
            return ("X",) if crouched else ("DOWN", "X")
        if abs(sx - tx) > 2:
            return self.move(st, tx)
        if o.chg < 4 and not crouched:
            want_left = (o.rx < sx) if hover else (sx > 136)
            if want_left != bool(st.facing_left) or st.movement_type == MV_MOONWALK:
                return ("LEFT",) if want_left else ("RIGHT",)
        if crouched:
            return ("X",)
        return ("R", "X") if hover else ("UP", "X")


def _space_jump_buttons(st: SuperMetroidState, direction: str, fall_frames: int) -> tuple[str, ...]:
    """Chained Space Jump toward ``direction`` (re-press A in the fall window)."""
    facing_ok = (direction == "LEFT") == bool(st.facing_left)
    if st.movement_type == MV_SPIN:
        want_a = st.vertical_direction != 2 or 3 <= fall_frames <= 15
        return (direction, "A") if want_a else (direction,)
    if st.vertical_direction == 0:
        if not facing_ok:
            return (direction, "B")
        return (direction, "A") if st.movement_type == 1 else (direction, "B")
    return (direction,)


@dataclass
class RidleyAutopilotLog:
    """Machine-readable record of what the dispatcher did and why."""

    events: list[dict[str, Any]] = field(default_factory=list)
    counters: Counter = field(default_factory=Counter)
    min_energy: int = 9999
    outcome: str = "running"

    def note(self, frame: int, kind: str, **info: Any) -> None:
        self.events.append({"frame": frame, "kind": kind, **info})


@dataclass(frozen=True)
class ResourceTargets:
    """Downstream needs out of r271 (V7 r272..r307 audit): S>=3 for r278+r279, PB>=4."""

    power_bombs: int = 4
    power_bombs_bonus: int = 5
    supers: int = 3
    energy_floor: int = 60
    sweep_budget: int = 420


class RidleyAutopilot:
    """Restore-free Ridley room controller from any reachable in-room state."""

    def __init__(self, session: ControllerSession, *, allow_fast_path: bool = True,
                 targets: ResourceTargets = ResourceTargets(), plan: AutopilotPlan | None = None,
                 max_frames: int = 9000) -> None:
        self.session = session
        self.env = session.env  # type: ignore[attr-defined]
        self.allow_fast_path = allow_fast_path
        self.targets = targets
        self.forced_plan = plan
        self.max_frames = max_frames
        self.log = RidleyAutopilotLog()
        self.start = session.frame
        self.fighter: ReactiveFighter | None = None

    # -- plumbing ------------------------------------------------------
    def step(self, buttons: tuple[str, ...], reason: str) -> SuperMetroidState:
        if self.session.frame - self.start >= self.max_frames:
            self.log.outcome = "timeout"
            raise TimeoutError(f"ridley_autopilot: {self.max_frames}f budget spent; last {self.log.events[-3:]}")
        st = self.session.step(snes_action(*buttons), f"ridley_ap:{reason}")
        self.log.counters[reason] += 1
        self.log.min_energy = min(self.log.min_energy, st.health)
        return st

    def set_plan(self, plan: AutopilotPlan, why: str) -> None:
        old = self.fighter
        self.fighter = ReactiveFighter(plan)
        if old is not None:
            self.fighter.supers_fired = old.supers_fired
            self.fighter.opener_open = old.opener_open
            self.fighter.prev = old.prev
            self.fighter.tail_side = old.tail_side
        self.log.note(self.session.frame - self.start, "plan", plan=plan.name, why=why)

    # -- phases --------------------------------------------------------
    def run(self) -> SuperMetroidState:
        st = self.session.state
        if st.room_id == ROOM_RIDLEY_TANK:
            return self.settle()
        if st.room_id != ROOM_RIDLEY:
            raise RuntimeError(f"ridley_autopilot: expected 0xB32E, got 0x{st.room_id:04X}")
        if st.health <= 0 or st.game_state not in (8, 11):
            raise RuntimeError(f"ridley_autopilot: not in ordinary gameplay ({st.game_state}, E{st.health})")
        for _ in range(240):
            if self.session.state.game_state == 8 and not self.session.state.door_transition:
                break
            self.step((), "door_settle")
        if ridley_bit_set(self.env):
            self.log.note(0, "already_cleared")
            return self.exit_left()
        if self.allow_fast_path and self.fast_path():
            return self.settle()
        self.ensure_beam()
        self.fight()
        self.death_and_drops()
        return self.exit_left()

    def ensure_beam(self) -> None:
        beams_eq, beams_col = read_wram_u16(self.env, 0x09A6), read_wram_u16(self.env, 0x09A8)
        if beams_col & BEAM_PLASMA_BIT and not beams_eq & BEAM_PLASMA_BIT and read_wram_u16(self.env, 0x0F8C) > 0:
            buf: list[Any] = []
            owner = self

            class _Shim:
                """Env view whose step goes through the recording session (legal pause inputs)."""

                def __getattr__(shim, name: str) -> Any:
                    return getattr(owner.env, name)

                def step(shim, action: Any) -> None:
                    owner.session.step(action, "ridley_ap:equip_plasma")

            frames = ensure_plasma_equipped(_Shim(), buf)
            self.log.note(self.session.frame - self.start, "equip_plasma", frames=frames)
        if not read_wram_u16(self.env, 0x09A6) & BEAM_PLASMA_BIT:
            self.log.note(self.session.frame - self.start, "no_plasma",
                          beams=f"0x{read_wram_u16(self.env, 0x09A6):04X}")

    def fast_path(self) -> bool:
        """Audited benchmark tape iff the entry fingerprint matches exactly; hand off on divergence."""
        ref_path = FAST_TAPE.with_suffix(".reference.json")
        if not (FAST_TAPE.is_file() and ref_path.is_file()):
            self.log.note(0, "fast_path_unavailable", why="benchmark tape or reference missing")
            return False
        ref = json.loads(ref_path.read_text())
        tape = np.load(FAST_TAPE)["actions"]
        if hashlib.sha256(np.asarray(tape, dtype=np.int8).tobytes()).hexdigest() != ref["tape_sha256"]:
            self.log.note(0, "fast_path_unavailable", why="tape sha mismatch")
            return False
        fp = ridley_fingerprint(self.env)
        diff = {k: (v, fp.get(k)) for k, v in ref["entry_fingerprint"].items() if fp.get(k) != v}
        if diff:
            self.log.note(0, "fast_path_rejected", diff={k: list(v) for k, v in list(diff.items())[:6]})
            return False
        self.log.note(0, "fast_path_engaged", frames=len(tape))
        for i, act in enumerate(tape):
            st = self.session.step(np.asarray(act, dtype=np.int8), "ridley_ap:fast_path")
            self.log.min_energy = min(self.log.min_energy, st.health)
            room, sx, sy, rx, ai = ref["trace"][i]
            if room == ROOM_RIDLEY and (st.samus_x, st.samus_y, read_wram_u16(self.env, 0x0F7A),
                                        read_wram_u16(self.env, 0x0FA8)) != (sx, sy, rx, ai):
                self.log.note(i + 1, "fast_path_divergence", ridley_hp=read_wram_u16(self.env, 0x0F8C))
                return False
            if st.room_id == ROOM_RIDLEY_TANK:
                self.log.note(i + 1, "fast_path_done")
                return True
        return self.session.state.room_id == ROOM_RIDLEY_TANK

    def fight(self) -> None:
        st = self.session.state
        self.set_plan(self.forced_plan or choose_plan(st), "entry")
        low_switched = False
        while True:
            o = observe_ridley(self.env)
            if o.hp == 0 and o.ai >= AI_INTRO_MAX:
                self.log.note(self.session.frame - self.start, "kill", energy=st.health)
                return
            if ridley_bit_set(self.env):
                return
            if not low_switched and self.forced_plan is None and st.health < 120:
                low_switched = True
                self.set_plan(PLANS["low_health"], f"energy {st.health} < 120")
            assert self.fighter is not None
            btns = self.fighter.decide(st, o)
            self.fighter.prev = o
            st = self.step(btns, "fight")

    def death_and_drops(self) -> None:
        """Dodge until the death grab, accept 0xC538, sweep drops to targets after 0xC5DA."""
        assert self.fighter is not None
        f = self.fighter
        sweep_start = None
        fall = 0
        while True:
            st = self.session.state
            o = observe_ridley(self.env)
            fall = fall + 1 if st.vertical_direction == 2 else 0
            bit = ridley_bit_set(self.env)
            drops = ridley_drops(self.env)
            want = self.wanted_drops(st, drops)
            if bit and (not want or (sweep_start is not None
                                     and self.session.frame - sweep_start > self.targets.sweep_budget)):
                self.log.note(self.session.frame - self.start, "drops_done", E=st.health,
                              S=st.super_missiles, PB=st.power_bombs, left=len(want))
                return
            if o.ai == 0xC538:
                d = "LEFT" if st.samus_x > o.rx + 4 else ("RIGHT" if st.samus_x < o.rx - 4 else None)
                st = self.step((d,) if d and st.vertical_direction == 0 else (), "death_grab")
            elif o.ai in AI_DEATH[1:5]:
                st = self.step((), "death_wait")
            elif o.ai in AI_DEATH[5:] or bit:
                if sweep_start is None:
                    sweep_start = self.session.frame
                st = self.step(self.sweep_buttons(st, want, fall), "sweep")
            else:
                btns = f.decide(st, o, fire=False)
                f.prev = o
                st = self.step(btns, "post_kill_dodge")

    def wanted_drops(self, st: SuperMetroidState, drops: list[tuple[int, int, int]]) -> list[tuple[int, int, int]]:
        t = self.targets
        need = {6: st.power_bombs < t.power_bombs_bonus, 10: st.super_missiles < t.supers,
                2: st.health < t.energy_floor, 4: st.health < t.energy_floor}
        return [d for d in drops if need.get(d[0], False)]

    def sweep_buttons(self, st: SuperMetroidState, want: list, fall: int) -> tuple[str, ...]:
        if not want:
            return ()
        prio = {6: 0, 10: 1}
        kind, tx, ty = min(want, key=lambda d: (prio.get(d[0], 2), abs(d[1] - st.samus_x) + abs(d[2] - st.samus_y) / 2))
        sx, sy, vd = st.samus_x, st.samus_y, st.vertical_direction
        if sy > 413:
            return _space_jump_buttons(st, "RIGHT" if sx < 128 else "LEFT", fall)
        tx = max(FLOOR_LO, min(FLOOR_HI, tx))
        dx = tx - sx
        if abs(dx) > 10:
            d = "RIGHT" if dx > 0 else "LEFT"
            if vd == 0:
                return (d, "B")
            return (d, "A") if ty < sy - 16 and vd == 1 else (d,)
        if ty < sy - 10:
            if vd == 0:
                return ("A",)
            d = "RIGHT" if dx > 3 else ("LEFT" if dx < -3 else None)
            return ((d,) if d else ()) + (("A",) if vd == 1 else ())
        return ("RIGHT",) if dx > 2 else (("LEFT",) if dx < -2 else ())

    def exit_left(self) -> SuperMetroidState:
        """Space-Jump high over the x48..72 pit to the dry ledge, shoot the door, walk through."""
        if self.session.state.selected_item != 0:
            self.step(("Y",), "exit_beam")
        fall = 0
        for k in range(720):
            st = self.session.state
            if st.room_id == ROOM_RIDLEY_TANK:
                return self.settle()
            if st.game_state != 8:
                self.step((), "exit_door")
                continue
            sx, sy, vd = st.samus_x, st.samus_y, st.vertical_direction
            fall = fall + 1 if vd == 2 else 0
            if sy > 412 and sx < 80 and st.movement_type != MV_SPIN:
                # in the left pit: step out from under the ledge, jump straight up, drift left high
                if vd == 0:
                    btns_pit: tuple[str, ...] = ("RIGHT",) if sx < 50 else ("A",)
                else:
                    btns_pit = ("LEFT", "A") if vd == 1 else (("LEFT",) if sy < 380 else ())
                self.step(btns_pit, "exit_pit")
                continue
            if sx <= 44 and sy <= 398:
                if st.movement_type == MV_SPIN:
                    btns: tuple[str, ...] = ("LEFT", "R")
                elif not st.facing_left:
                    btns = ("LEFT",)
                else:
                    btns = ("LEFT", "X") if k % 6 == 0 else ("LEFT", "B")
            elif sy > 412 or sx <= 82 or st.movement_type == MV_SPIN:
                if st.movement_type == MV_SPIN:
                    rise = sy > 350
                    want_a = (vd != 2 or 3 <= fall <= 15) if rise else (vd == 2 and 9 <= fall <= 16)
                    btns = ("LEFT", "A") if want_a else ("LEFT",)
                else:
                    btns = _space_jump_buttons(st, "LEFT", fall)
            else:
                btns = ("LEFT", "B") if vd == 0 else ("LEFT",)
            self.step(btns, "exit")
        raise TimeoutError(f"ridley_autopilot: left door not reached: {self.session.state}")

    def settle(self) -> SuperMetroidState:
        for _ in range(400):
            st = self.session.state
            if st.room_id == ROOM_RIDLEY_TANK and st.game_state == 8 and not st.door_transition:
                self.log.outcome = "exit_settled"
                self.log.note(self.session.frame - self.start, "settled", E=st.health, M=st.missiles,
                              S=st.super_missiles, PB=st.power_bombs)
                t = self.targets
                if st.power_bombs < t.power_bombs or st.super_missiles < t.supers:
                    # not silent: the unchanged r278 (-1 PB, -2 S), r279 (-2 PB, Item Cancel needs S),
                    # r284 (-1 PB) joins need PB>=4 and S>=3 out of r271
                    self.log.outcome = "exit_settled_resource_deficit"
                    self.log.note(self.session.frame - self.start, "resource_deficit",
                                  PB=st.power_bombs, S=st.super_missiles, need_PB=t.power_bombs, need_S=t.supers)
                return st
            self.step((), "tank_settle")
        raise TimeoutError(f"ridley_autopilot: 0xB698 did not settle: {self.session.state}")


def play_ridley_autopilot(session: ControllerSession, **kwargs: Any) -> SuperMetroidState:
    """Skill ``norfair.ridley_autopilot``: Ridley room from any in-room state to settled 0xB698."""
    ap = RidleyAutopilot(session, **kwargs)
    session.ridley_autopilot_log = ap.log  # type: ignore[attr-defined]
    try:
        return ap.run()
    except Exception:
        ap.log.outcome = ap.log.outcome if ap.log.outcome != "running" else "failed"
        raise


def play_ridley_autopilot_reactive(session: ControllerSession) -> SuperMetroidState:
    """Same dispatcher with the benchmark fast path disabled (coverage / A-B mode)."""
    return play_ridley_autopilot(session, allow_fast_path=False)
