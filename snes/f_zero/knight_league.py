"""Knight League (5-race Grand Prix) solver and tape builder for F-Zero (SNES).

Uses ``retro_harness.fastcore`` (``SnesFastFactory`` with ``skip_dsp=True``,
bit-exact against ``stable-retro``) and ``retro_harness.search``
(``race_trials`` / ``beam_search`` / ``replay_and_record``) to find a Clean,
zero-state-load, zero-RAM-write power-on tape through all 5 Knight League races
and the podium/trophy ceremony.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from f_zero.menus import boot_to_mute_city_script
from f_zero.ram import (
    ADDR_BOOST_COUNT,
    ADDR_CHECKPOINT,
    ADDR_CKPT_ANGLE_TABLE,
    ADDR_CKPT_X_TABLE,
    ADDR_CKPT_Y_TABLE,
    ADDR_DAMAGE_ANIM,
    ADDR_FINISH_STATE,
    ADDR_GAMESTATE,
    ADDR_GAMESTATE_SUB,
    ADDR_HEADING,
    ADDR_HEADING_FRAC,
    ADDR_LAP,
    ADDR_LIVES,
    ADDR_MAX_CHECKPOINT,
    ADDR_PLAYER_X,
    ADDR_PLAYER_Y,
    ADDR_POWER,
    ADDR_RACE_INDEX,
    ADDR_RANK_SAFE,
    ADDR_RANK_ZERO_BASED,
    ADDR_SCORE,
    ADDR_SCREEN_TEXT,
    ADDR_SPEED_RAW,
    FINISH_EXPLODED,
    FINISH_LOST,
    FINISH_RACE,
    GAMESTATE_RECORDS,
    GAMESTATE_SUB_RECORDS_MENU,
)
from retro_harness.search import SnesFastFactory, chord, race_trials

RACE_NAMES: tuple[str, ...] = (
    "Mute City I",
    "Big Blue",
    "Sand Ocean",
    "Death Wind I",
    "Silence",
)

_ACT_B = chord("B")
_ACT_BL = chord("B+L")
_ACT_BR = chord("B+R")
_ACT_BLl = chord("B+L+l")
_ACT_BRr = chord("B+R+r")
_ACT_Bl = chord("B+l")
_ACT_Br = chord("B+r")
_ACT_BA = chord("B+A")
_ACT_L = chord("L")
_ACT_R = chord("R")
_ACT_Ll = chord("L+l")
_ACT_Rr = chord("R+r")
_ACT_START = chord("START")
_ACT_IDLE = chord("-")


def read_u16(w: memoryview | np.ndarray, addr: int) -> int:
    return int(w[addr]) | (int(w[addr + 1]) << 8)


def read_s16(w: memoryview | np.ndarray, addr: int) -> int:
    v = read_u16(w, addr)
    return v - 65536 if v > 32767 else v


def angle8_diff(a: float, b: float) -> float:
    """Signed Angle8 error in [-96, 96): positive means a is clockwise (right) of b."""
    return (a - b + 96.0) % 192.0 - 96.0


@dataclass(frozen=True)
class TrackGeometry:
    n_ckpts: int
    xs: tuple[int, ...]
    ys: tuple[int, ...]
    angs: tuple[int, ...]


def read_track_geometry(w: memoryview | np.ndarray) -> TrackGeometry:
    n_ckpts = int(w[ADDR_MAX_CHECKPOINT]) + 1
    xs = tuple(read_u16(w, ADDR_CKPT_X_TABLE + 2 * i) for i in range(n_ckpts))
    ys = tuple(read_u16(w, ADDR_CKPT_Y_TABLE + 2 * i) for i in range(n_ckpts))
    angs = tuple(int(w[ADDR_CKPT_ANGLE_TABLE + i]) for i in range(n_ckpts))
    return TrackGeometry(n_ckpts=n_ckpts, xs=xs, ys=ys, angs=angs)


@dataclass(frozen=True)
class DriverParams:
    """Tunable parameters for velocity-aware pure-pursuit + blast-turning."""

    look_dist: float = 240.0
    speed_look_scale: float = 0.0
    slip_gain: float = 0.35
    curv_bias: float = 0.0
    curv_look: int = 3
    deadzone: float = 1.5
    lean_thresh: float = 14.0
    blast_thresh: float = 28.0
    blast_duty: int = 2  # 2 => B held 1/2 frames, 3 => 2/3 frames, 0 => off
    brake_thresh: float = 48.0
    brake_min_speed: int = 3400
    boost_curv: float = 6.0
    boost_min_speed: int = 3600
    boost_err: float = 3.0
    boost_look: int = 5
    pre_lean_curv: float = 999.0  # lean L/R before upcoming corner if curv > thresh
    offset_px: float = 0.0  # lateral offset (+right, -left) along track normal
    dodge_dist: float = 220.0  # forward lookahead (px) to dodge rival/traffic cars
    dodge_width: float = 42.0  # lateral clearance (px) before dodging a car ahead
    dodge_shift: float = 52.0  # lateral shift (px) applied to pass a car cleanly
    max_dodge_offset: float = 64.0  # clamp total centerline offset so we stay off walls
    sharp_curv_blast: float = 999.0  # proactively blast-turn when upcoming curv >= thresh
    pit_offset_px: float = 0.0  # optional pit-lane offset on start straight when power low
    pit_power_thresh: int = 1200
    pit_ckpts: tuple[int, ...] = ()  # explicit checkpoints for pit lane (empty => auto straightaway)
    hairpin_curv: float = 999.0  # release throttle before huge upcoming turns (Angle8 delta)
    hairpin_speed: int = 3000  # target entry speed for hairpins
    hairpin_look: int = 4  # checkpoints ahead to scan for hairpins


class PurePursuitDriver:
    """Stateful per-race velocity-aware pure-pursuit F-Zero driver."""

    def __init__(self, track: TrackGeometry, params: DriverParams) -> None:
        self.track = track
        self.params = params
        self._prev_px: int | None = None
        self._prev_py: int | None = None
        self._vx: float = 0.0
        self._vy: float = 0.0
        self._frame: int = 0

    def step_action(self, w: memoryview | np.ndarray) -> np.ndarray:
        self._frame += 1
        gs = int(w[ADDR_GAMESTATE])
        gsub = int(w[ADDR_GAMESTATE_SUB])
        if gs != 2 or gsub < 3:
            self._prev_px = None
            self._prev_py = None
            return _ACT_B

        px = read_u16(w, ADDR_PLAYER_X)
        py = read_u16(w, ADDR_PLAYER_Y)
        if self._prev_px is not None and self._prev_py is not None:
            dx_v = float(px - self._prev_px)
            dy_v = float(py - self._prev_py)
            # Filter wrap/teleport spikes
            if abs(dx_v) < 200.0 and abs(dy_v) < 200.0:
                self._vx = 0.5 * self._vx + 0.5 * dx_v
                self._vy = 0.5 * self._vy + 0.5 * dy_v
        self._prev_px = px
        self._prev_py = py

        p = self.params
        tr = self.track
        n = tr.n_ckpts
        ckpt = read_u16(w, ADDR_CHECKPOINT) % n
        spd = read_u16(w, ADDR_SPEED_RAW)
        pwr = read_s16(w, ADDR_POWER)
        hd = float(w[ADDR_HEADING]) + float(w[ADDR_HEADING_FRAC]) / 256.0

        # Effective heading accounts for lateral drift/slip
        vmag = math.hypot(self._vx, self._vy)
        if p.slip_gain > 0.0 and vmag > 3.0:
            vel_ang = (math.atan2(self._vy, self._vx) / (2.0 * math.pi) * 192.0 + 48.0) % 192.0
            slip = angle8_diff(vel_ang, hd)
            eff_hd = (hd + p.slip_gain * slip) % 192.0
        else:
            eff_hd = hd

        # Dynamic lookahead distance along checkpoint polyline
        look_d = p.look_dist + p.speed_look_scale * max(0.0, (spd - 3000.0) / 1000.0)
        tx = float(tr.xs[ckpt])
        ty = float(tr.ys[ckpt])
        tgt_idx = ckpt
        for k in range(1, min(20, n)):
            ci = (ckpt + k) % n
            if math.hypot(tr.xs[ci] - px, tr.ys[ci] - py) >= look_d:
                tx = float(tr.xs[ci])
                ty = float(tr.ys[ci])
                tgt_idx = ci
                break

        # Compute lateral offset: base + pit recovery + rival/traffic avoidance
        lat_offset = p.offset_px
        in_pit = False
        if p.pit_offset_px != 0.0 and pwr < p.pit_power_thresh:
            if p.pit_ckpts:
                in_pit = ckpt in p.pit_ckpts
            else:
                in_pit = ckpt <= 4 or ckpt >= n - 2
            if in_pit:
                lat_offset = p.pit_offset_px

        # Rival/traffic car avoidance (active car slots 1..7)
        if not in_pit and p.dodge_dist > 0.0 and p.dodge_shift > 0.0:
            cur_ang_rad = (tr.angs[ckpt] - 48.0) / 192.0 * (2.0 * math.pi)
            fx, fy = math.cos(cur_ang_rad), math.sin(cur_ang_rad)
            nx, ny = -fy, fx  # right-hand track normal
            best_fwd = p.dodge_dist + 1.0
            threat_lat: float | None = None
            for slot in range(1, 8):
                rx = read_u16(w, ADDR_PLAYER_X + 2 * slot)
                ry = read_u16(w, ADDR_PLAYER_Y + 2 * slot)
                if rx == 0 and ry == 0:
                    continue
                rdx = float(rx - px)
                rdy = float(ry - py)
                if abs(rdx) > 400.0 or abs(rdy) > 400.0:
                    continue
                fwd = rdx * fx + rdy * fy
                if 8.0 < fwd < best_fwd:
                    lat = rdx * nx + rdy * ny
                    if abs(lat) < p.dodge_width:
                        best_fwd = fwd
                        threat_lat = lat
            if threat_lat is not None:
                # Car centerline offset relative to current checkpoint
                self_lat = (px - tr.xs[ckpt]) * nx + (py - tr.ys[ckpt]) * ny
                # Pass on the opposite side of the car, respecting track boundaries
                if threat_lat >= 0.0:
                    cand = self_lat - p.dodge_shift
                    if cand < -p.max_dodge_offset:
                        cand = min(p.max_dodge_offset, self_lat + p.dodge_shift)
                else:
                    cand = self_lat + p.dodge_shift
                    if cand > p.max_dodge_offset:
                        cand = max(-p.max_dodge_offset, self_lat - p.dodge_shift)
                lat_offset = max(-p.max_dodge_offset, min(p.max_dodge_offset, cand))

        if lat_offset != 0.0:
            ang_rad = (tr.angs[tgt_idx] - 48.0) / 192.0 * (2.0 * math.pi)
            tx += -math.sin(ang_rad) * lat_offset
            ty += math.cos(ang_rad) * lat_offset

        tgt_ang = (math.atan2(ty - py, tx - px) / (2.0 * math.pi) * 192.0 + 48.0) % 192.0

        # Upcoming curvature (signed: + means curving right, - means curving left)
        a_now = float(tr.angs[ckpt])
        a_fwd = float(tr.angs[(ckpt + p.curv_look) % n])
        curv_signed = angle8_diff(a_fwd, a_now)
        if p.curv_bias != 0.0:
            tgt_ang = (tgt_ang + p.curv_bias * curv_signed) % 192.0

        # Positive err => car heading is RIGHT of target => steer LEFT
        err = angle8_diff(eff_hd, tgt_ang)
        abs_err = abs(err)

        # Check boost safety across boost_look checkpoints
        boosts = int(w[ADDR_BOOST_COUNT])
        if boosts > 0 and abs_err <= p.boost_err and spd >= p.boost_min_speed:
            max_c = 0.0
            for k in range(1, p.boost_look + 1):
                ck = abs(angle8_diff(float(tr.angs[(ckpt + k) % n]), a_now))
                if ck > max_c:
                    max_c = ck
            if max_c <= p.boost_curv:
                return _ACT_BA

        # Pre-corner subtle lean even when error is tiny
        if abs_err <= p.deadzone:
            if abs(curv_signed) >= p.pre_lean_curv:
                return _ACT_Br if curv_signed > 0 else _ACT_Bl
            # Coast into extreme hairpins before turning in
            if p.hairpin_curv < 900.0 and spd > p.hairpin_speed:
                for k in range(1, p.hairpin_look + 1):
                    if abs(angle8_diff(float(tr.angs[(ckpt + k) % n]), a_now)) >= p.hairpin_curv:
                        return _ACT_IDLE
            return _ACT_B

        steer_left = err > 0.0
        # Proactive coast/brake into upcoming extreme hairpins
        if p.hairpin_curv < 900.0 and spd > p.hairpin_speed:
            for k in range(1, p.hairpin_look + 1):
                if abs(angle8_diff(float(tr.angs[(ckpt + k) % n]), a_now)) >= p.hairpin_curv:
                    return _ACT_Ll if steer_left else _ACT_Rr
        # Hard brake-turn
        if abs_err >= p.brake_thresh and spd >= p.brake_min_speed:
            return _ACT_Ll if steer_left else _ACT_Rr
        # Blast-turn (pulse B while turning + leaning) on high error or sharp upcoming hairpin
        sharp_upcoming = abs(curv_signed) >= p.sharp_curv_blast and abs_err >= p.lean_thresh
        if p.blast_duty > 0 and (abs_err >= p.blast_thresh or sharp_upcoming) and spd >= p.brake_min_speed:
            hold_b = (self._frame % p.blast_duty) != 0
            if hold_b:
                return _ACT_BLl if steer_left else _ACT_BRr
            return _ACT_Ll if steer_left else _ACT_Rr
        # Sharp lean-turn with full throttle
        if abs_err >= p.lean_thresh:
            return _ACT_BLl if steer_left else _ACT_BRr
        # Normal turn
        return _ACT_BL if steer_left else _ACT_BR


@dataclass(frozen=True)
class RaceTrialResult:
    params: DriverParams
    finished: bool
    qualified: bool
    crashed: bool
    frames: int
    lap: int
    ckpt: int
    n_ckpts: int
    rank: int
    power: int
    min_power: int
    finish_state: int
    score: int
    lap_frames: tuple[tuple[int, int, int, int], ...]  # (lap, frame, rank, power)


def _get_wram(env: Any) -> memoryview | bytes:
    wram = getattr(env, "wram", None)
    if wram is not None:
        return wram
    env.data.update_ram()
    return env.data.memory.blocks[0x7E0000]


def run_race_with_params(
    env: Any,
    params: DriverParams,
    *,
    max_frames: int = 16000,
    record_actions: bool = False,
) -> tuple[RaceTrialResult, list[np.ndarray]]:
    """Run one full 5-lap F-Zero race from the env's current state."""
    w = _get_wram(env)
    track = read_track_geometry(w)
    driver = PurePursuitDriver(track, params)
    actions: list[np.ndarray] = []
    prev_lap = int(w[ADDR_LAP])
    lap_frames: list[tuple[int, int, int, int]] = []
    min_pwr = read_s16(w, ADDR_POWER)
    finished = False
    crashed = False
    frame = 0

    for frame in range(1, max_frames + 1):
        act = driver.step_action(w)
        if record_actions:
            actions.append(act)
        env.step(act)
        w = _get_wram(env)
        pwr = read_s16(w, ADDR_POWER)
        if pwr < min_pwr:
            min_pwr = pwr
        lap = int(w[ADDR_LAP])
        rank = int(w[ADDR_RANK_ZERO_BASED]) + 1
        fin = int(w[ADDR_FINISH_STATE])
        if lap != prev_lap:
            lap_frames.append((lap, frame, rank, pwr))
            prev_lap = lap
        if fin & FINISH_RACE:
            finished = True
            break
        if (fin & (FINISH_EXPLODED | FINISH_LOST)) or pwr < 0:
            crashed = True
            break

    w = _get_wram(env)
    fin = int(w[ADDR_FINISH_STATE])
    lap = int(w[ADDR_LAP])
    ckpt = read_u16(w, ADDR_CHECKPOINT)
    rank = int(w[ADDR_RANK_ZERO_BASED]) + 1
    pwr = read_s16(w, ADDR_POWER)
    score = read_u16(w, ADDR_SCORE) * 10
    qualified = finished and not bool(fin & FINISH_LOST) and not crashed
    res = RaceTrialResult(
        params=params,
        finished=finished,
        qualified=qualified,
        crashed=crashed,
        frames=frame,
        lap=lap,
        ckpt=ckpt,
        n_ckpts=track.n_ckpts,
        rank=rank,
        power=pwr,
        min_power=min_pwr,
        finish_state=fin,
        score=score,
        lap_frames=tuple(lap_frames),
    )
    return res, actions


def _trial_worker(env: Any, job: tuple[DriverParams, int]) -> RaceTrialResult:
    params, max_frames = job
    res, _ = run_race_with_params(env, params, max_frames=max_frames, record_actions=False)
    return res


def trial_sort_key(r: RaceTrialResult) -> tuple[int, int, int, int, int]:
    """Higher is better: qualified > progress > better rank > higher min_power > faster."""
    if r.qualified:
        # Prioritize 1st place, then higher min_power (safety), then faster time
        return (2, 100 - r.rank, r.min_power // 50, -r.frames, r.power)
    progress = r.lap * r.n_ckpts + (r.ckpt if r.ckpt < r.n_ckpts - 1 else 0)
    return (1 if r.finished else 0, progress, r.min_power, -r.rank, -r.frames)


def sweep_race(
    start_state: bytes,
    rom_path: Path,
    param_grid: list[DriverParams],
    *,
    max_frames: int = 16000,
    jobs: int = 4,
) -> list[RaceTrialResult]:
    """Evaluate a grid of DriverParams in parallel across fastcore workers."""
    factory = SnesFastFactory(rom_path, skip_dsp=True)
    results: list[RaceTrialResult] = race_trials(
        start_state,
        factory,
        _trial_worker,
        [(p, max_frames) for p in param_grid],
        jobs=min(jobs, 4),
    )
    results.sort(key=trial_sort_key, reverse=True)
    return results


def step_post_race_transition(
    env: Any,
    next_race_index: int | None,
    *,
    max_frames: int = 2000,
) -> list[np.ndarray]:
    """Advance from a finished race to either the next race countdown or podium/ending."""
    actions: list[np.ndarray] = []
    for pf in range(1, max_frames + 1):
        if next_race_index is not None:
            act = _ACT_START if (pf > 180 and (pf % 40) < 4) else _ACT_IDLE
        else:
            # Final race (Silence): let trophy ceremony & ending play cleanly!
            act = _ACT_START if (pf > 260 and pf < 600 and (pf % 60) < 4) else _ACT_IDLE
        actions.append(act)
        env.step(act)
        w = _get_wram(env)
        if next_race_index is not None:
            if (
                pf > 100
                and int(w[ADDR_GAMESTATE]) == 2
                and int(w[ADDR_GAMESTATE_SUB]) == 2
                and int(w[ADDR_LAP]) == 0
                and int(w[ADDR_RACE_INDEX]) == next_race_index
            ):
                break
    return actions


def default_param_grid() -> list[DriverParams]:
    """Compact 24-candidate grid covering tight, medium, and fast tracks."""
    grid: list[DriverParams] = []
    for look_dist in (170.0, 220.0, 270.0):
        for slip_gain in (0.0, 0.4, 0.8):
            for lean_thresh, blast_thresh in ((12.0, 26.0), (18.0, 34.0)):
                grid.append(
                    DriverParams(
                        look_dist=look_dist,
                        slip_gain=slip_gain,
                        lean_thresh=lean_thresh,
                        blast_thresh=blast_thresh,
                        blast_duty=2,
                        brake_thresh=46.0,
                        curv_bias=0.15 if slip_gain > 0 else 0.0,
                    )
                )
    # Also include 6 conservative high-grip / early-turn variants for Death Wind / Silence
    for look_dist in (150.0, 200.0):
        for curv_bias in (0.25, 0.45):
            grid.append(
                DriverParams(
                    look_dist=look_dist,
                    slip_gain=0.7,
                    curv_bias=curv_bias,
                    curv_look=4,
                    lean_thresh=10.0,
                    blast_thresh=20.0,
                    blast_duty=2,
                    brake_thresh=36.0,
                    brake_min_speed=3000,
                    boost_curv=4.0,
                    pre_lean_curv=12.0,
                )
            )
    return grid


# Verified Blue Falcon (Beginner Knight League) per-race controller parameters.
# Cleanly clears all 5 Knight League races from cold power-on (2nd, 2nd, 1st,
# 2nd, 1st) with zero deaths, 4 remaining lives, 20,800 score, and plays the
# complete 5-race Victory Parade through the cleared Records Menu.
KNIGHT_LEAGUE_PARAMS: tuple[DriverParams, ...] = (
    # Race 1: Mute City I (59 checkpoints) — 2nd place, 2'25"28, 1255 power
    DriverParams(
        look_dist=220.0,
        slip_gain=0.0,
        lean_thresh=18.0,
        blast_thresh=34.0,
        blast_duty=2,
        brake_thresh=46.0,
        dodge_dist=0.0,
        dodge_shift=0.0,
    ),
    # Race 2: Big Blue (84 checkpoints) — 2nd place, 2'37"80, 141 power
    DriverParams(
        look_dist=170.0,
        slip_gain=0.0,
        lean_thresh=12.0,
        blast_thresh=26.0,
        blast_duty=2,
        brake_thresh=46.0,
        dodge_dist=0.0,
        dodge_shift=0.0,
    ),
    # Race 3: Sand Ocean (108 checkpoints) — 1st place, 2'59"08, 76 power
    DriverParams(
        look_dist=185.0,
        slip_gain=0.0,
        lean_thresh=10.0,
        blast_thresh=20.0,
        blast_duty=2,
        brake_thresh=34.0,
        brake_min_speed=2800,
        sharp_curv_blast=24.0,
        dodge_dist=220.0,
        dodge_width=40.0,
        dodge_shift=48.0,
        max_dodge_offset=64.0,
    ),
    # Race 4: Death Wind I (71 checkpoints) — 2nd place, 2'22"53, 1600 power
    DriverParams(
        look_dist=185.0,
        slip_gain=0.0,
        lean_thresh=16.0,
        blast_thresh=32.0,
        blast_duty=2,
        brake_thresh=48.0,
        brake_min_speed=2800,
        sharp_curv_blast=999.0,
        dodge_dist=0.0,
        dodge_shift=0.0,
    ),
    # Race 5: Silence (79 checkpoints) — 1st place, 2'32"57, 374 power
    DriverParams(
        look_dist=185.0,
        slip_gain=0.0,
        lean_thresh=10.0,
        blast_thresh=20.0,
        blast_duty=2,
        brake_thresh=34.0,
        brake_min_speed=2800,
        sharp_curv_blast=24.0,
        dodge_dist=220.0,
        dodge_width=40.0,
        dodge_shift=48.0,
        max_dodge_offset=64.0,
        pit_offset_px=112.0,
        pit_power_thresh=1850,
        pit_ckpts=(0, 1, 2, 3),
        hairpin_curv=48.0,
        hairpin_speed=3200,
        hairpin_look=4,
    ),
)


def build_knight_league_tape(
    rom_path: Path,
    game: str,
    game_dir: Path,
    *,
    race_params: tuple[DriverParams, ...] = KNIGHT_LEAGUE_PARAMS,
    records_hold_frames: int = 360,
    max_ending_frames: int = 4500,
    use_retro: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build the complete cold power-on Knight League action tape.

    Defaults to running closed-loop directly on ``stable-retro`` (``State.NONE``)
    so SPC700/DSP timing stays 100% bit-exact through all 5 races and the ending
    parade. Set ``use_retro=False`` to run on ``fastcore(skip_dsp=False)``.
    """
    import hashlib
    import stable_retro as retro
    from retro_harness.env import make_env
    from retro_harness.fastcore import make_fast_env

    boot_actions = [fa.action for fa in boot_to_mute_city_script()]
    env_r = make_env(game, retro.State.NONE, game_dir, render_mode=None)
    env_r.reset()
    if use_retro:
        env: Any = env_r
    else:
        poweron_state = env_r.em.get_state()
        env_r.close()
        env = make_fast_env(rom_path, skip_dsp=False)
        env.em.set_state(poweron_state)

    try:
        all_actions: list[np.ndarray] = []
        for act in boot_actions:
            all_actions.append(act)
            env.step(act)

        races_meta: list[dict[str, Any]] = []
        for race_idx, params in enumerate(race_params):
            start_frame = len(all_actions)
            res, race_acts = run_race_with_params(
                env, params, max_frames=16000, record_actions=True
            )
            all_actions.extend(race_acts)
            finish_frame = len(all_actions)
            w = _get_wram(env)
            race_info: dict[str, Any] = {
                "race_index": race_idx,
                "name": RACE_NAMES[race_idx],
                "start_frame": start_frame,
                "finish_frame": finish_frame,
                "race_frames": res.frames,
                "qualified": res.qualified,
                "crashed": res.crashed,
                "lap": res.lap,
                "checkpoints": res.n_ckpts,
                "power_end": res.power,
                "power_min": res.min_power,
                "finish_state": res.finish_state,
                "score": res.score,
                "lives": int(w[ADDR_LIVES]),
                "lap_frames": [
                    {"lap": lp, "frame": fr, "power": pw}
                    for lp, fr, _rk, pw in res.lap_frames
                ],
            }
            races_meta.append(race_info)
            if not res.qualified:
                raise RuntimeError(
                    f"Knight League failed on race {race_idx + 1} ({RACE_NAMES[race_idx]}): "
                    f"lap={res.lap} ckpt={res.ckpt}/{res.n_ckpts} pwr={res.power} fin=0x{res.finish_state:02x}"
                )

            if race_idx < len(race_params) - 1:
                trans = step_post_race_transition(env, race_idx + 1, max_frames=2000)
                all_actions.extend(trans)
                race_info["transition_frames"] = len(trans)

        # Hold idle through the full 5-race Victory Parade until the cleared Records Menu
        ending_start_frame = len(all_actions)
        records_reached_frame: int | None = None
        for _pf in range(1, max_ending_frames + 1):
            all_actions.append(_ACT_IDLE)
            env.step(_ACT_IDLE)
            w = _get_wram(env)
            if (
                int(w[ADDR_GAMESTATE]) == GAMESTATE_RECORDS
                and int(w[ADDR_GAMESTATE_SUB]) == GAMESTATE_SUB_RECORDS_MENU
            ):
                records_reached_frame = len(all_actions)
                break

        if records_reached_frame is None:
            raise RuntimeError("Did not reach cleared Records Menu after Silence finish")

        for _ in range(records_hold_frames):
            all_actions.append(_ACT_IDLE)
            env.step(_ACT_IDLE)

        w_final = bytes(_get_wram(env))
        tape = np.asarray(all_actions, dtype=np.int8)
        meta: dict[str, Any] = {
            "builder_backend": "stable_retro" if use_retro else "fastcore_dsp",
            "boot_frames": len(boot_actions),
            "ending_parade_start_frame": ending_start_frame,
            "records_menu_frame": records_reached_frame,
            "records_hold_frames": records_hold_frames,
            "total_frames": int(len(tape)),
            "races_cleared": len(races_meta),
            "final_score": read_u16(w_final, ADDR_SCORE) * 10,
            "final_lives": int(w_final[ADDR_LIVES]),
            "final_gamestate": int(w_final[ADDR_GAMESTATE]),
            "final_gamestate_sub": int(w_final[ADDR_GAMESTATE_SUB]),
            "builder_final_wram_sha256": hashlib.sha256(w_final).hexdigest(),
            "races": races_meta,
        }
        return tape, meta
    finally:
        if use_retro:
            env.close()

