"""End-to-end Clean power-on campaign solver for Pilotwings (SNES, USA).

Solves the full Normal campaign from cold power-on (``retro.State.NONE``,
0 state loads, 0 RAM writes) through Lessons 1-4 (A Class, B Class, and Silver
Licenses) plus the Helicopter Rescue Mission on Izanu Island to the Silver
Pilot's Wings ending and ``Pilotwings EXPERT`` title screen.

Uses ``retro_harness.fastcore`` (``SnesFastFactory(..., skip_dsp=True)``,
verified bit-exact on all DSP-1 / gameplay WRAM against ``stable-retro``) and
``retro_harness.search`` (``race_trials`` and ``beam_search``, capped at
``jobs=4``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from pilotwings.menus import boot_to_lesson1_plane_script
from pilotwings.paths import INTEGRATION_DIR
from pilotwings.ram import (
    ADDR_AIRCRAFT,
    ADDR_ALTITUDE,
    ADDR_CRASH_FLAG,
    ADDR_LESSON,
    ADDR_PITCH,
    ADDR_POS_X,
    ADDR_POS_Y,
    ADDR_ROLL,
    ADDR_SCORE_GLIDER,
    ADDR_SCORE_PLANE,
    ADDR_SCORE_ROCKET,
    ADDR_SCORE_SKY,
    ADDR_SCORE_TOTAL,
    ADDR_TARGET_X,
    ADDR_TARGET_Y,
    ADDR_THROTTLE,
    ADDR_VX,
    ADDR_VY,
    ADDR_VZ,
    ADDR_YAW,
    AIRCRAFT_GLIDER,
    AIRCRAFT_HELICOPTER,
    AIRCRAFT_PLANE,
    AIRCRAFT_ROCKET,
    AIRCRAFT_SKYDIVING,
    OBJ_HG_RING,
    OBJ_RING,
    RB_TARGET_TYPES,
    THERMAL_TYPES,
    read_bcd16,
    read_s16,
    read_timer_sec,
    read_u16,
    scan_objects,
)
from retro_harness.fastcore import make_fast_env
from retro_harness.search import SnesFastFactory, beam_search, chord, race_trials

_ACT_IDLE = chord("-")
_ACT_A = chord("A")
_ACT_B = chord("B")
_ACT_D = chord("D")
_ACT_L = chord("L")
_ACT_R = chord("R")
_ACT_AD = chord("A+D")
_ACT_START = chord("START")

_CHORD_CACHE: dict[str, np.ndarray] = {}


def _act(spec: str) -> np.ndarray:
    row = _CHORD_CACHE.get(spec)
    if row is None:
        row = chord(spec)
        _CHORD_CACHE[spec] = row
    return row


def _wrap_pi(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _cur_track(w: Any, min_spd: float = 250.0) -> float:
    vx, vy = read_s16(w, ADDR_VX), read_s16(w, ADDR_VY)
    if math.hypot(vx, vy) > min_spd:
        return math.atan2(vx, -vy)
    return read_u16(w, ADDR_YAW) * (2.0 * math.pi / 65536.0)


def _step(env: Any, action: np.ndarray, tape: list[np.ndarray] | None) -> None:
    env.em.set_button_mask(action)
    env.em.step()
    if tape is not None:
        tape.append(action)


def _plane_step(
    w: Any,
    aim_x: float,
    aim_y: float,
    target_z: float,
    *,
    target_thr: int,
    max_down: int = -1200,
    max_up: int = 1200,
    max_roll: int = 5500,
    roll_gain: float = 16000.0,
    z_gain: float = 24.0,
    min_pit: int = 0x0600,
    max_pit: int = 0x0C00,
) -> np.ndarray:
    """Cascaded bank-to-turn + vertical-speed + throttle autopilot for Light Plane."""
    x, y, z = read_s16(w, ADDR_POS_X), read_s16(w, ADDR_POS_Y), read_s16(w, ADDR_ALTITUDE)
    vx, vy, vz = read_s16(w, ADDR_VX), read_s16(w, ADDR_VY), read_s16(w, ADDR_VZ)
    roll, pit, thr = read_s16(w, ADDR_ROLL), read_u16(w, ADDR_PITCH), read_u16(w, ADDR_THROTTLE)
    spd = math.hypot(vx, vy)
    des_hdg = math.atan2(aim_x - x, -(aim_y - y))
    cur_hdg = math.atan2(vx, -vy) if spd > 200 else 0.0
    err = _wrap_pi(des_hdg - cur_hdg)
    des_roll = max(-max_roll, min(max_roll, int(err * roll_gain)))
    btns: list[str] = []
    if roll < des_roll - 160:
        btns.append("R")
    elif roll > des_roll + 160:
        btns.append("L")
    dvz = max(max_down, min(max_up, int((target_z - z) * z_gain)))
    if vz > dvz + 80 and pit > min_pit:
        btns.append("U")
    elif vz < dvz - 80 and pit < max_pit:
        btns.append("D")
    if thr < target_thr - 0x20:
        btns.append("A")
    elif thr > target_thr + 0x20:
        btns.append("B")
    return _act("+".join(btns)) if btns else _ACT_IDLE


# ---------------------------------------------------------------------------
# Event controllers (all append pure button rows when tape is provided)
# ---------------------------------------------------------------------------


def play_lesson1_plane(env: Any, tape: list[np.ndarray] | None = None) -> None:
    """Smooth glide-slope landing on Lesson 1 runway (X=652, Y=100..1000)."""
    for f in range(3600):
        w = env.wram
        y, z = read_s16(w, ADDR_POS_Y), read_s16(w, ADDR_ALTITUDE)
        vy, vz = read_s16(w, ADDR_VY), read_s16(w, ADDR_VZ)
        pit, thr = read_u16(w, ADDR_PITCH), read_u16(w, ADDR_THROTTLE)
        if z == 0 and f > 500:
            _step(env, _ACT_B, tape)
            if vy == 0 and f > 1800:
                return
            continue
        tz = max(0.0, (y - 900) * 0.086)
        dvz = max(-700, min(400, int((tz - z) * 20)))
        if z < 20:
            dvz = max(-250, min(0, dvz))
        t_thr = 0x0360 if y < 1400 else 0x0400
        btns: list[str] = []
        if vz > dvz + 80 and pit > 0x0800:
            btns.append("U")
        elif vz < dvz - 80 and pit < 0x0B80:
            btns.append("D")
        if thr < t_thr - 0x20:
            btns.append("A")
        elif thr > t_thr + 0x20:
            btns.append("B")
        _step(env, _act("+".join(btns)) if btns else _ACT_IDLE, tape)


def play_lesson2_plane(env: Any, tape: list[np.ndarray] | None = None) -> None:
    """Fly through the 3 Lesson 2 rings and land on the North-South runway."""
    for _ in range(100):
        _step(env, _ACT_IDLE, tape)
    rings = sorted(
        [(o.x, o.y, o.z) for o in scan_objects(env.wram, types=(OBJ_RING,))],
        key=lambda r: -r[1],
    )
    tx = read_s16(env.wram, ADDR_TARGET_X)
    wps = [(rx, ry, rz - 12, "ring") for (rx, ry, rz) in rings] + [
        (tx, 1400, 45, "align"),
        (tx, 880, 0, "land"),
    ]
    wp_i = 0
    for f in range(4500):
        w = env.wram
        x, y, z = read_s16(w, ADDR_POS_X), read_s16(w, ADDR_POS_Y), read_s16(w, ADDR_ALTITUDE)
        vx, vy = read_s16(w, ADDR_VX), read_s16(w, ADDR_VY)
        if z == 0 and f > 300:
            _step(env, _ACT_B, tape)
            if vx == 0 and vy == 0:
                return
            continue
        while wp_i < len(wps) - 1 and y <= wps[wp_i][1] + 15:
            wp_i += 1
        gx, gy, gz, kind = wps[wp_i]
        if kind == "land":
            aim_x, aim_y = tx, max(100, y - 350)
            tz = max(0.0, (y - 880) * 0.08)
            max_down = -700 if z > 20 else -250
            t_thr = 0x0380
        else:
            aim_x, aim_y, tz = gx, gy, float(gz)
            max_down = -1400
            t_thr = 0x0380 if (kind == "align" and y < 1600) else 0x0580
        act = _plane_step(
            w,
            aim_x,
            aim_y,
            tz,
            target_thr=t_thr,
            max_down=max_down,
            max_up=800,
            max_roll=4500,
            roll_gain=18000.0,
            z_gain=22.0,
            min_pit=0x0680,
            max_pit=0x0BC0,
        )
        _step(env, act, tape)
        if w[ADDR_CRASH_FLAG] != 0:
            return


def play_lesson3_plane(env: Any, tape: list[np.ndarray] | None = None) -> None:
    """Take off, fly the 15-ring island oval via dynamic FIFO queue, and land West."""
    ring_queue: list[tuple[int, int, int]] = []
    seen_rings: set[tuple[int, int, int]] = set()
    q_idx = 0
    airborne = False
    braking = False
    for f in range(12000):
        w = env.wram
        x, y, z = read_s16(w, ADDR_POS_X), read_s16(w, ADDR_POS_Y), read_s16(w, ADDR_ALTITUDE)
        vx, vy = read_s16(w, ADDR_VX), read_s16(w, ADDR_VY)
        spd = math.hypot(vx, vy)
        cur_rings: list[tuple[int, int, int]] = []
        for obj in scan_objects(w, types=(OBJ_RING,)):
            if 0 <= obj.z <= 4000 and abs(obj.x) < 10000 and abs(obj.y) < 10000:
                key = (obj.x, obj.y, obj.z)
                cur_rings.append(key)
                if key not in seen_rings:
                    seen_rings.add(key)
                    ring_queue.append(key)
        if not airborne:
            if z >= 35:
                airborne = True
            else:
                _step(env, _ACT_AD if spd > 3800 else _ACT_A, tape)
                continue
        if braking:
            _step(env, _ACT_B, tape)
            if spd < 20:
                return
            continue
        while q_idx < len(ring_queue):
            rx, ry, rz = ring_queue[q_idx]
            if (rx, ry, rz) not in cur_rings or math.hypot(rx - x, ry - y) < 60:
                q_idx += 1
            else:
                break
        if q_idx < len(ring_queue):
            gx, gy, gz = ring_queue[q_idx]
            act = _plane_step(
                w,
                gx,
                gy,
                float(gz),
                target_thr=0x05E0,
                max_down=-1600,
                max_up=1600,
                z_gain=24.0,
            )
        else:
            if z == 0:
                braking = True
                _step(env, _ACT_B, tape)
                continue
            gz_land = max(0.0, (x - 950) * 0.22)
            act = _plane_step(
                w,
                max(-200, x - 350),
                544,
                gz_land,
                target_thr=0x0350,
                max_down=-1100 if z > 20 else -240,
                max_up=600,
                z_gain=24.0,
            )
        _step(env, act, tape)
        if w[ADDR_CRASH_FLAG] != 0:
            return


def play_lesson4_plane(env: Any, tape: list[np.ndarray] | None = None) -> None:
    """Take off, fly under the arch at (376, 536), and land on runway (448, 512)."""
    wps = (
        (456, -250, 110, "wp", 260),
        (-450, -250, 110, "wp", 260),
        (-450, 1850, 100, "wp", 260),
        (50, 2300, 80, "wp", 240),
        (376, 1550, 45, "line_n", 1550),
        (376, 500, 14, "line_n", 500),
        (376, -250, 110, "wp", 260),
        (1280, -250, 110, "wp", 260),
        (1280, 1900, 110, "wp", 260),
        (950, 2350, 100, "wp", 240),
        (448, 1650, 90, "line_n", 1650),
        (448, 720, 0, "final", 720),
    )
    wp_i = 0
    airborne = False
    braking = False
    for f in range(11500):
        w = env.wram
        x, y, z = read_s16(w, ADDR_POS_X), read_s16(w, ADDR_POS_Y), read_s16(w, ADDR_ALTITUDE)
        vx, vy = read_s16(w, ADDR_VX), read_s16(w, ADDR_VY)
        spd = math.hypot(vx, vy)
        if not airborne:
            if z >= 35:
                airborne = True
            else:
                _step(env, _ACT_AD if spd > 3800 else _ACT_A, tape)
                continue
        if braking:
            _step(env, _ACT_B, tape)
            if spd < 20:
                return
            continue
        gx, gy, gz, kind, param = wps[wp_i]
        if kind == "wp" and math.hypot(gx - x, gy - y) < param:
            wp_i += 1
            gx, gy, gz, kind, param = wps[wp_i]
        elif kind == "line_n" and y <= param:
            wp_i += 1
            gx, gy, gz, kind, param = wps[wp_i]
        if kind == "line_n":
            aim_x, aim_y = float(gx), float(y - 400)
            t_thr = 0x0580 if abs(x - gx) > 80 else 0x0480
            max_down = -800
            tz = float(gz)
        elif kind == "final":
            if z == 0:
                braking = True
                _step(env, _ACT_B, tape)
                continue
            aim_x, aim_y = float(gx), float(y - 400)
            tz = max(0.0, (y - 720) * 0.085)
            t_thr = 0x0360
            max_down = -650 if z > 20 else -220
        else:
            aim_x, aim_y, tz = float(gx), float(gy), float(gz)
            t_thr = 0x0580
            max_down = -1200
        act = _plane_step(
            w,
            aim_x,
            aim_y,
            tz,
            target_thr=t_thr,
            max_down=max_down,
            max_up=1200,
            z_gain=24.0,
        )
        _step(env, act, tape)
        if w[ADDR_CRASH_FLAG] != 0:
            return


def play_skydiving(
    env: Any,
    z_open: int,
    flare_z: int = 14,
    flare_dist: int = 28,
    tape: list[np.ndarray] | None = None,
) -> None:
    """Fall through vertical rings, deploy chute at ``z_open``, and steer to pad."""
    chute = False
    for f in range(5500):
        w = env.wram
        x, y, z = read_s16(w, ADDR_POS_X), read_s16(w, ADDR_POS_Y), read_s16(w, ADDR_ALTITUDE)
        vz = read_s16(w, ADDR_VZ)
        tx, ty = read_s16(w, ADDR_TARGET_X), read_s16(w, ADDR_TARGET_Y)
        dx, dy = tx - x, ty - y
        dist = math.hypot(dx, dy)
        if not chute:
            if z <= z_open:
                act = _ACT_A
                if vz > -4500:
                    chute = True
            else:
                act = _ACT_IDLE
        else:
            des = math.atan2(dx, -dy)
            err = _wrap_pi(des - _cur_track(w, min_spd=400.0))
            if z <= flare_z and dist < flare_dist:
                act = _ACT_D
            elif err > 0.03:
                act = _ACT_R
            elif err < -0.03:
                act = _ACT_L
            else:
                act = _ACT_IDLE
        _step(env, act, tape)
        if z == 0 and f > 300:
            return


def play_rocketbelt(env: Any, tape: list[np.ndarray] | None = None) -> None:
    """2D velocity-servo Rocketbelt autopilot (collects all active targets + bullseye)."""
    tx, ty = read_s16(env.wram, ADDR_TARGET_X), read_s16(env.wram, ADDR_TARGET_Y)
    for f in range(5500):
        w = env.wram
        x, y, z = read_s16(w, ADDR_POS_X), read_s16(w, ADDR_POS_Y), read_s16(w, ADDR_ALTITUDE)
        vx, vy, vz = read_s16(w, ADDR_VX), read_s16(w, ADDR_VY), read_s16(w, ADDR_VZ)
        yaw = read_u16(w, ADDR_YAW) * (2.0 * math.pi / 65536.0)
        tgts = scan_objects(w, types=RB_TARGET_TYPES, active_only=True)
        if tgts:
            nxt = min(tgts, key=lambda o: math.hypot(o.x - x, o.y - y))
            gx, gy, gz = nxt.x, nxt.y, max(50, nxt.z)
            landing = False
        else:
            gx, gy, gz = tx, ty, 0
            landing = True
        dx, dy = gx - x, gy - y
        dist = math.hypot(dx, dy)
        spd = math.hypot(vx, vy)
        max_spd = min(5400.0, dist * 32.0) if landing else 6600.0
        vdx, vdy = ((dx / dist) * max_spd, (dy / dist) * max_spd) if dist > 1e-3 else (0.0, 0.0)
        ax, ay = vdx - vx, vdy - vy
        btns: list[str] = []
        if math.hypot(ax, ay) > 180:
            des_f = math.atan2(ax, -ay)
            err_f = _wrap_pi(des_f - yaw)
            err_b = _wrap_pi(des_f + math.pi - yaw)
            if abs(err_f) <= abs(err_b):
                if err_f > 0.08:
                    btns.append("R")
                elif err_f < -0.08:
                    btns.append("L")
                if abs(err_f) < 0.65:
                    btns.append("U")
            else:
                if err_b > 0.08:
                    btns.append("R")
                elif err_b < -0.08:
                    btns.append("L")
                if abs(err_b) < 0.65:
                    btns.append("D")
        if landing and dist < 14 and spd < 480:
            dvz = -540 if z > 12 else -260
        else:
            tz = max(50, gz) if not landing else max(22, min(55, int(dist * 0.25)))
            dvz = max(-1100, min(1600, (tz - z) * 40))
        if vz < dvz - 150:
            btns.append("A")
        elif vz < dvz + 100:
            btns.append("B")
        _step(env, _act("+".join(btns)) if btns else _ACT_IDLE, tape)
        if landing and z == 0 and f > 300 and spd < 50:
            return


def play_lesson3_glider(
    env: Any,
    orbit_r: int = 360,
    slope: float = 0.20,
    flare_d: int = 85,
    tape: list[np.ndarray] | None = None,
) -> None:
    """Catch thermals past 605 ft, manage glide energy, and flare onto pad (128, 192)."""
    tx, ty = read_s16(env.wram, ADDR_TARGET_X), read_s16(env.wram, ADDR_TARGET_Y)
    max_z = 0
    phase = "climb"
    flared = False
    for f in range(8500):
        w = env.wram
        x, y, z = read_s16(w, ADDR_POS_X), read_s16(w, ADDR_POS_Y), read_s16(w, ADDR_ALTITUDE)
        vx, vy, vz = read_s16(w, ADDR_VX), read_s16(w, ADDR_VY), read_s16(w, ADDR_VZ)
        max_z = max(max_z, z)
        if phase == "climb" and max_z >= 605:
            phase = "shed"
        d_pad = math.hypot(tx - x, ty - y)
        if phase == "shed" and d_pad >= orbit_r * 0.85 and z <= d_pad * 0.26 + 25:
            phase = "final"
        thermals = scan_objects(w, types=THERMAL_TYPES)
        if phase == "climb":
            if thermals:
                th = min(thermals, key=lambda o: math.hypot(o.x - x, o.y - y))
                gx, gy = th.x, th.y
            else:
                gx, gy = 552, 848
        elif phase == "shed":
            gx, gy = tx, ty + orbit_r
        else:
            gx, gy = tx, ty
        dist = math.hypot(gx - x, gy - y)
        des = math.atan2(gx - x, -(gy - y))
        err = _wrap_pi(des - _cur_track(w, min_spd=200.0))
        btns: list[str] = []
        if phase == "climb":
            if err > 0.08:
                btns.append("R")
            elif err < -0.08:
                btns.append("L")
            if vz > 200 or dist < 120:
                btns.append("D")
        elif phase == "shed":
            if dist < 140 and z > d_pad * 0.26 + 25:
                btns = ["R"]
            else:
                if err > 0.06:
                    btns.append("R")
                elif err < -0.06:
                    btns.append("L")
                if z > d_pad * 0.26 + 90 and vz > -1400:
                    btns.append("U")
        else:
            if d_pad < flare_d and z < 35:
                flared = True
            if flared:
                btns = ["A"]
                if err > 0.08:
                    btns.append("R")
                elif err < -0.08:
                    btns.append("L")
            else:
                if err > 0.05:
                    btns.append("R")
                elif err < -0.05:
                    btns.append("L")
                tz = d_pad * slope
                if z > tz + 10 and vz > -1200:
                    btns.append("U")
                elif z < tz - 8 and z > 14:
                    btns.append("D")
        _step(env, _act("+".join(btns)) if btns else _ACT_IDLE, tape)
        if z == 0 and math.hypot(vx, vy) < 100 and f > 300:
            return


def play_lesson4_glider(
    env: Any,
    climb_z: int = 540,
    ay_off: int = 16,
    ax_off: int = 34,
    tape: list[np.ndarray] | None = None,
) -> None:
    """Pass through the 300-ft ring twice via thermal climb and flare onto (640, 608)."""
    tx, ty = read_s16(env.wram, ADDR_TARGET_X), read_s16(env.wram, ADDR_TARGET_Y)
    phase = "ring1"
    for f in range(10500):
        w = env.wram
        rings = scan_objects(w, types=(OBJ_HG_RING,))
        if not rings:
            _step(env, _ACT_IDLE, tape)
            continue
        ring = rings[0]
        x, y, z = read_s16(w, ADDR_POS_X), read_s16(w, ADDR_POS_Y), read_s16(w, ADDR_ALTITUDE)
        vx, vy, vz = read_s16(w, ADDR_VX), read_s16(w, ADDR_VY), read_s16(w, ADDR_VZ)
        if phase == "ring1" and ring.state_hi != 0x0A:
            phase = "climb"
        elif phase == "climb" and z >= climb_z:
            phase = "ring2"
        elif phase == "ring2" and (ring.state_hi & 0x04) == 0:
            phase = "shed"
        ax, ay = tx + ax_off, ty + ay_off
        d_pad = math.hypot(ax - x, ay - y)
        if (
            phase == "shed"
            and math.hypot((tx + 120) - x, (ty - 340) - y) < 110
            and z <= d_pad * 0.220 + 35
        ):
            phase = "final"
        thermals = scan_objects(w, types=THERMAL_TYPES)
        if phase == "ring1":
            gx, gy, gz = ring.x, ring.y, ring.z + 5
        elif phase == "climb":
            if thermals:
                gx, gy, gz = thermals[0].x, thermals[0].y, climb_z + 40
            else:
                gx, gy, gz = 376, 240, climb_z + 40
        elif phase == "ring2":
            gx, gy, gz = ring.x, ring.y, ring.z + int(math.hypot(ring.x - x, ring.y - y) * 0.22)
        elif phase == "shed":
            gx, gy, gz = tx + 120, ty - 340, 100
        else:
            gx, gy, gz = ax, ay, 0
        des = math.atan2(gx - x, -(gy - y))
        err = _wrap_pi(des - _cur_track(w, min_spd=250.0))
        btns: list[str] = []
        if phase == "climb":
            if err > 0.08:
                btns.append("R")
            elif err < -0.08:
                btns.append("L")
            if vz > 200 or math.hypot(gx - x, gy - y) < 120:
                btns.append("D")
        elif phase in ("ring1", "ring2"):
            if err > 0.05:
                btns.append("R")
            elif err < -0.05:
                btns.append("L")
            if z > gz + 10 and vz > -1400:
                btns.append("U")
            elif z < gz - 8:
                btns.append("D")
        elif phase == "shed":
            if math.hypot(gx - x, gy - y) < 110 and z > d_pad * 0.220 + 35:
                btns = ["R"]
            else:
                if err > 0.06:
                    btns.append("R")
                elif err < -0.06:
                    btns.append("L")
        else:
            if d_pad < 96 and z < 36:
                btns = ["A"]
                if err > 0.08:
                    btns.append("R")
                elif err < -0.08:
                    btns.append("L")
            else:
                if err > 0.05:
                    btns.append("R")
                elif err < -0.05:
                    btns.append("L")
                tz = d_pad * 0.220
                if z > tz + 10 and vz > -1200:
                    btns.append("U")
                elif z < tz - 8 and z > 16:
                    btns.append("D")
        _step(env, _act("+".join(btns)) if btns else _ACT_IDLE, tape)
        if z == 0 and math.hypot(vx, vy) < 100 and f > 300:
            return


# ---------------------------------------------------------------------------
# Parallel trial workers (picklable module-level functions for race_trials / beam)
# ---------------------------------------------------------------------------


def _sky_trial_worker(env: Any, job: tuple[int, int, int]) -> tuple[int, tuple[int, int, int]]:
    z_open, flare_z, flare_dist = job
    play_skydiving(env, z_open, flare_z, flare_dist)
    for _ in range(350):
        _step(env, _ACT_IDLE, None)
    return read_bcd16(env.wram, ADDR_SCORE_SKY), job


def _l3_hg_trial_worker(env: Any, job: tuple[int, float, int]) -> tuple[int, tuple[int, float, int]]:
    orbit_r, slope, flare_d = job
    play_lesson3_glider(env, orbit_r, slope, flare_d)
    for _ in range(400):
        _step(env, _ACT_IDLE, None)
    return read_bcd16(env.wram, ADDR_SCORE_GLIDER), job


def _l4_hg_trial_worker(env: Any, job: tuple[int, int, int]) -> tuple[int, tuple[int, int, int]]:
    climb_z, ay_off, ax_off = job
    play_lesson4_glider(env, climb_z, ay_off, ax_off)
    for _ in range(450):
        _step(env, _ACT_IDLE, None)
    return read_bcd16(env.wram, ADDR_SCORE_GLIDER), job


def eval_heli_landing(ram: bytes, frame: int, ctx: Any) -> tuple[float, Any, bool, bool]:
    """Beam-search evaluator for AA-evading Syndicate Base helipad touchdown."""
    tx, ty = ctx
    if ram[ADDR_CRASH_FLAG] != 0:
        return (-1e9, None, False, True)
    x, y, z = read_s16(ram, ADDR_POS_X), read_s16(ram, ADDR_POS_Y), read_s16(ram, ADDR_ALTITUDE)
    vx, vy, vz = read_s16(ram, ADDR_VX), read_s16(ram, ADDR_VY), read_s16(ram, ADDR_VZ)
    dist = math.hypot(tx - x, ty - y)
    spd = math.hypot(vx, vy)
    if z == 0 and dist < 38 and spd < 120 and abs(vz) < 400 and frame > 80:
        return (10000.0 - dist * 10.0 - frame * 0.1, (0, 0, 0), True, False)
    tz = 90.0 if dist > 200 else max(0.0, dist * 0.35)
    z_pen = abs(z - tz) * 1.4
    spd_pen = (spd * 0.03) if dist < 80 else 0.0
    score = -dist * 2.5 - z_pen - spd_pen - (0.05 * abs(vz) if z < 25 else 0.0)
    bucket = (int(x // 6), int(y // 6), int(z // 6), int(vx // 350), int(vy // 350))
    return (score, bucket, False, False)


def play_helicopter_rescue(
    env: Any,
    factory: SnesFastFactory,
    tape: list[np.ndarray],
    *,
    jobs: int = 4,
) -> bool:
    """Take off from carrier, flank East + NE around AA, and beam-land on base."""
    st_start = env.em.get_state()
    tx, ty = read_s16(env.wram, ADDR_TARGET_X), read_s16(env.wram, ADDR_TARGET_Y)
    chords = (
        "U",
        "U+B",
        "U+A",
        "U+L",
        "U+R",
        "U+B+L",
        "U+B+R",
        "U+A+L",
        "U+A+R",
        "B",
        "B+L",
        "B+R",
        "D+B",
        "D",
        "A",
        "-",
    )
    attempts = (
        (220, 100, 420, 16, 16),
        (255, 130, 460, 20, 16),
        (190, 90, 420, 20, 16),
        (285, 145, 480, 24, 12),
    )

    for idx, (takeoff_f, approach_z, beam_rad, width, chunk) in enumerate(attempts):
        env.em.set_state(st_start)
        approach_tape: list[np.ndarray] = []
        wps = (
            (5400, 4000, 260, 250),
            (5400, 1664, 260, 250),
            (tx + 200, ty - 900, approach_z, 180),
            (tx, ty, approach_z, beam_rad),
        )
        wp_i = 0
        crashed = False
        for f in range(9500):
            w = env.wram
            x = read_s16(w, ADDR_POS_X)
            y = read_s16(w, ADDR_POS_Y)
            z = read_s16(w, ADDR_ALTITUDE)
            vz = read_s16(w, ADDR_VZ)
            yaw = read_u16(w, ADDR_YAW) * (2.0 * math.pi / 65536.0)
            if f < takeoff_f:
                _step(env, _ACT_A, approach_tape)
                continue
            gx, gy, gz, rad = wps[wp_i]
            dx, dy = gx - x, gy - y
            dist = math.hypot(dx, dy)
            if dist < rad:
                wp_i += 1
                if wp_i >= len(wps):
                    break
                continue
            dvz = max(-1400, min(1200, (gz - z) * 32))
            des = math.atan2(dx, -dy)
            err = _wrap_pi(des - yaw)
            btns: list[str] = []
            if err > 0.08:
                btns.append("R")
            elif err < -0.08:
                btns.append("L")
            if abs(err) < 0.7:
                btns.append("U")
            if vz < dvz - 120:
                btns.append("A")
            elif vz > dvz + 120:
                btns.append("B")
            _step(env, _act("+".join(btns)) if btns else _ACT_IDLE, approach_tape)
            if w[ADDR_CRASH_FLAG] != 0:
                crashed = True
                break
        if crashed or wp_i < len(wps):
            print(
                f"[campaign] Heli attempt {idx + 1}: approach failed "
                f"(crashed={crashed}, wp={wp_i}/{len(wps)})",
                flush=True,
            )
            continue

        w = env.wram
        st_ne = env.em.get_state()
        print(
            f"[campaign] Heli attempt {idx + 1}: beam start pos="
            f"({read_s16(w, ADDR_POS_X)},{read_s16(w, ADDR_POS_Y)},{read_s16(w, ADDR_ALTITUDE)}) "
            f"width={width} chunk={chunk}",
            flush=True,
        )
        res = beam_search(
            st_ne,
            factory,
            eval_heli_landing,
            chords,
            chunk=chunk,
            width=width,
            max_steps=95,
            jobs=min(4, max(1, jobs)),
            user_ctx=(tx, ty),
            early_check_every=4,
            max_per_bucket=2,
            log_every=10,
        )
        if res.found:
            tape.extend(approach_tape)
            for row in res.actions:
                _step(env, row, tape)
            return True
        print(
            f"[campaign] Heli attempt {idx + 1}: beam failed "
            f"(steps={res.steps_run}, best={res.best_score:.1f}, dt={res.elapsed_s:.1f}s)",
            flush=True,
        )
    return False


# ---------------------------------------------------------------------------
# Menu / lesson transition helpers & full campaign orchestrator
# ---------------------------------------------------------------------------


def _jump_skydiving(env: Any, tape: list[np.ndarray]) -> None:
    for j in range(350):
        _step(env, _ACT_B if j in (10, 11, 12) else _ACT_IDLE, tape)
        if read_s16(env.wram, ADDR_VZ) < 0:
            return


def _wait_next_event_or_milestone(
    env: Any,
    tape: list[np.ndarray],
    *,
    target_lesson: int | None = None,
    want_heli: bool = False,
    max_frames: int = 3600,
) -> str:
    saw_zero = False
    for k in range(max_frames):
        w = env.wram
        _step(env, _ACT_START if (k % 90 in (40, 41, 42)) else _ACT_IDLE, tape)
        if target_lesson is not None and w[ADDR_LESSON] == target_lesson:
            return "lesson"
        if want_heli and w[ADDR_AIRCRAFT] == AIRCRAFT_HELICOPTER:
            return "heli"
        ts = read_timer_sec(w)
        if k > 350 and ts == 0:
            saw_zero = True
        if saw_zero and ts >= 2:
            if w[ADDR_AIRCRAFT] == AIRCRAFT_SKYDIVING:
                _jump_skydiving(env, tape)
            return "event"
    return "timeout"


def _enter_lesson_first_event(env: Any, tape: list[np.ndarray], lesson_idx: int) -> None:
    """Advance from License award -> Lesson intro -> Event 1 active gameplay."""
    saw_zero = False
    for k in range(3600):
        w = env.wram
        _step(env, _ACT_START if (k % 120 in (60, 61, 62)) else _ACT_IDLE, tape)
        if w[ADDR_LESSON] != lesson_idx:
            continue
        ts = read_timer_sec(w)
        if k > 600 and ts == 0:
            saw_zero = True
        if saw_zero and ts >= 2:
            if w[ADDR_AIRCRAFT] == AIRCRAFT_SKYDIVING:
                _jump_skydiving(env, tape)
            return
    raise RuntimeError(f"Timed out entering Lesson {lesson_idx + 1} Event 1")


def _enter_helicopter_active(env: Any, tape: list[np.ndarray]) -> None:
    """Advance from Helicopter Rescue briefing into active carrier gameplay."""
    saw_zero = False
    for k in range(3600):
        w = env.wram
        _step(env, _ACT_START if (k % 120 in (60, 61, 62)) else _ACT_IDLE, tape)
        ts = read_timer_sec(w)
        if k > 400 and ts == 0:
            saw_zero = True
        if saw_zero and ts >= 2 and w[ADDR_AIRCRAFT] == AIRCRAFT_HELICOPTER:
            return
    raise RuntimeError("Timed out entering Helicopter Rescue gameplay")


@dataclass(frozen=True)
class CampaignResult:
    """Result of a complete cold power-on Pilotwings campaign solve."""

    actions: np.ndarray
    lesson_scores: dict[str, dict[str, int]]
    milestones: dict[str, int]
    ending_reached: bool


def solve_campaign(*, rom_path: Path | None = None, jobs: int = 4) -> CampaignResult:
    """Build a Clean cold-power-on controller tape through the full Normal campaign."""
    rom = str((rom_path or (INTEGRATION_DIR / "rom.sfc")).resolve())
    jobs = min(4, max(1, int(jobs)))
    factory = SnesFastFactory(rom, skip_dsp=True)
    env = make_fast_env(rom, skip_dsp=True)
    tape: list[np.ndarray] = []
    lesson_scores: dict[str, dict[str, int]] = {}
    milestones: dict[str, int] = {}

    try:
        env.reset()
        # 0. Cold boot -> Lesson 1 Light Plane airborne
        for fa in boot_to_lesson1_plane_script():
            _step(env, fa.action, tape)
        milestones["lesson1_start"] = len(tape)

        # ================= LESSON 1 (pass >= 120) =================
        play_lesson1_plane(env, tape)
        kind = _wait_next_event_or_milestone(env, tape, target_lesson=1)
        assert kind == "event" and env.wram[ADDR_AIRCRAFT] == AIRCRAFT_SKYDIVING
        l1_plane = read_bcd16(env.wram, ADDR_SCORE_PLANE)
        # Tune L1 Skydiving chute altitude on live state via 4-core race_trials
        l1_sky_trials = [(zo, 12, 35) for zo in (336, 338, 340, 342, 344, 346)]
        res_l1s = race_trials(env.em.get_state(), factory, _sky_trial_worker, l1_sky_trials, jobs=jobs)
        best_l1s_sc, best_l1s_cfg = max(res_l1s, key=lambda r: r[0])
        play_skydiving(env, *best_l1s_cfg, tape=tape)
        kind = _wait_next_event_or_milestone(env, tape, target_lesson=1)
        assert kind == "lesson", f"Failed to pass Lesson 1 (plane={l1_plane}, sky={best_l1s_sc})"
        l1_tot = read_bcd16(env.wram, ADDR_SCORE_TOTAL)
        lesson_scores["lesson1"] = {
            "plane": l1_plane,
            "skydiving": best_l1s_sc,
            "total": l1_tot,
            "pass_threshold": 120,
        }
        milestones["lesson1_cleared_a_license"] = len(tape)
        print(f"[campaign] Lesson 1 cleared: {lesson_scores['lesson1']} @ f={len(tape)}", flush=True)

        # ================= LESSON 2 (pass >= 220) =================
        _enter_lesson_first_event(env, tape, lesson_idx=1)
        milestones["lesson2_start"] = len(tape)
        play_lesson2_plane(env, tape)
        kind = _wait_next_event_or_milestone(env, tape, target_lesson=2)
        assert kind == "event" and env.wram[ADDR_AIRCRAFT] == AIRCRAFT_SKYDIVING
        l2_plane = read_bcd16(env.wram, ADDR_SCORE_PLANE)
        l2_sky_trials = [(zo, 14, 28) for zo in (348, 350, 352, 354)]
        res_l2s = race_trials(env.em.get_state(), factory, _sky_trial_worker, l2_sky_trials, jobs=jobs)
        best_l2s_sc, best_l2s_cfg = max(res_l2s, key=lambda r: r[0])
        play_skydiving(env, *best_l2s_cfg, tape=tape)
        kind = _wait_next_event_or_milestone(env, tape, target_lesson=2)
        assert kind == "event" and env.wram[ADDR_AIRCRAFT] == AIRCRAFT_ROCKET
        play_rocketbelt(env, tape)
        kind = _wait_next_event_or_milestone(env, tape, target_lesson=2)
        assert kind == "lesson", f"Failed to pass Lesson 2 (plane={l2_plane}, sky={best_l2s_sc})"
        l2_rb = read_bcd16(env.wram, ADDR_SCORE_ROCKET)
        l2_tot = read_bcd16(env.wram, ADDR_SCORE_TOTAL)
        lesson_scores["lesson2"] = {
            "plane": l2_plane,
            "skydiving": best_l2s_sc,
            "rocketbelt": l2_rb,
            "total": l2_tot,
            "pass_threshold": 220,
        }
        milestones["lesson2_cleared_b_license"] = len(tape)
        print(f"[campaign] Lesson 2 cleared: {lesson_scores['lesson2']} @ f={len(tape)}", flush=True)

        # ================= LESSON 3 (pass >= 230) =================
        _enter_lesson_first_event(env, tape, lesson_idx=2)
        milestones["lesson3_start"] = len(tape)
        play_lesson3_plane(env, tape)
        kind = _wait_next_event_or_milestone(env, tape, target_lesson=3)
        assert kind == "event" and env.wram[ADDR_AIRCRAFT] == AIRCRAFT_ROCKET
        l3_plane = read_bcd16(env.wram, ADDR_SCORE_PLANE)
        play_rocketbelt(env, tape)
        kind = _wait_next_event_or_milestone(env, tape, target_lesson=3)
        assert kind == "event" and env.wram[ADDR_AIRCRAFT] == AIRCRAFT_GLIDER
        l3_rb = read_bcd16(env.wram, ADDR_SCORE_ROCKET)
        l3_hg_trials = [
            (360, 0.20, 85),
            (360, 0.22, 85),
            (360, 0.20, 75),
            (380, 0.20, 85),
            (360, 0.23, 80),
            (340, 0.21, 85),
            (360, 0.19, 90),
            (380, 0.22, 80),
        ]
        res_l3g = race_trials(env.em.get_state(), factory, _l3_hg_trial_worker, l3_hg_trials, jobs=jobs)
        best_l3g_sc, best_l3g_cfg = max(res_l3g, key=lambda r: r[0])
        play_lesson3_glider(env, *best_l3g_cfg, tape=tape)
        kind = _wait_next_event_or_milestone(env, tape, target_lesson=3)
        assert kind == "lesson", (
            f"Failed to pass Lesson 3 (plane={l3_plane}, rb={l3_rb}, hg={best_l3g_sc})"
        )
        l3_tot = read_bcd16(env.wram, ADDR_SCORE_TOTAL)
        lesson_scores["lesson3"] = {
            "plane": l3_plane,
            "rocketbelt": l3_rb,
            "hang_glider": best_l3g_sc,
            "total": l3_tot,
            "pass_threshold": 230,
        }
        milestones["lesson3_cleared_silver_license"] = len(tape)
        print(f"[campaign] Lesson 3 cleared: {lesson_scores['lesson3']} @ f={len(tape)}", flush=True)

        # ================= LESSON 4 (pass >= 300) =================
        _enter_lesson_first_event(env, tape, lesson_idx=3)
        milestones["lesson4_start"] = len(tape)
        play_lesson4_plane(env, tape)
        kind = _wait_next_event_or_milestone(env, tape, want_heli=True)
        assert kind == "event" and env.wram[ADDR_AIRCRAFT] == AIRCRAFT_SKYDIVING
        l4_plane = read_bcd16(env.wram, ADDR_SCORE_PLANE)
        l4_sky_trials = [
            (449, 14, 24),
            (450, 14, 24),
            (451, 14, 24),
            (452, 14, 24),
            (450, 18, 28),
            (451, 18, 28),
            (451, 10, 20),
            (452, 18, 28),
        ]
        res_l4s = race_trials(env.em.get_state(), factory, _sky_trial_worker, l4_sky_trials, jobs=jobs)
        best_l4s_sc, best_l4s_cfg = max(res_l4s, key=lambda r: r[0])
        play_skydiving(env, *best_l4s_cfg, tape=tape)
        kind = _wait_next_event_or_milestone(env, tape, want_heli=True)
        assert kind == "event" and env.wram[ADDR_AIRCRAFT] == AIRCRAFT_ROCKET
        play_rocketbelt(env, tape)
        kind = _wait_next_event_or_milestone(env, tape, want_heli=True)
        assert kind == "event" and env.wram[ADDR_AIRCRAFT] == AIRCRAFT_GLIDER
        l4_rb = read_bcd16(env.wram, ADDR_SCORE_ROCKET)
        l4_hg_st = env.em.get_state()
        l4_hg_trials = [
            (500, 16, 34),
            (520, 16, 34),
            (520, 22, 34),
            (520, 10, 34),
            (540, 14, 34),
            (540, 18, 34),
            (540, 24, 34),
            (560, 16, 34),
        ]
        res_l4g = race_trials(l4_hg_st, factory, _l4_hg_trial_worker, l4_hg_trials, jobs=jobs)
        best_l4g_sc, best_l4g_cfg = max(res_l4g, key=lambda r: r[0])
        if best_l4g_sc < 80:
            cz0, ay0, ax0 = best_l4g_cfg
            refine = [
                (cz0, ay0 + dy, ax0 + dx)
                for dy in (-8, -4, 0, 4, 8)
                for dx in (-6, 0, 6)
                if (dy, dx) != (0, 0)
            ][:8]
            res_ref = race_trials(l4_hg_st, factory, _l4_hg_trial_worker, refine, jobs=jobs)
            cand_sc, cand_cfg = max(res_ref, key=lambda r: r[0])
            if cand_sc > best_l4g_sc:
                best_l4g_sc, best_l4g_cfg = cand_sc, cand_cfg
        play_lesson4_glider(env, *best_l4g_cfg, tape=tape)
        kind = _wait_next_event_or_milestone(env, tape, want_heli=True)
        assert kind == "heli", (
            f"Failed to pass Lesson 4 (p={l4_plane}, s={best_l4s_sc}, r={l4_rb}, g={best_l4g_sc})"
        )
        l4_tot = read_bcd16(env.wram, ADDR_SCORE_TOTAL)
        lesson_scores["lesson4"] = {
            "plane": l4_plane,
            "skydiving": best_l4s_sc,
            "rocketbelt": l4_rb,
            "hang_glider": best_l4g_sc,
            "total": l4_tot,
            "pass_threshold": 300,
        }
        milestones["lesson4_cleared_heli_unlocked"] = len(tape)
        print(f"[campaign] Lesson 4 cleared: {lesson_scores['lesson4']} @ f={len(tape)}", flush=True)

        # ================= HELICOPTER RESCUE MISSION =================
        _enter_helicopter_active(env, tape)
        milestones["helicopter_start"] = len(tape)
        landed = play_helicopter_rescue(env, factory, tape, jobs=jobs)
        assert landed, "Helicopter rescue beam_search failed to land on Syndicate Base"
        milestones["helicopter_base_landed"] = len(tape)
        print(f"[campaign] Syndicate Base landed! @ f={len(tape)}", flush=True)

        # Watch Rescue Cutscene -> Silver Pilot's Wings award (0x9e == 4) -> EXPERT title!
        silver_wings_frame: int | None = None
        for k in range(3000):
            _step(env, _ACT_B if k < 60 else _ACT_IDLE, tape)
            if silver_wings_frame is None and env.wram[ADDR_LESSON] == 4:
                silver_wings_frame = len(tape)
                milestones["silver_wings_award"] = silver_wings_frame
                print(f"[campaign] Silver Pilot's Wings award @ f={silver_wings_frame}", flush=True)
            if silver_wings_frame is not None and len(tape) - silver_wings_frame >= 300:
                break
        assert silver_wings_frame is not None, "Did not reach Silver Pilot's Wings screen"

        # Press START on Silver Pilot's Wings -> hold on Pilotwings EXPERT title screen!
        for k in range(420):
            _step(env, _ACT_START if k in (20, 21, 22) else _ACT_IDLE, tape)
        milestones["expert_title"] = len(tape)
        print(f"[campaign] Pilotwings EXPERT title reached @ f={len(tape)}", flush=True)

        return CampaignResult(
            actions=np.stack(tape).astype(np.int8, copy=False),
            lesson_scores=lesson_scores,
            milestones=milestones,
            ending_reached=True,
        )
    finally:
        env.close()
