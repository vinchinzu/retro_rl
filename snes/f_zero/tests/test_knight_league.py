from __future__ import annotations

import numpy as np

from f_zero.knight_league import (
    KNIGHT_LEAGUE_PARAMS,
    RACE_NAMES,
    DriverParams,
    PurePursuitDriver,
    TrackGeometry,
    angle8_diff,
    read_track_geometry,
)
from f_zero.ram import (
    ADDR_BOOST_COUNT,
    ADDR_CHECKPOINT,
    ADDR_CKPT_ANGLE_TABLE,
    ADDR_CKPT_X_TABLE,
    ADDR_CKPT_Y_TABLE,
    ADDR_GAMESTATE,
    ADDR_GAMESTATE_SUB,
    ADDR_HEADING,
    ADDR_MAX_CHECKPOINT,
    ADDR_PLAYER_X,
    ADDR_PLAYER_Y,
    ADDR_POWER,
    ADDR_SPEED_RAW,
)
from retro_harness.controls import SNES_A, SNES_B, SNES_L, SNES_LEFT, SNES_R, SNES_RIGHT


def _put_u16(ram: np.ndarray, addr: int, val: int) -> None:
    ram[addr] = val & 0xFF
    ram[addr + 1] = (val >> 8) & 0xFF


def _straight_track(n: int = 16) -> TrackGeometry:
    xs = tuple(1000 + i * 200 for i in range(n))
    ys = tuple(400 for _ in range(n))
    angs = tuple(48 for _ in range(n))
    return TrackGeometry(n_ckpts=n, xs=xs, ys=ys, angs=angs)


def _live_wram(
    *,
    px: int = 1000,
    py: int = 400,
    heading: int = 48,
    speed: int = 4000,
    power: int = 2048,
    boosts: int = 0,
    ckpt: int = 0,
) -> np.ndarray:
    w = np.zeros(0x2000, dtype=np.uint8)
    w[ADDR_GAMESTATE] = 2
    w[ADDR_GAMESTATE_SUB] = 3
    _put_u16(w, ADDR_PLAYER_X, px)
    _put_u16(w, ADDR_PLAYER_Y, py)
    w[ADDR_HEADING] = heading
    _put_u16(w, ADDR_SPEED_RAW, speed)
    _put_u16(w, ADDR_POWER, power & 0xFFFF)
    w[ADDR_BOOST_COUNT] = boosts
    _put_u16(w, ADDR_CHECKPOINT, ckpt)
    return w


def test_angle8_diff_wraps_shortest_arc() -> None:
    assert angle8_diff(48.0, 48.0) == 0.0
    assert angle8_diff(191.0, 0.0) == -1.0
    assert angle8_diff(0.0, 191.0) == 1.0
    assert angle8_diff(60.0, 48.0) == 12.0


def test_read_track_geometry_from_wram() -> None:
    w = np.zeros(0x2000, dtype=np.uint8)
    w[ADDR_MAX_CHECKPOINT] = 2
    for i, (x, y, a) in enumerate(((100, 200, 48), (300, 200, 48), (500, 300, 64))):
        _put_u16(w, ADDR_CKPT_X_TABLE + 2 * i, x)
        _put_u16(w, ADDR_CKPT_Y_TABLE + 2 * i, y)
        w[ADDR_CKPT_ANGLE_TABLE + i] = a
    tr = read_track_geometry(w)
    assert tr.n_ckpts == 3
    assert tr.xs == (100, 300, 500)
    assert tr.ys == (200, 200, 300)
    assert tr.angs == (48, 48, 64)


def test_pure_pursuit_straight_and_boost() -> None:
    tr = _straight_track()
    drv = PurePursuitDriver(tr, DriverParams(look_dist=200.0, dodge_dist=0.0))
    act_no_boost = drv.step_action(_live_wram(boosts=0))
    assert act_no_boost[SNES_B] == 1
    assert act_no_boost[SNES_A] == 0
    assert act_no_boost[SNES_LEFT] == 0 and act_no_boost[SNES_RIGHT] == 0

    act_boost = drv.step_action(_live_wram(boosts=1, speed=4200))
    assert act_boost[SNES_B] == 1
    assert act_boost[SNES_A] == 1


def test_pure_pursuit_steers_and_leans_toward_target() -> None:
    tr = _straight_track()
    drv = PurePursuitDriver(
        tr, DriverParams(look_dist=200.0, lean_thresh=14.0, blast_thresh=40.0, dodge_dist=0.0)
    )
    # Heading 55 is clockwise (right) of East (48) => must steer LEFT
    mild = drv.step_action(_live_wram(heading=55))
    assert mild[SNES_B] == 1 and mild[SNES_LEFT] == 1 and mild[SNES_L] == 0
    # Heading 70 is 22 right of East => sharp LEFT+L
    sharp = drv.step_action(_live_wram(heading=70))
    assert sharp[SNES_B] == 1 and sharp[SNES_LEFT] == 1 and sharp[SNES_L] == 1
    # Heading 26 is 22 left of East => sharp RIGHT+R
    right = drv.step_action(_live_wram(heading=26))
    assert right[SNES_B] == 1 and right[SNES_RIGHT] == 1 and right[SNES_R] == 1


def test_pure_pursuit_dodges_car_directly_ahead() -> None:
    tr = _straight_track()
    drv = PurePursuitDriver(
        tr, DriverParams(look_dist=200.0, dodge_dist=220.0, dodge_width=40.0, dodge_shift=50.0)
    )
    # Place a rival 120px ahead and slightly to the right (+10px in Y since East=+X, right=+Y)
    w = _live_wram(px=1000, py=400, heading=48)
    _put_u16(w, ADDR_PLAYER_X + 2, 1120)
    _put_u16(w, ADDR_PLAYER_Y + 2, 410)
    act = drv.step_action(w)
    # Should steer LEFT (away from rival on right)
    assert act[SNES_B] == 1 and act[SNES_LEFT] == 1


def test_knight_league_params_match_five_races() -> None:
    assert len(RACE_NAMES) == 5
    assert len(KNIGHT_LEAGUE_PARAMS) == 5
