from __future__ import annotations

import numpy as np

from pilotwings.ram import (
    ADDR_AIRCRAFT,
    ADDR_ALTITUDE,
    ADDR_HEADING_RAW,
    ADDR_LESSON,
    ADDR_PITCH_CONTROL,
    ADDR_SCORE_PLANE,
    ADDR_SCORE_TOTAL,
    ADDR_TIMER_M1,
    ADDR_TIMER_S1,
    ADDR_TIMER_S10,
    AIRCRAFT_HELICOPTER,
    OBJ_POOL_START,
    OBJ_RB_ORB_A,
    OBJ_RING,
    OBJ_STRIDE,
    parse_game_state,
    read_bcd16,
    read_s16,
    read_timer_sec,
    scan_objects,
)
from retro_harness.ram_state import GameMode


def _put_u16(ram: np.ndarray, address: int, value: int) -> None:
    ram[address] = value & 0xFF
    ram[address + 1] = (value >> 8) & 0xFF


def test_parse_active_lesson1_flight() -> None:
    ram = np.zeros(0x2000, dtype=np.uint8)
    _put_u16(ram, ADDR_ALTITUDE, 299)
    _put_u16(ram, ADDR_HEADING_RAW, 652)
    ram[ADDR_PITCH_CONTROL] = 10
    ram[ADDR_LESSON] = 0
    ram[ADDR_AIRCRAFT] = 0

    state = parse_game_state(ram, frame=12)

    assert state.mode is GameMode.PLAYING
    assert state.player_x == 652
    assert state.player_y == 299
    assert state.extras["pitch_control"] == 10
    assert state.extras["heading_raw"] == 652


def test_zero_altitude_is_not_active_flight() -> None:
    ram = np.zeros(0x1000, dtype=np.uint8)

    assert parse_game_state(ram).mode is GameMode.MENU


def test_bcd16_and_signed_and_timer_decoders() -> None:
    ram = np.zeros(0x2000, dtype=np.uint8)
    _put_u16(ram, 0x004A, (-6209) & 0xFFFF)
    assert read_s16(ram, 0x004A) == -6209

    ram[ADDR_SCORE_TOTAL] = 0x24
    ram[ADDR_SCORE_TOTAL + 1] = 0x03
    assert read_bcd16(ram, ADDR_SCORE_TOTAL) == 324

    ram[ADDR_SCORE_PLANE] = 0xFF
    ram[ADDR_SCORE_PLANE + 1] = 0xFF
    assert read_bcd16(ram, ADDR_SCORE_PLANE) == -1

    ram[ADDR_TIMER_M1] = 2
    ram[ADDR_TIMER_S10] = 3
    ram[ADDR_TIMER_S1] = 4
    assert read_timer_sec(ram) == 154


def test_scan_objects_filters_type_and_active_flag() -> None:
    ram = np.zeros(0x2000, dtype=np.uint8)
    # Slot 0: active ring
    s0 = OBJ_POOL_START
    _put_u16(ram, s0 + 4, OBJ_RING)
    ram[s0 + 9] = 0x06
    _put_u16(ram, s0 + 12, 280)
    _put_u16(ram, s0 + 14, 907)
    _put_u16(ram, s0 + 16, 3000)

    # Slot 1: collected orb (bit 0x04 cleared)
    s1 = OBJ_POOL_START + OBJ_STRIDE
    _put_u16(ram, s1 + 4, OBJ_RB_ORB_A)
    ram[s1 + 9] = 0x02
    _put_u16(ram, s1 + 12, 480)
    _put_u16(ram, s1 + 14, 320)
    _put_u16(ram, s1 + 16, 50)

    all_objs = scan_objects(ram)
    assert len(all_objs) == 2
    active = scan_objects(ram, types=(OBJ_RING, OBJ_RB_ORB_A), active_only=True)
    assert len(active) == 1
    assert (active[0].x, active[0].y, active[0].z) == (280, 907, 3000)

    ram[ADDR_LESSON] = 4
    ram[ADDR_AIRCRAFT] = AIRCRAFT_HELICOPTER
    st = parse_game_state(ram)
    assert st.stage == 5
    assert st.extras["aircraft"] == AIRCRAFT_HELICOPTER
