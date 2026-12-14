from __future__ import annotations

import numpy as np

from joe_and_mac.ram import (
    ADDR_ACTOR_STATE,
    ADDR_BOSS_HP,
    ADDR_GAMEPLAY_ACTIVE,
    ADDR_HORIZONTAL_PROGRESS,
    ADDR_HP,
    ADDR_LIVES,
    ADDR_PLAYER_X,
    ADDR_PLAYER_Y,
    MODE_CONTINUE,
    MODE_ENDING_CREDITS,
    parse_game_state,
)
from retro_harness.ram_state import GameMode


def _put_u16(ram: np.ndarray, address: int, value: int) -> None:
    ram[address] = value & 0xFF
    ram[address + 1] = value >> 8


def test_parse_active_stage1_state() -> None:
    ram = np.zeros(0x1000, dtype=np.uint8)
    ram[ADDR_GAMEPLAY_ACTIVE] = 1
    ram[ADDR_ACTOR_STATE] = 4
    _put_u16(ram, ADDR_HORIZONTAL_PROGRESS, 204)

    state = parse_game_state(ram, frame=17)

    assert state.mode is GameMode.PLAYING
    assert state.player_x == 204
    assert state.extras["actor_state"] == 4


def test_map_is_not_active_gameplay() -> None:
    ram = np.zeros(0x1000, dtype=np.uint8)

    assert parse_game_state(ram).mode is GameMode.MENU


def test_parse_final_boss_and_ending_modes() -> None:
    ram = np.zeros(0x1200, dtype=np.uint8)
    ram[ADDR_GAMEPLAY_ACTIVE] = 12
    _put_u16(ram, ADDR_PLAYER_X, 2944)
    _put_u16(ram, ADDR_PLAYER_Y, 207)
    ram[ADDR_HP] = 15
    ram[ADDR_LIVES] = 1
    ram[ADDR_BOSS_HP] = 80

    s = parse_game_state(ram, frame=100)
    assert s.mode is GameMode.PLAYING
    assert s.stage == 12
    assert s.player_x == 2944
    assert s.player_y == 207
    assert s.health == 15
    assert s.lives == 1
    assert s.extras["boss_hp"] == 80

    ram[ADDR_GAMEPLAY_ACTIVE] = MODE_ENDING_CREDITS
    assert parse_game_state(ram).mode is GameMode.ENDING

    ram[ADDR_GAMEPLAY_ACTIVE] = MODE_CONTINUE
    assert parse_game_state(ram).mode is GameMode.CONTINUE
