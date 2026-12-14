from __future__ import annotations

import numpy as np

from castlevania.ram import (
    ADDR_BOSS_HP,
    ADDR_GAME_MODE,
    ADDR_HEALTH,
    ADDR_HEALTH_HUD,
    ADDR_HEARTS,
    ADDR_LIVES,
    ADDR_MULTISHOT,
    ADDR_ON_STAIRS,
    ADDR_PLAYER_X_HI,
    ADDR_PLAYER_X_LO,
    ADDR_PLAYER_Y,
    ADDR_SCORE_HI,
    ADDR_SCORE_LO,
    ADDR_SCORE_MID,
    ADDR_STAGE,
    ADDR_SUB_MODE,
    ADDR_SUBROOM,
    ADDR_SUBWEAPON,
    ADDR_TIMER_HI,
    ADDR_TIMER_LO,
    ADDR_WHIP_LEVEL,
    SUB_HOLY_WATER,
    is_playable,
    parse_game_state,
    read_score,
    read_timer,
    read_world_x,
)
from retro_harness.ram_state import GameMode


def test_parse_game_state_menu_by_default() -> None:
    ram = np.zeros(0x800, dtype=np.uint8)
    state = parse_game_state(ram, frame=0)
    assert state.mode == GameMode.MENU
    assert state.extras["playable"] is False
    assert state.extras["level1_ready"] is False


def test_parse_game_state_active_play_and_helpers() -> None:
    ram = np.zeros(0x800, dtype=np.uint8)
    ram[ADDR_GAME_MODE] = 0x05
    ram[ADDR_SUB_MODE] = 0x06
    ram[ADDR_STAGE] = 18
    ram[ADDR_SUBROOM] = 1
    ram[ADDR_PLAYER_X_HI] = 0x01
    ram[ADDR_PLAYER_X_LO] = 0x47
    ram[ADDR_PLAYER_Y] = 176
    ram[ADDR_HEALTH_HUD] = 64
    ram[ADDR_HEALTH] = 64
    ram[ADDR_LIVES] = 6
    ram[ADDR_WHIP_LEVEL] = 2
    ram[ADDR_HEARTS] = 15
    ram[ADDR_SUBWEAPON] = SUB_HOLY_WATER
    ram[ADDR_MULTISHOT] = 2
    ram[ADDR_BOSS_HP] = 48
    ram[ADDR_ON_STAIRS] = 0x80
    ram[ADDR_TIMER_HI] = 0x05
    ram[ADDR_TIMER_LO] = 0x47
    ram[ADDR_SCORE_HI] = 0x08
    ram[ADDR_SCORE_MID] = 0x07
    ram[ADDR_SCORE_LO] = 0x00

    assert is_playable(ram) is True
    assert read_world_x(ram) == 0x147
    assert read_timer(ram) == 547
    assert read_score(ram) == 80700

    state = parse_game_state(ram, frame=1234)
    assert state.mode == GameMode.PLAYING
    assert state.stage == 18
    assert state.room == 1
    assert state.player_x == 0x147
    assert state.player_y == 176
    assert state.health == 64
    assert state.lives == 6
    assert state.extras["whip_level"] == 2
    assert state.extras["hearts"] == 15
    assert state.extras["subweapon"] == SUB_HOLY_WATER
    assert state.extras["multishot"] == 2
    assert state.extras["boss_hp"] == 48
    assert state.extras["on_stairs"] is True
    assert state.extras["timer"] == 547
    assert state.extras["score"] == 80700
