from __future__ import annotations

import numpy as np

from contra.ram import (
    ADDR_BASE3D_BARRIER,
    ADDR_GAME_MODE,
    ADDR_LIVES,
    ADDR_P1_CROUCH,
    ADDR_P1_STATE,
    ADDR_P1_WEAPON,
    ADDR_P1_X,
    ADDR_P1_Y,
    ADDR_SCORE_HI,
    ADDR_SCORE_LO,
    ADDR_SCROLL_HI,
    ADDR_SCROLL_LO,
    ADDR_STAGE,
    ADDR_SUB_MODE,
    is_ending_credits,
    parse_game_state,
)
from retro_harness.ram_state import GameMode


def test_parse_game_state_menu_by_default() -> None:
    ram = np.zeros(0x800, dtype=np.uint8)
    state = parse_game_state(ram, frame=0)
    assert state.mode == GameMode.MENU
    assert state.extras["ram_map_partial"] is False
    assert state.extras["ending_credits"] is False


def test_parse_game_state_active_play_and_spread() -> None:
    ram = np.zeros(0x800, dtype=np.uint8)
    ram[ADDR_GAME_MODE] = 4
    ram[ADDR_STAGE] = 4  # Stage 5 Snow Field
    ram[ADDR_LIVES] = 31
    ram[ADDR_P1_STATE] = 1
    ram[ADDR_P1_WEAPON] = 0x13  # Rapid Spread Gun
    ram[ADDR_P1_CROUCH] = 2
    ram[ADDR_P1_X] = 128
    ram[ADDR_P1_Y] = 100
    ram[ADDR_SCROLL_HI] = 0x09
    ram[ADDR_SCROLL_LO] = 0x8B
    ram[ADDR_BASE3D_BARRIER] = 0
    ram[ADDR_SCORE_LO] = 0xB8
    ram[ADDR_SCORE_HI] = 0x1A  # 6840 * 100 = 684,000

    state = parse_game_state(ram, frame=1000)
    assert state.mode == GameMode.PLAYING
    assert state.stage == 5
    assert state.lives == 31
    assert state.player_x == 128
    assert state.player_y == 100
    assert state.health == 1
    assert state.extras["scroll"] == 0x098B
    assert state.extras["weapon_name"] == "Spread Gun"
    assert state.extras["rapid_fire"] is True
    assert state.extras["crouching"] is True
    assert state.extras["score_points"] == 684000


def test_parse_game_state_ending_credits() -> None:
    ram = np.zeros(0x800, dtype=np.uint8)
    ram[ADDR_STAGE] = 8
    ram[ADDR_GAME_MODE] = 0
    ram[ADDR_SUB_MODE] = 2
    assert is_ending_credits(ram) is True
    state = parse_game_state(ram, frame=58386)
    assert state.mode == GameMode.ENDING
    assert state.extras["ending_credits"] is True
