from __future__ import annotations

import numpy as np

from tmnt_i.ram import (
    ADDR_ACTIVE_TURTLE,
    ADDR_AREA,
    ADDR_BOSS_HP,
    ADDR_DAM_BOMBS,
    ADDR_END_CC,
    ADDR_END_CD,
    ADDR_END_D1,
    ADDR_GAMEOVER,
    ADDR_HEALTH_BASE,
    ADDR_ROOM,
    dam_bombs_defused,
    is_ending_or_credits,
    is_level1_ready,
    parse_game_state,
)


def test_parse_game_state_menu_by_default() -> None:
    ram = np.zeros(0x800, dtype=np.uint8)
    state = parse_game_state(ram, frame=0)
    assert state.extras["ram_map_partial"] is False
    assert is_level1_ready(ram) is False
    assert is_ending_or_credits(ram) is False


def test_parse_game_state_active_and_ending() -> None:
    ram = np.zeros(0x800, dtype=np.uint8)
    ram[ADDR_AREA] = 5
    ram[ADDR_ROOM] = 20
    ram[ADDR_ACTIVE_TURTLE] = 3
    ram[ADDR_HEALTH_BASE + 3] = 80
    ram[ADDR_DAM_BOMBS] = 0xFF
    ram[ADDR_GAMEOVER] = 0
    ram[ADDR_BOSS_HP] = 0
    ram[ADDR_END_CC] = 3
    ram[ADDR_END_CD] = 1
    ram[ADDR_END_D1] = 3
    assert dam_bombs_defused(ram) == 8
    assert is_ending_or_credits(ram) is True
    state = parse_game_state(ram, frame=100)
    assert state.stage == 6
    assert state.health == 80
    assert state.extras["ending"] is True
