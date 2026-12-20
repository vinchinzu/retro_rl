from __future__ import annotations

import numpy as np

from retro_harness.ram_state import GameMode
from tmnt_iii.ram import (
    ADDR_BOSS_HP,
    ADDR_BOSS_HP_HI,
    ADDR_BOSS_X,
    ADDR_BOSS_Y,
    ADDR_GAME_MODE,
    ADDR_HEALTH,
    ADDR_LIVES,
    ADDR_PLAYER_X,
    ADDR_PLAYER_Y,
    ADDR_SCENE,
    ADDR_SCORE,
    ADDR_SCORE_LO,
    ADDR_SCROLL_X_HI,
    ADDR_SCROLL_X_LO,
    ENEMY_HP_BASE,
    ENTITY_STATE_BASE,
    ENTITY_X_BASE,
    ENTITY_Y_BASE,
    ENTITY_Z_BASE,
    find_boss,
    is_ending_or_credits,
    is_level1_ready,
    is_player_dying,
    parse_game_state,
    read_boss_hp,
    read_entities,
    read_lives,
    read_player_hp,
    read_score,
    read_scroll_x,
)


def test_parse_game_state_menu_by_default() -> None:
    ram = np.zeros(0x800, dtype=np.uint8)
    state = parse_game_state(ram, frame=0)
    assert state.mode == GameMode.MENU
    assert state.extras["ram_map_partial"] is False
    assert is_level1_ready(ram) is False


def test_player_hp_free_special_and_death_underflow() -> None:
    ram = np.zeros(0x800, dtype=np.uint8)
    ram[ADDR_LIVES] = 3
    ram[ADDR_HEALTH] = 127
    assert read_player_hp(ram) == 128
    assert is_player_dying(ram) is False

    # Final visible bar (0x04F1 == 0) is still ALIVE (0-cost free special!)
    ram[ADDR_HEALTH] = 0
    assert read_player_hp(ram) == 1
    assert is_player_dying(ram) is False

    # Surviving a pitfall leaves bit 6 (0x40) set on 0x006A while alive
    ram[ADDR_LIVES] = 0x45
    ram[ADDR_HEALTH] = 57
    assert read_lives(ram) == 5
    assert is_player_dying(ram) is False
    assert read_player_hp(ram) == 58

    # True death underflows 0x04F1 >= 128
    ram[ADDR_HEALTH] = 250
    assert is_player_dying(ram) is True
    assert read_player_hp(ram) == 0


def test_boss_hp_single_and_multibar_and_entities() -> None:
    ram = np.zeros(0x800, dtype=np.uint8)
    ram[ADDR_GAME_MODE] = 14
    ram[ADDR_SCENE] = 0
    ram[ADDR_BOSS_HP] = 10
    ram[ADDR_BOSS_HP_HI] = 3  # ignored on single-bar bosses (scene != 9, 13, 14)
    ram[ADDR_BOSS_X] = 120
    ram[ADDR_BOSS_Y] = 150
    assert read_boss_hp(ram) == 10
    assert find_boss(ram, min_hp=1) is not None
    assert find_boss(ram, min_hp=24) is None

    # Super Shredder (scene 14, 448 HP = 256 + 192 with hi=2, lo=192)
    ram[ADDR_SCENE] = 14
    ram[ADDR_BOSS_HP_HI] = 2
    ram[ADDR_BOSS_HP] = 192
    assert read_boss_hp(ram) == 448

    # Hover-disc Foot Soldier (slot 7 -> idx 8) and Mouser (slot 5 -> idx 6)
    ram[ADDR_SCENE] = 8
    ram[ADDR_BOSS_HP] = 0
    ram[ADDR_BOSS_HP_HI] = 0
    ram[ENEMY_HP_BASE + 7] = 0
    ram[ENTITY_STATE_BASE + 8] = 116
    ram[ENTITY_X_BASE + 8] = 180
    ram[ENTITY_Y_BASE + 8] = 140
    ram[ENTITY_Z_BASE + 8] = 21

    ram[ENEMY_HP_BASE + 5] = 0
    ram[ENTITY_STATE_BASE + 6] = 202
    ram[ENTITY_X_BASE + 6] = 100
    ram[ENTITY_Y_BASE + 6] = 135
    ents = read_entities(ram)
    slots = {e.slot for e in ents}
    assert {5, 7}.issubset(slots)


def test_scroll_score_and_ending_predicate() -> None:
    ram = np.zeros(0x800, dtype=np.uint8)
    ram[ADDR_GAME_MODE] = 14
    ram[ADDR_LIVES] = 9
    ram[ADDR_HEALTH] = 127
    ram[ADDR_PLAYER_X] = 128
    ram[ADDR_PLAYER_Y] = 160
    ram[ADDR_SCROLL_X_HI] = 0x05
    ram[ADDR_SCROLL_X_LO] = 0x10
    ram[ADDR_SCORE] = 0x12
    ram[ADDR_SCORE_LO] = 0x34
    assert read_scroll_x(ram) == 0x0510
    assert read_score(ram) == 0x1234
    st = parse_game_state(ram, frame=100)
    assert st.mode == GameMode.PLAYING
    assert st.player_x == 128 and st.player_y == 160
    assert is_ending_or_credits(ram) is False

    # Final credits / THE END state
    ram[ADDR_SCENE] = 14
    ram[ADDR_GAME_MODE] = 18
    ram[ADDR_BOSS_HP] = 0
    assert is_ending_or_credits(ram) is True
