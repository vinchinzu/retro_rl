from __future__ import annotations

import numpy as np

from retro_harness.ram_state import GameMode
from zelda_ii.ram import (
    ADDR_AREA,
    ADDR_ATTACK_LVL,
    ADDR_COLLISION,
    ADDR_CRYSTALS,
    ADDR_DIALOGUE,
    ADDR_ENGINE_MODE,
    ADDR_ENTITY_HP_BASE,
    ADDR_ENTITY_PAGE_BASE,
    ADDR_ENTITY_TYPE_BASE,
    ADDR_ENTITY_X_BASE,
    ADDR_ENTITY_Y_BASE,
    ADDR_FACING,
    ADDR_HEALTH,
    ADDR_HEART_CONTAINERS,
    ADDR_HSPEED,
    ADDR_ITEM_CANDLE,
    ADDR_JUMP_STATE,
    ADDR_LIFE,
    ADDR_LIFE_LVL,
    ADDR_MAGIC_CONTAINERS,
    ADDR_MAGIC_LVL,
    ADDR_OW_X,
    ADDR_OW_Y,
    ADDR_PAGE,
    ADDR_PLAYER_X,
    ADDR_PLAYER_Y,
    ADDR_SPELL_SHIELD,
    ADDR_VSPEED,
    ADDR_WORLD,
    AREA_RAURU_SHIELD_BASEMENT,
    MODE_DOOR_ENTER,
    MODE_OVERWORLD,
    MODE_ROOM_LOAD,
    MODE_SIDESCROLL,
    WORLD_WEST_TOWNS,
    has_shield_spell,
    is_dead,
    is_in_rauru,
    is_level1_ready,
    is_overworld,
    is_side_scroll,
    palace_exit_success,
    parse_game_state,
    read_entities,
    read_snapshot,
)


def _ram(bytes_at: dict[int, int]) -> np.ndarray:
    ram = np.zeros(0x800, dtype=np.uint8)
    for addr, value in bytes_at.items():
        ram[addr] = value
    return ram


def test_parse_game_state_menu_by_default() -> None:
    ram = np.zeros(0x800, dtype=np.uint8)
    state = parse_game_state(ram, frame=0)
    assert state.extras["ram_map_partial"] is False
    assert state.mode == GameMode.MENU
    assert state.extras["level1_ready"] is False
    assert palace_exit_success(ram) is False
    assert is_dead(ram) is False


def test_side_scroll_snapshot_kinematics_and_ready() -> None:
    ram = _ram(
        {
            ADDR_LIFE: 127,
            ADDR_HEALTH: 127,
            ADDR_ENGINE_MODE: MODE_SIDESCROLL,
            ADDR_PAGE: 1,
            ADDR_PLAYER_X: 159,
            ADDR_PLAYER_Y: 176,
            ADDR_FACING: 2,
            ADDR_HSPEED: 245,  # -11 signed
            ADDR_VSPEED: 254,  # -2 signed
            ADDR_COLLISION: 4,
            ADDR_JUMP_STATE: 0,
            ADDR_ATTACK_LVL: 1,
            ADDR_MAGIC_LVL: 1,
            ADDR_LIFE_LVL: 1,
            ADDR_MAGIC_CONTAINERS: 4,
            ADDR_HEART_CONTAINERS: 4,
            ADDR_CRYSTALS: 6,
        }
    )
    assert is_level1_ready(ram, obs_mean=90.0)
    assert is_side_scroll(ram)
    assert is_overworld(ram) is False
    snap = read_snapshot(ram)
    assert snap.player_x == 159
    assert snap.world_x == 256 + 159
    assert snap.facing == 2
    assert snap.hspeed == -11
    assert snap.vspeed == -2
    assert snap.grounded is True
    assert snap.crystals_remaining == 6
    state = parse_game_state(ram, frame=10, obs_mean=90.0)
    assert state.mode == GameMode.PLAYING
    assert state.player_x == 256 + 159
    assert state.health == 127
    assert state.extras["palace_exit"] is False


def test_overworld_is_palace_exit_stop() -> None:
    ram = _ram(
        {
            ADDR_LIFE: 127,
            ADDR_HEALTH: 127,
            ADDR_ENGINE_MODE: MODE_OVERWORLD,
            ADDR_OW_X: 23,
            ADDR_OW_Y: 52,
        }
    )
    assert palace_exit_success(ram)
    assert is_overworld(ram)
    state = parse_game_state(ram, frame=331, obs_mean=110.0)
    assert state.mode == GameMode.PLAYING
    assert state.player_x == 23
    assert state.player_y == 52
    assert state.extras["palace_exit"] is True


def test_town_dialogue_spells_items_and_entities() -> None:
    ram = _ram(
        {
            ADDR_LIFE: 127,
            ADDR_HEALTH: 127,
            ADDR_ENGINE_MODE: MODE_SIDESCROLL,
            ADDR_WORLD: WORLD_WEST_TOWNS,
            ADDR_AREA: AREA_RAURU_SHIELD_BASEMENT,
            ADDR_PAGE: 1,
            ADDR_PLAYER_X: 154,
            ADDR_PLAYER_Y: 176,
            ADDR_DIALOGUE: 2,
            ADDR_SPELL_SHIELD: 1,
            ADDR_ITEM_CANDLE: 1,
            ADDR_ENTITY_TYPE_BASE + 3: 20,
            ADDR_ENTITY_PAGE_BASE + 3: 2,
            ADDR_ENTITY_X_BASE + 3: 32,
            ADDR_ENTITY_Y_BASE + 3: 176,
            ADDR_ENTITY_HP_BASE + 3: 5,
        }
    )
    snap = read_snapshot(ram)
    assert snap.in_town is True
    assert snap.in_dialogue is True
    assert snap.has_shield is True
    assert has_shield_spell(ram) is True
    assert is_in_rauru(ram) is True
    assert snap.items_mask == 0x01
    ents = read_entities(ram)
    assert len(ents) == 1
    assert ents[0].slot == 3
    assert ents[0].entity_type == 20
    assert ents[0].world_x == 2 * 256 + 32
    assert ents[0].hp == 5
    state = parse_game_state(ram, frame=656)
    assert state.room == AREA_RAURU_SHIELD_BASEMENT
    assert len(state.enemies) == 1
    assert state.enemies[0].x == 2 * 256 + 32


def test_transitions_and_death_require_play_mode() -> None:
    for mode in (MODE_ROOM_LOAD, MODE_DOOR_ENTER):
        tr = _ram({ADDR_HEALTH: 127, ADDR_LIFE: 127, ADDR_ENGINE_MODE: mode})
        assert read_snapshot(tr).in_transition is True
        assert parse_game_state(tr).mode == GameMode.CUTSCENE

    ram = _ram({ADDR_HEALTH: 0, ADDR_LIFE: 127, ADDR_ENGINE_MODE: MODE_SIDESCROLL})
    assert is_dead(ram)
    state = parse_game_state(ram, frame=1)
    assert state.player_dead is True
    assert state.mode == GameMode.GAME_OVER
    menu = _ram({ADDR_HEALTH: 0, ADDR_LIFE: 0, ADDR_ENGINE_MODE: 0})
    assert is_dead(menu) is False
