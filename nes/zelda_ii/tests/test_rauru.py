from __future__ import annotations

import numpy as np

from retro_harness.nes import nes_action, nes_idle_action
from zelda_ii.ram import (
    ADDR_AREA,
    ADDR_DIALOGUE,
    ADDR_ENGINE_MODE,
    ADDR_HEALTH,
    ADDR_LIFE,
    ADDR_OW_X,
    ADDR_OW_Y,
    ADDR_PAGE,
    ADDR_PLAYER_X,
    ADDR_PLAYER_Y,
    ADDR_SPELL_SHIELD,
    ADDR_WORLD,
    AREA_RAURU_EAST,
    AREA_RAURU_SHIELD_BASEMENT,
    AREA_RAURU_SHIELD_HOUSE,
    AREA_RAURU_WEST,
    MODE_OVERWORLD,
    MODE_SIDESCROLL,
    WORLD_WEST_TOWNS,
)
from zelda_ii.rauru import (
    DIALOGUE_READ_FRAMES,
    DOOR_OPEN_WAIT_FRAMES,
    RauruShieldPolicy,
    eval_rauru_shield,
)


def _ram(bytes_at: dict[int, int]) -> np.ndarray:
    ram = np.zeros(0x800, dtype=np.uint8)
    ram[ADDR_HEALTH] = 127
    ram[ADDR_LIFE] = 127
    for k, v in bytes_at.items():
        ram[k] = v
    return ram


def test_overworld_follows_road_east_then_north() -> None:
    pol = RauruShieldPolicy()
    t1 = pol.tick(_ram({ADDR_ENGINE_MODE: MODE_OVERWORLD, ADDR_OW_X: 23, ADDR_OW_Y: 52}))
    assert t1.reason == "ow_east"
    assert list(t1.action) == list(nes_action("RIGHT"))

    t2 = pol.tick(_ram({ADDR_ENGINE_MODE: MODE_OVERWORLD, ADDR_OW_X: 35, ADDR_OW_Y: 52}))
    assert t2.reason == "ow_north"
    assert list(t2.action) == list(nes_action("UP"))


def test_rauru_east_walks_left_to_west_screen() -> None:
    pol = RauruShieldPolicy()
    t = pol.tick(
        _ram(
            {
                ADDR_ENGINE_MODE: MODE_SIDESCROLL,
                ADDR_WORLD: WORLD_WEST_TOWNS,
                ADDR_AREA: AREA_RAURU_EAST,
                ADDR_PAGE: 3,
                ADDR_PLAYER_X: 200,
                ADDR_PLAYER_Y: 176,
            }
        )
    )
    assert t.reason == "rauru_east_left"
    assert list(t.action) == list(nes_action("LEFT"))


def test_rauru_west_dialogue_and_door_entry() -> None:
    pol = RauruShieldPolicy()
    ram_dlg = _ram(
        {
            ADDR_ENGINE_MODE: MODE_SIDESCROLL,
            ADDR_WORLD: WORLD_WEST_TOWNS,
            ADDR_AREA: AREA_RAURU_WEST,
            ADDR_PAGE: 2,
            ADDR_PLAYER_X: 24,
            ADDR_PLAYER_Y: 176,
            ADDR_DIALOGUE: 2,
        }
    )
    # Wait through dialogue read window then dismiss with B
    dismissed = False
    for _ in range(DIALOGUE_READ_FRAMES + 20):
        tick = pol.tick(ram_dlg)
        if tick.reason == "dismiss_invite":
            assert list(tick.action) == list(nes_action("B"))
            dismissed = True
            break
    assert dismissed and pol.invited

    # After invite, wait for door open then press UP
    ram_door = ram_dlg.copy()
    ram_door[ADDR_DIALOGUE] = 0
    entered = False
    for _ in range(DOOR_OPEN_WAIT_FRAMES + 5):
        tick = pol.tick(ram_door)
        if tick.reason == "enter_shield_house":
            assert list(tick.action) == list(nes_action("UP"))
            entered = True
            break
    assert entered


def test_shield_house_walks_right_and_eval_detects_done() -> None:
    pol = RauruShieldPolicy()
    ram_in = _ram(
        {
            ADDR_ENGINE_MODE: MODE_SIDESCROLL,
            ADDR_WORLD: WORLD_WEST_TOWNS,
            ADDR_AREA: AREA_RAURU_SHIELD_HOUSE,
            ADDR_PAGE: 0,
            ADDR_PLAYER_X: 20,
            ADDR_PLAYER_Y: 176,
        }
    )
    assert pol.tick(ram_in).reason == "walk_to_wise_man"
    score, done, dead = eval_rauru_shield(ram_in.tobytes(), 100, pol)
    assert not done and not dead and score > 300.0

    ram_done = _ram(
        {
            ADDR_ENGINE_MODE: MODE_SIDESCROLL,
            ADDR_WORLD: WORLD_WEST_TOWNS,
            ADDR_AREA: AREA_RAURU_SHIELD_BASEMENT,
            ADDR_PAGE: 1,
            ADDR_PLAYER_X: 154,
            ADDR_PLAYER_Y: 176,
            ADDR_SPELL_SHIELD: 1,
        }
    )
    assert pol.tick(ram_done).reason == "clear_hold"
    assert list(pol.tick(ram_done).action) == list(nes_idle_action())
    score_done, is_done, is_dead = eval_rauru_shield(ram_done.tobytes(), 200, pol)
    assert is_done is True and is_dead is False and score_done == 1000.0
