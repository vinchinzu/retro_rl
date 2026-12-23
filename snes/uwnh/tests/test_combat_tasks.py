"""Unit tests for UWNH personal duel card picking and tactical naval battle control."""

from __future__ import annotations

import numpy as np

from retro_harness.controls import SNES_A, SNES_DOWN, SNES_RIGHT
from retro_harness.protocol import TaskStatus, WorldState
from uwnh.combat_tasks import NavalBattleTask, pick_duel_card
from uwnh.naval_grid import (
    BATTLE_ACTIVE,
    BATTLE_ACTIVE_ADDR,
    CELL_ENEMY_SHIP,
    CELL_LAND,
    CELL_OWN_SHIP,
    ENEMY_ATTACKER_ADDR,
    ENEMY_CREW_ADDR,
    ENEMY_CREW_STRIDE,
    ENEMY_FLAGSHIP_ADDR,
    GRID_ADDR,
    OWN_FLAGSHIP_ADDR,
    SHIP_RECORD_SIZE,
    at_edge,
    distance,
    neighbor,
    plan_approach,
    plan_escape,
    read_battle_map,
)
from uwnh.uwnh_state import DuelState


def _make_ram(
    *,
    port_rom_index: int = 255,
    game_mode: int = 0x40,
    menu_indicator: int = 0x0F,
    menu_depth: int = 0x01,
    port_id: int = 0xC8,
    cursor_row: int = 0,
    cursor_col: int = 0,
    world_x: int = 334,
    world_y: int = 354,
    sea_input_dir: int = 0,
) -> np.ndarray:
    ram = np.zeros(0x14000, dtype=np.uint8)
    ram[0x6016] = port_rom_index
    ram[0x0030] = game_mode
    ram[0x0052] = menu_indicator
    ram[0x0054] = menu_depth
    ram[0x0120] = port_id
    ram[0xE237] = cursor_row
    ram[0xE235] = cursor_col
    ram[0xE233] = cursor_row * 2 + cursor_col
    ram[0x81BB] = world_x & 0xFF
    ram[0x81BC] = (world_x >> 8) & 0xFF
    ram[0x81BD] = world_y & 0xFF
    ram[0x81BE] = (world_y >> 8) & 0xFF
    ram[0x81D5] = sea_input_dir
    return ram


def _ws(ram: np.ndarray, frame: int = 1) -> WorldState:
    return WorldState(frame=frame, ram=ram, info={}, obs=None)


def test_pick_duel_card_weighs_type_over_power() -> None:
    def pick(*, defend: bool, mine, enemy) -> int:
        return pick_duel_card(
            DuelState(
                player_hp=100,
                enemy_hp=100,
                cursor=0,
                is_defense_turn=defend,
                player_types=tuple(t for t, _ in mine),
                player_powers=tuple(p for _, p in mine),
                enemy_types=tuple(t for t, _ in enemy),
                enemy_powers=tuple(p for _, p in enemy),
            )
        )

    thrusts, strikes = [(0, 5)] * 6, [(2, 5)] * 6
    # Attacking: a high-power unblocked Lunge beats a weak Strike.
    assert pick(defend=False, mine=[(1, 9), (0, 6), (2, 5)], enemy=thrusts) == 0
    # Defending: name the attacker's likely type, even with a weaker card.
    assert pick(defend=True, mine=[(1, 7), (0, 5), (2, 7)], enemy=thrusts) == 1
    assert pick(defend=True, mine=[(1, 2), (0, 5), (2, 5)], enemy=strikes) == 2
    # Power still decides between cards of one type.
    assert pick(defend=False, mine=[(2, 3), (2, 8)], enemy=thrusts) == 1


def _battle_ram(
    own: tuple[int, int],
    *,
    heading: int = 0,
    enemies: tuple[tuple[int, int], ...] = (),
    allies_of_enemy: tuple[tuple[int, int], ...] = (),
    land: tuple[tuple[int, int], ...] = (),
    **ui: int,
) -> np.ndarray:
    """A battle on open deep water; the first enemy is their flagship."""
    ram = _make_ram(**ui)
    ram[BATTLE_ACTIVE_ADDR] = BATTLE_ACTIVE
    ram[0x81E6] = 100
    ram[GRID_ADDR : GRID_ADDR + 1024] = 1

    def put(addr: int, xy: tuple[int, int]) -> None:
        cell = _cell(*xy)
        ram[addr], ram[addr + 1] = cell & 0xFF, cell >> 8

    put(OWN_FLAGSHIP_ADDR, own)
    ram[OWN_FLAGSHIP_ADDR + 8] = heading
    ram[GRID_ADDR + _cell(*own)] |= CELL_OWN_SHIP
    for n, xy in enumerate(enemies):
        put(ENEMY_FLAGSHIP_ADDR + n * SHIP_RECORD_SIZE, xy)
        ram[ENEMY_CREW_ADDR + n * ENEMY_CREW_STRIDE] = 100 - n
    for xy in enemies + allies_of_enemy:
        ram[GRID_ADDR + _cell(*xy)] |= CELL_ENEMY_SHIP
    for xy in land:
        ram[GRID_ADDR + _cell(*xy)] = CELL_LAND | 4
    return ram


def _cell(x: int, y: int) -> int:
    return y * 32 + x


def _first(mode: str, ram: np.ndarray, *, flee_refused: bool = False) -> tuple[NavalBattleTask, np.ndarray]:
    task = NavalBattleTask(mode=mode)
    task.reset(_ws(ram, 0))
    if flee_refused:
        task._flee_attempts = 1
    res = task.step(_ws(ram, 1))
    assert res.status == TaskStatus.RUNNING and res.action is not None
    return task, res.action.action


def test_flee_tries_the_flee_command_first() -> None:
    _, action = _first("flee", _battle_ram((16, 16)))
    assert int(action[SNES_DOWN]) == 1  # Move (0, 0) -> Flee (2, 1)
    # menu_depth drops to 0 for a frame while the cursor moves: never press then.
    _, action = _first("flee", _battle_ram((16, 16), menu_depth=0, cursor_row=1))
    assert not action.any()


def test_flee_moves_when_refused_and_attacks_only_when_boxed_in() -> None:
    enemies = ((16, 14), (15, 14), (17, 14))
    task, action = _first("flee", _battle_ram((16, 16), enemies=enemies), flee_refused=True)
    assert int(action[SNES_A]) == 1 and task._move_phase == "wait_dest_dialog"
    # Heading north with ships ahead and on both bows, no move is legal.
    boxed = ((16, 15), (15, 15), (17, 15))
    _, action = _first("flee", _battle_ram((16, 16), enemies=boxed), flee_refused=True)
    assert int(action[SNES_RIGHT]) == 1  # Move -> Attk


def test_board_attacks_an_adjacent_flagship_else_moves() -> None:
    _, action = _first("board", _battle_ram((16, 16), enemies=((16, 15),)))
    assert int(action[SNES_RIGHT]) == 1
    _, action = _first("board", _battle_ram((16, 16), enemies=((16, 10),)))
    assert int(action[SNES_A]) == 1


def test_battle_ends_only_once_the_battle_overlay_unloads() -> None:
    task, _ = _first("flee", _battle_ram((16, 16)))
    sea = _make_ram(game_mode=0x20, menu_indicator=0x55, menu_depth=0, port_id=0xAF)
    task._hold_left = task._cooldown = 0
    sea[0x81E6] = 100
    assert task.step(_ws(sea, 2)).status == TaskStatus.SUCCESS
    # Without a crew left the same exit is a defeat.
    task, _ = _first("flee", _battle_ram((16, 16)))
    task._hold_left = task._cooldown = 0
    sea[0x81E6] = 0
    assert task.step(_ws(sea, 2)).status == TaskStatus.FAILURE


def test_is_duel_detects_naval_flagship_duel_signatures() -> None:
    from uwnh.uwnh_screens import Screen, detect_screen
    from uwnh.uwnh_state import DUEL_ACTIVE_ADDR, DUEL_PLAYER_HP_ADDR

    # Naval flagship duels use pid=0x0F (card pick) and pid=0x8C (after cursor move),
    # mi in (0x09, 0x0F, 0x72), and game_mode including 0x30.
    for gm, mi, md, pid in [
        (0xA0, 0x0F, 0x01, 0x0F),
        (0x30, 0x09, 0x00, 0x8C),
        (0x00, 0x72, 0x01, 0x0F),
        (0x00, 0x09, 0x00, 0x00),
    ]:
        ram = _make_ram(game_mode=gm, menu_indicator=mi, menu_depth=md, port_id=pid)
        ram[DUEL_ACTIVE_ADDR] = 1
        ram[DUEL_PLAYER_HP_ADDR] = 100
        from uwnh.uwnh_state import read_state

        assert detect_screen(read_state(ram)) == Screen.DUEL


def test_assign_crew_duty_task_validation_and_noop() -> None:
    import pytest
    from uwnh.xmenu_tasks import AssignCrewDutyTask

    with pytest.raises(ValueError):
        AssignCrewDutyTask(nav_pct=60, lookout_pct=50)

    ram = _make_ram(port_rom_index=74, game_mode=0x40, menu_indicator=0x10, menu_depth=0x04, port_id=0x13)
    ram[0xA621] = 0
    ram[0xA622] = 1
    task = AssignCrewDutyTask(nav_pct=1, lookout_pct=0)
    task.reset(_ws(ram, 0))
    res = task.step(_ws(ram, 1))
    assert res.status == TaskStatus.SUCCESS


def test_read_flagship_crew_and_wheel_flicker_guard() -> None:
    from uwnh.sea_nav_tasks import WorldMapRouteTask
    from uwnh.uwnh_state import read_flagship_crew

    ram = _make_ram(port_rom_index=255, game_mode=0x90, menu_indicator=0x03, menu_depth=0x00, port_id=0x1A)
    ram[0x81E6] = 145
    assert read_flagship_crew(ram) == 145

    # 1-frame mi=0x03 flicker while wheel is already latched must keep _wheel_stable incrementing.
    task = WorldMapRouteTask("sofala")
    task._wheel_stable = 6
    task.reset(_ws(ram, 0))
    task._wheel_stable = 6
    res = task.step(_ws(ram, 1))
    assert res.status == TaskStatus.RUNNING
    assert task._wheel_stable == 7



def _sail(own: int, path: tuple[int, ...]) -> list[int]:
    cells = [own]
    for heading in path:
        cells.append(neighbor(cells[-1], heading))
    return cells


def test_hex_neighbors_are_symmetric_and_one_apart() -> None:
    for cell in (_cell(10, 10), _cell(11, 10)):
        for heading in range(6):
            other = neighbor(cell, heading)
            assert neighbor(other, (heading + 3) % 6) == cell
            assert distance(cell, other) == 1
    assert neighbor(_cell(5, 0), 0) is None


def test_battle_map_sees_a_joining_fleet_shallows_and_land() -> None:
    ram = _battle_ram((16, 16), enemies=((10, 10), (11, 10)), allies_of_enemy=((20, 20),), land=((16, 15),))
    ram[GRID_ADDR + _cell(17, 16)] = 0  # shallows
    battle = read_battle_map(ram)
    assert [ship.cell for ship in battle.enemies] == [_cell(10, 10), _cell(11, 10), _cell(20, 20)]
    assert [ship.flagship for ship in battle.enemies] == [True, False, False]
    assert _cell(16, 15) in battle.blocked and _cell(17, 16) not in battle.blocked
    # A beaten ship still blocks its cell but is no longer an enemy.
    ram[ENEMY_CREW_ADDR] = 0
    battle = read_battle_map(ram)
    assert battle.flagship is None and _cell(10, 10) in battle.blocked


def test_battle_map_reads_attacker_slot_flagship() -> None:
    ram = _battle_ram((12, 9), allies_of_enemy=((14, 11), (10, 9)))
    for i, xy in enumerate(((14, 11), (10, 9))):
        cell = _cell(*xy)
        addr = ENEMY_ATTACKER_ADDR + i * SHIP_RECORD_SIZE
        ram[addr], ram[addr + 1] = cell & 0xFF, cell >> 8
    battle = read_battle_map(ram)
    assert battle is not None and battle.flagship is not None
    assert battle.flagship.cell == _cell(14, 11)


def test_battle_map_finds_labeled_flagship_in_non_zero_slot() -> None:
    ram = _battle_ram((11, 11), allies_of_enemy=((11, 10), (11, 12), (12, 11)))
    for i, (xy, label) in enumerate((((11, 10), 1), ((11, 12), 2), ((12, 11), 0))):
        cell = _cell(*xy)
        addr = ENEMY_ATTACKER_ADDR + i * SHIP_RECORD_SIZE
        ram[addr], ram[addr + 1] = cell & 0xFF, cell >> 8
        ram[addr + 11] = label
    battle = read_battle_map(ram)
    assert battle is not None and battle.flagship is not None
    assert battle.flagship.cell == _cell(12, 11)


def test_battle_map_reads_slot_1_own_flagship() -> None:
    ram = _battle_ram((12, 9), heading=3, enemies=((14, 11),))
    # Clear slot 0 and move own flagship to slot 1 (after selling Hermes II).
    ram[OWN_FLAGSHIP_ADDR] = 0
    ram[OWN_FLAGSHIP_ADDR + 1] = 0
    ram[OWN_FLAGSHIP_ADDR + 8] = 0
    cell = _cell(12, 9)
    slot1 = OWN_FLAGSHIP_ADDR + SHIP_RECORD_SIZE
    ram[slot1], ram[slot1 + 1] = cell & 0xFF, cell >> 8
    ram[slot1 + 8] = 4
    battle = read_battle_map(ram)
    assert battle is not None
    assert battle.own == cell
    assert battle.heading == 4


def test_paths_avoid_obstacles_and_turn_one_step_at_a_time() -> None:
    battle = read_battle_map(_battle_ram((16, 16), enemies=((16, 8),), land=((16, 15), (15, 15))))
    for path, reached in (
        (plan_escape(battle), at_edge),
        (plan_approach(battle), lambda cell: distance(cell, _cell(16, 8)) == 1),
    ):
        cells = _sail(battle.own, path)
        assert reached(cells[-1]) and not battle.blocked & set(cells[1:])
        headings = (battle.heading, *path)
        assert all((b - a) % 6 in (0, 1, 5) for a, b in zip(headings, headings[1:]))


def test_escape_steers_away_from_the_enemy() -> None:
    battle = read_battle_map(_battle_ram((16, 6), heading=1, enemies=((16, 3), (17, 3), (15, 3))))
    assert min(distance(c, s.cell) for c in _sail(battle.own, plan_escape(battle)) for s in battle.enemies) >= 2


def test_is_duel_rejects_naval_clash_false_positives() -> None:
    from uwnh.uwnh_screens import Screen, detect_screen
    from uwnh.uwnh_state import DUEL_ACTIVE_ADDR, DUEL_PLAYER_HP_ADDR, read_state

    # Naval clash / cannon animation signatures must not trigger Screen.DUEL.
    for gm, mi, md, pid, flag in [
        (0x00, 0x10, 0x00, 0x00, 1),
        (0x00, 0x07, 0x03, 0x00, 1),
        (0x00, 0x09, 0x00, 0x00, 0),
        (0x30, 0x10, 0x00, 0x0F, 1),
        (0x30, 0x09, 0x03, 0x8C, 1),
    ]:
        ram = _make_ram(game_mode=gm, menu_indicator=mi, menu_depth=md, port_id=pid)
        ram[DUEL_ACTIVE_ADDR] = flag
        ram[DUEL_PLAYER_HP_ADDR] = 100
        assert detect_screen(read_state(ram)) != Screen.DUEL


def test_slot1_flagship_crew_cargo_and_supplies() -> None:
    from uwnh.uwnh_state import (
        FLAGSHIP_CARGO_GOOD_ADDR,
        FLAGSHIP_CARGO_QTY_ADDR,
        FLEET_ROSTER_ADDR,
        FLEET_ROSTER_SLOTS,
        FLEET_ROSTER_STRIDE,
        read_flagship_cargo,
        read_flagship_crew,
        read_state,
    )

    ram = _make_ram(port_rom_index=0)
    # Mark all fleet slots empty (0xFF), then place an Oak Venetian Galeass (type=20) in slot 1.
    for slot in range(FLEET_ROSTER_SLOTS):
        ram[FLEET_ROSTER_ADDR + slot * FLEET_ROSTER_STRIDE + 18] = 0xFF
    s1 = FLEET_ROSTER_ADDR + FLEET_ROSTER_STRIDE
    ram[s1 + 18] = 20
    ram[s1 + 19] = 3  # Oak hull
    ram[0x81E6 + 9] = 180
    ram[0x81E6 + 9 + 1] = 0
    # Cargo hold 0 of slot 1: good 7 (Art), qty 50.
    ram[FLAGSHIP_CARGO_GOOD_ADDR + 0x1E] = 7
    ram[FLAGSHIP_CARGO_QTY_ADDR + 0x1E] = 50
    ram[FLAGSHIP_CARGO_QTY_ADDR + 0x1E + 1] = 0
    assert read_flagship_crew(ram) == 180
    assert read_flagship_cargo(ram) == ((7, 50),)
    st = read_state(ram)
    assert st.flagship_type_id == 20


def test_item_shop_multipage_list_and_village_sea_wheel() -> None:
    from uwnh.port_actions import ItemShopTask, ShipyardTask
    from uwnh.uwnh_state import UwnhState
    from uwnh.village_tasks import VillageDiscoverTask

    # Multi-page item sell list uses port_id=0xB9 instead of 0x05.
    assert ItemShopTask._is_item_list(UwnhState(game_mode=0x00, menu_indicator=0x50, menu_depth=0x20, port_id=0xB9))
    assert ItemShopTask._is_item_list(UwnhState(game_mode=0x00, menu_indicator=0x50, menu_depth=0x20, port_id=0x05))
    assert ShipyardTask(action="buy_new", hull_material=3).hull_material == 3
    # Sea wheel with non-European port_id (e.g. 0x3F after a South American village).
    assert VillageDiscoverTask._is_sea_wheel(
        UwnhState(port_rom_index=255, game_mode=0x50, menu_indicator=0x10, menu_depth=0x00, port_id=0x3F)
    )
    assert not VillageDiscoverTask._is_sea_wheel(
        UwnhState(port_rom_index=255, game_mode=0x50, menu_indicator=0x10, menu_depth=0x00, port_id=0x48)
    )
