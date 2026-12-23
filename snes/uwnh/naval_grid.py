"""The tactical battle map: live ship positions from WRAM, and hex path planning.

Cells are numbered ``y * 32 + x``. The hexes stand in columns, odd columns half a
hex lower, and headings run clockwise: ``0=N, 1=NE, 2=SE, 3=S, 4=SW, 5=NW``. A
ship moves one hex ahead or 60 degrees to either side.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from heapq import heappop, heappush

from .nav_primitives import (
    PRESS_DOWN,
    PRESS_DOWN_LEFT,
    PRESS_DOWN_RIGHT,
    PRESS_UP,
    PRESS_UP_LEFT,
    PRESS_UP_RIGHT,
)

#: Bank byte of a battle-only pointer: 0x7E from the first turn to the last,
#: duels included, and 0 at sea and in port.
BATTLE_ACTIVE_ADDR = 0x13466
BATTLE_ACTIVE = 0x7E

GRID_WIDTH = 32
GRID_HEIGHT = 32
GRID_ADDR = 0x12C29
#: Cell flags over the terrain code (0 = shallows, 1 = deep water, both open).
CELL_LAND = 0x80
CELL_OWN_SHIP = 0x40
CELL_ENEMY_SHIP = 0x20

SHIP_RECORD_SIZE = 26
#: Enemy fleet records sit either before or after our own, depending on who engaged.
ENEMY_ATTACKER_ADDR = 0x13055
OWN_FLAGSHIP_ADDR = 0x13159
ENEMY_FLAGSHIP_ADDR = 0x1325D  # its escorts follow, one record each
FLEET_SIZE = 10
HEADING_OFFSET = 8
#: Display label in each enemy ship record: 0 = flagship ('F'), 1..9 = escorts.
SHIP_LABEL_OFFSET = 11
#: Crew per enemy ship, same order. A beaten ship keeps its cell but has no crew.
ENEMY_CREW_ADDR = 0x9072
ENEMY_CREW_STRIDE = 9
#: Steps the game has accepted for the move being planned.
MOVE_STEPS_ADDR = 0x13491

HEX_ACTIONS = (PRESS_UP, PRESS_UP_RIGHT, PRESS_DOWN_RIGHT, PRESS_DOWN, PRESS_DOWN_LEFT, PRESS_UP_LEFT)


@dataclass(frozen=True)
class EnemyShip:
    cell: int
    crew: int
    flagship: bool = False


#: Crew assumed for a fleet that joined the enemy's side; its records are not mapped.
UNKNOWN_CREW = 255


@dataclass(frozen=True)
class BattleMap:
    own: int
    heading: int
    enemies: tuple[EnemyShip, ...]  # still crewed
    blocked: frozenset[int]

    @property
    def flagship(self) -> EnemyShip | None:
        return next((ship for ship in self.enemies if ship.flagship), None)

    def target_in_reach(self, *, avoid_flagship: bool = False) -> EnemyShip | None:
        """The best ship to board from here: the flagship (or last of all), then the weakest crew."""
        near = [ship for ship in self.enemies if adjacent(self.own, ship.cell)]
        return min(near, key=lambda ship: (ship.flagship == avoid_flagship, ship.crew), default=None)


def in_battle(ram) -> bool:
    return len(ram) > BATTLE_ACTIVE_ADDR and int(ram[BATTLE_ACTIVE_ADDR]) == BATTLE_ACTIVE


def _word(ram, addr: int) -> int:
    return int(ram[addr]) | (int(ram[addr + 1]) << 8)


def read_battle_map(ram) -> BattleMap | None:
    """Return the live battle map, or ``None`` when no battle is laid out."""
    if len(ram) <= MOVE_STEPS_ADDR:
        return None
    cells = GRID_WIDTH * GRID_HEIGHT
    grid = [int(value) for value in ram[GRID_ADDR : GRID_ADDR + cells]]
    own = 0
    heading = 0
    for i in range(FLEET_SIZE):
        addr = OWN_FLAGSHIP_ADDR + i * SHIP_RECORD_SIZE
        cell = _word(ram, addr)
        if 0 < cell < cells and (grid[cell] & CELL_OWN_SHIP):
            own = cell
            heading = int(ram[addr + HEADING_OFFSET]) % 6
            break
    if not own:
        for i in range(FLEET_SIZE):
            addr = OWN_FLAGSHIP_ADDR + i * SHIP_RECORD_SIZE
            cell = _word(ram, addr)
            if 0 < cell < cells:
                own = cell
                heading = int(ram[addr + HEADING_OFFSET]) % 6
                break
    if not own:
        return None
    enemies = []
    recorded = set()
    for base in (ENEMY_FLAGSHIP_ADDR, ENEMY_ATTACKER_ADDR):
        fleet_recs: list[tuple[int, int, int, int]] = []
        for i in range(FLEET_SIZE):
            addr = base + i * SHIP_RECORD_SIZE
            cell = _word(ram, addr)
            if not 0 < cell < cells:
                break
            if not (grid[cell] & CELL_ENEMY_SHIP):
                continue
            label = int(ram[addr + SHIP_LABEL_OFFSET])
            crew = int(ram[ENEMY_CREW_ADDR + i * ENEMY_CREW_STRIDE]) if base == ENEMY_FLAGSHIP_ADDR else UNKNOWN_CREW
            fleet_recs.append((i, cell, crew, label))
        has_labels = any(label > 0 for _, _, _, label in fleet_recs)
        for i, cell, crew, label in fleet_recs:
            recorded.add(cell)
            if crew:
                is_flag = (label == 0) if has_labels else (i == 0)
                enemies.append(EnemyShip(cell, crew, flagship=is_flag))
    enemies += [
        EnemyShip(cell, UNKNOWN_CREW)
        for cell, value in enumerate(grid)
        if value & CELL_ENEMY_SHIP and cell not in recorded
    ]
    return BattleMap(
        own=own,
        heading=heading,
        enemies=tuple(enemies),
        blocked=frozenset(c for c, value in enumerate(grid) if value & (CELL_LAND | CELL_OWN_SHIP | CELL_ENEMY_SHIP)),
    )


def neighbor(cell: int, heading: int) -> int | None:
    """The adjacent cell toward ``heading``, or ``None`` off the map."""
    x, y = cell % GRID_WIDTH, cell // GRID_WIDTH
    dx = (0, 1, 1, 0, -1, -1)[heading]
    if dx == 0:
        dy = -1 if heading == 0 else 1
    else:
        dy = (x & 1) if heading in (2, 4) else (x & 1) - 1
    x, y = x + dx, y + dy
    return y * GRID_WIDTH + x if 0 <= x < GRID_WIDTH and 0 <= y < GRID_HEIGHT else None


def adjacent(a: int, b: int) -> bool:
    return any(neighbor(a, heading) == b for heading in range(6))


def distance(a: int, b: int) -> int:
    """Hexes between two cells."""
    ax, bx = a % GRID_WIDTH, b % GRID_WIDTH
    # Doubled rows put the half-hex offset of odd columns on integers.
    rows = abs((2 * (a // GRID_WIDTH) + (ax & 1)) - (2 * (b // GRID_WIDTH) + (bx & 1)))
    columns = abs(ax - bx)
    return columns + max(0, (rows - columns) // 2)


def plan_approach(battle: BattleMap) -> tuple[int, ...]:
    """Shortest legal path, as headings, to the flagship's side, else any enemy's."""
    targets = [battle.flagship] if battle.flagship else battle.enemies
    return _cheapest_path(battle, lambda cell: any(adjacent(cell, ship.cell) for ship in targets), lambda cell: 1)


def plan_escape(battle: BattleMap) -> tuple[int, ...]:
    """Path, as headings, to the edge of the battlefield, keeping clear of enemies."""

    def risk(cell: int) -> int:
        return 1 + sum(max(0, 4 - distance(cell, ship.cell)) for ship in battle.enemies)

    return _cheapest_path(battle, at_edge, risk)


def at_edge(cell: int) -> bool:
    return cell % GRID_WIDTH in (0, GRID_WIDTH - 1) or cell // GRID_WIDTH in (0, GRID_HEIGHT - 1)


def _cheapest_path(
    battle: BattleMap,
    is_goal: Callable[[int], bool],
    step_cost: Callable[[int], int],
) -> tuple[int, ...]:
    start = (battle.own, battle.heading)
    came_from: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
    best = {start: 0}
    queue = [(0, 0, start)]
    pushed = 0
    while queue:
        cost, _, node = heappop(queue)
        if cost > best[node]:
            continue
        cell, heading = node
        if is_goal(cell):
            path: list[int] = []
            while came_from[node] is not None:
                path.append(node[1])
                node = came_from[node]
            return tuple(reversed(path))
        for turn in (0, 1, -1):
            new_heading = (heading + turn) % 6
            new_cell = neighbor(cell, new_heading)
            if new_cell is None or new_cell in battle.blocked:
                continue
            step, new_cost = (new_cell, new_heading), cost + step_cost(new_cell)
            if new_cost < best.get(step, new_cost + 1):
                best[step], came_from[step] = new_cost, node
                pushed += 1
                heappush(queue, (new_cost, pushed, step))
    return ()
