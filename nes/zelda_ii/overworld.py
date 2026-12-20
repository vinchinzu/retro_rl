"""ROM-decoded overworld tilemaps, A* pathfinder, and encounter escape handler.

Decodes the exact 64x75 overworld maps directly from the US Zelda II ROM:
- Continent 0 (West Hyrule): file offset ``0x506C``
- Continent 1 (Death Mountain / Maze Island): file offset ``0x665C``
- Continent 2 (East Hyrule): file offset ``0x9056``

Tile IDs (low nibble of RLE byte):
  0=Town, 1=Cave, 2=Palace, 3=Bridge, 4=Desert, 5=Grass, 6=Forest,
  7=Swamp, 8=Graveyard, 9=Road, 10=Lava, 11=Mountain, 12=Water,
  13=WalkableWater(Boots), 14=Rock(Hammer), 15=Spider(Flute)
"""

from __future__ import annotations

import heapq
from functools import lru_cache
from typing import Iterable

from zelda_ii.checkpoints import ROM_PATH, TapeRecorder
from zelda_ii.ram import (
    MODE_OVERWORLD,
    TRANSITION_MODES,
    WORLD_OVERWORLD_OR_CAVE,
    read_entities,
    read_snapshot,
)

OW_WIDTH = 64
OW_HEIGHT = 75
OW_Y_OFFSET = 30

TILE_TOWN = 0
TILE_CAVE = 1
TILE_PALACE = 2
TILE_BRIDGE = 3
TILE_DESERT = 4
TILE_GRASS = 5
TILE_FOREST = 6
TILE_SWAMP = 7
TILE_GRAVE = 8
TILE_ROAD = 9
TILE_LAVA = 10
TILE_MOUNTAIN = 11
TILE_WATER = 12
TILE_SHALLOW_WATER = 13
TILE_ROCK = 14
TILE_SPIDER = 15

SAFE_TILES = frozenset({TILE_TOWN, TILE_CAVE, TILE_PALACE, TILE_BRIDGE, TILE_ROAD})
ENCOUNTER_TILES = frozenset(
    {TILE_DESERT, TILE_GRASS, TILE_FOREST, TILE_SWAMP, TILE_GRAVE, TILE_LAVA}
)

# ROM file offsets for RLE overworld maps (US NES ROM with 16-byte iNES header)
CONTINENT_MAP_OFFSETS: dict[int, int] = {
    0: 0x506C,  # West Hyrule
    1: 0x665C,  # Death Mountain (x<30) / Maze Island (x>=30)
    2: 0x9056,  # East Hyrule
    3: 0xA65C,  # Maze Island (identical copy in Bank 2)
}


@lru_cache(maxsize=8)
def load_overworld_grid(continent: int) -> tuple[tuple[int, ...], ...]:
    """Decode a 75x64 overworld tile grid directly from ``rom.nes``."""
    off = CONTINENT_MAP_OFFSETS.get(continent, 0x506C)
    rom = ROM_PATH.read_bytes()
    tiles: list[int] = []
    p = off
    total = OW_WIDTH * OW_HEIGHT
    while len(tiles) < total and p < len(rom):
        b = rom[p]
        p += 1
        cnt = (b >> 4) + 1
        tid = b & 0x0F
        tiles.extend([tid] * cnt)
    tiles = tiles[:total]
    return tuple(
        tuple(tiles[r * OW_WIDTH : (r + 1) * OW_WIDTH]) for r in range(OW_HEIGHT)
    )


def tile_at(continent: int, x: int, y: int) -> int:
    grid = load_overworld_grid(continent)
    r = y - OW_Y_OFFSET
    if 0 <= r < OW_HEIGHT and 0 <= x < OW_WIDTH:
        return grid[r][x]
    return TILE_WATER


def tile_cost(
    tid: int,
    *,
    has_boots: bool = False,
    has_hammer: bool = False,
    has_flute: bool = False,
    allow_lava: bool = False,
) -> int | None:
    """Movement cost for A* (None = impassable)."""
    if tid in SAFE_TILES:
        return 1
    if tid in (TILE_DESERT, TILE_GRASS, TILE_FOREST, TILE_SWAMP, TILE_GRAVE):
        return 12  # Prefer roads strongly to avoid roaming encounters
    if tid == TILE_LAVA:
        return 15 if allow_lava else None
    if tid == TILE_SHALLOW_WATER:
        return 3 if has_boots else None
    if tid == TILE_ROCK:
        return 5 if has_hammer else None
    if tid == TILE_SPIDER:
        return 5 if has_flute else None
    return None


def plan_overworld_path(
    continent: int,
    start: tuple[int, int],
    goal: tuple[int, int],
    *,
    has_boots: bool = False,
    has_hammer: bool = False,
    has_flute: bool = False,
    allow_lava: bool = False,
    avoid_tiles: Iterable[tuple[int, int]] = (),
    avoid_entrances: bool = True,
) -> list[tuple[int, int]]:
    """Compute an optimal overworld tile path using A*.

    If ``avoid_entrances`` is True, intermediate town/cave/palace tiles other
    than ``start`` and ``goal`` are treated as impassable so Link doesn't
    accidentally enter another town or cave mid-journey.
    """
    avoid = set(avoid_tiles)
    avoid.discard(start)
    avoid.discard(goal)

    pq: list[tuple[int, int, tuple[int, int]]] = [(0, 0, start)]
    g_score: dict[tuple[int, int], int] = {start: 0}
    came_from: dict[tuple[int, int], tuple[int, int] | None] = {start: None}

    while pq:
        _, g, cur = heapq.heappop(pq)
        if cur == goal:
            path: list[tuple[int, int]] = []
            node: tuple[int, int] | None = goal
            while node is not None:
                path.append(node)
                node = came_from[node]
            path.reverse()
            return path
        if g > g_score.get(cur, 10**9):
            continue
        cx, cy = cur
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = cx + dx, cy + dy
            nxt = (nx, ny)
            if not (0 <= nx < OW_WIDTH and OW_Y_OFFSET <= ny < OW_Y_OFFSET + OW_HEIGHT):
                continue
            if nxt in avoid:
                continue
            tid = tile_at(continent, nx, ny)
            if (
                avoid_entrances
                and nxt != goal
                and tid in (TILE_TOWN, TILE_CAVE, TILE_PALACE)
            ):
                continue
            c = tile_cost(
                tid,
                has_boots=has_boots,
                has_hammer=has_hammer,
                has_flute=has_flute,
                allow_lava=allow_lava,
            )
            if c is None:
                continue
            ng = g + c
            if ng < g_score.get(nxt, 10**9):
                g_score[nxt] = ng
                came_from[nxt] = cur
                h = abs(nx - goal[0]) + abs(ny - goal[1])
                heapq.heappush(pq, (ng + h, ng, nxt))

    raise RuntimeError(
        f"No overworld path on continent {continent} from {start} to {goal}"
    )


def escape_encounter(
    rec: TapeRecorder,
    *,
    prefer_dir: str | None = None,
    max_frames: int = 900,
) -> bool:
    """Escape a random encounter or cross a fixed bridge/road encounter back to overworld."""
    from zelda_ii.sidescroll import smart_walk

    s0 = read_snapshot(rec.read_ram())
    if prefer_dir is not None:
        d = "L" if prefer_dir.upper().startswith("L") else "R"
    elif s0.world_x < 96:
        # Spawned on left edge (bridge / fixed crossing): walk RIGHT across!
        d = "R"
    else:
        d = "L"
    opp = "R" if d == "L" else "L"
    # Cross 1- or multi-screen bridges/encounters in direction `d`
    for _ in range(4):
        if read_snapshot(rec.read_ram()).overworld:
            rec.idle(6)
            return True
        if not smart_walk(rec, d, max_hp_loss=16, max_frames=max_frames, beam_wall_s=12.0):
            break
    if read_snapshot(rec.read_ram()).overworld:
        rec.idle(6)
        return True
    for _ in range(4):
        if read_snapshot(rec.read_ram()).overworld:
            rec.idle(6)
            return True
        if not smart_walk(rec, opp, max_hp_loss=24, max_frames=max_frames, beam_wall_s=12.0):
            break
    return read_snapshot(rec.read_ram()).overworld


def walk_overworld(
    rec: TapeRecorder,
    goal: tuple[int, int],
    *,
    expect_enter: bool = False,
    has_boots: bool = False,
    has_hammer: bool = False,
    has_flute: bool = False,
    allow_lava: bool = False,
    avoid_tiles: Iterable[tuple[int, int]] = (),
    avoid_entrances: bool = True,
    max_frames: int = 12000,
    hammer_action_tiles: Iterable[tuple[int, int]] = (),
) -> bool:
    """Walk Link on the overworld to ``goal`` using ROM A*.

    If ``expect_enter`` is True, returns True as soon as Link enters a
    side-scroll town/cave/palace (or transitions to another continent) at/near
    ``goal``. Otherwise returns True when Link reaches ``goal`` on overworld.
    """
    hammer_set = set(hammer_action_tiles)
    # Wait for overworld settle
    for _ in range(120):
        s = read_snapshot(rec.read_ram())
        if s.overworld:
            break
        rec.idle(1)

    s = read_snapshot(rec.read_ram())
    if not s.overworld:
        raise RuntimeError(f"walk_overworld called outside overworld: {s.as_dict()}")

    continent = s.continent
    path = plan_overworld_path(
        continent,
        (s.ow_x, s.ow_y),
        goal,
        has_boots=has_boots,
        has_hammer=has_hammer,
        has_flute=has_flute,
        allow_lava=allow_lava,
        avoid_tiles=avoid_tiles,
        avoid_entrances=avoid_entrances,
    )
    wp = 1
    stuck = 0
    last_pos = (s.ow_x, s.ow_y)

    for f in range(max_frames):
        ram = rec.read_ram()
        s = read_snapshot(ram)
        if s.dead:
            return False

        if not s.overworld:
            # Wait through transition to see if we entered target or random encounter
            for _ in range(180):
                s = read_snapshot(rec.read_ram())
                if s.overworld or (s.side_scroll and s.player_y > 0):
                    break
                rec.idle(1)
            s = read_snapshot(rec.read_ram())
            if s.overworld:
                if s.continent != continent:
                    return True
                # Re-plan from current position
                path = plan_overworld_path(
                    s.continent,
                    (s.ow_x, s.ow_y),
                    goal,
                    has_boots=has_boots,
                    has_hammer=has_hammer,
                    has_flute=has_flute,
                    allow_lava=allow_lava,
                    avoid_tiles=avoid_tiles,
                    avoid_entrances=avoid_entrances,
                )
                wp = 1
                continue
            # Side-scroll entered!
            dist = abs(last_pos[0] - goal[0]) + abs(last_pos[1] - goal[1])
            goal_tid = tile_at(continent, goal[0], goal[1])
            is_hidden = goal_tid in ENCOUNTER_TILES
            # On hidden tiles (Bagu/New Kasuto/pits/Island tunnel), real entrances have world != 0 or area < 36
            if expect_enter and (
                (not is_hidden and dist <= 2)
                or (is_hidden and (s.world != 0 or (last_pos == goal and s.area < 36)))
            ):
                return True
            # Otherwise it's a random encounter -> escape back to overworld!
            if not escape_encounter(rec):
                return False
            s = read_snapshot(rec.read_ram())
            path = plan_overworld_path(
                s.continent,
                (s.ow_x, s.ow_y),
                goal,
                has_boots=has_boots,
                has_hammer=has_hammer,
                has_flute=has_flute,
                allow_lava=allow_lava,
                avoid_tiles=avoid_tiles,
                avoid_entrances=avoid_entrances,
            )
            wp = 1
            continue

        cur = (s.ow_x, s.ow_y)
        if cur != last_pos:
            last_pos = cur
            stuck = 0
        else:
            stuck += 1

        if cur == goal:
            if not expect_enter:
                rec.idle(4)
                return True
            # On entrance tile, wait briefly or tap A/step if needed
            rec.idle(4)
            continue

        # Advance waypoint if reached (or replan if off-path)
        while wp < len(path) and cur == path[wp]:
            wp += 1
        if wp >= len(path):
            if not expect_enter:
                return True
            rec.idle(4)
            continue

        tx, ty = path[wp]
        # If target tile is a boulder/forest needing Hammer (press A on overworld)
        if (
            (has_hammer and tile_at(continent, tx, ty) == TILE_ROCK)
            or (tx, ty) in hammer_set
        ):
            if stuck > 18 and stuck % 16 == 0:
                rec.step_chord("A", 2)
                rec.idle(6)
                continue
        if has_flute and tile_at(continent, tx, ty) == TILE_SPIDER:
            if stuck > 18 and stuck % 16 == 0:
                rec.step_chord("B", 2)
                rec.idle(6)
                continue

        if abs(tx - cur[0]) + abs(ty - cur[1]) > 2 or stuck > 60:
            path = plan_overworld_path(
                continent,
                cur,
                goal,
                has_boots=has_boots,
                has_hammer=has_hammer,
                has_flute=has_flute,
                allow_lava=allow_lava,
                avoid_tiles=avoid_tiles,
                avoid_entrances=avoid_entrances,
            )
            wp = 1
            stuck = 0
            continue

        if cur[0] < tx:
            rec.step_chord("R", 1)
        elif cur[0] > tx:
            rec.step_chord("L", 1)
        elif cur[1] < ty:
            rec.step_chord("D", 1)
        else:
            rec.step_chord("U", 1)

    return False
