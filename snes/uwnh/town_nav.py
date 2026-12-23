"""Live-WRAM 32x32 town tilemap: building doors and walking paths (all 100 ports)."""

from __future__ import annotations

from collections import deque

from .uwnh_state import TOWN_TILEMAP_HEIGHT, TOWN_TILEMAP_WIDTH, read_npcs, read_town_tilemap

# Verified sign tile IDs embedded directly in the 32x32 WRAM tilemap at 0x0E6A7.
# 0x06/0x07 are Church / Mosque / Round Earth Society (Study / Donate);
# 0x09 is the Adventurer's Guild (Job Assignment / Country Info / Port Location).
BUILDING_SIGN_IDS: dict[str, tuple[int, ...]] = {
    "harbor": (0x01,),
    "inn": (0x02,),
    "lodge": (0x02,),
    "bar": (0x03,),
    "pub": (0x03,),
    "cafe": (0x03,),
    "fortune_teller": (0x04,),
    "item_shop": (0x05,),
    "church": (0x06, 0x07),
    "mosque": (0x06, 0x07),
    "round_earth": (0x06, 0x07),
    "academy": (0x06, 0x07),
    "market": (0x08,),
    "guild": (0x09,),
    "adventurer_guild": (0x09,),
    "mansion": (0x0A,),
    "house": (0x0A,),
    "franco_house": (0x0A,),
    "collector": (0x0A,),
    "bank": (0x0B,),
    "shipyard": (0x0C,),
    "cartographer": (0x0D,),
    "mercator": (0x0D,),
    "mapmaker": (0x0D,),
    "palace": (0x0E,),
    "castle": (0x0E,),
}

_SIGN_ID_TO_CANONICAL: dict[int, str] = {
    0x01: "harbor",
    0x02: "inn",
    0x03: "bar",
    0x04: "fortune_teller",
    0x05: "item_shop",
    0x06: "church",
    0x07: "church",
    0x08: "market",
    0x09: "guild",
    0x0A: "mansion",
    0x0B: "bank",
    0x0C: "shipyard",
    0x0D: "cartographer",
    0x0E: "palace",
}

_DOOR_TILES: frozenset[int] = frozenset({0x87, 0x89, 0x8A, 0x8B})

# Walkable outdoor tiles across European, Mediterranean, Middle Eastern, and African tilesets.
TOWN_WALKABLE_TILES: frozenset[int] = frozenset({
    0x10, 0x13, 0x16, 0x18, 0x19, 0x1C, 0x1F, 0x20, 0x23, 0x28,
    0x2B, 0x2F, 0x33, 0x37, 0x38, 0x39, 0x3A, 0x3B, 0x3C, 0x3D,
})


def find_building_doors(ram) -> dict[str, tuple[int, int]]:
    """Scan the live 32x32 WRAM town tilemap and return standing tiles before each door.

    Maps canonical building name (e.g. ``"harbor"``, ``"market"``, ``"shipyard"``,
    ``"mansion"``) to ``(stand_x, stand_y)`` directly south of the building doorway.
    Works across all 100 ports without hardcoded per-port coordinate tables.
    """

    grid = read_town_tilemap(ram)
    if len(grid) < TOWN_TILEMAP_WIDTH * TOWN_TILEMAP_HEIGHT:
        return {}

    doors: dict[str, tuple[int, int]] = {}
    w, h = TOWN_TILEMAP_WIDTH, TOWN_TILEMAP_HEIGHT
    for y in range(h):
        for x in range(w):
            tile = grid[y * w + x]
            canonical = _SIGN_ID_TO_CANONICAL.get(tile)
            if canonical is None or canonical in doors:
                continue
            found: tuple[int, int] | None = None
            for dy in (1, 2, 3, 4, 0):
                # Sakai's shipyard sign hangs on the wall, three tiles from the door beside it.
                for dx in (0, -1, 1, 2, -2) if dy else (-1, 1, 2, -2, -3):
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < w and 0 <= ny < h and grid[ny * w + nx] in _DOOR_TILES:
                        while ny + 1 < h and grid[(ny + 1) * w + nx] in _DOOR_TILES:
                            ny += 1
                        found = (nx, min(h - 1, ny + 1))
                        break
                if found is not None:
                    break
            if found is None:
                # Non-European tileset fallback (e.g. African/Asian door tile IDs)
                if tile == 0x03:
                    found = (max(0, x - 1), min(h - 1, y + 2))
                elif tile == 0x0E:
                    found = (x, min(h - 1, y + 4))
                else:
                    found = (x, min(h - 1, y + 3))
            doors[canonical] = found
    return doors


def resolve_building_door(ram, building: str) -> tuple[int, int] | None:
    """Resolve a building name or alias to its live ``(stand_x, stand_y)`` tile."""
    key = building.strip().lower()
    doors = find_building_doors(ram)
    if key in doors:
        return doors[key]
    sign_ids = BUILDING_SIGN_IDS.get(key)
    if sign_ids:
        for sid in sign_ids:
            canonical = _SIGN_ID_TO_CANONICAL.get(sid)
            if canonical and canonical in doors:
                return doors[canonical]
    return None


def find_town_path(
    ram,
    start: tuple[int, int],
    goal: tuple[int, int],
    *,
    blocked_extra: frozenset[tuple[int, int]] = frozenset(),
    avoid_npcs: bool = True,
) -> list[tuple[int, int]] | None:
    """Compute shortest 4-way tile path on the live 32x32 WRAM town tilemap."""

    grid = read_town_tilemap(ram)
    w, h = TOWN_TILEMAP_WIDTH, TOWN_TILEMAP_HEIGHT
    if len(grid) < w * h:
        return None
    if start == goal:
        return [start]

    # Include the player's current tile value as walkable for non-European tilesets.
    walkable = set(TOWN_WALKABLE_TILES)
    if 0 <= start[0] < w and 0 <= start[1] < h:
        walkable.add(grid[start[1] * w + start[0]])
    if 0 <= goal[0] < w and 0 <= goal[1] < h:
        walkable.add(grid[goal[1] * w + goal[0]])

    npc_tiles: set[tuple[int, int]] = set()
    if avoid_npcs:
        for nx, ny, _ in read_npcs(ram):
            if (nx, ny) != start and (nx, ny) != goal:
                npc_tiles.add((nx, ny))

    def _bfs(blocked: set[tuple[int, int]]) -> list[tuple[int, int]] | None:
        q = deque([start])
        prev: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
        while q:
            cx, cy = q.popleft()
            if (cx, cy) == goal:
                path: list[tuple[int, int]] = []
                cur: tuple[int, int] | None = goal
                while cur is not None:
                    path.append(cur)
                    cur = prev[cur]
                path.reverse()
                return path
            for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
                nx, ny = cx + dx, cy + dy
                if not (0 <= nx < w and 0 <= ny < h):
                    continue
                if (nx, ny) in prev or (nx, ny) in blocked:
                    continue
                if grid[ny * w + nx] in walkable or (nx, ny) == goal:
                    prev[(nx, ny)] = (cx, cy)
                    q.append((nx, ny))
        return None

    path = _bfs(set(blocked_extra) | npc_tiles)
    if path is None and npc_tiles:
        # Retry without NPC blocking if a wandering NPC temporarily fills a choke point.
        path = _bfs(set(blocked_extra))
    return path
