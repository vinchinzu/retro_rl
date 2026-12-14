"""Fast pure-Python tilemap grid pathfinding and GuidePolyline extraction.

Replaces brute-force emulator exploration on known 2D tilemaps (dungeons,
platformer rooms, overworlds) with sub-2 ms A* planning that feeds directly
into :class:`retro_harness.reference_follow.GuidePolyline`.
"""

from __future__ import annotations

import heapq
import math
from collections import deque
from typing import Any, Callable, Sequence

import numpy as np

from retro_harness.reference_follow import GuidePolyline

_SQRT2 = math.sqrt(2.0)
_CARDINAL_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))
_ALL_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1))


def _grid_dims(grid: Sequence[Sequence[Any]] | np.ndarray) -> tuple[int, int]:
    if isinstance(grid, np.ndarray):
        if grid.ndim != 2:
            raise ValueError(f"tilemap grid must be 2D, got shape {grid.shape}")
        return int(grid.shape[1]), int(grid.shape[0])
    h = len(grid)
    return (len(grid[0]) if h > 0 else 0), h


def _default_passable(cell: Any) -> bool:
    return (cell in (".", " ", "0")) if isinstance(cell, str) else (int(cell) == 0)


def nearest_open(
    grid: Sequence[Sequence[Any]] | np.ndarray,
    point: tuple[int, int],
    passable_fn: Callable[[Any], bool] | None = None,
) -> tuple[int, int] | None:
    """Return the closest passable ``(x, y)`` cell to ``point`` via 4-neighbor BFS."""
    width, height = _grid_dims(grid)
    if width <= 0 or height <= 0:
        return None
    is_open = _default_passable if passable_fn is None else passable_fn
    start = (min(max(int(point[0]), 0), width - 1), min(max(int(point[1]), 0), height - 1))
    if is_open(grid[start[1]][start[0]]):
        return start
    queue: deque[tuple[int, int]] = deque([start])
    seen = {start}
    while queue:
        x, y = queue.popleft()
        for dx, dy in _CARDINAL_DIRS:
            nx, ny = x + dx, y + dy
            if 0 <= nx < width and 0 <= ny < height and (nx, ny) not in seen:
                if is_open(grid[ny][nx]):
                    return (nx, ny)
                seen.add((nx, ny))
                queue.append((nx, ny))
    return None


def _heuristic(a: tuple[int, int], b: tuple[int, int], diagonals: bool) -> float:
    dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
    return (dx + dy + (_SQRT2 - 2.0) * min(dx, dy)) if diagonals else float(dx + dy)


def astar_grid(
    grid: Sequence[Sequence[Any]] | np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
    *,
    diagonals: bool = False,
    passable_fn: Callable[[Any], bool] | None = None,
    step_cost_fn: Callable[[tuple[int, int], tuple[int, int], Any], float] | None = None,
    max_expansions: int = 50000,
    snap_to_open: bool = True,
) -> list[tuple[int, int]] | None:
    """A* shortest path on a 2D ``grid[y][x]`` from ``start`` to ``goal``."""
    width, height = _grid_dims(grid)
    if width <= 0 or height <= 0:
        return None
    is_open = _default_passable if passable_fn is None else passable_fn

    if snap_to_open:
        src = nearest_open(grid, start, passable_fn=is_open)
        dst = nearest_open(grid, goal, passable_fn=is_open)
        if src is None or dst is None:
            return None
    else:
        sx, sy, gx, gy = int(start[0]), int(start[1]), int(goal[0]), int(goal[1])
        if not (0 <= sx < width and 0 <= sy < height and 0 <= gx < width and 0 <= gy < height):
            return None
        if not is_open(grid[sy][sx]) or not is_open(grid[gy][gx]):
            return None
        src, dst = (sx, sy), (gx, gy)

    if src == dst:
        return [src]

    dirs = _ALL_DIRS if diagonals else _CARDINAL_DIRS
    g_score: dict[tuple[int, int], float] = {src: 0.0}
    parent: dict[tuple[int, int], tuple[int, int] | None] = {src: None}
    heap: list[tuple[float, float, tuple[int, int]]] = [(_heuristic(src, dst, diagonals), 0.0, src)]
    expansions = 0

    while heap:
        _f, g_cur, cur = heapq.heappop(heap)
        if g_cur > g_score.get(cur, float("inf")) + 1e-12:
            continue
        if cur == dst:
            path: list[tuple[int, int]] = []
            node: tuple[int, int] | None = dst
            while node is not None:
                path.append(node)
                node = parent[node]
            path.reverse()
            return path

        expansions += 1
        if expansions > max_expansions:
            return None

        cx, cy = cur
        for dx, dy in dirs:
            nx, ny = cx + dx, cy + dy
            if not (0 <= nx < width and 0 <= ny < height):
                continue
            cell = grid[ny][nx]
            if not is_open(cell):
                continue
            if dx != 0 and dy != 0 and not (is_open(grid[cy][nx]) and is_open(grid[ny][cx])):
                continue
            nxt = (nx, ny)
            if step_cost_fn is not None:
                step_c = max(1e-6, float(step_cost_fn(cur, nxt, cell)))
            else:
                step_c = _SQRT2 if (dx != 0 and dy != 0) else 1.0
            cand_g = g_cur + step_c
            if cand_g < g_score.get(nxt, float("inf")) - 1e-12:
                g_score[nxt] = cand_g
                parent[nxt] = cur
                heapq.heappush(heap, (cand_g + _heuristic(nxt, dst, diagonals), cand_g, nxt))
    return None


def _line_of_sight(
    grid: Sequence[Sequence[Any]] | np.ndarray,
    a: tuple[int, int],
    b: tuple[int, int],
    is_open: Callable[[Any], bool],
) -> bool:
    """Supercover grid raycast checking every traversed cell between ``a`` and ``b``."""
    x, y, x1, y1 = a[0], a[1], b[0], b[1]
    dx, dy = abs(x1 - x), abs(y1 - y)
    sx, sy = (1 if x1 >= x else -1), (1 if y1 >= y else -1)
    err = dx - dy
    while True:
        if not is_open(grid[y][x]):
            return False
        if x == x1 and y == y1:
            return True
        e2 = 2 * err
        step_x, step_y = e2 > -dy, e2 < dx
        if step_x and step_y:
            if not (is_open(grid[y][x + sx]) and is_open(grid[y + sy][x])):
                return False
            err += dx - dy
            x += sx
            y += sy
        elif step_x:
            err -= dy
            x += sx
        else:
            err += dx
            y += sy


def simplify_waypoints(
    path: Sequence[tuple[int, int]],
    *,
    colinear_only: bool = True,
    grid: Sequence[Sequence[Any]] | np.ndarray | None = None,
    passable_fn: Callable[[Any], bool] | None = None,
) -> list[tuple[int, int]]:
    """Compress a grid path by dropping colinear points (and optional line-of-sight shortcuts)."""
    pts = [(int(p[0]), int(p[1])) for p in path]
    if len(pts) <= 2:
        return pts

    compressed = [pts[0]]
    for i in range(1, len(pts) - 1):
        ax, ay = compressed[-1]
        bx, by = pts[i]
        cx, cy = pts[i + 1]
        dx1, dy1, dx2, dy2 = bx - ax, by - ay, cx - bx, cy - by
        if not ((dx1 * dy2 == dy1 * dx2) and (dx1 * dx2 + dy1 * dy2 >= 0)):
            compressed.append(pts[i])
    compressed.append(pts[-1])

    if colinear_only or grid is None or len(compressed) <= 2:
        return compressed

    is_open = _default_passable if passable_fn is None else passable_fn
    los = [compressed[0]]
    anchor = 0
    while anchor < len(compressed) - 1:
        farthest = anchor + 1
        for cand in range(len(compressed) - 1, anchor + 1, -1):
            if _line_of_sight(grid, compressed[anchor], compressed[cand], is_open):
                farthest = cand
                break
        los.append(compressed[farthest])
        anchor = farthest
    return los


def grid_path_to_world(
    path: Sequence[tuple[int, int]],
    *,
    tile_w: float = 16.0,
    tile_h: float = 16.0,
    origin_x: float = 0.0,
    origin_y: float = 0.0,
    center: bool = True,
) -> tuple[tuple[float, float], ...]:
    """Convert grid ``(gx, gy)`` coordinates to world/pixel ``(x, y)`` tuples."""
    ox = float(origin_x) + (0.5 * float(tile_w) if center else 0.0)
    oy = float(origin_y) + (0.5 * float(tile_h) if center else 0.0)
    tw, th = float(tile_w), float(tile_h)
    return tuple((ox + float(gx) * tw, oy + float(gy) * th) for gx, gy in path)


def extract_guide_from_grid(
    grid: Sequence[Sequence[Any]] | np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
    *,
    tile_w: float = 16.0,
    tile_h: float = 16.0,
    origin_x: float = 0.0,
    origin_y: float = 0.0,
    center: bool = True,
    diagonals: bool = False,
    passable_fn: Callable[[Any], bool] | None = None,
    step_cost_fn: Callable[[tuple[int, int], tuple[int, int], Any], float] | None = None,
    simplify: bool = True,
    colinear_only: bool = True,
    max_expansions: int = 50000,
    snap_to_open: bool = True,
) -> GuidePolyline | None:
    """Plan a grid path with A* and return a world-space :class:`GuidePolyline`."""
    path = astar_grid(
        grid, start, goal, diagonals=diagonals, passable_fn=passable_fn,
        step_cost_fn=step_cost_fn, max_expansions=max_expansions, snap_to_open=snap_to_open,
    )
    if path is None:
        return None
    if simplify:
        path = simplify_waypoints(
            path, colinear_only=colinear_only, grid=None if colinear_only else grid, passable_fn=passable_fn
        )
    world_pts = grid_path_to_world(
        path, tile_w=tile_w, tile_h=tile_h, origin_x=origin_x, origin_y=origin_y, center=center
    )
    return GuidePolyline((world_pts[0], world_pts[0]) if len(world_pts) == 1 else world_pts)


__all__ = [
    "astar_grid", "extract_guide_from_grid", "grid_path_to_world", "nearest_open", "simplify_waypoints",
]
