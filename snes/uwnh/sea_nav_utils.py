"""Pure navigation utilities for UWNH sea navigation (no task state).

This module contains heading math, A* water pathfinding, route planning data
structures, and world-map utilities that are independent of the task runner.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from heapq import heappop, heappush
from pathlib import Path
import re
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

if TYPE_CHECKING:
    from .uwnh_state import UwnhState


PROJECT_DIR = Path(__file__).resolve().parent
REFERENCE_WORLD_MAP_PATH = (
    PROJECT_DIR / "maps" / "world_map_fatratknight_2160x1080.png"
)
WORLD_MAP_WIDTH = 2160
WORLD_MAP_HEIGHT = 1080

_HEADING_BY_VECTOR: dict[tuple[int, int], str] = {
    (0, -1): "N",
    (1, -1): "NE",
    (1, 0): "E",
    (1, 1): "SE",
    (0, 1): "S",
    (-1, 1): "SW",
    (-1, 0): "W",
    (-1, -1): "NW",
}
_VECTOR_BY_HEADING = {heading: vector for vector, heading in _HEADING_BY_VECTOR.items()}
_HEADING_ORDER = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
_MAX_ENVIRONMENT_BIAS = 2.0


def _normalize_port_ref(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def _wrap_dx(x1: int, x2: int, *, width: int = WORLD_MAP_WIDTH) -> int:
    direct = x2 - x1
    wrapped_minus = direct - width
    wrapped_plus = direct + width
    return min((direct, wrapped_minus, wrapped_plus), key=abs)


def world_distance(a: tuple[int, int], b: tuple[int, int]) -> float:
    dx = _wrap_dx(a[0], b[0])
    dy = b[1] - a[1]
    return float((dx * dx + dy * dy) ** 0.5)


def _quantize_heading(dx: int, dy: int) -> str | None:
    sx = 0 if dx == 0 else (1 if dx > 0 else -1)
    sy = 0 if dy == 0 else (1 if dy > 0 else -1)
    if sx == 0 and sy == 0:
        return None
    return _HEADING_BY_VECTOR[(sx, sy)]


def _rotate_heading(heading: str, steps: int) -> str:
    idx = _HEADING_ORDER.index(heading)
    return _HEADING_ORDER[(idx + steps) % len(_HEADING_ORDER)]


def _heading_vector(heading: str) -> tuple[int, int]:
    return _VECTOR_BY_HEADING[heading]


def estimate_environment_bias(
    previous_xy: tuple[int, int],
    current_xy: tuple[int, int],
    applied_heading: str,
) -> tuple[float, float]:
    """Estimate the wind/current drift that affected the last movement.

    We treat the commanded heading as the intended unit movement and measure the
    remaining delta as environment bias. This is intentionally approximate, but
    it gives the route task a reusable signal for compensating non-deterministic
    sea movement without relying on undocumented wind/current RAM fields.
    """

    observed_dx = _wrap_dx(previous_xy[0], current_xy[0])
    observed_dy = current_xy[1] - previous_xy[1]
    heading_dx, heading_dy = _heading_vector(applied_heading)
    bias_x = max(-_MAX_ENVIRONMENT_BIAS, min(_MAX_ENVIRONMENT_BIAS, observed_dx - heading_dx))
    bias_y = max(-_MAX_ENVIRONMENT_BIAS, min(_MAX_ENVIRONMENT_BIAS, observed_dy - heading_dy))
    return (float(bias_x), float(bias_y))


def choose_heading_for_target(
    current_xy: tuple[int, int],
    waypoint_xy: tuple[int, int],
    *,
    environment_bias: tuple[float, float] | None = None,
) -> str | None:
    """Choose the heading that most reduces distance to the waypoint.

    ``environment_bias`` is the estimated extra drift added to the ship's
    movement by wind/current. A zero or absent bias falls back to pure
    waypoint-following.
    """

    target_dx = _wrap_dx(current_xy[0], waypoint_xy[0])
    target_dy = waypoint_xy[1] - current_xy[1]
    fallback = _quantize_heading(target_dx, target_dy)
    if fallback is None:
        return None

    bias_x, bias_y = environment_bias or (0.0, 0.0)
    best_heading = fallback
    best_distance_sq: float | None = None

    for heading in _HEADING_ORDER:
        heading_dx, heading_dy = _heading_vector(heading)
        predicted_dx = heading_dx + bias_x
        predicted_dy = heading_dy + bias_y
        remaining_dx = target_dx - predicted_dx
        remaining_dy = target_dy - predicted_dy
        distance_sq = (remaining_dx * remaining_dx) + (remaining_dy * remaining_dy)
        if best_distance_sq is None or distance_sq < best_distance_sq:
            best_heading = heading
            best_distance_sq = distance_sq

    return best_heading


def has_free_sailing_signature(state: UwnhState) -> bool:
    return (
        state.port_rom_index == 255
        and state.world_x is not None
        and state.world_y is not None
        and state.sea_input_dir is not None
        and 0 <= state.sea_input_dir < 8
    )


def has_at_sea_transition_signature(state: UwnhState) -> bool:
    return bool(
        state.port_rom_index == 255
        and state.world_x is not None
        and state.world_y is not None
    )


def is_water_pixel(rgb: tuple[int, int, int]) -> bool:
    r, g, b = rgb
    if rgb == (0, 255, 255):
        return True
    return b >= 128 and r <= 32 and g <= 128


@lru_cache(maxsize=1)
def _load_reference_world_map() -> Image.Image:
    return Image.open(REFERENCE_WORLD_MAP_PATH).convert("RGB")


# Verified narrow river-channel / port-dot pixels that are navigable water
# in-game but clipped to land or obscured by port marker icons in the 1 px
# reference world map PNG.
_NAVIGABLE_CHANNEL_OVERRIDES: tuple[tuple[int, int], ...] = (
    # Lisbon harbor entrance (obscured by map port icon around (120, 358))
    (117, 360),
    (117, 359),
    (117, 358),
    (117, 357),
    (118, 358),
    # Seville Guadalquivir river mouth leading directly under Seville (142, 372) to (142, 374)
    (139, 375), (140, 375), (141, 375), (142, 375), (142, 374),
    # Athens harbor entrance (cast-off water at (323, 368); SE channel clears the port icon)
    (323, 368),
    (323, 369),
    (324, 369),
    (325, 370),
    (326, 371),
    # Amsterdam Zuiderzee entrance east of North Holland peninsula leading to Amsterdam (216, 248)
    (217, 248),
    (218, 248),
    (219, 248),
    (219, 247),
    (219, 246),
    (219, 245),
    # Bordeaux Gironde estuary entrance (obscured by coastline/icon around (170, 314))
    (168, 312),
    (169, 312),
    (169, 313),
    # Strait of Hormuz & Hormuz harbor approach (port icon at (520, 450))
    (518, 451), (519, 451), (518, 452), (519, 452), (520, 452),
    (519, 453), (520, 453), (518, 454), (519, 454), (518, 455), (519, 455),
    # Basra harbor approach (obscured by Basra port icon at (470, 426))
    (471, 426),
    (472, 427),
    (473, 427),
    (474, 427),
    (473, 428),
    (474, 428),
    # Macao river mouth: up the east bank, then west into the icon at (862, 474)
    (864, 475), (865, 476), (865, 475), (865, 474), (864, 474),
    # Rio de Janeiro harbor approach (south coast obscured by port icon at (2034, 824))
    (2034, 828),
    (2034, 827),
    (2034, 826),
    (2034, 825),
    # Panama Pacific harbor approach (south coast obscured by port icon at (1828, 600))
    (1828, 604),
    (1828, 603),
    (1828, 602),
    (1828, 601),
    # Mombasa east harbor approach (obscured by port icon at (414, 670))
    (418, 669),
    (417, 669),
    (416, 669),
    (416, 670),
    (415, 670),
    # Istanbul Bosphorus channel (cast-off at (354, 344) obscured by port icon)
    (354, 344),
    (354, 345),
    (353, 345),
    (353, 346),
    (352, 346),
    (352, 347),
    (351, 347),
    (351, 348),
    (351, 349),
    # Pernambuco SE harbor channel (cast-off at (2062, 723) obscured by port icon)
    (2062, 723),
    (2063, 723),
    (2064, 724),
    (2065, 724),
    (2066, 725),
    (2067, 725),
    # Copenhagen Oresund harbor channel from Kattegat (port icon at (254, 230))
    (257, 227),
    (257, 228),
    (256, 228),
    (256, 229),
    (255, 229),
    (255, 230),
    # Malacca Strait harbor approach (west/south coast obscured by port icon at (786, 606))
    (783, 605),
    (784, 605),
    (784, 606),
    (785, 606),
    (784, 607),
    (785, 607),
    (786, 607),
    # Luanda north bay harbor approach (port icon at (254, 704); south side is land)
    (251, 702),
    (252, 702),
    (253, 702),
    (253, 703),
    (254, 703),
    # Muscat north bay harbor approach (port icon at (532, 464))
    (531, 462),
    (532, 462),
    (532, 463),
    (533, 463),
    # Havana north harbor approach (port icon at (1816, 502) obscures open water directly north)
    (1815, 500),
    (1816, 500),
    (1817, 500),
    (1816, 501),
    (1817, 501),
    # Cayenne east harbor approach (port icon at (1996, 642) obscures open water directly east)
    (1998, 640),
    (1998, 641),
    (1998, 642),
    (1997, 641),
    (1997, 642),
    # San Jorge south harbor approach (port icon at (162, 596) obscures Gulf of Guinea directly south)
    (162, 597),
    (162, 598),
    (162, 599),
    (162, 600),
    (163, 597),
    (163, 598),
    (163, 599),
    (163, 600),
    # Sofala east harbor approach (port icon at (388, 762) obscures open water directly east)
    (390, 762), (391, 762), (392, 762), (391, 763), (392, 763),
    # Diu & d23 south coastal waters (red/magenta port+village icons obscure y=460..462;
    # leave (573..574, 460) out so d23 (572,458) anchors at (572,460), 4 tiles clear of Diu)
    (571, 460), (572, 460), (575, 460), (576, 460),
    (571, 461), (572, 461), (573, 461), (574, 461), (575, 461), (576, 461),
    (571, 462), (572, 462), (573, 462), (574, 462), (575, 462), (576, 462),
    # Bankao north harbor approach (port icon at (810, 628); SW cove is walled off)
    (810, 625), (811, 625), (810, 626), (811, 626), (810, 627), (811, 627),
    # Zeiton east harbor approach (port icon at (894, 454); SW candidate is tight pocket)
    (896, 454), (897, 454), (896, 455), (897, 455), (896, 456), (897, 456),
    # Mogadishu SE harbor approach (port icon at (454, 614))
    (456, 615), (457, 615), (455, 616), (456, 616),
    (457, 616), (455, 617), (456, 617), (457, 617),
    # Massawa east harbor approach south of Dahlak island (port icon at (426, 528))
    (428, 528), (429, 528), (428, 529), (429, 529), (429, 527), (430, 528),
    # Mecca SW harbor approach (port icon at (416, 488); NW candidate is walled off)
    (414, 489), (415, 489), (414, 490), (415, 490), (414, 491),
    # Sunda north harbor approach (port icon at (820, 666))
    (820, 663), (821, 663), (820, 664), (821, 664), (820, 665), (821, 665),
    # Dili north harbor approach (port icon at (934, 684))
    (934, 681), (935, 681), (934, 682), (935, 682), (934, 683), (935, 683),
    # Calicut west harbor approach (port icon at (628, 552))
    (625, 552), (626, 552), (627, 552), (625, 553), (626, 553), (627, 553),
    # Goa west harbor approach (port icon at (622, 536))
    (619, 536), (620, 536), (621, 536), (619, 537), (620, 537), (621, 537),
    # Nagasaki west harbor approach (port icon at (956, 402))
    (953, 403), (954, 403), (955, 403), (954, 402), (955, 402),
    # Bissau west harbor approach (port icon at (76, 546))
    (73, 546), (74, 546), (75, 546), (73, 547), (74, 547), (75, 547),
    # Sakai west harbor approach in Osaka Bay (port icon at (996, 390))
    (994, 390), (995, 390), (994, 391), (995, 391), (994, 392), (995, 392), (994, 393),
    # Amboa north harbor approach (port icon at (934, 652))
    (933, 650), (934, 650), (935, 650), (933, 651), (934, 651), (935, 651),
    # Bergen west harbor approach (port icon at (210, 192))
    (207, 192), (208, 192), (209, 192), (207, 193), (208, 193), (209, 193),
    # Barcelona south harbor approach (port icon at (194, 342))
    (194, 344), (195, 344), (194, 345), (195, 345), (194, 346), (195, 346),
    # Guatemala south harbor approach (port icon at (1768, 564))
    (1767, 566), (1768, 566), (1767, 567), (1768, 567), (1767, 568), (1768, 568),
    # Madeira north/NW harbor approach (island port icon at (74, 402) obscures y=399..406)
    (73, 399), (74, 399), (72, 400), (73, 400), (74, 400), (72, 401),
    # d31 (Tokyo Bay, (1010, 386)) south inlet obscured by village marker
    (1011, 388), (1011, 389), (1011, 390), (1011, 391),
)


@lru_cache(maxsize=1)
def _load_water_mask() -> bytes:
    arr = np.asarray(_load_reference_world_map(), dtype=np.uint8)
    r = arr[:, :, 0]
    g = arr[:, :, 1]
    b = arr[:, :, 2]
    water = ((r == 0) & (g == 255) & (b == 255)) | ((b >= 128) & (r <= 32) & (g <= 128))
    # Reference PNG has a 1-pixel non-water border at x=0 and x=W-1; heal the wrap seam.
    seam_water = water[:, 1] & water[:, -2]
    water[:, 0] = seam_water
    water[:, -1] = seam_water
    for x, y in _NAVIGABLE_CHANNEL_OVERRIDES:
        water[y, x] = True
    return water.tobytes()


@lru_cache(maxsize=1)
def _load_tight_mask() -> bytes:
    """Water tiles in no all-water 2x2 block: the ship is two tiles wide and often jams there."""
    water = np.frombuffer(_load_water_mask(), dtype=bool).reshape(WORLD_MAP_HEIGHT, WORLD_MAP_WIDTH)
    block = water & np.roll(water, -1, axis=1)
    block[:-1] &= block[1:].copy()
    block[-1] = False
    roomy = block | np.roll(block, 1, axis=1)
    roomy[1:] |= roomy[:-1].copy()
    return (water & ~roomy).tobytes()


def _pixel(x: int, y: int) -> tuple[int, int, int]:
    return _load_reference_world_map().getpixel((x % WORLD_MAP_WIDTH, y))


def _is_water_xy(x: int, y: int) -> bool:
    return bool(_load_water_mask()[y * WORLD_MAP_WIDTH + (x % WORLD_MAP_WIDTH)])


def nearest_water_candidates(
    x: int,
    y: int,
    *,
    max_radius: int = 8,
) -> tuple[tuple[int, int], ...]:
    water_mask = _load_water_mask()
    candidates: list[tuple[int, int]] = []
    for radius in range(max_radius + 1):
        for dy in range(-radius, radius + 1):
            ny = y + dy
            if not (0 <= ny < WORLD_MAP_HEIGHT):
                continue
            row_off = ny * WORLD_MAP_WIDTH
            for dx in range(-radius, radius + 1):
                nx = (x + dx) % WORLD_MAP_WIDTH
                if water_mask[row_off + nx]:
                    candidates.append((nx, ny))
        if candidates:
            break
    deduped: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for candidate in sorted(candidates, key=lambda item: world_distance((x, y), item)):
        if candidate in seen:
            continue
        deduped.append(candidate)
        seen.add(candidate)
    return tuple(deduped)


#: Added to a step at each end that lies in a tight tile (a straight step costs 10).
TIGHT_TILE_COST = 100

_NEIGHBOR_STEPS: tuple[tuple[int, int, int], ...] = tuple(
    (dx, dy, 14 if dx and dy else 10)
    for dx, dy in (_VECTOR_BY_HEADING[h] for h in _HEADING_ORDER)
)


def _astar_water_path_multi(
    starts: tuple[tuple[int, int], ...],
    goals: tuple[tuple[int, int], ...],
    avoid: frozenset[tuple[int, int]] = frozenset(),
) -> tuple[tuple[int, int], ...] | None:
    goal_set = set(goals)
    for start in starts:
        if start in goal_set:
            return (start,)

    water_mask = _load_water_mask()
    tight = _load_tight_mask()
    width = WORLD_MAP_WIDTH
    height = WORLD_MAP_HEIGHT
    inf = 10**18

    def h_to_goals(pt: tuple[int, int]) -> int:
        return int(min(world_distance(pt, g) for g in goals) * 10)

    def h_to_starts(pt: tuple[int, int]) -> int:
        return int(min(world_distance(pt, s) for s in starts) * 10)

    q_f: list[tuple[int, int, tuple[int, int]]] = []
    q_b: list[tuple[int, int, tuple[int, int]]] = []
    cost_f: dict[tuple[int, int], int] = {}
    cost_b: dict[tuple[int, int], int] = {}
    parent_f: dict[tuple[int, int], tuple[int, int] | None] = {}
    parent_b: dict[tuple[int, int], tuple[int, int] | None] = {}

    for s in starts:
        cost_f[s] = 0
        parent_f[s] = None
        heappush(q_f, (h_to_goals(s), 0, s))
    for g in goals:
        cost_b[g] = 0
        parent_b[g] = None
        heappush(q_b, (h_to_starts(g), 0, g))

    best_cost = inf
    meet: tuple[int, int] | None = None

    while q_f and q_b:
        if q_f[0][0] >= best_cost or q_b[0][0] >= best_cost:
            break

        if len(q_f) <= len(q_b):
            queue, cost_own, parent_own, cost_other, h_fn = q_f, cost_f, parent_f, cost_b, h_to_goals
        else:
            queue, cost_own, parent_own, cost_other, h_fn = q_b, cost_b, parent_b, cost_f, h_to_starts

        _prio, current_cost, current = heappop(queue)
        if current_cost != cost_own[current]:
            continue

        x, y = current
        leave_cost = TIGHT_TILE_COST if tight[y * width + x] else 0
        for dx, dy, move_cost in _NEIGHBOR_STEPS:
            ny = y + dy
            if not (0 <= ny < height):
                continue
            nx = (x + dx) % width
            neighbor = (nx, ny)
            if not water_mask[ny * width + nx] or (neighbor in avoid and neighbor not in goal_set):
                continue

            next_cost = current_cost + move_cost + leave_cost
            if tight[ny * width + nx]:
                next_cost += TIGHT_TILE_COST
            if next_cost >= cost_own.get(neighbor, inf):
                continue
            cost_own[neighbor] = next_cost
            parent_own[neighbor] = current

            other_cost = cost_other.get(neighbor)
            if other_cost is not None:
                total = next_cost + other_cost
                if total < best_cost:
                    best_cost = total
                    meet = neighbor

            heappush(queue, (next_cost + h_fn(neighbor), next_cost, neighbor))

    if meet is None:
        return None

    left: list[tuple[int, int]] = []
    node: tuple[int, int] | None = meet
    while node is not None:
        left.append(node)
        node = parent_f[node]
    left.reverse()

    right: list[tuple[int, int]] = []
    node = parent_b[meet]
    while node is not None:
        right.append(node)
        node = parent_b[node]

    return tuple(left + right)


def _astar_water_path(
    start: tuple[int, int],
    goal: tuple[int, int],
) -> tuple[tuple[int, int], ...] | None:
    return _astar_water_path_multi((start,), (goal,))


@dataclass(frozen=True)
class SeaRouteSegment:
    heading: str
    start: tuple[int, int]
    end: tuple[int, int]
    steps: int


@dataclass(frozen=True)
class PortRoutePlan:
    source_name: str
    source_index: int | None
    target_name: str
    target_index: int
    start_water: tuple[int, int]
    target_water: tuple[int, int]
    path: tuple[tuple[int, int], ...]
    segments: tuple[SeaRouteSegment, ...]


def compress_path_to_segments(
    path: tuple[tuple[int, int], ...],
) -> tuple[SeaRouteSegment, ...]:
    if len(path) < 2:
        return ()
    segments: list[SeaRouteSegment] = []
    current_heading: str | None = None
    current_start = path[0]
    steps = 0

    for prev, curr in zip(path, path[1:]):
        heading = _quantize_heading(_wrap_dx(prev[0], curr[0]), curr[1] - prev[1])
        if heading is None:
            continue
        if current_heading is None:
            current_heading = heading
            current_start = prev
            steps = 1
            continue
        if heading == current_heading:
            steps += 1
            continue
        segments.append(
            SeaRouteSegment(
                heading=current_heading,
                start=current_start,
                end=prev,
                steps=steps,
            )
        )
        current_heading = heading
        current_start = prev
        steps = 1

    if current_heading is not None:
        segments.append(
            SeaRouteSegment(
                heading=current_heading,
                start=current_start,
                end=path[-1],
                steps=steps,
            )
        )
    return tuple(segments)


def _resolve_port(port_ref: str) -> tuple[str, int, int, int]:
    from .map_config import PORT_BY_INDEX, PORT_BY_NAME

    lowered = _normalize_port_ref(port_ref)
    for name, (idx, x, y) in PORT_BY_NAME.items():
        if _normalize_port_ref(name) == lowered:
            display_name = PORT_BY_INDEX[idx][0]
            return display_name, idx, x, y
    raise KeyError(f"Unknown port reference: {port_ref}")


def plan_route_to_world_xy(
    start_xy: tuple[int, int],
    target_xy: tuple[int, int],
    *,
    start_name: str = "Current position",
    target_name: str = "Target",
    water_search_radius: int = 12,
    avoid: frozenset[tuple[int, int]] = frozenset(),
) -> PortRoutePlan:
    """Plan an A* water route from ``start_xy`` to the nearest water tile by ``target_xy``."""
    start_candidates = nearest_water_candidates(*start_xy, max_radius=water_search_radius)
    target_candidates = nearest_water_candidates(*target_xy, max_radius=water_search_radius)
    if not start_candidates:
        raise ValueError(f"No navigable water found near start point {start_xy}")
    if not target_candidates:
        raise ValueError(f"No navigable water found near {target_name} {target_xy}")

    best_path = _astar_water_path_multi(start_candidates[:12], target_candidates[:12], avoid)
    if best_path is None:
        raise ValueError(
            f"Could not find a water route from {start_name} {start_xy} to {target_name} {target_xy}"
        )

    return PortRoutePlan(
        source_name=start_name,
        source_index=None,
        target_name=target_name,
        target_index=-1,
        start_water=best_path[0],
        target_water=best_path[-1],
        path=best_path,
        segments=compress_path_to_segments(best_path),
    )


def plan_route_between_points(
    start_xy: tuple[int, int],
    target_port_ref: str,
    *,
    start_name: str = "Current position",
    start_index: int | None = None,
    water_search_radius: int = 8,
    avoid: frozenset[tuple[int, int]] = frozenset(),
) -> PortRoutePlan:
    target_name, target_index, target_x, target_y = _resolve_port(target_port_ref)

    start_candidates = nearest_water_candidates(*start_xy, max_radius=water_search_radius)
    target_candidates = nearest_water_candidates(target_x, target_y, max_radius=water_search_radius)
    if not start_candidates:
        raise ValueError(f"No navigable water found near start point {start_xy}")
    if not target_candidates:
        raise ValueError(f"No navigable water found near target port {target_name}")

    best_path = _astar_water_path_multi(start_candidates[:12], target_candidates[:12], avoid)
    if best_path is None:
        raise ValueError(
            f"Could not find a water route from {start_name} {start_xy} to {target_name}"
        )

    start_water, target_water = best_path[0], best_path[-1]
    return PortRoutePlan(
        source_name=start_name,
        source_index=start_index,
        target_name=target_name,
        target_index=target_index,
        start_water=start_water,
        target_water=target_water,
        path=best_path,
        segments=compress_path_to_segments(best_path),
    )


def plan_route_between_ports(source_port_ref: str, target_port_ref: str) -> PortRoutePlan:
    source_name, source_index, source_x, source_y = _resolve_port(source_port_ref)
    return plan_route_between_points(
        (source_x, source_y),
        target_port_ref,
        start_name=source_name,
        start_index=source_index,
    )


def plan_route_from_path(
    path: tuple[tuple[int, int], ...],
    target_port_ref: str,
    *,
    start_name: str = "Recorded route",
    start_index: int | None = None,
    water_search_radius: int = 8,
) -> PortRoutePlan:
    if not path:
        raise ValueError("Observed path is empty")
    target_name, target_index, target_x, target_y = _resolve_port(target_port_ref)
    target_candidates = nearest_water_candidates(target_x, target_y, max_radius=water_search_radius)
    if not target_candidates:
        raise ValueError(f"No navigable water found near target port {target_name}")

    start_water = path[0]
    target_water = min(target_candidates, key=lambda item: world_distance(path[-1], item))
    return PortRoutePlan(
        source_name=start_name,
        source_index=start_index,
        target_name=target_name,
        target_index=target_index,
        start_water=start_water,
        target_water=target_water,
        path=path,
        segments=compress_path_to_segments(path),
    )
