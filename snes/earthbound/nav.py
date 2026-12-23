"""EarthBound (SNES) overworld pathfinding, collision decoding, and directional steering.

Combines static USA v1.0 ROM map-block tables with live WRAM TILE_COLLISION_BUFFER
($7FF800) for exact global A*, and falls back to live toroidal WRAM collision
($7EE000) for tight local NPC/door maneuvers.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from retro_harness.tilemap import astar_grid

from snes.earthbound.ram import (
    ADDR_MUSHROOMIZATION_MODIFIER,
    ADDR_MUSHROOMIZATION_TIMER,
    ADDR_MUSHROOMIZED_WALKING_FLAG,
    ADDR_PLAYER_INTANGIBILITY_FRAMES,
    ADDR_PSI_TELEPORT_DESTINATION,
    Snapshot,
    collision_byte,
    extract_walkability_grid,
    read_entities,
    u16,
)

# Static ROM map block tables (USA v1.0, verified 1089/1089 against live WRAM $7EE000)
_MAP_LOW_OFF = (0x160000, 0x162800, 0x165000, 0x168000, 0x16A800, 0x16D000, 0x170000, 0x172800)
_MAP_HI_OFF = (0x175000, 0x178000)
_MAP_COL_TABLE = 0x180000
_WRAM_TCB_OFF = 0x1F800  # TILE_COLLISION_BUFFER at $7FF800 (1024 x u16)

# Special oversized NPC sprite footprints in 8px tiles: sprite_id -> (rx, ry)
_LARGE_NPC_FOOTPRINTS: dict[int, tuple[int, int]] = {
    199: (2, 0),  # Police barricade
    272: (3, 3),  # Boogey Tent boss trigger extends 2 tiles south of origin
    377: (3, 1),  # Police car
}

_MUSHROOM_INV_MAP: tuple[dict[str, str], ...] = (
    {"UP": "UP", "DOWN": "DOWN", "LEFT": "LEFT", "RIGHT": "RIGHT"},
    {"DOWN": "RIGHT", "UP": "LEFT", "LEFT": "DOWN", "RIGHT": "UP"},
    {"LEFT": "RIGHT", "RIGHT": "LEFT", "UP": "DOWN", "DOWN": "UP"},
    {"UP": "RIGHT", "DOWN": "LEFT", "RIGHT": "DOWN", "LEFT": "UP"},
)

DIR_TO_BUTTON: dict[int, tuple[str, ...]] = {
    0: ("UP",),
    2: ("RIGHT",),
    4: ("DOWN",),
    6: ("LEFT",),
}


def unscramble_mushroom(ram: bytes, held: tuple[str, ...]) -> tuple[str, ...]:
    """Invert EarthBound's active mushroomization D-pad rotation during overworld movement."""
    if not held or u16(ram, ADDR_MUSHROOMIZED_WALKING_FLAG) == 0:
        return held
    mod = u16(ram, ADDR_MUSHROOMIZATION_MODIFIER) & 3
    if u16(ram, ADDR_MUSHROOMIZATION_TIMER) == 0:
        mod = (mod + 1) & 3
    if mod == 0:
        return held
    inv = _MUSHROOM_INV_MAP[mod]
    return tuple(inv.get(b, b) for b in held)


def dir_buttons(dx: float, dy: float, deadzone: float = 2.0) -> tuple[str, ...]:
    """Return 8-directional D-pad tuple pointing toward ``(dx, dy)``."""
    out: list[str] = []
    if dx < -deadzone:
        out.append("LEFT")
    elif dx > deadzone:
        out.append("RIGHT")
    if dy < -deadzone:
        out.append("UP")
    elif dy > deadzone:
        out.append("DOWN")
    return tuple(out)


def steer_towards(ram: bytes, snap: Snapshot, aim_x: int, aim_y: int) -> tuple[str, ...]:
    """Steer toward ``(aim_x, aim_y)``, enforcing cardinal alignment on ropes/ladders."""
    dx, dy = aim_x - snap.leader_x, aim_y - snap.leader_y
    # Ropes/ladders (0x10 without 0x80 door-solid bit) require cardinal centering + pure UP/DOWN.
    # ebsrc WALKING_STYLE: LADDER=7, ROPE=8 (note: 10 is SLOWEST, e.g. Lost Underworld miniature/swamp).
    on_ladder = (
        (collision_byte(ram, snap.leader_x >> 3, snap.leader_y >> 3) & 0x90) == 0x10
        or (collision_byte(ram, aim_x >> 3, aim_y >> 3) & 0x90) == 0x10
        or snap.walking_style in (7, 8)
    )
    if on_ladder and abs(dy) > 4:
        if abs(dx) > 6 and snap.walking_style not in (7, 8):
            return ("LEFT",) if dx < 0 else ("RIGHT",)
        return ("UP",) if dy < 0 else ("DOWN",)
    return dir_buttons(dx, dy)


class Navigator:
    """Global ROM-collision A* + local WRAM A* waypoint planner."""

    def __init__(self, rom: bytes):
        self.rom = rom
        self.path_cache: list[tuple[int, int]] = []
        self.path_target = (0, 0)  # target the cached global path was planned for
        self.wp_frame = -999
        self.global_path_frame = -999

    def reset(self) -> None:
        self.path_cache = []
        self.wp_frame = -999
        self.global_path_frame = -999

    def plan_global_path(
        self,
        ram: bytes,
        snap: Snapshot,
        target_x: int,
        target_y: int,
        *,
        pad_tiles: int = 96,
        ignore_npc_id: int | None = None,
        avoid_enemies: bool = False,
    ) -> list[tuple[int, int]] | None:
        """Compute an exact global A* pixel path using ROM map blocks + live WRAM $7FF800."""
        sx_t, sy_t = snap.leader_x >> 3, snap.leader_y >> 3
        gx_t, gy_t = target_x >> 3, target_y >> 3
        x0 = max(0, min(sx_t, gx_t) - pad_tiles)
        y0 = max(0, min(sy_t, gy_t) - pad_tiles)
        x1 = min(1023, max(sx_t, gx_t) + pad_tiles)
        y1 = min(1279, max(sy_t, gy_t) + pad_tiles)
        w, h = x1 - x0 + 1, y1 - y0 + 1

        tcb = np.frombuffer(ram, dtype="<u2", count=1024, offset=_WRAM_TCB_OFF)
        rom = self.rom
        grid = np.zeros((h, w), dtype=bool)
        special = np.zeros((h, w), dtype=bool)
        for ty in range(y0, y1 + 1):
            by = ty >> 2
            row_low_off = _MAP_LOW_OFF[by & 7] + ((by >> 3) << 8)
            row_hi_off = _MAP_HI_OFF[(by >> 2) & 1] + ((by >> 3) << 8)
            hi_shift = (by & 3) * 2
            sub_y = (ty & 3) * 4
            gy_i = ty - y0
            for bx in range(x0 >> 2, (x1 >> 2) + 1):
                bid = (((rom[row_hi_off + bx] >> hi_shift) & 3) << 8) | rom[row_low_off + bx]
                c_base = _MAP_COL_TABLE + int(tcb[bid]) + sub_y
                tx_start = max(x0, bx << 2)
                tx_end = min(x1, (bx << 2) + 3)
                for tx in range(tx_start, tx_end + 1):
                    col = rom[c_base + (tx & 3)]
                    is_spec = (col & 0x10) != 0
                    grid[gy_i, tx - x0] = ((col & 0x80) == 0) or is_spec
                    special[gy_i, tx - x0] = is_spec

        solid_terrain = ~grid
        near = np.zeros_like(grid, dtype=bool)
        near[1:, :] |= solid_terrain[:-1, :]
        near[:-1, :] |= solid_terrain[1:, :]
        near[:, 1:] |= solid_terrain[:, :-1]
        near[:, :-1] |= solid_terrain[:, 1:]
        near[1:, 1:] |= solid_terrain[:-1, :-1]
        near[1:, :-1] |= solid_terrain[:-1, 1:]
        near[:-1, 1:] |= solid_terrain[1:, :-1]
        near[:-1, :-1] |= solid_terrain[1:, 1:]

        # Exact 2x2 tile (16x16px) player hitbox grid on terrain
        wide2 = np.zeros_like(grid, dtype=bool)
        wide2[1:, 1:] = grid[:-1, :-1] & grid[:-1, 1:] & grid[1:, :-1] & grid[1:, 1:]
        wide2 |= special
        sx2 = min(max(((snap.leader_x + 4) >> 3) - x0, 0), w - 1)
        sy2 = min(max(((snap.leader_y + 4) >> 3) - y0, 0), h - 1)
        gx2 = min(max(((target_x + 4) >> 3) - x0, 0), w - 1)
        gy2 = min(max(((target_y + 4) >> 3) - y0, 0), h - 1)

        # Skip enemy avoidance while intangible (note: PSI Teleport alpha freezes enemies in place, not intangible!)
        effective_avoid = avoid_enemies and u16(ram, ADDR_PLAYER_INTANGIBILITY_FRAMES) < 20
        in_early_lu = (
            2100 <= snap.leader_x <= 3200
            and 2200 <= snap.leader_y <= 3300
            and bool(snap.party)
            and snap.party[0].level < 25
        )
        in_magicant = 5000 <= snap.leader_x <= 6250 and 3550 <= snap.leader_y <= 4100
        e_rad = 5 if in_early_lu else (4 if in_magicant else 2)
        e_pen = 900.0 if in_early_lu else (600.0 if in_magicant else 220.0)
        default_npc_fp = (1, 1) if snap.leader_x >= 6300 else (2, 1)
        enemy_cost = np.zeros((h, w), dtype=bool)
        npc_cost = np.zeros((h, w), dtype=bool)
        for ent in read_entities(ram):
            if ent.slot >= 23 or ent.npc_id == 0xFFFF:
                continue
            if ignore_npc_id is not None and ent.npc_id == ignore_npc_id:
                continue
            ex, ey = ((ent.x + 4) >> 3) - x0, ((ent.y + 4) >> 3) - y0
            if ent.enemy_id not in (0, 0xFFFF):
                if effective_avoid:
                    # 5x5 tile box keeps narrow corridors open; wider 11x11 in early Lv14 Lost Underworld
                    for dy in range(-e_rad, e_rad + 1):
                        for dx in range(-e_rad, e_rad + 1):
                            tx_e, ty_e = ex + dx, ey + dy
                            if 0 <= tx_e < w and 0 <= ty_e < h:
                                enemy_cost[ty_e, tx_e] = True
                continue
            if math.hypot(ent.x - target_x, ent.y - target_y) <= 6.0:
                continue
            rx, ry = _LARGE_NPC_FOOTPRINTS.get(ent.sprite_id, default_npc_fp)
            for dy in range(-ry, ry + 1):
                for dx in range(-rx, rx + 1):
                    tx_e, ty_e = ex + dx, ey + dy
                    if 0 <= tx_e < w and 0 <= ty_e < h and (tx_e, ty_e) != (sx_t - x0, sy_t - y0):
                        npc_cost[ty_e, tx_e] = True

        def _make_cost(mask: np.ndarray, gx: int, gy: int, *, diag_pen: float, near_pen: float, npc_pen: float):
            def _cost(a: tuple[int, int], b: tuple[int, int], _v: Any) -> float:
                if a[0] != b[0] and a[1] != b[1]:
                    if not mask[a[1], b[0]] or not mask[b[1], a[0]]:
                        return diag_pen
                bx, by = b
                c = near_pen if near[by, bx] else 1.0
                if npc_cost[by, bx]:
                    c += npc_pen
                if special[by, bx] and (abs(bx - gx) > 4 or abs(by - gy) > 4):
                    c += 500.0
                if enemy_cost[by, bx]:
                    c += e_pen
                return c

            return _cost

        path2 = astar_grid(
            wide2,
            (sx2, sy2),
            (gx2, gy2),
            diagonals=True,
            passable_fn=lambda v: bool(v),
            step_cost_fn=_make_cost(wide2, gx2, gy2, diag_pen=60.0, near_pen=4.0, npc_pen=600.0),
            max_expansions=45000,
            snap_to_open=True,
        )
        if path2 and len(path2) >= 2:
            return [((x0 + px) * 8, (y0 + py) * 8) for px, py in path2]

        gx1, gy1 = gx_t - x0, gy_t - y0
        path = astar_grid(
            grid,
            (sx_t - x0, sy_t - y0),
            (gx1, gy1),
            diagonals=True,
            passable_fn=lambda v: bool(v),
            step_cost_fn=_make_cost(grid, gx1, gy1, diag_pen=250.0, near_pen=6.0, npc_pen=240.0),
            max_expansions=120000,
            snap_to_open=True,
        )
        if not path or len(path) < 2:
            return None
        return [((x0 + px) * 8, (y0 + py) * 8) for px, py in path]

    def plan_waypoint(
        self,
        ram: bytes,
        snap: Snapshot,
        frame: int,
        target_x: int,
        target_y: int,
        *,
        radius_tiles: int = 20,
        ignore_npc_id: int | None = None,
        force_replan: bool = False,
        avoid_enemies: bool = False,
        avoid_npcs: bool = False,
    ) -> tuple[int, int] | None:
        """Steer along a global ROM-collision A* path when far, falling back to local WRAM A* when stuck."""
        if math.hypot(target_x - snap.leader_x, target_y - snap.leader_y) > 24.0:
            age = frame - self.global_path_frame
            in_early_lu = (
                2100 <= snap.leader_x <= 3200
                and 2200 <= snap.leader_y <= 3300
                and bool(snap.party)
                and snap.party[0].level < 25
            )
            max_age = (16 if in_early_lu else 30) if avoid_enemies else 120
            # A cached path for another target, or one we are nowhere near (door, teleport), steers into walls: drop it.
            if self.path_cache and (
                math.hypot(target_x - self.path_target[0], target_y - self.path_target[1]) > 64.0
                or min(math.hypot(px - snap.leader_x, py - snap.leader_y) for px, py in self.path_cache) > 160.0
            ):
                self.path_cache = []
                self.global_path_frame = -999
                age = frame - self.global_path_frame
            if (force_replan and age >= 16) or (not self.path_cache and age >= 60) or age >= max_age:
                gpath = self.plan_global_path(
                    ram, snap, target_x, target_y, ignore_npc_id=ignore_npc_id, avoid_enemies=avoid_enemies
                )
                if gpath is None and abs(target_x - snap.leader_x) < 2000 and abs(target_y - snap.leader_y) < 2000:
                    gpath = self.plan_global_path(
                        ram,
                        snap,
                        target_x,
                        target_y,
                        pad_tiles=192,
                        ignore_npc_id=ignore_npc_id,
                        avoid_enemies=avoid_enemies,
                    )
                self.global_path_frame = frame
                if gpath:
                    self.path_cache = gpath
                    self.path_target = (target_x, target_y)
            if self.path_cache:
                best_i = min(
                    range(len(self.path_cache)),
                    key=lambda i: (self.path_cache[i][0] - snap.leader_x) ** 2 + (self.path_cache[i][1] - snap.leader_y) ** 2,
                )
                if force_replan:
                    # Drop into local WRAM A* toward a 48px lookahead point to route cleanly around blocking NPCs
                    for pt in self.path_cache[best_i + 1 :]:
                        if math.hypot(pt[0] - snap.leader_x, pt[1] - snap.leader_y) >= 48.0:
                            target_x, target_y = pt
                            break
                    else:
                        target_x, target_y = self.path_cache[-1]
                else:
                    for pt in self.path_cache[best_i + 1 :]:
                        if math.hypot(pt[0] - snap.leader_x, pt[1] - snap.leader_y) >= 10.0:
                            return pt
                    return self.path_cache[-1]

        grid, otx, oty = extract_walkability_grid(ram, snap.leader_x, snap.leader_y, radius_tiles=radius_tiles)
        size = grid.shape[0]
        sx = (snap.leader_x >> 3) - otx
        sy = (snap.leader_y >> 3) - oty
        effective_local_avoid = avoid_enemies and u16(ram, ADDR_PLAYER_INTANGIBILITY_FRAMES) < 20
        for ent in read_entities(ram):
            if ent.slot >= 23 or ent.npc_id == 0xFFFF:
                continue
            if ignore_npc_id is not None and ent.npc_id == ignore_npc_id:
                continue
            if ent.enemy_id not in (0, 0xFFFF) and not effective_local_avoid:
                continue
            if ent.enemy_id in (0, 0xFFFF) and math.hypot(ent.x - target_x, ent.y - target_y) <= 6.0:
                continue
            ex = (ent.x >> 3) - otx
            ey = (ent.y >> 3) - oty
            if 0 <= ex < size and 0 <= ey < size and (ex, ey) != (sx, sy):
                grid[ey, ex] = False
                if (avoid_npcs or force_replan) and ent.enemy_id in (0, 0xFFFF):
                    rx, ry = _LARGE_NPC_FOOTPRINTS.get(ent.sprite_id, (1, 1))
                    for ndy in range(-ry, ry + 1):
                        for ndx in range(-rx, rx + 1):
                            nx, ny = ex + ndx, ey + ndy
                            if 0 <= nx < size and 0 <= ny < size and (nx, ny) != (sx, sy):
                                grid[ny, nx] = False

        gx = min(max((target_x >> 3) - otx, 1), size - 2)
        gy = min(max((target_y >> 3) - oty, 1), size - 2)
        solid = ~grid
        near_wall = np.zeros_like(grid, dtype=bool)
        near_wall[1:, :] |= solid[:-1, :]
        near_wall[:-1, :] |= solid[1:, :]
        near_wall[:, 1:] |= solid[:, :-1]
        near_wall[:, :-1] |= solid[:, 1:]

        safe = grid.copy()
        safe[:, 1:] &= ~solid[:, :-1]
        safe[:, :-1] &= ~solid[:, 1:]
        safe[1:, :] &= ~solid[:-1, :]
        safe[:-1, :] &= ~solid[1:, :]

        def _cost(a: tuple[int, int], b: tuple[int, int], _v: Any) -> float:
            if a[0] != b[0] and a[1] != b[1]:
                if not grid[a[1], b[0]] or not grid[b[1], a[0]]:
                    return 200.0
            return 6.0 if near_wall[b[1], b[0]] else 1.0

        path = astar_grid(safe, (sx, sy), (gx, gy), diagonals=True, passable_fn=lambda v: bool(v), max_expansions=4000, snap_to_open=True)
        if not path or len(path) < 2:
            path = astar_grid(grid, (sx, sy), (gx, gy), diagonals=True, passable_fn=lambda v: bool(v), step_cost_fn=_cost, max_expansions=4000, snap_to_open=True)
        if not path or len(path) < 2:
            return None
        for wx, wy in path[1:]:
            px, py = (otx + wx) * 8 + 4, (oty + wy) * 8 + 4
            if math.hypot(px - snap.leader_x, py - snap.leader_y) >= 10.0:
                return (px, py)
        wx, wy = path[-1]
        return ((otx + wx) * 8 + 4, (oty + wy) * 8 + 4)
