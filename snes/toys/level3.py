"""Level 3 (The Warehouse) hazard masks and targeted reactive combat policies for Toys (SNES)."""

from __future__ import annotations

from typing import Any

import numpy as np

from retro_harness.reference_follow import GuidePolyline
from toys.policy import _best_walkable_chord, _dirs_to_chord, _evasion_vector
from toys.ram import (
    HDL_CAM_BOMB,
    HDL_HELICOPTER,
    HDL_JEEP_GUARD,
    HDL_JEEP_TURN,
    HDL_L3_GUNNER,
    HDL_L3_TURRET,
    HDL_OUTER_TANK,
    HDL_TANK_GUARD,
    LEVEL3_CAMERA_POSITIONS,
    Entity,
    has_line_of_sight,
    is_walkable_px,
    plan_path,
    read_snapshot,
    scan_entities,
)


def make_l3_hazard_grid(
    shape: tuple[int, int],
    cam_status: tuple[int, ...],
    *,
    include_tank_fire_zone: bool = True,
) -> np.ndarray:
    """Build 16x16 electrified floor + optional tank-fire hazard mask for all 6 Level 3 cameras."""
    h, w = shape
    haz = np.zeros((h, w), dtype=np.uint8)
    ys = np.arange(h) * 16 + 8
    xs = np.arange(w) * 16 + 8
    gx, gy = np.meshgrid(xs, ys)

    # Cam 0 (504, 128) & Cam 1 (2040, 128): top-wall triangles (poles y=60)
    for idx in (0, 1):
        stat = cam_status[idx] if idx < len(cam_status) else 0
        if stat >= 2:
            continue
        cx, cy = LEVEL3_CAMERA_POSITIONS[idx]
        dy = np.maximum(0, gy - 60)
        haz[(gy >= 44) & (gy < cy + 72) & ((np.abs(gx - cx) + dy) <= 216)] = 1
        if include_tank_fire_zone and stat == 0:
            haz[(np.abs(gx - cx) <= 195) & (gy < cy + 128)] = 1
            haz[(np.abs(gx - cx) <= 48) & (gy < cy + 172)] = 1

    # Cam 2 (2200, 940): mid-right alcove (pole at 2192, 896; 0 inner tanks)
    if (cam_status[2] if len(cam_status) > 2 else 0) < 2:
        dy = np.maximum(0, gy - 896)
        haz[(gy >= 880) & (gy <= 1040) & ((np.abs(gx - 2192) + dy) <= 150)] = 1

    # Cam 3 (632, 1196): freestanding mid-left full diamond (3 inner tanks at y=1156..1232)
    stat3 = cam_status[3] if len(cam_status) > 3 else 0
    if stat3 < 2:
        haz[(np.abs(gx - 632) + np.abs(gy - 1196) * 1.45) <= 172] = 1
        if include_tank_fire_zone and stat3 == 0:
            haz[(np.abs(gx - 632) <= 165) & (gy >= 1112) & (gy <= 1300)] = 1

    # Cam 4 (504, 1896) & Cam 5 (2040, 1896): bottom-wall triangles (poles y=1996)
    for idx in (4, 5):
        stat = cam_status[idx] if idx < len(cam_status) else 0
        if stat >= 2:
            continue
        cx, cy = LEVEL3_CAMERA_POSITIONS[idx]
        dy = np.maximum(0, 1996 - gy)
        haz[(gy <= 2012) & (gy > cy - 88) & ((np.abs(gx - cx) + dy) <= 216)] = 1
        if include_tank_fire_zone and stat == 0:
            haz[(np.abs(gx - cx) <= 195) & (gy > cy - 132)] = 1
            haz[(np.abs(gx - cx) <= 48) & (gy > cy - 160)] = 1

    return haz


class TargetedKitePolicy:
    """Handler-filtered reactive Peanut Gun kiter for mixed Level 3 camera defender packs.

    Evades all active hostile threats (including Jeeps' 120 px horizontal gun lane) while
    focusing strictly on ``only_handlers`` (or all active non-tank defenders when None).
    Uses exact paired-shadow Y for airborne Balloons (``88:E5CA``) and Helicopters (``88:8160``).
    """

    def __init__(
        self,
        cam_index: int,
        patrol_anchors: tuple[tuple[int, int], ...],
        *,
        solid_grid: np.ndarray,
        hazard_grid: np.ndarray | None = None,
        only_handlers: frozenset[tuple[int, int]] | None = None,
        prefer_side: str | None = None,  # "L" (stand left of target), "R", or None
        dodge_dist: float = 48.0,
        bomb_dodge_dist: float = 56.0,
        jeep_safe_dx: float = 126.0,
        fire_period: int = 5,
    ) -> None:
        self.cam_index = int(cam_index)
        self.patrol_anchors = patrol_anchors
        self.solid_grid = solid_grid
        self.hazard_grid = hazard_grid
        self.walk_grid = (solid_grid | hazard_grid) if hazard_grid is not None else solid_grid
        self.only_handlers = only_handlers
        self.prefer_side = prefer_side.upper() if prefer_side else None
        self.dodge_dist = float(dodge_dist)
        self.bomb_dodge_dist = float(bomb_dodge_dist)
        self.jeep_safe_dx = float(jeep_safe_dx)
        self.fire_period = int(fire_period)
        self._patrol_idx = 0
        self._nav_guide: GuidePolyline | None = None
        self._nav_goal: tuple[int, int] | None = None
        self._nav_wp = 0
        self._nav_frame = -999
        self._prev_pos: dict[int, tuple[int, int, int]] = {}
        self._vel: dict[int, tuple[float, float]] = {}
        self._last_face: str = ""
        self._turn_frames: int = 0

    def _update_vel(self, ents: list[Entity], frame: int) -> None:
        seen = set()
        for e in ents:
            seen.add(e.slot)
            prev = self._prev_pos.get(e.slot)
            if prev is not None and frame > prev[2]:
                dt = float(frame - prev[2])
                if dt <= 8.0 and abs(e.x - prev[0]) < 40 and abs(e.y - prev[1]) < 40:
                    vx, vy = (e.x - prev[0]) / dt, (e.y - prev[1]) / dt
                    ovx, ovy = self._vel.get(e.slot, (vx, vy))
                    self._vel[e.slot] = (0.5 * ovx + 0.5 * vx, 0.5 * ovy + 0.5 * vy)
                else:
                    self._vel[e.slot] = (0.0, 0.0)
            self._prev_pos[e.slot] = (e.x, e.y, frame)
        for stale in list(self._prev_pos):
            if stale not in seen:
                self._prev_pos.pop(stale, None)
                self._vel.pop(stale, None)

    def _nearest_safe(self, x: int, y: int) -> tuple[int, int]:
        wg = self.walk_grid
        if is_walkable_px(wg, float(x), float(y)):
            return (x, y)
        for r in range(1, 14):
            d = r * 16
            for ox, oy in ((-d, 0), (d, 0), (0, d), (0, -d), (-d, d), (d, d), (-d, -d), (d, -d)):
                if is_walkable_px(wg, float(x + ox), float(y + oy)):
                    return (x + ox, y + oy)
        return (x, y)

    def _astar(self, px: float, py: float, goal: tuple[int, int], frame: int) -> str:
        sg = self._nearest_safe(goal[0], goal[1])
        age = frame - self._nav_frame
        if self._nav_goal is None or age >= 40 or (age >= 15 and abs(self._nav_goal[0] - sg[0]) + abs(self._nav_goal[1] - sg[1]) > 64):
            self._nav_guide = plan_path(self.walk_grid, self._nearest_safe(int(px), int(py)), sg)
            self._nav_goal = sg
            self._nav_wp = 0
            self._nav_frame = frame
        if self._nav_guide is None:
            return _best_walkable_chord(px, py, sg[0] - px, sg[1] - py, self.walk_grid)
        pts = self._nav_guide.points
        while self._nav_wp < len(pts) - 1:
            wx, wy = pts[self._nav_wp]
            if abs(wx - px) <= 18.0 and abs(wy - py) <= 18.0:
                self._nav_wp += 1
            else:
                break
        tx, ty = pts[self._nav_wp]
        return _dirs_to_chord(tx - px, ty - py, deadzone=5.0)

    def _track(self, chord: str) -> str:
        if "R" in chord:
            self._last_face = "R"
        elif "L" in chord:
            self._last_face = "L"
        elif "U" in chord or "D" in chord:
            self._last_face = ""
        return chord

    def __call__(self, ram: bytes | memoryview, frame: int, ctx: Any = None) -> str:
        snap = read_snapshot(ram)
        px, py = snap.x, snap.y
        cam_stat = snap.cam_status[self.cam_index] if self.cam_index < len(snap.cam_status) else 0
        ents = [e for e in scan_entities(ram) if e.slot >= 2 and e.flags != 0]
        self._update_vel(ents, frame)

        # 1. Immediately leave hazard cells.
        if self.hazard_grid is not None and not is_walkable_px(self.hazard_grid, float(px), float(py)):
            sx, sy = self._nearest_safe(px, py)
            return self._track(_dirs_to_chord(sx - px, sy - py, deadzone=2.0))

        # 2. Multi-threat evasion (respects Jeep 120px gun lane & close bombs/enemies).
        ev = _evasion_vector(
            ents,
            float(px),
            float(py),
            dodge_dist=self.dodge_dist,
            bomb_dodge_dist=self.bomb_dodge_dist,
            solid_grid=self.solid_grid,
            cam_status=snap.cam_status,
            lane_only_ground=False,
            velocities=self._vel,
            jeep_front_safe_dx=self.jeep_safe_dx,
        )
        if ev is not None:
            return self._track(_best_walkable_chord(float(px), float(py), ev[0], ev[1], self.walk_grid))

        # 3. Pick best matching defender for this camera.
        cands: list[tuple[float, Entity]] = []
        for e in ents:
            if not e.is_camera_defender or e.cam_index != self.cam_index:
                continue
            if cam_stat == 0 and e.handler == HDL_TANK_GUARD:
                continue
            if self.only_handlers is not None and e.handler not in self.only_handlers:
                continue
            los = has_line_of_sight(self.solid_grid, float(px), max(0.0, float(py) - 16.0), float(e.x), max(0.0, float(e.ground_y) - 16.0))
            dist = float(abs(e.x - px) + abs(e.ground_y - py))
            cands.append((dist + e.hp * 12.0 + (0.0 if los else 1000.0), e))

        if not cands:
            anc = self.patrol_anchors[self._patrol_idx % len(self.patrol_anchors)]
            if abs(anc[0] - px) <= 32 and abs(anc[1] - py) <= 32 and len(self.patrol_anchors) > 1:
                self._patrol_idx = (self._patrol_idx + 1) % len(self.patrol_anchors)
                anc = self.patrol_anchors[self._patrol_idx]
            return self._track(self._astar(float(px), float(py), anc, frame))

        cands.sort(key=lambda item: item[0])
        tgt = cands[0][1]
        is_bal = tgt.handler == HDL_CAM_BOMB
        is_heli = tgt.handler == HDL_HELICOPTER
        is_jeep = tgt.handler in (HDL_JEEP_GUARD, HDL_JEEP_TURN)
        is_otank = tgt.handler == HDL_OUTER_TANK

        ex = tgt.x
        ey = tgt.shadow_y if (is_bal and tgt.shadow_y > 0) else tgt.y
        vx, vy = self._vel.get(tgt.slot, (0.0, 0.0))

        if is_bal:
            min_dx, max_dx, aim_y_off, lead, y_tol = 40, 68, 16, 6.0, 12
        elif is_heli:
            min_dx, max_dx, aim_y_off, lead, y_tol = 44, 76, 22, 8.0, 12
        elif is_jeep:
            approaching = ((ex - px) * vx) < -0.25
            receding = ((ex - px) * vx) > 0.25
            if approaching:
                min_dx, max_dx, aim_y_off, lead, y_tol = 132, 158, 16, 0.0, 12
            elif receding:
                min_dx, max_dx, aim_y_off, lead, y_tol = 52, 78, 16, 0.0, 12
            else:
                min_dx, max_dx, aim_y_off, lead, y_tol = 92, 116, 16, 0.0, 12
        elif is_otank or tgt.handler in (HDL_L3_TURRET, HDL_L3_GUNNER):
            min_dx, max_dx, aim_y_off, lead, y_tol = 80, 122, 16, 10.0, 14
        else:
            min_dx, max_dx, aim_y_off, lead, y_tol = 74, 108, 16, 8.0, 12

        pred_x = int(round(ex + vx * lead))
        pred_y = int(round(ey + vy * (lead * 0.5)))
        goal_y = pred_y + aim_y_off
        if not is_walkable_px(self.solid_grid, float(px), float(goal_y)):
            goal_y = min(goal_y, int(self.solid_grid.shape[0] * 16 - 56))
        mid_dx = (min_dx + max_dx) // 2
        if self.prefer_side == "L":
            goal_x = pred_x - mid_dx
        elif self.prefer_side == "R":
            goal_x = pred_x + mid_dx
        else:
            lx, rx = pred_x - mid_dx, pred_x + mid_dx
            lok = is_walkable_px(self.walk_grid, float(lx), float(goal_y))
            rok = is_walkable_px(self.walk_grid, float(rx), float(goal_y))
            if lok and not rok:
                goal_x = lx
            elif rok and not lok:
                goal_x = rx
            else:
                goal_x = lx if abs(px - lx) <= abs(px - rx) else rx

        raw_dx = ex - px
        dy_aim = goal_y - py
        face = "R" if raw_dx >= 0 else "L"
        away = "L" if face == "R" else "R"

        if abs(dy_aim) <= y_tol and (min_dx - 4) <= abs(raw_dx) <= (max_dx + 6):
            if abs(dy_aim) > 6:
                return self._track("U" if dy_aim < 0 else "D")
            if (frame % self.fire_period) < 2:
                return self._track(f"{face}+A")
            if is_jeep and ((ex - px) * vx) < -0.25 and abs(raw_dx) < 150:
                sx = -16.0 if away == "L" else 16.0
                if is_walkable_px(self.walk_grid, float(px) + sx, float(py)):
                    return self._track(away)
            if abs(raw_dx) < min_dx + 6:
                sx = -16.0 if away == "L" else 16.0
                if is_walkable_px(self.walk_grid, float(px) + sx, float(py)):
                    return self._track(away)
            return "-"

        if abs(goal_x - px) + abs(goal_y - py) > 72 and not has_line_of_sight(self.walk_grid, float(px), float(py), float(goal_x), float(goal_y)):
            return self._track(self._astar(float(px), float(py), (goal_x, goal_y), frame))
        return self._track(_best_walkable_chord(float(px), float(py), float(goal_x - px), float(goal_y - py), self.walk_grid, probe_px=12.0))
