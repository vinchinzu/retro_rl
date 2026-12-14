"""Compact reactive closed-loop controllers for Toys: Let the Toy Wars Begin! (SNES).

Designed for ``retro_harness.segments.run_policy`` and ``retro_harness.search.race_params``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from retro_harness.reference_follow import GuidePolyline
from toys.ram import (
    HDL_HEALTH_PICKUP,
    HDL_JEEP_GUARD,
    HDL_JEEP_TURN,
    HDL_TANK_GUARD,
    HDL_WALKING_BOMB,
    LEVEL1_CAMERA_POSITIONS,
    Entity,
    has_line_of_sight,
    is_walkable_px,
    plan_path,
    read_minigame_snapshot,
    read_snapshot,
    scan_entities,
)

# 8 compass directions: (chord, ux, uy)
_DIRS_8: tuple[tuple[str, float, float], ...] = (
    ("U", 0.0, -1.0),
    ("D", 0.0, 1.0),
    ("L", -1.0, 0.0),
    ("R", 1.0, 0.0),
    ("U+L", -0.7071, -0.7071),
    ("U+R", 0.7071, -0.7071),
    ("D+L", -0.7071, 0.7071),
    ("D+R", 0.7071, 0.7071),
)


def snapshot_dict(ram: bytes | memoryview) -> dict[str, Any]:
    """Compact JSON-serializable telemetry snapshot for FailurePack capture."""
    snap = read_snapshot(ram)
    return {
        "x": snap.x,
        "y": snap.y,
        "lives": snap.lives,
        "power": snap.power,
        "selected_toy": snap.selected_toy,
        "paused": snap.paused,
        "cams_destroyed": snap.cams_destroyed,
        "cams_total": snap.cams_total,
        "cam_status": list(snap.cam_status),
        "cam_defenders": list(snap.cam_defenders),
        "defenders_left": snap.total_defenders_left,
    }


def _dirs_to_chord(dx: float, dy: float, deadzone: float = 6.0) -> str:
    parts: list[str] = []
    if dy < -deadzone:
        parts.append("U")
    elif dy > deadzone:
        parts.append("D")
    if dx < -deadzone:
        parts.append("L")
    elif dx > deadzone:
        parts.append("R")
    return "+".join(parts) if parts else "-"


def _best_walkable_chord(
    px: float,
    py: float,
    vx: float,
    vy: float,
    solid_grid: np.ndarray | None,
    probe_px: float = 20.0,
) -> str:
    """Pick the 8-way direction most aligned with ``(vx, vy)`` that stays walkable."""
    if solid_grid is None:
        return _dirs_to_chord(vx, vy, deadzone=2.0)
    best_chord = "-"
    best_score = -1e9
    for ch, ux, uy in _DIRS_8:
        dot = ux * vx + uy * vy
        ok = is_walkable_px(solid_grid, px + ux * probe_px, py + uy * probe_px)
        score = dot + (0.0 if ok else -1000.0)
        if score > best_score:
            best_score = score
            best_chord = ch
    return best_chord


def _evasion_vector(
    entities: list[Entity],
    px: float,
    py: float,
    *,
    dodge_dist: float,
    bomb_dodge_dist: float,
    solid_grid: np.ndarray | None = None,
    cam_status: tuple[int, ...] = (),
) -> tuple[float, float] | None:
    """Compute repulsive escape vector away from all immediate threats on Leslie's floor plane.

    All entity sprite Y coordinates sit ~16 px above ground level, while Leslie's ``py`` is at
    his feet; thus ``(py - 16) - ent.y`` is the exact floor-plane vertical separation.
    """
    ref_y = py - 16.0
    rx, ry = 0.0, 0.0
    triggered = False
    for ent in entities:
        if not ent.is_hostile:
            continue
        is_bomb = ent.handler == HDL_WALKING_BOMB
        # Jeep machine-gun telegraph (spr 0x0144/0x0145/0x014A) & Tank cannon telegraph (spr >= 0x01D8):
        # stepping horizontally away out of range dodges the shot cleanly.
        jeep_firing = (
            ent.handler in (HDL_JEEP_GUARD, HDL_JEEP_TURN)
            and ent.sprite_id in (0x0144, 0x0145, 0x014A)
        )
        tank_active = (
            ent.handler == HDL_TANK_GUARD
            and (ent.cam_index < 0 or ent.cam_index >= len(cam_status) or cam_status[ent.cam_index] >= 1)
        )
        tank_firing = tank_active and ent.sprite_id >= 0x01D8
        ranged_threat = jeep_firing or tank_firing
        rad_x = 124.0 if ranged_threat else (bomb_dodge_dist if is_bomb else dodge_dist)
        rad_y = 22.0 if ranged_threat else (bomb_dodge_dist if is_bomb else max(28.0, dodge_dist * 0.72))
        dx = px - float(ent.x)
        dy = ref_y - float(ent.y)
        if abs(dx) >= rad_x or abs(dy) >= rad_y:
            continue
        dist2 = dx * dx + dy * dy + 1.0
        # Only check wall LOS for distant threats; close threats inside dilated edges must always trigger evasion.
        if solid_grid is not None and dist2 > 44.0 * 44.0 and not has_line_of_sight(solid_grid, px, py, float(ent.x), float(ent.y)):
            continue
        triggered = True
        dist = dist2 ** 0.5
        w = rad_x / dist
        ux, uy = dx / dist, dy / dist
        if ranged_threat:
            # Step horizontally away from the firing Jeep/Tank out of hitscan range.
            ux = 3.0 if dx >= 0.0 else -3.0
            uy = 0.6 if (dy >= 0.0 and (solid_grid is None or is_walkable_px(solid_grid, px, py + 24.0))) else 0.0
        elif not is_bomb:
            up_ok = solid_grid is None or is_walkable_px(solid_grid, px, py - 24.0)
            dn_ok = solid_grid is None or is_walkable_px(solid_grid, px, py + 24.0)
            if up_ok and not dn_ok:
                uy = -3.0
            elif dn_ok and not up_ok:
                uy = 3.0
            else:
                uy = 2.8 if dy >= 0.0 else -2.8
        rx += ux * w
        ry += uy * w
    if not triggered:
        return None
    if abs(rx) < 0.05 and abs(ry) < 0.05:
        ry = 1.0
    return (rx, ry)


@dataclass
class NavParams:
    """Interpretable knobs for A* waypoint navigation."""

    waypoint_tol: float = 18.0
    deadzone: float = 6.0
    dodge_radius: float = 42.0
    bomb_dodge_radius: float = 54.0
    goal_bias: float = 0.45


class GuideNavPolicy:
    """Follows a world-space :class:`GuidePolyline` while sidestepping bombs and hazards."""

    def __init__(
        self,
        guide: GuidePolyline,
        params: NavParams | None = None,
        *,
        solid_grid: np.ndarray | None = None,
    ) -> None:
        self.points = guide.points
        self.params = params or NavParams()
        self.solid_grid = solid_grid
        self.wp_index = 0

    def __call__(self, ram: bytes | memoryview, frame: int, ctx: Any = None) -> str:
        snap = read_snapshot(ram)
        px, py = float(snap.x), float(snap.y)
        p = self.params

        while self.wp_index < len(self.points) - 1:
            wx, wy = self.points[self.wp_index]
            if abs(wx - px) <= p.waypoint_tol and abs(wy - py) <= p.waypoint_tol:
                self.wp_index += 1
            else:
                break

        tx, ty = self.points[self.wp_index]
        gx, gy = tx - px, ty - py
        gnorm = (gx * gx + gy * gy) ** 0.5 + 1e-6

        if p.dodge_radius > 0:
            ents = scan_entities(ram)
            ev = _evasion_vector(
                ents,
                px,
                py,
                dodge_dist=p.dodge_radius,
                bomb_dodge_dist=max(p.dodge_radius, p.bomb_dodge_radius),
                solid_grid=self.solid_grid,
                cam_status=snap.cam_status,
            )
            if ev is not None:
                # Project evasion to avoid reversing straight backward along corridor; prefer sidestep + forward.
                gux, guy = gx / gnorm, gy / gnorm
                ev_norm = (ev[0] * ev[0] + ev[1] * ev[1]) ** 0.5 + 1e-6
                eux, euy = ev[0] / ev_norm, ev[1] / ev_norm
                dot = eux * gux + euy * guy
                if dot < 0.0:
                    eux -= dot * gux
                    euy -= dot * guy
                vx = eux + gux * p.goal_bias
                vy = euy + guy * p.goal_bias
                return _best_walkable_chord(px, py, vx, vy, self.solid_grid)

        return _dirs_to_chord(gx, gy, deadzone=p.deadzone)


@dataclass
class CombatParams:
    """Interpretable Peanut Gun combat knobs (verified: 4 px/f flight, lands at dx≈96..106, dy=-16)."""

    aim_y_offset: int = 16  # Leslie stands ~16px below enemy so peanut shadow aligns with enemy Y
    min_dx: int = 74
    max_dx: int = 108
    y_tol: int = 8
    lead_frames: float = 18.0
    fire_period: int = 5
    fire_hold: int = 2
    dodge_dist: int = 38
    bomb_dodge_dist: int = 52
    health_seek_dist: int = 220


class DefenderCombatPolicy:
    """Wall-aware reactive Peanut Gun combat policy for clearing a Security Camera's defenders.

    Prioritizes line-of-sight outer patrolling guards while ``cam_status == 0``, then navigates
    around walls via A* to engage remaining guards and activated inner tanks when
    ``cam_status == 1``. Evades all nearby threats (especially Walking Bombs) around Leslie's
    torso hitbox and collects nearby health drops when damaged.
    """

    def __init__(
        self,
        cam_index: int,
        patrol_anchor: tuple[int, int],
        params: CombatParams | None = None,
        *,
        solid_grid: np.ndarray | None = None,
        hazard_grid: np.ndarray | None = None,
        patrol_anchors: tuple[tuple[int, int], ...] | None = None,
    ) -> None:
        self.cam_index = int(cam_index)
        self.patrol_anchor = patrol_anchor
        self.patrol_anchors = patrol_anchors or (patrol_anchor,)
        self.params = params or CombatParams()
        self.solid_grid = solid_grid
        self.hazard_grid = hazard_grid
        self.walk_grid = (
            (solid_grid | hazard_grid)
            if (solid_grid is not None and hazard_grid is not None)
            else solid_grid
        )
        self.last_facing: str = "R"
        self._nav_guide: GuidePolyline | None = None
        self._nav_goal: tuple[int, int] | None = None
        self._nav_wp: int = 0
        self._nav_frame: int = -999
        self._patrol_idx: int = 0
        self._prev_pos: dict[int, tuple[int, int, int]] = {}
        self._vel: dict[int, tuple[float, float]] = {}

    def _update_velocities(self, entities: list[Entity], frame: int) -> None:
        active_slots = set()
        for ent in entities:
            active_slots.add(ent.slot)
            prev = self._prev_pos.get(ent.slot)
            if prev is not None and frame > prev[2]:
                dt = float(frame - prev[2])
                if dt <= 8.0 and abs(ent.x - prev[0]) < 40 and abs(ent.y - prev[1]) < 40:
                    vx = (ent.x - prev[0]) / dt
                    vy = (ent.y - prev[1]) / dt
                    ovx, ovy = self._vel.get(ent.slot, (vx, vy))
                    self._vel[ent.slot] = (0.5 * ovx + 0.5 * vx, 0.5 * ovy + 0.5 * vy)
                else:
                    self._vel[ent.slot] = (0.0, 0.0)
            self._prev_pos[ent.slot] = (ent.x, ent.y, frame)
        for stale in list(self._prev_pos):
            if stale not in active_slots:
                self._prev_pos.pop(stale, None)
                self._vel.pop(stale, None)

    def _pick_target(
        self,
        entities: list[Entity],
        px: int,
        py: int,
        cam_status: int,
    ) -> tuple[Entity | None, bool]:
        candidates: list[tuple[float, bool, Entity]] = []
        for ent in entities:
            if not ent.is_camera_defender or ent.cam_index != self.cam_index:
                continue
            if cam_status == 0 and ent.handler == HDL_TANK_GUARD:
                continue
            # Evaluate LOS 16 px higher to undo Leslie's feet-lip shift in extract_solid_grid_16:
            # peanuts fly over row-11 wall lips while true walls (y=208..255) still block LOS.
            los = (
                True
                if self.solid_grid is None
                else has_line_of_sight(
                    self.solid_grid, float(px), max(0.0, float(py) - 16.0), float(ent.x), max(0.0, float(ent.y) - 16.0)
                )
            )
            dist = float(abs(ent.x - px) + abs(ent.y - py))
            # Finish same-room / LOS targets before crossing around glass walls, and strongly favor
            # wounded targets so they die before scrolling off-screen and resetting HP.
            score = dist + float(ent.hp) * 22.0 + (0.0 if los else 1200.0)
            candidates.append((score, los, ent))
        if not candidates:
            return None, False
        candidates.sort(key=lambda item: item[0])
        return candidates[0][2], candidates[0][1]

    def _nearest_safe_xy(self, x: int, y: int) -> tuple[int, int]:
        wg = self.walk_grid
        if wg is None or is_walkable_px(wg, float(x), float(y)):
            return (x, y)
        # Search outward in 16px rings for nearest non-wall, non-hazard cell (preferring horizontal shift).
        for r in range(1, 14):
            d = r * 16
            for ox, oy in ((-d, 0), (d, 0), (-d, 16), (d, 16), (-d, -16), (d, -16), (0, d), (0, -d)):
                if is_walkable_px(wg, float(x + ox), float(y + oy)):
                    return (x + ox, y + oy)
        return (x, y)

    def _follow_astar(self, px: float, py: float, goal: tuple[int, int], frame: int) -> str:
        wg = self.walk_grid
        if wg is None:
            return _dirs_to_chord(goal[0] - px, goal[1] - py, deadzone=6.0)
        safe_goal = self._nearest_safe_xy(goal[0], goal[1])
        age = frame - self._nav_frame
        replan = (
            (self._nav_goal is None)
            or (age >= 45)
            or (
                age >= 15
                and (abs(self._nav_goal[0] - safe_goal[0]) + abs(self._nav_goal[1] - safe_goal[1]) > 64)
            )
        )
        if replan:
            self._nav_guide = plan_path(wg, (int(px), int(py)), safe_goal)
            if self._nav_guide is None:
                # Target may sit behind an impassable camera hazard diamond; route to a reachable patrol vantage.
                for anc in self.patrol_anchors:
                    if abs(anc[0] - px) + abs(anc[1] - py) < 40:
                        continue
                    g = plan_path(wg, (int(px), int(py)), self._nearest_safe_xy(anc[0], anc[1]))
                    if g is not None:
                        # Prefer an anchor on the same vertical side as the target (e.g. upper bay left vantage).
                        if (anc[1] < 208) == (goal[1] < 208):
                            self._nav_guide = g
                            break
                        if self._nav_guide is None:
                            self._nav_guide = g
            self._nav_goal = safe_goal
            self._nav_wp = 0
            self._nav_frame = frame
        if self._nav_guide is None:
            return _best_walkable_chord(px, py, safe_goal[0] - px, safe_goal[1] - py, wg)
        pts = self._nav_guide.points
        while self._nav_wp < len(pts) - 1:
            wx, wy = pts[self._nav_wp]
            if abs(wx - px) <= 18.0 and abs(wy - py) <= 18.0:
                self._nav_wp += 1
            else:
                break
        tx, ty = pts[self._nav_wp]
        return _dirs_to_chord(tx - px, ty - py, deadzone=5.0)

    def _pick_firing_goal(self, px: int, py: int, ex: int, ey: int) -> tuple[int, int]:
        p = self.params
        mid_dx = (p.min_dx + p.max_dx) // 2
        ideal_y = ey + p.aim_y_offset
        left_x = ex - mid_dx
        right_x = ex + mid_dx
        wg = self.walk_grid
        if wg is not None:
            left_ok = is_walkable_px(wg, float(left_x), float(ideal_y))
            right_ok = is_walkable_px(wg, float(right_x), float(ideal_y))
            if not left_ok and not right_ok:
                # Try small Y shifts or stepping just outside an electrified camera diamond.
                for adj_y in (0, -14, 14, -24):
                    for cand_x in (left_x, right_x, left_x - 24, right_x + 24, left_x - 48, right_x + 48):
                        if is_walkable_px(wg, float(cand_x), float(ideal_y + adj_y)):
                            return (cand_x, ideal_y + adj_y)
                return self._nearest_safe_xy(left_x if abs(px - left_x) <= abs(px - right_x) else right_x, ideal_y)
            if left_ok and not right_ok:
                return (left_x, ideal_y)
            if right_ok and not left_ok:
                return (right_x, ideal_y)
        goal_x = left_x if abs(px - left_x) <= abs(px - right_x) else right_x
        return (goal_x, ideal_y)

    def __call__(self, ram: bytes | memoryview, frame: int, ctx: Any = None) -> str:
        snap = read_snapshot(ram)
        px, py = snap.x, snap.y
        cam_stat = snap.cam_status[self.cam_index] if self.cam_index < len(snap.cam_status) else 0
        p = self.params
        entities = scan_entities(ram)
        self._update_velocities(entities, frame)

        # 1. If Leslie somehow stepped onto an electrified camera hazard tile, immediately exit it.
        if self.hazard_grid is not None and not is_walkable_px(self.hazard_grid, float(px), float(py)):
            sx, sy = self._nearest_safe_xy(px, py)
            return _dirs_to_chord(sx - px, sy - py, deadzone=2.0)

        # 2. Multi-threat evasion (Walking Bombs, Jeeps, and even inactive Tanks hurt on contact).
        ev = _evasion_vector(
            entities,
            float(px),
            float(py),
            dodge_dist=float(p.dodge_dist),
            bomb_dodge_dist=float(p.bomb_dodge_dist),
            solid_grid=self.solid_grid,
            cam_status=snap.cam_status,
        )
        if ev is not None:
            move = _best_walkable_chord(float(px), float(py), ev[0], ev[1], self.walk_grid)
            if "R" in move:
                self.last_facing = "R"
            elif "L" in move:
                self.last_facing = "L"
            return move

        # 2. Opportunistic health pickup if damaged and safely reachable.
        if snap.power < 5 and p.health_seek_dist > 0:
            for ent in entities:
                if ent.handler == HDL_HEALTH_PICKUP:
                    dist = abs(ent.x - px) + abs(ent.y - py)
                    if dist <= p.health_seek_dist and (
                        self.solid_grid is None
                        or has_line_of_sight(self.solid_grid, float(px), float(py), float(ent.x), float(ent.y))
                    ):
                        return _dirs_to_chord(ent.x - px, ent.y - py, deadzone=4.0)

        # 3. Select best active defender for this camera.
        target, has_los = self._pick_target(entities, px, py, cam_stat)
        if target is None:
            anchor = self.patrol_anchors[self._patrol_idx % len(self.patrol_anchors)]
            if abs(anchor[0] - px) <= 32 and abs(anchor[1] - py) <= 32 and len(self.patrol_anchors) > 1:
                self._patrol_idx = (self._patrol_idx + 1) % len(self.patrol_anchors)
                anchor = self.patrol_anchors[self._patrol_idx]
            return self._follow_astar(float(px), float(py), anchor, frame)

        ex, ey = target.x, target.y
        if not has_los and self.solid_grid is not None:
            move = self._follow_astar(float(px), float(py), (ex, ey), frame)
            if "R" in move:
                self.last_facing = "R"
            elif "L" in move:
                self.last_facing = "L"
            return move

        vx, vy = self._vel.get(target.slot, (0.0, 0.0))
        pred_x = int(round(ex + vx * p.lead_frames))
        pred_y = int(round(ey + vy * (p.lead_frames * 0.5)))
        goal_x, goal_y = self._pick_firing_goal(px, py, pred_x, pred_y)
        raw_dx = ex - px
        dx = pred_x - px
        dy_aim = goal_y - py
        face = "R" if raw_dx >= 0 else "L"
        in_y = abs(dy_aim) <= p.y_tol
        in_x = p.min_dx <= abs(dx) <= p.max_dx
        # Pre-fire when an approaching target is in intercept range (peanut lands at dx≈104 in 20f,
        # while a 2 px/f approaching Jeep covers 40px -> fire starting at raw_dx <= 156 to stunlock
        # before its 118px machine-gun triggers!).
        approaching = (raw_dx * vx) < -0.25
        in_approach_fire = approaching and (p.dodge_dist + 8) <= abs(raw_dx) <= 156

        if in_y and (in_x or in_approach_fire):
            slot = frame % p.fire_period
            if self.last_facing != face:
                self.last_facing = face
                return face
            y_adj = "U" if dy_aim < -4 else ("D" if dy_aim > 4 else "")
            if slot < p.fire_hold:
                parts = [c for c in (y_adj, face if slot == 0 else "", "A") if c]
                return "+".join(parts)
            return y_adj or "-"

        move = _best_walkable_chord(
            float(px), float(py), float(goal_x - px), float(goal_y - py), self.walk_grid, probe_px=12.0
        )
        if abs(goal_x - px) <= 4 and abs(goal_y - py) <= 4:
            move = "-"
        if "R" in move:
            self.last_facing = "R"
        elif "L" in move:
            self.last_facing = "L"
        if abs(dy_aim) <= p.y_tol + 10 and (p.min_dx - 16) <= abs(raw_dx) <= (p.max_dx + 32) and face == self.last_facing:
            if (frame % p.fire_period) < p.fire_hold:
                return f"{move}+A" if move != "-" else "A"
        return move


@dataclass
class BaySniperParams:
    """Interpretable knobs for sniping camera-bay guards outside the electric floor perimeter."""

    stand_dx: int = 78
    x_base: int = 1775
    slope: float = 1.35
    x_cap: int = 1928
    fire_period: int = 5
    dodge_dx: int = 50
    fire_max: int = 148
    y_clamp_lo: int = 108
    y_clamp_hi: int = 196
    y_tol: int = 10


class BaySniperPolicy:
    """Snipes outer patrolling guards inside a Security Camera bay from the safe blue floor.

    Respects the isometric electric border ``safe_x_max(y)`` and steps left immediately on
    Jeep machine-gun telegraphs (``spr in {0x0144, 0x0145, 0x014A}``) or close threats.
    """

    def __init__(
        self,
        cam_index: int = 0,
        params: BaySniperParams | None = None,
        *,
        bay_y_max: int = 220,
        pole_y: int = 60,
        wait_pos: tuple[int, int] = (1860, 152),
    ) -> None:
        self.cam_index = int(cam_index)
        self.params = params or BaySniperParams()
        self.bay_y_max = int(bay_y_max)
        self.pole_y = int(pole_y)
        self.wait_pos = wait_pos
        self.facing: str = "R"

    def safe_x_max(self, y: int) -> int:
        p = self.params
        return min(p.x_cap, int(p.x_base + max(0, y - self.pole_y) * p.slope))

    def __call__(self, ram: bytes | memoryview, frame: int, ctx: Any = None) -> str:
        snap = read_snapshot(ram)
        px, py = snap.x, snap.y
        cam_stat = snap.cam_status[self.cam_index] if self.cam_index < len(snap.cam_status) else 0
        ents = scan_entities(ram)
        p = self.params

        smax = self.safe_x_max(py)
        if px > smax:
            self.facing = "L"
            return "L"

        for ent in ents:
            if not ent.is_hostile or ent.y > self.bay_y_max:
                continue
            dx = ent.x - px
            dy = (py - 16) - ent.y
            if ent.handler == HDL_WALKING_BOMB and abs(dx) < 52 and abs(dy) < 52:
                return _dirs_to_chord(px - ent.x, (py - 16) - ent.y, deadzone=2.0)
            jeep_gun = ent.handler in (HDL_JEEP_GUARD, HDL_JEEP_TURN) and ent.sprite_id in (0x0144, 0x0145, 0x014A)
            tank_gun = cam_stat >= 1 and ent.handler == HDL_TANK_GUARD and ent.sprite_id >= 0x01D8
            if (jeep_gun or tank_gun) and 0 < dx < 126 and abs(dy) < 26:
                self.facing = "L"
                return "L"
            if abs(dx) < p.dodge_dx and abs(dy) < 26 and (cam_stat >= 1 or ent.handler != HDL_TANK_GUARD):
                self.facing = "L"
                return "L"

        cands: list[tuple[int, Entity]] = []
        for ent in ents:
            if not ent.is_camera_defender or ent.cam_index != self.cam_index or ent.y > self.bay_y_max:
                continue
            if cam_stat == 0 and ent.handler == HDL_TANK_GUARD:
                continue
            cands.append((ent.hp * 25 + abs(ent.x - px), ent))
        if not cands:
            return _dirs_to_chord(self.wait_pos[0] - px, self.wait_pos[1] - py, deadzone=6.0)
        cands.sort(key=lambda item: item[0])
        tgt = cands[0][1]

        goal_y = min(p.y_clamp_hi, max(p.y_clamp_lo, tgt.y + 16))
        goal_x = min(self.safe_x_max(goal_y) - 4, tgt.x - p.stand_dx)
        dx = tgt.x - px
        dy = goal_y - py

        if abs(dy) <= p.y_tol and (p.dodge_dx - 6) <= dx <= p.fire_max:
            if self.facing != "R":
                self.facing = "R"
                return "R"
            y_adj = "U" if dy < -3 else ("D" if dy > 3 else "")
            x_adj = "R" if (px < goal_x - 6 and px < smax - 4) else ("L" if px > goal_x + 12 else "")
            if (frame % p.fire_period) < 2:
                parts = [c for c in (y_adj, x_adj or ("R" if frame % p.fire_period == 0 else ""), "A") if c]
                return "+".join(parts)
            return "+".join(c for c in (y_adj, x_adj) if c) or "-"

        mv = _dirs_to_chord(goal_x - px, dy, deadzone=4.0)
        if "R" in mv:
            self.facing = "R"
        elif "L" in mv:
            self.facing = "L"
        return mv


@dataclass
class TankKiteParams:
    """Knobs exploiting verified ROM ``$80:A9EA`` 120 px tank cannon max range vs peanut intercept."""

    safe_dx: int = 124
    fire_min: int = 121
    fire_max: int = 144
    fire_period: int = 5
    y_tol: int = 10
    turn_x: int = 1440
    x_base: int = 1775
    slope: float = 1.35
    x_cap: int = 1920


class TankKitePolicy:
    """Kites activated inner green tanks at ``|dx| ≈ 120..142`` (outside their 120 px cannon range).

    Per verified ROM routine ``$80:A9EA``, tank horizontal shots only hit within ``|dx| <= 120``
    and diagonal shots within ``|dx| <= 80``, whereas Peanut Gun projectiles intercept approaching
    tanks cleanly from ``dx ∈ [112, 142]``.
    """

    def __init__(
        self,
        cam_index: int = 0,
        params: TankKiteParams | None = None,
        *,
        pole_y: int = 60,
        wait_pos: tuple[int, int] = (1860, 150),
    ) -> None:
        self.cam_index = int(cam_index)
        self.params = params or TankKiteParams()
        self.pole_y = int(pole_y)
        self.wait_pos = wait_pos

    def __call__(self, ram: bytes | memoryview, frame: int, ctx: Any = None) -> str:
        snap = read_snapshot(ram)
        px, py = snap.x, snap.y
        ents = scan_entities(ram)
        p = self.params
        l_y = ents[0].y if ents and ents[0].slot == 0 else (py - 14)

        for ent in ents:
            if ent.handler == HDL_WALKING_BOMB and abs(ent.x - px) < 52 and abs(ent.y - l_y) < 52:
                return _dirs_to_chord(px - ent.x, l_y - ent.y, deadzone=2.0)

        tanks = [e for e in ents if e.handler == HDL_TANK_GUARD and e.cam_index == self.cam_index and e.hp > 0]
        if not tanks:
            return _dirs_to_chord(self.wait_pos[0] - px, self.wait_pos[1] - py, deadzone=6.0)

        smax = min(p.x_cap, int(p.x_base + max(0, py - self.pole_y) * p.slope))
        if px > smax:
            return "L"

        tanks.sort(key=lambda e: (abs(e.x - px) + e.hp * 8))
        tgt = tanks[0]
        nearest = min(tanks, key=lambda e: abs(e.x - px))
        dx_near = nearest.x - px
        dx = tgt.x - px
        goal_y = min(176, max(76, tgt.y + 16))
        dy = goal_y - py
        face = "R" if dx >= 0 else "L"

        if abs(dy) <= p.y_tol and p.fire_min <= abs(dx) <= p.fire_max and abs(dx_near) >= p.safe_dx - 6:
            if (frame % p.fire_period) < 2:
                y_adj = "U" if dy < -4 else ("D" if dy > 4 else "")
                return "+".join(c for c in (y_adj, face, "A") if c)
            if abs(dx_near) < p.safe_dx + 6 and px > p.turn_x:
                y_adj = "U" if dy < -4 else ("D" if dy > 4 else "")
                h = "L" if dx_near >= 0 else "R"
                return "+".join(c for c in (y_adj, h) if c)
            return "U" if dy < -4 else ("D" if dy > 4 else "-")

        if abs(dx_near) < p.safe_dx:
            if px > p.turn_x and dx_near >= 0:
                return _dirs_to_chord(-40.0, dy, deadzone=5.0)
            return "D+R" if py < 120 else "U+R"

        goal_x = (tgt.x - (p.safe_dx + 8)) if dx >= 0 else (tgt.x + (p.safe_dx + 8))
        goal_x = min(smax - 6, max(p.turn_x, goal_x))
        return _dirs_to_chord(goal_x - px, dy, deadzone=4.0)


class WaterSprayPolicy:
    """Walks into an unlocked Security Camera pole and completes the water-spray minigame.

    Verified ROM bank ``$8E`` hitboxes in camera-local coordinates (``screen = local + 0x100 - scroll``):
    - Left eye: ``(0x66, 0x5A)`` (sets ``$1B07``)
    - Right eye: ``(0x96, 0x5A)`` (sets ``$1B0B``)
    - Open lens iris (when ``$1B29 <= 1``): ``(0x7C, 0x94)`` (decrements ``$1AED`` & ``$1AF7`` -> ``0``)
    """

    def __init__(
        self,
        cam_index: int = 0,
        pole_target: tuple[int, int] | None = None,
    ) -> None:
        self.cam_index = int(cam_index)
        if pole_target is not None:
            self.pole_target = pole_target
        else:
            cx, cy = LEVEL1_CAMERA_POSITIONS[cam_index]
            self.pole_target = (cx + 8, max(84, cy - 38) if cy < 768 else cy + 38)

    def __call__(self, ram: bytes | memoryview, frame: int, ctx: Any = None) -> str:
        snap = read_snapshot(ram)
        mg = read_minigame_snapshot(ram)

        if not mg.active:
            cam_stat = snap.cam_status[self.cam_index] if self.cam_index < len(snap.cam_status) else 0
            if cam_stat == 2:
                return _dirs_to_chord(self.pole_target[0] - snap.x, self.pole_target[1] - snap.y, deadzone=4.0)
            return "-"

        if mg.camera_alive == 0:
            return "-"

        if mg.shutter > 1 and not mg.eye_left_closed:
            lx, ly = 0x66, 0x5A  # Left eye
        elif mg.shutter > 1 and not mg.eye_right_closed:
            lx, ly = 0x96, 0x5A  # Right eye
        else:
            lx, ly = 0x7C, 0x94  # Open camera lens center

        gx = (lx + 0x100 - mg.scroll_x) & 0xFFFF
        gy = (ly + 0x100 - mg.scroll_y) & 0xFFFF
        dx = gx - mg.crosshair_x
        dy = gy - mg.crosshair_y

        parts: list[str] = []
        if dy < -2:
            parts.append("U")
        elif dy > 2:
            parts.append("D")
        if dx < -2:
            parts.append("L")
        elif dx > 2:
            parts.append("R")
        if abs(dx) <= 6 and abs(dy) <= 6:
            parts.append("A")
        return "+".join(parts) if parts else "-"
