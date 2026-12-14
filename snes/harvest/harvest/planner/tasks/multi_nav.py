"""Multi-map waypoint navigation used by day-plan phases.

Corridor policy (stall, yield, close-range, run-direction, pin recovery,
lift-throw, entity blocks) lives in :mod:`nav_corridor`. This module owns
the waypoint FSM and A/B-loop loader.
"""

from __future__ import annotations

import os
from collections import deque
from dataclasses import dataclass, field
from typing import List, Optional, Set, Tuple

from retro_harness import ActionResult, Task, TaskResult, TaskStatus, WorldState
from harvest.tasks.nav import (
    Pathfinder,
    Navigator,
    make_action,
    get_tile_at,
    TILE_SIZE,
)
from harvest.core.ram_catalog import ram_index, read_ram_u16
from harvest.core.tile_catalog import ADDR_TILEMAP
from harvest.core.task_progress import NAV_PROGRESS_PX, NAV_WAYPOINT_NO_PROGRESS_FRAMES, NAV_WEDGE_FRAMES, MotionBox
from harvest.tasks.farm_ops import TileScanner

from harvest.maps.map_config import (
    FARM_TILEMAP_IDS,
    MAP_REGISTRY,
    Waypoint,
    get_walkable_tiles,
)
from harvest.tasks.primitives import (
    drain_action_queue,
    press_button_sequence,
)
from harvest.planner.day_plan_status import MOUNTAIN_TILEMAP_IDS, tilemaps_match

# Off by default under legacy layout: walking out of the fishing camp changes Year-1 frames from Spring D4.
# Enabled automatically under cshape or via HARVEST_CAMP_ESCAPE=1.
def _default_camp_escape() -> bool:
    raw = os.environ.get("HARVEST_CAMP_ESCAPE")
    if raw is not None and raw.strip() != "":
        return raw.strip() == "1"
    from harvest.maps.farm_pond import ring_layout_name

    return ring_layout_name() == "cshape"


CAMP_ESCAPE = _default_camp_escape()
from harvest.planner.tasks.nav_corridor import (
    ENTITY_SYNC_PERIOD,
    CloseRangeLatch,
    NavCorridor,
    dirs_toward,
    hop_target,
    micro_center_action,
)
from harvest.planner.tasks.navigation import (
    STALE_TILE_IDS,
    find_frontier_path,
    find_loaded_direction,
    neighbor_tile,
    nav_needs_menu_dismiss,
)


# ── MultiMapNavTask ───────────────────────────────────────────────

SETTLE_HOLD_MAX = 400  # frames to wait out a warp's transition scene
# Farm gate only. The first raw farm tilemap is not CODE_83CE5B; $096E
# becomes $42 only while the exit direction is still held. $7F1F5A bit
# $0002 is the bought-cow name bit. Other exits leave this false.
_COW_NAME_EXIT_HOLD = 90


def _cow_name_exit_hold(ram) -> bool:
    if ram is None or len(ram) <= 0x096E:
        return False
    tilemap = int(ram[ADDR_TILEMAP]) if ADDR_TILEMAP < len(ram) else -1
    if tilemap not in FARM_TILEMAP_IDS:
        return False
    script = int(ram[ram_index(ram, 0x096E, live_offset=False)])
    if script == 0x42:
        return False
    return (read_ram_u16(ram, 0x11F5A) & 0x0002) != 0

# Stale entry coords after a tilemap flip. Path-left into town keeps x near
# 10. Path-up into the mountain keeps y <= 200 (landing is near y 728).
# Walking either stale point aims back out the gate.
_SETTLE_COORD_HOLDS = (
    (frozenset({0x04}), "x", 200, "settle: town coords stale"),
    (MOUNTAIN_TILEMAP_IDS, "y", 200, "settle: mountain coords stale"),
)

def _log_exit_timeout_context(ram) -> None:
    """One diagnostic line for a door that never opened: the clock, the farmer and every sprite within 6 tiles."""
    try:
        from harvest.core.npc_catalog import nearest_game_objects
        from harvest.core.ram_catalog import read_ram_value

        near = [
            f"{row['label']}@{tuple(row['tile'])}"
            for row in nearest_game_objects(ram, limit=12)
            if row["distance_tiles"] <= 6
        ]
        print(
            f"[MULTI_NAV] exit timeout context hour={read_ram_value(ram, 'hour')} minute={read_ram_value(ram, 'minute')} "
            f"item={read_ram_value(ram, 'item_on_hand')} near={near}"
        )
    except Exception as exc:  # diagnostics must never change the failure they report
        print(f"[MULTI_NAV] exit timeout context unavailable: {exc}")


@dataclass
class MultiMapNavTask(NavCorridor, Task):
    """Navigate a sequence of waypoints across multiple maps using BFS.

    State machine per waypoint:
      nav        → BFS navigate to target_px using per-map walkable tiles
      action     → Face direction, press button, cooldown
      exit_walk  → Walk exit_direction + B until tilemap changes
      exit_settle → Idle frames for tile data to load, rebuild pathfinder
    """

    name: str = "multi_nav"
    waypoints: List[Waypoint] = field(default_factory=list)
    timeout: int = 8000
    initial_settle_frames: int = 60
    # Cargo routes (egg/crop/forage already in hand) must fail closed at a
    # blocked corridor.  Opportunistic lift/throw would throw the cargo away.
    allow_opportunistic_clear: bool = True
    auto_slice: bool = False
    # Static no-go tiles this route has measured as walkable (``Pathfinder.allow_tiles``).
    allow_tiles: frozenset = frozenset()
    # Opt-in: a centring step that leaves the farmer on one pixel this many live-pad frames gives way to the path
    # (``Navigator.center_stall_limit``). Off by default so every other walk keeps its exact timeline.
    center_stall_frames: Optional[int] = None
    # Opt-in: running out of time ends the walk as a success where the farmer stands, instead of failing the phase.
    # Whole-field cover: a first stand the route cannot reach (Y3 Summer: x=48 north of the 0xA8 bank, 12 evenings
    # in a row) must not forfeit the evening's sowing; the planter takes the next stand it can walk to.
    soft_timeout: bool = False
    # Opt-in: advance through plain nav waypoints on the same frame without
    # emitting a 1-frame neutral stop at every corner.
    continuous_waypoints: bool = False

    _scanner: TileScanner = field(default_factory=TileScanner, init=False)
    _initial_waypoints: Optional[List[Waypoint]] = field(default=None, init=False)
    _pathfinder: Pathfinder = field(init=False)
    _navigator: Navigator = field(init=False)
    _step_count: int = field(default=0, init=False)
    _wp_index: int = field(default=0, init=False)
    _phase: str = field(default="nav", init=False)
    _action_queue: deque = field(default_factory=deque, init=False)
    _settle_frames: int = field(default=0, init=False)
    _exit_walk_frames: int = field(default=0, init=False)
    _no_path_frames: int = field(default=0, init=False)
    _initial_settle: int = field(default=0, init=False)
    _settle_hold: int = field(default=0, init=False)
    # Stagnant no-path recovery (SW farm pocket after CLEAR → house).
    _stuck_anchor: Optional[Tuple[int, int]] = field(default=None, init=False)
    _stuck_frames: int = field(default=0, init=False)
    # Tile-stasis misses L/R wiggle across a tile boundary (stasis resets).
    _pixel_anchor: Optional[Tuple[int, int]] = field(default=None, init=False)
    _pixel_stuck: int = field(default=0, init=False)
    _pixel_replans: int = field(default=0, init=False)
    _farm_soft_blocks: Set[Tuple[int, int]] = field(default_factory=set, init=False)
    _entity_blocks: Set[Tuple[int, int]] = field(default_factory=set, init=False)
    # Unpadded sprite tiles from the same read — the walk yields on these.
    _entity_tiles: Set[Tuple[int, int]] = field(default_factory=set, init=False)
    _lift_throw_attempts: int = field(default=0, init=False)
    _soft_solid_pin_frames: int = field(default=0, init=False)
    # Unregistered tilemaps (rain/fade 0x57 on farm→path) settle before
    # a hard expected-tilemap fail. Known-map mismatches still fail closed.
    _tilemap_mismatch_frames: int = field(default=0, init=False)
    # A ``run_direction`` / ``force_run`` waypoint that stops making progress
    # (grape return pins at ~(505,633) on the mountain-exit force-run) drops
    # to BFS for that waypoint instead of holding the direction into a wall.
    _run_dir_anchor: Optional[Tuple[int, int]] = field(default=None, init=False)
    _run_dir_stall: int = field(default=0, init=False)
    _run_dir_bail_wp: int = field(default=-1, init=False)
    _close_latch: CloseRangeLatch = field(default_factory=CloseRangeLatch, init=False)
    _close_bail_wp: int = field(default=-1, init=False)
    # Frames spent waiting for a live sprite to vacate the next tile.
    _yield_frames: int = field(default=0, init=False)
    _pin_recoveries: int = field(default=0, init=False)
    # The walk started on the bin lane or stand: the lane is its way out.
    _lane_exit: bool = field(default=False, init=False)
    # Wedge watch (see NavTask): the pixel-stuck replans reset on any 4 px of wiggle, so a pocket
    # could run the whole timeout. 24 px box for 6 s: one clean repath, then FAILURE.
    _motion: MotionBox = field(default_factory=MotionBox, init=False)
    _unwedges: int = field(default=0, init=False)
    _camp_frames: int = field(default=0, init=False)
    _best_wp_dist: int = field(default=10**9, init=False)
    _best_wp_at: int = field(default=0, init=False)

    def __post_init__(self):
        self._scanner = TileScanner()
        self._pathfinder = Pathfinder(self._scanner)
        self._pathfinder.allow_tiles = set(self.allow_tiles)
        self._navigator = Navigator(self._pathfinder)
        self._navigator.center_stall_limit = self.center_stall_frames

    def _effective_allow_tiles(self) -> Set[Tuple[int, int]]:
        allowed = set(self.allow_tiles)
        if self._lane_exit:
            from harvest.maps.farm_pond import SHIP_BIN_LANE_TILES

            allowed |= SHIP_BIN_LANE_TILES
        return allowed

    def reset(self, world: WorldState) -> None:
        self._step_count = 0
        self._wp_index = 0
        self._phase = "nav"
        self._action_queue.clear()
        self._settle_frames = 0
        self._exit_walk_frames = 0
        self._no_path_frames = 0
        self._initial_settle = 0
        self._settle_hold = 0
        self._stuck_anchor = None
        self._stuck_frames = 0
        self._pixel_anchor = None
        self._pixel_stuck = 0
        self._pixel_replans = 0
        self._farm_soft_blocks.clear()
        self._entity_blocks.clear()
        self._entity_tiles.clear()
        self._lift_throw_attempts = 0
        self._soft_solid_pin_frames = 0
        self._tilemap_mismatch_frames = 0
        self._run_dir_anchor = None
        self._run_dir_stall = 0
        self._run_dir_bail_wp = -1
        self._close_latch.reset()
        self._close_bail_wp = -1
        self._yield_frames = 0
        self._pin_recoveries = 0
        self._motion.clear()
        self._unwedges = 0
        self._camp_frames = 0
        self._reset_wp_progress()
        self._navigator.update(world.ram)
        self._navigator.path = []
        self._navigator.stasis = 0
        self._pathfinder.temp_blocked.clear()
        # Set initial walkable tiles based on current tilemap
        tilemap = int(world.ram[ADDR_TILEMAP]) if ADDR_TILEMAP < len(world.ram) else 0
        from harvest.maps.farm_pond import SHIP_BIN_STAND_TILES

        self._lane_exit = tilemap == 0x00 and self._navigator.current_tile in SHIP_BIN_STAND_TILES
        if self.auto_slice and self.waypoints:
            if self._initial_waypoints is None:
                self._initial_waypoints = list(self.waypoints)
            from harvest.maps.map_routes import slice_route_from_position
            from harvest.tasks.nav import get_pos_from_ram
            pos = get_pos_from_ram(world.ram)
            self.waypoints = slice_route_from_position(
                self._initial_waypoints, pos.x, pos.y, tilemap=tilemap
            )
        self._rebuild_pathfinder(tilemap)
        if self.waypoints:
            print(f"[MULTI_NAV] Start: {len(self.waypoints)} waypoints, tilemap=0x{tilemap:02X}")

    def can_start(self, world: WorldState) -> bool:
        return len(self.waypoints) > 0

    def resume_after_hotswap(self, world: WorldState) -> None:
        self._action_queue.clear()
        if self._phase != "exit_settle":
            self._phase = "nav"
        self._settle_frames = 0
        self._exit_walk_frames = 0
        self._no_path_frames = 0
        self._stuck_anchor = None
        self._stuck_frames = 0
        self._pixel_anchor = None
        self._pixel_stuck = 0
        self._pixel_replans = 0
        self._farm_soft_blocks.clear()
        self._entity_blocks.clear()
        self._entity_tiles.clear()
        self._lift_throw_attempts = 0
        self._soft_solid_pin_frames = 0
        self._tilemap_mismatch_frames = 0
        self._run_dir_anchor = None
        self._run_dir_stall = 0
        self._run_dir_bail_wp = -1
        self._close_latch.reset()
        self._close_bail_wp = -1
        self._yield_frames = 0
        self._navigator.update(world.ram)
        self._navigator.path = []
        self._navigator.stasis = 0
        self._pathfinder.temp_blocked.clear()

    def _rebuild_pathfinder(self, tilemap_id: int) -> None:
        """Rebuild pathfinder with walkable tiles for the given map."""
        walkable = get_walkable_tiles(tilemap_id)
        self._pathfinder = Pathfinder(self._scanner, walkable_tiles=set(walkable))
        self._pathfinder.allow_tiles = self._effective_allow_tiles()
        self._navigator = Navigator(self._pathfinder)
        self._navigator.center_stall_limit = self.center_stall_frames
        self._navigator.stasis = 0
        self._farm_soft_blocks.clear()
        self._entity_blocks.clear()
        self._entity_tiles.clear()

    def _start_waypoint_action(self, world: WorldState, wp: Waypoint) -> TaskResult:
        """Begin the action for the current waypoint (same-frame on arrival)."""
        if wp.action_on_arrive == "lift_throw":
            return self._begin_lift_throw(world, wp)

        button = {"press_a": "a", "press_b": "b", "press_y": "y"}.get(
            wp.action_on_arrive or ""
        )
        if button:
            self._action_queue.extend(
                press_button_sequence(
                    button,
                    face=wp.action_face,
                    face_frames=1 if wp.action_face else 0,
                    pre_press_settle_frames=5 if wp.action_face else 0,
                    hold_frames=wp.action_frames,
                    settle_frames=wp.action_cooldown,
                )
            )

        print(f"[MULTI_NAV] Action: {wp.action_on_arrive} face={wp.action_face}")
        self._phase = "action_drain"
        queued = drain_action_queue(self._action_queue)
        if queued is not None:
            return queued
        self._advance_waypoint()
        return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(make_action()))

    def _current_wp(self) -> Optional[Waypoint]:
        if self._wp_index < len(self.waypoints):
            return self.waypoints[self._wp_index]
        return None

    def _waypoint_tilemap_matches(self, tilemap: int, wp: Waypoint) -> bool:
        return tilemaps_match(tilemap, wp.tilemap)

    def _at_wp_target(self, wp: Waypoint, ram=None) -> bool:
        pos = self._navigator.current_pos
        if (abs(pos.x - wp.target_px[0]) <= wp.radius and
                abs(pos.y - wp.target_px[1]) <= wp.radius):
            return True
        return ram is not None and self._at_standable_substitute(wp, ram)

    def _at_standable_substitute(self, wp: Waypoint, ram) -> bool:
        """A plain waypoint on an unwalkable tile is reached on its nearest standable one.

        BFS already retargets there. Judging arrival against the unreachable pixel left
        the farmer nudging into the fence until pixel-stuck failed the route:
        ``field_to_shed`` aims at (21, 31) and (25, 31), which Summer regrows as fence
        (pos (336, 489), Summer D15). Exits and action waypoints need the exact spot.
        """
        if wp.is_exit or wp.action_on_arrive:
            return False
        pos = self._navigator.current_pos
        if (abs(pos.x - wp.target_px[0]) > 3 * TILE_SIZE or
                abs(pos.y - wp.target_px[1]) > 3 * TILE_SIZE):
            return False
        final = (wp.target_px[0] // TILE_SIZE, wp.target_px[1] // TILE_SIZE)
        if self._pathfinder.is_walkable(ram, *final):
            return False
        sub = self._pathfinder.find_nearest_walkable(ram, final, max_radius=4)
        if sub is None:
            return False
        return (abs(pos.x - (sub[0] * TILE_SIZE + 8)) <= wp.radius and
                abs(pos.y - (sub[1] * TILE_SIZE + 8)) <= wp.radius)

    def _update_pixel_stuck(self) -> None:
        """Count frames with no real movement. Tile-stasis misses L/R wiggle."""
        if self._phase != "nav":
            return
        if self._navigator.busy:
            return  # buttons dropped, not a wall
        cur = self._navigator.current_pos
        anchor = self._pixel_anchor
        if (
            anchor is not None
            and max(abs(cur.x - anchor[0]), abs(cur.y - anchor[1])) < 4
        ):
            self._pixel_stuck += 1
        else:
            self._pixel_anchor = (cur.x, cur.y)
            self._pixel_stuck = 0
            self._pixel_replans = 0

    def _pixel_stuck_replan(self) -> Optional[TaskResult]:
        """Break an in-place left/right pin instead of burning the timeout."""
        if self._pixel_stuck < 48:
            return None
        cur = self._navigator.current_pos
        pin = self._navigator.path[0] if self._navigator.path else None
        self._navigator.path = []
        # Drop push-facing neighbors from a short charge; keep only the L/R pin.
        self._pathfinder.temp_blocked.clear()
        if pin is not None:
            self._pathfinder.temp_blocked.add(pin)
        self._navigator.stasis = 0
        self._navigator._push_tile = None
        self._navigator._push_px = None
        self._navigator._push_hold = 0
        self._pixel_stuck = 0
        self._pixel_replans += 1
        print(
            f"[MULTI_NAV] Pixel-stuck pos=({cur.x},{cur.y}) "
            f"replans={self._pixel_replans} — skip L/R center"
        )
        if self._pixel_replans >= 4:
            return TaskResult(
                status=TaskStatus.FAILURE,
                reason=(
                    f"pixel_stuck pos=({cur.x},{cur.y}) "
                    f"replans={self._pixel_replans}"
                ),
            )
        return None

    def _advance_waypoint(self) -> None:
        """Move to next waypoint."""
        self._wp_index += 1
        self._phase = "nav"
        self._motion.clear()
        self._reset_wp_progress()
        self._action_queue.clear()
        self._navigator.path = []
        self._navigator.stasis = 0
        self._pathfinder.temp_blocked.clear()
        self._lift_throw_attempts = 0
        self._soft_solid_pin_frames = 0
        self._tilemap_mismatch_frames = 0
        self._run_dir_anchor = None
        self._run_dir_stall = 0
        self._pixel_anchor = None
        self._pixel_stuck = 0
        self._pixel_replans = 0
        self._close_latch.reset()
        self._yield_frames = 0
        self._pad_parked = False
        wp = self._current_wp()
        if wp:
            print(f"[MULTI_NAV] Waypoint {self._wp_index + 1}/{len(self.waypoints)}"
                  f" tilemap=0x{wp.tilemap:02X} target={wp.target_px}")

    def _camp_escape(self, world: WorldState) -> Optional[TaskResult]:
        """A mountain walk that ends up inside the fishing camp leaves by its west gap before anything else.

        The camp is a dead end whose fence opens only west (x=585, y 390+); the route BFS from the cave exit drifted in
        and wedged at (614,374) through eight rescues (hsdet_20261115, Y1 Winter D8). Walks aimed inside the camp are left alone.
        """
        if not CAMP_ESCAPE or self._camp_frames >= 900 or int(world.ram[ADDR_TILEMAP]) != 0x10:
            return None
        from harvest.tasks.power_berry import CAMP_BOX, camp_exit_pad

        wp = self._current_wp()
        target = getattr(wp, "target_px", None)
        x0, x1, y0, y1 = CAMP_BOX
        if target is None or (x0 < target[0] < x1 and y0 <= target[1] < y1):
            return None
        pos = self._navigator.current_pos
        pad = camp_exit_pad(0x10, int(pos.x), int(pos.y), through_gap=False)
        if pad is None:
            return None
        self._camp_frames += 1
        return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(pad), reason="leave the fishing camp by its west gap")

    def _reset_wp_progress(self) -> None:
        self._best_wp_dist, self._best_wp_at = 10**9, self._step_count

    def _wedge_check(self, world: WorldState) -> Optional[TaskResult]:
        """One clean repath after NAV_WEDGE_FRAMES inside a 24 px box, then FAILURE; also fail a leg that goes nowhere."""
        if self._phase != "nav" or self._initial_settle < self.initial_settle_frames or self._navigator.busy:
            self._motion.clear()
            return None
        pos = self._navigator.current_pos
        still = self._motion.observe(self._step_count, int(world.ram[ADDR_TILEMAP]), int(pos.x), int(pos.y))
        if still == 0:
            self._unwedges = 0  # it moved: each new stall earns its own clean repath
        wp = self._current_wp()
        target = getattr(wp, "target_px", None)
        if target is not None and self._waypoint_tilemap_matches(int(world.ram[ADDR_TILEMAP]), wp):
            dist = max(abs(int(pos.x) - int(target[0])), abs(int(pos.y) - int(target[1])))
            if dist < self._best_wp_dist - NAV_PROGRESS_PX:
                self._best_wp_dist, self._best_wp_at = dist, self._step_count
            elif self._step_count - self._best_wp_at >= NAV_WAYPOINT_NO_PROGRESS_FRAMES:
                return TaskResult(
                    status=TaskStatus.FAILURE,
                    reason=(f"nav no progress {self._step_count - self._best_wp_at}f {self.name} wp={self._wp_index + 1}/"
                            f"{len(self.waypoints)} pos=({pos.x},{pos.y}) target={tuple(target)} best={self._best_wp_dist}"),
                )
        if still < NAV_WEDGE_FRAMES:
            return None
        where = (f"{self.name} wp={self._wp_index + 1}/{len(self.waypoints)} pos=({pos.x},{pos.y}) "
                 f"tile={self._navigator.current_tile} target={getattr(wp, 'target_px', None)} "
                 f"path={len(self._navigator.path)} blocked={len(self._pathfinder.temp_blocked)}")
        print(f"[NAV_WEDGE] {where} still={still}f unwedges={self._unwedges}", flush=True)
        if self._unwedges >= 1:
            if self.soft_timeout:
                return TaskResult(status=TaskStatus.SUCCESS, reason=f"multi_nav wedged (soft) {where}")
            return TaskResult(status=TaskStatus.FAILURE, reason=f"nav wedged {still}f {where}")
        self._unwedges += 1
        self._motion.restart(self._step_count)
        self._pathfinder.temp_blocked.clear()
        self._navigator.path = []
        self._navigator.stasis = 0
        return None

    def step(self, world: WorldState) -> TaskResult:
        self._navigator.update(world.ram)
        self._step_count += 1
        self._update_pixel_stuck()
        wedged = self._wedge_check(world)
        if wedged is not None:
            return wedged

        if self._step_count > self.timeout:
            if self.soft_timeout:
                return TaskResult(status=TaskStatus.SUCCESS, reason="multi_nav timeout (soft)")
            return TaskResult(status=TaskStatus.FAILURE, reason="multi_nav timeout")

        escape = self._camp_escape(world)
        if escape is not None:
            return escape

        # Initial settle: walk toward first waypoint to trigger tile loading.
        # After map transition, SNES tile RAM reads stale 0x72 until the
        # player moves and the viewport scrolls to load new tile data.
        SETTLE_FRAMES = self.initial_settle_frames
        if self._initial_settle < SETTLE_FRAMES:
            # After a door/gate warp game_state 0x8000 (transition scene) stays
            # set for ~300f and every button is dropped; a nav that starts
            # walking then reads the dead pad as pixel-stuck and wanders back
            # out the gate (power-on D2 shop trip, mountain berry entry).
            if (
                self._settle_hold < SETTLE_HOLD_MAX
                and len(world.ram) > 0xD3
                and int(world.ram[0xD3]) & 0x80
            ):
                self._settle_hold += 1
                return TaskResult(
                    status=TaskStatus.RUNNING,
                    action=ActionResult(make_action()),
                    reason="settle: transition scene running",
                )
            if self._settle_hold < SETTLE_HOLD_MAX:
                tilemap = int(world.ram[ADDR_TILEMAP])
                for ids, axis, limit, reason in _SETTLE_COORD_HOLDS:
                    if tilemap not in ids:
                        continue
                    if getattr(self._navigator.current_pos, axis) <= limit:
                        self._settle_hold += 1
                        return TaskResult(
                            status=TaskStatus.RUNNING,
                            action=ActionResult(make_action()),
                            reason=reason,
                        )
            self._initial_settle += 1
            dismissed = nav_needs_menu_dismiss(world.ram, self._step_count)
            if dismissed is not None:
                return dismissed
            # Walk toward first waypoint during settle to trigger tile loading.
            # dirs_toward(0,0) is LEFT — do not charge a wall when already in
            # radius (leftover spa pin sat on the hop-0 stand facing a rock).
            wp = self._current_wp()
            if wp and not self._at_wp_target(wp):
                cur = self._navigator.current_pos
                primary, secondary = dirs_toward(
                    wp.target_px[0] - cur.x, wp.target_px[1] - cur.y
                )
                action = self._safe_walk_action(
                    world.ram, primary, secondary=secondary
                )
                if action is None:
                    action = make_action()
            else:
                action = make_action()
            if self._initial_settle == SETTLE_FRAMES:
                tilemap = int(world.ram[ADDR_TILEMAP]) if ADDR_TILEMAP < len(world.ram) else 0
                self._rebuild_pathfinder(tilemap)
                self._navigator.update(world.ram)
                print(f"[MULTI_NAV] Settle done, pos=({self._navigator.current_pos.x},"
                      f"{self._navigator.current_pos.y}) tilemap=0x{tilemap:02X}")
            return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action))

        # All waypoints done
        wp = self._current_wp()
        if wp is None:
            return TaskResult(status=TaskStatus.SUCCESS, reason="all waypoints reached")

        tilemap = int(world.ram[ADDR_TILEMAP]) if ADDR_TILEMAP < len(world.ram) else 0
        if (
            not self._waypoint_tilemap_matches(tilemap, wp)
            and self._phase not in {"exit_walk", "exit_settle"}
        ):
            for idx in range(self._wp_index + 1, len(self.waypoints)):
                if self._waypoint_tilemap_matches(tilemap, self.waypoints[idx]):
                    print(f"[MULTI_NAV] Relocalized from waypoint {self._wp_index + 1}"
                          f" to {idx + 1} on tilemap=0x{tilemap:02X}")
                    self._wp_index = idx
                    self._phase = "nav"
                    self._reset_wp_progress()
                    self._navigator.path = []
                    self._navigator.stasis = 0
                    self._pathfinder.temp_blocked.clear()
                    # Some exits flip tilemap just outside their waypoint
                    # radius.  Rebuild for the new map and re-run the short
                    # coordinate/tile settle before moving toward its first
                    # waypoint; otherwise stale origin coordinates can walk
                    # straight back through the transition.
                    self._rebuild_pathfinder(tilemap)
                    self._initial_settle = 0
                    self._tilemap_mismatch_frames = 0
                    wp = self._current_wp()
                    return TaskResult(
                        status=TaskStatus.RUNNING,
                        action=ActionResult(make_action()),
                        reason="relocalized after map transition",
                    )
            if wp is not None and not self._waypoint_tilemap_matches(tilemap, wp):
                known = tilemap in MAP_REGISTRY or tilemap in FARM_TILEMAP_IDS
                if not known:
                    self._tilemap_mismatch_frames += 1
                    if self._tilemap_mismatch_frames <= 90:
                        return TaskResult(
                            status=TaskStatus.RUNNING,
                            action=ActionResult(make_action()),
                            reason=(
                                f"tilemap settle expected 0x{wp.tilemap:02X} "
                                f"got 0x{tilemap:02X}"
                            ),
                        )
                return TaskResult(
                    status=TaskStatus.FAILURE,
                    reason=f"expected tilemap 0x{wp.tilemap:02X}, got 0x{tilemap:02X}",
                )
        else:
            self._tilemap_mismatch_frames = 0

        # Dialog / menu dismissal
        dismissed = nav_needs_menu_dismiss(world.ram, self._step_count)
        if dismissed is not None:
            return dismissed

        # Drain queued actions
        queued = drain_action_queue(self._action_queue)
        if queued is not None:
            return queued

        # ── Phase: exit_settle ──
        if self._phase == "exit_settle":
            self._settle_frames += 1
            direction = wp.exit_direction or "left"
            if _cow_name_exit_hold(world.ram) and self._settle_frames <= _COW_NAME_EXIT_HOLD:
                return TaskResult(
                    status=TaskStatus.RUNNING,
                    action=ActionResult(make_action(**{direction: True})),
                    reason=f"cow name exit hold {direction}",
                )
            if self._settle_frames <= int(wp.exit_push_frames):
                return TaskResult(
                    status=TaskStatus.RUNNING,
                    action=ActionResult(make_action(**{direction: True})),
                    reason=f"push into destination {direction}",
                )
            if self._settle_frames >= 30:
                # Rebuild pathfinder for new map
                self._rebuild_pathfinder(tilemap)
                self._navigator.update(world.ram)
                print(f"[MULTI_NAV] Settled on tilemap 0x{tilemap:02X}"
                      f" pos=({self._navigator.current_pos.x},{self._navigator.current_pos.y})")
                self._advance_waypoint()
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(make_action()))
            return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(make_action()))

        # ── Phase: exit_walk ──
        if self._phase == "exit_walk":
            self._exit_walk_frames += 1
            # Check if tilemap changed
            if not self._waypoint_tilemap_matches(tilemap, wp):
                print(f"[MULTI_NAV] Exited map 0x{wp.tilemap:02X} → 0x{tilemap:02X}"
                      f" after {self._exit_walk_frames} frames")
                self._phase = "exit_settle"
                self._settle_frames = 0
                if _cow_name_exit_hold(world.ram):
                    direction = wp.exit_direction or "left"
                    return TaskResult(
                        status=TaskStatus.RUNNING,
                        action=ActionResult(make_action(**{direction: True})),
                        reason=f"cow name exit hold {direction}",
                    )
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(make_action()))
            # Timeout: give up after 500 frames of walking toward exit
            if self._exit_walk_frames > 500:
                print(f"[MULTI_NAV] Exit walk timeout (500 frames) on 0x{tilemap:02X} -> 0x{wp.tilemap:02X}")
                _log_exit_timeout_context(world.ram)
                return TaskResult(
                    status=TaskStatus.FAILURE,
                    reason=f"exit_walk timeout on tilemap 0x{tilemap:02X} towards 0x{wp.tilemap:02X}",
                )
            direction = wp.exit_direction or "left"
            action = make_action(**{direction: True, "b": True})
            return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action))

        # ── Phase: action ──
        if self._phase == "action":
            return self._start_waypoint_action(world, wp)

        if self._phase == "lift_throw_drain":
            return self._drain_lift_throw(world, wp, tilemap)

        if self._phase == "action_drain":
            if not self._action_queue:
                # Action sequence done, advance
                self._advance_waypoint()
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(make_action()))
            queued = drain_action_queue(self._action_queue)
            if queued is not None:
                return queued

        # ── Phase: nav ──
        # Check arrival. Process action waypoints in the same frame (no idle
        # thrash frame) so berry lift_throw / bin drop stay frame-tight.
        while self._phase == "nav" and wp is not None and self._at_wp_target(wp, world.ram):
            if wp.is_exit:
                print(f"[MULTI_NAV] Reached exit waypoint, walking {wp.exit_direction}")
                self._phase = "exit_walk"
                self._exit_walk_frames = 0
                direction = wp.exit_direction or "left"
                action = make_action(**{direction: True, "b": True})
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action))
            if wp.action_on_arrive:
                return self._start_waypoint_action(world, wp)
            # Just a nav waypoint, advance
            self._advance_waypoint()
            if not self.continuous_waypoints:
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(make_action()))
            wp = self._current_wp()
            if wp is None:
                return TaskResult(status=TaskStatus.SUCCESS, reason="all waypoints reached")
            if not self._waypoint_tilemap_matches(tilemap, wp):
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(make_action()))

        # Live sprites move between BFS replans, and the close-range walk
        # never replans at all — re-read them on their own cadence so both
        # the no-go set and the yield test below see the current frame.
        if self._phase == "nav":
            if self._step_count % ENTITY_SYNC_PERIOD == 0:
                self._sync_entity_blocks(world.ram)
            yielded = self._entity_yield_result(wp)
            if yielded is not None:
                return yielded

        # Direct run, then close-range. Both bail to BFS on a stall.
        run = self._run_direction_result(world, wp)
        if run is not None:
            return run
        wp = self._current_wp()
        if wp is None:
            return TaskResult(status=TaskStatus.SUCCESS, reason="all waypoints reached")
        close = self._close_range_result(world, wp)
        if close is not None:
            return close

        stuck = self._pixel_stuck_replan()
        if stuck is not None:
            return stuck

        # Stuck recovery — also replan around entities that walked onto the path.
        if self._navigator.stasis > 90 and self._navigator.path:
            self._pathfinder.temp_blocked.add(self._navigator.path[0])
            self._navigator.path = []
            self._navigator.stasis = 0
            self._sync_travel_blocks(world.ram, tilemap)

        # Soft-solid / thrash pin during nav only (not mid lift/throw A-hold).
        pinned = self._soft_solid_pin_result(world, tilemap)
        if pinned is not None:
            return pinned

        # BFS path (viewport-aware hopping)
        if not self._navigator.path:
            self._sync_travel_blocks(world.ram, tilemap)
            hop = hop_target(self._navigator.current_tile, wp.target_px)
            goal = self._pathfinder.find_nearest_walkable(world.ram, hop, max_radius=4)
            if goal is None:
                goal = hop
            path = self._pathfinder.find_path(world.ram, self._navigator.current_tile, goal)
            # find_path returns [] when already on the goal tile (not None).
            # That is success: micro-center with close-range walk, do not seal.
            if path is None:
                final = (wp.target_px[0] // TILE_SIZE, wp.target_px[1] // TILE_SIZE)
                path = find_frontier_path(
                    self._pathfinder, world.ram, self._navigator.current_tile, final
                )
            if path is not None:
                self._navigator.path = path
                self._navigator.stasis = 0
                self._no_path_frames = 0
                self._stuck_anchor = None
                self._stuck_frames = 0
                # Same-tile goal: empty path means center with a pixel nudge.
                # Do NOT use _safe_walk_action — that refuses a step whose
                # *neighbor tile* is a weed even when we only need a few px
                # inside the current tile (berry lift_throw radius=4).
                if not path:
                    cur = self._navigator.current_pos
                    return TaskResult(
                        status=TaskStatus.RUNNING,
                        action=ActionResult(
                            micro_center_action(cur.x, cur.y, wp.target_px)
                        ),
                        reason="micro_center same tile",
                    )
            else:
                # BFS failed. Safe walk only — never B-run into fence/bushes.
                self._no_path_frames += 1
                cur = self._navigator.current_pos
                anchor = (cur.x, cur.y)
                if self._stuck_anchor is not None and max(
                    abs(cur.x - self._stuck_anchor[0]),
                    abs(cur.y - self._stuck_anchor[1]),
                ) < 8:
                    self._stuck_frames += 1
                else:
                    self._stuck_anchor = anchor
                    self._stuck_frames = 0
                if self._no_path_frames == 1 or self._no_path_frames % 300 == 0:
                    tx, ty = self._navigator.current_tile
                    neighbor_ids = {
                        direction: int(get_tile_at(world.ram, *neighbor_tile(tx, ty, direction)))
                        for direction in ("up", "down", "left", "right")
                    }
                    print(
                        f"[MULTI_NAV] No BFS path from ({cur.x},{cur.y}) "
                        f"toward {wp.target_px}; safe walk only "
                        f"(frame {self._no_path_frames} stuck={self._stuck_frames} "
                        f"neighbors={neighbor_ids} entities={len(self._entity_blocks)})"
                    )
                if self._stuck_frames > 0 and self._stuck_frames % 120 == 0:
                    self._pathfinder.temp_blocked.clear()
                    self._navigator.stasis = 0
                    self._sync_travel_blocks(world.ram, tilemap)
                # Soft-solid gate: lift+throw instead of sealing. Live weed
                # layout differs from static route dumps every morning.
                cleared = self._opportunistic_lift_result(world, wp)
                if cleared is not None:
                    return cleared
                # Fail fast when sealed (e.g. y=31 fence) — do not thrash.
                if self._stuck_frames >= 90:
                    return TaskResult(
                        status=TaskStatus.FAILURE,
                        reason=(
                            f"no_path sealed pos=({cur.x},{cur.y}) "
                            f"target={wp.target_px} stuck={self._stuck_frames}"
                        ),
                    )
                final = (wp.target_px[0] // TILE_SIZE, wp.target_px[1] // TILE_SIZE)
                loaded_direction = find_loaded_direction(
                    world.ram, self._navigator.current_tile, final
                )
                if (
                    get_tile_at(world.ram, *self._navigator.current_tile) in STALE_TILE_IDS
                    and loaded_direction is not None
                ):
                    safe = self._safe_walk_action(world.ram, loaded_direction)
                    if safe is not None:
                        return TaskResult(
                            status=TaskStatus.RUNNING, action=ActionResult(safe)
                        )
                primary, secondary = dirs_toward(
                    wp.target_px[0] - cur.x, wp.target_px[1] - cur.y
                )
                safe = self._safe_walk_action(
                    world.ram, primary, secondary=secondary
                )
                if safe is not None:
                    return TaskResult(
                        status=TaskStatus.RUNNING, action=ActionResult(safe)
                    )
                # Completely boxed in by solids — idle (0 thrash frames).
                return TaskResult(
                    status=TaskStatus.RUNNING,
                    action=ActionResult(make_action()),
                    reason="no_safe_step",
                )

        action = self._navigator.follow_path(world.ram)
        if action is not None:
            return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action))
        return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(make_action()))


__all__ = ["MultiMapNavTask"]
