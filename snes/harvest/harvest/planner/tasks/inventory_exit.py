"""Exit-to-farm, farm-exit, and outdoor morning intro tasks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple
from collections import deque

import numpy as np

from retro_harness import ActionResult, Task, TaskResult, TaskStatus, WorldState
from harvest.tasks.nav import (
    Point,
    make_action,
    get_pos_from_ram,
)
from harvest.core.tile_catalog import (
    ADDR_TILEMAP,
    ADDR_INPUT_LOCK,
)
from harvest.maps.map_config import (
    ROUTES,
    Waypoint,
    farm_exit_waypoints,
    mountain_downhill_escape,
    mountain_exit_then_farm,
    path_return_to_farm,
)
from harvest.core.shipping_credit import shipping_scene_needs_dismiss
from harvest.tasks.primitives import dismiss_dialogue_result
from harvest.planner.day_plan_status import (
    TASKS_DIR,
    FARM_TILEMAP,
    SHED_TILEMAP,
    BARN_TILEMAP,
    COOP_TILEMAP,
    is_farm_tilemap,
    is_path_tilemap,
    is_house_tilemap,
)
from harvest.core.scene import (
    SceneLocation,
    SceneMode,
    classify_scene_from_ram,
    name_entry_press,
    scene_indicates_ending,
)
from harvest.core.ram_catalog import read_ram_value, read_ram_u8
from harvest.core.npc_catalog import game_objects
from harvest.planner.tasks.navigation import MultiMapNavTask
from harvest.planner.tasks.transitions import (
    DirectionalTransitionTask,
    ExitBuildingTask,
)
from harvest.planner.tasks.inventory_common import (
    farm_free_move_ready,
    outdoor_intro_flags_ready,
)

FARM_BUILDING_EXIT_STAND_TILES: Dict[int, Tuple[int, int]] = {
    SHED_TILEMAP: (8, 12),
    BARN_TILEMAP: (8, 22),
    COOP_TILEMAP: (8, 12),
}
# The shed tilemap flips to farm while coordinates are still settling through
# y~392.  Starting another shelf trip there selects the upper-farm route, then
# snaps to the real door at (26,30) behind collision.  Gate shed success on the
# settled outdoor stand; other buildings retain their existing looser gate.
FARM_BUILDING_OUTDOOR_STAND_TILES: Dict[int, Tuple[int, int]] = {
    SHED_TILEMAP: (26, 30),
}
FARM_BUILDING_EXIT_DOOR_X = 8 * 16 + 8
BARN_EXIT_TROUGH_X = 113
BARN_EXIT_TROUGH_MAX_X = 130
BARN_EXIT_RIGHT_AISLE_X = 204
BARN_EXIT_BYPASS_X = 216
BARN_EXIT_LOWER_Y = 20 * 16 + 8
BARN_EXIT_DOOR_X = 8 * 16 + 8

# Dog-name entry (tilemap 0x5F) is the intentional end of CODE_83CEAE outdoor
# morning intro. $099F=3 marks dog naming (HM-Decomp TODO: "name being asked").
_NAME_TILEMAP = 0x5F
_NAME_KIND_ADDR = 0x099F
_NAME_CURSOR_ADDR = 0x0991
_NAME_LENGTH_ADDR = 0x0994
_NAME_KIND_DOG = 3
_NAME_INPUT_COOLDOWN = 40
_NAME_READY_SETTLE = 20


def _raw_u8(ram: np.ndarray, address: int) -> int:
    return int(ram[address]) if address < len(ram) else 0


@dataclass
class CompleteOutdoorMorningIntroTask(Task):
    """Pure-complete D2 outdoor morning dog intro so free-move is restored.

    After pure truck→sleep, first house→farm with ``event_flags_1f68=0x0011``
    fires ``CODE_83CEAE``: ORA morning bit ``0x0020``, clear free-move, scripted
    walk to house-front, dialogue, then dog **name entry** (tilemap ``0x5F``,
    ``$099F=3``). Completing the name (deterministic ``AAAA``) sets dog-owned
    ``0x0080`` (flags → ``0x00B1``) and restores free-move ``0x4000``.

    Verified Clean 2026-08-09 from ``town_day1_rest_end`` (~3.5k frames after
    ExitToFarm). No RAM writes. Idempotent when flags already ready + free.
    """

    name: str = "complete_outdoor_morning_intro"
    timeout: int = 12_000
    exit_timeout: int = 4000
    tasks_dir: str = TASKS_DIR
    dog_name_chars: int = 4  # AAAA — same deterministic short name as power-on

    _step_count: int = field(default=0, init=False)
    _last_input_step: int = field(default=-_NAME_INPUT_COOLDOWN, init=False)
    _exit_task: Optional[Task] = field(default=None, init=False)
    _name_submitted: bool = field(default=False, init=False)
    _ready_frames: int = field(default=0, init=False)
    _last_reason: str = field(default="start", init=False)

    def reset(self, world: WorldState) -> None:
        self._step_count = 0
        self._last_input_step = -_NAME_INPUT_COOLDOWN
        self._exit_task = None
        self._name_submitted = False
        self._ready_frames = 0
        self._last_reason = "start"

    def can_start(self, world: WorldState) -> bool:
        return True

    @property
    def phase_text(self) -> str:
        if self._name_submitted:
            return "INTRO_SETTLE"
        if self._exit_task is not None:
            return "INTRO_EXIT"
        return "INTRO_OUTDOOR"

    def _can_press(self) -> bool:
        return self._step_count - self._last_input_step >= _NAME_INPUT_COOLDOWN

    def _press(self, *, reason: str, **buttons: bool) -> TaskResult:
        self._last_input_step = self._step_count
        self._last_reason = reason
        return TaskResult(
            status=TaskStatus.RUNNING,
            action=ActionResult(make_action(**buttons)),
            reason=reason,
        )

    def _idle(self, reason: str) -> TaskResult:
        self._last_reason = reason
        return TaskResult(
            status=TaskStatus.RUNNING,
            action=ActionResult(make_action()),
            reason=reason,
        )

    def _is_complete(self, ram: np.ndarray) -> bool:
        return outdoor_intro_flags_ready(ram) and farm_free_move_ready(ram)

    def step(self, world: WorldState) -> TaskResult:
        self._step_count += 1
        ram = world.ram
        if self._is_complete(ram):
            # Already ready (Y1 / pre-set): succeed immediately.
            # After dog-name submit: brief settle so free-move sticks.
            if not self._name_submitted:
                f68 = int(read_ram_value(ram, "event_flags_1f68", raw=True))
                return TaskResult(
                    status=TaskStatus.SUCCESS,
                    reason=(
                        f"outdoor intro already ready f1f68=0x{f68:04X} "
                        f"frames={self._step_count}"
                    ),
                )
            self._ready_frames += 1
            if self._ready_frames >= _NAME_READY_SETTLE:
                f68 = int(read_ram_value(ram, "event_flags_1f68", raw=True))
                return TaskResult(
                    status=TaskStatus.SUCCESS,
                    reason=(
                        f"outdoor intro complete f1f68=0x{f68:04X} "
                        f"free-move frames={self._step_count}"
                    ),
                )
            return self._idle("intro complete; free-move settle")
        self._ready_frames = 0

        if self._step_count > self.timeout:
            f68 = -1
            gs = -1
            try:
                f68 = int(read_ram_value(ram, "event_flags_1f68", raw=True))
                gs = int(read_ram_value(ram, "game_state", raw=True))
            except Exception:
                pass
            pos = get_pos_from_ram(ram)
            tm = int(ram[ADDR_TILEMAP]) if ADDR_TILEMAP < len(ram) else 0
            return TaskResult(
                status=TaskStatus.FAILURE,
                reason=(
                    f"outdoor morning intro timeout f1f68=0x{f68:04X} gs=0x{gs:04X} "
                    f"tm=0x{tm:02X} pos=({pos.x},{pos.y}) phase={self.phase_text} "
                    f"last={self._last_reason}"
                ),
            )

        tilemap = int(ram[ADDR_TILEMAP]) if ADDR_TILEMAP < len(ram) else 0
        input_lock = int(ram[ADDR_INPUT_LOCK]) if ADDR_INPUT_LOCK < len(ram) else 1

        # Still indoors: exit first (intro fires on house→farm).
        if is_house_tilemap(tilemap) or (
            not is_farm_tilemap(tilemap) and tilemap != _NAME_TILEMAP
        ):
            if self._exit_task is None:
                self._exit_task = ExitToFarmTask(
                    tasks_dir=self.tasks_dir,
                    cutscene_mash_limit=300,
                )
                self._exit_task.reset(world)
            result = self._exit_task.step(world)
            if result.status == TaskStatus.FAILURE:
                return TaskResult(
                    status=TaskStatus.FAILURE,
                    reason=f"intro exit failed: {result.reason}",
                )
            if result.status == TaskStatus.SUCCESS:
                self._exit_task = None
                return self._idle("exit done; await outdoor intro")
            self._last_reason = result.reason or "exiting to farm"
            return result

        # Dog name entry screen (intentional CODE_83CEAE outcome).
        if tilemap == _NAME_TILEMAP and input_lock == 5:
            name_len = _raw_u8(ram, _NAME_LENGTH_ADDR)
            name_cursor = _raw_u8(ram, _NAME_CURSOR_ADDR)
            if self._can_press():
                if name_len < self.dog_name_chars:
                    return self._press(
                        reason=f"dog name char {name_len + 1}/{self.dog_name_chars}",
                        a=True,
                    )
                if name_cursor == 0:
                    # Same reversed-grid quirk as PowerOnStartTask.
                    return self._press(reason="dog name move to OK", left=True)
                if name_cursor == 40:
                    return self._press(reason="dog name move to OK", up=True)
                if name_cursor == 70:
                    self._name_submitted = True
                    return self._press(reason="confirm dog name AAAA", a=True)
                return self._press(reason=f"dog name confirm cursor={name_cursor}", a=True)
            return self._idle("dog name input cooldown")

        # Dialogue (lock 2) or menus — mash A/B.
        if input_lock in (0, 2, 4):
            if self._can_press():
                return self._press(reason=f"intro dialogue lock={input_lock}", a=True)
            return self._idle(f"dialogue cooldown lock={input_lock}")

        # Scripted walk / cutscene on farm without free-move: stay neutral so
        # we do not fight auto-walk to house-front, occasional A for stalls.
        if is_farm_tilemap(tilemap) and not farm_free_move_ready(ram):
            if self._can_press() and (self._step_count % 90) < 3:
                return self._press(reason="cutscene pulse A", a=True)
            return self._idle("await scripted outdoor intro walk")

        # Free-move but flags incomplete: rare; pulse A in case dog NPC talk.
        if farm_free_move_ready(ram) and not outdoor_intro_flags_ready(ram):
            if self._can_press() and (self._step_count % 120) < 3:
                return self._press(reason="free-move wait dog bit", a=True)
            return self._idle("free-move; waiting dog-owned bit")

        return self._idle(self._last_reason or "outdoor intro settle")


# Maps with a known pure exit / return route to farm.
_EXIT_ROUTE_TILEMAPS = frozenset({0x0C, 0x0F, 0x04, 0x05, 0x10, 0x1C, 0x22, 0x23, 0x24})
_BUILDING_EXIT_TILEMAPS = frozenset({SHED_TILEMAP, BARN_TILEMAP, COOP_TILEMAP})


# Measured (Summer D1 exit pin): first pixel of movement 64f after the flip.
FARM_FADE_IN_FRAMES = 72


def room_walk_action(ram, target):
    """BFS on the ROM's interior stride ($0181), then walk tile centers."""
    width_code = read_ram_u8(ram, 0x0181, live_offset=False)
    width = 16 if width_code == 1 else 32 if width_code == 2 else 64
    pos = get_pos_from_ram(ram)
    start, goal = (pos.x // 16, pos.y // 16), (target[0] // 16, target[1] // 16)
    occupied = set()
    for obj in game_objects(ram):
        if obj.is_player or not obj.is_npc_candidate:
            continue
        x, y = obj.pixel
        occupied.update((tx, ty) for tx in range((x - 12) // 16, (x + 12) // 16 + 1)
                        for ty in range((y - 12) // 16, (y + 12) // 16 + 1))
    previous, queue = {start: None}, deque([start])
    while queue and goal not in previous:
        x, y = queue.popleft()
        for dx, dy in ((0,-1), (0,1), (-1,0), (1,0)):
            tile = x + dx, y + dy
            if not (0 <= tile[0] < width and 0 <= tile[1] < 32) or tile in previous:
                continue
            if tile in occupied and tile != goal:
                continue
            value = read_ram_u8(ram, 0x09B6 + tile[1] * width + tile[0])
            if value not in {0, 1, 0xA0, 0xC3}:
                continue
            previous[tile] = (x, y)
            queue.append(tile)
    if goal not in previous:
        return make_action()
    tile = goal
    while previous[tile] is not None and previous[tile] != start:
        tile = previous[tile]
    # Finish entering the current tile before turning around an NPC.
    if tile[0] != start[0] and pos.y != start[1] * 16 + 8:
        return make_action(down=pos.y < start[1] * 16 + 8, up=pos.y > start[1] * 16 + 8)
    if tile[1] != start[1] and pos.x != start[0] * 16 + 8:
        return make_action(right=pos.x < start[0] * 16 + 8, left=pos.x > start[0] * 16 + 8)
    x, y = target if tile == start else (tile[0] * 16 + 8, tile[1] * 16 + 8)
    dx, dy = x - pos.x, y - pos.y
    if dx and (tile == start or abs(dx) >= abs(dy)):
        return make_action(right=dx > 0, left=dx < 0)
    return make_action(down=dy > 0, up=dy < 0)


@dataclass
class _ToolShopExitTask(Task):
    name: str = "tool_shop_exit"
    _steps: int = field(default=0, init=False)
    _route: Optional[Task] = field(default=None, init=False)

    def reset(self, world):
        self._steps, self._route = 0, None

    def can_start(self, world):
        return True

    def step(self, world):
        from harvest.maps.map_routes import segment_waypoints
        self._steps += 1
        if self._steps > 8000:
            return TaskResult(TaskStatus.FAILURE, reason="tool shop exit timeout")
        ram = world.ram
        tilemap = read_ram_value(ram, "tilemap")
        if tilemap in {0x22, 0x23}:
            if read_ram_value(ram, "input_lock") != 1:
                return dismiss_dialogue_result(self._steps)
            pos = get_pos_from_ram(ram)
            # Back-room tile (6,11) is the non-walkable door trigger 0xFF.
            # Approach the floor above it, then press Down across the door.
            target = (104,168) if tilemap == 0x23 else (136,440)
            action = make_action(down=True) if pos.y >= target[1] and abs(pos.x - target[0]) <= 2 else room_walk_action(ram, target)
            return TaskResult(TaskStatus.RUNNING, action=ActionResult(action))
        if self._route is None:
            self._route = MultiMapNavTask(waypoints=segment_waypoints("town_south_to_path") + segment_waypoints("path_to_farm"), timeout=6000)
            self._route.reset(world)
        return self._route.step(world)


@dataclass
class ExitToFarmTask(Task):
    """Exit the current farm building without assuming a house-only opener."""

    name: str = "exit_to_farm"
    tasks_dir: str = TASKS_DIR
    house_timeout: int = 2200

    cutscene_mash_limit: int = 240
    # Sticky budget for dialogue / unknown-map thrash (rr-uru1).
    # Power-on D23 hung on dialogue@unknown tilemap=0x08 because the old
    # dismiss counter reset whenever a single free frame cleared needs_input
    # dismiss — mashing forever until the outer return_home / planner budget.
    # This limit only resets on reset() or farm SUCCESS, never mid-thrash.
    dismiss_mash_limit: int = 360
    # Farm visitors own movement before their dialogue opens, and can keep a
    # multi-page box open longer than the unknown-map thrash limit.
    farm_control_limit: int = 1800

    _task: Optional[Task] = field(default=None, init=False)
    _blocked_reason: str = field(default="", init=False)
    _step_count: int = field(default=0, init=False)
    _cutscene_mash_count: int = field(default=0, init=False)
    _dismiss_mash_count: int = field(default=0, init=False)
    # Cumulative frames spent off known exit routes (sticky; rr-uru1).
    _offroute_stuck_frames: int = field(default=0, init=False)
    # A building->farm warp fades in for ~64 frames AFTER player_state and
    # input_lock read "free": buttons are dropped, so the next nav sees zero
    # movement and blacklists free tiles ((9,21) (8,22) (7,21) at the house
    # door, every day) until its own budgets run out. Idle through it here.
    _warped: bool = field(default=False, init=False)
    _fade_wait: int = field(default=0, init=False)
    _farm_control_wait: int = field(default=0, init=False)
    _name_press_step: int = field(default=-(10**9), init=False)
    # The child-naming morning: a person in the doorway that only the wife clears.
    _labor: Optional[Task] = field(default=None, init=False)
    _labor_done: bool = field(default=False, init=False)
    _leaving_cave: bool = field(default=False, init=False)

    def reset(self, world: WorldState) -> None:
        self._labor, self._labor_done = None, False
        self._blocked_reason = ""
        self._step_count = 0
        self._cutscene_mash_count = 0
        self._dismiss_mash_count = 0
        self._offroute_stuck_frames = 0
        self._fade_wait = 0
        self._farm_control_wait = 0
        self._name_press_step = -(10**9)
        tilemap = int(world.ram[ADDR_TILEMAP]) if ADDR_TILEMAP < len(world.ram) else 0
        self._leaving_cave = tilemap in (0x29, 0x34)
        self._warped = not is_farm_tilemap(tilemap)
        if is_farm_tilemap(tilemap):
            self._task = None
            return
        if tilemap == _NAME_TILEMAP:
            # Not a route. Naming from (0, 0) must not become MultiMapNav.
            self._task = None
            return
        if tilemap == 0x34:
            from harvest.tasks.power_berry import CaveWalkTask
            from harvest.tasks.skills import sequence_skills
            from harvest.core.tile_catalog import MOUNTAIN_WALKABLE
            self._task = sequence_skills("leave_winter_summit",
                CaveWalkTask(target=(8, 28), mid_tol=3),
                DirectionalTransitionTask(direction="down", origin_tilemap=0x34,
                                          target_tilemap=0x10, timeout=1800, settle_frames=240),
                CaveWalkTask(target=(27, 16), radius=8, mid_tol=3, timeout=12000,
                             walkable=(MOUNTAIN_WALKABLE | {0xFF})-frozenset({0xA1,0xA7,0x35})))
        elif self._leaving_cave:
            from harvest.tasks.power_berry import CaveWalkTask
            from harvest.tasks.skills import sequence_skills

            # The berry chamber drops south onto the lower corridor. Walk round
            # the east tunnel to the entrance; A4 is a downward cliff face.
            self._task = sequence_skills("leave_mountain_cave",
                CaveWalkTask(target=(23, 7), mid_tol=5, lane_align=2,
                             walkable=frozenset({0xA0, 0xA4, 0xA7, 0xFF, 0xC5})),
                DirectionalTransitionTask(direction="down", origin_tilemap=0x29,
                                          target_tilemap=0x10, timeout=600, settle_frames=90))
        elif is_house_tilemap(tilemap):
            self._task = ExitBuildingTask(
                target_tilemap=FARM_TILEMAP,
                dialog_frames=120,
                timeout=self.house_timeout,
            )
        elif tilemap in {0x22, 0x23}:
            self._task = _ToolShopExitTask()
        elif tilemap in _BUILDING_EXIT_TILEMAPS:
            self._task = DirectionalTransitionTask(
                name="directional_transition_exit_to_farm",
                direction="down",
                origin_tilemap=tilemap,
                target_tilemap=FARM_TILEMAP,
                timeout=1800 if tilemap == BARN_TILEMAP else 1200,
                min_frames_before_success=15,
                stand_tile=FARM_BUILDING_EXIT_STAND_TILES.get(tilemap),
                stand_tolerance=1,
                target_stand_tile=FARM_BUILDING_OUTDOOR_STAND_TILES.get(tilemap),
                target_stand_tolerance=1,
                door_align_px=FARM_BUILDING_EXIT_DOOR_X,
                settle_frames=5,
            )
        elif tilemap in _EXIT_ROUTE_TILEMAPS and (tilemap != 0x24 or self._allow_animal_shop_exit(world.ram)):
            route_name = {
                0x0C: "path_to_farm",
                0x0F: "path_to_farm",
                0x04: "town_to_farm",
                0x05: "event_town_to_farm",
                0x10: "mountain_to_farm",
                0x1C: "shop_to_farm",
                0x24: "animal_shop_to_town",
            }[tilemap]
            waypoints = list(ROUTES.get(route_name, []))
            pos = get_pos_from_ram(world.ram)
            if tilemap == 0x24:
                waypoints = list(ROUTES.get("animal_shop_to_town", [])) + list(ROUTES.get("animal_shop_town_to_farm", []))
            elif tilemap == 0x1C:
                from harvest.maps.map_routes import segment_waypoints
                waypoints = (segment_waypoints("shop_to_town")
                             + segment_waypoints("town_shop_to_path")
                             + segment_waypoints("path_to_farm"))
            elif tilemap == 0x10:
                if int(pos.y) >= 380:
                    # Gate descent, not plaza path_to_farm: (8,7) is 0xFF.
                    waypoints = mountain_exit_then_farm(
                        mountain_downhill_escape(
                            int(pos.x), int(pos.y), tilemap=tilemap
                        )
                    )
                    route_name = "grape_downhill"
            elif is_path_tilemap(tilemap):
                waypoints = path_return_to_farm(
                    int(pos.x), int(pos.y), tilemap=tilemap
                )
            self._task = MultiMapNavTask(
                name=f"return_{route_name}",
                waypoints=list(waypoints),
                timeout=6000,
                initial_settle_frames=30,
            )
        else:
            scene = classify_scene_from_ram(world.ram)
            if scene_indicates_ending(scene) or scene.mode == SceneMode.INVALID_COORDINATES:
                self._task = None
                self._blocked_reason = f"cannot exit to farm from {scene.summary()}"
                return
            if (
                scene.mode == SceneMode.CUTSCENE_EVENT
                or scene.location == SceneLocation.UNKNOWN
                or scene.mode == SceneMode.UNKNOWN_TILEMAP
            ):
                # Mash through event cutscenes in step(); do not invent a house exit.
                self._task = None
                return
            self._task = ExitBuildingTask(
                target_tilemap=FARM_TILEMAP,
                dialog_frames=120,
                timeout=self.house_timeout,
            )
        self._task.reset(world)

    @staticmethod
    def _allow_animal_shop_exit(ram=None) -> bool:
        from harvest.planner.run_strategy import y3_trim_active

        return ram is not None and y3_trim_active(ram)

    @classmethod
    def _has_known_exit_route(cls, tilemap: int, ram=None) -> bool:
        return (
            is_farm_tilemap(tilemap)
            or is_house_tilemap(tilemap)
            or tilemap in _BUILDING_EXIT_TILEMAPS
            or (tilemap in _EXIT_ROUTE_TILEMAPS and (tilemap != 0x24 or cls._allow_animal_shop_exit(ram)))
        )

    def _sticky_offroute_timeout(
        self, scene, *, kind: str
    ) -> Optional[TaskResult]:
        """Fail after sticky off-route budget (does not reset mid-thrash)."""
        self._offroute_stuck_frames += 1
        limit = max(self.dismiss_mash_limit, self.cutscene_mash_limit)
        if self._offroute_stuck_frames > limit:
            return TaskResult(
                status=TaskStatus.FAILURE,
                reason=(
                    f"{kind} timeout after {self._offroute_stuck_frames}f "
                    f"from {scene.summary()}"
                ),
            )
        return None

    def _unknown_map_escape_result(self, scene) -> TaskResult:
        """Multi-face walk + A/B while stuck on unregistered tilemaps.

        Power-on residual tilemap 0x08 at farm-like coords often needs a
        direction change, not pure A-mash, after dialogue text idles.
        """
        faces = ("down", "left", "right", "up")
        face = faces[(self._offroute_stuck_frames // 20) % len(faces)]
        pulse = self._offroute_stuck_frames % 4
        if pulse == 0:
            return TaskResult(
                status=TaskStatus.RUNNING,
                action=ActionResult(make_action(**{face: True}, a=True, b=True)),
                reason=f"unknown-map escape face={face} {scene.summary()}",
            )
        if pulse == 1:
            return dismiss_dialogue_result(
                self._step_count,
                buttons=("a", "b"),
                pulse_every=1,
                reason=f"unknown-map dismiss {scene.summary()}",
            )
        return TaskResult(
            status=TaskStatus.RUNNING,
            action=ActionResult(make_action(**{face: True}, b=True)),
            reason=f"unknown-map walk {face} {scene.summary()}",
        )

    def resume_after_hotswap(self, world: WorldState) -> None:
        tilemap = int(world.ram[ADDR_TILEMAP]) if ADDR_TILEMAP < len(world.ram) else 0
        if is_farm_tilemap(tilemap):
            self._task = None
            return
        if self._task is None:
            self.reset(world)
            return
        resume = getattr(self._task, "resume_after_hotswap", None)
        if callable(resume):
            resume(world)

    def can_start(self, world: WorldState) -> bool:
        return True

    def _labor_result(self, world: WorldState, tilemap: int) -> Optional[TaskResult]:
        """Talk the wife through the crowded child-naming morning, then exit as usual.

        The house exit is a scripted walk from the wake-up spot, so the labor task also walks
        back there; only then does the normal ExitBuildingTask get its frames.
        """
        from harvest.planner.tasks.labor import LaborMorningTask, labor_morning_due

        if self._labor is None and (
            self._labor_done or not is_house_tilemap(tilemap) or not labor_morning_due(world.ram)
        ):
            return None
        if self._labor is None:
            self._labor = LaborMorningTask()
            self._labor.reset(world)
        result = self._labor.step(world)
        if result.status == TaskStatus.RUNNING:
            return result
        self._labor, self._labor_done = None, True
        if self._task is not None:
            self._task.reset(world)
        return None

    def _farm_fade_wait(self) -> Optional[TaskResult]:
        """Neutral frames while the warp fade-in still drops buttons."""
        if not self._warped or self._fade_wait >= FARM_FADE_IN_FRAMES:
            return None
        self._fade_wait += 1
        return TaskResult(
            status=TaskStatus.RUNNING,
            action=ActionResult(make_action()),
            reason=f"farm fade-in {self._fade_wait}/{FARM_FADE_IN_FRAMES}",
        )

    def _name_entry_result(self, world: WorldState) -> Optional[TaskResult]:
        """Submit the name before unknown-map escape can time out into a rescue."""
        choice = name_entry_press(
            world.ram,
            step=self._step_count,
            last_press_step=self._name_press_step,
        )
        if choice is None:
            return None
        buttons, reason, last = choice
        self._name_press_step = last
        self._task = None
        self._blocked_reason = ""
        return TaskResult(
            status=TaskStatus.RUNNING,
            action=ActionResult(make_action(**{button: True for button in buttons})),
            reason=reason,
        )

    def _farm_control_result(self, world: WorldState, scene) -> Optional[TaskResult]:
        """Finish a farm visitor before giving navigation any frames."""
        flags = read_ram_value(world.ram, "game_state")
        if (farm_free_move_ready(world.ram) and not flags & 0x0040
                and read_ram_value(world.ram, "input_lock") == 1):
            self._farm_control_wait = 0
            pos = get_pos_from_ram(world.ram)
            if (read_ram_value(world.ram, "upgrade_flags") & 0xC0
                    and abs(pos.x - 136) <= 12 and 330 <= pos.y < 376):
                return TaskResult(TaskStatus.RUNNING, action=ActionResult(make_action(down=True)),
                                  reason="walk off remodeled house steps")
            return None
        self._farm_control_wait += 1
        if self._farm_control_wait > self.farm_control_limit:
            return TaskResult(
                status=TaskStatus.FAILURE,
                reason=f"farm control timeout after {self._farm_control_wait}f from {scene.summary()}",
            )
        if scene.needs_input_dismiss:
            return dismiss_dialogue_result(
                self._step_count,
                buttons=("a", "b"),
                pulse_every=1,
                reason="dismiss farm visitor before navigation",
            )
        return TaskResult(
            status=TaskStatus.RUNNING,
            action=ActionResult(make_action()),
            reason="waiting for farm visitor to return control",
        )

    def step(self, world: WorldState) -> TaskResult:
        self._step_count += 1
        named = self._name_entry_result(world)
        if named is not None:
            return named
        tilemap = int(world.ram[ADDR_TILEMAP]) if ADDR_TILEMAP < len(world.ram) else 0
        labor = self._labor_result(world, tilemap)
        if labor is not None:
            return labor
        if self._leaving_cave:
            result = self._task.step(world)
            if result.status != TaskStatus.SUCCESS:
                return result
            # Build the ordinary mountain return from the settled landing.
            self.reset(world)
            return TaskResult(TaskStatus.RUNNING, action=ActionResult(make_action()), reason="mountain interior exited")
        scene = classify_scene_from_ram(world.ram)
        if scene_indicates_ending(scene):
            return TaskResult(
                status=TaskStatus.BLOCKED,
                reason=f"cannot exit to farm from {scene.summary()}",
            )

        if is_farm_tilemap(tilemap) and self._farm_control_wait:
            waiting = self._farm_control_result(world, scene)
            if waiting is not None:
                return waiting

        # Settled on farm with no active child → done (clears sticky thrash).
        # When a DirectionalTransition child is still settling on farm, defer
        # to the child so stand/settle frames stay behavior-identical.
        if (
            is_farm_tilemap(tilemap)
            and not scene.is_transient
            and not scene.needs_input_dismiss
            and self._task is None
        ):
            self._offroute_stuck_frames = 0
            self._dismiss_mash_count = 0
            self._cutscene_mash_count = 0
            fade = self._farm_fade_wait()
            if fade is not None:
                return fade
            waiting = self._farm_control_result(world, scene)
            if waiting is not None:
                return waiting
            return TaskResult(status=TaskStatus.SUCCESS, reason=f"tilemap=0x{tilemap:02X}")

        # Drop stale child routes when the live tilemap left their origin
        # (house exit warping onto unregistered 0x08 must not keep house logic).
        if (self._task is not None and not self._has_known_exit_route(tilemap, world.ram)
                and not isinstance(self._task, _ToolShopExitTask)):
            self._task = None

        if scene.is_transient:
            # Mountain/path warps need the exit direction held until the map
            # flips. Neutral waiting froze the Winter lumber return at
            # (328,730), then timed out every later farm errand. Keep the
            # bounded route running; sleep transitions still wait below.
            if (scene.mode == SceneMode.MAP_TRANSITION
                    and (tilemap == 0x10 or is_path_tilemap(tilemap))
                    and isinstance(self._task, MultiMapNavTask)):
                return self._task.step(world)
            # The town-to-path exit still needs its direction while map and
            # coordinates flip; neutral waiting interrupts that transition.
            if isinstance(self._task, _ToolShopExitTask) and self._task._route is not None:
                return self._task.step(world)
            if scene.mode == SceneMode.CUTSCENE_EVENT:
                self._cutscene_mash_count += 1
                timed = self._sticky_offroute_timeout(scene, kind="cutscene/unknown")
                if timed is not None:
                    # Prefer FAILURE so ReturnHome can recover-mash then retry
                    # (BLOCKED was treated as hard stop in older paths).
                    return TaskResult(
                        status=TaskStatus.FAILURE,
                        reason=timed.reason or f"cannot exit to farm from {scene.summary()}",
                    )
                if self._cutscene_mash_count > self.cutscene_mash_limit:
                    return TaskResult(
                        status=TaskStatus.FAILURE,
                        reason=(
                            f"cutscene mash timeout after {self._cutscene_mash_count}f "
                            f"from {scene.summary()}"
                        ),
                    )
                # Unregistered tilemaps: walk+mash, not pure A idle.
                if not self._has_known_exit_route(tilemap, world.ram):
                    return self._unknown_map_escape_result(scene)
                return dismiss_dialogue_result(
                    self._step_count,
                    buttons=("a", "b"),
                    pulse_every=1,
                    reason=f"waiting through {scene.mode.value}",
                )
            # House→farm mid-warp: tilemap flips to farm with y≈212 while
            # player_state still has the transition bit. Neutral wait freezes
            # outdoor control (Gate B / power-on D2). Keep pushing south until
            # coordinates settle near the door front (~344).
            if is_farm_tilemap(tilemap):
                # Building exits own their destination stand.  In particular,
                # the shed passes through a plausible farm y before snapping
                # to its real outside door; do not let the generic house gate
                # finish the transition early.
                if isinstance(self._task, DirectionalTransitionTask) and (
                    self._task.origin_tilemap in _BUILDING_EXIT_TILEMAPS
                ):
                    return self._task.step(world)
                pos_y = get_pos_from_ram(world.ram).y
                if pos_y < 330:
                    return TaskResult(
                        status=TaskStatus.RUNNING,
                        action=ActionResult(make_action(down=True, b=True)),
                        reason=f"finish farm mid-warp y={pos_y}",
                    )
                # Mid-warp finished enough to count as on-farm.
                self._offroute_stuck_frames = 0
                self._task = None
                self._warped = True
                fade = self._farm_fade_wait()
                if fade is not None:
                    return fade
                waiting = self._farm_control_result(world, scene)
                if waiting is not None:
                    return waiting
                return TaskResult(
                    status=TaskStatus.SUCCESS,
                    reason=f"tilemap=0x{tilemap:02X} mid-warp settle y={pos_y}",
                )
            # Non-farm transition (sleep/map): sticky budget so we never idle forever.
            timed = self._sticky_offroute_timeout(scene, kind="transition")
            if timed is not None:
                return timed
            return TaskResult(
                status=TaskStatus.RUNNING,
                action=ActionResult(make_action()),
                reason=f"waiting through {scene.summary()}",
            )

        if scene.needs_input_dismiss:
            self._dismiss_mash_count += 1
            timed = self._sticky_offroute_timeout(scene, kind="dialogue dismiss")
            if timed is not None:
                return timed
            if self._dismiss_mash_count > self.dismiss_mash_limit:
                return TaskResult(
                    status=TaskStatus.FAILURE,
                    reason=(
                        f"dialogue dismiss timeout after {self._dismiss_mash_count}f "
                        f"from {scene.summary()}"
                    ),
                )
            if not self._has_known_exit_route(tilemap, world.ram):
                return self._unknown_map_escape_result(scene)
            return dismiss_dialogue_result(
                self._step_count,
                buttons=("a", "b"),
                pulse_every=1,
                reason=f"dismiss {scene.mode.value} before exit",
            )

        # Free input on unregistered / no-route map: sticky escape, do not
        # reset thrash counters (intermittent dialogue was the D23 hang).
        if not self._has_known_exit_route(tilemap, world.ram):
            timed = self._sticky_offroute_timeout(scene, kind="unknown-map")
            if timed is not None:
                return timed
            return self._unknown_map_escape_result(scene)

        # Known building / town / path route — progress may clear sticky budget
        # only after a short free streak is unnecessary; keep sticky until farm.
        if self._blocked_reason:
            return TaskResult(status=TaskStatus.BLOCKED, reason=self._blocked_reason)
        if is_farm_tilemap(tilemap) and self._task is None:
            waiting = self._farm_control_result(world, scene)
            if waiting is not None:
                return waiting
            return TaskResult(status=TaskStatus.SUCCESS, reason=f"tilemap=0x{tilemap:02X}")
        if self._task is None:
            # Rebuild route without wiping sticky counters (manual partial reset).
            blocked = self._blocked_reason
            stuck = self._offroute_stuck_frames
            dismiss = self._dismiss_mash_count
            cut = self._cutscene_mash_count
            steps = self._step_count
            self.reset(world)
            self._offroute_stuck_frames = stuck
            self._dismiss_mash_count = dismiss
            self._cutscene_mash_count = cut
            self._step_count = steps
            self._blocked_reason = blocked or self._blocked_reason
            if self._blocked_reason:
                return TaskResult(status=TaskStatus.BLOCKED, reason=self._blocked_reason)
            if is_farm_tilemap(
                int(world.ram[ADDR_TILEMAP]) if ADDR_TILEMAP < len(world.ram) else tilemap
            ):
                return TaskResult(status=TaskStatus.SUCCESS, reason=f"tilemap=0x{tilemap:02X}")
            if self._task is None:
                timed = self._sticky_offroute_timeout(scene, kind="no-exit-route")
                if timed is not None:
                    return timed
                return self._unknown_map_escape_result(scene)
        result = self._task.step(world)
        if result.status == TaskStatus.SUCCESS and is_farm_tilemap(tilemap):
            self._task = None
            waiting = self._farm_control_result(world, scene)
            if waiting is not None:
                return waiting
        return result


@dataclass
class FarmExitTask(Task):
    """BFS walk to the west farm gate (shop/town approach).

    Pure B-run left/up thrashes from the shipping bin / south farm after a
    berry ship. Delegate to NavTask so debris and long hops path correctly.
    """

    name: str = "farm_exit"
    target_px: Point = field(default_factory=lambda: Point(40, 424))
    radius: int = 16
    timeout: int = 10000

    _nav: Optional[Task] = field(default=None, init=False, repr=False)
    _dismiss_frames: int = field(default=0, init=False)

    def reset(self, world: WorldState) -> None:
        self._dismiss_frames = 0
        pos = get_pos_from_ram(world.ram)
        tilemap = (
            int(world.ram[ADDR_TILEMAP]) if ADDR_TILEMAP < len(world.ram) else FARM_TILEMAP
        )
        # Bin y=28 is north of the y=31 fence. farm_south_to_west_gate first
        # hop is berry (55,60) — 10k hug. Pinch via farm_exit_waypoints.
        waypoints = farm_exit_waypoints(pos.x, pos.y, tilemap)
        if not waypoints:
            waypoints = [
                Waypoint(
                    tilemap=FARM_TILEMAP,
                    target_px=(self.target_px.x, self.target_px.y),
                    radius=self.radius,
                )
            ]
        self._nav = MultiMapNavTask(
            name=f"{self.name}_multi_nav",
            waypoints=waypoints,
            timeout=self.timeout,
            initial_settle_frames=0,
        )
        self._nav.reset(world)

    def can_start(self, world: WorldState) -> bool:
        return True

    def step(self, world: WorldState) -> TaskResult:
        input_lock = int(world.ram[ADDR_INPUT_LOCK]) if ADDR_INPUT_LOCK < len(world.ram) else 1
        shipping = shipping_scene_needs_dismiss(world.ram)
        try:
            hour = int(read_ram_value(world.ram, "hour") or 0)
        except Exception:
            hour = 0
        # HaveLunch (12:00): d-pad is ignored while lock stays 1. Power-on
        # grape-return sat at (7,27) through noon then 5pm shipping A-pulse.
        if hour == 12 and not shipping and input_lock == 1:
            self._dismiss_frames += 1
            return dismiss_dialogue_result(
                self._dismiss_frames,
                buttons=("a",),
                pulse_every=4,
                reason="have lunch",
            )
        if shipping or input_lock != 1:
            # Must pulse A (press/release). Frame 0 every step *holds* A and
            # ShippingSceneDialogue never sees an edge (bank_81 $096F=2).
            self._dismiss_frames += 1
            return dismiss_dialogue_result(
                self._dismiss_frames,
                buttons=("a",),
                pulse_every=2,
                reason="shipping scene" if shipping else "input locked",
            )

        if self._nav is None:
            self.reset(world)
        assert self._nav is not None
        result = self._nav.step(world)
        if result.status == TaskStatus.SUCCESS:
            return TaskResult(status=TaskStatus.SUCCESS, reason="arrived west gate")
        if result.status in (TaskStatus.FAILURE, TaskStatus.BLOCKED):
            return TaskResult(
                status=TaskStatus.FAILURE,
                reason=result.reason or "farm_exit timeout",
            )
        return result
