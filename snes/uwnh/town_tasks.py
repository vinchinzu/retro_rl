"""Town tasks over the live 32x32 WRAM tilemap: walk, enter, talk, leave.

``FacilityTask`` is the base for everything done across a counter: it walks to
the building, opens the clerk's menu, and walks back out.
"""

from __future__ import annotations

from collections import deque

from retro_harness.protocol import TaskResult, TaskStatus, WorldState

from .combat_tasks import PersonalDuelTask
from .nav_primitives import IDLE, PRESS_A, PRESS_B, PRESS_DOWN, PRESS_LEFT, PRESS_RIGHT, PRESS_UP, step_toward
from .task_base import PulseTask
from .town_nav import find_town_path, resolve_building_door
from .uwnh_screens import FACILITY_MENU_SCREENS, Screen, detect_screen, is_controllable_town
from .uwnh_state import UwnhState, read_state


class TilemapWalkTask(PulseTask):
    """Walk to a building door or (x, y) tile using the live 32x32 WRAM tilemap.

    Uses true ``(town_x, town_y)`` coordinates and live BFS over ``0x0E6A7``
    with NPC avoidance and dynamic obstacle discovery.
    """

    def __init__(
        self,
        building: str | None = None,
        target_xy: tuple[int, int] | None = None,
        *,
        max_frames: int = 1200,
        stall_frames: int = 24,
        name: str | None = None,
    ) -> None:
        if building is None and target_xy is None:
            raise ValueError("TilemapWalkTask requires either building or target_xy")
        self.building = building
        self.target_xy = target_xy
        self.max_frames = max_frames
        self.stall_frames = stall_frames
        self.name = name or f"tilemap_walk({building or target_xy})"

    def reset(self, world: WorldState) -> None:
        self._reset_base()
        self._same_pos_frames = 0
        self._attempted_tile = None
        self._blocked_extra = set()
        state = read_state(world.ram)
        self._last_pos = (state.town_x or 0, state.town_y or 0)
        if self.target_xy is not None:
            self._goal = self.target_xy
        elif self.building is not None:
            self._goal = resolve_building_door(world.ram, self.building)
            if self._goal is None:
                self._error = f"building {self.building!r} not found in town tilemap"

    def can_start(self, world: WorldState) -> bool:
        return is_controllable_town(read_state(world.ram))

    def step(self, world: WorldState) -> TaskResult:
        if self._error is not None or self._goal is None:
            return self._fail(self._error or "no goal")

        state = read_state(world.ram)
        pos = (state.town_x or 0, state.town_y or 0)
        if pos == self._goal:
            return self._ok(f"arrived at {pos}")

        spent = self._tick(state)
        if spent is not None:
            return spent

        if pos == self._last_pos:
            self._same_pos_frames += 1
            if self._same_pos_frames >= self.stall_frames:
                if self._attempted_tile is not None and self._attempted_tile != self._goal:
                    self._blocked_extra.add(self._attempted_tile)
                self._same_pos_frames = 0
        else:
            self._last_pos = pos
            self._same_pos_frames = 0

        path = find_town_path(
            world.ram,
            pos,
            self._goal,
            blocked_extra=frozenset(self._blocked_extra),
            avoid_npcs=True,
        )
        if path is None or len(path) < 2:
            # Clear temporary dynamic blocks (e.g. an NPC moved away) and retry once.
            if self._blocked_extra:
                self._blocked_extra.clear()
                path = find_town_path(world.ram, pos, self._goal, avoid_npcs=False)
            if path is None or len(path) < 2:
                return self._fail(f"no path from {pos} to {self._goal}")

        nxt = path[1]
        self._attempted_tile = nxt
        return self._run(step_toward(pos, nxt), f"{pos}->{nxt} (goal {self._goal})")


class EnterAndTalkToClerkTask(PulseTask):
    """Step UP into a building door, walk to ``npcs[0]`` at ``(cx, cy+2)``, and open its menu.

    Works port-agnostically across Harbor, Market, Shipyard, Bar, Inn, Bank,
    Guild, and Item Shop. Also handles greeting/tutorial dialogue cleanly.
    """

    def __init__(
        self,
        *,
        target_screen: Screen | None = None,
        max_frames: int = 2400,
        stall_frames: int = 12,
        name: str = "enter_and_talk",
    ) -> None:
        self.target_screen = target_screen
        self.max_frames = max_frames
        self.stall_frames = stall_frames
        self.name = name

    def reset(self, world: WorldState) -> None:
        del world
        self._reset_base("enter_door")
        self._last_pos = None
        self._same_pos_frames = 0
        self._attempted_tile = None
        self._blocked_tiles = set()
        self._doorstep_frames = 0
        self._duel: PersonalDuelTask | None = None

    @staticmethod
    def _indoor_bfs_next(
        start: tuple[int, int],
        goal: tuple[int, int],
        blocked: set[tuple[int, int]],
    ) -> tuple[int, int] | None:
        """Shortest 4-way indoor step toward ``goal`` avoiding learned obstacles.

        Expansion order ``(+1,0), (-1,0), (0,+1), (0,-1)`` matches the historical
        horizontal-first clerk walk when unobstructed (zero European regression).
        """
        if start == goal:
            return start
        q = deque([start])
        prev: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
        while q:
            cx, cy = q.popleft()
            if (cx, cy) == goal:
                cur: tuple[int, int] = goal
                while prev[cur] is not None and prev[cur] != start:
                    cur = prev[cur]  # type: ignore[assignment]
                return cur
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = cx + dx, cy + dy
                if not (0 <= nx <= 24 and 0 <= ny <= 24):
                    continue
                if (nx, ny) in prev or ((nx, ny) in blocked and (nx, ny) != goal):
                    continue
                prev[(nx, ny)] = (cx, cy)
                q.append((nx, ny))
        return None

    def _matches_target(self, state: UwnhState, screen: Screen) -> bool:
        # Never treat outdoor walking/fade (0x40) or indoor walking at the counter (0x3C)
        # as an already-open facility menu.
        if state.game_mode in (0x3C, 0x40):
            return False
        if self.target_screen is not None:
            return screen == self.target_screen
        if screen == Screen.SUBMENU and ((state.camera_x or 0) != 0 or (state.camera_y or 0) != 0):
            return False
        return screen in FACILITY_MENU_SCREENS

    def step(self, world: WorldState) -> TaskResult:
        state = read_state(world.ram)
        screen = detect_screen(state)
        if self._duel is not None or screen == Screen.DUEL:
            if self._duel is None:
                self._duel = PersonalDuelTask()
                self._duel.reset(world)
            res = self._duel.step(world)
            if res.status == TaskStatus.RUNNING:
                return res
            self._duel = None
            if res.status == TaskStatus.FAILURE:
                return self._fail(res.reason or "bar duel lost")
            self._frames = 0
            self._enter_phase("wait_indoor")
            return self._run(IDLE, "won bar duel")
        early = self._tick(state)
        if early is not None:
            return early

        if self._phase != "enter_door" and self._matches_target(state, screen):
            return self._ok(f"reached {screen}")

        if self._phase == "enter_door":
            if self._phase_frames <= 24:
                return self._run(PRESS_UP, "step into door")
            self._enter_phase("wait_indoor")
            return self._run(IDLE, "fade in")

        if self._phase == "wait_indoor":
            if screen == Screen.INDOOR_WALK:
                self._enter_phase("walk_clerk")
                return self._run(IDLE, "indoor")
            # A passer-by (or a dog) can stop us on the doorstep. Once that dialogue is
            # gone go UP again: another A would only restart it.
            self._doorstep_frames = self._doorstep_frames + 1 if is_controllable_town(state) else 0
            if self._doorstep_frames >= 20:
                self._doorstep_frames = 0
                self._enter_phase("enter_door")
                return self._run(PRESS_UP, "retry door")
            if screen == Screen.DIALOGUE or (self._phase_frames > 160 and self._phase_frames % 16 < 4):
                return self._beat(PRESS_A, "clear entry dialog", period=16)
            return self._run(IDLE, "wait fade")

        if self._phase == "walk_clerk":
            if screen != Screen.INDOOR_WALK:
                self._enter_phase("talk")
                return self._run(IDLE, "left walk")
            if not state.npcs:
                self._enter_phase("talk")
                return self._run(PRESS_A, "no npc, talk")
            cx, cy, _ = state.npcs[0]
            tx, ty = cx, cy + 2
            px, py = state.screen_x or 0, state.screen_y or 0
            pos = (px, py)
            if pos == (tx, ty):
                self._enter_phase("face_up")
                self._same_pos_frames = 0
                self._attempted_tile = None
                return self._run(PRESS_UP, "face clerk")
            if pos == self._last_pos:
                self._same_pos_frames += 1
                if self._same_pos_frames >= self.stall_frames:
                    if self._attempted_tile is not None and self._attempted_tile != (tx, ty):
                        self._blocked_tiles.add(self._attempted_tile)
                    self._same_pos_frames = 0
            else:
                self._last_pos = pos
                self._same_pos_frames = 0
            nxt = self._indoor_bfs_next(pos, (tx, ty), self._blocked_tiles)
            if nxt is None and self._blocked_tiles:
                self._blocked_tiles.clear()
                nxt = self._indoor_bfs_next(pos, (tx, ty), self._blocked_tiles)
            if nxt is None:
                return self._fail(f"no indoor path from {pos} to {(tx, ty)}")
            self._attempted_tile = nxt
            return self._run(step_toward(pos, nxt), f"indoor {pos}->{nxt} (goal {(tx, ty)})")

        if self._phase == "face_up":
            if self._phase_frames <= 14:
                return self._run(PRESS_UP, "face up")
            if self._phase_frames <= 20:
                return self._run(IDLE, "settle")
            self._enter_phase("talk")
            return self._run(PRESS_A, "talk A")

        # talk phase: pulse A cleanly through greeting/tutorial dialogue until facility menu opens.
        # If still on INDOOR_WALK after talking, retry face_up -> A (handles step-animation turn drop).
        if screen == Screen.INDOOR_WALK and self._phase_frames >= 60:
            self._enter_phase("face_up")
            return self._run(PRESS_UP, "retry face up")
        return self._beat(PRESS_A, f"advance dialog ({screen})", period=18)


class ExitBuildingWalkTask(PulseTask):
    """Exit any facility menu with B pulses and walk DOWN out the door back to town."""

    name = "exit_building_walk"

    def __init__(self, *, max_frames: int = 900) -> None:
        self.max_frames = max_frames

    def reset(self, world: WorldState) -> None:
        del world
        self._reset_base()
        self._last_indoor_pos = None
        self._stall_frames = 0
        self._scan_dir = -1
        self._horiz_steps = 0
        self._hop: list = []  # moves left around a lamp or stool in the scanned row
        self._hop_frames = 0

    def step(self, world: WorldState) -> TaskResult:
        state = read_state(world.ram)
        if is_controllable_town(state):
            return self._ok("back in town")

        spent = self._tick(state)
        if spent is not None:
            return spent

        screen = detect_screen(state)
        if screen == Screen.INDOOR_WALK or state.game_mode == 0x3C:
            pos = (state.screen_x or 0, state.screen_y or 0)
            if self._hop:
                self._hop_frames += 1
                if pos != self._last_indoor_pos:
                    self._last_indoor_pos = pos
                    self._hop.pop(0)
                    self._hop_frames = 0
                elif self._hop_frames >= 14:  # a wall, not furniture
                    self._hop.clear()
                    self._scan_dir = -self._scan_dir
                if self._hop:
                    return self._run(self._hop[0], "step around furniture")
                self._stall_frames = 0
                return self._run(PRESS_DOWN, "probe door DOWN")
            if pos == self._last_indoor_pos:
                self._stall_frames += 1
            else:
                self._last_indoor_pos = pos
                self._stall_frames = 0
                # After stepping 1 tile sideways along the south wall, immediately probe DOWN for the doorway.
                if self._horiz_steps > 0:
                    self._horiz_steps = 0
                    return self._run(PRESS_DOWN, "probe door DOWN")
            # If walking DOWN hit the south wall off-center from the exit doorway,
            # scan along the south wall (LEFT first, then reverse to RIGHT on wall hit).
            if self._stall_frames >= 8:
                act = PRESS_LEFT if self._scan_dir < 0 else PRESS_RIGHT
                if self._horiz_steps >= 14:
                    self._hop = [PRESS_UP, act]
                    self._hop_frames = 0
                    self._horiz_steps = 0
                    return self._run(PRESS_UP, "step around furniture")
                self._horiz_steps += 1
                return self._run(act, "scan wall for door")
            return self._run(PRESS_DOWN, "walk out door")
        self._stall_frames = 0
        self._horiz_steps = 0
        if screen == Screen.DIALOGUE:
            return self._beat(PRESS_A, "clear dialog", period=16, clock=self._frames)
        return self._beat(PRESS_B, f"B from {screen}", period=20, clock=self._frames)


class FacilityTask(PulseTask):
    """Walk to a building, work its counter menu, and walk back out."""

    def __init__(self, *, exit_after: bool = True, max_frames: int = 5000) -> None:
        self.exit_after = exit_after
        self.max_frames = max_frames
        self._walk: TilemapWalkTask | None = None
        self._enter: EnterAndTalkToClerkTask | None = None
        self._exit: ExitBuildingWalkTask | None = None

    def _reset_facility(self) -> None:
        self._reset_base()
        self._walk = None
        self._enter = None
        self._exit = None

    def _begin_walk(self, world: WorldState, building: str) -> None:
        self._walk = TilemapWalkTask(building=building, name=f"walk_{building}")
        self._walk.reset(world)
        self._enter_phase("walk")

    def _begin_enter(self, world: WorldState, target_screen: Screen | None, *, max_frames: int = 2400) -> TaskResult:
        self._enter = EnterAndTalkToClerkTask(target_screen=target_screen, max_frames=max_frames, name=f"enter_{self.name}")
        self._enter.reset(world)
        self._enter_phase("enter")
        return self._run(IDLE, "enter")

    def _step_walk_or_enter(
        self,
        world: WorldState,
        *,
        target_screen: Screen | None,
        next_phase: str,
        enter_max_frames: int = 2400,
    ) -> TaskResult | None:
        if self._phase == "walk":
            assert self._walk is not None
            res = self._walk.step(world)
            if res.status == TaskStatus.SUCCESS:
                return self._begin_enter(world, target_screen, max_frames=enter_max_frames)
            return res
        if self._phase == "enter":
            assert self._enter is not None
            res = self._enter.step(world)
            if res.status == TaskStatus.SUCCESS:
                self._enter_phase(next_phase)
                return self._run(IDLE, "menu open")
            return res
        return None

    def _begin_exit(self, world: WorldState, reason: str = "done") -> TaskResult:
        if not self.exit_after:
            return self._ok(reason)
        self._exit = ExitBuildingWalkTask(max_frames=1200)
        self._exit.reset(world)
        self._enter_phase("exit")
        return self._run(IDLE, "exit")
