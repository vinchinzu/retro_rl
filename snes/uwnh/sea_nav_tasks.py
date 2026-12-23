"""World-map sailing: follow an A* water route and dock at the target port."""

from __future__ import annotations

from collections import Counter

from retro_harness.protocol import TaskResult, TaskStatus, WorldState

from .combat_tasks import NavalBattleTask
from .items import BALM
from .naval_grid import in_battle
from .nav_primitives import (
    HEADING_ACTIONS,
    IDLE,
    PRESS_A,
    PRESS_B,
    PRESS_DOWN,
    PRESS_LEFT,
    PRESS_R,
    PRESS_RIGHT,
    PRESS_UP,
)
from .sea_nav_utils import (
    PortRoutePlan,
    _resolve_port,
    _rotate_heading,
    choose_heading_for_target,
    has_at_sea_transition_signature,
    plan_route_between_points,
    plan_route_to_world_xy,
)
from .task_base import PulseTask
from .uwnh_screens import Screen, detect_screen, is_controllable_town
from .uwnh_state import UwnhState, read_sea_message, read_state
from .xmenu_tasks import UseItemTask

#: Sea action wheel (``0x005D``): 0=Sail (center), 1=Lookout, 2=Anchor, 3=Parley, 4=Battle.
WHEEL_ANCHOR = 2
#: Frames the wheel signature must hold before it counts as open.
WHEEL_STABLE = 6

#: Red Landing Flag slot (``0x13BD7``, 8-slot clockwise ring from NNW) per heading.
_FLAG_SLOT = {"N": 0, "NE": 1, "E": 2, "SE": 4, "S": 5, "SW": 5, "W": 6, "NW": 7}

#: Helm rotations tried in turn after a coastline stall / a refused landing.
_UNSTICK_OFFSETS = (-1, 1, -2, 2, -3, 3, 4)
#: Headings to bump the town icon with, relative to its bearing; then one anchor landing.
_DOCK_BUMP_OFFSETS = (0, -1, 1, -2, 2, -3, 3)
_DOCK_CYCLE = len(_DOCK_BUMP_OFFSETS) + 1

LAND_PROMPT = 0x5B
LOW_SPEED = 20
#: The storm warning is read and dismissed by then; ships sink from about 150 frames on.
STORM_BOX_FRAMES = 110
INFO_HOLD_FRAMES = 8
INFO_SETTLE_FRAMES = 45


def _is_dock_prompt(state: UwnhState) -> bool:
    """ "Would you like to stop in <Port>?" including its Thumbs Up/Down box."""
    return (
        state.port_rom_index == 255
        and state.port_id == 0x48
        and state.game_mode != 0x1A
        and state.menu_indicator in (0x03, 0x09, 0x0B, 0x0D, 0x0F, 0x4C, 0x72)
    )


class WorldMapRouteTask(PulseTask):
    """Pilot to a port (or a world tile) and optionally dock.

    ``require_port_entry`` succeeds only in the target's controllable town.
    Without it, arriving next to the port is enough. Pirates and story fleets
    met on the way are handled by ``battle_mode`` (``flee`` or ``board``).
    """

    name = "world_map_route"

    def __init__(
        self,
        target_port_ref: str,
        *,
        target_xy: tuple[int, int] | None = None,
        approach_radius: int = 6,
        route_timeout_frames: int = 36000,
        dock_timeout_frames: int = 3600,
        info_check_interval: int = 300,
        dock_on_arrival: bool = True,
        require_port_entry: bool = False,
        route_plan: PortRoutePlan | None = None,
        battle_mode: str = "flee",
    ) -> None:
        self.target_port_ref = target_port_ref
        self.explicit_target_xy = target_xy
        self.approach_radius = approach_radius
        self.route_timeout_frames = route_timeout_frames
        self.dock_timeout_frames = dock_timeout_frames
        self.info_check_interval = info_check_interval
        self.dock_on_arrival = dock_on_arrival
        self.require_port_entry = require_port_entry
        self.battle_mode = battle_mode
        self._preset_plan = route_plan
        self._plan: PortRoutePlan | None = None
        try:
            _, self._port_index, px, py = _resolve_port(target_port_ref)
            self._port_xy: tuple[int, int] | None = (px, py)
        except (KeyError, ValueError):
            self._port_index = None
            self._port_xy = None

    def can_start(self, world: WorldState) -> bool:
        return has_at_sea_transition_signature(read_state(world.ram))

    def reset(self, world: WorldState) -> None:
        state = read_state(world.ram)
        self._reset_base("sail")
        self._jammed: set[tuple[int, int]] = set()  # tiles that refused the ship on this voyage
        self._set_plan(self._preset_plan or self._make_plan((state.world_x or 0, state.world_y or 0)))
        self._last_pos: tuple[int, int] | None = None
        self._stalled_frames = 0
        self._unstick_frames = 0
        self._unstick_attempt = 0
        self._keep_unstick = False  # peeling clear of a declined port: motion must not cancel it
        self._was_declining_dock = False
        self._last_wheel_close = -100
        self._info_phase = 0
        self._wheel_stable = 0
        self._dialog_stable = 0
        self._deck_stable = 0
        self._fight = None
        self._storm_frames = 0  # since the mate called the storm we are in
        self._balm: UseItemTask | None = None
        # Docking
        self._docking = False
        self._dock_frames = 0
        self._dock_stall_frames = 0
        self._box_frames = 0
        self._land_prompt_frames = 0
        self._port_list_frames = 0
        self._coast_menu_frames = 0
        self._dock_tries: Counter[tuple[int, int]] = Counter()  # headings used up, per tile
        self._wheel_frames = 0
        self._wheel_already_open = False
        self._anchor_ready = False
        self._flag_clicks = 0

    # -- planning -----------------------------------------------------------

    def _make_plan(self, xy: tuple[int, int]) -> PortRoutePlan:
        if self.explicit_target_xy is not None:
            return plan_route_to_world_xy(xy, self.explicit_target_xy, target_name=self.target_port_ref, avoid=frozenset(self._jammed))
        return plan_route_between_points(xy, self.target_port_ref, avoid=frozenset(self._jammed))

    def _set_plan(self, plan: PortRoutePlan) -> None:
        self._plan = plan
        self._path = plan.path
        self._path_index = 0
        self._target_xy = plan.path[-1] if plan.path else None

    def _replan_around(self, xy: tuple[int, int]) -> None:
        """Route afresh, treating the tile that just refused the ship as land."""
        refused = self._pick_waypoint(xy)
        if refused not in (xy, self._target_xy):
            self._jammed.add(refused)
        try:
            self._set_plan(self._make_plan(xy))
        except ValueError:
            self._jammed.clear()  # we were stopped by something else than land

    def _pick_waypoint(self, xy: tuple[int, int]) -> tuple[int, int]:
        """Next path tile after the closest one ahead (never backtracks)."""
        if not self._path:
            return self._target_xy or xy
        ahead = range(self._path_index, min(self._path_index + 20, len(self._path)))
        self._path_index = min(
            ahead, key=lambda i: abs(xy[0] - self._path[i][0]) + abs(xy[1] - self._path[i][1])
        )
        return self._path[min(self._path_index + 1, len(self._path) - 1)]

    def _at_target(self, xy: tuple[int, int]) -> bool:
        if self._target_xy is None:
            return False
        off = max(abs(xy[0] - self._target_xy[0]), abs(xy[1] - self._target_xy[1]))
        if not self.require_port_entry:
            return off <= self.approach_radius
        # Follow the channel to its last water tile, or one short of it when the
        # port icon already opened the wheel or blocks the final tile (within 2 of port).
        port_off = max(abs(xy[0] - self._port_xy[0]), abs(xy[1] - self._port_xy[1])) if self._port_xy else off
        return off == 0 or (
            off <= 1 and port_off <= 2 and (self._wheel_stable >= WHEEL_STABLE or self._stalled_frames >= 60)
        )

    # -- main loop ----------------------------------------------------------

    def step(self, world: WorldState) -> TaskResult:
        state = read_state(world.ram)
        screen = detect_screen(state)
        self._frames += 1
        if state.world_x is None or state.world_y is None:
            return self._fail("world position unknown")
        xy = (state.world_x, state.world_y)

        # Already inside a port (entered on approach): finish the arrival.
        if self.require_port_entry and self.dock_on_arrival and state.port_rom_index not in (None, 255):
            return self._step_dock(state, screen, xy)

        wheel_sig = self._track_wheel(state)
        early = self._step_fight(world) or self._step_storm(world) or self._clear_overlays(state, xy)
        if early is not None:
            return early

        # Deck cutscene before a story/pirate battle (e.g. the Turkish fleets). The
        # same signature flickers on open water and while the wheel is up, where A
        # would open it or pick an icon.
        deck = (
            not wheel_sig
            and self._wheel_frames == 0
            and state.port_rom_index == 255
            and state.port_id in (0x30, 0x75)
            and state.menu_indicator in (0x06, 0x09, 0x0B, 0x0D, 0x0F, 0x45, 0x55)
        )
        self._deck_stable = self._deck_stable + 1 if deck else 0
        if self._deck_stable >= 4:
            return self._beat(PRESS_A, "advance pre-battle cutscene", period=18, clock=self._frames)

        # A on open water opens the wheel, so only answer a dialogue that lasts.
        self._dialog_stable = self._dialog_stable + 1 if screen == Screen.DIALOGUE and not wheel_sig else 0
        if self._dialog_stable >= 8:
            if self._wheel_frames >= 102 and state.port_id != 0x48:
                self._dock_tries[xy] += 1  # "We can't land there.": aim elsewhere next time
            self._info_phase = 0
            self._reset_wheel_script()
            return self._beat(PRESS_A, "clear at-sea dialogue", period=16, clock=self._dialog_stable)

        arrived = self._docking or self._at_target(xy)
        if self._wheel_stable >= WHEEL_STABLE and self._info_phase == 0 and not arrived:
            # An open wheel mid-voyage means we bumped land: close it and peel away.
            if self._frames - self._last_wheel_close > 60:
                self._last_wheel_close = self._frames
                self._unstick(90)
            return self._close_wheel(self._frames)

        if arrived:
            return self._arrive(state, screen, xy)
        if self._frames >= self.route_timeout_frames:
            return self._fail(f"route timeout at {xy}")

        self._track_stall(state, xy)
        if self._stalled_frames >= 180:
            self._stalled_frames = 0
            self._unstick(90)
            if self._preset_plan is None:
                self._replan_around(xy)
                if self._at_target(xy):
                    return self._arrive(state, screen, xy)
        self._last_pos = xy

        heading = choose_heading_for_target(xy, self._pick_waypoint(xy))
        if heading is None:
            if self._target_xy is not None and max(abs(xy[0] - self._target_xy[0]), abs(xy[1] - self._target_xy[1])) <= 1:
                return self._arrive(state, screen, xy)
            return self._fail(f"no heading toward target from {xy}")
        if self._unstick_frames > 0:
            heading = _rotate_heading(heading, _UNSTICK_OFFSETS[(self._unstick_attempt - 1) % len(_UNSTICK_OFFSETS)])
            self._unstick_frames -= 1
            if self._unstick_frames == 0:
                self._keep_unstick = False
        return self._step_info_check() or self._run(HEADING_ACTIONS[heading], f"sail toward {self.target_port_ref} ({heading})")

    def _step_info_check(self) -> TaskResult | None:
        """Open the R speed/wind pane every ``info_check_interval`` frames (0 = never)."""
        if self.info_check_interval <= 0:
            return None
        if self._frames % self.info_check_interval == 0:
            self._info_phase = 1
        if self._info_phase == 0:
            return None
        btn = PRESS_R if self._info_phase <= INFO_HOLD_FRAMES else IDLE
        self._info_phase = (self._info_phase + 1) % (INFO_HOLD_FRAMES + INFO_SETTLE_FRAMES + 1)
        return self._run(btn, "sample speed/wind pane")

    def _track_wheel(self, state: UwnhState) -> bool:
        """Debounce the five-icon wheel; ``menu_flag_alt`` flickers once it is open."""
        latched = self._wheel_stable > 0
        sig = (
            state.port_rom_index == 255
            and state.port_id != 0x48
            and (state.menu_indicator in (0x0F, 0x10) or (state.menu_indicator == 0x03 and latched))
            and state.menu_depth in (0, 1)
            and state.game_mode in (0x50, 0x80, 0x90, 0xF0)
            and (
                state.menu_flag_alt == 0x10
                or (state.menu_indicator == 0x0F and state.menu_depth == 0x01)
                or latched
            )
        )
        self._wheel_stable = self._wheel_stable + 1 if sig else 0
        return sig

    def _track_stall(self, state: UwnhState, xy: tuple[int, int]) -> None:
        if self._last_pos is None:
            return
        slow = state.flagship_speed is not None and state.flagship_speed < LOW_SPEED
        if xy == self._last_pos or slow:
            self._stalled_frames += 1
            return
        self._stalled_frames = 0
        if not self._keep_unstick:
            self._unstick_frames = 0

    def _unstick(self, frames: int) -> None:
        self._unstick_attempt += 1
        self._unstick_frames = frames

    def _clear_overlays(self, state: UwnhState, xy: tuple[int, int]) -> TaskResult | None:
        """Dismiss anything that is neither open water, the wheel, nor our port."""
        if state.port_rom_index != 255:
            return None
        # Auto-sail's list means a wheel press hit the wrong icon, so start that over.
        # (0xF7 outlives the list; with indicator 0x0F/0x10 it is just the wheel, and
        # rotating the landing flag briefly flashes 0x50 for 1 frame, so debounce >= 4.)
        port_list = state.port_id == 0xF7 and state.menu_indicator == 0x50 and state.game_mode in (0x00, 0x50, 0xF0)
        self._port_list_frames = self._port_list_frames + 1 if port_list else 0
        if self._port_list_frames >= 4:
            if self._wheel_frames > 0:
                self._dock_tries[xy] += 1
            self._reset_wheel_script()
            return self._beat(PRESS_B, "close Region/Port List", period=18, clock=self._port_list_frames)
        # Crew wages / "To automatically sail..." / "We can't land there."
        if (
            self._wheel_stable < WHEEL_STABLE
            and state.port_id in (0x64, 0x6C, 0x81)
            and state.menu_indicator == 0x0F
            and state.menu_flag_alt == 0x00
            and state.game_mode in (0x50, 0x90, 0xF0)
        ):
            return self._beat(PRESS_A, "dismiss sea banner", period=18, clock=self._frames)
        # "Shall we land here?" (shore/village landing, never a port): always decline.
        asked = state.port_id == LAND_PROMPT
        self._land_prompt_frames = self._land_prompt_frames + 1 if asked else 0
        if self._land_prompt_frames >= 8:
            if self._wheel_frames > 0:
                self._dock_tries[xy] += 1
                self._reset_wheel_script()
            return self._beat(PRESS_B, "decline landing", period=18, clock=self._land_prompt_frames)
        # Accidentally landed on coast/village menu (Sail / Repair / Search / Wait): cast back off.
        coast_menu = (
            (state.port_id == 0x04 and state.menu_indicator in (0x10, 0x50) and state.menu_depth in (0x00, 0xA0))
            or (state.port_id == 0x05 and state.menu_indicator == 0x50 and state.menu_depth == 0x90)
        )
        self._coast_menu_frames = self._coast_menu_frames + 1 if coast_menu else 0
        if self._coast_menu_frames >= 4:
            if self._wheel_frames > 0:
                self._dock_tries[xy] += 1
                self._reset_wheel_script()
            btn = PRESS_UP if (state.menu_cursor_pos or 0) != 0 else PRESS_A
            return self._beat(btn, "cast off from shore menu", period=24, clock=self._coast_menu_frames)
        if state.port_id == 0x51 and state.menu_indicator in (0x09, 0x0B, 0x0D, 0x0F):
            return self._beat(PRESS_A, "confirm shore cast off", period=24, clock=self._frames)
        # Any other message box: the indicator holds still at 0x0F and so does the ship.
        # (Under sail it keeps changing, and the wheel is told apart by its latch.)
        boxed = state.menu_indicator == 0x0F and self._wheel_stable == 0 and self._wheel_frames == 0 and self._last_pos == xy
        self._box_frames = self._box_frames + 1 if boxed else 0
        if self._box_frames >= 60:
            return self._beat(PRESS_A, f"dismiss message box at {xy}", period=60, on=6, clock=self._box_frames)
        # Brushing a port's icon mid-voyage: accept if it is our own destination
        # (approached from a side whose hitbox precedes the water-mask target tile),
        # otherwise decline and steer clear of the intermediate port.
        if _is_dock_prompt(state) and not (self._docking or self._at_target(xy)):
            if (
                self.dock_on_arrival
                and self._port_xy is not None
                and max(abs(xy[0] - self._port_xy[0]), abs(xy[1] - self._port_xy[1])) <= 5
            ):
                self._docking = True
                return self._beat(PRESS_A, f"confirm dock at {self.target_port_ref}", period=16, clock=self._frames)
            if not self._was_declining_dock:
                self._was_declining_dock = True
                self._keep_unstick = True
                self._unstick(240)
            return self._beat(PRESS_B, "decline intermediate port", period=18, clock=self._frames)
        self._was_declining_dock = False
        return None

    def _step_fight(self, world: WorldState) -> TaskResult | None:
        if self._fight is None:
            if not in_battle(world.ram):
                return None
            # Duels at sea only happen inside a battle, which plays them itself.
            self._fight = NavalBattleTask(mode=self.battle_mode)
            self._fight.reset(world)
        res = self._fight.step(world)
        if res.status == TaskStatus.RUNNING:
            return res
        self._fight = None
        self._docking = False
        self._dock_frames = 0
        self._reset_wheel_script()
        # Sailing on after a lost battle would only drive the attract screen.
        return self._fail(res.reason or "battle lost") if res.status == TaskStatus.FAILURE else None

    def _step_storm(self, world: WorldState) -> TaskResult | None:
        """Calm a storm with a Balm: left alone, it can sink even a sound ship within a day."""
        if self._balm is not None:
            res = self._balm.step(world)
            if res.status == TaskStatus.RUNNING:
                return res
            self._balm = None
            return None
        self._storm_frames = self._storm_frames + 1 if "it's a storm" in read_sea_message(world.ram) else 0
        if self._storm_frames != STORM_BOX_FRAMES:  # once per storm, after its message box is gone
            return None
        balm = UseItemTask(BALM)
        if balm.can_start(world):
            self._reset_wheel_script()
            balm.reset(world)
            self._balm = balm
        return None

    def _close_wheel(self, clock: int) -> TaskResult:
        """B backs out. A on the center icon is auto-sail, which most crews cannot do."""
        return self._beat(PRESS_B, "close sea wheel", period=18, clock=clock)

    # -- docking ------------------------------------------------------------

    def _arrive(self, state: UwnhState, screen: Screen, xy: tuple[int, int]) -> TaskResult:
        if not self.dock_on_arrival:
            return self._ok(f"reached {xy}")
        self._docking = True
        return self._step_dock(state, screen, xy)

    def _reset_wheel_script(self) -> None:
        self._wheel_frames = 0
        self._wheel_already_open = False
        self._dock_stall_frames = 0

    def _step_dock(self, state: UwnhState, screen: Screen, xy: tuple[int, int]) -> TaskResult:
        self._dock_frames += 1
        in_port = self._port_index is not None and state.port_rom_index == self._port_index
        if self.require_port_entry:
            if (in_port or self._port_index is None) and is_controllable_town(state):
                return self._ok(f"docked at {self.target_port_ref}")
            if in_port:
                return self._beat(PRESS_A, f"finish arrival into {self.target_port_ref}", period=16, clock=self._dock_frames)
        elif in_port or screen == Screen.PORT_OVERVIEW:
            return self._ok(f"docked at {self.target_port_ref}")
        elif self._port_xy is not None and self._dock_frames >= 60 and self._last_pos == xy:
            if abs(xy[0] - self._port_xy[0]) + abs(xy[1] - self._port_xy[1]) <= 10:
                return self._ok(f"arrived near {self.target_port_ref}")

        if self._dock_frames > self.dock_timeout_frames:
            return self._fail(f"dock timeout at {xy}")

        # Never touch the D-pad here: RIGHT turns Thumbs Up into Thumbs Down.
        # Dialogue-like signatures flicker for a frame at sea; answering one opens the wheel.
        if _is_dock_prompt(state):
            return self._beat(PRESS_A, f"confirm dock at {self.target_port_ref}", period=16, clock=self._dock_frames)
        if screen == Screen.DIALOGUE and self._dock_stall_frames >= 20:
            return self._beat(PRESS_A, f"advance sea cutscene near {self.target_port_ref}", period=16, clock=self._dock_frames)

        if self._last_pos == xy:
            self._dock_stall_frames += 1
        else:
            if self._last_pos is not None:
                self._dock_tries[self._last_pos] += 1  # that heading led off the tile, not into port
            self._dock_stall_frames = 0
        self._last_pos = xy

        if not self.require_port_entry or self._port_xy is None:
            return self._steer_in(xy, self._pick_waypoint(xy))

        off = max(abs(xy[0] - self._port_xy[0]), abs(xy[1] - self._port_xy[1]))
        target_off = (
            max(abs(xy[0] - self._target_xy[0]), abs(xy[1] - self._target_xy[1]))
            if self._target_xy is not None
            else 0
        )
        target_port_dist = (
            max(abs(self._target_xy[0] - self._port_xy[0]), abs(self._target_xy[1] - self._port_xy[1]))
            if self._target_xy is not None
            else 2
        )
        closer_than_target = off < target_port_dist
        wheel_open = self._wheel_stable >= WHEEL_STABLE
        anchor_turn = self._dock_tries[xy] % _DOCK_CYCLE == _DOCK_CYCLE - 1
        if self._wheel_frames > 0 or (anchor_turn and off <= 2 and self._dock_tries[xy] < 2 * _DOCK_CYCLE):
            return self._step_anchor(state, xy)
        if (anchor_turn or (not closer_than_target and target_off >= 3)) and self._preset_plan is None:
            return self._back_to_route(xy)
        if wheel_open:  # bumping land opens it
            if self._dock_frames % 36 == 0:
                self._dock_tries[xy] += 1
            return self._close_wheel(self._dock_frames)
        # One open-water tile takes 30-60 frames, so 90 still ones is a real stop.
        if self._dock_stall_frames >= 90:
            self._dock_tries[xy] += 1
            self._dock_stall_frames = 0
            if not closer_than_target and target_off >= 2 and self._preset_plan is None:
                return self._back_to_route(xy)
        return self._steer_in(xy, self._port_xy)

    def _back_to_route(self, xy: tuple[int, int]) -> TaskResult:
        """Drift carried us past the channel: follow a fresh route to its mouth again."""
        self._dock_tries[xy] += 1
        try:
            self._set_plan(self._make_plan(xy))
        except ValueError:
            self._jammed.clear()
            try:
                self._set_plan(self._make_plan(xy))
            except ValueError:
                return self._steer_in(xy, self._port_xy or xy)
        self._docking = False
        return self._run(IDLE, f"lost the channel at {xy}, routing back")

    def _steer_in(self, xy: tuple[int, int], goal: tuple[int, int]) -> TaskResult:
        # On the port's own tile its icon is beside us, usually to the east.
        heading = choose_heading_for_target(xy, goal) or "E"
        heading = _rotate_heading(heading, _DOCK_BUMP_OFFSETS[self._dock_tries[xy] % _DOCK_CYCLE % len(_DOCK_BUMP_OFFSETS)])
        return self._run(HEADING_ACTIONS[heading], f"sail into {self.target_port_ref} ({heading})")

    def _step_anchor(self, state: UwnhState, xy: tuple[int, int]) -> TaskResult:
        """Dock via the wheel: open it, pick Anchor, aim the landing flag, confirm."""
        port = self.target_port_ref
        wf = self._wheel_frames
        wheel_open = self._wheel_stable >= WHEEL_STABLE
        if wf == 0:
            self._wheel_already_open = wheel_open
        elif wf < 32 and wheel_open:
            self._wheel_already_open = True
        self._wheel_frames += 1

        # 0-31: let go so a wheel that is opening by itself finishes its animation.
        if wf < 32:
            return self._run(IDLE, f"release helm at {port}")
        if wf < 40:
            return self._run(IDLE if self._wheel_already_open or wheel_open else PRESS_A, f"open sea wheel at {port}")
        if wf < 70:
            return self._run(IDLE, f"settle sea wheel at {port}")
        # 70-101: two pulses reach Anchor from any icon.
        if wf < 102:
            cur = state.sea_wheel_cursor
            pulse = 70 <= wf < 76 or 86 <= wf < 92
            btn = IDLE if cur == WHEEL_ANCHOR or not pulse else {1: PRESS_DOWN, 3: PRESS_UP}.get(cur, PRESS_RIGHT)
            return self._run(btn, f"select Anchor (cur={cur}) at {port}")
        if wf < 110:
            if wf == 102:
                self._anchor_ready = state.sea_wheel_cursor in (WHEEL_ANCHOR, None)
            return self._run(PRESS_A if self._anchor_ready else IDLE, f"confirm Anchor at {port}")
        if wf < 132:
            return self._run(IDLE, f"wait landing flag at {port}")
        if wf == 132:
            self._flag_clicks = self._flag_delta(state, xy)
        aim_end = 132 + abs(self._flag_clicks) * 20
        if wf < aim_end:
            btn = PRESS_RIGHT if self._flag_clicks > 0 else PRESS_LEFT
            return self._run(btn if (wf - 132) % 20 < 6 else IDLE, f"aim landing flag ({self._flag_clicks:+d}) at {port}")
        post = wf - aim_end
        if post < 94:
            return self._run(PRESS_A if 12 <= post < 20 or 52 <= post < 60 else IDLE, f"confirm landing at {port}")
        if post < 100:
            return self._run(PRESS_B, f"close wheel before retry at {xy}")
        self._reset_wheel_script()
        self._dock_tries[xy] += 1
        return self._run(IDLE, f"retry approach at {xy}")

    def _flag_delta(self, state: UwnhState, xy: tuple[int, int]) -> int:
        """Signed clicks from the flag's live slot to the port's side of the ship."""
        flag_up = (
            self._anchor_ready
            and state.port_rom_index == 255
            and state.port_id != 0x48
            and state.menu_indicator == 0x0F
            and state.game_mode in (0x50, 0x80, 0xF0)
        )
        if not flag_up:
            return 0
        nudge = (0, 1, -1, 2, -2)[self._dock_tries[xy] // _DOCK_CYCLE % 5]
        desired = _FLAG_SLOT[choose_heading_for_target(xy, self._port_xy) or "N"] + nudge
        return (desired - (state.sea_flag_slot or 0) + 4) % 8 - 4
