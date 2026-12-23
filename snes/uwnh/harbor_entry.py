"""Harbor departure for every port: supply, cast off, reach open sea."""

from __future__ import annotations

from retro_harness.protocol import TaskResult, TaskStatus, WorldState

from .nav_primitives import IDLE, PRESS_A, PRESS_B, PRESS_DOWN, PRESS_UP
from .sea_nav_utils import has_at_sea_transition_signature, has_free_sailing_signature
from .task_base import PulseTask
from .town_tasks import FacilityTask
from .uwnh_screens import Screen, detect_screen
from .uwnh_state import UwnhState, read_state


def is_harbor_departure_menu(state: UwnhState) -> bool:
    """Harbor departure menu detection across home and foreign ports.

    port_id==0x03 is the harbor-mode game value, not a port index.
    menu_depth encodes menu box height (0xA0 in home port with Moor,
    0x78..0x90 in foreign ports like Seville with fewer options).
    """
    return (
        state.game_mode == 0x00
        and state.port_id == 0x03
        and state.menu_indicator == 0x50
        and state.menu_depth in {0x78, 0x80, 0x88, 0x90, 0xA0}
    )


def is_harbor_supply_prompt(state: UwnhState) -> bool:
    """Harbor supply purchase prompt detection."""
    return (
        state.game_mode == 0x00
        and state.port_id == 0x64
        and state.menu_indicator == 0x0F
        and state.menu_depth == 1
    )


#: Timed presses, harbor menu -> supply purchase prompt.
HARBOR_TO_SUPPLY: tuple[tuple[object, int], ...] = (
    (PRESS_DOWN, 8),
    (IDLE, 30),
    (PRESS_A, 8),
    (IDLE, 120),
)

# Supply purchase sequence (buy food, water, lumber, shot)
HARBOR_BUY_SUPPLIES: tuple[tuple[object, int], ...] = (
    # Buy food
    (PRESS_A, 10),
    (IDLE, 60),
    (PRESS_A, 10),
    (IDLE, 60),
    # Buy water
    (PRESS_A, 10),
    (IDLE, 60),
    (PRESS_A, 10),
    (IDLE, 120),
    # Exit supply menu
    (PRESS_A, 10),
    (IDLE, 120),
)


class SupplyMacroTask(PulseTask):
    """Fixed timed presses that end as soon as ``done(state)`` holds.

    The supply prompt exposes no cursor in RAM, so this is the one place the
    harbor flow is timed rather than closed-loop.
    """

    def __init__(self, name: str, steps: tuple[tuple[object, int], ...], done) -> None:
        self.name = name
        self.frames = [btn for btn, count in steps for _ in range(count)]
        self.max_frames = len(self.frames)
        self.done = done

    def reset(self, world: WorldState) -> None:
        del world
        self._reset_base("macro")

    def step(self, world: WorldState) -> TaskResult:
        if self.done(read_state(world.ram)):
            return self._ok("done")
        spent = self._tick()
        if spent is not None:
            return spent
        return self._run(self.frames[self._frames - 1], f"frame {self._frames}/{self.max_frames}")


class CastOffTask(PulseTask):
    """Leave port from the harbor menu with ``Sail`` highlighted."""

    name = "cast_off"
    max_frames = 2400
    PRESS_FRAMES = 8
    CONFIRM_WAIT = 100
    DISMISS_PERIOD = 60

    def reset(self, world: WorldState) -> None:
        del world
        self._reset_base("select")

    def step(self, world: WorldState) -> TaskResult:
        state = read_state(world.ram)
        if has_at_sea_transition_signature(state):
            return self._ok("at sea")
        confirm_at = self.PRESS_FRAMES + self.CONFIRM_WAIT
        dismiss_at = confirm_at + self.PRESS_FRAMES
        if self._frames >= dismiss_at + self.DISMISS_PERIOD and detect_screen(state) == Screen.HARBOR_MENU:
            return self._fail("returned to the harbor menu instead of leaving port")
        f = self._frames
        spent = self._tick(state)
        if spent is not None:
            return spent
        if f < self.PRESS_FRAMES:
            return self._run(PRESS_A, "select Sail")
        if f < confirm_at:
            return self._run(IDLE, "wait confirmation prompt")
        if f < dismiss_at:
            return self._run(PRESS_A, "confirm cast-off")
        return self._beat(PRESS_A, "clear departure dialogue", period=self.DISMISS_PERIOD, on=self.PRESS_FRAMES, clock=f - dismiss_at)


class HarborDepartTask(FacilityTask):
    """Walk to the Harbor, buy supplies if short, and cast off to open sea.

    ``supply_all`` fills every hold share with the menu's "Supply All" row;
    otherwise food/water are bought only when below ``min_food``/``min_water``.
    """

    name = "harbor_depart"

    def __init__(
        self,
        *,
        min_food: int = 300,
        min_water: int = 300,
        supply_all: bool = False,
        max_frames: int = 6000,
    ) -> None:
        super().__init__(max_frames=max_frames)
        self.min_food = min_food
        self.min_water = min_water
        self.supply_all = supply_all

    def reset(self, world: WorldState) -> None:
        self._reset_facility()
        self._castoff_retries = 0
        self._supply_open = False
        self._sub = None
        state = read_state(world.ram)
        if has_free_sailing_signature(state):
            self._enter_phase("done")
        elif is_harbor_departure_menu(state) or is_harbor_supply_prompt(state):
            self._enter_phase("check_supply")
        else:
            self._begin_walk(world, "harbor")

    def _supplied(self, state: UwnhState) -> bool:
        return (state.supplies_food or 0) >= self.min_food and (state.supplies_water or 0) >= self.min_water

    def _begin(self, world: WorldState, phase: str, sub) -> TaskResult:
        self._sub = sub
        sub.reset(world)
        self._enter_phase(phase)
        return self._run(IDLE, phase)

    def _begin_buy(self, world: WorldState) -> TaskResult:
        return self._begin(world, "buy_supply", SupplyMacroTask("buy_supply", HARBOR_BUY_SUPPLIES, self._supplied))

    def _goto(self, phase: str, reason: str) -> TaskResult:
        self._enter_phase(phase)
        return self._run(IDLE, reason)

    def step(self, world: WorldState) -> TaskResult:
        state = read_state(world.ram)
        screen = detect_screen(state)

        if self._phase == "done" or (
            has_free_sailing_signature(state) and state.game_mode == 0x1A and state.menu_flag_alt == 0x00
        ):
            return self._ok("at sea")
        spent = self._tick(state)
        if spent is not None:
            return spent
        if state.port_rom_index == 255:
            if state.menu_flag_alt == 0x10 or screen == Screen.PORT_MENU:
                return self._beat(PRESS_B, "close sea wheel", period=18, clock=self._frames)
            if screen == Screen.DIALOGUE:
                return self._beat(PRESS_A, "clear castoff dialog", period=16, clock=self._frames)

        walking = self._step_walk_or_enter(
            world, target_screen=Screen.HARBOR_MENU, next_phase="check_supply", enter_max_frames=3600
        )
        if walking is not None:
            return walking

        if self._phase == "check_supply":
            at_prompt = is_harbor_supply_prompt(state)
            if self.supply_all and not at_prompt:
                self._supply_open = False
                return self._goto("supply_all", "supply all")
            if self._supplied(state):
                return self._begin(world, "cast_off", CastOffTask())
            if at_prompt:
                return self._begin_buy(world)
            return self._begin(world, "open_supply", SupplyMacroTask("open_supply", HARBOR_TO_SUPPLY, is_harbor_supply_prompt))

        if self._phase == "supply_all":
            return self._step_supply_all(state)

        if self._phase in ("open_supply", "buy_supply"):
            res = self._sub.step(world)
            if res.status == TaskStatus.RUNNING:
                return res
            if self._phase == "open_supply":
                return self._begin_buy(world)
            return self._goto("select_sail", "return to harbor menu")

        if self._phase == "select_sail":
            if is_harbor_supply_prompt(state) or (state.port_id == 0xDF and state.menu_depth == 0x03):
                return self._beat(PRESS_B, "close supply prompt", period=24, on=5)
            if screen == Screen.INDOOR_WALK:
                return self._begin_enter(world, Screen.HARBOR_MENU)
            if screen == Screen.DIALOGUE:
                return self._beat(PRESS_A, "clear supply dialog", period=16)
            if is_harbor_departure_menu(state) and (state.menu_cursor_pos or 0) != 0:
                return self._beat(PRESS_UP, f"cursor {state.menu_cursor_pos}->0", period=16)
            if is_harbor_departure_menu(state) or self._phase_frames > 180:
                return self._begin(world, "cast_off", CastOffTask())
            return self._run(IDLE, "settle harbor menu")

        res = self._sub.step(world)
        if res.status == TaskStatus.FAILURE and "harbor menu" in (res.reason or "") and self._castoff_retries < 2:
            self._castoff_retries += 1
            if self.supply_all:  # refused for want of provisions
                self._supply_open = False
                return self._goto("supply_all", "supply again")
            return self._goto("select_sail", "retry cast off")
        return res

    def _step_supply_all(self, state: UwnhState) -> TaskResult:
        """Supply (row 1) -> Supply All (row 0), confirming the default fill."""
        if self._phase_frames < 30:
            return self._run(IDLE, "supply all wait")
        if not self._supply_open:
            if not is_harbor_departure_menu(state) and self._phase_frames < 240:
                return self._run(IDLE, "wait harbor menu")  # it flickers while it draws
            if is_harbor_departure_menu(state) and (state.menu_cursor_pos or 0) != 1:
                return self._beat(PRESS_DOWN, "cursor->Supply", period=18, on=5)
            self._supply_open = True
            self._phase_frames = 0
            return self._run(PRESS_A if is_harbor_departure_menu(state) else IDLE, "open Supply")
        if self._phase_frames >= 220 or (self._phase_frames >= 70 and is_harbor_departure_menu(state)):
            return self._goto("select_sail", "supply all done")
        if self._phase_frames < 40:
            return self._run(IDLE, "wait Supply All")
        return self._beat(PRESS_A, "confirm Supply All", period=45, on=5, clock=self._phase_frames - 40)
