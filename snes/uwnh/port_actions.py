"""Port-agnostic Task-protocol facility automation and ROM item catalog.

Owns all reusable, Clean (zero RAM writes, zero state loads) port facility tasks
built on top of live 32x32 WRAM tilemap navigation (``TilemapWalkTask``), indoor
clerk lookup (``EnterAndTalkToClerkTask``), live 2D cursor feedback
(``0xE233..0xE237``), and the live ASCII input buffer (``0x0056``):

- ``HarborDepartTask``: walk to Harbor, auto-supply, cast off to open sea.
- ``InnRestTask``: default 8:00 AM or custom 24-hour wake-up rest.
- ``MarketTradeTask``: 2D cursor sell-all + commodity buy with cargo/gold checks.
- ``ItemShopTask``: buy item by slot or sell item by slot/item_id (e.g. Tiara).
- ``ShipyardTask``: buy used/new ship, repair, sell, remodel capacity, invest.
- ``GuildTask``: Adventurer's Guild jobs, Round Earth Society donations, and
  Collector Mansion discovery reports (e.g. Professor Mordes in Bordeaux).
- ``BarTask``: recruit/dismiss sailors and treat crew / trigger bar rumors.
"""

from __future__ import annotations

from retro_harness.controls import (
    SNES_DOWN,
    SNES_LEFT,
    SNES_RIGHT,
    SNES_START,
    SNES_UP,
)
from retro_harness.protocol import ActionResult, TaskResult, TaskStatus, WorldState

from .harbor_entry import HarborDepartTask  # noqa: F401 — re-exported
from .port_menu import EquipItemTask  # noqa: F401 — re-exported
from .nav_primitives import (
    IDLE,
    PRESS_A,
    PRESS_B,
    make_action,
)
from .town_tasks import (
    EnterAndTalkToClerkTask,
    ExitBuildingWalkTask,
    TilemapWalkTask,
)
from .trade_corridor import MarketTradeTask, resolve_market_buy_slot  # noqa: F401 — re-exported
from .uwnh_screens import Screen, detect_screen, is_controllable_town
from .uwnh_state import UwnhState, read_prompt_text, read_state

PRESS_START = make_action(SNES_START)
PRESS_DOWN = make_action(SNES_DOWN)
PRESS_UP = make_action(SNES_UP)
PRESS_LEFT = make_action(SNES_LEFT)
PRESS_RIGHT = make_action(SNES_RIGHT)

# Legacy per-port door coordinates retained for mission_planner / town_tasks compat.
BUILDING_COORDS: dict[int, dict[str, tuple[int, int]]] = {
    0: {
        "inn": (8, 9),
        "market": (14, 9),
        "harbor": (7, 8),
        "guild": (11, 7),
        "bank": (10, 9),
        "shipyard": (7, 9),
    },
    64: {
        "inn": (5, 4),
        "item_shop": (9, 4),
    },
}


# ---------------------------------------------------------------------------
# Shared Prompt & Pulse Primitives
# ---------------------------------------------------------------------------


def _format_inn_checkout_prompt(target_hour: int) -> str:
    """Format a 24-hour wake-up hour (0..23) as the 3-char Inn prompt string (e.g. '02A', '12P')."""
    hour = target_hour % 24
    hh12 = 12 if (hour % 12) == 0 else (hour % 12)
    ampm = "A" if hour < 12 else "P"
    return f"{hh12:02d}{ampm}"


class _PromptInputDriver:
    """Drive UWNH's live ASCII digit/AM-PM prompt (``0x0056``) to a target string and confirm.

    Works identically for Market quantities, Inn checkout times, Bar crew counts,
    Shipyard remodel bunks/guns, Shipyard investments, and Church donations.
    """

    def __init__(self, target_text: str) -> None:
        self.target_text = target_text
        self._col = 0
        self._cooldown = 0
        self._pending_btn = None
        self._hold_left = 0
        self.confirmed = False

    def step(self, current_text: str) -> tuple[object, str]:
        if self._hold_left > 0 and self._pending_btn is not None:
            self._hold_left -= 1
            return self._pending_btn, f"prompt: hold ({current_text}->{self.target_text})"
        if self._cooldown > 0:
            self._cooldown -= 1
            return IDLE, f"prompt: settle ({current_text}->{self.target_text})"

        if current_text == self.target_text:
            self.confirmed = True
            self._pending_btn = PRESS_A
            self._hold_left = 4
            self._cooldown = 24
            return PRESS_A, f"prompt: confirm {self.target_text}"

        if len(current_text) != len(self.target_text) or self._col >= len(self.target_text):
            return IDLE, f"prompt: wait buffer {current_text!r}"

        if current_text[self._col] == self.target_text[self._col]:
            self._col += 1
            if self._col < len(self.target_text):
                self._pending_btn = PRESS_RIGHT
                self._hold_left = 3
                self._cooldown = 16
                return PRESS_RIGHT, f"prompt: next col {self._col}"
            self.confirmed = True
            self._pending_btn = PRESS_A
            self._hold_left = 4
            self._cooldown = 24
            return PRESS_A, f"prompt: confirm {self.target_text}"

        cur_ch = current_text[self._col]
        want_ch = self.target_text[self._col]
        if cur_ch.isdigit() and want_ch.isdigit():
            diff = (int(want_ch) - int(cur_ch)) % 10
            btn = PRESS_UP if diff <= 5 else PRESS_DOWN
        else:
            btn = PRESS_UP
        self._pending_btn = btn
        self._hold_left = 3
        self._cooldown = 16
        return btn, f"prompt: col {self._col} {cur_ch}->{want_ch}"


class _FacilityTaskBase:
    """Shared rising-edge pulse/cooldown + walk/enter/exit helpers for port tasks."""

    name: str = "facility_task"

    def __init__(self, *, exit_after: bool = True, max_frames: int = 5000) -> None:
        self.exit_after = exit_after
        self.max_frames = max_frames
        self._frames = 0
        self._phase = "init"
        self._phase_frames = 0
        self._cooldown = 0
        self._hold_btn = None
        self._hold_left = 0
        self._walk: TilemapWalkTask | None = None
        self._enter: EnterAndTalkToClerkTask | None = None
        self._exit: ExitBuildingWalkTask | None = None
        self._error: str | None = None

    def can_start(self, world: WorldState) -> bool:
        del world
        return True

    def _reset_common(self) -> None:
        self._frames = 0
        self._phase_frames = 0
        self._cooldown = 0
        self._hold_btn = None
        self._hold_left = 0
        self._walk = None
        self._enter = None
        self._exit = None
        self._error = None

    def _enter_phase(self, phase: str) -> None:
        self._phase = phase
        self._phase_frames = 0
        self._cooldown = 0
        self._hold_btn = None
        self._hold_left = 0

    def _run(self, action, reason: str) -> TaskResult:
        return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=action, reason=f"{self.name}: {reason}"))

    def _ok(self, reason: str) -> TaskResult:
        return TaskResult(status=TaskStatus.SUCCESS, action=ActionResult(action=IDLE, reason=f"{self.name}: {reason}"))

    def _fail(self, reason: str) -> TaskResult:
        return TaskResult(status=TaskStatus.FAILURE, reason=f"{self.name}: {reason}")

    def _pulse(self, btn, reason: str, *, hold: int = 5, settle: int = 18) -> TaskResult:
        self._hold_btn = btn
        self._hold_left = max(0, hold - 1)
        self._cooldown = settle
        return self._run(btn, reason)

    def _tick_hold_or_cooldown(self) -> TaskResult | None:
        if self._hold_left > 0 and self._hold_btn is not None:
            self._hold_left -= 1
            return self._run(self._hold_btn, "hold")
        if self._cooldown > 0:
            self._cooldown -= 1
            return self._run(IDLE, "settle")
        return None

    def _begin_walk(self, world: WorldState, building: str) -> None:
        self._walk = TilemapWalkTask(building=building, name=f"walk_{building}")
        self._walk.reset(world)
        self._enter_phase("walk")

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
                self._enter = EnterAndTalkToClerkTask(target_screen=target_screen, max_frames=enter_max_frames, name=f"enter_{self.name}")
                self._enter.reset(world)
                self._enter_phase("enter")
                return self._run(IDLE, "enter")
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

    def _step_vertical_menu(self, cur_pos: int, target_pos: int, label: str, *, settle_confirm: int = 30) -> tuple[bool, TaskResult]:
        """Move vertical cursor to ``target_pos`` and press A once aligned."""
        if cur_pos != target_pos:
            btn = PRESS_DOWN if cur_pos < target_pos else PRESS_UP
            return False, self._pulse(btn, f"{label} cursor {cur_pos}->{target_pos}", settle=14)
        return True, self._pulse(PRESS_A, f"select {label}", settle=settle_confirm)


# ---------------------------------------------------------------------------
# Inn Rest (default 8:00 AM or custom wake-up hour)
# ---------------------------------------------------------------------------


class InnRestTask(_FacilityTaskBase):
    """Port-agnostic: walk to the Inn, rest until ``target_hour``, and return to town."""

    def __init__(
        self,
        *,
        target_hour: int = 8,
        only_if_closed: bool = False,
        open_hour_range: tuple[int, int] = (6, 18),
        max_frames: int = 4500,
        name: str | None = None,
    ) -> None:
        super().__init__(exit_after=True, max_frames=max_frames)
        self.target_hour = target_hour % 24
        self.only_if_closed = only_if_closed
        self.open_hour_range = open_hour_range
        self.name = name or f"inn_rest({self.target_hour:02d}:00)"
        self._start_day_hour: tuple[int | None, int | None] = (None, None)
        self._time_changed = False
        self._town_stable = 0
        self._prompt_driver: _PromptInputDriver | None = None
        self._selected_thumbs_down = False

    def reset(self, world: WorldState) -> None:
        self._reset_common()
        state = read_state(world.ram)
        self._start_day_hour = (state.day, state.time_hour)
        self._time_changed = False
        self._town_stable = 0
        self._prompt_driver = None
        self._selected_thumbs_down = False

        if self.only_if_closed and state.time_hour is not None:
            lo, hi = self.open_hour_range
            if lo <= state.time_hour < hi:
                self._phase = "done"
                return
        if detect_screen(state) == Screen.INN_MENU:
            self._enter_phase("inn_menu")
            return
        self._begin_walk(world, "inn")

    def step(self, world: WorldState) -> TaskResult:
        state = read_state(world.ram)
        screen = detect_screen(state)
        self._frames += 1
        self._phase_frames += 1

        if self._phase == "done":
            return TaskResult(status=TaskStatus.SUCCESS, action=ActionResult(action=IDLE, reason=f"{self.name}: already open"))
        if self._frames > self.max_frames:
            return TaskResult(
                status=TaskStatus.FAILURE,
                reason=f"{self.name}: timeout in phase={self._phase} screen={screen} hr={state.time_hour}",
            )

        walk_res = self._step_walk_or_enter(world, target_screen=Screen.INN_MENU, next_phase="inn_menu")
        if walk_res is not None:
            return walk_res

        if self._phase == "inn_menu":
            if state.game_mode == 0x00 and state.menu_indicator == 0x50 and state.port_id == 0x02:
                act = PRESS_A if (self._phase_frames % 24) < 5 else IDLE
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=act, reason=f"{self.name}: Check In"))
            if state.game_mode == 0x00 and state.menu_indicator == 0x0F and state.port_id == 0x2F:
                if self.target_hour == 8:
                    self._enter_phase("wait_wake")
                    return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=PRESS_A, reason=f"{self.name}: accept 8:00 AM"))
                if not self._selected_thumbs_down:
                    self._selected_thumbs_down = True
                    self._enter_phase("choose_custom")
                    return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=PRESS_RIGHT, reason=f"{self.name}: select thumbs down"))
            act = PRESS_A if (self._phase_frames % 20) < 4 else IDLE
            return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=act, reason=f"{self.name}: advance inn ({screen})"))

        if self._phase == "choose_custom":
            if screen == Screen.QUANTITY_PROMPT:
                self._prompt_driver = _PromptInputDriver(_format_inn_checkout_prompt(self.target_hour))
                self._enter_phase("custom_hour")
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: custom time prompt"))
            if self._phase_frames <= 6:
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=PRESS_RIGHT, reason=f"{self.name}: hold RIGHT"))
            if self._phase_frames <= 24:
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: settle RIGHT"))
            act = PRESS_A if ((self._phase_frames - 25) % 24) < 5 else IDLE
            return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=act, reason=f"{self.name}: confirm thumbs down"))

        if self._phase == "custom_hour":
            assert self._prompt_driver is not None
            if screen != Screen.QUANTITY_PROMPT and self._prompt_driver.confirmed:
                self._enter_phase("wait_wake")
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: nap start"))
            if screen == Screen.QUANTITY_PROMPT:
                act, reason = self._prompt_driver.step(read_prompt_text(world.ram))
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=act, reason=f"{self.name}: {reason}"))
            act = PRESS_A if (self._phase_frames % 20) < 4 else IDLE
            return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=act, reason=f"{self.name}: clear prompt dialog"))

        if self._phase == "wait_wake":
            if (state.day, state.time_hour) != self._start_day_hour or state.port_id == 0x31:
                self._time_changed = True
            if self._time_changed and state.time_hour == self.target_hour:
                if is_controllable_town(state):
                    self._town_stable += 1
                    if self._town_stable >= 6:
                        return TaskResult(
                            status=TaskStatus.SUCCESS,
                            action=ActionResult(action=IDLE, reason=f"{self.name}: woke at {state.time_hour:02d}:00"),
                        )
                    return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: settle wake"))
                if screen == Screen.INDOOR_WALK and self._phase_frames > 120:
                    return self._begin_exit(world)
            self._town_stable = 0
            if self._phase_frames <= 5:
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=PRESS_A, reason=f"{self.name}: confirm wake"))
            act = PRESS_A if (self._phase_frames % 30) < 4 else IDLE
            return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=act, reason=f"{self.name}: wait nap"))

        assert self._exit is not None
        return self._exit.step(world)


# ---------------------------------------------------------------------------
# Item Shop (Buy / Sell by slot or item ID, verified against 0x819D inventory)
# ---------------------------------------------------------------------------


class ItemShopTask(_FacilityTaskBase):
    """Port-agnostic Item Shop automation: buy by shop slot or sell by slot / item ID.

    Verified menu signatures:
      - Top menu (Buy / Sell): ``gm=0x00, mi=0x50, md=0xB8, pid=0x02``
      - Item list: ``gm=0x00, mi=0x50, md=0x20, pid=0x05``
      - Confirm Thumbs Up/Down: ``gm=0x00, mi=0x0F, md=0x00, pid in {0x24, 0x26}``
    """

    def __init__(
        self,
        *,
        action: str = "buy",  # "buy" | "sell"
        slot: int | None = None,
        item_id: int | None = None,
        exit_after: bool = True,
        max_frames: int = 5000,
        name: str | None = None,
    ) -> None:
        super().__init__(exit_after=exit_after, max_frames=max_frames)
        if action not in ("buy", "sell"):
            raise ValueError(f"ItemShopTask action must be 'buy' or 'sell', got {action!r}")
        self.action = action
        self.slot = slot
        self.item_id = item_id
        self.name = name or f"item_shop({action}:{item_name(item_id) if item_id is not None else slot})"
        self._target_slot: int = 0
        self._pre_gold: int = 0
        self._pre_items: tuple[int, ...] = ()
        self._done_action = False

    @staticmethod
    def _is_top_menu(state: UwnhState) -> bool:
        return state.game_mode == 0x00 and state.menu_indicator == 0x50 and state.menu_depth == 0xB8 and state.port_id == 0x02

    @staticmethod
    def _is_item_list(state: UwnhState) -> bool:
        return state.game_mode == 0x00 and state.menu_indicator == 0x50 and state.menu_depth == 0x20 and state.port_id == 0x05

    @staticmethod
    def _is_confirm(state: UwnhState) -> bool:
        return state.game_mode == 0x00 and state.menu_indicator == 0x0F and state.port_id in (0x24, 0x26)

    def reset(self, world: WorldState) -> None:
        self._reset_common()
        state = read_state(world.ram)
        self._pre_gold = state.gold or 0
        self._pre_items = state.items
        self._done_action = False

        if self.action == "sell" and self.item_id is not None:
            if self.item_id not in state.items:
                # Item not owned — treat as already sold / no-op.
                self._done_action = True
                self._phase = "done"
                return
            self._target_slot = state.items.index(self.item_id)
        else:
            self._target_slot = self.slot or 0

        if self._is_top_menu(state):
            self._enter_phase("top_menu")
        elif self._is_item_list(state):
            self._enter_phase("item_list")
        else:
            self._begin_walk(world, "item_shop")

    def step(self, world: WorldState) -> TaskResult:
        state = read_state(world.ram)
        screen = detect_screen(state)
        self._frames += 1
        self._phase_frames += 1

        if self._phase == "done":
            return TaskResult(status=TaskStatus.SUCCESS, action=ActionResult(action=IDLE, reason=f"{self.name}: nothing to sell"))
        if self._frames > self.max_frames:
            return TaskResult(
                status=TaskStatus.FAILURE,
                reason=f"{self.name}: timeout phase={self._phase} scr={screen} gm={state.game_mode:#04x} pid={state.port_id:#04x}",
            )

        held = self._tick_hold_or_cooldown()
        if held is not None:
            return held

        walk_res = self._step_walk_or_enter(world, target_screen=Screen.ITEM_SHOP_MENU, next_phase="top_menu")
        if walk_res is not None:
            return walk_res

        if self._phase == "top_menu":
            if self._is_top_menu(state):
                if self._done_action:
                    return self._begin_exit(world, "item shop complete")
                if self._phase_frames < 12:
                    return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: settle top"))
                want_opt = 0 if self.action == "buy" else 1
                ok, res = self._step_vertical_menu(state.menu_cursor_pos or 0, want_opt, self.action, settle_confirm=34)
                if ok:
                    self._enter_phase("open_list")
                return res
            if self._is_item_list(state):
                self._enter_phase("item_list")
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: item list"))
            return self._pulse(PRESS_A, "advance shop dialog", settle=20)

        if self._phase == "open_list":
            if self._is_item_list(state):
                self._enter_phase("item_list")
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: item list open"))
            if self._is_top_menu(state) and self._phase_frames > 80:
                # Empty sell inventory or unable to open -> finish cleanly
                self._done_action = True
                self._enter_phase("top_menu")
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: list empty"))
            return self._pulse(PRESS_A, "clear greeting", settle=24)

        if self._phase == "item_list":
            if self._is_item_list(state):
                if self._done_action:
                    self._enter_phase("back_to_top")
                    return self._pulse(PRESS_B, "close list", settle=24)
                if self._phase_frames < 10:
                    return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: settle list"))
                ok, res = self._step_vertical_menu(state.menu_cursor_pos or 0, self._target_slot, f"slot#{self._target_slot}", settle_confirm=34)
                if ok:
                    self._pre_gold = state.gold or 0
                    self._pre_items = state.items
                    self._enter_phase("confirm_tx")
                return res
            if self._is_top_menu(state):
                self._enter_phase("top_menu")
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: returned top"))
            return self._pulse(PRESS_A, "wait item list", settle=20)

        if self._phase == "confirm_tx":
            if (state.gold or 0) != self._pre_gold or state.items != self._pre_items:
                self._done_action = True
                self._enter_phase("back_to_top")
                return self._pulse(PRESS_A, "tx confirmed", settle=30)
            if self._is_confirm(state):
                return self._pulse(PRESS_A, "confirm thumbs up", settle=36)
            if self._is_item_list(state) and self._phase_frames > 120:
                # Insufficient gold or declined -> back out cleanly
                self._done_action = True
                self._enter_phase("back_to_top")
                return self._pulse(PRESS_B, "tx skipped", settle=24)
            return self._pulse(PRESS_A, "advance item description", settle=28)

        if self._phase == "back_to_top":
            if self._is_top_menu(state):
                return self._begin_exit(world, "item shop complete")
            if screen == Screen.INDOOR_WALK:
                return self._begin_exit(world, "item shop complete")
            if screen == Screen.DIALOGUE:
                return self._pulse(PRESS_A, "clear post-tx dialog", settle=22)
            return self._pulse(PRESS_B, "back to top", settle=24)

        assert self._exit is not None
        return self._exit.step(world)


# ---------------------------------------------------------------------------
# Shipyard (Buy Used/New, Repair, Sell, Remodel Capacity, Invest)
# ---------------------------------------------------------------------------


class ShipyardTask(_FacilityTaskBase):
    """Port-agnostic Shipyard automation verified against the 10-slot WRAM fleet roster.

    Supported actions:
      - ``"buy_used"``: buy used ship at ``ship_slot`` (handles ship naming via A + START).
      - ``"buy_new"``: order new ship at ``ship_slot``.
      - ``"repair"``: repair owned ship at ``ship_slot``.
      - ``"sell"``: sell owned ship at ``ship_slot``.
      - ``"remodel_capacity"``: remodel ``ship_slot`` crew bunks & gun ports via ``0x0056``.
      - ``"invest"``: invest ``amount`` (in gold ingots / prompt units) into port shipyard.
    """

    _TOP_OPTION: dict[str, int] = {
        "buy_new": 0,
        "buy_used": 1,
        "repair": 2,
        "sell": 3,
        "remodel_capacity": 4,
        "invest": 5,
    }

    def __init__(
        self,
        *,
        action: str = "remodel_capacity",
        ship_slot: int = 0,
        crew_bunks: int | None = None,
        gun_ports: int | None = 0,
        amount: int = 10,
        exit_after: bool = True,
        max_frames: int = 6000,
        name: str | None = None,
    ) -> None:
        super().__init__(exit_after=exit_after, max_frames=max_frames)
        if action not in self._TOP_OPTION:
            raise ValueError(f"Unsupported ShipyardTask action={action!r}")
        self.action = action
        self.ship_slot = ship_slot
        self.crew_bunks = crew_bunks
        self.gun_ports = gun_ports
        self.amount = amount
        self.name = name or f"shipyard({action}#{ship_slot})"

        self._pre_gold = 0
        self._pre_fleet = ()
        self._done_action = False
        self._prompt_stage = 0
        self._prompt_driver: _PromptInputDriver | None = None
        self._name_step = 0

    @staticmethod
    def _is_top_menu(state: UwnhState) -> bool:
        return state.game_mode == 0x00 and state.menu_indicator == 0x50 and state.menu_depth == 0x88 and state.port_id == 0x06

    @staticmethod
    def _is_remodel_menu(state: UwnhState) -> bool:
        return state.game_mode == 0x00 and state.menu_indicator == 0x50 and state.menu_depth == 0x68 and state.port_id == 0x04

    @staticmethod
    def _is_ship_picker(state: UwnhState) -> bool:
        return state.game_mode == 0x00 and state.menu_indicator == 0x50 and state.menu_depth in (0x30, 0x38)

    @staticmethod
    def _is_thumbs_confirm(state: UwnhState) -> bool:
        return state.game_mode == 0x00 and state.menu_indicator == 0x0D and state.menu_depth == 0x10

    @staticmethod
    def _is_name_ship(state: UwnhState) -> bool:
        return state.menu_indicator == 0x26 and state.port_id == 0xA2

    def reset(self, world: WorldState) -> None:
        self._reset_common()
        state = read_state(world.ram)
        self._pre_gold = state.gold or 0
        self._pre_fleet = state.fleet
        self._done_action = False
        self._prompt_stage = 0
        self._prompt_driver = None
        self._name_step = 0
        self._name_wait = 0

        if self._is_top_menu(state):
            self._enter_phase("top_menu")
        elif self._is_remodel_menu(state) and self.action == "remodel_capacity":
            self._enter_phase("remodel_menu")
        elif self._is_ship_picker(state):
            self._enter_phase("pick_ship")
        else:
            self._begin_walk(world, "shipyard")

    def step(self, world: WorldState) -> TaskResult:
        state = read_state(world.ram)
        screen = detect_screen(state)
        self._frames += 1
        self._phase_frames += 1

        if self._frames > self.max_frames:
            return TaskResult(
                status=TaskStatus.FAILURE,
                reason=f"{self.name}: timeout phase={self._phase} scr={screen} gm={state.game_mode:#04x} md={state.menu_depth:#04x} pid={state.port_id:#04x}",
            )

        held = self._tick_hold_or_cooldown()
        if held is not None:
            return held

        walk_res = self._step_walk_or_enter(world, target_screen=Screen.SHIPYARD_MENU, next_phase="top_menu")
        if walk_res is not None:
            return walk_res

        if self._phase == "top_menu":
            if self._is_top_menu(state):
                if self._done_action:
                    return self._begin_exit(world, "shipyard complete")
                if self._phase_frames < 12:
                    return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: settle top"))
                opt = self._TOP_OPTION[self.action]
                ok, res = self._step_vertical_menu(state.menu_cursor_pos or 0, opt, self.action, settle_confirm=34)
                if ok:
                    self._pre_gold = state.gold or 0
                    self._pre_fleet = state.fleet
                    if self.action == "remodel_capacity":
                        self._enter_phase("remodel_menu")
                    elif self.action == "invest":
                        self._enter_phase("invest_prompt")
                    else:
                        self._enter_phase("open_picker")
                return res
            return self._pulse(PRESS_A, "advance shipyard dialog", settle=20)

        if self._phase == "remodel_menu":
            if self._is_remodel_menu(state):
                if self._phase_frames < 10:
                    return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: settle remodel"))
                ok, res = self._step_vertical_menu(state.menu_cursor_pos or 0, 2, "Load Capacity", settle_confirm=34)
                if ok:
                    self._enter_phase("open_picker")
                return res
            return self._pulse(PRESS_A, "open remodel menu", settle=24)

        if self._phase == "open_picker":
            if self._is_ship_picker(state):
                self._enter_phase("pick_ship")
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: ship list"))
            if self._is_top_menu(state) and self._phase_frames > 90:
                self._done_action = True
                self._enter_phase("top_menu")
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: none available"))
            return self._pulse(PRESS_A, "advance to ship list", settle=24)

        if self._phase == "pick_ship":
            if self._is_ship_picker(state):
                if self._phase_frames < 10:
                    return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: settle picker"))
                ok, res = self._step_vertical_menu(state.menu_cursor_pos or 0, self.ship_slot, f"ship#{self.ship_slot}", settle_confirm=36)
                if ok:
                    self._enter_phase("execute")
                return res
            self._enter_phase("execute")
            return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: execute"))

        if self._phase == "execute":
            if self._is_top_menu(state):
                self._done_action = True
                self._enter_phase("top_menu")
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: back to shipyard"))
            if self._is_remodel_menu(state):
                self._done_action = True
                self._enter_phase("back_to_top")
                return self._pulse(PRESS_B, "leave remodel menu", settle=24)
            # Remodel Load Capacity loops back to crew prompt once fleet/gold changed; back out cleanly!
            if (
                self.action == "remodel_capacity"
                and (state.fleet != self._pre_fleet or (state.gold or 0) < self._pre_gold)
                and self._prompt_stage >= 2
            ):
                self._done_action = True
                self._enter_phase("back_to_top")
                return self._pulse(PRESS_B, "remodel complete -> back", settle=28)
            if self._is_name_ship(state):
                self._name_wait += 1
                if self._name_wait < 20:
                    return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: settle name keyboard"))
                # Name keyboard: A (type 'A') -> UP (bottom row) -> LEFT ('Done') -> A (confirm)
                seq = (PRESS_A, PRESS_UP, PRESS_LEFT, PRESS_A)
                btn = seq[min(self._name_step, len(seq) - 1)]
                self._name_step += 1
                return self._pulse(btn, f"name ship step {self._name_step}", settle=24)
            if state.port_id == 0xA2:
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: wait name keyboard"))
            if screen == Screen.QUANTITY_PROMPT:
                txt = read_prompt_text(world.ram)
                if self._prompt_driver is None:
                    if self._prompt_stage == 0:
                        target = txt if self.crew_bunks is None else f"{self.crew_bunks:0{len(txt)}d}"
                    else:
                        guns = 0 if self.gun_ports is None else self.gun_ports
                        target = f"{guns:0{len(txt)}d}"
                    self._prompt_driver = _PromptInputDriver(target)
                act, reason = self._prompt_driver.step(txt)
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=act, reason=f"{self.name}: {reason}"))
            if self._prompt_driver is not None:
                if not self._prompt_driver.confirmed:
                    return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: wait prompt redraw"))
                self._prompt_driver = None
                self._prompt_stage += 1
            if self._is_thumbs_confirm(state):
                return self._pulse(PRESS_A, "confirm shipyard thumbs up", settle=34)
            return self._pulse(PRESS_A, "advance shipyard flow", settle=26)

        if self._phase == "invest_prompt":
            if self._is_top_menu(state) and (self._done_action or self._phase_frames > 120):
                self._done_action = True
                self._enter_phase("top_menu")
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: invest done"))
            if screen == Screen.QUANTITY_PROMPT:
                txt = read_prompt_text(world.ram)
                if self._prompt_driver is None:
                    self._prompt_driver = _PromptInputDriver(f"{self.amount:0{len(txt)}d}")
                act, reason = self._prompt_driver.step(txt)
                if self._prompt_driver.confirmed:
                    self._done_action = True
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=act, reason=f"{self.name}: {reason}"))
            if self._prompt_driver is not None and not self._prompt_driver.confirmed:
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: wait invest redraw"))
            return self._pulse(PRESS_A, "advance invest dialog", settle=24)

        if self._phase == "back_to_top":
            if self._is_top_menu(state):
                return self._begin_exit(world, "shipyard complete")
            if screen == Screen.DIALOGUE:
                return self._pulse(PRESS_A, "clear shipyard dialog", settle=20)
            return self._pulse(PRESS_B, "back to shipyard top", settle=24)

        assert self._exit is not None
        return self._exit.step(world)


# ---------------------------------------------------------------------------
# Guild / Round Earth Society / Collector Mansion
# ---------------------------------------------------------------------------


class GuildTask(_FacilityTaskBase):
    """Port-agnostic Guild, Round Earth Society / Church, and Collector Mansion task.

    Modes:
      - ``building="guild"`` (sign ``0x09``, ``md in {0x60, 0x68}, pid=0x03``):
        ``action="job"`` accepts job at ``slot`` (default 0).
      - ``building="round_earth"`` / ``"church"`` (sign ``0x06/0x07``, ``md=0xA0, pid=0x02``):
        ``action="donate"`` donates ``amount`` (or 10% default) / ``action="study"``.
      - ``building="mansion"`` (sign ``0x0A``, Collector Mordes in Bordeaux / Mercator
        in Amsterdam, ``md=0x88, pid=0x03``):
        ``action="contract"`` (opt 0), ``action="report_discovery"`` (opt 1), ``action="rumor"`` (opt 2).
    """

    def __init__(
        self,
        *,
        building: str = "guild",
        action: str = "job",
        slot: int = 0,
        amount: int | None = None,
        exit_after: bool = True,
        max_frames: int = 5000,
        name: str | None = None,
    ) -> None:
        super().__init__(exit_after=exit_after, max_frames=max_frames)
        self.building = building
        self.action = action
        self.slot = slot
        self.amount = amount
        self.name = name or f"guild_task({building}:{action})"
        self._done_action = False
        self._prompt_driver: _PromptInputDriver | None = None
        self._pre_gold = 0
        self._pre_fame = 0
        self._contract_fallback = False
        self._down_stall_count = 0

    def _is_facility_top(self, state: UwnhState) -> bool:
        if state.game_mode != 0x00 or state.menu_indicator != 0x50:
            return False
        if self.building in ("round_earth", "church", "mosque", "academy"):
            return state.menu_depth == 0xA0 and state.port_id == 0x02
        if self.building in ("mansion", "collector"):
            return state.menu_depth == 0x88 and state.port_id in (0x02, 0x03)
        if self.building in ("cartographer", "mercator", "mapmaker"):
            return state.menu_depth == 0x78 and state.port_id in (0x04, 0x05)
        return state.menu_depth in (0x60, 0x68) and state.port_id == 0x03

    def _top_option_index(self) -> int:
        if self.building in ("round_earth", "church", "mosque", "academy"):
            return 1 if self.action == "donate" else 0
        if self.building in ("mansion", "collector"):
            return {"contract": 0, "report_discovery": 1, "rumor": 2}.get(self.action, 1)
        if self.building in ("cartographer", "mercator", "mapmaker"):
            return {"contract": 0, "learn_skills": 1, "report_map": 2, "report": 2}.get(self.action, 2)
        return {"job": 0, "country_info": 1, "port_location": 2}.get(self.action, 0)

    def reset(self, world: WorldState) -> None:
        self._reset_common()
        state = read_state(world.ram)
        self._done_action = False
        self._prompt_driver = None
        self._pre_gold = state.gold or 0
        self._pre_fame = state.adventure_fame or 0
        self._contract_fallback = False
        self._down_stall_count = 0

        if self._is_facility_top(state):
            self._enter_phase("top_menu")
        else:
            self._begin_walk(world, self.building)

    def step(self, world: WorldState) -> TaskResult:
        state = read_state(world.ram)
        screen = detect_screen(state)
        self._frames += 1
        self._phase_frames += 1

        if self._frames > self.max_frames:
            return TaskResult(
                status=TaskStatus.FAILURE,
                reason=f"{self.name}: timeout phase={self._phase} scr={screen} gm={state.game_mode:#04x} md={state.menu_depth:#04x}",
            )

        held = self._tick_hold_or_cooldown()
        if held is not None:
            return held

        target_scr = (
            Screen.CHURCH_MENU
            if self.building in ("round_earth", "church", "mosque", "academy")
            else (None if self.building in ("mansion", "collector", "cartographer", "mercator", "mapmaker") else Screen.GUILD_MENU)
        )
        walk_res = self._step_walk_or_enter(world, target_screen=target_scr, next_phase="top_menu")
        if walk_res is not None:
            return walk_res

        if self._phase == "top_menu":
            if self._is_facility_top(state):
                if self._done_action:
                    return self._begin_exit(world, "guild action complete")
                if self._phase_frames < 12:
                    return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: settle top"))
                opt = 0 if self._contract_fallback else self._top_option_index()
                # If already inside Guild job list (md=0x68), jump straight to job selection.
                if self.building == "guild" and state.menu_depth == 0x68:
                    opt = self.slot
                    ok, res = self._step_vertical_menu(state.menu_cursor_pos or 0, opt, f"job#{opt}", settle_confirm=34)
                    if ok:
                        self._enter_phase("execute")
                    return res
                ok, res = self._step_vertical_menu(state.menu_cursor_pos or 0, opt, "contract" if self._contract_fallback else self.action, settle_confirm=34)
                if ok:
                    self._enter_phase("execute")
                return res
            return self._pulse(PRESS_A, "advance guild dialog", settle=22)

        if self._phase == "execute":
            # Guild Job Assignment submenu (md=0x68, pid=0x03)
            if self.building == "guild" and state.game_mode == 0x00 and state.menu_indicator == 0x50 and state.menu_depth == 0x68:
                if self._done_action:
                    self._enter_phase("back_to_top")
                    return self._pulse(PRESS_B, "leave job list", settle=24)
                ok, res = self._step_vertical_menu(state.menu_cursor_pos or 0, self.slot, f"job#{self.slot}", settle_confirm=34)
                if ok:
                    self._done_action = True
                return res
            if self._is_facility_top(state) and self._phase_frames > 30:
                if self._contract_fallback:
                    self._contract_fallback = False
                    self._enter_phase("top_menu")
                    return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: contract signed -> continue {self.action}"))
                # On first visit to a Collector Mansion (Mordes/Mercator), row 1 ("Discovery")
                # is greyed out until "Comtract" (row 0) is signed, leaving us right on top_menu
                # with pid=0x02 and zero gold/fame change -> auto-sign contract and retry!
                if (
                    self.building in ("mansion", "collector")
                    and self.action == "report_discovery"
                    and not self._done_action
                    and (state.gold or 0) == self._pre_gold
                    and (state.adventure_fame or 0) == self._pre_fame
                    and self._down_stall_count == 0
                ):
                    self._down_stall_count = 1
                    self._contract_fallback = True
                    self._enter_phase("top_menu")
                    return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: Discovery greyed out -> auto-sign Comtract"))
                self._done_action = True
                self._enter_phase("top_menu")
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: returned top"))
            if is_controllable_town(state):
                return TaskResult(status=TaskStatus.SUCCESS, action=ActionResult(action=IDLE, reason=f"{self.name}: back in town"))
            if screen == Screen.QUANTITY_PROMPT:
                txt = read_prompt_text(world.ram)
                if self._prompt_driver is None:
                    if self.amount is not None:
                        target = f"{self.amount:0{len(txt)}d}"
                    else:
                        target = txt if (txt.isdigit() and int(txt) > 0) else f"{1:0{len(txt)}d}"
                    self._prompt_driver = _PromptInputDriver(target)
                act, reason = self._prompt_driver.step(txt)
                if self._prompt_driver.confirmed:
                    self._done_action = True
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=act, reason=f"{self.name}: {reason}"))
            if self._prompt_driver is not None and not self._prompt_driver.confirmed:
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: wait prompt redraw"))
            if (state.gold or 0) != self._pre_gold or (state.adventure_fame or 0) != self._pre_fame:
                self._done_action = True
            return self._pulse(PRESS_A, "advance guild execute", settle=24)

        if self._phase == "back_to_top":
            if self._is_facility_top(state):
                return self._begin_exit(world, "guild action complete")
            if screen == Screen.DIALOGUE:
                return self._pulse(PRESS_A, "clear dialog", settle=20)
            return self._pulse(PRESS_B, "back to top", settle=24)

        assert self._exit is not None
        return self._exit.step(world)


# ---------------------------------------------------------------------------
# Bar (Recruit Crew, Dismiss Crew, Treat / Rumors)
# ---------------------------------------------------------------------------


class BarTask(_FacilityTaskBase):
    """Port-agnostic Bar automation: recruit/dismiss sailors or treat drinks.

    Verified Bar menu signature: ``gm=0x00, mi=0x50, md=0x70, pid=0x03``
      - ``0 = Treat``
      - ``1 = Recruit Crew``
      - ``2 = Dismiss Crew``
    """

    _OPT_MAP: dict[str, int] = {"treat": 0, "recruit": 1, "dismiss": 2}

    def __init__(
        self,
        *,
        action: str = "recruit",
        count: int = 10,
        exit_after: bool = True,
        max_frames: int = 4500,
        name: str | None = None,
    ) -> None:
        super().__init__(exit_after=exit_after, max_frames=max_frames)
        if action not in self._OPT_MAP:
            raise ValueError(f"BarTask action must be 'treat', 'recruit', or 'dismiss', got {action!r}")
        self.action = action
        self.count = max(1, count)
        self.name = name or f"bar({action}:{self.count})"
        self._done_action = False
        self._prompt_driver: _PromptInputDriver | None = None
        self._prompt_stage = 0
        self._assign_probed_max = False
        self._assign_confirmed = False
        self._pre_crew = 0
        self._pre_gold = 0

    @staticmethod
    def _is_top_menu(state: UwnhState) -> bool:
        return state.game_mode == 0x00 and state.menu_indicator == 0x50 and state.menu_depth == 0x70 and state.port_id == 0x03

    def reset(self, world: WorldState) -> None:
        self._reset_common()
        state = read_state(world.ram)
        self._done_action = False
        self._prompt_driver = None
        self._prompt_stage = 0
        self._assign_probed_max = False
        self._assign_confirmed = False
        self._pre_crew = state.crew_count or 0
        self._pre_gold = state.gold or 0

        if self._is_top_menu(state):
            self._enter_phase("top_menu")
        elif detect_screen(state) == Screen.QUANTITY_PROMPT:
            self._enter_phase("prompt")
        else:
            self._begin_walk(world, "bar")

    def step(self, world: WorldState) -> TaskResult:
        state = read_state(world.ram)
        screen = detect_screen(state)
        self._frames += 1
        self._phase_frames += 1

        if self._frames > self.max_frames:
            return TaskResult(
                status=TaskStatus.FAILURE,
                reason=f"{self.name}: timeout phase={self._phase} scr={screen} crew={state.crew_count}",
            )

        held = self._tick_hold_or_cooldown()
        if held is not None:
            return held

        walk_res = self._step_walk_or_enter(world, target_screen=Screen.BAR_MENU, next_phase="top_menu")
        if walk_res is not None:
            return walk_res

        if self._phase == "top_menu":
            if self._is_top_menu(state):
                if self._done_action:
                    return self._begin_exit(world, "bar complete")
                if self._phase_frames < 12:
                    return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: settle top"))
                opt = self._OPT_MAP[self.action]
                ok, res = self._step_vertical_menu(state.menu_cursor_pos or 0, opt, self.action, settle_confirm=34)
                if ok:
                    self._pre_crew = state.crew_count or 0
                    self._pre_gold = state.gold or 0
                    self._enter_phase("prompt")
                return res
            return self._pulse(PRESS_A, "advance bar dialog", settle=22)

        if self._phase == "prompt":
            if self._is_top_menu(state) and (self._done_action or self._phase_frames > 120):
                self._done_action = True
                self._enter_phase("top_menu")
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: returned top"))
            if screen == Screen.QUANTITY_PROMPT:
                txt = read_prompt_text(world.ram)
                if self._prompt_stage >= 2 and self.action == "recruit":
                    return self._pulse(PRESS_B, "finish crew assign (B)", settle=28)
                if self._prompt_stage == 1 and self.action == "recruit":
                    if not self._assign_probed_max:
                        self._assign_probed_max = True
                        return self._pulse(PRESS_LEFT, "assign max crew (LEFT)", settle=18)
                    self._assign_confirmed = True
                    return self._pulse(PRESS_A, f"confirm assign {txt}", settle=32)
                if self._prompt_driver is None:
                    self._prompt_driver = _PromptInputDriver(f"{self.count:0{len(txt)}d}")
                act, reason = self._prompt_driver.step(txt)
                if self._prompt_driver.confirmed:
                    self._done_action = True
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=act, reason=f"{self.name}: {reason}"))
            if self._prompt_driver is not None:
                if not self._prompt_driver.confirmed:
                    return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: wait prompt redraw"))
                self._prompt_driver = None
                self._prompt_stage += 1
                self._assign_probed_max = False
                self._assign_confirmed = False
            elif self._assign_confirmed:
                self._assign_probed_max = False
                self._assign_confirmed = False
                self._prompt_stage += 1
            elif self._assign_probed_max:
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: wait assign redraw"))
            if (state.crew_count or 0) != self._pre_crew or (state.gold or 0) != self._pre_gold:
                self._done_action = True
            if self._prompt_stage >= 2 and state.game_mode == 0x00 and state.menu_indicator == 0x0F and state.port_id == 0x64:
                return self._pulse(PRESS_B, "close crew assign ship list", settle=28)
            return self._pulse(PRESS_A, "advance bar prompt", settle=24)

        assert self._exit is not None
        return self._exit.step(world)


# ---------------------------------------------------------------------------
# Item table from ROM (verified against WRAM 0x819D inventory)
# ---------------------------------------------------------------------------

ITEM_NAMES: dict[int, str] = {
    0: "Dagger", 1: "Short Sword", 2: "Long Sword", 3: "Rapier",
    4: "Epee", 5: "Estock", 6: "Short Saber", 7: "Scimitar",
    8: "Japanese Sword", 9: "Cutlass", 10: "Broad Sword",
    11: "Blue Crescent", 12: "Flamberge", 13: "Basterd Sword",
    14: "Claymore", 15: "Saber",
    16: "Leather Armor", 17: "Chain Mail Armor", 18: "Half Plate",
    19: "Plate Mail Armor",
    20: "Quadrant", 21: "Sextant", 22: "Theodolite",
    23: "Pocket Watch", 24: "Telescope",
    25: "Cat", 26: "Golden Dragon", 27: "Telescope",
    29: "Letter of Marque (P)", 30: "Letter of Marque (S)",
    31: "Letter of Marque (O)", 32: "Letter of Marque (E)",
    33: "Letter of Marque (I)", 34: "Letter of Marque (H)",
    35: "Tax-Free Permit (P)", 36: "Tax-Free Permit (S)",
    37: "Tax-Free Permit (O)", 38: "Tax-Free Permit (E)",
    39: "Tax-Free Permit (I)", 40: "Tax-Free Permit (H)",
    41: "Rat Poison", 42: "Balm", 43: "Lime Juice",
    44: "Royal Crown",
    50: "Silk Shawl", 51: "China Dress", 52: "Aquamarine Tiara",
    53: "Platinum Comb", 54: "Ermine Coat", 55: "Circlet",
    56: "Peacock Fan", 57: "Silk Scarf", 58: "Velvet Coat",
    59: "Diamond Crown", 60: "Mermaid's Bracelet", 61: "Ruby Scepter",
    62: "Brass Candleholder", 63: "Jade Jewelbox",
    64: "Crown of Majesty", 65: "Gold Bracelet", 66: "Sapphire Ring",
    67: "Malachite Box", 68: "Garnet Brooch", 69: "Ruby Ring",
    73: "Magic Muramasa", 74: "Rune Blade",
    75: "Crusader's Armor", 76: "Crusader's Sword",
    77: "Siva's Magic Sword", 78: "Errol's Plate",
    80: "Map of Gold Mask", 81: "Map of Jade Table",
    82: "Map of Statue", 83: "Map of Lithograph",
    84: "Map of Crystal", 85: "Map of Pot of Fire",
    86: "Map of Sword", 87: "Map of Medallion",
    88: "Map of Staff", 89: "Old Map",
    90: "Gold Mask", 91: "Jade Table",
    92: "Statue With Eyes", 93: "Obsidian Lithograph",
    94: "Crystal of Darkness", 95: "Pot of Fire",
    96: "Sword of Destiny", 97: "Gold Medallion",
    98: "Staff of Poseidon", 99: "Treasure Chest",
}

WEAPON_IDS = range(0, 16)
ARMOR_IDS = range(16, 20)
NAV_TOOL_IDS = range(20, 25)
CONSUMABLE_IDS = (41, 42, 43)
GIFT_IDS = range(50, 70)
MAP_IDS = range(80, 90)
TREASURE_IDS = range(90, 100)


def item_name(item_id: int) -> str:
    """Look up an item name by ID, returning '???(id)' for unknown IDs."""
    return ITEM_NAMES.get(item_id, f"???({item_id})")
