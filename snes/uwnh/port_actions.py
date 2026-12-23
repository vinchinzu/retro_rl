"""Port-agnostic counter automation: Inn, Item Shop, Shipyard, Guild, Bar.

Every task walks from town to the building, works its menus from live cursor
(``0xE233..0xE237``) and prompt (``0x0056``) feedback, and returns to town.
The Harbor lives in ``harbor_entry``, the Market in ``trade_corridor``.
"""

from __future__ import annotations

from retro_harness.protocol import TaskResult, WorldState

from .items import item_name
from .nav_primitives import IDLE, PRESS_A, PRESS_B, PRESS_LEFT, PRESS_RIGHT, PRESS_UP
from .task_base import PromptInputDriver, format_inn_checkout_prompt
from .town_tasks import FacilityTask
from .uwnh_screens import Screen, detect_screen, is_controllable_town
from .uwnh_state import UwnhState, read_discoveries, read_flagship_crew, read_prompt_text, read_state


class InnRestTask(FacilityTask):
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

    def reset(self, world: WorldState) -> None:
        self._reset_facility()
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
        early = self._tick(state)
        if early is not None:
            return early

        if self._phase == "done":
            return self._ok("already open")

        walk_res = self._step_walk_or_enter(world, target_screen=Screen.INN_MENU, next_phase="inn_menu")
        if walk_res is not None:
            return walk_res

        if self._phase == "inn_menu":
            if state.game_mode == 0x00 and state.menu_indicator == 0x50 and state.port_id == 0x02:
                return self._beat(PRESS_A, "Check In", period=24, on=5)
            if state.game_mode == 0x00 and state.menu_indicator == 0x0F and state.port_id == 0x2F:
                if self.target_hour == 8:
                    self._enter_phase("wait_wake")
                    return self._run(PRESS_A, "accept 8:00 AM")
                if not self._selected_thumbs_down:
                    self._selected_thumbs_down = True
                    self._enter_phase("choose_custom")
                    return self._run(PRESS_RIGHT, "select thumbs down")
            return self._beat(PRESS_A, f"advance inn ({screen})", period=20)

        if self._phase == "choose_custom":
            if screen == Screen.QUANTITY_PROMPT:
                self._prompt_driver = PromptInputDriver(format_inn_checkout_prompt(self.target_hour))
                self._enter_phase("custom_hour")
                return self._run(IDLE, "custom time prompt")
            if self._phase_frames <= 6:
                return self._run(PRESS_RIGHT, "hold RIGHT")
            if self._phase_frames <= 24:
                return self._run(IDLE, "settle RIGHT")
            act = PRESS_A if ((self._phase_frames - 25) % 24) < 5 else IDLE
            return self._run(act, "confirm thumbs down")

        if self._phase == "custom_hour":
            assert self._prompt_driver is not None
            if screen != Screen.QUANTITY_PROMPT and self._prompt_driver.confirmed:
                self._enter_phase("wait_wake")
                return self._run(IDLE, "nap start")
            if screen == Screen.QUANTITY_PROMPT:
                act, reason = self._prompt_driver.step(read_prompt_text(world.ram))
                return self._run(act, reason)
            return self._beat(PRESS_A, "clear prompt dialog", period=20)

        if self._phase == "wait_wake":
            if (state.day, state.time_hour) != self._start_day_hour or state.port_id == 0x31:
                self._time_changed = True
            if self._time_changed and state.time_hour == self.target_hour:
                if is_controllable_town(state):
                    self._town_stable += 1
                    if self._town_stable >= 6:
                        return self._ok(f"woke at {state.time_hour:02d}:00")
                    return self._run(IDLE, "settle wake")
                if screen == Screen.INDOOR_WALK and self._phase_frames > 120:
                    return self._begin_exit(world)
            self._town_stable = 0
            if self._phase_frames <= 5:
                return self._run(PRESS_A, "confirm wake")
            return self._beat(PRESS_A, "wait nap", period=30)

        assert self._exit is not None
        return self._exit.step(world)


# ---------------------------------------------------------------------------
# Item Shop (Buy / Sell by slot or item ID, verified against 0x819D inventory)
# ---------------------------------------------------------------------------


class ItemShopTask(FacilityTask):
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
        up_to: int | None = None,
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
        self.up_to = up_to
        self.name = name or f"item_shop({action}:{item_name(item_id) if item_id is not None else slot})"

    @staticmethod
    def _read_shop_items(ram) -> tuple[int, ...]:
        """Offered item IDs (u16_le) at ``0xE060`` when the Item Shop Buy list is open (up to 5 items)."""
        base = 0xE060
        if len(ram) < base + 10:
            return ()
        return tuple(int(ram[base + 2 * k]) | (int(ram[base + 2 * k + 1]) << 8) for k in range(5))

    @staticmethod
    def _is_top_menu(state: UwnhState) -> bool:
        return state.game_mode == 0x00 and state.menu_indicator == 0x50 and state.menu_depth == 0xB8 and state.port_id == 0x02

    @staticmethod
    def _is_item_list(state: UwnhState) -> bool:
        return state.game_mode == 0x00 and state.menu_indicator == 0x50 and state.menu_depth == 0x20

    @staticmethod
    def _is_confirm(state: UwnhState) -> bool:
        return state.game_mode == 0x00 and state.menu_indicator == 0x0F and state.port_id in (0x24, 0x26)

    def reset(self, world: WorldState) -> None:
        self._reset_facility()
        state = read_state(world.ram)
        self._pre_gold = state.gold or 0
        self._pre_items = state.items
        self._done_action = False
        self._resolved_buy_slot = False

        if self.action == "sell" and self.item_id is not None:
            if self.item_id not in state.items:
                # Item not owned — treat as already sold / no-op.
                self._done_action = True
                self._phase = "done"
                return
            self._target_slot = state.items.index(self.item_id)
        elif self.action == "buy" and self.item_id is not None and self.up_to is not None:
            if state.items.count(self.item_id) >= self.up_to or len(state.items) >= 20:
                self._done_action = True
                self._phase = "done"
                return
            self._target_slot = self.slot or 0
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
        early = self._begin_step(state)
        if early is not None:
            return early

        if self._phase == "done":
            return self._ok("nothing to sell")

        walk_res = self._step_walk_or_enter(world, target_screen=Screen.ITEM_SHOP_MENU, next_phase="top_menu")
        if walk_res is not None:
            return walk_res

        if self._phase == "top_menu":
            if self._is_top_menu(state):
                if self._done_action:
                    return self._begin_exit(world, "item shop complete")
                if self._phase_frames < 12:
                    return self._run(IDLE, "settle top")
                want_opt = 0 if self.action == "buy" else 1
                ok, res = self._step_vertical_menu(state.menu_cursor_pos or 0, want_opt, self.action, settle_confirm=34)
                if ok:
                    self._enter_phase("open_list")
                return res
            if self._is_item_list(state):
                self._enter_phase("item_list")
                return self._run(IDLE, "item list")
            return self._pulse(PRESS_A, "advance shop dialog", settle=20)

        if self._phase == "open_list":
            if self._is_item_list(state):
                self._enter_phase("item_list")
                return self._run(IDLE, "item list open")
            if self._is_top_menu(state) and self._phase_frames > 80:
                # Empty sell inventory or unable to open -> finish cleanly
                self._done_action = True
                self._enter_phase("top_menu")
                return self._run(IDLE, "list empty")
            return self._pulse(PRESS_A, "clear greeting", settle=24)

        if self._phase == "item_list":
            if self._is_item_list(state):
                if self._done_action:
                    self._enter_phase("back_to_top")
                    return self._pulse(PRESS_B, "close list", settle=24)
                if self._phase_frames < 10:
                    return self._run(IDLE, "settle list")
                if self.action == "buy" and self.item_id is not None and not self._resolved_buy_slot:
                    offered = self._read_shop_items(world.ram)
                    if self.item_id not in offered:
                        return self._fail(f"item {item_name(self.item_id)} not sold here ({offered[:6]})")
                    self._target_slot = offered.index(self.item_id)
                    self._resolved_buy_slot = True
                if self._target_slot >= 5:
                    cur_slot = state.menu_cursor_slot or 0
                    cur_page, cur_row = divmod(cur_slot, 5)
                    tgt_page, tgt_row = divmod(self._target_slot, 5)
                    if cur_page != tgt_page:
                        btn = PRESS_RIGHT if cur_page < tgt_page else PRESS_LEFT
                        return self._pulse(btn, f"shop page {cur_page}->{tgt_page}", settle=22)
                    ok, res = self._step_vertical_menu(cur_row, tgt_row, f"slot#{self._target_slot}", settle_confirm=34)
                else:
                    ok, res = self._step_vertical_menu(state.menu_cursor_pos or 0, self._target_slot, f"slot#{self._target_slot}", settle_confirm=34)
                if ok:
                    self._pre_gold = state.gold or 0
                    self._pre_items = state.items
                    self._enter_phase("confirm_tx")
                return res
            if self._is_top_menu(state):
                self._enter_phase("top_menu")
                return self._run(IDLE, "returned top")
            return self._pulse(PRESS_A, "wait item list", settle=20)

        if self._phase == "confirm_tx":
            if (state.gold or 0) != self._pre_gold or state.items != self._pre_items:
                want_more = (
                    self.action == "buy"
                    and self.item_id is not None
                    and self.up_to is not None
                    and state.items.count(self.item_id) < self.up_to
                    and len(state.items) < 20
                )
                if want_more:
                    self._enter_phase("item_list")
                    return self._pulse(PRESS_A, "tx confirmed, buy next", settle=30)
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
            if self._is_item_list(state):
                return self._pulse(PRESS_B, "close item list", settle=24)
            if screen == Screen.DIALOGUE:
                return self._pulse(PRESS_A, "clear post-tx dialog", settle=22)
            return self._pulse(PRESS_B, "back to top", settle=24)

        assert self._exit is not None
        return self._exit.step(world)


# ---------------------------------------------------------------------------
# Shipyard (Buy Used/New, Repair, Sell, Remodel Capacity, Invest)
# ---------------------------------------------------------------------------


class ShipyardTask(FacilityTask):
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
        hull_material: int = 0,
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
        self.hull_material = hull_material
        self.amount = amount
        self.name = name or f"shipyard({action}#{ship_slot})"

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
        return state.menu_indicator == 0x26 and state.port_id in (0x9F, 0xA2)

    def reset(self, world: WorldState) -> None:
        self._reset_facility()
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
        early = self._begin_step(state)
        if early is not None:
            return early

        walk_res = self._step_walk_or_enter(world, target_screen=Screen.SHIPYARD_MENU, next_phase="top_menu")
        if walk_res is not None:
            return walk_res

        if self._phase == "top_menu":
            if self._is_top_menu(state):
                if self._done_action:
                    return self._begin_exit(world, "shipyard complete")
                if self._phase_frames < 12:
                    return self._run(IDLE, "settle top")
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
                    return self._run(IDLE, "settle remodel")
                ok, res = self._step_vertical_menu(state.menu_cursor_pos or 0, 2, "Load Capacity", settle_confirm=34)
                if ok:
                    self._enter_phase("open_picker")
                return res
            return self._pulse(PRESS_A, "open remodel menu", settle=24)

        if self._phase == "open_picker":
            if self._is_ship_picker(state):
                self._enter_phase("pick_ship")
                return self._run(IDLE, "ship list")
            if self._is_top_menu(state) and self._phase_frames > 90:
                self._done_action = True
                self._enter_phase("top_menu")
                return self._run(IDLE, "none available")
            return self._pulse(PRESS_A, "advance to ship list", settle=24)

        if self._phase == "pick_ship":
            if self._is_ship_picker(state):
                if self._phase_frames < 10:
                    return self._run(IDLE, "settle picker")
                if self.ship_slot >= 5:
                    cur_slot = state.menu_cursor_slot or 0
                    cur_page, cur_row = divmod(cur_slot, 5)
                    tgt_page, tgt_row = divmod(self.ship_slot, 5)
                    if cur_page != tgt_page:
                        btn = PRESS_RIGHT if cur_page < tgt_page else PRESS_LEFT
                        return self._pulse(btn, f"ship page {cur_page}->{tgt_page}", settle=22)
                    ok, res = self._step_vertical_menu(cur_row, tgt_row, f"ship#{self.ship_slot}", settle_confirm=36)
                else:
                    ok, res = self._step_vertical_menu(state.menu_cursor_pos or 0, self.ship_slot, f"ship#{self.ship_slot}", settle_confirm=36)
                if ok:
                    self._enter_phase("execute")
                return res
            self._enter_phase("execute")
            return self._run(IDLE, "execute")

        if self._phase == "execute":
            if self._is_top_menu(state):
                self._done_action = True
                self._enter_phase("top_menu")
                return self._run(IDLE, "back to shipyard")
            if self.action == "repair" and self._phase_frames > 60 and self._is_ship_picker(state):
                # Repaired, or "already in tiptop shape": either way the ship list returns.
                self._done_action = True
                self._enter_phase("back_to_top")
                return self._pulse(PRESS_B, "leave ship list", settle=24)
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
                    return self._run(IDLE, "settle name keyboard")
                # Name keyboard: A (type 'A') -> UP (bottom row) -> LEFT ('Done') -> A (confirm)
                seq = (PRESS_A, PRESS_UP, PRESS_LEFT, PRESS_A)
                btn = seq[min(self._name_step, len(seq) - 1)]
                self._name_step += 1
                return self._pulse(btn, f"name ship step {self._name_step}", settle=24)
            if state.port_id == 0xA2:
                return self._run(IDLE, "wait name keyboard")
            if screen == Screen.QUANTITY_PROMPT:
                txt = read_prompt_text(world.ram)
                if self._prompt_driver is None:
                    max_val = (10 ** len(txt) - 1) if txt else 0
                    if self._prompt_stage == 0:
                        target = txt if self.crew_bunks is None else f"{min(self.crew_bunks, max_val):0{len(txt)}d}"
                    else:
                        guns = 0 if self.gun_ports is None else self.gun_ports
                        target = f"{min(guns, max_val):0{len(txt)}d}"
                    self._prompt_driver = PromptInputDriver(target)
                act, reason = self._prompt_driver.step(txt)
                return self._run(act, reason)
            if self._prompt_driver is not None:
                if not self._prompt_driver.confirmed:
                    return self._run(IDLE, "wait prompt redraw")
                self._prompt_driver = None
                self._prompt_stage += 1
            if self._is_thumbs_confirm(state):
                return self._pulse(PRESS_A, "confirm shipyard thumbs up", settle=34)
            if (
                self.action == "buy_new"
                and self.hull_material > 0
                and state.game_mode == 0x96
                and state.menu_indicator == 0x0F
                and state.menu_depth == 0x01
                and state.port_id == 0xB4
            ):
                cur_col = state.menu_cursor_col or 0
                if cur_col != self.hull_material:
                    btn = PRESS_RIGHT if cur_col < self.hull_material else PRESS_LEFT
                    return self._pulse(btn, f"hull material {cur_col}->{self.hull_material}", settle=20)
                return self._pulse(PRESS_A, f"select hull#{self.hull_material}", settle=32)
            return self._pulse(PRESS_A, "advance shipyard flow", settle=26)

        if self._phase == "invest_prompt":
            if self._is_top_menu(state) and (self._done_action or self._phase_frames > 120):
                self._done_action = True
                self._enter_phase("top_menu")
                return self._run(IDLE, "invest done")
            if screen == Screen.QUANTITY_PROMPT:
                txt = read_prompt_text(world.ram)
                if self._prompt_driver is None:
                    self._prompt_driver = PromptInputDriver(f"{self.amount:0{len(txt)}d}")
                act, reason = self._prompt_driver.step(txt)
                if self._prompt_driver.confirmed:
                    self._done_action = True
                return self._run(act, reason)
            if self._prompt_driver is not None and not self._prompt_driver.confirmed:
                return self._run(IDLE, "wait invest redraw")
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


class GuildTask(FacilityTask):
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
        max_frames: int = 12000,
        name: str | None = None,
    ) -> None:
        super().__init__(exit_after=exit_after, max_frames=max_frames)
        self.building = building
        self.action = action
        self.slot = slot
        self.amount = amount
        self.name = name or f"guild_task({building}:{action})"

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
        self._reset_facility()
        state = read_state(world.ram)
        self._done_action = False
        self._prompt_driver = None
        self._pre_gold = state.gold or 0
        self._pre_fame = state.adventure_fame or 0
        self._pre_unreported = sum(1 for d in read_discoveries(world.ram) if d.unreported)
        self._contract_fallback = False
        self._down_stall_count = 0

        if self._is_facility_top(state):
            self._enter_phase("top_menu")
        else:
            self._begin_walk(world, self.building)

    def step(self, world: WorldState) -> TaskResult:
        state = read_state(world.ram)
        screen = detect_screen(state)
        early = self._begin_step(state)
        if early is not None:
            return early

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
                    return self._run(IDLE, "settle top")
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
                    return self._run(IDLE, f"contract signed -> continue {self.action}")
                if (
                    self.building in ("mansion", "collector")
                    and self.action == "report_discovery"
                ):
                    cur_unrep = sum(1 for d in read_discoveries(world.ram) if d.unreported)
                    if cur_unrep > 0 and cur_unrep < self._pre_unreported:
                        # Reported one discovery; keep reporting remaining ones in the same visit!
                        self._pre_unreported = cur_unrep
                        self._pre_gold = state.gold or 0
                        self._pre_fame = state.adventure_fame or 0
                        self._done_action = False
                        self._enter_phase("top_menu")
                        return self._run(IDLE, f"report next discovery ({cur_unrep} left)")
                    if (
                        not self._done_action
                        and (state.gold or 0) == self._pre_gold
                        and (state.adventure_fame or 0) == self._pre_fame
                        and self._down_stall_count == 0
                    ):
                        self._down_stall_count = 1
                        self._contract_fallback = True
                        self._enter_phase("top_menu")
                        return self._run(IDLE, "Discovery greyed out -> auto-sign Comtract")
                self._done_action = True
                self._enter_phase("top_menu")
                return self._run(IDLE, "returned top")
            if is_controllable_town(state):
                return self._ok("back in town")
            if screen == Screen.QUANTITY_PROMPT:
                txt = read_prompt_text(world.ram)
                if self._prompt_driver is None:
                    if self.amount is not None:
                        target = f"{self.amount:0{len(txt)}d}"
                    else:
                        target = txt if (txt.isdigit() and int(txt) > 0) else f"{1:0{len(txt)}d}"
                    self._prompt_driver = PromptInputDriver(target)
                act, reason = self._prompt_driver.step(txt)
                if self._prompt_driver.confirmed:
                    self._done_action = True
                return self._run(act, reason)
            if self._prompt_driver is not None and not self._prompt_driver.confirmed:
                return self._run(IDLE, "wait prompt redraw")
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


class BarTask(FacilityTask):
    """Port-agnostic Bar automation: recruit/dismiss sailors or treat drinks.

    ``up_to`` recruits to a flagship crew total instead of a fixed ``count``, and
    is a no-op when the ship already has it. A port with fewer sailors on offer
    gives all it has.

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
        up_to: int | None = None,
        transfer_from_slot: int | None = None,
        fill_slot: int = 0,
        exit_after: bool = True,
        max_frames: int = 4500,
        name: str | None = None,
    ) -> None:
        super().__init__(exit_after=exit_after, max_frames=max_frames)
        if action not in self._OPT_MAP:
            raise ValueError(f"BarTask action must be 'treat', 'recruit', or 'dismiss', got {action!r}")
        self.action = action
        self.count = max(1, count)
        self.up_to = up_to
        self.transfer_from_slot = transfer_from_slot
        self.fill_slot = fill_slot
        self.name = name or f"bar({action}:{self.count if up_to is None else f'up to {up_to}'})"

    @staticmethod
    def _is_top_menu(state: UwnhState) -> bool:
        return state.game_mode == 0x00 and state.menu_indicator == 0x50 and state.menu_depth == 0x70 and state.port_id == 0x03

    def reset(self, world: WorldState) -> None:
        self._reset_facility()
        state = read_state(world.ram)
        self._done_action = False
        self._prompt_driver = None
        self._prompt_stage = 0
        self._offer_probed = False
        self._offered: int | None = None
        self._assign_probed_max = False
        self._assign_confirmed = False
        self._transfer_step = 0
        self._pre_crew = read_flagship_crew(world.ram) or state.crew_count or 0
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
        early = self._begin_step(state)
        if early is not None:
            return early

        if self.up_to is not None and self._phase == "walk" and self._pre_crew >= self.up_to:
            return self._ok(f"crew already {self._pre_crew}")

        walk_res = self._step_walk_or_enter(world, target_screen=Screen.BAR_MENU, next_phase="top_menu")
        if walk_res is not None:
            return walk_res

        if self._phase == "top_menu":
            if self._is_top_menu(state):
                if self._done_action:
                    return self._begin_exit(world, "bar complete")
                if self._phase_frames < 12:
                    return self._run(IDLE, "settle top")
                opt = self._OPT_MAP[self.action]
                ok, res = self._step_vertical_menu(state.menu_cursor_pos or 0, opt, self.action, settle_confirm=34)
                if ok:
                    self._pre_crew = read_flagship_crew(world.ram) or state.crew_count or 0
                    self._pre_gold = state.gold or 0
                    self._enter_phase("prompt")
                return res
            return self._pulse(PRESS_A, "advance bar dialog", settle=22)

        if self._phase == "prompt":
            dimmed = (state.game_mode, state.menu_indicator, state.menu_depth, state.port_id) == (0x00, 0x50, 0x70, 0x02)
            if self.action == "recruit" and self._prompt_stage == 0 and dimmed and self._phase_frames > 120:
                return self._begin_exit(world, "nobody left to hire")
            if self._is_top_menu(state) and (self._done_action or self._phase_frames > 120):
                self._done_action = True
                self._enter_phase("top_menu")
                return self._run(IDLE, "returned top")
            # Ship assignment/dismiss list (pid=0x64 + cursor): close with B once done, or drain transfer_from_slot.
            if (
                self.action in ("recruit", "dismiss")
                and (self._prompt_stage >= 1 or (self.action == "dismiss" and self._done_action))
                and state.game_mode == 0x00
                and state.menu_indicator in (0x0F, 0x10, 0x72)
                and state.port_id is not None
                and 0x64 <= state.port_id <= 0x6D
            ):
                if self.action == "dismiss" and self._done_action:
                    return self._pulse(PRESS_B, "close dismiss ship list", settle=28)
                if self.transfer_from_slot is not None and self._transfer_step == 0:
                    ok, res = self._step_vertical_menu(state.menu_cursor_pos or 0, self.transfer_from_slot, f"drain ship {self.transfer_from_slot}", settle_confirm=28)
                    return res
                if self._prompt_stage >= 2:
                    return self._pulse(PRESS_B, "close crew assign ship list", settle=28)
                if self.transfer_from_slot is not None and self._transfer_step in (1, 2):
                    ok, res = self._step_vertical_menu(state.menu_cursor_pos or 0, self.fill_slot, f"fill ship {self.fill_slot}", settle_confirm=28)
                    if ok:
                        self._transfer_step = 3
                    return res
            if self.transfer_from_slot is not None and self._prompt_stage == 1 and self._transfer_step == 1:
                # Confirm Thumbs Up ("Is this OK?") after draining transfer_from_slot.
                if state.port_id == 0xF8 and state.menu_indicator == 0x0F:
                    self._transfer_step = 2
                    return self._pulse(PRESS_A, "confirm drain Thumbs Up", settle=40)
            if self.transfer_from_slot is not None and self._prompt_stage == 1 and self._transfer_step == 2:
                # Return from the drained ship's card back to the pid=0x64 ship list!
                return self._pulse(PRESS_B, "back to ship list after drain", settle=28)
            if screen == Screen.QUANTITY_PROMPT:
                txt = read_prompt_text(world.ram)
                if self._prompt_stage >= 2 and self.action == "recruit":
                    return self._pulse(PRESS_B, "finish crew assign (B)", settle=28)
                if self._prompt_stage == 1 and self.action == "recruit":
                    if self.transfer_from_slot is not None and self._transfer_step == 0:
                        if self._prompt_driver is None:
                            self._prompt_driver = PromptInputDriver("0" * len(txt))
                        act, reason = self._prompt_driver.step(txt)
                        return self._run(act, f"drain {reason}")
                    if not self._assign_probed_max:
                        self._assign_probed_max = True
                        return self._pulse(PRESS_LEFT, "assign max crew (LEFT)", settle=18)
                    self._assign_confirmed = True
                    return self._pulse(PRESS_A, f"confirm assign {txt}", settle=32)
                if self.action == "recruit" and self._offered is None:
                    # LEFT from 0 wraps to the most this port offers; asking for more is refused.
                    if not self._offer_probed:
                        self._offer_probed = True
                        return self._pulse(PRESS_LEFT, "read the number on offer", settle=18)
                    self._offered = int(txt) if txt.isdigit() else 0
                if self._prompt_driver is None:
                    count = self.count if self.up_to is None else self.up_to - self._pre_crew
                    max_val = (10 ** len(txt) - 1) if txt else 0
                    count = min(count, max_val if self._offered is None else self._offered)
                    self._prompt_driver = PromptInputDriver(f"{count:0{len(txt)}d}")
                act, reason = self._prompt_driver.step(txt)
                if self._prompt_driver.confirmed:
                    self._done_action = True
                return self._run(act, reason)
            if self._prompt_driver is not None:
                if not self._prompt_driver.confirmed:
                    return self._run(IDLE, "wait prompt redraw")
                self._prompt_driver = None
                if self.transfer_from_slot is not None and self._transfer_step == 0 and self._prompt_stage == 1:
                    # Just drained transfer_from_slot; stay on stage 1 to fill flagship slot 0!
                    self._transfer_step = 1
                    self._assign_probed_max = False
                    self._assign_confirmed = False
                else:
                    self._prompt_stage += 1
                    self._assign_probed_max = False
                    self._assign_confirmed = False
            elif self._assign_confirmed:
                self._assign_probed_max = False
                self._assign_confirmed = False
                self._prompt_stage += 1
            elif self._assign_probed_max:
                return self._run(IDLE, "wait assign redraw")
            if (read_flagship_crew(world.ram) or state.crew_count or 0) != self._pre_crew or (state.gold or 0) != self._pre_gold:
                self._done_action = True
            if self.action == "dismiss" and not self._done_action and state.port_id == 0x00:
                return self._run(IDLE, "wait dismiss quantity prompt")
            return self._pulse(PRESS_A, "advance bar prompt", settle=24)

        assert self._exit is not None
        return self._exit.step(world)
