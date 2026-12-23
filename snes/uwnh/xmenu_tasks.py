"""X-menu (management wheel) tasks: equip or use items, assign crew duties."""

from __future__ import annotations

from retro_harness.protocol import TaskResult, WorldState

from .nav_primitives import IDLE, PRESS_A, PRESS_B, PRESS_DOWN, PRESS_LEFT, PRESS_RIGHT, PRESS_UP, PRESS_X
from .task_base import PromptInputDriver, PulseTask
from .uwnh_screens import Screen, detect_screen, is_controllable_town
from .uwnh_state import UwnhState, read_prompt_text, read_state


def _is_town_x_wheel(state: UwnhState) -> bool:
    return (
        state.port_rom_index != 255
        and state.menu_indicator == 0x0F
        and state.menu_depth == 0x01
        and state.game_mode in (0x40, 0x90)
    )


class _InventoryItemTask(PulseTask):
    """Open one inventory item's card through the X menu and confirm it.

    Drives: ``X`` (open 5-icon wheel) -> Center icon (``0x005D == 0``:
    Discovery / Item / Journal) -> ``Item`` (row 1) -> 5-per-page paginated
    item list (``0xE233`` exact 0-based inventory slot) -> item card (Thumbs Up).
    Subclasses say what the confirmed card must have changed.
    """

    #: The town wheel; at sea the port index is 255.
    at_sea = False
    #: Frames without any menu layer before it counts as closed.
    home_frames = 20

    def __init__(self, item_id: int, *, max_frames: int, name: str) -> None:
        self.item_id = item_id
        self.max_frames = max_frames
        self.name = name

    def _applied(self, state: UwnhState) -> bool:
        raise NotImplementedError

    def reset(self, world: WorldState) -> None:
        state = read_state(world.ram)
        self._reset_base("open_x")
        self._home_stable = 0
        self._list_ready = 0
        self._items_before = state.items
        self._target_slot = state.items.index(self.item_id) if self.item_id in state.items else None
        if self._target_slot is None:
            self._error = f"item {self.item_id} not in inventory {state.items}"

    def _is_x_wheel(self, state: UwnhState) -> bool:
        return (
            (state.port_rom_index == 255) == self.at_sea
            and state.menu_indicator == 0x0F
            and state.menu_depth == 0x01
            and state.game_mode in (0x40, 0x90)
        )

    @staticmethod
    def _is_center_submenu(state: UwnhState) -> bool:
        return state.menu_indicator == 0x50 and state.menu_depth == 0x40 and state.port_id == 0x03

    @staticmethod
    def _is_item_list(state: UwnhState) -> bool:
        return state.menu_indicator == 0x50 and state.menu_depth == 0x20

    def _is_home(self, state: UwnhState) -> bool:
        return is_controllable_town(state)

    def step(self, world: WorldState) -> TaskResult:
        state = read_state(world.ram)
        early = self._begin_step(state)
        if early is not None:
            return early
        assert self._target_slot is not None

        if self._phase == "open_x":
            if self._is_center_submenu(state):
                self._enter_phase("center_menu")
                return self._run(IDLE, "center menu open")
            if self._is_item_list(state):
                self._enter_phase("item_list")
                return self._run(IDLE, "item list open")
            if self._is_x_wheel(state):
                cur = state.sea_wheel_cursor or 0
                if cur == 0:
                    self._enter_phase("center_menu")
                    return self._pulse(PRESS_A, "select Center (Discovery/Item/Journal)", settle=48)
                steer = {1: PRESS_DOWN, 2: PRESS_LEFT, 3: PRESS_UP, 4: PRESS_RIGHT}.get(cur, PRESS_LEFT)
                return self._pulse(steer, f"center wheel from {cur}", settle=18)
            return self._pulse(PRESS_X, "open X menu", settle=42)

        if self._phase == "center_menu":
            if self._is_item_list(state):
                self._enter_phase("item_list")
                return self._run(IDLE, "item list open")
            if self._is_center_submenu(state):
                cur_pos = state.menu_cursor_pos or 0
                if cur_pos != 1:
                    btn = PRESS_DOWN if cur_pos < 1 else PRESS_UP
                    return self._pulse(btn, f"move to Item ({cur_pos}->1)", settle=16)
                self._enter_phase("item_list")
                return self._pulse(PRESS_A, "open Item list", settle=48)
            return self._run(IDLE, "wait center menu")

        if self._phase == "item_list":
            if not self._is_item_list(state):
                self._list_ready = 0
                return self._run(IDLE, "wait item list")
            self._list_ready += 1
            if self._list_ready < 12:
                return self._run(IDLE, "settle item list")
            cur_slot = state.menu_cursor_slot or 0
            cur_page, cur_row = divmod(cur_slot, 5)
            tgt_page, tgt_row = divmod(self._target_slot, 5)
            if cur_page != tgt_page:
                btn = PRESS_RIGHT if cur_page < tgt_page else PRESS_LEFT
                return self._pulse(btn, f"item page {cur_page}->{tgt_page}", settle=22)
            if cur_row != tgt_row:
                btn = PRESS_DOWN if cur_row < tgt_row else PRESS_UP
                return self._pulse(btn, f"item row {cur_row}->{tgt_row}", settle=16)
            self._enter_phase("item_card")
            return self._pulse(PRESS_A, f"open item card slot={self._target_slot}", settle=95)

        if self._phase == "item_card":
            if self._applied(state):
                self._enter_phase("close")
                return self._run(IDLE, "item card confirmed")
            if self._is_item_list(state) and self._phase_frames > 30:
                return self._fail(f"item {self.item_id} card had no effect")
            return self._pulse(PRESS_A, "confirm on item card", settle=55)

        # Phase: close back to the town or the open sea
        if self._is_home(state):
            self._home_stable += 1
            return self._ok("done") if self._home_stable >= self.home_frames else self._run(IDLE, "verify menu closed")
        self._home_stable = 0
        if self._is_item_list(state) or self._is_center_submenu(state) or self._is_x_wheel(state):
            return self._pulse(PRESS_B, "close X menu layer", settle=36)
        return self._pulse(PRESS_A, "dismiss item dialog", settle=36)


class EquipItemTask(_InventoryItemTask):
    """Equip or unequip an item in town, checked on its live bit (``0xCFE6 + id*0x17``, bit ``0x10``).

    Succeeds at once when the item is already in the requested state.
    """

    def __init__(self, *, item_id: int, unequip: bool = False, max_frames: int = 2400) -> None:
        super().__init__(item_id, max_frames=max_frames, name=f"xmenu_{'unequip' if unequip else 'equip'}(id={item_id})")
        self.unequip = unequip

    def can_start(self, world: WorldState) -> bool:
        state = read_state(world.ram)
        return is_controllable_town(state) or detect_screen(state) == Screen.PORT_MENU

    def _applied(self, state: UwnhState) -> bool:
        return (self.item_id in state.equipped_items) != self.unequip

    def reset(self, world: WorldState) -> None:
        super().reset(world)
        self._already_done = self._target_slot is not None and self._applied(read_state(world.ram))

    def step(self, world: WorldState) -> TaskResult:
        return self._ok("already in target equip state") if self._already_done else super().step(world)


class UseItemTask(_InventoryItemTask):
    """Use up one consumable at sea, e.g. a Balm in a storm."""

    at_sea = True
    home_frames = 45  # the layers blink at sea

    def __init__(self, item_id: int, *, max_frames: int = 2400) -> None:
        super().__init__(item_id, max_frames=max_frames, name=f"xmenu_use(id={item_id})")

    def can_start(self, world: WorldState) -> bool:
        return self.item_id in read_state(world.ram).items

    def _applied(self, state: UwnhState) -> bool:
        return state.items.count(self.item_id) < self._items_before.count(self.item_id)

    def _is_home(self, state: UwnhState) -> bool:
        return not (self._is_item_list(state) or self._is_center_submenu(state) or self._is_x_wheel(state))


class AssignCrewDutyTask(PulseTask):
    """Set flagship Navigation/Lookout/Combat % via X-menu -> Navigator -> Assign Crew.

    Verified WRAM bytes: ``0xA621`` = Lookout %, ``0xA622`` = Navigation %
    (Combat % = ``100 - nav_pct - lookout_pct``). Default ``(0, 0)`` allocates
    100% of crew to Combat before mandatory naval battles.
    """

    def __init__(self, *, nav_pct: int = 0, lookout_pct: int = 0, max_frames: int = 2400) -> None:
        if not (0 <= nav_pct <= 100 and 0 <= lookout_pct <= 100 and nav_pct + lookout_pct <= 100):
            raise ValueError(f"Invalid crew duty split: nav={nav_pct}, lookout={lookout_pct}")
        self.nav_pct = nav_pct
        self.lookout_pct = lookout_pct
        self.max_frames = max_frames
        self.name = f"assign_crew_duty(nav={nav_pct},look={lookout_pct})"

    def reset(self, world: WorldState) -> None:
        del world
        self._reset_base("open_x")
        self._prompt_stage = 0
        self._driver = None
        self._focused_nav = False
        self._ship_selected = False
        self._town_stable = 0

    def can_start(self, world: WorldState) -> bool:
        return is_controllable_town(read_state(world.ram))

    def step(self, world: WorldState) -> TaskResult:
        ram = world.ram
        state = read_state(ram)
        early = self._begin_step(state)
        if early is not None:
            return early

        slot = state.fleet[0].slot if state.fleet else 0
        duty_base = 0xA621 + slot * 0x1E
        cur_look, cur_nav = int(ram[duty_base]), int(ram[duty_base + 1])
        if self._phase == "open_x" and (cur_look, cur_nav) == (self.lookout_pct, self.nav_pct):
            return self._ok("already set")

        if self._phase == "open_x":
            if _is_town_x_wheel(state):
                self._phase = "select_nav"
                return self._run(IDLE, "wheel open")
            return self._pulse(PRESS_X, "open X menu", settle=32)

        if self._phase == "select_nav":
            if state.menu_indicator == 0x50 and state.menu_depth == 0x40 and state.port_id == 0x03:
                self._phase = "nav_menu"
                return self._run(IDLE, "nav submenu")
            if not self._focused_nav:
                self._focused_nav = True
                return self._pulse(PRESS_LEFT, "focus Navigator icon", settle=24)
            return self._pulse(PRESS_A, "open Navigator menu", settle=48)

        if self._phase == "nav_menu":
            if state.port_id == 0x64:
                self._phase = "select_ship"
                return self._run(IDLE, "ship list")
            if (state.menu_cursor_slot or 0) != 1:
                return self._pulse(PRESS_DOWN, "select Assign Crew", settle=24)
            return self._pulse(PRESS_A, "enter Assign Crew", settle=50)

        txt = read_prompt_text(ram)
        is_pct_prompt = detect_screen(state) == Screen.QUANTITY_PROMPT or (
            state.menu_indicator == 0x10 and state.menu_depth == 0x03 and state.port_id == 0x00 and txt.isdigit() and len(txt) >= 2
        )

        if self._phase == "select_ship":
            if is_pct_prompt:
                self._phase = "prompts"
                return self._run(IDLE, "prompt open")
            if not self._ship_selected:
                self._ship_selected = True
                return self._pulse(PRESS_A, "select flagship", settle=60)
            return self._run(IDLE, "wait nav prompt")

        if self._phase == "prompts":
            if (cur_look, cur_nav) == (self.lookout_pct, self.nav_pct) and self._prompt_stage >= 2:
                self._phase = "confirm"
                return self._run(IDLE, "confirm ok")
            if self._driver is not None or is_pct_prompt:
                if self._driver is None:
                    val = self.nav_pct if self._prompt_stage == 0 else self.lookout_pct
                    self._driver = PromptInputDriver(f"{val:0{len(txt)}d}")
                act, reason = self._driver.step(txt)
                if self._driver.confirmed:
                    self._driver = None
                    self._prompt_stage += 1
                    return self._pulse(PRESS_A, f"confirm prompt #{self._prompt_stage}", settle=48)
                return self._run(act, reason)
            if self._prompt_stage >= 2 and not is_pct_prompt:
                return self._pulse(PRESS_A, "confirm duty summary", settle=32)
            return self._run(IDLE, "wait next prompt")

        if self._phase == "confirm":
            if state.port_id == 0x26 and state.menu_indicator in (0x0F, 0x10) and state.menu_depth == 0x01:
                self._phase = "close"
                return self._pulse(PRESS_A, "accept Is this OK?", settle=40)
            if state.port_id == 0x64:
                self._phase = "close"
                return self._run(IDLE, "returned to ship list")
            return self._pulse(PRESS_A, "advance confirm", settle=32)

        # Phase: close cleanly until true controllable town (either mi=0x57 md=0 or is_controllable_town closed).
        if (cur_look, cur_nav) == (self.lookout_pct, self.nav_pct) and (
            (state.game_mode == 0x40 and state.menu_indicator == 0x57 and (state.menu_depth or 0) == 0)
            or (
                is_controllable_town(state)
                and state.menu_indicator in (0x10, 0x57)
                and state.menu_depth in (0x03, 0x04)
                and not _is_town_x_wheel(state)
            )
        ):
            self._town_stable += 1
            if self._town_stable >= 4:
                return self._ok(f"done ({cur_nav}% nav, {cur_look}% look)")
            return self._run(IDLE, "verify town")
        self._town_stable = 0
        if state.game_mode in (0x08, 0x90, 0xA8, 0xE8) and state.menu_indicator in (0x09, 0x0B, 0x0D):
            return self._pulse(PRESS_A, "clear duty dialog", settle=32)
        return self._pulse(PRESS_B, "close menu layer", settle=34)


class AppointFlagshipTask(PulseTask):
    """Appoint the protagonist as Captain of ``ship_slot`` via X-menu -> Mates -> Appoint.

    Used after buying a new flagship (e.g. slot 1) so the old ship in slot 0 can
    be sold at the Shipyard cleanly.
    """

    def __init__(self, *, ship_slot: int = 1, max_frames: int = 2400) -> None:
        self.ship_slot = ship_slot
        self.max_frames = max_frames
        self.name = f"appoint_flagship(slot={ship_slot})"

    def can_start(self, world: WorldState) -> bool:
        return is_controllable_town(read_state(world.ram))

    def reset(self, world: WorldState) -> None:
        del world
        self._reset_base("open_x")
        self._appointed = False
        self._town_stable = 0

    def step(self, world: WorldState) -> TaskResult:
        state = read_state(world.ram)
        early = self._begin_step(state)
        if early is not None:
            return early

        if self._phase == "open_x":
            if state.menu_indicator == 0x50 and state.menu_depth == 0x40 and state.port_id == 0x03:
                self._enter_phase("mates_menu")
                return self._run(IDLE, "mates menu open")
            if _is_town_x_wheel(state):
                cur = state.sea_wheel_cursor or 0
                if cur == 2:
                    self._enter_phase("mates_menu")
                    return self._pulse(PRESS_A, "open Mates submenu", settle=54)
                steer = {0: PRESS_RIGHT, 1: PRESS_DOWN, 3: PRESS_UP, 4: PRESS_RIGHT}.get(cur, PRESS_RIGHT)
                return self._pulse(steer, f"focus Mates icon from {cur}", settle=20)
            return self._pulse(PRESS_X, "open X menu", settle=40)

        if self._phase == "mates_menu":
            if state.port_id == 0x64 and state.menu_indicator in (0x0F, 0x50):
                self._enter_phase("pick_ship")
                return self._run(IDLE, "appoint ship list open")
            if state.menu_indicator == 0x50 and state.menu_depth == 0x40 and state.port_id == 0x03:
                cur_pos = state.menu_cursor_pos or 0
                if cur_pos != 2:
                    btn = PRESS_DOWN if cur_pos < 2 else PRESS_UP
                    return self._pulse(btn, f"move to Appoint ({cur_pos}->2)", settle=18)
                self._enter_phase("pick_ship")
                return self._pulse(PRESS_A, "open Appoint list", settle=75)
            return self._run(IDLE, "wait mates menu")

        if self._phase == "pick_ship":
            if state.menu_indicator == 0x50 and state.menu_depth == 0x00 and state.port_id == 0xBF:
                self._enter_phase("pick_captain")
                return self._run(IDLE, "mate list open")
            if state.port_id == 0x64 and state.menu_indicator in (0x0F, 0x50):
                target_row = self.ship_slot + 1
                cur_slot = state.menu_cursor_slot or 0
                if cur_slot != target_row:
                    btn = PRESS_DOWN if cur_slot < target_row else PRESS_UP
                    return self._pulse(btn, f"select ship slot {self.ship_slot} ({cur_slot}->{target_row})", settle=18)
                self._enter_phase("pick_captain")
                return self._pulse(PRESS_A, f"open captain list for slot {self.ship_slot}", settle=70)
            return self._run(IDLE, "wait appoint ship list")

        if self._phase == "pick_captain":
            if self._appointed:
                self._enter_phase("close")
                return self._run(IDLE, "captain appointed")
            if state.menu_indicator == 0x50 and state.menu_depth == 0x00 and state.port_id == 0xBF:
                cur_pos = state.menu_cursor_pos or 0
                if cur_pos != 0:
                    return self._pulse(PRESS_UP, "move to protagonist (row 0)", settle=18)
                self._appointed = True
                return self._pulse(PRESS_A, "appoint protagonist as Captain", settle=65)
            return self._run(IDLE, "wait captain list")

        # Close all X-menu layers back to controllable town.
        if is_controllable_town(state) and not _is_town_x_wheel(state):
            self._town_stable += 1
            if self._town_stable >= 4:
                return self._ok(f"appointed flagship slot {self.ship_slot}")
            return self._run(IDLE, "verify town")
        self._town_stable = 0
        return self._pulse(PRESS_B, "close appoint menu layer", settle=36)
