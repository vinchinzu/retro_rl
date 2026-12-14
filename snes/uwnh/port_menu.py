"""PortMenuTask - Automated port menu actions.

Data-driven facility automation: each facility is described by a
BranchAnchor (RAM signature that identifies a specific prompt) and
optional ActionRoutes (named button sequences). Adding a new facility
or port requires adding a dict entry, not 50 lines of code.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from retro_harness.controls import (
    SNES_A,
    SNES_B,
    SNES_DOWN,
    SNES_LEFT,
    SNES_RIGHT,
    SNES_SELECT,
    SNES_UP,
    SNES_X,
)
from retro_harness.protocol import (
    ActionResult,
    TaskResult as ProtocolTaskResult,
    TaskStatus,
    WorldState,
)
from .nav_primitives import IDLE, PRESS_A, PRESS_B, make_action
from .save_state_tools import SaveStateArchive, count_changed_bytes
from .static_menu import run_static_menu_selection
from .task_routes import load_recorded_task, replay_recorded_task
from .uwnh_state import UwnhState, read_state
from .uwnh_screens import Screen, detect_screen, is_controllable_town
from .city_nav import NavigationResult

from .replay_engine import (
    ActionStep,
    BranchAnchor,
    ActionRoute,
    TaskResult,
    SEVILLE_MARKET_DESK,
    SEVILLE_PRICE_LIST,
    SEVILLE_FISH_QUANTITY,
    LISBON_HARBOR_SUPPLY,
    LISBON_BAR_HIRE,
    LISBON_INN_CHECKOUT,
    LISBON_INN_SAVE,
    bank_dialogue_anchor,
    shipyard_dialogue_anchor,
    ROUTE_SEVILLE_DESK_TO_PRICE_LIST,
    ROUTE_SEVILLE_PRICE_LIST_TO_FISH_QTY,
    ROUTE_LISBON_HARBOR_DEFAULT_BUY,
    ROUTE_LISBON_BAR_HIRE_10,
    ROUTE_LISBON_INN_REST,
    ROUTE_LISBON_INN_SAVE,
    ROUTE_OPEN_SYSTEM_MENU,
    ROUTE_CONFIRM_SYSTEM_SAVE,
    ROUTE_BANK_DIALOGUE_TO_PROMPT,
    ROUTE_SHIPYARD_DIALOGUE_TO_PROMPT,
    BankOption,
    ShipyardOption,
)

if TYPE_CHECKING:
    from retro_harness.env import RetroEnv


# -----------------------------------------------------------------------------
# Facility gate -- maps Screen to the hint shown when no anchor matches
# -----------------------------------------------------------------------------

_FACILITY_HINTS: dict[Screen, str] = {
    Screen.MARKET_MENU: (
        "No recorded city route to Market from this state. "
        "Record a market entry anchor with ./scripts/record.sh "
        "and retry from that state."
    ),
    Screen.HARBOR_MENU: (
        "No recorded city route to Harbor from this state. "
        "Record a harbor entry anchor with ./scripts/record.sh "
        "and retry from that state."
    ),
    Screen.BAR_MENU: (
        "Bar routes are not recorded yet. Capture a bar entry anchor "
        "and a hire-sailors sequence with scripts/record.sh and "
        "scripts/record_menu_sequence.py."
    ),
    Screen.INN_MENU: (
        "Inn routes are not recorded yet. Capture Inn_Lisbon_Menu and "
        "record rest/save sequences first."
    ),
    Screen.GUILD_MENU: (
        "No recorded city route to Guild from this state. "
        "Start from Guild_Lisbon_Menu or record a guild entry anchor."
    ),
    Screen.BANK_MENU: (
        "No recorded city route to Bank from this state. "
        "Start from Bank_Lisbon_Menu or record a bank entry anchor."
    ),
    Screen.SHIPYARD_MENU: (
        "No recorded city route to Shipyard from this state. "
        "Start from Shipyard_Lisbon_Menu or record a shipyard entry anchor."
    ),
}

# Screens that count as "already there" for each facility.
_FACILITY_OK_SCREENS: dict[Screen, frozenset[Screen]] = {
    Screen.MARKET_MENU: frozenset({Screen.MARKET_MENU, Screen.QUANTITY_PROMPT}),
    Screen.HARBOR_MENU: frozenset({Screen.HARBOR_MENU}),
    Screen.BAR_MENU: frozenset({Screen.BAR_MENU}),
    Screen.INN_MENU: frozenset({Screen.INN_MENU}),
    Screen.GUILD_MENU: frozenset({Screen.GUILD_MENU}),
    Screen.BANK_MENU: frozenset({Screen.BANK_MENU}),
    Screen.SHIPYARD_MENU: frozenset({Screen.SHIPYARD_MENU}),
}


# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------

SEVILLE_FISH_GOOD_ID = 0
SEVILLE_RECORDED_SELL_GOOD_ID = 0


# -----------------------------------------------------------------------------
# PortMenuTask
# -----------------------------------------------------------------------------

class PortMenuTask:
    """Navigate port menus to perform actions.

    High-level tasks delegate to anchors and routes defined above.
    """

    def __init__(self, env: "RetroEnv") -> None:
        self.env = env
        self.action_space_size = env.action_space.shape[0]
        self._initial_gold: int | None = None
        self._initial_supplies: dict[str, int] | None = None

    # -- low-level helpers --------------------------------------------------

    def _make_action(self, button: int | None = None) -> list[int]:
        action = [0] * self.action_space_size
        if button is not None and 0 <= button < self.action_space_size:
            action[button] = 1
        return action

    def _step_frames(self, button: int | None, frames: int) -> UwnhState:
        action = self._make_action(button)
        for _ in range(frames):
            _obs, _reward, terminated, truncated, _info = self.env.step(action)
            if terminated or truncated:
                break
        return read_state(self.env.get_ram())

    def _run_route(self, route: ActionRoute) -> UwnhState:
        state = read_state(self.env.get_ram())
        for button, frames in route.steps:
            state = self._step_frames(button, frames)
        return state

    def _run_sequence(self, sequence: tuple[ActionStep, ...]) -> UwnhState:
        state = read_state(self.env.get_ram())
        for button, frames in sequence:
            state = self._step_frames(button, frames)
        return state

    def _replay_task(self, action_name: str) -> UwnhState:
        task = load_recorded_task(action_name)
        replay_recorded_task(self.env, task)
        return self._state()

    def _state(self) -> UwnhState:
        return read_state(self.env.get_ram())

    def _screen(self) -> Screen:
        return detect_screen(self._state())

    def _snapshot_block(self, tag: str) -> bytes:
        return SaveStateArchive.from_bytes(self.env.em.get_state()).require_block(tag)

    def _record_baseline(self) -> None:
        state = read_state(self.env.get_ram())
        self._initial_gold = state.gold or 0
        self._initial_supplies = {
            "food": state.supplies_food or 0,
        }

    def _calculate_deltas(self) -> tuple[int, dict[str, int] | None]:
        state = read_state(self.env.get_ram())
        gold_delta = (state.gold or 0) - (self._initial_gold or 0)
        supplies_delta = None
        if self._initial_supplies:
            supplies_delta = {}
            if state.supplies_food is not None:
                supplies_delta["food"] = state.supplies_food - (self._initial_supplies.get("food") or 0)
        return gold_delta, supplies_delta

    # -- generic facility gate ----------------------------------------------

    def _go_to_facility(
        self,
        target: Screen,
        extra_ok: callable | None = None,
    ) -> NavigationResult:
        """Check that we're already at the target facility.

        Args:
            target: The Screen enum for the desired facility.
            extra_ok: Optional callable(UwnhState) -> bool for additional
                matching beyond screen detection (e.g. bar hire prompt).
        """
        screen = self._screen()
        ok_screens = _FACILITY_OK_SCREENS.get(target, frozenset({target}))
        if screen in ok_screens:
            return NavigationResult(
                success=True, screen=screen,
                message=f"Already in a {target.value} branch", steps_taken=0,
            )
        if extra_ok is not None and extra_ok(self._state()):
            return NavigationResult(
                success=True, screen=screen,
                message=f"Already in a {target.value} branch", steps_taken=0,
            )
        hint = _FACILITY_HINTS.get(target, f"Cannot reach {target.value} from the current state.")
        return NavigationResult(
            success=False, screen=screen, message=hint, steps_taken=0,
        )

    def go_to_market(self, max_attempts: int = 3) -> NavigationResult:
        del max_attempts
        return self._go_to_facility(Screen.MARKET_MENU)

    def go_to_harbor(self, max_attempts: int = 3) -> NavigationResult:
        del max_attempts
        return self._go_to_facility(Screen.HARBOR_MENU)

    def go_to_bar(self, max_attempts: int = 3) -> NavigationResult:
        del max_attempts
        return self._go_to_facility(
            Screen.BAR_MENU,
            extra_ok=LISBON_BAR_HIRE.matches,
        )

    def go_to_inn(self, max_attempts: int = 3) -> NavigationResult:
        del max_attempts
        return self._go_to_facility(Screen.INN_MENU)

    def go_to_guild(self, max_attempts: int = 3) -> NavigationResult:
        del max_attempts
        return self._go_to_facility(Screen.GUILD_MENU)

    def go_to_bank(self, max_attempts: int = 3) -> NavigationResult:
        del max_attempts
        return self._go_to_facility(Screen.BANK_MENU)

    def go_to_shipyard(self, max_attempts: int = 3) -> NavigationResult:
        del max_attempts
        return self._go_to_facility(Screen.SHIPYARD_MENU)

    # -- static-choice menu helpers -----------------------------------------

    def _select_static_menu_option(
        self,
        expected_screen: Screen,
        option_index: int,
        menu_name: str,
    ) -> TaskResult:
        state = self._state()
        if self._screen() != expected_screen:
            return TaskResult(
                success=False,
                message=f"Start from a {menu_name} menu anchor to select an option.",
                final_state=state,
            )
        if option_index < 0:
            return TaskResult(
                success=False,
                message=f"{menu_name} option_index must be >= 0.",
                final_state=state,
            )
        run_static_menu_selection(self.env, option_index)
        return TaskResult(
            success=True,
            message=f"Selected {menu_name} option_index={option_index}",
            final_state=self._state(),
        )

    def choose_bank_option(self, option_index: int) -> TaskResult:
        return self._select_static_menu_option(Screen.BANK_MENU, option_index, "bank")

    def choose_shipyard_option(self, option_index: int) -> TaskResult:
        return self._select_static_menu_option(Screen.SHIPYARD_MENU, option_index, "shipyard")

    # -- bank / shipyard prompt openers -------------------------------------

    def _open_bank_prompt(self, option: BankOption, dialogue_port_id: int) -> TaskResult:
        state = self._state()
        if self._screen() == Screen.BANK_MENU:
            branch = self.choose_bank_option(int(option))
            if not branch.success:
                return branch
            state = branch.final_state or self._state()

        anchor = bank_dialogue_anchor(dialogue_port_id)
        if detect_screen(state) == Screen.DIALOGUE or anchor.matches(state):
            state = self._run_route(ROUTE_BANK_DIALOGUE_TO_PROMPT)

        if detect_screen(state) == Screen.QUANTITY_PROMPT:
            return TaskResult(
                success=True,
                message=f"Opened bank {option.name.lower()} prompt",
                final_state=state,
            )
        return TaskResult(
            success=False,
            message=(
                f"Could not reach the bank {option.name.lower()} prompt from the current state. "
                "Start from Bank_Lisbon_Menu or the matching bank dialogue anchor."
            ),
            final_state=state,
        )

    def _open_shipyard_prompt(
        self,
        option: ShipyardOption,
        dialogue_port_id: int | None = None,
    ) -> TaskResult:
        state = self._state()
        if self._screen() == Screen.SHIPYARD_MENU:
            branch = self.choose_shipyard_option(int(option))
            if not branch.success:
                return branch
            state = branch.final_state or self._state()

        anchor = shipyard_dialogue_anchor(dialogue_port_id) if dialogue_port_id is not None else None
        if detect_screen(state) == Screen.DIALOGUE:
            state = self._run_route(ROUTE_SHIPYARD_DIALOGUE_TO_PROMPT)
        elif anchor is not None and anchor.matches(state):
            state = self._run_route(ROUTE_SHIPYARD_DIALOGUE_TO_PROMPT)

        if detect_screen(state) == Screen.SUBMENU:
            return TaskResult(
                success=True,
                message=f"Opened shipyard {option.name.lower()} branch",
                final_state=state,
            )
        return TaskResult(
            success=False,
            message=(
                f"Could not reach the shipyard {option.name.lower()} branch from the current state. "
                "Start from Shipyard_Lisbon_Menu or the matching shipyard dialogue anchor."
            ),
            final_state=state,
        )

    def open_bank_deposit_prompt(self) -> TaskResult:
        return self._open_bank_prompt(BankOption.DEPOSIT, dialogue_port_id=0x2C)

    def open_bank_borrow_prompt(self) -> TaskResult:
        return self._open_bank_prompt(BankOption.BORROW, dialogue_port_id=0x2A)

    def open_shipyard_new_ship_prompt(self) -> TaskResult:
        return self._open_shipyard_prompt(ShipyardOption.NEW_SHIP, dialogue_port_id=0x20)

    def open_shipyard_used_ship_prompt(self) -> TaskResult:
        return self._open_shipyard_prompt(ShipyardOption.USED_SHIP)

    def open_shipyard_repair_prompt(self) -> TaskResult:
        return self._open_shipyard_prompt(ShipyardOption.REPAIR)

    def open_shipyard_remodel_prompt(self) -> TaskResult:
        return self._open_shipyard_prompt(ShipyardOption.REMODEL)

    # -- quantity input -----------------------------------------------------

    def _set_quantity_and_confirm(self, quantity: int) -> TaskResult | None:
        if quantity <= 0:
            return TaskResult(
                success=False,
                message=f"Quantity must be positive, got {quantity}",
                final_state=self._state(),
            )

        state = self._state()
        current = state.quantity_value
        if current is None:
            return TaskResult(
                success=False,
                message="Current quantity_value is unknown.",
                final_state=state,
            )

        for _ in range(16):
            if current == quantity:
                self._run_sequence(((SNES_A, 10), (None, 60)))
                return None

            button = SNES_UP if current < quantity else SNES_DOWN
            next_value = current
            for hold_frames in (3, 8):
                state = self._step_frames(button, hold_frames)
                next_value = state.quantity_value
                if next_value == current:
                    for _ in range(24):
                        state = self._step_frames(None, 1)
                        next_value = state.quantity_value
                        if next_value != current:
                            break
                if next_value != current:
                    break
            if next_value == current:
                return TaskResult(
                    success=False,
                    message=(
                        f"Quantity prompt stopped changing at {current}; "
                        f"requested {quantity}."
                    ),
                    final_state=state,
                )
            current = next_value

        return TaskResult(
            success=False,
            message=f"Timed out adjusting quantity to {quantity}",
            final_state=self._state(),
        )

    # -- market buy/sell (Seville branch) -----------------------------------

    def _navigate_to_seville_fish_quantity(self, good_id: int) -> TaskResult | None:
        """Walk through Seville market anchors to reach the fish quantity prompt."""
        state = self._state()
        if SEVILLE_FISH_QUANTITY.matches(state):
            return None

        if good_id != SEVILLE_FISH_GOOD_ID:
            return TaskResult(
                success=False,
                message=(
                    f"Only Seville fish route good_id={SEVILLE_FISH_GOOD_ID} "
                    "is validated. Record another commodity route first."
                ),
                final_state=state,
            )

        if SEVILLE_MARKET_DESK.matches(state):
            state = self._run_route(ROUTE_SEVILLE_DESK_TO_PRICE_LIST)

        if SEVILLE_PRICE_LIST.matches(state):
            if state.gold != 36:
                return TaskResult(
                    success=False,
                    message=(
                        "The recorded Seville price-list route is only validated "
                        "on the low-gold branch with gold=36. Start from "
                        "Market_Seville_FishQuantity or record a dedicated "
                        "high-gold price-list route."
                    ),
                    final_state=state,
                )
            state = self._run_route(ROUTE_SEVILLE_PRICE_LIST_TO_FISH_QTY)

        if SEVILLE_FISH_QUANTITY.matches(state):
            return None

        return TaskResult(
            success=False,
            message=(
                "Could not reach the Seville fish quantity prompt from the "
                "current market state. Start from Market_Seville_Desk, "
                "Market_Seville_PriceList, or Market_Seville_FishQuantity."
            ),
            final_state=state,
        )

    def _navigate_to_seville_sell_quantity(self, good_id: int) -> TaskResult | None:
        """Walk through Seville market anchors to reach the sell quantity prompt."""
        state = self._state()
        if SEVILLE_FISH_QUANTITY.matches(state):
            return None

        if good_id != SEVILLE_RECORDED_SELL_GOOD_ID:
            return TaskResult(
                success=False,
                message=(
                    f"Only the recorded Seville sell route good_id="
                    f"{SEVILLE_RECORDED_SELL_GOOD_ID} is validated. "
                    "Record another sell route first with "
                    "`uv run python scripts/record_menu_sequence.py --action "
                    "sell_goods --state Market_Seville_PriceList`."
                ),
                final_state=state,
            )

        if SEVILLE_MARKET_DESK.matches(state):
            state = self._run_route(ROUTE_SEVILLE_DESK_TO_PRICE_LIST)

        if SEVILLE_PRICE_LIST.matches(state):
            state = self._replay_task("sell_goods")

        if SEVILLE_FISH_QUANTITY.matches(state):
            return None

        return TaskResult(
            success=False,
            message=(
                "Could not reach the recorded Seville sell quantity prompt from "
                "the current state. Start from Market_Seville_Desk, "
                "Market_Seville_PriceList, or Market_Seville_SellQuantity. "
                "If you need a different sell route, capture it with "
                "`uv run python scripts/record_menu_sequence.py --action "
                "sell_goods --state Market_Seville_PriceList`."
            ),
            final_state=state,
        )

    def buy_goods(self, good_id: int, quantity: int) -> TaskResult:
        """Buy goods in the validated Seville market branch."""
        self._record_baseline()
        setup_error = self._navigate_to_seville_fish_quantity(good_id)
        if setup_error is not None:
            return setup_error
        quantity_error = self._set_quantity_and_confirm(quantity)
        if quantity_error is not None:
            return quantity_error
        gold_delta, supplies_delta = self._calculate_deltas()
        return TaskResult(
            success=True,
            message=f"Bought {quantity} lot(s) of Seville Fish (good_id={good_id})",
            gold_delta=gold_delta,
            supplies_delta=supplies_delta,
            final_state=self._state(),
        )

    def sell_goods(self, good_id: int, quantity: int) -> TaskResult:
        """Sell goods through the recorded Seville market sell route."""
        self._record_baseline()
        if quantity != 1:
            return TaskResult(
                success=False,
                message=(
                    "Only quantity=1 is validated for the recorded Seville sell "
                    "route. Capture additional sell confirmations for larger "
                    "quantities before widening this API."
                ),
                final_state=self._state(),
            )
        setup_error = self._navigate_to_seville_sell_quantity(good_id)
        if setup_error is not None:
            return setup_error
        quantity_error = self._set_quantity_and_confirm(quantity)
        if quantity_error is not None:
            return quantity_error
        gold_delta, supplies_delta = self._calculate_deltas()
        return TaskResult(
            success=True,
            message=(
                f"Sold {quantity} lot(s) through the recorded Seville sell route "
                f"(good_id={good_id})"
            ),
            gold_delta=gold_delta,
            supplies_delta=supplies_delta,
            final_state=self._state(),
        )

    # -- harbor supply ------------------------------------------------------

    def buy_supplies(self, food: int = 0, water: int = 0,
                     lumber: int = 0, shot: int = 0) -> TaskResult:
        """Buy the validated default Lisbon harbor food/water bundle."""
        state = self._state()
        if not LISBON_HARBOR_SUPPLY.matches(state):
            return TaskResult(
                success=False,
                message=(
                    "Start from Harbor_Lisbon_Supply to use the validated "
                    "default supply purchase route."
                ),
                final_state=state,
            )
        if (food, water, lumber, shot) != (30, 30, 0, 0):
            return TaskResult(
                success=False,
                message=(
                    "Only the default Harbor_Lisbon_Supply purchase of "
                    "food=30, water=30, lumber=0, shot=0 is validated. "
                    "Record a custom harbor sequence first."
                ),
                final_state=state,
            )
        self._run_route(ROUTE_LISBON_HARBOR_DEFAULT_BUY)
        return TaskResult(
            success=True,
            message="Bought the default Lisbon harbor food/water bundle",
            final_state=self._state(),
        )

    def repair_ship(self) -> TaskResult:
        """Ship repair is blocked until a repair route is recorded."""
        return TaskResult(
            success=False,
            message=(
                "Repair route is not recorded yet. Capture a harbor repair "
                "sequence from a harbor menu anchor."
            ),
            final_state=self._state(),
        )

    # -- bar ----------------------------------------------------------------

    def hire_sailors(self, count: int) -> TaskResult:
        """Hire the validated default 10-sailor bundle from Bar_Lisbon_Hire."""
        self._record_baseline()
        state = self._state()
        if not LISBON_BAR_HIRE.matches(state):
            return TaskResult(
                success=False,
                message="Start from Bar_Lisbon_Hire to use the validated hire route.",
                final_state=state,
            )
        if count != 10:
            return TaskResult(
                success=False,
                message=(
                    "Only count=10 is validated from Bar_Lisbon_Hire. "
                    "Record a custom hire quantity route first."
                ),
                final_state=state,
            )
        self._run_route(ROUTE_LISBON_BAR_HIRE_10)
        gold_delta, _ = self._calculate_deltas()
        return TaskResult(
            success=True,
            message="Hired the validated 10-sailor Lisbon bar bundle",
            gold_delta=gold_delta,
            final_state=self._state(),
        )

    # -- inn ----------------------------------------------------------------

    def rest(self) -> TaskResult:
        """Run the validated default inn checkout/rest route."""
        state = self._state()
        if not LISBON_INN_CHECKOUT.matches(state):
            return TaskResult(
                success=False,
                message="Start from Inn_Lisbon_Menu to use the validated rest route.",
                final_state=state,
            )
        self._run_route(ROUTE_LISBON_INN_REST)
        return TaskResult(
            success=True,
            message="Accepted the default 8:00 AM inn checkout and rested",
            final_state=self._state(),
        )

    def save_game(self) -> TaskResult:
        """Commit an in-game save through the verified SELECT system menu."""
        state = self._state()
        screen = self._screen()
        if screen not in {Screen.PORT_OVERVIEW, Screen.WORLD_MAP, Screen.SYSTEM_MENU}:
            if LISBON_INN_SAVE.matches(state):
                return TaskResult(
                    success=False,
                    message=(
                        "Inn_Lisbon_SaveMenu does not commit a verified SRAM save. "
                        "Start from Lisbon_Dock_0600, WorldMap_Near_Lisbon, or an "
                        "already-open SELECT system menu instead."
                    ),
                    final_state=state,
                )
            return TaskResult(
                success=False,
                message=(
                    "Start from Lisbon_Dock_0600, WorldMap_Near_Lisbon, or an "
                    "already-open SELECT system menu to save the game."
                ),
                final_state=state,
            )

        sram_before = self._snapshot_block("SRA")
        if screen != Screen.SYSTEM_MENU:
            opened = self._run_route(ROUTE_OPEN_SYSTEM_MENU)
            if detect_screen(opened) != Screen.SYSTEM_MENU:
                return TaskResult(
                    success=False,
                    message="SELECT did not reach the Save / Load / Options / Port / End game menu.",
                    final_state=opened,
                )

        self._run_route(ROUTE_CONFIRM_SYSTEM_SAVE)
        sram_after = self._snapshot_block("SRA")
        changed = count_changed_bytes(sram_before, sram_after)
        if changed <= 0:
            return TaskResult(
                success=False,
                message=(
                    "Ran the SELECT save flow but did not observe any SRAM changes. "
                    "Capture a new confirmation branch before trusting this route."
                ),
                final_state=self._state(),
            )
        return TaskResult(
            success=True,
            message=(
                f"Saved the game through the SELECT system menu and changed "
                f"{changed} SRAM bytes."
            ),
            sram_changed_bytes=changed,
            final_state=self._state(),
        )


# -----------------------------------------------------------------------------
# X-menu Management Tasks (Task-protocol, Clean closed-loop)
# -----------------------------------------------------------------------------

_PRESS_X = make_action(SNES_X)
_PRESS_UP = make_action(SNES_UP)
_PRESS_DOWN = make_action(SNES_DOWN)
_PRESS_LEFT = make_action(SNES_LEFT)
_PRESS_RIGHT = make_action(SNES_RIGHT)


class EquipItemTask:
    """Clean closed-loop X-menu item equip/unequip task.

    Drives: ``X`` (open 5-icon wheel) -> Center icon (``0x005D == 0``:
    Discovery / Item / Journal) -> ``Item`` (row 1) -> 5-per-page paginated
    item list (``0xE233`` exact 0-based inventory slot) -> Item detail card
    (Thumbs Up confirm) -> verify live equipped bit (``0xCFE6 + id * 0x17``,
    bit ``0x10``) -> close back to controllable town.

    No-op ``SUCCESS`` when the item is already in the requested equipped state.
    """

    def __init__(
        self,
        *,
        item_id: int | None = None,
        slot: int | None = None,
        unequip: bool = False,
        max_frames: int = 2400,
        name: str | None = None,
    ) -> None:
        if item_id is None and slot is None:
            raise ValueError("EquipItemTask requires item_id or slot")
        self.item_id = item_id
        self.slot = slot
        self.unequip = unequip
        self.max_frames = max_frames
        verb = "unequip" if unequip else "equip"
        label = f"id={item_id}" if item_id is not None else f"slot={slot}"
        self.name = name or f"xmenu_{verb}({label})"

        self._frames = 0
        self._phase = "open_x"
        self._phase_frames = 0
        self._cooldown = 0
        self._hold_btn = None
        self._hold_left = 0
        self._target_slot: int | None = None
        self._target_item_id: int | None = None
        self._already_done = False
        self._error: str | None = None
        self._town_stable = 0

    def can_start(self, world: WorldState) -> bool:
        state = read_state(world.ram)
        return is_controllable_town(state) or detect_screen(state) == Screen.PORT_MENU

    def reset(self, world: WorldState) -> None:
        state = read_state(world.ram)
        self._frames = 0
        self._phase = "open_x"
        self._phase_frames = 0
        self._cooldown = 0
        self._hold_btn = None
        self._hold_left = 0
        self._already_done = False
        self._error = None
        self._town_stable = 0

        items = state.items
        if self.item_id is not None:
            if self.item_id not in items:
                self._target_slot = None
                self._target_item_id = None
                self._error = f"item {self.item_id} not in inventory {items}"
                return
            self._target_slot = items.index(self.item_id)
            self._target_item_id = self.item_id
        else:
            assert self.slot is not None
            if not (0 <= self.slot < len(items)):
                self._target_slot = None
                self._target_item_id = None
                self._error = f"slot {self.slot} out of range (len={len(items)})"
                return
            self._target_slot = self.slot
            self._target_item_id = items[self.slot]

        want_equipped = not self.unequip
        if (self._target_item_id in state.equipped_items) == want_equipped:
            self._already_done = True

    def _enter(self, phase: str) -> None:
        self._phase = phase
        self._phase_frames = 0
        self._cooldown = 0
        self._hold_btn = None
        self._hold_left = 0

    def _run(self, action, reason: str) -> ProtocolTaskResult:
        return ProtocolTaskResult(
            status=TaskStatus.RUNNING,
            action=ActionResult(action=action, reason=f"{self.name}: {reason}"),
        )

    def _pulse(self, btn, reason: str, *, hold: int = 5, settle: int = 24) -> ProtocolTaskResult:
        self._hold_btn = btn
        self._hold_left = max(0, hold - 1)
        self._cooldown = settle
        return self._run(btn, reason)

    @staticmethod
    def _is_x_wheel(state: UwnhState) -> bool:
        return (
            state.port_rom_index not in (None, 255)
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

    def step(self, world: WorldState) -> ProtocolTaskResult:
        if self._error is not None:
            return ProtocolTaskResult(status=TaskStatus.FAILURE, reason=f"{self.name}: {self._error}")
        if self._already_done:
            return ProtocolTaskResult(
                status=TaskStatus.SUCCESS,
                action=ActionResult(action=IDLE, reason=f"{self.name}: already in target equip state"),
            )

        state = read_state(world.ram)
        self._frames += 1
        self._phase_frames += 1

        if self._frames > self.max_frames:
            return ProtocolTaskResult(
                status=TaskStatus.FAILURE,
                reason=(
                    f"{self.name}: timeout phase={self._phase} gm={state.game_mode:#04x} "
                    f"mi={state.menu_indicator:#04x} md={state.menu_depth:#04x} "
                    f"pid={state.port_id:#04x} slot={state.menu_cursor_slot}"
                ),
            )

        if self._hold_left > 0 and self._hold_btn is not None:
            self._hold_left -= 1
            return self._run(self._hold_btn, "hold")
        if self._cooldown > 0:
            self._cooldown -= 1
            return self._run(IDLE, "settle")

        want_equipped = not self.unequip
        assert self._target_slot is not None and self._target_item_id is not None

        if self._phase == "open_x":
            if self._is_center_submenu(state):
                self._enter("center_menu")
                return self._run(IDLE, "center menu open")
            if self._is_item_list(state):
                self._enter("item_list")
                return self._run(IDLE, "item list open")
            if self._is_x_wheel(state):
                cur = state.sea_wheel_cursor or 0
                if cur == 0:
                    self._enter("center_menu")
                    return self._pulse(PRESS_A, "select Center (Discovery/Item/Journal)", settle=48)
                steer = {1: _PRESS_DOWN, 2: _PRESS_LEFT, 3: _PRESS_UP, 4: _PRESS_RIGHT}.get(cur, _PRESS_LEFT)
                return self._pulse(steer, f"center wheel from {cur}", settle=18)
            return self._pulse(_PRESS_X, "open X menu", settle=42)

        if self._phase == "center_menu":
            if self._is_item_list(state):
                self._enter("item_list")
                return self._run(IDLE, "item list open")
            if self._is_center_submenu(state):
                cur_pos = state.menu_cursor_pos or 0
                if cur_pos != 1:
                    btn = _PRESS_DOWN if cur_pos < 1 else _PRESS_UP
                    return self._pulse(btn, f"move to Item ({cur_pos}->1)", settle=16)
                self._enter("item_list")
                return self._pulse(PRESS_A, "open Item list", settle=48)
            return self._run(IDLE, "wait center menu")

        if self._phase == "item_list":
            if not self._is_item_list(state):
                return self._run(IDLE, "wait item list")
            cur_slot = state.menu_cursor_slot or 0
            cur_page, cur_row = divmod(cur_slot, 5)
            tgt_page, tgt_row = divmod(self._target_slot, 5)
            if cur_page != tgt_page:
                btn = _PRESS_RIGHT if cur_page < tgt_page else _PRESS_LEFT
                return self._pulse(btn, f"item page {cur_page}->{tgt_page}", settle=22)
            if cur_row != tgt_row:
                btn = _PRESS_DOWN if cur_row < tgt_row else _PRESS_UP
                return self._pulse(btn, f"item row {cur_row}->{tgt_row}", settle=16)
            self._enter("item_card")
            return self._pulse(PRESS_A, f"open item card slot={self._target_slot}", settle=95)

        if self._phase == "item_card":
            if (self._target_item_id in state.equipped_items) == want_equipped:
                self._enter("close")
                return self._run(IDLE, "equip bit confirmed")
            if self._is_item_list(state) and self._phase_frames > 30:
                return ProtocolTaskResult(
                    status=TaskStatus.FAILURE,
                    reason=f"{self.name}: item {self._target_item_id} did not toggle equipped bit",
                )
            return self._pulse(PRESS_A, "confirm equip/unequip on item card", settle=55)

        # Phase: close back to controllable town
        if is_controllable_town(state):
            self._town_stable += 1
            if self._town_stable >= 4:
                return ProtocolTaskResult(
                    status=TaskStatus.SUCCESS,
                    action=ActionResult(
                        action=IDLE,
                        reason=f"{self.name}: done (equipped={state.equipped_items})",
                    ),
                )
            return self._run(IDLE, "verify controllable town")
        self._town_stable = 0
        if self._is_item_list(state) or self._is_center_submenu(state) or self._is_x_wheel(state):
            return self._pulse(PRESS_B, "close X menu layer", settle=36)
        return self._pulse(PRESS_A, "dismiss equip confirmation dialog", settle=36)
