"""Trade-corridor summaries that combine sailing path data with ROM trade data."""

from __future__ import annotations

from dataclasses import dataclass
import re

from .sea_navigation import PortRoutePlan, plan_route_between_ports
from .trade_model import TradeOffer, load_rom_trade_model


@dataclass(frozen=True)
class CorridorOpportunity:
    source_port_name: str
    target_port_name: str
    rom_good_id: int
    good_name: str
    buy_price: int
    sell_price: int
    unit_profit: int
    is_specialty: bool
    required_economy: int | None = None
    required_industry: int | None = None


@dataclass(frozen=True)
class TradeCorridorSummary:
    source_port_name: str
    target_port_name: str
    route_plan: PortRoutePlan
    opportunities: tuple[CorridorOpportunity, ...]


@dataclass(frozen=True)
class GoodDestinationRank:
    source_port_name: str
    target_port_name: str
    rom_good_id: int
    good_name: str
    buy_price: int
    sell_price: int
    unit_profit: int
    is_specialty: bool
    route_tiles: int | None
    route_segments: int | None
    required_economy: int | None = None
    required_industry: int | None = None


def _normalize_ref(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def _resolve_offer(
    source_port_ref: str,
    good_ref: str,
    *,
    economy: int | None = None,
    industry: int | None = None,
    include_locked: bool = False,
    include_specialty: bool = True,
) -> tuple[object, TradeOffer]:
    model = load_rom_trade_model()
    source_port = model.get_port(source_port_ref)
    normalized = _normalize_ref(good_ref)
    for offer in source_port.available_goods(
        economy=economy,
        industry=industry,
        include_locked=include_locked,
        include_specialty=include_specialty,
    ):
        if _normalize_ref(offer.name) == normalized:
            return source_port, offer
    raise KeyError(f"{good_ref!r} is not available from {source_port.port_name}")


def _build_corridor_opportunity(
    source_port_name: str,
    target_port_name: str,
    offer: TradeOffer,
    sell_price: int,
) -> CorridorOpportunity:
    return CorridorOpportunity(
        source_port_name=source_port_name,
        target_port_name=target_port_name,
        rom_good_id=offer.rom_good_id,
        good_name=offer.name,
        buy_price=offer.sale_price,
        sell_price=sell_price,
        unit_profit=sell_price - offer.sale_price,
        is_specialty=offer.is_specialty,
        required_economy=offer.required_economy,
        required_industry=offer.required_industry,
    )


def summarize_trade_corridor(
    source_port_ref: str,
    target_port_ref: str,
    *,
    economy: int | None = None,
    industry: int | None = None,
    include_locked: bool = False,
    include_specialty: bool = True,
    positive_only: bool = True,
    top_n: int = 10,
) -> TradeCorridorSummary:
    model = load_rom_trade_model()
    source_port = model.get_port(source_port_ref)
    target_port = model.get_port(target_port_ref)
    target_market = model.market_types[target_port.market_type_id]
    route_plan = plan_route_between_ports(source_port.port_name, target_port.port_name)

    opportunities: list[CorridorOpportunity] = []
    for offer in source_port.available_goods(
        economy=economy,
        industry=industry,
        include_locked=include_locked,
        include_specialty=include_specialty,
    ):
        sell_price = target_market.buy_back_prices[offer.rom_good_id]
        if positive_only and sell_price <= offer.sale_price:
            continue
        opportunities.append(
            _build_corridor_opportunity(
                source_port.port_name,
                target_port.port_name,
                offer,
                sell_price,
            )
        )

    opportunities.sort(
        key=lambda item: (
            item.unit_profit,
            -item.buy_price,
            item.good_name,
        ),
        reverse=True,
    )

    return TradeCorridorSummary(
        source_port_name=source_port.port_name,
        target_port_name=target_port.port_name,
        route_plan=route_plan,
        opportunities=tuple(opportunities[:top_n]),
    )


def rank_good_destinations(
    source_port_ref: str,
    good_ref: str,
    *,
    economy: int | None = None,
    industry: int | None = None,
    include_locked: bool = False,
    include_specialty: bool = True,
    positive_only: bool = True,
    reachable_only: bool = False,
    top_n: int = 10,
) -> tuple[GoodDestinationRank, ...]:
    model = load_rom_trade_model()
    source_port, offer = _resolve_offer(
        source_port_ref,
        good_ref,
        economy=economy,
        industry=industry,
        include_locked=include_locked,
        include_specialty=include_specialty,
    )

    ranks: list[GoodDestinationRank] = []
    for target_port in model.ports:
        if target_port.port_id == source_port.port_id:
            continue

        sell_price = model.market_types[target_port.market_type_id].buy_back_prices[offer.rom_good_id]
        unit_profit = sell_price - offer.sale_price
        if positive_only and unit_profit <= 0:
            continue

        route_tiles: int | None = None
        route_segments: int | None = None
        try:
            route_plan = plan_route_between_ports(source_port.port_name, target_port.port_name)
        except ValueError:
            if reachable_only:
                continue
        else:
            route_tiles = len(route_plan.path)
            route_segments = len(route_plan.segments)

        ranks.append(
            GoodDestinationRank(
                source_port_name=source_port.port_name,
                target_port_name=target_port.port_name,
                rom_good_id=offer.rom_good_id,
                good_name=offer.name,
                buy_price=offer.sale_price,
                sell_price=sell_price,
                unit_profit=unit_profit,
                is_specialty=offer.is_specialty,
                route_tiles=route_tiles,
                route_segments=route_segments,
                required_economy=offer.required_economy,
                required_industry=offer.required_industry,
            )
        )

    ranks.sort(
        key=lambda item: (
            item.unit_profit,
            int(item.route_tiles is not None),
            -(item.route_tiles or 10**9),
            item.target_port_name,
        ),
        reverse=True,
    )
    return tuple(ranks[:top_n])


# ---------------------------------------------------------------------------
# Port-Agnostic Market Trade Task (2D Cursor Buy + Sell-All)
# ---------------------------------------------------------------------------


def resolve_market_buy_slot(port_rom_index: int, buy_good: int | str) -> tuple[int, int, int]:
    """Resolve ``buy_good`` (ROM good ID or name) at ``port_rom_index``.

    Returns ``(slot_index, rom_good_id, base_sale_price)``.
    """
    model = load_rom_trade_model()
    port = next((p for p in model.ports if p.port_index == port_rom_index), None)
    if port is None:
        raise ValueError(f"Unknown port_rom_index={port_rom_index}")
    offers = port.available_goods(include_locked=True)
    if isinstance(buy_good, int):
        for idx, offer in enumerate(offers):
            if offer.rom_good_id == buy_good:
                return idx, offer.rom_good_id, offer.sale_price
        raise ValueError(f"Good id={buy_good} not sold in {port.port_name}")
    needle = "".join(ch for ch in buy_good.lower() if ch.isalnum())
    for idx, offer in enumerate(offers):
        cand = "".join(ch for ch in offer.name.lower() if ch.isalnum())
        if cand == needle:
            return idx, offer.rom_good_id, offer.sale_price
    raise ValueError(f"Good {buy_good!r} not sold in {port.port_name}")


class MarketTradeTask:
    """Port-agnostic: walk to Market, sell cargo and/or buy a commodity, and exit to town."""

    def __init__(
        self,
        *,
        sell_all: bool = False,
        buy_good: int | str | None = None,
        buy_slot: int | None = None,
        buy_quantity: int | None = None,
        reserve_gold: int = 200,
        reserve_holds: int = 0,
        exit_after: bool = True,
        max_frames: int = 6000,
        name: str | None = None,
    ) -> None:
        self.sell_all = sell_all
        self.buy_good = buy_good
        self.buy_slot = buy_slot
        self.buy_quantity = buy_quantity
        self.reserve_gold = reserve_gold
        self.reserve_holds = reserve_holds
        self.exit_after = exit_after
        self.max_frames = max_frames
        label = []
        if sell_all:
            label.append("sell")
        if buy_good is not None:
            label.append(f"buy:{buy_good}")
        elif buy_slot is not None:
            label.append(f"buy#{buy_slot}")
        self.name = name or f"market_trade({'+'.join(label) or 'visit'})"

        self._frames = 0
        self._phase = "walk_market"
        self._phase_frames = 0
        self._cooldown = 0
        self._hold_btn = None
        self._hold_left = 0
        self._target_slot: int | None = None
        self._base_sale_price: int = 50
        self._bought = False
        self._pre_qty_cargo: tuple[tuple[int, int], ...] = ()
        self._pre_qty_gold: int = 0
        self._qty_probed_max = False
        self._prompt_driver = None
        self._walk = None
        self._enter = None
        self._exit = None
        self._error: str | None = None

    @staticmethod
    def _is_top_menu(state) -> bool:
        return state.game_mode == 0x00 and state.menu_indicator == 0x50 and state.menu_depth == 0x78

    @staticmethod
    def _is_buy_list(state) -> bool:
        return state.game_mode == 0x00 and state.menu_indicator == 0x0F and state.port_id == 0xC8

    @staticmethod
    def _is_buy_price_ok(state) -> bool:
        return state.game_mode == 0x00 and state.menu_indicator == 0x0F and state.port_id == 0x19

    @staticmethod
    def _is_buy_ship(state) -> bool:
        return state.game_mode == 0x00 and state.menu_indicator == 0x50 and state.menu_depth == 0x10 and state.port_id == 0x72

    @staticmethod
    def _is_sell_ship(state) -> bool:
        return state.game_mode == 0x00 and state.menu_indicator == 0x50 and state.menu_depth == 0x30 and state.port_id == 0x0A

    @staticmethod
    def _is_sell_goods(state) -> bool:
        return state.game_mode == 0x00 and state.menu_indicator == 0x0F and state.port_id == 0x64

    def reset(self, world) -> None:
        from .town_tasks import TilemapWalkTask
        from .uwnh_state import read_state

        state = read_state(world.ram)
        self._frames = 0
        self._phase_frames = 0
        self._cooldown = 0
        self._hold_btn = None
        self._hold_left = 0
        self._bought = False
        self._qty_probed_max = False
        self._prompt_driver = None
        self._error = None
        self._exit = None

        if self.buy_slot is not None:
            self._target_slot = self.buy_slot
        elif self.buy_good is not None and state.port_rom_index not in (None, 255):
            try:
                slot, _gid, price = resolve_market_buy_slot(state.port_rom_index, self.buy_good)
                self._target_slot = slot
                self._base_sale_price = max(1, price)
            except ValueError as exc:
                self._error = f"{self.name}: {exc}"
                return
        else:
            self._target_slot = None

        if self._is_buy_list(state):
            self._phase = "buy_list" if (self._target_slot is not None and not (self.sell_all and state.cargo_holds)) else "back_to_top"
        elif self._is_top_menu(state):
            self._phase = "top_menu"
        else:
            self._walk = TilemapWalkTask(building="market", name="walk_market")
            self._walk.reset(world)
            self._phase = "walk_market"

    def can_start(self, world) -> bool:
        del world
        return True

    def _enter_phase(self, phase: str) -> None:
        self._phase = phase
        self._phase_frames = 0
        self._cooldown = 0
        self._hold_btn = None
        self._hold_left = 0

    def _pulse(self, btn, reason: str, *, hold: int = 5, settle: int = 16):
        from retro_harness.protocol import ActionResult, TaskResult, TaskStatus

        self._hold_btn = btn
        self._hold_left = hold - 1
        self._cooldown = settle
        return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=btn, reason=f"{self.name}: {reason}"))

    def _begin_exit(self, world):
        from retro_harness.protocol import ActionResult, TaskResult, TaskStatus
        from .nav_primitives import IDLE
        from .town_tasks import ExitBuildingWalkTask

        if not self.exit_after:
            return TaskResult(status=TaskStatus.SUCCESS, action=ActionResult(action=IDLE, reason=f"{self.name}: done in market"))
        self._exit = ExitBuildingWalkTask(max_frames=1200)
        self._exit.reset(world)
        self._enter_phase("exit")
        return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: exit market"))

    def step(self, world):
        from retro_harness.protocol import ActionResult, TaskResult, TaskStatus
        from .nav_primitives import IDLE, MOVE_DOWN, MOVE_LEFT, MOVE_RIGHT, MOVE_UP, PRESS_A, PRESS_B
        from .port_actions import _PromptInputDriver
        from .town_tasks import EnterAndTalkToClerkTask
        from .uwnh_screens import Screen, detect_screen
        from .uwnh_state import read_prompt_text, read_state

        if self._error is not None:
            return TaskResult(status=TaskStatus.FAILURE, reason=self._error)

        state = read_state(world.ram)
        screen = detect_screen(state)
        self._frames += 1
        self._phase_frames += 1

        if self._frames > self.max_frames:
            return TaskResult(
                status=TaskStatus.FAILURE,
                reason=f"{self.name}: timeout phase={self._phase} scr={screen} gm={state.game_mode} pid={state.port_id}",
            )

        if self._hold_left > 0 and self._hold_btn is not None:
            self._hold_left -= 1
            return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=self._hold_btn, reason=f"{self.name}: hold"))
        if self._cooldown > 0:
            self._cooldown -= 1
            return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: settle"))

        if self._phase == "walk_market":
            assert self._walk is not None
            res = self._walk.step(world)
            if res.status == TaskStatus.SUCCESS:
                self._enter = EnterAndTalkToClerkTask(target_screen=Screen.MARKET_MENU, max_frames=2400, name="enter_market")
                self._enter.reset(world)
                self._enter_phase("enter_market")
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: enter market"))
            return res

        if self._phase == "enter_market":
            assert self._enter is not None
            res = self._enter.step(world)
            if res.status == TaskStatus.SUCCESS:
                self._enter_phase("top_menu")
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: top menu"))
            return res

        if self._phase == "back_to_top":
            if self._is_top_menu(state):
                self._enter_phase("top_menu")
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: at top menu"))
            if screen == Screen.DIALOGUE:
                return self._pulse(PRESS_A, "clear dialog", settle=18)
            return self._pulse(PRESS_B, "back to top", settle=24)

        if self._phase == "top_menu":
            if self._is_top_menu(state):
                want_sell = self.sell_all and (not self._bought) and len(state.cargo_holds) > 0
                want_buy = (self._target_slot is not None) and (not self._bought)
                if want_sell:
                    if (state.menu_cursor_pos or 0) != 1:
                        btn = MOVE_DOWN if (state.menu_cursor_pos or 0) < 1 else MOVE_UP
                        return self._pulse(btn, "cursor->Sell", settle=14)
                    self._enter_phase("sell_nav")
                    return self._pulse(PRESS_A, "select Sell Goods", settle=30)
                if want_buy:
                    if (state.menu_cursor_pos or 0) != 0:
                        return self._pulse(MOVE_UP, "cursor->Buy", settle=14)
                    self._enter_phase("buy_list")
                    return self._pulse(PRESS_A, "select Buy Goods", settle=30)
                return self._begin_exit(world)
            if self._is_buy_list(state):
                self._enter_phase("back_to_top")
                return self._pulse(PRESS_B, "leave buy list", settle=24)
            if screen == Screen.INDOOR_WALK:
                return self._pulse(PRESS_A, "talk to clerk", settle=20)
            return self._pulse(PRESS_A, "advance top dialog", settle=18)

        if self._phase == "sell_nav":
            if len(state.cargo_holds) == 0:
                self._enter_phase("back_to_top")
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: all sold"))
            if screen == Screen.QUANTITY_PROMPT:
                self._pre_qty_cargo = state.cargo_holds
                self._pre_qty_gold = state.gold or 0
                self._qty_probed_max = False
                self._enter_phase("sell_qty")
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: sell qty"))
            if self._is_sell_ship(state):
                return self._pulse(PRESS_A, "pick ship", settle=28)
            if self._is_sell_goods(state):
                if (state.menu_cursor_pos or 0) != 0:
                    return self._pulse(MOVE_UP, "sell slot 0", settle=14)
                return self._pulse(PRESS_A, "select cargo slot 0", settle=28)
            if self._is_top_menu(state):
                self._enter_phase("top_menu")
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: back top"))
            return self._pulse(PRESS_A, "advance sell dialog", settle=20)

        if self._phase == "sell_qty":
            if screen == Screen.QUANTITY_PROMPT:
                txt = read_prompt_text(world.ram)
                if not self._qty_probed_max:
                    self._qty_probed_max = True
                    return self._pulse(MOVE_LEFT, "sell max (LEFT)", settle=16)
                if txt.isdigit() and int(txt) > 0:
                    return self._pulse(PRESS_A, f"confirm sell {txt}", settle=30)
                return self._pulse(PRESS_B, "cancel 0 sell", settle=20)
            if state.cargo_holds != self._pre_qty_cargo or (state.gold or 0) > self._pre_qty_gold:
                self._enter_phase("sell_nav")
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: sold slot"))
            if self._is_sell_goods(state) or self._is_top_menu(state):
                self._enter_phase("sell_nav")
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: post-sell menu"))
            return self._pulse(PRESS_A, "clear post-sell dialog", settle=20)

        if self._phase == "buy_list":
            assert self._target_slot is not None
            if self._is_buy_list(state):
                t_row, t_col = self._target_slot // 2, self._target_slot % 2
                cur_slot = state.menu_cursor_slot or 0
                cur_col = state.menu_cursor_col or 0
                cur_row = state.menu_cursor_pos or 0
                if cur_slot == self._target_slot:
                    self._enter_phase("buy_confirm")
                    return self._pulse(PRESS_A, f"pick slot {self._target_slot}", settle=28)
                if cur_col != t_col:
                    btn = MOVE_RIGHT if cur_col < t_col else MOVE_LEFT
                    return self._pulse(btn, f"col {cur_col}->{t_col}", settle=14)
                btn = MOVE_DOWN if cur_row < t_row else MOVE_UP
                return self._pulse(btn, f"row {cur_row}->{t_row}", settle=14)
            return self._pulse(PRESS_A, "wait buy list", settle=20)

        if self._phase == "buy_confirm":
            if screen == Screen.QUANTITY_PROMPT:
                self._pre_qty_cargo = state.cargo_holds
                self._pre_qty_gold = state.gold or 0
                self._qty_probed_max = False
                self._prompt_driver = None
                self._enter_phase("buy_qty")
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: buy qty"))
            if self._is_buy_price_ok(state):
                return self._pulse(PRESS_A, "accept price", settle=28)
            if self._is_buy_ship(state):
                return self._pulse(PRESS_A, "pick ship", settle=28)
            if self._is_buy_list(state) and self._phase_frames > 60:
                self._bought = True
                self._enter_phase("back_to_top")
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: buy skipped"))
            return self._pulse(PRESS_A, "advance buy confirm", settle=20)

        if self._phase == "buy_qty":
            if screen == Screen.QUANTITY_PROMPT:
                txt = read_prompt_text(world.ram)
                if not self._qty_probed_max:
                    self._qty_probed_max = True
                    return self._pulse(MOVE_LEFT, "probe max qty", settle=16)
                if self._prompt_driver is None:
                    max_qty = int(txt) if txt.isdigit() else 0
                    if max_qty <= 0:
                        self._bought = True
                        self._enter_phase("back_to_top")
                        return self._pulse(PRESS_B, "max_qty=0 cancel", settle=20)
                    if self.buy_quantity is not None:
                        desired = min(self.buy_quantity, max_qty)
                    else:
                        desired = max(0, max_qty - self.reserve_holds)
                        if self.reserve_gold > 0:
                            gold = state.gold or 0
                            est_unit = max(1, (self._base_sale_price * 140) // 100)
                            afford_keep = max(0, (gold - self.reserve_gold) // est_unit)
                            desired = min(desired, afford_keep)
                    if desired <= 0:
                        self._bought = True
                        self._enter_phase("back_to_top")
                        return self._pulse(PRESS_B, "reserve_gold skip", settle=20)
                    self._prompt_driver = _PromptInputDriver(txt if desired == max_qty else f"{desired:0{len(txt)}d}")
                act, reason = self._prompt_driver.step(txt)
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=act, reason=f"{self.name}: {reason}"))
            if state.cargo_holds != self._pre_qty_cargo or (state.gold or 0) < self._pre_qty_gold:
                self._bought = True
                self._enter_phase("back_to_top")
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: bought"))
            if self._is_buy_list(state):
                self._bought = True
                self._enter_phase("back_to_top")
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: post-buy list"))
            if self._prompt_driver is not None and self._prompt_driver.confirmed:
                return self._pulse(PRESS_A, "clear post-buy dialog", settle=20)
            return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: wait qty redraw"))

        assert self._exit is not None
        return self._exit.step(world)
