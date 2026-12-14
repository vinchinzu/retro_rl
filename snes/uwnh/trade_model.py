from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any


DEFAULT_ROM_TRADE_MODEL_PATH = (
    Path(__file__).resolve().parent / "datasets" / "trading" / "rom_trade_model.json"
)


def _normalize_port_ref(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


@dataclass(frozen=True)
class Commodity:
    rom_good_id: int
    name: str


@dataclass(frozen=True)
class MarketType:
    market_type_id: int
    buy_back_prices: tuple[int, ...]


@dataclass(frozen=True)
class TradeOffer:
    rom_good_id: int
    name: str
    sale_price: int
    buy_back_price: int
    required_economy: int | None = None
    required_industry: int | None = None
    slot: int | None = None
    is_specialty: bool = False

    def is_available(
        self,
        *,
        economy: int | None = None,
        industry: int | None = None,
    ) -> bool:
        if self.required_economy is not None:
            if economy is None or economy < self.required_economy:
                return False
        if self.required_industry is not None:
            if industry is None or industry < self.required_industry:
                return False
        return True


@dataclass(frozen=True)
class PortTradeProfile:
    port_id: str
    port_index: int
    port_name: str
    market_type_id: int
    shipyard_type_id: int
    sale_goods: tuple[TradeOffer, ...]
    specialty: TradeOffer | None

    def available_goods(
        self,
        *,
        economy: int | None = None,
        industry: int | None = None,
        include_locked: bool = False,
        include_specialty: bool = True,
    ) -> tuple[TradeOffer, ...]:
        offers = list(self.sale_goods)
        if include_specialty and self.specialty is not None:
            offers.append(self.specialty)

        if include_locked:
            return tuple(offers)

        return tuple(
            offer
            for offer in offers
            if offer.is_available(economy=economy, industry=industry)
        )


@dataclass(frozen=True)
class TradeOpportunity:
    source_port_id: str
    source_port_name: str
    target_port_id: str
    target_port_name: str
    rom_good_id: int
    good_name: str
    buy_price: int
    sell_price: int
    unit_profit: int
    is_specialty: bool


class RomTradeModel:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.meta = payload["meta"]
        self.commodities = tuple(
            Commodity(
                rom_good_id=entry["romGoodId"],
                name=entry["name"],
            )
            for entry in payload["commodities"]
        )
        self.commodity_by_rom_good_id = {
            commodity.rom_good_id: commodity for commodity in self.commodities
        }
        self.market_types = {
            entry["marketTypeId"]: MarketType(
                market_type_id=entry["marketTypeId"],
                buy_back_prices=tuple(entry["buyBackPrices"]),
            )
            for entry in payload["marketTypes"]
        }
        self.ports = tuple(self._parse_port_profile(entry) for entry in payload["portProfiles"])
        self.port_by_id = {port.port_id: port for port in self.ports}
        self.port_by_name = {
            _normalize_port_ref(port.port_name): port for port in self.ports
        }

    def _build_offer(self, entry: dict[str, Any], *, is_specialty: bool) -> TradeOffer:
        return TradeOffer(
            rom_good_id=entry["romGoodId"],
            name=entry["name"],
            sale_price=entry["salePrice"],
            buy_back_price=entry["buyBackPrice"]
            if "buyBackPrice" in entry
            else entry["marketBuyBackPrice"],
            required_economy=entry.get("economyRequirement"),
            required_industry=entry.get("industryRequirement"),
            slot=entry.get("slot"),
            is_specialty=is_specialty,
        )

    def _parse_port_profile(self, entry: dict[str, Any]) -> PortTradeProfile:
        specialty = entry["specialty"]
        return PortTradeProfile(
            port_id=entry["portId"],
            port_index=entry["portIndex"],
            port_name=entry["portName"],
            market_type_id=entry["marketTypeId"],
            shipyard_type_id=entry["shipyardTypeId"],
            sale_goods=tuple(
                self._build_offer(offer, is_specialty=False)
                for offer in entry["saleGoods"]
            ),
            specialty=(
                self._build_offer(specialty, is_specialty=True)
                if specialty is not None
                else None
            ),
        )

    def get_port(self, port_ref: str) -> PortTradeProfile:
        if port_ref in self.port_by_id:
            return self.port_by_id[port_ref]

        normalized = _normalize_port_ref(port_ref)
        if normalized in self.port_by_name:
            return self.port_by_name[normalized]

        raise KeyError(f"Unknown port reference: {port_ref}")

    def available_goods(
        self,
        port_ref: str,
        *,
        economy: int | None = None,
        industry: int | None = None,
        include_locked: bool = False,
        include_specialty: bool = True,
    ) -> tuple[TradeOffer, ...]:
        port = self.get_port(port_ref)
        return port.available_goods(
            economy=economy,
            industry=industry,
            include_locked=include_locked,
            include_specialty=include_specialty,
        )

    def best_static_opportunities(
        self,
        source_port_ref: str,
        *,
        economy: int | None = None,
        industry: int | None = None,
        include_locked: bool = False,
        include_specialty: bool = True,
        positive_only: bool = True,
        top_n: int = 10,
    ) -> list[TradeOpportunity]:
        source_port = self.get_port(source_port_ref)
        source_goods = source_port.available_goods(
            economy=economy,
            industry=industry,
            include_locked=include_locked,
            include_specialty=include_specialty,
        )

        opportunities: list[TradeOpportunity] = []
        for source_offer in source_goods:
            for target_port in self.ports:
                if target_port.port_id == source_port.port_id:
                    continue

                target_market = self.market_types[target_port.market_type_id]
                sell_price = target_market.buy_back_prices[source_offer.rom_good_id]
                unit_profit = sell_price - source_offer.sale_price
                if positive_only and unit_profit <= 0:
                    continue

                opportunities.append(
                    TradeOpportunity(
                        source_port_id=source_port.port_id,
                        source_port_name=source_port.port_name,
                        target_port_id=target_port.port_id,
                        target_port_name=target_port.port_name,
                        rom_good_id=source_offer.rom_good_id,
                        good_name=source_offer.name,
                        buy_price=source_offer.sale_price,
                        sell_price=sell_price,
                        unit_profit=unit_profit,
                        is_specialty=source_offer.is_specialty,
                    )
                )

        opportunities.sort(
            key=lambda opportunity: (
                opportunity.unit_profit,
                -opportunity.buy_price,
                opportunity.good_name,
                opportunity.target_port_name,
            ),
            reverse=True,
        )
        return opportunities[:top_n]


@lru_cache(maxsize=4)
def load_rom_trade_model(
    path: str | Path = DEFAULT_ROM_TRADE_MODEL_PATH,
) -> RomTradeModel:
    model_path = Path(path)
    payload = json.loads(model_path.read_text(encoding="utf-8"))
    return RomTradeModel(payload)
