"""Helpers for decoding live market-rate RAM on market trading screens."""

from __future__ import annotations

from dataclasses import asdict, dataclass


LIVE_MARKET_RATE_BLOCK_OFFSET = 0xBE96
SNAPSHOT_MARKET_RATE_BLOCK_OFFSET = 0x7E96
MARKET_RATE_BLOCK_LENGTH = 10

# The visible market icon matches 50 + floor(avg(raw_subindices)).
# Confirmed market trading contexts so far:
# - settled price lists: game_mode=0x00, menu_indicator=0x0F,
#   menu_depth in {0,1}, port_id=0xC8
# - market quantity prompts: game_mode=0x08, menu_indicator=0x10,
#   menu_depth=3, quantity_active in {0x80,0x81}, indoor_x in {10,11}
MARKET_PRICE_LIST_GAME_MODE = 0x00
MARKET_PRICE_LIST_MENU_INDICATOR = 0x0F
MARKET_PRICE_LIST_MENU_DEPTHS = frozenset({0, 1})
MARKET_PRICE_LIST_PORT_ID = 0xC8
MARKET_QUANTITY_PROMPT_GAME_MODE = 0x08
MARKET_QUANTITY_PROMPT_MENU_INDICATOR = 0x10
MARKET_QUANTITY_PROMPT_MENU_DEPTH = 3
MARKET_QUANTITY_PROMPT_ACTIVE_VALUES = frozenset({0x80, 0x81})
MARKET_INDOOR_X_VALUES = frozenset({10, 11})


@dataclass(frozen=True)
class MarketRateSnapshot:
    source_offset: int
    raw_subindices: tuple[int, ...]
    display_percent: int

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def compute_market_display_percent(raw_subindices: tuple[int, ...] | list[int]) -> int:
    if len(raw_subindices) != MARKET_RATE_BLOCK_LENGTH:
        raise ValueError(
            "Expected "
            f"{MARKET_RATE_BLOCK_LENGTH} market-rate bytes, got {len(raw_subindices)}"
        )
    return 50 + sum(int(value) for value in raw_subindices) // MARKET_RATE_BLOCK_LENGTH


def looks_like_market_trading_screen(state: object | None) -> bool:
    if state is None:
        return False
    if (
        getattr(state, "game_mode", None) == MARKET_PRICE_LIST_GAME_MODE
        and getattr(state, "menu_indicator", None) == MARKET_PRICE_LIST_MENU_INDICATOR
        and getattr(state, "menu_depth", None) in MARKET_PRICE_LIST_MENU_DEPTHS
        and getattr(state, "port_id", None) == MARKET_PRICE_LIST_PORT_ID
    ):
        return True
    return (
        getattr(state, "game_mode", None) == MARKET_QUANTITY_PROMPT_GAME_MODE
        and getattr(state, "menu_indicator", None) == MARKET_QUANTITY_PROMPT_MENU_INDICATOR
        and getattr(state, "menu_depth", None) == MARKET_QUANTITY_PROMPT_MENU_DEPTH
        and getattr(state, "quantity_active", None) in MARKET_QUANTITY_PROMPT_ACTIVE_VALUES
        and getattr(state, "indoor_x", None) in MARKET_INDOOR_X_VALUES
        and getattr(state, "port_rom_index", None) != 255
    )


def read_market_rate_snapshot(
    ram,
    *,
    state: object | None = None,
) -> MarketRateSnapshot | None:
    if state is not None and not looks_like_market_trading_screen(state):
        return None

    offsets = (
        (LIVE_MARKET_RATE_BLOCK_OFFSET,) if state is not None
        else (SNAPSHOT_MARKET_RATE_BLOCK_OFFSET, LIVE_MARKET_RATE_BLOCK_OFFSET)
    )
    for offset in offsets:
        end = offset + MARKET_RATE_BLOCK_LENGTH
        if len(ram) < end:
            continue
        raw_subindices = tuple(int(value) for value in ram[offset:end])
        if any(value > 99 for value in raw_subindices):
            continue
        return MarketRateSnapshot(
            source_offset=offset,
            raw_subindices=raw_subindices,
            display_percent=compute_market_display_percent(raw_subindices),
        )
    return None
