# UWNH Trade Game Plan

Shared roadmap for the **trade-game** workstream.

Priority order:
1. Extract what is static from the ROM.
2. Use Python bot / real ROM play to nail live behavior.
3. Feed the same shared artifacts into the TS port later.

This is intentionally **not** a second copy of the trading system. The shared
ROM snapshot under `datasets/trading/` is the source artifact; the Python bot
consumes it first, and the TS port should only mirror it when that helps parity.

---

## Done Now

- [x] Extracted the 100 regular market ports from the ROM.
- [x] Extracted all 46 ROM commodities and 13 market-type tables.
- [x] Decoded the market table layout:
  - `buy_back_prices[46]`
  - `sale_prices[9]`
  - `sold_good_ids[9]`
  - `industry_requirements[9]`
- [x] Decoded the port trade fields:
  - specialty good
  - specialty price
  - specialty economy threshold
  - market type
  - shipyard type
- [x] Published the shared dataset:
  - `datasets/trading/rom_trade_model.json`
- [x] Published a Python-side loader for the bot:
  - `trade_model.py`
- [x] Published a simple inspection CLI:
  - `uv run python scripts/inspect_trade_model.py port --port Seville --include-locked`
  - `uv run python scripts/inspect_trade_model.py routes --port Seville --include-locked --top 10`
- [x] Decoded the settled price-list market-rate RAM block:
  - live WRAM `0xBE96..0xBE9F`
  - raw `.state` RAM blocks preserve the same sequence at `0x7E96..0x7E9F`
  - 10 raw live sub-indices for the current port price-list branch
  - visible market icon currently confirmed as:
    `50 + floor(avg(raw_subindices))`

---

## Shared Structure

- **ROM snapshot**: `datasets/trading/rom_trade_model.json`
  - read-only, generated from the canonical ROM
  - usable by both autopilot and TS
- **Python model**: `trade_model.py`
  - the first runtime consumer
  - used for route planning, market inspection, and capture planning
- **TS mirror**: `port/src/data/generated/romTradingData.ts`
  - downstream consumer only
  - should not become the canonical source

---

## What The ROM Already Gives Us

The ROM is enough to dump useful static trade structures for all 100 regular
market ports without manually sailing to them:

- which market type each port uses
- which specialty good each port can unlock
- the specialty price and economy threshold
- the 9 candidate goods each market type can stock
- the industry threshold for each market slot
- the market buy-back value for every good in every market type

This is enough to build:

- port-centric market profiles
- possible-good lists
- threshold-aware inspection tools
- static route candidates

This is **not** enough yet to claim final live price parity.

---

## Autopilot-First Next Steps

### A. Shared data and bot planning

- [x] Build port-centric ROM trade profiles.
- [x] Expose those profiles in Python before TS UI work.
- [ ] Add a bot-facing helper that combines:
  - current port
  - known gold
  - cargo space
  - visible market offers
  - the ROM snapshot
  into a ranked trade action.
- [ ] Add a report script that prints all candidate sale goods for every port
  with thresholds, so captures can be chosen intentionally instead of by blind sailing.

### B. Real-ROM capture tasks

- [ ] Record one **buy-list anchor** and one **sell-list anchor** for each market type.
- [ ] Record a before/after pair for at least one trade in each market type.
- [ ] Record at least one port where the specialty good is locked, then unlocked.
- [ ] Record at least one port where a market slot is below threshold, then above threshold.
- [ ] Capture 10 in-game day ticks on a fixed port without trading.
- [ ] Capture a port before and after market investment.
- [ ] Capture a port before and after shipyard investment.

### C. Route automation and planner

- [ ] Generalize market entry so the bot can reliably reach the desk / goods list
  outside the current Seville route.
- [ ] Add a route registry keyed by `(port, facility, branch)` rather than hardcoding
  Seville-only market paths.
- [ ] Build a trade-loop planner that uses the shared ROM snapshot for candidate
  routes and live market captures for confirmation.

---

## Open Unknowns That Still Need ROM Play

These cannot be nailed down from the static ROM tables alone.

- [ ] The live per-port market-rate system and its exact quote math.
- [ ] Full good-to-sub-index bucket mapping for all 46 goods.
- [ ] Where the current **economy** score for each port lives in RAM/SRAM.
- [ ] Where the current **industry** score for each port lives in RAM/SRAM.
- [ ] Whether economy/industry are persisted per port, and in what save structure.
- [ ] How player trading volume changes supply/demand over time.
- [ ] How daily/seasonal drift changes the visible buy/sell quote.
- [ ] Whether market-slot availability is recomputed instantly, daily, or only after
  specific menu transitions.
- [ ] How investments mutate economy/industry and whether they have caps or decay.
- [ ] Exact tax / alliance / permit effects on quoted prices versus checkout totals.
- [ ] Whether route-establishment costs and specialty unlock rules use the same live
  economy value shown elsewhere.

Current partial fit from the Lisbon/Seville captures:

- standard market-slot goods currently fit a formula close to
  `floor(base_price * (raw_subindex + 69..70) / 100)`
- that fit is good enough to guide new captures, but it is not yet promoted as
  the final quote formula because specialty goods and the full bucket mapping
  are still unresolved

---

## TS-Downstream TODOs

These stay downstream until the ROM behavior above is nailed down.

- [ ] Replace the remaining capture-backed price overrides with decoded live formulas.
- [ ] Replace scaffold per-port economy/industry values with verified live data.
- [ ] Remove name-only bridge assumptions for unmapped ROM goods once the full
  good-model migration is ready.
- [ ] Port the Python trade planner logic only after the ROM-side planner is producing
  stable route choices.

---

## Commands

Rebuild the shared ROM trade dataset:

```bash
uv run python scripts/extract_rom_trading_data.py
```

Inspect one port conservatively:

```bash
uv run python scripts/inspect_trade_model.py port \
  --port Seville --economy 100 --industry 0
```

Inspect all possible Seville goods, including locked ones:

```bash
uv run python scripts/inspect_trade_model.py port \
  --port Seville --include-locked
```

Show top static routes from Seville:

```bash
uv run python scripts/inspect_trade_model.py routes \
  --port Seville --include-locked --top 10
```
