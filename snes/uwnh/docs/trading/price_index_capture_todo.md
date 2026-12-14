# Price Index Capture TODO

Capture checklist for decoding the live market-price index system.

This is the **real-ROM replay** TODO, not the TS-port TODO.

---

## Ready Anchors

Use these published states as the starting points for recording:

- `Market_Seville_PriceList_UsableCash65535`
  - buy-side menu anchor
  - patched to `65535` visible gold and `65535` usable cash
- `Market_Seville_FishQuantity_UsableCash65535`
  - buy-quantity prompt anchor
  - patched to `65535` visible gold and `65535` usable cash
- `Market_Seville_SellQuantity_UsableCash65535`
  - sell-quantity prompt anchor
  - patched to `65535` visible gold and `65535` usable cash
  - already carries valid sellable cargo from the recorded porcelain route
- `Lisbon_Dock_0600_UsableCash65535`
  - high-cash free-roam town anchor
  - use when you want to walk somewhere manually before recording
- `Shipyard_Lisbon_NewShipPrompt_UsableCash65535`
  - shipyard new-ship list with `65535` visible gold and usable cash
  - use this if you want to buy a larger ship manually before recording
- `Shipyard_Lisbon_UsedShipPrompt_UsableCash65535`
  - shipyard used-ship list with `65535` visible gold and usable cash
  - useful if the used-ship table offers a better cargo hull than the new-ship list
- `AfterBigShip_Working`
  - Lisbon Rock Salt quantity prompt after the Carrack purchase, repeated
    Rock Salt buys, and a 3-lot sellback
  - currently shows a visible `97%` market icon and decodes to raw
    sub-indices `[45, 46, 54, 46, 41, 50, 48, 47, 47, 47]`

---

## Record First

- [ ] Buy-side volume sweep from `Market_Seville_PriceList_UsableCash65535`
  - record one purchase each at 1 lot, 5 lots, 10 lots
  - use the same commodity each time
  - save states:
    - before quote
    - quantity prompt
    - after purchase
- [ ] Sell-side volume sweep from `Market_Seville_SellQuantity_UsableCash65535`
  - record one sale each at 1 lot, 5 lots, 10 lots if inventory allows
  - same commodity each time
  - save states:
    - before quote
    - quantity prompt
    - after sale
- [ ] Day-drift sweep
  - hold the port/market fixed
  - capture quote at day 0, 1, 2, 5, 10
  - do not trade between captures
- [ ] Trade-then-day sweep
  - make one large buy or sell
  - then record quote again after 1 day and 5 days
- [ ] Investment sweep
  - quote before market investment
  - quote after investment
  - quote after one day passes

Current limitation:
- The scripted Seville buy prompt is validated for `1` lot only.
- Use the raw `--sequence` probe mode to explore multi-lot prompt behavior until the quantity-step rule is decoded.

Confirmed now:
- The settled price-list screen exposes a 10-byte live market-rate block at
  live WRAM `0xBE96..0xBE9F`
- Raw `.state` RAM blocks preserve the same sequence at
  `0x7E96..0x7E9F` before emulator restore
- The visible market icon matches:
  `50 + floor(avg(raw_subindices))`
- `Market_Lisbon_Buy` and `Market_Seville_PriceList` both decode to `100%`
- `AfterBigShip_Working` now decodes to `97%`
- The live market-rate block remains present on market quantity prompts, not
  just on settled price-list screens

---

## RAM Targets To Nab

- [x] The 10 live market sub-indices for the current port
- [ ] The mapping from goods to sub-index bucket
- [ ] The final quote formula from:
  - base market table price
  - live bucket index
  - tax / alliance rules
- [ ] Whether the observed standard-slot fit
  `floor(base_price * (raw_subindex + 69..70) / 100)`
  generalizes outside the current Lisbon/Seville captures
- [ ] Which bytes move immediately on buy volume
- [ ] Which bytes move immediately on sell volume
- [ ] Which bytes move only on day advance
- [ ] Which bytes persist in save data

---

## Useful Commands

Record a new capture from the rich Seville price list:

```bash
./scripts/record.sh Market_Seville_PriceList_UsableCash65535 SAVE_NAME \
  --note 'Record Seville buy-side price-index behavior, then press F6.'
```

Record a buy-quantity branch directly:

```bash
./scripts/record.sh Market_Seville_FishQuantity_UsableCash65535 SAVE_NAME \
  --note 'Record Seville buy quantity behavior, then press F6.'
```

Record a sell-quantity branch directly:

```bash
./scripts/record.sh Market_Seville_SellQuantity_UsableCash65535 SAVE_NAME \
  --note 'Record Seville sell quantity behavior, then press F6.'
```

Inspect the static ROM trade model while recording:

```bash
uv run python scripts/inspect_trade_model.py port \
  --port Seville --include-locked
```

Run an automated quantity sweep from a stable Seville anchor:

```bash
uv run python scripts/market_price_probe.py \
  --label seville_buy_sweep \
  --mode buy \
  --quantities 1,5,10
```

Run an exploratory raw input macro and dump before/after RAM diffs:

```bash
uv run python scripts/market_price_probe.py \
  --label seville_qty_probe \
  --state Market_Seville_FishQuantity_UsableCash65535 \
  --sequence 'UP@3,IDLE@45,UP@3,IDLE@45'
```

---

## Not Safe To Fake Yet

- [ ] Patch arbitrary cargo goods directly into ship holds
  - cargo slot layout is not promoted yet
- [ ] Patch player ship class safely
  - ship/fleet struct fields are not promoted yet
- [ ] Publish a "big ship" save-state variant
  - blocked on the ship-struct mapping, so use the cash-rich shipyard states above and buy one in-game

Optional experiment, not yet repo-verified:

- launch manual play with the cargo-capacity Game Genie trio from
  `docs/cheats/game_genie.md` if you want a temporary oversized hold
  during exploratory recording, but do not treat that as a canonical
  parity fixture until it is validated locally

---

## Exit Condition

This TODO is done when we can explain a live visible market quote as:

`static base price` × `decoded live market-rate formula` + `known tax rule`

and reproduce the quote after:

- repeated buys
- repeated sells
- day advance
- investment
