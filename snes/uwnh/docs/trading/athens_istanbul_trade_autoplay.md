# Athens <-> Istanbul Trade Autoplay Checklist

Goal: promote the current replayable sea-navigation layer into a full
`Athens -> Istanbul -> Athens` trade loop for `Art` and `Carpet`.

## What is already reusable

- Replayable Lisbon departure chunks now exist in code:
  - dock -> harbor
  - harbor -> supply
  - buy default supplies
  - cast off into a validated free-sailing signature
- World-map route planning now works off the local
  `debug_maps/external_refs/world_map_fatratknight_2160x1080.png` reference.
- `./run_bot.sh autoplay ...` runs under `PlaySession`, so human takeover and
  resume are already live:
  - keyboard: backquote `` ` ``
  - controller: `L + R + SELECT`

## Missing canonical states

- `Athens_Dock`
  - outdoor dock/town overview anchor with no dialogue active
- `Athens_Harbor_Menu`
  - stable `Sail / Supply / Moor` harbor branch
- `Athens_Harbor_Supply`
  - supply prompt with known visible food/water values
- `Athens_Market_Menu`
  - stable market desk or goods-list branch
- `Athens_Market_Art_Buy`
  - deterministic buy branch for `Art`
- `WorldMap_Near_Athens`
  - at-sea launch state after leaving Athens
- `WorldMap_Approach_Istanbul`
  - reusable approach anchor near Istanbul for docking validation
- `Istanbul_Harbor_Menu`
  - stable harbor menu after arrival
- `Istanbul_Market_Menu`
  - stable market branch for sell/buy automation
- `Istanbul_Market_Art_Sell`
  - deterministic sell branch for `Art`
- `Istanbul_Market_Carpet_Buy`
  - deterministic buy branch for `Carpet`
- `Athens_Market_Carpet_Sell`
  - deterministic sell branch for the return leg

## Missing replayable tasks

- `athens_dock_to_harbor`
- `athens_harbor_to_supply`
- `athens_buy_default_supplies`
- `athens_cast_off`
- `istanbul_dock_or_harbor_entry`
- `istanbul_market_sell_art`
- `istanbul_market_buy_carpet`
- `athens_market_sell_carpet`

Record these with:

```bash
./scripts/record.sh FROM_STATE SAVE_NAME --note '...'
uv run python scripts/record_menu_sequence.py --action ACTION --state STATE --note '...'
```

## Validation order

1. Validate Athens departure the same way Lisbon is validated now:
   - harbor menu reachable
   - supplies bought
   - cast-off reaches free-sailing signature
2. Validate docking near Istanbul:
   - route reaches approach water
   - repeated dock attempts enter Istanbul reliably
3. Validate market legs one branch at a time:
   - buy `Art` in Athens
   - sell `Art` in Istanbul
   - buy `Carpet` in Istanbul
   - sell `Carpet` in Athens
4. Only then wire the full trade loop as one autoplay mission.

## Current ROM-side expectation

Static ROM trade data already says:

- `Athens -> Istanbul` with `Art`: `buy=310`, `sell=400`, `profit=90`
- `Istanbul -> Athens` with `Carpet`: `buy=210`, `sell=300`, `profit=90`

The remaining work is branch capture and replay validation, not route selection.
