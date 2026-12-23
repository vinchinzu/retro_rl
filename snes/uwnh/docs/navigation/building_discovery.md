# Building Discovery Workflow

Buildings are found by their signs on the live 32×32 town tilemap
(`find_building_doors` in `town_nav.py`), so no per-port sweep is needed.

## Direct Trade Corridor Summary

To inspect a source port, destination port, and the best matching goods in one
step:

```bash
./run_bot.sh plan-trade-route \
  --from-port Athens \
  --to-port Istanbul \
  --include-locked
```

This combines:

- the world-map sailing route from `plan-route`
- the ROM trade model's source -> target sellback prices

## Current Athens / Istanbul Findings

- `sail_to_athens.state` is an **Athens dock** anchor at `5:00 AM`.
  - A short `RIGHT` then `UP` enters the harbor/helper building.
  - A farther-right `UP` hits a closed building dialogue, which is useful for
    opening-hours checks.
- `athens_buy_art.state` is actually an **Istanbul outdoor** anchor at `8:00 AM`.
  - Standing still then `UP` enters the harbor helper.
  - Moving left first, then `UP`, enters the Istanbul market/head-trader branch.
