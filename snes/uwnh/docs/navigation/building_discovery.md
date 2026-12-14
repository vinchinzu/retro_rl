# Building Discovery Workflow

Use the discovery helpers before recording ad hoc movement macros.

## Outdoor Building Sweep

From an outdoor town/dock anchor, sweep reachable left/right spots and probe
common entry actions:

```bash
PYTHONPATH=.. uv run python scripts/discover_port_buildings.py \
  --state athens_buy_art \
  --label istanbul_outdoor_sweep
```

This writes:

- `debug_ram/building_discovery/<label>/summary.json`
- `debug_screens/building_discovery/<label>/...png`

The summary records:

- reachable outdoor positions
- which `UP` / `A` probes changed state
- the resulting RAM signature for each discovered entry
- optional follow-up clerk/menu screenshots after walking to the counter

## Direct Trade Corridor Summary

To inspect a source port, destination port, and the best matching goods in one
step:

```bash
PYTHONPATH=.. uv run python uwnh_bot.py plan-trade-route \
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

These findings came from the new discovery utility rather than hand-written
one-off probes, and the integration tests now assert those branches exist.
