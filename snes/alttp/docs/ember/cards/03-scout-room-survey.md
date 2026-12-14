# ALTTP scout 03 · A9, AA and BA room survey

## Premise check

```bash
test -r snes/alttp/maps/room_a9.json &&
test -r snes/alttp/custom_integrations/Zelda3-Snes/Dev_EastWing_continue_aa_20261030.state &&
test -r snes/alttp/custom_integrations/Zelda3-Snes/Dev_EastWing_continue_ba_20261030.state
```

On failure, document the missing path in `REPORT.md` and stop. Write only under `$EMBER_OUTPUT`.

## Steps

1. Read `snes/alttp/maps/room_a9.json`, `snes/alttp/docs/routes/eastern_ROUTE.md` and the three pin provenance files. Capture each live probe separately, retaining failures and the exact commands.

```bash
for row in A9:Dev_B9PowerOnA9_20261025 AA:Dev_EastWing_continue_aa_20261030 BA:Dev_EastWing_continue_ba_20261030; do
  room=${row%%:*}
  pin=${row#*:}
  timeout 35s uv run python snes/alttp/scripts/pin_probe.py "$pin" --doors --chests --tiles > "$EMBER_OUTPUT/$room.txt" 2>&1
done
```

2. Write `ROOMS.md`. For each door in each room, record slot, type, direction, reported destination, layer, plausible approach, and the first blocker. Separate live fields from map-era guesses inside the evidence column. Include chest slots, sprites, the nearest danger, stairs and one endpoint predicate for the next legal room. If the order of rooms disagrees with the historical plan, give both sources and favor direct pin observations when choosing what to retest.
3. Draft `NEXT.md` for one bounded candidate out of AA. Include the exact pin and command for development, a leave predicate with layer and coordinates, and the power-on prerequisite. Keep positions in the proposed map data when an approach is measured.

## Pass check

```bash
for room in A9 AA BA; do rg -q "room=0x00$room" "$EMBER_OUTPUT/$room.txt" || exit 1; done
test -s "$EMBER_OUTPUT/ROOMS.md" && test -s "$EMBER_OUTPUT/NEXT.md"
```

`REPORT.md` table columns are room, provenance, verified doorway facts, next goal, and limitation.
