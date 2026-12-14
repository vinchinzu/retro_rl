# ALTTP scout 06 · Armos and pendant acceptance

## Premise check

```bash
test -r snes/alttp/docs/routes/eastern_ROUTE.md &&
test -r snes/alttp/dungeon/bosses/armos_knights.py &&
test -r snes/alttp/custom_integrations/Zelda3-Snes/Whatif_Eastern_armos.provenance.json
```

On failure, report missing paths and stop. Write only under `$EMBER_OUTPUT`. This is a source and existing-evidence review with no ROM execution.

## Steps

1. Read `snes/alttp/docs/routes/eastern_ROUTE.md`, `snes/alttp/dungeon/bosses/armos_knights.py`, `snes/alttp/ram.py`, `snes/alttp/dungeon/route_data/eastern.yaml`, the Armos development provenance and the relevant tests found by `rg -n 'armos|pendant' snes/alttp/tests`. Save relevant exact references to `SOURCES.txt` with `rg -n`.
2. Write `BOSS_PLAN.md` for a future clean boss row. Document the proof required immediately before the door, the access flag path, current arrows and recovery policy, the six enemy phases and the known start-position shot failure, and the objective prize receipt check. Distinguish heart pickup from pendant receipt using `$F374 & 0x04` and the relevant measured controls. Include target room, valid HP/control and a fallback plan grounded in available items instead of any RAM writes or refill. Where the isolated test used pre-poked bow/arrows, state exactly what that did establish and what must be measured anew.
3. Add a compact review matrix for four outcomes. Cover blocked boss access, fight clear with the pendant timer still active, character defeat and verified pendant receipt. For each outcome show the evidence and appropriate result. Draft a future card under `NEXT.md` if a verified predecessor is still missing.

## Pass check

```bash
test -s "$EMBER_OUTPUT/SOURCES.txt" &&
test -s "$EMBER_OUTPUT/BOSS_PLAN.md" &&
rg -q 'F374' "$EMBER_OUTPUT/BOSS_PLAN.md" &&
rg -q '0x04' "$EMBER_OUTPUT/BOSS_PLAN.md"
```

`REPORT.md` table columns are condition, evidence path, observed support, missing natural evidence, and proposed audit predicate.
