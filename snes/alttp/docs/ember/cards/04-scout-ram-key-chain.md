# ALTTP scout 04 · Eastern key and inventory evidence

## Premise check

```bash
test -r snes/alttp/ram.py &&
test -r snes/alttp/custom_integrations/Zelda3-Snes/Dev_EastWing_continue_keypot_20261030.state &&
test -r snes/alttp/custom_integrations/Zelda3-Snes/Dev_EastWing_continue_key_20261030.state &&
test -r snes/alttp/custom_integrations/Zelda3-Snes/Dev_EasternBigKey20261030.state
```

On failure, report the missing path and stop. Write only under `$EMBER_OUTPUT`.

## Steps

1. Read `snes/alttp/ram.py`, `snes/alttp/docs/routes/eastern_ROUTE.md` and each selected pin's `.provenance.json`. In one local snapshot command, emit measured values and provenance kinds. Use the result to distinguish a small key acquired in play from inherited or write-poked inventory. Do not load any Whatif pin.

```bash
timeout 60s uv run python - > "$EMBER_OUTPUT/key-pin-snapshots.json" <<'PY'
import json
from dataclasses import asdict
from pathlib import Path

from alttp.ram import read_inventory, read_snapshot, snapshot_to_diag
from alttp.scripts.pin_probe import open_pin

pins = (
    "Dev_B9PowerOnA9_20261025", "Dev_EastWing_continue_keypot_20261030",
    "Dev_EastWing_continue_key_20261030", "Dev_EastWing_continue_b8_entry_20261030",
    "Dev_EastWing_continue_b8_20261030", "Dev_EasternBigKey20261030",
)
root = Path("snes/alttp/custom_integrations/Zelda3-Snes")
rows = []
for pin in pins:
    env = open_pin(pin)
    try:
        ram = env.get_ram()
        provenance = json.loads((root / f"{pin}.provenance.json").read_text())
        rows.append({"pin": pin, "provenance": provenance,
                     "inventory": asdict(read_inventory(ram)),
                     "snapshot": snapshot_to_diag(read_snapshot(ram))})
    finally:
        env.close()
print(json.dumps(rows, indent=2))
PY
```

2. In `KEY_CHAIN.md` compare bow, arrows, lamp, magic, HP, normal keys, big-key word, pendant bits and story invariants across A9, the keypot pair and both B8 rows. Cite field constants or the relevant inventory mapping. Show hex and bitmask deltas. Identify which comparisons lack a CRC-joined input tape and which single live event would establish each claim. Give one measurable small-key event and one big-key event with preconditions.
3. Check the `dungeon/route_data/eastern.yaml` and `z3-json-data/regions/dungeons/eastern/main.json` requirements. Explain any room or item gaps between these static references and the live evidence before recommending a next room. Save the commands and paths another agent can reuse.

## Pass check

```bash
uv run python - "$EMBER_OUTPUT/key-pin-snapshots.json" <<'PY'
import json
import sys
from pathlib import Path

rows = json.loads(Path(sys.argv[1]).read_text())
assert len(rows) == 6
assert all(row["inventory"] and row["snapshot"] and row["provenance"]["kind"] != "poke" for row in rows)
PY
test -s "$EMBER_OUTPUT/KEY_CHAIN.md"
```

`REPORT.md` table columns are transition, RAM fields, before, after, provenance, and verification gap.
