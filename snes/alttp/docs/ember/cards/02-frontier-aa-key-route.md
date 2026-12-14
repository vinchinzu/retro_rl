# ALTTP frontier 02 · AA toward the Eastern keys

## Premise check

Review handoff is `$EMBER_STATE/alttp/reviewed-a9-edge.json`. The independent reviewer provides this file after a passing power-on A9→AA audit. Check within 35 seconds and stop with `REPORT.md` on failure.

```bash
timeout 35s uv run python - <<'PY'
import hashlib
import json
import os
from pathlib import Path

review = Path(os.environ["EMBER_STATE"]) / "alttp/reviewed-a9-edge.json"
row = json.loads(review.read_text())
assert row["start"] == "NONE" and row["room"] == 0xAA and row["layer"] == 0
assert row["route_goal_ok"] is True and row["clean_chain"] is True
assert all(row[key] == 0 for key in ("desynced", "loads", "writes", "refills", "deaths"))
tape = Path(row["tape"])
assert tape.is_file() and tape.stat().st_size <= 20_000_000
assert hashlib.sha256(tape.read_bytes()).hexdigest() == row["sha256"]
print(tape)
PY
```

Output folder is `$EMBER_OUTPUT`. You may edit only `snes/alttp/maps/room_aa.json`, after its natural replay passes. Put probe code, trace, and any proposed controller under the output folder.

## Steps

1. Read the reviewed AA leave and `snes/alttp/recordings/ember/03-scout-room-survey/ROOMS.md` if present. Run `timeout 35s uv run python snes/alttp/scripts/pin_probe.py Dev_EastWing_continue_aa_20261030 --doors --chests --tiles > "$EMBER_OUTPUT/aa-practice.txt"`. The pin determines which edge to test. Choose a mapped target only after checking the measured slot and room. Give priority to the one doorway toward BA and the required key path.
2. Use the reviewed input tape to reproduce AA from blank-SRAM reset with matching per-frame CRCs and the reviewed AA leave. Extend it by one measured AA edge with a single bounded controller. Use `alttp.opening_route.room_engine.run_room_edge` when the measured map supplies the approach and exact destination. Keep runtime, inputs, and leave report in the output folder. Stop if no legitimate target or valid predecessor is available.
3. Independently replay the candidate from power-on using `alttp.scripts.audit_power_on` primitives and verify its exact destination, control, layer, HP and no key regressions. Preserve the invoked command and raw report. Run each ROM command capped at 90 seconds and remain within a single named sitting.

## Pass check

`route_goal_ok` and `clean_chain` must be true, with zero desyncs, loads, writes, refills and deaths, and the report must name the verified doorway and settled room. Save any map changes after that result with `git diff -- snes/alttp/maps/room_aa.json > "$EMBER_OUTPUT/patch_02.diff"`.

`REPORT.md` table columns are predecessor digest, door slot/type, direction, destination, HP and inventory deltas, replay audit, and evidence path. `NEXT.md` may propose one subsequent key-room transition.
