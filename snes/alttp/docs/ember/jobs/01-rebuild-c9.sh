#!/usr/bin/env bash
set -euo pipefail
audit='from alttp.scripts import audit_power_on as a; a.save_end = lambda *args: None; raise SystemExit(a.main())'
prefix=snes/alttp/recordings/clean_escape_20261002/controller.tape.npz
test -s "$prefix"
timeout --kill-after=10s 6m uv run --no-sync python -c "$audit" controller \
  --prefix-tape "$prefix" --through eastern_entry --no-survival --out "$EMBER_OUTPUT/c9-controller.json"
timeout --kill-after=10s 4m uv run --no-sync python -c "$audit" replay \
  --tape "$EMBER_OUTPUT/c9-controller.tape.npz" --out "$EMBER_OUTPUT/c9-replay.json"
uv run --no-sync python - "$EMBER_OUTPUT/c9-replay.json" <<'PY'
import json
import sys
from pathlib import Path

row = json.loads(Path(sys.argv[1]).read_text())
assert row["start"] == "NONE" and row["route_goal_ok"] and row["clean_chain"]
assert row["final"]["room_base_id"] == 0xC9 and row["desynced"] == 0
assert row["audit"]["set_state"] == row["audit"]["writes"] == 0
PY
