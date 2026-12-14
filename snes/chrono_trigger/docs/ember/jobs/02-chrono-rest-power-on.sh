#!/usr/bin/env bash
set -euo pipefail
timeout --kill-after=15s 70m uv run --no-sync python -u - <<'PY'
import json
import os
from pathlib import Path

from snes.chrono_trigger.bot import Runner, load_rows
from snes.chrono_trigger.ram import word
from snes.chrono_trigger.route import ROUTE

out = Path(os.environ["EMBER_OUTPUT"])
prior = out.parent / "02-frontier-rest"
proof = json.loads((prior / "proof/report.json").read_text())
extension = load_rows(prior / "rest-rows.json")
assert proof["route_passed"] and proof["start_state"] == "RoboRecovery"
assert proof["state_loads"] == 1 and proof["mid_run_state_loads"] == proof["ram_writes"] == 0
assert ROUTE[-1]["id"] == "RoboRecovery"
assert [row["id"] for row in extension] == [
    "GasparPartyPrompt", "GasparPartyKeep", "GasparGuidance", "EndOfTimeRest",
]

runner = Runner(output=out / "route")
runner.save_pin = lambda name: None
print("Running the End of Time extension from reset.")
assert runner.run([{**row, "pin": False} for row in [*ROUTE, *extension]])
report = json.loads((out / "route/report.json").read_text())
assert report["start_state"] is None
assert report["state_loads"] == report["mid_run_state_loads"] == report["ram_writes"] == 0
state = runner.state
assert (state.location, state.story, state.party) == (0x1D0, 0x49, (0, 1, 2))
assert state.control and state.ready and not (state.menu or state.message or state.battle)
for pc in state.party:
    offset = 0x50 * pc
    assert word(runner.ram, 0x2603 + offset) == word(runner.ram, 0x2605 + offset)
    assert word(runner.ram, 0x2607 + offset) == word(runner.ram, 0x2609 + offset)

replay = Runner(output=out / "replay")
replay.save_pin = lambda name: None
print(f"Reset route passed in {runner.frame} frames. Replaying its input tape.")
assert replay.run(load_rows(out / "route/inputs.json"))
audit = json.loads((out / "replay/report.json").read_text())
assert audit["state_loads"] == audit["mid_run_state_loads"] == audit["ram_writes"] == 0
assert replay.frame == runner.frame and replay.state == state
assert replay.battle_events == runner.battle_events
print(f"Reset replay matched the full party recovery at frame {replay.frame}.")
PY
