# Frontier card 01 · Gaspar's first guidance

## Premise check

From the worktree root, run this bounded, read-only provenance check.

```bash
timeout 25s uv run --no-sync python - <<'PY'
import hashlib
import json

from retro_harness.env import read_state_bytes
from snes.chrono_trigger.bot import GAME, ROM
from snes.chrono_trigger.route import ROUTE

pin = GAME.state_path("RoboRecovery")
provenance = json.loads(pin.with_suffix(".provenance.json").read_text())
assert ROM.is_file()
assert ROUTE[-1]["id"] == "RoboRecovery"
assert provenance["start_state"] is None
assert provenance["state_loads"] == provenance["ram_writes"] == 0
assert provenance["frames"] == 445242
assert hashlib.sha256(read_state_bytes(pin)).hexdigest() == provenance["state_sha256"]
assert (provenance["snapshot"]["location"], provenance["snapshot"]["story"]) == (0x1D0, 0x48)
print("Natural RoboRecovery pin and ROM verified")
PY
```

## Output and edit scope

Write `gaspar-rows.json`, `proof/`, `patch_01.diff` and `REPORT.md` under `$EMBER_OUTPUT`. You may temporarily edit only `snes/chrono_trigger/route.py` and `snes/chrono_trigger/tests/test_opening_rom.py`. Use the exact candidate below. These three row boundaries capture a single interaction. The existing Composer has separate primitives for field dialogue, menu cancel, and resumed dialogue.

## Steps

1. Save this exact JSON in `$EMBER_OUTPUT/gaspar-rows.json`.

```json
[
  {"id":"GasparPartyPrompt","kind":"talk","object":28,"via":[[392,255,"DOWN"],[376,271,"RIGHT"]],"timeout":4000,"goal":{"location":464,"story":72,"menu":true}},
  {"id":"GasparPartyKeep","kind":"press","buttons":["B"],"pulse":true,"frames":1,"timeout":1200,"goal":{"location":464,"menu":false,"message":7}},
  {"id":"GasparGuidance","kind":"confirm","timeout":2600,"goal":{"location":464,"story_min":73,"control":true,"ready":true,"message":0}}
]
```

2. Run this native Composer check for at most 90 seconds. Limit the card to two such short tries. The wrapper suppresses output pin creation and preserves the exact controller tape.

```bash
timeout -k 5s 90s env QT_QPA_PLATFORM=offscreen uv run --no-sync python - <<'PY'
import json
import os
from pathlib import Path

from snes.chrono_trigger.bot import Runner, load_rows

out = Path(os.environ["EMBER_OUTPUT"])
r = Runner(state="RoboRecovery", output=out / "proof")
r.save_pin = lambda name: None
assert r.run(load_rows(out / "gaspar-rows.json"))
s = r.state
assert (s.location, s.story, s.party) == (0x1D0, 0x49, (0, 1, 2))
assert s.control and s.ready and not (s.menu or s.message or s.battle)
report = json.loads((out / "proof/report.json").read_text())
assert report["state_loads"] == 1
assert report["mid_run_state_loads"] == report["ram_writes"] == 0
PY
```

3. On green, back up only the allowed source files to `$EMBER_OUTPUT/source-before/`. Append the three rows to `FUTURE` in `route.py`. In `test_power_on_route_clears_factory_and_replays`, slice the test's route to include rows through the existing `RoboRecovery` checkpoint before using the existing pin-disabled comprehension. Keep every assertion and the exact tape replay. Run `git diff --check -- snes/chrono_trigger/route.py snes/chrono_trigger/tests/test_opening_rom.py` and `timeout 30s env QT_QPA_PLATFORM=offscreen uv run --no-sync pytest snes/chrono_trigger/tests -m rom --collect-only -q`. Save the diff for these two files to `$EMBER_OUTPUT/patch_01.diff` and restore both files from the backups. If a check fails, restore the files and report the evidence without a patch.

4. Explain how the first blocked approach at the arrival platform differs from a closed door or missing script event. Use the two waypoints, object 28, party menu and message byte evidence. Explain why the story predicate alone would fail to preserve party order.

## Pass check and report

The short check must pass all three rows, keep party `00/01/02`, and reach a settled field at `1D0/49` with one initial practice pin load and zero mid-run state loads or RAM writes. A completed candidate also needs a nonempty patch and successful collect-only check. The separate scheduler job or morning review reruns the full ROM suite and power-on route with the patch.

| Row | Goal | Observed mode/location/story/party | Frames | Evidence |
|---|---|---|---:|---|

Write the final report even if the premise or ROM check is red. Leave a `NEXT.md` only for a concrete unresolved issue.
