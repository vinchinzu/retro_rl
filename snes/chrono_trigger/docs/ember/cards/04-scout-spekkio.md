# Scout card 04 · Spekkio entry and clockwise circuit

## Premise check

```bash
timeout 15s bash -c 'test -r "snes/chrono_trigger/custom_integrations/ChronoTrigger-Snes/RoboRecovery.state" && test -r "snes/chrono_trigger/roms/Chrono Trigger.sfc" && test -r "snes/chrono_trigger/docs/ember/cards/01-frontier-gaspar.md"'
```

## Output and edit scope

Write only under `$EMBER_OUTPUT`. Deliver `approach-rows.json`, `approach.log`, `circuit.tsv`, a draft `NEXT.md` with candidate route rows, and `REPORT.md`. Skip the live probe if the short budget expires. No repo edits, state saves, or full replay.

## Steps

1. Run the verified approach and print a compact trace. This check opens the natural practice pin once and has a 75-second wall limit. The JSON candidate is independent of when the frontier card finishes.

```bash
timeout -k 5s 75s env QT_QPA_PLATFORM=offscreen uv run --no-sync python - <<'PY' > "$EMBER_OUTPUT/approach.log"
import json
import os
from pathlib import Path

from snes.chrono_trigger.bot import Runner
from snes.chrono_trigger.dev import describe

out = Path(os.environ["EMBER_OUTPUT"])
card = Path("snes/chrono_trigger/docs/ember/cards/01-frontier-gaspar.md").read_text()
fence = chr(96) * 3
rows = json.loads(card.split(fence + "json", 1)[1].split(fence, 1)[0])
settle = {"control": True, "ready": True, "message": 0}
rows.extend([
    {"id": "EndOfTimeRest", "kind": "talk", "object": 12, "timeout": 2400,
     "goal": dict(settle, location=464, rested=True)},
    {"id": "BucketWarning", "kind": "talk", "object": 9, "timeout": 2600,
     "goal": dict(settle, location=464, story_min=74)},
    {"id": "GasparSpekkio", "kind": "talk", "object": 28, "timeout": 2200,
     "goal": dict(settle, location=464, story_min=75)},
    {"id": "SpekkioRoom", "kind": "exit", "to": 465, "timeout": 2200,
     "via": [[503, 275, "UP"]]},
    {"id": "SpekkioIntro", "kind": "talk", "object": 10, "timeout": 3600,
     "goal": dict(settle, location=465, story_min=76)},
])
(out / "approach-rows.json").write_text(json.dumps(rows, indent=2) + "\n")
r = Runner(state="RoboRecovery", output=out)
try:
    for row in rows:
        result = r.play_row(row)
        s = r.state
        print(row["id"], result.passed, result.reason, result.frames, f"{s.location:03X}",
              f"{s.story:02X}", s.x, s.y, s.party, s.menu, s.message, flush=True)
        assert result.passed
    describe(r, True)
    assert (r.state.location, r.state.story) == (0x1D1, 0x4C)
    assert r.state.control and r.state.ready and not r.state.message
    assert r.state_loads == 1
finally:
    r.env.close()
PY
```

2. Decode the optional local event script once using the same Temporal Redux reference and command as RAM scout 03. Objects 16, 17, 18, 19, and 20 decimal are the five clockwise markers near `(88,223)`, `(24,207)`, `(88,63)`, `(216,127)`, and `(152,255)`. Calculate the event local word addresses from indices `09..0E` and compare them with the map. Make a table of valid order, preceding and resulting counters, potential clipping at each corner, and start/stop coordinates. Interface geometry and script coordinates are candidates until observed.

3. If time permits, use one copy of the bounded approach command with up to six extra `go` rows after `SpekkioIntro`. Set an explicit location/coordinate predicate for each and cap each at 420 in-game frames. Print `r.ram[0x10212:0x1021e:2].hex()` after each row. Stop after one circuit or first failed goal. The event summary at `$7F021C` may advance only after returning to the first marker. Total wall budget for both short emulator checks is 150 seconds. Keep the output as a practice probe.

4. Draft the next frontier card for the smallest useful milestone. Include the exact prerequisite chain, candidate rows, a predicate that distinguishes visiting the room from completing a circuit, and any outstanding test. Candidate award row after the three circuits should verify story 4D and observed active-character magic flags. Decline the optional Spekkio fight in the routing plan.

## Pass check and report

The native Composer approach should reach a settled `1D1/4C` with party `00/01/02`. Verify row order and checks from `approach.log`. The proposed circuit can remain red if the report captures its first failed marker and before/after local bytes.

| Leg | Waypoint | Script local before → after | Observation or hypothesis | Next test |
|---|---|---|---|---|
