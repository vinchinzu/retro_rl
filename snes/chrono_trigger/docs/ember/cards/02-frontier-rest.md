# Frontier card 02 · End of Time recovery

## Premise check

Run this check in under 30 seconds. The previous candidate must have a green practice proof and a proposed patch. The review still owns promotion.

```bash
timeout 25s uv run --no-sync python - <<'PY'
import json
import os
from pathlib import Path

prior = Path(os.environ["EMBER_OUTPUT"]).parent / "01-frontier-gaspar"
report = json.loads((prior / "proof/report.json").read_text())
assert (prior / "patch_01.diff").stat().st_size > 0
assert report["route_passed"] and report["start_state"] == "RoboRecovery"
assert report["state_loads"] == 1
assert report["mid_run_state_loads"] == report["ram_writes"] == 0
assert report["rows"][-1]["id"] == "GasparGuidance"
assert report["final"]["location"] == 464 and report["final"]["story"] == 73
print("Gaspar predecessor proof available")
PY
```

## Output and edit scope

Write `rest-rows.json`, `proof/`, `rest-stock.json`, `patch_02.diff` and `REPORT.md` to `$EMBER_OUTPUT`. You may temporarily edit only `snes/chrono_trigger/route.py` and `snes/chrono_trigger/tests/test_opening_rom.py`. Begin at the same real `RoboRecovery` pin and replay the accepted Gaspar sequence without resetting. From that live predecessor, only the new recovery row is in scope.

## Steps

1. Create the exact combined practice route. This command changes only the card's output.

```bash
timeout 20s uv run --no-sync python - <<'PY'
import json
import os
from pathlib import Path

out = Path(os.environ["EMBER_OUTPUT"])
prior = out.parent / "01-frontier-gaspar"
rows = json.loads((prior / "gaspar-rows.json").read_text())
assert [r["id"] for r in rows] == ["GasparPartyPrompt", "GasparPartyKeep", "GasparGuidance"]
rows.append({"id": "EndOfTimeRest", "kind": "talk", "object": 12, "timeout": 2400,
             "goal": {"location": 464, "rested": True, "control": True, "ready": True, "message": 0}})
(out / "rest-rows.json").write_text(json.dumps(rows, indent=2) + "\n")
PY
```

2. Run the Composer once. Limit any retry to a second 90-second attempt.

```bash
timeout -k 5s 90s env QT_QPA_PLATFORM=offscreen uv run --no-sync python - <<'PY'
import json
import os
from pathlib import Path

from snes.chrono_trigger.bot import Runner, load_rows
from snes.chrono_trigger.ram import word

out = Path(os.environ["EMBER_OUTPUT"])
r = Runner(state="RoboRecovery", output=out / "proof")
r.save_pin = lambda name: None
inventory_ids = (0xBD, 0xBE, 0xC0, 0xC7, 0xC8)
old_stock = {f"{i:02X}": r.stock(i) for i in inventory_ids}
old_gold = r.state.gold
assert r.run(load_rows(out / "rest-rows.json"))
s = r.state
resources = {
    str(pc): [word(r.ram, addr + 0x50 * pc) for addr in (0x2603, 0x2605, 0x2607, 0x2609)]
    for pc in s.party
}
stock = {f"{i:02X}": r.stock(i) for i in inventory_ids}
(out / "rest-stock.json").write_text(json.dumps({"party_hp_maxhp_mp_maxmp": resources,
                                                 "before": old_stock, "after": stock,
                                                 "gold": s.gold}, indent=2) + "\n")
assert (s.location, s.story, s.party) == (0x1D0, 0x49, (0, 1, 2))
assert all(hp == max_hp and mp == max_mp for hp, max_hp, mp, max_mp in resources.values())
assert stock == old_stock and s.gold == old_gold
assert r.state_loads == 1
PY
```

3. On green, back up the allowed source files first. Produce a cumulative patch with the exact three prior rows and the new recovery row appended to `FUTURE`, keeping the original ROM test sliced through `RoboRecovery`. Run `git diff --check -- snes/chrono_trigger/route.py snes/chrono_trigger/tests/test_opening_rom.py` and `timeout 30s env QT_QPA_PLATFORM=offscreen uv run --no-sync pytest snes/chrono_trigger/tests -m rom --collect-only -q`. Save the diff only for those files to `$EMBER_OUTPUT/patch_02.diff`. Restore both files from the backups on all outcomes. The reviewer uses this cumulative patch by itself against the original checkout.

4. Explain why the HP/MP rest predicate and post-row per-character resource read check different aspects of recovery. Keep inventory purchases and Spekkio navigation for subsequent cards.

## Pass check and report

Require the new row and all three predecessor rows to pass in the same short run. Confirm the final state is settled at `1D0/49` with all active members recovered, the original party order, 3613 gold, unchanged consumables, one initial practice pin load, and zero mid-run loads or RAM writes. Use `proof/report.json` and `rest-stock.json` as evidence. The cumulative patch needs the separate reset-to-candidate ROM review.

| Row | Initial state | Leave predicate | Observed result | Evidence |
|---|---|---|---|---|

Report missing prerequisites, red checks, and outstanding review work in `REPORT.md`.
