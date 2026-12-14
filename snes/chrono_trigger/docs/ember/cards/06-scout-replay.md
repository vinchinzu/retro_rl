# Scout card 06 · Power-on replay evidence and scheduled ROM baseline

## Premise check

Check that the known reset-to-factory artifacts exist.

```bash
timeout 15s bash -c 'dir="$EMBER_BASE/snes/chrono_trigger/recordings/route-factory"; test -r "$dir/report.json" && test -r "$dir/inputs.json" && test -r "$dir/battles.json"'
```

## Output and edit scope

Write only under `$EMBER_OUTPUT`. Deliver `baseline.json`, `replay-review.md`, and `REPORT.md`. The initial trusted scheduler job lives in the sibling evidence folder `00-chrono-rom-baseline`. Inspect it once and record the observed state. Do not wait or submit a duplicate job.

## Steps

1. Derive a compact ledger from the existing route report and tape. Check that their frame counts and the ordered milestones match.

```bash
timeout 30s uv run --no-sync python - <<'PY' > "$EMBER_OUTPUT/baseline.json"
import hashlib
import json
import os
from pathlib import Path

root = Path(os.environ["EMBER_BASE"]) / "snes/chrono_trigger/recordings/route-factory"
report = json.loads((root / "report.json").read_bytes())
tape_bytes = (root / "inputs.json").read_bytes()
tape = json.loads(tape_bytes)
rows = report["rows"]
assert report["continuous_from_power_on"] and report["route_passed"]
assert report["state_loads"] == report["mid_run_state_loads"] == report["ram_writes"] == 0
assert report["frames"] == sum(row["frames"] for row in tape) == 445242
assert len(rows) == 218 and all(row["passed"] for row in rows)
assert rows[-1]["id"] == "RoboRecovery"
assert report["final"]["location"] == 464 and report["final"]["story"] == 72
print(json.dumps({"rows": len(rows), "frames": report["frames"], "input_packets": len(tape),
                 "tape_sha256": hashlib.sha256(tape_bytes).hexdigest(),
                 "checkpoints": {
                     stage: next(r for r in rows if r["id"] == stage)
                     for stage in ("Guardian", "BikeKey", "RSeries", "RoboRecovery")}}, indent=2))
PY
```

2. Read the last 35 lines of the scheduler's baseline log if present, then check its result marker. Record whether tests finished, how many passed if available, and the job path. Store the extract in `scheduled-baseline.log`.

```bash
jobdir="$(dirname "$EMBER_OUTPUT")/00-chrono-rom-baseline"
if test -r "$jobdir/attempt-1.log"; then
    tail -35 "$jobdir/attempt-1.log" > "$EMBER_OUTPUT/scheduled-baseline.log"
fi
if test -r "$jobdir/.done"; then
    cat "$jobdir/.done"
fi
```

3. Read the existing ROM test and inspect the stored battle log for Guardian and all six R-Series zero-HP evidence. Check that the historical ROM test both resets and replays the resulting tape. Record which assertions protect real predecessor continuity and which gate is still needed for any new candidate.

4. Write an exact review recipe for the next cumulative patch. First run the original factory ROM baseline, then verify patched full `ROUTE` from power-on via `Runner.run` with every row pin suppressed. Use `load_rows` to replay the resulting tape from a fresh Runner with zero loads, compare final state and battle traces, and check the new milestone row. Show the exact report and audit JSON checks to run. Estimated validation exceeds ten minutes, so leave the command as evidence for the scheduler or reviewer. Keep the baseline and candidate state claims separate.

## Pass check and report

The ledger command must complete successfully. State whether the live baseline job is green, red, or pending based on its recorded output. Identify the next candidate event predicate needed before clean Bronze promotion.

| Claim | Existing artifact | Scheduler result | Missing candidate evidence |
|---|---|---|---|
