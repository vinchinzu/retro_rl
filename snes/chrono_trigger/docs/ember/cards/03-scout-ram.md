# Scout card 03 · End of Time RAM predicate map

## Premise check

```bash
timeout 15s bash -c 'test -r "$EMBER_BASE/snes/chrono_trigger/recordings/route-factory/report.json" && test -r "$EMBER_BASE/snes/chrono_trigger/refs/temporal-redux/sourcefiles/jetsoftime/ctevent.py" && test -r "snes/chrono_trigger/roms/Chrono Trigger.sfc"'
```

## Output and edit scope

Write only under `$EMBER_OUTPUT`. Deliver `predicate-map.md`, two event listings, and `REPORT.md`. This is read-only with respect to source, pins, and existing recordings.

## Steps

1. Decode the two local event scripts. Preserve text so a reviewer can locate each object and opcode.

```bash
export PYTHONPATH="$EMBER_BASE/snes/chrono_trigger/refs/temporal-redux/sourcefiles"
timeout 20s env QT_QPA_PLATFORM=offscreen uv run --no-sync python -m snes.chrono_trigger.dev script 0x1D0 > "$EMBER_OUTPUT/eot-event.txt"
timeout 20s env QT_QPA_PLATFORM=offscreen uv run --no-sync python -m snes.chrono_trigger.dev script 0x1D1 > "$EMBER_OUTPUT/spekkio-event.txt"
jq '{frames, start_state, state_loads, mid_run_state_loads, ram_writes, tail: .rows[-1]}' "$EMBER_BASE/snes/chrono_trigger/recordings/route-factory/report.json" > "$EMBER_OUTPUT/verified-entry.json"
```

2. Search the event logs for `Assign Storyline`, calls in objects `0C`, `18`, `19`, and `1C` in `eot-event.txt`, then objects `09`, `0A`, and `10..14` in `spekkio-event.txt`. Use `docs/ram_map.md`, `ram.py` and the event opcode reference in ChronoRET to decode read-only observations. Confirm local variable addresses by the existing Zabie formula `$7F0200 + 2 * index`.

3. Produce table rows for Gaspar's menu visit and party restoration, the light-pillar rest, the bucket warning (avoid taking the Lavos option), the Spekkio door and intro, lap progress, and magic learned. For each, give the event object/opcode evidence, bus address or observed field, expected prior and success values, a false-positive risk, and the least expensive follow-up observation. Candidate magic flags in `$7F01E0` and story 4D require live confirmation. The initialized local lap fields are `$7F0212/14/16/18/1A`, with summary at `$7F021C`. Add the existing party, control, and menu fields to the table so transient phases can be distinguished from settled leave predicates.

4. Compare with `cards/01-frontier-gaspar.md` and `cards/02-frontier-rest.md`. Explain exactly which predicates use existing keys and which would need a new observation or a bounded coordinate sequence. Mark every item as live-observed, static evidence, or hypothesis and cite the local path and object number. Keep a draft edit to `docs/ram_map.md` in the output only if the report distinguishes those evidence classes.

## Pass check and report

Require both event decoders to exit zero and nonempty listings. Check the last verified row and zero-write/reset fields with `jq -e '.tail.id == "RoboRecovery" and .tail.passed and .state_loads == 0 and .mid_run_state_loads == 0 and .ram_writes == 0' "$EMBER_OUTPUT/verified-entry.json"`. The scout may report unverified hypotheses. No emulator loop is required.

| Stage | Address or field | Before → after | Evidence class | Evidence and next observation |
|---|---|---|---|---|
