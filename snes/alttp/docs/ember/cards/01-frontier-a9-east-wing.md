# ALTTP frontier 01 · A9 to AA

## Premise check

```bash
test -s snes/alttp/custom_integrations/Zelda3-Snes/Dev_B9PowerOnA9_20261025.state &&
test -r snes/alttp/custom_integrations/Zelda3-Snes/rom.sfc &&
timeout 35s uv run python snes/alttp/scripts/pin_probe.py Dev_B9PowerOnA9_20261025 --doors --chests > "$EMBER_OUTPUT/a9-entry.txt" &&
rg -q 'room=0x00A9' "$EMBER_OUTPUT/a9-entry.txt"
```

On failure, capture the failing command and stop after `REPORT.md`. Output folder is `$EMBER_OUTPUT`. You may edit only `snes/alttp/maps/room_a9.json`, and only after the natural replay below passes. Put investigation code and traces in the output folder.

## Steps

1. Read `snes/alttp/maps/room_a9.json`, `snes/alttp/docs/routes/eastern_ROUTE.md`, and both `Dev_B9PowerOnA9_20261025.provenance.json` and `Dev_EastWing_continue_aa_20261030.provenance.json`. The older map says the east shutter was unwalked. The later east-wing probe records an A9→AA development candidate. In `EVIDENCE.md`, list what would reconcile the two and what still depends on recreating the continuous tape.
2. Save the following as `$EMBER_OUTPUT/probe_a9_aa.py`. It reproduces the `enter_aa` input sequence preserved in the prior local bytecode and measures the leave independently. The pass criteria are fixed by that probe. Run once with `timeout 90s uv run python "$EMBER_OUTPUT/probe_a9_aa.py" > "$EMBER_OUTPUT/a9-aa.json" 2> "$EMBER_OUTPUT/a9-aa.stderr"`.

```python
import json
from dataclasses import asdict

from alttp.primitives import lift, throw
from alttp.ram import read_inventory, read_snapshot, snapshot_to_diag
from alttp.scripts.pin_probe import hold_press, open_pin


def glance(env, action):
    ram = env.get_ram()
    return {"action": action, "snapshot": snapshot_to_diag(read_snapshot(ram)),
            "inventory": asdict(read_inventory(ram))}


env = open_pin("Dev_B9PowerOnA9_20261025")
trace = [glance(env, "entry")]
blocker = None
try:
    for action in ("UP:100", "RIGHT:128", "UP:20", "RIGHT:20"):
        hold_press(env, action)
        trace.append(glance(env, action))
    for primitive in (lift, throw):
        result = primitive(env)
        trace.append(glance(env, primitive.__name__))
        if not result.ok:
            raise RuntimeError(f"{primitive.__name__} failed: {result}")
    for action in ("RIGHT:26", "NONE:50", "LEFT:1", "UP:46", "RIGHT:180", "NONE:60"):
        hold_press(env, action)
        trace.append(glance(env, action))
except RuntimeError as exc:
    blocker = str(exc)
finally:
    final = read_snapshot(env.get_ram())
    env.close()

ok = (blocker is None and final.room_base_id == 0xAA and final.layer == 0
      and final.has_control and final.hp == 32)
print(json.dumps({"source": "development_pin", "ok": ok, "blocker": blocker,
                  "trace": trace}, indent=2))
raise SystemExit(0 if ok else 1)
```

3. Check `test -s "$EMBER_BASE/snes/alttp/recordings/b9_exit_20261025/power_on.tape.npz"`. If absent, report the development result and cite card 05 for the recovery path. If present, verify its SHA-256 against `15416156acfeda12cd92669fe0f442a860fffd8c967a5a790b7ab8195e359dbe`. One real predecessor replay may run only when both this digest and the tape metadata match the documented source. Reuse `alttp.scripts.audit_power_on` primitives to start with blank SRAM, verify each of the 47,930 input-frame CRCs from core reset and the original A9 leave, append this one room's recorded inputs, then independently replay the candidate with the AA leave predicate above. The stock `room_engine.py run` loads a pin, and the stock `audit_power_on.py` does not register `eastern_a9`. Preserve the audit and the actual test invocation. Stop within the sitting limit and record any unavailable machinery as a blocker.

## Pass check

The local probe checks the AA leave itself. Record its exit and first changed room. Publish no patch for pin-only results. If the independent power-on replay verifies the original A9 leave and the AA endpoint with `route_goal_ok`, `clean_chain`, and zero desyncs, loads, writes, refills and deaths, a measured map change may be captured with `git diff -- snes/alttp/maps/room_a9.json > "$EMBER_OUTPUT/patch_01.diff"`.

`REPORT.md` table columns are predecessor, input or check, endpoint, HP, audit counts, evidence path, and remaining blocker. `NEXT.md` may propose the route from AA using scout 03.
