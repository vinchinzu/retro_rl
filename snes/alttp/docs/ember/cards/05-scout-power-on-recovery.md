# ALTTP scout 05 · Recover the power-on predecessor

## Premise check

```bash
test -s snes/alttp/recordings/clean_escape_20261002/controller.tape.npz &&
test -r snes/alttp/custom_integrations/Zelda3-Snes/rom.sfc &&
test -r snes/alttp/scripts/audit_power_on.py
```

If this fails, report paths and stop. Write only under `$EMBER_OUTPUT`. This card prepares recovery and leaves replay execution to the supervisor's bounded low-priority job.

## Steps

1. Open `snes/alttp/docs/tasks/residual.md`, `snes/alttp/spine/hops.py`, `snes/alttp/scripts/audit_power_on.py` and the `room_c9` and `room_b9` maps. Check the documented A9 and Eastern-lobby artifact paths, including `$EMBER_BASE` when available. Preserve the exact path results.
2. Export existing tape metadata with the following read-only command. See whether it can serve as a verified prefix under `play_verified_prefix`.

```bash
timeout 25s uv run python - > "$EMBER_OUTPUT/sanctuary-tape.txt" <<'PY'
import json
from pathlib import Path

import numpy as np

path = Path("snes/alttp/recordings/clean_escape_20261002/controller.tape.npz")
with np.load(path, allow_pickle=False) as data:
    meta = json.loads(str(data["meta"]))
    assert meta["start"] == "NONE" and meta["survival"] is False and meta["source_ok"]
    assert len(data["buttons"]) == len(data["frame_crc"]) > 0
    print(path, len(data["buttons"]), meta["through"], meta["rom_sha256"])
PY
```

3. Draft and syntax-check `rebuild-c9.sh` in the output folder using the commands below. The `save_end` override redirects the CLI's normal end-state side effect by suppressing it, retaining controller and replay JSON and the input tape. The first command rebuilds only C9 using the registered Eastern entry hop. The second independently tests that precise result. Run `bash -n "$EMBER_OUTPUT/rebuild-c9.sh"` and leave the job file for review.

```bash
#!/usr/bin/env bash
set -euo pipefail
export QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy
audit='from alttp.scripts import audit_power_on as a; a.save_end = lambda *args: None; raise SystemExit(a.main())'
prefix=snes/alttp/recordings/clean_escape_20261002/controller.tape.npz
timeout 300s uv run python -c "$audit" controller --prefix-tape "$prefix" --through eastern_entry --no-survival --out "$EMBER_OUTPUT/c9-controller.json"
timeout 180s uv run python -c "$audit" replay --tape "$EMBER_OUTPUT/c9-controller.tape.npz" --out "$EMBER_OUTPUT/c9-replay.json"
uv run python - "$EMBER_OUTPUT/c9-replay.json" <<'PY'
import json
import sys
from pathlib import Path

row = json.loads(Path(sys.argv[1]).read_text())
assert row["start"] == "NONE" and row["route_goal_ok"] and row["clean_chain"]
assert row["final"]["room_base_id"] == 0xC9 and row["desynced"] == 0
assert row["audit"]["set_state"] == row["audit"]["writes"] == 0
PY
```

4. In `RECOVERY.md` give the registered C9 hop and the remaining separate C9→B9 and B9→A9 work. The latter has `alttp.dungeon.nav:reach_cannonball_hall_exit`; the former uses a shutter and clear. The original recovery regenerated fresh CRCs after a stale lobby tape failed to join. Capture this invariant and the expected original A9 digest and leave. Include what must be registered before the generic audit can certify the A9 and AA endpoints and the objective predicates to retain.

## Pass check

```bash
test -s "$EMBER_OUTPUT/sanctuary-tape.txt" &&
test -s "$EMBER_OUTPUT/RECOVERY.md" &&
bash -n "$EMBER_OUTPUT/rebuild-c9.sh"
```

`REPORT.md` table columns are predecessor, artifact present, eligible next hop, proposed command, and blocker. An actual replay result requires the job output.
