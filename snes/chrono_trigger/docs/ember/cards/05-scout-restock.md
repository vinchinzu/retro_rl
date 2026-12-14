# Scout card 05 · Restock and first magic-dependent fight

## Premise check

```bash
timeout 20s jq -e '.route_passed and .rows[-1].id == "RoboRecovery" and .final.story == 72 and .final.gold == 3613' "$EMBER_BASE/snes/chrono_trigger/recordings/route-factory/report.json"
```

## Output and edit scope

Write only under `$EMBER_OUTPUT`. Deliver `resources.json`, `shop-and-battle-plan.md`, and `REPORT.md`. Use the natural RoboRecovery practice pin for one quick resource sample. Leave later battle execution and repo edits to a frontier card.

## Steps

1. Capture actual quantities and per-character resources with the existing observer. No stepping or save operation is needed.

```bash
timeout 30s env QT_QPA_PLATFORM=offscreen uv run --no-sync python - <<'PY' > "$EMBER_OUTPUT/resources.json"
import json
import os
from pathlib import Path

from snes.chrono_trigger.bot import Runner
from snes.chrono_trigger.ram import word

r = Runner(state="RoboRecovery", output=Path(os.environ["EMBER_OUTPUT"]))
try:
    item_ids = [0xBD, 0xBE, 0xBF, 0xC0, 0xC1, 0xC2, 0xC7, 0xC8]
    print(json.dumps({"gold": r.state.gold, "location": r.state.location,
                     "story": r.state.story,
                     "party_hp_maxhp_mp_maxmp": {
                         str(pc): [word(r.ram, addr + 0x50 * pc) for addr in (0x2603, 0x2605, 0x2607, 0x2609)]
                         for pc in r.state.party},
                     "inventory": {f"{item:02X}": r.stock(item) for item in item_ids}}, indent=2))
finally:
    r.env.close()
PY
```

2. Read `docs/plan.md`, the shop and battle selection in `bot.py`, and existing `shop` and mandatory boss rows in `route.py`. Compare the full-party recovery plan in frontier card 02 with the cost of replacing missing items. Identify the first reachable, documented merchant after learning magic and one fallback location using existing shop rows, local event scripts, or the map graph. Mark event and geographic prerequisites individually. Keep candidates distinct from verified vendor stock and prices.

3. Map the proposed Era Gate route toward the next intended fight using `$EMBER_BASE/snes/chrono_trigger/maps/generated/locations.json` and the local `refs/temporal-redux/sourcefiles/jetsoftime/ctenums.py`. Check the Heckran Cave (locations `2F/30/31`, enemy ID `A9`) hypothesis against this repo's campaign plan and local references. Record any evidence of magic vulnerability, resource costs and unavailable techs using local evidence. Preserve the first testable entry and use the real prerequisite chain from Spekkio. Do not assume an overworld connection unlocks a story gate.

4. Write a controller-only battle row draft using explicit targets or a real end predicate. Explain how to prove victory with enemy zero HP and a natural leave, how to manage MP and preserve emergency recovery, and how to handle an unwitnessed mechanic. Compare existing actor-by-actor orders with what the proposed fight needs. Flag any unknowns that require a short future probe. Propose an exact stock goal only if the inventory and vendor data support it.

## Pass check and report

Check the resource data with `jq -e '.gold == 3613 and .location == 464 and .story == 72 and .inventory.BD == 0 and .inventory.BE == 0 and .inventory.C0 == 1 and .inventory.C7 == 1' "$EMBER_OUTPUT/resources.json"`. Proposed stock, prices, routes and boss orders remain candidates for review. Write each supporting local path or command in the plan.

| Resource or encounter | Verified entry | Candidate action | Evidence | Remaining check |
|---|---|---|---|---|
