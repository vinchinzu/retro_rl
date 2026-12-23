# EarthBound — Plan

## HANDOFF 2026-12-23 (read first; supersedes the residual below)

M7 is **not** reached. No cold run has passed since these changes; the last cold
runs (older code, before most fixes) died at `TalkMayorPirkle` (157k f) and the
Titanic Ant / Giant Step wipe loop (255k f).

Landed, all uncommitted: step retries, in-game Continue recovery (`wipe_resume`),
`soft_after`, `optional`, stall watchdog, `--boot-delay` (absorbed by the boot
sequence: 0 and 97 are identical), `--delay-at STEP:N` (use `HealBeforeTown`),
Twoson/HHV phone saves, stand-point talk steering, bomb + heal policy for Titanic
Ant, 2-try flee cap when mushroomized, `scripts/soak.py` (parallel seed soak).

Soak evidence (sections, from pins; code moved between runs, so re-measure):

| Section | Result |
|---|---|
| GrindPRVPrep, 6 seeds | 6/6 clean |
| Giant Step grind to Titanic Ant, `giant_start.state` | seeds 0/61/411 each wiped 2-3x at the ant; 0 got through; started before the battle fix |
| PRV crossing | 3/8 clean from the hotel; 5/8 clean starting at `TwosonToDept2` |
| HHV cabin ambush | passes after one wipe recovery on the seeds seen, not cleanly |
| Threed/Winters, delays 0/137/411 | pass / fail / fail |
| Rested to PaulaRescued | pass (3 wipes) / pass / fail |
| PaulaRescued to Threed | pass / pass / fail |
| ThreedJeffRescued to Saturn | 0 pass; 137 hit the frame cap after wipes |
| Saturn to credits | 137 reached credits; 0 timed out at `BuyHornsOfLifeUW` |

Next: (1) `BuyHornsOfLifeUW` shop timeout (possible stand-point regression);
(2) `PRVReturnToTwoson` times out when replayed after a PRV wipe (all failing PRV
seeds end there); (3) `EnterWintersCave1` anchor and `BrickRoadSouthBend` wipes;
(4) 0-PP/no-cash respawn spirals; (5) re-soak Giant Step on current battle.py;
(6) then cold runs with `--delay-at HealBeforeTown:N`.
Untested `route.py` edits (never run): `EnterWintersCave1` anchor removed, HHV first
ATM 260->170 with a $50 gate on the recovery inn, the Twoson save-with-Paula block
(`DeptRoadPaula`..`BackWithPaula*`), and the dept-store hotel chains after a wipe
(`BackBurglin`/`BackGrind`/`BackPRV`). The runner's no-progress wipe rule is only
unit-tested. The route agent still rates Titanic Ant at Lv8 as mostly wiping, and saw one grind
wedge near the cave door. Last soaks (finishing at handoff): scratchpad
`/tmp/claude-1000/s/671831560266/scratchpad/agentB/ant10.txt` and `agentA/soak/d1/`.
Repro states, plus an untested battle patch (Rockin' while mushroomized, higher
run cap when hopeless; breaks one test), are in `recordings/handoff_1223/`.

## Current Frontier

Every segment of `M7_COMPLETE_ROUTE` from cold power-on through **Giygas
(`win_giygas=True`) and `PLAY_CREDITS` (`game_complete=True`)** is now
implemented and verified on `stable-retro` (`0` RAM writes, `0` mid-run state
loads):
- `Cold power-on -> OnettDaybreak`: continuous verified (`onett_daybreak_v1`, 36/36)
- `OnettDaybreak -> ThreedEntry`: segment-verified & pinned
- `ThreedEntry -> ThreedJeffRescued`: segment-verified & pinned; Brick Road
  forced-flee fix (`flee_trash=False` + solo-Jeff guard) just applied, ready for
  continuous verification
- `ThreedJeffRescued -> SaturnTeleportReady` (Leg A — Lost Underworld
  `DOOR_ENTRY_903` + `Sea Pendant` + `Horn of Life` + Death Warp + Magicant +
  Ness's Nightmare): continuous verified (`verify_lu_magicant`, 75/75, `183,130f`)
- `SaturnTeleportReady -> WaitPlayCredits` (Leg C — Saturn Doctor + PD1 + Onett
  Meteorite + Lost UW Lv53 + PD2/PD3 + Cave of the Past + Giygas + Mom ×2 +
  `PLAY_CREDITS`): continuous verified (`legc_COMPLETE_VERIFIED`, 53/53,
  `246,380f`, `win_giygas=True`, `game_complete=True`)

## Cold-run residual (2026-12-22, updated)

M7 is **not** reached yet — every segment from frame 0 through Giygas and
`PLAY_CREDITS` is now verified continuously along the cold `m7_clean_v26` chain
(with all fixes applied), and the fresh continuous cold power-on run (`v6`)
reached `GrindPRVPrep` at frame `481,024` (`Lv13 96/120HP 30/40PP $2/$359`).

### Verified Fixes Landed (Uncommitted)
- **Battle policy (`battle.py`):** fixed `_run_tries` turn counting, added
  offensive `PSI Rockin'` + speed-aware `unfleeable_fast` (capped to `<=220` HP
  for Lv10–19), solo-Jeff `easy_early_fight` + Stun Gun, multi-enemy early-game
  `heal_frac`, Magicant Loaded Dice / explosive-swarm / fast-nuke handling,
  Onett Meteor Hill Evil Eye `PSI Rockin' γ` + Poo `PSI Healing γ`, Cave of the
  Past flee cap, and Giygas Phase 3 `ness_strange` cure.
- **Overworld / menu hardening (`ram.py`, `bot.py`, `nav.py`):**
  - `ADDR_PENDING_INTERACTIONS != 0` now gates `Snapshot.controllable` and is
    answered across all step handlers (fixes Dad's 2-hour Receiver Phone lock).
  - Fixed `nav.py` `steer_towards` ladder check from `(8, 9, 10)` to `(7, 8)`
    (`WALKING_STYLE::SLOWEST = 10` in Lost Underworld was locking steering to
    UP/DOWN!).
  - Fixed 4-party overworld PSI target prompt (`WIN_TARGET_PROMPT_HDR`),
    outdoor `EquipMagicantBat` battle handling, `tp_freeze` affliction guard,
    and Magic Pudding PP healing in `_heal_step`.
  - Fixed `route.py`: `GrindHillLv4/5` hill patrol (removed 262-tile cliff
    detour, `min_level=5`), `GrindGiantStepLv8` free Mom refill loop,
    `BuyBurgerAppleKid` `buy_up_to=3`, `DropJunkPreLU`/`DropOldBat*` key-item
    keeps, 5× Magic Puddings via Paula stash, Saturn Doctor/Onett Meteor PP
    restores, and `WalkUWShop`/`ExitUWVillage` (`avoid_npcs=False`).
- **Endgame chain verified to credits:** `m7_clean_v26` (0 → `DefeatMrCarpainter`,
  `441,407f`) → `ThreedEntry` → `ThreedJeffRescued` → `MagicantEntered` →
  `SaturnTeleportReady` → `UWGrinded53` → `DefeatGiygas` → `WaitPlayCredits`
  (`ALL_OK: True`, `giygas_defeated: True`, `game_complete: True`).
- **Offline tests:** `snes/earthbound/tests/test_ram.py` (7/7 passing) and
  `compileall` pass.

### Exact Blocker on Fresh Cold Run v6 (`m7_clean_final`)
- `GrindPRVPrep` timed out at `180,000f` (total `481,024f`) at **`Lv13 96/120HP
  30/40PP $2/$359`** (`$361` total vs `min_money=380` — just `$19` short,
  because 4 Twoson Hotel refills spent `$200` in cash!).
- **Next action:** lower `GrindPRVPrep`'s `min_money` (or raise `min_pp` / avoid
  burning cash on repeated `$50` hotel refills once `Lv12+` is reached) in
  `snes/earthbound/route.py`, then re-run:
  `rm -rf snes/earthbound/recordings/m7_clean_final && QT_QPA_PLATFORM=offscreen RETRO_MAX_JOBS=1 uv run python -m snes.earthbound.bot --route m7 --no-pins --out snes/earthbound/recordings/m7_clean_final`
  and complete M7 promotion housekeeping once `ok == True`, `state_loads == 0`,
  `ram_writes == 0`, `game_complete == True`.

## Remaining Steps to Promote to M7

1. **Verify `WINTERS_JEFF_ROUTE` continuously (`ThreedEntry -> ThreedJeffRescued`):**
   - Run:
     `QT_QPA_PLATFORM=offscreen RETRO_MAX_JOBS=1 uv run python -m snes.earthbound.bot --route m7 --state ThreedEntry --start-step EnterThreedGraveyardCheck --stop-step ExitTunnelToGraveyard --out snes/earthbound/recordings/verify_winters_continuous`
     (check exact first step name in `WINTERS_JEFF_ROUTE`).
   - Confirm the Brick Road `flee_trash=False` + solo-Jeff fix clears
     `ThreedEntry -> ThreedJeffRescued` continuously (`0` RAM writes, `1`
     initial load).
2. **Regression-check early game (`Cold power-on -> ThreedEntry`):**
   - Run:
     `QT_QPA_PLATFORM=offscreen RETRO_MAX_JOBS=1 uv run python -m snes.earthbound.bot --route threed --no-pins --out snes/earthbound/recordings/verify_threed_poweron`
   - Fix any early-game regressions introduced by endgame battle/menu edits.
3. **Full Continuous Cold Power-On M7 Run (`--route m7 --no-pins`):**
   - Run:
     `QT_QPA_PLATFORM=offscreen RETRO_MAX_JOBS=1 uv run python -m snes.earthbound.bot --route m7 --no-pins --out snes/earthbound/recordings/m7_clean_v1`
   - Verify `ok == True`, `state_loads == 0`, `ram_writes == 0`,
     `piracy_flag == 0`, `win_giygas == True`, `game_complete == True`.
4. **Code Hygiene, Tests & Manifest:**
   - Consolidate/trim `snes/earthbound/bot.py` (`3,380` LOC vs ~1000 LOC soft
     max) without breaking the cold power-on M7 run.
   - Expand `snes/earthbound/tests/test_ram.py` (cover `CompletionTracker`,
     `WIN_GIVE_TARGET`, `PSI_HEALING_GAMMA`, `ADDR_RESPAWN_X/Y`, etc.).
   - Clean up temporary dev recordings (`recordings/tmp_*`, `legc_*`,
     `verify_*`) and `DebugStairs30HP.state`, keeping canonical evidence
     (`onett_daybreak_v1`, `m7_clean_v1`).
   - Update `docs/manifests/earthbound.yaml` + run
     `uv run python docs/generate_game_matrix.py` +
     `QT_QPA_PLATFORM=offscreen uv run pytest snes/earthbound/tests/test_ram.py tests/test_docs.py -q`.

## Infrastructure Constraints

- **Reference core only:** `SnesFastFactory` diverges on EarthBound; always use
  `GameSpec("EarthBound-Snes")` (`stable-retro`) with `QT_QPA_PLATFORM=offscreen`.
- **Max 4 CPU cores concurrently** across all emulator runs and sub-agents
  (`RETRO_MAX_JOBS=1` per emulator process).
