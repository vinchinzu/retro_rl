# Next session TODO (updated 2026-12-08)

## Verified 999 / 999 Clean power-on video recording (`pdet_20261208`)

**Achieved 2026-12-08**: full power-on **999 / 999 (PERFECT) Clean** run with full video output (`HARVEST_STRATEGY=score_herd`, `VIDEO=1`, `VIDEO_SCALE=3`, deterministic `HARVEST_PHASE_JITTER=0`, 8-core-max `taskset -c 0-7`):

- **Scorecard**: `recordings/e2e/pdet_20261208/FINAL.md` — ROM score **999 / 999 (PERFECT)**, **0 gap on all 13 terms** (`money 78/78` @ `347,400G`, `cows 36/36`, `chickens 36/36`, `power_berries 50/50`, `hearts 155/155`, `shipped crops 124/124` @ 496 each, `happiness 31/31` @ 999, `house/marriage/children/items` full, `development 50/50` @ 2,954/2,950, `cow_happiness 300/300`).
- **Audit**: `Clean, initial loads 0, mid-run loads 0, RAM writes 0, assists none.` Exact Year 1–2 replay match against `cdet_20261117` (`7,272,296` frames / 68,516 log lines byte-identical; first diff is Y3 Spring D1 New Year's Day).
- **Video**: `recordings/e2e/pdet_20261208/video_part001.mp4` .. `video_part054.mp4` (54 one-hour parts, `768x672` @ 60 fps h264, `26.42 GB`, `53.68 h` / `11,595,310` frames, `0` bad parts on `ffprobe`, longest dead run `7,130 f` in ENDING credits).
- **Seeded power-on companions**: `p44_20261208` also hit **999 / 999 (PERFECT) Clean**; `p46_20261208` hit `991 / 999` (multiple mid-summer hurricanes, happiness 31/31 @ 994).
- **8-pin Y3 Summer previews** (pre-power-on): `c44`, `c46`, `c47` hit **999 / 999**; `cdet`, `c43` hit `998 / 999` (124/124 crops, 50/50 dev, only -1 happiness from old pre-fix pins); `c45` 998, `c41`/`c42` 997.

### What was fixed (all Year 3 only, `year >= 2`, keeping Years 1–2 frame-identical)

1. **Clear leftover Spring crops on Y3 Summer D1 (`HARVEST_Y3_CLEAR_SPRING_CROPS=1`)**: `farm_pond.py` counts Spring one-shot tiles (`0x54..0x6F`) as clearable on Y3 Summer D1 so `BUY_SEEDS` buys all 12 rings (`8 corn + 4 tomato`); `day_plan_phases.py` + `grass_planter.py` (`cut_tile_ids`) sickles them directly into `0x07` tilled soil before sowing (`96/96` plants on Night 1 vs 68–80 before).
2. **Same-day corn->tomato sowing switch**: `day_phase_stamina.splice_second_establish` switches from corn to tomato (fetching from the shed when not in carry pair) so all 12 rings are planted and watered on Day 1.
3. **Year-3 outdoor phase ordering & shop timeout**: `day_plan_phases.py` puts `BUY_SEEDS` before `BUY_GRASS_SEEDS` and `CUT_FODDER` after `CROP_WATER`; `livestock_econ.hay_wanted` caps Y3 Summer hay to remaining days before D30; `day_phase_registry._build_shop_buy` scales Y3 shop timeout by bag count (fixes the Y3 Spring D2 14,001f timeout).
4. **12-hen coop reliability**: `coop_egg_ops._y3_skip_egg_shipping` skips 50G egg shipping in Year 3 when wallet >= 150,000G and not incubating/gifting; `coop_feed_ops.py` raises `coop_nav_feed_bin` timeout to 2,400f in Year 3; `transitions.py` raises Y3 `EXIT_COOP` timeout to 3,000f and adds chicken-avoidance climb detours.
5. **Shed entry & shelf pickup hardening**: `transitions.py` triggers `_reset_to_stand` on Y3 shed-door stasis; `shed_slots.py` swaps carry slots and nudges to `stand_px` if attempt 1 fails with both slots full.
6. **Whole-field cover wedge softening & pre-stock**: `multi_nav.py` honours `soft_timeout=True` on second `NAV_WEDGE` (fixes `cdet`'s 4-night `(48,16)` wedge); `field_cover.py` pre-stocks a 45-bag reserve (cap 105) on Y3 Summer D11–D24 light mornings.
7. **New Year's Day fortune decline**: `festival_escape.py` declines NPC slot 4's `TEXTC 0x02D3` fortune choice (`$019B & 0x10`, `$018F == 1`) in Year 3 so runs never take the 1/3 `-20` happiness roll.

---

# Previous session notes (2026-11-17 evening)

Goal: a recorded **999 Clean** power-on run with no long stalls, and 999 on most seeds, not one lucky one. Nothing is committed or pushed. History: `docs/plan.md`
HANDOFF 2026-11-14 and its 2026-11-17 notes.

## 1. What the 2026-11-17 batch showed (`rdet` + `r41..r47`, lean, `score_herd`, no extras)

ROM score 986-998 (rdet 990, r45 998), no 999. Y1 and Y2 Summers were identical in all eight (corn+tomato 195, then 417), so every difference was Year 3 Summer, which has to
deliver corn 249 + tomato 131 = 380 and delivered 232-366. Missing terms: shipped crops in all eight (1-11 points), development in four (1-2), Eve hearts in one (r47, 492).

Causes (measured in the reports and logs, `recordings/e2e/<tag>_20261117/`):

| Term | Cause | Fix (all Year 3 only, env switch) |
| --- | --- | --- |
| Crops | the shop sells one crop a trip and Summer D1 is a Friday: 4-6 corn bags D1, tomatoes D5-D6; 3 of 12 sites still hold capped, ripe Spring potato/turnip | `HARVEST_Y3_JOINT_BUY` buys both crops in one visit (`BuyShelfItemTask.then`, `run_strategy.joint_summer_bags`) |
| Crops | a failed shed pickup of the can loses the night for every plant (~25 crops); 17 of 592 Y3 Summer calls failed, 16 right after the evening `CUT_FODDER` | `HARVEST_WATER_RETRY` retries a wedged walk twice (`day_phase_stamina.splice_water_retry`); only 3 of 42 retries worked, so the two repeating failures are open bugs (section 3) |
| Development | counted tiles sat flat D9-D21: full stands done, every crop site's 5x5 reserved to D20; harvest days leave no clock for the shop ("shop start deadline 15:00") | `HARVEST_EARLY_COVER`: ragged stands the day no full stand is left, a sown ring's band released (`field_cover.released_cells`, the 3x3 block stays), 60-bag Summer loads from D4 |
| Eve hearts | `GIVE_WIFE` "gift walk stuck" nine mornings: an NPC beside the stand blocks the walker's last 2 px sidestep | `eve_gift.py`: vertical first after 40 still frames, 6 px x slack (ROM-verified from `PR_e2er47_20261117_Y3_Summer_D21`: `eve 504->508`) |
| Cows (found by the previews) | after a good gift the blind house-exit walk (down only) is held by a child on the farmer's column; `EXIT_TO_FARM` times out, the barn feed check fails, 12 cows unfed, cow happiness -25 (ROM 949) | `ExitBuildingTask._sidestep_if_blocked`: after 30 still frames step left, then right, 24 frames each (ROM-verified from `PR_ab_D_r45_s1_Y3_Summer_D18`) |

Extra Summer sites (`HARVEST_Y3_SUMMER_EXTRA_SITES` 4 / 8, tested again on top of the big cover load): crops reach 380 in 12 of 16 previews but development falls 1-3 points short in 10 of 15,
so the mean stays ~996-997. They trade crops for development one for one and stay 0. Previews and numbers: `docs/plan.md` "2026-11-17 evening" (pin previews mean ~996, 999 on one in four).

## 2. Certify (in flight; read it first)

**Started 2026-11-17 22:00** (lean, `score_herd`, the tree of that minute; `frozen_tree.tgz` and `env.txt` in each dir): `cdet_20261117` (deterministic) and `c41..c47_20261117`
(`HARVEST_PHASE_JITTER=90 HARVEST_PHASE_JITTER_FROM_YEAR=2 HARVEST_FAULT_SEED=<41..47> HARVEST_FAULT_RATE=0`), expected done ~03:00-04:00. Read them with
`grep -m1 "Ranch score (ROM" recordings/e2e/c*_20261117/FINAL.md` plus each "Where the missing points are" table. Pin previews of the same code scored ~996 (999 on one in four);
if the batch agrees, the next levers are the open bugs in section 3 and the storm repair, not more switches.

The three Year-3 switches default on (`AGENTS.md` "Year-3 score switches"); `env.txt` in each run dir lists what was set. Power-on batch, lean, eight runs (about 6 h wall together):

```bash
for s in det 41 42 43 44 45 46 47; do
  tag=c${s}_$(date +%Y%m%d); if [ $s = det ]; then J=0; else J=90; fi
  HARVEST_STRATEGY=score_herd VIDEO=0 HARVEST_PHASE_JITTER=$J HARVEST_PHASE_JITTER_FROM_YEAR=2 HARVEST_FAULT_SEED=${s/det/0} HARVEST_FAULT_RATE=0 scripts/e2e_run.sh $tag
done
```

- Control: `cdet` must replay Years 1-2 exactly: diff its `run.log` against `recordings/e2e/rdet_20261117/run.log` with the tag normalised; the first differing line must be Y3 Summer D1's
  `BUY_SEEDS` (the joint buy). If Year 1 moved, a switch leaked into Years 1-2 (the lottery, section 4).
- Bar: at least 7 of 8 at 999 Clean (0 loads, 0 writes). Scorecards: `recordings/e2e/<tag>/FINAL.md`, "Where the missing points are".
- A 999: record it with the same env and seed plus `VIDEO=1` (about 5 h, 27 GB). Before that `diff -r` the live tree against its `frozen_tree.tgz`.
- Then check the recording: `grep -c NAV_WEDGE run.log`, the "Idle frames" section of `FINAL.md`, `ffprobe` every part.

Previews (pin A/B, paired, ranks ideas only; pins land within +-4 points of the power-on run and always show "Player happiness -1" because planner state is not restored): copy
`PR_e2e<tag>_Y3_Summer_D1.{state,lineage.json}` to `AB<tag>_Y3Su1` (rewrite `pin` and `path` in the lineage), then
`HARVEST_STRATEGY=score_herd JITTER=0 RATE=0 FAULTS='' scripts/y23_sweep.sh AB<tag>_Y3Su1 <name> 1` (~1 h; 16 at a time is the machine's limit, 32 only adds waiting).

## 3. Open bugs (found, not fixed)

- **Deterministic can pickup failure** (`ENSURE_WATERING_CAN` "tool 0x15 missing after shelf"): carry pair [sickle, milker], sprinkler bit set in shed row 2 (`$7F1F02 & 0x10`), the farmer at (98,166)
  at the can stand, A pressed three times with `input_lock` 1 and nothing happens. The failure reason now prints selected/backpack/rows. Repro: `PR_ab_A_r47_s1_Y3_Summer_D3` with
  `run_to_day2 --state ... --days 1` (the retry fails the same way, so the night is lost). Probe idea: poke the pair on a live env (`get_ram()` is a copy, use the env's RAM write) and try
  [sickle, none] / [milker, sickle] to learn which pair the ROM refuses. 2.9% of Y3 Summer calls; costs ~25 crops each.
- Capped Spring potato/turnip stay ripe on 1-3 sites through Summer (`pocket_plant_targets` never replants a held ring), so only 9-11 of 12 rings are free on D1. A task that picks and tosses
  them (or ships up to 511) would add 10-25% supply.
- After the corn bags run out, the next `CROP_ESTABLISH` fails once with "select_carry_0x05: 0x05 not in carry pair" and the tomato rings wait for the next morning (harmless, one day of growth).
- `MultiMapNavTask._camp_escape` (Y1 Winter D8, `HARVEST_BARN_SKIP_CAPPED=1` only) stays off unless `HARVEST_CAMP_ESCAPE=1`: turning it on moves Y1 from Spring D4.
- Snow-flower trip (`power_berry.SummitGateTask`) never checks the summit gate; repro pin `PR_chk_kdet_Y1_Winter_D1`. Y1 `TILL_FIELD` grass-planter runs of ~23k f are wall time only.

## 4. Lottery rule (read before touching anything that can move Y1 frames)

Any change that moves a Year-1 frame re-rolls the wedding chain and the berry count (`rec1`'s 999 had a lucky Y1; the `_camp_escape` edit did it again). Every switch above is Year 3 only
(`year >= 2`); keep it that way, and diff a deterministic run's `run.log` against the previous batch's with the tag names normalised: the first differing line is the frame a change moved.

## 5. Disk

`recordings/e2e` about 19 GB (scorecards plus logs), `recordings/y23_sweep` is large (the 2026-11-17 `ab_*` previews are ~100 reports of ~600 MB; keep the `*.FINAL.md`, delete the
`.json`/`.log`). The pins `AB*_Y3Su1` and `PR_ab_*` are in `custom_integrations/HarvestMoon-Snes` (56k files there; nothing reads the old ones).
