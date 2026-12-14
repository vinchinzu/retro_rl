# Next session TODO (updated 2026-12-11)

## 20%+ frame-trim overhaul & C-shape layout (`HARVEST_RING_LAYOUT=cshape`)

All code fixes below are in the working tree on top of the committed `3d50608d` baseline (`pdet_20261208` **999/999 Clean**, `11,594,950 f` / `53.68 h`; 20% target = `<= 9,275,960 f` / `42.94 h`) and verified offline + on live SNES ROM pins using `<= 4` cores.

### 1. ROM cow-care & golden-tool verification (HM-Decomp)

- Checked `CowFeedingandStatus` (`HM-Decomp/src/code_banks/bank_83.asm:6722-6950`) and `ToolUsedMilker` (`bank_84.asm:4132-4184`): only unfed nights (or outdoor bad weather / tool hits) reduce happiness or roll sickness; skipping talk/brush on happiness-capped cows (`255`) and skipping milking when cash-funded never reduces happiness or rolls sickness.
- Checked `ToolUsedHammer` / `ToolUsedGoldHammer` / `ToolUsedGoldAxe` (`bank_82_toolused_subrutines.asm:300-360, 1533-1750`): hammer smashes small stones (`0x04`) and broken fences (`0x06`) in 1 swing in place (no pond hauling), Golden Hammer (`0x13`, owned automatically by Y2 Spring D2) smashes boulders in 1 swing, and intact fence (`0x05`) already counts as a development tile (`is_farm_development_tile`).

### 2. Code fixes applied (working tree above `3d50608d`)

- **Chunk 1 — Stop `CUT_FODDER` runaway & redundant late foraging**:
  - `harvest/planner/livestock_econ.py` + `harvest/tasks/grass_planter.py` + `harvest/planner/day_phase_registry.py`: capped `hay_cut_target` at ROM max `999`, capped Y3 Summer `cut_floor` to remaining days' target, and fixed `GrassPlantTask` so `hay_goal=0` (and `hay >= 999`) stops immediately instead of looping 14 stamina bars on Y3 Summer D29 (~370k f waste).
  - `harvest/planner/day_phase_berry.py` + `harvest/planner/day_plan_phases.py`: skipped funded Year-3 `MOUNTAIN_BERRY` (`money >= 50,000G`) and Year-2+ Fall `MUSHROOM_GATHER` (`money >= 30,000G` or `cows >= 6`) in score runs (`HARVEST_LATE_FORAGE=1` overrides).
- **Chunk 2 — Barn / cow care & shed tool efficiency**:
  - `harvest/tasks/cow_task.py`: `default_skip_capped()` defaults ON for score runs (`HARVEST_BARN_SKIP_CAPPED=0` overrides), skipping talk+brush on cows at `255` happiness (automatically re-engages if a birth day drops happiness below 255).
  - `harvest/planner/livestock_econ.py` + `harvest/planner/day_phase_catalog.py` + `harvest/planner/day_phase_registry.py`: added closed-loop `remaining_campaign_gold_needed(ram)` (+35kG cushion above the 99,840G money cap, accounting for remaining cover bags, livestock, tools, house upgrades, dumplings, and 75% of remaining Y3 crop quota) and `milking_needed(ram)`. `cow_day_phases(ram)` skips milking once funded and skips `ENSURE_ANIMAL_TOOLS` entirely on feed-only mornings (or fetches only brush/milker when only one is needed).
  - `harvest/planner/tasks/inventory_shed.py` + `harvest/maps/map_routes.py` + `harvest/planner/day_phase_cow.py` + `harvest/planner/tasks/shed_slots.py`: single-visit `EnsureAnimalToolsTask`, direct `shed_to_barn` and `west_gate_to_shed` routes (avoiding the `(8,24)` dog alley), `screen_faded_in` + off-stand nav guard in `ShedShelfToolTask`, and trimmed barn/shed settles.
- **Chunk 3 — Fast shop buying & closed-loop field work**:
  - `harvest/tasks/buy_seeds.py`: tightened shelf-buy dialogue A pulses (`pre=4/2, hold=4/3/2, settle=10/5/6`, `BUY_ATTEMPT_LIMIT=64`), hitting the ROM's 4-frame/char text floor (~380 f/bag vs ~578 f/bag, **-30% to -34%**).
  - `harvest/tasks/grass_planter.py`: closed-loop tool swings (`use_tool(4,4)` + wait on `player_action == 0`, skip redundant facing), fixed empty-path idle bug in `_handle_navigate` (immediate replan + barn/coop roof bypass around `x=31`/`x=12` instead of 1,200f timeouts), `stamina_low` exit in `Phase.PLANT`, and pasture-first / nearest-first `CUT_FODDER`.
  - `harvest/tasks/sprinkler.py`: trimmed pre-spray wait (`6->2f`) and Y hold (`20->4f`).
- **Chunk 4 — Defer full Day-2 farm clear & Golden Tool upgrades**:
  - `harvest/core/tile_catalog.py` + `harvest/planner/tasks/shed_slots.py` + `harvest/planner/tasks/inventory_shed.py` + `harvest/tasks/farm_ops.py` + `harvest/tasks/farm_clearer.py`: added `Tool.GOLD_SICKLE..GOLD_AXE` (`0x11..0x14`), `resolve_owned_tool(ram, tool_id)`, and `tool_matches(...)` so every shed fetch and clearer automatically uses Golden Hammer/Axe/Hoe/Sickle whenever owned.
  - `harvest/planner/d2_work.py`: `HARVEST_D2_DEFER_CLEAR` (default ON for `cshape`) clears only the compact Year-1 working footprint (`nw=(2,25,31,31)`, `ne=(32,17,44,31)`, `sw=(2,32,24,46)`, `se=None`), hammers small stones in place instead of pond-hauling, soaks before `PLANT_PASTURE` when stamina `< 40`, and accepts `planted_grass >= 6` when the 1 free grass bag is spent.
  - `harvest/planner/field_cover.py` + `harvest/planner/day_phase_stamina.py` + `harvest/planner/day_plan_orchestrator.py`: added `cover_debris_phases(ram)` (`COVER_CLEAR_ROCKS` + `COVER_CLEAR_STUMPS`) to clear deferred outer rocks/stones/stumps in Year 2+ using Power Berries (180–200 stamina) and Golden Hammer (1-hit stones & boulders).
- **Chunk 5 — C-shape layout, capped-crop watering skip, & movement/reliability**:
  - `harvest/maps/farm_pond.py` + `harvest/tasks/crop_establish.py` + `harvest/tasks/crop_skills.py`: `HARVEST_RING_LAYOUT=cshape` (notch-8 in Y1 → C-shape 7-crop 1-spray Golden Sprinkler in Y2+, compact east pasture).
  - `harvest/core/tile_catalog.py` + `harvest/planner/run_strategy.py` + `harvest/planner/day_plan_status.py` + `harvest/tasks/sprinkler.py`: `crop_tile_uncapped` skips watering crop species already at the 496-shipped cap.
  - `harvest/planner/tasks/home_sleep.py`: enabled B-running (`run=True`) on House L1 (`0x16`) bed legs.
  - `harvest/maps/map_routes.py` + `harvest/tasks/hot_spring.py` + `harvest/planner/tasks/{multi_nav,nav_corridor}.py`: fastest farm ↔ spa ↔ farm round trip (**-1,330 f / -31.7% per trip**, `4,201 f → 2,871 f` on `Y1_D2_AfterShop_StumpsPartial`, **~200k+ f** across ~150 campaign trips):
    - Inbound mountain: cleared the 2×2 boulder at `(24..25, 22..23)` via row 21 (`y=344`, eliminating a **~490 f/trip** stall) and straightened into bush/boulder-free `force_run` corridors (`1,786 f → 1,078 f`, within ~5% of the 2 px/f ROM floor + 173 f fade-in; preserves `farm_to_spa[:-4]` for `snow_flower_recipe`).
    - Return mountain: 2 one-way `0xA7` cliff jumps (`(25, 27-28)` onto row 29 skipping the west ramp, and `(29, 41-42)` onto row 43 with carpenter-detour-safe `y=720` target), cutting mountain return from `918 f → 523–535 f` (**~390 f/trip** saved, 10/10 Fall D1 NPC-jitter offsets + Spring/Summer/Winter verified).
    - Path `0x0C` & `MultiMapNavTask`: deduplicated `_PATH_PLAZA_FROM_FARM` in `farm_to_spa_waypoints`, added `run_direction` on `0x0C` climbs/descents, and added opt-in `continuous_waypoints=True` (zero 1-frame neutral stops at corners) + `initial_settle_frames=0` when already on loaded farm/mountain.
    - Closed-loop bath soak (`BathCrossing` / `HotSpringStaminaTask`): `BATH_STILL_FRAMES_LIP=1` at the `0xF7` lip (`x>=616` / `x<=647`), `BATH_SETTLE_FRAMES=0`, dropped redundant 8+8f entry idles and 40f post-soak tail (`524 f → 378 f` on 8 jumps, ~220f saved on Y2/Y3 17-jump soaks; 8/8 offsets 0 swings, 0 misses).
  - `harvest/planner/day_phase_berry.py`: raised D2 seed-shop cutoff from 13:00 to 14:00 (>2h before close).
  - Plus the prior reliability fixes (`pending_house_gold`, animal shop `0x24` exits, Y1 late-Summer pasture sizing, carpenter pay 360f bail, house-exit sidestep / camp escape in all years).

### 3. Live ROM & offline verification (bounded `<= 4` cores)

- **Audit & cleanup pass (2026-12-11 evening)**:
  - Fixed P0/P1 audit findings across the 5 chunks:
    - `harvest/planner/day_plan_orchestrator.py:619`: pass `str(reason or "")` to `_try_stamina_spa_refresh` on `stamina_low_fail` so multi-soak `COVER_CLEAR_ROCKS`/`COVER_CLEAR_STUMPS` track `cleared=N` progress past 4 soaks.
    - `harvest/planner/day_plan_phases.py:680-685`: hoisted `from harvest.planner.run_strategy import active` above the `not is_storm() and include_pasture` branch (fixes `UnboundLocalError` on Y2+ Fall storm / `include_pasture=False`).
    - `harvest/planner/field_cover.py:489-540`: added `small_rocks` (`0x06`) and `weeds` to `cover_debris_phases` quotas so broken fences and weed-walled outer boulders/stumps clear cleanly.
    - `harvest/core/tile_catalog.py:47,489`: fixed `growing_tile_crop` to include newly-sown tomato `0x1E..0x1F` and fixed `GOLDEN_TOOL_UPGRADES` annotation (`dict`/`tuple`).
    - `harvest/planner/d2_work.py:43-48,724-734`: tuned `D2_DEFERRED_CHUNK_BOUNDS` to `nw=(3,24,31,31)`, `ne=(32,17,44,31)`, `sw=(2,32,31,48)`, `se=None` (clears `y=24`/`x=31` walkway clutter, skips `(2,17..24)` west-yard perimeter fences, covers all 6 `Y2_BLOCK_PLAN_ROWS`, and opens the `x=27..31` pond corridor whose 5 weeds previously blocked `CLEAR_FENCES` and caused a coop-door clip); gated the `PLANT_PASTURE` spa check on `grass_seeds > 0`.
    - `harvest/planner/day_phase_stamina.py:173-178` + `harvest/planner/multi_day_planner.py:417-423`: skipped legacy `evening_clear_phases` (`CLEAR_BUSHES`/`CLEAR_FIELD`/`TILL_FIELD`) when `d2_defer_clear_enabled()` is active (preventing ~40.8k f/night of wasted outer-farm clearing every evening in Year 1 while preserving Year 2+ `_cover_phases`).
    - `harvest/maps/farm_pond.py` + `harvest/tasks/crop_establish.py` + `harvest/tasks/crop_skills.py`: consistently propagated `_has_sprinkler(ram, year)` into `plot_crop_tiles` / `pocket_plant_targets` / `ring_establish_affordable` / `pocket_water_ring_skills`.
    - `harvest/planner/day_phase_catalog.py:189-203,587-595`: expanded `CUT_FODDER` to `(2,3,62,60)` whenever `PASTURE_BOUNDS` mature tile count `< hay_cut_target - stored_grass` (instead of `any(...)`); removed dead branch in `cow_day_phases` and trimmed file under 1,000 LOC (`947` LOC); trimmed `harvest/tasks/buy_seeds.py` to `984` LOC; removed dead copy-pasted `pay` block in `harvest/planner/tasks/home.py`.
    - `harvest/tasks/grass_planter.py:927`: guarded `Phase.PLANT` `stamina_low` check with `_verify_wait >= 20` so sows starting at stamina=2 finish their ROM animation.
  - Reclaimed ~5.6 GB / ~5,800 stale files (`recordings/y23_sweep/ab_*.{json,log}`, `PR_ab_*` pins except `PR_ab_A_r47_s1_Y3_Summer_D3.*`, `AB*_Y3Su1*`, broken `FixRainyDayEnd.state`, stale `tests/__pycache__`).
- **Offline tests**: targeted overhaul/planner/d2/field_cover/composer suites 100% green under both default (213+ passed) and `HARVEST_RING_LAYOUT=cshape` (123+ passed); `day_plan_orchestrator.py` = 989 LOC, `day_phase_catalog.py` = 947 LOC, `buy_seeds.py` = 984 LOC (all `<= 1,000`).
- **Live ROM `test_perfect_ending.py -m rom`**: **185 passed, 0 failed** (all 999-score terms verified against ROM calculator).
- **Live ROM Day-2 full pass (`PR_y1opt_Y1_Spring_D2 --days 1`, `cshape` + deferred clear)**: **PASSED Clean** (`success=True`, 0 bad days, 0 rescues, 8/8 potatoes planted & watered, 9/9 grass planted, 60 wood, Eve bar night `112/108`, all 3 `CLEAR_BUSHES`/`CLEAR_FENCES`/`CLEAR_ROCKS`/`CLEAR_STUMPS` chunks succeeded; Day-2 farm work ~84k f before the now-fixed `EVENING_CLEAR` skip).
- **Live ROM `PR_e2epdet_20261208_Y3_Summer_D29`** (1 day): **401,527 f → 24,045 f (-94.0%, -377,482 f)**, `bad_day=False`, `rescues=0`, 12/12 cows fed (`0:255..11:255`), barn 22,649 f → 8,524 f (-62.4%), 0 `CUT_FODDER` runaway, 0 `MOUNTAIN_BERRY`.
- **Live ROM `PR_e2epdet_20261208_Y3_Summer_D11`** (1 day, 105 grass bags + `COVER_FIELD`): **153,284 f → 105,180 f (-31.4%, -48,104 f)**, `bad_day=False`, `rescues=0`, planted **more** grass (`2,803` vs `2,797`):
  - `COW_CHORES` (12 cows, 0 resets): ~22,000 f → **6,300 f (-71%)**
  - `BUY_GRASS_SEEDS` (105 bags): 60,718 f → **42,574 f (-30.0%)**
  - `COVER_FIELD` (pass 1 + pass 2): 51,699 f → **36,902 f (-28.6%)**
- **Live ROM `PR_e2epdet_20261208_Y3_Summer_D1..D4`** (4 consecutive days): **359,676 f → ~209,000 f (-41.9%, -150,676 f)**, `skipped=['(none)']`, `bad_days=0` on all 4 days.
- **Live ROM `PR_e2epdet_20261208_Y2_Summer_D6`** & **`test_crop_notch_rom.py -k seven_`**: all PASSED Clean.

### 4. Next steps (full-season & full-campaign certification on `<= 4` cores)

1. Run a **Year-1 power-on bench** with `cshape` + deferred D2 clear on bounded cores (`taskset -c 0-3`) to verify Year-1 economy, berries, cows, and Day 2 → Year 2 Spring D1 frame delta (baseline Y1 = `3,147,474 f`):
   ```bash
   cd snes/harvest && taskset -c 0-3 env HEADLESS=1 QT_QPA_PLATFORM=offscreen \
     HARVEST_RING_LAYOUT=cshape HARVEST_STRATEGY=score_herd \
     .venv/bin/python -m harvest.scripts.run_to_day2 --power-on --until-year 2 \
     --out recordings/y1_bench/cshape_opt_v1.json
   ```
2. Run a **lean full power-on e2e run** (`VIDEO=0`, `taskset -c 0-3`) to confirm **999 / 999 Clean** and total frames **<= 9.27M f (<= 42.9 h; projected ~8.0–8.4M f / ~37–39 h)**, plus test Year-2 `COVER_CLEAR_ROCKS` / `COVER_CLEAR_STUMPS` after deferred D2 clear:
   ```bash
   cd snes/harvest && taskset -c 0-3 env VIDEO=0 HARVEST_RING_LAYOUT=cshape \
     HARVEST_STRATEGY=score_herd HARVEST_PHASE_JITTER=0 scripts/e2e_run.sh opt_cshape_v1
   ```
3. Optional further trims if pushing toward <30 h: acquire **Golden Axe (`0x14`)** via Goddess Pond (`0xF4`) in Year 1 for 1-hit `HOUSE_WOOD` + outer stumps (~120k f), and investigate **Golden Hoe (`0x12`)** / **Golden Sickle (`0x11`)** AoE swings in `GrassPlantTask`.

---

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
