# ALTTP plan

Updated 2026-12-14. Verified power-on facts live in [STATUS.md](STATUS.md);
operational commands and traps live in [../AGENTS.md](../AGENTS.md); vocabulary
lives in [../CONTEXT.md](../CONTEXT.md).

## Current bottleneck

`v13_c12_turtle_rock_crystal7_clean` (`484,948f`, `2:14:42.47`, `0L/0W/0D`,
independently audited PASS) arrives naturally at **Turtle Rock Exit (`DW OW 0x47
(3848, 315)`)** with **All 7/7 Crystals (`0x7F`)**, `112/112 HP`, `128/128`
magic, Mirror Shield (`$F35A=3`), Blue Mail, Quake, Ether, Fire Rod, Ice Rod,
Flute Bird, Cane of Somaria, `rupees=87`, `bombs=1`, and `arrows=18`.

All 14 endgame legs (`routes/ganons_tower/{legs,boss}.py`: Ganon's Tower ->
Agahnim 2 -> Witch's Hut full heal -> Ganon Phases 1–4 -> Triforce `0x19` ->
Staff Credits `0x1A`) are **already verified Clean NMG (`62,249f`, `0L/0W/0D`,
`final_mode_0x1a: true`)** on dev checkpoints (`recordings/ganons_tower_c13_dev/`).

Only two final steps remain to reach **M8 Full-Game Clean Credits**:

1. **Finish & verify `routes/dark_world_ow/tr_to_gt.py` (C12 -> C13 Overworld Bridge):**
   Starting from `recordings/review/v13_c12_turtle_rock_crystal7_clean/leg_c12_tr_10_a4_trinexx_to_ow47_leave.state`:
   - **Leg 1 (`t2g_01_47_to_tempered_sword`):** Rescues Frog `0x1A` on `DW 0x69 (608, 2704)`,
     mirrors to `LW 0x29`, walks to Smithy `0x0121`, and completes Dwarf reunion (`fol: 8 -> 0`).
     *Remaining fix:* verify exact Smithy talk position/prompt inside `0x0121` after re-entry
     to pay `10r` (`sw -> 0xFF`) and pick up Tempered Sword (`sw == 3`).
   - **Leg 2 (`t2g_02_super_bomb_pyramid_fairy`):** Bomb Hype Cave on `DW 0x74 (2440, 3200)` ->
     talk to NPC `0xBB` at `(7552, 9078)` (`+300r` -> `377r`) -> Bomb Shop (`DW 0x6C`) Super Bomb
     (`100r`) -> escort to Pyramid crack (`DW 0x5B (1912, 1984)`) -> Pyramid Fairy (`0x0116`)
     **Gold Sword (`sw=4`) + Silver Arrows (`bow=4`)**.
   - **Leg 3 (`t2g_03_dm_7crystals_gt_000c`):** Mirror `DW 0x5B -> LW 0x1B` -> Witch's Hut heal ->
     Flute #1 Death Mountain -> `LW 0x05` lower east DW Portal -> `DW 0x45` Shop `0x0112` (buy
     10 Bombs `50r` at `(1452, 9080)`) -> Super Bunny Cave (`0x00F8 -> 0x00E8`) -> `DW 0x43 (2302, 363)`
     7-Crystal cutscene -> **Ganon's Tower Lobby (`IN 0x000C`)**.
2. **Run natural Ganon's Tower + Ganon + Credits & splice `v14_m8_ganon_credits_clean`:**
   - Run `routes/ganons_tower/legs.py --start 1 --end 14 --start-state recordings/c13_tr_to_gt_natural/gt_lobby_000c.state --out-dir recordings/ganons_tower_c13_natural --jobs 4` and `--verify`.
   - Append the 3 `c13_ow_*` legs + 14 `c13_gt_*` legs to `policies/route_profiles/nmg_mainline.json`.
   - Build `recordings/mainline/v14_m8_ganon_credits_clean.{npz,json}` via `alttp.splice policy build`, pass standalone `scripts/audit_master_tape.py` (`0L/0W/0D`, `mode == 0x1A`), run `alttp.review trace` + `report`, and promote ALttP to **M8** in `STATUS.md` and `docs/manifests/alttp.yaml`.

## Next acceptance test

1. Fix the Smithy `0x0121` post-reunion prompt in `routes/dark_world_ow/tr_to_gt.py`, run Legs `1..3` + `--verify` to produce `recordings/c13_tr_to_gt_natural/gt_lobby_000c.state`, then run natural GT Legs `1..14` + splice & audit `v14_m8_ganon_credits_clean`.

## Parallel quality track (live skill hardening, post-M8)

- Promote `override` legs in `policies/route_profiles/nmg_mainline.json` back
  to deterministic live `skill` / `beam` / `tas_follow` executors (starting from
  `policies/route_profiles/nmg_mainline_live_skills.json`).
- Trim the top review findings flagged in `recordings/review/*/review.md` via
  `alttp.splice policy ab`.

## Deferred / infrastructure notes

- `PORT_PLAN.md` remains as historical AP task archive; live route work uses
  `policies/route_profiles/nmg_mainline.json` and `alttp.splice` / `alttp.review`.
- Preserve `recordings/clean_escape_20261002/` and `recordings/ember/01-rebuild-c9/`
  untouched as historical C1/C9 prefixes.
