# Plan — Uncharted Waters: New Horizons (SNES) Autoplay Bot

Goal: Clean, deterministic autoplay bot for Uncharted Waters: New Horizons
(SNES), driving João Franco's full campaign from power-on (`retro.State.NONE`)
through credits.

## Automation milestones (M1 -> M8)

- [x] **M1 power-on startup**: `BootJoaoNewGameTask` (`joao_campaign.py`) runs
  `retro.State.NONE` -> New Game -> João Franco -> controllable Lisbon `(27, 19)`
  in 4,828 frames with zero state loads and zero RAM writes.
- [x] **M2 core instrumentation**: Verified `u32_le` gold/bank gold, all 3 fames,
  real calendar (`0xE05A..0xE05D`), true `town_x`/`town_y`, 4-slot flagship cargo,
  live NPC/clerk table (`0x6024`), live 32×32 town tilemap (`0x0E6A7`), and live
  ASCII dialogue buffer (`0x0DF3E`). See [dossier.md](dossier.md) and [ram_map.md](ram_map.md).
- [x] **M3–M5 Clean chained opening loop**: Universal tilemap town walk + clerk
  interaction + Harbor auto-supply/cast-off + A* sea navigation + Anchor docking
  chained from power-on: `NONE -> Ch0 Lisbon -> Seville -> Lisbon` (25,318 frames,
  zero state loads, verified in `tests/test_joao_layers.py`).

### Remaining milestones (M6 -> M8)

1. **Economy & fame loops (M5+ foundation)**:
   - [x] Cursor-driven `MarketTradeTask` (2D cursor `0xE233`/`0xE235`/`0xE237`,
     live ASCII prompt `0x0056`, sell-all + buy by good ID/name) and
     `InnRestTask` (default 8:00 AM or custom 24-hour checkout).
   - [x] Verified repeatable Clean profitable `Athens <-> Istanbul` (`Art` /
     `Carpet`) trade loop (`+4,002g` net profit in 19,389 frames via
     `build_trade_loop_beats` / `joao-run --trade-loop`).
   - [x] Built & verified `GuildTask` (Adventurer's Guild jobs, Round Earth
     Society donations, Collector Mansion discovery reports), `ShipyardTask`
     (`buy_used` + live keyboard ship naming, `buy_new`, `repair`, `sell`,
     `remodel_capacity`, `invest`), `ItemShopTask` (buy/sell verified against
     `0x819D` inventory), and `BarTask` (`recruit` + crew assignment, `dismiss`,
     `treat`).
   - [x] Verified Clean power-on `--tiara-remodel` campaign (`NONE -> Ch0 ->
     10 PM Christiana Aquamarine Tiara -> Item Shop sell +2,500g -> Shipyard
     remodel Hermes II to 100 cargo -> Seville -> Lisbon`, 15/15 beats in
     37,069 frames).
   - [x] Added X-menu item equip (`EquipItemTask`, verified against live `0xCFE6` equipped bit `0x10`), at-sea village discovery (`VillageDiscoverTask`, verified against live 98-entry `0xCD14` table on Timbuktu Clay Mosque & Stonehenge), Amsterdam Mercator Cartography/Contract/Map Report (`0x0D` sign), and chained Clean power-on Ch0 -> Ch1 Stonehenge -> Bordeaux Mordes payout (`--ch1-discovery`, 17/17 beats in 48,447 frames).
2. **Remaining M2/M6 instrumentation**:
   - [x] Mapped João story progression WRAM block (`story_chapter` `0x603C`,
     `story_stage` `0x603D`, `story_event_flags` `0x603E`, `story_fame_gate`
     `0x604A`) and verbatim ROM ending detector (`is_joao_ending_dialog`).
   - [x] Decoded full 10-slot fleet roster (`0xABD7`, stride `0x19`) and
     20-slot player item inventory (`0x819D`) into `uwnh_state.py`.
   - [ ] Map naval battle / personal duel screen & RAM signatures.
   - [ ] Mark ROM-requiring tests with `@pytest.mark.rom` so cloud `pytest -m "not rom"`
     runs cleanly without ROM skips.
3. **M6 João storyline Composer & combat**:
   - Encode every João chapter milestone, mate recruitment, fame gate, and
     story port visit as a single route graph in `joao_campaign.py`.
   - Add naval combat (flee vs flagship-snipe/board) and personal duel policies
     for mandatory story battles.
4. **M7–M8 continuous dry run & capture**:
   - Continuous Clean power-on -> João credits dry run passing all integrity
     invariants, followed by verified audiovisual capture.

## Codebase hygiene (`CODING_STANDARDS.md`)

- Trim `sea_nav_tasks.py` (~1130 LOC) back below the ~1000 LOC soft max by
  pruning dead legacy helpers once `joao_campaign.py` supersedes them.
- Consolidate tiny/sibling CLI wrappers (`cli_utils.py`, `static_menu.py`,
  `sea_navigation.py` barrel) when touching CLI code.
- Prune unreferenced exploratory save states in
  `custom_integrations/UnchartedWatersNewHorizons-Snes/` down to canonical
  anchors documented in [screens/state_matrix.md](screens/state_matrix.md).
