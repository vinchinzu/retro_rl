# Status — Uncharted Waters: New Horizons (SNES)

## Program gate

| Field | Value |
|-------|-------|
| Current maturity | M5 |
| Last verification | 2026-12-14 |
| Runtime class | Bronze |
| Intervention class | Clean |
| Integration | `UnchartedWatersNewHorizons-Snes` |
| ROM zip | `Uncharted Waters - New Horizons.zip` |
| ROM SHA-1 | `c798b09bcc37f71068e6fc711278b7f31a6854ac` |

## Verified

- **M1 cold boot (`joao_campaign.py` `BootJoaoNewGameTask`)**: Clean power-on
  from `retro.State.NONE` -> Title Menu -> New Game -> João Franco -> Name
  Entry -> intro cutscenes -> controllable Lisbon `(27, 19)` on `1522-05-17`
  in 4,828 frames (zero state loads, zero RAM writes).
- **RAM instrumentation (`uwnh_state.py`, `market_rates.py`, [ram_map.md](ram_map.md), [dossier.md](dossier.md))**:
  - `gold` (`u32_le` at `0x65F4`) and `bank_gold` (`u32_le` at `0x65F8`).
  - All 3 fames: `trade_fame` (`0x65A0`), `piracy_fame` (`0x65A2`), `adventure_fame` (`0x65A4`).
  - Real in-game calendar (`0xE05A..0xE05D`: `year`, `month`, `day`, `half_hour` -> `time_hour`/`time_minute`).
  - True world-space town coordinates (`town_x = camera_x + screen_x`, `town_y = camera_y + screen_y`).
  - Flagship 4-slot cargo hold (`read_flagship_cargo`), `flagship_type_id` (`0xABE9`), **full 10-slot fleet roster** (`read_fleet_roster` at `0xABD7`, stride `0x19`: name, `ship_type_id`, `hull_flags`, `crew_capacity`, `cargo_capacity`), **20-slot player item inventory** (`read_item_inventory` at `0x819D`), **live equipped-item bitfield** (`read_equipped_items` at `0xCFE6 + id*0x17`, bit `0x10`), **live 98-entry village/discovery table** (`read_discoveries` / `read_active_discoveries` at `0xCD14`, stride 7: exact `world_x`, `world_y`, value tier, and active/sighted/discovered/reported flags), live NPC/clerk table (`read_npcs` at `0x6024`, indoor clerk = `npcs[0]`), live 32×32 WRAM town tilemap (`read_town_tilemap` at `0x0E6A7`), live ASCII dialogue (`read_dialog_text` at `0x0DF3E`) and quantity/checkout prompt buffer (`read_prompt_text` at `0x0056`), 2D menu cursor (`menu_cursor_slot` `0xE233`, `menu_cursor_col` `0xE235`, `menu_cursor_pos` `0xE237`), and live market-rate subindices (`0xBE96..0xBE9F`).
  - João story progression WRAM block (`story_chapter` `0x603C`, `story_stage` `0x603D`, `story_event_flags` `0x603E` verified live bit-by-bit across Ch0, `story_fame_gate` `0x604A` = `0`/`2000`/`8000`) and verbatim ROM ending detector (`is_joao_ending_dialog`).
- **Screen classifier (`uwnh_screens.py`)**: port-agnostic classifier across
  boot screens (`TITLE_MENU`, `CHARACTER_SELECT`, `NAME_ENTRY`), `PORT_OVERVIEW`,
  `INDOOR_WALK`, `is_controllable_town()`, dialogue, quantity prompt, and all
  facility menus (`HARBOR_MENU`, `MARKET_MENU`, `BAR_MENU`, `INN_MENU`,
  `BANK_MENU`, `GUILD_MENU`, `ITEM_SHOP_MENU`, `CHURCH_MENU`, `SHIPYARD_MENU`).
- **Universal 100-port town navigation (`town_nav.py`, `town_tasks.py`)**:
  - Live WRAM 32×32 tilemap building discovery (`0x06/0x07` = `church`/`mosque`/`round_earth`, `0x09` = `guild`, `0x0A` = `mansion`/`collector`, `0x0D` = `cartographer`/`mercator`, doors `0x87/0x8A/0x8B` scanned across `dx in (-2..2)`) and BFS pathfinding (`find_town_path`), verified across Lisbon, Seville, Athens, Istanbul, Genoa, Bordeaux, Amsterdam, and Timbuktu.
  - `TilemapWalkTask`, `EnterAndTalkToClerkTask` (walks to `npcs[0]` at `(cx, cy+2)`), and south-wall doorway-scanning `ExitBuildingWalkTask`.
- **Port-agnostic Economy, Facility, & X-Menu automation (`port_actions.py`, `port_menu.py`, `harbor_entry.py`, `trade_corridor.py`)**:
  - `EquipItemTask` (`port_menu.py`): closed-loop X-menu (`0x005D` wheel -> Center -> Item -> 5-per-page `0xE233` slot navigation -> item card Thumbs Up -> live `0xCFE6` bit `0x10` confirmation -> return to town), verified equipping/unequipping Rapier (`id=3`) and Half Plate (`id=18`) plus single-page Ch0 inventory.
  - `InnRestTask`: default 8:00 AM wake-up or custom 24-hour wake-up (e.g. 2:00 AM secret shop, 10:00 PM Christiana's tiara) via live ASCII prompt buffer `0x0056`, with `only_if_closed=True` skipping daytime rests; verified in Athens, Istanbul, Lisbon, Bordeaux, and Timbuktu.
  - `MarketTradeTask`: 2D cursor-driven (`0xE233`/`0xE235`/`0xE237`) sell-all + commodity buy (by ROM good ID or name via `RomTradeModel`), exact/max quantity entry with `reserve_gold`/`reserve_holds`, verified in Lisbon, Athens, and Istanbul.
  - `ItemShopTask`: cursor-driven buy (by slot) and sell (by slot or ROM item ID against live `0x819D` inventory); verified buying Quadrant (`-4,000g`) and selling Aquamarine Tiara (`+2,500g`).
  - `ShipyardTask`: cursor- and prompt-driven `buy_used` (including live Ship Name keyboard entry `A -> UP -> LEFT -> A`), `buy_new`, `repair`, `sell`, `remodel_capacity` (crew bunks + gun ports via `0x0056`), and `invest`; verified remodeling Hermes II (`crew 30->20, cargo 80->100`) and purchasing/naming a 2nd ship against the live 10-slot fleet roster (`0xABD7`).
  - `GuildTask`: port-agnostic Adventurer's Guild jobs (`0x09`), Round Earth Society / Church donations (`0x06`, verified `-100g`), Collector Mansion discovery reports (`0x0A`, with automatic first-visit `"Comtract"` signing verified with Professor Mordes in Bordeaux `+2,500g / +80 adv`), and Cartographer (`0x0D`, verified `learn_skills` Cartography + `contract` + `report_map` with Mercator in Amsterdam).
  - `BarTask`: port-agnostic `recruit` (hires sailors + assigns max crew to flagship), `dismiss`, and `treat` via `0x0056`.
  - **Clean profitable trade loop (`python -m uwnh joao-run --state sail_to_athens --trade-loop athens:Art:istanbul:Carpet --buy-qty 50`)**: 10/10 beats SUCCESS in 19,389 frames (`+4,002g` net profit: `29,720 -> 33,722g`, auto-resting on all 3 nighttime/early arrivals and clearing the Dardanelles both ways).
- **Sea navigation, deterministic docking, & village discovery (`sea_nav_utils.py`, `sea_nav_tasks.py`, `joao_campaign.py`)**:
  - Full 100-port coordinate table, ROM trade snapshot (`datasets/trading/rom_trade_model.json`), bidirectional A* water router (`plan_route_between_points` + coordinate-targeted `plan_route_to_world_xy`) with verified Lisbon, Seville, Athens, and Amsterdam Zuiderzee harbor channel tiles, plus coastline-unstick sidestepping and dock-approach heading rotation.
  - Auto-dock `"Would you like to stop in <Port>?"` prompt protection (`port_id == 0x48`), closed-loop Sea Wheel Anchor cursor steering (`sea_wheel_cursor` `0x005D`: `0=Sail, 1=Lookout, 2=Anchor, 3=Parley, 4=Battle`), closed-loop Red Landing Flag 8-slot orbit aiming (`sea_flag_slot` `0x13BD7`: `0=NNW..7=WNW`), at-sea story dialogue clearing (Domingo stowaway), and `require_port_entry` waiting for controllable destination town (`WorldMap_Near_Lisbon -> lisbon` in 491 frames).
  - `VillageDiscoverTask`: reads live active undiscovered villages from WRAM `0xCD14`, sails via `WorldMapRouteTask(target_xy=...)` (with direct narrow-river approach fallback for Niger/Nile/Amazon), lands via Sea Wheel Anchor + Red Landing Flag octant aiming + empty-coast abort/slide retry, runs `Search` / `Entertain` (Give Food) until `flags & 0x20`, and casts off back to open sea; verified live on Timbuktu Clay Mosque (`id=11`) and Stonehenge (`id=0`).
- **M5+ Clean chained João Ch0 -> Ch1 campaign (`joao_campaign.py`, `python -m uwnh joao-run`)**:
  - Single continuous run from `retro.State.NONE` (`--ch1-discovery`, 17/17 beats SUCCESS in 48,447 frames, zero state loads, zero RAM writes):
    `boot` -> `ch0_franco_house` -> `ch0_bar_goodbye` (`1,000g`) -> `ch0_guild_enrico` -> `ch0_item_shop_rapier` -> `ch0_shipyard_hermes` -> `ch0_equip_rapier` (`eq=(3,)`) -> `ch0_rest_10pm` -> `ch0_christiana_tiara` (`Aquamarine Tiara`) -> `ch0_rest_10am` -> `ch0_sell_tiara` (`3,500g`) -> `ch0_remodel_hermes` (`Hermes II: 20 crew / 100 cargo`, `3,260g`) -> `ch1_depart_lisbon` -> `ch1_discover_village` (Domingo stowaway cleared `ch=0.0->1.0`, Stonehenge auto-sighted `+50 adv` & discovered `0x64`) -> `ch1_sail_bordeaux` (`port=27`) -> `ch1_rest_bordeaux` -> `ch1_report_bordeaux` (auto-contract + Mordes payout `4,960g`, `adv=130`, `v0=0x74`, controllable Bordeaux).
  - Also verified `--tiara-remodel --target-port seville --return-port lisbon` (15/15 beats in 37,069 frames) and Bordeaux -> Amsterdam Mercator Cartography + Contract + Map Report (`port=33`).
  - Full test suite verified: `HEADLESS=1 QT_QPA_PLATFORM=offscreen uv run pytest snes/uwnh/tests -q` (**274 passed, 3 skipped, 1 xfailed, 0 failed**, 122 subtests passed).

## Not done

- João storyline route graph (M6: Ch1 discovery/trade funding to Bordeaux Mordes & Amsterdam Mercator -> Ch2 Prince Alberto rescue at `adventure_fame >= 2000` -> Ch3 Catalina/Ali/Sapha -> Ch4 Massawa/Staff of Poseidon -> Ch5 Zipangu/Neo-Atlantis -> Prime Minister ending).
- Naval combat and personal duel screen/RAM signatures and policies (e.g. Kahn, Catalina, Turkish fleets, Rudolph, Martínez encounters).
- Continuous full-campaign dry run and audiovisual capture (M7–M8).

## Next

Chain multi-village discovery + Mercator map-reporting / Athens–Istanbul funding to reach `adventure_fame >= 2000` (`story_fame_gate == 2000`), map personal duel & naval combat RAM/screen signatures, and implement Chapter 2 Prince Alberto rescue (pub rumor -> lodge/shipyard Kahn duel -> Catalina -> Lisbon Castle & Franco House Flamberge) toward M6.
