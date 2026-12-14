# Game Dossier — Uncharted Waters: New Horizons (SNES)

Authoritative reference for the Clean automated **João Franco** campaign
(`retro.State.NONE` -> João credits). All RAM offsets below are
`env.get_ram()` indices (`SNES WRAM + 0x4000`, where `0x0000..0x1FFF` mirrors
WRAM `$7E0000-$7E1FFF`, `0x2000..0x3FFF` is SRAM, and `0x4000..0x23FFF` is full
128 KB SNES WRAM).

## 1. Emulator-Verified Core WRAM Map

| Field | `env` addr | WRAM addr | Type | `[emulator-verified]` Semantics |
|-------|------------|-----------|------|----------------------------------|
| `game_mode` | `0x0030` | `0x0030` | `u8` | `0x40` outdoor town, `0x3C` indoor walk, `0x00` indoor menu, `0x90` X-menu/dialogue, `0x1A` world map, `0x78` world-map overlay, `0x10` title menu |
| `menu_flag_alt` | `0x0038` | `0x0038` | `u8` | `0x00` town, `0x10` X-menu open |
| `menu_indicator` / `dialog_active` | `0x0052` | `0x0052` | `u8` | `0x10`/`0x57` town, `0x0F` port/prompt menu, `0x50` static choice, `0x09`/`0x0B` dialogue, `0x46` sea, `0x26` name entry |
| `menu_depth` | `0x0054` | `0x0054` | `u8` | `0x04` controllable outdoor town, `0x01` top menu, `0x03` quantity prompt, `0xA0` harbor menu, `0x90` system/bank menu, `0x88` shipyard, `0x78` market, `0x68` guild |
| `prompt_text` | `0x0056` | `0x0056` | `ASCIIZ` | Live ASCII digit/time buffer during `Screen.QUANTITY_PROMPT` (e.g. `"00"`, `"27"`, `"02A"`, `"12P"`) |
| `port_id` | `0x0120` | `0x0120` | `u8` | Scene/subscene code (`0x03` harbor/guild, `0x04` bank, `0x05` system, `0x06` shipyard/char select, `0x64` harbor supply, `0xC8` market price list) |
| `quantity_active` / `quantity_value` | `0x1878` / `0x187A` | — | `u8` | `0x81` when buy/sell lot quantity prompt active; current selected lot count |
| `port_rom_index` | `0x6016` | `0x2016` | `u8` | Canonical ROM port index `0..99` (`0` Lisbon, `1` Seville, `2` Istanbul, `8` Genoa, `16` Athens, `18` Alexandria, `27` Bordeaux, `33` Amsterdam, `56` Cayenne, `64` Timbuktu, `74` Massawa, `98` Sakai, `99` Nagasaki; `255` at sea/boot) |
| `camera_x` / `camera_y` | `0x601C` / `0x601E` | `0x201C` / `0x201E` | `u16` | Top-left viewport tile scroll in town (`0, 0` indoors) |
| `screen_x` / `screen_y` | `0x6020` / `0x6022` | `0x2020` / `0x2022` | `u16` | Player tile offset within viewport; **true town tile = `(camera_x + screen_x, camera_y + screen_y)`** |
| `npcs[0..5]` | `0x6024` | `0x2024` | `6×(u8,u8,u8)` | Active outdoor/indoor NPCs `(x, y, facing)`, terminated by `(0xFF, 0xFF)`. **Indoors, `npcs[0]` is always the facility clerk; interact from `(cx, cy + 2)` facing UP.** |
| `story_chapter` / `story_stage` | `0x603C` / `0x603D` | `0x203C..203D` | `2×u8` | João story arc (`0` Ch0, `1` Ch1–Ch2, `2` Ch3+) and sub-stage (`0->1` Ch0 cast-off; `0->2` Duke Franco trial; `8` Ch3+) |
| `story_event_flags` / `story_fame_gate` | `0x603E` / `0x604A` | `0x203E` / `0x204A` | `2×u16` | Per-chapter event bitmask (Ch0: `0x0001` Franco, `0x0002` Tiara, `0x0004` Guild, `0x0008` Shipyard, `0x0010` Intro, `0x0020` Bar, `0x0200` Item Shop) and next adventure-fame threshold (`0`, `2000`, `8000`) |
| `crew_count` | `0x6444` | `0x2444` | `u8` | Flagship sailor count |
| `trade_fame` / `piracy_fame` / `adventure_fame` | `0x65A0` / `0x65A2` / `0x65A4` | `0x25A0..25A5` | `3×u16` | All three cumulative fame counters (LE). Verified: Start `0/0/0`, Bordeaux `0/0/280`, Athens `1180/0/280`, `lisbon_meet_king` `1180/1000/28060` |
| `gold` | `0x65F4` | `0x25F4` | `u32` | **Little-endian 32-bit** player gold (replaces legacy buggy `0x65F3 u16_be`). Verified: `0`, `1000`, `36->14`, `90855->93355 (+2500)`, `184588` |
| `bank_gold` | `0x65F8` | `0x25F8` | `u32` | Bank deposit balance (LE) |
| `world_x` / `world_y` | `0x81BB` / `0x81BD` | `0x41BB` / `0x41BD` | `u16` | World-map ship position (`2160×1080` wrap-X coordinate space matching `map_config.PORT_TABLE`) |
| `sea_input_dir` / `flagship_speed` | `0x81D5` / `0x81EB` | `0x41D5` / `0x41EB` | `u8` | 8-way compass helm `0..7` (`0=N..7=NW`); flagship speed `0..255` |
| `wind_force` / `wind_direction` / `nav_angle` | `0x89AD` / `0x8E33` / `0x8E35` | `0x49AD` / `0x4E33` / `0x4E35` | `u8/u16/u8` | Zone-fixed wind strength `0..15`, wind bearing `0..359°`, resultant nav angle `0..255` |
| `supplies_{food,water,lumber,shot}` | `0xA619..0xA61F` | `0x6619..0x661F` | `4×u16` | Flagship raw supplies (`HUD = raw // 10`); fleet stride is `0x1E` (30 bytes per ship) |
| `cargo_holds[0..3]` | `0xA625..0xA62C` & `0xA62F..0xA632` | `0x6625..0x6632` | `4×u16` + `4×u8` | Flagship 4 cargo slots: lot quantities (`u16_le`) + commodity IDs (`u8`, `0xFF` = empty). Verified on Seville fish buy (`0xA627: 1->2`, good `0x0C` Fish; slot 0 `0x2A` Porcelain) |
| `flagship_type_id` | `0xABE9` | `0x6BE9` | `u8` | Flagship ship class (`0xFF` none, `0x05` Latino Caravela "Hermes II") |
| `dialog_text` | `0x0DF3E` | `0x9F3E` | `ASCIIZ` | Live null-terminated ASCII dialogue buffer (~224 bytes) |
| `calendar_{year,month,day,half_hour}` | `0xE05A..0xE05D` | `0xA05A..0xA05D` | `4×u8` | Real in-game clock: `year = 1501 + [0]`, `month = 1 + [1]`, `day = 1 + [2]`, `half_hour = [3]` (`hour = hh // 2`, `minute = (hh % 2) * 30`) |
| `menu_cursor_{slot,col,pos}` | `0xE233`/`0xE235`/`0xE237` | `0xA233..A237` | `3×u8` | 0-based linear slot (`row*cols+col`), 2-column index (`0..1`), and active row cursor |
| `town_tilemap` | `0x0E6A7` | `0xA6A7` | `32×32 u8` | **Live decompressed 32×32 town tilemap** across all 100 ports |

## 2. Universal Town Tilemap & Building Sign Table (`0x0E6A7`)

Every port town loads its `32×32` tilemap into `env 0x0E6A7..0x0EAA6`. Building
signs are fixed tile IDs `0x01..0x0E` directly above door tiles (`0x8A`/`0x8B`):

| Sign ID | Building | Aliases / Story Role |
|---------|----------|----------------------|
| `0x01` | `harbor` | Supply, Sail/Cast Off, Moor |
| `0x02` | `inn` | Rest until target hour (e.g. 2:00 AM secret shop, 10:00 AM Christiana), Treat |
| `0x03` | `bar` | Hire sailors, gossip/story triggers (Lucia/Carlotta, Sapha, Ali) |
| `0x04` | `fortune_teller` | Luck / fortune |
| `0x05` | `item_shop` | Free Rapier (Lisbon Ch.0), buy/sell weapons, armor, balms, tiaras |
| `0x06` / `0x07` | `church` | Church / Mosque / Round Earth Society (Lisbon: recruit Enrico, `Study / Donate`; Massawa Mosque; Sakai Church) |
| `0x08` | `market` | Buy/sell 46 trade commodities |
| `0x09` | `guild` | Adventurer's Guild (`Job Assignment / Country Info / Port Location`; Ch5 Enrico's letter) |
| `0x0A` | `mansion` | Franco House (Lisbon), Collector Mordes (Bordeaux) |
| `0x0B` | `bank` | Deposit / Withdraw / Borrow / Repay |
| `0x0C` | `shipyard` | Free Hermes II (Lisbon Ch.0), New/Used/Repair/Sell/Remodel/Invest |
| `0x0D` | `cartographer` | Mercator (Amsterdam: Learn Cartography, Contract, Report explored sea maps) |
| `0x0E` | `palace` | King / Lord palace (Lisbon Castle, Massawa Lord Tafari) |

Walkable outdoor tiles across European/Mediterranean/Middle-Eastern tilesets:
`{0x10, 0x13, 0x16, 0x18, 0x1C, 0x20, 0x28, 0x2F, 0x33, 0x37, 0x38..0x3D}`.
`town_nav.find_building_doors(ram)` and `town_nav.find_town_path(ram, ...)`
compute exact 4-way paths avoiding buildings, walls, water, and wandering NPCs.

## 3. João Franco Clean Campaign Route (M1 -> M8)

Source: `docs/guide_easpolar.md` (Section 1: João Franco).

1. **M1 Cold Boot (`retro.State.NONE` -> Lisbon)**:
   - Splash skip (`START`) -> `NEW GAME` (`A`) -> Character Select João (`A`) ->
     Confirm João (`A`) -> Change name? No (`B`) -> Ready? Yes (`A`) ->
     Clear opening mansion/bar cutscene (`A` pulses) -> Controllable Lisbon at
     `(27, 19)`, `1522-05-17`, `menu_depth == 0x04`.
2. **Chapter 0 — Lisbon Setup (Natural Entry)**:
   - **Franco House (`0x0A`)**: Duke Leon assigns Atlantis quest; Rocco Alemkel joins.
   - **Bar (`0x03`)**: Say goodbye to Lucia & Carlotta -> receive `1,000` gold.
   - **Guild / Round Earth Society (`0x06`)**: Recruit Professor Enrico Malione.
   - **Item Shop (`0x05`)**: Receive free Rapier.
   - **Shipyard (`0x0C`)**: Receive Latino Caravela *"Hermes II"* (`flagship_type_id=0x05`).
   - *(Optional)* Re-visit Franco House 10:00 AM–12:00 PM for Christiana's Aquamarine Tiara, sell at Item Shop, equip Rapier.
3. **Chapter 1 — First Voyage & Early Economy**:
   - **Harbor (`0x01`)**: Clear Rocco's harbor tutorial dialogue -> buy food & water -> cast off.
   - **At Sea**: Clear **Domingo Manana** stowaway cutscene (`Screen.DIALOGUE` handled inside `WorldMapRouteTask`).
   - Early trade / discovery funding: Lisbon <-> Seville / Athens <-> Istanbul trade loop or northern/Nile discovery run -> report to Professor Mordes in Bordeaux (`0x0A`) -> contract with Mercator in Amsterdam (`0x0A`) -> upgrade ship (Sloop / La Reale / Venetian Galeass).
4. **Chapter 2 — Prince Alberto Rescue (`adventure_fame >= 2000`)**:
   - Trigger pub rumor -> rescue Domingo (Prince Alberto) from Pirate Antonio Kahn -> Catalina Erantzo encounter -> return to Lisbon Castle & Franco House (reject Leon's retirement offer -> receive Flamberge sword).
5. **Chapter 3 — Catalina Pursuit & Ali / Sapha (`adventure_fame >= 8000` -> `25000+`)**:
   - Survive/defeat Catalina fleets -> Ali asks João to find Sapha -> Lisbon cafe -> Basra pub -> Istanbul lodge -> reach `25,000+` adventure fame -> Ali directs João to Massawa.
6. **Chapter 4 — Massawa & Staff of Poseidon**:
   - Massawa Mosque (`0x09`) & Palace (`0x0E`, Lord Tafari) -> return to Lisbon (Pietro Conti dispatched) -> invest in Bristol/Hamburg shipyard -> return to Massawa -> defeat 2 Turkish fleets -> receive Royal Crown -> Catalina reconciliation.
7. **Chapter 5 — Zipangu & Neo-Atlantis (`adventure_fame >= 41000+`)**:
   - Escort Enrico to Nagasaki -> return to Lisbon Guild for Enrico's letter -> sail to Sakai Church (`0x09`) -> Neo-Atlantis revealed on Amazon River -> build/retrieve battle fleet -> Cayenne cafe (rescue Lucia from Rudolph) -> ally with Catalina & Commander Ezequiel -> defeat Martinez's pirate fleet on the Amazon -> return to Lisbon Franco House -> **Prime Minister Ending & Credits**.

## 4. Rising-Edge & Core Quirks

- All menu/dialogue confirmations require **rising-edge pulses** (e.g. 4–8 frames held, 10–14 frames released), never continuous held `A`/`B`.
- Building fades take ~120–220 frames before `Screen.INDOOR_WALK` or `is_controllable_town` settles.
- World-map sailing can be interrupted at any time by `Screen.DIALOGUE` (Domingo stowaway, storms, sightings, story triggers); `WorldMapRouteTask` must pulse `A` whenever `detect_screen(state) == Screen.DIALOGUE`.
