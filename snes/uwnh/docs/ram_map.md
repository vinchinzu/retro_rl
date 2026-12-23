# Verified RAM Map — Uncharted Waters: New Horizons (SNES)

All offsets below are `env.get_ram()` indices as encoded in `uwnh_state.py`
(`CONFIRMED_ADDRESSES`) and `market_rates.py`. Detailed provenance and raw diff
experiments live in [ram/discovery_log.md](ram/discovery_log.md).

## Confirmed fields (`uwnh_state.py`)

| Field | `env` addr | Width | Notes / observed values | Primary consumers |
|-------|------------|-------|-------------------------|-------------------|
| `game_mode` / `menu_open` | `0x0030` | `u8` | `0x40` town, `0x90` X-menu, `0x00` indoor, `0x1A` sea | `uwnh_screens`, `town_nav`, `sea_nav_utils` |
| `menu_flag_alt` | `0x0038` | `u8` | `0x00` town, `0x10` menu open | `uwnh_screens` |
| `menu_indicator` / `dialog_active` | `0x0052` | `u8` | `0x57` town, `0x0F` menu, `0x46` sea, `0x09` dialogue | `uwnh_screens` |
| `menu_depth` | `0x0054` | `u8` | `0` town/base, `1` port menu, `2` world map | `uwnh_screens`, `port_actions` |
| `prompt_text` | `0x0056` | `ASCIIZ` | Live null-terminated ASCII input string on `QUANTITY_PROMPT` (e.g. `"27"`, `"02A"`) | `uwnh_state`, `campaign` |
| `sea_wheel_cursor` | `0x005D` | `u8` | At-sea 5-icon `+` action wheel cursor (`0=Sail`, `1=Lookout`, `2=Anchor`, `3=Parley`, `4=Battle`) | `uwnh_state`, `sea_nav_tasks` |
| `port_id` | `0x0120` | `u8` | Scene/facility subcode (not ROM port index) | `uwnh_screens`, `port_actions` |
| `quantity_active` | `0x1878` | `u8` | `0x80` inactive, `0x81` buy/sell quantity prompt active | `uwnh_screens`, `port_actions` |
| `quantity_value` | `0x187A` | `u8` | Current lot quantity in buy/sell prompt | `port_actions` |
| `port_rom_index` | `0x6016` | `u8` | Canonical ROM port index `0..99` (`0` Lisbon, `1` Seville, `18` Alexandria, `255` sea) | `sea_nav_utils`, `sea_nav_tasks`, `analysis_cmds` |
| `local_x` / `camera_x` | `0x601C` | `u16` | Town viewport scroll X (`0` indoors); `town_x = camera_x + screen_x` | `town_nav`, `town_tasks` |
| `camera_y` | `0x601E` | `u16` | Town viewport scroll Y (`0` indoors); `town_y = camera_y + screen_y` | `town_nav`, `town_tasks` |
| `indoor_x` / `screen_x` | `0x6020` | `u16` | Player viewport-relative X (indoor X when `camera_x == 0`) | `town_nav`, `town_tasks`, `port_actions` |
| `local_y` / `screen_y` | `0x6022` | `u16` | Player viewport-relative Y (indoor Y when `camera_y == 0`) | `town_nav`, `town_tasks` |
| `npcs[0..5]` | `0x6024` | `6×3 u8` | Active outdoor/indoor NPCs `(x, y, dir)` terminated by `0xFF, 0xFF`; indoors `npcs[0]` is always the counter clerk | `town_nav`, `town_tasks` |
| `story_chapter` | `0x603C` | `u8` | Major João campaign chapter (`0` Ch0/first voyage, `1` Ch1–Ch2, `2` Ch3+) | `uwnh_state`, `campaign` |
| `story_stage` | `0x603D` | `u8` | Sub-stage within current chapter (`0->1` Ch0 cast-off; `0->2` Duke Franco trial; `8` Ch3+) | `uwnh_state`, `campaign` |
| `story_event_flags` | `0x603E` | `u16` | Per-chapter completed event bitmask (Ch0: `0x01` Franco, `0x02` Tiara, `0x04` Guild, `0x08` Shipyard, `0x10` Intro, `0x20` Bar, `0x200` Item Shop) | `uwnh_state`, `campaign` |
| `story_fame_gate` | `0x604A` | `u16` | Adventure fame threshold for next story arc (`0` Ch0, `2000` Ch1/Ch2, `8000` Ch3) | `uwnh_state`, `campaign` |
| `crew_count` | `0x6444` | `u8` | Legacy byte (observed `251`, NOT active flagship crew); use `read_flagship_crew` (`0x81E6`) | `port_actions`, `analysis_cmds` |
| `flagship_crew` | `0x81E6` | `u8` | Verified active flagship sailor count in town & at sea (`0 -> 45` Lisbon Bar, `125 -> 154` Mecca Bar, `125 -> 0` in battle) | `uwnh_state`, `port_actions` |
| `ship_lookout_pct` / `ship_nav_pct` | `0xA621` / `0xA622` | `2×u8` | Active flagship Lookout % & Navigation % (default `25`/`50`, Combat % = `100 - nav - look`; `nav=0` refuses cast-off, `nav=1, look=0` = 99% Combat departs Harbor cleanly!) | `port_actions` |
| `ship_morale_init` | `0xA635` | `u8` | Active flagship morale/initialized byte (`0 -> 60` on recruit) | `port_actions` |
| `trade_fame` | `0x65A0` | `u16` | Cumulative trade fame (LE) | `uwnh_state` |
| `piracy_fame` | `0x65A2` | `u16` | Cumulative piracy fame (LE) | `uwnh_state` |
| `adventure_fame` | `0x65A4` | `u16` | Cumulative adventure/exploration fame (LE) | `analysis_cmds`, `test_fame_tracking` |
| `gold` | `0x65F4` | `u32` | **Little-endian 32-bit** current player gold (`gold_lo` `0x65F4` + `gold_hi` `0x65F6`) | `port_actions`, `campaign`, `uwnh_state` |
| `bank_gold` | `0x65F8` | `u32` | Bank deposit balance (LE) | `uwnh_state` |
| `world_x` | `0x81BB` | `u16` | World-map ship X (matches ROM port table) | `sea_nav_tasks`, `sea_nav_utils` |
| `world_y` | `0x81BD` | `u16` | World-map ship Y (matches ROM port table) | `sea_nav_tasks`, `sea_nav_utils` |
| `sea_input_dir` | `0x81D5` | `u8` | 8-way compass helm `0..7` (`0=N, 1=NE, …, 7=NW`); WRAM `0x7E41D5` | `sea_nav_tasks`, `sea_nav_utils` |
| `flagship_speed` | `0x81EB` | `u8` | Flagship sailing speed `0..255`; WRAM `0x7E41EB` | `uwnh_cheats`, `sea_nav_tasks` |
| `wind_force` | `0x89AD` | `u8` | Zone-fixed wind strength `0..15`; WRAM `0x7E49AD` | `sea_nav_tasks` |
| `wind_direction` | `0x8E33` | `u16` | Zone-fixed wind heading `0..359°` (`0=N, 90=E`); WRAM `0x7E4E33` | `sea_nav_tasks` |
| `nav_angle` | `0x8E35` | `u8` | Per-hull effective wind+current angle `0..255` -> `0..360°`; WRAM `0x7E4E35` | `sea_nav_tasks` |
| `supplies_food` | `0xA619` | `u16` | Raw food (HUD displays `raw // 10`); fleet stride `0x1E` | `port_actions`, `sea_nav_tasks` |
| `supplies_water` | `0xA61B` | `u16` | Raw water (HUD displays `raw // 10`) | `port_actions`, `sea_nav_tasks` |
| `supplies_lumber` | `0xA61D` | `u16` | Raw lumber (HUD displays `raw // 10`) | `port_actions` |
| `supplies_shot` | `0xA61F` | `u16` | Raw shot (HUD displays `raw // 10`) | `port_actions` |
| `cargo_holds[0..3]` | `0xA625..0xA632` | `4×u16 + 4×u8` | Flagship 4 cargo slots: lot quantities (`0xA625..0xA62B`) + good IDs (`0xA62F..0xA632`, `0xFF` empty) | `uwnh_state` |
| `items[0..19]` | `0x819D..0x81B0` | `20×u8` | Player item inventory (ROM item IDs matching `port_actions.ITEM_NAMES`, `0xFF` empty; WRAM `0x419D`) | `uwnh_state`, `port_actions` |
| `equipped_items` | `0xCFE6 + id×0x17` | `u8` bit `0x10` | Per-item flags byte in 100-entry item metadata table (WRAM `0x8FE6`, stride `0x17`); low nibble = item class, bit 4 (`0x10`) = equipped (verified live: Rapier `id=3` @ `0xD02B`, Half Plate `id=18` @ `0xD184`) | `uwnh_state`, `port_actions` |
| `discoveries[0..97]` | `0xCD14..0xCFC0` | `98×7B` | Live 98-entry village/discovery table (WRAM `0x8D14`, stride `7`): `[0..1]` `world_x`, `[2..3]` `world_y`, `[4]` state, `[5]` value tier (`10`..`100`), `[6]` flags (`0x80` inactive, `0x40` sighted, `0x20` discovered, `0x10` reported) | `uwnh_state`, `campaign` |
| `fleet[0..9]` | `0xABD7..0xACD0` | `10×25B` | Full 10-slot fleet roster (stride `0x19`; WRAM `0x6BD7`): `[0..17]` name, `[18]` `ship_type_id` (`0xFF` empty), `[19]` `hull_flags`, `[20]` `gun_or_min_crew`, `[21..22]` `crew_capacity` (`u16_le`), `[23..24]` `cargo_capacity` (`u16_le`) | `uwnh_state`, `port_actions` |
| `flagship_type_id` | `0xABE9` | `u8` | Flagship hull type (`fleet[0]` byte `+18`: `0xFF` none, `0x05` Latino Caravela) | `uwnh_state`, `campaign` |
| `dialog_text` | `0x0DF3E` | `ASCIIZ` | Live/recent dialogue text buffer (~224 bytes) | `uwnh_state`, `campaign` |
| `calendar_year_offset` | `0xE05A` | `u8` | `year = 1501 + value` (WRAM `0xA05A`) | `uwnh_state`, `campaign` |
| `calendar_month_zero` | `0xE05B` | `u8` | `month = 1 + value` (`0=Jan..11=Dec`, WRAM `0xA05B`) | `uwnh_state` |
| `calendar_day_zero` | `0xE05C` | `u8` | `day = 1 + value` (`0..30`, WRAM `0xA05C`) | `uwnh_state` |
| `calendar_half_hour` | `0xE05D` | `u8` | Half-hours since midnight `0..47` (`hour = v // 2`, `minute = (v % 2) * 30`, WRAM `0xA05D`) | `uwnh_state`, `port_actions` |
| `menu_cursor_slot` / `col` / `pos` | `0xE233` / `0xE235` / `0xE237` | `3×u8` | 0-based linear slot (`row*cols+col`), column (`0..1`), and row cursor; WRAM `0xA233..0xA237` | `port_actions`, `town_nav`, `campaign` |
| `town_tilemap` | `0x0E6A7` | `32×32 u8` | Live 32×32 town tilemap (building signs `0x01..0x0E`, doors `0x8A/0x8B`, roads/grass/piers) | `town_nav`, `town_tasks` |
| `sea_flag_slot` | `0x13BD7` | `u8` | At-sea Anchor Red Landing Flag 8-slot clockwise ring around ship (`0=NNW, 1=NNE, 2=ENE, 3=ESE, 4=SSE, 5=SSW, 6=WSW, 7=WNW`; WRAM `0x7EFBD7`, persists across attempts) | `uwnh_state`, `sea_nav_tasks` |
| `duel_card_cursor` / `player_hp` / `flag` | `0x0066` / `0x1349F` / `0x13559` | `u8` | Personal duel active cursor (`0..5`), tug-of-war HP (`1..199`, enemy = `200 - player`), active flag (`1`); card types @ `0x1355B`/`0x13567`, powers @ `0x13573`/`0x1357F`, turn phase @ `0x1358F`. Naval flagship duel card-pick uses `gm in {0x00,0x30,0xA0,0xB0}`, `mi in {0x09,0x0F,0x72}`, `md in {0,1}`, `pid in {0x00,0x0F,0x8C}` (`0x8C` after cursor step). Note: on Siddarth defense (`def=True`), `e_t[1]=2` rendered `T 6` (Thrust). | `uwnh_state`, `uwnh_screens`, `combat_tasks` |
| `story_chapter` / `story_stage` (Ch2–Ch4) | `0x603C` / `0x603D` | `u8` | Extended verified progression: `1.1` Ch2 rescue (`fl=0x0001` bar rumor, `0x0101` inn, `0x0102` shipyard Kahn#1/Catalina), `1.2` Lisbon finale (`0x0122` Kahn#2, `0x0126` save Leon, `0x012E` Flamberge), `2.8` post-Carlotta (Basra target), `2.9` post-Sapha (`0x604A=75`), `3.0` post-Istanbul Ali, `3.1` Lisbon dock (`0x604A=16000`), `3.2` post-Lisbon Inn Ali Massawa lead, `3.3` post-Massawa Mosque (`0x06/0x07`), `3.4` post-Massawa Mansion Tafari (`0x0A`), `3.5` post-Massawa Harbor cutscene, `3.6` post-Lisbon Franco House Pietro Conti dispatched (Tafari arms `0x6046 = year_offset*12+month_zero+1`, `0x6048 = cur_year_month`, `0x604C = day_zero`; e.g. `291`/`290`/`18`; resting `1525-03-31 -> 1525-05-01` (`day_zero=0`) missed `day_zero>=30`, resting to `1525-05-31` triggered immediately!), `3.7` Massawa Mansion re-visit >=30 days later (Turkey attack started!), `3.8` Massawa Mansion defense accepted (`0x604A=15718`), `3.9` Massawa Harbor Catalina lets Joao fight Turks, `3.10` Turkish Fleet #1 battle in Bab-el-Mandeb `(434..439, 534..540)` (`Siddarth`, `Scimitar`+`Half Plate`, 5 ships, 276 crew) | `uwnh_state`, `campaign` |

## Additional Round 4 Verified UI Signatures

- **Bar crew-transfer ship list**: `pid = 0x64 + cursor` (`0x64..0x6D`), `mi in {0x0F, 0x10, 0x72}`, Thumbs Up confirm = `pid=0xF8` (`mi=0x0F`).
- **Assign Crew duty prompts**: `gm=0x40, mi=0x10, md=0x03, pid=0x00, txt='000'` (Navigation % then Lookout %); `"Is this OK?"` confirm = `pid=0x26, mi in {0x0F, 0x10}, md=0x01`.
- **Duel challenge prompt during boarding**: `"Will you challenge the enemy commodore to a duel?"` (`pid=0x2C, mi=0x0F, md=0x01`, Thumbs Up default; fails with `"The enemy's crew has blocked your attempt."` if outnumbered heavily).
- **Dublin 2:00 AM secret Item Shop**: `Claymore` (`item_id=14`, Attack A, `$15,000`, slot `2` at `02:00` AM; hidden at `10:00` AM).

## Verified at-sea overlay & tactical naval battle signatures (`port_rom_index == 255`)

- **Pre-battle pirate / story deck cutscene**: `port_id in {0x30, 0x75}`, `menu_indicator in {0x06, 0x09, 0x0B, 0x0D, 0x0F, 0x45, 0x55}` (advance with `A`).
- **Tactical naval battle command menu**: `game_mode in {0x40, 0xF8}`, `menu_indicator == 0x0F`, `menu_depth == 0x01` (flickers to `0` for 1 frame during cursor motion — wait before pressing `A`!), `port_id in {0xC8..0xCD}` (`0xC8 + slot`, 2×3 grid: `Move=0, Attk=1, Info=2, Order=3, Item=4, Flee=5`; `Flee` becomes selectable at the battlefield edge).
- **Tactical naval move / flee / fade / attack-target states**: vertical-column hex grid (6 headings only: `N=UP, NE=UP+RIGHT, SE=DOWN+RIGHT, S=DOWN, SW=DOWN+LEFT, NW=UP+LEFT`; pure `LEFT` steps 1 hex NW then stalls!). `"Select your destination."` dialog = `pid=0x15` (`A` to dismiss); move confirm Thumbs Up/Down = `pid=0x8E`; `"Are you sure you want to flee?"` Thumbs Up/Down = `pid=0x40` (`gm=0x00, mi=0x0F`, `A` to confirm); battle-to-sea fade = `pid=0xC2` (idle so stray `A` doesn't open overlays). On `Attk` target selector (`pid=0xBD`), input is **strictly 4-way** (`UP/DOWN/LEFT/RIGHT`; diagonals ignored!) on a 15-wide grid (`0xE233 = row*15 + col`, `0xE235 = col`, `0xE237 = row`). The game also opens this selector itself after a move that ends beside an enemy. `pid` is not a stable marker for it: detect `0xE235 > 1` in `gm=0x40, mi=0x0F`. AI distance buffers: `0x20800..0x20BFF`.
- **Tactical naval move-range hex grid**: `port_id == 0xBC`, `menu_indicator in {0x0F, 0x72}`, `menu_depth == 0x01` (step diagonally `UP+LEFT` to reach the western edge in 2 turns, then confirm Thumbs Up with `A`).
- **Monthly crew-wage / sea alert / Rocco coastline banners**: `game_mode in {0x50, 0x90, 0xF0}`, `menu_indicator == 0x0F`, `menu_flag_alt == 0x00`, `port_id in {0x64, 0x6C, 0x81}` (`0x64` = `"We can't land there."`, `0x6C` = `"To automatically sail to a port, you need a first mate..."`, `0x81` = monthly crew wages; dismiss with `A`).
- **Region / Port List overlay (triggered by stray `R`)**: `game_mode in {0x50, 0xF0}`, `menu_indicator in {0x0F, 0x10, 0x50}`, `port_id == 0xF7` (close with `B`).
- **Intermediate supply-port auto-dock prompt (e.g. Cape Town)**: `port_id == 0x48`, `game_mode != 0x1A`, `menu_indicator in {0x03, 0x09, 0x0B, 0x0D, 0x0F, 0x4C, 0x72}` (decline with `B` + rising-edge unstick when not at destination).
- **Multi-ship supplies note**: `supplies_{food,water,lumber,shot}` at `0xA619` is fleet slot 0; in multi-ship fleets (e.g. `lisbon_meet_king`), the active cargo/supply ship may sit in slot 1 (`0xA637`, stride `0x1E`). `HarborDepartTask(supply_all=True)` uses Harbor `Supply -> Supply All` (`pid=0x64`, `0xDF` prompt) to top up multi-ship fleets cleanly across all verified ocean hops.

## Messages at sea

`0x07B0..0x080F` holds the mate's latest line as ASCII, not at a fixed start, until
the next one replaces it: `it's a storm`, `weathered`, `too strong`. No separate
storm flag was found.

## Tactical battle map (`naval_grid.py`)

Cells are numbered `y*32 + x` on a 32×32 hex grid (columns, odd ones half a hex lower).

| Address | Meaning |
|---------|---------|
| `0x13466` | `0x7E` for the whole battle, duels included; `0` at sea and in port |
| `0x12C29 + cell` | Cell: `0` shallows, `1` deep water (both open), bit `0x80` land, `0x40` own ship, `0x20` enemy ship of any fleet |
| `0x13159` | Own flagship record: `u16` cell, `+8` heading `0..5` clockwise from N. Records are 26 bytes, ten per fleet |
| `0x1325D` | Enemy fleet records, flagship first. A third fleet that joins them is only visible through bit `0x20` |
| `0x9072 + i*9` | Enemy ship status, same order; drops to `0` when beaten. Not the crew shown on screen for a flagship |
| `0x81E6` | Own flagship crew |
| `0x13491` | Steps accepted so far for the move being planned |

A turn ends only with a move or an attack, and `Flee` is refused away from the
map edge, so a boxed-in ship must attack.

Personal duels are a tug-of-war over 200 points and stop undecided after 20
turns. Card types: attack `0` Thrust, `1` Lunge, `2` Strike; defence `0` Parry,
`1` Block, `2` Dodge. Type matters more than power.

## Additional decoded blocks

- **Live market rate subindices (`market_rates.py`)**: `0xBE96..0xBE9F` (10 bytes
  on settled market price-list screens); displayed market rate % =
  `50 + floor(avg(raw_subindices))`.
- **SRAM save slot 1**: character name at `0x5FC`, displayed character fame rank
  at `0x14` (distinct from WRAM `0x65A4`).
- **ROM static data offsets**: mined from `UWNHRando.java` into
  [rom_layout/randomizer_offsets.md](rom_layout/randomizer_offsets.md) and
  extracted to `datasets/trading/rom_trade_model.json`.
