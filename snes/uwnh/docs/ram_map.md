# Verified RAM Map — Uncharted Waters: New Horizons (SNES)

All offsets below are `env.get_ram()` indices as encoded in `uwnh_state.py`
(`CONFIRMED_ADDRESSES`) and `market_rates.py`. Detailed provenance and raw diff
experiments live in [ram/discovery_log.md](ram/discovery_log.md).

## Confirmed fields (`uwnh_state.py`)

| Field | `env` addr | Width | Notes / observed values | Primary consumers |
|-------|------------|-------|-------------------------|-------------------|
| `game_mode` / `menu_open` | `0x0030` | `u8` | `0x40` town, `0x90` X-menu, `0x00` indoor, `0x1A` sea | `uwnh_screens`, `city_nav`, `autosail` |
| `menu_flag_alt` | `0x0038` | `u8` | `0x00` town, `0x10` menu open | `uwnh_screens` |
| `menu_indicator` / `dialog_active` | `0x0052` | `u8` | `0x57` town, `0x0F` menu, `0x46` sea, `0x09` dialogue | `uwnh_screens` |
| `menu_depth` | `0x0054` | `u8` | `0` town/base, `1` port menu, `2` world map | `uwnh_screens`, `port_menu` |
| `prompt_text` | `0x0056` | `ASCIIZ` | Live null-terminated ASCII input string on `QUANTITY_PROMPT` (e.g. `"27"`, `"02A"`) | `uwnh_state`, `joao_campaign` |
| `sea_wheel_cursor` | `0x005D` | `u8` | At-sea 5-icon `+` action wheel cursor (`0=Sail`, `1=Lookout`, `2=Anchor`, `3=Parley`, `4=Battle`) | `uwnh_state`, `sea_nav_tasks` |
| `port_id` | `0x0120` | `u8` | Scene/facility subcode (not ROM port index) | `uwnh_screens`, `port_menu` |
| `quantity_active` | `0x1878` | `u8` | `0x80` inactive, `0x81` buy/sell quantity prompt active | `uwnh_screens`, `port_menu` |
| `quantity_value` | `0x187A` | `u8` | Current lot quantity in buy/sell prompt | `port_menu` |
| `port_rom_index` | `0x6016` | `u8` | Canonical ROM port index `0..99` (`0` Lisbon, `1` Seville, `18` Alexandria, `255` sea) | `sea_nav_utils`, `sea_nav_tasks`, `analysis_cmds` |
| `local_x` / `camera_x` | `0x601C` | `u16` | Town viewport scroll X (`0` indoors); `town_x = camera_x + screen_x` | `town_nav`, `town_tasks` |
| `camera_y` | `0x601E` | `u16` | Town viewport scroll Y (`0` indoors); `town_y = camera_y + screen_y` | `town_nav`, `town_tasks` |
| `indoor_x` / `screen_x` | `0x6020` | `u16` | Player viewport-relative X (indoor X when `camera_x == 0`) | `town_nav`, `town_tasks`, `port_actions` |
| `local_y` / `screen_y` | `0x6022` | `u16` | Player viewport-relative Y (indoor Y when `camera_y == 0`) | `town_nav`, `town_tasks` |
| `npcs[0..5]` | `0x6024` | `6×3 u8` | Active outdoor/indoor NPCs `(x, y, dir)` terminated by `0xFF, 0xFF`; indoors `npcs[0]` is always the counter clerk | `town_nav`, `town_tasks` |
| `story_chapter` | `0x603C` | `u8` | Major João campaign chapter (`0` Ch0/first voyage, `1` Ch1–Ch2, `2` Ch3+) | `uwnh_state`, `joao_campaign` |
| `story_stage` | `0x603D` | `u8` | Sub-stage within current chapter (`0->1` Ch0 cast-off; `0->2` Duke Franco trial; `8` Ch3+) | `uwnh_state`, `joao_campaign` |
| `story_event_flags` | `0x603E` | `u16` | Per-chapter completed event bitmask (Ch0: `0x01` Franco, `0x02` Tiara, `0x04` Guild, `0x08` Shipyard, `0x10` Intro, `0x20` Bar, `0x200` Item Shop) | `uwnh_state`, `joao_campaign` |
| `story_fame_gate` | `0x604A` | `u16` | Adventure fame threshold for next story arc (`0` Ch0, `2000` Ch1/Ch2, `8000` Ch3) | `uwnh_state`, `joao_campaign` |
| `crew_count` | `0x6444` | `u8` | Flagship sailor count | `port_menu`, `analysis_cmds` |
| `trade_fame` | `0x65A0` | `u16` | Cumulative trade fame (LE) | `uwnh_state` |
| `piracy_fame` | `0x65A2` | `u16` | Cumulative piracy fame (LE) | `uwnh_state` |
| `adventure_fame` | `0x65A4` | `u16` | Cumulative adventure/exploration fame (LE) | `analysis_cmds`, `test_fame_tracking` |
| `gold` | `0x65F4` | `u32` | **Little-endian 32-bit** current player gold (`gold_lo` `0x65F4` + `gold_hi` `0x65F6`) | `port_menu`, `joao_campaign`, `uwnh_state` |
| `bank_gold` | `0x65F8` | `u32` | Bank deposit balance (LE) | `uwnh_state` |
| `world_x` | `0x81BB` | `u16` | World-map ship X (matches ROM port table) | `sea_nav_tasks`, `autosail` |
| `world_y` | `0x81BD` | `u16` | World-map ship Y (matches ROM port table) | `sea_nav_tasks`, `autosail` |
| `sea_input_dir` | `0x81D5` | `u8` | 8-way compass helm `0..7` (`0=N, 1=NE, …, 7=NW`); WRAM `0x7E41D5` | `sea_nav_tasks`, `autosail` |
| `flagship_speed` | `0x81EB` | `u8` | Flagship sailing speed `0..255`; WRAM `0x7E41EB` | `uwnh_cheats`, `sea_nav_tasks` |
| `wind_force` | `0x89AD` | `u8` | Zone-fixed wind strength `0..15`; WRAM `0x7E49AD` | `sea_nav_tasks` |
| `wind_direction` | `0x8E33` | `u16` | Zone-fixed wind heading `0..359°` (`0=N, 90=E`); WRAM `0x7E4E33` | `sea_nav_tasks` |
| `nav_angle` | `0x8E35` | `u8` | Per-hull effective wind+current angle `0..255` -> `0..360°`; WRAM `0x7E4E35` | `sea_nav_tasks` |
| `supplies_food` | `0xA619` | `u16` | Raw food (HUD displays `raw // 10`); fleet stride `0x1E` | `port_menu`, `sea_nav_tasks` |
| `supplies_water` | `0xA61B` | `u16` | Raw water (HUD displays `raw // 10`) | `port_menu`, `sea_nav_tasks` |
| `supplies_lumber` | `0xA61D` | `u16` | Raw lumber (HUD displays `raw // 10`) | `port_menu` |
| `supplies_shot` | `0xA61F` | `u16` | Raw shot (HUD displays `raw // 10`) | `port_menu` |
| `cargo_holds[0..3]` | `0xA625..0xA632` | `4×u16 + 4×u8` | Flagship 4 cargo slots: lot quantities (`0xA625..0xA62B`) + good IDs (`0xA62F..0xA632`, `0xFF` empty) | `uwnh_state` |
| `items[0..19]` | `0x819D..0x81B0` | `20×u8` | Player item inventory (ROM item IDs matching `port_actions.ITEM_NAMES`, `0xFF` empty; WRAM `0x419D`) | `uwnh_state`, `port_actions`, `port_menu` |
| `equipped_items` | `0xCFE6 + id×0x17` | `u8` bit `0x10` | Per-item flags byte in 100-entry item metadata table (WRAM `0x8FE6`, stride `0x17`); low nibble = item class, bit 4 (`0x10`) = equipped (verified live: Rapier `id=3` @ `0xD02B`, Half Plate `id=18` @ `0xD184`) | `uwnh_state`, `port_menu` |
| `discoveries[0..97]` | `0xCD14..0xCFC0` | `98×7B` | Live 98-entry village/discovery table (WRAM `0x8D14`, stride `7`): `[0..1]` `world_x`, `[2..3]` `world_y`, `[4]` state, `[5]` value tier (`10`..`100`), `[6]` flags (`0x80` inactive, `0x40` sighted, `0x20` discovered, `0x10` reported) | `uwnh_state`, `joao_campaign` |
| `fleet[0..9]` | `0xABD7..0xACD0` | `10×25B` | Full 10-slot fleet roster (stride `0x19`; WRAM `0x6BD7`): `[0..17]` name, `[18]` `ship_type_id` (`0xFF` empty), `[19]` `hull_flags`, `[20]` `gun_or_min_crew`, `[21..22]` `crew_capacity` (`u16_le`), `[23..24]` `cargo_capacity` (`u16_le`) | `uwnh_state`, `port_actions` |
| `flagship_type_id` | `0xABE9` | `u8` | Flagship hull type (`fleet[0]` byte `+18`: `0xFF` none, `0x05` Latino Caravela) | `uwnh_state`, `joao_campaign` |
| `dialog_text` | `0x0DF3E` | `ASCIIZ` | Live/recent dialogue text buffer (~224 bytes) | `uwnh_state`, `joao_campaign` |
| `calendar_year_offset` | `0xE05A` | `u8` | `year = 1501 + value` (WRAM `0xA05A`) | `uwnh_state`, `joao_campaign` |
| `calendar_month_zero` | `0xE05B` | `u8` | `month = 1 + value` (`0=Jan..11=Dec`, WRAM `0xA05B`) | `uwnh_state` |
| `calendar_day_zero` | `0xE05C` | `u8` | `day = 1 + value` (`0..30`, WRAM `0xA05C`) | `uwnh_state` |
| `calendar_half_hour` | `0xE05D` | `u8` | Half-hours since midnight `0..47` (`hour = v // 2`, `minute = (v % 2) * 30`, WRAM `0xA05D`) | `uwnh_state`, `port_actions` |
| `menu_cursor_slot` / `col` / `pos` | `0xE233` / `0xE235` / `0xE237` | `3×u8` | 0-based linear slot (`row*cols+col`), column (`0..1`), and row cursor; WRAM `0xA233..0xA237` | `port_menu`, `city_nav`, `joao_campaign` |
| `town_tilemap` | `0x0E6A7` | `32×32 u8` | Live 32×32 town tilemap (building signs `0x01..0x0E`, doors `0x8A/0x8B`, roads/grass/piers) | `town_nav`, `town_tasks` |
| `sea_flag_slot` | `0x13BD7` | `u8` | At-sea Anchor Red Landing Flag 8-slot clockwise ring around ship (`0=NNW, 1=NNE, 2=ENE, 3=ESE, 4=SSE, 5=SSW, 6=WSW, 7=WNW`; WRAM `0x7EFBD7`, persists across attempts) | `uwnh_state`, `sea_nav_tasks` |

## Additional decoded blocks

- **Live market rate subindices (`market_rates.py`)**: `0xBE96..0xBE9F` (10 bytes
  on settled market price-list screens); displayed market rate % =
  `50 + floor(avg(raw_subindices))`.
- **SRAM save slot 1**: character name at `0x5FC`, displayed character fame rank
  at `0x14` (distinct from WRAM `0x65A4`).
- **ROM static data offsets**: mined from `UWNHRando.java` into
  [rom_layout/randomizer_offsets.md](rom_layout/randomizer_offsets.md) and
  extracted to `datasets/trading/rom_trade_model.json`.
