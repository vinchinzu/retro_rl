# Uncharted Waters: New Horizons (SNES, USA) - ROM Layout Map
## Extracted from UWNHRando Source Code

**Date Generated:** 2026-04-10  
**Source:** UWNHRando.java v1.1+ (447KB monolithic randomizer)  
**Scope:** Game data tables touched by the randomizer; verified through offset analysis and read/write operations  

---

## Global Constants

| Name | Value (Hex) | Value (Decimal) | Notes |
|------|-------------|-----------------|-------|
| ROM_BASE | 0xC00000 | 12582912 | SNES ROM addressing base for pointer calculations |
| DECOMPRESSION_LOC | 0xDA8698 | 1738392 | Game decompression buffer start |
| MAP_LOC | 0xD1C07E | 1163390 | Compressed minimap data location |
| TILE_BASE | 0x1801 | 6145 | Base offset for tile ID mapping |
| DATA_OVERFLOW | 0x1EC000 | 2017280 | Overflow buffer for string data relocation |
| CODE_OVERFLOW | 0x1FE000 | 2091008 | Code/data overflow region |

---

## Ports Subsystem

### Port Count
- **Total Ports:** 100 (indices 0-99)
- **Capital Ports:** 7 (indices: 0=Lisbon, 1=Seville, 2=Istanbul, 8=Genoa, 29=London, 33=Amsterdam, 77=Mecca)
- **Mecca:** Special case requiring Palace tileset

### Port Placement Data
| Offset (File) | Offset (Hex) | Length | Name | Content | Entry Size |
|---|---|---|---|---|---|
| 577363 | 0x8D06F | 2200 | PORT_XY_TABLE | Port X,Y coordinates (100 entries × 22 bytes) | 22 bytes |
| 577367 | 0x8D073 | — | PORT_XY_TABLE[i].xy_data | Individual port (22-byte record) | 22 |

### Port Record Layout (37 bytes @ 0x8D251 base, offset 580761)
Location pattern: `580761 - 512 + (37 × port_index)`

| Offset Within Record | Field Name | Width | Type | Notes |
|---|---|---|---|---|
| 0 | specialty_good | 1 byte | unsigned | Good ID 0-45, -1 for none |
| -2 (at -2) | specialty_price | 2 bytes | unsigned short | Specialty sale price, little-endian (`readShort()`) |
| 1 | economy_requirement | 1 byte | unsigned | Economy threshold to stock the specialty good; stored as `threshold / 10` |
| 7 | market_type | 1 byte | unsigned | 0-12 (13 market types) |
| 8 | shipyard_type | 1 byte | unsigned | 0-10 (11 shipyard variants) |
| 9 | (layout_flag?) | 1 byte | — | [TBD from layout analysis] |

**Helper Methods:** `readShort()`, `writeShort()`, `readByte()`, `writeByte()`

### Port Names
| Offset (File) | Offset (Hex) | Length | Records | Entry Size | Content |
|---|---|---|---|---|---|
| 577367 | 0x8D073 | 1600 | 100 | 16 bytes | ASCII port names (null-terminated, padded to 16) |

### Port Culture (Tileset) Data
| Offset (File) | Offset (Hex) | Length | Records | Entry Size | Content |
|---|---|---|---|---|---|
| 735038 - 512 = 734526 | 0xB35AE | 100 | 100 ports | 1 byte | Culture/tileset ID (1-9) per port |
| — | — | — | — | — | Capitals forced to 1, 2, or 4 (Palace/European) |

**Valid Tilesets (1-9):**
1. European Shingle
2. European Wood
3. [Unknown]
4. Middle Eastern (Palace)
5-9. [Unknown; includes Chinese, Caribbean variants per FAQs]

### Port Support Data
| Offset (File) | Offset (Hex) | Length | Content |
|---|---|---|---|
| 580231 | 0x8DC57 | — | Port nation support/alignment data |
| 580743 - 512 | 0x8DEE7 | — | Secondary port data (support indices?) |

---

## Goods/Commodities Subsystem

### Commodity Count
- **Total Commodities:** 46 (goods/trade items)
- **ID Range:** 0-45

### Commodity Names
| Offset (File) | Offset (Hex) | Max Length | Records | Entry Size | Content |
|---|---|---|---|---|---|
| 725393 - 512 = 724881 | 0xB0EB1 | 532 bytes max | 46 | Variable | Commodity ASCII names (8 chars + line break allowance) |

**Pointer Table:** 725255 - 512 = 724743 (0xB0D57)
- 46 × 3-byte pointers (pointing to names in ROM_BASE address space)

### Market Type System (13 Types)
Each market type is a complete table of goods prices and sell lists.

| Offset (File) | Offset (Hex) | Length | Structure | Entry Size |
|---|---|---|---|---|
| 725925 - 512 = 725413 | 0xB0EA5 | 13 × 128 = 1664 bytes | 13 market type tables | 128 bytes each |

**Market Type Record Layout (128 bytes):**
| Offset Within Record | Field | Width | Content |
|---|---|---|---|
| 0-91 | buy_back_prices[0-45] | 2 × 46 bytes | What the port pays the player for each good; little-endian `readShort()` |
| 92-109 | sale_prices[0-8] | 2 × 9 bytes | What the port charges for the 9 stocked goods |
| 110-118 | sold_good_ids[0-8] | 9 bytes | Which goods appear in the market sale list (`0xFF` = empty slot) |
| 119-127 | industry_requirements[0-8] | 9 bytes | Industry thresholds for sale slots; stored as `threshold / 10` |

**Markets at Port Index i:** Use `market_type = data[580761 - 512 + 37*i + 7]` to index table.

### Good Availability Tracking
- Internal array: `availGoodCount[46]` - counts how many ports offer each good
- Constraint: All 46 goods must be available somewhere (market or specialty)
- Specialty goods cannot duplicate market goods in same port

---

## Weather/Events Subsystem

### Event Tables (Weather, Storms, Wind Patterns)
Three seasonal/event maps, each covering 30×15 = 450 regions (72×72 tile blocks).

| Table | Offset (File) | Offset (Hex) | Length | Coverage | Encoding |
|---|---|---|---|---|---|
| Event Table 1 (Spring/Summer) | 997632 - 512 | 0xF3900 | 450 bytes | 30×15 regions | Bitmask in byte |
| Event Table 2 (Fall/Winter) | 998082 - 512 | 0xF3AC2 | 450 bytes | 30×15 regions | Bitmask in byte |
| Event Table 3 (Omni/Always) | 998532 - 512 | 0xF3C84 | 450 bytes | 30×15 regions | Bitmask in byte |

**Full byte layout (2026-04-15 analysis):**
| Bits | Field | Encoding |
|---|---|---|
| 7–6 | Weather event | `00`=none, `01`=storm, `10`=wind-stop, `11`=fog |
| 5–3 | **Direction zone** | 0–7, likely 8 compass directions (convention TBD) |
| 2–0 | Sub-zone | Unknown (wind force tier or sub-region) |

The weather event bits (7–6) are **identical** between T1 and T2.  
The direction zone (bits 5–3) varies seasonally: 305/450 cells differ between T1 and T2, consistent with Indian Ocean monsoon reversal.

**Access Pattern:**
```java
int region_index = y * 30 + x;  // y/x in grid units
byte flags_s = data[997632 - 512 + region_index];
byte flags_f = data[998082 - 512 + region_index];
byte flags_o = data[998532 - 512 + region_index];
```

**See also:** `sea_zone_currents.md` + `sea_zone_currents.json` for full extracted grids and ocean basin dataset.

---

## Discovery Subsystem

### Discovery Count
- **Total Discoveries:** 99 (named locations on world map)
- **ID Range:** 0-98

### Discovery Names
| Offset (File) | Offset (Hex) | Max Total | Records | Variable | Content |
|---|---|---|---|---|---|
| 980597 - 512 = 980085 | 0xEF115 | 1187 bytes max | 99 | Variable-length | Discovery ASCII names with line-break markup |

**Pointer Table:** 980297 - 512 = 979785 (0xEF019)
- 99 × 3-byte pointers (pointing to names in ROM_BASE address space)
- If discovery text exceeds 1187 bytes, overflow to DATA_OVERFLOW region

**Text Format:**
- Space (' ') and dash ('-') indicate line breaks
- Game wraps if next word > 16 chars on current line
- Null-terminated strings

---

## Kingdom/Political Subsystem

### Kingdom Count
- **Total Kingdoms:** 6 (Portugal, Spain, Turkey, Italy, England, Holland)
- **Plus:** 1 Pirate allegiance

### Kingdom Names
| Offset (File) | Offset (Hex) | Max Total | Records | Entry | Content |
|---|---|---|---|---|---|
| 723942 - 512 = 723430 | 0xB0D66 | 51 bytes max | 6 kingdoms | 16 bytes | Kingdom ASCII names (null-terminated) |

**Pointer Table:** 723921 - 512 = 723409 (0xB0D51)
- 6 × 3-byte pointers

### Kingdom Adjectives (Titles)
| Offset (File) | Offset (Hex) | Max Total | Records | Entry | Content |
|---|---|---|---|---|---|
| 724014 - 512 = 723502 | 0xB0DAE | 56 bytes max | 7 (6 + Pirate) | 16 bytes | Adjective forms (Portuguese, Spanish, Turkish, etc.) |

**Pointer Table:** 723993 - 512 = 723481 (0xB0D99)
- 7 × 3-byte pointers

**Letter Prefix Substitution:**
- Each kingdom item (Letter of Marque, Tax-Free Permit) has first-initial prefix
- Randomizer auto-updates to match new kingdom name's first letter
- Locations: 731127, 731148, 731169, 731190, 731211, 731232, 731252, 731272, 731292, 731312, 731332, 731352 (12 item name patches)

---

## Trade Regions (Areas) Subsystem

### Region Count
- **Total Trade Regions:** 13 (areas for market specialization)
- Market types directly correspond to these regions

### Region Names
| Offset (File) | Offset (Hex) | Max Total | Records | Entry | Content |
|---|---|---|---|---|---|
| 761332 - 512 = 760820 | 0xB9A54 | 165 bytes max | 13 regions | 24 bytes | Trade region ASCII names (Northern Europe, Southern Europe, etc.) |

**Pointer Table:** 742782 - 512 = 742270 (0xB55BE)
- 13 × 3-byte pointers

**Mapping:** Region i → Market Type i → specAt[i] goods list

---

## Minimap/Visual Subsystem

### Minimap Tile Data
| Offset (File) | Offset (Hex) | Records | Content |
|---|---|---|---|
| 983552 - 512 | 0xF0200 | 854+ tiles | Minimap tile graphics/pattern data (replaced by randomizer) |
| 1163902 - 512 | 0xD1C07E | — | Compressed map tile data for display |

### Port Tile Layout
| Offset (File) | Offset (Hex) | Length | Content |
|---|---|---|---|
| 736814 - 512 | 0xB4A2E | — | Port graphical layout (32×32 tiles per port) |
| 740979 - 512 | 0xB5C73 | — | Port foreground tiles |
| 741239 - 512 | 0xB5D77 | — | Port background tiles (max 387 bytes) |

### Tile Base Offset
Location-relative tile indexing uses TILE_BASE (0x1801 = 6145) offset for proper VRAM addressing.

---

## Starting Ship Subsystem

### Starting Ship Randomization
- Modifies initial player ship assignment (random selection from available ship types)
- Location details in code at line 1114 (`randomizeStartingShips()`)

---

## Dialogue/Story Subsystem

### Dialogue Text Locations (Estimated)
Text data not directly modified by randomizer, but themes affect:
- Port names appear in dialogue references (not updated by current version)
- Discovery names same (known limitation per FAQ)

**Notes:**
- Kingdom name prefix changes are applied to special items (Letter of Marque, Tax-Free Permit)
- Story dialogue hardcoded; theme changes do NOT update story references

---

## Ship Build Cooldown Override

### Ship Build Times
- **Function:** `elimShipBuildCooldowns()` (line 1672)
- Allows newly ordered ships to appear instantly instead of waiting
- ROM offset: TBD (not fully documented in current code)

---

## Port Service Availability

### 24/7 Port Access Mode
- Allows shops/services accessible at all times (no daytime/inn-wait requirement)
- ROM offset: TBD (not fully documented in current code)

---

## Ship Yards Subsystem

### Shipyard Types
| Type | Count | Notes |
|---|---|---|
| Shipyard Type Count | 11 (0-10) | Valid values in randomizer theme editor |
| Shipyard 10 | Tekkousen | Highest-tier ship variant |

**Port Shipyard Assignment:**
- Each port has `shipyard_type` field (offset +9 in port 37-byte record @ 580761)
- Randomizer picks best ship available for given shipyard type

---

## Data Overflow Management

When randomized text data exceeds original allocation:
- **Discovery overflow:** 1187-byte buffer → DATA_OVERFLOW region
- **Commodity overflow:** 532-byte buffer → DATA_OVERFLOW region  
- **Kingdom overflow:** 51-byte buffer → DATA_OVERFLOW region

**Overflow Base:** 2017280 (0x1EC000 in ROM)

---

## Price Index System

### Port Price Sub-Indices (v1.02 feature)
- **Function:** `randomizeInitialPrices()` (line 1941)
- Each port stores 10 market sub-indices, randomized independently (0-99 range)
- Write location: `580749 - 512`, inside the 37-byte port record
- `50` is added to each raw sub-index to get the final per-type rate
- The visible general market percent is derived from the average of the 10 raw
  sub-indices, then offset by `+50`

---

## Compression/Decompression

### Game Decompression
- **Target Buffer:** DECOMPRESSION_LOC (1738392)
- **Compressed Map:** MAP_LOC (1163390)
- **Helper Class:** `Compressor`
- **Method:** `gameDecompress()`

---

## Delta Encoding

### Port Delta Data
| Offset (File) | Offset (Hex) | Content | Purpose |
|---|---|---|---|
| 650959 - 512 | 0x9EECF | — | Port decompression deltas (LZ-style offsets) |

---

## Pointer Reference Constants

| Description | Address | Notes |
|---|---|---|
| Initial load location (minimap) | 344354 - 512 | Loading code patch for map start |
| Minimap tile count code | 344413 - 512 | Tile counter location |
| Minimap tile count value | 344569 - 512 | Current tile count |
| Minimap delta calculation | 652051 - 512 | Distance calc for tile relocation |
| Minimap port-tiles delta | 652054 - 512 | Port minimap tile delta |

---

## Modding/Theme Integration

### Theme File Format (.thm)
```ini
[Kingdoms]
Kingdom_name_0
Kingdom_name_1
...

[Areas]
Trade_area_0
Trade_area_1
...

[Ports]
Port_name;market_type;shipyard_type;specialty_good;tileset
...

[Supply Ports]
Supply_port_name_0
...

[Discoveries]
Discovery_name_0
...

[Commodities]
Commodity_name_0
...
```

**Constraints in Theme Editor:**
- Market Type: 0 (random) or 1-13 (specific region)
- Shipyard Type: 0 (random) or 1-10 (specific type)
- Specialty Good: -1 (none), 0 (random), or 1-46 (specific good ID)
- Culture: 1-9; capitals default to 1, 2, or 4

---

## Coverage Summary

### Subsystems MODIFIED by Randomizer
✓ **Ports:** Placement (XY coords), names, market type, shipyard type, specialty goods, culture/tileset, prices  
✓ **Goods/Commodities:** Names, market pricing (all 13 market types), availability constraints  
✓ **Discoveries:** Names and placement on world map  
✓ **Kingdoms/Politics:** Names, adjectives, item prefixes  
✓ **Trade Regions:** Names only  
✓ **Weather/Events:** Storm/wind/fog seasonal maps  
✓ **World Map:** Minimap tiles, continent/island generation, port tile layout  
✓ **Starting Ship:** Random selection  
✓ **Ship Build Cooldowns:** Optional elimination  
✓ **Port Service Access:** Optional 24/7 mode  

### Subsystems NOT MODIFIED (Reverse-Engineer Separately)
✗ **Ship Stats:** Hull points, speed, capacity, upgrade costs  
✗ **Ships Available at Shipyards:** Ship type progression/availability  
✗ **Characters/Sailors:** Stats, dialogue, relationships, progression  
✗ **Crew/Officers:** Abilities, experience, recruitment  
✗ **Dialogue & Story:** Main character scripts, scenario missions, conversations  
✗ **Combat System:** Battle mechanics, damage calculations, cannon types  
✗ **Banks & Finance:** Interest rates, loans, capital requirements  
✗ **Pubs & Tavern:** Rumor system, NPC interactions  
✗ **Items & Treasure:** Individual item stats, secret locations, monster drops  
✗ **Treasure/Artifact Names:** Treasure location names and descriptions  

### Gaps Requiring Reverse-Engineering
- Ship hull/performance data structure
- Ship type → shipyard availability mapping
- Character data records (age, nationality, skills, relationships)
- Dialogue/story script pointers and encoding
- Combat calculation formulae
- Item/treasure data tables
- Crew member recruitment pool and progression

---

## Helper Methods Referenced

| Method | Purpose |
|---|---|
| `readShort(offset)` | Read 2-byte big-endian signed short |
| `writeShort(offset, value)` | Write 2-byte big-endian signed short |
| `readByte(offset)` | Read 1-byte unsigned |
| `writeByte(offset, value)` | Write 1-byte |
| `write3Bytes(offset, pointer)` | Write 24-bit pointer (SNES 6502 addressing) |
| `writeBytes(offset, byteList)` | Bulk write from ArrayList<Byte> |
| `gameDecompress(startAddr)` | Decompress LZ-style game data |
| `divideString(text, eightCharMax)` | Format text with line breaks |

---

## Constraints & Edge Cases

1. **Specialty Goods:** Cannot duplicate any good already in that port's market type
2. **Capitals:** Graphical tileset changes may cause softlock; safest to set to European (1, 2) or Middle Eastern (4)
3. **Mecca:** Must retain Palace tileset (4)
4. **Market Quantity:** 5-9 goods available per market type (randomly selected)
5. **Buy vs. Sell:** Sell prices must be > buy prices (30% minimum markup for specialty goods)
6. **All Goods Guaranteed:** Randomizer ensures all 46 goods are obtainable somewhere
7. **Accessible Ports:** v1.1+ algorithm guarantees all ports reachable on world map

---

## Known Issues (per README/FAQ)

- Minor chance of black spots on overworld display
- Some junk at minimap top edge if > 490 tiles used
- Map randomization may make certain scenarios unwinnable (esp. Pietro route at game start)
- Culture/tileset changes don't update story dialogue references

---

**End of ROM Layout Dump**

*For questions or corrections, see UWNHRando source at line numbers referenced above.*
