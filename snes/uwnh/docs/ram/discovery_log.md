# UWNH RAM Discovery Log

> History, not instructions. Modules and probe scripts named below
> (`autosail`, `static_menu`, `transition_probe.py`, ...) were retired on 2026-12-22.
> Current addresses: [../ram_map.md](../ram_map.md).


## 2026-04-15 — Captured João Character Page and Fleet Info from X Menu

**Method:** `transition_probe.py` with `--publish-state` to navigate X menu icons.

### X Menu Layout Discovered

The X (Field) menu displays 4 icons in a 2×2 grid:
```
[Compass - Navigator]    [Ship Wheel - Fleet Info]
[Document - Character]    [Anchor - Port/Cargo]
```

Navigation from bottom-right starting position:
- **RIGHT** → Character Info (Document icon)
- **UP** → Fleet Info (Ship wheel icon)  
- **LEFT** → Cargo Info Transfer (Anchor icon)
- **DOWN** → (same position, cycles)

### Character Page Captured

**Navigation sequence:** `X@6 → IDLE@61 → RIGHT@8 → IDLE@12 → A@8 → IDLE@60 → A@8 → IDLE@100`

**Final state:** `Joao_Stats_Page.state`

**Visible stats on screen:**
- João Franco, 20 years old, Loyal to Portugal
- **Fame: 13/340** (13 current, 340 max)
- **Level: 1/10**
- Skill values: 72, 100, 82, 91, 67, 97 (various character attributes)

### Character Data in SRAM

**Slot 1 (active save):**
- **Character name** at offset `0x5FC`: `"Joao"` (ASCII)
- **Stats region** at `0x0E-0x20`: `05 05 02 06 16 02 0d 29 77 82 00 35 2a 00 05 00 00 00`
  - `0d` (13) at offset `0x14` → matches on-screen Fame value!
  - Other bytes likely: rank (05), level (02), age (16=22?), courage, friendship, skills

### Fleet Info Page Captured

**Navigation sequence:** `X@6 → IDLE@61 → UP@8 → IDLE@12 → A@8 → IDLE@100`

**States captured:**
- `Fleet_Info_Page.state` - X menu with Fleet Info icon selected
- `Fleet_Details_Page.state` - Entered fleet details view

### Key Finding: Two Fame Values

The `adventure_fame` field at WRAM `0x65A4` shows **28060** (high value accumulated over gameplay), but the character page displays **13** as current fame level.

These are different fame metrics:
- **WRAM 0x65A4** (`adventure_fame`): Total accumulated adventure/exploration fame
- **SRAM Slot 1, offset 0x14**: Current/usable fame level for character rank progression

### Navigation Reference

```bash
# Character Info page from lisbon_meet_king
uv run python scripts/transition_probe.py \
  --state lisbon_meet_king \
  --label joao_char_page \
  --sequence "X@6,IDLE@61,RIGHT@8,IDLE@12,A@8,IDLE@60,A@8,IDLE@100" \
  --publish-state Joao_Stats_Page

# Fleet Info page
uv run python scripts/transition_probe.py \
  --state lisbon_meet_king \
  --label fleet_info \
  --sequence "X@6,IDLE@61,UP@8,IDLE@12,A@8,IDLE@100" \
  --publish-state Fleet_Info_Page
```

---

## 2026-04-15 — Recorded and analyzed: sail_to_lisbon and explor_x_menu tasks

**Method:** Manual gameplay recording via `./scripts/record.sh`, headless replay validation, and RAM diff analysis.

### Recorded Tasks

| Task | From State | To State | Frames | Key Actions |
|------|-----------|----------|--------|-------------|
| `sail_to_lisbon` | `pick_up_ship` (port 53) | `lisbon_meet_king` (port 31) | 3787 | Menu navigation, sailing to Lisbon |
| `explor_x_menu` | `lisbon_meet_king` (port 31) | `in_castle` (port 17) | 10364 | X menu navigation, king meeting |

### X Menu Navigation Pattern Discovered

The X menu provides cross-port navigation with the following input sequence:

```
X → (wait 61 frames) → A → (wait 64 frames) → A → (wait 114 frames) → A
```

Navigation within the X menu uses:
- **A**: Confirm/enter selection
- **B**: Cancel/back
- **DOWN/UP**: Navigate menu items
- **Long IDLE periods**: Dialogue/mission text display

The `explor_x_menu` recording shows entering the castle at Lisbon, meeting the king, and receiving a mission. Port ID changes from 31 (Lisbon) to 17 (Castle/Building interior).

### RAM Changes - sail_to_lisbon (pick_up_ship → lisbon_meet_king)

- **Changed bytes:** 20,426 across 2,692 ranges
- **Key changes:**
  - `0x0000E`: Port ID changed from `91 f3 d7` → `1a 59 d6` (ROM index 27 → 0, port 53 → 31)
  - `0x00052`: Menu context from `0f` → `10`
  - `0x00054`: Menu depth from `01` → `04`
  - `0x00056`: Location flag from `00` → `03`
  - `0x00124`: World coordinates region
  - `0x005E8-0x00656`: Dialogue/text buffer region (extensive changes)

### RAM Changes - explor_x_menu (lisbon_meet_king → in_castle)

- **Changed bytes:** 3,661 across 1,107 ranges
- **Key changes:**
  - `0x0005E`: Menu flag from `00` → `c0`
  - `0x00060`: Menu depth from `01` → `60`
  - `0x00624-0x00663`: Mission/dialogue buffer changes
  - `0x00777-0x00789`: Text buffer containing mission text ("His Majesty...")

### Transition Probe Captured

Sequence `X@6,IDLE@61,A@7,IDLE@64,A@9,IDLE@114` captured in `debug_screens/transition_probe/x_menu_exploration/` with full state snapshots.

---

## 2026-04-15 — Sea zone current tables extracted from ROM

**Method:** ROM binary analysis of weather event tables at `0xF3900/0xF3AC2/0xF3C84`.

### Key findings

- The 3 weather tables (30×15 = 450 bytes each) encode **seasonal wind/current direction** in bits 5–3 of each cell byte (8 direction zones, 0–7), **not** just storm/fog/wind-stop events.
- Weather event bits (7–6) are identical between Spring/Summer and Fall/Winter tables — only the direction zone and sub-zone fields change.
- 305/450 cells differ between Spring/Summer and Fall/Winter direction zones — consistent with Indian Ocean monsoon reversal.
- The zone_37/zone_39 RAM values ({96,154,212} and {46,70,88}) are evenly spaced by 58 for zone_A and don't appear as a standalone ROM lookup table; likely computed at zone-entry from a zone-ID index table + per-basin parameters not yet located.

### Dataset files produced

- `docs/rom_layout/sea_zone_currents.json` — full 30×15 grids for all 3 tables, decoded cell by cell
- `docs/rom_layout/sea_zone_currents.md` — documentation with ASCII direction grids and open questions

### Still open

- Direction convention: which compass bearing does each of 0–7 represent? (Needs sailing calibration in a known-current zone.)
- Sub-zone (bits 2–0): wind force tier, sub-region, or other?
- T3 (Omni) role: base current vs seasonal modifier?
- ROM source of zone_37/zone_39 ocean basin bytes: not found as a simple lookup table.

---

## 2026-04-15 — SRA save-slot structure confirmed (Level 3)

**Method:** `diff_state_block.py --block SRA --state-a Lisbon_Dock_0600 --state-b Lisbon_Dock_0600_AfterFieldSave`

### Save-slot layout

- SRA size: **128 KB (131072 bytes)**
- **4 save slots**, each **32 KB (0x8000 bytes)**
- Slot boundaries:
  - Slot 1: `SRA[0x00000..0x07FFF]`
  - Slot 2: `SRA[0x08000..0x0FFFF]`
  - Slot 3: `SRA[0x10000..0x17FFF]`
  - Slot 4: `SRA[0x18000..0x1FFFF]`
- All changes on first field save fall within `0x00000..0x07FE1` — no byte
  above `0x08000` changed, confirming the 32 KB slot boundary.

### Slot header (offsets relative to slot start)

| Offset | Length | Notes |
|--------|--------|-------|
| 0x00   | 1      | Slot active marker: `0xFF` = occupied, `0x00` = empty |
| 0x01   | up to 10 | Save title string (ASCII, null-padded). E.g. `"Bon voyage"` |
| 0x0B   | 3      | Unchanged across save — likely padding or slot checksum (not yet decoded) |
| 0x0E   | 8      | `05 05 02 06 15 04 15 0C` — plausible date/time or character-stats bytes |
| 0x17   | 1      | `0x82` — unknown, possibly a flags byte |
| 0x19   | 2      | `0x26 0x22` — unknown |

### Known content regions (relative to slot start)

- `0x046–0x048`: 3-byte region that changed (potential gold or supplies mirror)
- `0x05C–0x05E`: Another 3-byte region (symmetric to `0x046` region; may be backup)
- `0x122–0x12F`: Supply/inventory data (changed on save)
- `0x230–0x29E`: Repeated 3-byte groups (`0x0FFF80`, `0x1FFF80`) — stride 0x0C;
  likely per-port market price index array (100 ports × 12 bytes ≈ matches range)
- `0x3ED–0x3FE`: Coordinate / location data (dock X/Y at save point)
- `0x4C2–0x5F3`: Fleet/ship roster region (see ship-roster candidate work)
- `0x5F4–0x5F5`: `0xE803` — possibly gold (0x03E8 = 1000 in LE?) or in-game date
- `0x5FC–0x5FF`: Player character name bytes (e.g. `"Joao"`)
- `0x609–0x9FF`: Famous mate roster with ASCII names embedded; repeating
  structure ~0x50 bytes per mate. Empty mate slot filler: `FF FF FF FF FF FF FF`.
  Mates confirmed present: Joao, Franco, Catalina, Erantzo, Ernst, Baynes,
  Von Bohr, Pietro, Conti, Hugo, Alfonso, Garcia, Alvaro, Duarte, Silveira,
  Esteban, Ortega, Carlos, Ricardo, Juan, Antonio, Lorenzo, Ropao, Raphael,
  Diego, Alfonso, Simon, Sekeira, Louis, Costa.

### Promote-slot operation

To copy slot N to slot M in a `MutableSaveState`:

```python
SLOT_SIZE = 0x8000
src_offset = (N - 1) * SLOT_SIZE
dst_offset = (M - 1) * SLOT_SIZE
sra_block[dst_offset : dst_offset + SLOT_SIZE] = sra_block[src_offset : src_offset + SLOT_SIZE]
```

Slot is active if and only if `sra_block[slot_offset] == 0xFF`.
Clearing a slot: zero-fill the 32 KB region.

### Still open

- Exact gold address within SRAM slot (needs `Lisbon_Dock_0600` vs
  `Lisbon_Dock_0600_HighGold` SRA diff — those states differ only in patched gold)
- Slot checksum at `0x0B–0x0D` — need a write-and-reload cycle to confirm whether
  the game rejects slots with a bad checksum
- Date/time fields within SRAM (`0x0E` region) — cross-check with `time_hour`
  WRAM address `0x5EFA` to find the SRAM mirror

---

## 2026-04-14 — Time/clock addresses confirmed; item table extracted from ROM

- Promoted RAM fields:
  - `time_hour` at `0x5EFA` (`u8`, 0-23) — in-game hour of day
  - `time_sub_hour` at `0x5EFB` (`u8`) — sub-hour tick (0 at exact hours, 72 otherwise)
  - `time_day` at `0x5EFC` (`u8`, 1-based) — game day counter
- Validation set (cross-checked across 70+ states):
  - Start / all Lisbon states: hour=6, day=1
  - Lisbon_Dock_0600: hour=6, day=1
  - Bordeaux_Town_AfterDiscoveryPayout: hour=0, day=1
  - Sail_Egypt: hour=4, day=49
  - timbuktu / timbuktu_2am: hour=2, day=49
  - athens_buy_art / istanbul_buy_arms: hour=6, day=49
- Method: cross-referenced `0x5EFA=6` in Lisbon_Dock_0600 with `0x5EFA=2` in
  timbuktu_2am. Only one address in the full 0x0000-0xC000 range matched both
  constraints.
- Item shop detection: port_id=0x32, game_mode=0x3C when inside item shop.
  Text buffer at 0xA270 shows shop dialogue (e.g. "What else can you sell me?",
  "Marine Tiara").
- ROM item table extracted:
  - 100 items at ROM pointer table 0x0B2578
  - Unified table: weapons (0-15), armor (16-19), navigation tools (20-24),
    letters/permits (29-40), consumables (41-43), gifts (50-69),
    legendary equipment (73-78), treasure maps (80-89), treasures (90-99)
- New modules created:
  - `town_nav.py` — obstacle-aware town walking using local_x/local_y feedback
  - `port_actions.py` — sleep_at_inn(), navigate_to_item_shop(), item table

## 2026-04-12 — Bordeaux discovery payout preserved; `0x65A4` tracks adventure fame

- The current `QuickSave.state` is **not** a generic scratch anchor anymore.
  It is a Bordeaux guild payout dialogue after reporting a discovery:
  - preserved as `Guild_Bordeaux_DiscoveryPayout.state`
  - current dialogue screenshot shows:
    `Then here is 2500 gold pieces.`
- The route out of that branch is now preserved too:
  - `Guild_Bordeaux_DiscoveryPayout` + `A` closes the payout into the guild menu
  - `A, IDLE@60, B, IDLE@360` reaches
    `Bordeaux_Town_AfterDiscoveryPayout.state`
  - from that town anchor,
    `X, IDLE@60, RIGHT, A, A, A, RIGHT` reaches
    `Character_Bordeaux_Fame.state`
- The text buffer on the payout branch contains the line:
  - `with the outermost ring made up of large stone columns.`
  - This strongly suggests the reported discovery is **Stonehenge**.
  - That identification is still an inference from the text + map position, not
    a promoted ROM mapping.
- Promoted RAM field:
  - `adventure_fame` at `0x65A4` (`u16_le`)
- Validation set:
  - `PortMenu_Lisbon.state` -> `0`
  - `Sail_Egypt.state` -> `0`
  - `AfterBigShip_Working.state` -> `0`
  - `Guild_Bordeaux_DiscoveryPayout.state` -> `200`
  - `Bordeaux_Town_AfterDiscoveryPayout.state` -> `280`
  - `Character_Bordeaux_Fame.state` -> `280`
- Why this field is defensible:
  - it is stable across Bordeaux town and Bordeaux fame-page states
  - it changes on the discovery-report branch itself:
    - payout dialogue: `200`
    - after closing the report: `280`
    - observed delta: `+80`
  - the fame page visibly shows three fame-like counters:
    - Lisbon baseline: `1000 / 0 / 0`
    - Bordeaux post-report: `3355 / 9 / 280`
  - `0x65A4` is the only low-memory field currently confirmed to match one of
    those visible Bordeaux fame-page values across both fame and non-fame
    screens
- Current interpretation:
  - `0x65A4` is the **adventure / explorer fame** counter
  - the other two visible fame counters (`3355` and `9`) are not yet mapped to
    stable RAM fields
- Practical implication:
  - autoplay/status summaries can now report a real `adventure_fame` value even
    before trade/piracy fame are decoded

## 2026-04-12 — AfterBigShip overwrite: Lisbon Rock Salt prompt now at 97%

- `AfterBigShip_Working.state` has been overwritten from the earlier Lisbon
  `110%` price-list branch to a later Rock Salt quantity prompt.
- Current visible prompt:
  - screenshot:
    `debug_screens/state_inspect/AfterBigShip_Working_latest.png`
  - branch: Lisbon market Rock Salt quantity prompt
  - visible market icon: `97%`
  - visible prompt text: `How many lots of Rock Salt will you sell?`
- Current live state signature after load:
  - `game_mode=0x08`
  - `menu_indicator=0x10`
  - `menu_depth=3`
  - `quantity_active=0x80`
  - `indoor_x=11`
  - `port_rom_index=0` (Lisbon)
- Current live market-rate block:
  - live WRAM `0xBE96..0xBE9F`
  - decimal:
    `[45, 46, 54, 46, 41, 50, 48, 47, 47, 47]`
  - visible percent check:
    `50 + floor(avg(raw)) = 97`
- Transition from the earlier captured Lisbon `110%` block
  `[58, 59, 69, 59, 54, 63, 61, 60, 60, 60]`:
  - delta:
    `[-13, -13, -15, -13, -13, -13, -13, -13, -13, -13]`
  - this is the first strong evidence that the live 10-byte market-rate block
    survives into the quantity prompt and can be tracked through buy/sell
    perturbation screens, not only the settled price list
- Practical implication:
  - `read_state(...)` / `market_rates.py` should surface live market rates on
    market quantity prompts as well as price-list screens
  - the older `110%` numbers remain historically useful, but they no longer
    describe the current `AfterBigShip_Working.state` artifact

## 2026-04-12 — Live market-rate block on Lisbon/Seville price lists

- Promoted the first confirmed live market-rate decoder into the Python bot:
  - helper module: `market_rates.py`
  - surfaced through `uwnh_state.read_state(...)` as:
    - `market_rate_display_percent`
    - `market_rate_subindices`
- New working price-list anchor:
  - `AfterBigShip_Working`
  - saved after the Carrack purchase and several Lisbon rock-salt buys
  - screenshot confirms the visible Lisbon price icon is `110%`
- Confirmed live RAM block on settled market price-list screens:
  - live WRAM `0xBE96..0xBE9F`
  - 10 raw market sub-index bytes for the current port / current market branch
  - raw `.state` RAM blocks also preserve the same sequence at `0x7E96..0x7E9F`
    before the emulator restores it into the live location
- Validated blocks:
  - `Market_Lisbon_Buy`:
    - raw bytes: `31 32 34 32 2D 36 34 33 33 33`
    - decimal: `[49, 50, 52, 50, 45, 54, 52, 51, 51, 51]`
    - derived visible percent: `50 + floor(avg(raw)) = 100`
  - `AfterBigShip_Working`:
    - raw bytes: `3A 3B 45 3B 36 3F 3D 3C 3C 3C`
    - decimal: `[58, 59, 69, 59, 54, 63, 61, 60, 60, 60]`
    - derived visible percent: `50 + floor(avg(raw)) = 110`
  - `Market_Seville_PriceList`:
    - same raw block as untouched Lisbon
    - derived visible percent: `100`
- Important interpretation:
  - the exact same untouched block appears on both `Market_Lisbon_Buy` and
    `Market_Seville_PriceList`, so this 10-byte RAM window is **not** a direct
    rendered price cache for the current list of goods
  - it is much more likely the live "good type" rate buffer that the price-list
    UI uses to derive the visible quote table
- Current best-fit quote hypothesis from the Lisbon/Seville captures:
  - standard market-slot goods appear consistent with a formula close to:
    `floor(base_price * (raw_subindex + 69..70) / 100)`
  - likely shared bucket mapping in the observed captures:
    - food goods -> slot 2
    - textiles -> slot 4
    - dyes/arms/porcelain-like finished goods -> slot 6
  - this fit is good enough to guide further capture work but **not** yet good
    enough to promote as final runtime quote math, especially for specialty
    goods such as Rock Salt and Porcelain
- Remaining gaps:
  - full good-to-bucket mapping across all 46 commodities
  - specialty-good pricing rule
  - buy-side vs sell-side quote relation
  - persistence of the backing per-port market-rate data in `SRA`

## 2026-04-11 — Second-ship roster cache from manual shipyard purchase

- Recorded a new manual anchor:
  - `Shipyard_Lisbon_AfterBigShip`
  - captured after buying a second ship, naming it `NZ`, modifying the hold,
    and returning to the Lisbon shipyard main menu
  - screenshot saved to:
    `debug_screens/state_inspect/Shipyard_Lisbon_AfterBigShip.png`
- Important save semantics:
  - diffing `SRA` between `Shipyard_Lisbon_NewShipPrompt_UsableCash65535` and
    `Shipyard_Lisbon_AfterBigShip` shows **0 changed bytes**
  - this means the new ship currently exists only in the live emulator snapshot
    RAM, not in a formal in-game SRAM save yet
- New candidate fleet/ship roster cache:
  - helper module: `ship_roster_candidate.py`
  - inspection CLI:
    `uv run python scripts/inspect_ship_roster_candidate.py --state Shipyard_Lisbon_AfterBigShip`
  - current candidate layout is a repeating ship-slot block near
    `0x6BD6..0x6C23`
  - validated before/after states:
    - `Shipyard_Lisbon_NewShipPrompt_UsableCash65535`
    - `Shipyard_Lisbon_AfterBigShip`
  - observed decoded slots:
    - slot 0: `Hermes II`
    - slot 1 before purchase: empty
    - slot 1 after purchase: `NZ`
- Candidate slot-1 bytes after the manual purchase:
  - name region around `0x6BF0`: `1B 4D 4E 5A 1B 4D ...` -> decodes to `NZ`
  - trailing stat blob at `0x6C02..0x6C09`:
    `09 72 00 46 00 12 02 32`
  - current working interpretation:
    - `type_id_candidate = 0x09`
    - `durability_candidate = 0x72` (`114`)
    - `crew_candidate = 0x0046` (`70`)
    - `guns_candidate = 0x0012` (`18`)
    - `cargo_candidate = 0x0232` (`562`)
- Interpretation caveats:
  - `crew_candidate=70` matches the manual remodel result and is the strongest
    field so far
  - `guns_candidate` and `cargo_candidate` still need a second validation pass:
    the user-reported remodel target was `0 guns / 530 cargo`, while the live
    slot blob currently decodes to `18 / 562`
  - likely explanation: this blob mixes a live roster slot with base-hull or
    ship-class stats; `562` may also be a fleet-level or free-space number
    rather than the new ship's raw max cargo
  - do **not** promote these fields into `uwnh_state.py` yet
- Existing confirmed `crew_count` note still stands:
  - `read_state(...).crew_count` stayed at `10` before and after the second-ship
    purchase, so the current `0x6444` mapping is still just the flagship sailor
    count, not a fleet-total or per-slot roster field

## 2026-04-05 — SELECT field save + START minimap overlay after unrestricted SNES actions

- Root cause confirmed outside UWNH: stable-retro was defaulting to
  `Actions.FILTERED`, and Snes9x's combo list does not expose `SELECT` or
  `START`. After switching the shared harness to `Actions.ALL`, both buttons now
  reach the emulator reliably.
- New field/system menu findings from `Lisbon_Dock_0600` and
  `WorldMap_Near_Lisbon`:
  - `SELECT` opens the same parchment menu in town and at sea:
    `Save / Load / Options / Port / End game`
  - Published anchors:
    - `Lisbon_Dock_0600_SelectMenu`
    - `WorldMap_Near_Lisbon_SelectOverlay`
- Verified real in-game save from the outdoor dock anchor:
  - route: `SELECT@8, IDLE@60, A@8, IDLE@120, A@8, IDLE@180`
  - confirmation text after the first `A`: `Will you save the current game?`
  - published post-save anchor: `Lisbon_Dock_0600_AfterFieldSave`
  - comparing the formal Snes9x snapshot `SRA` block before/after shows
    `18,898` changed bytes, so this is a real SRAM-committing save path
  - the old `Inn_Lisbon_SaveMenu` confirm route still does **not** change `SRA`
- Added formal snapshot-block tooling:
  - `save_state_tools.count_changed_bytes(...)`
  - `save_state_tools.diff_byte_ranges(...)`
  - `scripts/diff_state_block.py --block SRA ...`
- `START` at sea opens the zoomed-out world-map overlay after a long settle:
  - published anchor: `WorldMap_Near_Lisbon_StartOverlayLong`
  - settled overlay signature:
    - `game_mode=0x78`
    - `menu_indicator=0x10`
    - `menu_depth=0`
    - `port_id=0x60`
  - `B` cleanly returns from the overlay to live sea view
- Added reusable Level 4 overlay extraction support:
  - `autosail.capture_start_overlay(...)`
  - `autosail.crop_minimap(...)`
  - `scripts/sail_north.py --capture-start-overlay`
  - minimap crop bounds currently use the observed fixed box
    `(left=22, top=47, right=85, bottom=99)`

## 2026-04-05 — Autosail harness + first northbound traversal

- New module `autosail.py` + CLI `scripts/sail_north.py` hold any 8-way
  compass heading, capture screenshots + a settled RAM trace at each
  checkpoint, and optionally publish a named state at the final frame.
- Successfully sailed Lisbon → NW France coast:
  - `WorldMap_Near_Lisbon` → **`WorldMap_Sailed_North_Full`** (heading N,
    7200 held frames, reaches Brittany/Biscay NW corner;
    screenshots: `debug_screens/sail_north/north_from_lisbon_full_20260405/`).
  - Then → **`WorldMap_Bay_of_Biscay`** (heading E from above state,
    3000 more held frames, ship now deep in the Bay of Biscay with a
    French port icon visible to the NE; screenshots:
    `debug_screens/sail_north/east_bay_biscay_state_20260405/`).
- Empirical address notes on `0x7E0830`: earlier sweep labelled it
  `world_y`, but long-run traces show discontinuous wraps
  (e.g. 820 → 2332, or 988 → 59142). It is almost certainly a screen /
  chunk-relative camera counter, not an absolute world coordinate.
  `autosail` treats it as a freshness indicator only. Finding the true
  world-x/world-y remains open — a broad diagonal-sail sweep did not
  surface a clean u16 that increased monotonically with eastward
  travel.
- Empirical: while the helm is actively held, `menu_open` at `0x0030`
  cycles through many values (0, 8, 13, 32, 48, 64, 80, 96, 112, 128,
  144, 160, 192, 224, 240) driven by background tiles. It is only
  trustworthy after ~45 frames of IDLE padding. So in-flight port
  detection cannot use `menu_open` alone; the harness pads with
  `idle_settle_frames` IDLE frames before every checkpoint read.

## 2026-04-05 — World-map button-menu survey

From `WorldMap_Near_Lisbon.state`, each face/shoulder button was tapped
(8 frames held, 45-60 idle frames to settle) and `menu_open` (`0x7E0030`)
was sampled:

| Button       | menu_open | Visible effect                                             |
|--------------|-----------|------------------------------------------------------------|
| idle (none)  | 31        | Ship at sea, HUD shows date + wind arrow                   |
| **L**        | **80**    | Left-overlay crew/supplies panel: crew, food, water, shot, lumber, morale % |
| **R**        | **123**   | Right-overlay navigation panel: wind compass, days-at-sea, cargo, food |
| **START**    | 31        | Stale early reading; later verified to open the zoomed-out world-map overlay after a longer settle |
| **SELECT**   | 31        | Stale early reading; later verified to open the field/system menu at sea |
| **X**        | **144**   | Captain's radial action menu (2x3 icon grid)              |
| **Y**        | **80**    | "Set your destination" modal textbox                       |

Notes:

- `menu_open=144` matches the Lisbon PortMenu classifier — the world-map
  captain's menu and port menus share that byte value.
- L-panel and Y-dialog both produce `menu_open=80` (modal info overlay).
- START/SELECT lines above were captured before the shared harness switched to
  unrestricted SNES actions. See the newer `Actions.ALL` correction entry at
  the top of this file.
- Screenshots: `debug_screens/transition_probe/worldmap_{L,R,START,SELECT,X,Y}_20260405/`
- Broad RAM sweep (per-probe novel deltas): `debug_ram/level4_sweep/worldmap_menus_20260405/`

L-panel visible numeric readouts (from screenshot of Lisbon-anchored ship):
`crew 30, food 75, water 27, shot 18%, lumber 20%, morale 66%, gold 100%`
(order/unit still to be confirmed against existing supply-field addresses).
R-panel shows the "4 days" since leaving port counter — candidate field
for the `days_at_sea` address.

## 2026-04-04

- Fixed `scripts/record_menu_sequence.py` so it now records actual sanitized
  SNES button spans, finalizes on `F6`, and can publish a final named state with
  `--save-state`.
- Confirmed new Level 3 anchors:
  - `Market_Seville_SellQuantity`
  - `Guild_Lisbon_Menu`
  - `Inn_Lisbon_SaveMenu`
- Replay analysis for `tasks/sell_goods.json`:
  - saved analysis: `debug_ram/task_analysis/sell_goods.json`
  - replay reaches `Market_Seville_SellQuantity` byte-for-byte
  - trace currently contains `63` segments with `178` leading idle frames and
    `184` trailing idle frames, so it is valid but still noisy
- Menu probe outputs saved under `debug_screens/menu_probe/`:
  - `Guild_Lisbon_Menu.json`
  - `Inn_Lisbon_SaveMenu.json`
  - `Market_Seville_SellQuantity.json`
- Added reusable static-menu extraction and prompt promotion tooling:
  - `static_menu.py`
  - `scripts/extract_static_menu.py`
  - `scripts/transition_probe.py --publish-state ...`
- Extracted Lisbon bank and shipyard base menus from the latest recorded anchors:
  - `Bank_Lisbon_Menu` shows `Deposit / Withdraw / Borrow / Repay`
  - `Shipyard_Lisbon_Menu` shows
    `New Ship / Used Ship / Repair / Sell / Remodel / Invest`
- Published bank prompt anchors behind the clerk dialogue gate:
  - `Bank_Lisbon_DepositPrompt`
  - `Bank_Lisbon_BorrowPrompt`
- Published shipyard submenu anchors behind the dialogue/menu gate:
  - `Shipyard_Lisbon_NewShipPrompt`
  - `Shipyard_Lisbon_UsedShipPrompt`
  - existing extracted anchors `Shipyard_Lisbon_Repair` and
    `Shipyard_Lisbon_Remodel` are now treated as reusable shipyard submenus
- New screen-classifier coverage:
  - facility dialogue pages with `game_mode=0x90`, `menu_indicator=0x0F`,
    `menu_flag_alt=0`, and indoor coordinates now classify as `DIALOGUE`
  - indoor facility submenus with `game_mode=0x00`,
    `menu_indicator=0x50`, and positive `menu_depth` now classify as `SUBMENU`
- Bank prompt findings from `Bank_Lisbon_DepositPrompt`:
  - visible prompt: `How much would you like to deposit? (0-1023) [0000]`
  - the currently mapped `gold=0x65F3` still reads `65535` on the same state
  - bytes `0x65F3:0x65F7` are `FF FF 03 00`, so the overlapping little-endian
    word at `0x65F4` is `1023`
  - the latest manually saved `QuickSave` instead has `FF 00 00 00`, so
    `gold=65280` while the overlapping little-endian word at `0x65F4` is `0`
  - working hypothesis: bank UI/prompt logic is consuming overlapping money
    bytes that diverge from the currently promoted `gold` field, so bank-facing
    cash handling should not reuse `0x65F3` blindly
  - button probe on the amount editor:
    - `UP` changes `[0000] -> [1000]`
    - `DOWN` changes `[0000] -> [9000]`
    - `LEFT` changes `[0000] -> [0023]`
    - `RIGHT` leaves `[0000]` unchanged on the first probe
- High-gold patch correction:
  - the old `Lisbon_Dock_0600_HighGold` patch only set `0x25F3` as `u16_be`,
    which left the overlapping little-endian cash bytes as `1023`
  - after patching `0x25F4` as a 24-bit little-endian cash value to `65535`,
    `Bank_Lisbon_Menu` now reaches a deposit prompt that visibly shows
    `How much would you like to deposit? (0-65535) [0000]`
  - published verification screenshot:
    `debug_screens/transition_probe/bank_menu_repatched_fullpath/06_00264_IDLE.png`
  - conclusion: the old “high gold” patch was incomplete; usable cash for bank
    flows requires patching the `0x25F4` / live `0x65F4` 24-bit value too
- Bank and shipyard menu automation widened:
  - `PortMenuTask.open_bank_deposit_prompt()`
  - `PortMenuTask.open_bank_borrow_prompt()`
  - `PortMenuTask.open_shipyard_new_ship_prompt()`
  - `PortMenuTask.open_shipyard_used_ship_prompt()`
  - `PortMenuTask.open_shipyard_repair_prompt()`
  - `PortMenuTask.open_shipyard_remodel_prompt()`
- New facility-menu classifier signatures:
  - guild prompt/menu anchor: `menu_indicator=0x50`, `port_id=0x03`,
    `indoor_x=11`, `local_y=7`
  - inn save prompt/menu anchor: `menu_indicator=0x50`, `port_id=0x02`,
    `indoor_x=4`, `local_y=10`
- Sell-quantity prompt findings from `Market_Seville_SellQuantity`:
  - base prompt: `game_mode=0x08`, `menu_indicator=0x10`, `menu_depth=3`,
    `quantity_value=0`, `gold=36`
  - `UP@8`, settle, then confirm sells one lot and raises gold from `36` to `83`
    (`+47`)
  - `LEFT@8`, settle, then confirm raises gold from `36` to `62` (`+26`),
    implying an alternate selection path or another sell-mode control byte still
    needs mapping
- Promoted code paths from the new anchors:
  - `PortMenuTask.sell_goods(good_id=0, quantity=1)` now works from
    `Market_Seville_PriceList` and `Market_Seville_SellQuantity`
  - `PortMenuTask.go_to_guild()` now recognizes `Guild_Lisbon_Menu`
  - historical note: `PortMenuTask.save_game()` originally targeted the
    inferred `Inn_Lisbon_SaveMenu` confirm flow, but that branch was later
    superseded by the verified SELECT-based field save route above
- `QuickSave.state` is an outdoor dock branch at `6:00 AM` on `May 22`, not a
  quantity/menu prompt. Saved screenshot:
  - `debug_screens/quicksave_frame.png`
- Button probe for `QuickSave` saved to:
  - `debug_screens/menu_probe/QuickSave_buttons_wait60.json`
- `START` and `SELECT` are not dead at the emulator layer:
  - direct SNES `START` / `SELECT` injection on `QuickSave` changes RAM hashes
    but leaves the tracked state fields unchanged
  - `X` from the same anchor changes `menu_indicator` from `0x10` to `0x0F`
  - inference: the current dock branch does not use `START` / `SELECT` for a
    visible in-game action, so this is not enough evidence to treat the shared
    bindings as broken
- Promoted `QuickSave.state` into a named reusable anchor:
  - `Lisbon_Dock_0600`
- Added deterministic state-edit tooling:
  - `save_state_tools.py`
  - `scripts/patch_state.py`
- Confirmed raw Snes9x `RAM` block gold offset:
  - `0x25F3` as `u16_be`
  - cross-validated against `QuickSave`, `Start_Working`,
    `Market_Seville_PriceList`, `Market_Seville_AfterFishBuy`, and
    `Market_Seville_SellQuantity`
- Published a high-gold dock clone for shipyard/economy tests:
  - `Lisbon_Dock_0600_HighGold`
  - verified `gold=65535` and `screen=PORT_OVERVIEW`
- Important patch-state caveat:
  - the rendered UI in some loaded menu states is stale VRAM from the snapshot
  - patching the gold RAM value does not force already-rendered number panels to
    redraw immediately
  - validation must use either a live RAM read after load or a route that causes
    the game logic/UI to refresh
- High-gold route caveat:
  - `Market_Seville_FishQuantity_65535Gold` buys exactly one lot correctly and
    lands at `gold=65513`
  - the recorded `Market_Seville_PriceList -> FishQuantity` path is only
    validated on the original low-gold branch (`gold=36`); at higher gold, the
    branch behavior differs and should be treated as a separate route
- Dock high-gold branch characterization:
  - the reachable outdoor dock area spans `local_x=0..17`, `local_y=6..9`
  - within that area, only the harbor office is directly enterable; no inn,
    guild, bank, or shipyard transition was found from the dock anchor itself
  - moving through the harbor office and talking to the clerk reaches a stable
    harbor menu anchor:
    - `Lisbon_Dock_HighGold_HarborMenu`
    - visible choices: `Sail / Supply / Moor`
  - the dock office route preserves patched gold through all validated steps:
    - dock overview
    - office interior
    - harbor helper dialogue
    - harbor menu
- `L`-button characterization on the latest dock branch:
  - `L@8,IDLE@60` from `Lisbon_Dock_0600_HighGold` preserves `gold=65535`
  - it changes RAM state, so `L` is now covered by an explicit integration test
- Harbor high-gold spending findings:
  - patched canonical anchor `Harbor_Lisbon_Supply_65535Gold` spends correctly:
    - `65535 -> 65447` (`-88`)
  - the dock-derived supply prompt is not the same branch as the canonical
    supply anchor even though the promoted confirmed fields match
  - visible dock-derived supply menu values differ from the canonical prompt:
    - dock-derived: `Food=1`, `Water=1`, `Left=78`
    - canonical: `Food=10`, `Water=10`, `Left=60`
  - result: the dock-derived prompt only spends `12` gold with the current
    default supply replay, so it should be treated as a distinct harbor-supply
    route until the extra supply-state bytes are mapped
- Saved cheat research and probe outputs:
  - `docs/cheats/game_genie.md`
  - `debug_ram/cheat_probe.json`
- Added named runtime cheat presets in `uwnh_cheats.py` and CLI support via
  `--cheat` on `play`, `capture-state`, and `probe-controller`.
- Verified sea-navigation dev preset behavior on `WorldMap_Near_Lisbon`:
  - `sea-dev` pins:
    - `7E201B = 0x80` (`no-storms`)
    - `7E415E = 0x00` (`no-scurvy`)
    - `7E661A = 0x7F` (flagship water)
    - `7E661C = 0x7F` (flagship food)
  - `sea-dev-max` also pins `7E41EB = 0xFF` for flagship speed
  - saved verification artifact: `debug_ram/sea_dev_cheat_probe.json`

## 2026-04-15 — Wind direction and force discovery

Script: `scripts/find_wind_current.py`, `scripts/validate_wind_addresses.py`,
`scripts/inspect_wind_region.py`.  Artifacts: `debug_ram/wind_current_candidates.json`,
`debug_ram/wind_validation/`.

### Confirmed wind addresses

| Field | WRAM | env index | Type | Notes |
|---|---|---|---|---|
| `flagship_speed` | `0x7E41EB` | `0x81EB` | u8 | Raw speed 0–255; R-panel displays /5. Confirmed via `sea-dev-max` cheat. |
| `wind_direction` | `0x7E4E33` | `0x8E33` | u16_le | Direction wind blows TO, degrees 0–359 (0=N, 90=E, 180=S, 270=W). Fixed per sea zone. |
| `wind_force` | `0x7E49AD` | `0x89AD` | u8 | Strength 0–15 (Beaufort-like). Fixed per sea zone. |

Evidence for `wind_direction` (8 states, all distinct):
| State | wind_dir (°) | wind_force | flagship_speed |
|---|---|---|---|
| WorldMap_Near_Lisbon | 242 | 5 | 75 |
| WorldMap_Bay_of_Biscay | 291 | 7 | 75 |
| WorldMap_Sailed_North_Full | 160 | 4 | 75 |
| Sail_Egypt | 88 | 9 | 75 |
| sail_to_genoa | 332 | 11 | 75 |
| sail_to_athens | 258 | 11 | 75 |
| brazil | 352 | 15 | 75 |
| east_africa | 212 | 3 | 75 |

Wind values are **frozen during sailing** (confirmed via 18 000-frame time-advance probe):
advancing the ship never changes `wind_direction` or `wind_force` — they are
zone-fixed, not time-varying within a save state.

The R-panel (press R at sea) shows three `▼N` numbers for fleet speeds
(escort-1, flagship, escort-2), NOT wind speed directly.  The wind compass in
the blue box shows direction graphically.  `flagship_speed = 75` → displayed
as `75 / 5 = 15`.

The bytes `0x7E4E33` (lo) + `0x7E4E34` (hi) form a u16_le at WRAM `0x7E4E33`.
`0x7E4E3B/4E3C` encode a nearly identical second value (escort-1 apparent wind,
within ~20° of flagship wind).

### Navigation data structure at 0x7E4E33

The `0x7E4E33` region holds an 8-byte per-ship navigation block (stride 8):

```
0x4E33 [+0,+1]  wind_direction  u16_le  0–359°  (flagship)
0x4E35 [+2]     nav_angle_u8    u8      zone-fixed, all-distinct — see below
0x4E36 [+3]     ???             u8      2 distinct {1, 2}
0x4E37 [+4]     ocean_zone_A    u8      3 distinct {96, 154, 212}
0x4E38 [+5]     ???             u8      2 distinct {0, 1}
0x4E39 [+6]     ocean_zone_B    u8      3 distinct {46, 70, 88}
0x4E3A [+7]     ???             u8      always 1

0x4E3B [+0,+1]  wind_direction  u16_le  (escort-1)
0x4E3D [+2]     nav_angle_u8    u8      (escort-1 parallel of 0x4E35)
```

**`0x7E4E35` — zone-fixed, distinct per zone, but not pure current direction.**

- Zone-fixed confirmed: held UP for 18 000 frames from WorldMap_Near_Lisbon;
  value stayed at `209` throughout (same method used to confirm `wind_direction`).
- Fully distinct across all 8 sea states (dist = 8/8).
- **BUT** the escort-1 parallel (`0x4E3D`) shows different values in the same zone
  (e.g. flagship=209 vs escort=237 at Near_Lisbon).  A pure zone property (like
  `wind_direction`) would be identical for every ship in the zone.
- Interpretation: `0x4E35` is a **per-ship precomputed navigation angle** — most
  likely the resultant (wind + current) effective-motion direction as computed
  for each hull individually.  It is the best single-byte proxy for the local
  navigation environment but is NOT the raw ocean current direction.

Per-state values for `0x4E35` (and escort-1 parallel `0x4E3D`):

| State | wind_dir | 0x4E35 | 0x4E35° | 0x4E3D | zone_37 | zone_39 |
|---|---|---|---|---|---|---|
| WorldMap_Near_Lisbon   | 242 | 209 | 293.9° | 237 | 154 | 46 |
| WorldMap_Bay_of_Biscay | 291 | 112 | 157.5° | 116 | 154 | 46 |
| WorldMap_Sailed_North_Full | 160 | 126 | 177.2° | 126 | 154 | 46 |
| Sail_Egypt             |  88 | 185 | 260.2° | 219 | 154 | 46 |
| sail_to_genoa          | 332 | 110 | 154.7° | 114 |  96 | 88 |
| sail_to_athens         | 258 |  96 | 135.0° |  96 |  96 | 88 |
| brazil                 | 352 |  88 | 123.8° |  90 |  96 | 88 |
| east_africa            | 212 |  70 |  98.4° |  74 | 212 | 70 |

**`0x7E4E37` / `0x7E4E39` — ocean zone category bytes.**

3-value encoding that groups sea states into ocean basins:
- `zone_37 = 154` / `zone_39 = 46` → Northern Atlantic + Eastern Mediterranean (Egypt)
- `zone_37 = 96`  / `zone_39 = 88` → Western Mediterranean + Tropical Atlantic (Brazil)
- `zone_37 = 212` / `zone_39 = 70` → Indian Ocean (East Africa)

These are zone-fixed category codes, not direction angles.

### Not yet found: pure ocean current direction

Candidates ruled out:
- `0x7E0F6D`, `0x7E0F7C`: menu-state bytes (change transiently on R press).
- `0x7E49AA`: only 5 distinct values across 8 states, narrow range 45–81 — ruled
  out; values do not differentiate ocean basins (Brazil = Near_Lisbon = 45).
- `0x7E4E35`: zone-fixed and all-distinct, but per-ship (escort differs from
  flagship in the same zone) — represents combined wind+current nav angle, not
  isolated current direction.

Working hypothesis: the true current direction may be stored only in ROM (as
a per-zone table entry) and loaded into a composite velocity register at zone-entry
time, without a standalone "current direction" byte surviving in live WRAM.
The per-ship `0x4E35` nav-angle is the closest observable proxy.

## 2026-04-02

- Level 0 cold boot verified through stable-retro custom integrations.
- Confirmed game ID: `UnchartedWatersNewHorizons-Snes`.
- Confirmed cold-boot smoke:
  - frame shape: `224x256x3`
  - RAM length: `147456`
  - action space: `12`
- Confirmed schema fields:
  - `gold`: `0x65F3` as `u16_be`
- Confirmed replay anchors:
  - `Start_Working` is the Lisbon night anchor at `11:30 PM` on `May 18`
  - `QuickSave` is now a later Seville harbor anchor at `6:30 PM` on `May 21`
  - backups published:
    - `Start_Working_Lisbon`
    - `QuickSave_Seville`
  - Seville market branch anchors now include:
    - `Market_Seville_Desk`
    - `Menu_Seville_Market`
    - `Market_Seville_GoodsPanel`
    - `Market_Seville_PriceList`
    - `Market_Seville_FishConfirm`
    - `Market_Seville_FishQuantity`
    - `Market_Seville_AfterFishBuy`
- Confirmed input routes from autoplay probes:
  - `X` from `Start_Working` opens the top-level port menu deterministically
  - published menu state: `PortMenu_Lisbon` from `Start_Working` via `X@12,IDLE@45`
  - `DOWN` from `PortMenu_Lisbon` moves the menu cursor deterministically
  - `A` routes tested from `PortMenu_Lisbon`:
    - current row -> `Discovery / Item`
    - `UP` then `A` -> `Fleet Info`
    - `DOWN` then `A` -> `Cargo Info / Transfer`
    - `LEFT` then `A` -> `Transfer Crew / Assign Crew / Rations`
    - `RIGHT` then `A` -> `Character Info / Wages / Appoint`
  - `X` from `Start_Working_Seville` opens `PortMenu_Seville` deterministically
  - `Market_Seville_Buy` currently loads to the market interior at `7:00 PM`, not the commodity buy list
  - from `Market_Seville_Buy`:
    - `UP@30` then `A` reaches a reproducible Harbor Helper dialogue
    - `UP@30` then `X` opens the local port menu overlay
    - `UP@30` then `B` does not trigger the same dialogue branch
    - `DOWN@30`, `UP@60`, `IDLE@45` exits back to the Seville port exterior reproducibly
  - from `Market_Seville_Desk`:
    - `UP@8`, `A@10`, `IDLE@45`, `A@10`, `IDLE@45`, `A@10`, `IDLE@45` opens the published `Menu_Seville_Market`
  - from `Menu_Seville_Market`:
    - `A@10`, `IDLE@60`, `A@10`, `IDLE@60` opens `Market_Seville_GoodsPanel`
    - `A@10`, `IDLE@60`, `A@10`, `IDLE@60`, `A@10`, `IDLE@60`, `A@10`, `IDLE@60` opens `Market_Seville_PriceList`
  - from `Market_Seville_PriceList`:
    - `LEFT@8`, `A@10`, `IDLE@45` reaches the fish-buy confirmation branch
    - `UP@8`, `A@10`, `IDLE@45` reaches the unaffordable branch (`We don't have enough gold.`)
    - `LEFT@8`, `A@10`, `IDLE@45`, `A@10`, `IDLE@60`, `A@10`, `IDLE@60` reaches the fish quantity prompt
  - from `Market_Seville_FishQuantity`:
    - `UP@8` increments the quantity from `0` to `1`
    - `UP@8`, `A@10`, `IDLE@60` completes a one-lot fish purchase and lands on `Market_Seville_AfterFishBuy`
  - published exit anchor:
    - `AfterBuy_Seville_Port` from `Market_Seville_Buy` via `DOWN@30,UP@60,IDLE@45`

## Seville Market Extraction

Visible values from `Market_Seville_PriceList`:

- gold coin counter: `36`
- second counter: `0`
- third counter: `1012`
- left column prices:
  - `Cheese 34`
  - `Olive 32`
  - `Cotton 85`
  - `Cloth 61`
  - `Arms 136`
- right column prices:
  - `Fish 22`
  - `Raisins 42`
  - `Velvet 97`
  - `Dye 136`
  - `Porcelain 114`

Replay-backed economy findings:

- `0x65F3` as `u16_be` tracks the visible coin counter on the Seville market branch:
  - `Market_Seville_Desk`: `36`
  - `Market_Seville_AfterFishBuy`: `14`
  - exact delta is `22`, matching the fish quote
- `0xB69F` / `0x17803` stay at `1012` before and after the fish purchase, so they are not gold
- `LEFT@8`, `A@10` on the price list selects fish and eventually shows:
  - `Fish will cost you 22 gold pieces per 10t.`
  - `How many lots of Fish will you purchase? (0-1)`

## Lisbon States Captured (April 2, 2026)

All 6 required canonical Lisbon states now available for Tier A validation:

- `Market_Lisbon_Buy`: Lisbon merchant buy screen, commodity price list visible
- `Dialogue_Lisbon`: NPC dialogue box active in Lisbon town
- `WorldMap_Near_Lisbon`: Ship at sea just outside Lisbon harbor
- `Harbor_Lisbon_Supply`: Harbor supply menu with food/water/lumber/shot options

Combined with existing `Start` and `PortMenu_Lisbon`, this completes the
canonical state matrix for Level 0-1. Now ready to validate:
- Menu open/close detection across all Lisbon states
- Dialog detection in Dialogue_Lisbon vs non-dialog states
- Port ID differences between WorldMap and port states
- Supply values in Harbor_Lisbon_Supply

## Candidate RAM Findings

These are useful candidates for later autoplay work, but they are not yet
promoted into `uwnh_state.py` as confirmed schema fields.

- Candidate top-level menu-open bytes:
  - `0x0030`: town `0x40`, top-level port menu `0x90` in both Lisbon and Seville
  - `0x0038`: town `0x00`, top-level port menu `0x10` in both Lisbon and Seville
  - `0x0052`: converges to `0x0F` in both Lisbon and Seville when the top-level port menu is open
- Candidate local-town navigation bytes from the Seville anchor:
  - `0x601C`: horizontal coordinate-like byte
    - base `0x06`, right `0x09`, left `0x03`
    - unchanged by `UP`, `DOWN`, and top-level menu open
  - `0x6022`: vertical coordinate-like byte
    - base `0x07`, up `0x06`, down `0x08`
    - unchanged by `LEFT`, `RIGHT`, and top-level menu open
- Candidate indoor-market navigation bytes from the Seville market anchor:
  - `0x6020`: indoor horizontal coordinate-like byte
    - base `0x05`, right `0x07`, left `0x03`
  - `0x6022`: indoor vertical coordinate-like byte
    - base `0x0B`, up `0x09`, helper-dialogue approach `0x08`
  - `0x601C` is `0x00` throughout the indoor market anchor, so it does not generalize across both maps
- Candidate price-list menu-navigation bytes from `Market_Seville_PriceList`:
  - `0x0B5F`: directional input flag
    - base `0x00`, up `0x08`, down `0x04`, left `0x02`, right `0x01`
  - `0x0822` / `0x0827`: selector-group candidates
    - base / up / down: `0x01` and `0x00`
    - left / right: `0x04` and `0x01`
- Candidate quantity bytes from `Market_Seville_FishQuantity`:
  - `0x187A` and mirrored `0x12C27` change from `0` to `1` when the prompt is incremented with `UP`
  - these bytes also hold `1` in some non-quantity market states, so they are not promoted yet
- Candidate town or port identity is still unresolved:
  - Lisbon vs Seville differs in hundreds of stable bytes because date, time, story progress, and likely inventory or gold also changed between branches
  - no defensible single-byte `port_id` claim yet

## Tier A RAM Validation Results (April 2, 2026)

### CONFIRMED Addresses (promoted to uwnh_state.py):

| Field | Address | Type | Verified Values | Status |
|-------|---------|------|-----------------|--------|
| `gold` | 0x65F3 | u16_be | Start: 0, PortMenu: 232, Seville Market: 36 | ✓ |
| `menu_open` | 0x0030 | u8 | Start: 64 (0x40), Menu: 144 (0x90), Indoor: 0, Sea: 26 | ✓ |
| `menu_flag_alt` | 0x0038 | u8 | Start: 0, Menu: 16 (0x10) | ✓ |
| `menu_indicator` | 0x0052 | u8 | Town: 87 (0x57), Menu: 15 (0x0F), Sea: 70 (0x46), Dialogue: 9 | ✓ |
| `local_x` | 0x601C | u8 | Town horizontal position | ✓ |
| `local_y` | 0x6022 | u8 | Town vertical position | ✓ |
| `indoor_x` | 0x6020 | u8 | Building interior position | ✓ |
| `quantity_value` | 0x187A | u8 | 0 in FishQuantity, 1 in FishQuantity_One | ✓ |
| `quantity_active` | 0x1878 | u8 | 0x80 inactive, 0x81 active | ✓ |
| `dialog_active` | 0x0052 | u8 | Same as menu_indicator - 9 in dialogue | ✓ |
| `crew_count` | 0x6444 | u8 | 10 in Start, Harbor_Lisbon_Supply | ✓ |
| `game_mode` | 0x0030 | u8 | Same as menu_open - general screen mode | ✓ |
| `port_id` | 0x0120 | u8 | Lisbon: 39, Seville: 45, At Sea: 110 | ✓ |
| `menu_depth` | 0x0054 | u8 | PortMenu: 1, WorldMap: 2, Start: 0 | ✓ |
| `supplies_food` | 0x64CA | u8 | 100 in Harbor_Lisbon_Supply | ✓ |

**Total Confirmed: 15 Tier A addresses - MILESTONE COMPLETE**

### Key Findings:

**menu_open / game_mode (0x0030)**:
- 0x40 (64) = Town/outdoor (Start, walking around)
- 0x90 (144) = Top-level port menu open
- 0x00 (0) = Indoor building (market, harbor)
- 0x1A (26) = At sea (WorldMap)

**menu_indicator / dialog_active (0x0052)**:
- 0x0F (15) = Menu/submenu active
- 0x57 (87) = Town/outdoor
- 0x46 (70) = At sea
- 0x09 (9) = Dialogue active

**quantity_value (0x187A) & quantity_active (0x1878)**:
- Verified in Seville market branch: changes from 0 to 1 when incrementing fish quantity
- quantity_active flags when quantity prompt is open

**port_id (0x0120)**: CONFIRMED
- Lisbon: 39 (0x27), Seville: 45 (0x2D), At Sea: 110 (0x6E)
- Distinguishes different locations reliably

**menu_depth (0x0054)**: CONFIRMED
- PortMenu: 1, WorldMap: 2, Start: 0
- Tracks menu nesting level

**supplies_food (0x64CA)**: CONFIRMED
- Harbor_Lisbon_Supply shows 100 (0x64) food
- Ship storage tracking

### Still Investigating:
- `supplies_water/lumber/shot` - Need supply purchase test states
- `menu_cursor_pos` - Need states with different cursor positions for comparison
- `text_scrolling` - For dialog timing
- `input_locked` - For action blocking detection

## Level 3 Progress (April 2, 2026)

### Port Menu Navigation
- **CityNavigator** can open/close the `X` menu and replay deterministic
  management-menu branches, but that menu is not a facility picker for
  Market/Harbor/Bar/Inn/Guild.
- **PortMenuTask** is route-driven for validated facility branches and returns
  explicit recording requests for unrecorded actions:
  - `go_to_market` / `go_to_harbor` confirm already-open market/harbor anchors
  - `buy_goods`, `buy_supplies`, `hire_sailors(10)`, and `rest()` are
    implemented on the currently validated branch anchors
  - `sell_goods`, `repair_ship`, `save_game`, guild, and custom non-default
    quantities still report the missing recording they need
- **Menu sequence recording** tool added (scripts/record_menu_sequence.py)
- **RAM screen classifier fixed on real canonical states**:
  - `Start` -> `PORT_OVERVIEW`
  - `PortMenu_Lisbon` -> `PORT_MENU`
  - `Market_Lisbon_Buy` -> `MARKET_MENU`
  - `Harbor_Lisbon_Supply` -> `HARBOR_MENU`
  - `Inn_Lisbon_Menu` -> `INN_MENU`
  - `Dialogue_Lisbon` -> `DIALOGUE`
  - `WorldMap_Near_Lisbon` -> `WORLD_MAP`
  - `Market_Seville_FishQuantity` -> `QUANTITY_PROMPT`
- **Validated route-driven Level 3 actions**:
  - `PortMenuTask.buy_goods(SEVILLE_FISH_GOOD_ID, 1)` from
    `Market_Seville_Desk`, `Market_Seville_PriceList`, or
    `Market_Seville_FishQuantity`
  - `PortMenuTask.buy_supplies(food=30, water=30)` from
    `Harbor_Lisbon_Supply`
  - `PortMenuTask.hire_sailors(10)` from `Bar_Lisbon_Hire`
    - observed gold delta: `216 -> 32` (`-184`)
  - `PortMenuTask.rest()` from `Inn_Lisbon_Menu`
- **Known Level 3 recording gaps**:
  - generic market sell routes
  - non-Fish commodity buy routes
  - custom harbor quantity/lumber/shot and repair routes
  - custom bar hire quantities and a pre-choice bar menu anchor
  - inn save routes and a pre-choice inn menu anchor
  - guild routes
- All `63` local `uwnh/tests` checks pass (`60` pass, `3` skipped)

### Non-Recording TODO Queue

These tasks can be done immediately from the existing states/routes above:

1. **Fix the top-level menu model in code/docs**
   - `PortMenu_Lisbon` is a management menu, not a facility picker.
   - Update `city_nav.py` docs/API/tests so facility-entry helpers do not imply
     Market/Harbor/Bar/Inn/Guild are reachable from that menu unless a recorded
     walking route exists.

2. **Turn hard-coded replay macros into guarded route specs**
   - Move the Seville/Lisbon frame macros in `port_menu.py` into named route
     objects with precondition checks, expected final screen/state signatures,
     and reusable failure messages.
   - Add wrong-state regression tests for each implemented branch action.

3. **Confirm more RAM fields from existing before/after transitions**
   - Replay `Harbor_Lisbon_Supply` and inspect RAM diffs to identify
     `supplies_water`, `supplies_lumber`, and `supplies_shot` candidates.
   - Replay `Bar_Lisbon_Hire` and confirm whether `crew_count` or another byte
     tracks the post-hire sailor count change.
   - Probe `Market_Seville_PriceList` and `PortMenu_Lisbon` transitions for
     stable cursor bytes that can replace hard-coded directional assumptions.

4. **Use `tasks/*.json` as replay fixtures instead of manual transcription**
   - Add a small loader/replayer for action traces produced by
     `uv run python scripts/record_menu_sequence.py`.
   - Wire the loader into tests first, then optionally into `PortMenuTask` as a
     fallback route executor.

5. **Expand screen-classifier regression coverage with no new captures**
   - Use deterministic probes from `Bar_Lisbon_Hire` to cover
     cancel/confirm transitions back to `BAR_MENU`.
   - Use `Inn_Lisbon_Menu` to cover checkout prompt -> dialogue -> nap screen.
   - Keep all assertions RAM-based so the tests stay stable in headless runs.

6. **Start Level 4 candidate discovery from existing world-map anchors**
   - Added `scripts/level4_ram_sweep.py` plus helper module `level4_sweep.py`
     to run matched action-vs-idle world-map probes from `WorldMap_Near_Lisbon`
     with optional cheat presets.
   - The sweep uses the same total frame budget for each action and its idle
     baseline, then diffs the final RAM snapshots instead of comparing directly
     to reset-state RAM. This avoids most of the sea-screen load noise.
   - The tool also collapses the low-memory mirror and prefers canonical WRAM
     addresses (`0x7E....`) in ranked output.
   - Current reproducible run:

```bash
uv run python scripts/level4_ram_sweep.py \
  --label worldmap_near_lisbon_turn60_20260405 \
  --cheat sea-dev \
  --probe thrust_short=UP@30,IDLE@60 \
  --probe turn_left=LEFT@60,IDLE@60 \
  --probe turn_right=RIGHT@60,IDLE@60 \
  --probe thrust_left=LEFT@30,UP@30,IDLE@60 \
  --probe thrust_right=RIGHT@30,UP@30,IDLE@60
```

   - Output saved to
     `debug_ram/level4_sweep/worldmap_near_lisbon_turn60_20260405/summary.json`
     and `ranked_bytes.csv`.
   - Follow-up characterization artifact saved to
     `debug_ram/level4_sweep/worldmap_navigation_fields_20260405.json`.
   - Confirmed `env.get_ram()` index `0x81D5` (SNES WRAM `0x7E41D5`) as a
     world-map 8-way helm/input direction byte. Verified mapping on
     `WorldMap_Near_Lisbon` after 10-frame D-pad holds:
     - `UP=0`
     - `UP+RIGHT=1`
     - `RIGHT=2`
     - `DOWN+RIGHT=3`
     - `DOWN=4`
     - `DOWN+LEFT=5`
     - `LEFT=6`
     - `UP+LEFT=7`
   - Promoted that field to `uwnh_state.py` as `sea_input_dir`.
   - Nearby `0x7E41D4` changes with the vertical/diagonal component of the
     helm input (`0` on left/right, `20` on up/up-diagonals, `30` on down,
     `45` on down-diagonals) but is not yet promoted because the semantic
     meaning is still ambiguous.
   - Short movement probe from the same anchor surfaced a cleaner unresolved
     navigation block at `0x7E0826 / 0x7E082C / 0x7E0830`:
     - `0x7E0826` is stable by heading choice, not thrust duration:
       - `UP=2106`
       - `LEFT15+UP=2110`
       - `RIGHT15+UP=2102`
     - `0x7E082C` also behaves like a heading/steering selector:
       - `UP=27`
       - `LEFT15+UP=25`
       - `RIGHT15+UP=29`
     - `0x7E0830` is movement-sensitive and nearly linear with thrust:
       - `idle30=2363`, `idle90=2366`
       - `UP30=2187`, `UP60=2043`, `UP90=1827`
       - `LEFT15+UP30=2185`, `LEFT15+UP60=2041`, `LEFT15+UP90=1897`
       - `RIGHT15+UP30=2189`, `RIGHT15+UP60=2045`, `RIGHT15+UP90=1901`
   - Current interpretation:
     - `sea_input_dir` is confirmed and usable.
     - `0x7E0826` and `0x7E082C` look like heading-dependent state.
     - `0x7E0830` looks like a travel accumulator, but not enough is known yet
       to call it `world_x` or `world_y`.
     - A clean east/west companion coordinate has not been isolated yet.
   - Initial turn-opposed candidates from that run:
     - `0x7E08CC`
     - `0x7E089D`
     - `0x7E08CA`
     - `0x7E08D2`
     - `0x7E08D4`
   - Initial forward-dominant candidates from that run:
     - `0x7E0104`
     - `0x7E08D6`
     - `0x7E08B6`
     - `0x7E08A0`
   - These are still candidate bytes, not promoted fields. The next validation
     pass should probe multiple turn lengths and reciprocal left/right arcs to
     separate heading, position, and transient animation bytes.

### Recording Requests

Use the existing tools and save outputs in `custom_integrations/` and `tasks/`:

```bash
./scripts/record.sh Market_Lisbon_Buy Bar_Lisbon_Hire \
  --note 'Walk from the later Lisbon market branch into the bar, open the Hire Sailors quantity prompt, then press F6.'

./scripts/record.sh Market_Lisbon_Buy Inn_Lisbon_Menu \
  --note 'Walk from the later Lisbon market branch into the inn and save on the checkout prompt, then press F6.'

./scripts/record.sh Market_Lisbon_Buy Guild_Lisbon_Menu \
  --note 'Walk from the later Lisbon market branch into the guild, open a stable guild menu/prompt, then press F6.'

uv run python scripts/record_menu_sequence.py \
  --action sell_goods \
  --state Market_Seville_PriceList \
  --save-state Market_Seville_SellQuantity \
  --note 'Navigate to Sell, choose one cargo item, and stop on the quantity prompt.'

uv run python scripts/record_menu_sequence.py \
  --action harbor_repair \
  --state Harbor_Lisbon_Supply \
  --save-state Harbor_Lisbon_RepairConfirm \
  --note 'Navigate from the harbor menu to Repair and stop after the repair confirmation prompt appears.'

uv run python scripts/record_menu_sequence.py \
  --action hire_sailors \
  --state Bar_Lisbon_Hire \
  --save-state Bar_Lisbon_HireCustomQuantity \
  --note 'Record a non-default hire quantity route, e.g. a count other than 10.'

./scripts/record.sh Market_Lisbon_Buy Inn_Lisbon_SaveMenu \
  --note 'Walk into the Lisbon inn and save on the pre-choice Rest/Save menu before selecting either option.'

uv run python scripts/record_menu_sequence.py \
  --action save_game \
  --state Inn_Lisbon_Menu \
  --save-state Inn_Lisbon_SaveConfirm \
  --note 'Only if this state can branch to Save; otherwise record Inn_Lisbon_SaveMenu first and use that state.'

uv run python scripts/record_menu_sequence.py \
  --action guild_menu_route \
  --state Guild_Lisbon_Menu \
  --save-state Guild_Lisbon_ActionPrompt \
  --note 'Navigate one stable guild action branch and stop after the resulting prompt or menu appears.'
```

All canonical Lisbon states now captured:
1. ✓ `Start` - Town mode, menu_open=64
2. ✓ `PortMenu_Lisbon` - Menu mode, menu_open=144
3. ✓ `Market_Lisbon_Buy` - Indoor mode, menu_open=0
4. ✓ `Dialogue_Lisbon` - Dialogue active
5. ✓ `WorldMap_Near_Lisbon` - At sea, menu_open=26
6. ✓ `Harbor_Lisbon_Supply` - Indoor mode, menu_open=0

## Supplies Discovery (April 5, 2026)

### Correction: `supplies_food` at 0x64CA was wrong

The original entry read `0x64CA` as `u8` = 100 in `Harbor_Lisbon_Supply`. That
was an off-by-one misread: `0x64CA` is actually 0 across every state, while
`0x64CB` is 100. But `0x64CB` is also static across every captured state and
does not change when the flagship actually buys food at the harbor. It is a
template/max-capacity byte for ship slot #1, not the live current-food value.

### Flagship current supplies: 0xA619-0xA620 (u16_le)

Mined by running `ROUTE_LISBON_HARBOR_DEFAULT_BUY` against
`Harbor_Lisbon_Supply` and diffing RAM before/after:

| Field             | Address | Type   | Harbor pre-buy | Harbor post-buy |
|-------------------|---------|--------|----------------|-----------------|
| `supplies_food`   | 0xA619  | u16_le | 100            | 400             |
| `supplies_water`  | 0xA61B  | u16_le | 100            | 400             |
| `supplies_lumber` | 0xA61D  | u16_le | 0              | 0               |
| `supplies_shot`   | 0xA61F  | u16_le | 0              | 0               |

The HUD displays `raw // 10`, confirmed visually: pre-buy UI showed
`food=10, water=10, lumber=0, shot=0`; post-buy UI showed
`food=40, water=40, lumber=0, shot=0` ("We can sail for 20 days").

Cross-state variance observed on `0xA619` (food, raw value):
- `Start` = 200 (displayed ~20), initial João flagship
- `Harbor_Lisbon_Supply` = 100
- `Bar_Lisbon_Hire` = 100
- `Inn_Lisbon_Menu` = 100
- `Market_Seville_Buy` = 58
- `WorldMap_Near_Lisbon` = 16 (low after sailing)
- `Shipyard_Lisbon_NewShip` = 16

Food and water drift identically across all observed states, which is
consistent with UWNH's equal-consumption model. `supplies_shot` = 5 (raw) at
`Start` and 0 elsewhere. Lumber is 0 in every captured state.

### Other regions that move with supply purchases

Same diff run also flagged these, not yet confirmed as fields:

- `0xE215..0xE223` shifted several bytes (possibly an in-menu price preview
  or transaction log; values look like remaining capacities / running totals).
- `0x65F4` / `0x65F5` moved with `gold` (already covered by `gold` u16_be at
  `0x65F3`).

### Menu cursor position — candidates, not yet promoted

Diffing `Market_Seville_PriceList` against its `_Up`/`_Down`/`_Left`/`_Right`
variants surfaced:

- `0x0B5F`: PriceList=0, Up=8, Down=4, Left=2, Right=1 — looks like a
  D-pad input/direction byte, not a cursor-position byte.
- `0x0822`: Up/Down unchanged, Left/Right step from 1 to 4 — plausible
  column cursor.
- `0x081A`: Left/Right reset to 0, Up/Down unchanged at 16 — plausible
  row cursor or scroll offset.
- `0x082E`: Left/Right collapse to 1, Up/Down stay at 25 — another
  column/scroll candidate.

None are promoted yet: the same addresses mirror at `0x4xxx` (WRAM shadow
bank), they don't obey a clean "N options 0..N-1" integer pattern, and the
Market price list is a 2D grid where column/row need to be confirmed on
a simpler single-axis menu (Inn, Harbor) before the schema picks one as
`menu_cursor_pos`.

### menu_cursor_pos — PROMOTED (2026-04-14)

Confirmed via `transition_probe.py` on two independent menus:

**Market_Seville_PriceList** (5 rows, DOWN×5 wraps):
- `0xA237`: 0 → 1 → 2 → 3 → 4 → 0 (clean 0-based row index, wraps at item count)

**Lisbon_Dock_0600_SelectMenu** (Save/Load/Options/Port/End game, 5 items):
- `0xA237`: 0 → 1 → 2 → 3, after UP → 2. DOWN×3 then UP×1 = cursor 2 ✓

`0xA233` mirrors `0xA237` identically in both probes (4 bytes apart — likely
current/target animation pair). `0xA237` is the canonical read.

WRAM offset: 0xA237 (env.get_ram() index 0xE237 = WRAM + 0x4000).
Archive RAM access: `archive_ram[0xA237]` (archive is a raw WRAM dump starting at offset 0).

The earlier 2D-grid candidates (0x081A, 0x0822, 0x082E) in the `0x0xxx` region
did NOT track cursor cleanly. They appear to be render/animation state, not
cursor index. WRAM offset `0xA237` / env index `0xE237` is the correct address
and is now promoted to `uwnh_state.py`.
