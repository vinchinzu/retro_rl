# Donkey Kong Country (SNES, USA v1.0) — Token-First Route & Engine Dossier (W3-2 → Real Credits)

> **Target ROM:** `Donkey Kong Country (USA).sfc` (USA v1.0, SHA-1 `0fcee45d9af5d2f62995ed4b04d22146b906c86b`) `[emulator-verified]`  
> **Current Checkpoint:** `13_w3_1_vulture_culture` (40,888f cold power-on chain; standing on **3-2 Tree Top Town**, `level_id=0xA4`, 8 lives, both Kongs) `[emulator-verified]`  
> **Intervention Policy:** Clean Any% (No Major Glitches — built-in Warp Barrels and intended in-level shortcuts ONLY; v1.0 overworld Map Warp glitch is **excluded**).  
> **Tag Legend:** `[emulator-verified]` = confirmed in `stable-retro` / `fastcore` (`docs/ram_map.md`, `route_builder.py`); `[sourced]` = verified against community documentation (DKC Atlas, Super Mario Wiki, StrategyWiki, GameHacking.org, Yoshifanatic1 / DKC1Recomp disassemblies).

---

## 1. Shortest Clean Any% Route (World 3-2 → Real Credits)

### 1.1 Built-in Warp Barrels & Intended Shortcuts (Worlds 3–6)

In DKC SNES, **7 stages** contain built-in Warp Barrels (3 already passed in W2 + W3-1; **3 remain** in W3-2..W6). In-level Warp Barrels behave identically across USA v1.0 / v1.1 / v1.2 (later revisions only patched the v1.0/v1.1 **overworld Map Warp** glitch; GBC/GBA remakes removed several warps) `[sourced]`.

| Stage | Skip Type | Kong Req | Exact Trigger & Destination | Notes |
|---|---|---|---|---|
| **3-2 Tree Top Town** (`0xA4`) | Built-in Warp Barrel (`0x54`) `[emulator-verified]` | **Diddy** preferred (higher jump) | At start, jump onto flying Necky (`type=79`) at `(481, 168)` → bounce onto hidden tire (`type=31`) at `(480, 272)` → **fresh `B`-press on descent** (`py <= 292`) for super-bounce straight into off-screen Warp Barrel (`type=56`) at `(480, 448)` → warps through room `0x54` straight to near exit (clears in `544f` at `cam_x=10240`!) `[emulator-verified]`. | **Cleared & saved** as `14_w3_2_tree_top_town` (`849f` total, `1.73s` solve)! Note: Tree Top Town is an OW fork (`0x0040 == 0xA4` on clear) — press **`D`** on OW to move to 3-3 Forest Frenzy. |
| **4-1 Snow Barrel Blast** (`0x24`) | Intended Off-Cliff Shortcut `[sourced]` | Either | Play normally past letter `N` into the rapid barrel-cannon sequence; at the **3rd barrel** (hanging noticeably lower than its neighbors), **drop straight down / fire downward** instead of chaining forward → lands on hidden lower cannon path bypassing the blizzard Zinger gauntlet straight to near the exit `[sourced]`. | Not a Warp Room transition; stays in `0x24` and skips the hardest ~40% of the stage. |
| **4-2 Slipslide Ride** (`0x6D`) | Built-in Warp Barrel `[sourced]` | **Donkey Kong ONLY** (taller hitbox; Diddy cannot reach!) | Climb the first teal (upward) rope to the upper-left ledge/alcove near the first Bonus Room entrance; jump straight up as **DK** into the hidden blue-tinted Warp Barrel tucked in the crystal ceiling → warps past letter `N` near exit `[sourced]`. | **Massive saver:** skips almost the entire vertical ice-rope cavern! Ensure DK is active (`0x056F == 1`) before jumping. |
| **5-2 Trick Track Trek** (`0x2F`) | Built-in Warp Barrel `[sourced]` | **Diddy** preferred (faster roll-jump) | At the very start platform edge (before boarding the first track platform), execute a **full-speed cartwheel/roll-jump** holding right (`R+Y` → `R+Y+B` off the edge) into the off-screen Warp Barrel high to the right → warps directly to the arrow sign near the exit `[sourced]`. | **Huge saver:** skips the entire autoscrolling track-platform stage in ~3 seconds! |

> **No Warp Barrels in World 6 or Oil Drum Alley:** Oil Drum Alley (`0x40`) and all World 6 stages must be played normally (no built-in Warp Barrels exist in W6) `[sourced]`.

---

### 1.2 Exact Ordered Stage List, Overworld Nodes & Control Strategy (27 Segments)

Level IDs (`0x003E`) are `[sourced]` from the DKC Atlas PAR table (validated against verified W1–W3-2 IDs `0x16, 0x0C, 0x01, 0xBF, 0x17, 0xE0, 0xD9, 0x2E, 0x07, 0x31, 0x42, 0xE1, 0xA5, 0xA4`) `[emulator-verified]`/`[sourced]`. Overworld support cabins (**Funky / Candy / Cranky**) are listed inline because auto-walk stops on them and requires `ow_dirs` stepping `[emulator-verified]`.

#### World 3 — Vine Valley (Remaining: 5 stages + Boss)
*(Overworld node order `[sourced]`: 3-1 Vulture Culture → Funky → **3-2 Tree Top Town** → Candy → 3-3 Forest Frenzy → 3-4 Temple Tempest → 3-5 Orang-utan Gang → 3-6 Clam City → Cranky → 3-B Bumble B. Rumble)*

| # | Segment | `0x003E` | OW Cabin Between | Mechanics & Primary Hazards | Archetype & Search Need |
|---|---|---|---|---|---|
| 14 | `14_w3_2_tree_top_town` | `0xA4` `[emulator-verified]` | *(standing here)* | Treetop platforms + static/moving Barrel Cannons over pits; built-in Warp Barrel at start `[sourced]`. | `BarrelCannonTimer` (or start Warp micro-script / finish 2 cannons from `cam_x=8850`) |
| 15 | `15_w3_3_forest_frenzy` | `0xD0` `[sourced]` | Candy's Save Point before 3-3 | Moving hanging ropes across forest canopy + Neckys + Zinger walls + Kritters `[sourced]`. | `HorizontalRunner` + rope-grab timing (`micro-search` on rope-to-rope Zinger weaves) |
| 16 | `16_w3_4_temple_tempest` | `0x43` `[sourced]` | — | Rolling Gnawty millstones chasing horizontally through temple; pits, Zingers, Expresso optional `[sourced]`. | `HorizontalRunner` (pure reactive high-speed run/roll-jump outruns millstones) |
| 17 | `17_w3_5_orang_utan_gang` | `0x0D` `[sourced]` | — | Jungle treetops, barrel-throwing Manky Kongs, Kritters, Zingers, Expresso optional `[sourced]`. | `HorizontalRunner` (pure reactive; jump/roll under Manky barrels) |
| 18 | `18_w3_6_clam_city` | `0xDE` `[sourced]` | — | Underwater corridors; Clambos firing pearl bursts at fixed intervals + Bitesize fish `[sourced]`. | `UnderwaterSwimmer` (waypoint corridor tracker + pearl avoidance) |
| 19 | `19_w3_boss_queen_b` | `0xE5` `[sourced]` | Cranky's Cabin before Boss | **Boss Queen B. (Bumble B. Rumble):** 5 barrel hits; turns red & invulnerable zooming in waves `[sourced]`. | `BossFSM` (pure reactive) |

#### World 4 — Gorilla Glacier (6 stages + Boss)
*(Enter World 4 from DK Island map `enter_world_map=True`. Overworld order `[sourced]`: 4-1 Snow Barrel Blast → 4-2 Slipslide Ride → Cranky → 4-3 Ice Age Alley → Candy → 4-4 Croctopus Chase → Funky → 4-5 Torchlight Trouble → 4-6 Rope Bridge Rumble → 4-B Really Gnawty Rampage)*

| # | Segment | `0x003E` | OW Cabin Between | Mechanics & Primary Hazards | Archetype & Search Need |
|---|---|---|---|---|---|
| 20 | `20_w4_1_snow_barrel_blast` | `0x24` `[sourced]` | *(World 4 entry)* | Slippery snow slopes + rotating/moving Barrel Cannons + Zingers; **off-cliff drop shortcut at 3rd low barrel after `N`** `[sourced]`. | `HorizontalRunner` + `BarrelCannonTimer` (hard-code drop at shortcut barrel!) |
| 21 | `21_w4_2_slipslide_ride` | `0x6D` `[sourced]` | — | Ice cavern with auto-up (teal) & auto-down (purple) ropes; **built-in DK Warp Barrel at upper-left start** `[sourced]`. | `MicroScript` (switch to DK → climb 1st rope → ceiling warp → walk to exit) |
| 22 | `22_w4_3_ice_age_alley` | `0xA7` `[sourced]` | Cranky's Cabin before 4-3 | Blizzard snow slopes, ropes, Manky Kongs throwing barrels downhill, Klaptraps `[sourced]`. | `HorizontalRunner` (low-friction momentum control + short micro-search on rope gaps) |
| 23 | `23_w4_4_croctopus_chase` | `0x3E` `[sourced]` | Candy's Save Point before 4-4 | Underwater winding tunnel chased by invulnerable **Croctopi** + Squidges `[sourced]`. | `UnderwaterSwimmer` (speed-priority waypoint runner; never stall behind Croctopus) |
| 24 | `24_w4_5_torchlight_trouble` | `0x14` `[sourced]` | Funky's Flights before 4-5 | Dark cave with Squawks flashlight (blindness is visual only — WRAM coords & entities unaffected!) `[sourced]`. | `HorizontalRunner` (RAM-driven; darkness is zero penalty!) |
| 25 | `25_w4_6_rope_bridge_rumble` | `0xCE` `[sourced]` | — | Suspended rope bridges, bouncy tires across wide gaps, Zinger walls, Armys, Winky optional `[sourced]`. | `HorizontalRunner` + `micro-search` on bouncy-tire/Zinger gaps |
| 26 | `26_w4_boss_really_gnawty` | `0xE2` `[sourced]` | — | **Boss Really Gnawty:** 5 stomps; faster/higher hops + escalating vertical bounce series after each hit `[sourced]`. | `BossFSM` (pure reactive — mirrors Very Gnawty `0xE0`) |

#### World 5 — Kremkroc Industries, Inc. (6 stages + Boss)
*(Enter World 5 from DK Island map. Overworld order `[sourced]`: 5-1 Oil Drum Alley → Candy → 5-2 Trick Track Trek → Funky → 5-3 Elevator Antics → Cranky → 5-4 Poison Pond → 5-5 Mine Cart Madness → 5-6 Blackout Basement → 5-B Boss Dumb Drum)*

| # | Segment | `0x003E` | OW Cabin Between | Mechanics & Primary Hazards | Archetype & Search Need |
|---|---|---|---|---|---|
| 27 | `27_w5_1_oil_drum_alley` | `0x40` `[sourced]` | *(World 5 entry)* | Factory floor, periodic flaming oil drums, Manky Kongs, Kritters, Rambi optional `[sourced]`. | `HorizontalRunner` (pure reactive; jump over fire drums/enemies) |
| 28 | `28_w5_2_trick_track_trek` | `0x2F` `[sourced]` | Candy's Save Point before 5-2 | Autoscrolling track platform; **built-in Warp Barrel via start roll-jump right** `[sourced]`. | `MicroScript` (start roll-jump warp → walk to exit!) |
| 29 | `29_w5_3_elevator_antics` | `0x18` `[sourced]` | Funky's Flights before 5-3 | Vertical cave shafts with moving elevators + hanging ropes + Zingers + Manky Kongs `[sourced]`. | `PlatformCartRhythm` + `micro-search` (multi-leg `cam_x`/`cam_y` waypoints) |
| 30 | `30_w5_4_poison_pond` | `0x22` `[sourced]` | Cranky's Cabin before 5-4 | Toxic underwater corridors filled with moving **Mincers** (sawblades) + Enguarde optional `[sourced]`. | `UnderwaterSwimmer` (waypoint runner + Mincer hitbox margin) |
| 31 | `31_w5_5_mine_cart_madness` | `0x27` `[sourced]` | — | High-speed cart-to-cart jumping over gaps + Neckys + broken rails (`pit_y=0` required!) `[sourced]`. | `PlatformCartRhythm` (pure jump-timing reactive + micro-search on cart swaps) |
| 32 | `32_w5_6_blackout_basement` | `0x41` `[sourced]` | — | Factory with periodic blackout flashes + dropping/moving platforms + Slippas/Kritters `[sourced]`. | `HorizontalRunner` (RAM-driven; blackouts have zero effect on WRAM!) |
| 33 | `33_w5_boss_dumb_drum` | `0xE3` `[sourced]` | — | **Boss Dumb Drum:** Survive slams & clear 5 enemy waves (Kritters → Slippas → Klaptraps → Klumps → Armies); auto-explodes on SNES `[sourced]`. | `BossFSM` (pure reactive minion clearer + slam dodger) |

#### World 6 — Chimp Caverns (5 stages + Boss)
*(Enter World 6 from DK Island map. Overworld order `[sourced]`: 6-1 Tanked Up Trouble → 6-2 Manic Mincers → Funky → 6-3 Misty Mine → Cranky → 6-4 Loopy Lights → Candy → 6-5 Platform Perils → 6-B Necky's Revenge)*

| # | Segment | `0x003E` | OW Cabin Between | Mechanics & Primary Hazards | Archetype & Search Need |
|---|---|---|---|---|---|
| 34 | `34_w6_1_tanked_up_trouble` | `0x30` `[sourced]` | *(World 6 entry)* | Fuel-powered moving track platform; MUST touch floating Fuel Barrels along track to keep platform powered `[sourced]`. | `PlatformCartRhythm` (ride platform, short hop for fuel/enemies, never fall off) |
| 35 | `35_w6_2_manic_mincers` | `0x12` `[sourced]` | — | Cave packed with stationary/patrolling/orbiting Mincers + Rambi early `[sourced]`. | `HorizontalRunner` (entity-aware mincer avoidance + surgical micro-search) |
| 36 | `36_w6_3_misty_mine` | `0x0A` `[sourced]` | Funky's Flights before 6-3 | Foggy cave + infinite enemy-spawning oil drums (Gnawtys/Kritters/Slippas) + long rope climbs `[sourced]`. | `HorizontalRunner` (fog is visual only; fast pace clears oil drums cleanly) |
| 37 | `37_w6_4_loopy_lights` | `0x36` `[sourced]` | Cranky's Cabin before 6-4 | Dark cave with On/Off light barrels (completely optional for RAM agent!) + Zingers/pits `[sourced]`. | `HorizontalRunner` (skip detours for light barrels; pure RAM navigation) |
| 38 | `38_w6_5_platform_perils` | `0x2B` `[sourced]` | Candy's Save Point before 6-5 | Rapid sequence of tiny falling/moving track platforms over abyss + Krushas/Klumps/Zingers `[sourced]`. | `PlatformCartRhythm` + surgical micro-search on platform transfers |
| 39 | `39_w6_boss_master_necky_snr` | `0xE4` `[sourced]` | — | **Boss Master Necky Snr. (Necky's Revenge):** 5 head stomps via center tire; spits 1→5 coconuts per volley `[sourced]`. | `BossFSM` (pure reactive — mirrors Master Necky `0xE1`) |

#### Final Boss — Gang-Plank Galleon → Real Credits (1 Segment)

| # | Segment | `0x003E` | OW Cabin Between | Mechanics & Primary Hazards | Archetype & Search Need |
|---|---|---|---|---|---|
| 40 | `40_w7_boss_king_k_rool` | `0x68` `[sourced]` | *(DK Island → Galleon)* | **King K. Rool:** 9 total stomps (`3 + 3 + 3`) across Crown/Dash, Cannonball Rain, **Fake Kredits**, and Leap/Hop Phase 3 → Banana Hoard cutscene → **Real Credits** `[sourced]`. | `BossFSM` (pure reactive 4-state FSM including Fake Kredits survival!) |

---

## 2. Comprehensive WRAM Map (Bank `$7E` / `$7F`)

All offsets below are SNES WRAM bank `$7E` offsets unless explicitly marked `$7F`. In DKC, **Y increases upward** (`ground ≈ 175`, `jump peak ≈ 265`; falling off bottom wraps `u16` past `0` to `> 60000`) `[emulator-verified]`.

### 2.1 Core Game, Stage, Transition & Overworld Flags

| Offset | Size | Name | Status | Meaning |
|---|---|---|---|---|
| `0x0032` | u8 | `stage_props` | `[emulator-verified]` | Stage environment type (`0x00` jungle, `0x02` cave, `0x03` underwater, `0x05` minecart, `0x0C` boss arena) |
| `0x003E` | u8 | `level_id` | `[emulator-verified]` | Active stage ID in gameplay; highlighted node ID on World/Island maps (see §1.2 for full hex table) |
| `0x0040` | u8 | `exit_target` | `[emulator-verified]` | `0x00` during play; set to destination room/node on level exit, warp room (`0xCC`, `0xCD`), bonus, or death |
| `0x0046` | u16 | `timer_frames` | `[emulator-verified]` | In-game frame counter (+1/frame) |
| `0x0048` | u16 | `timer_minutes` | `[emulator-verified]` | In-game minute counter |
| `0x00B2` | u16 | `tile_x` | `[emulator-verified]` | Tilemap horizontal scroll coordinate (matches object X space) |
| `0x00BE` | u16 | `cam_x` | `[emulator-verified]` | 0-based level-relative camera X (monotonic L→R in horizontal stages; `0` on OW) |
| `0x00C0` | u16 | `cam_y` | `[emulator-verified]` | Level-relative camera Y (decreases as Kong climbs/swims higher in vertical/underwater maps) |
| `0x051A` | u8 | `brightness` | `[emulator-verified]` | Screen brightness (`0x0F` = full bright, `0x00` = black fadeout/transition) |
| `0x0521` | u8 | `exit_meta` | `[emulator-verified]` | Mirrors exit/transition metadata during fadeout |
| `0x0527` | u8 | `stage_cleared` | `[emulator-verified]` | `0x00` in live play / bonus / warp rooms; flips to `0x01` on genuine stage clear to OW. **Exact clear predicate:** `ram[0x0527] != 0 and ram[0x0579] != 2 and ram[0x0575] >= start_lives` |
| `0x0563` | u8 | `ow_node` | `[emulator-verified]` | Overworld map node tracking |
| `0x056F` | u8 | `active_kong` | `[emulator-verified]` | Active lead Kong (`1` = Donkey Kong, `2` = Diddy Kong) |
| `0x0575` | u8 | `lives` | `[emulator-verified]` | Extra lives count |
| `0x0579` | u8 | `partner` | `[emulator-verified]` | Kong/partner/death/vehicle status (`0` = solo, `1` = both Kongs, `2` = dying/death return, `8`/`9` = barrel/vehicle flags) |
| `0x057B` | u8 | `bananas` | `[emulator-verified]` | Banana counter (`0..99`) |
| `0x13F3` | u8 | `bonus_timer` | `[emulator-verified]` | Bonus-stage / auxiliary timer |

### 2.2 Entity / Sprite Table (Structure-of-Arrays in `$7E`)

DKC stores active actors in **parallel 16-bit word arrays** (stride **2 bytes per slot**, up to ~24–26 active slots `i = 0..23+`). In normal stages, **slot `1` = Donkey Kong**, **slot `2` = Diddy Kong**, and **slots `3..23` = enemies, bosses, barrels, tires, platforms, projectiles, and animal buddies** `[emulator-verified]`/`[sourced]`.

| Base Addr | Formula | Size | Field | Status | Verified / Sourced Details |
|---|---|---|---|---|---|
| `0x0B19` | `0x0B19 + 2*i` | u16 | `obj_x[i]` | `[emulator-verified]` | World X position (`0x0B1B` = DK, `0x0B1D` = Diddy; Very Gnawty = `0x0B21` slot 4; Master Necky = `0x0B23` slot 5) |
| `0x0BC1` | `0x0BC1 + 2*i` | u16 | `obj_y[i]` | `[emulator-verified]` | World Y position (`0x0BC3` = DK, `0x0BC5` = Diddy; Y increases upward) |
| `0x0D45` | `0x0D45 + 2*i` | u16 | `obj_type[i]` | `[emulator-verified]` | Object/Sprite type ID (`0x0000` = empty slot, `0x0001` = DK, `0x0002` = Diddy) |
| `0x0E89` | `0x0E89 + 2*i` | s16 | `obj_vx[i]` | `[emulator-verified]` | Horizontal velocity in **signed 8.8 fixed-point px/f** (`0x0E8B` = DK, `0x0E8D` = Diddy; positive = right; idle `0`, walk `~+495`, Diddy run `+864` = `3.375 px/f`, DK run `+768` = `3.0 px/f`) |
| `0x0EF1` | `0x0EF1 + 2*i` | s16 | `obj_vy[i]` | `[emulator-verified]` | Vertical velocity in **signed 8.8 fixed-point px/f** (`0x0EF3` = DK, `0x0EF5` = Diddy; positive = upward; **grounded resting snap = `-768` (`0xFD00`, `-3.0 px/f`)**, jump launch = `+2048` (`0x0800`, `+8.0 px/f`); matches Moon Jump PAR `7E0EF360`/`7E0EF560`) |
| `0x10D1` | `0x10D1 + 2*i` | u8/u16 | `obj_act[i]` | `[emulator-verified]` | Action / physics state (`0x10D3` = DK, `0x10D5` = Diddy). Verified values: `0x10` = hurt/dying, `0x60` = swimming; **Diddy:** `0x69` idle, `0x6B` walk, `0x80` cartwheel/roll, `0x82` run, `0x6D` airborne/jump-land; **DK:** `0x02` run, `0x4F` tag-in. Also tracks barrel-cannon/rope/carry states `[sourced]`. |
| `0x1501` | `0x1501 + 2*i` | u8/u16 | `obj_hp_var[i]` | `[emulator-verified]` | Per-slot general counter / **Boss HP**! Verified: Very Gnawty HP = `0x1503` (starts `5`), Master Necky HP = `0x1501` (starts `5`). Likely holds HP/wave counter for Queen B., Really Gnawty, Dumb Drum, Master Necky Snr., and King K. Rool in `0x1501..0x1525` `[sourced]` — probe dynamically by boss slot! |
| `0x16D3` | `0x16D3 + 2*i` | u8 | `obj_inv[i]` | `[emulator-verified]` | Post-hit invulnerability / ghost timer (`0x16D5` = DK, `0x16D7` = Diddy; confirmed by DKC Atlas Ghost Mode `7E16D502` / `7E16D702`). Non-zero = flashing/invincible. |

> **Active Kong Physics Helpers (Derived Without Extra RAM Dependencies):**
> - **Grounded vs Airborne `[emulator-verified]`:** Grounded resting state has **`s16(obj_vy) == -768` (`0xFD00`)** for BOTH DK and Diddy (gravity snap-to-floor constant); airborne ascent has `vy > 0` (launch `+2048`) and free-fall has `vy != -768` (or `dy < -1`).
> - **In Barrel Cannon `[emulator-verified]`:** `partner` (`0x0579`) bit `0x08` (`partner == 8/9`) is set BOTH inside the barrel AND **during cannon flight** (`act == 0x7F` for Diddy). Distinguish stationary-in-barrel (`abs(vx) < 64 and abs(vy) < 64` near `type=56`) from mid-air cannon flight (steer right with `R+Y`!).
> - **W3-2 Tree Top Town Warp Stack `[emulator-verified]`:** At `x=480`: flying Necky (`type=79`) at `(481, 168)`, hidden bounce tire (`type=31`) directly above at `(480, 272)`, off-screen Warp Barrel (`type=56`) directly above at `(480, 448)` → Warp Room **`0x54`** (84). Fresh `B` press on tire descent is required for super-bounce height (`py=458`).
> - **Roll-Jump ("Coyote Time"):** Pressing `Y` while running initiates roll/cartwheel; rolling off a ledge preserves jump eligibility mid-air for a generous window (`B` triggers high horizontal-momentum jump) `[sourced]`. Diddy's roll-jump is faster and wider than DK's `[sourced]`.
> - **Hitboxes:** Stored in ROM bounding-box offset tables indexed by animation frame rather than static WRAM arrays `[sourced]`. For reactive avoidance, approximate enemy boxes from `(obj_x[i], obj_y[i])` with safe margins (±24px X, ±24px Y for standard enemies; ±36px for Zingers/Mincers/Bosses).

### 2.3 Level / Tilemap / Terrain Collision in WRAM (`$7F`)

- **Architecture `[sourced]`:** DKC does **not** maintain a flat 1D/2D terrain heightmap in WRAM. Levels are LZ-compressed in ROM as columns of **32×32 pixel metatiles** (typically 16 metatiles high) and streamed/decompressed on the fly into a live column buffer in **bank `$7F`** (2 bytes per metatile: tile ID + flip/layer attributes) `[sourced]`.
- **Collision `[sourced]`:** Every metatile ID indexes a ROM property header (solid, one-way platform, slope type, rope, hazard) and a small ROM slope-height lookup table.
- **Implication for Token-First Control:** Writing a full ROM+`$7F` metatile+slope decoder is unnecessary overhead. Instead, reactive controllers should combine **WRAM entity arrays (`obj_x/y/vx/vy/type/act`)** + **short 15–40f forward-sim micro-probes** whenever `px` stalls, `vy` drops unexpectedly (pit detection), or a cannon/platform/rope transfer occurs.

### 2.4 Boss HP, Phase & Credits Detection (`0x003E`, `0x1501..0x1525`, `0x0527`)

| Boss / Sequence | `0x003E` | Expected HP / Progress Counter | Status | Ending / Clear Trigger |
|---|---|---|---|---|
| **Queen B.** (W3) | `0xE5` | `5 → 0` in `0x1501..0x1525` (boss slot); invulnerable red state tracked in boss `obj_act[b]` / palette state | `[sourced]` | Giant Banana spawns → touch banana → `0x0527 == 1` |
| **Really Gnawty** (W4) | `0xE2` | `5 → 0` in `0x1501..0x1525` (likely `0x1503`, mirroring Very Gnawty `0xE0`) | `[sourced]` | Giant Banana spawns → touch banana → `0x0527 == 1` |
| **Dumb Drum** (W5) | `0xE3` | Wave counter (`0..5` or `5..0`) in `0x1501..0x1525` + count of active non-Kong, non-boss enemy slots (`obj_type != 0`) | `[sourced]` | Self-destructs after 5th wave (Armies) → Giant Banana → `0x0527 == 1` |
| **Master Necky Snr.** (W6) | `0xE4` | `5 → 0` in `0x1501..0x1525` (likely `0x1501`, mirroring Master Necky `0xE1`) | `[sourced]` | Giant Banana spawns → touch banana → `0x0527 == 1` |
| **King K. Rool** (W7) | `0x68` | `9` total stomps (`3` Phase 1 + `3` Phase 2 → Fake Kredits → `3` Phase 3) tracked in `0x1501..0x1525` / boss phase byte | `[sourced]` | **Fake Kredits vs Real Credits:** see below! |

#### Distinguishing **Fake Kredits** vs **Real Credits** `[sourced]`
- **During Fake Kredits:** After Hit 6, K. Rool collapses on the deck and humorous Kremling credits ("Koding… Klap Trap", "Kommander… King K. Rool") scroll **directly over the live Gang-Plank Galleon arena (`level_id == 0x68`, `stage_cleared == 0`)** for ~30–45 seconds while the Kongs remain live on deck. K. Rool's sprite remains loaded and springs back up right after `"The End?"`! **Never terminate on text/darkening while `level_id == 0x68` and K. Rool has taken < 9 hits.**
- **During Real Ending & Real Credits:** After Hit 9 (3rd hit of Phase 3), K. Rool collapses permanently, the screen fades (`brightness == 0x00`), the game exits `0x68` into the **Banana Hoard / Cranky Treehouse cutscene** and then rolls the **Real Credits** (actual Rare/Nintendo staff → `"The End"`). Verify exact `0x003E` / `0x0527` / `0x051A` signature upon first clear and confirm with visual screenshot capture!

---

## 3. Boss State Machines & Reactive Combat Strategies

All 5 remaining bosses run in small single-screen flat arenas with deterministic patterns. They are ideal for pure RAM-driven reactive FSMs (0 blind beam search!).

### 3.1 Queen B. — *Bumble B. Rumble* (`0xE5`, W3 Boss) `[sourced]`
- **Hits Required:** 5 Vine Barrel hits. **Kong Tip:** Prefer **DK** (holds barrel overhead — jumping beneath Queen B. tags her easily) or Diddy (holds barrel in front — throw with release of `Y` while facing her).
- **Arena:** Flat floor; Vine Barrel spawns on the floor (respawns after each hit).
- **Reactive FSM:**
  1. `GRAB_BARREL`: If not holding barrel (`obj_act` != carrying), run to barrel slot `(bx_bar, by_bar)` holding `Y` to pick it up.
  2. `DODGE_RED`: When Queen B. is **red/invulnerable** (immediately after a hit, zooming fast in a wavy sine pattern across the screen), track her `(qx, qy)` and stay on the opposite side (`x < qx - 60` or `x > qx + 60`) or duck (`D`) underneath high sweeps. **Never throw while red!**
  3. `STRIKE_YELLOW`: Once she returns to **yellow/vulnerable** (slower dip/patrol), position under/beside her (`|px - qx| < 48`) and release `Y` (or jump up with DK holding barrel overhead) when `qy` dips within strike range.
  4. `COLLECT_BANANA`: When `hp == 0`, walk to center Giant Banana until `stage_cleared != 0`.

### 3.2 Really Gnawty — *Really Gnawty Rampage* (`0xE2`, W4 Boss) `[sourced]`
- **Hits Required:** 5 head stomps.
- **Pattern:** Escalated Very Gnawty (`0xE0`). Bounces across the arena; after hit `k` (`k=1..4`), chuckles and performs **`k` rapid high vertical jumps** (invulnerable/dangerous to stomp) before resuming normal lateral hops.
- **Reactive FSM:**
  1. `DODGE_HIGH_JUMPS`: Track boss `(gx, gy, gvy)`. When boss `gy > 220` (high leap), run **underneath** him toward the opposite half of the arena (`target_x = 64` if `gx > 128` else `192`).
  2. `STOMP_WINDOW`: When boss lands/hops low (`gy < 200`, vulnerable state), jump (`B`) timed to arrive above his head (`py > gy + 24`, `|px - gx| < 24`) on the descent. Bounce away (`L` or `R` away from boss) immediately upon stomp to avoid his retaliation jump.
  3. `COLLECT_BANANA`: When `hp == 0`, walk to Giant Banana.

### 3.3 Boss Dumb Drum — *Boss Dumb Drum* (`0xE3`, W5 Boss) `[sourced]`
- **Goal (SNES):** **Do NOT try to attack Dumb Drum** (no TNT barrels on SNES — GBA only!). Dodge its slams and kill **5 waves of 2 enemies** in strict order:
  1. **2× Kritters** (stomp or roll)
  2. **2× Slippas** (stomp or roll)
  3. **2× Klaptraps** (stomp ONLY — rolling into Klaptrap hurts you!)
  4. **2× Klumps** (**DK stomp**, or **roll/cartwheel** as either Kong — Diddy stomp bounces off harmlessly!)
  5. **2× Armies** (stomp when uncurled; avoid while curled/rolling into a spiked ball!)
- **Escalation:** Between wave `w` and `w+1`, Dumb Drum performs `w` consecutive hovering-lock-on slams onto the Kong's X coordinate.
- **Reactive FSM:**
  1. `DODGE_SLAM`: Track Dumb Drum `(dx, dy)`. Whenever Dumb Drum hovers overhead (`|px - dx| < 52`) or descends (`dvy < 0`), sprint away (`R+Y` or `L+Y`) to the open side of the arena (`x ≈ 40` or `x ≈ 216`).
  2. `CLEAR_MINIONS`: Scan sprite slots for active minions `(mx, my, mtype)`.
     - Waves 1–3 (Kritters, Slippas, Klaptraps): Jump (`B`) onto minion's head (`py > my + 16`, `|px - mx| < 20`). Never roll into Klaptraps!
     - Wave 4 (Klumps): If DK is active, jump-stomp; if Diddy, **cartwheel (`Y` while running)** into them (or switch to DK via `SELECT`!).
     - Wave 5 (Armies): Wait until Army stops rolling/uncurls (check `m_vx` near 0 / `m_act` uncurled), then jump-stomp.
  3. `SELF_DESTRUCT`: After wave 5 clears, stay clear of center while Dumb Drum slams and explodes → collect Giant Banana.

### 3.4 Master Necky Snr. — *Necky's Revenge* (`0xE4`, W6 Boss) `[sourced]`
- **Hits Required:** 5 head stomps (identical arena to W2 Master Necky `0xE1`, with center bouncy tire).
- **Pattern:** Appears at upper-left or upper-right, spits a volley of **`1 + hits_taken` fast coconuts** (`1, 2, 3, 4, 5` coconuts), then pauses briefly before retreating. Head rises slightly higher in later hits, requiring the center tire for height.
- **Reactive FSM:**
  1. `DODGE_VOLLEY`: Stay near center-opposite side (`x ≈ 128` away from Necky's side). Track all coconut projectile slots `(cx, cy)`; jump or step sideways when any coconut has `|cx - px| < 36` and `cy < py + 32`.
  2. `TIRE_STOMP`: Immediately after the final coconut in the volley passes (or during the gap while Necky's head is exposed), bounce off the center tire (`tire_x ≈ 384` or probe tire slot X) holding toward Necky (`L` or `R`) + `B` (high bounce) to land squarely on his beak/head.
  3. `COLLECT_BANANA`: When `hp == 0`, walk to Giant Banana.

### 3.5 King K. Rool — *Gang-Plank Galleon* (`0x68`, Final Boss) `[sourced]`
- **Hits Required:** **9 total head stomps** (`3` Phase 1 + `3` Phase 2 → Fake Kredits → `3` Phase 3).
- **Core Rule:** K. Rool can **ONLY** be stomped when his **crown is OFF his head** (i.e., while his crown projectile is airborne or returning). Touching his crowned head or body deals damage!
- **Reactive 4-State FSM:**
  1. **Phase 1 — Crown Toss & Dash (Hits 0→2):**
     - Stand ~100px away from K. Rool (`kx`).
     - When Crown projectile slot appears flying toward Kong (`|cx - px| < 48`), **jump cleanly over the crown** (`B`) and continue moving toward K. Rool while he is bare-headed → land on his head (`|px - kx| < 24`, `py > ky + 32`), then immediately steer away to the opposite side as he sprints across the deck (increasing speed each hit).
  2. **Phase 2 — Cannonball Rain (Hits 3→5):**
     - K. Rool leaps across deck and shakes the ship, dropping waves of cannonballs from the top of the screen (density/speed escalates from Hit 3 → Hit 5).
     - Track every active cannonball slot `(bx, by, bvy)`: pick the safest open X lane (`max_x min_ball |x - bx|` for all balls with `by > py - 16`) and move into it (`L+Y` / `R+Y`) — do NOT jump blindly into falling balls.
     - Once cannonball rain ceases, K. Rool throws his crown → execute exact same Crown-Jump + Bare-Head Stomp as Phase 1!
  3. **Fake Kredits Survival (After Hit 6):**
     - K. Rool collapses; `"KREDITS"` rolls for ~30–45s while still in `level_id == 0x68`.
     - Hold position at the **far left or far right edge** (away from K. Rool's collapsed X) and monitor K. Rool's `obj_act` / `obj_vy` for wake-up! Do **NOT** declare victory yet.
  4. **Phase 3 — Frenzied Hops & Crown (Hits 6→8):**
     - K. Rool wakes up and performs **3 erratic leaps across the deck** (varying high/low arcs).
     - When `ky > 210` (high leap), run **underneath** him (`L+Y`/`R+Y`); when he performs low hops, keep horizontal spacing (`|px - kx| > 70`) or jump over him cleanly if cornered.
     - After the 3 leaps, he throws his crown → Crown-Jump + Bare-Head Stomp! Repeat 3 times (`Hit 9` = permanent KO → wait through Banana Hoard cutscene into **Real Credits**).

---

## 4. Reactive Controller Design Blueprint (Worlds 3–6 + K. Rool)

Instead of 25+ bespoke beam searches in `solve_stages.py`, collapse all 27 remaining segments into **5 compact reusable archetypes** (~100–150 LOC each) backed by a shared **surgical micro-search fallback** (short 20–40f local lookahead triggered *only* if reactive progress stalls for >45 frames or hits a lethal pit/enemy):

| Archetype | Owned Segments (Count) | Core Reactive Policy (Reads WRAM Every Frame) | When to Invoke Micro-Search |
|---|---|---|---|
| **1. `HorizontalRunner`** | 3-3, 3-4, 3-5, 4-3, 4-5, 4-6, 5-1, 5-6, 6-2, 6-3, 6-4 **(11 stages)** | Default `R+Y` sprint; auto-jump (`R+Y+B`) when: (a) hostile entity ahead within `dx ∈ [12, 56]` & `|dy| < 36` (roll-kill Kritters/Klumps/Gnawtys, jump-clear Zingers/Mincers/Klaptraps/barrels/oil flames), or (b) `vy < -2` unexpectedly (edge coyote roll-jump!). Darkness/fog (4-5, 5-6, 6-3, 6-4) ignored naturally. | Only on stalled `px` (>40f) or lethal Zinger/Mincer/tire/rope gauntlet (25f local beam width=12). |
| **2. `BarrelCannonTimer` + `WarpMicroScript`** | 3-2 (warp or final 2 barrels), 4-1 (Snow Barrel Blast + drop skip), 4-2 (DK warp), 5-2 (roll-jump warp) **(4 stages)** | Detects in-barrel state (`obj_act` / `partner & 8`); waits until target barrel/ledge alignment or fires immediately on auto-aim; executes exact warp pre-script on 4-2 & 5-2, and downward drop at 4-1 shortcut barrel. | 20f micro-search for rotating-cannon phase alignment in 4-1 or 3-2 final pair. |
| **3. `PlatformCartRhythm`** | 5-3 (Elevator Antics), 5-5 (Mine Cart Madness), 6-1 (Tanked Up Trouble), 6-5 (Platform Perils) **(4 stages)** | Tracks platform/cart entity slot nearest Kong (`plat_x, plat_y`): stays centered on moving platform (`L`/`R` tracking `plat_x`), short-hops over enemies & grabs Fuel Barrels in 6-1 (`fuel_x`), and triggers jumps on rail-end / approaching gap in 5-5 (`pit_y=0`). | 30f micro-search on cart-to-cart transfers (5-5), elevator/rope switches (5-3), and falling-platform leaps (6-5). |
| **4. `UnderwaterSwimmer`** | 3-6 (Clam City), 4-4 (Croctopus Chase), 5-4 (Poison Pond) **(3 stages)** | Waypoint corridor follower `(wx, wy)`: pulses `B` (`R+B`/`L+B`) when `py < wy - 8` (remember: `B` ALWAYS swims up `[emulator-verified]`), holds pure `D`/`R+D`/`L+D` (no `B`) to sink fast when `py > wy + 8`. Applies repulsive vector away from Clambo pearls (3-6), Mincers (5-4), and never backtracks into Croctopus (4-4). | 30f micro-search only through tight Mincer pinch points in 5-4. |
| **5. `BossFSM`** | 3-B Queen B., 4-B Really Gnawty, 5-B Dumb Drum, 6-B Master Necky Snr., W7 King K. Rool **(5 bosses)** | Pure deterministic RAM state machines (§3.1–§3.5) reading Kong `(px, py, act, active_kong)`, boss `(bx, by, bvy, bact, hp)`, and projectile/minion slots `(obj_x, obj_y, obj_type)`. Zero blind beam search needed! | Optional 15f recovery probe if unexpected damage occurs. |

> **Shared Overworld Navigator:** One 40-LOC helper reads `0x003E` (`level_id`) and steps past intermediate Cranky/Funky/Candy cabins using the verified node sequence in §1.2 (`enter_world_map=True` after each World Boss).

---

## 5. Single-Trace Verification Checklist (<10s Before Writing Code)

Before coding the reactive archetypes, run **one <10-second fastcore probe script** starting from `13_w3_1_vulture_culture` (and quick entry probes as each new world/boss is reached) to promote these **8 `[sourced]` facts** to `[emulator-verified]`:

1. **Velocity Arrays (`0x0E89+2*i`, `0x0EF1+2*i`):** ✅ `[emulator-verified]` on 3-2 Tree Top Town (`0xA4`): `s16` 8.8 fixed-point (`vx`: Diddy run `+864`, DK run `+768`; `vy`: grounded `-768 / 0xFD00`, jump launch `+2048`).
2. **Action State Enum (`0x10D3` / `0x10D5`):** ✅ `[emulator-verified]` core ground/air states (Diddy `0x69` idle, `0x6B` walk, `0x80` roll, `0x82` run, `0x6D` air; DK `0x02` run, `0x4F` tag-in); still verify rope-cling & barrel-cannon enum values on first encounter.
3. **3-2 Tree Top Town Warp vs Stall Checkpoint:** ✅ `[emulator-verified]` Warp stack objects confirmed at `x=480`: Necky (`type=79`) `(481,168)` → hidden tire (`type=31`) `(480,272)` → off-screen Warp Barrel (`type=56`) `(480,448)`. Ready for reactive/policy-beam test!
4. **Overworld Cabin Stepping in Vine Valley:** Confirm `0x003E` IDs on Vine Valley map after clearing 3-2 (Candy's Save Point before 3-3 `0xD0`, Cranky's Cabin before Queen B. `0xE5`) to verify exact `ow_dirs`.
5. **Boss HP & Phase Offsets (`0x1501..0x1525`):** On first frame of each boss (`0xE5`, `0xE2`, `0xE3`, `0xE4`, `0x68`), dump all non-zero sprite slots (`list_objects(ram, 24)`) + scan `0x1501..0x1525` to lock exact boss slot index, `obj_type`, HP byte, and Queen B. red/yellow invulnerability flag.
6. **4-2 Slipslide Ride & 5-2 Trick Track Trek Warp Room IDs:** On first warp entry in `0x6D` (as DK) and `0x2F` (roll-jump right), log `0x003E` / `0x0040` / `cam_x` / `cam_y` to ensure `eval` doesn't mistakenly prune the warp room ID as a bonus room.
7. **4-1 Snow Barrel Blast Shortcut Coordinates:** Log `(px, py, cam_x)` of the 3rd lower-hanging barrel cannon after letter `N` so `BarrelCannonTimer` drops cleanly into the lower shortcut path.
8. **King K. Rool Fake Kredits vs Real Credits RAM Signature (`0x68`):** Confirm exact `0x1501..0x1525` counter across hits `1..6` → Fake Kredits (`level_id == 0x68`, `stage_cleared == 0`) → hits `7..9` → Real Ending / Credits (`level_id`, `stage_cleared`, `brightness` + visual screenshot verification).

---

## Sources

- **Local Verified Ground Truth:** `snes/donkey_kong_country/docs/ram_map.md`, `snes/donkey_kong_country/docs/STATUS.md`, `snes/donkey_kong_country/docs/plan.md`, `snes/donkey_kong_country/route_builder.py`
- **Level Order, PAR Level Select Hex IDs (`7E003E##`), PAR RAM Codes (`7E0EF3`/`7E0EF5`, `7E16D5`/`7E16D7`), & Warp Barrels:** [DKC Atlas](https://www.dkc-atlas.com/)
- **Stage Mechanics, Warp Barrel Locations, Boss Hit Counts & Phases (Queen B., Really Gnawty, Dumb Drum, Master Necky Snr., King K. Rool 3+3+3=9 hits + Fake Kredits):** [Super Mario Wiki — Donkey Kong Country](https://www.mariowiki.com/Donkey_Kong_Country), [StrategyWiki — Donkey Kong Country](https://strategywiki.org/wiki/Donkey_Kong_Country)
- **RAM Cheat / Velocity / Invincibility Offsets:** [GameHacking.org — Donkey Kong Country (USA)](https://gamehacking.org/)
- **Disassembly & Sprite Table / `$7F` Tilemap Architecture:** [Yoshifanatic1/Donkey-Kong-Country-1-Disassembly](https://github.com/Yoshifanatic1/Donkey-Kong-Country-1-Disassembly), [DKC-Recomp/DKC-disassembly](https://github.com/DKC-Recomp/DKC-disassembly), [DKC-Recomp/DKC1Recomp](https://github.com/DKC-Recomp/DKC1Recomp)
