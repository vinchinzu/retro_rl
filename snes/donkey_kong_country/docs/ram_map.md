# Donkey Kong Country (SNES, USA v1.0) — Verified WRAM Map

ROM verified: `Donkey Kong Country (USA).sfc` (SHA-1 `0fcee45d9af5d2f62995ed4b04d22146b906c86b`).
All offsets below are bank `$7E` WRAM offsets verified empirically on both `stable-retro` and `retro_harness.fastcore` (`skip_dsp=True`, 0 WRAM diffs across 2,500+ frames of cold boot + level loads + gameplay).

## Core Game / Stage / Transition Flags

| Offset | Size | Name | Verified Meaning |
|---|---|---|---|
| `0x0032` | u8 | `stage_props` | Stage type / environment properties (`0x00` jungle, `0x02` cave, `0x03` underwater, `0x05` minecart, `0x0C` boss arena) |
| `0x003E` | u8 | `level_id` | Current stage ID during gameplay; highlighted overworld node ID on world/island maps |
| `0x0040` | u8 | `exit_target` | `0x00` during normal play; set to destination room/node ID on stage exit, warp room (`0xCC`, `0xCD`), bonus room, or death return |
| `0x0046` | u16 | `timer_frames` | In-game frame counter (increments 1/frame during play) |
| `0x0048` | u16 | `timer_minutes` | In-game minute counter |
| `0x051A` | u8 | `brightness` | Screen brightness (`0x0F` = full bright, `0x00` = black fadeout/transition) |
| `0x0521` | u8 | `exit_meta` | Mirrors exit/transition metadata during fadeout |
| `0x0527` | u8 | `stage_cleared` | `0x00` inside live gameplay, bonus rooms, and warp rooms; flips to `0x01` upon exiting a level to the overworld. Combined with `0x0579 != 2` and `lives >= start_lives`, gives a 100% exact stage-clear predicate immune to bonus rooms and death returns |
| `0x0563` | u8 | `ow_node` | Overworld map node tracking |
| `0x13F3` | u8 | `bonus_timer` | Bonus-stage / timer auxiliary counter |

## Camera & Player / Object Coordinates

Note: in Donkey Kong Country, **Y increases upward** (e.g., ground ≈ `175`, jump peak ≈ `265`; falling off the bottom wraps `u16` past `0` to `> 60000`).

| Offset | Size | Name | Verified Meaning |
|---|---|---|---|
| `0x00BE` | u16 | `cam_x` | 0-based absolute level-relative camera X (monotonic left→right in horizontal levels; `0` on overworld) |
| `0x00C0` | u16 | `cam_y` | Level-relative camera Y (decreases as Kong swims/climbs higher in vertical/underwater maps) |
| `0x00B2` | u16 | `tile_x` | Tilemap-space horizontal scroll coordinate (matches object X coordinate space) |
| `0x0B19 + 2*i` | u16 | `obj_x[i]` | World X position of object slot `i` (`i=1` `0x0B1B` = Donkey Kong, `i=2` `0x0B1D` = Diddy Kong in normal stages) |
| `0x0BC1 + 2*i` | u16 | `obj_y[i]` | World Y position of object slot `i` (`i=1` `0x0BC3` = Donkey Kong, `i=2` `0x0BC5` = Diddy Kong) |
| `0x0D45 + 2*i` | u16 | `obj_type[i]` | Object type ID (`0x0001` = DK, `0x0002` = Diddy in normal stages) |
| `0x10D1 + 2*i` | u8 | `obj_act[i]` | Action state (`0x10D3` = DK, `0x10D5` = Diddy; `0x10` = hurt/dying, `0x60` (96) = swimming) |

## Kong Health, Lives, Bananas & Invincibility

| Offset | Size | Name | Verified Meaning |
|---|---|---|---|
| `0x056F` | u8 | `active_kong` | Lead Kong (`1` = Donkey Kong, `2` = Diddy Kong) |
| `0x0575` | u8 | `lives` | Current extra lives count |
| `0x0579` | u8 | `partner` | Kong / partner / death status (`0` = solo Kong, `1` = both Kongs present, `2` = dying / returning to map after death, `8`/`9` = barrel/vehicle state flags) |
| `0x057B` | u8 | `bananas` | Displayed banana count (`0..99`) |
| `0x16D5` | u8 | `inv_dk` | Donkey Kong post-hit invincibility countdown timer |
| `0x16D7` | u8 | `inv_diddy` | Diddy Kong post-hit invincibility countdown timer |

## Boss HP & Arena Objects (Verified)

| Boss (World) | Level ID (`0x003E`) | HP Address | Start HP | Notes |
|---|---|---|---|---|
| Very Gnawty (W1) | `0xE0` | `0x1503` | `5` | Boss X at `0x0B21` (slot 4); Giant Banana spawns near `x=128` |
| Master Necky (W2) | `0xE1` | `0x1501` | `5` | Center tire at `x=384` (slot 6); Master Necky X at `0x0B23` (slot 5) |

## Verified Level / Overworld IDs (`0x003E`)

| ID | Stage / Node |
|---|---|
| `0xEB` / `0xEC` | DK Island / Kongo Jungle map transitions |
| `0x16` | W1-1 Jungle Hijinxs |
| `0x72` / `0xEE` | Cranky's Cabin (W1) |
| `0x0C` | W1-2 Ropey Rampage (`0x1C` = bonus room) |
| `0x01` | W1-3 Reptile Rumble |
| `0xBF` | W1-4 Coral Capers (underwater; `x ∈ [0..2108]`, `y ∈ [17856..19537]`) |
| `0xF4` | Funky's Flights (W1) |
| `0x17` | W1-5 Barrel Cannon Canyon |
| `0xFA` | Candy's Save Point (W1) |
| `0xE0` | W1 Boss: Very Gnawty's Lair |
| `0xED` | DK Island → World 2 (Monkey Mines) |
| `0xD9` | W2-1 Winky's Walkway |
| `0x2E` (`0xCC` warp) | W2-2 Mine Cart Carnage (`0xCC` = built-in start warp barrel destination) |
| `0x07` | W2-3 Bouncy Bonanza |
| `0x31` (`0xCD` warp) | W2-4 Stop & Go Station (`0xCD` = built-in walk-left warp barrel destination, `cam_x=7913`) |
| `0xF5` / `0xFB` | Funky's Flights / Candy's Save Point (W2) |
| `0x42` | W2-5 Millstone Mayhem |
| `0xEF` | Cranky's Cabin (W2) |
| `0xE1` | W2 Boss: Necky's Nuts (Master Necky) |
| `0xE9` | DK Island → World 3 (Vine Valley) |
| `0xA5` | W3-1 Vulture Culture |
| `0xA4` | W3-2 Tree Top Town |
