# WRAM Map — TMNT III: The Manhattan Project (NES)

All addresses below are `[emulator-verified]` on the USA ROM (`sha1 30b6afb694ab5045b88f723a1ade44575c33fb69`) under `fceumm_fast_libretro` / `stable-retro`.

## Core Global State (`$0000–$00FF`, `$07B0`)

| Address | Width | Meaning |
|---|---|---|
| `0x0023` | `u8` | Monotonic frame counter |
| `0x0040` | `u8` | Game mode: `0`=title, `1`=turtle select, `6/9/13`=intro/fade, `14`=active play, `16`=stage clear / ending cutscene, `17`=transition fade, `18`=final credits / THE END |
| `0x0041` | `u8` | Sub-mode phase (`1..18` during post-Super-Shredder ending cutscene) |
| `0x0053` | `u8` | Stage countdown timer (`150` or `200` down to `0`) |
| `0x0058` | `u8` | Internal scene ID (`0..14` across Stages 1–8) |
| `0x0068` | `u8` | P1 selected Turtle (`0`=Leo, `1`=Raph, `2`=Mike, `3`=Don) |
| `0x006A` | `u8` | P1 lives: low nibble = reserve lives (`0..9`, starts `3`); bits 6–7 (`0xC0`) set during death animation |
| `0x006C–0x006D` | `>u16` | P1 score (strictly monotonic with enemy kills) |
| `0x0078` | `u8` | Screen lock flag (`0x80` = locked for wave/boss, `0x00` = scrolling) |
| `0x0079` | `u8` | Scroll-free flag (`1` = scrolling, `0` = locked) |
| `0x007B–0x007C` | `<u16` | Horizontal camera scroll X (`lo`, `hi`) |
| `0x007D–0x007E` | `<u16` | Vertical camera scroll Y (`lo`, `hi`) |
| `0x07B0` | `u8` | Continues remaining (default `3`) |

## Structure-of-Arrays (SoA) Entity Tables (`$0400–$06FF`)

Position/state tables use index `0` = Player 1, `1` = Player 2, `2..9` = enemy slots `s = 1..8` (so enemy slot `s` maps to `table + s + 1`). Enemy HP (`0x0620 + s`) uses `s = 1..8`, with **slot `8` (`0x0628`) reserved for all stage bosses**.

| Address | Meaning |
|---|---|
| `0x041E + i` | Action state (P1 `i=0`: `3`=idle, `2`=walk, `34..37`=B attack, `52/61`=Down+B throw, `69`=jump, `85..90`=A->A+B special) |
| `0x043C + i` | Facing (`0x00` = right, `0x40` = left) |
| `0x0478 + i` | Screen X (`0x0478` = P1 X, `0x0481` = Boss X) |
| `0x0496 + i` | Ground / 2.5D depth Y (`0x0496` = P1 Y, `0x049F` = Boss Y) |
| `0x04B4 + i` | Jump altitude Z (`0` on ground, `>0` airborne) |
| `0x04F1` | P1 HP (`127` = full 16 bars, `0` = final visible bar — **still alive, 0-cost free `A->A+B` special!**, `>=128` = underflow/dead) |
| `0x04FF` | P1 invulnerability timer (`255` during `A->A+B` special) |
| `0x05E0 + s` | Enemy flags (`0x80` on indestructible surfing hazards/mines) |
| `0x0620 + s` | Enemy HP low byte (`s=1..7` regular enemies, `s=8 / 0x0628` = boss HP low byte; `253` = surfing mine sentinel) |
| `0x0640 + s` | Enemy type/class byte |
| `0x0688` | Multi-bar boss HP high counter (`>255` HP bosses: Shredder, Krang, Super Shredder). Total boss HP = `max(0, ram[0x0688] - 1) * 256 + ram[0x0628]` (e.g., Super Shredder starts at `hi=2, lo=192` → `256 + 192 = 448 HP`). |

## Verified Input Mechanics

- **`Down + B` Throw ("Jab & Toss"):** Holding `DOWN` + pressing `B` adjacent to Foot Soldiers or Mousers triggers an instant **1-hit kill** (`state 52/61`) and hurls the body backward into other enemies (`0` HP cost).
- **`A -> A+B` Special Move:** Pressing `A` for 1–2 frames followed by `A+B` triggers the turtle's Special Move (`state 85..90`), granting **full invulnerability (`0x04FF = 255`)**, costing `8` HP (`0x04F1 -= 8`), and costing **`0` HP (cannot kill the turtle)** once at `0x04F1 == 0` (final bar). Simultaneous `A+B` from idle only triggers a regular `B` strike.

## Internal Scene Table (`0x0058`) & Ending Predicate

| `0x0058` | Scene | Boss (`0x0628` / `0x0688`) |
|---:|---|---|
| `0` | Scene 1: Beach | Rocksteady |
| `1` | Scene 2-1: Ocean Surfboard (auto-scroll) | — |
| `2` | Scene 2-2: Marine Battleship | Groundchuck |
| `3` | Scene 3: Brooklyn Bridge (pits) | Slash (mid), Bebop |
| `4` | Scene 4-1: Manhattan Ruins | — |
| `5` | Scene 4-2: Underground Cavern | Dirtbag |
| `6` | Scene 5-1: Upper Sewer | Mother Mouser |
| `7` | Scene 5-2: Lower Sewer | Leatherhead |
| `8` | Scene 6-1: Technodrome Corridor | Rahzar |
| `9` | Scene 6-2: Technodrome Core | Shredder (`>255` HP) |
| `10` | Scene 7-1: Skyscraper Elevator (vertical) | — |
| `11` | Scene 7-2: Rooftop Arena | Tokka (no jump-kicks, electric top wall) |
| `12` | Scene 8-1: Spaceship Corridor 1 | Mother Mouser 2 |
| `13` | Scene 8-2: Spaceship Corridor 2 | Krang (`336` HP) |
| `14` | Scene 8-3: Final Chamber | Super Shredder (`448` HP) |

**Ending & Credits Predicate:** Defeating Super Shredder transitions `0x0040` to `16` (`0x0041` `1..18`, ending cutscene, ~2200f), then rolls the Cast & Staff Credits (`0x0040` `0..17`, ~3900f), settling on **`0x0058 == 14 and 0x0040 == 18 and 0x0628 == 0`** (final credits / THE END, never reached during gameplay).
