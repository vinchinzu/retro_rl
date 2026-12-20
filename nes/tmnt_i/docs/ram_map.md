# RAM Map — Teenage Mutant Ninja Turtles (NES)

All addresses below are `[emulator-verified]` on the USA ROM
(`SHA-1 89adf2d9e453fc7fc491f968495c80c0c4a568d5`) under `fceumm` / `fceumm_fast_libretro`.

## Progression, Mode & Camera

| Address | Width | Meaning |
|---|---|---|
| `0x0048` | `u8` | Current Area (`0`=Area 1, `1`=Area 2 Dam, `2`=Area 3 NYC, `3`=Area 4 Airport, `4`=Area 5 Base, `5`=Area 6 Technodrome) |
| `0x0049` | `u8` | Current Room / Building / Overworld ID (Overworld: `16`=A1, `22`=A2, `26`=A3, `53`=A4, `71`=A5; A1 rooms: `88`=Manhole D/Bebop, `99`=G→H, `108`=Building I/Rocksteady/April; A2: `114`=Building A, `125`=Underwater Dam; A3: `154`=Building A/Missiles, `228`=Building J/K, `242`=Building L/Mecha Turtle; A6: `186`→`230`→`0`→`20` Shredder) |
| `0x004F..0x0050` | `u16 LE` | Camera scroll X (world X = `scroll_x + ram[0x0480]`) |
| `0x0051..0x0052` | `u16 LE` | Camera scroll Y (world Y = `scroll_y + ram[0x0460]`) |
| `0x0059` | `u8` | Game mode (`0/1`=boot/title, `2`=overworld play, `3`=pause menu or area transition, `4/6`=side-scroll/underwater gameplay, `5`=boss defeat jingle) |
| `0x00A1` | `u8` | Pause menu flag (`0xB0` / `176` when Pause/Map menu is open) |
| `0x00D3` | `u8` | Area 3 Party Wagon flag (`1`=driving van, `0`=on foot) |
| `0x009E` | `u8` | Game Over flag (`0`=alive, nonzero=game over) |

## Roster, Inventory & Timers

| Address | Width | Meaning |
|---|---|---|
| `0x0067` | `u8` | Active turtle index (`0`=Leo, `1`=Raph, `2`=Mike, `3`=Don; mirrored at `0x00A0`) |
| `0x0073..0x0076` | `u8[4]` | Subweapon type per turtle (Leo..Don; `0`=None, `1`=Shuriken, `2`=Triple, `3`=Boomerang, `4`=Kiai Scroll) |
| `0x0077..0x007A` | `u8[4]` | HP per turtle: Leo(`0x77`), Raph(`0x78`), Mike(`0x79`), Don(`0x7A`); `0..128` (`0x80` max, `<=0x40` low-HP power bonus) |
| `0x007D` | `u8` | Area 2 Dam bombs defused 8-bit bitmask (`0xFF` = all 8 bombs defused) |
| `0x00A7` | `u8` | Rope count |
| `0x00A8..0x00AB` | `u8[4]` | Subweapon ammo per turtle (Leo..Don) |
| `0x00BB` | `u8` | Area 2 Dam underwater countdown timer |
| `0x00BF` | `u8` | Area 3 Party Wagon Missiles count |
| `0x00C2` | `u8` | BCD Score |

## Unified Entity Table (Blocks 4 & 5, 16 Columns)

Column `0` is always the Player; columns `1..4` are player weapons/projectiles; columns `5..15` are enemies/bosses/objects.

| Address | Width | Meaning |
|---|---|---|
| `0x0400..0x040F` | `u8[16]` | Entity sprite / object type ID |
| `0x0450..0x045F` | `u8[16]` | Entity flags (col 0 bit 0: `0`=facing right, `1`=facing left) |
| `0x0460..0x046F` | `u8[16]` | Entity screen/local Y (`0x0460` = Player Y) |
| `0x0480..0x048F` | `u8[16]` | Entity screen/local X (`0x0480` = Player X) |
| `0x0500` | `u8` | Player state / invulnerability flags |
| `0x0540` | `u8` | Player invulnerability frames countdown |
| `0x0560..0x056F` | `u8[16]` | Entity HP array; **`0x0565` (slot 5)** holds primary Boss HP (Bebop, Rocksteady, Mecha Turtle, Giant Mouser, Technodrome Eye, Shredder) |

## Ending / Credits Predicate

Verified after Shredder's defeat in Area 6 Control Room (`area=5`, `room=20`):
- `ram[0x0048] == 5` (Area 6)
- `ram[0x0049] == 20` (Shredder Control Room)
- `ram[0x009E] == 0` (No Game Over)
- `ram[0x0565] == 0` (Shredder defeated)
- `ram[0x00CC] == 3`, `ram[0x00CD] == 1`, `ram[0x00D1] == 3` (Ending cutscene / Splinter human-form / April pizza / credits sequence active; holds for ~2,370 frames before returning to title screen).
