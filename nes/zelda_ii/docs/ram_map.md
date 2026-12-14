# RAM map — Zelda II: The Adventure of Link (NES)

Verified against US NES ROM (`ZeldaII-Nes`, SHA-1 `353489a57f24a429572e76bd455bc51d821f7036`)
under `stable-retro` (fceumm). Primary sources: `FiendsOfTheElements/z2disassembly`
(`ram-map.txt`), live fceumm traces (2026-08-29 and 2026-12-14).

## Player kinematics & coordinates

| Address | Type | Tag | Meaning |
|---------|------|-----|---------|
| `0x0012` | `u8` | `[emulator-verified]` | Global NMI frame counter |
| `0x0019` | `u8` | `[emulator-verified]` | Link special state (`1` = normal) |
| `0x0029` | `u8` | `[emulator-verified]` | Side-scroll Link Y (`176` on ground; `0` during area spawn) |
| `0x003B` | `u8` | `[emulator-verified]` | Side-scroll map page (0-indexed) |
| `0x004D` | `u8` | `[emulator-verified]` | Side-scroll Link X within page (`0..255`; world X = `page*256 + x`) |
| `0x0070` | `s8` | `[emulator-verified]` | Side-scroll horizontal velocity (`+` right, `-` left) |
| `0x0073` | `u8` | `[emulator-verified]` | Overworld tile Y (North Palace `52`, Rauru `54`) |
| `0x0074` | `u8` | `[emulator-verified]` | Overworld tile X (North Palace `23`, Rauru `46`) |
| `0x009F` | `u8` | `[emulator-verified]` | Side-scroll facing (`1` = right, `2` = left) |
| `0x00A7` | `u8` | `[emulator-verified]` | Collision bitflags (`bit 2 / 4` = grounded) |
| `0x00F7` | `u8` | `[emulator-verified]` | Raw joypad 1 bitmask (`1`=R, `2`=L, `4`=D, `64`=B, `128`=A) |
| `0x00FD` | `u8` | `[emulator-verified]` | Side-scroll camera scroll X low |
| `0x0479` | `u8` | `[emulator-verified]` | Jump / airborne state (`0` = grounded, `2` = jumping) |
| `0x0495` | `u8` | `[emulator-verified]` | Sword swing active (`0` = idle, `1` = swinging) |
| `0x057D` | `s8` | `[emulator-verified]` | Side-scroll vertical velocity (negative = moving up) |

## Active entity / NPC table (6 slots: `i = 0..5`)

| Address | Type | Tag | Meaning |
|---------|------|-----|---------|
| `0x002A + i` | `u8[6]` | `[emulator-verified]` | Entity / NPC Y coordinate |
| `0x003C + i` | `u8[6]` | `[emulator-verified]` | Entity / NPC map page |
| `0x004E + i` | `u8[6]` | `[emulator-verified]` | Entity / NPC X coordinate within page |
| `0x00A1 + i` | `u8[6]` | `[emulator-verified]` | Entity / NPC type ID (`0` = empty; e.g., `13`=Deeler, `34`=Moblin, `20`=Rauru Shield lady) |
| `0x00C2 + i` | `u8[6]` | `[sourced]` | Enemy current HP per slot |

## Mode, world, area, dialogue, and transitions

| Address | Type | Tag | Meaning |
|---------|------|-----|---------|
| `0x051A..0x0522` | `u8[9]` | `[emulator-verified]` | PRNG shift register |
| `0x0561` | `u8` | `[emulator-verified]` | Side-scroll area/room code (Rauru: `1`=West, `2`=East, `28`=Error/kid house, `48`=Shield house floor, `36`=Shield Wise Man basement) |
| `0x0700` | `u8` | `[emulator-verified]` | Lives remaining (starts `3`) |
| `0x0706` | `u8` | `[emulator-verified]` | Overworld continent (`0`=West Hyrule) |
| `0x0707` | `u8` | `[emulator-verified]` | World group (`0`=OW/Caves/North Palace, `1`=West Towns, `2`=East Towns, `3`=Palaces 1/2/5, `4`=Palaces 3/4/6, `5`=Great Palace) |
| `0x0736` | `u8` | `[emulator-verified]` | Engine mode (`5`=overworld, `11`=side-scroll; transitions: `1..4`=black load, `9`=room load, `16`=exit, `22`=door enter) |
| `0x0748` | `u8` | `[emulator-verified]` | Sub-area / entry link code (`44` in Rauru) |
| `0x074C` | `u8` | `[emulator-verified]` | Dialogue box active (`0`=closed, `2`=open) |
| `0x0769` | `u8` | `[emulator-verified]` | Active save file flag (`1` in play) |

## Stats, spells, items, keys, and crystals

| Address | Type | Tag | Meaning |
|---------|------|-----|---------|
| `0x0773` | `u8` | `[emulator-verified]` | Magic meter (`127` = 4 full bars) |
| `0x0774` | `u8` | `[emulator-verified]` | Life / Health meter (`127` = 4 full bars; `0` in play = dead) |
| `0x0775..0x0776` | `u16` | `[sourced]` | Current EXP (high/low bytes) |
| `0x0777..0x0779` | `u8[3]` | `[emulator-verified]` | Attack / Magic / Life levels (start `1, 1, 1`) |
| `0x077B` | `u8` | `[emulator-verified]` | Spell: **Shield** (`0` → `1` upon learning from Rauru Wise Man) |
| `0x077C..0x0782` | `u8[7]` | `[sourced]` | Spells: Jump, Life, Fairy, Fire, Reflect, Spell, Thunder |
| `0x0783..0x0784` | `u8[2]` | `[emulator-verified]` | Magic containers (`4`), Heart containers (`4`) |
| `0x0785..0x078C` | `u8[8]` | `[sourced]` | Items: Candle, Glove, Raft, Boots, Flute, Cross, Hammer, Magical Key |
| `0x0793` | `u8` | `[emulator-verified]` | Palace keys (`0` at start) |
| `0x0794` | `u8` | `[emulator-verified]` | Crystals remaining to place (`6` at start → `0` unlocks Great Palace) |
| `0x0796` | `u8` | `[sourced]` | Sword techniques bitmask (Down/Up Thrust) |
