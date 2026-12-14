# RAM map — Super Double Dragon

Addresses are offsets in the `stable-retro` WRAM array for the USA ROM.

## Globals

| Address | Meaning | Notes |
|---------|---------|-------|
| `0x0018` | scene lock | `1` during active lock / credits roll; `255` (`0xFF`) at `THE END` |
| `0x0019` | scene sub | `6` on `0x19`, `8` on `0x1A` |
| `0x001C` | internal area | Mission starts: `10,14,17,1C,1D,1F,20`; `0x07` = Ending & Staff Credits |
| `0x00D9` | credits | observed as 5 in development runs |
| `0x00DC` | lives | zero is the last playable life |
| `0x00DE` | scene byte | `20` on `Area19_Clear`, `50` on the `Area1A` clone, `10` on the natural `0x1A` fade |
| `0x1CF9` | P1 actor page | high byte; `FF` during transitions |

## Actor pages

Actors occupy 22 pages `0x0200` through `0x1700` (byte `+0x01` holds the slot
index `page - 2`).  Page `0x0500` holds Mission 5 enemies; page `0x1700` holds
Mission 3 gym fighters.  Camera X is unused (`0`); world X is the signed
little-endian word at `+0x0C` (preferred over `+0x74`, which wraps modulo 256).

| Offset | Meaning |
|--------|---------|
| `+0x00` | status (`03` drawn/active) |
| `+0x01` | slot index (`page - 2`) |
| `+0x02` | kind / character (`0xFF` unused) |
| `+0x0C` | world X (signed little-endian word) |
| `+0x10` | logical lane Y |
| `+0x14` | floor elevation / jump height Z (signed little-endian word) |
| `+0x1E` | facing flags (bit 7 = `0x80` facing left, `0x00` facing right) |
| `+0x21` | Dragon Power charge level (`0`..`2`) |
| `+0x27` | HP |
| `+0x62` | Dragon Power gauge counter |
| `+0x72` | rendered Y helper |
| `+0x74` | rendered screen X (mod 256) |

P1 must be selected through `0x1CF9`; actor kind is not stable across
scenes. HP-zero fighters remain targetable while status is `03` and disappear
only after their final knockdown.

The normalized parser uses `255 - logical_y` because pressing UP increases the
raw logical-Y byte in this game.
