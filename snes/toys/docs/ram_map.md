# RAM Map — Toys: Let the Toy Wars Begin! (SNES, USA)

All offsets are 128 KiB SNES WRAM addresses (banks `$7E` / `$7F`), normalized via
`toys.ram.normalize_wram` / `toys.ram.get_wram`.
(`fastcore` exposes 128 KiB directly; `stable-retro` prefixes 8 KiB low-WRAM mirror + 1 B SRAM
for a total of 139,265 bytes, so WRAM starts at byte `0x2001`.)

## Verified WRAM Addresses

| Address | Width | Meaning | Confidence | R/W | Evidence | Consumers |
|---|---|---|---|---|---|---|
| `0x0002` | `u8` | Low frame counter | `[emulator-verified]` | R | Increments every frame in trace | `ram.py` |
| `0x0004`–`0x0005` | `u16` | SNES JOY1 button mirror | `[emulator-verified]` | R | Button-diff trace | `ram.py` |
| `0x0048`–`0x004A` | `u24` | LoROM pointer to screen-template grid (`8B:8EBA` in Level 1) | `[emulator-verified]` | R | Disasm `$82:9F4E` + Level 1 A* | `ram.py` |
| `0x0067` / `0x0069` | `u16` | Camera follow target X / Y | `[emulator-verified]` | R | Directional movement trace | `ram.py` |
| `0x022A` / `0x022C` | `u16` | Player (Leslie) world X / Y (feet) | `[emulator-verified]` | R | Directional trace & A* playback | `ram.py`, `policy.py`, `data.json` |
| `0x026B` | `s16[20]` | Entity camera owner offset (`0,2,4,6,8,10`; `-1`=none) | `[emulator-verified]` | R | Disasm `$80:AD91` + combat trace | `ram.py`, `policy.py` |
| `0x0295` | `u16` | Active Security Camera byte offset (`cam * 2`) during water-spray minigame | `[emulator-verified]` | R | Disasm `$84:ED66` + `$8E:CE95` + minigame trace | `ram.py` |
| `0x0A39` / `0x0A3B` | `u8` | Map height / width in 256 px screens (Level 1 = `6` x `10`) | `[emulator-verified]` | R | Disasm `$82:9F4E` + A* trace | `ram.py` |
| `0x0A4D` / `0x0A55` | `u16` | BG scroll X / Y (`0x0100` center during water-spray minigame; sinks to `0x0058` on win) | `[emulator-verified]` | R | Movement & minigame trace (`$8E:CE84`) | `ram.py`, `policy.py` |
| `0x0BE5` / `0x0DC4` | `u8[]` / `u8` | Screen-block base offset table (`* 0x800` in WRAM) & layer index | `[emulator-verified]` | R | Disasm `$82:9F4E` | `ram.py` |
| `0x0E36` | `u16[20]` | Entity hit flag (`0x00FF` when hit by weapon) | `[emulator-verified]` | R | Disasm `$88:DEF3`, `$88:E891` | `ram.py` |
| `0x10E8` | `u16[20]` | Entity sprite ID (Jeep gun telegraph `0x0144/0x0145/0x014A`; Tank fire `0x01D9..0x01E1`) | `[emulator-verified]` | R | Disasm `$88:EC0B` + combat trace | `ram.py`, `policy.py` |
| `0x1110` / `0x1138` / `0x1160` | `u16[20]` | Entity world X / Y / Z (20-slot SoA, stride 2 B; crosshair during minigame) | `[emulator-verified]` | R | Entity, ballistics & minigame trace | `ram.py`, `policy.py` |
| `0x14A8` / `0x14D0` | `u16[20]` | Entity handler PC / ROM bank (`0x0082` = inactive; `8E:D14A` = minigame crosshair) | `[emulator-verified]` | R | Entity dump + ROM disasm | `ram.py`, `policy.py` |
| `0x15EC` | `u16[20]` | Enemy hit points (Jeep/Tank = 10 HP) | `[emulator-verified]` | R | Disasm `$88:B1F0` + Camera 1 clear | `ram.py`, `run_segment.py` |
| `0x164E` / `0x1650` | `u16` | Leslie collision probe X / Y | `[emulator-verified]` | R | Disasm `$8E:834B` | `ram.py` |
| `0x168C` | `u16` | Remaining lives (starts at `5`) | `[emulator-verified]` | R | PAR `7E168C06` + death trace | `ram.py`, `policy.py`, `data.json` |
| `0x168E` | `u16` | Player POWER / health pips (`0..5`; `0` triggers death animation) | `[emulator-verified]` | R | PAR `7E168E06` + damage trace | `ram.py`, `policy.py`, `data.json` |
| `0x186E` | `u16` | Active selected toy byte offset (`slot * 2`; `22` = Peanut Gun) | `[emulator-verified]` | R | Disasm `$82:D815` + duck pickup | `ram.py`, `policy.py` |
| `0x1870`–`0x188E` | `s16[16]` | Toy ammo table (`-1` locked, `0x3FFF` Peanut Gun infinite) | `[emulator-verified]` | R | PAR codes + ROM string table | `ram.py` |
| `0x18E8` | `u16` | Pause screen flag (`0` = live, `1` = paused Status overlay) | `[emulator-verified]` | R | START button probe | `ram.py`, `data.json` |
| `0x18EA` | `u16` | Gameplay tick counter | `[emulator-verified]` | R | Idle trace + disasm `$81:9336` | `ram.py` |
| `0x1905` | `u16` | Solid wall tile ID threshold (`0 < tid < thresh` => wall; L1 = `0x002F`) | `[emulator-verified]` | R | Disasm `$8E:8388` + A* trace | `ram.py` |
| `0x191B`–`0x1921` | `u16[4]` | World bounds `min_x`, `max_x`, `min_y`, `max_y` (`20, 2536, 56, 1508`) | `[emulator-verified]` | R | Disasm `$8E:8355` + trace | `ram.py` |
| `0x19A9` | `u16` | Security Cameras destroyed in current level | `[emulator-verified]` | R | Disasm `$80:AD69`, `$8E:CE9D` + Cam 1 clear | `ram.py`, `data.json` |
| `0x19AB`–`0x19BA` | `u16[8]` | Per-camera status (`0`=defended, `1`=tanks active, `2`=camera vulnerable, `3`=destroyed) | `[emulator-verified]` | R | Disasm `$80:AD91`, `$8E:CE9A` + Cam 1 clear | `ram.py`, `policy.py` |
| `0x19BB`–`0x19CA` | `u16[8]` | Initial defender count per camera (L1 = `[8, 9, 8, 8, 9, 9]`) | `[emulator-verified]` | R | Boot trace + disasm `$80:AD36` | `ram.py` |
| `0x19CB`–`0x19DA` | `u16[8]` | Live remaining defenders per camera (decremented on kill) | `[emulator-verified]` | R | Disasm `$80:AD98` + Cam 1 clear (`8->0`) | `ram.py`, `run_segment.py` |
| `0x19DB`–`0x19EA` | `u16[8]` | Tank activation threshold per camera (L1 = `[3, 3, 3, 3, 3, 3]`) | `[emulator-verified]` | R | Disasm `$80:ADAD` + Cam 1 clear | `ram.py` |
| `0x19EB` | `u16` | Total Security Cameras in current level (L1 = `6`) | `[emulator-verified]` | R | Disasm `$88:F057` + trace | `ram.py`, `data.json` |
| `0x1AED` | `u16` | Water-spray minigame `CAMERA` HP bar (`48 -> 0`) | `[emulator-verified]` | R | Disasm `$8E:C760`, `$8E:D611` + Cam 1 win | `ram.py` |
| `0x1AEF` | `u16` | Water-spray minigame `WATER` meter (`0x1800 -> 0`; HUD draws `>> 7`) | `[emulator-verified]` | R | Disasm `$8E:C770`, `$8E:C80B` + Cam 1 win | `ram.py` |
| `0x1AF7` | `u16` | Water-spray minigame remaining sub-hits (`144 -> 0`; `0` triggers sink & victory) | `[emulator-verified]` | R | Disasm `$8E:C7CA`, `$8E:D61E` + Cam 1 win | `ram.py`, `policy.py` |
| `0x1B07` / `0x1B0B` | `u16` | Water-spray elephant left / right eye closed flags (spraying both opens lens iris) | `[emulator-verified]` | R | Disasm `$8E:D520`, `$8E:D54E` + Cam 1 win | `ram.py`, `policy.py` |
| `0x1B17` | `u16` | Water-spray crosshair entity slot byte offset (`slot * 2`; `slot` handler = `8E:D14A`) | `[emulator-verified]` | R | Disasm `$8E:CA40`, `$8E:D14A` + Cam 1 win | `ram.py`, `policy.py` |
| `0x1B29` | `u16` | Water-spray camera lens iris shutter stage (`3`=closed .. `0`=fully open; hitbox shrinks by `8*shutter`) | `[emulator-verified]` | R | Disasm `$8E:D5B1` + Cam 1 win | `ram.py`, `policy.py` |
| `0x02000`–`0x15FFF` | `u16[]` | WRAM 32x32-tile screen buffers (BG1 walls/carousels & BG2 floor) | `[emulator-verified]` | R | Disasm `$82:9F4E` + Level 1 A* | `ram.py` |

## Pending (Not Yet Mapped)

- Level ID byte & Level 2–4 (Cafeteria, Warehouse, Manhattan Model airplane flight) state & ending/credits flags.
