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
| `0x0048`–`0x004A` | `u24` | LoROM pointer to screen-template grid (`8B:8EBA` Level 1; `9D:C472` Level 2 Cafeteria; `82:DC19` Level 3 Warehouse; `83:A8BE` Level 4 Manhattan Model; `80:D344` Ending/DOS shutdown) | `[emulator-verified]` | R | Disasm `$82:9F4E` + full L1->L4->Ending clear | `ram.py`, `flight.py`, `run_segment.py` |
| `0x004B`–`0x0053` | `3x u24` | Per-level LoROM pointers: entity spawn table (`83:A56A` L2 / `83:DF4A` L3), trigger box table (`84:EE12` L1 / `83:A4E7` L2 / `8F:B3BC` L3), trigger callback table (`84:ECF6` L1 / `83:A277` L2 / `8F:B323` L3) | `[emulator-verified]` | R | L1->L2->L3 transitions + ROM decode | `ram.py` |
| `0x0067` / `0x0069` | `u16` | Camera follow target X / Y | `[emulator-verified]` | R | Directional movement trace | `ram.py` |
| `0x022A` / `0x022C` | `u16` | Player (Leslie) world X / Y (feet) | `[emulator-verified]` | R | Directional trace & A* playback | `ram.py`, `policy.py`, `data.json` |
| `0x026B` | `s16[20]` | Entity camera owner offset (`0,2,4,6,8,10`; `-1`=none) | `[emulator-verified]` | R | Disasm `$80:AD91` + combat trace | `ram.py`, `policy.py` |
| `0x0295` | `u16` | Active Security Camera byte offset (`cam * 2`) during water-spray minigame | `[emulator-verified]` | R | Disasm `$84:ED66` + `$8E:CE95` + minigame trace | `ram.py` |
| `0x0A39` / `0x0A3B` | `u8` | Map height / width in 256 px screens (L1 = `6` x `10`; L2 = `6` x `8`; L3 = `8` x `10`; L4 = `1` x `112`) | `[emulator-verified]` | R | Disasm `$82:9F4E` + L1->L4 transitions | `ram.py`, `flight.py` |
| `0x0A4D` / `0x0A55` | `u16` | BG scroll X / Y (`0x0100` center during water-spray minigame; sinks to `0x0058` on win) | `[emulator-verified]` | R | Movement & minigame trace (`$8E:CE84`) | `ram.py`, `policy.py` |
| `0x0BE5` / `0x0DC4` | `u8[]` / `u8` | Screen-block base offset table (`* 0x800` in WRAM) & layer index | `[emulator-verified]` | R | Disasm `$82:9F4E` | `ram.py`, `flight.py` |
| `0x0E36` | `u16[20]` | Entity hit flag (`0x00FF` when hit by weapon) | `[emulator-verified]` | R | Disasm `$88:DEF3`, `$88:E891` | `ram.py` |
| `0x10E8` | `u16[20]` | Entity sprite ID (Jeep gun telegraph `0x0144/0x0145/0x014A`; Tank fire `0x01D9..0x01E1`) | `[emulator-verified]` | R | Disasm `$88:EC0B` + combat trace | `ram.py`, `policy.py` |
| `0x1110` / `0x1138` / `0x1160` | `u16[20]` | Entity world X / Y / Z (20-slot SoA, stride 2 B; crosshair during minigame; airplane slot 0 in L4) | `[emulator-verified]` | R | Entity, ballistics, minigame & L4 traces | `ram.py`, `policy.py`, `flight.py` |
| `0x1480` | `u16[20]` | Entity state flags (`0` on `88:E891` tank marks inactive phantom tank slot; active tanks = `0xA800`) | `[emulator-verified]` | R | Level 1–3 tank kiting traces | `ram.py`, `policy.py` |
| `0x14A8` / `0x14D0` | `u16[20]` | Entity handler PC / ROM bank (`0x0082` = inactive; L1–L3: `88:8160` Heli, `88:83DA` Heli shadow, `88:C56D` Pogo, `88:D037` Pogo shadow, `88:E8E8` Purple Mini-Tank 20 HP, `88:E5CA` Balloon/Cam Bomb, `88:DE03` Walking Bomb, `88:CBA1` L3 Gunner, `88:E2E4` L3 Turret, `88:EDE8` Camera Pole, `88:D9B8` Power Roller, `88:87C4`/`88:88CC`/`88:89D3` L3 ambient toys, `88:EECF` 1-UP, `88:EE64` HP, `88:B74E` Food Counter, `88:EF3B` All-Ammo, `8E:D14A` minigame crosshair; L4: `81:9DAE` Airplane, `81:A545` Hanging Leslie, `81:A31F`/`81:A3F7` Recharging Coil, `81:A470` Green Heli, `81:A71B` Rooftop Object) | `[emulator-verified]` | R | Bank `$8D` / `$81` entity tables + full clear | `ram.py`, `policy.py`, `level3.py`, `flight.py` |
| `0x1520` | `u16[20]` | Paired shadow entity byte offset (`slot * 2`) for airborne entities (Helicopters, Balloons) | `[emulator-verified]` | R | L3 Balloon/Heli shadow targeting traces | `ram.py`, `level3.py` |
| `0x15EC` | `u16[20]` | Enemy hit points (Jeep/Tank = 10 HP; Purple Mini-Tank = 20 HP; L4 Heli speed class `0..3`) | `[emulator-verified]` | R | Disasm `$88:B1F0` + L1–L4 clears | `ram.py`, `level3.py`, `flight.py` |
| `0x164E` / `0x1650` | `u16` | Leslie collision probe X / Y | `[emulator-verified]` | R | Disasm `$8E:834B` | `ram.py` |
| `0x168C` | `u16` | Remaining lives (starts at `5`) | `[emulator-verified]` | R | PAR `7E168C06` + death trace | `ram.py`, `policy.py`, `data.json` |
| `0x168E` | `u16` | Player POWER / health pips (`0..5`; `0` triggers death animation) | `[emulator-verified]` | R | PAR `7E168E06` + damage trace | `ram.py`, `policy.py`, `data.json` |
| `0x1860`–`0x186D` | `u16[7]` | Live 7-digit score stored as SNES HUD tilemap indices (`0x2810 + digit`) | `[emulator-verified]` | R | Cross-stage checkpoint diff + ending `172400` match | `ram.py`, `video.py` |
| `0x186E` | `u16` | Active selected toy byte offset (`slot * 2`; `22` = Peanut Gun) | `[emulator-verified]` | R | Disasm `$82:D815` + duck pickup | `ram.py`, `policy.py` |
| `0x1870`–`0x188E` | `s16[16]` | Toy ammo table (`-1` locked, `0x3FFF` Peanut Gun infinite); in Level 4, `0x188E` holds Airplane Battery (`0..16` pips) | `[emulator-verified]` | R | PAR codes + L4 flight fuel trace | `ram.py`, `flight.py` |
| `0x18E8` | `u16` | Pause screen flag (`0` = live, `1` = paused Status overlay) | `[emulator-verified]` | R | START button probe | `ram.py`, `data.json` |
| `0x18EA` | `u16` | Gameplay tick counter | `[emulator-verified]` | R | Idle trace + disasm `$81:9336` | `ram.py` |
| `0x1905` | `u16` | Solid wall tile ID threshold (`0 < tid < thresh` => wall; L1 = `0x002F`, L2 = `0x009B`, L3 = `0x0199`) | `[emulator-verified]` | R | Disasm `$8E:8388` + L1/L2/L3 traces | `ram.py` |
| `0x1907` / `0x1909` | `u16` | Upper solid-object tile ID threshold (`tid >= max(0x260, $1907)` => carousel/obstacle; L3 = `0x027C`, making bottom-wall floor tiles `0x261..0x27B` walkable) | `[emulator-verified]` | R | L3 bottom-wall collision trace | `ram.py` |
| `0x191B`–`0x1921` | `u16[4]` | World bounds `min_x`, `max_x`, `min_y`, `max_y` (L1: `20,2536,56,1508`; L2: `20,2024,52,1508`; L3: `20,2536,52,2020`) | `[emulator-verified]` | R | Disasm `$8E:8355` + L1/L2/L3 traces | `ram.py` |
| `0x192D` | `u8` | Current level ID (`1` = Factory, `2` = Cafeteria, `3` = Warehouse; `u16(0x192C) >> 8`) | `[emulator-verified]` | R | L1->L2->L3 transitions | `ram.py` |
| `0x19A9` | `u16` | Security Cameras destroyed in current level | `[emulator-verified]` | R | Disasm `$80:AD69`, `$8E:CE9D` + L1–L3 clears | `ram.py`, `data.json` |
| `0x19AB`–`0x19BA` | `u16[8]` | Per-camera status (`0`=defended, `1`=tanks active, `2`=camera vulnerable, `3`=destroyed) | `[emulator-verified]` | R | Disasm `$80:AD91`, `$8E:CE9A` + L1–L3 clears | `ram.py`, `policy.py`, `level3.py` |
| `0x19BB`–`0x19CA` | `u16[8]` | Initial defender count per camera (L1 = `[8,9,8,8,9,9]`; L2 = `[8,9,9,10]`; L3 = `[12,13,8,10,13,19]`) | `[emulator-verified]` | R | Boot + L1->L2->L3 transitions | `ram.py` |
| `0x19CB`–`0x19DA` | `u16[8]` | Live remaining defenders per camera (decremented on kill; death resets undestroyed cameras to `0x19BB`) | `[emulator-verified]` | R | Disasm `$80:AD98` + L1–L3 clears | `ram.py`, `run_segment.py` |
| `0x19DB`–`0x19EA` | `u16[8]` | Tank activation threshold per camera (L1 = `[3]*6`; L2 = `[3,2,2,3]`; L3 = `[3,3,0,3,3,3]`) | `[emulator-verified]` | R | Disasm `$80:ADAD` + L1->L2->L3 | `ram.py` |
| `0x19EB` | `u16` | Total Security Cameras in current level (L1 = `6`, L2 = `4`, L3 = `6`) | `[emulator-verified]` | R | Disasm `$88:F057` + L1->L2->L3 | `ram.py`, `data.json`, `run_segment.py` |
| `0x1AA9` | `u16` | Level 4 completion / ending state (`0` = live flight, `1` = Command Center reached, `2` = Leslie victory cutscene, `11` = DOS terminal shutdown, `14` = settled `FINAL SCORE` ending) | `[emulator-verified]` | R | Level 4 -> Command Center -> Ending clear | `flight.py`, `run_segment.py` |
| `0x1AB7` | `u16` | Level 4 airplane stall / out-of-battery crash state (`0` = healthy, `0x20` = stalled) | `[emulator-verified]` | R | Level 4 battery depletion trace | `flight.py` |
| `0x1AD1` | `u16` | Level 4 finale cutscene timer | `[emulator-verified]` | R | Level 4 ending sequence trace | `flight.py` |
| `0x1AED` | `u16` | Water-spray minigame `CAMERA` HP bar (`48 -> 0`) | `[emulator-verified]` | R | Disasm `$8E:C760`, `$8E:D611` + L1–L3 wins | `ram.py` |
| `0x1AEF` | `u16` | Water-spray minigame `WATER` meter (`0x1800 -> 0`; HUD draws `>> 7`) | `[emulator-verified]` | R | Disasm `$8E:C770`, `$8E:C80B` + L1–L3 wins | `ram.py` |
| `0x1AF7` | `u16` | Water-spray minigame remaining sub-hits (`144` stationary, `192` moving elephant; `0` triggers sink & victory) | `[emulator-verified]` | R | Disasm `$8E:C7CA`, `$8E:D61E` + L1–L3 wins | `ram.py`, `policy.py` |
| `0x1B07` / `0x1B0B` | `u16` | Water-spray elephant left / right eye closed flags (spraying both opens lens iris) | `[emulator-verified]` | R | Disasm `$8E:D520`, `$8E:D54E` + L1–L3 wins | `ram.py`, `policy.py` |
| `0x1B17` | `u16` | Water-spray crosshair entity slot byte offset (`slot * 2`; `slot` handler = `8E:D14A`) | `[emulator-verified]` | R | Disasm `$8E:CA40`, `$8E:D14A` + L1–L3 wins | `ram.py`, `policy.py` |
| `0x1B29` | `u16` | Water-spray camera lens iris shutter stage (`3`=closed .. `0`=fully open; hitbox shrinks by `8*shutter`) | `[emulator-verified]` | R | Disasm `$8E:D5B1` + L1–L3 wins | `ram.py`, `policy.py` |
| `0x02000`–`0x15FFF` | `u16[]` | WRAM 32x32-tile screen buffers (BG1 walls/carousels & BG2 floor; L4 skyline templates `0..16`) | `[emulator-verified]` | R | Disasm `$82:9F4E` + L1–L4 extraction | `ram.py`, `flight.py` |

## Level 1 Trigger & Exit Mechanics (ROM-verified)

- Trigger bounding-box table at `$84:EE12` (indexed by `sy` row, then `sx` screen) dispatches callbacks at `$84:ECF6` (`$82:9FF8`).
- Level 1 Exit Door callback `0x0C` (`$84:ED86`) sits in screen `(sx=9, sy=2)` box `y ∈ [608, 656], x ∈ [2480, 2559]`; requires `0x19A9 == 6` (`cams_destroyed == 6`) + holding Right (`$04 & 0x0100`), launching the Zevo Toys elevator intermission (dismiss with `START`) into Level 2: The Cafeteria (`mp = 9D:C472`, 8×6 screens, 4 cameras with `[8, 9, 9, 10]` defenders).

## Level 2 (The Cafeteria) & Level 3 (The Warehouse) Mechanics (ROM-verified)

- **Level 2 (`mp = 9D:C472`, 8×6 screens, `solid_thresh = 0x009B`, 4 cameras `[8, 9, 9, 10]`):**
  - Trigger table `$83:A4E7`, callbacks `$83:A277`, entity spawns `$83:A5BB`, camera/respawn table `$81:9371`.
  - Cameras & poles: Cam 0 top-wall `(1536, 128)` pole `(1536, 76)`; Cam 1 freestanding `(1664, 856)` pole `(1660, 876)`; Cam 2 freestanding `(640, 1368)` pole `(636, 1388)`; Cam 3 bottom-wall `(1536, 1400)` pole `(1536, 1468)`.
  - Food counter oval trigger obstacles (not solid tiles): `R7=(812,156,980,244)`, `R5=(1836,668,2004,756)`, `R6=(44,1180,212,1268)`, `R8=(1012,1308,1180,1396)`.
  - Pickups: 3× `1-UP` (`88:EECF`) at `(68, 584)`, `(2012, 1072)`, `(1940, 1464)`; 6× `HP` (`88:EE64`) at `(48, 100)`, `(24, 288)`, `(124, 576)`, `(1928, 980)`, `(1056, 1472)`, `(1984, 1468)`.
  - Exit Door callback `$83:A2E5` in screen `(7, 4)` box `x ∈ [1964, 2016], y ∈ [1152, 1248]`: requires `0x19A9 == 4` + holding Right -> Zevo Toys elevator intermission (dismiss with `START`) -> Level 3: The Warehouse.
- **Level 3 (`mp = 82:DC19`, 10×8 screens, `solid_thresh = 0x0199`, `hi_thresh = 0x027C`, bounds `20..2536, 52..2020`):**
  - 6 Security Cameras (`cam_def_init = [12, 13, 8, 10, 13, 19]`, `cam_tank_thresh = [3, 3, 0, 3, 3, 3]`, 75 total defenders); trigger table `$8F:B3BC`, callbacks `$8F:B323`, spawn table `$83:DF4A`.
  - Cameras & poles: Cam 0 top-wall `(504, 128)` pole `y=60`; Cam 1 top-wall `(2040, 128)` pole `y=60`; Cam 2 mid-right alcove `(2200, 940)` pole `(2192, 896)` (0 inner tanks); Cam 3 freestanding `(632, 1196)` pole collider `88:EDE8` covering `x=610..670, y=1160..1197` (approach from south `(640, 1218)` + `U`); Cam 4 bottom-wall `(504, 1896)` pole `y=1996`; Cam 5 bottom-wall `(2040, 1896)` pole `y=1996`.
  - Key respawn anchors: `R5 = (2048, 1536)` (used for Clean refill prior to engaging Cam 5, since dying resets unfinished cameras' `cam_defenders`).
  - Exit Door callback `$8F:B3A1`: after `0x19A9 == 6` (`cams_destroyed == 6`), wait for main tilemap reload (`map_h == 8` after minigame exit) and walk into the bottom-right Warehouse exit door -> Zevo Toys elevator intermission -> Level 4: The Manhattan Model (`Stage4.state`, `lives=6`, `power=5`, `fuel=16`).

## Level 4 (The Manhattan Model) & Ending Mechanics (ROM-verified)

- **Map (`mp = 83:A8BE`, 112×1 screens = 28,672 px wide):**
  - Side-scrolling aerial airplane stage constructed from 17 screen templates (`0..16`, `base_scr = 4`, sky tile `0x0168`; all other non-zero tiles in rows `4..27` are solid buildings/landmarks; screen `111 = scr_id 16` is the General Zevo Command Center wall at `x = 28,624`).
  - Controls: `U`/`D` climb/dive (`y ∈ [38, 176]`, ~2.2 px/f), `A` throttle up (~3.5 px/f), `B` brake (~1.0 px/f).
  - Battery (`$188E`, `0..16` pips): drains over time (~95 f/pip; `0` sets `$1AB7 = 0x20` stall/crash). Fly through `81:A31F`/`81:A3F7` Red Recharging Coils at safe tunnel `y ∈ [170, 176]` (top metal rim `y <= 164` is solid) while holding `B` to recharge `$188E -> 16`.
  - Enemies & hazards: `81:A470` green helicopters flying left (`hp ∈ 0..3` selects speed `vx ∈ [-2..0]`); `81:A71B` rooftop landmark objects.
- **Command Center Shutdown & Ending:**
  - Reaching `x = 28,624` triggers `$1AA9: 0 -> 1 -> 2` (Leslie victory cutscene over General Zevo) -> `$1AA9 = 11` (Zevo Command Center DOS terminal) -> `$1AA9 = 14`, `mp = 80:D344` (`"COMPUTER SURRENDERS! EXITING TO DOS... >>*** GAME OVER *** SECURITY DIAGNOSTICS FINAL SCORE: 172400 >PRESS START TO PLAY AGAIN..."`).
