# Game Dossier — Toys: Let the Toy Wars Begin! (SNES)

> 0-CPU upfront research dossier following `.agents/skills/game-dossier/SKILL.md`.
> Every RAM address is tagged `[sourced]` (from external docs/cheats, not yet confirmed
> in our emulator) or `[emulator-verified]` (confirmed in a trace on our exact ROM).

---

## 1. Target contract & shortest Clean Any% route

- **Title:** *Toys: Let the Toy Wars Begin!* (1993, Imagineering / Absolute Entertainment, SNES)
- **ROM target:** USA release (`roms/Super Nintendo/Toys - Let the Toy Wars Begin!.zip` -> `Toys - Let the Toy Wars Begin!.smc`, 1,049,088 bytes = 1 MiB + 512-byte SMC copier header; SHA-1/SHA-256 recorded in `docs/STATUS.md` and `custom_integrations/Toys-Snes/rom.sha` after extraction).
- **Start condition:** Cold power-on (`retro.State.NONE`), default 1P settings, zero RAM writes, zero save-state loads during playback (**Clean / Bronze**).
- **Completion predicate:** Ending sequence & credits after clearing Level 4 (The Manhattan Model / General's Command Center) — exact ending/credits game-mode byte and settle window to be locked in trace.
- **No known legal warps / stage-select passwords:** No documented stage-select password or warp shortcut exists for SNES *Toys* (only an alternate "Special Thanks" intro text easter egg at the Absolute Entertainment logo — source: [GameSpot](https://www.gamespot.com/)).
- **Shortest Clean Any% route (4 main stages + aerial/flight transitions):**
  1. **Boot / Intro / Title -> Level 1: The Toy Factory** (isometric floor with Toymaking Machine carousels, floor toy boxes, patrolling War Toys, and elephant-head Security Cameras).
     - Clear all defending War Toys around each Security Camera zone, then approach the camera and spray water into its open mouth to disable it.
     - Complete the level exit / aerial transition once all Security Cameras are shut down.
  2. **Level 2: The Cafeteria** (isometric mess hall with Food Counter dispensers, tighter table/counter geometry, patrolling War Toys, and Security Cameras).
  3. **Level 3: The Warehouse** (isometric storage bays with Power Roller Tracks dispensers, longer lines of sight, patrolling War Toys, and Security Cameras).
  4. **Level 4: The Manhattan Model** (aerial toy airplane / skyline sequence where Leslie pilots the pulley-rigged toy plane through miniature Manhattan, dodging enemy fire and passing through recharging coils to reach and shut down General Leland Zevo's Command Center -> Ending / Credits).
  - *Note:* Public sources disagree slightly on whether flying segments occur between every stage or primarily as Level 4 (Manhattan Model) — verify exact stage progression structure during Level 1 clear.

Primary references:
- Instruction manual & level/control breakdown: VideoGameManual (`videogamemanual.com`, *Toys* SNES manual)
- Cheat / PAR WRAM map: Almar's Guides (`almarsguides.com`, *Toys* SNES Pro Action Replay codes), GameGenie.com (`gamegenie.com`)
- Overview & stage list: Wikipedia (*Toys (video game)*), Sega-16, YouTube SNES longplays

---

## 2. Sourced & verified RAM map

SNES WRAM bank `$7E` maps to offset `0x0000..0x1FFFF` in normalized 128 KiB WRAM.
All addresses below are initially `[sourced]` from USA Pro Action Replay codes (`almarsguides.com`) and must be verified on our ROM in Stage 2.

| Address | Width / Sign | Meaning | Tag | Source / Evidence |
|---|---|---|---|---|
| `0x0002` | `u8` | Low frame counter | `[emulator-verified]` | Stage 2 idle trace |
| `0x0004`–`0x0005` | `u16` | SNES JOY1 button mirror | `[emulator-verified]` | Button-diff trace |
| `0x0048`–`0x004A` | `u24` | LoROM pointer to screen-template grid (`8B:8EBA` in Level 1) | `[emulator-verified]` | Disasm `$82:9F4E` + Level 1 A* |
| `0x0067` / `0x0069` | `u16` | Camera follow target X / Y | `[emulator-verified]` | Directional trace |
| `0x022A` / `0x022C` | `u16` | Player (Leslie) world X / Y (feet; starts `(120, 910)`) | `[emulator-verified]` | Directional trace & A* run |
| `0x026B` | `s16[20]` | Entity camera owner byte offset (`0,2,4,6,8,10`; `-1`=none) | `[emulator-verified]` | Disasm `$80:AD91` + combat trace |
| `0x0A39` / `0x0A3B` | `u8` | Map height / width in 256 px screens (Level 1 = `6` x `10`) | `[emulator-verified]` | Disasm `$82:9F4E` |
| `0x0A4D` / `0x0A55` | `u16` | BG scroll X / Y | `[emulator-verified]` | Movement trace |
| `0x1110` / `0x1138` / `0x1160` | `u16[20]` | 20-slot SoA active entity table: World X / Y / Z (stride 2 B) | `[emulator-verified]` | Entity dump & peanut ballistics trace |
| `0x14A8` / `0x14D0` | `u16[20]` | Entity handler PC / bank (`0x0082` = inactive slot) | `[emulator-verified]` | Entity dump + ROM disasm |
| `0x15EC` | `u16[20]` | Enemy HP (Jeep guard = 10 HP, decremented at `$88:B1F0`) | `[emulator-verified]` | Disasm `$88:B1F0` + Jeep kill trace |
| `0x168C` | `u16` | Lives (starts at `5`) | `[emulator-verified]` | PAR `7E168C06` + death FailurePack |
| `0x168E` | `u16` | Player POWER / health pips (`0..5`; PAR called it invuln) | `[emulator-verified]` | PAR `7E168E06` + damage trace |
| `0x186E` | `u16` | Active selected toy byte offset (`slot * 2`; `22` = Peanut Gun) | `[emulator-verified]` | Disasm `$82:D815` + duck pickup |
| `0x1870`–`0x188E` | `s16[16]` | 16-slot toy ammo table (`-1` locked, `0x3FFF` Peanut Gun infinite; slot order verified from ROM string table: No Toy, Traffic Cop, Race Car, Wind-Up Duck, Spinning Top, Bowling Ball, Flying Disk, Tomato, Water Balloon, Custard Pie, Pie Tin, Peanut Gun, Toy Chef, Football Player, Toy Elephant, Airplane) | `[emulator-verified]` | PAR codes + ROM string table + trace |
| `0x18E8` | `u16` | Pause screen flag (`0`=live, `1`=Status/Active Defenders screen) | `[emulator-verified]` | START probe |
| `0x1905` | `u16` | Solid wall tile ID threshold (`0 < tid < 0x2F` solid in L1) | `[emulator-verified]` | Disasm `$8E:8388` + A* trace |
| `0x191B`–`0x1921` | `u16[4]` | World bounds `min_x`, `max_x`, `min_y`, `max_y` (`20, 2536, 56, 1508`) | `[emulator-verified]` | Disasm `$8E:8355` + trace |
| `0x19A9` / `0x19EB` | `u16` | Cameras destroyed / Total cameras in level (`0..6` in L1) | `[emulator-verified]` | Disasm `$80:AD69`, `$88:F1B8` |
| `0x19AB` / `0x19BB` / `0x19CB` / `0x19DB` | `u16[8]` | Per-camera status (`0..3`), initial defenders (`[8,9,8,8,9,9]`), live defenders, tank-wake threshold (`[3,3,3,3,3,3]`) | `[emulator-verified]` | Disasm `$80:AD91` + Jeep kill (`8->7`) |
| `0x02000`–`0x15FFF` | `u16[]` | WRAM 32x32-tile screen buffers (BG1 walls/carousels & BG2 floor) | `[emulator-verified]` | Disasm `$82:9F4E` + Level 1 A* |
| `unknown` | `u8`/`u16` | Security Camera water-spray minigame mode, water meter, mouth hitbox | `unknown — verify in trace` | Next milestone after Camera 1 clear |
| `unknown` | `u8`/`u16` | Level ID / Level 4 Manhattan Model flight & ending/credits flags | `unknown — verify in trace` | Pending Levels 2–4 |

---

## 3. Boss / encounter state machines & safe strats

1. **Security Cameras (Levels 1–3 objective nodes):**
   - Elephant-head cameras mounted on poles surrounded by floor hazard lines and defended by guard toys (tanks, helicopters, soldiers, jack-in-the-boxes).
   - Must clear defending toys or survive long enough to enter the camera confrontation mode.
   - In the **Security Camera confrontation** sub-game: D-pad aims the water stream, **A** shoots water into the elephant's open mouth; running out of water costs a life.
   - Safe strat: track water meter & mouth-open state in WRAM; burst A only when aimed inside the open-mouth hitbox.

2. **War Toy patrols & Combat Helicopters:**
   - Ground military toys patrol isometric corridors; aerial helicopters require anti-air / lobbed toys (e.g., Water Balloons).
   - Resource management: restock from floor boxes (cycle desired toy with **L/R** before touching the box) or Level dispensers (Toymaking Machine / Food Counter / Power Rollers).

3. **Aerial / Toy Airplane sequence (Level 4: Manhattan Model / inter-stage flights):**
   - Pseudo-3D / skyline flight where **UP** rises and **DOWN/LEFT/RIGHT** steer around skyscrapers and enemy fire.
   - Must fly through recharging coils to maintain plane energy while advancing toward General Leland Zevo's Command Center.

---

## 4. Known control & emulator quirks

- **Isometric movement:** 8-way D-pad movement maps to isometric floor axes (verify exact cardinal vs diagonal motion vectors in trace — many SNES isometric games map U/D/L/R directly to the 45-degree isometric axes or standard screen axes).
- **Button layout (manual + verify in trace):**
  - **L / R:** Cycle selected Toy Inventory slot (important before touching floor boxes so the refill goes to the desired toy).
  - **A / B / Y / X:** Fire / deploy selected toy, jump / throw, or interact — verify exact per-button mapping on Level 1 frame 0.
  - **Camera confrontation mode:** D-pad aims water stream; **A** fires water.
  - **Airplane mode:** **UP** climbs; **DOWN/LEFT/RIGHT** steer.
- **Rising-edge vs level-triggered:** Menu Start/A presses and toy deployment buttons likely require rising-edge releases — verify in boot & movement trace.
- **SMC 512-byte header:** The zip contains `Toys - Let the Toy Wars Begin!.smc` (1,049,088 bytes = 1 MiB + 512-byte copier header). `stable-retro` and `SnesFastFactory` (`fastcore`) handle SNES ROMs; verify whether `fastcore` strips 512-byte SMC headers identically to `stable-retro` and verify `skip_dsp=True` WRAM parity on cold boot.

---

## 5. Open questions for a single `<10s` verification trace

1. **Boot sequence:** Exact frame counts and button presses (`Start` / `A` / `B`) from cold power-on (`retro.State.NONE`) to the first controllable frame of Level 1 (The Toy Factory), and whether there is a difficulty/options menu.
2. **Core & `skip_dsp` parity:** Confirm `Toys-Snes` loads cleanly in `stable-retro` AND `SnesFastFactory(skip_dsp=True)` matches `stable-retro` WRAM bit-for-bit.
3. **Verify `[sourced]` PAR addresses:** Check `0x168C` (lives), `0x168E` (invuln), and `0x1872..0x188E` (toy inventory counts) during Level 1 idle, toy use, and pickup.
4. **Discover core player & mode addresses:** Through a short scripted directional + button probe (`U`, `D`, `L`, `R`, `A`, `B`, `X`, `Y`, `L`, `R`), identify:
   - Player X, Y (and Z/height if any), facing, state/pose
   - Camera / scroll X, Y
   - Game mode / stage ID / frame counter
   - Selected toy slot & active button effects (jump, shoot, throw, cycle, pause/map)
   - Security camera count / HP / water meter / entity pool base address
5. **Visual inspection:** Capture screenshots at title, level intro, Level 1 start, after walking, and after firing/cycling toys to understand the HUD, isometric axes, and room layout.
