# Game Dossier — Teenage Mutant Ninja Turtles II: The Arcade Game (NES)

- **Integration:** `TeenageMutantNinjaTurtlesII-Nes` (`nes/tmnt_ii`)
- **ROM target:** `roms/Nintendo/NES/Teenage Mutant Ninja Turtles II - The Arcade Game.zip` (USA, NTSC-U)
- **Emulator parity:** `stable-retro` (`fceumm`, 9-button NES layout) / `NesFastFactory` (frame-exact parity)
- **Research basis:** 0-CPU upfront dossier compiled from local verified instrumentation (`ram.py`, `docs/ram_map.md`, `retro_harness/nes_tas/tapes.json`) and primary external sources (ROM Detectives Wiki, GameHacking.org, Almar's Guides, Romhacking.net, StrategyWiki, GameFAQs, TASVideos #571M).

---

## 1. Target Contract & Shortest Clean Any% Route

### Evaluation Contract

| Field | Specification |
|---|---|
| **Goal** | 1-Player Clean Any% full-game clear from cold power-on (`retro.State.NONE`) through Scenes 1–11 (Fire Building → Technodrome / Shredder) to Ending & Staff Credits |
| **Runtime / Intervention class** | `Bronze / Clean` — read-only RAM observation, **0** RAM writes, **0** mid-run save-state loads, pure 9-button NES controller inputs |
| **Turtle selection** | **Leonardo** (`0x0033 = 0x00`, default cursor, saves menu frames) or **Donatello** (`0x0033 = 0x02`, used in [TASVideos #571M](https://tasvideos.org/571M)). In TMNT II (NES), all four turtles share **identical reach, speed, and damage** ([GameFAQs](https://gamefaqs.gamespot.com/nes/587689-teenage-mutant-ninja-turtles-ii-the-arcade-game), [TheTechnodrome](https://forums.thetechnodrome.com/)), unlike TMNT I (NES). |
| **Built-in title-screen codes** | **Stage Select** (`Down×5, Right×7, B, A, Start`) and **Combined Lives + Stage Select** (`B, A, B, A, Up, Down, B, A, Left, Right, B, A, Start` for 1P) are **DISALLOWED** for Clean full-game clears — warping directly to late scenes bypasses mandatory progression (`docs/FULL_RUN_PROCESS.md`, `docs/BENCHMARK_SPEC.md`).<br>**9-Extra-Lives code** (`Up, Right×2, Down×3, Left×4, B, A, Start`, setting `0x004D = 0x09` for 10 total lives) is pure controller input with **zero progression skip**, directly analogous to the Konami 30-life code accepted under `Bronze / Clean` in `nes/contra/docs/STATUS.md`. **Policy:** disclose explicitly if used for M7/M8 reliability; standard [speedrun.com](https://www.speedrun.com/) Any% disallows all title codes (default 3 lives + 3 continues at `0x03D3`), which remains the stricter stretch target. |
| **Completion predicate** | Conjunction: Scene reaches final Technodrome Core (`0x0042` = final scene), real Shredder defeated (`0x056F == 0`), ending/credits phase entered (exact mode/credits byte to confirm in Section 5), held across a ≥180-frame settle window. |
| **Reference duration** | [TASVideos #571M](https://tasvideos.org/571M) (`00571-teenagemutantninjaturtles2-nes-baxter.fcm`, verified in `retro_harness/nes_tas/tapes.json` to reach credits on our ROM dump): **97,405 frames** (~27m 03.4s @ 60fps). Typical human Any% RTA: ~30–35 min (~108k–126k frames). |

### Shortest Clean Any% Route (Scenes 1–11)

TMNT II (NES) is strictly linear with no legal warps or skippable detours. The 7 named Scenes split into **11 sub-scenes** tracked by `0x0042` (`1–11` in `retro_harness/nes_tas/tapes.json`, matching Stage Select indices `0x00–0x0A` on [GameHacking.org](https://gamehacking.org/)). Every screen-lock wave must be cleared before the camera unlocks.

| Sub-Scene (`0x0042` est.) | In-Game Scene Title / Area | Mandatory Boss | Key Hazards / Notes |
|---|---|---|---|
| **1** | **Scene 1:** *Fire! We Gotta Get April Out!!* (Burning Apartment) | **Rocksteady** | Fire floor along bottom Y-edge (do not hold `DOWN`); falling debris; Roadkill Rodney mini-encounters. |
| **2** | **Scene 2 (Part 1):** *C'mon After That Shredder Creep!!* (NYC Streets) | **Bebop** | Hydrants, rolling manhole covers, traffic/cars, Foot Soldiers from both edges. |
| **3** | **Scene 2 (Part 2):** NYC Sewers | **Baxter Stockman (Human)** | Sewer hazards, Mousers dropped during boss fight. |
| **4** | **Scene 3 (Part 1):** *Let's Melt Snow and Rebuild N.Y. City* (Snowy Central Park — *NES exclusive*) | **Tora** | Ice/snow projectiles, slippery/cluttered waves, exclusive NES boss. |
| **5** | **Scene 3 (Part 2):** Parking Garage | **Baxter Stockman (Fly)** | Replaces arcade Bebop+Rocksteady garage fight ([StrategyWiki](https://strategywiki.org/wiki/Teenage_Mutant_Ninja_Turtles_(arcade)/Versions)); boss HP uses **`0x0571`**. |
| **6** | **Scene 4:** *Let's Get to That Secret Factory!!* (Highway / Skateboard) | *(None — transition)* | High-speed auto-scrolling skateboard sequence; jump obstacles and clear Foot Soldiers / helicopters. |
| **7** | **Scene 5:** *C'mon Let's Bust This Joint!!* (Secret Factory / Underground) | **Granitor** | Industrial traps, lasers, heavy Foot Clan waves. |
| **8** | **Scene 6:** *Let's Defeat the Enemy's Ninja Magic!!* (Dojo — *NES exclusive*) | **Shogun** | Sliding doors, bamboo/ceiling traps, teleporting/magic Foot enemies. |
| **9** | **Scene 7 (Part 1):** *We Gotta Find the Technodrome!!* (Technodrome Entry) | **General Traag** | Heavy turret/laser hazards and elite Foot guards. |
| **10** | **Scene 7 (Part 2):** Inside the Technodrome | **Krang** (Android Body) | Highest boss HP (`220`); tight spacing and counter-punches. |
| **11** | **Scene 7 (Part 3):** Technodrome Core | **Shredder** → **Ending / Credits** | Dual-Shredder clone mechanic + one-hit-kill de-mutate helmet beam. |

> *Note:* Exact mapping of `0x0042` values (`1–11` vs `0–10`) across sub-scenes 4–11 (specifically where the Skateboard vs Factory vs Garage scene boundaries increment `0x0042`) must be confirmed in the single `<10s` verification trace (Section 5).

---

## 2. Sourced & Verified RAM Map

Every row is tagged `[emulator-verified]` (confirmed in `nes/tmnt_ii/ram.py`, `docs/ram_map.md`, or `retro_harness/nes_tas/tapes.json` on our ROM) or `[sourced]` (external primary docs, pending trace verification). Undocumented fields are explicitly marked `unknown — verify in trace`.

> **Offline primary reference:** MetHy's *TMNT2 - Ram Map* (2021-02-11) is archived on [ROMhacking.net](https://www.romhacking.net/) (not plaintext-indexed online); the addresses below come from verified probes plus [ROM Detectives Wiki](https://www.romdetectives.com/Wiki/index.php?title=Teenage_Mutant_Ninja_Turtles_II:_The_Arcade_Game_(NES)_-_RAM), [GameHacking.org](https://gamehacking.org/), and [Almar's Guides](https://www.almarsguides.com/).

| Address | Width / Sign | Meaning | Tag | Source / Evidence |
|---|---|---|---|---|
| `0x0025` | `u8` | Option / hidden Stage Select enable flag (`0x81` unlocks Stage Select after turtle choice) | `[sourced]` | [GameHacking.org](https://gamehacking.org/), [Almar's Guides](https://www.almarsguides.com/) |
| `0x0033` | `u8` | P1 selected Turtle ID (`0x00`=Leo, `0x01`=Mike, `0x02`=Don, `0x03`=Raph) | `[sourced]` | [ROM Detectives Wiki](https://www.romdetectives.com/Wiki/index.php?title=Teenage_Mutant_Ninja_Turtles_II:_The_Arcade_Game_(NES)_-_RAM) |
| `0x0034` | `u8` | P2 selected Turtle ID (`0x00`–`0x03`) | `[sourced]` | [ROM Detectives Wiki](https://www.romdetectives.com/Wiki/index.php?title=Teenage_Mutant_Ninja_Turtles_II:_The_Arcade_Game_(NES)_-_RAM) |
| `0x0042` | `u8` | Current Scene / Stage ID (`1–11` during gameplay; also Stage Select highlighter `0x00–0x0A`) | `[emulator-verified]` | `retro_harness/nes_tas/tapes.json`; [GameHacking.org](https://gamehacking.org/) |
| `0x004D` | `u8` | P1 reserve Lives remaining (HUD `BEST`/lives; `0x09` with 9-extra-lives code) | `[emulator-verified]` | `nes/tmnt_ii/ram.py`, `docs/ram_map.md`, [ROM Detectives Wiki](https://www.romdetectives.com/Wiki/index.php?title=Teenage_Mutant_Ninja_Turtles_II:_The_Arcade_Game_(NES)_-_RAM) |
| `0x004E` | `u8` | P2 reserve Lives remaining | `[sourced]` | [ROM Detectives Wiki](https://www.romdetectives.com/Wiki/index.php?title=Teenage_Mutant_Ninja_Turtles_II:_The_Arcade_Game_(NES)_-_RAM) |
| `0x0091` | `u8` | P1 knockdown hit counter (`0x00` = standing / prevents ground knockdown) | `[sourced]` | [ROM Detectives Wiki](https://www.romdetectives.com/Wiki/index.php?title=Teenage_Mutant_Ninja_Turtles_II:_The_Arcade_Game_(NES)_-_RAM) |
| `0x0092` | `u8` | P2 knockdown hit counter | `[sourced]` | [ROM Detectives Wiki](https://www.romdetectives.com/Wiki/index.php?title=Teenage_Mutant_Ninja_Turtles_II:_The_Arcade_Game_(NES)_-_RAM) |
| `0x0093` | `u8` | P1 invulnerability / iframes status timer (nonzero = invincible) | `[sourced]` | [GameHacking.org](https://gamehacking.org/), [Almar's Guides](https://www.almarsguides.com/) |
| `0x0094` | `u8` | P2 invulnerability / iframes status timer | `[sourced]` | [GameHacking.org](https://gamehacking.org/), [Almar's Guides](https://www.almarsguides.com/) |
| `0x0200–0x02FF` | `64×4 u8` | NES OAM sprite shadow buffer (`Y, tile, attr, X`, stride 4); Leo play band ~Y `100–175` | `[emulator-verified]` | `nes/tmnt_ii/ram.py`, `docs/ram_map.md` |
| `0x03D3` | `u8` | Continues remaining (default `0x03`) | `[sourced]` | [ROM Detectives Wiki](https://www.romdetectives.com/Wiki/index.php?title=Teenage_Mutant_Ninja_Turtles_II:_The_Arcade_Game_(NES)_-_RAM), [GameHacking.org](https://gamehacking.org/) |
| `0x03F0` | `u8` | P1 Score / Kill counter (`PTS` low byte; `+1` per Foot Soldier kill) | `[emulator-verified]` | `nes/tmnt_ii/ram.py`, `docs/ram_map.md` |
| `0x03F1–0x03F2` | `2×u8` | P1 Score / `PTS` upper bytes (P2 score at `0x03F3–0x03F5`) | `[sourced]` | [GameHacking.org](https://gamehacking.org/), [Almar's Guides](https://www.almarsguides.com/) |
| `0x0568` | `u8` | P1 Hit Points / Health (`0x00`–`0x3C` = `0`–`60` decimal; starts at `60`) | `[emulator-verified]` | `nes/tmnt_ii/ram.py`, `docs/ram_map.md`, [ROM Detectives Wiki](https://www.romdetectives.com/Wiki/index.php?title=Teenage_Mutant_Ninja_Turtles_II:_The_Arcade_Game_(NES)_-_RAM) |
| `0x056A` | `u8` | P2 Hit Points / Health (`0x00`–`0x3C`) | `[sourced]` | [ROM Detectives Wiki](https://www.romdetectives.com/Wiki/index.php?title=Teenage_Mutant_Ninja_Turtles_II:_The_Arcade_Game_(NES)_-_RAM) |
| `0x056F` | `u8` | **Enemy slot 0 HP** & **standard Boss HP** (Rocksteady, Bebop, Baxter Human, Tora, Granitor, Shogun, Traag, Krang, Shredder) | `[sourced]` | [ROM Detectives Wiki](https://www.romdetectives.com/Wiki/index.php?title=Teenage_Mutant_Ninja_Turtles_II:_The_Arcade_Game_(NES)_-_RAM), [GameHacking.org](https://gamehacking.org/) |
| `0x0571` | `u8` | **Enemy slot 1 HP** & **Fly Baxter HP** (unique boss slot exception; likely Shredder clone HP slot as well) | `[sourced]` | [ROM Detectives Wiki](https://www.romdetectives.com/Wiki/index.php?title=Teenage_Mutant_Ninja_Turtles_II:_The_Arcade_Game_(NES)_-_RAM), [GameHacking.org](https://gamehacking.org/) |
| `0x056F, 0x0571, 0x0573, 0x0575, 0x0577, 0x0579` | `6×u8` (stride `+2`) | Enemy HP table across 6 active enemy slots (odd bytes starting at `0x056F`; setting to `0x00` kills enemy in 1 hit) | `[sourced]` | [GameHacking.org](https://gamehacking.org/), [Almar's Guides](https://www.almarsguides.com/) |
| `unknown — verify in trace` | `u8` / `u16` | **Player X, Y (depth), Z (jump altitude), facing, action/attack state** (currently approximated via OAM band in `ram.py`) | `unknown` | Verify in `<10s` trace (likely parallel entity arrays in `$0400–$06FF` matching stride `+2` at `$0568/$056A`) |
| `unknown — verify in trace` | `u16` / `u8` | **Camera / scroll X**, **screen-lock / wave-lock ("GO!") flag**, remaining enemies in wave | `unknown` | Verify in `<10s` trace |
| `unknown — verify in trace` | `6×struct` | **Enemy slot parallel arrays:** active flag, enemy/pickup type ID (including Pizza ID), X, Y (depth), Z (altitude), facing, AI/invuln state | `unknown` | Verify in `<10s` trace alongside `0x056F + 2*i` |
| `unknown — verify in trace` | `u8` | **Game mode / ending / credits flag** (beyond `0x0042`) & **Shredder helmet-off / clone ID byte** | `unknown` | Verify in `<10s` trace |
| `unknown — verify in trace` | `u8` | **RNG seed / global frame counter / lag-frame counter** | `unknown` | Verify in `<10s` trace |
| `N/A (2.5D belt-scroller)` | bounds | **Walkable Y-band `[Y_min, Y_max]`** per scene rather than a 2D WRAM tilemap grid (not applicable to `retro_harness.tilemap` except per-scene floor/fire-band bounds) | `unknown` | Verify Y bounds & Stage 1 fire-floor threshold in trace |

---

## 3. Boss State Machines & Safe Strats

### Player Attack Damage & Efficiency (NES)

| Attack | Input | Damage | Self-HP Cost | Notes |
|---|---|---:|---:|---|
| Regular weapon strike | `B` | **2 HP** | **0** | Standard Foot Soldier = **4 HP** (2 hits); slow & punishable vs bosses ([GameFAQs](https://gamefaqs.gamespot.com/nes/587689-teenage-mutant-ninja-turtles-ii-the-arcade-game)). |
| Jump Kick | `A` then `B` (+ `L`/`R`) | **3 HP** | **0** | **Primary boss tool:** mobile, interrupts/stunlocks bosses, avoids counter-attacks ([GameFAQs](https://gamefaqs.gamespot.com/nes/587689-teenage-mutant-ninja-turtles-ii-the-arcade-game)). |
| Special Attack | `A+B` simultaneously | **4 HP** | **0** | **Free in TMNT II (NES)** (HP drain was introduced in TMNT III; [Take on the NES Library](https://takeontheneslibrary.com/)). One-shots 4-HP Foot Soldiers; higher damage vs bosses but longer recovery lag if whiffed. |

### Universal Reactive Boss Pattern

Never approach a boss head-on along the same horizontal Y-plane (`|ΔY| < 16`). Approach diagonally from above or below (`|ΔY| ≈ 24–40`), snap onto the boss's Y-plane as you launch a **jump kick (`A`→`B`)** (or `A+B` special during clear recovery windows), and immediately peel off vertically (`UP` or `DOWN`) on landing before the boss counter-attacks.

### Mandatory Boss Breakdown (1P Mode)

| # | Boss | Scene | HP (1P, `[sourced]`) | HP Addr | Attacks & Telegraphs | Safe Reactive Policy Strat |
|---|---|---|---:|---|---|---|
| 1 | **Rocksteady** | 1 (Fire Building) | **60** (`0x3C`) | `0x056F` | Machine-gun bursts along X-axis; horizontal bull-charge; close punch. | Stay off-axis (`|ΔY| ≥ 24`), bait gun/charge, intercept recovery with jump-kick (`20` hits) or `A+B` (`15` hits), peel vertically. |
| 2 | **Bebop** | 2-1 (Streets) | **68** (`0x44`) | `0x056F` | Expanding laser/energy rings; aggressive horizontal charge. | Never line up horizontally at range; dodge charge vertically, chain timed jump-kicks (`23` hits) from diagonal flanks, disengage after each landing. |
| 3 | **Baxter Stockman (Human)** | 2-2 (Sewers) | **100** (`0x64`) | `0x056F` | Hovering vehicle stays elevated (unhittable at apex) and drops Mousers. | Prioritize clearing Mousers immediately (`A+B` one-shots); stay clear of drop point directly underneath; jump-kick Baxter as his pod dips to strike height. |
| 4 | **Tora** *(NES-only)* | 3-1 (Snow Park) | **70–110** *(sources split: `70` RHDN vs `110` GameFAQs — verify)* | `0x056F` | Throws ice chunks / blizzard blasts; fast lunging swipes & charges. | Keep mid-screen (never cornered); shift Y-axis to bait charge/throw, counter flank with jump-kick, immediately break Y-alignment. |
| 5 | **Baxter Stockman (Fly)** | 3-2 (Parking Garage) | **80** (`0x50`) | **`0x0571`** | Flies across arena, dive-bombs, fires glue/shots and spawns small bugs. | Track `0x0571` (not `0x056F`!); wait for descent/hover near turtle Y-plane, land single jump-kick, peel vertically before counter-dive. |
| 6 | **Granitor** | 5 (Factory) | **150–190** *(sources split: `150` GameFAQs vs `0xBE`=190 RHDN — verify)* | `0x056F` | Laser shots, rock throws, transforms into rolling boulder / emerges from ground. | Hug top or bottom Y-edge while rolling/shooting; step in as he stands/recovers, hit with `A+B` special (4 HP) or jump-kick, retreat before next roll. |
| 7 | **Shogun** *(NES-only)* | 6 (Dojo) | **80** (`0x50`) | `0x056F` | Long-reach naginata/sword sweep, horizontal fire breath, detachable floating head. | Never stand directly in front of fire breath; wait for sword/flame end-lag, approach diagonally for jump-kick, dodge floating head vertically. |
| 8 | **General Traag** | 7-1 (Technodrome Entry) | **150–160** (`0x96`–`0xA0`) | `0x056F` | Hurls fiery rock chunks, breathes fire, sheds/splits rock fragments. | Continuous vertical strafing avoids fireballs/rocks; punish post-throw recovery with hit-and-run jump-kicks; adapt spacing if he shrinks/splits. |
| 9 | **Krang (Android)** | 7-2 (Technodrome Interior) | **220** (`0xDC`) | `0x056F` | Eye lasers, rocket punch, fast close-range counter-punch & kick. | **Highest HP & strongest anti-air:** punishes reckless jump-kick spam. Stay at mid-range off-axis to bait eye beam or rocket punch, slip to his back/flank for 1 hit, and disengage immediately. |
| 10 | **Shredder** *(Final Boss)* | 7-3 (Technodrome Core) | **176** (`0xB0`) + clone HP | `0x056F` *(clone likely `0x0571`)* | Creates a clone (2 Shredders active), turns invisible/teleports, slashes, and fires a **one-hit-kill / de-mutate helmet lightning beam**. | **Helmet/Clone Rule (critical):** Strike both Shredders until one loses its helmet — the first to lose its helmet is the **clone** and loses the beam attack ([Nintendo World Report](https://www.nintendoworldreport.com/), [GameFAQs](https://gamefaqs.gamespot.com/nes/587689-teenage-mutant-ninja-turtles-ii-the-arcade-game)). **STOP hitting the helmetless clone** (killing it makes real Shredder spawn a fresh helmeted clone!). Focus all jump-kicks exclusively on the **helmeted real Shredder**; keep moving vertically while invisible and stay strictly off his Y-axis whenever he pauses to fire the beam. Once real Shredder's helmet drops, finish safely. |

> *Sources for boss HP values:* [GameFAQs TMNT II NES Boss/HP FAQs](https://gamefaqs.gamespot.com/nes/587689-teenage-mutant-ninja-turtles-ii-the-arcade-game), [ROMhacking.net](https://www.romhacking.net/), [ROM Detectives Wiki](https://www.romdetectives.com/Wiki/index.php?title=Teenage_Mutant_Ninja_Turtles_II:_The_Arcade_Game_(NES)_-_RAM).

---

## 4. Known Control & Emulator Quirks

1. **Rising-edge attacks & `A+B` special timing:**
   - `B` (attack) and `A` (jump) are **rising-edge triggered** — holding `B` does not auto-repeat strikes. Always insert at least 1–2 release frames between strikes.
   - Pressing **`A+B` simultaneously** triggers the 4-HP Special Attack (0 self-damage). Pressing `A` first and `B` mid-air (with `LEFT`/`RIGHT`) triggers the 3-HP Jump Kick. Because both rely on rising edges, never leave `B` held across a jump initiation when trying to trigger `A+B`.
2. **Lag frames eat single-frame inputs:**
   - NES 8-sprites-per-scanline overload causes heavy sprite flicker and frequent **lag frames** during 4+ enemy waves and boss fights ([TASVideos #571M](https://tasvideos.org/571M) extensively manipulates lag/RNG). Controller reads are skipped on lag frames — pulse critical presses (`A`, `B`, `A+B`, `START`, menu inputs) for **2–3 frames** (or gate on the engine's non-lag frame counter once mapped).
3. **OAM sprite rotation breaks OAM-only coordinate tracking:**
   - Current `ram.py` estimates Leo's `(sx, sy)` by scanning OAM (`0x0200+`) in Y-band `100–175`. Konami's OAM cycling plus overlapping Foot Soldiers/projectiles in the same Y-band makes this brittle beyond Stage 1 wave 1. Replace with true WRAM player/enemy X/Y/Z addresses immediately after the verification trace.
4. **Right-edge screen-lock stall trap:**
   - Already observed in `AGENTS.md` and `plan.md`: enemies spawn from *both* left and right edges during wave locks. Walking purely `RIGHT` pins the turtle on the right barrier while Foot Soldiers behind (`LEFT`) keep the wave locked forever. Policy must compare nearest active enemy X to player X and turn `LEFT`/`RIGHT` dynamically.
5. **2.5D vertical depth (Y-axis) hitbox alignment:**
   - Horizontal attacks only connect when `|player_y - enemy_y|` is within a tight depth band (estimated ~8–16 px; confirm in trace), while jump altitude (`Z`) clears low floor hazards and intercepts airborne bosses (Baxter Human/Fly). Always align Y-depth before committing to attacks, and intentionally break Y-depth (`|ΔY| ≥ 24`) to dodge projectiles/charges.
6. **Environmental floor hazards & pizza routing:**
   - Stage 1 has a **fire floor at the bottom Y-edge** (`AGENTS.md`: do not hold `DOWN`). Later scenes add manholes, traffic, conveyors, and dojo traps.
   - **Pizza pickups** restore HP toward `0x3C` (60) and appear from destructible props (hydrants, barrels, boxes) or fixed pre-boss spots; reactive policies should prioritize walking over pizza items when `health < 45`.
7. **Opposing D-pad (`L+R`, `U+D`) & core parity:**
   - Avoid opposing D-pad presses (`L+R`, `U+D`) — unnecessary for any Clean strat and can behave inconsistently across NES cores.
   - `NesFastFactory` is verified bit-exact against `stable-retro` (`fceumm`); no SNES-style DSP divergence applies.

---

## 5. Open Questions for a Single `<10s` Verification Trace

Run **one short scripted trace** (cold power-on + Stage 1 combat probe + keyframe inspection of the verified `00571-teenagemutantninjaturtles2-nes-baxter.fcm` tape from `retro_harness/nes_tas/tapes.json`) to settle every remaining unknown before coding the full-game reactive policy:

1. **Player WRAM pose & status:** Locate exact addresses for P1 `world_x` / `screen_x`, `y` (depth), `z` (jump altitude), facing bit, and action/animation state; confirm `[sourced]` addresses `0x0033` (turtle ID), `0x0091` (knockdown counter), `0x0093` (iframes timer), and `0x03D3` (continues) on our USA ROM.
2. **Camera scroll & wave-lock flag:** Locate `camera_scroll_x` (`u16`), the screen-lock / "GO!" scroll-freeze flag, and remaining-enemies-in-wave counter.
3. **Enemy & pickup entity table (`$0300–$06FF`):** Using the confirmed stride-2 HP array at `0x056F, 0x0571, 0x0573, 0x0575, 0x0577, 0x0579`, dump neighboring RAM tables during Stage 1 waves and pizza spawns to map per-slot `active`, `type_id` (Foot Soldier variants, boss IDs, **Pizza pickup ID**), `x`, `y`, `z`, `facing`, and `invuln/state`.
4. **Exact Scene ID (`0x0042`) progression & Credits/Ending predicate:** Log `0x0042` and candidate game-mode bytes at every transition from boot → Scenes 1–11 → Shredder kill → Ending cutscene → Staff Credits (`tapes.json` movie #571M ends at credits on our ROM) to lock exact scene numbering and the M7/M8 completion predicate.
5. **Combat, hitbox, and boss HP reconciliation:**
   - Confirm `A+B` special attack deals `4 HP`, costs `0 HP`, and measure its exact input window + recovery frames vs `A`→`B` jump-kick (`3 HP`).
   - Measure exact vertical depth (`|ΔY|`) hit tolerance and Stage 1 walkable `[Y_min, Y_max]` safe band above the fire floor.
   - Confirm exact 1P boss HP for **Tora** (`70` vs `110`), **Granitor** (`150` vs `190`), **Traag** (`150` vs `160`), Fly Baxter's slot (`0x0571`), and **Shredder's clone slot + helmet-off discriminator byte**.
   - Locate global RNG / NMI frame counter / lag-frame indicator, and confirm exact title-screen frame window where the 9-extra-lives code (`Up, Right×2, Down×3, Left×4, B, A, Start`) sets `0x004D = 0x09`.
