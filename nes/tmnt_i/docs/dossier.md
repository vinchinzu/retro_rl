# Game Dossier — Teenage Mutant Ninja Turtles (NES)

- **Game:** *Teenage Mutant Ninja Turtles* (Konami / Ultra Games, 1989)
- **Workspace:** `nes/tmnt_i` (`TeenageMutantNinjaTurtles-Nes`, `fceumm` via `stable-retro`)
- **Status at compile time:** M1 boot verified (`Level1.state`, ready frame ~419) — see [STATUS.md](STATUS.md) and [ram.py](../ram.py).
- **Compiled:** 0-CPU upfront primary-source research (zero emulator runs).

---

## 1. Target Contract & Shortest Clean Any% Route

### 1.1 ROM Target, Settings & Completion Predicate

| Field | Value | Source |
|---|---|---|
| **ROM Region / Revision** | `Teenage Mutant Ninja Turtles (USA)` — SHA-1 `89adf2d9e453fc7fc491f968495c80c0c4a568d5`, CRC32 `EE921D8E`, NTSC 60 fps | [rom.sha](../custom_integrations/TeenageMutantNinjaTurtles-Nes/rom.sha), [ROM Detectives Wiki](https://romdetectives.com) |
| **Mode / Difficulty** | 1P only; no difficulty select, no password/stage-select menu. Starts on Area 1 overhead map (`Level1.state` at ~frame 419 via [menus.py](../menus.py)). | [STATUS.md](STATUS.md) |
| **Reference TAS Tape** | `01594-teenagemutantninjaturtles-nes-adelikat.fm2` (TASVideos `1594M`, **59,311 frames** ≈ 16m 28.5s, `ends: "credits"`, verified to reach credits on this exact USA ROM). | [tapes.json](../../../retro_harness/nes_tas/tapes.json) |
| **Completion Predicate** | Defeat **Shredder** in Area 6 (Technodrome Control Room) → triggers ending cutscene (Life Transformer Gun / Splinter / Turtles congratulations) → staff **Credits** roll, with `ADDR_GAMEOVER` (`0x009E`) clear. Settle window: confirm credits state persists ≥120 frames. (Exact credits RAM flag to be locked in `<10s` trace.) | [tapes.json](../../../retro_harness/nes_tas/tapes.json), [StrategyWiki Area 6](https://strategywiki.org/wiki/Teenage_Mutant_Ninja_Turtles) |

### 1.2 Legal Shortcuts, Turtle Choice & Subweapon Strategy (Clean Any%)

- **No built-in warps or stage skips:** All 6 Areas (`0x0048` = `0..5`) are strictly sequential and mandatory. Game Genie / RAM edits are illegal under Clean contract.
- **Title-screen RNG manipulation (optional, Clean-legal):** Area 5's Technodrome spawns randomly in 1 of 3 underground tunnels, seeded by the exact frame `START` is pressed on the title screen ([SDA](https://speeddemosarchive.com), [FrostedPears](https://frostedpears.com)). Holding `SELECT` during reset skips the Konami copyright screen, and pressing `START` on specific title frames (e.g., frame 4 of `"PRESS START"` visibility) strongly biases spawn toward the shortest tunnel ("Hole 1"). *Policy recommendation:* still implement fallback checks for all 3 Area 5 tunnels so the policy is seed-independent.
- **Best Turtle — Donatello (Bo Staff):**
  - Longest horizontal and vertical reach (hits enemies through thin floors/ceilings and safely out-ranges bosses) and highest base weapon damage (**15** normal / **16** at ≤50% HP) ([StrategyWiki](https://strategywiki.org/wiki/Teenage_Mutant_Ninja_Turtles), [GameFAQs Whiskra Damage Guide](https://gamefaqs.gamespot.com)).
  - **Low-HP Power Bonus (≤50% HP, i.e., `<= 0x40` / ≤4 bars):** Leonardo, Michelangelo, Donatello, and most subweapons deal boosted damage when HP ≤ 50% (Leo and Mike nearly double). **Exceptions:** Raphael's Sai (flat **9**) and **Boomerang** (flat **16**) receive **no** low-HP bonus ([TASVideos GameResources](https://tasvideos.org/GameResources/NES/TeenageMutantNinjaTurtles), [GameFAQs](https://gamefaqs.gamespot.com)).
  - **Roster / HP budgeting:** Keep Donatello healthy for combat and bosses; swap via `START` to Raphael/Michelangelo/Leonardo to soak unavoidable hazards (especially Area 2 Dam seaweed/electric barriers and Area 4 crushers/chip damage). Losing all 4 turtles triggers Game Over (2 continues exist, restarting the current Area; captured turtles can optionally be rescued in one designated rescue building in Areas 3, 4, and 5).
- **Subweapon Routing — Kiai Scrolls (`0x04`) & Boomerangs:**
  - **Kiai Scrolls** deal **29** damage normal / **32** damage at ≤50% HP — the strongest attack in the game ([TASVideos GameResources](https://tasvideos.org/GameResources/NES/TeenageMutantNinjaTurtles)).
  - **Scroll Farming Detour (highly recommended for reliable Clean reactive policy):** **Area 3 Building D** awards **20 Kiai Scrolls** per visit (enter, climb to 3rd floor, beat mid-boss, drop to grab scrolls; exiting & re-entering respawns them, allowing stacking up to 99 per turtle) ([StrategyWiki Area 3](https://strategywiki.org/wiki/Teenage_Mutant_Ninja_Turtles)). **Area 5 Building B** also provides repeatable Scrolls. Spending ~30–60s farming Scrolls in Area 3 or Area 5 trivializes Giant Mouser, Technodrome Exterior, Area 6 Final Hallway, and Shredder.
  - **Boomerangs** (16 flat damage, returnable) are a useful early-game substitute in Areas 1–3 before Scrolls are farmed.

### 1.3 Shortest Clean Any% Progression (Areas 1–6)

| Split | Area (`0x0048`) | Location & Mandatory Route | Mandatory Items / Objectives | Boss / Clear Trigger | Rough Duration |
|---|---|---|---|---|---|
| 1–2 | `0` (**Area 1**) | **City Streets & Sewers:** Skip immediate starting manhole; dodge Roller Cars (heavy/instant hazard) & street Foot Soldiers; enter required sewer/manhole chain (Manhole D) → **Bebop** → traverse Manholes G→H → enter **Building I** → **Rocksteady** → untie **April O'Neil** ([StrategyWiki Area 1](https://strategywiki.org/wiki/Teenage_Mutant_Ninja_Turtles/Area_1)). | None (optional pizza if low HP; switch to Donatello immediately). | Defeat **Bebop**, defeat **Rocksteady**, touch **April** → Area 2. | ~2.5–3 min |
| 3–4 | `1` (**Area 2**) | **The Dam:** Enter Building A to reach top of Dam → dive underwater → swim memorized shortest loop hitting all **8 bombs** before **2:20 (140 s)** expires ([StrategyWiki Area 2](https://strategywiki.org/wiki/Teenage_Mutant_Ninja_Turtles/Area_2)). | Disarm **8 bombs** (defused bombs persist if a turtle dies and timer resets to 2:20). Use Leo/Raph/Mike as damage sponges. | Disarm 8th bomb → Area 3 (Party Wagon unlocked). | ~2.5 min |
| 5–7 | `2` (**Area 3**) | **NYC / Party Wagon:** Drive van (`A` Vulcan, `B` Missiles, `SELECT` enter/exit). Enter **Building A** (west of start) for **Missiles** → blast Foot Clan road barricades (revisit Building A if more missiles needed) → collect **Ropes** (for rooftop crossings) → *(recommended)* farm **Kiai Scrolls** in **Building D** (20/visit) → drive to **Building J** → sewer to **Manhole K** → climb **Building L** to top floor ([StrategyWiki Area 3](https://strategywiki.org/wiki/Teenage_Mutant_Ninja_Turtles/Area_3)). | **Missiles** (mandatory for roadblocks), **Ropes** (for rooftop gaps), optional **Scrolls** (Building D). | Defeat **Mecha Turtle** (2 phases) → rescue **Master Splinter** → Area 4. | ~3.5–4.5 min |
| 8–9 | `3` (**Area 4**) | **JFK International Airport:** Navigate runway & numbered underpasses: **#1 → #2 → (3-6-8 or 4-5-7) → #9 → runway → #12 → #15 → #17/#18** (optional health #10/#11/#16, rescue #13). Clear conveyor belts and **instant-death Spike Crushers** before boss room ([StrategyWiki Area 4](https://strategywiki.org/wiki/Teenage_Mutant_Ninja_Turtles/Area_4)). | Ropes (if route requires rooftop gap); careful crusher timing. | Defeat **Giant Mouser (Big Mouser)** at end of #18 → Area 5. | ~3–3.5 min |
| 10–11 | `4` (**Area 5**) | **Foot Clan Base (South Bronx, Night):** Pitch-black overworld with searchlight planes. Optional Building A (health/rescue) & Building B (Scrolls). Check **3 underground tunnels** (RNG-placed Technodrome; title-frame manip biases Hole 1) → fight **Technodrome Exterior** ([StrategyWiki Area 5](https://strategywiki.org/wiki/Teenage_Mutant_Ninja_Turtles/Area_5), [FrostedPears](https://frostedpears.com)). | Stock Scrolls (if not already stocked in Area 3). | Destroy **Technodrome** guns & central Eye → enters Area 6. | ~2–3 min |
| 12–13 | `5` (**Area 6**) | **Technodrome Interior:** Pure side-scroll maze (no overworld map; **pickups/pizzas do not respawn**). Take **upper path at first fork (3rd floor)**. Push through **Final Hallway** (Jetpack/Laser Soldiers + drones) **without scrolling backward**, using despawning + Scrolls → enter Control Room ([StrategyWiki Area 6](https://strategywiki.org/wiki/Teenage_Mutant_Ninja_Turtles/Area_6)). | Conserve Donatello & Scrolls for Final Hallway + Shredder. | Defeat **Shredder** → Ending Cutscene & Credits. | ~2.5–3.5 min |

**Total expected Clean duration:** ~16.5 min TAS (59,311 frames in `tapes.json`); ~18–24 min for a Clean reactive policy (including optional Area 3/5 Scroll farm).

---

## 2. Sourced & Verified RAM Map

Tags strictly distinguish `[emulator-verified]` (confirmed in existing repo files/probes on our USA ROM) from `[sourced]` (external primary docs, not yet verified in trace) and `unknown — verify in trace`.

### 2.1 Player, Roster, Inventory & Progression

| Address | Width / Sign | Meaning | Tag | Source / Evidence |
|---|---|---|---|---|
| `0x0048` | `u8` | Current Area index: `0`=Area 1, `1`=Area 2 (Dam), `2`=Area 3 (NYC/Van), `3`=Area 4 (Airport), `4`=Area 5 (Base), `5`=Area 6 (Technodrome). | `[emulator-verified]` | [tapes.json](../../../retro_harness/nes_tas/tapes.json#L19-L22), [GameHacking.org](https://gamehacking.org) (`0048:??`) |
| `0x0077` | `u8` | **Leonardo HP** (`0x00` = captured/dead, `0x80` = 128 max; 8 bars × 16 units; `<= 0x40` triggers ≤50% power bonus). Note: [ram.py](../ram.py#L9) labeled this `ADDR_HEALTH_1` ("selected turtle health") because Leo starts active at 128 on Area 1 map. | `[emulator-verified]` | [ram.py](../ram.py#L9), [data.json](../custom_integrations/TeenageMutantNinjaTurtles-Nes/data.json), [ROM Detectives](https://romdetectives.com) (`0077:80`) |
| `0x0078` | `u8` | **Raphael HP** (`0x00`..`0x80`). | `[sourced]` | [ROM Detectives](https://romdetectives.com), [Almar's Guides](https://almarsguides.com) |
| `0x0079` | `u8` | **Michelangelo HP** (`0x00`..`0x80`). | `[sourced]` | [ROM Detectives](https://romdetectives.com), [Almar's Guides](https://almarsguides.com) |
| `0x007A` | `u8` | **Donatello HP** (`0x00`..`0x80`). | `[sourced]` | [ROM Detectives](https://romdetectives.com), [Almar's Guides](https://almarsguides.com) |
| `0x0073`–`0x0076` | `u8[4]` | **Subweapon type** per turtle: `0x0073`=Leo, `0x0074`=Raph, `0x0075`=Mike, `0x0076`=Don (`0x04` = Kiai Scroll; verify `0x00`–`0x03` for None / Shuriken / Triple Shuriken / Boomerang). | `[sourced]` | [ROM Detectives](https://romdetectives.com) (`0073`–`0076:04`) |
| `0x00A7` | `u8` | **Rope count** (`0x00`..`0x63` = 0..99). | `[sourced]` | [ROM Detectives](https://romdetectives.com) (`00A7:63`) |
| `0x00A8`–`0x00AB` | `u8[4]` | **Subweapon ammo** per turtle: `0x00A8`=Leo, `0x00A9`=Raph, `0x00AA`=Mike, `0x00AB`=Don (`0x00`..`0x63` = 0..99). | `[sourced]` | [ROM Detectives](https://romdetectives.com) (`00A8`–`00AB:63`), [NESWorld](https://nesworld.com) |
| `0x00BB` | `u8` | **Dam underwater countdown timer** (ROM Detectives infinite-time value `0x78`; verify BCD vs binary seconds/minutes split). | `[sourced]` | [ROM Detectives](https://romdetectives.com) (`00BB:78`) |
| `0x00BF` | `u8` | **Party Wagon Missiles count** (`0x00`..`0x63` / `0xFF`). | `[sourced]` | [ROM Detectives](https://romdetectives.com) (`00BF:FF`) |
| `0x0067` | `u8` | Timer / pacing counter (associated with underwater Dam timer tick rate / slowdown codes). | `[sourced]` | [GameHacking.org](https://gamehacking.org) |
| `0x009E` | `i8` / `u8` | **Game Over flag** (`ADDR_GAMEOVER`). | `[emulator-verified]` | [ram.py](../ram.py#L10), [data.json](../custom_integrations/TeenageMutantNinjaTurtles-Nes/data.json) |
| `0x00C2` | `u16` LE | **Score** (`ADDR_SCORE`). | `[emulator-verified]` | [ram.py](../ram.py#L11), [data.json](../custom_integrations/TeenageMutantNinjaTurtles-Nes/data.json) |
| `unknown — verify in trace` | `u8` | **Active turtle index** (`0..3`), **subweapon-selected toggle** (`SELECT`), **captured-turtle bitmask**, **continues remaining** (2 at start). | `unknown — verify in trace` | Not confirmed in public sources |

### 2.2 Unified Object Table (Block 4 `$0400–$04FF` & Block 5 `$0500–$05FF`)

Per [FCEUX NES RAM Mapping Documentation](https://fceux.com) (which uses *TMNT* NES as its textbook example), **all** active entities share a **column-major** structure in Block 4 (`$0400–$04FF`), where **each column (`0x0..0xF`, 16 slots, stride 1)** is an entity and **each row (`0x00, 0x10, ..., 0xF0`)** is an attribute. **Column 0 (`$04x0`) is always the Player**; subsequent columns (`$04x1`, `$04x2`, ...) are player weapons/projectiles and enemies (`E1`, `E2`, ...).

| Address | Width / Sign | Meaning | Tag | Source / Evidence |
|---|---|---|---|---|
| `0x0400`–`0x040F` | `u8[16]` | **Entity Sprite / Object Type ID** (`0x0400` = Player; `0x0401`–`0x040F` = weapons & enemies `E1..`). | `[sourced]` | [FCEUX NES RAM Mapping](https://fceux.com) |
| `0x0410`–`0x041F` | `u8[16]` | **Entity ID counter / sub-state** (per column). | `[sourced]` | [FCEUX NES RAM Mapping](https://fceux.com) |
| `0x0420`–`0x042F` | `u8[16]` | **Entity status / animation timer** (verify exact bitfields). | `[sourced]` | [FCEUX NES RAM Mapping](https://fceux.com) |
| `0x0460`–`0x046F` | `u8[16]` | **Entity Y position** (screen/local px; **`0x0460` = Player Y**). | `[sourced]` | [FCEUX NES RAM Mapping](https://fceux.com) |
| `0x0470`–`0x047F` | `u8[16]` | **Entity Y subpixel** (`0x0470` = Player Y subpixel). | `[sourced]` | [FCEUX NES RAM Mapping](https://fceux.com) |
| `0x0480`–`0x048F` | `u8[16]` | **Entity X position** (screen/local px; **`0x0480` = Player X**). | `[sourced]` | [FCEUX NES RAM Mapping](https://fceux.com) |
| `0x0490`–`0x049F` | `u8[16]` | **Entity X subpixel** (`0x0490` = Player X subpixel). | `[sourced]` | [FCEUX NES RAM Mapping](https://fceux.com) |
| `0x0500` | `u8` | **Player state / invulnerability status** (`0500:04` listed for invulnerability). | `[sourced]` | [ROM Detectives](https://romdetectives.com) |
| `0x0540` | `u8` | **Player invulnerability / iframes timer** (`0540:11` listed for invulnerability). | `[sourced]` | [ROM Detectives](https://romdetectives.com) |
| `0x0560`–`0x056F` | `u8[16]` | **Entity / Enemy HP array** (aligned by slot column; **`0x0565` = Boss Health Modifier**, i.e., slot 5). Verify signedness & dead sentinel (`0x00` vs `0xFF`) and whether all bosses use slot 5. | `[sourced]` | [GameHacking.org](https://gamehacking.org) (`0565:??`), [Almar's Guides](https://almarsguides.com) |
| `0x0119` | `u8` | Cited as *"All Bosses' Energy Zero"* (`0119:00`). Unusual stack-page address (`$0100–$01FF`) — treat skeptically until verified in trace! | `[sourced]` | [GameHacking.org](https://gamehacking.org) (`0119:00`) |
| `unknown — verify in trace` | `u8[16]` | Remaining Block 4/5 rows (`$043x–$045x`, `$04Ax–$04Fx`, `$051x–$053x`, `$055x`, `$057x–$05FF`): **VX/VY, facing direction, grounded/ladder/attack state, enemy hit-stun**. | `unknown — verify in trace` | Not itemized in public sources |

### 2.3 Camera, Mode, Progression Flags, RNG & Collision Tilemap

| Address | Width / Sign | Meaning | Tag | Source / Evidence |
|---|---|---|---|---|
| `unknown — verify in trace` | `u8` / `u16` | **Camera / scroll X & Y** (software mirror of PPU `$2005` + coarse screen/page index). | `unknown — verify in trace` | Not confirmed in public sources |
| `unknown — verify in trace` | `u8` | **Game mode flag** (title / overworld / inside Party Wagon / side-scrolling / underwater Dam / pause menu / cutscene / ending-credits). | `unknown — verify in trace` | Not confirmed in public sources |
| `unknown — verify in trace` | `u8` | **Room / screen / building / manhole ID** within current Area (`0x0048`). | `unknown — verify in trace` | Not confirmed in public sources |
| `unknown — verify in trace` | `u8` | **Area 2 Dam bombs remaining / defused bitmask** (8 bombs). | `unknown — verify in trace` | Not confirmed in public sources |
| `unknown — verify in trace` | `u8` | **Area 5 Technodrome tunnel index** (`0..2`) & **RNG / frame counter byte(s)** (zero-page LFSR seeded at title-screen `START`). | `unknown — verify in trace` | Seed behavior sourced from [FrostedPears](https://frostedpears.com) & [SDA](https://speeddemosarchive.com); address unverified |
| `unknown — verify in trace` | `u8` | **Boss-defeated / stage-clear / ending / credits flag**. | `unknown — verify in trace` | Not confirmed in public sources |
| `unknown — verify in trace` | buffer | **WRAM collision / metatile / tilemap buffer** pointer & dimensions (for `retro_harness.tilemap`; check `$0600–$07FF` or MMC1 PRG-RAM `$6000–$7FFF`). | `unknown — verify in trace` | Not confirmed in public sources |

---

## 3. Boss State Machines & Safe Strats

### 3.1 Weapon & Subweapon Damage Reference

Sourced from [TASVideos GameResources](https://tasvideos.org/GameResources/NES/TeenageMutantNinjaTurtles), [GameFAQs (Whiskra Damage Stats Guide)](https://gamefaqs.gamespot.com), and [StrategyWiki](https://strategywiki.org/wiki/Teenage_Mutant_Ninja_Turtles):

| Attack / Weapon | Damage (>50% HP) | Damage (≤50% HP) | Reach / Policy Notes |
|---|---|---|---|
| **Donatello — Bo Staff** | **15** | **16** | Longest horizontal & vertical reach (hits through floors/ceilings); slower swing cadence. Default boss & combat weapon. |
| **Raphael — Sai** | **9** | **9** *(no boost)* | Fastest swing, shortest reach; weakest late-game damage. Use as Area 2/4 HP sponge. |
| **Leonardo — Katana** | ~6–7 *(verify)* | ~10–12 *(~2×)* | Balanced reach/speed; ~11 hits on Bebop (>50%) → 8 hits (≤50%). |
| **Michelangelo — Nunchaku** | ~6–7 *(verify)* | ~11–13 *(~2×)* | Short reach; strong low-HP scaling (~11 hits on Bebop → 6 hits ≤50%). |
| **Kiai Scroll (`0x04`)** | **29** | **32** | Strongest attack in game; ranged & piercing. Melts bosses & Area 6 hallway. |
| **Boomerang** | **16** | **16** *(no boost)* | Reusable if caught; good safe zoning when Scrolls unavailable. |

### 3.2 Mandatory Bosses & Gauntlets

1. **Bebop (Area 1 — Sewer / Underground Base)**
   - **Endurance:** **5 Donatello hits** (11 Leo normal / 8 Leo low-HP; 8 Raph; 11/6 Mike → ~70–75 internal HP; check `0x0565`).
   - **Behavior:** Paces horizontally, fires gun, charges forward.
   - **Safe reactive strat:** Switch to **Donatello**. Maintain max Bo spacing just outside gun/charge contact range and rhythm-tap `B` (rising-edge) to poke him back before he closes distance.

2. **Rocksteady (Area 1 — Building I, guarding April O'Neil)**
   - **Endurance:** **7 Donatello hits** (6 at ≤50% HP; 14/10 Leo; 11 Raph; 14/8 Mike → ~96–105 internal HP; check `0x0565`).
   - **Behavior:** Paces and rushes horizontally while throwing/firing projectiles.
   - **Safe reactive strat (Crate Perch Cheese):** Jump onto the **stacked boxes/crates** in the arena with **Donatello** where Rocksteady cannot reach you, then repeatedly strike downward/diagonally with the Bo until he falls ([StrategyWiki Area 1](https://strategywiki.org/wiki/Teenage_Mutant_Ninja_Turtles/Area_1)). Untie April immediately after.

3. **The Dam Swim (Area 2 — Timed Hazard Gauntlet)**
   - **Objective:** Defuse **8 underwater bombs** within **2:20 (140 s)** (`0x00BB`).
   - **Hazards:** Electric barriers (pulsing on/off), poisonous seaweed walls, rotating gears, rightward water currents (with sub-pixel momentum drift bug), and **instant-kill pink coral** along bottom pits ([StrategyWiki Area 2](https://strategywiki.org/wiki/Teenage_Mutant_Ninja_Turtles/Area_2)).
   - **Safe reactive strat:** Swap off Donatello (use **Raphael / Michelangelo / Leonardo**) to preserve Donnie's HP. Follow fixed waypoint corridors; pause briefly before pulsing electric gates; remember that **defused bombs stay defused** if a turtle dies and the timer resets to 2:20 from the top of the Dam.

4. **Mecha Turtle (Area 3 — Building L Top Floor, guarding Splinter)**
   - **Endurance (2 Phases):**
     - *Phase 1 (Blue Leonardo doppelgänger):* **6 Donatello hits** (5 at ≤50% HP; 12/8 Leo; 9 Raph; 12/7 Mike → ~80–90 HP).
     - *Phase 2 (Exposed robotic form):* ~**7 Donatello hits** (~14 Leo hits; ~96–105 HP).
   - **Behavior:** Phase 1 dashes/leaps with sword; Phase 2 moves continuously and fires bouncing lasers ([GameFAQs](https://gamefaqs.gamespot.com), [StrategyWiki Area 3](https://strategywiki.org/wiki/Teenage_Mutant_Ninja_Turtles/Area_3)).
   - **Safe reactive strat:** If Scrolls were farmed in Building D, unleash **Kiai Scrolls** (`SELECT` → `B`) to delete both phases in ~6–7 shots. Otherwise use Donatello max-range Bo pokes and jump over bouncing laser trajectories.

5. **Giant Mouser / Big Mouser (Area 4 — End of Underpass #18)**
   - **Endurance:** ~**10–11 Donatello hits** (~21 Leo hits; ~145–160 internal HP).
   - **Behavior:** Walks/jumps across arena and opens its mouth to spawn mini-mousers / projectiles ([StrategyWiki Area 4](https://strategywiki.org/wiki/Teenage_Mutant_Ninja_Turtles/Area_4)).
   - **Safe reactive strat (Dead-Center / Under-Legs Blind Spot):** With **Donatello**, position directly **underneath/dead-center** beneath the Giant Mouser's mouth/legs and rhythm-attack upward with the Bo (or fire Kiai Scrolls upward). Donatello's vertical arc simultaneously destroys spawned mini-mousers and shreds the open mouth with zero or minimal damage ([GameFAQs](https://gamefaqs.gamespot.com), [Time Extension](https://www.timeextension.com)).

6. **Technodrome Exterior (Area 5 — Hidden in 1 of 3 Tunnels)**
   - **Components:** Twin side-mounted cannons + electrical forks + Foot Soldier hatch + central **Eye** (touching the Eye deals massive, near-fatal contact damage) ([GameFAQs](https://gamefaqs.gamespot.com), [Hey Poor Player](https://www.heypoorplayer.com)).
   - **Safe reactive strat:**
     1. Destroy the twin side-mounted guns first to eliminate projectile crossfire.
     2. Stand at safe medium range with **Donatello** and **spam Kiai Scrolls** whenever the Eye opens (or jump-poke with Donatello's Bo without touching the Eye). Keep Foot Soldiers cleared between volleys.

7. **Shredder (Area 6 — Technodrome Control Room, Final Boss)**
   - **Endurance:** ~**11–12 Donatello hits** (~23 Leo hits; ~160–175 internal HP; check `0x0565`).
   - **Critical Hazard:** Shredder's **Life Transformer Gun** beam instantly de-mutates / kills a turtle (massive/fatal life drain) ([StrategyWiki Area 6](https://strategywiki.org/wiki/Teenage_Mutant_Ninja_Turtles/Area_6)).
   - **Safe reactive strat (Top-Center Platform Stunlock Loop):**
     1. Shredder materializes via lightning; every landed hit **flinches/stuns** him.
     2. Immediately jump to the **upper-right platform** with Donatello (or Scrolls) and hit Shredder as soon as he becomes vulnerable, knocking him down into the **left corner**.
     3. Move to the **top-center platform**. Shredder's AI repeatedly attempts to jump straight up toward you.
     4. Time Donatello's Bo swings (or downward/horizontal Scrolls) to swat him mid-jump every single cycle, knocking him back down into the left corner for a zero-damage loop until defeat ([StrategyWiki Area 6](https://strategywiki.org/wiki/Teenage_Mutant_Ninja_Turtles/Area_6)).

---

## 4. Known Control & Emulator Quirks

- **NES Controller Mapping** ([StrategyWiki Controls](https://strategywiki.org/wiki/Teenage_Mutant_Ninja_Turtles), [Almar's Guides](https://almarsguides.com)):
  - **D-Pad:** Move / climb ladders / steer Party Wagon / swim direction.
  - **`B`:** Attack (specialty weapon or active subweapon) / **Launch Missiles** in Party Wagon.
  - **`A`:** Jump (variable height) / **Swim stroke** in Area 2 Dam / **Fire Vulcan Cannon** in Party Wagon.
  - **`SELECT`:** Toggle between turtle's specialty weapon and equipped subweapon (or use Rope at rooftop edge) / enter & exit Party Wagon / move Continue/End cursor.
  - **`START`:** Open Pause / Status / Map screen (turtle switching).
- **Rising-Edge vs. Level-Triggered Traps:**
  - **`B` (Attack)** is **rising-edge** — holding `B` does not auto-swing; release ≥1 frame after swing recovery before pressing again. Donatello's Bo animation is noticeably slower than Raph/Leo.
  - **`A` (Jump)** is **rising-edge to initiate**, **level-triggered for jump arc height** (short tap = low hop; sustained hold = full arc). Tight ceiling/gap jumps (notably Area 3 sewer gap and Area 4 underpasses) require exact hold durations to avoid bonking ceilings and plummeting to lower floors.
  - **`START` / `SELECT`** are rising-edge toggles.
- **Pause-Menu Turtle Switching:** Pressing `START` freezes gameplay and opens the status/map screen; D-pad selects among the 4 turtles (skipping captured/0-HP turtles), and `START` resumes. Expect transition/fade lockout frames where inputs are ignored — verify exact menu frame timings and active-turtle RAM byte in trace before scripting rapid mid-combat swaps.
- **Area 2 Water Physics & Current Bug:** Swimming uses rhythmic `A` + D-pad steering. Horizontal current zones suffer from a **sub-pixel velocity persistence bug**: residual horizontal drift does not always zero out cleanly on leaving a current, pushing turtles sideways into electric seaweed unless counter-steered ([SDA](https://speeddemosarchive.com)).
- **Camera Scrolling, Enemy Despawning & Respawning:**
  - Scrolling enemies off the left/right screen edge **despawns** them (exploitable to clear dangerous crowds/projectiles).
  - **Never scroll backward in Area 6's Final Hallway:** walking even slightly left re-triggers spawn zones and immediately **respawns** high-HP Jetpack/Laser Soldiers behind/in front of you ([StrategyWiki Area 6](https://strategywiki.org/wiki/Teenage_Mutant_Ninja_Turtles/Area_6)).
  - **Pickup respawn asymmetry:** Fixed pickups in Areas 1–5 buildings (including Area 3 Building D & Area 5 Building B Kiai Scrolls and Pizzas) **respawn** upon exiting and re-entering the building/room. Inside **Area 6 (Technodrome)**, pickups and pizzas can only be collected **once**.
- **Lag Frames & Polling Cadence:** Heavy sprite load (e.g., Area 3–6 corridors, Technodrome cannons + Foot Soldiers) introduces NES lag frames where controller reads are dropped. Room/manhole/door transitions and boss intros also ignore inputs. Reactive policies must gate actions on RAM progress (`0x0480`/`0x0460`, mode/room bytes) rather than blind frame timers.
- **Opposing D-Pad (`L+R`, `U+D`):** Do not rely on opposing D-pad glitches; `fceumm` / Clean policies use legal single-axis/diagonal inputs only.
- **Core Parity:** `NesFastFactory` is frame-accurate against `stable-retro` (`fceumm`), so no SNES-style audio/DSP divergence exists.

---

## 5. Open Questions for a Single `<10s` Verification Trace

Settle all of the following in **one short scripted trace** (replaying key windows of [01594-teenagemutantninjaturtles-nes-adelikat.fm2](../tas/ref/01594-teenagemutantninjaturtles-nes-adelikat.fm2) plus a brief interactive probe from `Level1.state`):

1. **Verify `[sourced]` RAM addresses on our exact USA ROM (`89adf2d9e453fc7fc491f968495c80c0c4a568d5`):**
   - Confirm `0x0077`–`0x007A` (Leo, Raph, Mike, Don HP, max `0x80` = 128), `0x0073`–`0x0076` (subweapon IDs `0x00`–`0x04`), `0x00A7` (Ropes), `0x00A8`–`0x00AB` (subweapon ammo), `0x00BB` (Dam timer — check BCD vs binary format and whether a second byte holds minutes/subseconds), `0x00BF` (Missiles), `0x0067` (timer scaler).
   - Confirm Block 4 (`0x0400`–`0x049F`): verify `0x0460` = Player Y, `0x0480` = Player X (both on overworld and in side-scrolling rooms), and `0x0400`–`0x040F` = entity type IDs.
   - Confirm Block 5: verify `0x0500` (player state/invuln), `0x0540` (player iframes countdown), and `0x0560`–`0x056F` (`0x0565` boss HP) across Bebop, Rocksteady, Mecha Turtle, Giant Mouser, Technodrome, and Shredder — determine whether boss HP is always slot 5 (`0x0565`) or dynamic by entity column, and whether dead = `0x00` or `0xFF`. Verify or discard `0x0119`.
2. **Locate missing zero-page state & progression bytes (`$0000–$00FF` diff across transitions):**
   - **Active turtle index** (`0..3`) and **captured-turtle status** (diff during `START` pause turtle switch).
   - **Subweapon toggle flag** (diff on `SELECT` press).
   - **Game mode byte** (values at boot/title, Area 1 overworld, side-scroll building/sewer, Party Wagon driving, Area 2 Dam swim, pause menu, boss intro, cutscene, Game Over, Ending/Credits).
   - **Room / building / manhole ID** within each Area (`0x0048`).
   - **Camera / scroll X & Y** (16-bit world offset + fine scroll mirror).
3. **Locate remaining Block 4/5 player & entity kinematics (`$041x–$045x`, `$04Ax–$04Fx`, `$051x–$05FF`):**
   - Player **facing direction**, **VX/VY**, **grounded / airborne / ladder / swimming / attacking** flags.
   - Enemy hitbox/projectile type IDs for major bosses (Bebop, Rocksteady, Mecha Turtle, Giant Mouser, Technodrome guns/Eye, Shredder + Life Transformer beam).
4. **Locate Dam bomb tracker, Area 5 Technodrome tunnel & RNG byte(s):**
   - Diff RAM on each bomb defusal in Area 2 of `01594` to pinpoint the **8-bomb counter/bitmask**.
   - Diff zero-page at title-screen `START` and Area 5 entry in `01594` to pinpoint the **RNG byte(s)** and **Area 5 Technodrome tunnel index** (`0..2`).
5. **Lock exact boot, pause, death, and Ending/Credits predicates:**
   - Capture exact byte signatures at: cold boot frame 0, first controllable Area 1 frame (~419), pause-menu turtle-switch cadence (exact minimum frames `START` → D-pad → `START`), turtle death/capture vs `0x009E` Game Over, and the final ~1,000 frames of `01594` (Shredder defeat → ending cutscene → credits).
6. **Check WRAM tilemap / collision layout (for `retro_harness.tilemap`):**
   - Inspect `$0600–$07FF` (and MMC1 PRG-RAM `$6000–$7FFF` if enabled) during Area 1 overworld and Building I side-scroll to determine whether a decoded metatile/collision grid exists in RAM, its base pointer, row stride, and solid-tile mask.
