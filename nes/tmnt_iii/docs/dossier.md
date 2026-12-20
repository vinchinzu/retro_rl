# Teenage Mutant Ninja Turtles III: The Manhattan Project (NES) — Research Dossier

> **Status:** 0-CPU upfront research dossier (pre-M2 instrumentation). All external
> facts are tagged `[sourced]` with primary citations; local harness facts are
> tagged `[emulator-verified]`. Confirm all `[sourced]` and `unknown` rows in a
> single `<10s` scripted verification trace before writing M2+ policies.

---

## 1. Target Contract & Shortest Clean Any% Route

### 1.1 ROM, Integration & Contract

| Field | Value | Source / Evidence |
|---|---|---|
| **ROM** | `Teenage Mutant Ninja Turtles III - The Manhattan Project (USA)` (`.nes`, Konami MMC3 / Mapper 4) | Local `rom.sha`: `30b6afb694ab5045b88f723a1ade44575c33fb69` (`[emulator-verified]`) |
| **Integration** | `TeenageMutantNinjaTurtlesIII-Nes` (`fceumm` via `stable-retro` / `NesFastFactory`) | [STATUS.md](STATUS.md) (`[emulator-verified]`) |
| **Category** | **1P Clean Any%** — Bronze / Clean from cold power-on (`retro.State.NONE`), 0 RAM writes, 0 mid-run state loads, pure 9-button NES actions `(N, 9)` `int8` | Project contract |
| **Difficulty / Settings** | **1 PLAYER**, default **Normal** difficulty, default **3 lives** (with default continues). **Do NOT use** the hidden Konami Option Menu (`U,U,D,D,L,R,L,R,A,B,START` on title screen) for Stage Select, extra lives, or Easy difficulty — those are cheat-code shortcuts and invalid for Clean Any%. | [StrategyWiki](https://strategywiki.org/wiki/Teenage_Mutant_Ninja_Turtles_III:_The_Manhattan_Project) / [RetroMaggedon](https://www.retromaggedon.com/) (`[sourced]`) |
| **Completion Predicate** | Defeat **Super Shredder** in Scene 8 (final internal scene `0x0058 == 14`), trigger the post-battle ending cutscene (Manhattan returning to Earth) and reach the **staff credits** screen, plus settle window. Reference TASVideos #983 (`00983-teenagemutantninjaturtles3-nes-xipo.fcm`, 2P) finishes at credits in `109,852` frames (~30m31s). | [tapes.json](../../../retro_harness/nes_tas/tapes.json) (`[emulator-verified]`) |
| **Expected Duration** | 1P human Any% WR/top runs: ~41–47 min (~148k–170k frames). 2P TAS (#4420, Geesk/GJJJGJJJ/aiqiyou): 26:56.29; 2P TAS (#983, xipo): 30:30.87. Automated 1P Clean Any% target: ~32–42 min (~115k–150k frames) across 8 stages / 14 internal scenes. | [Speedrun.com](https://www.speedrun.com/) / [TASVideos 4420M](https://tasvideos.org/4420M.html) / [TASVideos 983M](https://tasvideos.org/983M.html) (`[sourced]`) |

### 1.2 Legal Built-in Mechanics vs. Disallowed Shortcuts

- **Legal (Clean Any%):**
  - Default 1P start → pick any 1 of the 4 Turtles on the Player Select screen.
  - **Down+B Throw ("Jab & Toss")** instant-kill on standard Foot Soldiers and Mousers.
  - **A+B Special Move free-at-low-HP mechanic** (when down to ≤8 HP / final visible bar, `A+B` costs 0 HP and cannot kill the Turtle).
  - Collecting dropped **Pizzas** (full health restore) and earning **extra lives via score milestones** (no extra-life farming needed, natural kills suffice).
  - Using built-in **Continues** (if a game over occurs; note Clean Any% prefers 0-death or low-death to avoid resetting room progress and losing time).
- **Disallowed for Clean Any%:**
  - Hidden **Option Menu** (`Up, Up, Down, Down, Left, Right, Left, Right, A, B, Start` at Title Screen → Stage Select / Lives / Difficulty).
  - 2P "Ghost Turtle" death-abuse glitch (2P Co-op only; irrelevant to 1P Clean).

### 1.3 Best Turtle Choice for 1P Clean Any%

Official Player Select screen order (left-to-right, per NES manual & Turtlepedia `[sourced]`):
**1. Leonardo (`0`) → 2. Raphael (`1`) → 3. Michelangelo (`2`) → 4. Donatello (`3`)** *(verify exact `0x0068` index values in trace)*.

Note: Vanilla NES TMNT III has **no mid-stage turtle swap**; you play the chosen turtle until Game Over → Continue (or unless using the "Random Select" Down×5 trick at player select).

| Turtle | Weapon & Reach | `A+B` Special Move | Special Base Dmg | Multi-hit / Properties | Policy Assessment |
|---|---|---|---:|---|---|
| **Leonardo** | Katanas (balanced reach) | Sword Spin (Tornado) | **8** | **Frequently double-hits (16 dmg)**; solid neutral & reliable hitbox | Strong balanced pick; currently default in [menus.py](../menus.py) (no D-pad input). |
| **Raphael** | Sais (shortest reach) | Drill Attack | **7** | Fastest movement / forward dash burst; lowest single-hit special dmg | Favored in 2P TAS for speed, risky for 1P reactive policies due to short jab range. |
| **Michelangelo** | Nunchaku (medium-short reach, fast rhythm) | Kangaroo Kick | **11** | **Highest single-hit special (11 dmg)**; can occasionally **double-hit (22 dmg)** | **Top boss-killer** for low-HP free-special policies (`Super Shredder` 448 HP drops in ~41 single hits or ~21–30 with double-hits). |
| **Donatello** | Bō Staff (**longest melee reach**) | Knockout Roll (Pole Vault/Swipe) | **9** | **Best safe melee spacing** against Foot Soldiers & aggressive bosses; 2nd-highest base special dmg | **Top recommendation for 1P reactive policy stability** — longest neutral reach reduces chip damage across 14 scenes while still melting bosses with 9-dmg free specials. |

*Primary sources:* [GameFAQs Mechanics / HP FAQ (via GameSpot)](https://gamefaqs.gamespot.com/nes/587690-teenage-mutant-ninja-turtles-iii-the-manhattan-project/faqs), [NES Manual (TheGameIsAFootArcade)](https://www.thegameisafootarcade.com/), [SpeedDemosArchive](https://speeddemosarchive.com/) (`[sourced]`).

**Policy Recommendation:**
- Start with **Donatello** (safe spacing + 9-dmg special) or **Michelangelo** (11-dmg boss shredder + double-hit ceiling). Test **Leonardo** (default slot 0, 8×2 = 16 dmg double-hit special) in M2/M3 before locking the final 1P character.

### 1.4 Full 8-Stage / 14-Scene Progression Route

`tapes.json` confirms `0x0058` indexes **14 internal scenes (`1–14`)** across the game's **8 numbered Scenes (Stages)** (`[emulator-verified]` address/range; sub-scene split boundaries below are `[sourced]` from StrategyWiki / GameFAQs and must have exact `0x0058` integers verified in trace):

| Stage ("Scene") | Setting & Sub-Scenes (14 total across Stages 1–8) | Mandatory Mid-Boss / Boss(es) | Key Hazards & Routing Notes |
|---|---|---|---|
| **Scene 1** | **The Beach (Key West)** — Beachfront → Pier / Boardwalk *(~1–2 sub-scenes)* | **Rocksteady** (64 HP) | Sand-popping Foot Soldiers; abuse `Down+B` throw for instant kills. |
| **Scene 2** | **The Ocean & Marine Battleship** — Motorized Surfboard auto-scroller → Battleship Deck / Interior *(~2 sub-scenes)* | **Groundchuck** (128 HP) | Surfing segment has electric mines, waves, and surfing Foot Soldiers; interior transitions back to standard belt-scroller. |
| **Scene 3** | **The Bridge (Brooklyn Bridge)** — Damaged Bridge → Midtown Alleyway / Warehouse *(~2 sub-scenes)* | Mid: **Slash** (64 HP)<br>End: **Bebop** (160 HP) | **Pitfalls** / collapsing bridge gaps (instant/heavy hazard); Slash mid-boss on bridge, Bebop (+ vehicle/ray gun) at end. |
| **Scene 4** | **New York / Manhattan Ruins** — Destroyed Streets → Underground / Construction Cavern *(~2 sub-scenes)* | **Dirtbag** (160 HP) | Falling debris, aggressive Foot variants; Dirtbag burrows and fires laser / throws rocks. |
| **Scene 5** | **The Sewers** — Upper Sewer → Lower Sewer *(~2 sub-scenes)* | Mid: **Mother Mouser**<br>End: **Leatherhead** (192 HP) | Water/hazard lanes, Mousers (`Down+B` instant-kill!); Leatherhead shotgun + tail-whip. |
| **Scene 6** | **The Technodrome** — Exterior / Corridor → Inner Core (April rescue) *(~2 sub-scenes)* | Mid: **Rahzar** (192 HP)<br>End: **Shredder** (256 HP) | Heavy Stone Warrior / Foot waves; Rahzar ice-breath freeze; Shredder dashes/teleports + lightning/energy beams. |
| **Scene 7** | **The Sky / Rooftops (Floating Manhattan)** — Vertical **Elevator** auto-scroll → Rooftop Arena *(~1–2 sub-scenes)* | **Tokka** (208 HP) | Confined elevator wave combat + falling hazards; Tokka's shield blocks jump kicks + electrified billboard hazard at top edge. |
| **Scene 8** | **Krang's Spaceship** — Ship Corridor → Final Chamber *(~2 sub-scenes)* | Mid: **Mother Mouser** (Pt 2)<br>Boss 1: **Krang** (336 HP)<br>Final: **Super Shredder** (448 HP) | Final gauntlet; conserve lives/pizzas for Krang (3 forms) and Super Shredder → **Ending Cutscene & Staff Credits**. |

*Primary sources:* [StrategyWiki — TMNT III Walkthrough](https://strategywiki.org/wiki/Teenage_Mutant_Ninja_Turtles_III:_The_Manhattan_Project), [Turtlepedia — TMNT III](https://turtlepedia.fandom.com/wiki/Teenage_Mutant_Ninja_Turtles_III:_The_Manhattan_Project), [GameFAQs Walkthroughs](https://gamefaqs.gamespot.com/nes/587690-teenage-mutant-ninja-turtles-iii-the-manhattan-project/faqs) (`[sourced]`).

---

## 2. Sourced & Verified RAM Map (`$0000–$07FF`)

> **Important architectural clue:** Konami's NES beat-'em-up engine stores actors
> as **parallel structure-of-arrays (SoA)** tables across `$0400–$06FF` (note P1/P2
> HP at `$04F1/$04F2`, P1/P2 invuln at `$04FF/$0500`, and enemy/boss HP at
> `$0626–$0628`). Public wikis (Data Crystal, TCRF) have **no** dedicated TMNT III
> RAM map page yet, so exact coordinate/scroll/slot base tables are explicitly
> marked `unknown — verify in trace` with narrow scan ranges for Section 5.

| Address | Width / Sign | Meaning | Tag | Source / Evidence |
|---|---|---|---|---|
| **Player Core & Meta** | | | | |
| `0x0068` | `u8` | Player 1 selected/highlighted Turtle ID (`0..3`: Leo, Raph, Mike, Don — verify order) | `[sourced]` | [GameHacking.org #15448](https://gamehacking.org/game/15448) (`0068:0?`) |
| `0x0069` | `u8` | Player 2 selected/highlighted Turtle ID (`0..3`) | `[sourced]` | [GameHacking.org #15448](https://gamehacking.org/game/15448) (`0069:0?`) |
| `0x006A` | `i8` / `u8` | Player 1 lives remaining (`>0` once stage starts; default `3`? verify initial value) | `[emulator-verified]` | [ram.py](../ram.py), [data.json](../custom_integrations/TeenageMutantNinjaTurtlesIII-Nes/data.json), [GameHacking.org #15448](https://gamehacking.org/game/15448) |
| `0x006B` | `u8` | Player 2 lives remaining | `[sourced]` | [GameHacking.org #15448](https://gamehacking.org/game/15448) |
| `0x006C–0x006D` | `>u2` (2-byte BE / BCD?) | Player 1 score (verify BCD vs binary encoding; `006C:63`/`006D:63` cheat suggests BCD pairs) | `[emulator-verified]` | [ram.py](../ram.py), [data.json](../custom_integrations/TeenageMutantNinjaTurtlesIII-Nes/data.json), [Almar's Guides](https://www.almarsguides.com/) |
| `0x006E–0x006F` | `2 bytes` | Player 2 score | `[sourced]` | [Almar's Guides](https://www.almarsguides.com/) |
| `0x04F1` | `u8` | **Player 1 HP / Energy** (internally max **128 HP** = 16 bars × 8 HP; cheat codes write `0x7F` or `0x27` — verify exact max byte `0x80` vs `0x7F` vs bar-scaled in trace) | `[sourced]` | [GameHacking.org #15448](https://gamehacking.org/game/15448), [Almar's Guides](https://www.almarsguides.com/), [GameFAQs HP FAQ](https://gamefaqs.gamespot.com/nes/587690-teenage-mutant-ninja-turtles-iii-the-manhattan-project/faqs) |
| `0x04F2` | `u8` | Player 2 HP / Energy | `[sourced]` | [GameHacking.org #15448](https://gamehacking.org/game/15448) |
| `0x04FF` | `u8` | **Player 1 invulnerability / iframes timer** (`04FF:14` = "Almost Invincible" PAR code; counts down to `0`) | `[sourced]` | [GameHacking.org #15448](https://gamehacking.org/game/15448), [Almar's Guides](https://www.almarsguides.com/) |
| `0x0500` | `u8` | Player 2 invulnerability / iframes timer | `[sourced]` | [Almar's Guides](https://www.almarsguides.com/) |
| `0x07B0` | `u8` | Continues remaining (`07B0:05` = Infinite Continues) | `[sourced]` | [GameHacking.org #15448](https://gamehacking.org/game/15448), [Almar's Guides](https://www.almarsguides.com/) |
| `unknown` | `u8` / `u16` | **Player 1 X (screen/world), Y (depth plane), Z (jump height), facing, grounded/action state** (expected in `$0400–$05FF` SoA parallel to `$04F1`/`$04FF`) | `unknown — verify in trace` | Scan `$0400–$05FF` while moving L/R/U/D & jumping |
| **Stage, Camera, Timer & Flow** | | | | |
| `0x0058` | `u8` | **Internal Scene / Sub-Stage ID (`1–14`)** (also used as Level Modifier `0058:??`) | `[emulator-verified]` | [tapes.json](../../../retro_harness/nes_tas/tapes.json) (`scene, 1-14`), [Almar's Guides](https://www.almarsguides.com/) |
| `0x0040` | `u8` | **Stage clear / progression state flag** (`0040:0F` = Always Clear Stage PAR code; verify normal in-stage vs clear values) | `[sourced]` | [GameHacking.org #15448](https://gamehacking.org/game/15448), [Almar's Guides](https://www.almarsguides.com/) |
| `0x0053` | `u8` | Stage timer / time remaining (or sub-timer, e.g., `0xC8`/`0x96`) | `[sourced]` | [GameFAQs / TAS notes](https://gamefaqs.gamespot.com/nes/587690-teenage-mutant-ninja-turtles-iii-the-manhattan-project/faqs) |
| `unknown` | `u16` / `u8` | **Camera / horizontal scroll X** (coarse + fine bytes) & vertical scroll Y (Stage 7 elevator) | `unknown — verify in trace` | Likely in `$0000–$00FF`; scan while walking right across Beach |
| `unknown` | `u8` | **Screen-lock / wave-lock ("GO!" arrow) flag** & remaining enemies-in-wave counter | `unknown — verify in trace` | Scan `$0000–$01FF` across first Foot Soldier lock & unlock |
| `unknown` | `u8` | **Game mode / screen state** (title, select, intro cutscene, playing, stage clear, game over, **ending/credits**) | `unknown — verify in trace` | Check `$0000–$00FF` at boot, select, cutscene, Stage 1 start |
| **Enemies & Bosses** | | | | |
| `0x0626`, `0x0627`, `0x0628` | `u8` array | **Enemy / Boss HP slots** (`0628:00` = 1-hit kill bosses; `0626`/`0627` = adjacent enemy slots; verify exact array base, slot count, and whether bosses >255 HP like Krang/Super Shredder use 16-bit HP or multi-phase reloads!) | `[sourced]` | [GameHacking.org #15448](https://gamehacking.org/game/15448), [Almar's Guides](https://www.almarsguides.com/) |
| `unknown` | SoA tables | **Enemy entity table**: active flag, type ID, screen/world X, depth Y, jump height Z, state/AI phase, invuln/hitstun timer, facing, active enemy count | `unknown — verify in trace` | Likely `$0400–$06FF` parallel to `$0626–$0628`; scan on Stage 1 first wave & Rocksteady |
| **System / RNG / Collision** | | | | |
| `unknown` | `u8` | **Frame counter / RNG seed byte(s)** | `unknown — verify in trace` | Scan `$0000–$00FF` for monotonic +1/frame and LFSR/changing bytes |
| `unknown` | bounds / table | **Walkable Y-plane bounds & pitfall/hazard collision** (belt-scroller: walkable Y-band `[y_min, y_max]` rather than full metatile grid; Stage 3 Bridge holes and Stage 7 Elevator walls are key special cases) | `unknown — verify in trace` | Measure playable Y min/max on Stage 1 Beach; verify Bridge pit triggers in M4+ |

*(Note: One Russian source cited `$06D7` as a debug/invincibility flag in another Konami game; do **not** trust `$06D7` for TMNT III unless confirmed in trace — `$04FF` is the confirmed TMNT III PAR invulnerability address on GameHacking.org and Almar's Guides.)*

---

## 3. Boss State Machines & Safe Strats

### 3.1 Universal Combat & Damage Rules (`[sourced]` — GameFAQs HP FAQ & StrategyWiki)

- **Turtle HP:** `128` internal HP = **16 visual bars** (8 HP per bar).
- **Standard Attacks (all 4 Turtles):**
  - Regular Attack (`B`): **3 dmg**
  - Jump Kick (`A` → `B`): **2 dmg**
  - Jab & Toss / Throw (`Down + B`): **3 dmg** vs bosses/heavy enemies; **hardcoded instant 1-hit kill** vs standard Foot Soldiers and Mousers!
- **Special Attack (`A + B` simultaneously):**
  - Costs **8 HP** (1 visual bar), grants **invulnerability frames** during execution, and **NEVER kills the Turtle**.
  - **1-Bar Free-Special Quirk:** Once at **≤8 HP (last bar)**, `A + B` can be spammed indefinitely for **0 HP cost**!
  - Damage per hit: **Raphael = 7**, **Leonardo = 8** (often double-hits → **16**), **Donatello = 9**, **Michelangelo = 11** (can double-hit → **22**).
- **Boss Low-HP Enrage / Flash:** When a boss drops below its low-HP threshold, its sprite **flashes** and many bosses unlock faster/more aggressive patterns (e.g., Groundchuck rips a pipe, Super Shredder uses frantic dashes).
- **Boss HP Scaling:** Note that **Shredder (256)**, **Krang (80 + 256 = 336)**, and **Super Shredder (448)** exceed a single `u8` (`0..255`). Verify in trace whether `0x0628` is paired with a high byte, counts in units of 2/4, or reloads across phases.

### 3.2 Boss-by-Boss Breakdown & Reactive Policy Strats

| # | Stage | Boss | Exact HP | Attack Phases & Dangerous Moves | Safe Reactive Policy Strat (50–100 LoC friendly) |
|---:|---|---|---:|---|---|
| 1 | **1** | **Rocksteady** | **64** | Harpoon gun horizontal shots; full-screen shoulder charge; anti-air swats against frontal jump kicks. | Never approach head-on along his Y-plane. Offset vertically (`|dy| ≥ 16 px`), bait charge/shot, step into Y-alignment during recovery, land 2–3 `B` hits or `A+B` special, and shift Y immediately. Avoid frontal jump-kicks. |
| 2 | **2** | **Groundchuck** | **128** | Bull horn rush / head-charge; heavy kicks; at low HP rips a pipe off the submarine/battleship wall for longer-range swings. | Same Y-offset bait loop as Rocksteady. Sidestep vertically out of charge lane, punish from behind with `B` combos or Don/Mike specials. |
| 3 | **3 (Mid)** | **Slash** | **64** | Fast shell-spin roll across the bridge; aggressive dual-blade slashes; short recovery. | Never trade into shell spin. Maintain vertical separation while spinning; immediately align and punish recovery frames with `B` or `A+B` special. Keep away from bridge pit zones. |
| 4 | **3 (End)** | **Bebop** | **160** | Enters with truck/vehicle hazards; hops around arena; shoulder charge, uppercut, and **sonic ray gun** (stuns Turtle on hit). | Keep vertical movement constant to dodge sonic ray gun lane; punish landings after hops with `B` or `A+B`. At low Turtle HP, free-special spam melts him safely through iframes. |
| 5 | **4** | **Dirtbag** | **160** | Pickaxe swings, hardhat laser beam, debris toss, and **burrowing underground** to pop up beneath the player. | Track Dirtbag's burrow/pop-up position (move continuously while underground so pop-up whiffs), punish surfacing frames with 2–3 hits or `A+B` special, retreat vertically out of laser lane. |
| 6 | **5 (Mid)** & **8 (Mid)** | **Mother Mouser** *(Giant Mouser)* | *verify in trace* | Piloted by a Foot Soldier; spits fireballs and continuously spawns small Mousers. | Instantly clear small Mousers with `Down+B` throw (1-hit kill!), then pressure the Mother Mouser / pilot with jump-kicks or specials between fireball volleys. |
| 7 | **5 (End)** | **Leatherhead** | **192** | Shotgun blasts (horizontal lane), rapid lunge/grab-bite, and close-range tail whip. High aggression. | **Never stand directly in front of him.** Hold upper/lower Y-band to bait shotgun/lunge, dart in diagonally for 1–2 hits or `A+B` special, then immediately peel off vertically. |
| 8 | **6 (Mid)** | **Rahzar** | **192** | Hyper-agile leaps across the arena, claw swipes, and **ice-breath projectile** that freezes the Turtle in place. | "Wait-and-punish" loop: stay on opposite side of screen, dodge ice-breath vertically, clip his jump landing with `A+B` special (iframes beat claw trades) or quick 2-hit `B` punish, then disengage. |
| 9 | **6 (End)** | **Shredder** | **256** | Rapid dashes/teleports, katana slash combos, and tracking/horizontal energy/lightning beams. | Never chase blindly into teleport arrival. Move vertically to bait beam/dash whiff, align horizontally only on recovery frames for 1–2 hits or `A+B` special. Ideal candidate for intentional **1-bar free-special spam** if HP is already low. |
| 10 | **7** | **Tokka** | **208** | Heavy punches, grabs/throws toward the **electrified rooftop billboard** along the top edge, and a **shell shield that blocks ~90% of jump kicks**. | **Disable jump-kicks in Tokka policy!** Stay away from the top electrified wall. Bait ground lunges/punches from offset Y, counter on whiff with grounded `B` combos, throws, or `A+B` specials (which pierce/bypass his guard safely). |
| 11 | **8 (Boss 1)** | **Krang** *(3 Forms)* | **336** *(F1: 80; F2+F3: 256, split at 160)* | Rockets/missile spam, long-range extendable arm grab/punch, heavy stomps, and close-range Blanka-style electrical discharge stun. | Stay in mid-vertical lane with room to shift up/down around rockets; never linger at melee range when electricity charges. Use high-damage specials (Mike/Leo/Don) during recovery; conserve at least 1–2 full lives for Super Shredder. |
| 12 | **8 (Final)** | **Super Shredder** | **448** | **Lightning beam** (fires upward, warps around room while sweeping horizontal lightning/laser across screen); **massive fireball** (chunks huge HP / up to ~3+ bars per hit); hyper-aggressive low-HP dash/spin attacks. *(Note: NES TMNT III has NO block button — ignore SNES/Shredder's Revenge guides claiming "hold block"!)* | **Two-phase policy:** (1) Above 1 bar HP: stay staggered slightly **below** Super Shredder's Y-plane to dodge horizontal beams/fireballs, never stand still during lightning warps, punish post-attack recovery with 1–2 hits or specials. (2) **At ≤8 HP (final bar):** leverage **0-cost `A+B` special spam** timed onto his vulnerable recovery frames to exploit iframes and burst through his 448 HP / enraged low-HP dash phase before losing a life. |

*Primary sources:* [GameFAQs HP & Boss FAQs (GameSpot)](https://gamefaqs.gamespot.com/nes/587690-teenage-mutant-ninja-turtles-iii-the-manhattan-project/faqs), [StrategyWiki](https://strategywiki.org/wiki/Teenage_Mutant_Ninja_Turtles_III:_The_Manhattan_Project), [Turtlepedia](https://turtlepedia.fandom.com/wiki/Teenage_Mutant_Ninja_Turtles_III:_The_Manhattan_Project), [SpeedDemosArchive](https://speeddemosarchive.com/) (`[sourced]`).

---

## 4. Known Control & Emulator Quirks

1. **Exact NES Button Mapping (`retro_harness.nes` 9-button `fceumm` layout):**
   - **`B`** = Weapon Attack (NOT `A` — note StrategyWiki's control blurb accidentally swapped A/B; the official NES manual confirms `B` = Attack, `A` = Jump `[sourced]`).
   - **`A`** = Jump / Flying Flip Jump.
   - **`A` then `B` (mid-air)** = Flying Jump Kick (2 dmg).
   - **`Down + B`** = **Jab & Toss / Shoulder Throw** (3 dmg vs bosses; **hardcoded instant 1-hit kill** vs standard Foot Soldiers and Mousers! Also tosses the enemy backward, knocking down enemies behind you).
   - **`A + B` (simultaneous press)** = **Turtle Special Move** (costs 8 HP / 1 bar; **free at ≤8 HP**; grants iframes).
   - **No Block button** exists on NES.

2. **Rising-Edge vs. Level-Triggered Inputs:**
   - Standard attacks (`B`), throws (`Down+B`), jumps (`A`), specials (`A+B`), and menu confirmations (`START`/`A`) are **rising-edge triggered** — holding `B` does not auto-combo; policies must insert at least a 1-frame release between repeated strikes or special activations.
   - For `A+B` specials, assert both `A` and `B` on the **exact same frame** after at least 1 frame with both released (avoid accidental jump + jump-kick).
   - For `Down+B` throws, hold `DOWN` on the frame `B` transitions `0 → 1` (note: verify in trace whether `DOWN` held slightly before `B` walks downward first or triggers throw cleanly when standing adjacent to an enemy).

3. **Opposing D-Pad (`L+R`, `U+D`):**
   - Standard NES `fceumm` passes raw controller bits unless masked by harness, while Konami's input parser typically prioritizes one direction or cancels movement. Do **not** rely on opposing D-pad glitches; emit clean single-axis or legal diagonal directions only.

4. **Stage 2 — Ocean Surfing Quirk:**
   - The first part of Scene 2 places the Turtle on an **auto-scrolling motorized surfboard**. Horizontal positioning moves freely within the viewport while the ocean scrolls right continuously; dodging electric mines, waves, and surfing Foot Soldiers requires jumping (`A`) and Y-lane positioning rather than walking right to advance the camera. Policy must switch to a **surfing-mode handler** whenever `0x0058` is in the Ocean surfing sub-scene.

5. **Stage 7 — Elevator Auto-Scrolling Quirk:**
   - Scene 7 begins with a **vertical auto-scrolling open-air elevator** riding up a Manhattan skyscraper. Horizontal movement is constrained to the elevator platform width, camera advances vertically on a timer/wave schedule rather than player X, and enemies/falling debris enter from above and sides. Policy must switch to an **arena survival / wave-clear handler** (do not hold `RIGHT` blindly into hazards or wall corners).

6. **Lag Frames, Sprite Flicker & Input Drops:**
   - Like most NES beat-'em-ups, heavy waves (3+ Foot Soldiers + projectiles + explosions) cause **CPU slowdown / lag frames** where controller polling is skipped.
   - Screen-lock transitions ("GO!" unlock, stage scroll locks, boss intro entrances, and cutscenes between stages) also ignore player input for multi-second windows. Policies should gate attacks/combos on RAM state (idle/controllable state byte & enemy proximity) rather than fixed frame counts.

7. **Konami MMC3 Anti-Piracy Trap (DO NOT PATCH PRG ROM):**
   - Konami embedded an anti-piracy integrity/mapper check in TMNT III: if tripped on bootlegs or modified ROMs, the game **doubles incoming damage, slashes player attack damage, and makes Shredder completely immortal** (`[sourced]`, Wikipedia / Reddit).
   - Because Clean Any% runs the unmodified authentic US ROM (`sha1 30b6afb694ab5045b88f723a1ade44575c33fb69`) with zero RAM/ROM patches, this trap will **not** trigger — but never apply ROM patches or test hacks that touch PRG checksum regions.

8. **Emulator Core Parity:**
   - `NesFastFactory` (`fceumm_fast_libretro.so`) is verified frame-for-frame bit-exact against stock `stable-retro` `fceumm`; no DSP divergence concern (unlike SNES).

---

## 5. Open Questions for a Single `<10s` Verification Trace

Run **one short scripted trace** (from cold power-on → Turtle Select → Stage 1 Beach → first Foot Soldier wave → Rocksteady, ~2,500–4,000 frames, `<10s` CPU) to resolve every remaining unknown in one pass:

1. **Boot, Character Select & Game Mode Bytes:**
   - Confirm `0x0068` values for Leonardo / Raphael / Michelangelo / Donatello while tapping `RIGHT` on Player Select (verify exact order `0, 1, 2, 3`).
   - Identify the exact **game mode / screen state byte** in `$0000–$00FF` distinguishing: Title → Player Select → Intro Cutscene → Active Gameplay → Stage Clear → Game Over → Ending/Credits (to replace the pixel-mean heuristic `obs_mean <= 55.0` in [ram.py](../ram.py)).
   - Confirm exact initial values of `0x006A` (lives), `0x006C–0x006D` (score: BCD vs binary), `0x0058` (first playable scene ID: `0x00` vs `0x01`), `0x0053` (timer), `0x0040` (normal vs stage-clear value), and `0x07B0` (continues).

2. **Player HP, Invulnerability & Special Cost Mechanics:**
   - Verify `0x04F1` exact full-HP value at Stage 1 spawn (`0x80` = 128 vs `0x7F` = 127 vs `0x10` = 16 vs `0x27`), exact decrement on one `A+B` special press (expected `-8` HP), and exact floor value at 1 bar where `A+B` stops subtracting HP.
   - Verify `0x04FF` behavior on taking a hit (initial iframe count and decrement rate) and during `A+B` special execution.

3. **Player Coordinates, Camera Scroll & Wave-Lock Flags:**
   - Script 30 frames each of `RIGHT`, `LEFT`, `UP`, `DOWN`, `A` (jump), `B` (attack), `DOWN+B` (throw), `A+B` (special) on Stage 1 Beach and diff WRAM `$0000–$07FF` to lock down:
     - Player screen/world `X`, depth `Y` (plus exact walkable `[y_min, y_max]` pixel band), jump height `Z`, facing bit, and player action/animation state byte.
     - Camera horizontal scroll `X` (fine + coarse bytes) and **screen-lock / wave-lock ("GO!") flag**.

4. **Enemy & Boss SoA Table Layout (`$0400–$06FF`):**
   - When the first Foot Soldier wave spawns (and when Rocksteady spawns at Stage 1 end), inspect `$0620–$063F` around `0x0626–0x0628` to determine:
     - Exact enemy slot base index, slot count (e.g., 4–8 slots), stride (`1` for SoA), and which slot bosses occupy.
     - Parallel arrays in `$0400–$06FF` for enemy `active`, `type_id`, `x`, `y`, `z`, `state/ai_phase`, `facing`, and `hitstun/invuln`.
     - Rocksteady's exact initial HP byte at `0x0628` (confirm `64` = `0x40` vs scaled units) and confirm dead value (`0x00` vs `0xFF`).
   - Verify `Down+B` throw triggers instant-kill on a Foot Soldier and check exact frame timing for `Down+B` vs `A+B` rising-edge re-triggers.

5. **Scene IDs & Ending/Credits Predicate (Follow-up Check via Reference Tape):**
   - Once M2 starts, a 1-second replay/checkpoint inspect of the bundled TASVideos #983 tape (`00983-teenagemutantninjaturtles3-nes-xipo.fcm`, listed in [tapes.json](../../../retro_harness/nes_tas/tapes.json)) can log all 14 values of `0x0058` (`1..14`), every boss's exact HP encoding (especially Shredder 256 / Krang 336 / Super Shredder 448), and the exact RAM byte signature of the **ending / staff credits** completion predicate — zero search required.
