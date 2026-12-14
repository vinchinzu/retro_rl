# Game Dossier — Zelda II: The Adventure of Link (NES)

0-CPU upfront research dossier compiled before expanding M2 instrumentation and
M3+ segment policies. Every RAM row is explicitly tagged `[sourced]` (from
primary docs, not yet checked on our ROM) or `[emulator-verified]` (confirmed in
a live trace on `ZeldaII-Nes`).

---

## 1. Target contract & shortest Clean Any% route

- **ROM target:** US NES (`Zelda II - The Adventure of Link.nes`, SHA-1
  `353489a57f24a429572e76bd455bc51d821f7036`), integration `ZeldaII-Nes`
  (fceumm via `stable-retro`).
- **Start / mode contract:** Cold power-on (`retro.State.NONE`), new save file
  (Slot 1), Clean intervention (0 RAM writes, 0 save-state loads during
  playback).
- **Completion predicate:** Defeat Dark Link in the Great Palace, touch the
  Triforce of Courage, and reach the ending / full staff credits (`$0736` ending
  mode — exact value to confirm when approaching endgame).
- **Route options (Clean):**
  - **Standard Glitchless / No-Wrong-Warp Clean route** (preferred for reliable,
    deterministic graph-navigation M3→M8 progression without fragile memory
    corruption):
    1. **North Palace → Rauru Town:** Exit North Palace west door → overworld
       walk east to Rauru Town → enter Wise Man's basement to learn **Shield**
       spell.
    2. **Parapa Cave → Parapa Palace (Palace 1):** Walk north through forest/cave
       into Parapa Desert → enter Parapa Palace → collect **Candle** → defeat
       **Horsehead** → place Crystal 1 (6 → 5 crystals remaining).
    3. **Ruto Town → Midoro Swamp → Midoro Palace (Palace 2):** Learn **Jump**
       spell in Ruto (and Downward Thrust in Mido later) → collect **Handy
       Glove** → defeat **Helmethead** → place Crystal 2.
    4. **Death Mountain → Saria / Mido / Island Palace (Palace 3):** Collect
       **Hammer**, learn **Life** & **Fairy**, obtain **Downward Thrust**, get
       **Raft** in Palace 3 (defeat **Rebonack**) → cross to East Hyrule.
    5. **East Hyrule (Palaces 4, 5, 6):** Maze Island Palace (**Boots**,
       **Carock**), Ocean Palace (**Flute**, **Gooma**), Three-Eye Rock Palace
       (**Cross**, **Barba**), plus **Reflect**, **Spell**, **Thunder** spells
       (Old Kasuto / New Kasuto) and **Magical Key**.
    6. **Great Palace:** Traverse Great Palace → cast **Thunder** & defeat
       **Thunderbird** → defeat **Dark Link** (left-corner crouch-stab) →
       Triforce & credits.
    - *Estimated splits:* ~25–35 segments (towns, caves, overworld legs, 7
      palaces); ~45–60 min continuous run.
  - **Note on Glitched Any% (Healer / Door-Stack / Fairy-Ceiling Wrong Warp):**
    Modern human Any% (<16 min; see [ZeldaSpeedRuns](https://www.zeldaspeedruns.com/aol/)
    and [TASVideos 4367M](https://tasvideos.org/4367M)) uses Rauru Healer wrong
    warp → Glitch Town door stacking → Great Palace ceiling Fairy warp to skip
    most palaces and Thunderbird. Kept as a future optimization option once
    clean navigation/combat skills are proven; for graph-navigation capability
    track, early splits still begin at North Palace → Rauru Town.

---

## 2. Sourced & verified RAM map

Primary sources:
- [FiendsOfTheElements/z2disassembly (`ram-map.txt`)](https://github.com/FiendsOfTheElements/z2disassembly/blob/main/ram-map.txt)
- [ROM Detectives / Almar's Guides Zelda II RAM tables](https://www.almarsguides.com/)
- Prior local fceumm probe (`nes/zelda_ii/docs/ram_map.md`, 2026-08-29)

### Player kinematics, status, and overworld pose

| Address | Width / Sign | Meaning | Tag | Source / Evidence |
|---|---|---|---|---|
| `0x0012` | `u8` | Global frame counter (increments every NMI) | `[emulator-verified]` | Live trace 2026-12-14 (+1/frame) |
| `0x0019` | `u8` | Link fall-in-hole / visibility / special state (`1` = normal) | `[emulator-verified]` | Live trace 2026-12-14 |
| `0x0029` | `u8` | Side-scroll player Y coordinate (`176` on ground; `0` during spawn load) | `[emulator-verified]` | `ram_map.md` & live trace |
| `0x003B` | `u8` | Side-scroll map page (0-indexed; North Palace starts at 1) | `[emulator-verified]` | `ram_map.md` |
| `0x004D` | `u8` | Side-scroll player X coordinate (within page, 0–255) | `[emulator-verified]` | `ram_map.md` (157 at Level1) |
| `0x0070` | `s8` | Side-scroll horizontal velocity (`hspeed`, `+` right / `-` left) | `[emulator-verified]` | Live trace 2026-12-14 (`+23` right, `-11` left) |
| `0x0073` | `u8` | Overworld Link tile Y (North Palace = 52, Rauru = 54) | `[emulator-verified]` | Live trace 2026-12-14 |
| `0x0074` | `u8` | Overworld Link tile X (North Palace = 23, Rauru = 46) | `[emulator-verified]` | Live trace 2026-12-14 |
| `0x009F` | `u8` | Link facing direction (`1` = right, `2` = left) | `[emulator-verified]` | Live trace 2026-12-14 (`$0066` stayed 0) |
| `0x00A7` | `u8` | Side-scroll Link collision bitflags (`4` = grounded, `0` = airborne) | `[emulator-verified]` | Live trace 2026-12-14 |
| `0x00F7` | `u8` | Raw joypad 1 buttons (`1`=R, `2`=L, `4`=D, `64`=B, `128`=A) | `[emulator-verified]` | Live trace 2026-12-14 |
| `0x00FD` | `u8` | Side-scroll camera scroll X low (`px - camera_x = 112` when scrolling) | `[emulator-verified]` | Live trace 2026-12-14 |
| `0x0479` | `u8` | Jump / airborne state (`0` = grounded, `2` = jumping) | `[emulator-verified]` | Live trace 2026-12-14 |
| `0x0495` | `u8` | Sword swing active (`0` = idle, `1` = swinging) | `[emulator-verified]` | Live trace 2026-12-14 |
| `0x057D` | `s8` | Side-scroll vertical velocity (`vspeed`, `-2` moving up on jump) | `[emulator-verified]` | Live trace 2026-12-14 |
| `0x0700` | `u8` | Lives remaining (starts at 3) | `[emulator-verified]` | `ram_map.md` & `leave_palace.json` |
| `0x0773` | `u8` | Current Magic meter (0–255; starts 127 = 4 bars) | `[emulator-verified]` | `ram_map.md` & `leave_palace.json` |
| `0x0774` | `u8` | Current Life / Health meter (0–255; starts 127 = 4 bars) | `[emulator-verified]` | `ram_map.md` & `leave_palace.json` |
| `0x0775`–`0x0776` | `u16` (BE) | Current Experience Points (EXP) | `[sourced]` | `z2disassembly` / ROM Detectives (0 at Level1) |
| `0x0777` | `u8` | Attack level (1–8) | `[emulator-verified]` | Live trace 2026-12-14 (`1` at start) |
| `0x0778` | `u8` | Magic level (1–8) | `[emulator-verified]` | Live trace 2026-12-14 (`1` at start) |
| `0x0779` | `u8` | Life level (1–8) | `[emulator-verified]` | Live trace 2026-12-14 (`1` at start) |
| `0x0783` | `u8` | Magic containers count (starts at 4) | `[emulator-verified]` | Live trace 2026-12-14 (`4` at start) |
| `0x0784` | `u8` | Heart (Life) containers count (starts at 4) | `[emulator-verified]` | Live trace 2026-12-14 (`4` at start) |
| `unknown` | `u8` | Link invulnerability timer (iframes) | `unknown — verify in combat` | Verify in Parapa Cave / Palace 1 |

### Mode, area, world, camera, and transition state

| Address | Width / Sign | Meaning | Tag | Source / Evidence |
|---|---|---|---|---|
| `0x0561` | `u8` | Side-scroll Area Code / room ID (Rauru: `1`=West, `2`=East, `28`=Error/kid house, `48`=Shield house, `36`=Shield basement) | `[emulator-verified]` | Live Rauru trace 2026-12-14 |
| `0x0706` | `u8` | Overworld continent / map index (`0`=West Hyrule) | `[emulator-verified]` | Live trace 2026-12-14 |
| `0x0707` | `u8` | Active World / sub-map group (`0`=OW/Caves, `1`=West Towns, `2`=East Towns, `3`–`5`=Palaces) | `[emulator-verified]` | Live trace (`0` North Palace/OW, `1` Rauru) |
| `0x0736` | `u8` | Engine / Game mode (`5`=overworld, `11`=side-scroll; transitions: `{1,2,3,4,9,16,22}`) | `[emulator-verified]` | Live trace 2026-12-14 (`9`=room load, `22`=door enter) |
| `0x0748` | `u8` | Sub-area / entry link ID (`44` in Rauru) | `[emulator-verified]` | Live Rauru trace 2026-12-14 |
| `0x074C` | `u8` | Dialogue / text box active (`0`=closed, `2`=open) | `[emulator-verified]` | Live Rauru NPC trace 2026-12-14 |
| `0x0769` | `u8` | Active save file / game started flag (`1` in play) | `[emulator-verified]` | `ram_map.md` |

### Progress, spells, items, and completion flags

| Address | Width / Sign | Meaning | Tag | Source / Evidence |
|---|---|---|---|---|
| `0x077B` | `u8` | Spell: Shield (`0`=no, `1`=learned) | `[emulator-verified]` | Flipped `0 → 1` at Rauru Wise Man (`area=36`) |
| `0x077C` | `u8` | Spell: Jump | `[sourced]` | `z2disassembly` / Almar's Guides |
| `0x077D` | `u8` | Spell: Life | `[sourced]` | `z2disassembly` / Almar's Guides |
| `0x077E` | `u8` | Spell: Fairy | `[sourced]` | `z2disassembly` / Almar's Guides |
| `0x077F` | `u8` | Spell: Fire | `[sourced]` | `z2disassembly` / Almar's Guides |
| `0x0780` | `u8` | Spell: Reflect | `[sourced]` | `z2disassembly` / Almar's Guides |
| `0x0781` | `u8` | Spell: Spell | `[sourced]` | `z2disassembly` / Almar's Guides |
| `0x0782` | `u8` | Spell: Thunder | `[sourced]` | `z2disassembly` / Almar's Guides |
| `0x0785` | `u8` | Item: Candle | `[sourced]` | Fandom / `z2disassembly` |
| `0x0786` | `u8` | Item: Handy Glove | `[sourced]` | Fandom / `z2disassembly` |
| `0x0787` | `u8` | Item: Raft | `[sourced]` | Fandom / `z2disassembly` |
| `0x0788` | `u8` | Item: Boots | `[sourced]` | Fandom / `z2disassembly` |
| `0x0789` | `u8` | Item: Flute | `[sourced]` | Fandom / `z2disassembly` |
| `0x078A` | `u8` | Item: Cross | `[sourced]` | Fandom / `z2disassembly` |
| `0x078B` | `u8` | Item: Hammer | `[sourced]` | Fandom / `z2disassembly` |
| `0x078C` | `u8` | Item: Magical Key | `[sourced]` | Fandom / `z2disassembly` |
| `0x0793` | `u8` | Palace Keys count | `[emulator-verified]` | Live trace 2026-12-14 (`0` at start) |
| `0x0794` | `u8` | Crystals remaining to place (`6` at start → `0` unlocks Great Palace barrier) | `[emulator-verified]` | Live trace 2026-12-14 (`6` at start) |
| `0x0796` | `u8` | Sword techniques bitmask (Downward / Upward Thrust candidate) | `[sourced]` | `0` at start; verify on learning Down Thrust |

### Entity / object table & RNG / tilemap

| Address | Width / Sign | Meaning | Tag | Source / Evidence |
|---|---|---|---|---|
| `0x002A`–`0x002F` | `u8[6]` | Enemy / NPC slot Y positions (slots 0–5) | `[emulator-verified]` | Live Rauru & forest encounter trace |
| `0x003C`–`0x0041` | `u8[6]` | Enemy / NPC slot map page | `[emulator-verified]` | Live Rauru & forest encounter trace |
| `0x004E`–`0x0053` | `u8[6]` | Enemy / NPC slot X positions | `[emulator-verified]` | Live Rauru & forest encounter trace |
| `0x00A1`–`0x00A6` | `u8[6]` | Enemy / NPC type / ID per slot (`13`=Deeler, `34`=Moblin, `20`=Rauru Shield lady) | `[emulator-verified]` | Live Rauru & forest encounter trace |
| `0x00C2`–`0x00C7` | `u8[6]` | Enemy current HP per slot | `[sourced]` | `z2disassembly/ram-map.txt` — verify in Parapa combat |
| `0x051A`–`0x0522` | `u8[9]` | PRNG / RNG shift register bytes | `[emulator-verified]` | Live trace 2026-12-14 |
| `unknown` | — | Overworld roaming encounter sprite coordinates & WRAM tilemap buffer | `unknown — verify when off-road` | Road route to Rauru avoids encounters |

---

## 3. Boss state machines & safe strats

All mandatory bosses for a Clean glitchless clear (strategies sourced from
[StrategyWiki](https://strategywiki.org/wiki/Zelda_II:_The_Adventure_of_Link) and
[ZeldaCollection](https://www.zeldacollection.de/)):

1. **Horsehead (Palace 1 — Parapa):** Armored body; only head is vulnerable.
   Stand just outside mace reach, short-hop and slash head; Shield helps absorb
   stray hits.
2. **Helmethead (Palace 2 — Midoro):** 2 protective helmets detach on first two
   hits and fire projectiles. Jump-slash or Downward Thrust the exposed head.
3. **Rebonack (Palace 3 — Island):** Phase 1 charges on mechanical horse
   (pogo with Downward Thrust onto head). Phase 2 dismounts into Blue
   Ironknuckle sword duel (shield-block + counter-stab).
4. **Carock (Palace 4 — Maze Island):** Immune to sword. Cast **Reflect**
   immediately, align crouch/standing shield height with his fireballs to bounce
   them back into him.
5. **Gooma (Palace 5 — Ocean):** Flail swings high/low. Cast **Shield** (and
   **Jump** if dodging), trade/punish between swings or out-DPS at high Attack.
6. **Barba (Palace 6 — Three-Eye Rock):** Emerges from lava pits and breathes
   fire. Stand at platform edge, react on emergence with jump-slash to face.
7. **Thunderbird (Great Palace):** Invulnerable until **Thunder** is cast. Cast
   **Thunder** immediately, then **Shield** + **Jump** and aerial-slash face
   while weaving through fireballs.
8. **Dark Link (Great Palace — Final Boss):** Move to far-left corner, hold
   **DOWN** (crouch with shield up), and repeatedly tap **B** (sword stab). AI
   repeatedly leaps into the crouched blade for a clean, low-variance win.

*(Exact boss slot HP addresses in `$00C2+X` and invulnerability timers will be
verified when reaching Palace 1.)*

---

## 4. Known control & emulator quirks

- **Rising-edge attacks & jumps:**
  - **B (Sword)** and **A (Jump)** require release frames between swings/jumps
    (holding B will not auto-repeat slashes; holding A extends jump arc).
  - **UP** enters town doors/houses and talks to NPCs when overlapping the door
    or standing beside an NPC — verify rising-edge vs held behavior in Rauru.
  - **START** opens the magic/status menu (select spell with UP/DOWN, cast with
    **SELECT** in play).
- **Overworld movement & transitions:**
  - On the overworld (`$0736 == 5`), Link moves tile-by-tile (16px grid).
  - Holding input during mode transitions (`$0736 in {1, 2, 3, 4, 16}`) can walk
    Link off the arrival tile immediately on control regain; always idle during
    transitions (already verified in `LeavePalacePolicy`).
  - Stepping off roads into forest/swamp/grass spawns wandering shadow encounter
    sprites; staying on road tiles avoids encounters entirely (roads from North
    Palace lead directly south/east to Rauru Town).
- **Opposing D-pad (`L+R`, `U+D`):** Do **not** rely on opposing D-pad
  inputs (standard NES hardware blocks them, and Clean policies must use legal
  inputs).
- **Emulator parity:** Primary evaluation core is `stable-retro` (`fceumm`) with
  9-button NES layout (`retro_harness.nes`). Verify final Clean tapes on
  `stable-retro` `ZeldaII-Nes`.

---

## 5. Open questions for a single `<10s` verification trace

Run **one** scripted `<10s` trace from `Level1` → `NorthPalaceExit` → walk
along the road to **Town of Rauru** → enter Rauru → walk right, crouch, swing
sword, jump, talk to NPC / enter Wise Man's house to settle:

1. Confirm `[sourced]` values at `Level1` and `NorthPalaceExit`:
   - `$0706` (continent), `$0707` (world), `$0561` (area), `$0748` (sub-area),
   - `$0775`–`$0776` (EXP), `$0777`–`$0779` (ATK/MAG/LIFE levels),
   - `$0783`–`$0784` (magic/life containers), `$0793` (keys), `$0794` (crystals),
   - `$077B`–`$0782` (spells), `$0785`–`$078C` (items).
2. Confirm exact overworld tile coordinates `(ow_x, ow_y)` of North Palace
   `(23, 52)` → road path → **Town of Rauru** entrance tile, and verify `$0736`
   transition values when entering a town.
3. Confirm side-scroll kinematics in Rauru / North Palace:
   - `$0066` (facing), `$0070` (hspeed), `$057D` (vspeed), `$00A7` (collision),
   - `$0012` (frame counter), plus find crouch, sword-active, and dialogue/text
     active bytes via RAM diff.
4. Confirm NPC / enemy table layout (`$00A1`–`$00A6`, `$002A`–`$002F`,
   `$004E`–`$0053`, `$003C`–`$0041`, `$00C2`–`$00C7`) in Rauru Town and/or an
   overworld encounter.
5. Confirm whether Rauru's Shield spell basement can be entered cleanly and
   flips `$077B` from `0 → 1`.
