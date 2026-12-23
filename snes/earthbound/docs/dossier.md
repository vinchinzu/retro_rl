# EarthBound (SNES) — Research Dossier

Upfront 0-CPU primary-source research compiled from the complete 65816
EarthBound disassembly ([Herringway/ebsrc](https://github.com/Herringway/ebsrc),
cloned locally in gitignored `refs/ebsrc/`), [Data Crystal](https://datacrystal.romhacking.net/),
and EarthBound speedrun/TAS routing references. Every WRAM address below was
computed from `ebsrc/src/bankconfig/common/ram.asm` + `include/structs.asm`
(USA build, `30/30` embedded hex sentinels matched with `0` mismatches) and
starts tagged `[sourced]` until confirmed in our emulator trace.

---

## 1. Target contract & shortest Clean Any% route

- **Target ROM:** `EarthBound (USA)` unheadered FastHiROM (`3,145,728` bytes,
  internal header `EARTH BOUND`, map mode `0x31`, region `0x01`, ver `0x00`).
  - **SHA-1:** `d67a8ef36ef616bc39306aa1b486e1bd3047815a`
  - **SHA-256:** `a8fe2226728002786d68c27ddddf0b90a894db52e4dfe268fdf72a68cae5f02e`
- **Start contract:** Cold power-on with clean/empty SRAM (`power_on_new_game`),
  selecting Slot 1 New Game, **Text Speed = Fast** (`text_speed`), **Sound = Stereo
  or Mono**, **Flavor = Plain**, and **default ("Don't Care") names**
  (Ness, Paula, Jeff, Poo, King, Steak, Rockin) via the built-in naming flow.
- **Runtime / intervention contract:** **Bronze / Clean** — read-only WRAM
  observation and legal SNES controller input only; zero RAM writes and zero
  save-state loads during continuous playback.
- **Exact completion predicate (conjunction of observable evidence):**
  1. `FLG_WIN_GIEGU` (`event_flag(0x049)`) set and/or `GIYGAS_PHASE` (`$7EA97A`)
     observed reaching `0xFFFF` (`DEFEATED`) during the Cave of the Past final
     encounter (after 9 Paula `Pray` cycles).
  2. Post-Giygas epilogue played through `PLAY_CREDITS` (`src/ending/play_credits.asm`):
     `IRQ_CALLBACK` (`$7E0020`) switched to `CREDITS_SCROLL_FRAME`,
     `BG3_Y_POS` (`$7E003B`) and `CREDITS_SCROLL_POSITION` (`$7EB4EB`) advancing
     monotonically toward `CREDITS_LENGTH` (`$11B0`) for a sustained settle
     window (`>= 120` advancing frames), followed by `"The End?"` screen.
- **Shortest Clean Any% route choice:**
  - EarthBound's entire overworld + interiors share a single continuous
    `8192 × 10240` pixel plane (`1024 × 1280` 8px tiles).
  - **Standard Clean Glitchless Any%** (~3h45m–4h15m RTA; predictable, no
    fragile memory corruption):
    1. **Onett Prologue:** Wake up in Ness's room -> check meteor on hilltop ->
       return home & change clothes -> walk with Pokey to rescue Picky ->
       **Starman Jr.** (Buzz Buzz shields; auto-win) -> Buzz Buzz gives
       **Sound Stone** -> Daybreak (`FLG_ONET_DAYBREAK`).
    2. **Onett Main:** Withdraw ATM cash / buy bat & gear -> defeat **Frank** &
       **Frankystein Mark II** at arcade -> Mayor Pirkle gives **Key to the Shack**
       -> Giant Step cave -> **Titanic Ant** (Sanctuary #1) -> Police Station
       (5 Cops + **Captain Strong**) -> road to Twoson opens (`FLG_ONET_GATEOPEN`).
    3. **Twoson & Happy Happy Village:** Meet Apple Kid ($200) -> check Pencil
       Statue in Peaceful Rest Valley -> obtain **Pencil Eraser** -> Happy Happy
       Village -> get **Franklin Badge** from Paula -> defeat **Mr. Carpainter**
       (Franklin Badge reflects Lightning!) -> rescue **Paula** -> Lilliput Steps
       (**Mondo Mole**, Sanctuary #2) -> Everdred / **Wad of Bills** -> free
       Runaway Five at Chaos Theater -> bus to **Threed**.
    4. **Threed & Winters (Jeff):** Trigger hotel zombie ambush -> switch to
       **Jeff** at Snow Wood Boarding School -> acquire **Bad Key Machine** ->
       Brick Road maze -> Dr. Andonuts' Lab -> fly Sky Runner to Threed ->
       **Boogey Tent** -> **Zombie Paper** (Apple Kid) -> underground tunnel ->
       Grapefruit Falls -> **Master Belch** (use **Fly Honey**!) -> Saturn Valley
       -> Milky Well (**Trillionage Sprout**, Sanctuary #3).
    5. **Dusty Dunes Desert & Fourside:** Traverse desert (buy Skip Sandwiches,
       clear **Guardian Diggers** in Gold Mine) -> Fourside -> Topolla Theater
       (free Runaway Five with **Diamond**) -> Department Store blackout
       (**Dept. Store Spook**) -> **Moonside** (**Evil Mani-Mani**) ->
       Monotoli Building (**Clumsy Robot**, rescue Paula) -> **Summers** via
       Sky Runner -> **Dalaam (Poo)** -> Scaraba & Pyramid (**Kraken**,
       **Guardian General**, obtain **Hawk Eye**) -> Deep Darkness
       (**Master Barf**) -> Tenda Village (**Shyness Book** from Onett Library) ->
       Stonehenge Base (**Starman Deluxe**, rescue Dr. Andonuts/Apple Kid) ->
       Lost Underworld -> Lumine Hall (**Electro Specter**, Sanctuary #7) ->
       Fire Spring (**Carbon Dog / Diamond Dog**, Sanctuary #8) + remaining
       Sanctuaries (Rainy Circle **Shrooom!**, Magnet Hill **Plague Rat of Doom**,
       Pink Cloud **Thunder and Storm**).
    6. **Magicant & Cave of the Past:** Complete all 8 melodies -> Magicant ->
       **Ness's Nightmare** (huge stat boost) -> return to Onett for **Meteorite
       Piece** -> Saturn Valley Phase Distorter III -> **Cave of the Past** ->
       **Heavily Armed Pokey + Giygas** -> epilogue & credits.
  - **Glitched Clean Any% (Stairs Glitch / OOB, ~1h20m–1h40m RTA; TAS <45m):**
    Uses only legal controller inputs (`WALKING_STYLE::GHOST` / stair collision
    desync) to walk across the single unified map plane, skipping most of the
    mid-game. *Defer OOB until core movement, menus, and combat work cleanly;*
    evaluate Glitchless first as the robust baseline, and optionally branch a
    Clean OOB route later once state invariants are proven.
  - **Debug Menu / Tent Glitch:** Debug menu requires SRAM/cheat injection (not
    Clean); Tent Glitch is unstable ACE. Excluded from our Clean contract.

---

## 2. Sourced & verified RAM map

Offsets are absolute SNES WRAM addresses (`$7E0000`–`$7FFFFF`; subtract
`$7E0000` to index `env.data.memory.blocks[0x7E0000]`). All rows below are
derived from `ebsrc/src/bankconfig/common/ram.asm` and `include/structs.asm`
(USA build).

| Address | Width / Sign | Meaning | Tag | Source / Evidence |
|---|---|---|---|---|
| `0x7E0002` | `u8` | `FRAME_COUNTER` (incremented every NMI) | `[emulator-verified]` | `boot_probe.py` / `ebsrc` |
| `0x7E000D` | `u8` | `INIDISP_MIRROR` (brightness `0x0F`=full, `0x80`=forced blank) | `[emulator-verified]` | `boot_probe.py` / `ebsrc` |
| `0x7E0020` | `u16` | `IRQ_CALLBACK` (distinguishes overworld vs credits scroll IRQ) | `[sourced]` | `ebsrc/src/bankconfig/common/ram.asm` |
| `0x7E0024` | `u16` | `RAND_A` (primary PRNG state) | `[emulator-verified]` | `boot_probe.py` / `ebsrc` |
| `0x7E0026` | `u16` | `RAND_B` (secondary PRNG state) | `[emulator-verified]` | `boot_probe.py` / `ebsrc` |
| `0x7E0031` | `u16` | `BG1_X_POS` / `0x7E0033` `BG1_Y_POS` (scroll) | `[sourced]` | `ebsrc/src/bankconfig/common/ram.asm` |
| `0x7E003B` | `u16` | `BG3_Y_POS` (credits vertical scroll progress up to `$11B0`) | `[sourced]` | `ebsrc/src/ending/play_credits.asm` |
| `0x7E0065` | `u16` | `PAD_STATE` (P1 current), `+4` `PAD_HELD`, `+8` `PAD_PRESS` | `[sourced]` | `ebsrc/src/bankconfig/common/ram.asm` |
| `0x7E00A7` | `u32` | `TIMER` (global frame timer) | `[sourced]` | `ebsrc/src/bankconfig/common/ram.asm` |
| `0x7E0A62` | `30 × u16` | `ENTITY_SCRIPT_TABLE` (active entity actionscript IDs; `0xFFFF`=unused; 30 slots, stride 2) | `[emulator-verified]` | `boot_probe.py` / `ebsrc` |
| `0x7E0B8E` | `30 × u16` | `ENTITY_ABS_X_TABLE` (world pixel X for entity slots `0..29`; leader = slot 24) | `[emulator-verified]` | `boot_probe.py` / `ebsrc` |
| `0x7E0BCA` | `30 × u16` | `ENTITY_ABS_Y_TABLE` (world pixel Y for entity slots `0..29`) | `[emulator-verified]` | `boot_probe.py` / `ebsrc` |
| `0x7E2AF6` | `30 × u16` | `ENTITY_DIRECTIONS` (`0=U..7=UL`) | `[emulator-verified]` | `boot_probe.py` / `ebsrc` |
| `0x7E2C9A` | `30 × u16` | `ENTITY_NPC_IDS` (NPC config ID per slot; Pokey meteor=`161`, Mom porch=`148`) | `[emulator-verified]` | `opening_v4` / `ebsrc` |
| `0x7E2CD6` | `30 × u16` | `ENTITY_SPRITE_IDS` (overworld sprite ID per slot; police car=`377`, barricade=`199`) | `[emulator-verified]` | `opening_v4` / `ebsrc` |
| `0x7E2D12` | `30 × u16` | `ENTITY_ENEMY_IDS` (overworld enemy group ID per slot) | `[sourced]` | `ebsrc/src/bankconfig/common/ram.asm` |
| `0x7E4372` | `u16` | `LOADED_MAP_TILESET` (`0x7E4370` palette, `0x7E4380/82` `SCREEN_X/Y_PIXELS`) | `[emulator-verified]` | `boot_probe.py` / `ebsrc` |
| `0x7E4A8C` | `u16` | `CURRENT_BATTLE_GROUP` (active/pending encounter group ID; Coil Snake=`1`, Crow=`3`, Starman Jr.=`474`) | `[emulator-verified]` | `onett_daybreak_v1` / `ebsrc` |
| `0x7E4DC2` | `u16` | `BATTLE_MODE` (`0`=overworld, `0xFFFF`=battle) | `[emulator-verified]` | `onett_daybreak_v1` / `ebsrc` |
| `0x7E5D56` | `u16` | `PLAYER_MOVEMENT_FLAGS` (`0x7E5D58` intangibility frames, `0x7E5D60` battle swirl countdown) | `[sourced]` | `ebsrc/src/bankconfig/common/ram.asm` |
| `0x7E5D74` | `u16` | `INPUT_DISABLE_FRAME_COUNTER` (nonzero = player movement locked) | `[emulator-verified]` | `boot_probe.py` / `ebsrc` |
| `0x7E5D9A` | `u16` | `PENDING_INTERACTIONS` (`0x7E5DC2` `USING_DOOR`) | `[emulator-verified]` | `opening_v4` / `ebsrc` |
| `0x7E8650` | `8 × 82B` | `WINDOW_STATS` (`+4` window ID, `+43` current_option, `+45` option_count, `+47` selected_option) | `[emulator-verified]` | `boot_probe.py` / `ebsrc` |
| `0x7E8958` | `s16` | `CURRENT_FOCUS_WINDOW` (`0xFFFF` = no open window/menu/dialogue) | `[emulator-verified]` | `boot_probe.py` / `ebsrc` |
| `0x7E89CA` | `u16` | `BATTLE_MENU_CURRENT_CHARACTER_ID` (which PC is picking battle action; `0`=Ness, `0xFFFF`=none) | `[emulator-verified]` | `onett_daybreak_v1` / `ebsrc` |
| `0x7E9643` | `u16` | `BATTLE_MODE_FLAG` (`1` = in battle; `0x7E9645` `TEXT_PROMPT_WAITING_FOR_INPUT`; `0x7E964D` `BLINKING_TRIANGLE_FLAG`) | `[emulator-verified]` | `boot_probe.py` / `ebsrc` |
| `0x7E97F5` | `473B` | `GAME_STATE`: `+60` (`0x7E9831`) `u32` cash, `+64` (`0x7E9835`) `u32` bank, `+122` (`0x7E986F`) `party_members[6]`, `+130` (`0x7E9877`) `u16` `leader_x_coord`, `+134` (`0x7E987B`) `u16` `leader_y_coord`, `+138` (`0x7E987F`) `u16` `leader_direction`, `+142` (`0x7E9883`) `u16` `walking_style`, `+174` (`0x7E98A3`) `u8` `party_count`, `+176` (`0x7E98A5`) `u16` `camera_mode`, `+178` `auto_scroll_frames`, `+193` (`0x7E98B6`) `u8` `text_speed` (`1`=Fast, `2`=Medium, `3`=Slow), `+468` (`0x7E99C9`) `u32` `timer` | `[emulator-verified]` | `boot_probe.py` / `opening_v4` |
| `0x7E99CE` | `6 × 95B` | `PARTY_CHARACTERS` (Ness=0, Paula=1, Jeff=2, Poo=3, NPC1=4, NPC2=5): `+5` level, `+6` `u32` exp, `+10/12` `u16` max_hp/pp, `+14..20` afflictions, `+35..48` items[14], `+49..52` equip[4], `+69/71` `u16` hp/hp_target, `+75/77` `u16` pp/pp_target | `[emulator-verified]` | `boot_probe.py` (Ness Lv1 30/30 HP, 10/10 PP, ATM Card `177`) |
| `0x7E9C08` | `128B` | `EVENT_FLAGS` (1024 bits, **1-indexed**: byte `(id-1)>>3`, bit `(id-1)&7`); verified `0x1DD` sleep, `0x1D8` meteor Pokey, `0x127` Pokey knock | `[emulator-verified]` | `boot_probe.py` / `opening_v4` |
| `0x7E9F71` | `u16` | `PAJAMA_FLAG` (`1` during Onett intro before changing clothes) | `[emulator-verified]` | `boot_probe.py` |
| `0x7E9F8A` | `u16` | `ENEMIES_IN_BATTLE` (`0x7E9F8C`: `16 × u16` enemy IDs; Starman Jr.=`214`) | `[emulator-verified]` | `onett_daybreak_v1` / `ebsrc` |
| `0x7E9FAC` | `32 × 78B` | `BATTLERS_TABLE` (slots `0..6` allies/NPCs, `8..31` enemies): `+0` `u16` id, `+12` `u8` consciousness, `+14` `u8` ally_or_enemy (`0`=ally, `1`=enemy), `+17/19/21` `u16` hp/hp_target/hp_max, `+23/25/27` `u16` pp/pp_target/pp_max, `+29..35` afflictions | `[emulator-verified]` | `onett_daybreak_v1` (Ness/Pokey/King/Picky/Buzz Buzz/Starman Jr. `200/200 HP`) |
| `0x7EA97A` | `u16` | `GIYGAS_PHASE` (`1..12`, `0xFFFF` = `DEFEATED`) | `[sourced]` | `ebsrc/include/constants/battle.asm` |
| `0x7EB4EB` | `u32` | `CREDITS_SCROLL_POSITION` (`fixed_point`: fraction + integer; `0x7EB4F7` `CREDITS_CURRENT_ROW`) | `[sourced]` | `ebsrc/src/bankconfig/common/ram.asm` |
| `0x7EB539` | `u16` | `PIRACY_FLAG` (must remain `0`; nonzero triggers anti-piracy freeze/extra spawns) | `[emulator-verified]` | `boot_probe.py` (`0` after WRAM init) |
| `0x7EE000` | `64 × 64 u8` | `LOADED_COLLISION_TILES` toroidal 8px tile grid: index `((ty & 63) << 6) \| (tx & 63)` where `tx = x >> 3`, `ty = y >> 3`; `0x80`=`SOLID`, `0x10`=`LADDER/STAIRS`, `0x08`=`SHALLOW_WATER` | `[emulator-verified]` | `boot_probe.py` + `1089/1089` exact match vs ROM decoder |
| `0x7FF800` | `1024 × u16` | `TILE_COLLISION_BUFFER` (block ID -> byte offset into ROM `0x180000` `MAP_DATA_TILE_COLLISION_ARRANGEMENT_TABLE`, paired with ROM `0x160000..0x178000` chunks) | `[emulator-verified]` | `1089/1089` exact match vs `$7EE000` |

---

## 3. Boss state machines & safe strats

All bosses share `BATTLERS_TABLE` (`$7E9FAC`, stride `78B`, enemy slots `8..31`,
`ally_or_enemy == 1`, `consciousness == 1`, `hp` at `+17`, `hp_target` at `+19`).
Note EarthBound's **rolling HP odometer**: a character whose `hp_target == 0`
can still be saved if healed or if the battle ends before `hp` rolls to `0`!

| Boss | Enemy ID | HP | OFF / DEF / SPD | Flag | Safe Reactive Strat |
|---|---|---|---|---|---|
| **Starman Jr.** | `214` | `200` | `11 / 10 / 1` | `FLG_ONET_DAYBREAK` (`0x1A6`) | Scripted tutorial: Buzz Buzz casts PSI Shield Σ; Bash/Defend until Starman Jr. falls to reflected attacks. |
| **Frank** | `131` | `63` | `12 / 17 / 7` | `FLG_WIN_FRANK_ONLY` (`0x203`) | Bash; heal with Hamburger / Lifeup α if `hp_target < 25`. |
| **Frankystein Mark II** | `130` | `91` | `15 / 18 / 4` | `FLG_WIN_FRANK` (`0x040`) | Immediate follow-up after Frank; Bash + heal below 30 HP (uses steam heal). |
| **Titanic Ant** (Sanctuary #1) | `37` | `235` | `19 / 23 / 6` | `FLG_WIN_GIAN_BOSS` (`0x0BE`) | Kill Black Antoid adds or focus with PSI Rockin' α / Bash; watch for Magnet & Lifeup; heal < 35 HP. |
| **Captain Strong** | `80`/`158` | `140` | `20 / 24 / 15` | `FLG_ONET_GATEOPEN` (`0x069`) | After 5 sequential Cops (75 HP each); Bash + Lifeup α. |
| **Mr. Carpainter** | `26` | `262` | `33 / 45 / 8` | `FLG_WIN_CARPAINTER` (`0x044`) | **Must hold Franklin Badge in Ness's inventory** (reflects his deadly Lightning back for ~180 dmg!). |
| **Mondo Mole** (Sanctuary #2) | `41` | `498` | `37 / 50 / 9` | `FLG_WIN_LLPT_BOSS` (`0x0BF`) | Weak to Paralysis/Flash (`0x00` resist!); Paula PSI Freeze / Ness Paralysis + Bash. |
| **Boogey Tent** | `102` | `579` | `43 / 69 / 10` | `FLG_WIN_MATENT` (`0x045`) | Weak to Fire (`F=00`)! Paula PSI Fire α/β + Ness Bash + Jeff Bottle Rockets. |
| **Master Belch** | `93` | `650` | `50 / 88 / 16` | `FLG_WIN_GEPPU` (`0x047`) | **Use Jar of Fly Honey on turn 1** (distracts him completely; otherwise nearly unkillable). |
| **Trillionage Sprout** (Sanctuary #3) | `90`/`180` | `1048` | `54 / 88 / 16` | `FLG_WIN_MLKY_BOSS` (`0x0C1`) | Weak to Fire (`F=00`); heal mushroomization or burst with PSI Fire + Bottle Rockets. |
| **Dept. Store Spook** | `4` | `610` | `82 / 135 / 19` | — | Ness + Jeff only (Paula kidnapped); Big Bottle Rockets + Bash + Lifeup. |
| **Evil Mani-Mani** | `137`/`274` | `860` | `86 / 145 / 15` | `FLG_WIN_MANIMANI` (`0x04B`) | Big Bottle Rockets + PSI Rockin' + heal confusion. |
| **Clumsy Robot** | `146` | `962` | `88 / 137 / 83` | — | Survive/damage until Runaway Five interrupt script triggers win. |
| **Shrooom!** (#4) / **Plague Rat** (#5) / **Thunder & Storm** (#6) | `39/40/128` | `1700 / 1827 / 2065` | `95–111` OFF | `0x0C0 / 0x0C2 / 0x0C3` | Multi Bottle Rockets (Jeff) + PSI Freeze/Fire/Starstorm + Lifeup β/γ. |
| **Starman Deluxe** | `74` | `1400` | `143 / 186 / 27` | — | Multi Bottle Rockets + PSI Shield Σ (blocks Starstorm!). |
| **Electro Specter** (#7) | `116` | `3092` | `148 / 203 / 29` | `0x0C4` | **Franklin Badge** reflects Lightning; Multi Bottle Rockets + PSI Freeze. |
| **Carbon Dog -> Diamond Dog** (#8) | `27 -> 83` | `1672 -> 3344` | `159/167` OFF | `0x0C5` | PSI Shield Σ + Freeze/MBR on Carbon Dog; Shield Σ/β + MBR/Freeze on Diamond Dog. |
| **Ness's Nightmare** | `21`/`42` | `1654` | `172 / 253 / 31` | — | Solo Ness: **Franklin Badge** + PSI Shield β/Σ + Bash + Lifeup γ. |
| **Heavily Armed Pokey + Giygas** | `141` + `34` | `2000` + `9999/2000` | `145–255` | `FLG_WIN_GIEGU` (`0x049`) | Track `GIYGAS_PHASE` (`$7EA97A`): Phase 1 (`1`): MBRs + Brainshock on Pokey (Giygas invuln). Phase 2 (`2..3`): Heavy Bazooka + Rockin'/Freeze (MBRs miss Giygas). Phase 3 (`4..12`): **Paula uses Pray 9 times** while Ness/Jeff/Poo heal/shield/revive; `GIYGAS_PHASE == 0xFFFF` ends fight. |

---

## 4. Known control & emulator quirks

- **Rising-edge vs. held inputs:**
  - Overworld movement is **level-triggered** (`PAD_STATE`, 8-directional D-pad
    with diagonal movement supported!).
  - Menus, dialogue advance (`TEXT_PROMPT_WAITING_FOR_INPUT` /
    `BLINKING_TRIANGLE_FLAG`), and battle command confirmations are
    **rising-edge** (`PAD_PRESS` at `$7E006D`). Always release `A`/`B`/`L` for
    at least 1–2 frames between presses.
  - **Shortcut button `L`:** In EarthBound, `L` acts as context-sensitive
    "Check / Talk To" in the overworld (saves opening the Talk/Check menu!),
    and also advances dialogue! Confirm `L` vs `A` behavior in trace.
- **Anti-piracy (`PIRACY_FLAG` at `$7EB539`):**
  - EarthBound checks SRAM size (`8 KiB` expected, `sram_size=0x03`) and ROM
    checksums at boot and mid-game. A bad SRAM map triggers `PIRACY_FLAG != 0`
    (massive extra enemy spawns and a freeze at Giygas + SRAM wipe!). Always
    assert `PIRACY_FLAG == 0` in our boot trace and periodic watchdog.
- **Naming screen & file select:**
  - Empty Slot 1 -> Text Speed (`Fast` = top or selectable option; verify index)
    -> Sound (`Stereo`/`Mono`) -> Flavor (`Plain`) -> 7 naming prompts (Ness,
    Paula, Jeff, Poo, King, Steak, Rockin). Each prompt has a `"Don't Care"`
    shortcut button (verify exact cursor coordinates / `START` behavior in
    `file_select_menu_loop.asm` and trace) plus a final `"Are you sure? Yes/No"`
    confirmation.
- **Audio/DSP & `SnesFastFactory` parity (VERIFIED):**
  - **Divergence confirmed:** `SnesFastFactory` (`fastcore` C++ Snes9x) diverges from
    `stable-retro` on the 5,593-frame boot tape for **both** `skip_dsp=False` and
    `skip_dsp=True` (`pos=(57354, 0)`, `controllable=False`), whereas `stable-retro`
    replays bit-identically (`ram_sha=3b2341542a7975c1`). **Always use the
    reference `stable-retro` core (`GameSpec("EarthBound-Snes")`)** for EarthBound.
- **WRAM reading:** Always read the full 128 KiB block via
  `bytes(env.data.memory.blocks[0x7E0000])` (matching `snes/chrono_trigger`),
  never high `get_ram()` aliases.

---

## 5. Verification trace results & remaining open questions

Completed in `scripts/boot_probe.py` and `bot.py` (`opening_v4`):

1. **Boot & naming (settled):** File Select opens at frame `557`; Text Speed
   defaults to Medium (`text_speed=2`) and shifts to Fast (`text_speed=1`) with
   one `UP` after 8 settle frames; `UP -> A -> START` picks `"Don't Care"` for
   all 7 prompts (`Ness`, `Paula`, `Jeff`, `Poo`, `King`, `Steak`, `PSI Rockin`);
   Ness wakes up controllable at `(8120, 1106)` on frame `5593..5596` once
   `camera_mode == 0` and `FLG_MYHOME_SLEEPNES_APPEAR` (`0x1DD`) clears.
2. **WRAM & ROM collision (settled):** Core overworld, entity, window, party,
   flag, and `PIRACY_FLAG == 0` addresses verified. Static ROM map block tables
   (`0x160000..0x178000` + `0x180000`) combined with live WRAM `$7FF800`
   (`TILE_COLLISION_BUFFER`) match live `$7EE000` (`LOADED_COLLISION_TILES`)
   **1089/1089 bytes exact** and power global A\* across Onett.
3. **Core parity (settled):** Use reference `stable-retro` only (`SnesFastFactory`
   diverges on both `skip_dsp=False` and `skip_dsp=True`).
4. **Battle WRAM & prologue menus (settled):** Verified live in
   `onett_daybreak_v1` across 4 real battles (Coil Snake `159`, Runaway Dog `121`,
   Spiteful Crow `55`, **Starman Jr.** `214`, `200/200 HP`, battle group `474`
   with Buzz Buzz in ally slot `6` at `2000/2000 HP`). Confirmed `WINDOW_STATS`
   `+43`/`+45` are signed `s16` indices (`-1` when no menu, `0..1` for Yes/No),
   2-frame menu presses are required for 30 Hz menu polling, and `A -> A` ("Talk
   to") talks across couches/counters where `L` says `"No problem here."`.
5. **Remaining M2 open question (for endgame trace):**
   - Verify `GIYGAS_PHASE` (`$7EA97A`) and `PLAY_CREDITS` (`IRQ_CALLBACK`,
     `BG3_Y_POS`, `CREDITS_SCROLL_POSITION`) once endgame states are reached.
