# ALTTP status

A save-state pin is development input; continuous proof is an independently
audited power-on replay from `State.NONE` + blank SRAM with zero loads, zero
RAM writes, and zero deaths.

## Program gate

| Field | Value |
|-------|-------|
| Current maturity | M8 (Full-Game Clean Power-On Credits — USA Vanilla NMG) |
| Best verified result | **C1–C15 Full Game**: All 3 Pendants, Master Sword, Agahnim 1, All 7/7 Crystals, Gold Sword + Silver Arrows, Ganon's Tower (Big Key + Red Mail), Agahnim 2, Ganon, Triforce (`0x19`), and **Staff Credits (`0x1A`)** |
| Last verification | 2026-12-20 |
| Runtime class | Bronze |
| Intervention class | Clean (`0L / 0W / 0D`) |
| Continuous tip | **Staff Credits (`mode=0x1A`)**, `OW 0x88 (120, 407)`, `HP 8/112` (`min_hp=4`), `sword=4` (Gold Sword), `bow=3` (Silver Arrows, 0 arrows remaining after final shot), `armor=2` (Red Mail), `mirror_shield=3`, `prog=3`, `pendants=0x07` (3/3), `crystals=0x7F` (7/7), `splits=17/17` |
| Master tape & ledger | `recordings/mainline/v15_m8_ganon_credits_fast_clean.{npz,json}` |
| Audit script | `scripts/audit_master_tape.py` (standalone, zero route/splice imports) |
| Next maturity gate | Live skill hardening (promote `override` legs in `nmg_mainline.json` to live `skill`/`beam`/`tas_follow` executors) & speed/finding polish |

## Verified power-on progression (`nmg_mainline.json`)

All runs below booted USA vanilla ROM (`sha1=6d4f10a8b10e10dbe624cb23cf03b88bb8252973`)
from `State.NONE` + blank SRAM and passed `scripts/audit_master_tape.py` with
**zero state loads, zero RAM writes, zero deaths**, and exact `tape_sha256` /
`endpoint_sha256` match:

| Stem | Milestone | Frames | Clock | Final Location | HP | Key Progress | `tape_sha256` (prefix) |
|------|-----------|-------:|------:|----------------|---:|--------------|------------------------|
| `v0_c9_clean` | C1 Sanctuary -> Eastern Lobby | 46,646 | 12:57.43 | `IN 0x00C9` | 28/32 | Sword 1, Lamp, `prog=2` | `dcc53193b9de` |
| `v1_c2_eastern_clean` | **C2 Eastern Palace** | 65,648 | 18:14.13 | `OW 0x1E` | 40/40 | Bow, **Pendant of Courage** (`0x04`) | `a704834582c4` |
| `v2_desert_entry_clean` | Boots + Book -> Desert Entry | 76,444 | 21:14.07 | `IN 0x0084` | 40/40 | **Pegasus Boots**, **Book of Mudora** | `9efbb8a2b210` |
| `v3_c3_desert_clean` | **C3 Desert Palace** | 94,792 | 26:19.87 | `OW 0x30` | 48/48 | **Power Glove**, **Pendant of Power** (`0x06`) | `dbad3aef6158` |
| `v4_c4_hera_clean` | **C4 Death Mountain + Tower of Hera** | 119,826 | 33:17.10 | `OW 0x03` | 56/56 | **Magic Mirror**, **Moon Pearl**, **All 3 Pendants** (`0x07`) | `454f2a0e38b1` |
| `v5_c5_dark_world_clean` | **C5 Master Sword + Castle Tower + Agahnim 1** | 149,063 | 41:24.38 | `DW 0x5B` | 56/56 | **Master Sword**, `prog=3`, **Dark World Pyramid** | `fa9b05cd968d` |
| `v6_pod_entry_clean` | Dark World Kiki -> PoD Lobby | 153,183 | 42:33.05 | `IN 0x004A` | 56/56 | Kiki paid (`173->63` rupees), **Palace of Darkness Lobby** | `330701f37d81` |
| `v7_c6_pod_crystal1_clean` | **C6 Palace of Darkness (Crystal 1)** | 179,067 | 49:44.45 | `DW 0x5E` | 64/64 | **Magic Hammer**, Helmasaur King, **Crystal 1** (`0x02`) | `681b2daac6d1` |
| `v8_c7_swamp_crystal2_clean` | **C7 Flippers + Swamp Palace (Crystal 2)** | 251,035 | 1:09:43.92 | `DW 0x7B` | 72/72 | **Zora's Flippers**, **Hookshot**, Arrghus, **Crystal 2** (`0x12`) | `62207e6effd6` |
| `v9_c8_thieves_crystal4_clean` | **C8 Thieves' Town (Crystal 4)** | 277,097 | 1:16:58.28 | `DW 0x58` | 80/80 | **Titan's Mitt**, Blind, **Crystal 4** (`0x32`) | `ec6b1c14dc2f` |
| `v10_c9_skull_woods_crystal3_clean` | **C9 Skull Woods (Crystal 3)** | 302,997 | 1:24:09.95 | `DW 0x40` | 88/88 | **Fire Rod**, Mothula, **Crystal 3** (`0x72`) | `af6e4f0c0b59` |
| `v11_c10_ice_palace_crystal5_clean` | **C10 Ice Palace (Crystal 5)** | 363,626 | 1:41:00.43 | `DW 0x75` | 96/96 | **Blue Mail**, Kholdstare, **Crystal 5** (`0x76`) | `32790c389505` |
| `v12_c11_misery_mire_crystal6_clean` | **C11 Misery Mire (Crystal 6)** | 426,501 | 1:58:28.35 | `DW 0x70` | 104/104 | **Ice Rod**, **Flute Bird**, **Ether**, **Cane of Somaria**, Vitreous, **Crystal 6** (`0x77`) | `47e68d7d3234` |
| `v13_c12_turtle_rock_crystal7_clean` | **C12 Turtle Rock (Crystal 7)** | 484,948 | 2:14:42.47 | `DW 0x47` | 112/112 | **Quake**, **Mirror Shield**, Trinexx, **All 7/7 Crystals** (`0x7F`) | `5c105d577c7d` |
| `v14_m8_ganon_credits_clean` | **M8 Ganon's Tower + Ganon + Credits** | 590,504 | 2:44:01.73 | `Credits (0x1A)` | 32/112 | **Gold Sword**, **Silver Arrows**, **Red Mail**, Agahnim 2, Ganon, **Triforce (`0x19`)**, **Credits (`0x1A`)** | `736c9e3ff098` |
| `v15_m8_ganon_credits_fast_clean` | **M8 Fast C7–C13 Credits (-11:53.72)** | 547,681 | 2:32:08.02 | `Credits (0x1A)` | 8/112 | Fast C7–C13 chain (`-42,823f` vs `v14`), **Gold Sword**, **Silver Arrows**, **Red Mail**, **Triforce (`0x19`)**, **Credits (`0x1A`)** | `19283e11c4b3` |

### Latest verified audit (`v15_m8_ganon_credits_fast_clean`)

- `ROM sha1`: `6d4f10a8b10e10dbe624cb23cf03b88bb8252973` (`vanilla=True`)
- `tape_sha256`: `19283e11c4b3d7d3b42e34858b14987977a9ee7a773259ccfb09a797e306c71e` (`match=True`)
- `endpoint_sha256`: `5ccf0272f0dcc361fd104253732ef769bd3f4319d6e39240812456d4fa2f8743` (`match=True`)
- Final RAM: `game_mode=0x1A` (Staff Credits), `credits_reached=True`, `OW 0x88 (120, 407)`, `dark_world=True`, `hp=8/112` (`min_hp=4`), `sword=4` (Gold Sword), `bow=3` (Silver Arrows; `0` arrows remaining after winning shot), `armor=2` (Red Mail), `lamp=1`, `boots=1`, `gloves=2`, `flippers=1`, `mirror=2`, `pearl=1`, `hookshot=1`, `hammer=1`, `pendants=0x07` (**3/3**), `crystals=0x7F` (**7/7**), `progress=3`, `rupees=64`, `bombs=8`, `magic=20`.
- **Clean audit:** `0` state loads, `0` RAM writes, `0` deaths (`RESULT=PASS`, `435.68s`).
- Review trace, `17/17` NMG splits (`-713.72s` / `-42,823f` vs `v14`), & `190` leg checkpoints: `recordings/review/v15_m8_ganon_credits_fast_clean/`.

## Natural endgame packages (all joined in `v15_m8_ganon_credits_fast_clean`)

- **C12 -> C13 Overworld Bridge (`routes/dark_world_ow/tr_to_gt.py`, all 3 legs VERIFIED):** `35,999f` (`-7,342f` vs `v14`), `min_hp=52`, `0L/0W/0D`, arrives naturally at `IN 0x000C` with `100/112 HP`, Gold Sword (`sw=4`), Silver Arrows (`bow=4`), 10 bombs, 16 arrows (`recordings/c13_ow_fast/`).
- **Ganon's Tower + Agahnim 2 + Ganon + Triforce + Staff Credits (`routes/ganons_tower/{legs,boss}.py`, all 14 legs VERIFIED):** `57,649f` (`-4,566f` vs `v14`), `min_hp=8`, `0L/0W/0D`, `big_key=0x77FC`, `red_mail=2`, `triforce_reached=True`, `credits_reached=True`, `final_mode=0x1A` (`recordings/c13_gt_fast/`).
- **Historical C1 proof (preserved untouched):** `recordings/clean_escape_20261002/controller.tape.npz` (`36,078f`, Sanctuary).

## Reference TAS oracles on disk (`tas/slices/`)

Native `lsnes` (`bsnes v085 Compatibility`) 1-frame-stride WRAM dumps on JP 1.0
(`roms/zelda3_jp.sfc`, SHA-256 `794e040b02c7591b59ad8843b51e7c619b88f87cddc6083a8e7a4027b96a2271`):

- `tas/slices/cal_statue_100/`: **370 slices** (glitchless 100% through PoD, Swamp, Thieves' Town, Tempered Sword, Mire entry)
- `tas/slices/fmp_nmg/`: **164 slices** (glitchless NMG speedrun through all 3 Pendants, Master Sword, Agahnim 1, PoD `0x000B`)
- `tas/slices/fmp_fullinv/`: **377 slices** (published `#3874M` through **all 7 Crystals, Ganon's Tower, Agahnim 2, Ganon, Triforce `0x19`, Credits `0x1A`**)
- `tas/slices/fmp_100_v2/`: **195 slices** (through PoD, Thieves' Town, Hera, Skull Woods)
