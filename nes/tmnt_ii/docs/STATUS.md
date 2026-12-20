# Status — TMNT II (NES)

## Program gate

| Field | Value |
|-------|-------|
| Current maturity | M7 |
| Best verified result | Continuous Clean cold power-on clear: all 12 stages (Scenes 1–7, Rocksteady through Krang & Shredder) → Ending Epilogue & Staff Credits, 152,851 frames (2,547.52 s), 0 title codes, 3 lives & 3 continues remaining |
| Last verification | 2026-12-19 |
| Runtime class | Bronze |
| Intervention class | Clean |

| Field | Value |
|-------|-------|
| Status | **continuous dry run verified (M7)** |
| Integration | `TeenageMutantNinjaTurtlesII-Nes` |
| ROM zip | `roms/Nintendo/NES/Teenage Mutant Ninja Turtles II - The Arcade Game.zip` |
| Ready frame (probe) | ~745 (cold power-on → Leonardo Stage 0 playable) |
| Tape | [tmnt_ii_full_clean_power_on.npz](../recordings/tmnt_ii_full_clean_power_on.npz) |
| Manifest | [tmnt_ii_full_clean_power_on.json](../recordings/tmnt_ii_full_clean_power_on.json) |
| Ending screenshots | [ending_start.png](../recordings/ending_start.png), [ending_mid.png](../recordings/ending_mid.png), [ending_credits.png](../recordings/ending_credits.png) |

## Verified continuous power-on segments (2026-12-19)

Default 1P Leonardo (`title_codes_used: false`), pure 9-button NES controller input (`(152851, 9)` int8), 0 RAM writes, 0 mid-run state loads, bit-exact across `stable-retro` fceumm and `fceumm_fast_libretro.so`.

| Segment | Frames | Cumulative | Lives | Score | Milestone |
|---------|-------:|-----------:|------:|------:|-----------|
| `s00_boot` | 745 | 745 | 2 | 0 | Cold power-on → 1P Leonardo Stage 0 playable |
| `s00_fire_building` | 9,347 | 10,092 | 2 | 101 | Scene 1-1: Fire Building |
| `s01_rocksteady` | 3,389 | 13,481 | 2 | 112 | Scene 1-2: April's Apartment (Rocksteady) |
| `s02_streets_bebop` | 12,726 | 26,207 | 2 | 307 | Scene 2-1: NYC Streets (Bebop) |
| `s03_sewers_baxter` | 15,800 | 42,007 | 3 | 537 | Scene 2-2: NYC Sewers (Baxter Human) |
| `s04_snow_tora` | 13,099 | 55,106 | 3 | 625 | Scene 3-1: Snowy Central Park (Tora) |
| `s05_garage_fly_baxter` | 12,605 | 67,711 | 3 | 835 | Scene 3-2: Parking Garage (Baxter Fly) |
| `s06_highway_foot` | 13,877 | 81,588 | 4 | 1,061 | Scene 4-1: Highway / Skateboard 1 |
| `s07_skateboard` | 4,729 | 86,317 | 4 | 1,089 | Scene 4-2: Highway / Skateboard 2 |
| `s08_factory_granitor` | 16,151 | 102,468 | 4 | 1,364 | Scene 5: Secret Factory (Granitor) |
| `s09_dojo_shogun` | 20,117 | 122,585 | 5 | 1,609 | Scene 6: Dojo (Shogun) |
| `s10_techno_traag` | 19,237 | 141,822 | 5 | 1,909 | Scene 7-1: Technodrome (General Traag) |
| `s11_krang_shredder` | 11,029 | 152,851 | 3 | 1,913 | Scene 7-2: Technodrome Core (Krang & Shredder → Ending & Staff Credits) |

## Checksums & Dual-Core Proof

- `tape_sha256`: `8829de70e01a013d1a1724ebc1bbbf57d6bf25a01d4c40fb76706f0ea849f173`
- `final_ram_sha256`: `474c6b6200715065449f4c4bcb7276587cbd32277fb25ce1f5edc21a2fb53c0a`
- Ending RAM predicate (`is_ending_or_credits`): `0x0042 == 12`, `0x0041 == 8`, `0x056F == 0`
- Dual-core replay: `RETRO_MAX_JOBS=2 uv run python -m retro_harness.fastcore.nes replay --jobs 2 nes/tmnt_ii/recordings/tmnt_ii_full_clean_power_on.npz` → `OK` (`152851 frames, RAM 474c6b6200715065 on stable-retro (38 s), same on the fast core (11 s); manifest agrees`)
- Visual verification: Technodrome explosion (`ending_start.png`), `EPILOGUE` scroll (`ending_mid.png`), and NYC skyline with Turtle Blimp & `CONGRAT...` credits scroll (`ending_credits.png`)

## Done

- Upfront dossier (`docs/dossier.md`) and full Konami 18-slot WRAM entity map (`ram.py`)
- Full-game reactive combat policy (`policy.py::reactive_policy`) + parallel beam solver (`solver.py`, `scripts/solve_game.py`)
- Verified Clean Bronze cold power-on clear across all 12 stages and all 10 mandatory bosses (0 RAM writes, 0 mid-run loads, 0 title codes)
- Bit-exact dual-core verification (`stable-retro` fceumm and `fceumm_fast_libretro.so`) and visual ending inspection

## Not done

- M8 full audiovisual MP4 capture (`tmnt_ii_full_clean_power_on.mp4`)

## Next

Encode M8 full audiovisual MP4 capture from `nes/tmnt_ii/recordings/tmnt_ii_full_clean_power_on.npz`.
