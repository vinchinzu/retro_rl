# Status — TMNT II (NES)

## Program gate

| Field | Value |
|-------|-------|
| Current maturity | M7 |
| Best verified result | Continuous Clean cold power-on clear: all 12 stages (Scenes 1–7, Rocksteady through Krang & Shredder) → Ending Epilogue & Staff Credits, 139,538 frames (2,325.63 s), 0 title codes, 3 lives & 3 continues remaining |
| Last verification | 2026-12-20 |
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

## Verified continuous power-on segments (2026-12-20)

Default 1P Leonardo (`title_codes_used: false`), pure 9-button NES controller input (`(139538, 9)` int8), 0 RAM writes, 0 mid-run state loads, bit-exact across `stable-retro` fceumm and `fceumm_fast_libretro.so`.

| Segment | Frames | Cumulative | Lives | Score | Milestone |
|---------|-------:|-----------:|------:|------:|-----------|
| `s00_boot` | 745 | 745 | 2 | 0 | Cold power-on → 1P Leonardo Stage 0 playable |
| `s00_fire_building` | 8,348 | 9,093 | 2 | 101 | Scene 1-1: Fire Building |
| `s01_rocksteady` | 2,761 | 11,854 | 2 | 112 | Scene 1-2: April's Apartment (Rocksteady) |
| `s02_streets_bebop` | 11,289 | 23,143 | 2 | 307 | Scene 2-1: NYC Streets (Bebop) |
| `s03_sewers_baxter` | 11,464 | 34,607 | 3 | 514 | Scene 2-2: NYC Sewers (Baxter Human) |
| `s04_snow_tora` | 11,486 | 46,093 | 3 | 596 | Scene 3-1: Snowy Central Park (Tora) |
| `s05_garage_fly_baxter` | 12,342 | 58,435 | 3 | 848 | Scene 3-2: Parking Garage (Baxter Fly) |
| `s06_highway_foot` | 11,345 | 69,780 | 4 | 1,075 | Scene 4-1: Highway / Skateboard 1 |
| `s07_skateboard` | 4,601 | 74,381 | 4 | 1,097 | Scene 4-2: Highway / Skateboard 2 |
| `s08_factory_granitor` | 16,218 | 90,599 | 4 | 1,352 | Scene 5: Secret Factory (Granitor) |
| `s09_dojo_shogun` | 18,049 | 108,648 | 5 | 1,604 | Scene 6: Dojo (Shogun) |
| `s10_techno_traag` | 19,542 | 128,190 | 5 | 1,906 | Scene 7-1: Technodrome (General Traag) |
| `s11_krang_shredder` | 11,348 | 139,538 | 3 | 1,908 | Scene 7-2: Technodrome Core (Krang & Shredder → Ending & Staff Credits) |

## Checksums & Dual-Core Proof

- `tape_sha256`: `1346d7d796d2d04d1e53cab3504eacb1241cd96d6239f0d19d7a3219c31f50c1`
- `final_ram_sha256`: `de99d35b42dc0b5bea7641cce3bfdb9044360371a702b4d62ec1f8a45ed27d05`
- Ending RAM predicate (`is_ending_or_credits`): `0x0042 == 12`, `0x0041 == 8`, `0x056F == 0`
- Dual-core replay: `RETRO_MAX_JOBS=2 uv run python -m retro_harness.fastcore.nes replay --jobs 2 nes/tmnt_ii/recordings/tmnt_ii_full_clean_power_on.npz` → `OK` (`139538 frames, RAM de99d35b42dc0b5b on stable-retro (62 s), same on the fast core (16 s); manifest agrees`)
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
