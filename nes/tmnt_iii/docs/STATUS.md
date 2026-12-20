# Status — TMNT III (NES)

## Program gate

| Field | Value |
|-------|-------|
| Current maturity | M7 |
| Best verified result | Continuous Clean cold power-on clear (0 deaths, 9 lives & 3 continues remaining at Super Shredder defeat): all 8 stages / 15 internal scenes (0..14) and all 12 bosses (Rocksteady through Krang & Super Shredder) → Ending Cutscene, Cast Roll & Staff Credits, 204,571 frames (3,409.52 s), 1P Donatello, 0 Option Menu cheat codes |
| Last verification | 2026-12-19 |
| Runtime class | Bronze |
| Intervention class | Clean |

| Field | Value |
|-------|-------|
| Status | **continuous dry run verified (M7)** |
| Integration | `TeenageMutantNinjaTurtlesIII-Nes` |
| ROM zip | `roms/Nintendo/NES/Teenage Mutant Ninja Turtles III - The Manhattan Project.zip` |
| Ready frame (probe) | 878 (cold power-on → 1P Donatello Scene 0 playable) |
| Tape | [tmnt_iii_full_clean_power_on.npz](../recordings/tmnt_iii_full_clean_power_on.npz) |
| Manifest | [tmnt_iii_full_clean_power_on.json](../recordings/tmnt_iii_full_clean_power_on.json) |
| Ending screenshots | [ending_cutscene.png](../recordings/ending_cutscene.png), [ending_credits_mid.png](../recordings/ending_credits_mid.png), [ending_credits.png](../recordings/ending_credits.png) |

## Verified continuous power-on segments (2026-12-19)

1P Donatello (`turtle_id: 3`, default Normal settings, `option_cheat_used: false`), pure 9-button NES controller input (`(204571, 9)` int8), 0 RAM writes, 0 mid-run state loads, bit-exact across `stable-retro` fceumm and `fceumm_fast_libretro.so`.

| Segment | Frames | Cumulative | Lives | Score | Milestone |
|---------|-------:|-----------:|------:|------:|-----------|
| `s00_boot` | 878 | 878 | 3 | 0 | Cold power-on → 1P Donatello Scene 0 playable |
| `s00_beach_rocksteady` | 12,837 | 13,715 | 4 | 1,369 | Scene 1: Beach (Rocksteady) |
| `s01_ocean_surf` | 8,138 | 21,853 | 4 | 2,131 | Scene 2-1: Ocean Surfboard auto-scroller |
| `s02_battleship_groundchuck` | 8,270 | 30,123 | 5 | 4,738 | Scene 2-2: Marine Battleship (Groundchuck) |
| `s03_bridge_slash_bebop` | 17,131 | 47,254 | 5 | 6,454 | Scene 3: Brooklyn Bridge (Slash & Bebop) |
| `s04_manhattan_ruins` | 21,936 | 69,190 | 6 | 9,317 | Scene 4-1: Manhattan Ruins |
| `s05_underground_dirtbag` | 5,928 | 75,118 | 6 | 10,342 | Scene 4-2: Underground Cavern (Dirtbag) |
| `s06_sewer1_mother_mouser` | 20,697 | 95,815 | 7 | 13,639 | Scene 5-1: Upper Sewer (Mother Mouser) |
| `s07_sewer2_leatherhead` | 2,754 | 98,569 | 7 | 14,681 | Scene 5-2: Lower Sewer (Leatherhead) |
| `s08_techno1_rahzar` | 20,687 | 119,256 | 8 | 18,198 | Scene 6-1: Technodrome Corridor (Rahzar) |
| `s09_techno2_shredder` | 3,999 | 123,255 | 9 | 21,288 | Scene 6-2: Technodrome Core (Shredder) |
| `s10_elevator` | 9,215 | 132,470 | 9 | 21,864 | Scene 7-1: Skyscraper Elevator (vertical auto-scroll) |
| `s11_rooftop_tokka` | 18,855 | 151,325 | 9 | 25,880 | Scene 7-2: Rooftop Arena (Tokka) |
| `s12_ship1_mother_mouser2` | 16,042 | 167,367 | 9 | 28,726 | Scene 8-1: Spaceship Corridor 1 (Mother Mouser 2) |
| `s13_ship2_krang` | 25,138 | 192,505 | 9 | 33,842 | Scene 8-2: Spaceship Corridor 2 (Krang, all 3 forms) |
| `s14_final_super_shredder` | 12,066 | 204,571 | 9→0* | 37,938 | Scene 8-3: Final Chamber (Super Shredder 448 HP → Ending Cutscene, Cast Roll & Staff Credits) |

*\*HUD lives/score clear once the post-credits staff roll begins (`0x0040 == 18`); Donatello finished Super Shredder with 9 lives and 3 continues remaining (0 deaths across the entire run).*

## Checksums & Dual-Core Proof

- `tape_sha256`: `fec44c53f1712c1a67c5a8e2b1211b78d1d8807d3aad0246edc7044924fbedf8`
- `final_ram_sha256`: `693a0bc912c6cbd288e7def294b9742f56c35b370a95e966c4451747c76dcb90`
- Ending RAM predicate (`is_ending_or_credits`): `0x0058 == 14`, `0x0040 == 18`, `0x0628 == 0`
- Dual-core replay: `RETRO_MAX_JOBS=2 uv run python -m retro_harness.fastcore.nes replay --jobs 2 nes/tmnt_iii/recordings/tmnt_iii_full_clean_power_on.npz` → `OK` (`204571 frames, RAM 693a0bc912c6cbd2 on stable-retro (49 s), same on the fast core (16 s); manifest agrees`)
- Visual verification: Turtle Blimp ending epilogue (`ending_cutscene.png`), grayscale boss cast roll `ROCKSTEADY` (`ending_credits_mid.png`), and Konami Staff Credits `GRAPHIC DESIGNED BY / YASUJI TERADA / TETSUROU EGUCHI / ...` (`ending_credits.png`)

## Done

- Upfront dossier (`docs/dossier.md`) and full Konami SoA WRAM entity map (`ram.py`, `docs/ram_map.md`)
- Full-game reactive combat policy (`policy.py::reactive_policy`) exploiting legal `Down+B` throw instant-kills and `A->A+B` special (free at `0x04F1 == 0`) + parallel beam solver (`solver.py`, `scripts/solve_game.py`)
- Verified Clean Bronze cold power-on 0-death clear across all 15 internal scenes and all 12 bosses (0 RAM writes, 0 mid-run loads, 0 Option Menu cheat codes)
- Bit-exact dual-core verification (`stable-retro` fceumm and `fceumm_fast_libretro.so`) and visual ending inspection

## Not done

- M8 full audiovisual MP4 capture (`tmnt_iii_full_clean_power_on.mp4`)

## Next

Encode M8 full audiovisual MP4 capture from `nes/tmnt_iii/recordings/tmnt_iii_full_clean_power_on.npz`.
