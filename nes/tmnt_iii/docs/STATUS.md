# Status — TMNT III (NES)

## Program gate

| Field | Value |
|-------|-------|
| Current maturity | M7 |
| Best verified result | Continuous Clean cold power-on clear (0 deaths, 9 lives & 3 continues remaining at Super Shredder defeat): all 8 stages / 15 internal scenes (0..14) and all 12 bosses (Rocksteady through Krang & Super Shredder) → Ending Cutscene, Cast Roll & Staff Credits, 198,274 frames (3,304.57 s), 1P Donatello, 0 Option Menu cheat codes |
| Last verification | 2026-12-20 |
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

## Verified continuous power-on segments (2026-12-20)

1P Donatello (`turtle_id: 3`, default Normal settings, `option_cheat_used: false`), pure 9-button NES controller input (`(198274, 9)` int8), 0 RAM writes, 0 mid-run state loads, bit-exact across `stable-retro` fceumm and `fceumm_fast_libretro.so`.

| Segment | Frames | Cumulative | Lives | Score | Milestone |
|---------|-------:|-----------:|------:|------:|-----------|
| `s00_boot` | 878 | 878 | 3 | 0 | Cold power-on → 1P Donatello Scene 0 playable |
| `s00_beach_rocksteady` | 12,432 | 13,310 | 4 | 1,394 | Scene 1: Beach (Rocksteady) |
| `s01_ocean_surf` | 8,418 | 21,728 | 4 | 2,084 | Scene 2-1: Ocean Surfboard auto-scroller |
| `s02_battleship_groundchuck` | 8,175 | 29,903 | 5 | 4,741 | Scene 2-2: Marine Battleship (Groundchuck) |
| `s03_bridge_slash_bebop` | 16,245 | 46,148 | 5 | 6,439 | Scene 3: Brooklyn Bridge (Slash & Bebop) |
| `s04_manhattan_ruins` | 21,563 | 67,711 | 6 | 9,302 | Scene 4-1: Manhattan Ruins |
| `s05_underground_dirtbag` | 4,670 | 72,381 | 6 | 10,326 | Scene 4-2: Underground Cavern (Dirtbag) |
| `s06_sewer1_mother_mouser` | 18,610 | 90,991 | 7 | 14,345 | Scene 5-1: Upper Sewer (Mother Mouser) |
| `s07_sewer2_leatherhead` | 2,782 | 93,773 | 8 | 16,945 | Scene 5-2: Lower Sewer (Leatherhead) |
| `s08_techno1_rahzar` | 20,892 | 114,665 | 8 | 18,821 | Scene 6-1: Technodrome Corridor (Rahzar) |
| `s09_techno2_shredder` | 4,058 | 118,723 | 9 | 21,911 | Scene 6-2: Technodrome Core (Shredder) |
| `s10_elevator` | 9,964 | 128,687 | 9 | 22,425 | Scene 7-1: Skyscraper Elevator (vertical auto-scroll) |
| `s11_rooftop_tokka` | 18,724 | 147,411 | 9 | 26,441 | Scene 7-2: Rooftop Arena (Tokka) |
| `s12_ship1_mother_mouser2` | 15,634 | 163,045 | 9 | 29,315 | Scene 8-1: Spaceship Corridor 1 (Mother Mouser 2) |
| `s13_ship2_krang` | 22,686 | 185,731 | 9 | 34,576 | Scene 8-2: Spaceship Corridor 2 (Krang, all 3 forms) |
| `s14_final_super_shredder` | 12,543 | 198,274 | 9→0* | 38,672 | Scene 8-3: Final Chamber (Super Shredder 448 HP → Ending Cutscene, Cast Roll & Staff Credits) |

*\*HUD lives/score clear once the post-credits staff roll begins (`0x0040 == 18`); Donatello finished Super Shredder with 9 lives and 3 continues remaining (0 deaths across the entire run).*

## Checksums & Dual-Core Proof

- `tape_sha256`: `d5f58e6cceff4804fd03e178dfd6accd412fb04dc711ba219c29fa5ff4c0a9a2`
- `final_ram_sha256`: `a9e059141ff7eac2f2795574426f489c956a0e5e8199a1d4b9c96754fadb8c81`
- Ending RAM predicate (`is_ending_or_credits`): `0x0058 == 14`, `0x0040 == 18`, `0x0628 == 0`
- Dual-core replay: `RETRO_MAX_JOBS=2 uv run python -m retro_harness.fastcore.nes replay --jobs 2 nes/tmnt_iii/recordings/tmnt_iii_full_clean_power_on.npz` → `OK` (`198274 frames, RAM a9e059141ff7eac2 on stable-retro (48 s), same on the fast core (15 s); manifest agrees`)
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
