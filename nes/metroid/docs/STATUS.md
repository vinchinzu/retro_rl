# Status — Metroid (NES)

## Program gate

| Field | Value |
|-------|-------|
| Current maturity | M7 |
| Best verified result | Cold power-on → Morph Ball → Bombs → Energy Tank → Kraid → Long Beam → Ice Beam → High Jump Boots → Ridley → Tourian → 5 Zebetites → Mother Brain Defeated → Escape Shaft → Escape Elevator → Ending / Mission Complete |
| Last verification | 2026-12-18 |
| Runtime class | Bronze |
| Intervention class | Clean |

| Field | Value |
|-------|-------|
| Status | **M7 full-game Clean cold power-on verified** (0 RAM writes, 0 mid-run state loads, bit-exact dual-core parity) |
| Integration | `Metroid-Nes` |
| ROM zip | `roms/Nintendo/NES/Metroid.zip` |
| Full tape | [metroid_full_clean_power_on.npz](../recordings/metroid_full_clean_power_on.npz) (`143,944` frames, `2399.07s` / `39m 59s` at 60 Hz, `164` chained segments) |
| Full manifest | [metroid_full_clean_power_on.json](../recordings/metroid_full_clean_power_on.json) |
| Ending screenshot | [ending_credits.png](../recordings/ending_credits.png) (`GREAT !! YOU FULFILED YOUR MISSION. IT WILL REVIVE PEACE IN SPACE...`) |
| `tape_sha256` | `3a805b7e7a078b00e37bba16459187476ea0d9e8b215c4524ccbc3aa8c419304` |
| `final_ram_sha256` | `023472aaca47b5f133a6972ae5df9ae88898360944713fd16270703cd13f8595` |

## Verified full-game splits (cold power-on, 0 RAM writes, 0 mid-run loads)

| Milestone | Segment | Frame | Time (60 Hz) |
|-----------|---------|-------|--------------|
| Boot | `00_boot` | 598 | 9.97s |
| Morph Ball | `01_morph_ball` | 1,073 | 17.88s |
| First Missiles | `08_first_missiles` | 7,651 | 127.52s |
| Bombs | `17d_bombs_25_5` | 17,041 | 284.02s |
| Energy Tank 1 | `19a_etank_25_7` | 20,424 | 340.40s |
| Kraid's Lair | `20g_ride_to_kraid` | 27,735 | 462.25s |
| Kraid Chamber | `21l_enter_kraid_8_29` | 36,847 | 614.12s |
| Kraid Defeated | `22_kill_kraid` | 37,851 | 630.85s |
| Long Beam | `24i_long_beam` | 60,066 | 1001.10s |
| Ice Beam | `24q_ice_beam` | 67,735 | 1128.92s |
| Norfair | `24t_ride_to_norfair` | 76,146 | 1269.10s |
| High Jump Boots | `25f_high_jump` | 81,412 | 1356.87s |
| Ridley's Lair | `25l_ride_to_ridley` | 86,309 | 1438.48s |
| Ridley Defeated | `26h_kill_ridley` | 93,983 | 1566.38s |
| Tourian | `28l_ride_to_tourian` | 128,646 | 2144.10s |
| Mother Brain Room | `30a_enter_mb_room` | 134,456 | 2240.93s |
| Mother Brain Defeated | `30g_kill_mother_brain` | 140,907 | 2348.45s |
| Escape Shaft | `31a_enter_escape_shaft` | 141,643 | 2360.72s |
| Escape Elevator | `31e_escape_elevator_ending` | 143,464 | 2391.07s |
| Ending / Staff Credits | `31f_ending_display` | 143,944 | 2399.07s |

## Verification evidence

- Cold power-on replay (`retro.State.NONE`, 0 RAM writes, 0 mid-run state loads) reaches `engine=1, mode=7, title=29 (0x1D), beaten=1 ($6883 > 0)` with visual mission-complete ending screen confirmed in [ending_credits.png](../recordings/ending_credits.png).
- Dual-core parity check (`RETRO_MAX_JOBS=2 uv run python -m retro_harness.fastcore.nes replay --jobs 2 nes/metroid/recordings/metroid_full_clean_power_on.npz`): exit 0, `RAM 023472aaca47b5f1 on stable-retro, same on the fast core; manifest agrees`.

## Done

- Full Any% cold power-on solver (`nes/metroid/solver.py` + `nes/metroid/scripts/solve_game.py`) chaining 164 cached controller-only segments from power-on through Brinstar, Kraid's Lair, Norfair, Ridley's Lair, Tourian (5 Zebetites + Mother Brain), Escape Shaft, and Ending / Mission Complete.
- Verified RAM & WRAM instrumentation covering navigation, equipment, missiles, boss flags, Zebetite barrier slots (`$0758..$077F`), Mother Brain status/hit counter (`$0098/$0099`), and ending completion (`$6883`).
- Clean Bronze M7 tape, manifest JSON, ending screenshot, and bit-exact dual-core parity verification.

## Next

- Encode M8 audiovisual capture from `nes/metroid/recordings/metroid_full_clean_power_on.npz`.
