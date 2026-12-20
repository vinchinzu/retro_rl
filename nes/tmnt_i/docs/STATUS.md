# Status — TMNT (NES)

## Program gate

| Field | Value |
|-------|-------|
| Current maturity | M7 (Clean cold power-on, dual-core verified) |
| Best verified result | Full game cleared from cold power-on to Ending/Credits (`"THE ADVENTURE OF THE TEENAGE MUTANT NINJA TURTLES IS CONCLUDED."`, **89,715 frames**, 1495.25 s, **all 4 turtles alive** `[1, 3, 6, 1]`, 8/8 Dam bombs defused) |
| Last verification | 2026-12-19 |
| Runtime class | Bronze |
| Intervention class | Clean (0 RAM writes, 0 mid-run loads) |
| Tape | `nes/tmnt_i/recordings/tmnt_i_full_clean_power_on.npz` (SHA-256 `79a0daaf15c0218cb9c5465c56e98dd37a57a299c76cc19f791eae2af75c8057`) |
| Manifest | `nes/tmnt_i/recordings/tmnt_i_full_clean_power_on.json` |
| Ending screenshot | `nes/tmnt_i/recordings/ending_credits.png` |
| Dual-core final RAM SHA-256 | `076f52724d99fa865285ee5ecc42da75d89a3fca35d8030b8f4ab870a38e345b` (identical on `stable-retro` 23 s and `fceumm_fast_libretro` 8 s) |

| Field | Value |
|-------|-------|
| Status | **Complete (Clean M7 verified)** |
| Integration | `TeenageMutantNinjaTurtles-Nes` |
| ROM zip | `roms/Nintendo/NES/Teenage Mutant Ninja Turtles.zip` |
| Solver | `nes/tmnt_i/{policy.py,routes.py,routes_late.py,routes_a4_end.py,routes_final.py,solve_a1.py,solve_a2.py,solve_game.py}` (all `< 1,000 LOC`) |
| Unit tests | `QT_QPA_PLATFORM=offscreen uv run pytest nes/tmnt_i/tests -q` |

## Verified Checkpoint Frontier (Cold Power-On, Continuous Tape)

All checkpoints under `nes/tmnt_i/recordings/checkpoints/` (`*.{state,npz,json}`):

| Checkpoint | Frame | Area / Room | World Pos | Active | HPs `[Leo, Raph, Mike, Don]` | Key Progress |
|------------|------:|-------------|-----------|--------|------------------------------|--------------|
| `a1_boot` | 520 | A1 R16 | `(160, 296)` | Don (3) | `[128, 128, 128, 128]` | Cold boot → Area 1 Overworld → Donatello swap |
| `a1_bebop` | 2,318 | A1 R16 | `(344, 320)` | Don (3) | `[128, 128, 128, 102]` | Manhole D (`R88`) + **Bebop defeated** |
| `a1_gh` | 4,288 | A1 R16 | `(52, 116)` | Don (3) | `[128, 128, 128, 92]` | Manholes G→H (`R99`) + Chainsaw mini-boss |
| `a1_rocksteady` | 7,626 | A2 R22 | `(128, 136)` | Don (3) | `[128, 128, 128, 60]` | Building I (`R108`) + **Rocksteady defeated** + April untied |
| `a2_bldg_a` | 12,124 | A2 R22 | `(88, 88)` | Don (3) | `[128, 128, 128, 42]` | Area 2 Building A (`R114`) 3 floors cleared |
| `a2_dam` | 20,848 | A2 R125 | `(1792, 472)` | Mike (2) | `[22, 32, 22, 42]` | **All 8/8 Dam bombs defused**, all 4 turtles alive |
| `a3_missiles` | 28,744 | A3 R26 | `(200, 164)` | Don (3) | `[22, 32, 22, 35]` | Area 3 Building A (`R154`): **10 Missiles** + Pizza heal |
| `a3_van_j` | 33,838 | A3 R228 | `(312, 140)` | Don (3) | `[22, 32, 22, 7]` | Party Wagon NYC drive → Building J |
| `a3_j_k` | 36,823 | A3 R26 | `(608, 720)` | Leo (0) | `[128, 3, 22, 7]` | Building J / Sewer (`R228`) cleared + Full Pizza heal on Leo |
| `a3_mecha` | 42,113 | A4 R53 | `(896, 936)` | Leo (0) | `[10, 3, 22, 7]` | **Mecha Turtle (Phases 1 & 2) defeated**, Splinter rescued → Area 4 |
| `a4_r250` | 48,311 | A4 R53 | `(920, 748)` | Don (3) | `[1, 3, 13, 71]` | `R250` 3 rooftop gaps crossed via auto-rope + Half-Pizza (`7→71 HP`) |
| `a4_mid` | 56,987 | A4 R53 | `(472, 104)` | Don (3) | `[1, 3, 13, 112]` | `R14→R26→R35→R48→R51→R61`, `$5E/$B0` locks cleared, Full Pizza |
| `a4_mouser` | 66,252 | A5 R71 | `(512, 280)` | Mike (2) | `[1, 3, 6, 10]` | **Giant Mouser (`b5=144→0`)** + slot-6 mini-mouser defeated → Area 5 |
| `a5_technodrome` | 73,570 | A6 R186 | `(1456, 140)` | Don (3) | `[1, 3, 6, 3]` | SW tunnel (`m5d=4==m55=4`) → **Technodrome Exterior (`b5=128→0`)** → Area 6 |
| `a6_r186` | 78,142 | A6 R230 | `(674, 684)` | Don (3) | `[1, 3, 6, 48]` | `R186`: Full Pizza (`3→128 HP`) + 20 Boomerangs + `x=1135` ladder → `x=892` pit → `0x7f=28` door |
| `a6_r230` | 80,488 | A6 R0 | `(96, 332)` | Don (3) | `[1, 3, 6, 1]` | `R230` cleared → Final Hallway (`R0`) |
| `a6_hallway` | 85,298 | A6 R20 | `(128, 32)` | Leo (0) | `[1, 3, 6, 1]` | `R0` Final Hallway no-hit + 35-HP Jetpack mini-boss killed by Leo (`b5=35→0`) → **Shredder Room (`R20`)** |
| `a6_shredder_ko` | 86,515 | A6 R20 | `(200, 156)` | Leo (0) | `[1, 3, 6, 1]` | **Shredder (`b5=160→0`) defeated no-hit by 1-HP Leonardo** |
| `a6_shredder` | 89,715 | A6 R20 | `(0, 0)` | Leo (0) | `[1, 3, 6, 1]` | **Ending/Credits finale screen** (`cc=3, cd=1, d1=1`, 134 f before soft reset @ +3334 f) |

## Done

- Complete Clean cold power-on playthrough across all 6 Areas + Ending/Credits, **all 4 turtles alive, 0 deaths, 0 RAM writes, 0 mid-run state loads**.
- Verified dual-core parity (`stable-retro` + `fceumm_fast_libretro`) on `tmnt_i_full_clean_power_on.npz` (`RAM 076f52724d99fa86`).
- Verified ending predicate `is_ending_or_credits(ram)` updated to accept `ram[0x00D1] in (1, 3)` (actual observed value `1` on the Leo ending cutscene).
- Visually inspected `nes/tmnt_i/recordings/ending_credits.png` showing `"THE ADVENTURE OF THE TEENAGE MUTANT NINJA TURTLES IS CONCLUDED."`.
- All Python files under `nes/tmnt_i/` refactored `< 1,000 LOC` (largest: `routes_final.py` at 872 LOC).
- Throwaway `debug_*.{png,state}` artifacts removed.

## Not done

- Optional future work: wire `solve_area6` end-to-end into `solve_game.py` `--up-to all` and optimize route duration (current Clean run: 89,715 frames vs 59,311f TAS reference).

## Next

Clean M7 verified and landed; no blocking work remains.
