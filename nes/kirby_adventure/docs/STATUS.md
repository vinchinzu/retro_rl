# Status — Kirby's Adventure (NES)

## Program gate

| Field | Value |
|-------|-------|
| Current maturity | M7 |
| Best verified result | Clean cold power-on (`retro.State.NONE`, 0 state loads, 0 RAM writes) → Worlds 1–7 (all stages & bosses: Whispy Woods, Paint Roller, Mr. Shine & Mr. Bright, Kracko, Heavy Mole, Meta Knight) → Fountain of Dreams (**King Dedede → Nightmare Orb → Nightmare Wizard**) → **Staff Credits & "THE END" / "BYE BYE"** (`388,200` frames / `6470.00s`, 6/6 HP, 6 lives, score `1,093,350`). Bit-exact dual-core parity verified on `stable-retro` (`fceumm`) and `fceumm_fast_libretro`. |
| Last verification | 2026-12-19 |
| Runtime class | Bronze |
| Intervention class | Clean |

| Field | Value |
|-------|-------|
| Status | **M7 verified (full-game Clean cold power-on clear to Staff Credits & THE END, dual-core verified)** |
| Integration | `KirbysAdventure-Nes` |
| ROM zip | `roms/Nintendo/NES/Kirby's Adventure.zip` |
| Total frames | `388,200` (`6470.00s` / `1h 47m 50s`) |
| Verified tape | [kirby_adventure_full_clean_power_on.npz](../recordings/kirby_adventure_full_clean_power_on.npz) (`sha256: a7b85038a55dc4678a8d388c36266dddfff964bc1b3a6cd6102b81a663fadbdc`) |
| Verified manifest | [kirby_adventure_full_clean_power_on.json](../recordings/kirby_adventure_full_clean_power_on.json) |
| Final RAM hash | `f0b2d8bb38656cb388d3035471d77788398b995848daa9b66de3a46b16e44600` (identical on `stable-retro` and `fceumm_fast_libretro`) |
| Ending evidence | [ending_credits.png](../recordings/ending_credits.png) (`THE END` / `BYE BYE`), [staff_credits.png](../recordings/staff_credits.png) (`EXECUTIVE PRODUCER HIROSHI YAMAUCHI`) |
| Checkpoints | `recordings/checkpoints/{w1_s1..w7_s6,w1_boss..w6_boss,w7_dedede,w7_nightmare_orb,w7_nightmare_wizard,w7_boss}.{npz,state,json}` |

## Verified Splits

| Split | Checkpoint | Frame | Time (s) |
|-------|------------|------:|---------:|
| Stage 1-1 Clear | `w1_s1` | 5,910 | 98.50 |
| World 1 Clear (Whispy Woods) | `w1_boss` | 27,957 | 465.95 |
| World 2 Clear (Paint Roller) | `w2_boss` | 74,962 | 1249.37 |
| World 3 Clear (Mr. Shine & Mr. Bright) | `w3_boss` | 124,255 | 2070.92 |
| World 4 Clear (Kracko) | `w4_boss` | 188,036 | 3133.93 |
| World 5 Clear (Heavy Mole) | `w5_boss` | 244,229 | 4070.48 |
| World 6 Clear (Meta Knight) | `w6_boss` | 299,064 | 4984.40 |
| World 7 Stages Clear (7-1..7-6) | `w7_s6` | 358,426 | 5973.77 |
| King Dedede Defeated | `w7_dedede` | 366,467 | 6107.78 |
| Nightmare Orb Defeated | `w7_nightmare_orb` | 372,095 | 6201.58 |
| Nightmare Wizard Defeated | `w7_nightmare_wizard` | 375,158 | 6252.63 |
| Ending / Staff Credits / THE END | `w7_boss` | 388,200 | 6470.00 |

## Done

- Full 7-world Clean cold power-on completion (`0` RAM writes, `0` mid-run state loads) across all 7 hubs, 39 stages, mid-bosses, 6 world bosses, and the 3-phase Fountain of Dreams finale (King Dedede → Nightmare Orb → Nightmare Wizard) through Staff Credits to `"THE END"` (`room=0x0012`, `submode=0x04`, `ability=25` / `BYE BYE`).
- Mapped core RAM & entity coordinates in [ram.py](../ram.py) including 16-bit room ID (`0x055E`/`0x055F`), 18-slot entity table (slot 0 Kirby, slot 9 Nightmare Wizard), boss HP (`$66E9` -> `0x0EE9`), Warp Star ride flag (`0x05A0`), and `is_ending_complete()`.
- Added reactive hit-by-hit Star Rod float-sweep solver `solve_nightmare_wizard()` in [solver.py](../solver.py) defeating Nightmare Wizard in 3,063 frames (1 hit taken, 23 HP / 6 lives remaining).
- Verified full cold power-on tape (`kirby_adventure_full_clean_power_on.npz`) and dual-core parity (`stable-retro` `fceumm` vs `fceumm_fast_libretro`) via `finalize_nes_m7(..., replay_jobs=2)`.

## Not done

- M8 full audiovisual MP4 capture (`kirby_adventure_full_clean_power_on.mp4`) from the verified M7 tape.

## Next

Encode full-run M8 audiovisual MP4 from `recordings/kirby_adventure_full_clean_power_on.npz` and verify playback duration/audio sync.
