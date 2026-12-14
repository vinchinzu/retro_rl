# Status — Kirby's Adventure (NES)

## Program gate

| Field | Value |
|-------|-------|
| Current maturity | M4 |
| Best verified result | Clean cold power-on (`retro.State.NONE`, 0 state loads, 0 RAM writes) → File 1 → Vegetable Valley Hub → **Stage 1-1 full clear** (Rooms `0x2B` → `0x2C` → `0x2D` → Goal/Bonus Jump `0x2A`) → Vegetable Valley Hub (Door 2 unlocked, full 6/6 HP, 4 lives, 5,910 frames / 98.5s) |
| Last verification | 2026-12-13 |
| Runtime class | Bronze |
| Intervention class | Clean |

| Field | Value |
|-------|-------|
| Status | **M4 verified (natural-entry Stage 1-1 full clear from cold power-on)** |
| Integration | `KirbysAdventure-Nes` |
| ROM zip | `roms/Nintendo/NES/Kirby's Adventure.zip` |
| Cold boot frames | 824 (~13.7s to Vegetable Valley Hub) |
| Verified tape | [stage1_1_clean_power_on.npz](../recordings/stage1_1_clean_power_on.npz) |
| Verified manifest | [stage1_1_clean_power_on.json](../recordings/stage1_1_clean_power_on.json) |
| Verified video | [stage1_1_clean_power_on.mp4](../recordings/stage1_1_clean_power_on.mp4) |
| Checkpoint | `recordings/checkpoints/w1_s1.{npz,state,json}` |
| Hub-cleared evidence | [stage1_1_cleared_hub.png](../recordings/stage1_1_cleared_hub.png) |

## Done

- Repaired ROM symlink via `scripts/setup_rom.py` (`KirbysAdventure-Nes`)
- Mapped & verified core NES RAM in `ram.py` and `docs/ram_map.md`:
  - 16-bit Kirby room position (`0x0083`/`0x0095` X, `0x00B9`/`0x00CB` Y; entity slot 0 of 18, stride `0x12`)
  - 16-bit Camera scroll (`0x00DD`/`0x00DE` X, `0x00DF`/`0x00E0` Y)
  - Global room ID (`0x055E`), universal Goal/Bonus room (`0x2A`), instant door-entry transition indices (`0x056B`/`0x056C`), HP (`0x0597`, max `0x0596`=47), lives (`0x0599`), action (`0x05E1`), ability (`0x05E3`), score (`0x0593`)
- Built parallel `RetroGameFactory` (`jobs=4`) + `beam_search` solver in `solver.py` and resumable checkpoint runner in `scripts/solve_game.py`
- Cleared Stage 1-1 from cold power-on (`retro.State.NONE`) with 0 hits taken (47/47 HP), verified deterministic power-on replay + MP4/manifest/npz export
- Confirmed Stage 1-2 entry (`0x2F`) and traversal to the end-of-room Warp Star (`wx ~ 900, wy ~ 88`)

## Not done

- Warp Star instant-ride detection & Stage 1-2..1-4 + Whispy Woods (World 1 clear)
- Boss HP RAM mapping & `eval_boss` solver (Whispy Woods, Paint Roller, Mr. Shine & Mr. Bright, Kracko, Heavy Mole, Meta Knight, King Dedede, Nightmare Orb, Nightmare Wizard)
- Full-game continuous Worlds 1–7 + Fountain of Dreams → Staff Credits MP4 (M8)

## Next

Add Warp Star detection for `0x2F` in `solver.py`, resume from checkpoint `w1_s1` via `scripts/solve_game.py --world1`, map Boss HP at Poppy Bros Sr. / Whispy Woods, and chain Worlds 1–7 + Fountain of Dreams to M8.
