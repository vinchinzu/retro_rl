# Status — Contra (NES)

## Program gate

| Field | Value |
|-------|-------|
| Current maturity | **M8** |
| Best verified result | **Clean cold power-on full-game clear (Stages 1–8 → Red Falcon's Heart → Island Explosion / Chopper Escape → full Staff Credits)** |
| Last verification | 2026-12-13 |
| Runtime class | Bronze |
| Intervention class | Clean (0 state loads, 0 RAM writes; pure 9-button NES controller tape from `retro.State.NONE`, using built-in title-screen Konami Code `U,U,D,D,L,R,L,R,B,A,START`) |

| Field | Value |
|-------|-------|
| Status | **verified_capture (M8)** |
| Integration | `Contra-Nes` |
| ROM zip | `roms/Nintendo/NES/Contra.zip` |
| Total frames | `58,386` (973.1s / 16m 13.1s @ 60fps, including 5,800-frame ending & credits roll) |
| Final score / lives | `684,000` pts · `30` reserve lives (31 total remaining) · Spread Gun (`0x03`) |
| Determinism check | 2× independent cold power-on replays, identical final RAM SHA-256 `590840a64df0d9dcf1a4fa05244efde4c95a2e2d0560899ef43932d0125ad900` |
| Manifest | [contra_full_clean_power_on.json](../recordings/contra_full_clean_power_on.json) |
| Video (MP4) | [contra_full_clean_power_on.mp4](../recordings/contra_full_clean_power_on.mp4) |
| Tape (NPZ) | [contra_full_clean_power_on.npz](../recordings/contra_full_clean_power_on.npz) |
| Ending evidence | [ending_chopper.png](../recordings/ending_chopper.png), [ending_credits.png](../recordings/ending_credits.png) |

## Verified Cold Power-On Stage Splits

| Stage | Play Start Frame | Clear Frame | Boss / Endpoint |
|-------|------------------|-------------|-----------------|
| Boot (Konami Code) | `0` | `624` | Cold power-on → 30 lives (`$0032=29`) → Stage 1 playable |
| Stage 1 — Jungle | `624` | `4,224` | Defense Wall defeated (`scr_x=3072`, 0 deaths) |
| Stage 2 — Base 1 (3D) | `4,944` | `10,384` | All 6 3D rooms + Base 1 Boss defeated |
| Stage 3 — Waterfall | `11,312` | `19,168` | Vertical climb (`scr_y=2065`) + Alien Head Boss defeated (0 deaths, Spread Gun) |
| Stage 4 — Base 2 (3D) | `19,888` | `28,928` | All 9 3D rooms + Twin Heads Boss defeated (0 deaths, Rapid Spread Gun) |
| Stage 5 — Snow Field | `29,856` | `37,168` | Armored Snow Tanks + Alien Hovercraft Boss (`scr_x=5120`) defeated |
| Stage 6 — Energy Zone | `37,760` | `43,232` | Flame jets + Giant Alien Robot Boss (`scr_x=3072`) defeated |
| Stage 7 — Hangar Zone | `43,840` | `48,000` | Hangar + Blast Wall Boss (`scr_x=3584`) defeated (0 deaths) |
| Stage 8 — Alien's Lair | `48,704` | `52,592` | Alien Head mini-boss + Red Falcon's Heart (`scr_x=2560`) defeated |
| Ending & Credits | `53,280` | `58,386` | Island Explosion / Chopper Escape (`53,280`), Congratulations & Credits (`53,648` → `PRESENTED BY KONAMI` at `58,386`) |

## Done

- Complete verified NES RAM map (`ram.py`, `docs/ram_map.md`) across side-scroll, 3D Base, Waterfall, and Ending/Credits
- Parallel `RetroGameFactory` (`jobs=4`) + `beam_search` solver (`solver.py`) handling horizontal side-scroll, 3D perspective corridor homing + crouch/jump posture matching, vertical climb, and mini-boss/boss screen locks
- Full cold power-on verification & MP4 recorder (`scripts/replay_full_run.py`)
- Verified deterministic M8 Clean capture (MP4 + JSON manifest + compressed `.npz` action tape)
- Unit tests (`tests/test_ram.py`, `tests/test_menus.py`)

## Not done

- Optional future polish: standard 3-life (no Konami Code) 1CC speed-optimized run (current run already finishes with 31 lives total and only ~5 total deaths across all 8 stages, well within score-earned 1-UPs).

## Next

Maintain M8 verification via `QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGLET_HEADLESS=1 uv run python nes/contra/scripts/replay_full_run.py --verify-only`.
