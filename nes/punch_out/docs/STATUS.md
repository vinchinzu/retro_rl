# Status — Mike Tyson's Punch-Out!! (NES)

## Program gate

| Field | Value |
|-------|-------|
| Current maturity | M8 |
| Best verified result | Clean cold power-on full-game clear (14–0, 14 KO) through Mike Tyson → World Champion Ending & Staff Credits (`THE END`) |
| Last verification | 2026-12-13 |
| Runtime class | Bronze |
| Intervention class | Clean |

| Field | Value |
|-------|-------|
| Status | **verified full-game capture (M8)** |
| Integration | `PunchOut-Nes` |
| ROM zip | `roms/Nintendo/NES/Mike Tyson's Punch-Out!!.zip` |
| Evidence | [full_game/](../recordings/full_game/) (`punch_out_full_clear.mp4`, `full_game_manifest.json`, `full_game_tape.npz`, `screenshots/`) |

## Full-game verification (M7 / M8)

- **Contract**: Cold power-on (`retro.State.NONE`), pure 9-button NES controller tape (`143,402` frames / `2390.03s` / `39m 50s` @ 60 fps), **0 state loads**, **0 RAM writes**, **Clean** intervention.
- **Determinism**: Two independent cold power-on dry runs plus the MP4 capture pass all cleared all 14 bouts (`opp_id` `0 → 14`) with bit-for-bit identical final RAM SHA-256 `fabb547d5d94e73a5f2251c0aa5ee9c15154f0396001d8327a4b8f0572a3b3bb` and final frame SHA-256 `4561d897a53d31f13cbff1455e6081ffa8f1e7589a9fe4d1d9f0749920a1b29a`.
- **Tape SHA-256**: `84459b4f853dbede3dc52481d0915e5d9f6cdecd916526f7dbc51df876f8377f` (`full_game_tape.npz`, 12 KB compressed).
- **Video**: `nes/punch_out/recordings/full_game/punch_out_full_clear.mp4` (150.03 MB, H.264 480×480 @ 60 fps + AAC 32 kHz audio, verified with `ffprobe`).

### Bout-by-bout splits (`14-0 14KO`)

| # | Circuit | Opponent | Clear Frame | Round | Mac HP |
|---|---------|----------|-------------|-------|--------|
| 00 | Minor | Glass Joe | 7,565 | R1 | 96 |
| 01 | Minor | Von Kaiser | 13,232 | R1 | 94 |
| 02 | Minor (Champ) | Piston Honda 1 | 20,243 | R1 | 96 |
| 03 | Major | Don Flamenco 1 | 26,648 | R1 | 96 |
| 04 | Major | King Hippo | 30,427 | R1 | 96 |
| 05 | Major | Great Tiger | 41,713 | R2 | 63 |
| 06 | Major (Champ) | Bald Bull 1 | 48,404 | R1 | 96 |
| 07 | World | Piston Honda 2 | 61,164 | R2 | 87 |
| 08 | World | Soda Popinski | 71,778 | R2 | 95 |
| 09 | World | Bald Bull 2 | 89,051 | R3 | 95 |
| 10 | World | Don Flamenco 2 | 99,760 | R2 | 95 |
| 11 | World | Mr. Sandman | 112,886 | R2 | 95 |
| 12 | World (Champ) | Super Macho Man | 121,641 | R1 | 64 |
| 13 | Dream Fight | **Mike Tyson** | **138,934** | **R3** | **83** |
| 14 | Ending | World Champion Credits → `14-0 14KO / THE END` | 143,402 | — | 83 |

## Done

- Cold power-on boot and full 14-bout RAM instrumentation (`ram.py`, `solver.py`, `docs/ram_map.md`)
- Generic parallel `RetroGameFactory` (`jobs=4`) beam-search solver (`solver.py`, `scripts/solve_circuit.py`) with 11-posture opponent-state bucketing and 4-frame rising-edge chords
- Complete 14-bout continuous cold power-on clear (Minor, Major, World Circuits + Mike Tyson Dream Fight → `14-0 14KO / THE END`)
- Double cold-replay bit-for-bit determinism verification and M8 MP4 + manifest + `.npz` tape capture (`scripts/verify_full_run.py`)
- Unit test suite (`nes/punch_out/tests/`, 28/28 passing)

## Not done

- Optional future speedrun optimization or zero-search Silver/Gold reactive distillation (see `docs/plan.md`).
