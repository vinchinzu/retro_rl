# Status — Mike Tyson's Punch-Out!! (NES)

## Program gate

| Field | Value |
|-------|-------|
| Current maturity | M8 |
| Best verified result | Clean cold power-on full-game clear (14–0, 14 KO) through Mike Tyson → World Champion Ending & Staff Credits (`THE END`) |
| Last verification | 2026-12-20 |
| Runtime class | Bronze |
| Intervention class | Clean |

| Field | Value |
|-------|-------|
| Status | **verified full-game capture (M8)** |
| Integration | `PunchOut-Nes` |
| ROM zip | `roms/Nintendo/NES/Mike Tyson's Punch-Out!!.zip` |
| Evidence | [full_game/](../recordings/full_game/) (`punch_out_full_clear.mp4`, `full_game_manifest.json`, `full_game_tape.npz`, `screenshots/`) |

## Full-game verification (M7 / M8)

- **Contract**: Cold power-on (`retro.State.NONE`), pure 9-button NES controller tape (`100,105` frames / `1668.42s` / `27m 48s` @ 60 fps), **0 state loads**, **0 RAM writes**, **Clean** intervention.
- **Determinism & Dual-Core Parity**: Two independent cold power-on dry runs, the MP4 capture pass, and dual-core parity (`stable-retro` vs `fceumm_fast_libretro.so`) all cleared all 14 bouts (`opp_id` `0 → 14`) with bit-for-bit identical final RAM SHA-256 `16883e8fa5f7b58bd82f0382e9eb2884a9132af0e20c8709dd3ce7c15531f9b4` and final frame SHA-256 `4561d897a53d31f13cbff1455e6081ffa8f1e7589a9fe4d1d9f0749920a1b29a`.
- **Tape SHA-256**: `64300104cb89609bf11acf00cfce5d77847107fdacbd8ad8dcf965e46357903c` (`full_game_tape.npz`).
- **Video**: `nes/punch_out/recordings/full_game/punch_out_full_clear.mp4` (104.31 MB, H.264 480×480 @ 60 fps + AAC 32 kHz audio, verified with `ffprobe`).

### Bout-by-bout splits (`14-0 14KO`)

| # | Circuit | Opponent | Clear Frame | Round | Mac HP |
|---|---------|----------|-------------|-------|--------|
| 00 | Minor | Glass Joe | 4,045 | R1 | 96 |
| 01 | Minor | Von Kaiser | 8,080 | R1 | 96 |
| 02 | Minor (Champ) | Piston Honda 1 | 12,387 | R1 | 96 |
| 03 | Major | Don Flamenco 1 | 18,776 | R1 | 96 |
| 04 | Major | King Hippo | 22,347 | R1 | 96 |
| 05 | Major | Great Tiger | 28,734 | R1 | 86 |
| 06 | Major (Champ) | Bald Bull 1 | 34,193 | R1 | 96 |
| 07 | World | Piston Honda 2 | 41,382 | R1 | 96 |
| 08 | World | Soda Popinski | 46,377 | R1 | 96 |
| 09 | World | Bald Bull 2 | 58,639 | R2 | 95 |
| 10 | World | Don Flamenco 2 | 64,930 | R1 | 96 |
| 11 | World | Mr. Sandman | 77,384 | R2 | 95 |
| 12 | World (Champ) | Super Macho Man | 83,835 | R1 | 96 |
| 13 | Dream Fight | **Mike Tyson** | **95,637** | **R2** | **91** |
| 14 | Ending | World Champion Credits → `14-0 14KO / THE END` | 100,105 | — | 91 |

## Done

- Cold power-on boot and full 14-bout RAM instrumentation (`ram.py`, `solver.py`, `docs/ram_map.md`)
- Generic parallel `NesFastFactory` beam-search solver (`solver.py`, `scripts/solve_circuit.py`) with 11-posture opponent-state bucketing and 4-frame rising-edge chords
- Complete 14-bout continuous cold power-on clear (Minor, Major, World Circuits + Mike Tyson Dream Fight → `14-0 14KO / THE END`)
- Double cold-replay bit-for-bit determinism verification and M8 MP4 + manifest + `.npz` tape capture (`scripts/verify_full_run.py`)
- Unit test suite (`nes/punch_out/tests/`, 28/28 passing)

## Not done

- Optional future speedrun optimization or zero-search Silver/Gold reactive distillation (see `docs/plan.md`).
