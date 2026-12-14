# Status — Castlevania (NES)

## Program gate

| Field | Value |
|-------|-------|
| Current maturity | **M8** |
| Best verified result | Clean cold power-on 0-death full-game clear (Stages 1–6 / Blocks 1–18 → Count Dracula & Spirit of Dracula defeat → Castle Collapse & full Staff Credits to `"THANK YOU FOR PLAYING."`) |
| Last verification | 2026-12-13 |
| Runtime class | Bronze |
| Intervention class | Clean |

## Verified Capture Summary

| Field | Value |
|-------|-------|
| Integration | `Castlevania-Nes` (`roms/Nintendo/NES/Castlevania.zip`) |
| Start contract | Cold power-on (`retro.State.NONE`, 0 state loads, 0 RAM writes) |
| Completion contract | Full Staff Credits (`mode=0x0F, sub=0x0A`, `"THANK YOU FOR PLAYING."`) |
| Total length | `69,258` frames (`1,154.3s` / `19m 14.3s` @ 60 fps) |
| Deaths / Lives | **0 deaths** (`7` lives remaining, `64/64` HP, Morning Star + Triple-Shot Holy Water) |
| Final score | `135,920` points |
| Deterministic RAM SHA-256 | `18d3374bab98e7e571a209631a6e24fb10ba8a5472b61f2a26d8158aba3fbe8f` (verified across independent cold power-on replays) |
| Video (MP4 + audio) | [castlevania_full_clean_power_on.mp4](../recordings/castlevania_full_clean_power_on.mp4) (`83.52 MB`) |
| Manifest (JSON) | [castlevania_full_clean_power_on.json](../recordings/castlevania_full_clean_power_on.json) |
| Controller tape (`.npz`) | [castlevania_full_clean_power_on.npz](../recordings/castlevania_full_clean_power_on.npz) |
| Ending evidence | [ending_castle_collapse.png](../recordings/ending_castle_collapse.png), [ending_credits_staff.png](../recordings/ending_credits_staff.png), [ending_credits.png](../recordings/ending_credits.png) |

## Stage Splits (Cold Power-On Frames @ 60 fps)

| Stage / Milestone | Blocks | Boss | Magic Crystal / Event Frame |
|-------------------|--------|------|-----------------------------|
| Boot → Courtyard | `00` | — | `608` (first playable) |
| Stage 1 | `01–03` | Phantom Bat | `9,552` (2m 39.2s) |
| Stage 2 | `04–06` | Queen Medusa | `19,280` (5m 21.3s) |
| Stage 3 | `07–09` | Mummy Men | `29,216` (8m 06.9s) |
| Stage 4 | `10–12` | Frankenstein & Igor | `37,968` (10m 32.8s) |
| Stage 5 | `13–15` | Grim Reaper (Death) | `51,176` (14m 12.9s) |
| Stage 6 (Dracula P1) | `16–18` | Count Dracula | `62,600` (17m 23.3s, Form 1 kill) |
| Stage 6 (Dracula P2) | `18` | Spirit of Dracula | `64,136` (kill) → `64,336` (final Crystal) |
| Ending & Credits | `18` | Castle Collapse → Staff Credits → Thank You | `65,256` → `66,000` → `69,008` (`69,258` end) |

## Done

- Full empirically verified RAM map ([ram_map.md](ram_map.md)) and `ram.py` + unit tests (`tests/test_ram.py`).
- Parallel `RetroGameFactory` + `beam_search` solver (`solver.py`, `scripts/run_leg.py`) with stair completion, directional Holy Water / apex jump-whip boss chords, and Dracula X tracking (`$0393`).
- Complete 58-segment Clean zero-death route from cold power-on through all 6 stages (Blocks 1–18), Dracula Form 1 & Form 2, Castle Collapse, and full Staff Credits.
- Bit-exact cold power-on verification & MP4/JSON/NPZ capture script (`scripts/replay_full_run.py`).

## Next

Optional future work (post-M8): speed optimization / shorter route (e.g., damage-boost skips) or Hard Mode (Loop 2) continuation.
