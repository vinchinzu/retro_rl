# Plan — Castlevania (NES)

## Status

**M8 achieved (2026-12-13)**: Verified Clean cold power-on (`retro.State.NONE`, 0 state loads, 0 RAM writes) 0-death full-game clear of Castlevania (NES) across all 6 stages (Blocks 1–18), Count Dracula + Spirit of Dracula defeat, Castle Collapse, and full Staff Credits (`69,258` frames / `19m 14.3s`, final score `135,920`, bit-exact RAM SHA-256 verified).

## Completed Milestones

1. **M1 Boot** — deterministic cold power-on to Stage 1 Courtyard.
2. **M2 Instrumentation** — full RAM map (`docs/ram_map.md`, `ram.py`) covering mode/sub-mode, block/room, world X/Y, HP, lives, hearts, whip level, subweapon, multishot, boss HP, Dracula X/Y slots (`$0393`/`$035B`), BCD timer & score.
3. **M3–M7 Full-Game Chain** — parallel `beam_search` (`solver.py`, `scripts/run_leg.py`) chaining 58 natural-entry segments with zero deaths through Stages 1–6 (Morning Star + Triple-Shot Holy Water).
4. **M8 Verified Capture** — `scripts/replay_full_run.py` verifies bit-exact determinism across independent cold power-on replays and produces `recordings/castlevania_full_clean_power_on.{mp4,json,npz}` plus ending screenshots.

## Optional Future Work

- Optimize route time (speedrun / faster stair & enemy routing) while preserving Clean cold power-on determinism.
- Optional Loop 2 (Hard Mode) clear starting from the post-credits transition (`f=69,315`).
