# Plan — Contra (NES)

## Goal

**Achieved (M8 — 2026-12-13):** Verified Clean cold power-on full-game clear of Contra (NES) through all 8 stages, Red Falcon's Heart, Island Explosion / Chopper Escape, and full Staff Credits (`PRESENTED BY KONAMI`) with bit-exact deterministic replay and 60fps MP4 capture.

## Completed milestones

1. **M1 Boot** — deterministic cold power-on into Stage 1 (both standard and pure-controller Konami Code 30-life start).
2. **M2 Instrumentation** — full RAM map verified across side-scroll (`1, 5, 6, 7, 8`), 3D Base (`2, 4`), Waterfall (`3`), and Ending/Credits (`docs/ram_map.md`, `ram.py`).
3. **M3–M7 Continuous Route** — parallel `beam_search` (`jobs=4`) chained cleanly across all 8 stages (`solver.py`).
4. **M8 Full Clear Capture** — blind cold power-on (`retro.State.NONE`, 0 state loads, 0 RAM writes) replay verified bit-for-bit across two independent passes (`58,386` frames, final RAM SHA-256 `590840a64df0d9dcf1a4fa05244efde4c95a2e2d0560899ef43932d0125ad900`), with MP4 + JSON manifest + `.npz` tape under `nes/contra/recordings/`.

## Optional future improvements

- **3-life no-Konami-Code variant:** Current run takes only a handful of deaths and earns multiple score 1-UPs (ending with 30 reserve lives = 31 total), so tightening Stage 2 Room 3, Stage 5 Snow Tank #2, Stage 6 drop-down, and Stage 8 Alien Head to 0 deaths would yield a deathless / 3-life-start Clean 1CC.
- **Speedrun optimization:** Optimize Stage 3 Waterfall climb and 3D Base room timing to push total gameplay time under ~11 minutes.
