# Plan — Kirby's Adventure (NES)

## Goal

Advance from verified **M7** (Clean Bronze cold power-on full-game clear through Worlds 1–7, King Dedede, Nightmare Orb, Nightmare Wizard, Staff Credits, and `"THE END"`, dual-core verified) to **M8** (published audiovisual MP4 capture).

## Verified Baseline

- **Full-game M7 tape:** `nes/kirby_adventure/recordings/kirby_adventure_full_clean_power_on.npz` (`388,200` frames / `6470.00s`, `0` RAM writes, `0` mid-run state loads)
- **Manifest:** `nes/kirby_adventure/recordings/kirby_adventure_full_clean_power_on.json`
- **Dual-core parity:** Bit-exact final RAM SHA-256 `f0b2d8bb38656cb388d3035471d77788398b995848daa9b66de3a46b16e44600` across `stable-retro` (`fceumm`) and `fceumm_fast_libretro`.
- **Ending evidence:** `recordings/staff_credits.png` and `recordings/ending_credits.png`.

## Remaining Work (M7 → M8)

1. **Encode M8 audiovisual capture:** Replay `recordings/kirby_adventure_full_clean_power_on.npz` from cold power-on (`retro.State.NONE`) with audio+video capture to produce `recordings/kirby_adventure_full_clean_power_on.mp4`.
2. **Update manifest & status to M8:** Point `best_video` in `docs/manifests/kirby_adventure.yaml` to the verified MP4 and promote `maturity: M8`.

## Optional Future Improvements

- Speed-optimize stage traversal splits and reduce total frame count below 60 minutes.
- Explore Silver/Gold observation classes (pure RAM / vision reactive policies without per-stage search tapes).
