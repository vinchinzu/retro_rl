# Plan — TMNT II (NES)

## Goal

Promote the verified M7 Clean Bronze cold power-on clear (`152,851` frames,
0 RAM writes, 0 mid-run loads, 0 title codes) to M8 audiovisual capture and
optional speed/quality refinements.

## Completed

- **M1–M6:** Full WRAM 18-slot entity instrumentation (`ram.py`), full-game
  reactive policy (`policy.py::reactive_policy`), and chained checkpoints
  across all 12 stages (`s00_boot` through `s11_krang_shredder`).
- **M7 (2026-12-19):** Verified cold power-on tape
  `recordings/tmnt_ii_full_clean_power_on.npz` + manifest + dual-core
  (`stable-retro` fceumm & `fceumm_fast_libretro.so`) RAM parity + visual
  ending confirmation (`ending_start.png`, `ending_mid.png`, `ending_credits.png`).

## Next milestones

1. **M8 audiovisual capture:** Render `tmnt_ii_full_clean_power_on.npz` from
   cold power-on to H.264/AAC MP4 with audio verification and update
   `docs/manifests/tmnt_ii.yaml` (`best_video`, `maturity: M8`).
2. *(Optional stretch)* Trim frames on scrolling legs and Shredder to achieve a
   0-death Shredder clear and faster runtime closer to Any% RTA (~110k frames).

## Notes

- Platform: NES (`fceumm` via `stable-retro` and `fceumm_fast_libretro.so`).
- Shared ROM root: `roms/Nintendo/NES/`.
- Core cap for local solver/replay runs: `RETRO_MAX_JOBS=2 --jobs 2`.
