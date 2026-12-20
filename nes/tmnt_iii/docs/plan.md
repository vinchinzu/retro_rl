# Plan — TMNT III (NES)

## Goal

Promote the verified M7 Clean Bronze cold power-on clear (`204,571` frames,
0 deaths, 9 lives & 3 continues remaining, 0 RAM writes, 0 mid-run loads,
0 Option Menu cheat codes) to M8 audiovisual capture and optional speed trims.

## Completed

- **M1–M6:** Full verified WRAM SoA entity map (`ram.py`, `docs/ram_map.md`),
  reactive combat policy (`policy.py::reactive_policy`) with `Down+B` throw
  instant-kills, `A->A+B` invulnerable specials (free at final bar `0x04F1 == 0`),
  surfboard/elevator/diagonal-ramp/Tokka handlers, and chained checkpoints
  across all 15 internal scenes (`s00_boot` through `s14_final_super_shredder`).
- **M7 (2026-12-19):** Verified cold power-on tape
  `recordings/tmnt_iii_full_clean_power_on.npz` + manifest + dual-core
  (`stable-retro` fceumm & `fceumm_fast_libretro.so`) RAM parity + visual
  ending confirmation (`ending_cutscene.png`, `ending_credits_mid.png`,
  `ending_credits.png`).

## Next milestones

1. **M8 audiovisual capture:** Render `tmnt_iii_full_clean_power_on.npz` from
   cold power-on to H.264/AAC MP4 with audio verification and update
   `docs/manifests/tmnt_iii.yaml` (`best_video`, `maturity: M8`).
2. *(Optional stretch)* Trim scroll/wave leg slack to tighten runtime toward
   ~150k frames.

## Notes

- Platform: NES (`fceumm` via `stable-retro` and `fceumm_fast_libretro.so`).
- Shared ROM root: `roms/Nintendo/NES/`.
- Core cap for local solver/replay runs: `RETRO_MAX_JOBS=2 --jobs 2`.
