# Plan — DuckTales (NES)

## Goal

Advance from verified M7 continuous dry run (`ducktales_full_clean_power_on.npz`, 42,764 frames, 0 deaths) to M8 audiovisual capture.

## Completed milestones

1. **M1–M4**: Boot, integration, African Mines Key + Transylvania (`seg00_boot`, `seg01_mines_key`, `seg02_transylvania_v2`).
2. **M7 (verified 2026-12-18)**: Chained `seg03_african_mines_v2` → `seg04_amazon_v2` → `seg05_himalayas_v2` → `seg06_moon_v2` → `seg07_finale_v2` strictly from each predecessor's real end state using `NesFastFactory` + `beam_search` with `dedup_addrs`, stitched into `recordings/ducktales_full_clean_power_on.npz` (42,764 frames, Easy, 0 deaths), and proved bit-exact dual-core cold power-on replay + visual ending/credits screenshots (`ending_newspaper.png`, `ending_credits.png`).

## Next milestone (M8)

1. Encode full audiovisual capture (`recordings/ducktales_full_clean_power_on.mp4`) from cold power-on via `scripts/replay_full_run.py` and verify audio/video integrity.

## Notes

- Platform: NES (fceumm via stable-retro custom integration + `fceumm_fast_libretro.so`).
- Shared ROM root: `roms/Nintendo/NES/`.
