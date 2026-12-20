# Plan — Super Mario Bros. 2 (NES)

## Completed milestones

- **M1–M2**: Boot verification and full verified RAM + cart SRAM (`$6000` tilemap) + 9-slot entity + ending predicate mapping in `nes/smb2/ram.py` and `nes/smb2/docs/ram_map.md`.
- **M3–M7**: Built our own parallel beam-search solver (`nes/smb2/solver.py`) using `NesFastFactory` (`fceumm_fast_libretro.so`) and hardware `dedup_addrs`, synthesized all 41 segments across the 10-stage Any% Warp Route (1-1 → 1-2 → 1-3 [Warp W4] → 4-1 → 4-2 [Warp W6] → 6-1 → 6-2 → 6-3 → 7-1 → 7-2 → Wart → full Cast Roll & "The End") with 0 deaths, and verified bit-exact dual-core replay from cold power-on (`56,461` frames, `941.02s`).

## Next milestone

1. **M8** — Encode audiovisual capture (`nes/smb2/recordings/smb2_full_clean_power_on.mp4`) from the verified cold power-on tape (`nes/smb2/recordings/smb2_full_clean_power_on.npz`) and update the manifest with the video entry.
