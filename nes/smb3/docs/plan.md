# Plan — Super Mario Bros. 3 (NES)

## Current Milestone

**M8 (`verified_capture`, Clean power-on Warp Any% full-game clear + full credits MP4)** is achieved and verified deterministic (`62,224` frames, `0` deaths, `0` state loads, `0` RAM writes).

## Future Optimization / Expansion Ideas (Optional)

1. **Speed Optimization (Warp Any%)**:
   - Skip World 1-2 by walking directly from 1-1 → 1-3 (saves ~2,500 frames).
   - Grab Super Leaf directly inside 1-1 or 1-3 instead of visiting the World 1 Toad House (~1,400 frames).
   - Tighter autoscroller end-pipe alignment and faster Boom Boom / Bowser cycles (targeting sub-12m power-on RTA).
2. **Warpless / All-Fortresses / 100% Route**:
   - Extend `nes/smb3/route/` beam-search + WRAM X-ray tooling across Worlds 2–7 for a Clean Warpless full-game clear.
3. **Generalization / Live Policy**:
   - Train or distill a reactive policy over the verified full-game route checkpoints (upgrading runtime class beyond Bronze).
