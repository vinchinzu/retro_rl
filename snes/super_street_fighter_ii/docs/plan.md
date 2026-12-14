# Plan — Super Street Fighter II (SNES)

M8 (`verified_capture`) is complete for Ryu on default 4-star Normal difficulty
(`ssf2_arcade_ryu_4star_clean.mp4`).

## Optional Follow-Ups

1. **8-Star Flawless / Secret Artwork Run**: Run `arcade_runner.py` after
   selecting 8-star difficulty in Options Mode to unlock the "You have mastered
   Ryu!!" secret ending screen.
2. **Multi-Character Showcase**: Extend `arcade_runner.py` with character-select
   offsets and per-character special-move palettes (Ken, Guile, Chun-Li, Cammy,
   Fei Long, Sagat, M. Bison).
3. **Live Closed-Loop Policy**: Distill the search trajectories or train a
   RAM-conditioned reactive policy (`retro_harness.fighters`) that clears all
   12 battles without offline lookahead.
