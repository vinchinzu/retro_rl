# Plan — Star Fox

## Current state

M8 achieved for **Route 1 (Level 1)** via verified Clean cold power-on
(`retro.State.NONE`, 0 state loads, 0 RAM writes) playback through all 6 stages,
Andross defeat, Stage 1–6 clear tally, and rolling ending credits.

## Optional future improvements

1. **Speed / deathless Route 1 polish**: Eliminate the single strategic respawn at
   Andross Base entrance (`lives=3 -> 2`) and trim boss-phase fight duration to
   reduce the total frame count well below `165,708` frames.
2. **Route 2 / Route 3 expansion**: Reuse `scripts/route1_solver.py` and
   `scripts/venom_andross.py` (`race-flight`, `race-boss`, `solve-corridor`,
   `beam-boss`, `kill-andross`) to clear the harder Route 2 (Sector X/Y, Titania,
   Macbeth) and Route 3 (Sector Z, Fortuna, Out of This Dimension) branches.
3. **Silver/Gold observation experiments**: Train pixel-only / radar-only policies
   evaluated against the verified Route 1 checkpoints.
