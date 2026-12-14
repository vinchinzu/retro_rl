# Plan — Rival Turf!

Ladder #5 (tier 1). See `docs/GAME_SELECTION_NOTES.md` for program context.

## Completed Goal (M8)

- **M8 Clean 1CC full-game clear verified** from cold power-on (`retro.State.NONE`,
  0 state loads, 0 RAM writes, 0 continues) through all 6 stages, Big Al defeat,
  ending dialogue, and `THE END` (`recordings/rival_turf_clean_full_clear.mp4`,
  117,985 frames / 32m 46.4s).
- Full WRAM map documented in `docs/ram_map.md` (`0xD0` entity stride, signed
  16-bit HP, stage/area IDs, camera X, lives, continues, pickups).
- Parallel `fastcore` hybrid beat-'em-up solver (`fast_solver.py` +
  `scripts/solve_full_game.py`) + blind `stable-retro` verifier/recorder
  (`scripts/record_full_clear.py`).

## Optional Future Polish

1. **0-death (No-Miss) optimization**: Only 1 life was lost in the entire 6-stage
   run (during the final Big Al fight at frame 109,552); a tighter Big Al
   bait/tactic window would achieve a 0-death 1CC.
2. **Speed optimization**: Tune tactic commit windows and beam fallback thresholds
   to cut clear time below 25 minutes.
3. **Jack Flak 1CC variant**: Re-run `scripts/solve_full_game.py --character jack`
   to verify a second character clear.
