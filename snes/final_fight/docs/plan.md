# Plan: Final Fight

M8 Clean full-game finish from cold power-on through Belger defeat and full
staff credits is **verified** (`docs/STATUS.md`). WRAM layout is in
`docs/ram_map.md`.

## Architecture (current M8 solver)

- `final_fight/fast_solver.py`: true signed 16-bit HP + `0xA0` entity stride
  WRAM parser, built-in Option Mode cold boot, parallel 16-tactic combat race
  (`race_tactics`) and C++ `run_cycle` chord beam search (`ff_beam_search`) on
  `retro_harness.fastcore` (`skip_dsp=False` for 100% bit-exact parity).
- `final_fight/scripts/solve_full_game.py`: resumable, checkpointed full-game
  solver from cold power-on (`retro.State.NONE`).
- `final_fight/scripts/record_full_clear.py`: cold power-on `stable-retro`
  verification replay + MP4/NPZ/JSON artifact generator.

## Future optional upgrades (post-M8)

1. Faster/shorter full-clear route (tighten walk & wave clears, or test
   Haggar piledriver DPS on bosses).
2. Normal default difficulty (`DIFFICULTY..a=04`, `DIFFICULTY..b=02`, default
   lives) Clean 1CC variant.
3. Optional Silver runtime (online reactive policy without search lookahead).
