# Plan: Street Fighter II Turbo - Hyper Fighting (SNES)

M8 (Clean cold power-on full-arcade clear with 6-star character ending and full
developer staff credits) is complete and verified in [STATUS.md](STATUS.md).

## Future optional improvements

1. **8-star Mastered ending**: Re-run [arcade_solver.py](../arcade_solver.py)
   with `--difficulty 8` and optimize for 24/24 Perfects (0 damage, 0 rounds
   lost) to unlock the special 8-star no-round-lost ending card.
2. **Speed / bonus-stage optimization**: Optimize the 3 bonus stages (Car,
   Barrels, Oil Drums) with beam search to clear each bonus object before
   timer expiry and shave ~1–2 minutes off total runtime.
3. **Closed-loop real-time fighter (Silver/Gold)**: Distill or train a
   reactive multi-opponent policy that beats 6-star arcade without lookahead
   search, building on the verified WRAM addresses in `arcade_solver.py`.
