# Plan: Super Double Dragon

M8 Clean power-on full-game clear through Duke defeat, Staff Credits (`0x07`),
and `THE END` is verified and recorded (see `docs/STATUS.md` and
`recordings/full_game_clean/super_double_dragon_clean_full_run.json`).

## Optional future polish

1. **1CC / 0-continue optimization**: tighten wave-level search and add
   Dragon Power Hurricane Kick / throw combos to eliminate the built-in
   continues used in Missions 2–7.
2. **Speed optimization**: trim boot logo wait and reduce boss-rush frame
   count in Mission 7 (`0x20`).
3. **Zero-replay standalone reactive policy**: distill the winning combat
   parameters into a single deterministic reactive bot without per-chunk
   search.
