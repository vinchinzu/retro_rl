# Plan — F-Zero

Ladder #6 (tier 2). See `docs/GAME_SELECTION_NOTES.md` for program context.

## Control style

Continuous racing (accelerate, steer, L/R lean, blast-turn, super boost) driven by
WRAM track-centerline pure-pursuit (`0x1200`/`0x1400`/`0x1600`), rival/traffic avoidance
(`0x0B70`/`0x0B90` slots 1..7), hairpin entry speed control, and pit-lane recovery.

## Completed milestone (M8)

Clean cold power-on Knight League (Beginner, Blue Falcon) 5-race Grand Prix clear
through the full Victory Parade and cleared Records Menu (`60,763f` / `16:52.717`),
with bit-for-bit blind `State.NONE` WRAM SHA-256 verification and H.264+AAC MP4 capture.

## Future work (post-M8)

1. **All-1st-place Knight League sweep / speed optimization**: test Fire Stingray or
   `beam_search` refinements on Mute City I, Big Blue, and Death Wind I to turn the
   2nd-place finishes into a 5/5 1st-place sweep and lower total time.
2. **Queen League & King League**: extend `menus.py` league selection and map pit-lane
   windows / jump-plate alignments for Queen League (Mute City II .. Red Canyon I) and
   King League (Mute City III .. Fire Field).
3. **Higher difficulties**: Standard / Expert / Master Grand Prix clears using the same
   dynamic WRAM track-geometry stack.

## Notes

`fastcore(skip_dsp=True)` matches `stable-retro` bit-for-bit within individual races (ideal
for 4-worker `race_trials` sweeps), but SPC700 audio uploads between Sand Ocean and Death
Wind I introduce a 1-frame timing delta under `skip_dsp=True`. Always generate and verify
final stitched multi-race power-on tapes directly on `stable-retro` (`use_retro=True`).
