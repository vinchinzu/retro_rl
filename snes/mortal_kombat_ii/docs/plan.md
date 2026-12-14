# Plan — Mortal Kombat II (SNES)

M8 (`verified_capture`) is complete for Liu Kang on Very Easy difficulty
(`mk2_arcade_liukang_veryeasy_clean.mp4`).

## Optional Follow-Ups

1. **Higher Difficulty / Medium Default Tower**: Re-run `arcade_runner.py`
   skipping the Options menu (`difficulty=2` Medium) and widening boss beam
   search for Kintaro / Shao Kahn.
2. **Fatality Showcase**: Add post-Match-Round-2 distance-aligned Fatality
   inputs during `FINISH HIM!` (`WRAM[0x0232]`) before advancing to the next
   opponent.
3. **Closed-Loop Reactive Policy**: Train or distill a RAM-conditioned fighter
   policy (`retro_harness.fighters`) without offline lookahead.
