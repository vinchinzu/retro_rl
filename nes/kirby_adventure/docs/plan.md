# Plan — Kirby's Adventure (NES)

## Goal

Advance from verified **M4** (Clean cold power-on → Stage 1-1 full clear back to Vegetable Valley Hub) to **M8** (Clean cold power-on → Worlds 1–7 + Fountain of Dreams King Dedede & Nightmare Orb/Wizard → Ending & Staff Credits MP4).

## Verified Baseline (Resume Point)

- **Checkpoint:** `nes/kirby_adventure/recordings/checkpoints/w1_s1.{npz,state,json}`
  - 5,910 frames from `retro.State.NONE` (0 state loads, 0 RAM writes)
  - Full Stage 1-1 cleared (`0x2B` → `0x2C` → `0x2D` → Goal/Bonus `0x2A` → Hub `0x00`), Door 2 unlocked, 47/47 HP, 4 lives.
- **Solver speed:** `FAST_RIGHT_CHORDS` (`width=5, chunk=14, jobs=4`) clears standard rooms in ~10–15s wall-clock; multi-height `door_sweep` enters elevated/ground doors cleanly.

## Resume Steps (Next Session)

1. **Map Warp Star instant-ride flag (Stage 1-2 Room `0x2F`):**
   - Stage 1-2 Room `0x2F` ends with a **Warp Star** on top of a pedestal at `wx ~ 900, wy ~ 88` (not a door).
   - Remove the `+ wy * 1.5` downward bias from `door_sweep` (or add a Warp Star mid-height sweep) and detect the frame-0 Warp Star ride flag in `eval_traverse_room` (similar to `ADDR_DOOR_A`/`ADDR_DOOR_B` `+80,000` instant bonus) so `beam_search` rides Warp Stars automatically across all 7 worlds and hub transitions.
2. **Finish World 1 (1-2, 1-3, 1-4, Whispy Woods → World 2):**
   - Run `QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy uv run python nes/kirby_adventure/scripts/solve_game.py --world1` (auto-resumes from `w1_s1`).
   - Map Boss/Mid-Boss HP RAM address at Poppy Bros Sr. (1-2) and Whispy Woods (World 1 Boss), add `eval_boss()` to `solver.py`, defeat Whispy Woods, grab the Star Rod piece, and ride the Hub Warp Star to World 2 (Ice Cream Island).
3. **Chain Worlds 2–7 + Fountain of Dreams:**
   - Extend `solve_game.py` with a declarative world table (Hub room ID, stage count, optional per-room direction overrides for vertical shafts/mazes/bosses) saving checkpoints `w{W}_s{S}` and `w{W}_boss`.
   - For Fountain of Dreams (Nightmare Orb shmup + Nightmare Wizard), Kirby gets the infinite-range **Star Rod** (`B` fires stars), making `BOSS_CHORDS` + `eval_boss` straightforward.
4. **Verify Full-Game M8 Replay:**
   - Replay the complete stitched tape from `retro.State.NONE` (0 state loads, 0 RAM writes) via `retro_harness.search.replay_and_record`, verify Ending & Staff Credits screenshots, save MP4 + JSON manifest + `.npz` tape under `nes/kirby_adventure/recordings/`, and update `STATUS.md` and `docs/manifests/kirby_adventure.yaml` to M8.

## Bottleneck

Warp Star detection in `eval_traverse_room` (Stage 1-2 Room `0x2F` pedestal at `wx ~ 900, wy ~ 88`) and Boss HP mapping for mid-bosses / World Bosses.
