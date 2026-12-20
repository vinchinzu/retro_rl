# Plan — TMNT (NES)

## Status

**Clean M7 Complete** (2026-12-19). Full cold power-on tape verified dual-core (`stable-retro` + `fceumm_fast_libretro`) at **89,715 frames** (`RAM 076f52724d99fa86`, 0 RAM writes, 0 mid-run loads, all 4 turtles alive `[1, 3, 6, 1]`, 8/8 Dam bombs defused).

## Completed Pieces

- **Pieces 1–3 (Area 4):** `a4_r250` (`f=48,311`), `a4_mid` (`f=56,987`), `a4_mouser` (`f=66,252`).
- **Piece 4 (Area 5):** `a5_technodrome` (`f=73,570`, SW tunnel `m5d=4 == m55=4` → Technodrome Exterior Eye `b5=128→0`).
- **Piece 5 (Area 6):** `a6_r186` (`f=78,142`), `a6_r230` (`f=80,488`), `a6_hallway` (`f=85,298`, no-hit `R0` + 35-HP Jetpack mini-boss), `a6_shredder_ko` (`f=86,515`, no-hit 1-HP Leonardo vs Shredder `b5=160→0`), `a6_shredder` (`f=89,715`, Ending/Credits finale).
- **Piece 6 (Refactor & Finalize M7):** Refactored `routes_late.py` → `routes_a4_end.py` and `solve_game.py` → `solve_a1.py` / `solve_a2.py` (all `< 1,000 LOC`); deleted `debug_*.{png,state}`; finalized `tmnt_i_full_clean_power_on.{npz,json}` + `ending_credits.png` via `finalize_nes_m7`; updated `STATUS.md`, `AGENTS.md`, `docs/manifests/tmnt_i.yaml`.

## Optional Future Improvements

- Wire `A6_R186_SEGS`, `A6_R230_SEGS`, `A6_R0_SEGS`, and Shredder fight directly into `solve_game.py` `--up-to a6` / `all` for full end-to-end automated re-synthesis.
- Trim route duration toward TAS reference (59,311 frames) or publish M8 speedrun/robustness benchmark across seeds.
