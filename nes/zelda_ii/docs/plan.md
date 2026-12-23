# Plan — Zelda II (NES)

## Status

**Clean M7 COMPLETE (2026-12-19).** Full cold power-on tape `nes/zelda_ii/recordings/zelda_ii_full_clean_power_on.{npz,json}` (`416,228f`, `6,937.13s`, 0 RAM writes, 0 mid-run state loads) cleared dual-core replay parity (`stable-retro` & fast core, final RAM SHA-256 `074234c1286447c3330826ddf6702348f59425ea38d9d145813b8ec859109691`). Ending visually verified (`recordings/ending_credits.png` — `"YOU SAVED HYRULE AND YOU ARE A REAL HERO!"`).

## Completed Campaign Pieces

- Pieces 1–6: Palace 3 (Raft, Rebonack) → East Hyrule & Maze Island (MC #3, Child) → Darunia (Reflect) → Palace 4 (Boots, Carock 0-dmg) → Palace 5 (Flute, Gooma 0-dmg) → New/Old Kasuto (MC #4, Spell, Magical Key, Thunder) → Palace 6 (Cross, Barba 0-dmg, Crystal 6).
- Piece 7: Valley of Death → Great Palace (`r0→r49→r52`, 0 deaths) → `r52` Red Magic Jar (`255 MP`) → Thunderbird exposed via Thunder & defeated (0-dmg, `hp=47`) → Dark Link defeated (0-dmg, `hp=47, lives=1`) → Triforce & ending credits (`$076C == 4`).
- Piece 8: Cold power-on splice audit (`12q1c→12q1d` & `12t2c→12t2d`, exact `n_diff == 0`), `sidescroll.py` trimmed to `980` LOC, scratch debug cleanup, `finalize_nes_m7(..., verify_dual_core=True)`, ending PNG visual verification, docs & manifest promoted to Clean M7.

## Optional Future Work (M8)

- Promote reusable Great Palace / boss helpers if a second game needs multi-phase boss beam templates.
- Optionally add a single-command `campaign.py` verifier / video export and optimize route speed (e.g., avoid the two deliberate death-warps in P3/P4, remove the ~32k-frame Darunia MP-refill detours out of Palaces 4–5, and collapse the `06a_medicine`/`06d_real_medicine` revisit).
