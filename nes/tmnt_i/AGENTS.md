# Agent Instructions — tmnt_i

Scripted NES completion agent for **Teenage Mutant Ninja Turtles** (linear_combat track; **maturity M7, Clean cold power-on**).

## Identity

| Field | Value |
|-------|-------|
| Status | **Clean M7 verified** (89,715 frames, dual-core parity) |
| Integration | `TeenageMutantNinjaTurtles-Nes` |
| Shared ROM zip | `roms/Nintendo/NES/Teenage Mutant Ninja Turtles.zip` |
| Tape / Manifest | `nes/tmnt_i/recordings/tmnt_i_full_clean_power_on.{npz,json}` |
| Ending evidence | `nes/tmnt_i/recordings/ending_credits.png` |

## Commands

```bash
QT_QPA_PLATFORM=offscreen uv run pytest nes/tmnt_i/tests -q
RETRO_MAX_JOBS=4 uv run python -m tmnt_i.solve_game --jobs 4 --up-to a5
uv run python -m py_compile nes/tmnt_i/*.py nes/tmnt_i/tests/*.py
```

## Known Traps

- **Locked mini-boss ambushes (`$5E/$B0`):** Rooms such as `A4 R14`, `A4 R51`, `A4 R99` (Giant Mouser + leftover slot-6 mini-mouser), and `A6 R0` (`sx=2045, px=93`, 35-HP Jetpack mini-boss) lock scrolling/ladders while `$5E != 0`. Defeat slot 5 (and any helpers) then wait ~64–70 frames for `$9B → 0` so `$5E == 0 and $B0 == 0`.
- **Area 5 Technodrome tunnel RNG:** `ram[0x55]` stores the target tunnel index (`2..4`); entering the tunnel where `ram[0x5D] == ram[0x55]` redirects to `R183` (in this Clean run, `0x55 = 4` → SW manhole `R161`).
- **Area 6 `R186` exit & `R0` death respawn:** In `R186`, the lower-left exit (`0x7f=28 → R230`) is reached via the `x=1135` down-ladder on `y=524` (`sy=576` spike room) and the `x=892` pit drop (`sy=768`). Dying inside `R0` respawns all the way back at `R186 (1456, 140)`.
- **Ending/Credits predicate & soft reset:** `is_ending_or_credits(ram)` checks `area==5, room==20, gameover==0, boss_hp==0, 0xCC==3, 0xCD==1, 0xD1 in (1, 3)` (observed `0xD1=1` on Leo ending). Soft reset triggers at `+3,334` frames post-Shredder KO; `a6_shredder` captures `+3,200`.

## Norms

- Prefer nearest local docs (`docs/STATUS.md`, `docs/plan.md`) over root notes.
- Keep RAM maps, save states, checkpoints, and policies inside `nes/tmnt_i/`.
- Keep every source file `< 1,000 LOC`.
- NES actions use `retro_harness.nes` (9-button fceumm layout).
