# Agent Instructions — tmnt_ii

Scripted NES completion agent for **Teenage Mutant Ninja Turtles II: The Arcade Game** (`linear_combat` track; maturity **M7**, Bronze / Clean).

## Identity

| Field | Value |
|-------|-------|
| Status | verified Clean cold power-on full-game clear (M7) |
| Integration | `TeenageMutantNinjaTurtlesII-Nes` |
| Shared ROM zip | `roms/Nintendo/NES/Teenage Mutant Ninja Turtles II - The Arcade Game.zip` |
| Local ROM | `nes/tmnt_ii/roms/` (via `scripts/setup_rom.py`) |
| Full-run tape | `nes/tmnt_ii/recordings/tmnt_ii_full_clean_power_on.npz` (`152,851` frames) |
| Manifest | `nes/tmnt_ii/recordings/tmnt_ii_full_clean_power_on.json` |

## Commands

```bash
uv run python nes/tmnt_ii/scripts/setup_rom.py
RETRO_MAX_JOBS=2 QT_QPA_PLATFORM=offscreen PYGLET_HEADLESS=1 \
  uv run python nes/tmnt_ii/scripts/solve_game.py --through 11 --jobs 2 --verify
RETRO_MAX_JOBS=2 QT_QPA_PLATFORM=offscreen PYGLET_HEADLESS=1 \
  uv run python -m retro_harness.fastcore.nes replay --jobs 2 \
    nes/tmnt_ii/recordings/tmnt_ii_full_clean_power_on.npz
QT_QPA_PLATFORM=offscreen uv run pytest nes/tmnt_ii/tests -q
```

## Traps

- **Core budget:** keep `RETRO_MAX_JOBS=2` and `--jobs 2` on solver and dual-core replay runs.
- **Entity table:** 18-slot Konami Structure-of-Arrays (`ram.py`): slot 0 = P1, slot 7 = standard bosses (incl. Krang `103` & Real Shredder `109`), slot 9 = Fly Baxter (`87`), slot 10 = Shredder clone (`109`). Do NOT kill Shredder's clone in slot 10 or Real Shredder spawns a fresh helmeted clone.
- **Stage transitions:** `0x0568` (HP) and `0x047E`/`0x04A2` (P1 X/Y) briefly clear to `0` during door fade-outs and boss clears before `0x0042` increments — never prune solely on `hp == 0` without checking `lives` (`0x004D`).
- **Stage 10 Technodrome red boss door:** at `scroll_x >= 2800` with `screen_lock == 0`, attack the right-side red door (`px >= 185, py ~ 194..210`) to spawn General Traag (`98`).
- **Special attack timing:** 0-HP-cost 4-HP special requires rising-edge `A` 1–3 frames before `A+B` (2–3f pulses for lag-frame safety).
- **Ending predicate:** `0x0042 == 12` (stage), `0x0041 == 8` (ending_phase), `0x056F == 0` (boss HP).

## Norms

- Prefer nearest local docs (`docs/STATUS.md`, `docs/plan.md`, `docs/dossier.md`) over root notes.
- Keep RAM maps, save states, checkpoints, and policies inside `nes/tmnt_ii/`.
- NES actions use `retro_harness.nes` (9-button `fceumm` layout).
- Line length 88; type hints; `QT_QPA_PLATFORM=offscreen uv run pytest nes/tmnt_ii/tests -q` for unit tests.
