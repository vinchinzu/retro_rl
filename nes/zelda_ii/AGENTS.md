# Agent Instructions — zelda_ii

Scripted NES completion agent for **Zelda II: The Adventure of Link** (graph_navigation track; maturity M3).

## Identity

| Field | Value |
|-------|-------|
| Status | segment verified (M3) |
| Integration | `ZeldaII-Nes` |
| Shared ROM zip | `roms/Nintendo/NES/Zelda II - The Adventure of Link.zip` |
| Local ROM | `nes/zelda_ii/roms/` (via `scripts/setup_rom.py`) |

## Commands

```bash
uv run python nes/zelda_ii/scripts/setup_rom.py
uv run python nes/zelda_ii/scripts/boot_probe.py
SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy uv run python nes/zelda_ii/scripts/run_leave_palace.py --trials 3
SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy uv run python nes/zelda_ii/scripts/run_rauru_shield.py --trials 3
QT_QPA_PLATFORM=offscreen uv run pytest nes/zelda_ii/tests -q
```

## Next milestone

M4 natural-entry from cold power-on through North Palace exit and Rauru Shield spell (`$077B == 1`), then Parapa Cave / Parapa Palace.

## Norms

- Prefer nearest local docs (`docs/STATUS.md`, `docs/plan.md`, `docs/dossier.md`, `docs/ram_map.md`) over root notes.
- Keep RAM maps, save states, and policies inside this game directory.
- NES actions use `retro_harness.nes` (9-button fceumm layout); segment storage/rollouts use `retro_harness.segments` (`SegmentStore`, `run_policy`).
- Line length 88; type hints; `uv run pytest` for tests.
