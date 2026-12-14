# Agent Instructions — super_double_dragon

Scripted SNES completion agent for **Super Double Dragon** (linear combat track; maturity M8).

## Identity

| Field | Value |
|-------|-------|
| Status | M8 Verified — Clean power-on full-game clear through Duke & Staff Credits |
| Integration | `SuperDoubleDragon-Snes` |
| Shared ROM zip | `roms/Super Nintendo/Super Double Dragon.zip` |
| Local ROM | `super_double_dragon/roms/` (via `scripts/setup_rom.py`) |

## Purpose

Build a reliable segment/policy stack for Super Double Dragon: discover useful RAM,
script controllers from development save states, then later stitch segments into
longer continuous runs. Full title-to-credits continuous evaluation is a later
goal, not the first milestone.

## Next milestone

M8 verified (`recordings/full_game_clean/super_double_dragon_clean_full_run.mp4`).
Optional polish: 1CC (0-continue) and speed optimization.

## Norms

- Prefer nearest local docs (`docs/STATUS.md`, `docs/plan.md`) over root notes.
- Keep RAM maps, save states, and policies inside this game directory.
- Reuse `retro_harness/` (scripted completion) primitives; do not fork shared helpers without need.
- Line length 88; type hints; `uv run --frozen pytest` for tests.
