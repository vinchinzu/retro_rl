# Agent Instructions — battle_clash

Scripted SNES completion agent for **Battle Clash** (cursor/peripheral track; Super Scope unblocked via direct libretro driver; maturity M5).

## Identity

| Field | Value |
|-------|-------|
| Status | active — unblocked (final cold chain to Anubis remaining) |
| Integration | `BattleClash-Snes` |
| Shared ROM zip | `roms/Super Nintendo/Battle Clash.zip` |
| Local ROM | `battle_clash/roms/` (via `scripts/setup_rom.py`) |

## Key commands

- `uv run python -m snes.battle_clash.solve_campaign both`
- `uv run python -m snes.battle_clash.chain_m7`
- `QT_QPA_PLATFORM=offscreen uv run pytest snes/battle_clash/tests/ -q`

## Next milestone

Close the Stage 10 (Anubis Form 2) cold-chain handoff from `chain_s10_exact.state`
and run 2x cold power-on replay verification to promote `M5 -> M7`.

## Norms

- Prefer nearest local docs (`docs/STATUS.md`, `docs/plan.md`) over root notes.
- Keep RAM maps, save states, and policies inside this game directory.
- Reuse `retro_harness/` (scripted completion) primitives; do not fork shared helpers without need.
- Line length 88; type hints; `uv run --frozen pytest` for tests.
