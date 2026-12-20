# Agent Instructions — ducktales

Scripted + parallel beam-search NES completion agent for **DuckTales** (platforming track; maturity M7).

## Identity

| Field | Value |
|-------|-------|
| Status | continuous dry run verified (M7) |
| Integration | `DuckTales-Nes` |
| Shared ROM zip | `roms/Nintendo/NES/Duck Tales.zip` |
| Local ROM | `nes/ducktales/roms/` (via `scripts/setup_rom.py`) |
| Best tape | `nes/ducktales/recordings/ducktales_full_clean_power_on.npz` (42,764 frames, Easy, 0 deaths) |
| Best manifest | `nes/ducktales/recordings/ducktales_full_clean_power_on.json` |

## Commands

```bash
uv run python nes/ducktales/scripts/setup_rom.py
uv run python nes/ducktales/scripts/boot_probe.py
uv run python nes/ducktales/scripts/replay_full_run.py --no-video
uv run python -m retro_harness.fastcore.nes replay nes/ducktales/recordings/ducktales_full_clean_power_on.npz
uv run pytest nes/ducktales/tests -q
```

## Next milestone

Encode M8 audiovisual capture (`scripts/replay_full_run.py` without `--no-video`); see `docs/plan.md`.

## Norms

- Prefer nearest local docs (`docs/STATUS.md`, `docs/plan.md`, `docs/ram_map.md`) over root notes.
- Keep RAM maps, save states, and policies inside this game directory.
- NES actions use `retro_harness.nes` (9-button fceumm layout).
- Line length 88; type hints; `uv run pytest` for tests.
