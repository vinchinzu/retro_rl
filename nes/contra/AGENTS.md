# Agent Instructions — contra

Scripted / beam-search NES completion agent for **Contra** (`linear_combat` track; maturity **M8**).

## Identity

| Field | Value |
|-------|-------|
| Status | verified_capture (**M8** — Clean power-on → all 8 stages → Credits) |
| Integration | `Contra-Nes` |
| Shared ROM zip | `roms/Nintendo/NES/Contra.zip` |
| Local ROM | `nes/contra/roms/Contra.nes` (via `scripts/setup_rom.py`) |

## Commands

Always prepend `QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGLET_HEADLESS=1` in headless Linux environments:

```bash
# Link/verify local ROM
uv run python nes/contra/scripts/setup_rom.py

# Unit tests
QT_QPA_PLATFORM=offscreen uv run pytest nes/contra/tests -q

# Fast cold power-on determinism verification (0 state loads, 0 RAM writes)
QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGLET_HEADLESS=1 \
  uv run python nes/contra/scripts/replay_full_run.py --verify-only

# Full cold power-on verification + MP4/manifest/npz re-encode
QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGLET_HEADLESS=1 \
  uv run python nes/contra/scripts/replay_full_run.py
```

## Key Traps

- **Laser (`0x04`/`0x14`) self-cancels on rapid `B`:** Pressing `B` every 2 frames erases the active Laser beam before it crosses the screen; use slow-pulse chords (`B/-/-/-/-/-/-/-`) when carrying Laser.
- **3D Base perspective & sensor height:** In Stages 2 and 4, a back-wall target at `tx` (`$033E+i`) projects to foreground aim X `≈ 128 + (tx - 128) * 2`. Low sensors (`y >= 108`, e.g. Base 2 Room 1) require crouching (`D+B/D`, `$00BC == 2`).
- **Stale enemy HP slots:** Always check `$04B8+i != 0` before reading `$0578+i`, and exclude `240+` invincible scenery/barriers.
- **Headless pyglet:** Set `PYGLET_HEADLESS=1` when running `make_env` headless. `NesFastFactory` does not need it.

## Norms

- Prefer nearest local docs (`docs/STATUS.md`, `docs/plan.md`, `docs/ram_map.md`) over root notes.
- Keep RAM maps, save states, solver, and recordings inside `nes/contra/`.
- NES actions use `retro_harness.nes` (9-button fceumm layout).
- Leave `jobs` at 0 (all but 4 cores); cap shared machines with `RETRO_MAX_JOBS`.
