# Agent Instructions — castlevania

Scripted NES completion agent for **Castlevania** (platforming track; maturity **M8**).

## Identity

| Field | Value |
|-------|-------|
| Status | **M8 verified capture** (Clean cold power-on 0-death full-game clear to Credits) |
| Integration | `Castlevania-Nes` |
| Shared ROM zip | `roms/Nintendo/NES/Castlevania.zip` |
| Local ROM | `nes/castlevania/custom_integrations/Castlevania-Nes/rom.nes` (via `scripts/setup_rom.py`) |

## Commands

Always prepend `QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy` in headless environments:

```bash
# Link ROM into custom_integrations
uv run python nes/castlevania/scripts/setup_rom.py

# Unit tests
QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy uv run pytest nes/castlevania/tests -q

# Fast cold power-on verification + bit-exact determinism check (no MP4 re-encode)
QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy uv run python nes/castlevania/scripts/replay_full_run.py --verify-only

# Full stitch + determinism verify + MP4/JSON/NPZ capture from cold power-on
QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy uv run python nes/castlevania/scripts/replay_full_run.py
```

## Traps & Norms

- **Single `RetroEnv` per process**: `stable-retro` raises `RuntimeError` if two envs coexist in one process; close one before opening the next. Searches run in `NesFastFactory` workers; leave `--jobs` at 0, and set `RETRO_MAX_JOBS` on a shared machine.
- **Overkill HP underflow**: Simon HP (`$0045`) and Boss HP (`$01A9`) underflow to `> 64` (e.g. `248`) briefly on lethal overkill; treat `hp == 0 or hp > 64` as dead.
- **Score byte order**: 6-digit BCD at `$07FC` (lo), `$07FD` (mid), `$07FE` (hi).
- **Door / Clear / Ending modes**: `$0018` uses `0x08` (interior door), `0x0A` (courtyard gate), `0x0C` (Magic Crystal tally), `0x0F` (Castle Collapse + Staff Credits; `$0019 = 0x0A` = `"THANK YOU FOR PLAYING."`).
- Keep RAM maps, save states, recordings, and policies inside `nes/castlevania/`.
