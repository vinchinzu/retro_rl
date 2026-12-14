# Agent Instructions — pilotwings

Scripted SNES completion agent for **Pilotwings** (continuous control track; maturity **M8**).

## Identity

| Field | Value |
|-------|-------|
| Status | full Normal campaign verified (M8) |
| Integration | `Pilotwings-Snes` |
| Shared ROM zip | `roms/Super Nintendo/Pilotwings.zip` |
| Local ROM | `snes/pilotwings/roms/` (via `scripts/setup_rom.py`) |

## Key Commands

Always prepend headless environment variables:

```bash
export QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGLET_HEADLESS=1
```

- Setup ROM symlink: `uv run python snes/pilotwings/scripts/setup_rom.py`
- Solve & record Clean cold power-on campaign MP4:
  `uv run python snes/pilotwings/scripts/record_campaign.py --jobs 4`
- Run unit tests: `uv run pytest snes/pilotwings/tests -q`

## Pitfalls & Notes

- **DSP-1 & `fastcore`**: `SnesFastFactory(rom, skip_dsp=True)` matches `stable-retro` gameplay WRAM bit-for-bit across the entire 88,221-frame campaign (only 3 SPC700 audio bytes differ on cold boot). Always verify final recordings in `stable-retro` from `retro.State.NONE`.
- **WRAM layout**: `stable-retro` `env.get_ram()` is 139,265 bytes (low mirror `0x0000..0x1FFF`, 1B SRAM at `0x2000`, full 128 KB WRAM at `0x2001..0x22000`); use `pilotwings.ram.get_wram(env)` to normalize.
- **Event start detection**: Wait for `read_timer_sec(wram) == 0` followed by `>= 2` so stale timers from prior events do not false-trigger.
- **Dynamic object pool (`0x1274..0x1700`)**: Never hardcode object slots; always scan by type via `pilotwings.ram.scan_objects()`.
- **Helicopter beam buckets**: Keep fine spatial+velocity buckets (`(x//6, y//6, z//6, vx//350, vy//350)`) so `beam_search` keeps full frontier diversity against AA flak.

## Norms

- Prefer nearest local docs (`docs/STATUS.md`, `docs/plan.md`, `docs/ram_map.md`) over root notes.
- Keep RAM maps, save states, recordings, and policies inside `snes/pilotwings/`.
- Reuse `retro_harness/` primitives (`fastcore`, `search`, `video`); cap worker pools at `jobs=4`.
