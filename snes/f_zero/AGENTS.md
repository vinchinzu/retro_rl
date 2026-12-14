# Agent instructions: f_zero

Scripted SNES completion agent for **F-Zero** (continuous control track; maturity **M8**).

## Identity

| Field | Value |
|-------|-------|
| Status | M8 verified capture — Clean cold power-on Knight League 5-race clear + MP4 |
| Integration | `FZero-Snes` |
| Shared ROM zip | `roms/Super Nintendo/F-Zero.zip` |
| Local ROM | `f_zero/roms/` (via `scripts/setup_rom.py`) |

## Scripts

- `scripts/setup_rom.py`: extract or link the shared ROM
- `scripts/boot_probe.py`: reset to Grand Prix, Blue Falcon, Beginner, Mute City I (`1,080f`)
- `scripts/ram_probe.py`: acceleration and LEFT/RIGHT differential probe
- `scripts/run_mute_city_lap.py`: single-lap centerline regression from `MuteCity.state`
- `scripts/run_knight_league.py`: build, blind-replay (`State.NONE`), verify WRAM parity, and record the full Knight League M8 MP4 + manifest + `.npz` tape

## Norms

- Prefer nearest local docs (`docs/STATUS.md`, `docs/plan.md`) over root notes.
- Keep RAM maps, save states, recordings, and policies inside `snes/f_zero/`.
- Reuse `retro_harness/` (`fastcore`, `search`, `video`) primitives; cap worker pools at `jobs=4`.
- Line length 88; type hints; prepend `QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy`.

## Traps

- **DSP parity across track loads**: `fastcore(skip_dsp=True)` is bit-exact within a single race (~1,400 FPS/core, great for `race_trials` sweeps), but SPC700 audio uploads between Sand Ocean and Death Wind I can shift by 1 frame when `skip_dsp=True`. Always build final stitched multi-race power-on tapes with `use_retro=True` (native `stable-retro`) and verify blind `State.NONE` replay.
- **Headless imports**: use `import stable_retro as retro` (not `import retro`) in headless runs so pyglet does not open an X11 display.

## RAM quick ref

- Speed `0x0002` (u16le, ~10× km/h), race index `0x0053` (0..4), gamestate `0x0054`/`0x0055` (`02/03` live race, `00/03` cleared Records Menu), lives `0x0059`, safe rank `0x005D`, max checkpoint `0x00AD` (`n_ckpts = val + 1`).
- HUD text `0x00B8` (bit 4 laps left), finish state `0x00C3` (`0x20` finished, `0x40` exploded, `0x80` lost), checkpoint facing `0x00C5`, signed power `0x00C9` (`< 0` dead), damage anim `0x00E0`.
- Active machine positions `0x0B70` (X u16le) / `0x0B90` (Y u16le) for slots `0..7` (`0` = player, `1..7` = rivals/traffic). Heading `0x0BD1` (+ frac `0x0BD0`, Angle8 mod `0xC0`: `0`=N, `48`=E, `96`=S, `144`=W).
- Boost reserves `0x0CF3` (`0..3`), player checkpoint `0x0D00` (u16le), score/10 `0x0D60` (u16le), sticky lap `0x0F53` (`0..4` live, `5` finish), rank index `0x11D6` (0-based), track centerline/angle tables `0x1200` (X u16le), `0x1400` (Y u16le), `0x1600` (Angle8 u8).
