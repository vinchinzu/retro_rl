# Agent Instructions — kirby_adventure

Scripted NES completion agent for **Kirby's Adventure** (platforming track; maturity **M7** Clean Bronze).

## Identity

| Field | Value |
|-------|-------|
| Status | **M7 verified** (full-game Clean cold power-on to Staff Credits & THE END, dual-core verified) |
| Integration | `KirbysAdventure-Nes` |
| Shared ROM zip | `roms/Nintendo/NES/Kirby's Adventure.zip` |
| Local ROM | `nes/kirby_adventure/custom_integrations/KirbysAdventure-Nes/rom.nes` (via `scripts/setup_rom.py`) |

## Commands

```bash
uv run python nes/kirby_adventure/scripts/setup_rom.py
RETRO_MAX_JOBS=2 QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy \
  uv run python nes/kirby_adventure/scripts/solve_game.py --world 7 --jobs 2
RETRO_MAX_JOBS=2 QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy \
  uv run python nes/kirby_adventure/scripts/solve_game.py --finalize --jobs 2
QT_QPA_PLATFORM=offscreen uv run pytest nes/kirby_adventure/tests -q
```

## Traps

- `fceumm_fast` shares global C emulator state per process: never open a second `make_nes_env` (e.g. `dump_stall_png`) while another `make_nes_env` is still open in the same process.
- Nightmare Wizard (Room `0x10`) uses entity slot 9 (`0x008C`/`0x00C2` low bytes) and Kirby floating states are `action in (10, 13)` (`action == 4` is jump/airborne); Star Rod shots fire cleanly during descent after exhaling (`B`).
- Ending completion is uniquely identified by `room_id(ram) == 0x0012`, `ram[0x055C] == 0x04`, and `ram[0x05E3] == 25` (`BYE BYE` HUD portrait).

## Next milestone

Encode full-run M8 audiovisual MP4 from `recordings/kirby_adventure_full_clean_power_on.npz`.
