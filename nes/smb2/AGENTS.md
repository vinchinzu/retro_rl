# Agent Instructions — smb2

```bash
uv run python nes/smb2/scripts/setup_rom.py
uv run pytest nes/smb2 -q            # without the ROM
uv run pytest nes/smb2 -q -m rom     # replays the reference movie to 1-1 control
```

- `tas_oracle.py` replays the reference movie and saves the 1-1 checkpoints.
- The movie is timed for FCEUX and drifts on stable-retro in 1-2. Use it for the
  route, and save only tapes that play on `make_env`.
