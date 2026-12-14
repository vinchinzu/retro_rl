# UWNH Bootstrap

Level 0 bootstrap commands and runtime assumptions for Uncharted Waters: New
Horizons (SNES).

## Confirmed Game ID & ROM

- **Integration ID**: `UnchartedWatersNewHorizons-Snes`
- **Shared ROM zip**: `roms/Super Nintendo/Uncharted Waters - New Horizons.zip`
- **SHA-1**: `c798b09bcc37f71068e6fc711278b7f31a6854ac`

Wire the ROM into game-local `roms/` and `custom_integrations/`:

```bash
./run_bot.sh scripts/setup_rom.py
# or from retro monorepo root once ported:
uv run python snes/uwnh/scripts/setup_rom.py
```

This creates:
- `roms/Uncharted Waters - New Horizons.smc` (gitignored)
- `custom_integrations/UnchartedWatersNewHorizons-Snes/rom.sfc` (symlink)
- `custom_integrations/UnchartedWatersNewHorizons-Snes/rom.sha`

## Manual Launch & Capture

```bash
# Cold boot or named state manual play
./run_bot.sh play --state NONE
./run_bot.sh play --state Start

# Capture a named state (press F6 when screen is stable)
./scripts/record.sh Start PortMenu_Lisbon \
  --note 'Open the Lisbon port menu and save from the stable top-level menu.'
```

Built-in hotkeys during capture:
- `F5`: write `QuickSave.state`
- `F6`: write the named target passed with `--save`
- `F7` / `F8`: reload most recent in-memory save
- `TAB`: toggle turbo

Controller note: `retro_harness.controls` defaults to physical SNES face-button
positions (`B` bottom, `A` right, `Y` left, `X` top). Set `RETRO_PAD_SWAP_AB=1`
/ `RETRO_PAD_SWAP_XY=1` only if you want Xbox label-aligned mapping.

## Smoke Verification

```bash
HEADLESS=1 ./run_bot.sh list-states
HEADLESS=1 ./run_bot.sh inspect Start
HEADLESS=1 QT_QPA_PLATFORM=offscreen uv run pytest snes/uwnh/tests/test_bootstrap.py -v
```

Cold boot is verified to reset cleanly from `state=NONE`, return RGB frames of
shape `224x256x3`, expose RAM length `147456`, and accept no-op stepping.
