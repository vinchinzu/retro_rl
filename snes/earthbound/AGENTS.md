# EarthBound (SNES)

Phase 5 structured campaign RPG workspace (`snes/earthbound/`).
- Upfront research & RAM/boss/quirk dossier: [docs/dossier.md](docs/dossier.md)
- Verified progress & gate: [docs/STATUS.md](docs/STATUS.md)
- Future milestones & next bottleneck: [docs/plan.md](docs/plan.md)
- Verified RAM map: [docs/ram_map.md](docs/ram_map.md)

## Commands

Always export `QT_QPA_PLATFORM=offscreen` and cap parallelism to `RETRO_MAX_JOBS=2`:

```bash
export QT_QPA_PLATFORM=offscreen RETRO_MAX_JOBS=2
uv run python snes/earthbound/scripts/setup_rom.py roms/EarthBound.smc
uv run python snes/earthbound/scripts/boot_probe.py
uv run python -m snes.earthbound.bot --out snes/earthbound/recordings/run_latest
uv run pytest snes/earthbound/tests/test_ram.py -q
uv run pytest snes/earthbound/tests/test_opening_rom.py -m rom -q
```

## Constraints & Traps

- **Target ROM:** US v1.0 unheadered (`EarthBound (USA)`, 3 MiB, SHA-1
  `d67a8ef36ef616bc39306aa1b486e1bd3047815a`).
- **Reference core only:** `SnesFastFactory` (`fastcore`) diverges from
  `stable-retro` on EarthBound for both `skip_dsp=False` and `skip_dsp=True`.
  Always run on `GameSpec("EarthBound-Snes")` (`stable-retro`).
- **Clean contract:** Zero RAM writes and zero save-state loads during continuous
  playback. `--state` is for practice/scouting only.
- **Read full WRAM block:** Use `bytes(env.data.memory.blocks[0x7E0000])`, not
  `get_ram()`.
- **Anti-piracy guard:** Assert `PIRACY_FLAG` (`$7EB539`) == `0` after WRAM init
  (`frame > 120`, since initial uninitialized WRAM contains `0x5555`).
- **Event flags are 1-indexed:** `byte = (flag_id - 1) >> 3`,
  `bit = (flag_id - 1) & 7` at `$7E9C08`.
- **Global & local collision maps:** `LOADED_COLLISION_TILES` (`$7EE000`) is a
  `64 × 64` toroidal 8px grid; combining ROM map chunks (`0x160000..0x178000`)
  + collision table (`0x180000`) with live WRAM `TILE_COLLISION_BUFFER`
  (`$7FF800`) gives exact global A\* across the active tileset (`1089/1089` exact).
- **Rising-edge menus & dialogue:** Hold menu/dialogue presses (`A`/`B`/`L`/D-pad)
  for 2 frames and release cleanly between presses (1-frame presses can miss
  30 Hz text-menu polls). `L` is the context-sensitive overworld Talk/Check
  shortcut for adjacent NPCs, while `A -> A` ("Talk to") is required to talk
  across counters or couches (e.g., Aloysius Minch, shopkeepers).
- **Menu cursor indices:** `WINDOW_STATS` `+43` (`current_option`) and `+45`
  (`option_count`) are signed `s16` indices (`-1` when no menu; `0..1` for a
  2-option Yes/No prompt); live cursor movement in `SELECTION_MENU` lives on the
  stack until confirmed, so use 2-frame `RIGHT`/`DOWN` pulses after `>= 8` settle
  frames.
