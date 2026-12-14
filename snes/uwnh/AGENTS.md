# Uncharted Waters: New Horizons (SNES)

One CLI entrypoint (`python -m uwnh` / `./run_bot.sh`); high-level task
orchestrator is `mission_planner.py` over `retro_harness.bot_runner.TaskSequencer`.
Verified status: [docs/STATUS.md](docs/STATUS.md). Next work:
[docs/plan.md](docs/plan.md). RAM map: [docs/ram_map.md](docs/ram_map.md).
Coding standards: `CODING_STANDARDS.md` at repo root (soft max ~1000 LOC/file;
no sibling splits or one-off probe CLIs).

## Commands

```bash
# Extract & link shared ROM into roms/ + custom_integrations/
./run_bot.sh scripts/setup_rom.py

# Inspect a saved state headlessly
HEADLESS=1 ./run_bot.sh inspect Start

# Manual play / capture (F6 saves named state)
./run_bot.sh play --state Start
./scripts/record.sh Start PortMenu_Lisbon --note 'Open Lisbon port menu, then F6.'

# Replay a recorded task JSON headlessly
HEADLESS=1 ./run_bot.sh replay-task --task sell_goods

# Sea / trade planning and autoplay
HEADLESS=1 ./run_bot.sh plan-trade-route --from-port Athens --to-port Istanbul
HEADLESS=1 ./run_bot.sh autoplay --state Harbor_Lisbon_Supply --target-port Seville --dock

# Tests (from retro root once ported, or standalone with PYTHONPATH)
HEADLESS=1 QT_QPA_PLATFORM=offscreen uv run pytest snes/uwnh/tests -q
```

## Traps

- **WRAM offset**: `env.get_ram()` indices are `SNES WRAM + 0x4000` for high
  blocks (e.g. `menu_cursor_pos` WRAM `0xA237` -> `env` `0xE237`; calendar
  `0xA05A..0xA05D` -> `0xE05A..0xE05D`; town tilemap `0xA6A7` -> `0x0E6A7`;
  supplies `0x6619` -> `0xA619`). Verify exact `env` index in `uwnh_state.py`
  before adding readers.
- **Gold format**: `gold` at `env 0x65F4` (`WRAM 0x25F4`) is **`u32_le`** (NOT
  the legacy `0x65F3 u16_be`, which wrapped above 255). Bank deposit is `u32_le`
  at `env 0x65F8`.
- **True town coordinates & tilemap**: `0x601C`/`0x601E` are viewport camera
  scroll `(camera_x, camera_y)` and `0x6020`/`0x6022` are player viewport
  offsets `(screen_x, screen_y)`. True town tile is `(camera_x + screen_x,
  camera_y + screen_y)`. Every port's live `32×32` tilemap (signs `0x01..0x0E`,
  doors `0x8A/0x8B`) lives at `env 0x0E6A7`; indoor clerks are `npcs[0]` at
  `env 0x6024` (talk from `(cx, cy + 2)` facing UP).
- **Two port fields**: `port_id` (`0x0120`) is a facility/scene code used by
  screen detection; `port_rom_index` (`0x6016`, `255` at sea) is the canonical
  0–99 ROM port index.
- **`X` menu is management, not facilities**: `PortMenu_Lisbon` opens the 2×2
  management icon grid (Navigator / Fleet / Character / Cargo). Facility
  automation enters buildings on foot (`town_tasks.py`) or starts from branch
  anchors (`port_menu.py`).
- **Two fame metrics**: WRAM `0x65A4` (`adventure_fame`) is cumulative; SRAM
  slot 1 offset `0x14` is displayed character fame rank.
- **Controller defaults**: `retro_harness.controls` already defaults to physical
  SNES layout (`B` bottom, `A` right). Do not set `RETRO_PAD_SWAP_AB=1` unless
  using Xbox label-aligned mapping.
- **Gitignored local artifacts**: keep `roms/`, `recordings/`, `debug_ram/`,
  `debug_screens/` local and untracked. Save states belong under
  `custom_integrations/UnchartedWatersNewHorizons-Snes/` only.
