# Uncharted Waters: New Horizons (SNES)

One CLI entrypoint (`python -m uwnh` / `./run_bot.sh`). `campaign.py` is the
Composer: it runs beats and segments for any protagonist, and each protagonist
is data in `characters/<name>.py`.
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

# Campaign: list the route, run it from power-on, or iterate from a state
HEADLESS=1 ./run_bot.sh campaign joao --list --verbose
HEADLESS=1 ./run_bot.sh campaign joao --to ch1
HEADLESS=1 ./run_bot.sh campaign joao --state some.state --from ch4_fleets --to ch4_fleets --checkpoints

# Sea / trade planning and autoplay
HEADLESS=1 ./run_bot.sh plan-trade-route --from-port Athens --to-port Istanbul
HEADLESS=1 ./run_bot.sh autoplay --state Harbor_Lisbon_Supply --target-port Seville --dock

# Tests (from retro root once ported, or standalone with PYTHONPATH)
HEADLESS=1 QT_QPA_PLATFORM=offscreen uv run pytest snes/uwnh/tests -q
```

## Layout

- `campaign.py` runner and beat builders (`visit`, `sail`, `ocean_voyage`, `repair`, ...)
- `characters/` one file per protagonist, listed in `characters/__init__.py`
- `story_tasks.py` boot, cutscene visits, waiting; `port_actions.py` shops, bar,
  inn, guild; `village_tasks.py` discoveries; `trade_corridor.py` market
- `sea_nav_tasks.py` sailing and docking over the router in `sea_nav_utils.py`
- `combat_tasks.py` battles and duels over the map in `naval_grid.py`

## Adding a protagonist

1. Add `characters/<name>.py` with a `BootProfile` (menu slot, start port, first
   hour with control) and a `Character` of ordered `Segment`s. Put its story
   point on every beat that advances the plot, so a scene that never fires stops
   the run there.
2. Register it in `characters/__init__.py`; the CLI and tests pick it up.
3. Keep names of people and plot out of every module outside `characters/`.
4. Leave `verified=False` until a segment clears live from the state its real
   predecessor leaves behind, over several timings (sea events are random).

## Traps

- **Storms sink ships**, repaired the day before or not, within ~150-550 frames of
  the warning. `WorldMapRouteTask` uses a Balm when it reads the warning, so carry
  several; nothing buys more yet. `ocean_voyage(refit=True)` mends and re-crews.
- **A lost ship looks alive in RAM**: story, position and crew keep their last
  values under the attract demo. `run_beats` watches for the title screen.
- **Facilities close**: bars turn customers away in the early morning, shipyards
  at night. Put `wait_day` before them; Inns never close.
- **Hidden ports**: Nagasaki and Sakai do not exist on the sea map until a story
  scene reveals them, so a dock timeout there can mean a missed beat.
- **Docking a new port**: the town icon covers its own approach in the reference
  map. Find the tiles by hand once and add them to
  `_NAVIGABLE_CHANNEL_OVERRIDES` (`sea_nav_utils.py`).
- **Opening the sea wheel by accident**: A on open water opens it; close it with
  B. A on its centre icon is auto-sail, which most crews cannot do.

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
  automation enters buildings on foot (`town_tasks.py`); the X menu itself is
  driven by `xmenu_tasks.py`.
- **Two fame metrics**: WRAM `0x65A4` (`adventure_fame`) is cumulative; SRAM
  slot 1 offset `0x14` is displayed character fame rank.
- **Controller defaults**: `retro_harness.controls` already defaults to physical
  SNES layout (`B` bottom, `A` right). Do not set `RETRO_PAD_SWAP_AB=1` unless
  using Xbox label-aligned mapping.
- **Gitignored local artifacts**: keep `roms/`, `recordings/`, `debug_ram/`,
  `debug_screens/` local and untracked. Save states belong under
  `custom_integrations/UnchartedWatersNewHorizons-Snes/` only.
