# Uncharted Waters: New Horizons (SNES)

Scriptable automation for Uncharted Waters: New Horizons (SNES) built on
`retro_harness` and `stable-retro`.

- Verified status: [docs/STATUS.md](docs/STATUS.md)
- Roadmap & `retro/snes/uwnh` porting plan: [docs/plan.md](docs/plan.md)
- Verified RAM map: [docs/ram_map.md](docs/ram_map.md)
- Agent commands & traps: [AGENTS.md](AGENTS.md)

## Quick Start

```bash
# Wire the shared SNES ROM zip into roms/ and custom_integrations/
./run_bot.sh scripts/setup_rom.py

# List canonical and published save states
./run_bot.sh list-states

# Inspect confirmed RAM fields for a state headlessly
HEADLESS=1 ./run_bot.sh inspect Start

# Manual play / named state capture (F6 saves state)
./run_bot.sh play --state Start
./scripts/record.sh Start PortMenu_Lisbon --note 'Open Lisbon port menu, then F6.'

# Replay a recorded task JSON headlessly
HEADLESS=1 ./run_bot.sh replay-task --task sell_goods

# João's campaign: list the route, or run it Clean from power-on
HEADLESS=1 ./run_bot.sh campaign joao --list
HEADLESS=1 ./run_bot.sh campaign joao --to ch1

# Trade corridor & sea route planning
HEADLESS=1 ./run_bot.sh plan-trade-route --from-port Athens --to-port Istanbul --include-locked
HEADLESS=1 ./run_bot.sh rank-good-destinations --state istanbul_buy_arms --good Carpet --include-locked --reachable-only

# Replayable sea/town autoplay (live human hot-swap with ` or L+R+SELECT)
./run_bot.sh autoplay --state Harbor_Lisbon_Supply --target-port Seville --dock

# Tests (inside retro/snes/uwnh)
HEADLESS=1 QT_QPA_PLATFORM=offscreen uv run pytest snes/uwnh/tests -q
```

## Dependencies

- Python 3.12+ via `retro/.venv` (`uv`)
- `retro_harness` & `stable-retro`
- Legally-supplied UWNH SNES ROM (extracted locally into gitignored `roms/`)
