# Mortal Kombat

Verified facts: [docs/STATUS.md](docs/STATUS.md). Future work:
[docs/plan.md](docs/plan.md). Commands and traps:
[AGENTS.md](AGENTS.md). RAM: [docs/ram_map.md](docs/ram_map.md).

```bash
uv run python snes/mortal_kombat/scripts/setup_rom.py
QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy uv run python snes/mortal_kombat/scripts/replay_full_arcade.py --from-npz snes/mortal_kombat/recordings/mortal_kombat_full_arcade_clean.npz --no-video
uv run python snes/mortal_kombat/scripts/replay_natural_fight7.py --repeat 5
uv run --extra ml python snes/mortal_kombat/scripts/eval_roster.py --attempts 5
```
