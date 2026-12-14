# Agent instructions: Mortal Kombat (SNES)

Facts: `docs/STATUS.md`. Future: `docs/plan.md`. RAM: `docs/ram_map.md`.
Tracker: `bd ready -l mortal_kombat`.

## Commands

```bash
uv run python snes/mortal_kombat/scripts/setup_rom.py
QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy uv run python snes/mortal_kombat/scripts/replay_full_arcade.py --from-npz snes/mortal_kombat/recordings/mortal_kombat_full_arcade_clean.npz --no-video
QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy uv run python snes/mortal_kombat/scripts/solve_arcade_tail.py --jobs 4
uv run python snes/mortal_kombat/scripts/boot_probe.py
uv run python snes/mortal_kombat/scripts/ram_probe.py
uv run --extra ml python snes/mortal_kombat/scripts/eval_roster.py --attempts 5
uv run --extra ml python snes/mortal_kombat/scripts/run_tournament.py
uv run python snes/mortal_kombat/scripts/replay_natural_fight7.py --repeat 5
```

## Traps

- **`fastcore` requires `skip_dsp=False` on MK1.** MK1's SPC reads DSP output registers (`dsp_reads > 0`); `skip_dsp=True` diverges within frames, whereas `skip_dsp=False` seeded from a `stable-retro` state is 100% bit-exact (~1,800 FPS/core).
- v3 observation is 20-dim. Do not `--load` a pixel CNN or a v1/v2 MLP zip.
- v3 x/y is `0x00DA` / `0x0174` (animation noise). Live pose is `0x1966` / `0x030F`. Do not retarget v3 observation without a new train.
- Win means `rounds_won >= 2` and `rounds_won > rounds_lost`. Health max is 161. Liu Kang id is 3.
- `LEFT` and `RIGHT` walk. `X` is block. Do not mash START between rounds.
- `p2_rounds` at `0x04B7` is noisy on VS and timer cheats. Count a round only on BETWEEN_ROUNDS or `>0 -> 0` health transitions with the winner's HP `> 0`.
- Pin HUD after a win is the previous opponent, not the live one. Identify on a visible frame, not the black fade.
- `--promote` only at N>=20. A wall-cutoff zip is not the incumbent.
- A Clean tournament stops at Continue. The furthest roster slot is not a clear.
