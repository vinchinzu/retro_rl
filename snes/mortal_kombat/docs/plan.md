# Plan: Mortal Kombat (SNES)

Verified M8 arcade clear facts are in `docs/STATUS.md`.

## Completed

- Full Clean cold power-on (`retro.State.NONE`, 0 state loads, 0 RAM writes, 0 continues) arcade clear with Liu Kang through Matches 1–7, Endurance 1–3, Goro, Shang Tsung, Liu Kang ending, and full credits roll (`mortal_kombat_full_arcade_clean.mp4`, `70,875` frames).

## Next

1. **Reactive policy upgrade (Silver/Gold)**: Distill or train a reactive RAM/pixel policy that clears the full arcade ladder from power-on without fixed-tape replay, keeping v3 promotion strictly at `N >= 20` and not retargeting v3 `0x00DA` obs without retraining.
2. **Speedrun optimization**: Tighten Match 1–7 splits (replace Match 4/6 2-1 rounds with 2-0 Flawless rounds via `solve_arcade_tail.py`-style `fastcore` beam search) and evaluate Very Easy difficulty option on boot for faster KOs.
3. **Additional roster clears**: Extend `solve_arcade_tail.py` to additional playable fighters if desired.
