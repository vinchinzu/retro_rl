# Plan — DuckTales (NES)

## Goal

Advance from M4 to a verified power-on clear.

## Next milestones

1. **African Mines** from `logs/checkpoints/seg02_transylvania_v2.state`. Use the old
   `seg03_african_mines.npz` as the guide: its route is right, its timing is not.
2. **Amazon, Himalayas, Moon, finale** the same way, each from the new state before it.
3. **Prove it** with `scripts/replay_full_run.py` (power-on, all milestones, ending).
   Change `SEGMENT_FILES` there to the new segments first.

## Bottleneck

`seg03` to `seg07` were recorded after a Transylvania clear that does not play from
power-on; see the table in [STATUS.md](STATUS.md).

## Notes

- Platform: NES (fceumm via stable-retro custom integration).
- Shared ROM root: `roms/Nintendo/NES/`.
