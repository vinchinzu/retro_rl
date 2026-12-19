# Status — DuckTales (NES)

## Program gate

| Field | Value |
|-------|-------|
| Current maturity | M4 |
| Best verified result | Power-on → African Mines key → Transylvania cleared with the Giant Crown, 7,293 frames, no deaths, Easy |
| Last verification | 2026-12-18 |
| Runtime class | Bronze |
| Intervention class | Clean |

| Field | Value |
|-------|-------|
| Status | **natural entry verified** |
| Integration | `DuckTales-Nes` |
| ROM zip | `roms/Nintendo/NES/Duck Tales.zip` |
| Ready frame (probe) | ~298 |
| Checkpoint | `Level1.state` |
| Evidence | [transylvania_clean_power_on.json](../recordings/transylvania_clean_power_on.json) |

## Segments toward a full clear (checked 2026-12-18)

Easy, controller input only. The files are local, in `logs/checkpoints/`.

| Segment | Frames | Starts from the state before it |
|---------|-------:|---------------------------------|
| `seg00_boot`, `seg01_mines_key` | 1,992 | yes, from power-on |
| `seg02_transylvania_v2` | 5,301 | yes: Giant Crown |
| `seg03_african_mines` to `seg07_finale` | 35,676 | **no** |

`seg03` to `seg07` do replay in a row, through all five treasures to the ending
stage, but only from the end state of the older `seg02_transylvania`. That older
segment does not play from `seg01_mines_key`. Waiting 0 to 255 frames after `v2`
does not bring `seg03` back in step.

`recordings/ducktales_full_clean_power_on.npz` joins the older segments and is
**not a clear**: it stays in Transylvania from frame 2,004 to its end at 43,302.
`recordings/ending_credits.png` shows a Transylvania item screen, not the credits.

## Done

- Directory layout and NES integration stubs
- `scripts/setup_rom.py` wiring via `retro_harness.env` (`.nes`)
- Deterministic reset → first controllable play (`scripts/boot_probe.py`)
- Early readiness RAM + unit tests

## Not done

- African Mines, Amazon, Himalayas, Moon and the finale from the real predecessor state
- One continuous run to the ending

## Next

African Mines from `seg02_transylvania_v2.state`.
