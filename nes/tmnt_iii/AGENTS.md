# Agent Instructions — tmnt_iii

Scripted NES completion agent for **Teenage Mutant Ninja Turtles III: The Manhattan Project** (`linear_combat` track; maturity **M7**, Bronze / Clean).

## Identity

| Field | Value |
|-------|-------|
| Status | verified Clean cold power-on 0-death full-game clear (M7) |
| Integration | `TeenageMutantNinjaTurtlesIII-Nes` |
| Shared ROM zip | `roms/Nintendo/NES/Teenage Mutant Ninja Turtles III - The Manhattan Project.zip` |
| Local ROM | `nes/tmnt_iii/roms/` (via `scripts/setup_rom.py`) |
| Full-run tape | `nes/tmnt_iii/recordings/tmnt_iii_full_clean_power_on.npz` (`204,571` frames) |
| Manifest | `nes/tmnt_iii/recordings/tmnt_iii_full_clean_power_on.json` |

## Commands

```bash
uv run python nes/tmnt_iii/scripts/setup_rom.py
RETRO_MAX_JOBS=2 QT_QPA_PLATFORM=offscreen PYGLET_HEADLESS=1 \
  uv run python nes/tmnt_iii/scripts/solve_game.py --through 14 --jobs 2 --turtle 3 --verify
RETRO_MAX_JOBS=2 QT_QPA_PLATFORM=offscreen PYGLET_HEADLESS=1 \
  uv run python -m retro_harness.fastcore.nes replay --jobs 2 \
    nes/tmnt_iii/recordings/tmnt_iii_full_clean_power_on.npz
QT_QPA_PLATFORM=offscreen uv run pytest nes/tmnt_iii/tests -q
```

## Traps

- **Core budget:** keep `RETRO_MAX_JOBS=2` and `--jobs 2` on solver and dual-core replay runs.
- **Health encoding (`0x04F1`):** `127` = full 16 bars, `0` = final visible bar (**still alive**; `A->A+B` special costs 0 HP here!), `>=128` = underflow/dead. Do NOT test `0x006A` bit 6 (`0x40`) for death — it stays set after surviving bridge pitfalls.
- **Special attack timing:** simultaneous `A+B` triggers a regular `B` strike; the true invulnerable special (`0x04FF == 255`) requires rising-edge `A` 1–2 frames before `A+B`.
- **SoA enemy slots (`1..8`):** `0x0620 + s` holds enemy HP, while position/state arrays (`0x041E`, `0x0478`, `0x0496`, `0x04B4`) are offset by `+1` (`idx = s + 1`, since `0`=P1, `1`=P2). Slot 8 (`0x0628`) holds both regular Foot Soldiers and all stage bosses. Only scenes `9` (Shredder), `13` (Krang), and `14` (Super Shredder) use `0x0688` as a 256-HP bar counter.
- **0-HP special enemies:** Hover-disc Foot Soldiers (scenes 8 & 13) have `hp==0, state 110..125, z 14..32`; Mousers (scenes 6, 10, 12) have `hp==0, state 200..215`. Check `tgt.z - pz > 14` (relative altitude!) because bridge/sewer decks sit at baseline `pz == 32`.
- **Diagonal scroll (`0x0078`):** bit 7 (`0x80`) is combat wave lock; bit 1 (`0x02`) is UP-RIGHT diagonal scroll (e.g., Scene 6 Sewer where `scroll_y` decreases `512 → 0`). Never press `START` during `mode == 14` or the game pauses.
- **Ending predicate:** `0x0058 == 14`, `0x0040 == 18`, `0x0628 == 0` (Konami Staff Credits after ending epilogue and cast roll).

## Norms

- Prefer nearest local docs (`docs/STATUS.md`, `docs/plan.md`, `docs/dossier.md`, `docs/ram_map.md`) over root notes.
- Keep RAM maps, save states, checkpoints, and policies inside `nes/tmnt_iii/`.
- NES actions use `retro_harness.nes` (9-button `fceumm` layout).
- Line length 88; type hints; `QT_QPA_PLATFORM=offscreen uv run pytest nes/tmnt_iii/tests -q` for unit tests.
