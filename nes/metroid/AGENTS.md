# Agent Instructions — metroid

NES Metroid (**M7** Clean Bronze cold power-on full-game verified: Boot → Kraid → Ridley → Tourian → Mother Brain → Escape → Ending).
Shared: `retro_harness.fastcore.nes`, `retro_harness.nes_campaign`, `retro_harness.search`, `retro_harness.adventure`.
Docs: `docs/STATUS.md`, `docs/ram_map.md`, `docs/plan.md`, `docs/SCREEN_TIMER.md`.

## Commands

```bash
# Re-verify cached segments and finalize M7 tape/manifest/PNG + dual-core check
RETRO_MAX_JOBS=2 QT_QPA_PLATFORM=offscreen PYGLET_HEADLESS=1 uv run python nes/metroid/scripts/solve_game.py --finalize --jobs 2

# Re-solve from a specific segment onward
RETRO_MAX_JOBS=2 QT_QPA_PLATFORM=offscreen PYGLET_HEADLESS=1 uv run python nes/metroid/scripts/solve_game.py --force-from <leg_name> --jobs 2

# Dual-core bit-exact cold power-on replay verification
RETRO_MAX_JOBS=2 uv run python -m retro_harness.fastcore.nes replay --jobs 2 nes/metroid/recordings/metroid_full_clean_power_on.npz

# Unit tests
uv run pytest nes/metroid/tests -q
```

## Layout

- `solver.py` — RAM/WRAM addresses, chord sets (`LEFT_CHORDS`, `RIGHT_CHORDS`, `CLIMB_CHORDS`, `MB_CHORDS`, `MB_BOSS_CHORDS`, etc.), evaluators (`eval_nav`, `eval_boss`, `eval_mother_brain`), pure-controller policies (`open_missile_door`, `raise_and_cross_tourian_bridge`, `enter_escape_shaft`, `idle_ending_frames`), and checkpoint/replay helpers.
- `scripts/solve_game.py` — 164-segment Any% campaign (`00_boot` through `31f_ending_display`) with `--force-from`, `--stop-after`, and `--finalize` (`finalize_nes_m7`).
- `recordings/metroid_full_clean_power_on.{npz,json}` & `recordings/ending_credits.png` — verified Clean Bronze M7 deliverables.
- `ram.py`, `brinstar.py`, `morph_ball.py`, `first_missiles.py`, `routes.py`, `screen_timer.py` — legacy Brinstar modules & tests.

## Traps

- Equipment (`$6878`), missiles (`$6879/$687A`), Kraid/Ridley flags (`$687B/$687C`), and game-beaten flag (`$6883`) live in **cart WRAM** (`env.read_ram()` at `0x0800 + (addr - 0x6000)`), NOT 2 KiB system RAM `get_ram()`.
- Tourian entry door `(3,7)->(4,7)` takes **10 missiles**; internal Tourian red doors `(9,7)->(10,7)` and `(10,11)->(9,11)` take **5 missiles**; Mother Brain chamber door `(5,11)->(4,11)` and escape door `(2,11)->(1,11)` are **blue doors**.
- Zebetites occupy 5 slots at `$0758 + i*8` (`+0` status `1=alive/3=dead`, `+3` hits `0..8`); Mother Brain uses `$0098` (status) and `$0099` (hit counter `0..32`).
- Always close any live `make_nes_env` before calling `dump_stall_png` or `finalize_nes_m7`.
- Always cap workers at `RETRO_MAX_JOBS=2` / `--jobs 2`.

## Next

Encode M8 audiovisual capture from `nes/metroid/recordings/metroid_full_clean_power_on.npz`.
