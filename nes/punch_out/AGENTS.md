# Punch-Out agent notes

NES Mike Tyson's Punch-Out!!. Gate: `docs/STATUS.md` (**M8**, Clean full-game cold power-on → Mike Tyson → `14-0 14KO THE END`).
Future work: `docs/plan.md`. RAM: `docs/ram_map.md`.

## Commands

```bash
PYGLET_HEADLESS=1 QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy \
  uv run python nes/punch_out/scripts/setup_rom.py

# Solve circuit segments from cold power-on (all but 4 cores; `RETRO_MAX_JOBS` caps it)
PYGLET_HEADLESS=1 QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy \
  uv run python nes/punch_out/scripts/solve_circuit.py --start-opp 0 --end-opp 13

# Stitch, double-dry-verify determinism from State.NONE (0 loads, 0 RAM writes), and encode M8 MP4
PYGLET_HEADLESS=1 QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy \
  uv run python nes/punch_out/scripts/verify_full_run.py

# Unit tests
QT_QPA_PLATFORM=offscreen uv run pytest nes/punch_out/tests -q
```

## Traps

- Set `PYGLET_HEADLESS=1` alongside `QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy` whenever invoking `stable-retro` headlessly. `NesFastFactory` does not need them.
- `A`/`B` are body blows; `UP+A`/`UP+B` are face jabs; `START` is Star Punch; `DOWN` held blocks; `D/D/-/-/D/D` ducks (`0x0050 == 14`).
- NES Punch-Out!! requires >= 2 idle release frames between repeated impulses; 4-frame chords (`CHORDS_4F`) work cleanly across all 14 bouts whereas 3-frame chords with 1 idle frame lock out inputs on consecutive chunks.
- Get-up needs 2-frame A/B presses with a release (`A,A,idle,B,B,idle`), not a single-frame mash.
- Bald Bull 2 (`opp_id=9`) briefly touches `opp_hp == 0` on normal punches and refills to `8` without falling; require an actual `0x03D1` knockdown increment (Star Punch or Bull Charge counter).
- Victory over any bout increments `0x0001` (`opp_id`); beating Mike Tyson (`13`) advances `0x0001` to `14` and auto-plays Mike Tyson's speech, full cast roll, credits, and `14-0 14KO / THE END` within ~4500 idle frames.
- No mid-run RAM writes or state loads during replay.

## Pointers

`docs/STATUS.md` · `docs/plan.md` · `docs/ram_map.md`
