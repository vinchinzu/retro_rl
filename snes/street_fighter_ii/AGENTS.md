# Agent instructions: Street Fighter II Turbo

Status and verified RAM/evidence: [docs/STATUS.md](docs/STATUS.md) and
[docs/plan.md](docs/plan.md). Historical PPO notes: `TRAINING_GUIDE.md`.

## Commands

```bash
# Full power-on 6-star Turbo 4-star arcade solve + MP4 capture (caps at jobs=4)
PYGLET_HEADLESS=1 QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy \
  uv run python snes/street_fighter_ii/arcade_solver.py --max-matches 12 --jobs 4 --record

# Re-record verified power-on MP4 from an existing .npz tape
PYGLET_HEADLESS=1 QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy \
  uv run python snes/street_fighter_ii/arcade_solver.py \
  --record-tape snes/street_fighter_ii/recordings/sf2_turbo_arcade_6star_poweron.npz

# Historical single-fight PPO scripts
./run_bot.sh play --state Fight_StreetFighterIITurbo
./validate_states.sh
./watch.sh
```

## Traps

- **Difficulty stars vs ending/credits**: 1–3 stars show "Try a higher level"
  with no ending; 4–5 stars show the character ending only; **6–8 stars** are
  required for the full character ending + developer staff credits roll.
- **KO HP byte underflow**: WRAM `0x0530` (P1 HP) and `0x0730` (P2 HP) range
  `0..176` while alive (`0` is still 1 pixel alive!). True KO underflows to
  `0xFF` (`255`, i.e. `> 176`) and increments `0x05D0` (P1 rounds won) /
  `0x07D0` (P2 rounds won). (`0x189C` / `0x189B` in legacy `data.json` are
  unused during arcade fights.)
- **Bonus stage timers**: Bonus 1 (Car, after M3) and Bonus 2 (Barrels, after
  M6) start with BCD timer `0x18F3 == 0x40`; Bonus 3 (Oil Drums, after M9)
  starts with `0x18F3 == 0x20`.
- **Fastcore parity**: Capture the initial power-on state from `stable-retro`
  (`retro.State.NONE`) before seeding `FastEnv` so WRAM stays bit-exact; always
  replay the final stitched tape from `retro.State.NONE` in `stable-retro`
  with full DSP audio (loading a `skip_dsp=True` snapshot directly at M12 KO
  can stall the ending audio handshake).
- **Headless stable-retro**: Export `PYGLET_HEADLESS=1 QT_QPA_PLATFORM=offscreen
  SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy`.
