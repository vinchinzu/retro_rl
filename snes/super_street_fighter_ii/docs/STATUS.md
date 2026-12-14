# Status — Super Street Fighter II (SNES)

## Program gate

| Field | Value |
|-------|-------|
| Maturity | **M8** (`verified_capture`) |
| Intervention class | **Clean** (0 RAM writes, 0 state loads, 0 continues) |
| Start contract | `power_on` (`retro.State.NONE`) |
| Completion contract | `arcade_ending_credits` (12/12 Super Battle matches + Bonus Stages → M. Bison → Ryu Ending + Staff Credits + `THANKS FOR PLAYING!! PRESENTED BY CAPCOM`) |
| Character & difficulty | **Ryu**, **4-star default Normal** (`WRAM[0x18BB] == 3`) |
| Verified MP4 | `snes/super_street_fighter_ii/recordings/ssf2_arcade_ryu_4star_clean.mp4` |
| Verified manifest | `snes/super_street_fighter_ii/recordings/ssf2_arcade_ryu_4star_clean.json` |
| Verified tape | `snes/super_street_fighter_ii/recordings/ssf2_arcade_ryu_4star_clean.npz` |

## Verified Full-Game Clear Summary

- **Frames / Duration**: `57,600` frames (`16:00.000` at 60 FPS), H.264 512×480 60fps + AAC 32 kHz stereo audio + SNES input footer.
- **Record**: **12–0 matches**, **24–0 rounds** (zero rounds lost, zero continues), **16 PERFECT rounds** (including Battle 12 M. Bison Round 2 at 176/176 HP).
- **Determinism / Parity**: Bit-exact cold power-on replay (`retro.State.NONE`) in `stable-retro` matched `fastcore` (`skip_dsp=True`) across all 10 untrimmed battle checkpoints and the full 61,428-frame ending tail (`wram_sha16 = 4b10636ff9e3cf9c`).
- **Source generation**: Pure controller action tape found round-by-round from each natural predecessor state via 4-worker `retro_harness.fastcore` beam search (`snes/super_street_fighter_ii/arcade_runner.py`), then replayed cleanly end-to-end from power-on without lookahead, state loads, or RAM writes.

## Commands

```bash
# Re-verify cold power-on MP4 replay from saved tape
PYGLET_HEADLESS=1 QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy \
  uv run python snes/super_street_fighter_ii/arcade_runner.py --replay

# Re-solve full 12-battle ladder from cold power-on (4 workers)
PYGLET_HEADLESS=1 QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy \
  uv run python snes/super_street_fighter_ii/arcade_runner.py --solve --jobs 4 --no-resume
```
