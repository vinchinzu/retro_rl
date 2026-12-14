# Status — Mortal Kombat II (SNES)

## Program gate

| Field | Value |
|-------|-------|
| Maturity | **M8** (`verified_capture`) |
| Intervention class | **Clean** (0 RAM writes, 0 state loads, 0 continues, Handicap 0/0) |
| Start contract | `power_on` (`retro.State.NONE`) |
| Completion contract | `arcade_ending_credits` (14/14 tournament matches through Shang Tsung, Kintaro & Shao Kahn → Shao Kahn defeat cutscene → Liu Kang Ending → Cast of Characters → Development Team Staff Credits) |
| Character & difficulty | **Liu Kang**, **Very Easy** (selected cleanly via in-game Options menu, `WRAM[0x3278] == 0`) |
| Verified MP4 | `snes/mortal_kombat_ii/recordings/mk2_arcade_liukang_veryeasy_clean.mp4` |
| Verified manifest | `snes/mortal_kombat_ii/recordings/mk2_arcade_liukang_veryeasy_clean.json` |
| Verified tape | `snes/mortal_kombat_ii/recordings/mk2_arcade_liukang_veryeasy_clean.npz` |

## Verified Full-Game Clear Summary

- **Frames / Duration**: `55,698` frames (`15:28.300` at 60 FPS), H.264 512×480 60fps + AAC 32 kHz stereo audio + SNES input footer.
- **Record**: **14–0 matches** (Matches 1–11 + Shang Tsung + Kintaro + Shao Kahn), **0 continues**, **9 Flawless Victories** (including Kintaro Round 2 and Shao Kahn Round 1 at 161/161 HP; Shao Kahn defeated 2–1).
- **Determinism / Parity**: Bit-exact cold power-on replay (`retro.State.NONE`) in `stable-retro` matched `fastcore` (`skip_dsp=False`) across **14/14 WRAM checkpoints (0 desyncs)** (`final_wram_sha16 = 213ffa44da6082df`).
- **Source generation**: Pure controller action tape found round-by-round from each natural predecessor state via 4-worker `retro_harness.fastcore` beam search (`snes/mortal_kombat_ii/arcade_runner.py`), then replayed cleanly end-to-end from power-on without lookahead, state loads, or RAM writes.

## RAM Map

Full verified WRAM layout lives in [`docs/ram_map.md`](ram_map.md) (`P1/P2 health` at WRAM `0x2EFC`/`0x30AA`, `rounds` at `0x2F04`/`0x30B2`, `tower_idx` at `0x3270`, `difficulty` at `0x3278`, `stage` at `0x3286`, `fatality_timer` at `0x0232`).

## Commands

```bash
# Re-verify cold power-on MP4 replay from saved tape
PYGLET_HEADLESS=1 QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy \
  uv run python snes/mortal_kombat_ii/arcade_runner.py --replay

# Re-solve full 14-match tower from cold power-on (4 workers)
PYGLET_HEADLESS=1 QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy \
  uv run python snes/mortal_kombat_ii/arcade_runner.py --solve --jobs 4 --no-resume

# Unit tests
PYGLET_HEADLESS=1 QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy \
  uv run pytest snes/mortal_kombat_ii/tests/test_ram.py snes/mortal_kombat_ii/tests/test_scripted.py snes/mortal_kombat_ii/tests/test_eval_match.py -q
```
