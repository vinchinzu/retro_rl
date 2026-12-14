# Agent instructions: final_fight

SNES Final Fight. M8 Clean 1CC verified from cold power-on through Belger
defeat and full credits. Docs: `docs/STATUS.md`, `docs/plan.md`,
`docs/ram_map.md`.

## Commands

```bash
uv run python -m retro_harness.setup_all_roms final_fight
QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGLET_HEADLESS=1 uv run python snes/final_fight/scripts/solve_full_game.py --jobs 4
QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGLET_HEADLESS=1 uv run python snes/final_fight/scripts/record_full_clear.py
QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy uv run pytest snes/final_fight/tests -q
```

Save states live under `custom_integrations/FinalFight-Snes/`.
Recordings, manifests, and stitched tapes live under `recordings/`.

## Traps

- Up increases player Y. Up Town multi-floor areas offset world Y by `+2048`
  (A1), `+2304` (A2), and `+2560` (A3); normalize with `py % 256` for lane
  alignment.
- Entity HP (`+0x14`) is **signed 16-bit (`<h`)** and `hp == 0` is still alive
  (1 pixel left); enemies and bosses die when `hp < 0`.
- Enemy slots use uniform stride `0xA0` (`0x1000`, `0x10A0`, `0x1140`, Boss
  `0x11E0`; objects/food start at `0x1280`).
- `fastcore` parity: Final Fight's SPC700 reads DSP registers during gameplay
  transitions, so always use `skip_dsp=False` (with `smp_idle_skip=True`) and
  seed from a fresh `stable-retro` `reset()` state for 100% bit-exact parity.
- Built-in Option Mode is opened from the Title Screen with `L + START` (`B`
  decrements, `X` increments, `UP/DOWN` navigates).
- Headless probes and replay require `QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGLET_HEADLESS=1`.
