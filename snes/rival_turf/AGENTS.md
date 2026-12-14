# Agent Instructions — rival_turf

Clean 1CC `fastcore` hybrid solver for **Rival Turf!** (linear combat track; maturity **M8**).

## Identity

| Field | Value |
|-------|-------|
| Status | **M8** — verified Clean 1CC cold power-on → Big Al → THE END MP4 |
| Integration | `RivalTurf-Snes` |
| Shared ROM zip | `roms/Super Nintendo/Rival Turf!.zip` |
| Local ROM | `snes/rival_turf/roms/Rival Turf!.smc` (linked into `custom_integrations/RivalTurf-Snes/rom.sfc`) |

## Scripts & Entry Points

- `fast_solver.py` — `RivalTurfFastFactory` (`skip_dsp=False`, `smp_idle_skip=True`), WRAM parser, 16-tactic parallel rollout race, and surgical chord beam search (`jobs<=4`)
- `scripts/solve_full_game.py` — full-game Clean solver from `retro.State.NONE` with per-transition checkpoints
- `scripts/record_full_clear.py` — blind `State.NONE` `stable-retro` replay verifier + H.264/AAC MP4 encoder
- `scripts/boot_probe.py` — legacy reset → Stage 1 probe
- `scripts/ram_probe.py` — Stage 1 directional delta probe
- `scripts/setup_rom.py` — extract/link the shared ROM

## Commands

```bash
QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy uv run pytest snes/rival_turf/tests -q
QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy uv run python snes/rival_turf/scripts/solve_full_game.py --jobs 4 --character oozie
QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy uv run python snes/rival_turf/scripts/record_full_clear.py
```

## Traps & RAM Quick Ref

- Always use `skip_dsp=False` + `smp_idle_skip=True` in `fastcore` (`skip_dsp=True` slows Rival Turf! to ~276 FPS; `skip_dsp=False, smp_idle_skip=True` runs ~1,670 FPS idle / 400–700 FPS active with 100% bit-exact WRAM parity).
- Fighter HP at `+0x17` is **signed 16-bit (`<h`)**, NOT 8-bit — bosses exceed 127 HP (Genie=255, Sledge=334, Slasher=352/400, Captain=447, Ice Man=459, Big Al=532) and die when `< 0`.
- Full WRAM table: [`docs/ram_map.md`](docs/ram_map.md).
