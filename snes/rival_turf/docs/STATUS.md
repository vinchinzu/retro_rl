# Status — Rival Turf!


## Program gate

| Field | Value |
|-------|-------|
| Current maturity | M8 |
| Best verified result | Clean 1CC power-on full-game clear (all 6 stages + Big Al → THE END) |
| Last verification | 2026-12-13 |
| Runtime class | Bronze |
| Intervention class | Clean |

| Field | Value |
|-------|-------|
| Status | **M8 verified Clean 1CC full-game clear + MP4 capture** |
| Integration | `RivalTurf-Snes` |
| ROM zip | `Rival Turf!.zip` |

## Verified Full-Game Clear

- **Character & settings**: Oozie Nelson (`NELSON`), default difficulty / options
- **Contract**: Cold power-on (`retro.State.NONE`), **0 state loads**, **0 RAM writes**, **0 continues used** (`5/5` remaining), **1 life lost** (`hp=63/63, lives=3` at clear)
- **Stages & bosses cleared**:
  1. Stage 1 — Alley (`BUTCH`, **Genie** 255 HP) — cleared frame 13,565 (`L4 C5`)
  2. Stage 2 — Stadium / Bus (`ARNOLD`, `KATO`, `DINGO`, **Sledge** 334 HP) — cleared frame 28,143 (`L4 C5`)
  3. Stage 3 — Bridge / Factory (`GIGANTE`, **Slasher** 352 HP) — cleared frame 42,236 (`L4 C5`)
  4. Stage 4 — Warehouse (`LOUIE`, **Captain** 447 HP) — cleared frame 61,230 (`L4 C5`)
  5. Stage 5 — Tower (**Ice Man** 443+ HP) — cleared frame 82,687 (`L4 C5`)
  6. Stage 6 — Big Al's HQ Boss Rush (Genie rematch, Slasher rematch 400 HP, Ice Man rematch 459 HP, **Big Al** 532 HP) — Big Al defeated frame 110,138 (`hp=63 L3 C5`), ending triggered frame 110,581
- **Full capture**: **117,985 frames** (**32m 46.4s** @ 60fps; 110,941 gameplay + 7,044 ending cutscene, `THE END`, return to Jaleco logo/title)
- **Parity**: 100% bit-for-bit WRAM parity verified between `fastcore` (`skip_dsp=False`, `smp_idle_skip=True`) and blind `stable-retro` `State.NONE` replay
- **Artifacts**:
  - Video: [`recordings/rival_turf_clean_full_clear.mp4`](../recordings/rival_turf_clean_full_clear.mp4) (199.97 MB, H.264 512x480 @ 60fps + AAC stereo 32kHz)
  - Tape: [`recordings/rival_turf_clean_full_clear.npz`](../recordings/rival_turf_clean_full_clear.npz) (`sha256: d1654e6bf03f81b8e8dbb0b4548dd61a2cc547444a39e91a7b6abf4f46b77110`)
  - Manifest: [`recordings/rival_turf_clean_full_clear.json`](../recordings/rival_turf_clean_full_clear.json)

## Done

- Complete WRAM map documented in [`docs/ram_map.md`](ram_map.md) (16-bit signed HP, `0xD0` entity stride, stage/area/camera/lives/continues/pickups)
- Parallel `fastcore` hybrid beat-'em-up solver ([`fast_solver.py`](../fast_solver.py), `jobs<=4`) combining 16-tactic parallel rollout race with surgical chord beam search fallback
- Full-game solver driver ([`scripts/solve_full_game.py`](../scripts/solve_full_game.py)) with per-stage/area checkpointing
- Blind cold power-on verifier & MP4 encoder ([`scripts/record_full_clear.py`](../scripts/record_full_clear.py))
- Unit test coverage in `tests/test_menus.py`, `tests/test_ram.py`, and `tests/test_fast_solver.py`

## Verify

```bash
QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy uv run pytest snes/rival_turf/tests -q
QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy uv run python snes/rival_turf/scripts/record_full_clear.py --tape snes/rival_turf/recordings/checkpoints/big_al_defeated.npz
```
