# Status: Super Mario World

| Field | Value |
|-------|-------|
| Last verification | 2026-12-13 |
| Runtime class | Bronze |
| Intervention class | Clean |

This file does not name an M-number. The open gate is below.

## Gate

Clean cold power-on (`retro.State.NONE`, 0 state loads, 0 RAM writes) full-game
completion via the 11-exit Star Road Any% route through Bowser defeat, Princess
Peach rescue, full staff credits, and the "THE END" screen, verified across two
independent `stable-retro` replays with bit-exact WRAM determinism and rendered
to MP4 + manifest + NPZ tape. **Met on 2026-12-13.**

Next optional gate: per-segment frame-shaving / speedrun optimization (see
[autoplay_speedrun_plan.md](autoplay_speedrun_plan.md) Phase 4).

## Verified on 2026-12-13

- USA ROM SHA1 `6b47bb75d16514b6a476aa0c73a683a2a4c18765`, SHA256
  `0838e531fe22c077528febe14cb3ff7c492f1f5fa8de354192bdff7137c27f5b`.
- **Full Clean 11-exit Star Road Any% power-on run** built natively via
  `retro_harness.fastcore` parallel beam search (`snes/SMW/route_builder.py`,
  `build_yi.py`, `build_dp.py`, `build_ds.py`, `build_dsh.py`, `build_star.py`,
  `build_bowser.py`, `build_bowser_fight.py`) and verified from cold power-on
  (`retro.State.NONE`, 0 state loads, 0 RAM writes, 0 deaths, `min_lives=4`)
  in `stable-retro` (`snes/SMW/verify_and_render.py`):
  - **Exit 1** (f=4,500): Yoshi's Island 2 (`0x2A`, normal exit)
  - **Exit 2** (f=8,115): Yoshi's Island 3 (`0x27`, normal exit)
  - **Exit 3** (f=10,620): Yoshi's Island 4 (`0x26`, normal exit)
  - **Exit 4** (f=16,560): #1 Iggy's Castle (`0x25`, normal boss defeat)
  - **Exit 5** (f=21,915): Donut Plains 1 (`0x15`, secret keyhole via Cape flight)
  - **Exit 6** (f=25,620): Donut Secret 1 (`0x0A`, secret underwater keyhole)
  - **Exit 7** (f=31,125): Donut Secret House (`0x13`, secret Big Boo Boss -> Star Road 1)
  - **Exit 8** (f=33,795): Star World 1 (`0x58`, secret keyhole)
  - **Exit 9** (f=36,540): Star World 2 (`0x54`, secret underwater keyhole)
  - **Exit 10** (f=38,085): Star World 3 (`0x56`, secret keyhole via Lakitu's cloud)
  - **Exit 11** (f=40,650): Star World 4 (`0x59`, secret keyhole via Cape glide + Cape spin)
  - **Bowser's Castle Front Door** (`0x31`, Door 2 -> Door 8 -> Bowser Hallway -> Bowser 3-phase / 6-hit defeat): Princess Peach rescued at f=57,300 (`GameMode 0x18`), credits roll at f=64,410 (`GameMode 0x20`), "THE END" reached at f=72,045 (`GameMode 0x27 -> 0x29`).
- **Determinism**: Two independent cold power-on `stable-retro` passes over all
  **72,216 frames (20m 03.6s @ 60fps)** matched bit-for-bit on final 128 KiB
  WRAM (`sha256: c38baee8724d5b3dba26f98445e2a745ed39bcdb3ac9a70322bab59e9dc05536`).
- **Artifacts** (gitignored under `snes/SMW/recordings/`):
  - Video: `snes/SMW/recordings/smw_11exit_clean_poweron.mp4` (512x448 @ 60fps H.264 + 32kHz AAC, 104,365,100 bytes)
  - Manifest: `snes/SMW/recordings/smw_11exit_clean_poweron.json`
  - Controller tape: `snes/SMW/recordings/smw_11exit_clean_poweron.npz` (`tape_sha256: 7d799096dcc58ef06372738c19e6840605a6b67cf2e8ea9b40283c285e72d210`)
  - End-screen proof: `snes/SMW/logs/route_build/final_the_end.png`

## Historical BizHawk / TAS Notes (2026-08-10)

- Legacy BizHawk 2.11 TAS reference checks (`tas/ref/`) remain non-normative
  development references only; the verified Clean full-game run above uses
  pure `fastcore` search + `stable-retro` cold power-on playback with zero
  external TAS inputs or glitches.
