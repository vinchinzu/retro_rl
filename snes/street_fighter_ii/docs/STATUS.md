# Status: Street Fighter II Turbo - Hyper Fighting (SNES)

## Program gate

| Field | Value |
|-------|-------|
| Current maturity | M8 |
| Best verified result | Clean 6-star Turbo 4-star 1P Arcade clear + full staff credits from power-on (E. Honda) |
| Last verification | 2026-12-12 |
| Runtime class | Bronze |
| Intervention class | Clean |

One continuous `stable-retro` session from cold power-on (`retro.State.NONE`,
zero state loads, zero RAM writes) through Options (`DIFFICULTY` 6 stars,
required for full staff credits), `TURBO ****`, E. Honda selection, all 12
arcade matches (8 World Warriors + Balrog, Vega, Sagat, M. Bison), all 3 bonus
stages, E. Honda's character ending, 1ST high score, no-continue crate-smashing
developer staff credits, and the final `CONGRATULATIONS! THANKS FOR PLAYING!!
PRESENTED BY CAPCOM` screen.

## Verified Clean capture

| Evidence | Result |
|----------|--------|
| Power-on to Match 12 (M. Bison) KO | **13:25.933** (48,356 frames) |
| Complete power-on tape/video (with ending + credits) | **17:32.600** (63,156 frames) |
| Mode / character | 1P Arcade, **6-star difficulty**, **4-star Turbo**, **E. Honda** |
| Matches cleared | **12 / 12** (plus all 3 bonus stages) |
| Rounds won / lost | **24 / 0** (0 continues used) |
| Perfect rounds | **22 / 24** (only Guile R2 171/176 and M. Bison R1 139/176 took damage) |
| State loads / RAM writes in published replay | **0 / 0** |
| Tape SHA-256 | `2c1c588e50ae266bfa4b4cc1850842c30efe7d86c4d8ecb96b8f9de8e29edd9c` |
| Video | 512×480 (2× + HUD footer), 60 fps, stereo game audio (107.6 MB) |

Artifacts (local, gitignored):

- [Verified finish video](../recordings/sf2_turbo_arcade_6star_poweron.mp4)
- [Published replay manifest](../recordings/sf2_turbo_arcade_6star_poweron.json)
- [Complete power-on input tape](../recordings/sf2_turbo_arcade_6star_poweron.npz)

## Match-by-match verified ladder

| Match | Opponent | Stage (`0x18A5`) | R1 (frames / P1 HP) | R2 (frames / P1 HP) | End frame |
|------:|----------|-----------------:|--------------------:|--------------------:|----------:|
| 1 | Zangief | 0 | 320f / 176 (Perfect) | 321f / 176 (Perfect) | 3,609 |
| 2 | Dhalsim | 1 | 269f / 176 (Perfect) | 335f / 176 (Perfect) | 6,924 |
| 3 | Ryu (+ Car Bonus) | 2 | 331f / 176 (Perfect) | 436f / 176 (Perfect) | 10,413 |
| 4 | E. Honda | 3 | 376f / 176 (Perfect) | 302f / 176 (Perfect) | 15,452 |
| 5 | Blanka | 4 | 382f / 176 (Perfect) | 429f / 176 (Perfect) | 18,981 |
| 6 | Guile (+ Barrel Bonus) | 5 | 383f / 176 (Perfect) | 543f / 171 | 22,618 |
| 7 | Ken | 6 | 470f / 176 (Perfect) | 478f / 176 (Perfect) | 27,868 |
| 8 | Chun-Li | 7 | 542f / 176 (Perfect) | 470f / 176 (Perfect) | 31,603 |
| 9 | Balrog (+ Oil Drum Bonus) | 8 | 389f / 176 (Perfect) | 481f / 176 (Perfect) | 35,378 |
| 10 | Vega | 9 | 654f / 176 (Perfect) | 446f / 176 (Perfect) | 41,099 |
| 11 | Sagat | 10 | 448f / 176 (Perfect) | 521f / 176 (Perfect) | 44,923 |
| 12 | M. Bison | 11 | 397f / 139 | 528f / 176 (Perfect) | 48,356 |

## Provenance and solver notes

- Input generation ran in [arcade_solver.py](../arcade_solver.py) using
  `retro_harness.fastcore` parallel headless Snes9x beam search (`jobs=4`,
  `chunk=8`, `width=8..10`), seeded sequentially from the exact predecessor
  state of each round/match.
- Final verification replayed all 63,156 frames from `retro.State.NONE` in
  `stable-retro` with full SPC700/DSP audio, zero state loads, and zero RAM
  writes. All 12 match KOs, E. Honda's ending, the crate-smashing staff
  credits, and the final Capcom congratulations screen were visually verified.

No completion blocker remains. Future goals live in [plan.md](plan.md).
