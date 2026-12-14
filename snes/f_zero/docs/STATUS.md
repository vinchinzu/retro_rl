# Status — F-Zero


## Program gate

| Field | Value |
|-------|-------|
| Current maturity | M8 |
| Best verified result | Clean cold power-on Knight League 5-race Grand Prix clear (Blue Falcon, Beginner: 2nd / 2nd / 1st / 2nd / 1st, 20,800 pts, 0 crashes, Victory Parade → cleared Records Menu) with verified H.264+AAC MP4 |
| Last verification | 2026-12-13 |
| Runtime class | Bronze |
| Intervention class | Clean |

| Field | Value |
|-------|-------|
| Status | **M8 verified capture — Clean cold power-on Knight League Grand Prix clear** |
| Integration | `FZero-Snes` |
| ROM zip | `F-Zero.zip` |

## Done

- Complete WRAM mapping in [`ram.py`](../ram.py) and `custom_integrations/FZero-Snes/data.json`:
  race index `0x0053`, safe rank `0x005D`, max checkpoint `0x00AD`, player/rival X/Y tables
  `0x0B70`/`0x0B90` (slots 0..7), fractional heading `0x0BD0`/`0x0BD1`, boost reserve `0x0CF3`,
  checkpoint index `0x0D00`, score/10 `0x0D60`, sticky lap counter `0x0F53`, rank index `0x11D6`,
  and dynamic track centerline/angle tables `0x1200`/`0x1400`/`0x1600`.
- Pure-pursuit track-following controller in [`knight_league.py`](../knight_league.py) with
  blast-turning, rival/traffic car avoidance (slots 1..7), hairpin entry speed control,
  straightaway boost gating, and Silence pit-lane power recovery, tuned via `retro_harness.fastcore`
  + `retro_harness.search.race_trials`.
- Verified Clean power-on (`retro.State.NONE`, 0 state loads, 0 RAM writes) 5-race Knight League
  Grand Prix clear on Beginner with Blue Falcon (**60,763 frames / 16:52.717**):
  - Boot (`1,080f`) → Grand Prix → Blue Falcon → Beginner Knight League
  - **Race 1 — Mute City I**: **2nd**, `2'25"28` (`9,808f`, end power `1,255/2,048`)
  - **Race 2 — Big Blue**: **2nd**, `2'37"80` (`10,773f`, end power `141/2,048`)
  - **Race 3 — Sand Ocean**: **1st**, `2'59"08` (`12,191f`, end power `76/2,048`)
  - **Race 4 — Death Wind I**: **2nd**, `2'22"53` (`9,754f`, end power `1,600/2,048`, min `1,479`)
  - **Race 5 — Silence**: **1st**, `2'32"57` (`10,421f`, end power `374/2,048`)
  - **Ending**: Full 3,848-frame 5-race Victory Parade (`20,800` pts, 4 lives remaining) transitioning
    at frame `60,403` into the cleared **Records Menu** (`gamestate=0x00/0x03`, all 5 Knight League
    courses marked cleared) held for 360 frames.
- Blind `State.NONE` replay in `stable-retro` verified bit-for-bit identical final WRAM SHA-256
  (`a0d9a4b7936172398aa63d9a0df32efaa073efa0f7800e15d5e4930cc47045b1`) against closed-loop
  generation.
- Verified capture artifacts:
  - Video: [`recordings/f_zero_knight_league_poweron_clean.mp4`](../recordings/f_zero_knight_league_poweron_clean.mp4)
    (H.264 `512x480` @ 60fps + AAC stereo 32 kHz, mean `-21.5 dB`, max `-2.9 dB`)
  - Manifest: [`recordings/f_zero_knight_league_poweron_clean.json`](../recordings/f_zero_knight_league_poweron_clean.json)
  - Tape: [`recordings/f_zero_knight_league_poweron_clean.npz`](../recordings/f_zero_knight_league_poweron_clean.npz)
  - Milestone screenshots: [`recordings/knight_league_screens/`](../recordings/knight_league_screens/)

## Not done

- Queen League and King League clears (optional future expansion beyond Knight League M8)
- Standard / Expert / Master difficulty or 1st-place sweep across all 5 Knight League races

## Next

Optional future work: sweep Knight League for all-1st-place finishes (e.g., with Fire Stingray) or
extend the pure-pursuit + pit-recovery solver to Queen League and King League.

## Verify

```bash
QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy uv run --frozen pytest snes/f_zero/tests -q
QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy uv run --frozen python snes/f_zero/scripts/run_knight_league.py
```
