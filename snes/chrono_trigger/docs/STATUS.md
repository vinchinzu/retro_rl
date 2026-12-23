# Verified status

| Field | Value |
|---|---|
| Current maturity | M8 |
| Last verification | 2026-12-22 |
| Runtime / intervention | Bronze / Clean |
| Start / last goal | Fresh power-on -> Lavos Core -> Ending #2 ("Beyond Time") + `End_Credits` |
| Continuous route length | 1,287/1,287 rows verified from power-on (2,144,088 frames, ~9h55m35s emulated) |
| Verified M8 MP4 | `chrono_trigger_sub10h.mp4` (1920x1080@60fps, H.264+AAC stereo, 07:40:54 / 1,659,238 frames, 5.5 GiB) |
| State loads / RAM writes | 0 / 0 |

From a fresh power-on New Game (ROM SHA-1
`de5822f4f2f7a55acb8926d4c0eaa63d5d989312`), the bot plays the complete
**1,287-row** reworked campaign with **0 state loads and 0 RAM writes**:
opening + vanilla Settings (`ConfigFast`: Battle Speed 1, Battle Msg 1,
Wait mode) and first gate, 600 AD queen rescue and Yakra, trial/prison
and Dragon Tank, 2300 AD (Arris Dome, Lab 32, Proto Dome, Factory, Robo
repaired), End of Time / Gaspar / Spekkio magic, Medina, Melchior,
Heckran Cave, Zenan Bridge (Zombor), Porre & Denadoro Mountains (Masa &
Mune), 65M BC (Dreamstone, Ayla, Reptite Lair, Nizbel), Masamune reforge,
Frog joins, Magic Cave, Magus's Castle (Slash, Flea, Ozzie, Magus),
Tyrano Lair (Nizbel II, Black Tyrano), Zeal & 12,000 BC, Mt. Woe (Giga
Gaia), Dalton, Ocean Palace (elevator waves, Golem Twins, scripted Lavos
loss), Last Village, Blackbird (Dalton Plus), Black Omen rise, Pre-Lavos
gear & Giant's Claw prep, `ConfigLavos` (vanilla Battle Speed 5 / Battle
Msg 5 / Wait mode), Epoch crash into Lavos, Lavos Inner, **Lavos Core**,
and interactive **Ending #2 ("Beyond Time")** through sustained credits
(`End_Credits`, `0x056` Death Peak credits scene).

Rework speedup over prior `m7_poweron` (`2,594,158` frames / `12h00m36s`):
saved **450,070 frames (~2h05m / 17.3% faster)** via `ConfigFast` (Battle
Speed 1 + Battle Msg 1 + Wait mode), field/overworld `B` dash, faster
dialogue/victory `confirm()` and battle `command()` cadence, transient
`no_path` retry resilience, and stall fixes (`Hairpin`, `Lab16Out`,
`Nizbel`, `ForgeWait`, `EnterBurrow`, `OP_LandToElev`, Giant's Claw AoE
Shadow techs + status cure, `BuyFinalLavos` Full Tonic priority).

Key milestones in `m7_rework_poweron` (identical in `m7_rework_replay`):
- Early & Mid-game: `RoboRecovery` `381,978` (`1D0`, `story=48`),
  `ZenanExit` `486,874` (`1F1`, `story=5A`), `PrehistWorld` `623,922`
  (`1F3`, `story=6F`), `MagusSettle` `745,046` (`0A6`, `story=88`)
- Magus's Castle: `SlashBoss` `805,092`, `FleaBoss` `845,596`,
  `OzzieBoss` `913,921`, `MagusBoss` `977,512`
- Prehistory & Dark Ages: `Nizbel2Boss` `1,071,003`,
  `BlackTyranoBoss` `1,148,452`, `EpochTo12000BC` `1,208,223`,
  `BeastsNest_MudImp` `1,244,007`, `GigaGaiaBoss` `1,318,494`,
  `DaltonBoss` `1,339,868`
- Ocean Palace & Blackbird: `OP_ElevWaves` `1,403,680`,
  `GolemTwinsBoss` `1,463,086`, `OP_LavosLoss` `1,472,347`,
  `LastVillageWake` `1,486,996`, `BB_DaltonPlus` `1,562,667`,
  `EpochOmenRise` `1,579,799`
- Finale & Credits: `RestFinal` `2,035,226`, `EpochCrashLavos`
  `2,041,865`, `LavosInnerBoss` `2,079,958`, `LavosCoreBoss` `2,124,243`,
  `End_Credits` `2,144,088`

Verification:
- **Full fresh power-on dry run (`m7_rework_poweron`)**: `2408.32s`
  (`40m08s`) wall, `continuous_from_power_on: true`, `start_state: null`,
  `state_loads: 0`, `mid_run_state_loads: 0`, `ram_writes: 0`,
  `route_passed: true` (**1,287/1,287 rows**), `2,144,088` frames
  (~9h 55m 35s emulated @ 60 fps). Completion detector (`CompletionTracker`)
  latched `lavos_core_won: true` (`f=2,123,695`),
  `credits_start_frame: 2,143,950`, `game_complete: true`
  (`f=2,144,069`), `ending_variant: 2` ("Beyond Time"),
  `credits_active: true`, `credits_kind: "field"`, `credits_progress: 114`,
  `bad_ending: false`, `final.location: 0x056`.
- **Power-on input-tape replay (`m7_rework_replay`)**: replayed
  `m7_rework_poweron/inputs.json` (`123,585` RLE input rows) from fresh
  power-on (`0` loads / `0` RAM writes, `1868.06s` = `31m08s` wall).
  **100% exact parity** with `m7_rework_poweron`: identical `frames`
  (`2,144,088`), `lavos_core_won_frame` (`2,123,695`),
  `credits_start_frame` (`2,143,950`), `game_complete_frame`
  (`2,144,069`), `ending_variant` (`2`), `final` snapshot dict, all
  `23,621` battle events (`battles.json`), and `final.png` SHA-256
  (`5f2b6bb1499564f4240fe4ed6de5b48e730898794f73de0d9e5c26e80706169f`).
- **M8 audiovisual MP4 capture (`chrono_trigger_sub10h.mp4`)**: encoded
  via [render_parallel.py](../scripts/render_parallel.py) (`16` parallel
  chunks anchored on verified `m7_rework_poweron` pins with exact WRAM
  snapshot parity checks at every boundary and `final.png` SHA-256
  parity on chunk 15, `7552.45s` wall). Verified by `probe_video_evidence`:
  `1920x1080` H.264 (`libx264`, `yuv420p`) @ `60/1` fps, `1,659,238`
  frames (`frame_count_matches: true`), `27,653.966s` (`07:40:54` /
  `7.68h`, `sub_10h: true`), continuous pitch-preserved AAC stereo audio
  (`32000` Hz, `has_audio: true`), `5.5 GiB`, SHA-256
  `46450b73d4a9fd2b8fc73d3b8baa6de8bf4768c0da6037be20b5c0264e21fcb1`,
  preserving true emulated frame count (`F2144088`) and final timer
  (`09:55:34`).
- **Video speedup & capture scripts**:
  - [video_speedup.py](../scripts/video_speedup.py): semantic speed-plan
    planner (`speed_plan.json` for `m7_rework_poweron` plans **7h 40m 53s**
    / `1,659,238` output frames @ 60 fps with `2x` boring/grind fights,
    `1.25x` transitions, `1x` opening/cutscenes/bosses/ending while
    preserving emulated frame count `F2144088` and final timer `09:55:34`;
    also compresses prior 12h `m7_poweron` to `08:59:43` sub-10h).
  - [render_video.py](../scripts/render_video.py): single-pass power-on
    tape -> 1080p60 YouTube H.264+AAC MP4 renderer (`h264_nvenc` or
    `libx264`) with pitch-preserved `atempo` audio sync and built-in
    replay parity checks.
  - [render_parallel.py](../scripts/render_parallel.py): 16-worker
    pin-seeded parallel renderer with per-chunk WRAM parity verification,
    lossless H.264 stream-copy concat, and single continuous AAC mux.
  - [speedup_video.py](../scripts/speedup_video.py): standalone ffmpeg
    post-processor for speeding up an existing 1x MP4 from a speed plan.
- **Tests**:
  - `snes/chrono_trigger/tests/test_completion.py`: `3/3` passed.
  - `snes/chrono_trigger/tests/test_video_speedup.py`: `6/6` passed.
  - `snes/chrono_trigger/tests/test_opening_rom.py`: `rom_smoke` `3/3`
    passed (`74.44s`); `test_power_on_full_route_reaches_credits_and_replays`
    updated to `len(ROUTE)`.

Local evidence:

- [Verified M8 sub-10hr MP4 (1080p60, 07:40:54, 5.5 GiB)](../recordings/m7_rework_poweron/chrono_trigger_sub10h.mp4)
- [Verified M8 video evidence JSON](../recordings/m7_rework_poweron/chrono_trigger_sub10h.evidence.json)
- [Reworked M7 power-on report (1,287/1,287)](../recordings/m7_rework_poweron/report.json)
- [Reworked M7 power-on run log](../recordings/m7_rework_poweron.log)
- [Reworked M7 controller tape (123,585 RLE rows)](../recordings/m7_rework_poweron/inputs.json)
- [Reworked M7 battle trace (23,621 events)](../recordings/m7_rework_poweron/battles.json)
- [Reworked M7 speed plan (7h40m53s sub-10h)](../recordings/m7_rework_poweron/speed_plan.json)
- [Reworked M7 final screen (Death Peak credits)](../recordings/m7_rework_poweron/final.png)
- [Reworked M7 replay report (exact parity)](../recordings/m7_rework_replay/report.json)
- [Reworked M7 replay run log](../recordings/m7_rework_replay.log)
- [Prior M7 power-on report (12h00m36s reference)](../recordings/m7_poweron/report.json)

Maturity gate achieved: **M8** (Bronze / Clean full-game power-on clear,
exact replay parity, and verified sub-10hr 1080p60 audiovisual MP4).

Next action: Optional polish or alternate endings / 1x archival render via [plan.md](plan.md).
