# Status: Hal's Hole in One Golf (SNES)

## Program gate

| Field | Value |
|-------|-------|
| Current maturity | M8 (verified capture) |
| Best verified result | Cold power-on Amateur stroke-play `course_complete` total **63** (−9, 0 over par, 15 putts); 62,221f clear + 1,200f ending scorecard (63,421f total) |
| Last verification | 2026-12-12 |
| Runtime class | Bronze |
| Intervention class | Clean (0 state loads, 0 RAM writes) |
| Integration | `HalsHoleInOne-Snes` |

## Verified M8 capture (2026-12-12)

- **Video**: `snes/hals_golf/recordings/hals_golf_amateur_stroke_poweron_clean.mp4`
  (H.264 512×480 @ 60 fps, scale=2 + SNES input footer, AAC stereo 32 kHz audio peak `-12.6 dB`, 63,421 frames / 1057.017 s, SHA-256 `06fff7fed57b70d01803b4b475d4938995a7953c513f3915fa79980439434a72`)
- **Action tape**: `snes/hals_golf/recordings/hals_golf_amateur_stroke_poweron_clean.npz`
  (63,421 `(12,)` int8 SNES button frames from `retro.State.NONE`, SHA-256 `1632f2112d22d49b0ef7acaf9ef2af1ad643c36408fe9b74a924b669c25764d9`)
- **Manifest**: `snes/hals_golf/recordings/hals_golf_amateur_stroke_poweron_clean.json`
- **Scorecard** (par 72): `[4, 3, 5, 2, 3, 3, 5, 3, 3, 4, 5, 4, 2, 3, 4, 4, 2, 4]` → **63 (−9)**, `over_par=[]`, confirmed visually on the sunset clubhouse final scorecard (`hole_index=18`).
- **Determinism & integrity**: Two-stage verification — Stage 1 cold power-on dry run (`--state NONE`) produced the tape; Stage 2 blind tape replay from a fresh `retro.State.NONE` instance matched final WRAM SHA-256 bit-for-bit (`297ebe720cc48bc35321ea2b659df611624ef8ee343a333a607d4d20c37a8422`) with 0 state loads and 0 RAM writes.

## Acceptance

```bash
HEADLESS=1 PYTHONUNBUFFERED=1 ./run_bot.sh clear --state NONE --checkpoint-state "" --post-complete-frames 1200 \
  --tape recordings/hals_golf_amateur_stroke_poweron_clean.npz \
  --manifest recordings/hals_golf_amateur_stroke_poweron_clean_dry.json
# Expect: course_complete, frames=62221 (+1200 post), total=63, to_par=-9, over_par=[]

PYTHONPATH=snes/hals_golf:. uv run python -m hals_golf.runtime.verify_capture
# Expect: blind State.NONE replay matches final RAM SHA-256, hole_index=18, non-silent audio MP4

HEADLESS=1 PYTHONUNBUFFERED=1 ./run_bot.sh clear --state Title
# Expect: course_complete, total=63, to_par=-9, over_par=[], CourseComplete.state
```

Cold power-on prefix (`power_on_to_title_frames()` in `hals_golf/tasks/menus.py`):
664 pure-button frames (`IDLE 550, START 4, IDLE 100, B 3, IDLE 7`) land on the
exact 0-byte WRAM state of `Title.state` before driving the menu script into Hole 1.

Metal stroke-play overlays: `hals_golf/tasks/routes/metal.py` and
[metal_stroke.md](metal_stroke.md).

## Menu flow (verified)

```text
Title mode box (two columns):
  Stroke Play | VS HAL
  Match Play  | Practice
  Tournament  | Memory Shot

Stroke Play:
  Title --B--> Players --B--> Difficulty (Amateur) --START--> Name
    --START--> Clubs --DOWN/RIGHT + START--> Hole intro --B--> Command

VS HAL:
  Title --RIGHT--> VS HAL --B--> Difficulty (Amateur) --START--> Name
    --START--> Clubs --DOWN/RIGHT + START--> Hole intro --B--> Command
```

In-round: **SHOT**, aim, then 3× confirm on the swing meter. Club select:
`A,B-Enter`, `X,Y-Cancel`. VS HAL reuses Amateur hole plans; idle through Hal's
turns when the command panel is absent (`WAIT_OPPONENT`).

## RAM (get_ram offsets)

| Field | Offset | Notes |
|-------|--------|-------|
| Stroke count | `0x10A1` | |
| Hole index | `0x10F5` | zero-based; 18 after final hole |
| REST distance | `0x11B3` | LE yards |
| Lie/surface | `0x11CD` | 1 tee, 2 fairway, 3 bunker, 6 green |
| Aim offset | `0x10B1` | red aiming byte; **not** round total |

Round total = sum of peak per-hole stroke counts. Do **not** use
`0x7E0000 + offset` in `data.json` for this core.

## States

`Title`, `Clubs`, `Hole1_Command`, `VsHal_Hole1_Command`, `latest`, F5 QuickSave.
