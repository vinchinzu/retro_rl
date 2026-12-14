# Video review pipeline

Package `super_metroid.review`. It turns a Clean tape into segment timings, a
ranked list of what looks bad, and video with a split sidebar and captions.
Everything is read-only against the ROM; none of it is a Clean proof (that
stays `scripts/tools/audit_master_tape.py`).

Prefix headless commands with
`QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy`.
A stem is a tape's path without `.json` / `.npz`; paths under `recordings/`
may be given relative to it. Outputs land in `recordings/review/<stem name>/`.

## Loop

```bash
R="uv run python -m super_metroid.review"
SB=snes/super_metroid/recordings/speed_benchmarks
NEW=$SB/v11_wip/NAME_clean
OLD=$SB/v10_mainline/v10_mainline_credits_clean

# 1. One power-on replay: telemetry, splits, row-leave checkpoints (~4 min full run)
$R trace $NEW            # --through-row N for a partial look
$R trace $OLD

# 2. Written review: splits vs reference and baseline, per-room timings, worst moments
$R report $NEW --base $OLD --base-label V10        # -> review.md + findings.json

# 3. Look at a moment (contact sheet PNG)
$R sheet $NEW --row 127                            # or --at 29:08.95 --window 6

# 4. Watch it
$R video $NEW --base $OLD --through-row 137 --commentary FILE.json --out OUT.mp4
$R clips $NEW --max-row 137 --top 20 --out reel.mp4        # captioned highlight reel
$R compare $OLD $NEW --rows 34 --labels V10,V11 --out ab.mp4  # side by side
```

`build` checkpoints are the same files `trace` writes, so a traced stem also
seeds `splice policy build --prefix-stem`.

## What gets flagged

| Kind | Meaning |
|---|---|
| `pause` | Samus holds still in ordinary play for 24+ frames (`fanfare`, `elevator`, `boss` are tagged) |
| `dither` | D-pad tapping or reversing without getting anywhere |
| `fallback` | in a climbing room Samus drops 56+ px and must regain it: a missed jump |
| `bombjump` | a bomb blast lifts the morph ball |
| `damage` | energy lost (`drain` for heat or acid) |

Thresholds live in `review/findings.py`. A finding is a lead, not a verdict:
open the sheet before changing a controller.

## Commentary

The sidebar video draws captions from a JSON list anchored to ledger rows, so
notes survive upstream frame shifts:

```json
[{"row": 34, "offset": 0, "frames": 300, "kind": "fix", "text": "Chute rebuilt on beam legs: no retried jumps"}]
```

`kind` colours the tag: `note`, `fix`, `pause`, `fallback`, `bombjump`,
`damage`. `--auto-captions` adds the detected findings.

To review by watching: write one line per thought with the video time shown
by the player, then resolve the lines into commentary entries (and a contact
sheet for each).

```bash
cat > notes.txt <<'EOF'
9:01 chute wall jumps miss twice
29:09 Red Tower climb stalls on the rippers
EOF
$R notes $OLD notes.txt --out notes.json --sheets
$R video $OLD --through-row 34 --commentary notes.json --out noted.mp4
```

**Every `video` render starts at Ceres entry** (the first frame Ceres Station
is on screen); excerpts come from `clips`, `compare` and `sheet`. Video time,
in notes, `sheet --at` and the report, is seconds after that frame. The sidebar
clock is the speedrun clock from first Ceres control, about half a second
later.

The deliverable video is this one. `audit_master_tape.py --video` starts at
power-on and has no segment clock.

`video` renders in `--workers N` processes (default 12; 1 = one emulator in
order). The run is cut at the row-leave checkpoints `review trace` wrote, so
trace first. Every frame is kept at 60 fps; the pieces are joined with the video
copied and the audio encoded once. Composition, not emulation, was the cost
(37 fps for one process with everything redrawn per frame; now about 150 fps):
only the game, run clock, segment clock, room timer and pad are drawn per frame,
and the rest is redrawn every `SLOW` (30) frames, so the bottom bar shows video
time to the second and no frame number.

## Sidebar

Left: the game at 4x with captions below. Right, top to bottom:

- run clock (stops at the Ship) and segment clock since the last split;
- all 23 splits: time, segment (gold when it beats the target), the 55:00
  target segment, segment and total differences, and the total against the
  baseline tape when one is given;
- the last split: segment time, segment difference and total difference;
- current room timer against the baseline's same visit (red once over) and the
  last room;
- the controller.

Under the game, an info bar: the split in progress (n/23) with its segment time
against the 55:00 target, the last split's lead over 55:00 and the baseline, a
progress bar with all 23 split ticks, the ledger row and its name, a
`CLEAN 0L/0W/0D` badge when the tape's proof shows no loads, RAM writes or
deaths, position and room id. HP, ammo and items are not repeated: the game's own
HUD shows them. Captions replace the top of the bar while they show.

The 55:00 target is the 56:28.88 reference run's segments scaled by
55:00 / 56:28.88 (`report.target_segments`): there is no 55:00 run with splits.
† marks a split reached from another split than the reference's (early Ice:
read Ice, First Power Bomb and Ridley together). The total difference adds up
the targets of the splits reached so far, so it ends as our time less 55:00.
`report` writes the same table as "Segments against 55:00".
