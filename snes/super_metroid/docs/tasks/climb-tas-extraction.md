# Climb TAS extraction

The committed V7 route at `72a229d9` visits Climb (`0x96BA`) twice before
Bomb Torizo. Outbound row 15 goes Parlor → Climb → Pit. Return row 28
goes Pit → Climb → Parlor, then continues to Flyway and Bomb Torizo.
The later Tourian escape ascent enters through a different door and uses
different equipment.

## Vanilla power-on A/B

Count from first control in Climb (`gs=8`, transition flag clear) to
first control in Parlor. This includes the ceiling hatch and the entire
Parlor door transition. The Pit approach is included in the second
comparison because the TAS kick needs upward spin on entry.

| Return test | Pit row 27 | Climb row 28 | Climb traversal / transition | Through the row-30 leave |
|---|---:|---:|---:|---:|
| V7 row-204 master | 909 | 2,001 | 1,829 / 172 | 29,698 absolute frames |
| Adapted Sniq kick | 901 | 1,906 | 1,734 / 172 | 29,596 absolute frames |
| Reactive short hops | 909 | 1,927 | 1,755 / 172 | 29,624 absolute frames |

The adapted kick saves **95 frames in Climb** and **102 frames through
row 30**, including one extra idle frame for the last door settle. The
short-hop skill saves **74 frames** on both clocks. Both candidates
finish through the same Climb exit (`$8B3E`) as the baseline with
89 energy and five Missiles. They reach Bomb Torizo's room settled at
(39, 139) with 79 energy, Morph Ball, and the five Missiles spent on
the Flyway hatch. The baseline enters Climb at (472, 2157) falling in
pose 26. The adapted Pit approach enters in rising spin and uses movie
input indices `[22225, 22235)` to kick off the right wall, then steers
left to the existing first ledge and rejoins the platform route.

[Sniq kick input body](../../tas/bodies/climb_return_tas_kick.json) ·
[Reactive short-hop skill](../../routes/kpdr/crateria/climb_descent.py) ·
[Opt-in short-hop policy](../../policies/route_profiles/climb_short_hops.json)

## Native TAS reference

The local `tas/ref/sniq_100_4010M.lsmv` runs through both Climb visits in
lsnes rr2-β23 with bsnes v085 Compatibility. Its SHA-256 is
`1bd065d89b70c16efb6f9276e82b1c07fd57ec40095f030cc6efe6663458929c`.
The local `sniq_100p.bk2` is a converted copy. The archive also has the
Sniq any% movies `sniq_any_3653M.lsmv` and `sniq_any_3362M.lsmv`.
Their Climb visits were outside this replay check.

The Ceres alignment precedent keeps room flips, first control and
transition duration distinct. The same native dump and settled clock
reproduce Magnet Stairs → Scientist Room at 345 frames (183 traversal
and 162 transition), including 183/183 matching controller samples.
[Sniq Ceres hop table](../../tas/bodies/sniq_100_ceres_lsnes_hops.json)

| Visit | Native first control → next first control | Authored inputs, zero-based | Native timing |
|---|---|---|---:|
| Parlor → Climb → Pit | 17,058 → 17,443 | `[17057, 17442)` | 385 |
| Pit → Climb → Parlor | 22,225 → 22,982 | `[22224, 22981)` | 757 |

The return window has 592/592 matching controller samples at offset
−1. Its 757 frames include 592 in Climb and 165 in the transition.
The verified route's descent takes 449 frames. The authored descent
and full authored return both fail to leave Climb when played directly
from the V7 entries. The natural outbound entry also differs in pose
and position. On return, the Pit retime makes the first wall kick
available. The subsequent TAS shelf and wall-jump sequence still
diverges on the route emulator. The 757-frame reference (12.62s at
60 frames/s) remains a target. The 1,906-frame adapted clear is 31.77s.

## Reproduce

Use the vanilla ROM at `roms/SuperMetroid.sfc` and at the local
custom integration's `rom.sfc` (a symlink to the same local copy works).
Use your own tape pair, movie, Wine prefix, lsnes directory and output
directory within the worktree. The wrapper stages files in the prefix
and writes logs beside the executable, so use a private executable
directory. The source tape pair is
`recordings/speed_benchmarks/master_tape_grapple_skip_v7_row204_clean.{json,npz}`
with action SHA-256
`b44a3fb4afc791341e7fb7e3ba2ac1a5c7e3c4312af43b39bd7bc5d1230d7b93`.
The ROM SHA-1 is `da957f0d63d14cb441d215462904c4fa8519c613`.
[Oracle setup](../../tas/ref/ORACLE_ENV.md)

```bash
game=snes/super_metroid
out="$game/recordings/tas_skill_windows"
stem="$game/recordings/speed_benchmarks/master_tape_grapple_skip_v7_row204_clean"
mkdir -p "$out"
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy QT_QPA_PLATFORM=offscreen

# Set LSNES, WINEPREFIX and DISPLAY to private runtime paths before this drive.
EARLY_EXIT=0 MAX_FRAMES=25000 SERIES_STRIDE=1 \
  "$game/tas/oracle/run_lsnes_100.sh" "$out/oracle"

uv run python -m super_metroid.tas.skill_windows extract \
  "$game/tas/ref/sniq_100_4010M.lsmv" "$out/oracle/series.jsonl" \
  --edge 0x975C 0x96BA 0x92FD --input-offset -1 --out "$out/sniq-return.json"

uv run python -m super_metroid.tas.skill_windows verify "$stem" \
  --row 28 --through-row 30 --seed "$out/sniq-return.json" \
  --out "$out/direct.json"

uv run python -m super_metroid.tas.skill_windows verify "$stem" \
  --row 28 --replace-from-row 27 --through-row 30 --settle-tail 8 \
  --seed "$game/tas/bodies/climb_return_tas_kick.json" \
  --out "$out/adapted.json" --override-out "$out/adapted.npz"
```

The direct run exits nonzero and writes its observed failure and
ranked joins. `--lead` counts original route inputs before the
takeover. `--skip` trims initial TAS inputs. Both offsets are
zero-based. The verifier boots both legs independently, checks the
identical prefix snapshot, and compares ordered door crossings,
progression, exit resources and the successor replay. The exported
array begins at the replacement row boundary and contains only the
replacement. The verification report counts any extra successor idle
frames separately.

## Frontier handoff

The guarded baseline replay passed through Botwoon at row 204
(177,723 frames). The opt-in short-hop policy keeps the V7 source
rooms and reruns the existing Bomb Torizo controller on the shifted
arrival. Use the active tape as `--source-stem` and write a new output
stem. On a warehouse variant with different row numbers, locate the
same Pit → Climb → Parlor edge before setting the rule range.

```bash
uv run python -m super_metroid.splice policy build climb_short_hops \
  --source-stem "$stem" --through-row 72 --max-delay 8 \
  --no-checkpoint-seed --stem "$out/short_hops_row72_clean"
uv run python -m super_metroid.splice chain --replay --through-row 72 \
  --stem "$out/short_hops_row72_clean"
uv run python "$game/scripts/tools/audit_master_tape.py" \
  --stem "$PWD/$out/short_hops_row72_clean"
```

The short-hop candidate passed both replays through row 72 in
67,991 frames, 120 ahead of the original at that boundary. Its first
Kraid entry had 251 energy, zero Missiles and one Super. The
quick-kill controller requires two Missiles and three Supers.

The adapted kick build passed the guarded replay and independent
audit through the Green Brinstar elevator at row 38 in 37,100 frames,
92 ahead of the original. It stopped in the Early Supers handoff.
The stock row-39 controller reaches (300, 437) after missing the far
mockball ledge on the shifted entry.

Use the verified two-row override to build the adapted kick on a
compatible frontier. The policy runs Flyway and Bomb Torizo with their
existing controllers. Use the active route's own source for later rows
and keep its Warehouse order.

```bash
uv run python - "$out" <<'PYCODE'
from pathlib import Path
import sys
import numpy as np

out = Path(sys.argv[1])
with np.load(out / "adapted.npz") as tape:
    actions = tape["actions"]
np.savez_compressed(out / "mixed-pit.npz", actions=actions[:901])
np.savez_compressed(out / "mixed-climb.npz", actions=actions[901:])
PYCODE

uv run python -m super_metroid.splice policy build climb_tas_kick   --source-stem "$stem" --through-row 38 --max-delay 8   --no-checkpoint-seed --stem "$out/tas_kick_row38_clean"
```

The recorded split is 901 Pit frames. Use the verification report's
entry frame and row boundary to split a newly adapted seed. Measure
the rebuilt successor rooms and audit the final prefix before promoting
either candidate.

## Next extraction targets on this route

1. **Parlor return, row 29.** The native reference takes 704 frames
   including the Flyway transition, versus 1,863 in the committed
   tape. The native route enters from a different Climb exit position.
2. **Pit return, row 27.** The native reference takes 392 frames versus
   909 and carries upward spin into Climb. It loses 30 energy in Pit.
   The adapted run-up preserves all 99 energy and saves eight frames.
