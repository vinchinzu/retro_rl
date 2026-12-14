# ALttP TAS Oracle Tooling

Native Linux `lsnes` (`bsnes v085 Compatibility core`) WRAM oracle for ALttP `.lsmv` TAS movies.

Zero Wine, zero RAM writes, zero save-state tampering — replays the authoring `.lsmv` movie on its exact matching ROM under private `Xvfb` at turbo speed and dumps per-frame WRAM telemetry and milestone proofs.

## Layout

```text
tas/oracle/
  README.md              # this file
  lsnes_dump_alttp.lua   # ALttP WRAM dumper (proof.json, events.jsonl, room_timeline.csv, series.jsonl)
  run_lsnes_alttp.sh     # native Linux lsnes + private Xvfb launcher
```

## Quick Smoke (Opening → Sanctuary)

```bash
EARLY_EXIT=1 MAX_FRAMES=20000 SERIES_STRIDE=0 \
  ./snes/alttp/tas/oracle/run_lsnes_alttp.sh \
  snes/alttp/recordings/tas_oracle/cal_statue_100_smoke
```

## Full 100% Dump (`cal_statue_100.lsmv`, 264,781 frames)

```bash
EARLY_EXIT=0 MAX_FRAMES=270000 SERIES_STRIDE=1 \
  ./snes/alttp/tas/oracle/run_lsnes_alttp.sh \
  snes/alttp/recordings/tas_oracle/cal_statue_100
```

## Export Per-Crossing Room/Screen Slices & Leg Plan

```bash
PYTHONPATH=".:snes:nes" uv run python snes/alttp/scripts/export_tas_room_refs.py \
  --series snes/alttp/recordings/tas_oracle/cal_statue_100/series.jsonl \
  --out snes/alttp/tas/slices/cal_statue_100
```

## Outputs (`recordings/tas_oracle/<run>/`)

| File | Meaning |
|------|---------|
| `proof.json` | Status (`GREEN`/`PARTIAL`), movie frame count, all milestone frames, final RAM state |
| `series.jsonl` | Per-frame ALttP WRAM snapshot + SNES-12 `pad` bitmask (`BYsSudlrAXLR`) |
| `events.jsonl` | Room/screen transitions, item/pendant/crystal/progress/follower events |
| `room_timeline.csv` | Tabular timeline of events |
| `dump_log.txt` | Milestone log and 10k-frame heartbeats |
| `meta_launch.json` | Launcher provenance (ROM hashes, movie path, flags) |
