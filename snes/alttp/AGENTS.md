# Agent instructions: alttp

Package `alttp` (disk: `snes/alttp/`). USA vanilla No Major Glitches (NMG)
Clean power-on campaign. Docs: [CONTEXT.md](CONTEXT.md),
[docs/STATUS.md](docs/STATUS.md) (verified power-on facts only),
[docs/plan.md](docs/plan.md) (future work), [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md),
[docs/ram_map.md](docs/ram_map.md), [docs/ASSIST_CONTRACT.md](docs/ASSIST_CONTRACT.md).

## How work gets done here

The machine searches. The agent specifies the leg contract and candidate moves.
Use native `lsnes` TAS oracle traces (`tas/slices/<movie>/`) for room/screen
guide polylines and shifted inputs (`routes/skills/tas_follow.py`,
`routes/skills/beam.py`, `routes/light_world/tas_runner.py`). Compile the
declarative route profile (`policies/route_profiles/nmg_mainline.json`) to a
power-on master tape via `alttp.splice`, verify with the standalone
zero-harness auditor `scripts/audit_master_tape.py`, and inspect with
`alttp.review`.

Commands below run from the repository root with:

```bash
export QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy
export PYTHONPATH=".:snes:nes"
```

## Commands

```bash
# TAS references & native lsnes oracle
uv run python -m alttp.tas.fetch_refs
uv run python snes/alttp/tas/convert_bk2_lsmv.py IN.bk2 OUT.lsmv --offset -1
MOVIE=snes/alttp/tas/ref/cal_statue_100.lsmv ROM=roms/zelda3_jp.sfc \
  MAX_FRAMES=270000 SERIES_STRIDE=1 EARLY_EXIT=0 \
  bash snes/alttp/tas/oracle/run_lsnes_alttp.sh snes/alttp/recordings/tas_oracle/cal_statue_100
uv run python snes/alttp/scripts/export_tas_room_refs.py \
  --series snes/alttp/recordings/tas_oracle/cal_statue_100/series.jsonl \
  --out snes/alttp/tas/slices/cal_statue_100 --movie cal_statue_100.lsmv

# ADR-0010 route policy: list, local A/B, build master tape from power-on
uv run python -m alttp.splice policy list
uv run python -m alttp.splice policy ab nmg_mainline <leg_id> \
  --checkpoint-dir snes/alttp/recordings/review/<stem>
uv run python -m alttp.splice policy build \
  snes/alttp/policies/route_profiles/nmg_mainline.json \
  --stem snes/alttp/recordings/mainline/<NEW_stem> \
  --checkpoint-dir snes/alttp/recordings/review/<PREV_stem>

# Standalone zero-harness power-on audit (imports zero route/splice code)
uv run python snes/alttp/scripts/audit_master_tape.py \
  --stem snes/alttp/recordings/mainline/<NEW_stem>

# Telemetry, splits, findings report, contact sheets, 1080p60 sidebar video
uv run python -m alttp.review trace snes/alttp/recordings/mainline/<NEW_stem>
uv run python -m alttp.review report snes/alttp/recordings/mainline/<NEW_stem> \
  --base snes/alttp/recordings/mainline/<OLD_stem>
uv run python -m alttp.review sheet snes/alttp/recordings/mainline/<NEW_stem> --leg <leg_id>
uv run python -m alttp.review video snes/alttp/recordings/mainline/<NEW_stem> \
  --out snes/alttp/recordings/review/<NEW_stem>/<NEW_stem>_1080p60.mp4 --workers 12

# Offline & ROM tests
uv run pytest snes/alttp/tests -q -m "not rom and not rom_smoke"
uv run pytest snes/alttp/tests/test_beam_skills.py -m rom -q
```

## Layout

| Path | Role |
|------|------|
| package root | `ram`, `primitives`, `rollout`, `startup`, `overworld`, `session`, `paths` |
| `dev/` | `lsnes.py`, `lsnes_bridge.lua`, `common.py` (native `lsnes` + `snes9x` env) |
| `tas/` | Catalog, `fetch_refs`, `convert_bk2_lsmv`, `oracle/`, `breakdown`, `slices/` |
| `routes/` | `runtime`, `leg_plan`, `skills/{beam,tas_follow,race}`, per-dungeon leg packages (`eastern`, `overworld_c2_c3`, `light_world`, `hera`, `agahnim_chain`, `castle_tower`, `dark_world_ow`, `palace_of_darkness`, `swamp_palace`, `thieves_town`) |
| `splice/` | ADR-0010 `route_policy`, `registry`, `assemble`, `benchmark` |
| `policies/route_profiles/` | `nmg_mainline.json` (active Clean route), `nmg_mainline_live_skills.json` |
| `review/` | `telemetry`, `findings`, `report`, `video` (1080p60 split-sidebar MP4) |
| `dungeon/` | Tilemaps, nav helpers, boss controllers (`armos_knights`..`trinexx`) |
| `opening_route/`, `spine/` | Legacy C1 opening trunk & Sanctuary power-on prefix |

## Traps

- **Spawn safety (`multiprocessing`):** `beam.py` and `tas_follow.py` use `spawn` pools. Never call `play_beam(jobs>1)` from a `<stdin>` heredoc (`python - <<'PY'`); always run from a `.py` module guarded by `if __name__ == "__main__":`.
- **Direct WRAM access:** In `Zelda3-Snes`, `env.data.memory.blocks[0x7E0000]` is a live 131,072-byte buffer (`$7E0000..$7FFFFF`, bank `$7F` dungeon tiles at `+0x10000`) with zero `update_ram()` overhead.
- **BizHawk `.bk2` → native `lsnes` `.lsmv`:** BizHawk `BSNES` has a 1-frame extra leading poll vs `lsnes`; use `convert_bk2_lsmv.py --offset -1`.
- **TAS slice `pad` encoding:** `alttp_tas_slice` v1 JSONs store `pad` as LSB-12 (`bit 0..11 = SNES-12`). `TasLeg.load` auto-decodes this via `schema_kind == "alttp_tas_slice"`.
- **Synthetic dungeon dev pins:** Old `custom_integrations/Zelda3-Snes/*Entry.state` pins can have missing bits (`$F379` missing dash bit `0x04`, or `$F3C5 == 0` disabling B/sword). Natural power-on checkpoints carry real flags; never treat a dev pin clear as a continuous Clean claim.
- **USA vs JP dialogue:** Oracle slices are JP 1.0 (faster text). Always advance `mode == 0x0E` dialogue reactively (e.g. `advance_dialogue`) rather than fixed frame counts.
- **Clean claims require zero-harness power-on audit:** Run `audit_master_tape.py` from `State.NONE` + blank SRAM and quote `tape_sha256`, `endpoint_sha256`, `0L/0W/0D`, and final RAM. Do not overwrite prior verified recordings.
- **Soft max ~1000 LOC per file.** Keep geometry/guides in `tas/slices/` or `maps/`.
