# ALTTP plan

Updated 2026-12-20. Verified power-on facts live in [STATUS.md](STATUS.md);
operational commands and traps live in [../AGENTS.md](../AGENTS.md); vocabulary
lives in [../CONTEXT.md](../CONTEXT.md).

## Current status (M8 Achieved — `v15_m8_ganon_credits_fast_clean` Verified)

**M8 Full-Game Clean Credits is verified and improved by `-11:53.72` (`-42,823f`).**
`v15_m8_ganon_credits_fast_clean` (`547,681f`, `2:32:08.02`, `0L/0W/0D`, `17/17`
NMG splits, `190` legs, independently audited `RESULT=PASS` from `State.NONE` +
blank SRAM) completes vanilla USA ALttP No Major Glitches continuously through
all 3 Pendants, Master Sword, Agahnim 1, all 7/7 Crystals, Gold Sword + Silver
Arrows, Ganon's Tower (Big Key + Red Mail), Agahnim 2, Ganon, Triforce
(`mode=0x19`), and Staff Credits (`mode=0x1A`), following ~17.5k LOC dead-script
cleanup and route runtime consolidation into `snes/alttp/routes/runtime.py`.

## Post-M8 quality & runtime tracks

1. **Live skill hardening (Silver/Gold runtime promotion):**
   - Promote `override` legs in `policies/route_profiles/nmg_mainline.json` back
     to deterministic live `skill` / `beam` / `tas_follow` executors (starting from
     `policies/route_profiles/nmg_mainline_live_skills.json`).
2. **Showcase video capture:**
   - Render 1080p60 split-sidebar MP4 via
     `uv run python -m alttp.review video snes/alttp/recordings/mainline/v15_m8_ganon_credits_fast_clean --out snes/alttp/recordings/review/v15_m8_ganon_credits_fast_clean/v15_m8_ganon_credits_fast_clean_1080p60.mp4 --workers 12`
     and wire `best_video` in `docs/manifests/alttp.yaml`.

## Next acceptance test

1. Render the 1080p60 showcase video for `v15_m8_ganon_credits_fast_clean` and wire `best_video` in `docs/manifests/alttp.yaml`, or promote the first batch of `override` legs in `nmg_mainline.json` to live `skill`/`beam` executors and re-audit clean from `State.NONE` + blank SRAM.

## Deferred / infrastructure notes

- `PORT_PLAN.md` remains as historical AP task archive; live route work uses
  `policies/route_profiles/nmg_mainline.json` and `alttp.splice` / `alttp.review`.
- Preserve `recordings/clean_escape_20261002/`, `recordings/ember/01-rebuild-c9/`,
  and `recordings/mainline/v0..v15*` untouched as historical verified proofs.
