# Super Metroid plan

Goal: a Clean any% KPDR run (power-on, zero state loads, zero RAM writes)
under one hour from Ceres control to Ship, on legs that also serve Map Rando,
voice play and "start from anywhere". Verified results: [STATUS.md](STATUS.md).
Architecture decision: [ADR 0010](adr/0010-route-of-legs-compiled-to-a-tape.md).
The V5–V9 working notes are archived in
[`research/plan_v5_v9_archive.md`](research/plan_v5_v9_archive.md).

## Start here next session

**Mainline is V10**: [`policies/route_profiles/v10_mainline.json`](../policies/route_profiles/v10_mainline.json).
One file names the executor of every leg: V10's rules for rows 13–116 (Parlor
wall jumps, no Spazer, Norfair skills, beam r111) and, from row 117, every rule
that ran in the audited V9 credits build (`splice policy flatten`). Rows it
does not list replay V9's buttons (the source stem) with retime.

| Fact | Value |
|---|---|
| Best full run | V9 credits, `speed_benchmarks/v9_ridley_to_credits_sol/v9_ridley_credits_clean`: 1:14:46.57 Ceres→Ship, 291,153f power-on→credits. Re-audited 2026-11-27 (snapshot `18c4f524…`); video beside it (`.mp4`) |
| V10 frontier | r116, Ice Beam Snake Room: see the r116 row in [STATUS](STATUS.md#clean-track) |
| First break | r117 Ice Beam Snake Room → Tutorial: V9's tape slice wanders back into the Ice Beam room from V10's leave |
| Sub-hour budget | 216,000f Ceres→Ship; V9 is 269,194f, so 53,194f (14:47) to cut |

### Next actions, in order

1. **r117–r120 Ice return as beam legs.** Copy the r111 pattern
   (`routes/kpdr/ice/business_to_gate.py:play_business_floor_to_ice_gate_search`):
   trace V9's rows 117–120 from its r116 leave for the guide line, beam to each
   door, then hand off to the existing door opener. Rebuild the mainline.
2. **Walk the mainline to credits.** At every STOP, give that leg a beam
   executor (movement) or a reactive skill (fights, door tech), rebuild, repeat.
   Frozen legs still in the way after r117: 40 tape rows (32,917f) and 10
   overrides: r134 Kihunter climb, r142 WS ascent, **r271 Ridley**,
   r320/321/324–327 Tourian rooms, **r331 Mother Brain**. Ridley and Mother
   Brain were searched for V9's exact arrival and will not join a V10 arrival;
   they need fight searches like `combat/phantoon.py:search_phantoon_fight`
   (no Spazer: Charge+Wave+Ice+Plasma by then).
3. **First V10 video** when the mainline reaches credits:
   `audit_master_tape.py --stem … --video …` (one run gives the PASS and the
   MP4).

### Build-side work (ADR 0010)

- **Executor fallback per leg** in `build_policy_chain`: skill, then beam,
  then retimed tape, instead of STOP at the first failure.
- **Beam throughput**: each layer pickles ~200 snapshots of 430 KB each way.
  Keep snapshots in the worker that made them (send node ids, not blobs) before
  widening beams.
- **Guide extraction tool**: turn any stem's rows into guide polylines
  (the r111 tracer is `scratchpad/trace_v9_r111.py` in the 2026-11-27 session;
  promote it next to `beam.py` once a second leg uses it).
- **Leg cache** keyed by entry snapshot, so a rebuild only re-solves legs whose
  entry changed.
- **Beam door goal**: r111 still hands the door to the old Super-pressure
  loop, which fires two Supers. A door goal with X in the chord set would
  fire one and shave the 270f door phase.

## Speed campaign (after V10 credits)

V9 minus the 56:28.88 KPDR reference, per split segment, biggest loss first.
V9 takes Ice early, inside Wave→Power Bomb (≈160s); the reference takes it
between Plasma and Ridley (134s). Re-measure on the V10 tape before choosing.

| Segment (ends at) | V9 | Reference | Loss |
|---|---:|---:|---:|
| First Power Bomb (incl. early Ice) | 7:07.4 | 2:57.3 | +4:10.2 |
| Ridley (Plasma →) | 10:35.7 | 7:53.1 | +2:42.6 |
| G4 (Ridley →) | 8:01.9 | 5:30.6 | +2:31.3 |
| Ship (MB2 → escape) | 4:54.8 | 2:54.2 | +2:00.6 |
| Kraid | 4:22.7 | 3:09.0 | +1:13.7 |
| Speed Booster | 3:09.2 | 1:56.6 | +1:12.6 |
| Draygon | 7:18.4 | 6:29.7 | +48.7 |
| Phantoon | 3:48.3 | 3:02.2 | +46.1 |
| Charge Beam | 1:41.1 | 0:58.0 | +43.1 |
| Hi-Jump Boots | 2:41.8 | 2:01.8 | +39.9 |
| Bomb, Plasma, Wave, Gravity, First Super, MB1, Varia | | | +2:19.2 |
| Ceres, Morph, Missiles, Space Jump, MB2 | | | −50.4 |
| **Total** | **1:14:46.6** | **56:28.9** | **+18:17.7** |

V10 already moves the early game: −72s at Warehouse (r60) from the Parlor
wall jumps and the Spazer skip. Method per leg: race candidates from the real
predecessor leave, score own frames plus the successor's, keep resources above
the next legs' needs. Route-level questions to settle with whole-run numbers:
early vs late Ice; whether the Ridley trip (Plasma→Ridley) can drop detours.

Merged from the V7 TAS branch (2026-11-27): the Pit→Parlor Climb ascent has a
faster single-direction short-hop return and a TAS wall-kick variant
(`policies/route_profiles/{climb_short_hops,climb_tas_kick,v7_fast_climb_return}.json`,
[tasks/climb-tas-extraction.md](tasks/climb-tas-extraction.md)). They are opt-in
and unproven on the V10 tape. Try them as the `crateria.climb_ascent` leg of
`v10_mainline`; the TAS movement/skill-window tooling is in `tas/`.

## Cleanup (verify before deleting)

Check importers (`grep -r`) and run the test tier before each removal; many
modules are imported lazily inside functions, so an import-closure count
overstates dead code.

- `splice/route_policy.py` is 2,600 lines; 1,180 of them are the
  `SKILL_REGISTRY` literal. Move the registry to a one-line-per-skill table.
- Route profiles: keep `v10_mainline`, the V9/V7 profiles that rebuild
  audited stems, and delete the rest once `policy flatten` has captured them.
- `recordings/speed_benchmarks/`: one folder per version with a HANDOFF; fold
  the HANDOFFs' still-true facts into STATUS and this plan, then archive.
- Search code stranded in recordings folders (`v8_first_missiles_sonnet/beam.py`)
  is now `routes/skills/beam.py`; delete the copies once nothing imports them.
- Hand-tuned movement skills a beam leg beats from the real leave: replace
  them, keep the old function only while a profile still names it.

## Commands

```bash
export PYGLET_HEADLESS=true QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy
SB=snes/super_metroid/recordings/speed_benchmarks

# Build the mainline from power-on (built-in loadless proof when it does not stop)
uv run --no-sync python -m super_metroid.splice policy build \
  snes/super_metroid/policies/route_profiles/v10_mainline.json \
  --source-stem $SB/v9_ridley_to_credits_sol/v9_ridley_credits_clean \
  --stem $SB/v10_mainline/NEW_clean --no-checkpoint-seed [--through-row N]

# Independent audit + video of any stem (relative to recordings/)
uv run --no-sync python snes/super_metroid/scripts/tools/audit_master_tape.py \
  --stem speed_benchmarks/v10_mainline/NEW_clean --video $SB/v10_mainline/NEW.mp4

# Recover the executors behind an audited stem into one profile
uv run --no-sync python -m super_metroid.splice policy flatten STEM \
  --base BASE_PROFILE --from-row N --policy-id ID --out OUT.json
```

A script that starts a beam search (directly or through a skill) must guard
its body with `if __name__ == "__main__":`. The pool uses `spawn`, which
re-imports the main module in every worker; an unguarded probe respawns
itself until the box hits load 100.
