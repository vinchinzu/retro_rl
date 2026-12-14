# Super Metroid plan

Goal: a Clean any% KPDR run (power-on, zero state loads, zero RAM writes)
under one hour from Ceres control to Ship, on legs that also serve Map Rando,
voice play and "start from anywhere". Verified results: [STATUS.md](STATUS.md).
Architecture decision: [ADR 0010](adr/0010-route-of-legs-compiled-to-a-tape.md).
The V5–V9 working notes are archived in
[`research/plan_v5_v9_archive.md`](research/plan_v5_v9_archive.md).

## Start here next session

**PRKD** tracks its separate opening and next unbound leg in the
[PRKD route notes](routes/ROUTE_PRKD.md#prkd-v1-opening): 48 of 202 legs are on
the power-on tape and 150 more clear from pins
([survey](routes/ROUTE_PRKD.md#coverage-survey-2026-12-02)). Next: move the
leg 48–52 executors into the package and bind them.

**Owner's ask of 2026-12-01: Charge Beam and escape speed**
([handoff](tasks/v11-charge-escape-handoff.md)). The escape candidate saves 1,412f
to credits (not power-on proven); next are rows 337 and 339, then rows 40–41.

**First: make builds and checks fast** ([handoff](tasks/validation-speed-handoff.md)),
the owner's ask of 2026-11-30. Unattended gate, then the single-core escape search
(15 of the 57 build minutes).

**Sniq 100%** uses the same splice workflow on both cores. On [native lsnes](routes/ROUTE_SNIQ_100.md#native-lsnes), use the published tape to test extracted windows and replace them with live skills from their natural entries. On snes9x, the [V11 opening](routes/ROUTE_SNIQ_100.md#start-after-bomb-torizo-or-flyway) still needs a controller for row 35 into Brinstar Reserve.

The native tape reached final credits at 236,846 frames and passed its loadless power-on replay through row 332. The opening also passed the independent audit at 26,554 frames. The Flyway and Parlor extractions reached their downstream joins. The existing Python skills reached their destination rooms and need matching successor inputs.

**V11 finishes the game** ([handoff](tasks/v11-handoff.md)):
`v11_tas_f_clean`, 1:05:46.22 Ceres → Ship, 258,731f power-on → credits, audit
PASS. Sub-hour needs 20,773f (5:46) less. In order, before the V10 items below:

1. [Escape rows 337 and 339](tasks/v11-charge-escape-handoff.md#next-in-order):
   369f over the probe on the candidate's arrival.
2. Post-Ridley chunks still open: the
   [Baby skip](tasks/v11-handoff.md#baby-skip-unfinished-in-no-profile) (found
   once by hand, unreliable), Mother Brain, rows 278–279, the escape rooms.
3. [Earlier follow-ups](tasks/v11-handoff.md#next-in-route-order): row 217, the
   rows that swing with the entry (226, 235), Ridley's Supers.
4. Promote V11 over V10 as the mainline (owner's call).
5. Pre-Ridley: the farms (rows 99, 156, 41), row 84, the tape rows left (10–12,
   18, 20–22, 25–26, 35, 121–126, 137–138, 161, 163); trim rows 138–139; replace
   the row-107 wait; searched climbs for r117, r86, r99; bomb jumps at rows 79
   and 85; the Big Pink, Hi-Jump and Baby Kraid pauses.

**Mainline is still V10**: [`policies/route_profiles/v10_mainline.json`](../policies/route_profiles/v10_mainline.json).
One file names the executor of every leg (174 rules, no Spazer, 86.2% live
room-controller frames, only 1 static override left: `waver_climb_r134`). Unlisted
rows replay V9's buttons (the source stem) with `--max-delay 24` retime.

| Fact | Value |
|---|---|
| Best full run | V9 credits, `speed_benchmarks/v9_ridley_to_credits_sol/v9_ridley_credits_clean`: 1:14:46.57 Ceres→Ship, 291,153f power-on→credits. Re-audited 2026-11-27 (snapshot `18c4f524…`); video beside it (`.mp4`) |
| V10 mainline | **Credits complete**, `speed_benchmarks/v10_mainline/v10_mainline_credits_clean`: **1:16:42.63** Ceres→Ship (276,158f), **298,117f** power-on→credits (`+6,964f` / `+1:56.07` vs V9). Fresh `--no-checkpoint-seed` proof + independent audit PASS 2026-11-28 (snapshot `de0099bdec21…`, WRAM credits verified, 0 deaths, MP4 beside tape; [STATUS](STATUS.md#clean-track)) |
| Biggest V10 losses vs V9 | `draygon_r210` −8,322f (−138.7s), `v10_ridley_r271` −2,135f (−35.6s), `v10_bat_cave_return_r99` −1,725f (−28.8s), Baby Kraid `r71/r78` −1,410f, `red_tower_maridia_r156_160` −1,109f |
| Sub-hour budget | 216,000f Ceres→Ship; V9 is 269,194f (−53,194f / 14:47 to cut), V10 is 276,158f (−60,158f / 16:43 to cut) |

### Next actions, in order

1. **Reclaim Draygon (`draygon_r210`, −8,322f / −2:18.70) to beat V9.** V10
   entered Draygon at `E=136`, forcing the no-Spazer fallback Charge Wave+Ice
   finish (`12,874f` vs V9's `4,552f`). Preserve more energy across `r201–r209`
   (or add a 4th shinespark / fast finish in `combat/draygon.py`) — this single
   fix cuts V10 below V9 (~289,800f, ~`1:14:24` Ceres→Ship).
2. **Speed up Ridley (`v10_ridley_r271`, −2,135f / −35.6s) and Red Tower farm
   (`red_tower_maridia_r156_160`, −1,109f / −18.5s).** Give `play_ridley_lookahead`
   a fast ceiling-phase opening (or use collected Supers) and keep higher energy /
   PB into `r156` so the Geega farm needs fewer cycles.
3. **Beam the early/mid-game legs V10 loses to V9** (measured in the credits
   build, V10 minus V9 frames): `v10_bat_cave_return_r99` −1,725f, Baby Kraid
   `r71/r78` −1,410f (Charge-only), `v10_speed_collect_r96` −785f,
   `v10_tourian_r331` −628f, `v10_cathedral_entrance_r85` −570f, `botwoon_r205`
   −455f, `attic_r143` −450f, `v10_ice_snake_to_ice_r114_115` −419f (~6,400f /
   1:47 combined).
4. **Replace the last static override (`waver_climb_r134`, 1,639f)** with a beam
   or reactive climb skill so `v10_mainline.json` has zero overrides, then run
   the full speed campaign below toward sub-hour.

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
