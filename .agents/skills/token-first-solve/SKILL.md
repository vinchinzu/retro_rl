---
name: token-first-solve
description: "Advance any NES or SNES game toward M3-M8 using the Token-First Loop: upfront dossier research, WRAM instrumentation and tilemap A*, compact reactive policies with small race_params sweeps, multimodal FailurePack debugging, and tightly budgeted surgical micro-search instead of blind brute-force beam search."
---

# Token-First Solve (NES & SNES)

Spend tokens on understanding the game — RAM semantics, level geometry, boss
state machines, and visual failure diagnostics — instead of burning CPU on blind
beam search. Every search must have a tight wall-clock cap and a clear
hypothesis.

## Core architecture rules

- **Never copy-paste `route_builder.py`.** Use the shared segment pipeline in
  `retro_harness.segments` (`SegmentStore`, `run_policy`) for checkpoint
  storage, provenance, natural-entry chaining, and replay.
- **Use fast in-process factories for iteration:**
  - SNES: `retro_harness.search.SnesFastFactory` (`fastcore` C++ Snes9x +
    `/dev/shm` `StateSlots`; verify `skip_dsp=True` parity on the game first).
  - NES: `retro_harness.search.NesFastFactory` (stable-retro's own
    fceumm without drawing or audio; same states, same tapes). Build it once with
    `retro_harness/fastcore/build_nes.sh`. Prove final Clean tapes on `make_env`
    (`python -m retro_harness.fastcore.nes replay`).
  - Leave `jobs` at 0. `RETRO_MAX_JOBS` caps it on a shared machine.
- **Keep Clean attempts Clean:** zero RAM writes and zero save-state loads
  during playback. Natural-entry validation from the real predecessor state is
  mandatory before promoting any segment (`docs/FULL_RUN_PROCESS.md`).

## The 5-Stage Token-First Loop

### Stage 1 — Dossier First (0 CPU)

Do **not** launch searches or random probes until `<console>/<game>/docs/dossier.md`
exists (use the `game-dossier` skill). You should already know:

- Shortest Clean Any% route (including legal warps/skips/codes).
- `[sourced]` RAM map for player kinematics, camera, entity table, stage/clear
  flags, and WRAM collision/tilemap pointers.
- Boss HP/invuln addresses, attack phases, and safe strategies.
- Rising-edge button, lag-frame, and core-parity quirks.

### Stage 2 — Instrumentation + Geometry (`<10s` CPU)

1. Run **one** short trace (`<10s`) to answer the open questions in
   `docs/dossier.md` and flip confirmed addresses from `[sourced]` to
   `[emulator-verified]`.
2. Implement `<console>/<game>/ram.py` with clean readers for player state,
   camera, progress/clear/death flags, and the full active entity table.
3. **If the game exposes a WRAM or ROM collision/tilemap grid**, extract the
   walkability grid and compute a guide path directly with
   `retro_harness.tilemap.extract_guide_from_grid` (~2 ms in pure Python)
   instead of letting a search explore blind. Feed those waypoints directly into
   your Stage 3 reactive policy.

### Stage 3 — Reactive Policy + Small `race_params` (`<10s` CPU)

Write a compact **50–100 line parameterized closed-loop controller** with
signature `policy(ram, frame, ctx) -> action` that reads `ram.py` and reacts to
geometry, enemies, projectiles, and boss invulnerability windows.

Run and tune it with:

- `retro_harness.segments.run_policy` — single deterministic rollout with
  checkpoint saving and automatic `FailurePack` capture on death or stall.
- `retro_harness.search.race_params` — small parallel parameter sweep
  (**≤32 trials**, `<10s` wall time) over interpretable knobs (spacing offset,
  jump apex, fire cadence, dodge threshold, lookahead distance).

Proven repo templates to emulate:

- `snes/f_zero/knight_league.py` — reads WRAM checkpoint tables to drive a
  closed-loop steering controller tuned via `race_trials`.
- `snes/pilotwings/campaign.py` — closed-loop guidance across all 5 aircraft
  from WRAM kinematics, rings, targets, and thermals.
- `snes/joe_and_mac/solve_blue_devil.py` — ~60-line parameterized reactive boss
  controller handling invuln windows, low swoops, and jump-attacks in seconds.

### Stage 4 — Multimodal Failure Pack Debug Loop (0 CPU to diagnose)

When a reactive policy dies, times out, or stalls, **stop running searches** and
inspect the auto-generated `FailurePack` artifact directory:

- `t_minus_60.png` — 1 second before failure (setup/positioning error).
- `t_minus_15.png` — 0.25 seconds before failure (missed reaction/hitbox cue).
- `t_fail.png` — exact failure frame.
- `failure_pack.json` — `top_changed_ram_offsets`, `recent_actions`, and
  segment/progress telemetry.

Diagnosis workflow (0 CPU):

1. Read the three screenshots + `failure_pack.json` to see **why** the policy
   failed (wrong hitbox margin, missed rising-edge release, unmapped hazard
   entity, terrain lip, boss phase transition).
2. If an address or state transition is unclear, inspect ~40 lines of the
   relevant 6502/65816 disassembly or `top_changed_ram_offsets` rather than
   guessing.
3. Patch **one** clear rule in the reactive policy and re-run `run_policy` or a
   tiny `race_params` sweep (`<10s`).

> **Hard rule:** Never widen a beam search, lengthen timeouts blindly, or add
> random jitter to overcome an undiagnosed stall. Diagnose the `FailurePack`
> first.

### Stage 5 — Surgical Micro-Search & Polish (`<30s` CPU cap)

Only drop down to search for tight, genuinely frame-sensitive bottlenecks
(**60–300 frame windows**: tricky jumps, pixel-tight dodges, boss phase
transitions, or shortening an already working segment):

- `retro_harness.search.policy_beam_search` — keeps your reactive policy as
  **branch 0** and explores only a tiny surgical override palette around it.
  Always pass explicit hard budgets: `max_wall_s=20..30` and `stall_steps`.
- `retro_harness.reference_follow.follow_reference_trace` — tracks a recorded
  reference or TAS coordinate/progress trajectory over a short window when
  exact timing matters.
- `retro_harness.reference_follow.polish_tape` — trims redundant frames or
  smooths a passing tape after the segment already clears.

If a 20–30s surgical search stalls, inspect its `FailurePack` and return to
Stage 4 — do not escalate to multi-minute brute-force search.

## Segment promotion checklist

1. Store the passing segment and provenance in `retro_harness.segments.SegmentStore`.
2. Re-verify from the **natural-entry** predecessor state (M4) and chained
   suffix (M5) before advancing to the next segment.
3. Update `<console>/<game>/docs/ram_map.md` with newly `[emulator-verified]`
   addresses and record verified gate progress in `docs/STATUS.md`.
