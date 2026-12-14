# A Link to the Past (`alttp`)

Scriptable vanilla *The Legend of Zelda: A Link to the Past* (SNES, USA No-Intro
ROM `6d4f10a8b10e10dbe624cb23cf03b88bb8252973`): autoplay of No Major Glitches
(NMG) from power-on (`State.NONE` + blank SRAM) through Triforce and Credits,
**Clean**. Rooms and overworld screens are solved by machine **Search**
(parallel beam search and shifted TAS-follow against the live ROM) and reactive
boss/combat skills, compiled from one declarative leg profile into a power-on
**Master tape**. See [AGENTS.md](AGENTS.md), [docs/STATUS.md](docs/STATUS.md),
and [docs/plan.md](docs/plan.md).

## Language

**Clean**:
Zero RAM writes and, in the claimed power-on replay, zero state loads and zero
deaths. Planning may use **Search** / **Rollout** lookahead (save, step
candidates, restore the same frame); the proof is the loadless, writeless
forward replay from `State.NONE` + blank SRAM verified by
`scripts/audit_master_tape.py`.
_Avoid_: claiming a dev pin as Clean, quoting a run that loaded states or wrote
RAM, overwriting prior verified tapes.

**Master tape**:
The compiled SNES-12 button array (`<stem>.npz`) and ledger (`<stem>.json`)
from power-on through the verified tip, produced by
`python -m alttp.splice policy build`. Each leg joins from the real predecessor
leave state. Replaying it with zero loads, zero writes, and matching
`tape_sha256` / `endpoint_sha256` is the proof.

**Route policy**:
One flat declarative JSON file (`policies/route_profiles/nmg_mainline.json`)
naming every leg, its location transition, its executor mode (`prefix`,
`skill`, `beam`, `tas_follow`, `override`), and its post-leg RAM assertions.
Build = compile (`alttp.splice policy build`); local A/B = `alttp.splice policy ab`.

**TAS oracle**:
A bit-exact authoring-core replay (`lsnes` + `bsnes v085 Compatibility` via
`dev/lsnes.py` and `tas/oracle/run_lsnes_alttp.sh`) producing 1-frame-stride
WRAM + joypad traces (`series.jsonl`) sliced into per-crossing JSONs and
geometric guide polylines (`tas/slices/<movie>/`). Open-loop TAS playback on
`snes9x` desyncs; the oracle supplies room geometry, guide polylines, and shift-
searched candidate inputs, never the claimed Clean run.

**Search**:
The machine trying button chords or shifted TAS inputs from a live saved frame
across parallel emulator workers (`routes/skills/beam.py`, `tas_follow.py`,
`race.py`) and restoring bit-exact until the leg contract passes. The ROM is
the physics and enemy model; do not hand-tune constants in a loop.

**Skill**:
A RAM-driven Python controller (`ControllerSession` / `_LegSession` compatible)
that handles live pose, enemies, dialogue, inventory, and room transitions
without writing RAM. Boss fights (`dungeon/bosses/` and per-dungeon `routes/`)
and reactive room solvers are Skills.

**Dev pin**:
A saved `.state` snapshot (including synthetic `Whatif_*` / `*_dev_entry.state`
files used to isolate late dungeons before the natural chain reaches them).
Useful development input, never a continuous Clean claim until joined from the
real power-on predecessor.

**Join**:
A leg whose leave state satisfies the next leg's entry contract (location,
control/settle, HP, inventory/keys/bombs/arrows) so the chain compiles cleanly
without a state load.

**Review**:
Single-pass power-on telemetry (`python -m alttp.review trace <stem>`) producing
`telemetry.npz`, `splits.json`, per-leg `.state` checkpoints, automated
findings (`pause`, `dither`, `damage`), Markdown diff reports, contact sheets,
and 1080p60 split-sidebar MP4 videos (`alttp.review video`).
