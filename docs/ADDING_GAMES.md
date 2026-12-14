# Adding a Game (NES or SNES)

New games should start on the shared harness APIs. Do not copy an input loop,
button table, Gym compatibility wrapper, state writer, or title screen macro
from another game.

Before scaffolding, apply the [roadmap prioritization heuristic](ROADMAP.md):

1. Closes a current bottleneck or completes an active trunk.
2. Extends or proves a shared package (high transfer value).
3. Clear, detectable ending + good observability.
4. Cultural / popularity weight.
5. Engineering difficulty matches current tooling maturity.

Prefer adding titles once the relevant genre stack is mature enough that a new
game can reach M3 relatively quickly.

## 1. Integration files

### SNES layout

```text
snes/new_game/             # package import stays `import new_game`
├── game.py
├── roms/                  # gitignored
├── tests/
└── custom_integrations/
    └── GameName-Snes/
        ├── data.json
        ├── metadata.json
        ├── scenario.json
        ├── rom.sfc -> ../../roms/GameName.sfc
        ├── rom.sha
        └── FirstAction.state
```

### NES layout

```text
nes/new_game/              # package import stays `import new_game`
├── paths.py / menus.py / ram.py
├── scripts/setup_rom.py
├── roms/                  # gitignored
├── tests/
└── custom_integrations/
    └── GameName-Nes/
        ├── data.json
        ├── metadata.json
        ├── scenario.json
        ├── rom.nes -> ../../roms/GameName.nes
        ├── rom.sha
        └── Level1.state
```

ROMs and generated states remain game-local and gitignored. Reusable Python
behavior belongs in a shared package. Shared library zips live under
`roms/Nintendo/NES/` or `roms/Nintendo/SNES` (→ Super Nintendo); copy or link
into the game tree via `scripts/setup_rom.py` (`retro_harness.setup_rom_cli`).
Do not recopy `boot_probe.py` / period menus / `paths.py` layout — use
`retro_harness.boot_probe`, `input_script.period_script`, and
`game_layout.game_paths`.

## 2. Upfront dossier & minimal boot definition

Before probing RAM or title menus, compile `docs/dossier.md` using the
`game-dossier` skill (`.agents/skills/game-dossier/SKILL.md`): record the
shortest Clean Any% route, `[sourced]` RAM map, boss state machines, and
control/core quirks at 0% CPU so boot readiness and `ram.py` can be verified in
a single `<10s` trace.

### Minimal SNES game definition

```python
from pathlib import Path

from retro_harness.snes import GameSpec, StartupPlan, run_startup

GAME = GameSpec("GameName-Snes", Path(__file__).parent)
STARTUP = StartupPlan.title_menu("DOWN")


def player_has_control(env, _info: dict) -> bool:
    return int(env.get_ram()[0x1234]) == 1  # replace with verified RAM truth


def create_first_action_state() -> None:
    env = GAME.make_env(None)
    try:
        result = run_startup(
            env,
            STARTUP,
            is_ready=player_has_control,
            max_cycles=2,
            max_frames=1800,
        )
        if not result.ready:
            raise RuntimeError(f"startup failed after {result.frames} frames")
        GAME.save_state(env, "FirstAction")
    finally:
        env.close()
```

For irregular menus, use the compact script form:

```python
STARTUP = StartupPlan.parse(
    "WAIT:0:120 START:2:90 DOWN:2:12 A:2:180"
)
```

Each token is `BUTTON[+BUTTON]:hold_frames:wait_frames`. `WAIT`, `NOOP`,
`NONE`, and `IDLE` create release-only delays.

NES boot probes typically live under `scripts/boot_probe.py` and use the same
contract: power-on → RAM-verified first controllable frame (M1).

## 3. Add only the layer the game needs

- Use `retro_harness`: emulator/session lifecycle, actions, input scripts,
  states, recording, RAM schemas, task protocols, behavior trees, watchdogs,
  RAM discovery, cursor/combat policy, and segment completion helpers.
- Use the shared Token-First solving stack instead of cloning `route_builder.py`
  across games (see `.agents/skills/token-first-solve/SKILL.md`):
  - `retro_harness.segments` (`SegmentStore`, `run_policy`) for checkpoint
    storage, provenance, reactive rollouts, and automatic `FailurePack` dumps.
  - `retro_harness.search` (`race_params`, `policy_beam_search`,
    `SnesFastFactory`, `NesFastFactory`) for fast in-process parameter sweeps
    and tightly budgeted surgical micro-search (`max_wall_s`, `stall_steps`).
  - `retro_harness.tilemap` (`extract_guide_from_grid`) whenever the game
    exposes a WRAM or ROM collision/tilemap grid.
  - `retro_harness.reference_follow` (`follow_reference_trace`, `polish_tape`)
    for short reference-guided windows and post-clear tape polishing.
- Add `retro_harness.platformer`: platformer progress tracking, route evaluation,
  replay, and optimizers.
- Add `retro_harness.fighters`: fighting-game environments and training.
- Keep RAM addresses, readiness checks, menu choices, maps, and policies in the
  game directory until at least two games need the same behavior.

See [the toolset boundary](../retro_harness/docs/TOOLSET.md) for ownership and
compatibility details.

## 4. Verify the first seam

The first test should compile the startup plan and assert the readiness signal
against a known state or recorded trace. Then run the narrow shared tests:

```bash
uv run python -m pytest retro_harness/tests/test_actions.py \
  retro_harness/tests/test_input_script.py -q
```

## 5. Plan the route to a verified full run

After the first controllable checkpoint, use the shared
[scripted full-run process](FULL_RUN_PROCESS.md) and the
[M0–M8 maturity ladder](DEVELOPMENT_LADDER.md). Create the game-local
`AGENTS.md`, `docs/dossier.md`, `docs/STATUS.md`, `docs/plan.md`, and
`docs/ram_map.md` before the project accumulates ad hoc scripts and states.

Document split:

- `dossier.md` — 0-CPU primary-source research (route, `[sourced]` RAM map, bosses, quirks)
- `STATUS.md` — one current maturity gate and verified facts only
- `plan.md` — bottlenecks and next milestones only
- `ram_map.md` — verified RAM addresses, widths, confidence, and consumers
- `AGENTS.md` — commands, constraints, traps only

The first segment acceptance test should include both:

- a clean development checkpoint; and
- a state captured from the real predecessor route.

If the project writes RAM for health, ammo, lives, or another assist, add
`docs/ASSIST_CONTRACT.md` before implementing it. Label results with both
runtime observation class and intervention class
([benchmark spec](BENCHMARK_SPEC.md)). Resource assists should refill only
naturally unlocked capacity and must not silently grant item, stage, boss,
door, or other progression flags.

Add a machine-readable manifest under `docs/manifests/<game>.yaml` and
regenerate the board:

```bash
uv run python docs/generate_game_matrix.py
uv run pytest tests/test_docs.py -q
```

Do not overwrite the previous successful full-run report during experiments.
Write a candidate report/log, validate it, and promote it only after the
reset-to-ending integrity checks pass.
