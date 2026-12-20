# Mega Man 2 agent notes

NES Mega Man 2 (`MegaMan2-Nes`). Gate: `docs/STATUS.md` (**M7 Clean Bronze verified**).
Future work: `docs/plan.md`. RAM map: `docs/ram_map.md`. Dossier: `docs/dossier.md`.

## Commands

```bash
# Re-stitch & verify full M7 Clean Bronze tape from cached segments (fastcore + stable-retro):
RETRO_MAX_JOBS=2 QT_QPA_PLATFORM=offscreen PYGLET_HEADLESS=1 uv run python nes/mega_man_2/scripts/solve_game.py --stage finalize

# Run full solver (uses cached recordings/segments/*.npz + *.state checkpoints):
RETRO_MAX_JOBS=2 QT_QPA_PLATFORM=offscreen PYGLET_HEADLESS=1 uv run python nes/mega_man_2/scripts/solve_game.py --stage all

# Dual-core bit-exact cold power-on parity check:
RETRO_MAX_JOBS=2 uv run python -m retro_harness.fastcore.nes replay --jobs 2 nes/mega_man_2/recordings/mega_man_2_full_clean_power_on.npz

# Unit tests:
uv run pytest nes/mega_man_2/tests -q
```

## Key Solver Architecture (`solver.py` + `scripts/solve_game.py`)

- **Core**: `NesFastFactory("MegaMan2-Nes")` (`fceumm_fast_libretro.so`, flat `!FNRAW01` snapshots) with `retro_harness.search.beam_search` + `dedup_scope="layer"` for moving platforms, rail lifts, and boss fights.
- **Zero-intervention contract**: 0 RAM writes, 0 mid-run state loads on final replay; pure `(147577, 9)` `int8` NES controller tape verified from `retro.State.NONE` via `retro_harness.nes_campaign.finalize_nes_m7`.
- **Specialized evaluators**:
  - `eval_stage`: general screen/waypoint/ladder/scroll traversal with upward ladder wrap guards (`sy >= 236` on `tile == 2`).
  - `eval_boss`: Robot Masters, Guts Tank, Wily Machine 2, and Alien (`dedup_scope="layer"`).
  - `eval_boobeam`: Wily 4 Boobeam Trap exact 7-shot Crash Bomber budgeting + Item-1 platform bucket preservation (`type == 56`).
  - `eval_wily5_pod`: Wily 5 teleporter hub (`scr=24`/`scr=40`) targeting exact `(pod_x, pod_y)` via `status == 11`.

## Important Traps

- Jump (`A`) and shoot (`B`) require rising edges; `R+B/R/R` cycles handle repeat firing.
- `sy` is unsigned 8-bit: jumping/climbing slightly above the screen top wraps `sy` into `234..255` (`forbid_vscroll_up` and `eff_sy` must guard wrapped values).
- Never use `preserve_ammo_addr` with heavy `ammo_weight` inside `eval_boss` for multi-pip weapons (Air Shooter, Atomic Fire) — mid-flight projectiles get evicted by bucket dominance before hitting the boss. Use `min_ammo` hard guards instead.
- Wily 4 Boobeam Trap requires conserving full `ammo_c == 28` (7 shots: 2 barriers + 5 turrets) and jumping over the right pillar with Item-1 for Turret 23; do not open pause while a Crash Bomber explosion (`obj 2`) is active.
- Wily 5 refight rooms require touching the dropped Large Health Capsule even at `hp == 28` to teleport back to the hub; after the 8th boss, the hub moves to `scr=40` with the 9th pod at top-center `(128, 68)`.
- Wily Machine 2 Phase 1 takes 27–28 damage (1-hit KO!) from a fully charged Atomic Fire shot at jump apex (`y ~ 130`); Phase 2 melts to Quick Boomerang. Preserve Bubble Lead (`ammo_b >= 14`) for Wily 6 Alien (Bubble Lead ONLY).

## Pointers

`docs/STATUS.md` · `docs/plan.md` · `docs/ram_map.md` · `docs/dossier.md`
