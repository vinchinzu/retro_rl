# Agent Instructions — zelda_i

NES Legend of Zelda. Verified Clean power-on gate: credits (`n9_credits`,
312,940f, 16 containers, 0 deaths; M8).
Docs: [docs/STATUS.md](docs/STATUS.md) · [docs/plan.md](docs/plan.md) ·
[docs/PRE_L1.md](docs/PRE_L1.md) · [docs/ASSIST_CONTRACT.md](docs/ASSIST_CONTRACT.md) ·
[docs/HYGIENE.md](docs/HYGIENE.md).
Session: `.grok/skills/zelda-session/SKILL.md`.

## Commands

```bash
uv run python nes/zelda_i/scripts/run_survival_spine.py --clean --through level9-credits --save-points Full --no-video --trials 1
uv run python nes/zelda_i/scripts/replay_tape.py nes/zelda_i/recordings/<tag>.tape.npz
uv run python nes/zelda_i/scripts/run_metrics.py nes/zelda_i/recordings/<tag>.json
uv run python nes/zelda_i/scripts/pin_probe.py <state> --tiles --items --doors
uv run python nes/zelda_i/scripts/stage_replay.py <state> zelda_i.level6.dungeon:ROOM_29_SPEC --last-heart --window A-B
uv run python nes/zelda_i/scripts/clean_tip.py
QT_QPA_PLATFORM=offscreen uv run pytest nes/zelda_i/tests -m "not rom and not rom_smoke" --ignore=nes/zelda_i/tests/rom -q
```

## Traps

- **Survival vs Clean:** `--through pre-l1` forces refill off; `--clean` is the gate track. Never claim Survival or resumed pins on the Clean gate.
- **ROM lattice:** Link only turns on `x%8==0, y%8==5`. Walk with `room_step` / `mouth_step` / `LatticeDoorWalker` / `exit_door` / `stairs_step` (`dungeon/hop_controller.py`); never combine a lattice approach with a hand pixel finish.
- **Walls & doors:** Read ROM collision (`dungeon.tilemap.ow_walkable_nodes`) and `pin_probe.py --doors` before adding clears. Open/key exits need no fight; shutters and push blocks require clearing enemies.
- **Combat & hazards:** `combat.NON_COMBATANT_TYPES` (boulders, raft, ladder, secret rock/tree) are never targets. Darknuts use `CombatTuning.flank_shielded`; Patra takes sword only (`level9/patra.py`); deployed stepladder (`0x5F`) moves on its axis only.
- **Items & potions:** Never poke inventory/bombs/keys/rupees/candle. Re-select `b_item` before burning/bombing after a potion drink. Boss loops outside `run_controller_stage` must call `dungeon.pause_select.drink_if_low` every frame.
- **Stop predicates:** Check item/container bytes, never full hearts (which only Survival fills). Check `$066C` (`snap.clock`) if a room freezes.
- **Rollout lookahead:** Allowed in dev (steps `env.em`, excluded from tape/video); published M8 MP4 replays the pure button tape from power-on with 0 loads and `$0010-$07FF` per-frame RAM sync.
- **Runtime edits:** Do not edit `zelda_i` modules while a spine run is in flight (lazy imports).
- **Structure bar:** Soft max ~1000 LOC per source file (`CODING_STANDARDS.md`); merge into the Composer (`SpineHop` / owner module) or delete.
