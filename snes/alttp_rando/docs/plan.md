# ALTTP rando plan

Future work only. Verified facts stay in `docs/STATUS.md`.

## Phase 2 — Harden Light World & Early Dungeons (M3–M4)

1. **Fix top live failure modes mined from the 5-seed blind + spoiler benchmarks:**
   - `Secret Passage` / `Link's Uncle` (castle courtyard bush-hole entry & interior)
   - `Floodgate Chest` and `Sunken Treasure` (south Light World screen `0x3B` entry/drain)
   - `Blind's Hideout` (5 chests in room `0x11D`), `Chicken House`, `Sahasrahla's Hut` (3 chests), `Lost Woods Hideout`, `Mushroom`, `Aginah's Cave`
   - `refill` (Link's House heal + fairy fountains) and `save_quit` reliability
   - Overworld `0x20` screen-hop edge transitions (`reactive_nav.py`)
2. **Expand executable check coverage across all Light World checks + Pendant dungeons:**
   - Bind Eastern Palace, Desert Palace, Tower of Hera, and Agahnim 1 (`Castle Tower`) by reusing Clean `alttp.routes.{eastern,light_world,hera,castle_tower}` controllers through `skills.py` and `combat_adapter.py`.
   - Verify `RandoSession` method parity with `alttp.routes.runtime.ControllerSession` when invoking Clean dungeon/boss routes.
3. **Feed pooled `ExecutionStats` (`--stats-from`) and `audit.py` diagnostics** into blind & spoiler routing so damaged edges and skipped reachable checks drive skill prioritization.

## Phase 3 — Dark World, 7 Crystals & Full Guided Clears (M5–M6)

1. Expand `data/locations.json` from 113 to all 216 ALTTPR checks (full interior dungeon chests/small-key logic for PoD, Swamp, Skull Woods, Thieves' Town, Ice Palace, Misery Mire, Turtle Rock, Ganon's Tower).
2. Wire Dark World overworld (Mirror, Flute, portals) + all 7 Crystal dungeons + Ganon's Tower + Agahnim 2 + Ganon + Triforce (`0x19`) + Credits (`0x1A`) reusing Clean `alttp.routes.*`.
3. **Gate:** 5/5 dev seeds (`seed_1..seed_5`) cleared from power-on in spoiler-guided mode passing `verify_poweron.py --require-clear` (`0L/0W/0D`).

## Phase 4 — Honest Live 60 Hz & Blind Unseen Generalization (M7–M8)

1. Add `planner_worker.py` (`--bg-planner`, separate `spawn` process) and pass `--live --pace-60hz` (`0` dropped frames, `max_frame_stall_ms <= 16.67 ms`).
2. Grow corpus from 5 dev seeds to 10 check seeds (`seed_6..seed_10`) and 20+ unseen holdout seeds (`--seed-set dev|regression|discovery|holdout`), measuring blind completion with post-run `--spoiler-eval`.
3. Transfer shared cross-world patterns toward `snes/smz3/` only after full single-game ALTTPR clears are proven.

## Non-goals

- Entrance or door randomizer (item randomizer first).
- Multiworld.
- Full ALTTPR glitch logic (`minor_glitches` / `overworld_glitches`).
- Forking `snes/alttp/` room policies into this tree.
