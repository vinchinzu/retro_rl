# Plan — Uncharted Waters: New Horizons (SNES)

Goal: M8 verified audiovisual capture of João's Clean power-on-to-ending run,
followed by the other five protagonists on the same `campaign.py` Composer.
Verified M7 state is in [STATUS.md](STATUS.md).

## Next milestones

### 1. João to M8 (verified audiovisual capture)

João's unbroken Clean power-on-to-ending dry run is verified at **M7**
(`snes/uwnh/recordings/joao_m7_clean_manifest.json`: 2,679,212 frames, 12/12
segments, 0 RAM writes, 0 mid-run state loads, Prime Minister ending reached).

Remaining work for M8:
- Multi-timing reliability sweep (verify unbroken power-on clear across several
  initial idle-frame timings, recording pass rate and any rare storm/dock edge
  cases).
- Produce and verify the M8 audiovisual capture artifact (and update
  `best_video` / `maturity: M8` in `docs/manifests/uwnh.yaml`).
- Optional speed polish: speed up pre-Martinez crew recruitment (Cayenne tavern
  recruits ~5 sailors/week; staging recruitment in a larger non-New-World port
  or after `5.5` would cut ~10 minutes off `ch5`).

### 2. The other five protagonists

Catalina, Otto, Ernst, Pietro, and Ali are not yet routed. Follow the steps in
[../AGENTS.md](../AGENTS.md):
- Add one data module per protagonist in `characters/<name>.py` with a
  `BootProfile` and ordered `Segment`s, keeping plot/character names out of
  shared task modules.
- Expected shared capability additions:
  - Winning multi-ship fleet battles when boarding/dueling the flagship is not
    enough (Otto / Catalina combat-heavy chapters).
  - Expanded cartography/contract helpers for Ernst.
  - Trade-fame milestones for Ali and discovery-fame milestones for Pietro.

## Completed M7 milestone log (2026-12-23)

- Unbroken Clean power-on-to-ending João run passed 12/12 segments (`opening`
  through `ch5` / `ch5f_ending` `ENDING_LINES`) in 2,679,212 frames (2,511.43 s
  wall) via:
  ```bash
  PYGLET_HEADLESS=1 HEADLESS=1 PYTHONPATH=snes .venv/bin/python -m uwnh campaign joao --state NONE --checkpoints --manifest snes/uwnh/recordings/joao_m7_clean_manifest.json
  ```
- Root-cause fixes landed during the M7 integration push:
  - `sea_nav_utils.py`: added emulator-verified Madeira north/NW harbor
    approach and Tokyo Bay (`d31`) south inlet overrides.
  - `sea_nav_tasks.py`: debounced Region/Port List 1-frame landing-flag flash,
    guarded `_back_to_route` with `not closer_than_target` and `ValueError`
    recovery, declined `LAND_PROMPT` during `_step_anchor`, and added coast/
    village menu cast-off escape.
  - `combat_tasks.py`: declined enemy flagship duel challenges (`pid=0x2C`) in
    `flee` mode while keeping `board` mode acceptance and guarding against
    `aim_hex`.
  - `village_tasks.py`: added Balm storm protection across non-`sail` phases.
  - `story_tasks.py`: switched `RestDaysTask._day_ord` to real calendar
    ordinals (`datetime.date.toordinal()`).
  - `port_actions.py`: guarded `BarTask(action="dismiss")` against premature
    `PRESS_A` on `port_id=0x00` and early ship-list exit.
  - `characters/joao.py`: raised `e4_af1`/`ch2u_ath` supply thresholds, staged
    East Arctic `ea_d88` out of Bergen, added Mediterranean `d1` 40k-fame
    safety net, added calendar-safe poll loops for Massawa Tafari (`3.7`) and
    Cayenne Rudolph (`5.4`), removed pre-Rudolph Pernambuco bar loop, and
    flipped all 12 segments to `verified=True`.
  - `autoplay_cmds.py`: recorded `final_state.cutscene_text` in the M7 manifest.
