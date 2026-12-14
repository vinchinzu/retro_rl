# Plan — Toys: Let the Toy Wars Begin! (SNES)

## Current state

- **M8 Complete (Clean cold power-on -> Ending):** All 186 chained segments (`00_boot` -> `63_ending`, `242,585` frames / `67m23s`) verified twice independently from `retro.State.NONE` with zero RAM writes and zero mid-run state loads, reaching the Zevo Command Center DOS terminal shutdown (`mp=80:D344`, `$1AA9=14`, `FINAL SCORE: 172400`, `lives=1`, `power=3`) with full H.264/AAC audiovisual capture (`snes/toys/recordings/toys_full_clean_power_on.mp4`) and manifest (`snes/toys/recordings/toys_full_clean_power_on.json`).

## Completed milestones

1. **Level 1–2 Full Clear -> Level 3 (`00_boot`..`54_l2_exit`, 87 segments, `138,171f`):** Destroyed all 6 Toy Factory cameras and all 4 Cafeteria cameras + collected 3 `1-UP`s.
2. **Level 3: The Warehouse Clear -> Level 4 (`55a_l3_c0_left`..`61e_l3_exit`, 89 segments, `211,338f`):** Cleared all 6 Warehouse cameras (75 defenders) via `TargetedKitePolicy` (`level3.py`) and exited unpaused into Level 4 (`Stage4.state`, `mp=83:A8BE`, `lives=6`, `power=5`, `fuel=16`).
3. **Level 4: The Manhattan Model -> Command Center Shutdown & M8 Capture (`62a_l4_leg1`..`63_ending`, 10 segments, `242,585f`):** Built `ManhattanFlightPolicy` (`flight.py`) to clear all 112 screens (`28,672 px`), reach the Command Center (`x=28,624`), complete Leslie's victory cutscene + DOS shutdown screen, and record/verify the M8 audiovisual MP4.

## Deferred / optional post-M8 ideas

- **Runtime & death-count optimization:** Reclaim lives in Level 1 (grab `(72, 436)` and `(904, 432)` HP pickups) and collect higher-damage Carousel toys (Wind-Up Duck = 3 dmg/hit, Race Car = 5 dmg/hit, Pie Tin / Tomato / Traffic Cop = instant kill per ROM `$88:B1B0`) to speed up Levels 2–3.
- **Zero-death Level 4 flight:** Tighten `ManhattanFlightPolicy` helicopter lookahead and coil approach windows to complete the 112-screen Manhattan Model without spending backup lives.
- **Silver runtime promotion:** Unify the chained segment scripts into a single closed-loop state-machine runner that executes Levels 1–4 without pre-recorded segment tapes.
