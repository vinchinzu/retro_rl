# Plan — Toys: Let the Toy Wars Begin! (SNES)

## TAS handoff — 2026-12-17

The full TAS clears all four levels in **68,656 frames (19:04.27 at
60 fps)** from power-on, under the 23:00 stretch goal. The flight revision saves
2,637 frames (43.95 seconds) over 71,293 (19:48.22). The
local [video](../recordings/tas/toys_full.mp4) shows this route at 1600×1120 and 60 fps.
The 320-pixel sidebar shows strategy, controller inputs and the first ten
hex digits of each post-frame WRAM SHA-256. Two independent power-on
replays matched at all 68,656 frames. The [replay archive](../recordings/tas/toys_replay.zip)
contains the input tapes, per-frame hashes, scripts and manifest.
The [Any% board](https://www.speedrun.com/toys?h=Any&x=xd1eq3z2) lists
23:03 SNES and 29:19 SNES emulator. The [retiming note](https://www.speedrun.com/toys/runs/y4v0qj3y)
starts the clock at player control. Keep power-on and gameplay times separate.

The original recording's cumulative splits are 85,543 / 138,171 / **222,580**
/ 242,585 frames. This gives the Warehouse 84,409 frames and flight plus
ending 20,005.

### Verified Factory split

**22,339 frames from power-on (6:12.32 at 60 fps)** through movement to
(158, 398) in the Cafeteria, saving 63,204 frames (17:33.40). The first
1,410 frames are the standard boot script. The remaining 20,929 frames
take 5:48.82, measured from the end of that script.

Replay from the repo root with the headless environment in [AGENTS.md](../AGENTS.md)
and `uv run python snes/toys/scripts/verify_factory.py`. The [controller tape](../routes/factory.txt)
includes boot. Local video and unpacked inputs are `recordings/tas/factory.mp4`
and `recordings/tas/factory.npy`.

Camera order (zero-based) is 1, 3, 5, 4, 2, 0. The carousel near
(2157, 1007) supplies 16 bowling balls. Approaching camera 2 from
(1100, 348) got past the helicopter. The tape follows
`factory_work/chain_level2_4.npy` for 20,372 post-boot frames, then
holds right into the elevator to skip the navigation loop. Two cold
replays reached map `9D:C472` unpaused with three lives, five power,
36 bowling balls and game tick 19,795.

### Verified Cafeteria split

**11,809 frames (3:16.82)** from the Factory handoff to first Warehouse
movement. The original Level 2 took 52,628 frames (14:37.13). This saves
40,819 frames (11:20.32). Total from power-on is **34,148 frames (9:29.13)**.

Run `uv run python snes/toys/scripts/verify_factory.py --cafeteria` with
the same headless environment. It plays [Factory](../routes/factory.txt)
then [Cafeteria](../routes/cafeteria.txt) without resetting. The local
[video](../recordings/tas/cafeteria.mp4) covers Level 2 only.

Camera order is 0, 1, 2, 3. Approach cameras 1–3 directly once defenders
are gone. Moving up for 18 frames from (1270, 1315) set up the last fight.
Warehouse entry is unpaused on map `82:DC19` at (130, 398), tick 30,258,
four lives, five power and nine bowling balls. Local `Wcafeteria.state`
is for authoring only. Replay both tapes to verify the next segment.

### Verified Warehouse split

**23,559 frames (6:32.65)** from the Cafeteria handoff to flight at
(404, 194), against 45,161 for the previous TAS and 84,409 for the
original. Cumulative time is **57,707 frames (16:01.78)**.

Run `uv run python snes/toys/scripts/verify_factory.py --warehouse`.
[Warehouse inputs](../routes/warehouse.txt) start right after the
Cafeteria tape. The authoring driver is local in
`recordings/tas/v2_work/wh/route.py` (steps `c0`..`c5`, `exit`; each
saves a checkpoint state and tape).

- Camera order is 0, 1 (top), 2 (mid-right), 3 (mid-left), 4, 5
  (bottom). The top area reaches the corridor only on the far left; the
  corridor drops to the middle only at x 2416–2512.
- Fight with bowling balls (toy 5, one-hit ground defenders) and switch
  to peanuts for balloons and helicopters. Floor ammo boxes give +24 to
  the selected toy, but only once the owning camera is destroyed and
  only at 25 balls or fewer; boxes after cameras 0, 1 and 4 keep balls
  stocked all level.
- Spray with `toys.tas.spray_beam` (width 32): 435–723 frames per camera.
  Control returns about 390–450 frames after the lens empties whatever you
  press.
- Cross the corridor holding peanuts and firing ahead (`corridor()` in
  the driver): no death, 2,335 frames from camera 1's box to the middle.
- One death in camera 4's fight costs 148 frames and respawns in place
  with the remaining defenders intact.
- The elevator reaches map `83:A8BE` with six lives, five power and 16
  fuel.

### Verified Manhattan Model and ending

**10,949 frames (3:02.48)** including 10,641 to the Command Center
and 308 for shutdown. Run `uv run python snes/toys/scripts/verify_factory.py --full`
to replay the [Manhattan tape](../routes/manhattan.txt) from the natural
Warehouse exit. The first three tapes are unchanged.

- Flight dropped from 13,278 frames and four deaths to two hits and
  zero deaths. The plane finishes with six lives and five power.
- The search kept slower approaches available near coils and allowed
  braking between them to change helicopter timing. Hold B inside the
  coils at x=11,144, 20,104 and 25,736 until fuel reaches 15, 16 and
  12 respectively. The final charge covers the rest of the flight.
- Local authoring files live in `recordings/tas/v2_work/`. The combined
  flight masks are in `h-all.npy`. Use `final.py --flight <path-to-h-all.npy>
  --starts 96,228 --write` to assemble the tapes from the saved Warehouse run.
- Hold A during shutdown and press START at +96 and +228 after the
  Command Center flag sets. The score settles at +248 and the tape holds
  for another 60 frames.

### Development traces

These times cannot be combined with the verified split. Local scratch
paths are relative to `snes/toys/recordings/tas/`. Temporary states are
under `snes/toys/custom_integrations/Toys-Snes/`.

- **Cafeteria** — `TasBall2.state` came from the old Factory route with a
  bowling pickup detour. From there `cafe_work/C1Entry.npy` reaches the
  second fight. The separate `test.npy` starts at that fight and `w0.npy`
  includes it through Warehouse entry (9,963 frames, two lives, five power,
  11 balls). See `tryc.py` and `fast.py`. Earlier inputs can change spawns
  across the elevator, even with matching player coordinates.
- **Spray** — `toys.tas.aim_spray` leads scroll by eight frames and aims
  at the lens after one eye closes. The prototype in `spray.py` depleted
  all 16 cameras on the original entries. B alone struggled on moving targets.

Next action — try earlier braking before the two hits at x≈21,334 and
23,890. Compare against 10,641 flight frames and verify any gain twice
from power-on.

## Original route

1. **Level 1–2 Full Clear -> Level 3 (`00_boot`..`54_l2_exit`, 87 segments, `138,171f`):** Destroyed all 6 Toy Factory cameras and all 4 Cafeteria cameras + collected 3 `1-UP`s.
2. **Level 3: The Warehouse Clear -> Level 4 (`55a_l3_c0_left`..`61e_l3_exit`, 89 segments, `222,580f`):** Cleared all 6 Warehouse cameras (75 defenders) via `TargetedKitePolicy` (`level3.py`) and exited unpaused into Level 4 (`Stage4.state`, `mp=83:A8BE`, `lives=6`, `power=5`, `fuel=16`).
3. **Level 4: The Manhattan Model -> Command Center Shutdown & M8 Capture (`62a_l4_leg1`..`63_ending`, 10 segments, `242,585f`):** Built `ManhattanFlightPolicy` (`flight.py`) to clear all 112 screens (`28,672 px`), reach the Command Center (`x=28,624`), complete Leslie's victory cutscene + DOS shutdown screen, and record/verify the M8 audiovisual MP4.

## Deferred / optional post-M8 ideas

- **Runtime & death-count optimization:** Reclaim lives in Level 1 (grab `(72, 436)` and `(904, 432)` HP pickups) and collect higher-damage Carousel toys (Wind-Up Duck = 3 dmg/hit, Race Car = 5 dmg/hit, Pie Tin / Tomato / Traffic Cop = instant kill per ROM `$88:B1B0`) to speed up Levels 2–3.
- **Silver runtime promotion:** Unify the chained segment scripts into a single closed-loop state-machine runner that executes Levels 1–4 without pre-recorded segment tapes.
