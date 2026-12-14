# Route plan: Any% PRKD (ShinyZeni 40:22.01 reference)

Machine-readable route data object: [`prkd_route.json`](prkd_route.json).
Local VOD reference (gitignored): `refs/yt_reference/NmMx9s-77Qo/` (`segments/prkd_paths.json`).
The second run, `refs/yt_reference/dbDYK6db_uo/`, follows the same 202 legs
and provides SNES-12 button seeds and room RTA targets in `dataset/per_leg/`.
The WR timing corrections for legs 78, 100, 150, 188 and 195 come from its
own ticker. The WR Mother Brain time (leg 194) is a 243.5s video estimate
from fade-in to the first escape door. The ticker holds the MB1 glass-break
sub-split through that exit.
Architecture model: [ADR 0010](../adr/0010-route-of-legs-compiled-to-a-tape.md) · Tech catalog: [TECH_TREE.md](../TECH_TREE.md) · Existing spine: [ROUTE_KPDR.md](ROUTE_KPDR.md).

## PRKD v1 opening

[`prkd_v1`](../../policies/route_profiles/prkd_v1.json) uses the 202 ordered
legs in the reference plan. The opening reuses 37,075 frames from the pinned
V10 credits tape through the Early Supers entrance. The next seven legs collect
the Super pack, skip the Bridge Missile, spend one Super at the Dachora door,
take the lower Big Pink Missile and Charge Beam, and climb Red Tower to Hellway.
The compiler checks the collected item and beam masks and resource capacities
at every leave. Replay checks the ordered room crossings and the same loadouts.

The banked `speed_benchmarks/prkd_v1/prkd_v1_kihunter_clean` tape reaches
Crateria Kihunter in **50,919 frames from power-on**. It preserves the
47,358-frame `prkd_v1_red_climb_clean` opening and adds five searched legs.
Guarded replay verified all 46 crossings with zero state loads, RAM writes,
deaths, or detours. Both independent vanilla ROM audits matched the final
snapshot (`0fade3d8f0df…`, `kihunter_independent_audit.log` and
`kihunter_committed_audit.log`). The earlier
`prkd_v1_elevator_clean` tape (50,529 frames, snapshot `73108fc78ab8…`) stays
banked beside it.

The `speed_benchmarks/prkd_v1/prkd_v1_west_ocean_clean` tape extends that
opening to **48 crossings in 52,404 frames**. The build reused the first
50,919 controller frames byte for byte. Guarded replay of the full tape from
power-on matched every planned crossing and settled leave, with zero state
loads, RAM writes, deaths, or detours. The West Ocean snapshot is
`36836c43366d…`. Both independent vanilla ROM audits matched it
(`west_ocean_independent_audit.log` and `west_ocean_committed_audit.log`).

Run from the repository root with the vanilla ROM and banked V10 tape present.
Row 0 is boot. Build rows 1–202 correspond to reference legs 0–201.

```bash
export QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGLET_HEADLESS=1
uv run python -m super_metroid.splice policy build prkd_v1 --through-row 48 --no-checkpoint-seed \
  --stem snes/super_metroid/recordings/speed_benchmarks/prkd_v1/prkd_v1_candidate_clean
uv run python snes/super_metroid/scripts/tools/audit_master_tape.py \
  --stem speed_benchmarks/prkd_v1/prkd_v1_candidate_clean
```

### Red Tower climb (leg 40, build row 41)

`red_tower/beam_climb.py:play_prkd_red_ascent` goes from the Noob Bridge leave
to the Hellway door trigger in **452 frames**, with no damage and no ammo.

- Two beam legs reach the ledge under y=600 (222f).
- The hatch under the top room must be open on arrival. A mid-air shot ends the
  spin, and with it the wall kicks, so Samus fires straight up from that ledge
  and climbs after the beam. The game deletes a shot 64px above the screen.
- The skill searches the firing frame from the live ledge. On this entry the
  first shot a climb can follow is after a 10f wait; earlier ones are lost.
- Reference: the runner's inputs, decoded from the VOD's controller display and
  shifted by up to 3f to follow the picture, take 469f from the same entry.
  Local tools: `refs/yt_reference/NmMx9s-77Qo/vod_input_decode/`.
- Tested on this one entry only. Other entry offsets have not been tried.

### Hellway through Alpha Power Bombs (legs 41–43, build rows 42–44)

The decoded Hellway and Caterpillar windows were tried from the settled
predecessor states with shifted start offsets. Neither room cleared with the
raw seed. The profile uses the existing live searches for both crossings and
chains the searched Alpha pickup and return as one room leg.
Build durations run from settled entry to settled leave. The VOD RTA
targets measure time within each room.

- **Leg 41, Hellway → Caterpillar.** The live beam search reached the door
  trigger in 325f and settled in 506f, preserving 19 energy and two Supers.
  The second VOD's room RTA is 228f.
- **Leg 42, Caterpillar → Alpha.** The searched descent fires one Super at
  the green door and settles in 435f. The second VOD's room RTA is 177f.
- **Leg 43, Alpha → Caterpillar.** The route collects the five Power Bombs
  and returns through the east door in 980f, including the 399f item message
  and the door transition. The Caterpillar leave is `(39, 1931)` with 19
  energy, five Missiles, one Super and five Power Bombs. The second VOD's
  room RTA is 641f.

### Caterpillar return climb (leg 44, build row 45)

The two-leg wall-kick search opened the shot blocks with Charge Beam and
reached the elevator pad in 636f from the Alpha leave. It boarded three
frames later and settled in Red Brinstar Elevator at `(128, 294)` in
1,250f. The leave retained 19 energy and all five Power Bombs. The second
VOD's room RTA is 968f.

### Elevator to Kihunter (leg 45, build row 46)

`alpha_pb_escape:play_elevator_to_kihunter_bombed`, the skill the V11 mainline
runs on its row 133, crosses in **390f** from the settled elevator leave to the
settled Kihunter room, with no damage. The elevator leave has the beam
selected and the VOD window has no Select presses, so the skill selects Power
Bombs itself. It jumps as the ride hands back control, morphs and lays the
Power Bomb in mid-air, and the live beam search climbs into the yellow ceiling
door as the blast opens it (first goal hit at 129f). The Kihunter leave is
`(373, 698)` with 19 energy, five Missiles, one Super and **four** Power
Bombs, with Power Bombs left selected. The second VOD's room RTA is 283f; the
build figure also counts the ride and the settle.

An offset sweep of the decoded window found no success (`elevator_exit_seed.log`,
start offsets -140 to -110f), so the profile uses the live search. Tested on
this one entry only; other entry offsets have not been tried.

### Kihunter to Moat (leg 46, build row 47)

`alpha_pb_escape:play_prkd_kihunter_to_moat` reused the V11 shaft climb to
break the shot blocks and reach the corridor in 263f. It laid one Power Bomb
within range of the yellow door, searched the rightward jump past the
Kihunter, and held dash through the hatch. The leg took **637f** from settled
entry to settled leave. The second VOD's room RTA is 444f. The Moat leave
is `(39.1875, 139)` with 3.4375 px/f of rightward speed, 19 energy, five
Missiles, one Super and three Power Bombs.

### Moat Missile and continuous wall jump (leg 47, build row 48)

`moat:play_prkd_moat_to_west_ocean` follows the inputs at 9:22–9:32 in the
second VOD. From the Moat leave, hold Right+Dash for **7f**, then add Jump
at `(62.1875, 153)` with 3.875 px/f of rightward speed. Samus collects the
Missile while descending in spin. The item box freezes her at
`(237.8125, 136)` and resumes with the same forward carry. Once control returns,
hold Right for **3f** and press Right+Jump without turning. The kick was
accepted at `(248, 154)` with 2.5625 px/f. At **4f** of coast it also reached
the east bank. The kicks tested at 0–2f and 5–8f missed.

The skill searches both press frames before playing them. It cleared when
called 0–7 dash frames after the natural room settle. At +8f Samus was past
the takeoff and the search returned without playing a jump. On the banked
entry, the blue door triggered at **587f**, including the **400f** item box.
The second VOD's room RTA is 572f. The leg settled in West Ocean at
`(39, 1163)` in **848f**. It retained 19 energy, ten of 15 Missiles, one
Super and three Power Bombs, with the beam selected.

Next on the tape is leg 48, West Ocean → Wrecked Ship Entrance. Probes already
clear legs 48–52 from this leave (survey below), but their executors are not in
the package yet, so no rule binds them.

### Coverage survey (2026-12-02)

`scripts/tools/prkd_coverage.py` reads the per-leg results the three coverage
probes left in `recordings/speed_benchmarks/prkd_v1/{norfair,gravity,late}_coverage/`
and writes [`prkd_coverage.json`](prkd_coverage.json), one row per leg. It never
starts the emulator. Progress counts from power-on (package `AGENTS.md`), so
only the 48 banked legs are progress; the covered legs are candidates.

| Legs of 202 | Count |
|---|---:|
| On the power-on tape, rows 1–48, audited twice | 48 |
| Covered by a probe from a pin or an earlier leave | 150 |
| – entry kit equals the plan | 73 |
| – only max energy and ammo differ (V10 pins: 5 E-tanks, 25 M) | 65 |
| – item or beam masks differ | 12 |
| Open: 102, 109, 110, 152 | 4 |

The load check of 2026-12-02 put every one of the 193 result files' leave
states into the room and energy its result records.

What the 150 do not show:

- **Few are chained.** 79 start from the previous leg's leave; 70 runs start
  from a pin. The longest run is legs 72–80, and only legs 48–52 hang off the
  banked West Ocean leave. Of the 67 pin starts that follow a covered leg, 16
  match that leave in energy and ammo and 34 start richer in at least one
  (leg 53 starts with +142 energy, +9 M, +1 S, +5 PB over leg 52's leave).
  Rerun those from the real leave when the tape reaches them.
- **The code is off the tape path.** About 110 results come from functions
  defined in the probe scripts (`gravity_coverage/prkd_gravity.py`, 1,217
  lines; `late_coverage/probe.py`, 1,095; `norfair_coverage/traversal.py`, 376),
  about 20 replay decoded VOD inputs, and about 20 call package skills. All of
  `recordings/` is gitignored. Only the Ridley, Draygon and Mother Brain
  fights live in `combat/prkd_*.py`, and `prkd_v1.json` binds rules through
  row 48.
- **Open legs.** 102: `double_to_wave_prkd` ran past the missile pack
  (`gravity_coverage/un_speed_94_103.log`). 109: two attempts in
  `traversal.py`, none pass. 110: no attempt. 152: `fishtank_up_beam` timed
  out (`late_coverage/p_fish152.log`).
- **Pace.** The banked 48 legs end at 52,404f (14:32); the second VOD is at
  9:26 at the same point. The covered legs total 122,455f against the VOD's
  110,722f over the same legs, but on pins with the wrong kit, so read that as
  rough.

Next: bind legs 48–52 (exact kit, chained from the bank) by moving their
executors into the package, then run the full power-on build.

### Reference HUD & ammo budget (`dbDYK6db_uo`, 60fps)

Frame-by-frame HUD extraction across all 202 legs of the second VOD lives in
`refs/yt_reference/dbDYK6db_uo/inputs/hud_60fps.npz`,
`dataset/room_hud_metrics.{json,csv}`, `dataset/hud_events.json`,
`dataset/prkd_v1_vs_vod_hud.json`, and the enriched `dataset/per_leg/*.npz`
files (exact conservation across all 202 legs: 140 M, 61 S, 32 PB spent/gained).

- **Entering West Ocean (leg 48):** ShinyZeni arrives with **121 HP, 14/15 M,
  4/5 S, 2/5 PB** vs `prkd_v1_west_ocean_clean`'s **19 HP, 10/15 M, 1/5 S,
  3/5 PB**. Both spent the same 4 Supers on mandatory green doors (legs 35, 37,
  39, 42); ShinyZeni gained +2 S in Noob Bridge (leg 39) and +1 S in
  Caterpillar return (leg 44, where he spent 1 PB + 1 M while `prkd_v1` kept
  the PB). The −102 HP gap comes from Green Pirates Shaft (−60), Early Supers
  (−30), Dachora (−25), Big Pink (−15), and Green Hill Zone (−50); `prkd_v1`
  took 0 damage across legs 40–47 (vs ShinyZeni's −68).
- **West Ocean → Phantoon ammo requirement (legs 48–52):** Leg 48 (West Ocean)
  spends **1 mandatory Super** on the green Wrecked Ship Entrance door
  (`rel=480f`), dropping `prkd_v1` to **0 Supers**. Leg 50 (WS Main Shaft)
  opens the red Basement door (`1 S` in VOD, or **5 M** at 0 S) and leg 51
  (Basement) opens Phantoon's Gadora eye door (`1 S` in VOD, or **3 M** at
  0 S). Without a Super drop before Basement, `prkd_v1` reaches Phantoon with
  **19 HP, 2 M, 0 S, 3 PB** (vs VOD's **121 HP, 13 M, 1 S, 2 PB**; VOD spends
  30 M + 1 S and farms +26 M, +4 S, +1 PB, +118 HP inside Phantoon to exit at
  **199 HP, 9 M, 4 S, 3 PB**, needed for Bowling Alley's −120 HP spike run).

---

## Why PRKD as a leg-level skill target

**Boss order:** **Phantoon → Ridley → Kraid → Draygon → Mother Brain** (`P → R → K → D`).

Extracted and 100% graph-verified (`full_room_graph.json`, **0** adjacency mismatches) from ShinyZeni's **40:22.01** Any% World Record (`https://www.youtube.com/watch?v=NmMx9s-77Qo`, 2025-01-31):

| Metric | PRKD (`prkd_route.json`) | KPDR (`v10_mainline.json`) |
|---|---:|---:|
| Total room legs | **202** (201 transitions + Ship) | 221 rooms |
| Unique rooms visited | **128** | ~150+ |
| Rooms shared with KPDR | **124 / 128 (96.9%)** | — |
| PRKD-only rooms | **4** (`0xCDA8`, `0xAE07`, `0xAE32`, `0xD104`) | — |
| Final `items_mask` (`$09A4`) | `0x3125` (Morph, Bombs, Gravity, Hi-Jump, Speed, Varia) | `0x332D` (+Space Jump, +Screw Attack) |
| Final `beams_mask` (`$09A8`) | `0x1007` (Charge, Spazer, Ice, Wave) | `0x100B` (Charge, Ice, Wave, Plasma) |
| Final capacity | **3 E-Tanks** (399 HP), **20 M**, **10 S**, **5 PB** | 4 E-Tanks (499 HP), 25 M, 10 S, 5 PB |
| Skipped major items | **Plasma, Space Jump, Screw Attack**, Grapple, Spring Ball, X-Ray, Reserves | Grapple, Spring Ball, X-Ray, Spazer |
| Skipped bosses | **Spore Spawn, Crocomire, Golden Torizo** | Spore Spawn, Crocomire |

**Key route mechanics observed in the VOD:**
- **Gravity before Norfair (12:59):** In vanilla Super Metroid, Gravity Suit prevents both superheated room damage and lava damage. Getting Gravity first eliminates the need for Varia before Norfair/Ridley.
- **Spazer instead of Plasma:** Skipping Plasma Beam saves the entire east-Maridia Plasma loop; Charge+Spazer+Ice+Wave supplies endgame DPS for Ridley, Metal Pirates, Botwoon, and Mother Brain.
- **Lower Norfair GT / Screw Attack Skip:** Enters `Fast Pillars Setup Room` (`0xB3A5`) directly east from `Main Hall` (`0xB236`), skipping Acid Statue, Golden Torizo, and Screw Attack.
- **Varia after Kraid ("Rainbow Shield", 26:43):** Grabbed strictly so Mother Brain's Rainbow Beam deals 300 instead of 600, letting 3 E-Tanks (399 HP) survive without a Reserve Tank.
- **Draygon without Space Jump (30:10):** Shinespark / Blue Suit kill and immediate wall-jump/spark exit, skipping Space Jump Room and exiting Maridia westbound via `Botwoon → Mt. Everest → Red Fish Room → Caterpillar`.
- **Mother Brain Zeb Skip:** Clips past the Zebetites without spending ammo, then clears MB1/MB2 with Wave+Ice+Spazer+Charge.

---

## Split overview (10 LiveSplit segments)

| Split | LiveSplit | RTA | Legs | Key pickups / Boss | Core PRKD delta vs KPDR |
|---|---|---:|---:|---|---|
| `s01_bombs` | `its too hard` | 4:37 | 0–26 | Morph, 5M, Bombs · **Bomb Torizo** | Identical path to KPDR V6/V11 opening |
| `s02_alpha_pb` | `Alpha PB` | 8:24 | 27–43 | E-Tank #1, Early Supers (5S), 5M, Charge, Alpha PB (5PB) | Climbs Red Tower UP immediately (**no HJ / Speed / Varia**) |
| `s03_gravity` | `Purple Suit!` | 12:59 | 44–62 | Moat 5M, WS West 5S, **Gravity Suit** · **Phantoon** | **CWJ Moat**, no-Speed West Ocean, low-kit Phantoon, WS West Super |
| `s04_wave` | `E Z Segment` | 18:52 | 63–103 | Spazer, E-Tank #2, Hi-Jump, Ice, Speed, 5M, Wave | Gravity blocks heat; picks up Spazer + Ice before Speed/Wave |
| `s05_ridley` | `Myah!` | 23:15 | 104–120 | *(none)* · **Ridley** (skips Ridley E-Tank) | Single Chamber → Spiky Platforms → Volcano; **GT Skip**; **no SJ/Screw/Plasma** |
| `s06_kraid_varia` | `Rainbow Shield` | 26:43 | 121–142 | **Varia Suit** · **Kraid** | No-SJ LN escape; enters Kraid with full midgame kit |
| `s07_draygon` | `Bubba Gump` | 30:10 | 143–162 | E-Tank #3 (Botwoon) · **Botwoon**, **Draygon** | Skips Space Jump Room; **Blue Suit / shinespark + wall-jump exit** |
| `s08_g4` | `Tiny Details` | 32:28 | 163–182 | *(none)* | Westbound Maridia exit via `Red Fish Room → Caterpillar`; skips Gunship refill |
| `s09_big_boy` | `32x32` | 35:28 | 183–190 | *(none)* | Identical to KPDR Tourian entry + Metroids 1–4 + Big Boy |
| `s10_ship` | `Oats` | 40:22.01 | 191–201 | *(none)* · **Mother Brain** | **Zeb Skip** + 3-ETank/no-Plasma MB + Escape Climb spark |

---

## Leg reuse breakdown (202 legs)

| Reuse class | Legs | Meaning |
|---|---:|---|
| `direct_reuse` | **68** | Exact `(from_room, to_room)` exists in KPDR `v10/v11` with compatible loadout |
| `multi_room_decomposed` | **63** | Already cleared in KPDR inside bundled multi-room skills or baseline tape; decompose into 1-room leg skills per ADR 0010 |
| `loadout_adapted` | **53** | Same `(from_room, to_room)` as KPDR, different loadout (leaner in P/R/D/MB, richer in K) |
| `prkd_new_crossing` | **18** | 4 PRKD-only rooms + `Main Hall → Fast Pillars` GT Skip + 9 westbound Maridia exit legs |

### The 4 PRKD-only rooms
1. `0xCDA8` **Wrecked Ship West Super Room** (leg 55) — +5 Supers (total 10S for Ridley/Kraid/Draygon).
2. `0xAE07` **Spiky Platforms Tunnel** (leg 106) — direct shortcut from Single Chamber toward Kronic Boost.
3. `0xAE32` **Volcano Room** (leg 107) — links Spiky Platforms Tunnel to Kronic Boost.
4. `0xD104` **Red Fish Room** (leg 172) — Maridia westbound exit (`Mt. Everest → Red Fish → Caterpillar`).

---

## Skill isolation & KPDR reuse matrix

Every leg in [`prkd_route.json`](prkd_route.json) tags its required atomic skills (`skill_catalog`: **34** total, **19 green**, **12 partial**, **3 missing**).

### Priority 1 — High KPDR backport value (build once, upgrades both PRKD and KPDR `v10_mainline`)

| Skill / Tech | Status | PRKD legs | Direct KPDR `v10_mainline` payoff |
|---|---|---:|---|
| `canZebSkip` | **missing** | 1 (leg 194 MB) | Cuts 20–40s and Zebetite ammo cost on KPDR `r331` |
| `boss.draygon_shinespark_bluesuit` | **partial** | 1 (leg 162) | Directly fixes V10's #1 loss (`draygon_r210`, −8,322f / −2:18.7) |
| `boss.ridley_no_plasma` | **partial** | 1 (leg 120) | Faster Ridley lookahead fixes V10's #2 loss (`v10_ridley_r271`, −2,135f) |
| `boss.phantoon_prkd_fast` | **partial** | 1 (leg 52) | Faster 1–2 round Phantoon cuts KPDR `r140` |
| `combat.kihunter_dodge` | **partial** | 2 (legs 46, 127) | Replaces the **last static override** (`waver_climb_r134`) in `v10_mainline.json` |
| `canMockball` | **partial** | 2 (legs 34, 83) | Reusable builder for Early Supers & Ice Gate on KPDR |
| `canBombHorizontally` / `canCarefulJump` | **partial** | 9 / 119 | Replaces KPDR bomb-jump / climb losses (plan items `r79`, `r85`, `r88`, `r127`) |
| `boss.mother_brain_no_plasma` | **partial** | 1 (leg 194) | Tighter MB1/MB2 search speeds up KPDR `r331` |

### Priority 2 — PRKD-enabling skills (also serve Map Rando & leaner-loadout KPDR)

| Skill / Tech | Status | PRKD legs | Rooms / Notes |
|---|---|---:|---|
| `canCWJ` | **partial** | 1 (leg 47) | Verified for the PRKD Moat Missile setup in `play_prkd_moat_to_west_ocean` |
| `canBlueSuit` | **missing** | 1 (leg 162) | `Draygon's Room` exit without Space Jump (also faster than SJ climb on KPDR) |
| `combat.ninja_pirate_dodge` | **missing** | 1 (leg 114) | `Worst Room in the Game` (`0xB4AD → 0xB4E5`) without Screw Attack / Space Jump |
| `combat.metal_pirates_no_plasma` | **partial** | 1 (leg 118) | `Metal Pirates Room` (`0xB62B → 0xB482`) on Charge+Wave+Ice+Spazer / Supers |

### Already `green` and directly reusable across PRKD (19 skills)
- **Movement (`routes/skills/`):** `canDash`, `canDoorCarry`, `canMidAirMorph`, `canWallJump`, `canPreciseWallJump`, `canConsecutiveWallJump`, `canShinespark`, `canHorizontalShinespark`, `canShinechargeMovement`, `canMidairShinespark`, `canShortCharge`.
- **Combat & bosses (`SKILL_REGISTRY`):** `boss.ceres_ridley_wait_damage`, `boss.bomb_torizo`, `boss.kraid_quick_kill`, `boss.botwoon_fast`, `boss.mb3_hyper_closeout`, `combat.attic_clear`, `combat.baby_kraid_clear`, `combat.metroid_ice_missile`.
