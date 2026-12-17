# Status — Toys: Let the Toy Wars Begin! (SNES)

The [four-level TAS](plan.md#verified-warehouse-split) cleared all 16
cameras and reached the settled Zevo shutdown screen in **68,656 frames
(19:04.27 from power-on)** on two independent Clean replays, under the
23:00 target. Run `uv run python snes/toys/scripts/verify_factory.py --full`.

## Program gate

| Field | Value |
|-------|-------|
| Current maturity | M8 |
| Best verified result | Clean cold power-on to ending, 68,656 frames, score 49,800, six lives, five power, map `80:D344`, flag 14 |
| Last verification | 2026-12-17 |
| Runtime class | Bronze |
| Intervention class | Clean |

| Field | Value |
|-------|-------|
| Status | **Full-game Clean cold-boot clear & audiovisual capture verified (M8)** |
| Integration | `Toys-Snes` |
| ROM zip | `Toys - Let the Toy Wars Begin!.zip` |
| ROM SHA-256 | `7c2fa7744f27b5679ef9831648577e7541cb77c5e9b8b4e8d29dcf51cd1beb87` |
| Best manifest | [TAS manifest](../recordings/tas/toys_full.json) |
| Best video | [Full replay](../recordings/tas/toys_full.mp4) runs 19:04.27 at 60 fps, with a 20% strategy sidebar and [input and WRAM evidence](../recordings/tas/toys_replay.zip) |
| Final WRAM SHA-256 | `ebf1dd88fa634ccc2d6db9fe3a399474833a80bb4b1345afce687882540ca121` |

## Original route and tooling

- 0-CPU upfront research dossier ([dossier.md](dossier.md)) and verified WRAM/ROM map ([ram_map.md](ram_map.md)) covering Levels 1–4 and the ending screen
- Custom `Toys-Snes` integration (`data.json`, `metadata.json`, `scenario.json`), `scripts/setup_rom.py`, `Stage1.state` (Level 1), `Stage2.state` (Level 2: The Cafeteria), `Stage3.state` (Level 3: The Warehouse), and `Stage4.state` (Level 4: The Manhattan Model)
- M1 cold power-on boot (`menus.py`, `scripts/boot_probe.py`, 1,410 frames) saving controllable `Stage1.state` (`boot_stage1.png`)
- M2 WRAM instrumentation (`ram.py`, `level3.py`, `flight.py`): player kinematics, lives/power, live toy inventory (`0x186E`/`0x1870`), 20-slot SoA entity pool (`0x1110`..`0x15EC`, paired shadow slot `0x1520`, phantom-tank filter `Entity.is_phantom_tank`), per-camera defender & status tables (`0x19A9..0x19EB`), exact WRAM walkability grid (`extract_solid_grid_16` respecting `$1905`/`$1907`), Level 1–3 electric-floor + tank-fire hazard masks (`build_camera_hazard_grid_16`, `make_l3_hazard_grid`), Security Camera water-spray minigame WRAM (`0x0295`, `0x1AED..0x1B29`), and Level 4 skyline + airplane battery/completion WRAM (`extract_l4_skyline`, `read_flight_snapshot`, `$188E`/`$1AB7`/`$1AA9`)
- M3–M8 Clean chained cold-boot **Full Game Clear -> Ending** (`policy.py`, `level3.py`, `flight.py`, `scripts/run_segment.py --verify-full`) via `retro_harness.segments` (`SegmentStore`, `run_policy`):
  - **Level 1: The Toy Factory** (`00_boot`..`37_level1_exit`, 39 segments, `85,543f`): destroys all 6 Security Cameras + clears exit door `$84:ED86` into Level 2 (`mp=9D:C472`, `power=5`, `lives=1`)
  - **Level 2: The Cafeteria** (`38_l2_c0_approach`..`54_l2_exit`, 48 segments, `+52,628f` -> `138,171f`): destroys all 4 Security Cameras (stationary + moving elephant minigames), collects all 3 `1-UP`s, and clears exit door `$83:A2E5` into Level 3 (`mp=82:DC19`, `power=5`, `lives=2`)
  - **Level 3: The Warehouse** (`55a_l3_c0_left`..`61e_l3_exit`, 89 segments, `+84,409f` -> `222,580f`, verified via `--verify-level3`): clears all 6 Security Cameras (`[12, 13, 8, 10, 13, 19]` = 75 defenders including L3 Gunners `88:CBA1`, Turrets `88:E2E4`, Balloons `88:E5CA`, Walking Bombs `88:DE03`, Purple Mini-Tanks `88:E8E8`, Pogos, Helicopters, Jeeps, and inner tanks) using `TargetedKitePolicy`, Clean pre-Cam-5 refill at `R5=(2048,1536)`, collects Warehouse `1-UP`s, and exits via `$8F:B3A1` unpaused into Level 4 (`Stage4.state`, `mp=83:A8BE`, `lives=6`, `power=5`, `fuel=16`)
  - **Level 4: The Manhattan Model -> Command Center Shutdown & Ending** (`62a_l4_leg1`..`62i_l4_finish` + `63_ending`, 10 segments, `+20,005f` -> `242,585f`): `ManhattanFlightPolicy` flies the full 112-screen (`28,672 px`) Manhattan skyline, recharging inside `81:A31F` Red Coils (`y ∈ [170, 176]`) and evading `81:A470` green helicopters to reach the General Zevo Command Center (`x = 28,624`), triggering Leslie's victory cutscene (`$1AA9=2`) and the Zevo Command Center DOS terminal shutdown (`mp=80:D344`, `$1AA9=14`, `"COMPUTER SURRENDERS! EXITING TO DOS... FINAL SCORE: 172400"`, `lives=1`, `power=3`)
  - **Independent Cold-Boot Verification & Capture (M8):** Verified twice independently from cold `retro.State.NONE` (zero RAM writes, zero state loads): once via `uv run python snes/toys/scripts/run_segment.py --verify-full` (`chained_verify.png`) and once during full audiovisual H.264/AAC MP4 capture (`toys_full_clean_power_on.mp4` + `toys_full_clean_power_on.npy` + `toys_full_clean_power_on.json`)
- Headless ROM-free unit test suite (`snes/toys/tests/test_toys.py`, 17 tests)

## Not done

- None for M8 full-game Clean completion. Optional post-M8 optimizations are listed in [plan.md](plan.md).

## Next

Try to avoid the two remaining hits in the [10,641-frame flight](plan.md#verified-manhattan-model-and-ending) while keeping its zero deaths.
