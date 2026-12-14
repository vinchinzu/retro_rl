# Status — Toys: Let the Toy Wars Begin! (SNES)

## Program gate

| Field | Value |
|-------|-------|
| Current maturity | M5 |
| Best verified result | Clean chained cold-boot -> Level 1 Camera 1 full clear (`cams_destroyed: 0 -> 1`, `cam_status[0]: 0 -> 3`, all 5 outer guards + 3 inner tanks + water-spray minigame, `lives=5`) |
| Last verification | 2026-12-14 |
| Runtime class | Bronze |
| Intervention class | Clean |

| Field | Value |
|-------|-------|
| Status | **chained segments verified (M5)** |
| Integration | `Toys-Snes` |
| ROM zip | `Toys - Let the Toy Wars Begin!.zip` |
| ROM SHA-256 | `7c2fa7744f27b5679ef9831648577e7541cb77c5e9b8b4e8d29dcf51cd1beb87` |

## Done

- 0-CPU upfront research dossier ([dossier.md](dossier.md)) and verified WRAM map ([ram_map.md](ram_map.md))
- Custom `Toys-Snes` integration (`data.json`, `metadata.json`, `scenario.json`) and `scripts/setup_rom.py`
- M1 cold power-on boot (`menus.py`, `scripts/boot_probe.py`, 1,410 frames) saving controllable `Stage1.state` (`boot_stage1.png`)
- M2 WRAM instrumentation (`ram.py`): player kinematics, lives/power, live toy inventory (`0x186E`/`0x1870`), 20-slot SoA entity pool (`0x1110`/`0x1138`/`0x14A8`/`0x14D0`/`0x15EC`/`0x026B`), per-camera defender & status tables (`0x19A9..0x19EB`), exact WRAM walkability grid (`extract_solid_grid_16`), active camera electric-floor hazard mask (`build_camera_hazard_grid_16`), and full Security Camera water-spray minigame WRAM (`0x0295`, `0x1AED`, `0x1AEF`, `0x1AF7`, `0x1B07`, `0x1B0B`, `0x1B17`, `0x1B29`, `read_minigame_snapshot`)
- M3–M5 Clean chained reactive playthrough pipeline (`policy.py`, `scripts/run_segment.py`) via `retro_harness.segments` (`SegmentStore`, `run_policy`):
  - `00_boot` (1,410 frames): cold power-on -> settled unpaused Level 1 `(120, 910)`, `lives=5, power=5, def=51`
  - `01_cam1_approach` (1,351 frames): WRAM tilemap A* + perpendicular bomb sidestep -> Camera 1 lower perimeter `(1936, 331)`, `lives=5, power=5` (no damage)
  - `02_cam1_lower_guards` (3,531 frames): lead-aimed Peanut Gun combat clearing all 3 lower-corridor Jeeps (`cam_defenders[0]: 8 -> 5`, `lives=5, power=5`, no damage)
  - `03_cam1_upper_nav` (144 frames): WRAM A* wrap around glass wall -> safe upper bay vantage `(1862, 171)`, `lives=5, power=5`
  - `04_cam1_upper_guards` (1,785 frames): `BaySniperPolicy` clears both upper-bay Jeeps outside the electrified perimeter (`cam_defenders[0]: 5 -> 3`, `cam_status[0]: 0 -> 1`, waking inner tanks)
  - `05_cam1_tanks` (1,689 frames): `TankKitePolicy` exploits verified ROM `$80:A9EA` 120 px tank cannon max range vs 121..144 px peanut intercept blindspot to destroy all 3 green tanks (`cam_defenders[0]: 3 -> 0`, `cam_status[0]: 1 -> 2`, zero damage)
  - `06_cam1_minigame` (870 frames): `WaterSprayPolicy` walks into Camera 1 pole, sprays elephant eyes (`0x1B07`/`0x1B0B`) to pop open the iris (`0x1B29: 3 -> 0`), drains `CAMERA` HP (`48 -> 0`) with zero damage, and settles back in Level 1 (`cams_destroyed: 0 -> 1`, `cam_status[0]: 2 -> 3`, `defenders_left: 51 -> 43`, `lives=5`)
  - Verified bit-for-bit from cold `retro.State.NONE` (`10,780` frames, zero RAM writes, zero state loads)
- Headless unit test suite (`snes/toys/tests/test_toys.py`)

## Not done

- Clear Cameras 2–6 of Level 1 (`cams_destroyed == 6`) and exit through the far-right factory door to Level 2 (M6)
- Levels 2–4 (Cafeteria, Warehouse, Manhattan Model aerial flight) and full-game M7/M8 continuous clear

## Next

Heal at the newly spawned Camera 1 gift boxes (`88:EE64`), generalize `BaySniperPolicy`/`TankKitePolicy`/`WaterSprayPolicy` for Cameras 2–6 (including bottom-wall cameras `y = 1384`), and chain a Clean Level 1 full clear to the exit door (`0x19A9 == 6`).
