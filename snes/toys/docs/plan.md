# Plan — Toys: Let the Toy Wars Begin! (SNES)

## Current bottleneck

- Extending the verified Camera 1 full-clear pipeline (`cams_destroyed == 1`, `lives=5`, 10,780 frames from cold boot) across Cameras 2–6 of Level 1 (including bottom-wall mirrored camera bays at `y = 1384` and health pickup collection between cameras) and exiting through the far-right factory door `(2470, 740)` to Level 2.

## Next acceptance test

- Clean chained cold-boot run clearing all 6 Security Cameras of Level 1 (`cams_destroyed == 6`, `all(s == 3 for s in cam_status)`) and entering Level 2: The Cafeteria (M6).

## Next three milestones

1. **Level 1 full clear (Cameras 2–6 -> Exit Door, M6):** Add post-camera health pickup collection (`88:EE64` gift boxes spawned on `cam_status == 3`), parameterize `BaySniperPolicy` & `TankKitePolicy` for bottom-wall cameras (`cy = 1384`, upward-mirrored electric perimeter), chain Cameras 2–6 + exit door interaction (`$84:ED86`: `$19A9 == 6` + button `$0100`), and capture `Level2.state` (Cafeteria).
2. **Levels 2–3 route graph (Cafeteria & Warehouse):** Reuse `extract_solid_grid_16` + `build_camera_hazard_grid_16` + `DefenderCombatPolicy`/`BaySniperPolicy`/`TankKitePolicy`/`WaterSprayPolicy` across Level 2 (6 cameras) and Level 3 (4 cameras, `$83:A2E7`).
3. **Level 4 (Manhattan Model aerial flight) -> Ending / Credits (M7–M8):** Instrument Level 4 airplane flight WRAM (altitude, recharging coils, Command Center) and verify a Clean cold-reset-to-credits run.

## Deferred ideas

- Collecting higher-damage toys from Carousels (e.g., Wind-Up Duck = 3 dmg/hit, Race Car = 5 dmg/hit, Pie Tin / Tomato / Traffic Cop = instant kill per ROM damage table `$88:B1B0`) to speed up multi-camera clears across Levels 1–3.
- Parallel `SnesFastFactory(skip_dsp=False)` `race_params` sweeps if any Camera 2–6 bay needs faster upper-guard phase tuning.
