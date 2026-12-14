# Status — Super Mario Bros. 3 (NES)

## Program gate

| Field | Value |
|-------|-------|
| Current maturity | **M8** (`verified_capture`, Clean power-on full-game clear + full credits MP4) |
| Best verified result | Cold power-on (`retro.State.NONE`) → Double-Whistle Warp Any% → Bowser defeat → Princess Toadstool rescue → Full Credits (**THE END**), **0 deaths**, **0 state loads**, **0 RAM writes** (`lives: 4 → 5`) |
| Frame count / duration | **62,224 frames** (`17m 17.07s` at 60 FPS, including full Peach cutscene & World 1–8 credits) |
| Tape SHA-256 | `69ef168acacea652427fc442e65f0a811dad5288159c34d1dc4240738b08f02a` |
| Determinism | Verified bit-for-bit identical across 2 independent cold power-on replays (`ram_match=True`, `obs_match=True`, final screen SHA-256 `7f203e1de7acd83c`, final RAM SHA-256 `562db360074a28d3`) |
| Last verification | 2026-12-13 |
| Runtime class | Bronze |
| Intervention class | Clean |

## Artifacts

| Field | Path |
|-------|------|
| Integration | `SuperMarioBros3-Nes` |
| ROM | `roms/Nintendo/NES/Super Mario Bros. 3.zip` (symlinked at `nes/smb3/roms/Super Mario Bros. 3.nes`) |
| Finish video (MP4 + audio) | [smb3_warp_anypct_clean.mp4](../recordings/smb3_warp_anypct_clean.mp4) (`59.34 MiB`, 60 FPS, 2x scale, NES audio) |
| Manifest (JSON) | [smb3_warp_anypct_clean.json](../recordings/smb3_warp_anypct_clean.json) |
| Controller tape (NPZ) | [smb3_warp_anypct_clean.npz](../recordings/smb3_warp_anypct_clean.npz) |
| Final screenshot | [smb3_the_end.png](../recordings/smb3_the_end.png) ("THE END") |
| Reproducer / verifier | `QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGLET_HEADLESS=1 uv run python -m smb3.route.verify_and_record` |

## Verified Route Segments (Cold Power-On Stitched Tape)

1. `00_boot_to_after_1_2` — Cold power-on → title → World 1 map → **1-1** clear → **1-2** clear
2. `01_enter_1_3` — World 1 map → enter **1-3**
3. `02_1_3_whistle1` — **1-3** white-block behind-scenery → hidden Toad House → **Warp Whistle #1** (`0x0C`)
4. `03_leaf_and_enter_1_fort` — World 1 Toad House (**Super Leaf `0x03`**) → equip Leaf → enter **1-Fortress** as Raccoon Mario
5. `04_1_fort_whistle2` — **1-Fortress** runway takeoff → fly up shaft into ceiling corridor → hidden door → **Warp Whistle #2** (`0x0C`)
6. `05_warp_to_world8` — Double-Whistle Warp (`World 1 → World 9 Warp Zone → World 8 Dark Land`)
7. `06_w8_tank1` — **World 8 Tank 1** (autoscroller + Boomerang Bro + Starman chest)
8. `07_w8_battleship` — **World 8 Battleship** (swim under final ship + stern water-exit jump + Boom Boom)
9. `08_w8_airship` — Pipe tunnel to Screen 2 → RNG-skip all 3 Hand Traps (0/3) → **World 8 Airship** + Boom Boom
10. `09_w8_1` — Pipe tunnel to Dark Spotlight Map → **World 8-1** clear (+1UP → 5 lives)
11. `10_w8_2` — **World 8-2** (quicksand pit blue coin room shortcut past Angry Sun → goal card)
12. `11_w8_fortress` — **World 8 Fortress** (Mushroom pickup → smash brick cage → Door `(848, 336)` → Grey/Blue switchbacks → Silver P-Switch → hidden Boss Door → Boom Boom)
13. `12_w8_tank2` — Pipe tunnel to World 8 Screen 4 → **World 8 Super Tank (Tank 2)** + Boom Boom
14. `13_bowser_castle_and_credits` — **Bowser's Castle** (rising Donut Lift → middle path → left-sliding Thwomp leap → Donut Lift chute → 4 lava islands → **Bowser** 3-row brick pit defeat → Green Door → **Princess Toadstool** rescue → full World 1–8 credits → **THE END**)
