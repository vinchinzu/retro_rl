# Status — DuckTales (NES)

## Program gate

| Field | Value |
|-------|-------|
| Current maturity | M7 |
| Best verified result | Continuous Clean cold power-on clear: all 5 Legendary Treasures + Dracula Duck + Flintheart Glomgold rope race → Duck Press Newspaper & "End." screen, 42,764 frames (712.73 s), 0 deaths, Easy |
| Last verification | 2026-12-18 |
| Runtime class | Bronze |
| Intervention class | Clean |

| Field | Value |
|-------|-------|
| Status | **continuous dry run verified (M7)** |
| Integration | `DuckTales-Nes` |
| ROM zip | `roms/Nintendo/NES/Duck Tales.zip` |
| Ready frame (probe) | ~298 |
| Tape | [ducktales_full_clean_power_on.npz](../recordings/ducktales_full_clean_power_on.npz) |
| Manifest | [ducktales_full_clean_power_on.json](../recordings/ducktales_full_clean_power_on.json) |
| Ending screenshots | [ending_newspaper.png](../recordings/ending_newspaper.png), [ending_credits.png](../recordings/ending_credits.png) |

## Verified continuous power-on segments (2026-12-18)

Easy difficulty, pure 9-button NES controller input (`(42764, 9)` int8), 0 RAM writes, 0 mid-run state loads, bit-exact across `stable-retro` fceumm and `fceumm_fast_libretro.so`.

| Segment | Frames | Cumulative | Milestone |
|---------|-------:|-----------:|-----------|
| `seg00_boot` | 158 | 158 | Cold power-on → EASY → Land Select |
| `seg01_mines_key` | 1,834 | 1,992 | African Mines Key (`f=1,472`) |
| `seg02_transylvania_v2` | 5,301 | 7,293 | Transylvania — Giant Crown (`f=6,248`) |
| `seg03_african_mines_v2` | 4,197 | 11,490 | African Mines — Giant Diamond (`f=10,296`) |
| `seg04_amazon_v2` | 7,599 | 19,089 | Amazon — Scepter of the Incan King (`f=17,912`) |
| `seg05_himalayas_v2` | 5,651 | 24,740 | Himalayas — Lost Crown of Genghis Khan (`f=23,560`) |
| `seg06_moon_v2` | 8,821 | 33,561 | Moon — UFO Key (`f=26,592`), Remote (`f=28,768`), Green Cheese (`f=32,456`) |
| `seg07_finale_v2` | 9,203 | 42,764 | Dracula Duck (`f=36,896`–`37,800`), Glomgold Rope Race, Ending (`f=39,144`) → "End." |

## Checksums & Dual-Core Proof

- `tape_sha256`: `da4acea5decedb21edaa844f4e06f5ee09e4eea28ce42d5378090ed23d92cc72`
- `final_ram_sha256`: `5d8c1f609b5c5d697d080f238f4d8de23bf2a2c71e089281b0f59b65316395a5`
- Dual-core replay: `uv run python -m retro_harness.fastcore.nes replay nes/ducktales/recordings/ducktales_full_clean_power_on.npz` → `OK` (`same on the fast core; manifest agrees`)
- Visual verification: Duck Press Newspaper (`$ 5242000`, all 5 legendary treasures) and final Scrooge portrait with `End.`

## Done

- Directory layout, ROM wiring, and unit tests
- Deterministic cold power-on → full 5-treasure + Dracula Duck + Glomgold race → Ending/"End." clear (`0` deaths, `0` RAM writes, `0` mid-run loads)
- Bit-exact dual-core verification (`stable-retro` fceumm and `fceumm_fast_libretro.so`) and visual ending inspection

## Not done

- M8 full audiovisual MP4 capture (`ducktales_full_clean_power_on.mp4`)

## Next

Run `scripts/replay_full_run.py` (without `--no-video`) to encode the M8 audiovisual MP4 capture.
