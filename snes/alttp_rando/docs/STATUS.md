# ALTTP rando status

Verified facts only. A save-state pin is not a power-on clear; continuous claims
require independent `verify_poweron.py` replay (`0L / 0W / 0D`).

## Program gate

| Field | Value |
|-------|-------|
| Current maturity | M2 (Multi-Seed Clean Power-On Exploration on Real Shuffled ROMs) |
| Best verified result | 5/5 real shuffled Open-mode ALTTPR seeds: **35 checks (mean 7.00/seed)**, **10 shuffled items**, **5/5 `verify_poweron=OK` (`0L/0W/0D`)** |
| Last verification | 2026-12-22 |
| Runtime class | Bronze (`--live`, zero restores/writes; 60 Hz pacing gate open) |
| Intervention class | Clean (`0` state loads, `0` RAM writes, `0` opposing D-pad frames) |

## Verified real-seed corpus (`roms/alttp_rando/manifest.json`)

Base ROM: `roms/zelda3_jp.sfc` (JP 1.0, 1,048,576 B, xxh32 `0x8AC8FD15`, SHA-1
`e7e852f0159ce612e3911164878a9b08b3cb9060`). Patched via `pyz3r` +
`python-bps-continued` (`scripts/fetch_seeds.py`, cached base BPS
`79bbb4ad512838ab01fc06b7971f656c.bps`, offline `--repatch` reproduces exact
SHA-256 on 5/5 ROMs).

Settings: `world_state=open`, `goal=ganon`, `glitches=none`,
`weapons=randomized`, `spoilers=on` (216 locations, 10 dungeon prizes, 2
medallions, 12–19 playthrough spheres).

Power-on boot (`boot_alttpr_poweron`, input-only `0L/0W/0D`): **5/5 seeds**
reach controllable frame in Link's House (`mode=0x07`, `room=0x0104`,
`xy=(2424,8568)`, `sram_progress=0x02`) in **654 frames**.

## Verified 5-seed live benchmarks (2026-12-22)

### Live blind exploration (`--seeds 1-5 --steps 12 --parallel 5 --live --verify-poweron`)

Totals: **5/5 ok**, **35 checks (mean 7.00)**, **10 items (mean 2.00)**,
**pass_rate=70.0% (42/60)**, **99,242 frames**, **37.8s wall**, **5/5
`verify_poweron=OK` (`0L/0W/0D`)**:

| Seed | Hash | Steps ok | Checks | Shuffled items gained | Frames | `verify_poweron` |
|------|------|---------:|-------:|-----------------------|-------:|------------------|
| `seed_1` | `lMn45jJLyP` | 9/12 | 7 | `sword`, `bombs` | 16,099 | PASS (`0/0/0`) |
| `seed_2` | `JMaBenYNv0` | 8/12 | 7 | `moon_pearl`, `mirror` | 18,268 | PASS (`0/0/0`) |
| `seed_3` | `LyVe6nqYvb` | 10/12 | 7 | `bombs`, `hammer` | 20,972 | PASS (`0/0/0`) |
| `seed_4` | `gvdpe79Jvk` | 7/12 | 7 | `sword`, `net` | 24,839 | PASS (`0/0/0`) |
| `seed_5` | `2v7g6XN0vq` | 8/12 | 7 | `sword`, `lamp` | 19,064 | PASS (`0/0/0`) |

### Live spoiler-guided (`--seeds 1-5 --steps 12 --parallel 5 --live --spoiler-dir roms/alttp_rando --verify-poweron`)

Totals: **5/5 ok**, **6 checks (mean 1.20)**, **2 items**, **pass_rate=40.0%**,
**44,010 frames**, **16.1s wall**, **5/5 `verify_poweron=OK` (`0L/0W/0D`)**.
Spoiler-guided runs currently stall earlier than blind runs because Sphere 1
targets `Secret Passage`, `Floodgate Chest`, and `Sunken Treasure` whose
execution skills need hardening.

## Test & tooling verification

- `alttp_rando.audit` verified on banked `.npz` tapes with `--spoiler`;
  `alttp_rando.bench --compare` verified between blind and spoiler snapshots.
- Offline suite (`QT_QPA_PLATFORM=offscreen uv run pytest snes/alttp_rando/tests -q`):
  **64 passed, 4 deselected** (0.42s); ROM suite (`-m rom`): **4 passed** (9.58s);
  `compileall` clean; `0` files modified in `snes/alttp/`.
- Legacy vanilla JP `FirstPlay -> house_to_uncle` remains verified and green,
  superseded for shuffled-seed work by the real 5-seed corpus above.
- Dungeons, Dark World, Ganon clears, and 1x 60 Hz `--pace-60hz` compliance are
  not yet verified.
