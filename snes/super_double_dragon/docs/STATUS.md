# Status — Super Double Dragon


## Program gate

| Field | Value |
|-------|-------|
| Current maturity | M8 |
| Best verified result | Clean power-on full-game clear through Duke defeat, Staff Credits & THE END (277,008 frames) |
| Last verification | 2026-12-13 |
| Runtime class | Bronze |
| Intervention class | Clean |

| Field | Value |
|-------|-------|
| Status | **M8 Verified — Clean power-on full-game clear through credits & THE END** |
| Integration | `SuperDoubleDragon-Snes` |
| ROM | USA ROM installed and bit-exact verified (`fastcore` `skip_dsp=True` == `stable-retro`) |

## Proven

- **Full-game Clean power-on replay (`retro.State.NONE`, 0 state loads, 0 RAM writes, 0 dev heals)** verified in `stable-retro` through all 7 missions, Duke defeat, Staff Credits (`0x07`), and `THE END`:
  - **Total frames**: **277,008** (`4,616.8s` / `76m 56.8s` @ 60 FPS); Duke defeated & Staff Credits (`0x07`) entered at frame **271,008** with 1 spare life remaining (`hp=9, lives=1`), followed by 6,000 frames covering the full Staff Credits roll and `THE END`.
  - **Artifacts**:
    - Video: `recordings/full_game_clean/super_double_dragon_clean_full_run.mp4` (512×448 H.264 @ 60 FPS + AAC stereo, 400.5 MB)
    - Manifest: `recordings/full_game_clean/super_double_dragon_clean_full_run.json` (`verified: true`, `missing_areas: []`)
    - Pure controller tape: `recordings/full_game_clean/super_double_dragon_clean_full_run.npz` (SHA-256 `b31d8561672fe2a51476bd3d103291cd8f2f554da0b17323a45183f163d09b35`)
- **Verified mission timeline (cold power-on `stable-retro` replay)**:
  - Boot (`NONE` -> `0x10` Mission 1): frame **1,354** (gameplay control at **1,543**)
  - Mission 1 (`0x10 -> 0x11 -> 0x12 -> 0x13 -> 0x14`): frames **1,354 – 30,718** (0 continues, `credits=5`)
  - Mission 2 Airport (`0x14 -> 0x15 -> 0x16 -> 0x17`): frames **30,718 – 87,065** (`credits=4`)
  - Mission 3 Chinatown, natural gym stairs & Chin brothers (`0x17 -> 0x18 -> 0x19 -> 0x1A -> 0x1B -> 0x1C`): frames **87,065 – 120,905** (`credits=3`)
  - Mission 4 Truck (`0x1C -> 0x1D`): frames **120,905 – 136,815** (`credits=3`)
  - Mission 5 Alley & Fire Escape climb/descent (`0x1D -> 0x1E -> 0x1F`): frames **136,815 – 177,833** (`credits=2`)
  - Mission 6 Forest & Rope Bridge (`0x1F -> 0x20`, 0 bridge falls): frames **177,833 – 204,965** (`credits=2`)
  - Mission 7 Duke's Mansion, Boss Rush & Duke (`0x20 -> 0x07`): frames **204,965 – 271,008** (`lives=1, hp=9` at clear)
  - Ending / Staff Credits & `THE END` (`0x07`): frames **271,008 – 277,008**
- **Key RAM & policy fixes enabling full-game Clean completion**:
  - Expanded actor pool in `ram.py` to all 22 pages `0x0200..0x1700` (fixing hidden Mission 5 page-`0x0500` fighters and Mission 3 page-`0x1700` fighters).
  - Direct-WRAM combat & navigation engine (`combat.py`) using signed 16-bit world X (`+0x0C`), floor elevation Z (`+0x14`), facing bit (`+0x1E & 0x80`), `y_combo`/`block_catch` guard-counter cadences, Mission 3/5 staircase navigation, and deterministic `pwx`-triggered Mission 6 rope-bridge jumps.
  - Adaptive wave-level parallel racing (`scripts/solve_full_game.py`) across 4 `fastcore` (`skip_dsp=True`) workers, bit-exact with `stable-retro`.
- Unit tests (`tests/test_policy.py`): **17/17 passing**.

## Run

```bash
# Reproduce the Clean checkpoint-chained full-game solve (4 fastcore workers):
QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy \
  uv run python snes/super_double_dragon/scripts/solve_full_game.py --jobs 4

# Verify from cold power-on (retro.State.NONE) in stable-retro and encode MP4:
QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy \
  uv run python snes/super_double_dragon/scripts/verify_and_record_full_run.py

# Pure unit tests:
QT_QPA_PLATFORM=offscreen uv run --frozen pytest snes/super_double_dragon/tests/test_policy.py -q
```
