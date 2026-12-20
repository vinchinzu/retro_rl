# Agent Instructions — zelda_ii

Clean M7 NES completion for **Zelda II: The Adventure of Link** (`graph_navigation` track; verified cold power-on, dual-core parity OK).

## Identity

| Field | Value |
|-------|-------|
| Status | **Clean M7** (`416,228f`, dual-core verified) |
| Integration | `ZeldaII-Nes` |
| Shared ROM zip | `roms/Nintendo/NES/Zelda II - The Adventure of Link.zip` |
| Final tape & manifest | `nes/zelda_ii/recordings/zelda_ii_full_clean_power_on.{npz,json}` |
| Ending evidence | `nes/zelda_ii/recordings/ending_credits.png`, `ending_triforce.png` |

## Commands

```bash
uv run python nes/zelda_ii/scripts/setup_rom.py
QT_QPA_PLATFORM=offscreen uv run pytest nes/zelda_ii/tests -q
```

Dual-core replay check (uses `RETRO_MAX_JOBS<=8`):

```bash
RETRO_MAX_JOBS=4 uv run python -m retro_harness.dual_core_replay nes/zelda_ii/recordings/zelda_ii_full_clean_power_on.npz --jobs 4
```

## Key Traps

- **Thunder cost at Magic Lv 5:** `240` internal MP (`120` displayed on pause menu), so `255 MP` is required (`r52 p1 c7` breakable pillar hides the Red Magic Jar right before Thunderbird!). Wait until Thunderbird finishes spawning before casting `Thunder`.
- **Singleton libretro core:** Never call `load_checkpoint()` inside the same process loop while replaying a cold `env` — the loaded `.state` aliases the C core and hides divergence. Always compare in two separate passes or against pre-recorded hashes.
- **Keep `rec.set_state` clean:** Never leave failed probe attempts in `TapeRecorder.frames` before saving a checkpoint.
- **Town coordinates:** Darunia is at East Hyrule `(3, 33)`; `(23, 60)` is Nabooru.
- **File size:** Keep every `.py` file under `nes/zelda_ii/` `< 1,000` LOC (`sidescroll.py` is `980` LOC).
