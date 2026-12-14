# Agent Instructions — toys

Scripted SNES playthrough & completion agent for **Toys: Let the Toy Wars Begin!** (1993, Imagineering / Absolute Entertainment; maturity **M5**).

## Identity

| Field | Value |
|-------|-------|
| Status | Clean chained Level 1 segments verified (M5) |
| Integration | `Toys-Snes` |
| Shared ROM zip | `roms/Super Nintendo/Toys - Let the Toy Wars Begin!.zip` |
| Local ROM | `snes/toys/roms/` (via `scripts/setup_rom.py`) |

## Key Commands

Always prepend headless environment variables:

```bash
export QT_QPA_PLATFORM=offscreen SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGLET_HEADLESS=1
```

- Setup ROM symlink: `uv run python snes/toys/scripts/setup_rom.py`
- Boot probe (M1/M2 -> `Stage1.state`): `uv run python snes/toys/scripts/boot_probe.py`
- Run & verify Clean chained Level 1 Camera 1 full clear (M3–M5):
  `uv run python snes/toys/scripts/run_segment.py`
- Run ROM-free unit tests: `uv run pytest snes/toys/tests -q`

## Pitfalls & Notes

- **WRAM normalization:** `stable-retro` `env.get_ram()` is 139,265 bytes (8 KiB low mirror + 1 B SRAM + 128 KiB WRAM at `0x2001..0x22000`); always go through `toys.ram.get_wram(env)` / `toys.ram.normalize_wram(ram)`.
- **Live selected toy offset:** Use `0x186E // 2` (NOT `0x1686`) for the live selected toy index; `0x186E` tracks carousel pickups and L/R cycling.
- **Camera defender phasing & electric floor:** Each Security Camera's 3 inner green tanks (`88:E891`) are invulnerable while `cam_status == 0`. Clear the outer guards (`88:B8F8`/`88:BB3D`) first until `cam_status == 1`, then clear the 3 tanks (`cam_status == 2`) before entering the camera pole. Stay outside the isometric red/black/yellow electric floor perimeter (`build_camera_hazard_grid_16`) while `cam_status < 2`.
- **Peanut Gun ballistics & ROM `$80:A9EA` enemy range:** Peanuts fly at `4 px/f` for ~21 frames along `y = leslie_y - 16` and land at `dx ≈ 106 px`. Per ROM `$80:A9EA`, Jeep machine guns (`spr ∈ {0x0144, 0x0145, 0x014A}`) and Tank cannons (`spr ∈ {0x01D9, 0x01DB, 0x01DD, 0x01DF, 0x01E1}`) only hit horizontally within `|dx| <= 120 px` (`|dy| <= 15 px`) and diagonally within `|dx| <= 80 px` — so kiting approaching tanks at `dx ∈ [121, 144]` is a zero-damage blindspot!
- **Water-spray minigame (bank `$8E`):** Crosshair entity slot is `u16(w, 0x1B17) // 2` (handler `8E:D14A`). Screen target for camera-local `(lx, ly)` is `(lx + 0x100 - scroll_x, ly + 0x100 - scroll_y)`. Spray both elephant eyes (`(0x66, 0x5A)` -> `$1B07`, `(0x96, 0x5A)` -> `$1B0B`) to pop open the iris (`$1B29: 3 -> 0`), then spray the open lens center `(0x7C, 0x94)` until `$1AF7 == 0` (`cam_status = 3`, `cams_destroyed++`).
- **WRAM tilemap A\*:** `toys.ram.extract_solid_grid_16(wram, rom_bytes)` mirrors the engine's exact point-collision check (`$82:9F4E`, solid walls `0 < tid < $1905`, carousel ovals `tid >= 0x260`, excluding translucent glass overlay `0x256`).
- **Exact-parity fastcore & single-reset cold boot:** Use `SnesFastFactory(rom, skip_dsp=False)` for exact combat parity with `stable-retro` (`skip_dsp=True` drifts slightly on audio-timed combat RNG). Never double-call `env.reset()` before `00_boot` — run boot directly from a fresh single-reset `retro.State.NONE` env so chained cold-boot replay matches bit-for-bit.
