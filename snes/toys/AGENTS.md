# Agent Instructions — toys

Scripted SNES playthrough & completion agent for **Toys: Let the Toy Wars Begin!** (1993, Imagineering / Absolute Entertainment; maturity **M8**).

## Identity

| Field | Value |
|-------|-------|
| Status | Full-game Clean cold power-on clear & audiovisual capture verified (M8) |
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
- Verify Clean chained cold-boot clears:
  - Level 1 -> Level 2: `uv run python snes/toys/scripts/run_segment.py --verify-level1`
  - Levels 1–2 -> Level 3: `uv run python snes/toys/scripts/run_segment.py --verify-level2`
  - Levels 1–3 -> Level 4: `uv run python snes/toys/scripts/run_segment.py --verify-level3`
  - **Full TAS (68,656f, 19:04.27):** `uv run python snes/toys/scripts/verify_factory.py --full`
  - **Original Full Game (Levels 1–4 -> Ending, 186 segments, 242,585f):** `uv run python snes/toys/scripts/run_segment.py --verify-full`
- Render the 19:04.27 TAS with strategy notes and replay evidence (12 workers, ~13 GB scratch): `uv run python snes/toys/scripts/render_tas.py`
- Render original route 1080p60 rich-sidebar output MP4 (parallel 16 workers, updates manifest): `uv run python snes/toys/scripts/render_video.py --workers 16 --update-manifest --cleanup`
- Run ROM-free unit tests: `uv run pytest snes/toys/tests -q`

## Pitfalls & Notes

- **WRAM normalization:** `stable-retro` `env.get_ram()` is 139,265 bytes (8 KiB low mirror + 1 B SRAM + 128 KiB WRAM at `0x2001..0x22000`); always go through `toys.ram.get_wram(env)` / `toys.ram.normalize_wram(ram)`.
- **Live selected toy offset:** Use `0x186E // 2` (NOT `0x1686`) for the live selected toy index; `0x186E` tracks carousel pickups and L/R cycling.
- **Camera defender phasing, death resets & electric floor:** Each Security Camera's inner green tanks (`88:E891`) are invulnerable while `cam_status == 0`. Clear outer guards first until `cam_status == 1`, then clear the tanks (`cam_status == 2`) before entering the camera pole. Dying resets any *unfinished* camera's `cam_defenders` back to initial count — perform Clean intentional refills *before* engaging a camera. Stay outside electric floor perimeters (`build_camera_hazard_grid_16` / `make_l3_hazard_grid`) while `cam_status < 2`.
- **Peanut Gun ballistics & 30 Hz poll:** Peanuts fly at `4 px/f` along `y = leslie_y - 16` (~106 px range) and require a 2-frame hold on `A` (use `f"{face}+A"` after aligning Y so turning and firing never miss the 30 Hz fire poll). Per ROM `$80:A9EA`, Jeep machine guns and Tank cannons only hit horizontally within `|dx| <= 120 px` (`|dy| <= 15 px`) and diagonally within `|dx| <= 80 px`, giving a zero-damage kiting blindspot at `dx ∈ [121, 144]`.
- **Water-spray minigame (bank `$8E`):** Crosshair entity slot is `u16(w, 0x1B17) // 2` (handler `8E:D14A`). Screen target for camera-local `(lx, ly)` is `(lx + 0x100 - scroll_x, ly + 0x100 - scroll_y)`. Spray both elephant eyes (`(0x66, 0x5A)` -> `$1B07`, `(0x96, 0x5A)` -> `$1B0B`) to pop open the iris (`$1B29: 3 -> 0`), then spray the open lens center `(0x7C, 0x94)` until `$1AF7 == 0` (`cam_status = 3`, `cams_destroyed++`). After exiting a minigame, wait for the main tilemap reload (`map_h == 8` in L3) before running A*.
- **WRAM tilemap A\* (`extract_solid_grid_16`):** Mirrors `$82:9F4E` (`0 < tid < $1905` walls, `tid >= max(0x260, $1907)` obstacles, excluding translucent glass `0x256`). In Level 3 (`$1907 = 0x027C`), tiles `0x261..0x27B` along the bottom wall are walkable.
- **Level 4 flight (`flight.py`, `mp = 83:A8BE`, 112×1 screens):** Sky tile is `0x0168`; airplane battery `$188E` (`0..16`) drains ~95 f/pip and stalls at 0 (`$1AB7 = 0x20`). Recharge inside `81:A31F` Red Coils at safe tunnel `y ∈ [170, 176]` while holding `B` (top metal rim `y <= 164` is solid). Ending settles at `mp = 80:D344`, `$1AA9 = 14`.
- **Exact-parity fastcore & single-reset cold boot:** Use `SnesFastFactory(rom, skip_dsp=False)` for exact combat parity with `stable-retro`. Never double-call `env.reset()` before `00_boot` — run boot directly from a fresh single-reset `retro.State.NONE` env so chained cold-boot replay matches bit-for-bit.
- **Fastcore power-on drift:** `SnesFastFactory` diverges from stable-retro during boot. Boot 1,410 frames in stable-retro, then load that state into fastcore; from there tapes replay bit-exact.
- **Warehouse ammo boxes:** solid floor boxes (`88:B860`) give +24 to the selected toy only after their camera reaches status 3, and refuse a pickup that would reach 50 (`$189C`). Take them at 25 balls or fewer.
- **Flight hits are expensive:** a hit knocks the plane back ~40 px and resets speed to 80 (~75 frames lost). Respawn is at the last coil touched, from a standstill.
- **Ending skip:** hold A and press START once at +96 and once at +228 frames after `$1AA9` first sets; mashing START breaks the ending.
- **Killing scratch jobs:** `pkill -f <script>` matches the shell that runs it; anchor the pattern at the interpreter path.
