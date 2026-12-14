# Star Fox (SNES USA Rev 2) — Verified WRAM Map

ROM: `Star Fox (USA) (Rev 2)` (SHA-1 `cf08148cd8f26d51f8c67c956179dfc594e7a4f1`).
WRAM bank `0x7E0000` (128 KB) is read directly via `env.data.memory.blocks[0x7E0000]`
(or at byte offset `147456` inside `env.get_ram()`).

## Emulation & Control Notes

- **Backend**: `stable-retro` Snes9x Super FX core is **bit-exact deterministic** across cold power-on (`retro.State.NONE`) and `get_state()`/`set_state()` boundaries. `FastEnv` diverges from `stable-retro` on Super FX (`dsp_read_count() > 11000`, 52+ WRAM bytes differ by 300f), so all Route 1 solving and verification uses `stable-retro`.
- **`RetroEnv.reset()` frame offset**: `RetroEnv.reset()` executes exactly 1 zero-input frame (`set_button_mask(zeros); step()`) after loading `initial_state`. When stitching save-state-chained segments into a cold power-on tape, prepend 1 zero frame before each segment that started via `env.reset()`.
- **Control A mapping (verified visually and in RAM)**:
  - `Y`: Blaster (rapid-fire `f % 4 < 2` or `f % 6 < 3`)
  - `A`: Nova Bomb (2nd tap after ~14–34f detonates mid-air)
  - `X`: Boost
  - `B`: Brake (Retros)
  - `L` / `R`: Bank; double-tap (`0..4` on, `4..8` off, `8..12` on) triggers Barrel Roll (deflects enemy lasers)
  - `UP`: Dive (increases `player_y` toward `0` / positive)
  - `DOWN`: Climb (decreases `player_y` toward `-280`)

## Alien / Object Linked-List Table

Base address: `0x0336`, stride `0x36` (54 bytes), up to 64 active slots (`0x0336..0x10B6`).

| Offset | Type | Field | Notes |
|-------:|------|-------|-------|
| `+0x00` | `u16` | `al_next` | Linked-list next pointer (0 if slot inactive when `al_prev == 0`) |
| `+0x02` | `u16` | `al_prev` | Linked-list prev pointer |
| `+0x04` | `u16` | `al_shape` | 3D Super FX model/shape ID |
| `+0x06` | `u16` | `al_parent` | Parent object WRAM pointer (used to find boss sub-parts) |
| `+0x0C` | `s16` | `al_worldx` | World X (negative = left, positive = right) |
| `+0x0E` | `s16` | `al_worldy` | World Y (negative = higher altitude) |
| `+0x10` | `u16` | `al_worldz` | World Z (wrapping 16-bit rail progress) |
| `+0x2A` | `u8`/`i8` | `al_hp` | Object HP (`>= 200` / `255` = indestructible/wall) |

## Player & Global State

| WRAM Addr | Type | Field | Notes |
|----------:|------|-------|-------|
| `0x036C` | struct | Player slot (slot 1) | Base of Arwing alien struct |
| `0x0378` | `s16` | `player_x` | Arwing world X (`±280` corridor, up to `±500` open arenas) |
| `0x037A` | `s16` | `player_y` | Arwing world Y (negative = high; planet ground near `0`, space `[-260, +220]`) |
| `0x037C` | `u16` | `player_z` | Universal rail Z coordinate (wraps at 65536) |
| `0x0396` | `i8` | `player_hp` | Arwing shield HP (max `40`; `<= 0` triggers death) |
| `0x03CC` | `u8` | `wing_l_hp` | Left wing HP (slot 2; `255` = broken) |
| `0x0402` | `u8` | `wing_r_hp` | Right wing HP (slot 3; `255` = broken) |
| `0x14D9` | `u8` | `kills` | Stage enemy kills counter |
| `0x15AD` | `u8` | `bombs` | Nova Bomb count (starts at `3`) |
| `0x164B` | `u16` | `stage_z` | Planet stage scroll progress (frozen in space/interior stages; use `player_z`) |
| `0x16EC` | `u8` | `lives` | Remaining Arwings (`3` at game start; HUD displays `x(lives-1)`) |
| `0x16F7` | `u16` | `boss_ptr` | Active boss WRAM slot pointer |
| `0x18A9` | `u8` | `boss_hud` | `1` while boss ENEMY meter is drawn (flickers 1f on hit) |

## Route 1 Boss Weak-Point & Shape Reference

| Stage | Boss | WRAM Notes |
|-------|------|------------|
| 1 — Corneria | Attack Carrier | Main core (`40 HP`) + 3 destructible hatch/turret sub-parts (`al_parent == boss_ptr`). |
| 2 — Asteroid | Rock Crusher | 8 destructible hull panels (`64` total HP) expose central core (`35 HP`). |
| 3 — Space Armada | Atomic Base | Interior corridor through 3 sub-cruisers -> final core (`0x0954`, `32 HP`) shielded by 3 wall power batteries (`0x062a`, `0x0702`, `0x09f6`). |
| 4 — Meteor | Dancing Insector | Main core (`0x062a`, `64 HP`) + 5 legs (`74 HP` each). Standing phase `shp=0xBC0C`, spinning blade phase `shp=0xBC28` (safe at `py=-258`). Destroy all 5 legs to expose core. |
| 5 — Venom Orbit | Phantron (Air) | Phase 1 (`0x0BA6`, `40 -> 12 HP`) -> Phase 2 splits into 3 illusions (`0x0BA6` real core `30 HP`, 2 clones `hp=255`). Requires velocity-lead aiming in cockpit view. |
| 6 — Venom Surface | Phantron (Walker) | Single slot (`0x0702`, `60 HP`, `shp=0xC788`, `y=-320`). Perspective-scaled `x_scale=0.50` at `ty=-255` lands hits while dodging projectiles (`0xBABC`, `0xB219`, `0xB34D`, `0xB369`). |
| 6 — Andross Base | Andross (Face & Cube Brain) | Face slot (`0x062A`): `shp=0xD144` (blue eyes, vulnerable) / `shp=0xD160` (suction/tile-spit). Left Eye HP at `0x062A+0x22` (`16`), Right Eye HP at `0x062A+0x23` (`16`), mask timer at `0x062A+0x24` (`30`). Eyes vulnerable at `y ≈ -160..-200`, `x ≈ ±35..110`. Shattering both eyes exposes the Cube Brain (`shp=0xAC85`, slot `0x09C0`, `30 HP`), vulnerable to rapid lasers + mid-air detonated Nova Bombs (`-10 HP`). |
