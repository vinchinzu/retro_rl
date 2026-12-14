# WRAM Map — Joe & Mac (SNES)

Verified on `JoeAndMac-Snes` (`Joe & Mac - Caveman Ninjas.smc`, SHA-1 `be48f2193ad088b6ea395caeb2d03fa190480418`).
All offsets below are relative to SNES WRAM bank `$7E0000` (131,072 bytes).

> [!NOTE]
> `stable-retro`'s `env.get_ram()` concatenates memory blocks `{0x0: 8192, 0x700000: 1, 0x7E0000: 131072}` (139,265 bytes total).
> Compare `env.data.memory.blocks[0x7E0000]` directly against `fastcore`'s 128 KiB `env.wram` for bit-exact WRAM parity.

## Camera, Stage, and Flow

| WRAM Offset | Size | Name | Notes |
|-------------|------|------|-------|
| `0x006C..0x006D` | u16 LE | `cam_x` | Horizontal scroll/camera X. Boss arenas typically lock at `2814..2816` (Stage 1..12 horizontal rooms). |
| `0x006E..0x006F` | u16 LE | `cam_y` | Vertical scroll/camera Y. Vertical climbs (Stages 3, 7) ascend from `768 -> 0`; Stage 5 waterfall descends `0 -> 1024`. |
| `0x0081` | u8 | `stage_id` | Current mode/stage: `0` = Title / Option / Overworld Map, `1..12` = Stages 1–12, `28` (`0x1C`) = Ending & Credits / `THE END`, `29` (`0x1D`) = Continue / Game Over screen. |
| `0x0082` | u8 | `stage_phase` | Stage script / scroll-lock phase counter (advances across stage checkpoints and boss triggers). |
| `0x0083` | u8 | `swarm_counter` | Stage 4 Ichthyosaurs swarm boss remaining wave counter (`10 -> 0`). |

## Player 1 Struct (`0x0800..0x083F`; Player 2 at `0x0840..0x087F`)

| WRAM Offset | Size | Name | Notes |
|-------------|------|------|-------|
| `0x0800` | u8 | `p_flags` | Active/status flags (`0x81` normal active; bit 6 `0x40` = grabbed / hurt-blink; bit 5 `0x20` = attacking). |
| `0x0801` | u8 | `p_state` | Cutscene / sub-state (`0` normal gameplay; `2..7` post-boss celebration / fake-out / cutscene). |
| `0x0802` | u8 | `p_sub_x` | Player X subpixel fraction. |
| `0x0803..0x0804` | u16 LE | `player_x` | Player world X coordinate (also Joe's X coordinate on the Overworld Map when `0x0081 == 0`). |
| `0x0805` | u8 | `p_sub_y` | Player Y subpixel fraction. |
| `0x0806..0x0807` | u16 LE | `player_y` | Player world Y coordinate (also Joe's Y coordinate on the Overworld Map when `0x0081 == 0`). |
| `0x0816..0x0817` | s16 LE | `player_vy` | Vertical velocity (`0` when grounded). |
| `0x081A` | u8 | `weapon_inv` | Equipped weapon / inventory bitmask ID (`SELECT` cycles unlocked weapons; e.g., `146` Boomerang, `153` Bone, `217` Bone w/ Stone Wheel unlocked, `218` Boomerang w/ Stone Wheel unlocked, `220` Stone Wheel). |
| `0x081C` | u8 | `hp` | Health / food meter (`20` max = 5 full hearts at 4 HP/heart; persists across stages; food pickups heal). |
| `0x081D` | u8 | `invuln_timer` | Post-hit invulnerability timer (initialized to `0x88` on taking damage). |
| `0x081E` | u8 | `action_anim` | Action/animation state (`1` idle/walk, `2` attack, `6` somersault super-jump). |
| `0x0822` | u8 | `lives` | Reserve lives (`2` at game start). |
| `0x0823` | u8 | `charge_timer` | Charged-shot timer (increments while holding `Y`). |
| `0x0824` | u8 | `boss_hits` | Boss hit counter within current encounter. |

## Enemy & Boss Actor Tables

### Primary Actor Table (`0x1100..`, stride `0x30`)

Bosses occupy slot 0 at `0x1100` (with companion actors at `0x1130`, `0x1160`, `0x1190`).

| Offset from Base | Size | Name | Notes |
|------------------|------|------|-------|
| `+0x00` | u8 | `flags` | Bit 7 (`0x80`) = active; bit 6 (`0x40`) often set during invulnerable intro (`201 -> 137`, `204 -> 140`). |
| `+0x01` | u8 | `ai_state` | Boss AI phase/state machine (e.g., Stage 9 Ankylosaurus vulnerable when `== 13`; Stage 12 Red Devil starts at `4`, fake-out/split `5 -> 9 -> 10 -> 12`, True Blue Devil starts at `13`). |
| `+0x03..+0x04` | u16 LE | `actor_x` | Actor world X. |
| `+0x06..+0x07` | u16 LE | `actor_y` | Actor world Y. |
| `+0x1C` | u8 | `hp` | Actor HP (`0x111C` for primary boss: S1 T-Rex `16`, S2 Maneater Plant `16`, S3 Green Pterodactyl `20`, S5 Plesiosaur `20`, S6 Woolly Mammoth `40`, S7 Red Pterodactyl `30`, S8 Boss `40`, S9 Ankylosaurus `16`, S10 Skeleton T-Rex `20`, S11 Red T-Rex `40`, S12 Red Devil `80`, S12 Blue Devil `80`). |
| `+0x1D` | u8 | `hurt_flag` | Hurt / hit-flash timer. |

### Secondary / Final Boss Sub-Actor Table (`0x1B00..`, stride `0x20`)

Used in Stage 12 (T-Rex Belly) for Final Boss Phase 1 Stone Plant Heads (`0x1B00` with HP at `0x1B1C = 8`, `0x1B20` with HP at `0x1B3C = 8`) and Devil split-clone sprites.

## Verified Controls & Physics Notes

- `Y` / `X`: Throw equipped weapon (hold to charge).
- `B` / `A`: Normal jump; **`UP + B`**: High somersault super-jump.
  - **Input trap**: Holding `Y` simultaneously with `UP + B` cancels the super-jump. Always separate pure `UP + B` frames from `UP + Y` throw frames.
- `DOWN + Y`: Crouch-throw (hits low-profile bosses such as Stage 5 Plesiosaur).
- `SELECT`: Cycle unlocked weapons in inventory.
