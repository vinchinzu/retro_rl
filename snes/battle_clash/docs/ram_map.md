# RAM Map — Battle Clash (SNES)

All offsets are relative to the 128 KB WRAM buffer (`$7E0000..$7FFFFF`).
Verified on `retro_harness/fastcore/snes9x_fast_libretro.so` with
`snes/battle_clash/roms/Battle Clash.smc`.

## Verified Addresses (`[emulator-verified]`)

| Address | Type | Range | Description |
|---------|------|-------|-------------|
| `$01D0..$03CF` | `128 × 4B` | — | OAM shadow sprite table (`x, y, tile, attr`); `y = 0xEF` indicates offscreen |
| `$1330` | `u8` | `0..26` | Frames since last shot / rapid-fire timer |
| `$14B8` | `u8` | `0..96` | Energy Bolt charge gauge (`96` = full charge) |
| `$15A0` | `u8` | `0..128` | Active enemy/boss HP (underflows `> 128` on lethal overkill) |
| `$15A4..$15B5` | `9 × s16 LE` | `<= 12` | Destructible boss sub-part HPs (on Anubis Form 2: `$15A4`/`$15A6` = left/right shoulders `12 HP`; `$15A8..$15B3` = 6 dragon-arm/head segments `8 HP` each; negative on destruction) |
| `$15C0` | `u8` | `0..128` | Player HP (underflows to `255` on KO) |
| `$1B60` | `u8` | `0..223` | Calibrated Super Scope screen Y coordinate (observed during sweep) |

## Combat & Projectile Mechanics (`[emulator-verified]`)

- **OAM projectile palette:** Incoming shootable energy spheres and projectiles on
  Anubis Form 2 render with OAM `palette == 2` (`(attr >> 1) & 0x07 == 2`), distinct
  from the boss body (`palette == 6`) and player explosions (`palette == 0`).
  Clustering `palette == 2` sprites into `24×24` cells and pulsing `trigger` on
  alternating frames intercepts volleys cleanly at `128/128` HP.
- **`iBi` Bomb:** Pressing `cursor=1` cycles the HUD slot to the green `iBi` bomb;
  `trigger=1` launches it, detonating after ~119–190 frames and auto-returning the
  HUD selection to the Energy Gun. Two bombs aimed at `(128, 100)` on combat frames
  `300` and `500` destroy all 6 Anubis dragon-arm sub-parts (`$15A8..$15B3`) and
  drop main HP `128 -> 86` at `128/128` HP.

## Super Scope Libretro Interface (`[emulator-verified]`)

`snes9x_fast_libretro.so` reports controller info via
`RETRO_ENVIRONMENT_SET_CONTROLLER_INFO` (cmd 35):

- Port 0: `SNES Joypad` (`device = 1`), button IDs `0..11`.
- Port 1: `SuperScope` (`device = 260`, `(1 << 8) | RETRO_DEVICE_LIGHTGUN`):
  - Relative pointer deltas queried on `(port=1, device=260, index=0, id=0|1)` (1:1 pixel deltas, clamped to `[0..255, 0..223]`).
  - Buttons queried on `(port=1, device=4, index=0, id=2..5)`:
    - `2` = `TRIGGER`
    - `3` = `CURSOR`
    - `4` = `TURBO`
    - `5` = `PAUSE`
- Pixel format: `RETRO_PIXEL_FORMAT_RGB565` (`2`), `256×224`, `pitch = 1024`.
- System RAM: `retro_get_memory_data(2)`, size `0x20000` (131072 bytes).
- State size: `retro_serialize_size()` = `430181` bytes.

## Menu Calibration Coordinates (`[emulator-verified]`)

- Title (`SHOOT SCREEN !`): `trigger` anywhere (default `(128, 112)`).
- `ADJUST AIM`: `trigger` on bull's-eye `(118, 106)` for zero cursor offset.
- `TEST AIM`: `cursor` button confirms calibration and enters `SELECT GAME`.
- `SELECT GAME` (`1 PLAYER GAME` / `BATTLE GAME`): `trigger` at `(70, 135)`.
- World Map (`LET'S BATTLE` — New York pre-selected): `trigger` anywhere.
