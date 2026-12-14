# Pilotwings (SNES, USA) — WRAM Map

All offsets below are SNES 128 KB WRAM addresses (`$7E:0000`–`$7F:FFFF`).

## Emulator Memory Layout & `fastcore` Parity

- **`fastcore` (`SnesFastFactory(..., skip_dsp=True)`)**: `env.wram` exposes the
  128 KB WRAM directly (`0x0000..0x1FFFF`).
- **`stable-retro`**: `env.get_ram()` returns 139,265 bytes composed of three
  blocks: `0x0000..0x1FFF` (8 KB low-WRAM mirror), `0x2000` (1 byte `$70:0000`),
  and `0x2001..0x22000` (full 128 KB WRAM). All gameplay addresses below are in
  `< 0x2000`, so they align at the exact same offsets in both views; `ram.get_wram(env)`
  normalizes both.
- **DSP-1 parity check (verified over 2,520 frames from cold power-on)**:
  `SnesFastFactory(..., skip_dsp=True)` matches `stable-retro` on **131,069 / 131,072**
  WRAM bytes bit-for-bit (the 3 differing bytes `0x00FE`, `0x01A7`, `0x01A8` are
  SPC700/S-DSP audio ring indices). All DSP-1 Mode 7 physics, coordinates, RNG,
  object tables, and scores are 100% bit-exact at ~700–900 FPS/core (~3,000 FPS
  across `jobs=4`).

## Flight Kinematics & Orientation

| Address | Type | Meaning |
|---|---|---|
| `0x0036..0x0037` | `u16` | Heading / yaw (`0x0000` = North `-Y`, `0x4000` = East `+X`, `0x8000` = South `+Y`, `0xC000` = West `-X`) |
| `0x003A..0x003B` | `s16` | Bank / roll angle (positive = right bank, negative = left bank) |
| `0x0048..0x0049` | `s16` | World X velocity (`4096` ≈ `1` world unit/frame) |
| `0x004A..0x004B` | `s16` | World Y velocity (negative = flying North) |
| `0x004C..0x004D` | `s16` | Vertical velocity `VZ` (negative = descending) |
| `0x0054..0x0055` | `s16` | Player world X coordinate |
| `0x0056..0x0057` | `s16` | Player world Y coordinate |
| `0x0058..0x0059` | `s16` | HUD altitude `Z` in feet |
| `0x005A..0x005B` | `u16` | Engine / rotor collective throttle (Plane `0x0000..0x0600+`, Heli `0x0000..0x0FFF`) |
| `0x005C..0x005D` | `u16` | Pitch angle (`0x005D` is pitch control byte; Plane default `0x0A00`, Glider default `0x1000`, flare `0x2800`) |
| `0x0060..0x0061` | `u16` | Projection / camera X mirror |

## Campaign, Event, Timer & Target State

| Address | Type | Meaning |
|---|---|---|
| `0x0097` | `u8` | Crash / shot-down flag (`0x00` = normal, `0x7F`/`0x80` = crashed or destroyed) |
| `0x009E` | `u8` | Current lesson index (`0` = Lesson 1, `1` = Lesson 2, `2` = Lesson 3, `3` = Lesson 4, `4` = Silver Pilot's Wings / Expert unlocked) |
| `0x0C19..0x0C1D` | `u8[5]` | HUD mission timer digits: `0x0C19` = M10, `0x0C1A` = M1, `0x0C1C` = S10, `0x0C1D` = S1 |
| `0x0CAB` | `u8` | Active aircraft/event (`0` = Light Plane, `1` = Hang Glider, `2` = Rocketbelt, `3` = Skydiving, `4` = Attack Helicopter) |
| `0x0CB0..0x0CB1` | `s16` | Primary landing target / runway / base helipad X coordinate |
| `0x0CB2..0x0CB3` | `s16` | Primary landing target / runway / base helipad Y coordinate |

## 3D World Object Pool (`0x1274..0x1700`, stride `0x26`)

Objects are stored in fixed `0x26`-byte slots linked in a Z-sorted doubly-linked
list (`+0` prev, `+2` next, sentinels at `0x0FE6` / `0x1058`):

| Offset | Type | Meaning |
|---|---|---|
| `+0x04..+0x05` | `u16` | Object handler/type ID (see below) |
| `+0x06..+0x07` | `u16` | Depth / render flags |
| `+0x08..+0x09` | `u16` | State flags; byte `+0x09` bit `0x04` is set while an objective target is uncollected (`0x06` → `0x02` when cleared; L4 Hang Glider double-pass ring transitions `0x0A` → `0x06` → `0x02`) |
| `+0x0C..+0x0D` | `s16` | World X coordinate |
| `+0x0E..+0x0F` | `s16` | World Y coordinate |
| `+0x10..+0x11` | `s16` | World Z altitude |

Confirmed object type IDs:
- `0x9A08`: Light Plane / Skydiving ring (3-slot FIFO ring buffer on Lesson 3 Plane; end sentinel has `Z < 0` or `|Y| > 10000`)
- `0x9A91`: Lesson 4 Light Plane ground arch (`(376, 536, 0)`)
- `0x9B45`: Lesson 3 Rocketbelt vertical dot-column target
- `0x9C45` / `0x9C23`: Hang Glider thermal updraft column (Lessons 3 and 4)
- `0x9E2C`: Lesson 4 Hang Glider 300-ft double-pass ring (`(552, 712, 300)`)
- `0x9E40` / `0x9E4C` / `0x9E58`: Rocketbelt stationary and moving rings (Lessons 2 and 4)
- `0x9F8A`: Lesson 1 Light Plane green glide-path dots

## Scores (`0x1F80..0x1F89`, 16-bit Little-Endian BCD)

`0xFFFF` indicates not yet scored.

| Address | Meaning |
|---|---|
| `0x1F80..0x1F81` | Current lesson total score (BCD) |
| `0x1F82..0x1F83` | Light Plane score (BCD) |
| `0x1F84..0x1F85` | Hang Glider score (BCD) |
| `0x1F86..0x1F87` | Rocketbelt score (BCD) |
| `0x1F88..0x1F89` | Skydiving score (BCD) |

## Controls Summary (Verified In-Game)

- **Light Plane**: `A` = throttle up, `B` = throttle down / runway brake, `U`/`D` = pitch down/up, `L`/`R` = bank left/right.
- **Skydiving**: `B` = jump from plane, `L`/`R` = yaw, `A` = open parachute (below `800 ft`), `D` = flare.
- **Rocketbelt**: `A` = strong thrust, `B` = hover thrust, `U`/`D` = tilt forward/back, `L`/`R` = yaw.
- **Hang Glider**: `U` = dive, `D` = pitch up / stretch glide, `L`/`R` = bank left/right, `A` = landing flare.
- **Attack Helicopter**: `A` = collective up, `B` = collective down, `U`/`D` = pitch forward/back, `L`/`R` = bank/yaw, `Y`/`X` = missiles.
