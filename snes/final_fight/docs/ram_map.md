# Final Fight RAM map

Addresses are WRAM offsets for stable-retro `get_ram()` / `data.json`
(USA). Primary source: [TCRF Notes: Final Fight (SNES)](https://tcrf.net/Notes:Final_Fight_(SNES)),
verified directly on ROM through full power-on → Belger → credits replay.

## Game and stage

| Name | Addr | Type | Notes |
|------|------|------|-------|
| `game_status` | `0x0CA0` | u8 | `00` menu/char select, `02`/`04` open stage, `06` play, `08` clear area, `0A` clear round, `0C` ending/credits, `0E` bonus (Break Car / Break Glass), `10` high-score initials, `12`/`14` continue/char select |
| `round` | `0x0CB0` | u8 | `00` Slum, `01` Subway, `02` West Side, `04` Bay Area, `05` Up Town, `06` Break Car, `07` Break Glass (SNES omits arcade Industrial/Rolento) |
| `area` | `0x0CB1` | u8 | Sub-area within the round |
| `rounds_cleared` | `0x0CB2` | u8 | Incremented on clear-round (`1` Subway, `2` Break Car, `3` West Side, `4` Bay Area, `5` Break Glass, `6` Up Town, `7` Belger defeated / ending) |
| `level_end` | `0x0CD0` | u8 | Level end flag (TCRF) |
| `boss_dead_flag` | `0x0CD2` | u8 | `01` when stage boss truly dies (`s16` HP drops `< 0`) |
| `go_flashing` | `0x0CD7` | u8 | `01` when the GO arrow flashes |
| `char_select` | `0x008F` | u8 | `00` Cody, `01` Haggar |
| `camera_x` | `0x0E07` | u16 LE | Scroll X in the round |

## Player 1 (base `0x0D00`)

| Name | Addr | Type | Notes |
|------|------|------|-------|
| `player_active` | `0x0D00` | u8 | `00` inactive, `03` active |
| `player_x` | `0x0D07` | u16 LE | World X |
| `player_y` | `0x0D0D` | u16 LE | Ground Y (`0x0D0A` is jump Y). Up increases Y. Up Town multi-floor areas offset Y by `+2048` (A1), `+2304` (A2), `+2560` (A3); local lane Y is `player_y % 256` |
| `player_hp` | `0x0D14` | s16 LE | Signed 16-bit HP (max `80` at `0x0D18`) |
| `player_lives` | `0x0D6E` | u8 | Lives remaining (HUD displays `lives - 1`) |

## Enemies, boss, and objects (uniform stride `0xA0`)

| Slot | Base | Notes |
|------|------|-------|
| Enemy 0 | `0x1000` | Regular enemy slot 0 |
| Enemy 1 | `0x10A0` | Regular enemy slot 1 (note: legacy `ram.py` used `0x10B0`, which was `+0x10` into slot 1) |
| Enemy 2 | `0x1140` | Regular enemy slot 2 (SNES caps regular enemies at 3 simultaneous) |
| Boss | `0x11E0` | Stage boss slot (`Damnd`, `Sodom`, `Edi.E`, `Abigail`, `Belger`) |
| Objects | `0x1280+` | Barrels, crates, weapons, and food pickups (stride `0xA0`) |

Per-slot fields:
- `+0x00` (`u8`): `status` (`00` empty, `01` spawning/transition, `03` active combat)
- `+0x07` (`u16 LE`): World X
- `+0x0D` (`u16 LE`): World Y
- `+0x14` (`s16 LE`): **Current HP (signed 16-bit)**. `hp == 0` is still alive (1 pixel left); enemies and bosses die when `hp < 0`. (Reading only the low byte caused Damnd/Sodom/Andore HP > 255 to appear as "underflow ghosts".)
- `+0x16` (`s16 LE`): Display HP bar value
- `+0x18` (`u16 LE`): Max HP (`0 < max_hp < 2000` distinguishes real fighters from unspawned boss/barrel slots)
