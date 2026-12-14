# RAM map — Kirby's Adventure (NES)

Empirically verified internal RAM (`$0000-$07FF`) addresses for `KirbysAdventure-Nes`
(`rom.sha = f324e7c8c3ad102ecdcca011ecc494f6f345d768`). Total `env.get_ram()` length is
`10240` bytes (`0x0000..0x07FF` NES WRAM + `0x0800..0x27FF` MMC3/6 `$6000-$7FFF` PRG-RAM).

## Verified Addresses

| Address | Name | Notes |
|---------|------|-------|
| `0x0083` | `ADDR_KIRBY_X_LO` | Kirby 16-bit room/world X low byte (entity slot 0 of 18; stride `0x12`) |
| `0x0095` | `ADDR_KIRBY_X_HI` | Kirby 16-bit room/world X high byte (`0x0083 + 0x12`); `kirby_x = [0x83] \| ([0x95] << 8)` |
| `0x00B9` | `ADDR_KIRBY_Y_LO` | Kirby 16-bit room/world Y low byte (entity slot 0 of 18; stride `0x12`) |
| `0x00CB` | `ADDR_KIRBY_Y_HI` | Kirby 16-bit room/world Y high byte (`0x00B9 + 0x12`); `kirby_y = [0xB9] \| ([0xCB] << 8)` |
| `0x00DD` | `ADDR_SCROLL_X_LO` | Camera horizontal scroll low byte |
| `0x00DE` | `ADDR_SCROLL_X_HI` | Camera horizontal scroll high byte |
| `0x00DF` | `ADDR_SCROLL_Y_LO` | Camera vertical scroll low byte |
| `0x00E0` | `ADDR_SCROLL_Y_HI` | Camera vertical scroll high byte |
| `0x055C` | `ADDR_GAME_SUBMODE` | `0x00` on initial hub load, `0x02` during gameplay & post-stage hub return |
| `0x055E` | `ADDR_ROOM_ID` | Global room ID (see table below) |
| `0x0562` | `ADDR_ROOM_ID_MIRROR` | Mirror / target room ID |
| `0x056B` | `ADDR_DOOR_A` | Door/warp index A — flips on frame 0 when Kirby presses `UP` on a door (30f before `0x055E` changes) |
| `0x056C` | `ADDR_DOOR_B` | Door/warp index B — flips on frame 0 when Kirby presses `UP` on a door |
| `0x0593` | `ADDR_SCORE_LO` | Score units (x10 displayed) |
| `0x0596` | `ADDR_HP_MAX` | Kirby max HP (`47` = 6 bars * 8 - 1) |
| `0x0597` | `ADDR_HP` | Kirby current HP (`47`=6 bars, `39`=5, `31`=4, `23`=3, `15`=2, `7`=1, `0`/`0xFF`=dead) |
| `0x0599` | `ADDR_LIVES` | Kirby reserve lives (starts at `4`) |
| `0x05E1` | `ADDR_KIRBY_ACTION` | Kirby state (`0x00`=idle, `0x01`=walk, `0x04`=inflated/fly, `0x05`=stage spawn drop, `0x09`=inhale) |
| `0x05E3` | `ADDR_ABILITY` | Current copy ability (`0xFF`=Normal) |

> **Trap:** `0x006A` / `0x006C` are scratch screen-coordinate registers that get overwritten
> by enemy/particle updates. Always use `0x0083`/`0x0095` and `0x00B9`/`0x00CB` for Kirby's
> true position.

## Verified Room IDs (`0x055E`)

| Room ID | Area |
|---------|------|
| `0x00` | World 1: Vegetable Valley Hub |
| `0x2A` | Universal end-of-stage Goal / Bonus Jump trampoline room (`ROOM_GOAL_BONUS`) |
| `0x2B` | Stage 1-1 Room 1 |
| `0x2C` | Stage 1-1 Room 2 |
| `0x2D` | Stage 1-1 Room 3 (Goal Door -> `0x2A`) |
| `0x2F` | Stage 1-2 Room 1 (Warp Star at `wx ~ 900, wy ~ 88`) |

## Still To Map (Next Session)

- Warp Star instant-ride flag (on frame 0 of touching a Warp Star in `0x2F` and Hub Warp Stars)
- Boss / mid-boss HP bar address (verify at Poppy Bros Sr. in 1-2 and Whispy Woods in World 1 Boss)
- World 2–7 Hub room IDs and Fountain of Dreams (King Dedede / Nightmare Orb / Nightmare Wizard / Credits flags)
