# Super Street Fighter II (SNES) — Verified WRAM Map

All offsets are in SNES WRAM bank `$7E:0000` (matching `fastcore` `env.wram` and
`stable-retro` `env.data.memory.blocks[0x7E0000]`). Verified against both
`SuperStreetFighterII-Snes` (`roms/Super Street Fighter II - The New Challengers.smc`)
and bit-exact `fastcore` (`skip_dsp=True`) parity checks (`0` WRAM diffs over
full 61,428-frame cold-boot replay).

## Combat & Player Structs

P1 and P2 fighter structs are separated by `0x240` bytes:

| Field | P1 WRAM | P2 WRAM | Type | Notes |
|-------|---------|---------|------|-------|
| Health | `0x0636` | `0x0876` | `u8` | Max `176` (`0xB0`); overkill wraps to `0xFF` (`255`) |
| Position X | `0x0617` | `0x0857` | `<u2` | Horizontal stage coordinate |
| Position Y | `0x061A` | `0x085A` | `<u2` | Vertical stage coordinate |
| Active flag | `0x05E9` | `0x0829` | `u8` | Fighter active state |
| Hit flag | `0x0594` | `0x07D4` | `u8` | Hit registration |
| Victory pose | `0x06AA` | `0x08EA` | `u8` | `1` during round victory pose |

## Match, Tournament & Options State

| Field | WRAM | Type | Notes |
|-------|------|------|-------|
| Continues used | `0x05C6` | `u8` | `0` for no-continue run |
| Difficulty | `0x18BB` | `u8` | `0..7` (`3` = default 4 stars Normal; 3+ unlocks full ending & credits) |
| Current battle | `0x18BC` | `u8` | `0..11` (Battle 01 through Battle 12 M. Bison) |
| Round over flag | `0x18C5` | `u8` | Non-zero once round KO / decision is latched |
| Match ending P2 | `0x18CA` | `u8` | P2 match-end latch |
| Match ending P1 | `0x18CB` | `u8` | P1 match-end latch |
| Round counter | `0x18CC` | `u8` | Round index within current battle |
| Round timer | `0x1929` | `BCD u8` | `0x99` down to `0x00` in fights; `0x40..0x00` in Bonus Stages |

## Default SNES Controls (6-Button)

- `Y`: Light Punch (`LP`)
- `X`: Medium Punch (`MP`)
- `L`: Heavy Punch (`HP`)
- `B`: Light Kick (`LK`)
- `A`: Medium Kick (`MK`)
- `R`: Heavy Kick (`HK`)
