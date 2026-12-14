# Mortal Kombat II (SNES) — Verified WRAM Map

All offsets below are SNES WRAM bank `$7E:0000` offsets (matching `fastcore`
`env.wram` and `stable-retro` `env.data.memory.blocks[0x7E0000]`).
For `stable-retro`'s concatenated `env.get_ram()` buffer, add `GETRAM_OFFSET = 0x2001`.
Verified against `MortalKombatII-Snes` (`roms/Mortal Kombat II.smc`) with
`fastcore` (`skip_dsp=False` required for 0-diff WRAM parity during combat;
`skip_dsp=True` diverges on MK2 due to SPC/DSP register reads).

## Combat & Player Structs

P1 and P2 fighter structs live in high WRAM, separated by `0x1AE` bytes:

| Field | P1 WRAM | P2 WRAM | `get_ram()` P1 / P2 | Notes |
|-------|---------|---------|---------------------|-------|
| Health | `0x2EFC` | `0x30AA` | `0x4EFD` / `0x50AB` | Max `161` (`0xA1`); `0` = KO |
| Rounds won | `0x2F04` | `0x30B2` | `0x4F05` / `0x50B3` | Increments `0 -> 1 -> 2` per match |
| Character / state byte | `0x2F0A` | `0x30B8` | `0x4F0B` / `0x50B9` | Fighter identifier/state |
| P1 sprite screen X | `0x1642` | — | `0x3643` | OAM/sprite horizontal position |

> **Warning**: Low-WRAM `0x020A` and `0x020E` are transitional bytes — **not**
> health.

## Tournament, Options & Round State

| Field | WRAM | Type | Notes |
|-------|------|------|-------|
| Fatality timer | `0x0232` | `u8` | `FINISH HIM!` countdown (`data.json`: `fatality_timer`) |
| Tower match index | `0x3270` | `u8` | 0-indexed progression up the arcade Battle Plan |
| Difficulty level | `0x3278` | `u8` | `0` = Very Easy, `1` = Easy, `2` = Medium (default), `3` = Hard, `4` = Very Hard |
| Stage / arena index | `0x3286` | `u8` | Current arena/stage ID |

## Default SNES Controls

- `Y`: High Punch (`HP`) — `D+Y` = Uppercut
- `B`: Low Punch (`LP`)
- `X`: High Kick (`HK`) — `U+Forward+X` = Jump Kick
- `A`: Low Kick (`LK`) — `Back+A` = Sweep
- `R` / `L`: Block
- Liu Kang Specials: `F, F, HP` (High Fireball), `F, F, LP` (Low Fireball), `F, F, HK` (Flying Kick)
