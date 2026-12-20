# RAM map — Mega Man 2 (NES)

Verified live across full cold power-on M7 clear (all 8 Robot Masters + Wily 1–6 + Ending/Credits, 2026-12-18).
`fceumm` exposes system WRAM `0x0000–0x07FF`.

## Camera & position

| Addr | Name | Notes |
|------|------|-------|
| `$001B` | Camera state | `$00` idle, `$01` horizontal scroll, `$02` freeze / door / vertical transition start, `$80` vertical scroll |
| `$001F` | Camera X | Fine horizontal scroll (`0..255`) |
| `$0020` | Camera X screen | Current room/screen index (increments across horizontal and vertical room transitions) |
| `$0022` | Camera Y | Fine vertical scroll |
| `$0029` | PRG bank | `14` in-stage gameplay, `13` weapon pause menu and Ending / Staff Credits |
| `$002A` | Stage / cursor | Menu: cursor (`0` Wily, `1` Bubble, `2` Air, `3` Quick, `4` Wood, `5` Crash, `6` Flash, `7` Metal, `8` Heat). In-stage: `0` Heat, `1` Air, `2` Wood, `3` Bubble, `4` Quick, `5` Flash, `6` Metal, `7` Crash, `8..13` Wily 1..6. Credits: `5` (`prg_bank == 13`). |
| `$002C` | `zmegaman_status` | Pose SM: `0` stand/beam, `1` dying, `2` ladder, `3/6/7` jump/fall, `4/5` run, `8` knockback, `11` (`$0B`) Wily 5 teleporter beam-out |
| `$0032` | Tile under feet | `0` air, `1` solid, `2` ladder, `3` spikes/instadeath, `5` conveyor |
| `$003D` | Is shooting | Non-zero while firing |
| `$0440` | Mega Man screen | Object slot 0 screen ID (`wx = ram[0x440]*256 + ram[0x460]`) |
| `$0460` | Mega Man X | Screen-relative X; object slot 0 |
| `$04A0` | Mega Man Y | Screen-relative Y; wraps `240..255` when jumping/climbing slightly above top edge |

## Life, combat & boss state

| Addr | Name | Notes |
|------|------|-------|
| `$06C0` | Mega Man HP | `0..28` (`0x1C` full) |
| `$06C1` | Boss HP | `0..28` (`0x1C` full); Wily Machine 2 refills `0 -> 28` for Phase 2 |
| `$06C2–$06E1` | Enemy / turret HP slots | Slots `1..31`; in Wily 4 Boobeam Trap, barriers & turrets start at `20` (`0x14`) |
| `$00A8` | Lives | Starts at `3` |
| `$00A7` | E-tanks | `0..4` |
| `$004B` | Invuln timer | Counts down 1/frame |
| `$00B1` | Boss AI phase | Non-zero during active boss encounter |
| `$00B3` | Boss type | In Wily 5 Boss Rush (`scr=25`), matches Robot Master stage ID (`0` Heat .. `7` Crash) |
| `$00CB` | Difficulty | `0` = NORMAL (default), `1` = DIFFICULT |

## Weapons & items

| Addr | Name | Notes |
|------|------|-------|
| `$009A` | Unlocked weapons | Bitmask: `$01` Atomic Fire, `$02` Air Shooter, `$04` Leaf Shield, `$08` Bubble Lead, `$10` Quick Boomerang, `$20` Time Stopper, `$40` Metal Blade, `$80` Crash Bomber (`0xFF` = all 8) |
| `$009B` | Unlocked items | Bitmask: `$01` Item-1 (Heat), `$02` Item-2 (Air), `$04` Item-3 (Flash) (`0x07` = all 3) |
| `$009C–$00A3` | Weapon ammo | Max `28`: `$9C` Heat, `$9D` Air, `$9E` Wood, `$9F` Bubble, `$A0` Quick, `$A1` Flash, `$A2` Metal, `$A3` Crash |
| `$00A4–$00A6` | Item ammo | Max `28`: `$A4` Item-1, `$A5` Item-2, `$A6` Item-3 |
| `$00A9` | Equipped weapon | `0` Buster, `1` Heat, `2` Air, `3` Wood, `4` Bubble, `5` Quick, `6` Flash, `7` Metal, `8` Crash, `9` Item-1, `10` Item-2, `11` Item-3 |

Stage-select grid (`$002A` on Stage Select):

```
1 Bubble   2 Air     3 Quick
8 Heat     0 Wily    4 Wood
7 Metal    6 Flash   5 Crash
```

## Object slots (`0..31`)

Parallel arrays of 32 slots (`i=0` Mega Man, `i=1` boss, `i=2..8` player projectiles/items, `i=16..31` enemies/platforms/capsules):

| Addr | Name | Notes |
|------|------|-------|
| `$0400+i` | Object type | `53` Crash Bomber blast, `56` Item-1 platform, `18` Wily 4 rail lift, `87` Boobeam Crash Barrier, `109` Boobeam Turret, `110` Boobeam bullet, `114` Wily Machine 2 |
| `$0420+i` | Flags | bit7 `$80` exists, bit6 `$40` facing right, bit5 `$20` invisible, bit4 `$10` appearing block |
| `$0440+i` | Object screen | Matches screen ID |
| `$0460+i` | Object X | Screen-relative X |
| `$04A0+i` | Object Y | Screen-relative Y |
| `$04E0+i` | `aobject_tsa` | Appearing-block solid type or enemy AI timer |
| `$0600/$0640+i` | Object X/Y speed | Signed motion |

### Wily 4 Boobeam Trap (`stage=11, scr=38`) exact slots
- Turrets (`type=109`): slots `20` `(20,96)`, `21` `(68,48)`, `22` `(172,64)`, `23` `(236,112)`, `24` `(236,176)`
- Crash Barriers (`type=87`): slots `25` `(200,111)`, `26` `(184,175)`, `27` `(136,143)`, `28` `(120,47)`, `29` `(56,95)`

### Wily 5 Teleporter Hub (`stage=12, scr=24` / final hub `scr=40`)
- Pods: Heat `(32,68) bt=0`, Air `(32,132) bt=1`, Wood `(32,196) bt=2`, Bubble `(104,196) bt=3`, Quick `(152,196) bt=4`, Flash `(224,68) bt=5`, Metal `(224,132) bt=6`, Crash `(224,196) bt=7`.
- After all 8 bosses are cleared, hub transitions to `scr=40` and 9th pod opens at top-center `(128,68)` → Wily Machine 2 (`scr=41`).

### Ending / Staff Credits predicate
After Wily 6 Alien (`stage=13, scr=31`) hits `boss_hp == 0`, the ending progresses through Dr. Wily surrendering (`scr=32`, +2000f), Mega Man walking through the four seasons (`prg_bank=13, stage=5`), the helmet on the green hill (+6000f), full Staff Credits, `THANK YOU FOR PLAYING...` (+12400f), and `PRESENTED BY CAPCOM U.S.A.` (+13000f):
`prg_bank == 13 and stage == 5 and weapons == 0xFF and items == 0x07 and boss_hp == 0 and player_hp > 0`.
