# Mega Man 2 (NES) — Full-Game Dossier (M7 Clean Any%)

ROM: `Mega Man II.nes` (US release, MMC1, 256 KB PRG).
Difficulty: **NORMAL** (`$00CB == 0`, default title selection — legal Clean Any%, double boss damage vs Difficult).
Contract: Bronze / Clean from cold power-on (`retro.State.NONE`), 0 RAM writes, 0 mid-run state loads, pure 9-button NES controller actions `(N, 9)` `int8`.

## Verified WRAM Map (`$0000–$07FF`)

| Addr | Name | Notes |
|------|------|-------|
| `$001B` | `camera_state` | `0` idle, `1` horizontal scroll, `2` freeze / boss door scroll, `$80` vertical scroll |
| `$001F` | `camera_x` | Fine horizontal scroll (`0..255`) |
| `$0020` | `camera_x_screen` | Current screen/room index in stage (`0, 1, 2, ...`, increments across both horizontal and vertical screen transitions) |
| `$0022` | `camera_y` | Fine vertical scroll |
| `$0029` | `prg_bank` | Active PRG bank (`14` in-stage gameplay, `13` weapon pause menu) |
| `$002A` | `stage_or_cursor` | On stage select: cursor (`0` Wily, `1` Bubble, `2` Air, `3` Quick, `4` Wood, `5` Crash, `6` Flash, `7` Metal, `8` Heat). In-stage: stage ID (`0` Heat, `1` Air, `2` Wood, `3` Bubble, `4` Quick, `5` Flash, `6` Metal, `7` Crash, `8..13` Wily 1..6) |
| `$002C` | `megaman_status` | Pose state machine (`0` stand/beam, `2` ladder, `3/6/7` jump/fall, `4` run, `8` knockback) |
| `$0032` | `tile_feet` | Tile under feet (`0` air, `1` solid, `2` ladder, `3` spikes/death, `5` conveyor, ...) |
| `$003D` | `is_shooting` | Non-zero while firing |
| `$004B` | `invuln_timer` | Counts down 1/frame after taking damage |
| `$009A` | `weapons_unlocked` | Bitmask: `$01` Atomic Fire, `$02` Air Shooter, `$04` Leaf Shield, `$08` Bubble Lead, `$10` Quick Boomerang, `$20` Time Stopper, `$40` Metal Blade, `$80` Crash Bomber |
| `$009B` | `items_unlocked` | Bitmask: `$01` Item-1 (Heat), `$02` Item-2 (Air), `$04` Item-3 (Flash) |
| `$009C–$00A3` | `weapon_ammo[0..7]` | Max `28` (`0x1C`): `$9C` Heat, `$9D` Air, `$9E` Wood, `$9F` Bubble, `$A0` Quick, `$A1` Flash, `$A2` Metal, `$A3` Crash |
| `$00A4–$00A6` | `item_ammo[0..2]` | Max `28` (`0x1C`): `$A4` Item-1, `$A5` Item-2, `$A6` Item-3 |
| `$00A7` | `e_tanks` | E-tank count (`0..4`) |
| `$00A8` | `lives` | Remaining lives (starts at `3`) |
| `$00A9` | `equipped_weapon` | Active weapon ID (`0` Buster, `1` Heat, `2` Air, `3` Wood, `4` Bubble, `5` Quick, `6` Flash, `7` Metal, `8` Crash, `9` Item-1, `10` Item-2, `11` Item-3 — verified live on weapon switch) |
| `$00B1` | `boss_ai_phase` | Boss AI state / phase (non-zero during active boss fight) |
| `$00B3` | `boss_type` | Boss ID / room flag |
| `$00CB` | `difficulty` | `0` = NORMAL, `1` = DIFFICULT |
| `$0400+i` | `obj_type` | Object type (`i=0` Mega Man, `i=1` boss in boss rooms) |
| `$0420+i` | `obj_flags` | Bit 7 (`$80`) exists, bit 6 (`$40`) facing right, bit 5 (`$20`) invisible, bit 4 (`$10`) appearing block |
| `$0440+i` | `obj_screen` | Object screen ID (`$0440` = Mega Man screen ID) |
| `$0460+i` | `obj_x` | Object screen-relative X (`$0460` = Mega Man X) |
| `$04A0+i` | `obj_y` | Object screen-relative Y (`$04A0` = Mega Man Y) |
| `$06C0` | `player_hp` | Mega Man HP (`0..28`) |
| `$06C1` | `boss_hp` | Boss HP (`0..28`) |
| `$06C2–$06E1` | `enemy_hp` | Regular enemy HP slots |

## Optimal Route (Normal Mode Any%)

1. **Metal Man** (Stage `6`, cursor `7`: LEFT, DOWN) — Buster (2 dmg/hit). Grants **Metal Blade** (`$009A |= $40`), 8-way aimable, 4 shots/pip.
2. **Wood Man** (Stage `2`, cursor `4`: RIGHT) — Metal Blade shreds stage & Wood Man (4 dmg/hit). Grants **Leaf Shield** (`$009A |= $04`).
3. **Air Man** (Stage `1`, cursor `2`: UP) — Metal Blade for stage; **Leaf Shield** destroys Air Man in 2 hits! Grants **Air Shooter** + **Item-2** (`$009B |= $02`).
4. **Crash Man** (Stage `7`, cursor `5`: DOWN, RIGHT) — Metal Blade for stage; **Air Shooter** destroys Crash Man in 2–3 hits! Grants **Crash Bomber** (`$009A |= $80`).
5. **Flash Man** (Stage `5`, cursor `6`: DOWN) — Metal Blade destroys Flash Man in 4 hits! Grants **Time Stopper** + **Item-3** (`$009B |= $04`).
6. **Quick Man** (Stage `4`, cursor `3`: UP, RIGHT) — Time Stopper halves Quick Man HP (28→14), **Crash Bomber** finishes him in 2 hits! Grants **Quick Boomerang** (`$009A |= $10`).
7. **Bubble Man** (Stage `3`, cursor `1`: UP, LEFT) — **Metal Blade** destroys Bubble Man in 4 hits! Grants **Bubble Lead** (`$009A |= $08`).
8. **Heat Man** (Stage `0`, cursor `8`: LEFT) — **Item-2** flies directly over the entire Yoku block lava pit; **Bubble Lead** destroys Heat Man in 3 hits! Grants **Atomic Fire** + **Item-1** (`$009B |= $01`).
9. **Wily Stage 1** (Stage `8`) — Item-1/Item-3 climb + Item-2 gap skip → **Mecha Dragon** (Quick Boomerang / Atomic Fire).
10. **Wily Stage 2** (Stage `9`) — Item-2 spike skips → **Picopico-kun** (Metal Blade / Bubble Lead).
11. **Wily Stage 3** (Stage `10`) — **Guts Tank** (Quick Boomerang / Atomic Fire).
12. **Wily Stage 4** (Stage `11`) — Conserve **Crash Bomber** (full 28 energy = 7 shots) → **Boobeam Trap** (Crash Bomber ONLY: 2 barrier walls + 5 turrets = 7 shots, use Item-1/Item-3 for height).
13. **Wily Stage 5** (Stage `12`) — **Boss Rush** (all 8 Robot Masters via weaknesses) → **Wily Machine 2** (Phase 1 Atomic Fire/Metal Blade, Phase 2 Crash Bomber/Quick Boomerang/Bubble Lead). Preserve Bubble Lead energy for Wily 6!
14. **Wily Stage 6** (Stage `13`) — **Alien** (**Bubble Lead ONLY**, 2 dmg/hit = 14 hits on Normal) → **Ending & Staff Credits**!

## Search & Architecture Notes

- Uses `NesFastFactory("MegaMan2-Nes", game_dir=GAME_DIR)` running `fceumm_fast_libretro.so` (~29,500 FPS/core, 2.16 us flat `!FNRAW01` snapshot round-trip).
- `dedup_addrs` in `beam_search` hashes player position, screen, camera, HP, boss HP, and equipped weapon to collapse equivalent paths while preserving distinct combat/ammo states.
- Segment checkpoints saved under `nes/mega_man_2/recordings/segments/` (`*.npz`, `*.state`, `*.json`), chained strictly from cold power-on (`retro.State.NONE`), and finally concatenated and bit-exact verified on both stock `stable-retro` and `fceumm_fast_libretro.so`.
