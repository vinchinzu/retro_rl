# RAM Map — Super Mario Bros. 2 (NES, USA)

Verified against `SuperMarioBros2-Nes` (`fceumm_fast_libretro.so` and `stable-retro`) and cross-referenced with the `Xkeeper0/smb2` disassembly (`src/ram.asm`, `src/defs.asm`) during the full 56,461-frame M7 cold power-on solve.

Note: `make_nes_env` / `stable-retro` exposes a 10 KB RAM buffer where internal 2 KB WRAM (`$0000-$07FF`) occupies offsets `0x0000..0x07FF` and battery-backed cart SRAM (`$6000-$7FFF`) occupies offsets `0x0800..0x27FF`. Hardware `dedup_addrs` in `beam_search` must stay strictly `< 0x0800`.

| Address | Offset | Width | Name | Meaning | Confidence | R/W | Evidence / Consumers |
|---------|--------|-------|------|---------|------------|-----|----------------------|
| `$0014` | `0x0014` | u8 | `PlayerXHi` | Player X page (horizontal rooms) | Verified | R | `ram.py:read_abs_x`, `solver.py` |
| `$001E` | `0x001E` | s8 | `PlayerYHi` | Player Y page (signed; `0xFF` = above screen top) | Verified | R | `ram.py:read_abs_y`, `solver.py` |
| `$0028` | `0x0028` | u8 | `PlayerXLo` | Player X pixel within page | Verified | R | `ram.py:read_abs_x`, `solver.py` |
| `$0032` | `0x0032` | u8 | `PlayerYLo` | Player Y pixel within page | Verified | R | `ram.py:read_abs_y`, `solver.py` |
| `$003C` | `0x003C` | s8 | `PlayerXVelocity` | Horizontal speed | Verified | R | `solver.py:DEDUP_ADDRS_AREA` |
| `$0050` | `0x0050` | u8 | `PlayerState` | `0`=normal, `1`=climb, `2`=climb trans, `3`=down jar, `4`=exit jar, `5`=hawkmouth, `7`=dying | Verified | R | `ram.py`, `solver.py` |
| `$0082` | `0x0082` | u8 | `PlayerStateTimer` | State/scroll timer | Verified | R | `solver.py:DEDUP_ADDRS_AREA` |
| `$0086-$008E` | `0x0086..0x008E` | u8[9] | `ObjectTimer1` | Per-slot entity timers (bomb fuse, boss timers) | Verified | R | `solver.py:DEDUP_ADDRS_AREA` |
| `$008F` | `0x008F` | u8 | `CurrentCharacter` | `0`=Mario, `1`=Princess, `2`=Toad, `3`=Luigi | Verified | R | `ram.py`, `solver.py:build_boot_tape` |
| `$0090-$0098` | `0x0090..0x0098` | u8[9] | `ObjectType` | Entity type IDs (`0x1C`=Birdo, `0x17`=Phanto, `0x2C`=Wart, `0x2D`=HawkmouthBoss, `0x2E`=Tryclyde, `0x3D`=Key, `0x3E`=Potion, `0x3C`=SubspaceDoor, `0x44`=CrystalBall) | Verified | R | `ram.py:read_entities`, `solver.py` |
| `$00A0` | `0x00A0` | u8 | `PlayerInAir` | Non-zero while airborne | Verified | R | `ram.py` |
| `$00A8-$00B0` | `0x00A8..0x00B0` | u8[9] | `ObjectBeingCarriedTimer` | Lifting animation timer per slot | Verified | R | `solver.py:DEDUP_ADDRS_AREA`, `DEDUP_ADDRS_BOSS` |
| `$00B1` | `0x00B1` | u8 | `PlayerDirection` | `0`=left, `1`=right | Verified | R | `solver.py:eval_boss` |
| `$00CA-$00CB` | `0x00CA..0x00CB` | u8[2] | `ScreenYHi/Lo` | Vertical camera scroll position | Verified | R | `solver.py:DEDUP_ADDRS_AREA` |
| `$00EC` | `0x00EC` | u8 | `GameMode` | `0`=in-game, `2`=Bonus Chance, `3`=Game Over, `4`=Warp | Verified | R | `ram.py`, `solver.py` |
| `$00FC-$00FD` | `0x00FC..0x00FD` | u8[2] | `PPUScrollY/XMirror` | PPU scroll mirrors | Verified | R | `solver.py:DEDUP_ADDRS_AREA` |
| `$0100` | `0x0100` | u8 | `Stack100` | Engine mode (`0xC0`=gameplay, `0x80`=transition, `0x40`=menu/ending) | Verified | R | `ram.py:is_gameplay`, `solver.py` |
| `$041B` | `0x041B` | u8 | `PlayerLock` | Non-zero when player inputs are locked (transitions/cutscenes) | Verified | R | `solver.py:advance_area_transition` |
| `$0420` | `0x0420` | u8 | `HoldingItem` | Non-zero when carrying an object | Verified | R | `ram.py`, `solver.py` |
| `$0421` | `0x0421` | u8 | `CarriedObjectIndex` | Entity slot index (`0..8`) of held object | Verified | R | `ram.py`, `solver.py` |
| `$0465-$046D` | `0x0465..0x046D` | u8[9] | `EnemyHP` | Remaining hits for boss/enemy slots (Birdo/Tryclyde=2, HawkmouthBoss=3, Wart=6) | Verified | R | `ram.py:find_boss_hp`, `solver.py:eval_boss` |
| `$04AE` | `0x04AE` | u8 | `AreaInitialized` | Non-zero once area tilemap and entities finished loading | Verified | R | `solver.py:advance_area_transition` |
| `$04B8` | `0x04B8` | u8 | `BossBeaten` | Non-zero once World Boss (Tryclyde/Wart) is defeated (`44` after Wart) | Verified | R | `ram.py`, `solver.py:eval_boss` |
| `$04BD` | `0x04BD` | u8 | `DoorAnimationTimer` | Countdown during door open/close | Verified | R | `solver.py:DEDUP_ADDRS_AREA` |
| `$04C2` | `0x04C2` | u8 | `PlayerHealth` | Health in `0x10`-based nibbles (`(val >> 4) + 1` hearts when alive, `0xFF` dead) | Verified | R | `ram.py:read_hp_hearts` |
| `$04C5` | `0x04C5` | u8 | `CrystalAndHawkmouthOpen` | Non-zero after Crystal Ball pickup (opens Hawkmouth / wakes HawkmouthBoss) | Verified | R | `ram.py`, `solver.py:eval_boss` |
| `$04C6` | `0x04C6` | u8 | `HawkmouthClosing` | Non-zero when Hawkmouth closes on player (stage clear) | Verified | R | `solver.py:eval_boss` |
| `$04DF` | `0x04DF` | u8 | `QuicksandDepth` | Sink depth in quicksand (used in 6-3 shortcut) | Verified | R | `solver.py:DEDUP_ADDRS_AREA` |
| `$04E1` | `0x04E1` | u8 | `InSubspaceOrJar` | `0`=normal, `1`=jar, `2`=Subspace | Verified | R | `solver.py:eval_area` |
| `$04E2` | `0x04E2` | u8 | `SubspaceTimer` | Remaining Subspace countdown | Verified | R | `solver.py:DEDUP_ADDRS_AREA` |
| `$04ED` | `0x04ED` | u8 | `ExtraLives` | Remaining lives (`3` at start and end of zero-death run) | Verified | R | `ram.py`, `solver.py` |
| `$051D-$0530` | `0x051D..0x0530` | u8[20] | `AreaPointersByPage` | 2 bytes/page: `[level_id, (target_area << 4) | target_page]` | Verified | R | Room-graph inspection in 7-2 |
| `$0531` | `0x0531` | u8 | `CurrentLevel` | Stage index `0..19` (`0`=1-1 .. `19`=7-2) | Verified | R | `ram.py:LEVEL_NAMES`, `solver.py` |
| `$0532` | `0x0532` | u8 | `CurrentArea` | Area index within current stage | Verified | R | `ram.py`, `solver.py` |
| `$0533` | `0x0533` | u8 | `IsHorizontalLevel` | `1`=horizontal scroll, `0`=vertical scroll | Verified | R | `solver.py:eval_area` |
| `$0535` | `0x0535` | u8 | `NumberOfPages` | Area length minus 1 | Verified | R | `solver.py:inspect_area`, `eval_boss` |
| `$0606` | `0x0606` | u8 | `MusicPlaying2` | `2`=BossClearFanfare, `4`=EndingAndCast | Verified | R | `ram.py:is_ending`, `solver.py` |
| `$062B` | `0x062B` | u8 | `KeyUsed` | Non-zero after unlocking a locked door | Verified | R | `solver.py:eval_area` |
| `$0635` | `0x0635` | u8 | `World` | World index `0..6` (World 1..7) | Verified | R | `ram.py`, `solver.py` |
| `$06F3` | `0x06F3` | u8 | `GameMilestoneCounter` | `0`=Title, `1`=Main game / FreeSubcons, `2`=ContributorScene, `3`=MarioSleeping / Cast Roll / The End | Verified | R | `ram.py:is_ending`, `solve_game.py` |
| `$06F7` | `0x06F7` | u8 | `BackgroundCHR1` | CHR bank (`0x38`=Contributor, `>=0x4C`=Mario Sleeping / Cast Roll / The End) | Verified | R | `ram.py`, `solve_game.py` |
| `$6000-$6B3F` | `0x0800..0x133F` | u8[12×240] | `DecodedLevelData` | Decoded 15×16 tilemap per page (`0x69`=Mushroom Block, `0x4F/50/51/56`=Doors, `0x6F/74`=Jars, `0x46`=Rocket, `0x49`=Potion, `0x07/17`=Chains) | Verified | R | `solver.py:inspect_area`, `eval_boss` |
