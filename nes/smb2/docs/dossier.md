# Super Mario Bros. 2 (NES, USA) — Dossier

Primary sources:
- [Xkeeper0/smb2 disassembly](https://github.com/Xkeeper0/smb2) (`src/ram.asm`, `src/defs.asm`, `src/prg-c-d.asm`, `src/prg-e-f.asm`)
- Data Crystal SMB2 RAM map & StrategyWiki / speedrun.com Any% warp route notes
- Verified in-process against `fceumm_fast_libretro.so` (`Super Mario Bros. 2.nes`, SHA-256 `6ca47e9da206914730895e45fef4f7393e59772c1c80e9b9befc1a01d7ecf724`)

## 1. Shortest Clean Any% Warp Route (10 Stages)

SMB2 has 4 Warp Zones (`1-3 → W4`, `3-1 → W5`, `4-2 → W6`, `5-3 → W7`).
The shortest Clean Any% path uses **1-3 → World 4** and **4-2 → World 6**, clearing **10 stages** total (skipping Worlds 2, 3, and 5, as well as Mouser, Fryguy, and Clawgrip):

| # | Stage | `CurrentLevel` (`$0531`) | Best Character | Key Objective / Shortcut |
|---|---|---|---|---|
| 1 | **1-1** | `0` | Princess (`1`) or Toad (`2`) | Drop down cave, climb vine/door, POW/enemies, Pink Birdo (3 eggs) → Crystal → Hawkmouth |
| 2 | **1-2** | `1` | Princess (`1`) | Pidgit's Magic Carpet over pit, Key + Phanto or bombable wall shortcut, Pink Birdo (3 eggs) → Hawkmouth |
| 3 | **1-3** | `2` | Princess (`1`) | Cross bridge to castle exterior, pull Magic Potion just before door, carry past door to lone jar, enter Subspace & press Down on jar → **WARP TO WORLD 4** |
| 4 | **4-1** | `9` | Princess (`1`) or Luigi (`3`) | Ice overworld, pull Rocket in grass → autoscroll/ice run straight to Hawkmouth (no Birdo!) |
| 5 | **4-2** | `10` | Princess (`1`) | Beezo sky run, ride whales, grab Magic Potion near end of whales, enter Subspace at lone jar on island → **WARP TO WORLD 6** |
| 6 | **6-1** | `15` | Toad (`2`) or Princess (`1`) | Desert jars (one specific jar has the Key), unlock door, Red Birdo (3 hits) → Hawkmouth |
| 7 | **6-2** | `16` | Princess (`1`) | Very short Albatoss ride right → Green Birdo (3 mushroom blocks) → Hawkmouth |
| 8 | **6-3** | `17` | Princess (`1`) | **Quicksand shortcut** right at start drops into hidden underground door leading almost directly to ladder + Tryclyde (3 mushroom blocks) → Hawkmouth |
| 9 | **7-1** | `18` | Princess (`1`) | Ride Albatoss / ladders / rocket to cloud castle → Red Birdo (3 hits) → Hawkmouth |
| 10 | **7-2** | `19` | Toad (`2`) or Princess (`1`) | Castle conveyor/Sparks, Birdo key + Phanto, **Hawkmouth Boss** (3 mushroom blocks), **Wart** (feed 6 vegetables from machine while mouth open) → Release Subcons → Contributor Screen → Mario Sleeping / Cast Roll / THE END |

Note: Character can be freely chosen on the Character Select screen before **every** stage:
- `0` Mario (balanced)
- `1` Princess Toadstool (90-frame float — trivially crosses chasms, whales, spikes, and enemies)
- `2` Toad (fastest plucking/digging and fastest carrying speed — great for Wart and sand digging)
- `3` Luigi (highest jump)

## 2. Verified RAM Map (`[emulator-verified]` vs `[sourced]`)

### Core Game / Mode / Level
| Addr | Symbol | Meaning | Status |
|---|---|---|---|
| `$0100` | `Stack100` | `$40`=Menu/CharSelect/Bonus, `$80`=Transition/Loading, `$C0`=Active Gameplay, `$41`=Pause | `[emulator-verified]` |
| `$04EC` | `GameMode` | `0`=InGame, `1`=TitleCard, `2`=GameOver, `3`=BonusChance, `4`=Warp | `[emulator-verified]` |
| `$0635` | `CurrentWorld` | `0`..`6` (World 1..7) | `[emulator-verified]` |
| `$0531` | `CurrentLevel` | `0`=1-1 .. `19` (`$13`)=7-2 | `[emulator-verified]` |
| `$0532` | `CurrentLevelArea` | Active area index (`0`..`9`) inside level | `[emulator-verified]` |
| `$0533` | `CurrentLevelEntryPage` | Entry page for current area | `[sourced]` |
| `$0534` | `TransitionType` | `0`=Reset, `1`=Door, `2`=Jar, `3`=Vine, `4`=SubSpace, `5`=Rocket | `[sourced]` |
| `$0535` | `CurrentLevelPage` | Current page index | `[sourced]` |
| `$053F` | `CurrentLevelPages` | Number of pages in current area | `[sourced]` |
| `$00EC` | `IsHorizontalLevel` | `1`=Horizontal scroll, `0`=Vertical scroll | `[sourced]` |
| `$0627` | `DoAreaTransition` | Non-zero triggers area transition | `[sourced]` |
| `$0628` | `InSubspaceOrJar` | `0`=Normal, `1`=Jar, `2`=Subspace | `[emulator-verified]` |
| `$04EE` | `InJarType` | `0`=None, non-zero in jar | `[sourced]` |
| `$06F3` | `GameMilestoneCounter` | `0`=Title, `1`=Main game + FreeSubcons, `2`=ContributorScene, `3`=MarioSleepingScene (Cast Roll + THE END) | `[sourced]` |

### Player State & Kinematics
| Addr | Symbol | Meaning | Status |
|---|---|---|---|
| `$0014` / `$0028` | `PlayerXHi` / `PlayerXLo` | World X = `XHi*256 + XLo` | `[emulator-verified]` |
| `$001E` / `$0032` | `PlayerYHi` / `PlayerYLo` | World Y = `YHi*256 + YLo` (horizontal: `YHi=0`, vertical: `YHi` is vertical page!) | `[emulator-verified]` |
| `$003C` / `$0046` | `PlayerXVelocity` / `PlayerYVelocity` | Signed 8-bit X/Y velocities | `[emulator-verified]` |
| `$0050` | `PlayerState` | `0`=Normal, `1`=Climbing, `2`=Lifting, `3`=ClimbAreaTrans, `4`=DownJar, `5`=ExitJar, `6`=HawkmouthEating, `7`=Dying, `8`=ChangingSize | `[emulator-verified]` |
| `$005A` | `PlayerCollision` | Bitfield: R=1, L=2, D=4, U=8, Damage=16 | `[sourced]` |
| `$0085` | `DamageInvulnTime` | Post-damage invulnerability countdown | `[sourced]` |
| `$008F` | `CurrentCharacter` | `0`=Mario, `1`=Princess, `2`=Toad, `3`=Luigi | `[emulator-verified]` |
| `$0099` | `PlayerInAir` | Non-zero when airborne | `[sourced]` |
| `$009A` | `PlayerDucking` | Non-zero when crouching | `[sourced]` |
| `$009C` | `HoldingItem` | `1` if carrying an object | `[emulator-verified]` |
| `$009D` | `PlayerDirection` | `0`=Left, `1`=Right | `[sourced]` |
| `$042D` | `ObjectBeingCarriedIndex` | Entity slot index (`0..8`) of held item | `[sourced]` |
| `$04B2` | `PlayerRidingCarpet` | Non-zero when riding Pidgit carpet | `[sourced]` |
| `$04C2` | `PlayerHealth` | `$0F`=1HP, `$1F`=2HP, `$2F`=3HP, `$3F`=4HP | `[emulator-verified]` |
| `$04C7` | `PlayerInRocket` | Non-zero while riding Rocket | `[sourced]` |
| `$04C9` | `JumpFloatTimer` | Princess float timer remaining | `[sourced]` |
| `$04CA` | `CrouchJumpTimer` | Super-jump charge timer (`>= 60` = charged!) | `[sourced]` |
| `$04ED` | `ExtraLives` | Remaining lives | `[emulator-verified]` |
| `$04B0` | `KeyUsed` | Key unlock flag | `[sourced]` |

### Active Entity Table (9 slots: `i = 0..8`)
| Base Addr | Symbol | Meaning | Status |
|---|---|---|---|
| `$0015 + i` / `$0029 + i` | `ObjectXHi` / `ObjectXLo` | Entity world X | `[emulator-verified]` |
| `$001F + i` / `$0033 + i` | `ObjectYHi` / `ObjectYLo` | Entity world Y | `[emulator-verified]` |
| `$0051 + i` | `EnemyState` | `0`=Inactive, `1`=Alive, `2`=Dead, `3`=Fizzle, `4`=Exploding, `5`=Smoke, `6`=Sand, `7`=Sinking | `[emulator-verified]` |
| `$0090 + i` | `ObjectType` | `Enemy_*` enum (`$1C`=Birdo, `$1E`=Egg, `$1F`=Tryclyde, `$2C`=Wart, `$2D`=HawkmouthBoss, `$34`=VegWart, `$38`=Rocket, `$39`=MushBlock, `$3C`=SubspaceDoor, `$3D`=Key, `$3E`=Potion, `$41`=Carpet, `$42/$43`=Hawkmouth, `$44`=CrystalBall, `$4A`=VegThrower) | `[emulator-verified]` |
| `$0465 + i` | `EnemyHP` | Remaining hits for Birdo (3→0), Tryclyde (3→0), HawkmouthBoss (3→0), Wart (6→0) | `[emulator-verified]` |

### Boss / Goal / Subspace / Ending Flags
| Addr | Symbol | Meaning | Status |
|---|---|---|---|
| `$04B4` | `HawkmouthClosing` | Set to `1` as Hawkmouth eats player at level end | `[emulator-verified]` |
| `$04B5` | `CrystalAndHawkmouthOpenSize` | `0` until Crystal grabbed, opens up to `0x30`, closes to `0` on entry | `[emulator-verified]` |
| `$04B7` | `SubspaceTimer` | Remaining frames in Subspace | `[sourced]` |
| `$04B8` | `BossBeaten` | Non-zero after defeating Wart (or boss clear) | `[sourced]` |
| `$0606` | `MusicPlaying2` | `$04` = `Music2_EndingAndCast` | `[sourced]` |
| `$06F7` | `BackgroundCHR1` | `$4C..$4F` = Ending Cast Roll, `$50..$7C` = Mario Sleeping | `[sourced]` |
| `$6000-$70FF` (SRAM offset `$0800-$18FF`) | `DecodedLevelData` | Decoded 16x15 tile grid per page for current area! | `[sourced]` |

## 3. Control & Mechanics Quirks

1. **Pulling / Picking Up (`B`)**: Stand over grass (`$43..$4C`), mushroom block (`$69`), or ride on top of an enemy/egg (`EnemyState=1`) and press `B` (rising edge!) to pluck/lift. Release and press `B` again to throw. Holding `B` while running gives faster run speed.
2. **Entering Doors & Jars**:
   - **Door**: Stand in front of door (`$50/$51/$52/$56/$83`, or Subspace door `$3C`) and press `UP`.
   - **Jar**: Stand directly centered on top of jar (`$6F`/`$73`) and press `DOWN`.
   - **Warp Jar**: Throw Magic Potion (`$3E`) near the warp jar, press `UP` on the Subspace door (`$3C`) to enter Subspace (`InSubspaceOrJar == 2`), then jump onto the jar and press `DOWN`! GameMode transitions to `4` (Warp) and loads the target World.
   - **Note on Subspace mirroring**: Inside Subspace, the screen is horizontally mirrored relative to the overworld screen!
3. **Super Jump**: Hold `DOWN` for ~60 frames (`CrouchJumpTimer >= 60`) until character flashes, then press `A` for a much higher vertical jump.
4. **Princess Float**: Hold `A` at jump apex (or press/hold `A` in midair) to glide horizontally for ~90 frames (`JumpFloatTimer`).
5. **Bonus Chance**: Between stages, if coins (`$062B`) == 0, Bonus Chance is skipped automatically (`NO BONUS`) — huge time saver! Avoid picking up Subspace coins unless extra lives are needed.
6. **Character Select**: After Title Screen (`START` on Title), press `LEFT`/`RIGHT` to highlight character (`0`=Mario, `1`=Princess, `2`=Toad, `3`=Luigi) and press `A` (or `START`) to start stage.
7. **Core Parity**: `fceumm_fast_libretro.so` verified bit-identical to `stable-retro` `fceumm` for 3,000 frames from power-on.
