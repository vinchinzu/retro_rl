# RAM Map — Super Mario Bros. 3 (NES)

`stable-retro` `env.get_ram()` returns `10240` uint8 bytes:
- `ram[0x0000:0x0800]`: NES internal RAM `$0000–$07FF`
- `ram[0x0800:0x2800]`: Cartridge WRAM `$6000–$7FFF` (CPU `addr` → index `addr - 0x5800`)

All helpers live in `nes/smb3/route/ram_extra.py` and `nes/smb3/ram.py`.

## Core Player / Physics (`$0000–$00FF`)

```text
0x0012  Horz_Scroll_Hi     # camera X high byte (scroll_x = ram[0x12]*256 + ram[0xFD])
0x0014  Level_ExitToMap    # non-zero when exiting stage back to map
0x0075  Player_XHi         # screen page in level (0..15); also map Y on overworld!
0x0077  Map_Screen         # World 8 overworld screen index (0..3)
0x0078  World_Map_Y        # map Y / dual-use
0x0079  World_Map_X        # map X
0x007B  World_Map_Move     # remaining map-walk pixels (0 = idle)
0x0087  Player_YHi         # signed i8 (0=upper, 1=lower, 0xFF=above top of level)
0x0090  Player_X           # player X low byte (player_x = ram[0x75]*256 + ram[0x90])
0x00A2  Player_Y           # player Y low byte (player_y = s8(ram[0x87])*256 + ram[0xA2])
0x00BD  Player_XVel        # signed i8 horizontal velocity
0x00CE  Player_IsDying     # == 1 ONLY is true death! Other nonzero values (e.g. 44..2, 130, 12)
                           # occur during Mushroom grow/shrink countdowns and door/pipe fades!
0x00CF  Player_YVel        # signed i8 vertical velocity
0x00D8  Player_InAir       # 0 = grounded, non-zero = airborne
0x00E5  Map_Tile           # overworld tile under Mario ($BC = pipe, $CC = Bowser's Castle)
0x00ED  Player_Suit        # 0=Small, 1=Big, 2=Fire, 3=Raccoon, 4=Frog, 5=Tanooki, 6=Hammer
0x00FC  Vert_Scroll        # vertical camera scroll
0x00FD  Horz_Scroll        # camera X low byte
```

## Objects & Bosses

```text
0x0076..0x007D  Objects_XHi (slots 0..7)
0x0091..0x0098  Objects_XLo (slots 0..7)
0x0088..0x008F  Objects_YHi (slots 0..7, signed i8; Bowser is slot 4, hits bottom at Y=1024)
0x00A3..0x00AA  Objects_YLo (slots 0..7)
0x0657..0x065E  Objects_State (2 = active enemy)
0x066E..0x0675  Objects_Var5 (Boom Boom hit counter)
```

## Timers / Power / Meta (`$0300–$07FF`)

```text
0x03DD  Player_Power       # P-meter (0x00..0x7F; 0x7F = full P-speed / flight ready)
0x0552  Player_Invuln      # post-hit invulnerability frames
0x0559  ADDR_AUTO_CONTROL  # non-zero during goal card / cutscene auto-walk
0x0566  P_Switch_Blue      # Blue P-switch timer
0x0567  P_Switch_Silver    # Silver P-switch timer (World 8 Fortress secret boss door)
0x056E  Player_FlyTime     # remaining Raccoon flight timer
0x0577  Player_Grow        # suit change animation timer
0x0578  Player_PipeMove    # non-zero when entering/exiting pipe or door
0x057A  Player_InPipe      # pipe/door transition state
0x0588  Player_Behind      # white-block behind-scenery timer (starts at 255 in 1-3)
0x05EE..0x05F0  Level_Timer_Digits (hundreds, tens, ones; 0,0,0 after Bowser timer bonus)
0x0715..0x0717  Score (3-byte)
0x0727  World_Num          # 0=World 1 .. 7=World 8, 8=Warp Zone
0x0729  Map_Operation      # 0x0D = controllable on overworld map
0x0736  Player_Lives       # Mario lives
0x0746  Map_Power_Disp     # Overworld suit display
```

## Cartridge WRAM (`$6000–$7FFF` → `ram[0x0800:0x2800]`)

- **`$6000–$794F` (`ram[0x0800:]`)**: Complete horizontal level tilemap stored sequentially by screen (`screen_s * 0x1B0 + row * 16 + col`, 16 cols × 27 rows per screen, 16px/tile).
  - Door tile: `0x43` (2 stacked tiles); Donut Lift: `0x5B`; Breakable brick: `0x67` (fortress), `0x9C` (Bowser arena floor in screen 14, cols 4..10, rows 23..25 over pit `0x05`).
  - Peach's Door in Bowser's Arena: screen 14, cols 14..15, rows 21..22 (`0x97 0x98 / 0x99 0x9A` turns bright green after Bowser reaches `Y=1024` and timer bonus finishes).
- **`$7D80–$7D9B` (`ram[0x2580:0x259C]`)**: 28-slot inventory (`0x01=Mushroom, 0x02=Fire, 0x03=Super Leaf, 0x09=Starman, 0x0C=Warp Whistle`).
