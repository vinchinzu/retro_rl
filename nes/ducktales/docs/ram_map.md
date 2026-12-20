# RAM map — DuckTales (NES)

Verified RAM addresses used by `solver.py` and `scripts/replay_full_run.py` for full-game M7 completion verification.

## Stage, Camera & Room Grid

```text
ADDR_SCROLL_X   = 0x0025  # Horizontal camera scroll pixel
ADDR_MAP_H      = 0x002A  # Stage grid height (rows: 6..8)
ADDR_MAP_W      = 0x002B  # Stage grid width (8 in active stage; 1 on Land Select/tally; 6 in ending)
ADDR_SCROLL_COL = 0x002C  # Camera screen column index
ADDR_ROOM_ID    = 0x002D  # Grid room index = row * 8 + col
ADDR_STAGE_ALT  = 0x00C5  # Current stage copy (0..4)
ADDR_ROOM_ROW   = 0x00F1  # Current stage grid row (0..height-1)
ADDR_STAGE      = 0x00F6  # Land Select cursor & active stage ID (0=Amazon, 1=Transylvania, 2=Mines, 3=Himalayas, 4=Moon, 5=transition, 9=Ending)
ADDR_DIFFICULTY = 0x00F9  # 0=EASY, 1=NORMAL, 2=DIFFICULT
```

## Player Health, Lives, Inventory & Boss

```text
ADDR_LIVES_HUD  = 0x000E  # Early M1 probe (stable 4 during stage play; used by ram.py)
ADDR_DAMAGE     = 0x005F  # Damage taken (0 = full HP; 6 = dead on 3-orb Easy)
ADDR_INVULN     = 0x007D  # Post-hit invulnerability countdown timer
ADDR_DEATH_TMR  = 0x007E  # Non-zero immediately on pit death or 0-HP death
ADDR_TREASURES  = 0x00A0  # 5-bit mask: 0x01=Amazon, 0x02=Transylvania, 0x04=Mines, 0x08=Himalayas, 0x10=Moon (0x1F = all 5)
ADDR_REMOTE     = 0x00A1  # Bit 0x01 = Moon Remote Control collected (0x81 after Gizmoduck wall blast)
ADDR_MINES_KEY  = 0x00A3  # Bit 0x02 = African Mines Key; Bit 0x04 = Moon UFO Key
ADDR_BOSS_HP    = 0x00B1  # Active boss hit points (starts at 5, 0 = defeated)
ADDR_LIVES      = 0x0361  # Reserve lives (starts at 2 -> HUD "P. 2")
```

## Object Table (16 slots: 0 = Scrooge, 1..15 = enemies/items/bosses; boss = slot 15)

```text
ADDR_OBJ_FLAGS  = 0x0600  # 0x00 = inactive/dead
ADDR_OBJ_STATE  = 0x0620  # Scrooge: 1=walk, 2=jump, 4=climb, 5=hurt, 6=pogo, 7=push/block, 8=idle, 9=golf swing
ADDR_OBJ_Y      = 0x0640  # Object screen Y (0..255)
ADDR_OBJ_X      = 0x0720  # Object screen X within 256px column (0..255; 70 on Land Select/tally)
ADDR_OBJ_COL    = 0x0730  # Object grid column (0..7); world_x = col*256 + x
```

## Ending Predicate

Verified on cold power-on replay (`replay_full_run.py`):
- `ram[ADDR_DIFFICULTY] == 0` (EASY)
- `(ram[ADDR_TREASURES] & 0x1F) == 0x1F` (all 5 Legendary Treasures collected)
- `ram[ADDR_STAGE] == 9` and `ram[ADDR_MAP_W] == 6` (after Dracula Duck KO and Glomgold Rope Race win)
