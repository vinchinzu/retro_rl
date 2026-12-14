"""Extended SMB3 NES RAM helpers compatible with bytes (beam_search) and ndarray."""

from __future__ import annotations

from typing import Sequence

# Core player / physics
ADDR_LEVEL_EXIT = 0x0014      # Level_ExitToMap (non-zero when exiting stage to map)
ADDR_X_HI = 0x0075            # Player_XHi (screen page in level; dual-use on map)
ADDR_MAP_Y = 0x0078           # World_Map_Y (current player on map)
ADDR_MAP_X = 0x0079           # World_Map_X (current player on map)
ADDR_MAP_MOVE = 0x007B        # World_Map_Move (remaining walk pixels)
ADDR_Y_HI = 0x0087            # Player_YHi (0=upper screen, 1=lower screen, 0xFF=above)
ADDR_X_LO = 0x0090            # Player_X (low byte)
ADDR_Y_LO = 0x00A2            # Player_Y (low byte)
ADDR_X_VEL = 0x00BD           # Player_XVel (signed i8)
ADDR_IS_DYING = 0x00CE        # Player_IsDying (non-zero during death animation)
ADDR_Y_VEL = 0x00CF           # Player_YVel (signed i8)
ADDR_IN_AIR = 0x00D8          # Player_InAir (0=grounded)
ADDR_MAP_TILE = 0x00E5        # Map tile under Mario
ADDR_SUIT = 0x00ED            # Player_Suit: 0=Small,1=Big,2=Fire,3=Raccoon,4=Frog,5=Tanooki,6=Hammer
ADDR_SCROLL_LO = 0x00FD       # Horz_Scroll (camera X low byte)
ADDR_SCROLL_HI = 0x0012       # Horz_Scroll_Hi (camera X high byte)
ADDR_VERT_SCROLL = 0x00FC     # Vert_Scroll

# Timers / power / status
ADDR_P_METER = 0x03DD         # Player_Power (0x00..0x7F; 0x7F = full P-meter)
ADDR_INVULN = 0x0552          # Player_Invuln (i-frames after hurt)
ADDR_BEHIND = 0x0588          # Player_Behind (white-block behind-scenery timer, starts at 255)
ADDR_AUTO_CONTROL = 0x0559    # Auto-control / goal card / cutscene flag
ADDR_FLY_TIME = 0x056E        # Player_FlyTime (remaining Raccoon flight timer)
ADDR_HURT_ANIM = 0x0577       # Player_Grow / shrink / suit-change animation timer
ADDR_PIPE_MOVE = 0x0578       # Player_PipeMove (non-zero when entering/exiting pipe or door)
ADDR_IN_PIPE = 0x057A         # Pipe/door transition state

# Map / World / Meta
ADDR_WORLD = 0x0727           # World_Num (0=W1 .. 7=W8, 8=Warp Zone)
ADDR_MAP_OP = 0x0729          # Map_Operation ($0D = normal move/enter)
ADDR_LIVES = 0x0736           # Player_Lives
ADDR_MAP_FORM = 0x0746        # Map powerup display
ADDR_BONUS_TYPE = 0x0748      # Toad House / bonus room indicator

# Cartridge WRAM ($6000-$7FFF maps to ram[0x0800:0x2800] -> offset = addr - 0x5800)
WRAM_OFFSET = 0x5800
ADDR_INVENTORY_CPU = 0x7D80   # 28 inventory slots for Mario ($07 = Warp Whistle)
ADDR_INVENTORY_LEN = 28

ITEM_MUSHROOM = 0x01
ITEM_FIRE = 0x02
ITEM_LEAF = 0x03
ITEM_FROG = 0x04
ITEM_TANOOKI = 0x05
ITEM_HAMMER = 0x06
ITEM_CLOUD = 0x07  # Wait: let's verify exact item ID for Whistle vs Cloud!
# In SMB3: 01=Mushroom, 02=Fire, 03=Leaf, 04=Frog, 05=Tanooki, 06=Hammer,
# 07=Judgem's Cloud, 08=P-Wing, 09=Star, 0A=Anchor, 0B=Hammer(map), 0C=Warp Whistle, 0D=Music Box!
ITEM_WHISTLE = 0x0C


def s8(val: int) -> int:
    v = int(val)
    return v - 256 if v >= 128 else v


def wram_byte(ram: Sequence[int], cpu_addr: int) -> int:
    return int(ram[cpu_addr - WRAM_OFFSET])


def inventory(ram: Sequence[int]) -> list[int]:
    base = ADDR_INVENTORY_CPU - WRAM_OFFSET
    if len(ram) < base + ADDR_INVENTORY_LEN:
        return []
    return [int(ram[base + i]) for i in range(ADDR_INVENTORY_LEN)]


def count_item(ram: Sequence[int], item_id: int) -> int:
    return sum(1 for x in inventory(ram) if x == item_id)


def player_x(ram: Sequence[int]) -> int:
    return int(ram[ADDR_X_HI]) * 256 + int(ram[ADDR_X_LO])


def player_y(ram: Sequence[int]) -> int:
    # Treat Y_HI as signed so 0xFF (above top of level) is negative!
    y_hi = s8(int(ram[ADDR_Y_HI]))
    return y_hi * 256 + int(ram[ADDR_Y_LO])


def scroll_x(ram: Sequence[int]) -> int:
    return int(ram[ADDR_SCROLL_HI]) * 256 + int(ram[ADDR_SCROLL_LO])


def is_dead(ram: Sequence[int], lives0: int) -> bool:
    if int(ram[ADDR_LIVES]) < lives0:
        return True
    if int(ram[ADDR_IS_DYING]) == 1:
        return True
    return False


def is_in_level(ram: Sequence[int]) -> bool:
    return int(ram[ADDR_X_HI]) < 0x18 and int(ram[ADDR_X_LO]) > 0


def is_map_ready(ram: Sequence[int]) -> bool:
    return int(ram[ADDR_MAP_OP]) == 0x0D and int(ram[ADDR_MAP_MOVE]) == 0
