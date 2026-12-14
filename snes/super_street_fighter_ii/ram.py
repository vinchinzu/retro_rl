"""Super Street Fighter II (SNES) WRAM layout and state helpers.

All addresses below are SNES WRAM ($7E:0000) offsets verified against both
``stable-retro`` (``env.data.memory.blocks[0x7E0000]``) and ``fastcore``
(``env.wram``).
"""

from __future__ import annotations

from dataclasses import dataclass

MAX_HEALTH = 176

# Player 1 struct ($7E:0594..$7E:06B0) and Player 2 struct (+0x240)
WRAM_P1_HIT = 0x0594
WRAM_P1_ACTIVE = 0x05E9
WRAM_P1_X = 0x0617       # <u2
WRAM_P1_Y = 0x061A       # <u2
WRAM_P1_HEALTH = 0x0636  # u8, 0..176 (wraps >176 on overkill)
WRAM_P1_WIN_POSE = 0x06AA

WRAM_P2_HIT = 0x07D4
WRAM_P2_ACTIVE = 0x0829
WRAM_P2_X = 0x0857       # <u2
WRAM_P2_Y = 0x085A       # <u2
WRAM_P2_HEALTH = 0x0876  # u8, 0..176 (wraps >176 on overkill)
WRAM_P2_WIN_POSE = 0x08EA

# Match / tournament / system state
WRAM_CONTINUES = 0x05C6
WRAM_DIFFICULTY = 0x18BB  # 0..7 (3 = default 4 stars)
WRAM_BATTLE = 0x18BC      # 0..11 (Battle 01 .. Battle 12 M. Bison)
WRAM_ROUND_OVER = 0x18C5
WRAM_P2_MATCH_END = 0x18CA
WRAM_P1_MATCH_END = 0x18CB
WRAM_ROUND_NUM = 0x18CC   # 2 = Round 1, 3 = Round 2, 4 = Round 3
WRAM_TIMER = 0x1929       # BCD 0x99..0x00 (0x40..0x00 in bonus stages)


@dataclass(frozen=True)
class FightState:
    p1_hp: int
    p2_hp: int
    p1_x: int
    p1_y: int
    p2_x: int
    p2_y: int
    timer_bcd: int
    battle: int
    round_num: int
    difficulty: int
    continues: int
    p1_win_pose: int
    p2_win_pose: int

    @property
    def timer_dec(self) -> int:
        hi = (self.timer_bcd >> 4) & 0xF
        lo = self.timer_bcd & 0xF
        return hi * 10 + lo


def clamp_hp(raw: int) -> int:
    """Convert raw SSF2 health byte (overkill wraps to 255) into 0..176."""
    return 0 if raw > MAX_HEALTH else raw


def read_u16(wram: bytes | memoryview, addr: int) -> int:
    return int(wram[addr]) | (int(wram[addr + 1]) << 8)


def parse_wram(wram: bytes | memoryview) -> FightState:
    return FightState(
        p1_hp=clamp_hp(int(wram[WRAM_P1_HEALTH])),
        p2_hp=clamp_hp(int(wram[WRAM_P2_HEALTH])),
        p1_x=read_u16(wram, WRAM_P1_X),
        p1_y=read_u16(wram, WRAM_P1_Y),
        p2_x=read_u16(wram, WRAM_P2_X),
        p2_y=read_u16(wram, WRAM_P2_Y),
        timer_bcd=int(wram[WRAM_TIMER]),
        battle=int(wram[WRAM_BATTLE]),
        round_num=int(wram[WRAM_ROUND_NUM]),
        difficulty=int(wram[WRAM_DIFFICULTY]),
        continues=int(wram[WRAM_CONTINUES]),
        p1_win_pose=int(wram[WRAM_P1_WIN_POSE]),
        p2_win_pose=int(wram[WRAM_P2_WIN_POSE]),
    )
