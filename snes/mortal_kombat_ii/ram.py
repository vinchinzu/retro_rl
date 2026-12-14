"""MK2 SNES health layout and RAM-gated match result.

``get_ram()`` index = WRAM + ``GETRAM_OFFSET`` (0x2001). Health lives in high
WRAM, so it cannot go in ``data.json`` (stable-retro maps only the first 8KB).

Confirmed on ``Fight_LiuKang``: P1/P2 start at 161. 0x020A/0x020E are
transitional bytes — **not** health.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MAX_HEALTH = 161
GETRAM_OFFSET = 0x2001
WRAM_FATALITY_TIMER = 0x0232
WRAM_P1_SPRITE_X = 0x1642
WRAM_P1_HEALTH = 0x2EFC
WRAM_P1_ROUNDS = 0x2F04
WRAM_P1_CHAR = 0x2F0A
WRAM_P2_HEALTH = 0x30AA
WRAM_P2_ROUNDS = 0x30B2
WRAM_P2_CHAR = 0x30B8
WRAM_TOWER_IDX = 0x3270
WRAM_DIFFICULTY = 0x3278  # 0=Very Easy, 1=Easy, 2=Medium, 3=Hard, 4=Very Hard
WRAM_STAGE_IDX = 0x3286
ADDR_P1_HEALTH = WRAM_P1_HEALTH + GETRAM_OFFSET  # 0x4EFD
ADDR_P2_HEALTH = WRAM_P2_HEALTH + GETRAM_OFFSET  # 0x50AB
PAR_P1_HEALTH = 0x7E0000 + WRAM_P1_HEALTH
PAR_P2_HEALTH = 0x7E0000 + WRAM_P2_HEALTH
# Low WRAM decoys previously claimed as health in fighters/AGENTS.md.
DECOY_NOT_HEALTH = (0x020A, 0x020E)


@dataclass(frozen=True)
class WramFightState:
    """Full WRAM snapshot ($7E:0000 view) for MK2 tournament search."""

    p1_hp: int
    p2_hp: int
    p1_rounds: int
    p2_rounds: int
    tower_idx: int
    difficulty: int
    stage_idx: int
    p1_sprite_x: int
    fatality_timer: int


def parse_wram(wram: bytes | memoryview) -> WramFightState:
    """Parse a raw 128 KiB SNES WRAM view (``fastcore`` ``env.wram`` or ``blocks[0x7E0000]``)."""
    p1_raw = int(wram[WRAM_P1_HEALTH]) & 0xFF
    p2_raw = int(wram[WRAM_P2_HEALTH]) & 0xFF
    return WramFightState(
        p1_hp=0 if p1_raw > MAX_HEALTH else p1_raw,
        p2_hp=0 if p2_raw > MAX_HEALTH else p2_raw,
        p1_rounds=int(wram[WRAM_P1_ROUNDS]) & 0xFF,
        p2_rounds=int(wram[WRAM_P2_ROUNDS]) & 0xFF,
        tower_idx=int(wram[WRAM_TOWER_IDX]) & 0xFF,
        difficulty=int(wram[WRAM_DIFFICULTY]) & 0xFF,
        stage_idx=int(wram[WRAM_STAGE_IDX]) & 0xFF,
        p1_sprite_x=int(wram[WRAM_P1_SPRITE_X]) & 0xFF,
        fatality_timer=int(wram[WRAM_FATALITY_TIMER]) & 0xFF,
    )


@dataclass(frozen=True)
class FightSnapshot:
    """Health-only snapshot used to gate match-win on KO zero-crossings."""

    p1_health: int
    p2_health: int
    ram_len: int


def _u8(ram: np.ndarray, addr: int) -> int:
    if addr < 0 or addr >= len(ram):
        return 0
    return int(ram[addr]) & 0xFF


def parse_ram(ram: np.ndarray) -> FightSnapshot:
    """Parse a ``get_ram()`` buffer. Ignores 0x020A/0x020E decoys."""
    return FightSnapshot(
        p1_health=_u8(ram, ADDR_P1_HEALTH),
        p2_health=_u8(ram, ADDR_P2_HEALTH),
        ram_len=int(len(ram)),
    )


def is_match_won(p1_kos: int, p2_kos: int) -> bool:
    """Best-of-three, strict majority (2-2 is not a win)."""
    return p1_kos >= 2 and p1_kos > p2_kos


def is_match_lost(p1_kos: int, p2_kos: int) -> bool:
    """True when P2 has taken the match (strict majority)."""
    return p2_kos >= 2 and p2_kos > p1_kos


def make_test_ram(**fields: int) -> np.ndarray:
    """Synthetic WRAM buffer large enough for high-WRAM health."""
    ram = np.zeros(ADDR_P2_HEALTH + 1, dtype=np.uint8)
    ram[ADDR_P1_HEALTH] = int(fields.get("p1_health", MAX_HEALTH))
    ram[ADDR_P2_HEALTH] = int(fields.get("p2_health", MAX_HEALTH))
    ram[DECOY_NOT_HEALTH[0]] = int(fields.get("decoy_020a", MAX_HEALTH))
    ram[DECOY_NOT_HEALTH[1]] = int(fields.get("decoy_020e", MAX_HEALTH))
    return ram
