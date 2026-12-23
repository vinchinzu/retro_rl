"""Verified WRAM addresses and state readers for Battle Clash (SNES).

All addresses are offsets within the 128 KB WRAM buffer (`$7E0000..$7FFFFF`).
Verified against `snes9x_fast_libretro.so` with `Battle Clash.smc`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class WramReader(Protocol):
    @property
    def wram(self) -> memoryview: ...

    def read_u8(self, addr: int) -> int: ...

    def read_u16(self, addr: int) -> int: ...


# Core combat telemetry [emulator-verified]
ADDR_OAM_SHADOW = 0x01D0  # 128 sprites * 4 bytes (x, y, tile, attr); Y=0xEF offscreen
OAM_COUNT = 128
ADDR_SHOT_TIMER = 0x1330  # u8: frames since last shot (0..26)
ADDR_CHARGE = 0x14B8  # u8: Energy Bolt charge bar (0..96; 96 = full Energy Bolt)
ADDR_ENEMY_HP = 0x15A0  # u8: Boss HP (0..128; wraps >128 on lethal overkill)
ADDR_BOSS_PARTS_BASE = 0x15A4  # 9 x s16 LE: destructible boss sub-part HPs ($15A4..$15B5)
BOSS_PART_COUNT = 9
ADDR_PLAYER_HP = 0x15C0  # u8: Player HP (0..128; wraps to 255 on KO)

CHARGE_FULL = 96
HP_MAX = 128


@dataclass(frozen=True)
class Sprite:
    index: int
    x: int
    y: int
    tile: int
    attr: int

    @property
    def palette(self) -> int:
        return (self.attr >> 1) & 0x07

    @property
    def priority(self) -> int:
        return (self.attr >> 4) & 0x03


@dataclass(frozen=True)
class CombatState:
    player_hp: int
    enemy_hp: int
    charge: int
    shot_timer: int

    @property
    def enemy_dead(self) -> bool:
        return self.enemy_hp == 0 or self.enemy_hp > HP_MAX

    @property
    def player_dead(self) -> bool:
        return self.player_hp == 0 or self.player_hp > HP_MAX

    @property
    def charge_full(self) -> bool:
        return self.charge >= CHARGE_FULL


def read_combat_state(env: WramReader) -> CombatState:
    return CombatState(
        player_hp=env.read_u8(ADDR_PLAYER_HP),
        enemy_hp=env.read_u8(ADDR_ENEMY_HP),
        charge=env.read_u8(ADDR_CHARGE),
        shot_timer=env.read_u8(ADDR_SHOT_TIMER),
    )


def read_boss_parts(env: WramReader) -> list[int]:
    """Read signed 16-bit LE destructible boss sub-part HPs ($15A4..$15B5)."""
    w = env.wram
    parts: list[int] = []
    for i in range(BOSS_PART_COUNT):
        base = ADDR_BOSS_PARTS_BASE + 2 * i
        raw = w[base] | (w[base + 1] << 8)
        parts.append(raw - 0x10000 if raw >= 0x8000 else raw)
    return parts


def read_oam_sprites(
    env: WramReader,
    *,
    y_min: int = 38,
    y_max: int = 166,
    x_min: int = 8,
    x_max: int = 248,
) -> list[Sprite]:
    """Read visible sprites inside the Battle Clash playfield from OAM shadow."""
    w = env.wram
    sprites: list[Sprite] = []
    for i in range(OAM_COUNT):
        base = ADDR_OAM_SHADOW + 4 * i
        x = w[base]
        y = w[base + 1]
        if y == 0xEF:
            continue
        if y_min <= y <= y_max and x_min <= x <= x_max:
            sprites.append(
                Sprite(index=i, x=x, y=y, tile=w[base + 2], attr=w[base + 3])
            )
    return sprites


def boss_center_from_oam(
    env: WramReader,
    *,
    default: tuple[int, int] = (128, 96),
) -> tuple[tuple[int, int], int]:
    """Estimate boss body center `(x, y)` and visible sprite count from OAM."""
    sprites = read_oam_sprites(env, y_min=40, y_max=165, x_min=16, x_max=240)
    if not sprites:
        return default, 0
    cx = int(round(sum(s.x for s in sprites) / len(sprites)))
    cy = int(round(sum(s.y for s in sprites) / len(sprites)))
    return (cx, cy), len(sprites)


def boss_bbox_from_oam(
    env: WramReader,
) -> tuple[int, int, int, int] | None:
    """Return `(x0, y0, x1, y1)` bounding box of visible playfield sprites."""
    sprites = read_oam_sprites(env, y_min=40, y_max=165, x_min=16, x_max=240)
    if not sprites:
        return None
    xs = [s.x for s in sprites]
    ys = [s.y for s in sprites]
    return (min(xs), min(ys), max(xs), max(ys))
