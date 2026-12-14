"""Verified WRAM addresses and state parsers for Pilotwings (SNES, USA).

All addresses are 128 KB SNES WRAM offsets (bank ``$7E``/``$7F``).
In ``fastcore`` (``FastEnv``), ``env.wram`` is already indexed directly by these
offsets. In ``stable-retro``, ``env.get_ram()`` prefixes the 8 KB low-WRAM mirror
(``0x0000..0x1FFF``) and 1 byte of SRAM (``0x2000``) before the full 128 KB WRAM
at ``0x2001..0x22000``. Addresses ``< 0x2000`` therefore match in both views, and
:func:`get_wram` normalizes any emulator view to the full 128 KB WRAM buffer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from retro_harness.ram_state import GameMode, GameState

# stable-retro full WRAM slice offset inside env.get_ram() (len == 139265)
RETRO_WRAM_OFFSET = 0x2001
RETRO_FULL_RAM_LEN = 0x2001 + 0x20000

# Flight kinematics & orientation (signed/unsigned 16-bit little-endian unless noted)
ADDR_YAW = 0x0036  # u16 heading/yaw: 0x0000=North (-Y), 0x4000=East (+X), 0x8000=South
ADDR_ROLL = 0x003A  # s16 bank/roll angle (Plane / Hang Glider / Helicopter)
ADDR_VX = 0x0048  # s16 X velocity (4096 ~= 1 world unit / frame)
ADDR_VY = 0x004A  # s16 Y velocity (negative = North)
ADDR_VZ = 0x004C  # s16 vertical velocity (negative = descending)
ADDR_POS_X = 0x0054  # s16 world X coordinate
ADDR_POS_Y = 0x0056  # s16 world Y coordinate
ADDR_ALTITUDE = 0x0058  # s16 HUD altitude in feet
ADDR_THROTTLE = 0x005A  # u16 engine / rotor throttle
ADDR_PITCH = 0x005C  # u16 pitch word (high byte at 0x005D)
ADDR_PITCH_CONTROL = 0x005D  # i8 pitch control byte (kept for compatibility)
ADDR_HEADING_RAW = 0x0060  # u16 camera/projection X mirror (kept for compatibility)

# Mission / campaign progression flags
ADDR_CRASH_FLAG = 0x0097  # u8: 0x00 = ok, 0x7F/0x80 = crashed or shot down
ADDR_LESSON = 0x009E  # u8: 0..3 = Lessons 1..4; 4 = Silver Wings / Expert unlocked
ADDR_TIMER_M10 = 0x0C19  # u8 event timer tens-of-minutes digit
ADDR_TIMER_M1 = 0x0C1A  # u8 event timer ones-of-minutes digit
ADDR_TIMER_S10 = 0x0C1C  # u8 event timer tens-of-seconds digit
ADDR_TIMER_S1 = 0x0C1D  # u8 event timer ones-of-seconds digit
ADDR_AIRCRAFT = 0x0CAB  # u8: 0=Plane, 1=Glider, 2=Rocketbelt, 3=Skydiving, 4=Heli
ADDR_TARGET_X = 0x0CB0  # s16 landing pad / runway / base helipad X
ADDR_TARGET_Y = 0x0CB2  # s16 landing pad / runway / base helipad Y

# Aircraft IDs (ADDR_AIRCRAFT)
AIRCRAFT_PLANE = 0
AIRCRAFT_GLIDER = 1
AIRCRAFT_ROCKET = 2
AIRCRAFT_SKYDIVING = 3
AIRCRAFT_HELICOPTER = 4

# 3D world object pool (fixed-stride slots, doubly linked via +0/+2)
OBJ_POOL_START = 0x1274
OBJ_POOL_END = 0x1700
OBJ_STRIDE = 0x26

# Confirmed 3D object handler type words (node + 4)
OBJ_RING = 0x9A08  # Light Plane / Skydiving ring
OBJ_ARCH = 0x9A91  # Lesson 4 Light Plane ground arch
OBJ_RB_BAR = 0x9B45  # Lesson 3 Rocketbelt vertical dot column
OBJ_THERMAL_1 = 0x9C45  # Hang Glider thermal updraft (Lesson 3)
OBJ_THERMAL_2 = 0x9C23  # Hang Glider thermal updraft (Lesson 4)
OBJ_HG_RING = 0x9E2C  # Lesson 4 Hang Glider 300-ft double-pass ring
OBJ_RB_ORB_A = 0x9E40  # Rocketbelt floating ring/orb
OBJ_RB_ORB_B = 0x9E4C  # Lesson 4 Rocketbelt moving ring
OBJ_RB_ORB_C = 0x9E58  # Lesson 4 Rocketbelt moving ring
OBJ_GLIDE_DOT = 0x9F8A  # Lesson 1 green glide-path dot

RB_TARGET_TYPES = (
    OBJ_RING,
    OBJ_RB_BAR,
    OBJ_RB_ORB_A,
    OBJ_RB_ORB_B,
    OBJ_RB_ORB_C,
)
THERMAL_TYPES = (OBJ_THERMAL_1, OBJ_THERMAL_2)

# Lesson & per-event scores (16-bit little-endian BCD; 0xFFFF = not scored yet)
ADDR_SCORE_TOTAL = 0x1F80
ADDR_SCORE_PLANE = 0x1F82
ADDR_SCORE_GLIDER = 0x1F84
ADDR_SCORE_ROCKET = 0x1F86
ADDR_SCORE_SKY = 0x1F88


@dataclass(frozen=True)
class WorldObject:
    """One slot in the 3D world object pool (``0x1274..0x1700``)."""

    slot: int
    obj_type: int
    flags: int
    state_hi: int  # byte at slot+9: bit 0x04 set => uncollected/active target
    x: int
    y: int
    z: int


def get_wram(env: Any) -> memoryview | bytes | np.ndarray:
    """Return 128 KB WRAM view for either ``FastEnv`` or ``RetroEnv``."""
    wram = getattr(env, "wram", None)
    if wram is not None:
        return wram
    env.data.update_ram()
    raw = env.get_ram()
    if len(raw) == RETRO_FULL_RAM_LEN:
        return raw[RETRO_WRAM_OFFSET:]
    return raw


def read_u16(ram: np.ndarray | bytes | memoryview, address: int) -> int:
    """Read one little-endian unsigned 16-bit word from WRAM."""
    return int(ram[address]) | (int(ram[address + 1]) << 8)


def read_s16(ram: np.ndarray | bytes | memoryview, address: int) -> int:
    """Read one little-endian signed 16-bit word from WRAM."""
    value = read_u16(ram, address)
    return value - 0x10000 if value & 0x8000 else value


def read_i8(ram: np.ndarray | bytes | memoryview, address: int) -> int:
    """Read one signed byte from WRAM."""
    value = int(ram[address])
    return value - 0x100 if value & 0x80 else value


def read_bcd16(ram: np.ndarray | bytes | memoryview, address: int) -> int:
    """Decode a 16-bit little-endian BCD score word, or ``-1`` if unset (0xFF)."""
    lo = int(ram[address])
    hi = int(ram[address + 1])
    if lo == 0xFF or hi == 0xFF:
        return -1
    return (
        ((hi >> 4) & 0xF) * 1000
        + (hi & 0xF) * 100
        + ((lo >> 4) & 0xF) * 10
        + (lo & 0xF)
    )


def read_timer_sec(ram: np.ndarray | bytes | memoryview) -> int:
    """Decode the HUD mission timer (``MM:SS``) in total seconds."""
    mins = int(ram[ADDR_TIMER_M10]) * 10 + int(ram[ADDR_TIMER_M1])
    secs = int(ram[ADDR_TIMER_S10]) * 10 + int(ram[ADDR_TIMER_S1])
    return mins * 60 + secs


def scan_objects(
    ram: np.ndarray | bytes | memoryview,
    *,
    types: tuple[int, ...] | None = None,
    active_only: bool = False,
) -> list[WorldObject]:
    """Scan the 3D world object pool (``0x1274..0x1700``, stride ``0x26``)."""
    out: list[WorldObject] = []
    for slot in range(OBJ_POOL_START, OBJ_POOL_END, OBJ_STRIDE):
        obj_type = read_u16(ram, slot + 4)
        if obj_type in (0x0000, 0x5555, 0xFFFF):
            continue
        if types is not None and obj_type not in types:
            continue
        state_hi = int(ram[slot + 9])
        if active_only and not (state_hi & 0x04):
            continue
        x = read_s16(ram, slot + 12)
        y = read_s16(ram, slot + 14)
        z = read_s16(ram, slot + 16)
        out.append(
            WorldObject(
                slot=slot,
                obj_type=obj_type,
                flags=read_u16(ram, slot + 6),
                state_hi=state_hi,
                x=x,
                y=y,
                z=z,
            )
        )
    return out


def parse_game_state(ram: np.ndarray | bytes | memoryview, frame: int = 0) -> GameState:
    """Project verified Pilotwings WRAM fields into ``GameState``."""
    altitude = read_u16(ram, ADDR_ALTITUDE)
    pitch_control = read_i8(ram, ADDR_PITCH_CONTROL)
    heading_raw = read_u16(ram, ADDR_HEADING_RAW)
    playing = 0 < altitude < 4500
    lesson = int(ram[ADDR_LESSON]) + 1 if len(ram) > ADDR_LESSON else 1
    aircraft = int(ram[ADDR_AIRCRAFT]) if len(ram) > ADDR_AIRCRAFT else 0
    extras: dict[str, Any] = {
        "altitude": altitude,
        "pitch_control": pitch_control,
        "heading_raw": heading_raw,
        "lesson": lesson,
        "aircraft": aircraft,
        "pos_x": read_s16(ram, ADDR_POS_X),
        "pos_y": read_s16(ram, ADDR_POS_Y),
        "yaw": read_u16(ram, ADDR_YAW),
        "roll": read_s16(ram, ADDR_ROLL),
        "vx": read_s16(ram, ADDR_VX),
        "vy": read_s16(ram, ADDR_VY),
        "vz": read_s16(ram, ADDR_VZ),
        "throttle": read_u16(ram, ADDR_THROTTLE),
        "crash_flag": int(ram[ADDR_CRASH_FLAG]) if len(ram) > ADDR_CRASH_FLAG else 0,
    }
    if len(ram) > ADDR_TARGET_Y + 1:
        extras["target_x"] = read_s16(ram, ADDR_TARGET_X)
        extras["target_y"] = read_s16(ram, ADDR_TARGET_Y)
        extras["timer_sec"] = read_timer_sec(ram)
    if len(ram) > ADDR_SCORE_SKY + 1:
        extras["score_total"] = read_bcd16(ram, ADDR_SCORE_TOTAL)
        extras["score_plane"] = read_bcd16(ram, ADDR_SCORE_PLANE)
        extras["score_glider"] = read_bcd16(ram, ADDR_SCORE_GLIDER)
        extras["score_rocket"] = read_bcd16(ram, ADDR_SCORE_ROCKET)
        extras["score_sky"] = read_bcd16(ram, ADDR_SCORE_SKY)
    return GameState(
        frame=frame,
        mode=GameMode.PLAYING if playing else GameMode.MENU,
        stage=lesson,
        room=aircraft + 1,
        player_x=heading_raw,
        player_y=altitude,
        health=0,
        lives=0,
        enemies=(),
        extras=extras,
    )
