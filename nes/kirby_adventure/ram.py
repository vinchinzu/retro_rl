"""RAM addresses and state parsing for Kirby's Adventure (NES)."""

from __future__ import annotations

import numpy as np

from retro_harness.ram_state import GameMode, GameState

# Verified Kirby's Adventure (NES) internal RAM addresses ($0000-$07FF)
# Entity/Object table has 18 slots (stride 0x12); slot 0 is Kirby!
ADDR_KIRBY_X_LO = 0x0083  # Kirby 16-bit room/world X low byte (slot 0 of 18)
ADDR_KIRBY_X_HI = 0x0095  # Kirby 16-bit room/world X high byte (0x0083 + 0x12)
ADDR_KIRBY_Y_LO = 0x00B9  # Kirby 16-bit room/world Y low byte (slot 0 of 18)
ADDR_KIRBY_Y_HI = 0x00CB  # Kirby 16-bit room/world Y high byte (0x00B9 + 0x12)

ADDR_SCROLL_X_LO = 0x00DD  # Camera horizontal scroll low byte
ADDR_SCROLL_X_HI = 0x00DE  # Camera horizontal scroll high byte
ADDR_SCROLL_Y_LO = 0x00DF  # Camera vertical scroll low byte
ADDR_SCROLL_Y_HI = 0x00E0  # Camera vertical scroll high byte

ADDR_DOOR_A = 0x056B  # Door/warp target index A (changes on frame 0 of entering a door)
ADDR_DOOR_B = 0x056C  # Door/warp target index B (changes on frame 0 of entering a door)
ADDR_GAME_SUBMODE = 0x055C  # 0x00=hub, 0x02=stage gameplay (changes on goal/bonus/boss)
ADDR_ROOM_ID = 0x055E  # Global room ID (0x00=World 1 Hub, 0x2A=Goal/Bonus Jump, 0x2B=1-1 R1, ...)
ROOM_GOAL_BONUS = 0x2A  # Universal end-of-stage Goal / Bonus Jump room
ADDR_ROOM_ID_MIRROR = 0x0562  # Mirror / target room ID

ADDR_SCORE_LO = 0x0593  # Score units (x10 displayed)
ADDR_HP_MAX = 0x0596  # Kirby max HP (47 = 6 bars * 8 - 1)
ADDR_HP = 0x0597  # Kirby current HP (47=6 bars, 39=5, 31=4, 23=3, 15=2, 7=1)
ADDR_LIVES = 0x0599  # Kirby reserve lives (starts at 4)

ADDR_KIRBY_ACTION = 0x05E1  # Kirby action state (0x00=idle, 0x01=walk, 0x04=fly, 0x05=spawn, 0x09=inhale)
ADDR_ABILITY = 0x05E3  # Current copy ability (0xFF=Normal)


def scroll_x(ram: bytes | np.ndarray) -> int:
    """Return 16-bit camera horizontal scroll in pixels."""
    return int(ram[ADDR_SCROLL_X_LO]) | (int(ram[ADDR_SCROLL_X_HI]) << 8)


def scroll_y(ram: bytes | np.ndarray) -> int:
    """Return 16-bit camera vertical scroll in pixels."""
    return int(ram[ADDR_SCROLL_Y_LO]) | (int(ram[ADDR_SCROLL_Y_HI]) << 8)


def kirby_x(ram: bytes | np.ndarray) -> int:
    """Return Kirby's exact 16-bit room X coordinate."""
    return int(ram[ADDR_KIRBY_X_LO]) | (int(ram[ADDR_KIRBY_X_HI]) << 8)


def kirby_y(ram: bytes | np.ndarray) -> int:
    """Return Kirby's exact 16-bit room Y coordinate."""
    return int(ram[ADDR_KIRBY_Y_LO]) | (int(ram[ADDR_KIRBY_Y_HI]) << 8)


def world_x(ram: bytes | np.ndarray) -> int:
    """Alias for ``kirby_x``."""
    return kirby_x(ram)


def hp_bars(ram: bytes | np.ndarray) -> int:
    """Return Kirby's HP bars (0..6) from raw HP byte."""
    raw = int(ram[ADDR_HP])
    if raw == 0 or raw >= 0xF0:
        return 0
    return (raw + 1) // 8


def is_level1_ready(ram, obs_mean: float | None = None) -> bool:
    """True on Vegetable Valley hub (lives live; mid brightness)."""
    lives = int(ram[ADDR_LIVES])
    if not (0 < lives < 20):
        return False
    if obs_mean is None:
        return True  # RAM-only callers
    # Hub terrain is mid-range; reject white intro and solid greys.
    if not (80.0 < obs_mean < 180.0):
        return False
    return True


def parse_game_state(
    ram: np.ndarray, frame: int = 0, obs_mean: float | None = None
) -> GameState:
    """Project confirmed fields into ``GameState``."""
    ready = is_level1_ready(ram, obs_mean=obs_mean)
    wx = kirby_x(ram)
    wy = kirby_y(ram)
    hp = hp_bars(ram)
    room = int(ram[ADDR_ROOM_ID])
    extras = {
        "level1_ready": ready,
        "ram_map_partial": True,
        "lives": int(ram[ADDR_LIVES]),
        "hp_raw": int(ram[ADDR_HP]),
        "room_id": room,
        "submode": int(ram[ADDR_GAME_SUBMODE]),
        "scroll_x": scroll_x(ram),
        "ability": int(ram[ADDR_ABILITY]),
    }
    return GameState(
        frame=frame,
        mode=GameMode.PLAYING if ready else GameMode.MENU,
        stage=1,
        room=room,
        player_x=wx,
        player_y=wy,
        health=hp,
        lives=extras["lives"],
        enemies=(),
        extras=extras,
    )
