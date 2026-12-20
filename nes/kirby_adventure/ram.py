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

ADDR_DOOR_FADE = 0x0604  # Universal door-entry flag: == 0x03 for all 33f from pressing UP on ANY door until ROOM_ID switches!
ADDR_DOOR_A = 0x056B  # Door/warp target index A (changes on frame 0 of entering a door)
ADDR_DOOR_B = 0x056C  # Door/warp target index B (changes on frame 0 of entering a door)
ADDR_TRANSITION_TIMER = 0x056F  # Increments during Warp Star / room transition animations
ADDR_GAME_SUBMODE = 0x055C  # 0x00=hub, 0x02=stage gameplay (changes on goal/bonus/boss)
ADDR_ROOM_ID = 0x055E  # Global 16-bit room ID low byte (0x0000=W1 Hub, 0x002A=Goal/Bonus, 0x002B..0x01FF=stages)
ADDR_ROOM_ID_HI = 0x055F  # Global 16-bit room ID high byte (0x00 for W1-W4 4-3; 0x01 for 4-4 R1 through W7!)
ROOM_GOAL_BONUS = 0x2A  # Universal end-of-stage Goal / Bonus Jump room
ROOM_NIGHTMARE_WIZARD = 0x10  # Moon arena (Nightmare Wizard Phase 2)
ROOM_THE_END = 0x12  # Post-credits Fountain of Dreams "THE END" / "BYE BYE" screen
ABILITY_STAR_ROD = 24  # Star Rod copy ability (Nightmare Orb & Nightmare Wizard)
ABILITY_BYE_BYE = 25  # Special "BYE BYE" HUD portrait shown on final "THE END" screen
ADDR_ROOM_ID_MIRROR = 0x0562  # Mirror / target room ID low byte (high byte at 0x0563)

ADDR_SCORE_LO = 0x0593  # Score units (x10 displayed)
ADDR_HP_MAX = 0x0596  # Kirby max HP (47 = 6 bars * 8 - 1)
ADDR_HP = 0x0597  # Kirby current HP (47=6 bars, 39=5, 31=4, 23=3, 15=2, 7=1)
ADDR_LIVES = 0x0599  # Kirby reserve lives (starts at 4)
ADDR_BOSS_BAR_MAX = 0x059A  # Boss / mid-boss bar indicator (0xFF when no boss; e.g. 0x0B for 12-tick mid-boss)
ADDR_BOSS_HUD_TIMER = 0x059B  # Countdown timer while ENEMY HP bar replaces SCORE on HUD
ADDR_BOSS_MAX_HP = 0x059C  # Boss / mid-boss max/bar display byte (0xFF when inactive)
ADDR_WARP_STAR = 0x05A0  # Special HUD/state: 0x00=normal, 0x04=Warp Star ride, 0x06=OUCH hurt portrait

# PRG-RAM ($6000-$7FFF -> offset 0x0800..0x27FF in 10240-byte env.get_ram())
ADDR_ENTITY_HP_BASE = 0x09CC  # $61CC..$61DD: 18-slot entity HP array
ADDR_BOSS_HP = 0x0EE9  # $66E9: Active boss / mid-boss current HP (e.g. 30->20->10->0 for Poppy Bros Sr.)

ADDR_MOUTH_FULL = 0x05E0  # 0x00 when empty; >0 (1..N) when Kirby has inhaled item(s) in mouth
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


def room_id(ram: bytes | np.ndarray) -> int:
    """Return 16-bit global room ID (``[0x055E] | ([0x055F] << 8)``)."""
    return int(ram[ADDR_ROOM_ID]) | (int(ram[ADDR_ROOM_ID_HI]) << 8)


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


def is_ending_complete(ram: bytes | np.ndarray) -> bool:
    """True on the post-credits Fountain of Dreams 'THE END' / 'BYE BYE' screen."""
    return (
        room_id(ram) == ROOM_THE_END
        and int(ram[ADDR_GAME_SUBMODE]) == 0x04
        and int(ram[ADDR_ABILITY]) == ABILITY_BYE_BYE
    )


def parse_game_state(
    ram: np.ndarray, frame: int = 0, obs_mean: float | None = None
) -> GameState:
    """Project confirmed fields into ``GameState``."""
    ready = is_level1_ready(ram, obs_mean=obs_mean)
    wx = kirby_x(ram)
    wy = kirby_y(ram)
    hp = hp_bars(ram)
    room = room_id(ram)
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
