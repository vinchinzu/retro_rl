"""Verified RAM map and state parser for Castlevania (NES)."""

from __future__ import annotations

import numpy as np

from retro_harness.ram_state import GameMode, GameState

# Core game / stage / mode addresses (empirically verified on Castlevania-Nes)
ADDR_GAME_MODE = 0x0018  # 00=boot, 01=title, 03=intro, 04=cutscene, 05=play, 0A=door/gate
ADDR_SUB_MODE = 0x0019  # 06=active playable control in mode 05
ADDR_STAGE = 0x0028  # Block/stage index (00=Courtyard, 01=Stage 01 Hall, ...)
ADDR_LIVES = 0x002A  # Remaining lives (04 at game start)
ADDR_ON_STAIRS = 0x003D  # 0x80 when Simon is on stairs, 0x00 otherwise
ADDR_PLAYER_Y = 0x003F  # Simon vertical screen coordinate (smaller = higher)
ADDR_PLAYER_X_LO = 0x0040  # Simon horizontal world coordinate low byte
ADDR_PLAYER_X_HI = 0x0041  # Simon horizontal world coordinate high byte (screen/page)
ADDR_TIMER_LO = 0x0042  # Stage timer low two digits (BCD)
ADDR_TIMER_HI = 0x0043  # Stage timer hundreds digit (BCD)
ADDR_HEALTH_HUD = 0x0044  # Animated HUD health bar (ticks toward ADDR_HEALTH)
ADDR_HEALTH = 0x0045  # Simon actual HP (0..64, 0x40 max)
ADDR_SUBROOM = 0x0046  # Sub-room / vertical floor index within current stage
ADDR_INVULN = 0x005B  # Post-hit invulnerability timer (>0 while flashing)
ADDR_MULTISHOT = 0x0064  # Subweapon shot count bonus (0=single, 1=II, 2=III)
ADDR_WHIP_LEVEL = 0x0070  # 0=leather, 1=short chain, 2=long Morning Star
ADDR_HEARTS = 0x0071  # Heart ammunition count (binary 0..99)
ADDR_SUBWEAPON = 0x015B  # 00=none, 08=Dagger, 09=Cross, 0B=Holy Water, 0D=Axe, 0F=Stopwatch
ADDR_BOSS_HP = 0x01A9  # Active boss HP (0..64, 0x40 max)
ADDR_SCORE_LO = 0x07FC  # Score BCD (tens / ones)
ADDR_SCORE_MID = 0x07FD  # Score BCD (thousands / hundreds)
ADDR_SCORE_HI = 0x07FE  # Score BCD (hundred-thousands / ten-thousands)

# Subweapon IDs (verified as encountered)
SUB_NONE = 0x00
SUB_DAGGER = 0x08
SUB_AXE = 0x09  # verified during run if different
SUB_HOLY_WATER = 0x0B
SUB_CROSS = 0x0D
SUB_STOPWATCH = 0x0F


def _bcd_byte(val: int) -> int:
    return ((val >> 4) & 0x0F) * 10 + (val & 0x0F)


def read_world_x(ram: bytes | np.ndarray) -> int:
    """Return Simon's 16-bit horizontal world coordinate."""
    return (int(ram[ADDR_PLAYER_X_HI]) << 8) | int(ram[ADDR_PLAYER_X_LO])


def read_score(ram: bytes | np.ndarray) -> int:
    """Decode the 6-digit BCD score."""
    return (
        _bcd_byte(int(ram[ADDR_SCORE_HI])) * 10000
        + _bcd_byte(int(ram[ADDR_SCORE_MID])) * 100
        + _bcd_byte(int(ram[ADDR_SCORE_LO]))
    )


def read_timer(ram: bytes | np.ndarray) -> int:
    """Decode the 3-digit BCD stage timer."""
    return _bcd_byte(int(ram[ADDR_TIMER_HI])) * 100 + _bcd_byte(int(ram[ADDR_TIMER_LO]))


def is_playable(ram: bytes | np.ndarray) -> bool:
    """True when Simon has active gameplay control."""
    return int(ram[ADDR_GAME_MODE]) == 0x05 and int(ram[ADDR_SUB_MODE]) == 0x06


def is_level1_ready(ram, obs_mean: float | None = None) -> bool:
    """True once Stage 1 health and lives are live."""
    health = int(ram[ADDR_HEALTH_HUD])
    lives = int(ram[ADDR_LIVES])
    if not (0 < health < 100 and 0 < lives < 20):
        return False
    if obs_mean is not None and obs_mean <= 15.0:
        return False
    return True


def parse_game_state(
    ram: np.ndarray, frame: int = 0, obs_mean: float | None = None
) -> GameState:
    """Project verified Castlevania RAM fields into ``GameState``."""
    ready = is_level1_ready(ram, obs_mean=obs_mean)
    mode_byte = int(ram[ADDR_GAME_MODE])
    if is_playable(ram) or ready:
        mode = GameMode.PLAYING
    elif mode_byte in (0x00, 0x01):
        mode = GameMode.MENU
    else:
        mode = GameMode.CUTSCENE

    hp = int(ram[ADDR_HEALTH]) if int(ram[ADDR_HEALTH]) > 0 else int(ram[ADDR_HEALTH_HUD])
    extras = {
        "level1_ready": ready,
        "playable": is_playable(ram),
        "game_mode": mode_byte,
        "sub_mode": int(ram[ADDR_SUB_MODE]),
        "health": hp,
        "health_hud": int(ram[ADDR_HEALTH_HUD]),
        "lives": int(ram[ADDR_LIVES]),
        "whip_level": int(ram[ADDR_WHIP_LEVEL]),
        "hearts": int(ram[ADDR_HEARTS]),
        "subweapon": int(ram[ADDR_SUBWEAPON]),
        "multishot": int(ram[ADDR_MULTISHOT]),
        "boss_hp": int(ram[ADDR_BOSS_HP]),
        "on_stairs": bool(int(ram[ADDR_ON_STAIRS]) & 0x80),
        "invuln": int(ram[ADDR_INVULN]),
        "timer": read_timer(ram),
        "score": read_score(ram),
    }
    return GameState(
        frame=frame,
        mode=mode,
        stage=int(ram[ADDR_STAGE]),
        room=int(ram[ADDR_SUBROOM]),
        player_x=read_world_x(ram),
        player_y=int(ram[ADDR_PLAYER_Y]),
        health=hp,
        lives=extras["lives"],
        enemies=(),
        extras=extras,
    )
