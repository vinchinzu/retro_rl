"""Verified RAM fields for Contra (NES)."""

from __future__ import annotations

import numpy as np

from retro_harness.ram_state import GameMode, GameState

# Core game & stage state
ADDR_FLAG = 0x0008
ADDR_GAME_MODE = 0x002C  # 00=title/ending, 02=stage intro, 03=load, 04=play, 08=clear, 09=ending
ADDR_SUB_MODE = 0x002D  # ending sub-mode (when stage==8 & mode==0): 01=chopper escape, 02=credits
ADDR_STAGE = 0x0030  # 0..7 = Stages 1..8, 8 = Ending/Credits
ADDR_LIVES = 0x0032  # P1 reserve lives (2=3 total, 29=30 total via Konami code)

# Universal stage progress counter (horizontal scroll, vertical climb, or 3D room/walk)
ADDR_SCROLL_HI = 0x0064  # Horizontal/vertical page high byte, or 3D Base room index (0..8)
ADDR_SCROLL_LO = 0x0065  # Horizontal/vertical pixel low byte, or 3D corridor walk step (0..3)
ADDR_SCROLL_Y_HI = 0x0066
ADDR_SCROLL_Y_LO = 0x0067
ADDR_ROOM_INTRO_TIMER = 0x0074  # 3D Base room entry walk-in countdown (>0 while entering)
ADDR_BASE3D_BARRIER = 0x0086  # 3D Base remaining sensors / barrier active count (0 = door open)

# Player 1 state
ADDR_P1_STATE = 0x0090  # 01=alive, 02=dying, 00=dead/respawning
ADDR_P1_WEAPON = 0x00AA  # low nibble: 0=Rifle, 1=M, 2=F, 3=S, 4=L; bit 4 (0x10)=Rapid
ADDR_P1_INVULN = 0x00B4  # non-zero during death / invulnerability
ADDR_P1_CROUCH = 0x00BC  # 0=standing, 2=crouching/prone
ADDR_P1_Y = 0x031A  # P1 screen Y
ADDR_P1_BULLET_Y_BASE = 0x031C  # 8 player bullet Y slots
ADDR_P1_X = 0x0334  # P1 screen X

# Enemy / Boss arrays (16 slots each)
ADDR_ENEMY_Y_BASE = 0x0324  # 16 enemy screen Y slots
ADDR_ENEMY_X_BASE = 0x033E  # 16 enemy screen X slots
ADDR_ENEMY_STATE_BASE = 0x04B8  # 16 enemy status/active slots (0=inactive, 2=closed, 3=opening, 4=open)
ADDR_ENEMY_HP_BASE = 0x0578  # 16 enemy HP slots (240+=invincible scenery/barrier)

# Score (little-endian units of 100 points)
ADDR_SCORE_LO = 0x07E2
ADDR_SCORE_HI = 0x07E3

WEAPON_NAMES: dict[int, str] = {
    0: "Rifle",
    1: "Machine Gun",
    2: "Fireball",
    3: "Spread Gun",
    4: "Laser",
}


def is_level1_ready(ram: np.ndarray, obs_mean: float | None = None) -> bool:
    """True once Stage 1 lives/flag are live (supports both 3-life and 30-life Konami boot)."""
    lives = int(ram[ADDR_LIVES])
    flag = int(ram[ADDR_FLAG])
    mode = int(ram[ADDR_GAME_MODE])
    if mode == 4 and int(ram[ADDR_P1_STATE]) == 1 and 0 < lives <= 40:
        if obs_mean is not None and obs_mean <= 20.0:
            return False
        return True
    if not (0 < lives < 10 and flag > 0):
        return False
    if obs_mean is not None and obs_mean <= 20.0:
        return False
    return True


def is_ending_credits(ram: np.ndarray) -> bool:
    """True once Stage 8 Red Falcon's Heart is defeated and Island Escape / Credits are active."""
    stage = int(ram[ADDR_STAGE])
    mode = int(ram[ADDR_GAME_MODE])
    sub = int(ram[ADDR_SUB_MODE])
    return stage >= 8 and mode == 0 and sub in (1, 2)


def parse_game_state(
    ram: np.ndarray, frame: int = 0, obs_mean: float | None = None
) -> GameState:
    """Project verified Contra (NES) RAM fields into ``GameState``."""
    mode_byte = int(ram[ADDR_GAME_MODE])
    sub_byte = int(ram[ADDR_SUB_MODE])
    stage_idx = int(ram[ADDR_STAGE])
    lives = int(ram[ADDR_LIVES])
    scroll = (int(ram[ADDR_SCROLL_HI]) << 8) | int(ram[ADDR_SCROLL_LO])
    px = int(ram[ADDR_P1_X])
    py = int(ram[ADDR_P1_Y])
    p1_state = int(ram[ADDR_P1_STATE])
    weap_byte = int(ram[ADDR_P1_WEAPON])
    score_100 = int(ram[ADDR_SCORE_LO]) | (int(ram[ADDR_SCORE_HI]) << 8)
    ready = is_level1_ready(ram, obs_mean=obs_mean)
    credits = is_ending_credits(ram)

    if credits:
        gmode = GameMode.ENDING
    elif mode_byte == 8:
        gmode = GameMode.LEVEL_COMPLETE
    elif mode_byte == 4 or ready:
        gmode = GameMode.PLAYING
    elif mode_byte in (2, 3, 9):
        gmode = GameMode.CUTSCENE
    else:
        gmode = GameMode.MENU

    extras = {
        "level1_ready": ready,
        "ram_map_partial": False,
        "lives": lives,
        "flag": int(ram[ADDR_FLAG]),
        "mode_byte": mode_byte,
        "sub_mode": sub_byte,
        "scroll": scroll,
        "room_3d": int(ram[ADDR_SCROLL_HI]),
        "barrier_3d": int(ram[ADDR_BASE3D_BARRIER]),
        "p1_state": p1_state,
        "weapon_byte": weap_byte,
        "weapon_name": WEAPON_NAMES.get(weap_byte & 0x0F, "Unknown"),
        "rapid_fire": bool(weap_byte & 0x10),
        "crouching": bool(ram[ADDR_P1_CROUCH]),
        "score_points": score_100 * 100,
        "ending_credits": credits,
    }
    return GameState(
        frame=frame,
        mode=gmode,
        stage=stage_idx + 1,
        room=int(ram[ADDR_SCROLL_HI]),
        player_x=px,
        player_y=py,
        health=1 if p1_state == 1 else 0,
        lives=lives,
        enemies=(),
        extras=extras,
    )
