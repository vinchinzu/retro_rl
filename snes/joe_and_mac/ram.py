"""Verified WRAM fields for Joe & Mac (SNES)."""

from __future__ import annotations

import numpy as np

from retro_harness.ram_state import GameMode, GameState

ADDR_HORIZONTAL_PROGRESS = 0x006C
ADDR_CAM_X = 0x006C
ADDR_CAM_Y = 0x006E
ADDR_GAMEPLAY_ACTIVE = 0x0081
ADDR_STAGE_ID = 0x0081
ADDR_ACTOR_STATE = 0x0082
ADDR_STAGE_PHASE = 0x0082
ADDR_SWARM_COUNTER = 0x0083

ADDR_PLAYER_FLAGS = 0x0800
ADDR_PLAYER_STATE = 0x0801
ADDR_PLAYER_X = 0x0803
ADDR_PLAYER_Y = 0x0806
ADDR_PLAYER_VY = 0x0816
ADDR_WEAPON_INV = 0x081A
ADDR_HP = 0x081C
ADDR_INVULN_TIMER = 0x081D
ADDR_ACTION_ANIM = 0x081E
ADDR_LIVES = 0x0822
ADDR_CHARGE_TIMER = 0x0823
ADDR_BOSS_HITS = 0x0824

ADDR_BOSS_FLAGS = 0x1100
ADDR_BOSS_AI_STATE = 0x1101
ADDR_BOSS_X = 0x1103
ADDR_BOSS_Y = 0x1106
ADDR_BOSS_HP = 0x111C
ADDR_BOSS_HURT = 0x111D

MODE_MENU_OR_MAP = 0
MODE_ENDING_CREDITS = 28
MODE_CONTINUE = 29


def read_u16(ram: np.ndarray, address: int) -> int:
    """Read one little-endian unsigned word from WRAM."""
    return int(ram[address]) | (int(ram[address + 1]) << 8)


def _read_u8_safe(ram: np.ndarray, address: int) -> int:
    return int(ram[address]) if address < len(ram) else 0


def _read_u16_safe(ram: np.ndarray, address: int) -> int:
    return read_u16(ram, address) if address + 1 < len(ram) else 0


def parse_game_state(ram: np.ndarray, frame: int = 0) -> GameState:
    """Project verified Joe & Mac WRAM fields into ``GameState``."""
    stage_id = _read_u8_safe(ram, ADDR_STAGE_ID)
    cam_x = _read_u16_safe(ram, ADDR_CAM_X)
    cam_y = _read_u16_safe(ram, ADDR_CAM_Y)
    actor_state = _read_u8_safe(ram, ADDR_ACTOR_STATE)
    raw_px = _read_u16_safe(ram, ADDR_PLAYER_X)
    player_x = raw_px if raw_px > 0 else cam_x
    player_y = _read_u16_safe(ram, ADDR_PLAYER_Y)
    health = _read_u8_safe(ram, ADDR_HP)
    lives = _read_u8_safe(ram, ADDR_LIVES)
    boss_hp = _read_u8_safe(ram, ADDR_BOSS_HP)

    if 1 <= stage_id <= 12:
        mode = GameMode.PLAYING
    elif stage_id == MODE_ENDING_CREDITS:
        mode = GameMode.ENDING
    elif stage_id == MODE_CONTINUE:
        mode = GameMode.CONTINUE
    else:
        mode = GameMode.MENU

    return GameState(
        frame=frame,
        mode=mode,
        stage=stage_id if 1 <= stage_id <= 12 else 0,
        room=actor_state,
        player_x=player_x,
        player_y=player_y,
        health=health,
        lives=lives,
        enemies=(),
        extras={
            "gameplay_active": stage_id,
            "stage_id": stage_id,
            "horizontal_progress": cam_x,
            "cam_x": cam_x,
            "cam_y": cam_y,
            "actor_state": actor_state,
            "weapon_inv": _read_u8_safe(ram, ADDR_WEAPON_INV),
            "boss_hp": boss_hp,
            "boss_ai_state": _read_u8_safe(ram, ADDR_BOSS_AI_STATE),
            "ram_map_partial": False,
        },
    )
