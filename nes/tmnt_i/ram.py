"""Verified RAM map and state readers for Teenage Mutant Ninja Turtles (NES).

All addresses verified on USA ROM (SHA-1 89adf2d9e453fc7fc491f968495c80c0c4a568d5)
under ``fceumm`` / ``fceumm_fast_libretro``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from retro_harness.ram_state import GameMode, GameState

# Core progression & mode
ADDR_PAUSE_ACTIVE = 0x0035  # 1 when Information/Pause menu is open, 0 in live play
ADDR_LIVE_PLAY = 0x0036     # 1 in live play, 0 in pause menu
ADDR_AREA = 0x0048          # 0=Area1, 1=Area2(Dam), 2=Area3(NYC), 3=Area4(Airport), 4=Area5(Base), 5=Area6(Technodrome)
ADDR_ROOM = 0x0049          # Overworld IDs: 16(A1), 22(A2), 26(A3), 53(A4), 71(A5); side-scroll room/building IDs otherwise
ADDR_SCROLL_X_LO = 0x004F   # 16-bit camera scroll X (LE)
ADDR_SCROLL_X_HI = 0x0050
ADDR_SCROLL_Y_LO = 0x0051   # 16-bit camera scroll Y (LE)
ADDR_SCROLL_Y_HI = 0x0052
ADDR_MODE_59 = 0x0059       # 0/1=boot/title, 2=overworld play, 3=pause/transition, 4/6=side-scroll/swim, 5=boss-clear jingle
ADDR_ACTIVE_TURTLE = 0x0067 # 0=Leo, 1=Raph, 2=Mike, 3=Don
ADDR_SUBWEAPON_BASE = 0x0073 # u8[4]: Leo(0x73), Raph(0x74), Mike(0x75), Don(0x76); 0=none, 1=shuriken, 2=triple, 3=boomerang, 4=scroll
ADDR_HEALTH_BASE = 0x0077   # u8[4]: Leo(0x77), Raph(0x78), Mike(0x79), Don(0x7A); 0..128 (0x80 max; <=0x40 low-HP power bonus)
ADDR_HEALTH_1 = 0x0077      # Backwards-compatible alias for Leo HP
ADDR_DAM_BOMBS = 0x007D     # Area 2 Dam bombs defused bitmask (8 bits; 0xFF = all 8 defused)
ADDR_GAMEOVER = 0x009E      # 0=playing, nonzero=game over
ADDR_TURTLE_MIRROR = 0x00A0 # Active turtle mirror during gameplay
ADDR_PAUSE_FLAG = 0x00A1    # 0xB0 (176) when pause/map menu active
ADDR_ROPES = 0x00A7         # Rope count
ADDR_AMMO_BASE = 0x00A8     # u8[4]: subweapon ammo per turtle (Leo..Don)
ADDR_DAM_TIMER = 0x00BB     # Area 2 Dam countdown timer
ADDR_MISSILES = 0x00BF      # Area 3 Party Wagon missiles
ADDR_SCORE = 0x00C2         # BCD score
ADDR_END_CC = 0x00CC        # 3 during Ending cutscene / credits
ADDR_END_CD = 0x00CD        # 1 during Ending cutscene / credits
ADDR_END_D1 = 0x00D1        # 1 (or 3 depending on ending scene/state) after Shredder defeat / ending cutscene
ADDR_IN_VAN = 0x00D3        # Area 3: 1 when inside Party Wagon, 0 on foot

# Unified Block 4/5 entity table (16 columns: col 0 = Player, cols 1..15 = weapons/enemies/bosses)
ADDR_ENT_TYPE = 0x0400      # u8[16] sprite/object type ID
ADDR_ENT_FLAGS = 0x0450     # u8[16] flags; col 0 bit 0: 0=facing right, 1=facing left
ADDR_ENT_Y = 0x0460         # u8[16] screen/local Y px (0x0460 = Player Y)
ADDR_ENT_Y_SUB = 0x0470     # u8[16] Y subpixel
ADDR_ENT_X = 0x0480         # u8[16] screen/local X px (0x0480 = Player X)
ADDR_ENT_X_SUB = 0x0490     # u8[16] X subpixel
ADDR_PLAYER_Y = 0x0460
ADDR_PLAYER_X = 0x0480
ADDR_PLAYER_STATE = 0x0500  # Player state / invuln flags
ADDR_PLAYER_IFRAMES = 0x0540 # Player invulnerability frames countdown
ADDR_ENT_HP = 0x0560        # u8[16] entity HP; slot 5 (0x0565) is primary boss HP
ADDR_BOSS_HP = 0x0565

# Overworld room IDs per Area (0..4; Area 5/Technodrome interior has no overworld)
OVERWORLD_ROOMS: dict[int, int] = {
    0: 16,
    1: 22,
    2: 26,
    3: 53,
    4: 71,
}

# Turtle indices
TURTLE_LEO = 0
TURTLE_RAPH = 1
TURTLE_MIKE = 2
TURTLE_DON = 3


@dataclass(frozen=True)
class Entity:
    slot: int
    etype: int
    x: int
    y: int
    hp: int
    flags: int


def read_scroll_x(ram: bytes | memoryview | np.ndarray) -> int:
    return int(ram[ADDR_SCROLL_X_LO]) | (int(ram[ADDR_SCROLL_X_HI]) << 8)


def read_scroll_y(ram: bytes | memoryview | np.ndarray) -> int:
    return int(ram[ADDR_SCROLL_Y_LO]) | (int(ram[ADDR_SCROLL_Y_HI]) << 8)


def read_world_pos(ram: bytes | memoryview | np.ndarray) -> tuple[int, int]:
    return (read_scroll_x(ram) + int(ram[ADDR_PLAYER_X]), read_scroll_y(ram) + int(ram[ADDR_PLAYER_Y]))


def active_turtle(ram: bytes | memoryview | np.ndarray) -> int:
    return int(ram[ADDR_ACTIVE_TURTLE]) & 0x03


def turtle_hps(ram: bytes | memoryview | np.ndarray) -> tuple[int, int, int, int]:
    return (
        int(ram[ADDR_HEALTH_BASE]),
        int(ram[ADDR_HEALTH_BASE + 1]),
        int(ram[ADDR_HEALTH_BASE + 2]),
        int(ram[ADDR_HEALTH_BASE + 3]),
    )


def active_hp(ram: bytes | memoryview | np.ndarray) -> int:
    idx = active_turtle(ram)
    return int(ram[ADDR_HEALTH_BASE + idx])


def total_hp(ram: bytes | memoryview | np.ndarray) -> int:
    return sum(turtle_hps(ram))


def alive_turtles(ram: bytes | memoryview | np.ndarray) -> int:
    return sum(1 for h in turtle_hps(ram) if h > 0)


def active_subweapon(ram: bytes | memoryview | np.ndarray) -> tuple[int, int]:
    idx = active_turtle(ram)
    return int(ram[ADDR_SUBWEAPON_BASE + idx]), int(ram[ADDR_AMMO_BASE + idx])


def dam_bombs_defused(ram: bytes | memoryview | np.ndarray) -> int:
    return int(ram[ADDR_DAM_BOMBS]).bit_count()


def player_facing_left(ram: bytes | memoryview | np.ndarray) -> bool:
    return bool(int(ram[ADDR_ENT_FLAGS]) & 0x01)


def is_overworld(ram: bytes | memoryview | np.ndarray) -> bool:
    area = int(ram[ADDR_AREA])
    return OVERWORLD_ROOMS.get(area) == int(ram[ADDR_ROOM])


def is_paused(ram: bytes | memoryview | np.ndarray) -> bool:
    return int(ram[ADDR_PAUSE_ACTIVE]) != 0


def read_enemies(ram: bytes | memoryview | np.ndarray) -> list[Entity]:
    """Read active non-player entities from Block 4/5 (slots 5..15)."""
    out: list[Entity] = []
    for slot in range(5, 16):
        et = int(ram[ADDR_ENT_TYPE + slot])
        hp = int(ram[ADDR_ENT_HP + slot])
        if et == 0 and hp == 0:
            continue
        out.append(
            Entity(
                slot=slot,
                etype=et,
                x=int(ram[ADDR_ENT_X + slot]),
                y=int(ram[ADDR_ENT_Y + slot]),
                hp=hp,
                flags=int(ram[ADDR_ENT_FLAGS + slot]),
            )
        )
    return out


def is_level1_ready(ram: Any, obs_mean: float | None = None) -> bool:
    """True on the outdoor Area 1 map (bright frame + health initialized)."""
    health = int(ram[ADDR_HEALTH_1])
    if health <= 0:
        return False
    if obs_mean is not None and obs_mean <= 100.0:
        return False
    return True


def is_ending_or_credits(ram: bytes | memoryview | np.ndarray) -> bool:
    """True during TMNT (NES) post-Shredder ending cutscene / credits sequence.

    Verified on USA ROM: after Shredder's HP (0x0565) hits 0 in Area 6 (0x0048=5)
    Control Room (0x0049=20), the ending sequence sets 0x00CC=3, 0x00CD=1,
    and 0x00D1 in {1, 3} while 0x009E (Game Over) remains 0.
    """
    return (
        int(ram[ADDR_AREA]) == 5
        and int(ram[ADDR_ROOM]) == 20
        and int(ram[ADDR_GAMEOVER]) == 0
        and int(ram[ADDR_BOSS_HP]) == 0
        and int(ram[ADDR_END_CC]) == 3
        and int(ram[ADDR_END_CD]) == 1
        and int(ram[ADDR_END_D1]) in (1, 3)
    )


def ending_summary(ram: bytes | memoryview | np.ndarray) -> dict[str, Any]:
    """Compact RAM summary for M7 manifest evidence."""
    return {
        "area": int(ram[ADDR_AREA]),
        "room": int(ram[ADDR_ROOM]),
        "gameover": int(ram[ADDR_GAMEOVER]),
        "boss_hp": int(ram[ADDR_BOSS_HP]),
        "end_cc": int(ram[ADDR_END_CC]),
        "end_cd": int(ram[ADDR_END_CD]),
        "end_d1": int(ram[ADDR_END_D1]),
        "active_turtle": active_turtle(ram),
        "turtle_hps": list(turtle_hps(ram)),
        "alive_turtles": alive_turtles(ram),
        "dam_bombs_mask": int(ram[ADDR_DAM_BOMBS]),
    }


def parse_game_state(ram: np.ndarray, frame: int = 0) -> GameState:
    """Project verified RAM fields into ``GameState``."""
    ready = is_level1_ready(ram)
    ending = is_ending_or_credits(ram)
    area = int(ram[ADDR_AREA]) if ADDR_AREA < len(ram) else 0
    room = int(ram[ADDR_ROOM]) if ADDR_ROOM < len(ram) else 0
    px = int(ram[ADDR_PLAYER_X]) if ADDR_PLAYER_X < len(ram) else 0
    py = int(ram[ADDR_PLAYER_Y]) if ADDR_PLAYER_Y < len(ram) else 0
    hps = turtle_hps(ram) if ADDR_HEALTH_BASE + 3 < len(ram) else (0, 0, 0, 0)
    idx = active_turtle(ram) if ADDR_ACTIVE_TURTLE < len(ram) else 0
    cur_hp = hps[idx] if 0 <= idx < 4 else 0
    alive = sum(1 for h in hps if h > 0)

    if ending:
        mode = GameMode.CUTSCENE
    elif ready or total_hp(ram) > 0:
        mode = GameMode.PLAYING
    else:
        mode = GameMode.MENU

    extras: dict[str, Any] = {
        "level1_ready": ready,
        "ram_map_partial": False,
        "area": area,
        "room": room,
        "active_turtle": idx,
        "turtle_hps": list(hps),
        "dam_bombs": dam_bombs_defused(ram) if ADDR_DAM_BOMBS < len(ram) else 0,
        "ropes": int(ram[ADDR_ROPES]) if ADDR_ROPES < len(ram) else 0,
        "missiles": int(ram[ADDR_MISSILES]) if ADDR_MISSILES < len(ram) else 0,
        "gameover": int(ram[ADDR_GAMEOVER]) if ADDR_GAMEOVER < len(ram) else 0,
        "score": int(ram[ADDR_SCORE]) if ADDR_SCORE < len(ram) else 0,
        "boss_hp": int(ram[ADDR_BOSS_HP]) if ADDR_BOSS_HP < len(ram) else 0,
        "ending": ending,
    }
    return GameState(
        frame=frame,
        mode=mode,
        stage=area + 1,
        room=room,
        player_x=px,
        player_y=py,
        health=cur_hp,
        lives=alive,
        enemies=(),
        extras=extras,
    )
