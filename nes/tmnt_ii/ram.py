"""Verified WRAM map and state helpers for TMNT II: The Arcade Game (NES)."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from retro_harness.ram_state import EnemyState, GameMode, GameState

# Core global RAM addresses (verified on USA ROM via fceumm_fast_libretro).
ADDR_GAME_MODE = 0x0018
ADDR_FRAME_NMI = 0x001B
ADDR_FRAME_GAME = 0x0023
ADDR_TURTLE_P1 = 0x0033  # 0=Leo, 1=Mike, 2=Don, 3=Raph
ADDR_ENDING_PHASE = 0x0041  # 8 during ending cutscene / credits
ADDR_STAGE = 0x0042  # 0..11 gameplay stages, 12 = ending / credits
ADDR_SCROLL_FREE = 0x0043
ADDR_LIVES = 0x004D  # P1 reserve lives (BEST/REST on HUD)
ADDR_SCREEN_LOCK = 0x008B  # 1 = screen locked for combat wave, 0 = scrolling
ADDR_P1_KNOCKDOWN = 0x0091
ADDR_P1_IFRAMES = 0x0093
ADDR_SCROLL_X_LO = 0x00B1
ADDR_SCROLL_X_HI = 0x00B4  # high byte of horizontal camera scroll (0xFF during load)

ADDR_CONTINUES = 0x03D3  # default 3
ADDR_SCORE = 0x03F0  # P1 PTS low byte (+1 per Foot Soldier kill)
ADDR_SCORE_HI = 0x03F1  # P1 PTS high byte

# 18-slot Konami Structure-of-Arrays entity table (stride 0x12 = 18 bytes).
ENTITY_SLOTS = 18
ENTITY_STATE_BASE = 0x0400
ENTITY_SUBSTATE_BASE = 0x0412
ENTITY_TYPE_BASE = 0x0424
ENTITY_FLAGS_BASE = 0x0436  # bit 6 (0x40) = facing flag
ENTITY_VIS_Y_BASE = 0x046C  # visual Y (ground_y - jump_altitude)
ENTITY_X_BASE = 0x047E  # screen X
ENTITY_GND_Y_BASE = 0x04A2  # ground / 2.5D depth Y
ENTITY_HP_BASE = 0x0568  # entity HP

# Player 1 shortcuts (entity slot 0).
ADDR_PLAYER_STATE = ENTITY_STATE_BASE
ADDR_PLAYER_SUBSTATE = ENTITY_SUBSTATE_BASE
ADDR_PLAYER_TYPE = ENTITY_TYPE_BASE
ADDR_PLAYER_FLAGS = ENTITY_FLAGS_BASE
ADDR_PLAYER_VIS_Y = ENTITY_VIS_Y_BASE
ADDR_PLAYER_X = ENTITY_X_BASE
ADDR_PLAYER_Y = ENTITY_GND_Y_BASE
ADDR_HEALTH = ENTITY_HP_BASE  # 0..60 (0x00..0x3C)

# Boss HP addresses (slot 7 for almost all bosses; slot 9 for Fly Baxter; slot 10 for Shredder clone).
ADDR_BOSS_HP = ENTITY_HP_BASE + 7  # 0x056F
ADDR_FLY_BAXTER_HP = ENTITY_HP_BASE + 9  # 0x0571
ADDR_SHREDDER_CLONE_HP = ENTITY_HP_BASE + 10  # 0x0572

# NES OAM mirror (kept for legacy compatibility).
OAM_BASE = 0x0200
OAM_STRIDE = 4

BOSS_TYPES: dict[int, str] = {
    81: "Rocksteady",
    83: "Bebop",
    85: "Baxter (Human)",
    117: "Tora",
    87: "Baxter (Fly)",
    94: "Granitor",
    112: "Shogun",
    98: "General Traag",
    103: "Krang",
    109: "Shredder",
}

# Non-enemy props/shadows/hazards with sentinel HP (128 or 255).
PROP_TYPES: frozenset[int] = frozenset({0, 1, 15, 21, 28, 35, 48, 110, 135, 161, 163})

STAGE_NAMES: dict[int, str] = {
    0: "Scene 1-1: Fire Building",
    1: "Scene 1-2: April's Apartment (Rocksteady)",
    2: "Scene 2-1: NYC Streets (Bebop)",
    3: "Scene 2-2: NYC Sewers (Baxter Human)",
    4: "Scene 3-1: Snowy Central Park (Tora)",
    5: "Scene 3-2: Parking Garage (Baxter Fly)",
    6: "Scene 4-1: Highway / Skateboard 1",
    7: "Scene 4-2: Highway / Skateboard 2",
    8: "Scene 5: Secret Factory (Granitor)",
    9: "Scene 6: Dojo (Shogun)",
    10: "Scene 7-1: Technodrome (General Traag)",
    11: "Scene 7-2: Technodrome Core (Krang & Shredder)",
    12: "Ending / Staff Credits",
}

# Safe walkable Y-depth bands per stage (matches true entity ground_y bounds).
STAGE_SAFE_Y: dict[int, tuple[int, int]] = {
    0: (132, 216),
    1: (132, 216),
    2: (132, 232),
    3: (132, 212),
    4: (136, 218),
    5: (132, 218),
    6: (140, 216),
    7: (140, 216),
    8: (132, 216),
    9: (136, 218),
    10: (136, 216),
    11: (136, 216),
}


class Entity(NamedTuple):
    slot: int
    etype: int
    x: int
    y: int  # ground/depth Y
    vis_y: int  # visual Y (y - jump altitude)
    hp: int
    state: int
    flags: int


def read_u8(ram: np.ndarray | bytes | memoryview, address: int) -> int:
    """Read one WRAM byte."""
    return int(ram[address])


def read_score(ram: np.ndarray | bytes | memoryview) -> int:
    """Read 16-bit P1 score (PTS)."""
    return int(ram[ADDR_SCORE]) | (int(ram[ADDR_SCORE_HI]) << 8)


def read_scroll_x(ram: np.ndarray | bytes | memoryview) -> int:
    """Read 16-bit horizontal camera scroll (0 when hi byte is sentinel >= 128)."""
    hi = int(ram[ADDR_SCROLL_X_HI])
    if hi >= 128:
        return 0
    return (hi << 8) | int(ram[ADDR_SCROLL_X_LO])


def read_player_pos(ram: np.ndarray | bytes | memoryview) -> tuple[int, int, int]:
    """Return ``(x, ground_y, jump_z)`` for Player 1 from WRAM."""
    x = int(ram[ADDR_PLAYER_X])
    y = int(ram[ADDR_PLAYER_Y])
    vis_y = int(ram[ADDR_PLAYER_VIS_Y])
    z = max(0, y - vis_y)
    return x, y, z


def read_entities(ram: np.ndarray | bytes | memoryview) -> list[Entity]:
    """Return all active damageable enemies/bosses in entity slots 4..17."""
    out: list[Entity] = []
    stage = int(ram[ADDR_STAGE])
    for i in range(4, ENTITY_SLOTS):
        etype = int(ram[ENTITY_TYPE_BASE + i])
        hp = int(ram[ENTITY_HP_BASE + i])
        if etype in PROP_TYPES or hp == 0 or hp >= 240:
            continue
        # Sentinel 128 is used by static props/cones/hazards unless it is a known boss
        if hp == 128 and etype not in BOSS_TYPES:
            continue
        # In Stage 11, slot 10 is Shredder's clone (keep separate from real Shredder in slot 7)
        if stage == 11 and i == 10 and etype == 109:
            continue
        x = int(ram[ENTITY_X_BASE + i])
        y = int(ram[ENTITY_GND_Y_BASE + i])
        vis_y = int(ram[ENTITY_VIS_Y_BASE + i])
        state = int(ram[ENTITY_STATE_BASE + i])
        flags = int(ram[ENTITY_FLAGS_BASE + i])
        if y == 0 and vis_y == 0:
            continue
        out.append(Entity(i, etype, x, y, vis_y, hp, state, flags))
    return out


def read_shredder_clone(ram: np.ndarray | bytes | memoryview) -> Entity | None:
    """Return Stage 11 Shredder clone (slot 10) if currently active."""
    if int(ram[ADDR_STAGE]) != 11:
        return None
    i = 10
    etype = int(ram[ENTITY_TYPE_BASE + i])
    hp = int(ram[ENTITY_HP_BASE + i])
    if etype == 109 and 0 < hp < 240:
        return Entity(
            i,
            etype,
            int(ram[ENTITY_X_BASE + i]),
            int(ram[ENTITY_GND_Y_BASE + i]),
            int(ram[ENTITY_VIS_Y_BASE + i]),
            hp,
            int(ram[ENTITY_STATE_BASE + i]),
            int(ram[ENTITY_FLAGS_BASE + i]),
        )
    return None


def find_boss(ram: np.ndarray | bytes | memoryview) -> Entity | None:
    """Return the active stage boss entity if present and alive."""
    stage = int(ram[ADDR_STAGE])
    # Fly Baxter lives in slot 9; all other bosses (incl. Krang & Real Shredder) live in slot 7.
    candidates = (9, 7) if stage == 5 else (7, 9)
    for i in candidates:
        etype = int(ram[ENTITY_TYPE_BASE + i])
        hp = int(ram[ENTITY_HP_BASE + i])
        if etype in BOSS_TYPES and 0 < hp <= 230:
            return Entity(
                i,
                etype,
                int(ram[ENTITY_X_BASE + i]),
                int(ram[ENTITY_GND_Y_BASE + i]),
                int(ram[ENTITY_VIS_Y_BASE + i]),
                hp,
                int(ram[ENTITY_STATE_BASE + i]),
                int(ram[ENTITY_FLAGS_BASE + i]),
            )
    return None


def is_ending_or_credits(ram: np.ndarray | bytes | memoryview) -> bool:
    """True once Shredder is defeated and the ending/credits sequence (stage 12) is active."""
    return (
        int(ram[ADDR_STAGE]) == 12
        and int(ram[ADDR_ENDING_PHASE]) == 8
        and int(ram[ADDR_BOSS_HP]) == 0
    )


def player_screen_x(ram: np.ndarray | bytes | memoryview) -> int:
    """P1 screen X from WRAM, with OAM fallback for synthetic unit tests."""
    wx = int(ram[ADDR_PLAYER_X])
    if wx > 0:
        return wx
    xs: list[int] = []
    for i in range(40):
        base = OAM_BASE + i * OAM_STRIDE
        y = read_u8(ram, base)
        x = read_u8(ram, base + 3)
        if 100 <= y <= 175 and 8 <= x <= 248:
            xs.append(x)
    return max(xs) if xs else read_u8(ram, OAM_BASE + 3)


def player_screen_y(ram: np.ndarray | bytes | memoryview) -> int:
    """P1 ground/depth Y from WRAM, with OAM fallback for synthetic unit tests."""
    wy = int(ram[ADDR_PLAYER_Y])
    if wy > 0:
        return wy
    ys: list[int] = []
    for i in range(40):
        base = OAM_BASE + i * OAM_STRIDE
        y = read_u8(ram, base)
        x = read_u8(ram, base + 3)
        if 100 <= y <= 175 and 8 <= x <= 248:
            ys.append(y)
    if not ys:
        return read_u8(ram, OAM_BASE)
    ys.sort()
    return ys[len(ys) // 2]


def is_level1_ready(ram, obs_mean: float | None = None) -> bool:
    """True once Stage 1 combat health/lives are live."""
    health = int(ram[ADDR_HEALTH])
    lives = int(ram[ADDR_LIVES])
    if not (0 < health <= 60 and lives < 200):
        return False
    if obs_mean is not None and obs_mean <= 30.0:
        return False
    return True


def snap_ram(ram: np.ndarray | bytes | memoryview) -> dict[str, int]:
    """Compact dictionary of verified RAM fields for logging and manifests."""
    boss = find_boss(ram)
    return {
        "stage": int(ram[ADDR_STAGE]),
        "ending_phase": int(ram[ADDR_ENDING_PHASE]),
        "scroll_x": read_scroll_x(ram),
        "lock": int(ram[ADDR_SCREEN_LOCK]),
        "px": int(ram[ADDR_PLAYER_X]),
        "py": int(ram[ADDR_PLAYER_Y]),
        "pz": max(0, int(ram[ADDR_PLAYER_Y]) - int(ram[ADDR_PLAYER_VIS_Y])),
        "hp": int(ram[ADDR_HEALTH]),
        "lives": int(ram[ADDR_LIVES]),
        "continues": int(ram[ADDR_CONTINUES]),
        "score": read_score(ram),
        "boss_type": boss.etype if boss else 0,
        "boss_hp": boss.hp if boss else 0,
        "n_enemies": len(read_entities(ram)),
    }


def parse_game_state(ram: np.ndarray, frame: int = 0) -> GameState:
    """Project verified WRAM fields into ``GameState``."""
    ready = is_level1_ready(ram)
    health = read_u8(ram, ADDR_HEALTH)
    lives = read_u8(ram, ADDR_LIVES)
    score = read_score(ram)
    stage = read_u8(ram, ADDR_STAGE)
    scroll_x = read_scroll_x(ram)
    sx = player_screen_x(ram)
    sy = player_screen_y(ram)
    player_dead = health == 0
    entities = read_entities(ram)
    enemies = tuple(
        EnemyState(slot=e.slot, x=e.x, y=e.y, health=e.hp, state=e.state)
        for e in entities
    )
    extras = {
        "level1_ready": ready,
        "ram_map_partial": False,
        "score": score,
        "player_sx": sx,
        "player_sy": sy,
        "scroll_x": scroll_x,
        "screen_lock": read_u8(ram, ADDR_SCREEN_LOCK),
        "health": health,
        "lives": lives,
        "continues": read_u8(ram, ADDR_CONTINUES),
        "ending": is_ending_or_credits(ram),
    }
    return GameState(
        frame=frame,
        mode=GameMode.PLAYING if ready else GameMode.MENU,
        stage=stage,
        room=scroll_x >> 8,
        player_x=sx,
        player_y=sy,
        health=health,
        lives=lives,
        enemies=enemies,
        player_dead=player_dead,
        extras=extras,
    )
