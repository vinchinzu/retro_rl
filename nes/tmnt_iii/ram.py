"""Verified WRAM map and state helpers for TMNT III: The Manhattan Project (NES)."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from retro_harness.ram_state import EnemyState, GameMode, GameState

# Core global RAM addresses (verified on USA ROM via fceumm_fast_libretro).
ADDR_FRAME_COUNTER = 0x0023
ADDR_GAME_MODE = 0x0040  # 0=title, 1=turtle select, 14=active play, 16=clear/ending, 18=credits end
ADDR_SUB_MODE = 0x0041  # cutscene / ending sub-phase (1..18 during post-Super-Shredder ending)
ADDR_STAGE_TIMER = 0x0053  # stage countdown timer (e.g. 150..0)
ADDR_SCENE = 0x0058  # internal scene ID 0..14 across 8 numbered stages
ADDR_TURTLE_P1 = 0x0068  # 0=Leo, 1=Raph, 2=Mike, 3=Don
ADDR_TURTLE_P2 = 0x0069
ADDR_LIVES = 0x006A  # low nibble = reserve lives; bits 6-7 (0xC0) set while dying
ADDR_LIVES_P2 = 0x006B
ADDR_SCORE = 0x006C  # P1 score high byte (2-byte BE BCD/hex progression)
ADDR_SCORE_LO = 0x006D  # P1 score low byte
ADDR_SCREEN_LOCK = 0x0078  # 0x80 (128) = screen locked for wave/boss, 0 = scrolling
ADDR_SCROLL_FREE = 0x0079  # 1 = scrolling freely, 0 = locked
ADDR_SCROLL_X_LO = 0x007B  # camera horizontal scroll low byte
ADDR_SCROLL_X_HI = 0x007C  # camera horizontal scroll high byte
ADDR_SCROLL_Y_LO = 0x007D  # camera vertical scroll low byte
ADDR_SCROLL_Y_HI = 0x007E  # camera vertical scroll high byte
ADDR_CONTINUES = 0x07B0  # continues remaining (default 3)

# Konami Structure-of-Arrays (SoA) entity tables.
# Indices in 0x41E/0x43C/0x478/0x496/0x4B4:
#   0 = P1, 1 = P2, 2..9 = enemy slots s=1..8 (so enemy slot s maps to table index s + 1).
# Enemy HP table 0x0620+s uses s=1..8 (s=8 / 0x0628 is ALWAYS the stage boss!).
# Multi-bar (>255 HP) bosses (Shredder, Krang, Super Shredder) store remaining 256-HP
# bars in 0x0688 (total HP = max(0, ram[0x0688] - 1) * 256 + ram[0x0628]).
ENTITY_STATE_BASE = 0x041E
ENTITY_FACING_BASE = 0x043C  # 0x00 = right, 0x40 = left
ENTITY_X_BASE = 0x0478
ENTITY_Y_BASE = 0x0496  # ground / 2.5D depth Y
ENTITY_Z_BASE = 0x04B4  # jump altitude Z (0 on ground, >0 airborne)

ENEMY_HP_BASE = 0x0620  # slots 1..8 (8 = boss)
ENEMY_HP_HI_BASE = 0x0680  # slot 8 (0x0688) = multi-bar boss HP phase counter
ENEMY_TYPE_BASE = 0x0640  # slots 1..8
ENEMY_FLAGS_BASE = 0x05E0  # slots 1..8 (0x80 = indestructible hazard/mine in surfing)

# Player 1 shortcuts (slot 0 in position/state tables; dedicated HP & iframes bytes).
ADDR_PLAYER_STATE = ENTITY_STATE_BASE  # 3=idle, 2=walk, 34..37=B, 52/61=Down+B, 69=jump, 85..90=A+B special
ADDR_PLAYER_FACING = ENTITY_FACING_BASE
ADDR_PLAYER_X = ENTITY_X_BASE
ADDR_PLAYER_Y = ENTITY_Y_BASE
ADDR_PLAYER_Z = ENTITY_Z_BASE
ADDR_HEALTH = 0x04F1  # 0..127 = ALIVE (127=full 16 bars, 0=final bar/free special!); >=128 = DEAD!
ADDR_HEALTH_P2 = 0x04F2
ADDR_P1_IFRAMES = 0x04FF  # invulnerability frames (255 during A+B special)

# Boss shortcuts (enemy slot 8 -> entity table index 9).
BOSS_SLOT = 8
ADDR_BOSS_HP = ENEMY_HP_BASE + BOSS_SLOT  # 0x0628
ADDR_BOSS_HP_HI = ENEMY_HP_HI_BASE + BOSS_SLOT  # 0x0688
ADDR_BOSS_X = ENTITY_X_BASE + BOSS_SLOT + 1  # 0x0481
ADDR_BOSS_Y = ENTITY_Y_BASE + BOSS_SLOT + 1  # 0x049F
ADDR_BOSS_Z = ENTITY_Z_BASE + BOSS_SLOT + 1  # 0x04BD
ADDR_BOSS_STATE = ENTITY_STATE_BASE + BOSS_SLOT + 1  # 0x0427
ADDR_BOSS_TYPE = ENEMY_TYPE_BASE + BOSS_SLOT  # 0x0648

SCENE_NAMES: dict[int, str] = {
    0: "Scene 1: Beach (Rocksteady)",
    1: "Scene 2-1: Ocean Surfboard",
    2: "Scene 2-2: Marine Battleship (Groundchuck)",
    3: "Scene 3: Brooklyn Bridge (Slash & Bebop)",
    4: "Scene 4-1: Manhattan Ruins",
    5: "Scene 4-2: Underground Cavern (Dirtbag)",
    6: "Scene 5-1: Upper Sewer (Mother Mouser)",
    7: "Scene 5-2: Lower Sewer (Leatherhead)",
    8: "Scene 6-1: Technodrome Corridor (Rahzar)",
    9: "Scene 6-2: Technodrome Core (Shredder)",
    10: "Scene 7-1: Skyscraper Elevator",
    11: "Scene 7-2: Rooftop Arena (Tokka)",
    12: "Scene 8-1: Spaceship Corridor 1 (Mother Mouser 2)",
    13: "Scene 8-2: Spaceship Corridor 2 (Krang)",
    14: "Scene 8-3: Final Chamber (Super Shredder)",
}

# Safe walkable Y-depth bands per internal scene (verified from emulator traces).
SCENE_SAFE_Y: dict[int, tuple[int, int]] = {
    0: (112, 204),
    1: (120, 184),
    2: (116, 152),
    3: (126, 204),
    4: (108, 184),
    5: (108, 146),
    6: (104, 184),
    7: (114, 138),
    8: (114, 184),
    9: (128, 148),
    10: (120, 160),
    11: (118, 184),  # keep off electrified top billboard (<114) during Tokka!
    12: (108, 184),
    13: (106, 176),
    14: (132, 184),
}


class Entity(NamedTuple):
    slot: int  # 1..8 (8 = boss)
    etype: int
    x: int
    y: int
    z: int
    hp: int
    state: int
    flags: int


def read_u8(ram: np.ndarray | bytes | memoryview, address: int) -> int:
    """Read one WRAM byte."""
    return int(ram[address])


def read_score(ram: np.ndarray | bytes | memoryview) -> int:
    """Read 16-bit P1 score (strictly monotonic with enemy kills)."""
    return (int(ram[ADDR_SCORE]) << 8) | int(ram[ADDR_SCORE_LO])


def read_lives(ram: np.ndarray | bytes | memoryview) -> int:
    """Read P1 reserve lives (low 4 bits; high bits 0xC0 are death animation flags)."""
    return int(ram[ADDR_LIVES]) & 0x0F


def is_player_dying(ram: np.ndarray | bytes | memoryview) -> bool:
    """True while P1 is in death/underflow state (0x04F1 >= 128).

    Note: do NOT test 0x006A bit 6 (0x40) — that flag can remain set after
    surviving a bridge pitfall while P1 is still alive with positive HP.
    """
    return int(ram[ADDR_HEALTH]) >= 128


def read_player_hp(ram: np.ndarray | bytes | memoryview) -> int:
    """Read P1 HP normalized to 0..128 (0 = dead, 1 = last bar/free special, 128 = full).

    In TMNT III WRAM, 0x04F1 is 127 at full health, 0 at the final visible bar
    (still alive! A+B specials cost 0 HP here), and underflows to >=128 on death.
    Adding +1 when alive makes 0 unambiguously mean dead and 1..128 mean alive.
    """
    if is_player_dying(ram):
        return 0
    return int(ram[ADDR_HEALTH]) + 1


def read_scroll_x(ram: np.ndarray | bytes | memoryview) -> int:
    """Read 16-bit horizontal camera scroll (0 if sentinel >= 0xF000)."""
    val = (int(ram[ADDR_SCROLL_X_HI]) << 8) | int(ram[ADDR_SCROLL_X_LO])
    return 0 if val >= 0xF000 else val


def read_scroll_y(ram: np.ndarray | bytes | memoryview) -> int:
    """Read 16-bit vertical camera scroll."""
    val = (int(ram[ADDR_SCROLL_Y_HI]) << 8) | int(ram[ADDR_SCROLL_Y_LO])
    return 0 if val >= 0xF000 else val


def read_player_pos(ram: np.ndarray | bytes | memoryview) -> tuple[int, int, int]:
    """Return ``(x, ground_y, jump_z)`` for Player 1."""
    return (
        int(ram[ADDR_PLAYER_X]),
        int(ram[ADDR_PLAYER_Y]),
        int(ram[ADDR_PLAYER_Z]),
    )


def read_boss_hp(ram: np.ndarray | bytes | memoryview) -> int:
    """Read total boss HP from slot 8, combining 0x0628 (lo) and 0x0688 on >255 HP bosses.

    Only scenes 9 (Shredder), 13 (Krang), and 14 (Super Shredder) have >255 HP bosses
    using 0x0688 as the 256-HP bar counter. Other bosses fit in 0x0628 (<=208 HP).
    Note: returns ANY live HP > 0 (do NOT clamp <16 to 0, or boss fights end early!).
    """
    scene = int(ram[ADDR_SCENE])
    lo = int(ram[ADDR_BOSS_HP])
    hi = int(ram[ADDR_BOSS_HP_HI]) if scene in (9, 13, 14) else 0
    # Indestructible hazards/props in slot 8 use sentinel >=245 with hi == 0
    if hi == 0 and lo >= 245:
        return 0
    if scene in (9, 13, 14):
        if lo == 0 and hi <= 1:
            return 0
        bars_above = max(0, hi - 1) if hi < 8 else 0
        return bars_above * 256 + lo
    return lo


def find_boss(ram: np.ndarray | bytes | memoryview, *, min_hp: int = 1) -> Entity | None:
    """Return active boss Entity in slot 8 if present and alive (with hp >= min_hp)."""
    if int(ram[ADDR_GAME_MODE]) != 14:
        return None
    bhp = read_boss_hp(ram)
    if bhp < min_hp:
        return None
    x = int(ram[ADDR_BOSS_X])
    y = int(ram[ADDR_BOSS_Y])
    z = int(ram[ADDR_BOSS_Z])
    if x == 0 and y == 0:
        return None
    return Entity(
        slot=BOSS_SLOT,
        etype=int(ram[ADDR_BOSS_TYPE]),
        x=x,
        y=y,
        z=z,
        hp=bhp,
        state=int(ram[ADDR_BOSS_STATE]),
        flags=int(ram[ENEMY_FLAGS_BASE + BOSS_SLOT]),
    )


def read_entities(ram: np.ndarray | bytes | memoryview) -> list[Entity]:
    """Return all active damageable enemies in slots 1..8 (excluding indestructible props)."""
    if int(ram[ADDR_GAME_MODE]) != 14:
        return []
    out: list[Entity] = []
    for s in range(1, 9):
        if s == BOSS_SLOT:
            boss = find_boss(ram)
            if boss is not None:
                out.append(boss)
                continue
        hp = int(ram[ENEMY_HP_BASE + s])
        flags = int(ram[ENEMY_FLAGS_BASE + s])
        idx = s + 1
        x = int(ram[ENTITY_X_BASE + idx])
        y = int(ram[ENTITY_Y_BASE + idx])
        z = int(ram[ENTITY_Z_BASE + idx])
        state = int(ram[ENTITY_STATE_BASE + idx])
        # Hover-disc Foot Soldiers (scenes 8 & 13): hp==0, state 110..125, hovering at z ~ 14..32.
        # Mousers (scenes 6, 10, 12): hp==0 (1-hit kill), state 200..215.
        is_hover = hp == 0 and 110 <= state <= 125 and 14 <= z <= 32 and x > 0 and y > 0
        is_mouser = hp == 0 and 200 <= state <= 215 and x > 0 and y > 0
        if not (is_hover or is_mouser):
            if hp == 0 or hp >= 240:
                continue
            # Surfing mines/hazards use sentinel HP 253 and flags 0x80
            if (flags & 0x80) != 0 and hp > 100:
                continue
            if x == 0 and y == 0:
                continue
        out.append(
            Entity(
                slot=s,
                etype=int(ram[ENEMY_TYPE_BASE + s]),
                x=x,
                y=y,
                z=z,
                hp=2 if (is_hover or is_mouser) else hp,
                state=state,
                flags=flags,
            )
        )
    return out


def is_ending_or_credits(ram: np.ndarray | bytes | memoryview) -> bool:
    """True once Super Shredder is defeated and the final credits / THE END state holds.

    Verified timeline after Super Shredder (scene 14, 0x0628 == 0):
    - Ending cutscene: scene 14, mode 16, sub_mode 1..18 (~2200 frames)
    - Cast roll & staff credits: mode 0..17 cycling scenes 0..13 (~3900 frames)
    - Final credits / THE END: scene 14, mode 18, boss_hp == 0 (never reached in gameplay)
    """
    sc = int(ram[ADDR_SCENE])
    mode = int(ram[ADDR_GAME_MODE])
    return sc == 14 and mode == 18 and int(ram[ADDR_BOSS_HP]) == 0


def is_ending_cutscene(ram: np.ndarray | bytes | memoryview) -> bool:
    """True as soon as Super Shredder's post-battle ending cutscene starts."""
    return (
        int(ram[ADDR_SCENE]) == 14
        and int(ram[ADDR_GAME_MODE]) == 16
        and int(ram[ADDR_SUB_MODE]) >= 1
        and int(ram[ADDR_BOSS_HP]) == 0
    )


def is_level1_ready(ram, obs_mean: float | None = None) -> bool:
    """True once Stage 1 active gameplay is live (mode 14 or legacy lives>0 test)."""
    lives = read_lives(ram)
    if lives <= 0:
        return False
    mode = int(ram[ADDR_GAME_MODE])
    if mode != 0 and mode != 14:
        return False
    if obs_mean is not None and obs_mean <= 55.0:
        return False
    return True


def snap_ram(ram: np.ndarray | bytes | memoryview) -> dict[str, int]:
    """Compact dictionary of verified RAM fields for logging and manifests."""
    boss = find_boss(ram)
    return {
        "scene": int(ram[ADDR_SCENE]),
        "mode": int(ram[ADDR_GAME_MODE]),
        "sub_mode": int(ram[ADDR_SUB_MODE]),
        "scroll_x": read_scroll_x(ram),
        "scroll_y": read_scroll_y(ram),
        "lock": int(ram[ADDR_SCREEN_LOCK]),
        "timer": int(ram[ADDR_STAGE_TIMER]),
        "px": int(ram[ADDR_PLAYER_X]),
        "py": int(ram[ADDR_PLAYER_Y]),
        "pz": int(ram[ADDR_PLAYER_Z]),
        "hp": read_player_hp(ram),
        "hp_raw": int(ram[ADDR_HEALTH]),
        "iframes": int(ram[ADDR_P1_IFRAMES]),
        "lives": read_lives(ram),
        "lives_raw": int(ram[ADDR_LIVES]),
        "continues": int(ram[ADDR_CONTINUES]),
        "score": read_score(ram),
        "turtle": int(ram[ADDR_TURTLE_P1]),
        "boss_hp": boss.hp if boss else 0,
        "boss_hp_hi": int(ram[ADDR_BOSS_HP_HI]),
        "boss_x": boss.x if boss else 0,
        "boss_y": boss.y if boss else 0,
        "n_enemies": len(read_entities(ram)),
    }


def parse_game_state(ram: np.ndarray, frame: int = 0) -> GameState:
    """Project verified WRAM fields into ``GameState``."""
    mode_raw = int(ram[ADDR_GAME_MODE])
    ready = mode_raw == 14 and read_lives(ram) > 0
    hp = read_player_hp(ram)
    lives = read_lives(ram)
    score = read_score(ram)
    scene = int(ram[ADDR_SCENE])
    scx = read_scroll_x(ram)
    px, py, pz = read_player_pos(ram)
    entities = read_entities(ram)
    enemies = tuple(
        EnemyState(slot=e.slot, x=e.x, y=e.y, health=e.hp, state=e.state)
        for e in entities
    )
    extras = {
        "level1_ready": ready,
        "ram_map_partial": False,
        "mode_raw": mode_raw,
        "sub_mode": int(ram[ADDR_SUB_MODE]),
        "score": score,
        "scroll_x": scx,
        "scroll_y": read_scroll_y(ram),
        "screen_lock": int(ram[ADDR_SCREEN_LOCK]),
        "health": hp,
        "hp_raw": int(ram[ADDR_HEALTH]),
        "lives": lives,
        "continues": int(ram[ADDR_CONTINUES]),
        "turtle": int(ram[ADDR_TURTLE_P1]),
        "boss_hp": read_boss_hp(ram),
        "ending": is_ending_or_credits(ram),
        "pz": pz,
    }
    return GameState(
        frame=frame,
        mode=GameMode.PLAYING if ready else GameMode.MENU,
        stage=scene,
        room=scx >> 8,
        player_x=px,
        player_y=py,
        health=hp,
        lives=lives,
        enemies=enemies,
        player_dead=is_player_dying(ram),
        extras=extras,
    )
