"""RAM map and helpers for Super Mario Bros. 2 (NES, USA).

Addresses are cross-referenced against Xkeeper0/smb2 (`src/ram.asm`, `src/defs.asm`)
and verified in-process under `fceumm` / `fceumm_fast_libretro.so`.

Note on RAM buffer layout:
- `make_env` (`stable-retro`) returns 2048 bytes (`0x0000..0x07FF`, internal NES WRAM).
- `make_nes_env` (`fastcore`) returns 10240 bytes: `0x0000..0x07FF` (2KB internal WRAM)
  followed by `0x0800..0x27FF` (8KB cart SRAM mapped at `$6000..$7FFF` on NES,
  including `DecodedLevelData` at `$6000`, offset `0x0800`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from retro_harness.ram_state import GameMode, GameState

# --- Core Player & Physics ---
ADDR_PLAYER_X_PAGE = 0x0014
ADDR_PLAYER_Y_PAGE = 0x001E
ADDR_PLAYER_X = 0x0028
ADDR_PLAYER_Y = 0x0032
ADDR_X_SPEED = 0x003C
ADDR_JUMP_PHYSICS = 0x0046  # PlayerYVelocity
ADDR_PLAYER_STATE = 0x0050
ADDR_PLAYER_COLLISION = 0x005A
ADDR_INVULN = 0x0085
ADDR_CHARACTER = 0x008F
ADDR_PLAYER_IN_AIR = 0x0099
ADDR_PLAYER_DUCKING = 0x009A
ADDR_HOLDING_ITEM = 0x009C
ADDR_PLAYER_DIR = 0x009D
ADDR_IS_HORIZONTAL = 0x00EC
ADDR_STACK100 = 0x0100

# --- Entity Tables (9 slots: 0..8) ---
ENTITY_SLOTS = 9
ADDR_OBJ_X_HI = 0x0015
ADDR_OBJ_Y_HI = 0x001F
ADDR_OBJ_X_LO = 0x0029
ADDR_OBJ_Y_LO = 0x0033
ADDR_OBJ_X_VEL = 0x003D
ADDR_OBJ_Y_VEL = 0x0047
ADDR_ENEMY_STATE = 0x0051
ADDR_OBJ_TYPE = 0x0090
ADDR_ENEMY_HP = 0x0465
ADDR_CARRIED_INDEX = 0x042D

# --- Level / Area / Mode / Goal / Boss ---
ADDR_PLAYER_LOCK = 0x041B
ADDR_AREA_INITIALIZED = 0x04AE
ADDR_KEY_USED = 0x04B0
ADDR_RIDING_CARPET = 0x04B2
ADDR_SUBSPACE_DOOR_TIMER = 0x04B3
ADDR_HAWKMOUTH_CLOSING = 0x04B4
ADDR_CRYSTAL_HAWKMOUTH = 0x04B5
ADDR_SUBSPACE_TIMER = 0x04B7
ADDR_BOSS_BEATEN = 0x04B8
ADDR_DOOR_ANIM_TIMER = 0x04BD
ADDR_HEARTS = 0x04C2
ADDR_MAX_HEARTS = 0x04C3
ADDR_IN_ROCKET = 0x04C7
ADDR_FLOAT_TIMER = 0x04C9
ADDR_CROUCH_JUMP_TIMER = 0x04CA
ADDR_AREA = 0x04E7  # CurrentLevel_Init (kept for backward compatibility)
ADDR_SUBAREA = 0x04E8  # CurrentLevelArea_Init (kept for backward compatibility)
ADDR_TRANSITION = 0x04EC  # GameMode (0=InGame, 1=TitleCard, 2=GameOver, 3=Bonus, 4=Warp)
ADDR_GAME_MODE = 0x04EC
ADDR_LIVES = 0x04ED
ADDR_IN_JAR_TYPE = 0x04EE
ADDR_LEVEL = 0x0531  # CurrentLevel (0=1-1 .. 19=7-2)
ADDR_CUR_AREA = 0x0532  # CurrentLevelArea (live active area 0..9)
ADDR_ENTRY_PAGE = 0x0533
ADDR_TRANSITION_TYPE = 0x0534
ADDR_CUR_PAGE = 0x0535
ADDR_NUM_PAGES = 0x053F
ADDR_MUSIC2 = 0x0606
ADDR_DO_AREA_TRANSITION = 0x0627
ADDR_IN_SUBSPACE_OR_JAR = 0x0628
ADDR_SLOT_COINS = 0x062B
ADDR_WORLD = 0x0635
ADDR_MILESTONE = 0x06F3  # 0=Title, 1=Game/FreeSubcons, 2=Contributors, 3=MarioSleeping/Cast
ADDR_BG_CHR1 = 0x06F7

# Cart SRAM offset in fastcore 10KB RAM dump (`$6000` -> `0x0800`)
SRAM_OFFSET = 0x0800
DECODED_LEVEL_OFFSET = SRAM_OFFSET  # $6000..$70FF (16x15 tiles per page, 0xF0 bytes/page)

# --- Enums ---
CHAR_MARIO = 0
CHAR_PRINCESS = 1
CHAR_TOAD = 2
CHAR_LUIGI = 3

PSTATE_NORMAL = 0
PSTATE_CLIMBING = 1
PSTATE_LIFTING = 2
PSTATE_CLIMB_TRANS = 3
PSTATE_DOWN_JAR = 4
PSTATE_EXIT_JAR = 5
PSTATE_HAWKMOUTH = 6
PSTATE_DYING = 7
PSTATE_CHANGING_SIZE = 8

GMODE_INGAME = 0
GMODE_TITLE_CARD = 1
GMODE_GAME_OVER = 2
GMODE_BONUS_CHANCE = 3
GMODE_WARP = 4

STACK100_MENU = 0x40
STACK100_PAUSE = 0x41
STACK100_TRANSITION = 0x80
STACK100_GAMEPLAY = 0xC0

# Key ObjectType IDs
OBJ_BIRDO = 0x1C
OBJ_MOUSER = 0x1D
OBJ_EGG = 0x1E
OBJ_TRYCLYDE = 0x1F
OBJ_CLAWGRIP = 0x21
OBJ_FRYGUY = 0x2A
OBJ_WART = 0x2C
OBJ_HAWKMOUTH_BOSS = 0x2D
OBJ_VEG_SMALL = 0x32
OBJ_VEG_LARGE = 0x33
OBJ_VEG_WART = 0x34
OBJ_BOMB = 0x37
OBJ_ROCKET = 0x38
OBJ_MUSHROOM_BLOCK = 0x39
OBJ_POW_BLOCK = 0x3A
OBJ_SUBSPACE_DOOR = 0x3C
OBJ_KEY = 0x3D
OBJ_POTION = 0x3E
OBJ_CARPET = 0x41
OBJ_HAWKMOUTH_RIGHT = 0x42
OBJ_HAWKMOUTH_LEFT = 0x43
OBJ_CRYSTAL = 0x44
OBJ_VEG_THROWER = 0x4A

# Backward-compatible constants used by test_ram.py & tas_oracle.py
LEVEL_1_1 = 0
WORLD_1 = 0
AREA_1_1_START = 0
SUBAREA_1_1_START = 0
TRANSITION_PLAYING = 0
HEARTS_TWO = 0x1F
HEART_VALUES = frozenset({0x0F, 0x1F, 0x2F, 0x3F})
SPAWN_X = 120
SPAWN_Y = 192
CONTROL_X_MIN = 80
CONTROL_X_MAX = 140

# Canonical level IDs (`CurrentLevel` at 0x0531)
LEVEL_NAMES: dict[int, str] = {
    0: "1-1", 1: "1-2", 2: "1-3",
    3: "2-1", 4: "2-2", 5: "2-3",
    6: "3-1", 7: "3-2", 8: "3-3",
    9: "4-1", 10: "4-2", 11: "4-3",
    12: "5-1", 13: "5-2", 14: "5-3",
    15: "6-1", 16: "6-2", 17: "6-3",
    18: "7-1", 19: "7-2",
}


@dataclass(frozen=True, slots=True)
class Smb2Entity:
    slot: int
    obj_type: int
    state: int
    hp: int
    x: int
    y: int
    vx: int
    vy: int


@dataclass(frozen=True, slots=True)
class Smb2Snapshot:
    """Compact RAM snapshot used by checkpoint gates and telemetry."""

    frame: int
    player_x: int
    player_y: int
    x_page: int
    y_page: int
    x_speed: int
    jump_physics: int
    character: int
    hearts: int
    lives: int
    transition: int
    area: int
    subarea: int
    level: int
    world: int
    obs_mean: float | None = None

    @property
    def abs_x(self) -> int:
        return self.x_page * 256 + self.player_x

    @property
    def abs_y(self) -> int:
        return self.y_page * 256 + self.player_y


def read_u8(ram, addr: int) -> int:
    return int(ram[addr])


def read_s8(ram, addr: int) -> int:
    v = int(ram[addr])
    return v - 256 if v >= 128 else v


def read_hp_hearts(ram) -> int:
    """Return integer hearts count (0..4) from `PlayerHealth` (`$04C2`)."""
    raw = int(ram[ADDR_HEARTS])
    if raw == 0 or raw >= 0x80:
        return 0
    return (raw >> 4) + 1


def read_abs_x(ram) -> int:
    return int(ram[ADDR_PLAYER_X_PAGE]) * 256 + int(ram[ADDR_PLAYER_X])


def read_abs_y(ram) -> int:
    yp = int(ram[ADDR_PLAYER_Y_PAGE])
    if yp >= 128:
        yp -= 256
    return yp * 256 + int(ram[ADDR_PLAYER_Y])


def read_entities(ram) -> list[Smb2Entity]:
    """Return all active (state != 0) entities across slots 0..8."""
    out: list[Smb2Entity] = []
    for i in range(ENTITY_SLOTS):
        st = int(ram[ADDR_ENEMY_STATE + i])
        if st == 0:
            continue
        eyp = int(ram[ADDR_OBJ_Y_HI + i])
        if eyp >= 128:
            eyp -= 256
        out.append(
            Smb2Entity(
                slot=i,
                obj_type=int(ram[ADDR_OBJ_TYPE + i]),
                state=st,
                hp=int(ram[ADDR_ENEMY_HP + i]),
                x=int(ram[ADDR_OBJ_X_HI + i]) * 256 + int(ram[ADDR_OBJ_X_LO + i]),
                y=eyp * 256 + int(ram[ADDR_OBJ_Y_LO + i]),
                vx=read_s8(ram, ADDR_OBJ_X_VEL + i),
                vy=read_s8(ram, ADDR_OBJ_Y_VEL + i),
            )
        )
    return out


def find_boss_hp(ram, obj_types: tuple[int, ...] = (OBJ_BIRDO, OBJ_TRYCLYDE, OBJ_HAWKMOUTH_BOSS, OBJ_WART)) -> tuple[int | None, int | None]:
    """Return `(slot, hp)` for the first alive boss matching `obj_types`, else `(None, None)`."""
    for i in range(ENTITY_SLOTS):
        st = int(ram[ADDR_ENEMY_STATE + i])
        if st == 1 and int(ram[ADDR_OBJ_TYPE + i]) in obj_types:
            return i, int(ram[ADDR_ENEMY_HP + i])
    return None, None


def is_gameplay(ram) -> bool:
    """True during active, controllable gameplay (not menu, transition, or dying)."""
    return (
        int(ram[ADDR_STACK100]) == STACK100_GAMEPLAY
        and int(ram[ADDR_GAME_MODE]) == GMODE_INGAME
        and int(ram[ADDR_PLAYER_STATE]) != PSTATE_DYING
    )


def is_dead(ram) -> bool:
    """True when player is dying or on Game Over."""
    return (
        int(ram[ADDR_PLAYER_STATE]) == PSTATE_DYING
        or int(ram[ADDR_GAME_MODE]) == GMODE_GAME_OVER
        or int(ram[ADDR_LIVES]) == 0
    )


def is_ending(ram) -> bool:
    """True once Wart is defeated and the game enters the legitimate ending/credits sequence.

    Verified from Xkeeper0/smb2 `src/prg-e-f.asm` & `src/prg-c-d.asm`:
    - `GameMilestoneCounter` (`$06F3`) == 2 during `ContributorScene`, == 3 during `MarioSleepingScene` (Cast Roll + THE END).
    - `CurrentLevel` (`$0531`) == 19 (World 7-2) and `BossBeaten` (`$04B8`) != 0.
    """
    return (
        int(ram[ADDR_MILESTONE]) >= 2
        and int(ram[ADDR_LEVEL]) == 19
    )


def is_cast_roll_or_sleeping(ram) -> bool:
    """True during the Mario Sleeping / Cast Roll / THE END final sequence (`GameMilestoneCounter == 3`)."""
    return int(ram[ADDR_MILESTONE]) >= 3 and int(ram[ADDR_LEVEL]) == 19


def read_snapshot(
    ram,
    frame: int = 0,
    obs_mean: float | None = None,
) -> Smb2Snapshot:
    """Project the first-level fields from a RAM dump."""
    return Smb2Snapshot(
        frame=frame,
        player_x=read_u8(ram, ADDR_PLAYER_X),
        player_y=read_u8(ram, ADDR_PLAYER_Y),
        x_page=read_u8(ram, ADDR_PLAYER_X_PAGE),
        y_page=read_u8(ram, ADDR_PLAYER_Y_PAGE),
        x_speed=read_u8(ram, ADDR_X_SPEED),
        jump_physics=read_u8(ram, ADDR_JUMP_PHYSICS),
        character=read_u8(ram, ADDR_CHARACTER),
        hearts=read_u8(ram, ADDR_HEARTS),
        lives=read_u8(ram, ADDR_LIVES),
        transition=read_u8(ram, ADDR_TRANSITION),
        area=read_u8(ram, ADDR_AREA),
        subarea=read_u8(ram, ADDR_SUBAREA),
        level=read_u8(ram, ADDR_LEVEL),
        world=read_u8(ram, ADDR_WORLD),
        obs_mean=obs_mean,
    )


def is_level_1_1(snap: Smb2Snapshot) -> bool:
    return (
        snap.level == LEVEL_1_1
        and snap.world == WORLD_1
        and snap.transition == TRANSITION_PLAYING
        and 0 < snap.lives < 20
        and snap.hearts in HEART_VALUES
        and snap.character in {0, 1, 2, 3}
    )


def is_level1_start(snap: Smb2Snapshot) -> bool:
    """True on the 1-1 sky spawn pose, including the pre-physics fade."""
    return (
        is_level_1_1(snap)
        and snap.area == AREA_1_1_START
        and snap.subarea == SUBAREA_1_1_START
        and snap.x_page == 0
        and snap.y_page == 0
        and CONTROL_X_MIN <= snap.player_x <= CONTROL_X_MAX
        and snap.player_y > 0
    )


def is_level1_control(snap: Smb2Snapshot) -> bool:
    """True when 1-1 spawn physics are live (fall / run can begin)."""
    return is_level1_start(snap) and snap.jump_physics != 0


def parse_game_state(
    ram: np.ndarray,
    frame: int = 0,
    obs_mean: float | None = None,
) -> GameState:
    """Project SMB2 RAM into ``GameState``."""
    snap = read_snapshot(ram, frame=frame, obs_mean=obs_mean)
    start = is_level1_start(snap)
    control = is_level1_control(snap)
    extras = {
        "ram_map_partial": True,
        "level1_start": start,
        "level1_control": control,
        "lives": snap.lives,
        "hearts": snap.hearts,
        "character": snap.character,
        "level": snap.level,
        "world": snap.world,
        "area": snap.area,
        "subarea": snap.subarea,
        "cur_area": read_u8(ram, ADDR_CUR_AREA),
        "transition": snap.transition,
        "jump_physics": snap.jump_physics,
        "x_page": snap.x_page,
        "y_page": snap.y_page,
        "player_state": read_u8(ram, ADDR_PLAYER_STATE),
        "holding": read_u8(ram, ADDR_HOLDING_ITEM),
        "in_subspace": read_u8(ram, ADDR_IN_SUBSPACE_OR_JAR),
        "milestone": read_u8(ram, ADDR_MILESTONE),
    }
    if is_ending(ram):
        mode = GameMode.CUTSCENE
    elif control or is_gameplay(ram):
        mode = GameMode.PLAYING
    elif start:
        mode = GameMode.CUTSCENE
    elif snap.lives > 0:
        mode = GameMode.MENU
    else:
        mode = GameMode.BOOT
    return GameState(
        frame=frame,
        mode=mode,
        stage=snap.level + 1,
        room=read_u8(ram, ADDR_CUR_AREA) if len(ram) > ADDR_CUR_AREA else snap.subarea,
        player_x=snap.abs_x,
        player_y=snap.abs_y,
        velocity_x=snap.x_speed,
        velocity_y=snap.jump_physics,
        health=snap.hearts,
        lives=snap.lives,
        extras=extras,
    )
