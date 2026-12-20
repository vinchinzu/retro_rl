"""RAM instrumentation for Zelda II: The Adventure of Link (NES).

Provides M2-complete readers for player kinematics, overworld/side-scroll
modes, room/area transitions, dialogue state, RPG stats/spells/items/crystals,
active entity/NPC slots, death detection, and completion hooks.

Verified against US NES ROM (``ZeldaII-Nes``, SHA-1 ``353489a5...``) under
``stable-retro`` (fceumm). See ``docs/ram_map.md`` and ``docs/dossier.md`` for
provenance tags on every address.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from retro_harness.ram_state import EnemyState, GameMode, GameState

# ---------------------------------------------------------------------------
# Player kinematics & side-scroll / overworld coordinates
# ---------------------------------------------------------------------------
ADDR_FRAME_COUNTER = 0x0012  # [emulator-verified] global NMI frame counter
ADDR_SPECIAL_STATE = 0x0019  # [emulator-verified] 1=normal in side-scroll
ADDR_PLAYER_Y = 0x0029  # [emulator-verified] side-scroll Y (176 on ground)
ADDR_PAGE = 0x003B  # [emulator-verified] side-scroll map page (0-indexed)
ADDR_PLAYER_X = 0x004D  # [emulator-verified] side-scroll X within page (0-255)
ADDR_HSPEED = 0x0070  # [emulator-verified] s8 side-scroll horizontal velocity
ADDR_OW_Y = 0x0073  # [emulator-verified] overworld tile Y (North Palace=52)
ADDR_OW_X = 0x0074  # [emulator-verified] overworld tile X (North Palace=23)
ADDR_FACING = 0x009F  # [emulator-verified] 1=right, 2=left
ADDR_COLLISION = 0x00A7  # [emulator-verified] bit 2 (4) = grounded
ADDR_JOYPAD1 = 0x00F7  # [emulator-verified] raw controller 1 bitmask
ADDR_CAMERA_X = 0x00FD  # [emulator-verified] side-scroll camera X low
ADDR_JUMP_STATE = 0x0479  # [emulator-verified] 0=grounded, non-zero=airborne
ADDR_SWORD_ACTIVE = 0x0495  # [emulator-verified] non-zero while swinging sword
ADDR_VSPEED = 0x057D  # [emulator-verified] s8 side-scroll vertical velocity

# ---------------------------------------------------------------------------
# Active entity / NPC table (6 slots: indices 0..5)
# ---------------------------------------------------------------------------
ENTITY_SLOTS = 6
ADDR_ENTITY_Y_BASE = 0x002A  # [emulator-verified] u8[6]
ADDR_ENTITY_PAGE_BASE = 0x003C  # [emulator-verified] u8[6]
ADDR_ENTITY_X_BASE = 0x004E  # [emulator-verified] u8[6]
ADDR_ENTITY_TYPE_BASE = 0x00A1  # [emulator-verified] u8[6] (0 = empty)
ADDR_ENTITY_HP_BASE = 0x00C2  # [sourced] u8[6]

# ---------------------------------------------------------------------------
# Mode, world, area, dialogue, and transition state
# ---------------------------------------------------------------------------
ADDR_RNG_BASE = 0x051A  # [emulator-verified] PRNG shift register bytes
ADDR_AREA = 0x0561  # [emulator-verified] side-scroll area/room code
ADDR_LIVES = 0x0700  # [emulator-verified] lives remaining (starts at 3)
ADDR_CONTINENT = 0x0706  # [emulator-verified] 0=West Hyrule
ADDR_WORLD = 0x0707  # [emulator-verified] 0=OW/Caves, 1=West Towns, 2=East Towns, 3-5=Palaces
ADDR_ENGINE_MODE = 0x0736  # [emulator-verified] 5=overworld, 11=side-scroll
ADDR_SUB_AREA = 0x0748  # [emulator-verified] sub-area / entry link code
ADDR_DIALOGUE = 0x074C  # [emulator-verified] non-zero when NPC text box open
ADDR_SPELL_CURSOR = 0x0749  # [sourced] selected spell index (0..7)
ADDR_PAUSE_MENU = 0x0766  # [emulator-verified] non-zero when START spell menu open
ADDR_FLAG = 0x0769  # [emulator-verified] non-zero once save file is active
ADDR_SPECIAL_ROUTINE = 0x076C  # [sourced] 0=restart, 1=normal, 2=death, 3=wake Zelda, 4=credits
ADDR_ACTIVE_SPELLS = 0x076F  # [sourced] active spell bitmask (0x01=Shield, 0x02=Jump, 0x08=Fairy, etc.)

# ---------------------------------------------------------------------------
# RPG stats, spells, items, keys, and crystals
# ---------------------------------------------------------------------------
ADDR_LIFE = 0x0773  # [emulator-verified] magic meter (starts 127 = 4 bars)
ADDR_MAGIC = ADDR_LIFE
ADDR_HEALTH = 0x0774  # [emulator-verified] life meter (starts 127 = 4 bars)
ADDR_EXP_HIGH = 0x0775  # [sourced] EXP high byte (big-endian u16 with $0776)
ADDR_EXP_LOW = 0x0776  # [sourced] EXP low byte
ADDR_ATTACK_LVL = 0x0777  # [emulator-verified] Attack level (1..8)
ADDR_MAGIC_LVL = 0x0778  # [emulator-verified] Magic level (1..8)
ADDR_LIFE_LVL = 0x0779  # [emulator-verified] Life level (1..8)

ADDR_SPELL_SHIELD = 0x077B  # [emulator-verified] 0=unlearned, 1=learned (Rauru)
ADDR_SPELL_JUMP = 0x077C  # [sourced]
ADDR_SPELL_LIFE = 0x077D  # [sourced]
ADDR_SPELL_FAIRY = 0x077E  # [sourced]
ADDR_SPELL_FIRE = 0x077F  # [sourced]
ADDR_SPELL_REFLECT = 0x0780  # [sourced]
ADDR_SPELL_SPELL = 0x0781  # [sourced]
ADDR_SPELL_THUNDER = 0x0782  # [sourced]

ADDR_MAGIC_CONTAINERS = 0x0783  # [emulator-verified] starts at 4
ADDR_HEART_CONTAINERS = 0x0784  # [emulator-verified] starts at 4

ADDR_ITEM_CANDLE = 0x0785  # [sourced]
ADDR_ITEM_GLOVE = 0x0786  # [sourced]
ADDR_ITEM_RAFT = 0x0787  # [sourced]
ADDR_ITEM_BOOTS = 0x0788  # [sourced]
ADDR_ITEM_FLUTE = 0x0789  # [sourced]
ADDR_ITEM_CROSS = 0x078A  # [sourced]
ADDR_ITEM_HAMMER = 0x078B  # [sourced]
ADDR_ITEM_MAGIC_KEY = 0x078C  # [sourced]

ADDR_KEYS = 0x0793  # [emulator-verified] palace keys count
ADDR_CRYSTALS = 0x0794  # [emulator-verified] crystals remaining (starts 6 -> 0)
ADDR_TECHNIQUES = 0x0796  # [sourced] sword techniques bitmask

# ---------------------------------------------------------------------------
# Engine mode ($0736) & world ($0707) constants
# ---------------------------------------------------------------------------
MODE_TITLE_OR_INIT = 0
MODE_OVERWORLD = 5
MODE_ROOM_LOAD = 9
MODE_SIDESCROLL = 11
MODE_DOOR_ENTER = 22
# Verified transitions: 1..4 (black loads), 9 (indoor/room load), 16 (exit), 22 (door enter)
TRANSITION_MODES = frozenset({1, 2, 3, 4, 9, 16, 22})
PLAY_MODES = frozenset({MODE_OVERWORLD, MODE_SIDESCROLL}) | TRANSITION_MODES

WORLD_OVERWORLD_OR_CAVE = 0
WORLD_WEST_TOWNS = 1
WORLD_EAST_TOWNS = 2
WORLD_PALACE_GROUP_A = 3  # Palaces 1, 2, 5
WORLD_PALACE_GROUP_B = 4  # Palaces 3, 4, 6
WORLD_GREAT_PALACE = 5

# Verified Town of Rauru area IDs ($0561 when world == 1)
AREA_RAURU_WEST = 1
AREA_RAURU_EAST = 2
AREA_RAURU_HOUSE_INTERIOR = 28  # Error's / kid's house
AREA_RAURU_SHIELD_BASEMENT = 36  # Wise Man (Shield spell)
AREA_RAURU_SHIELD_HOUSE = 48  # Shield lady's ground floor

# Active spell bitmasks ($076F)
ACTIVE_SHIELD = 0x01
ACTIVE_JUMP = 0x02
ACTIVE_LIFE = 0x04
ACTIVE_FAIRY = 0x08
ACTIVE_FIRE = 0x10
ACTIVE_REFLECT = 0x20
ACTIVE_SPELL = 0x40
ACTIVE_THUNDER = 0x80

# Spell indices in START menu (0..7)
SPELL_SHIELD = 0
SPELL_JUMP = 1
SPELL_LIFE = 2
SPELL_FAIRY = 3
SPELL_FIRE = 4
SPELL_REFLECT = 5
SPELL_SPELL = 6
SPELL_THUNDER = 7

# Ending / special routine constants ($076C)
ROUTINE_WAKE_ZELDA = 3
ROUTINE_CREDITS = 4

# Verified West Hyrule overworld coordinates
OW_NORTH_PALACE = (23, 52)
OW_RAURU_TOWN = (46, 54)


def is_ending_credits(ram) -> bool:
    """True when the game has reached the ending cutscene / staff credits."""
    return _u8(ram, ADDR_SPECIAL_ROUTINE) in (ROUTINE_WAKE_ZELDA, ROUTINE_CREDITS)


def _u8(ram, address: int) -> int:
    return int(ram[address]) if address < len(ram) else 0


def _s8(ram, address: int) -> int:
    val = _u8(ram, address)
    return val - 256 if val >= 128 else val


@dataclass(frozen=True)
class ZeldaIIEntity:
    """One active side-scroll entity/NPC slot."""

    slot: int
    entity_type: int
    page: int
    x: int
    y: int
    hp: int

    @property
    def world_x(self) -> int:
        return self.page * 256 + self.x


@dataclass(frozen=True)
class ZeldaIISnapshot:
    """M2 state snapshot for Zelda II (NES)."""

    engine_mode: int
    player_x: int
    player_y: int
    page: int
    ow_x: int
    ow_y: int
    magic: int
    health: int
    lives: int
    flag: int
    # Expanded M2 fields (defaults keep positional/keyword callers compatible)
    frame_counter: int = 0
    facing: int = 0
    hspeed: int = 0
    vspeed: int = 0
    collision: int = 0
    camera_x: int = 0
    jump_state: int = 0
    sword_active: int = 0
    continent: int = 0
    world: int = 0
    area: int = 0
    sub_area: int = 0
    dialogue: int = 0
    exp: int = 0
    attack_level: int = 1
    magic_level: int = 1
    life_level: int = 1
    magic_containers: int = 4
    heart_containers: int = 4
    keys: int = 0
    crystals_remaining: int = 6
    spells_mask: int = 0
    items_mask: int = 0

    @property
    def side_scroll(self) -> bool:
        return self.engine_mode == MODE_SIDESCROLL

    @property
    def overworld(self) -> bool:
        return self.engine_mode == MODE_OVERWORLD

    @property
    def in_transition(self) -> bool:
        return self.engine_mode in TRANSITION_MODES

    @property
    def in_dialogue(self) -> bool:
        return self.dialogue != 0

    @property
    def in_town(self) -> bool:
        return self.side_scroll and self.world in (WORLD_WEST_TOWNS, WORLD_EAST_TOWNS)

    @property
    def grounded(self) -> bool:
        return bool(self.collision & 0x04) and self.jump_state == 0

    @property
    def world_x(self) -> int:
        return self.page * 256 + self.player_x

    @property
    def has_shield(self) -> bool:
        return bool(self.spells_mask & 0x01)

    @property
    def dead(self) -> bool:
        return self.health == 0 and self.engine_mode in PLAY_MODES

    def as_dict(self) -> dict[str, int | bool]:
        return {
            "engine_mode": self.engine_mode,
            "player_x": self.player_x,
            "player_y": self.player_y,
            "page": self.page,
            "world_x": self.world_x,
            "ow_x": self.ow_x,
            "ow_y": self.ow_y,
            "magic": self.magic,
            "health": self.health,
            "lives": self.lives,
            "flag": self.flag,
            "frame_counter": self.frame_counter,
            "facing": self.facing,
            "hspeed": self.hspeed,
            "vspeed": self.vspeed,
            "grounded": self.grounded,
            "camera_x": self.camera_x,
            "continent": self.continent,
            "world": self.world,
            "area": self.area,
            "sub_area": self.sub_area,
            "dialogue": self.dialogue,
            "in_dialogue": self.in_dialogue,
            "in_transition": self.in_transition,
            "in_town": self.in_town,
            "exp": self.exp,
            "attack_level": self.attack_level,
            "magic_level": self.magic_level,
            "life_level": self.life_level,
            "magic_containers": self.magic_containers,
            "heart_containers": self.heart_containers,
            "keys": self.keys,
            "crystals_remaining": self.crystals_remaining,
            "spells_mask": self.spells_mask,
            "items_mask": self.items_mask,
            "has_shield": self.has_shield,
            "overworld": self.overworld,
            "side_scroll": self.side_scroll,
            "dead": self.dead,
        }


def read_entities(ram: np.ndarray | bytes) -> tuple[ZeldaIIEntity, ...]:
    """Read all active side-scroll entity/NPC slots (non-zero type)."""
    out: list[ZeldaIIEntity] = []
    for slot in range(ENTITY_SLOTS):
        etype = _u8(ram, ADDR_ENTITY_TYPE_BASE + slot)
        if etype == 0:
            continue
        out.append(
            ZeldaIIEntity(
                slot=slot,
                entity_type=etype,
                page=_u8(ram, ADDR_ENTITY_PAGE_BASE + slot),
                x=_u8(ram, ADDR_ENTITY_X_BASE + slot),
                y=_u8(ram, ADDR_ENTITY_Y_BASE + slot),
                hp=_u8(ram, ADDR_ENTITY_HP_BASE + slot),
            )
        )
    return tuple(out)


def _read_flag_bitmask(ram: np.ndarray | bytes, base_addr: int, count: int = 8) -> int:
    mask = 0
    for i in range(count):
        if _u8(ram, base_addr + i) != 0:
            mask |= 1 << i
    return mask


def read_snapshot(ram: np.ndarray | bytes) -> ZeldaIISnapshot:
    """Read the full M2 snapshot from NES 2KB internal RAM."""
    return ZeldaIISnapshot(
        engine_mode=_u8(ram, ADDR_ENGINE_MODE),
        player_x=_u8(ram, ADDR_PLAYER_X),
        player_y=_u8(ram, ADDR_PLAYER_Y),
        page=_u8(ram, ADDR_PAGE),
        ow_x=_u8(ram, ADDR_OW_X),
        ow_y=_u8(ram, ADDR_OW_Y),
        magic=_u8(ram, ADDR_LIFE),
        health=_u8(ram, ADDR_HEALTH),
        lives=_u8(ram, ADDR_LIVES),
        flag=_u8(ram, ADDR_FLAG),
        frame_counter=_u8(ram, ADDR_FRAME_COUNTER),
        facing=_u8(ram, ADDR_FACING),
        hspeed=_s8(ram, ADDR_HSPEED),
        vspeed=_s8(ram, ADDR_VSPEED),
        collision=_u8(ram, ADDR_COLLISION),
        camera_x=_u8(ram, ADDR_CAMERA_X),
        jump_state=_u8(ram, ADDR_JUMP_STATE),
        sword_active=_u8(ram, ADDR_SWORD_ACTIVE),
        continent=_u8(ram, ADDR_CONTINENT),
        world=_u8(ram, ADDR_WORLD),
        area=_u8(ram, ADDR_AREA),
        sub_area=_u8(ram, ADDR_SUB_AREA),
        dialogue=_u8(ram, ADDR_DIALOGUE),
        exp=(_u8(ram, ADDR_EXP_HIGH) << 8) | _u8(ram, ADDR_EXP_LOW),
        attack_level=_u8(ram, ADDR_ATTACK_LVL),
        magic_level=_u8(ram, ADDR_MAGIC_LVL),
        life_level=_u8(ram, ADDR_LIFE_LVL),
        magic_containers=_u8(ram, ADDR_MAGIC_CONTAINERS),
        heart_containers=_u8(ram, ADDR_HEART_CONTAINERS),
        keys=_u8(ram, ADDR_KEYS),
        crystals_remaining=_u8(ram, ADDR_CRYSTALS),
        spells_mask=_read_flag_bitmask(ram, ADDR_SPELL_SHIELD, 8),
        items_mask=_read_flag_bitmask(ram, ADDR_ITEM_CANDLE, 8),
    )


def is_overworld(ram) -> bool:
    """True on overworld play (engine mode 5)."""
    return read_snapshot(ram).overworld


def is_side_scroll(ram) -> bool:
    """True on side-scroll play (engine mode 11), including palaces & towns."""
    return read_snapshot(ram).side_scroll


def is_dead(ram) -> bool:
    """True when the life meter collapsed during play or a transition."""
    return read_snapshot(ram).dead


def palace_exit_success(ram) -> bool:
    """Stop predicate: North Palace left, overworld play latched."""
    return is_overworld(ram)


def has_shield_spell(ram) -> bool:
    """Stop predicate: Shield spell ($077B) learned in Town of Rauru."""
    return _u8(ram, ADDR_SPELL_SHIELD) != 0


def is_in_rauru(ram) -> bool:
    """True when inside Town of Rauru exterior or buildings (world == 1)."""
    snap = read_snapshot(ram)
    return snap.side_scroll and snap.world == WORLD_WEST_TOWNS and snap.player_y > 0


def is_level1_ready(ram, obs_mean: float | None = None) -> bool:
    """True once North Palace / side-view play has life initialized."""
    if int(ram[ADDR_LIFE]) <= 0:
        return False
    if obs_mean is not None and obs_mean <= 45.0:
        return False
    return True


def parse_game_state(
    ram: np.ndarray, frame: int = 0, obs_mean: float | None = None
) -> GameState:
    """Project verified M2 RAM fields into the shared ``GameState``."""
    ready = is_level1_ready(ram, obs_mean=obs_mean)
    snap = read_snapshot(ram)
    raw_entities = read_entities(ram) if snap.side_scroll else ()
    enemies = tuple(
        EnemyState(
            slot=e.slot,
            x=e.world_x,
            y=e.y,
            health=e.hp,
            active=True,
            kind=e.entity_type,
        )
        for e in raw_entities
    )
    extras = {
        "level1_ready": ready,
        "ram_map_partial": False,
        "palace_exit": snap.overworld,
        **{k: v for k, v in snap.as_dict().items() if k != "dead"},
    }
    for name in (
        "ADDR_HEALTH",
        "ADDR_LIFE",
        "ADDR_LIVES",
        "ADDR_ENGINE_MODE",
        "ADDR_FLAG",
    ):
        addr = globals().get(name)
        if addr is not None and addr < len(ram):
            extras[name.removeprefix("ADDR_").lower()] = int(ram[addr])

    if snap.dead:
        mode = GameMode.GAME_OVER
    elif snap.in_transition:
        mode = GameMode.CUTSCENE
    elif ready or snap.side_scroll or snap.overworld:
        mode = GameMode.PLAYING
    else:
        mode = GameMode.MENU

    if snap.overworld:
        player_x, player_y, stage, room = snap.ow_x, snap.ow_y, snap.continent, 0
    else:
        player_x, player_y, stage, room = snap.world_x, snap.player_y, snap.world, snap.area

    return GameState(
        frame=frame,
        mode=mode,
        stage=stage,
        room=room,
        player_x=player_x,
        player_y=player_y,
        velocity_x=snap.hspeed,
        velocity_y=snap.vspeed,
        health=snap.health,
        lives=snap.lives,
        camera_x=snap.camera_x,
        enemies=enemies,
        grounded=snap.grounded,
        extras=extras,
        player_dead=snap.dead,
    )
