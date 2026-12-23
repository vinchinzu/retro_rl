"""Read-only EarthBound (USA v1.0) WRAM observation and collision helpers.

All offsets are relative to SNES WRAM base $7E0000 and derived from
Herringway/ebsrc (USA build; 30/30 embedded WRAM sentinels verified).
Read the full 128 KiB block via ``read_wram(env)``; never rely on high
``get_ram()`` aliases.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

# Core system WRAM offsets (relative to $7E0000)
ADDR_FRAME_COUNTER = 0x0002
ADDR_INIDISP_MIRROR = 0x000D
ADDR_IRQ_CALLBACK = 0x0020
ADDR_RAND_A = 0x0024
ADDR_RAND_B = 0x0026
ADDR_BG1_X_POS = 0x0031
ADDR_BG1_Y_POS = 0x0033
ADDR_BG3_Y_POS = 0x003B
ADDR_PAD_STATE = 0x0065
ADDR_PAD_HELD = 0x0069
ADDR_PAD_PRESS = 0x006D
ADDR_TIMER = 0x00A7

# Entity tables (MAX_ENTITIES = 30, stride = 2 bytes)
MAX_ENTITIES = 30
PARTY_LEADER_ENTITY_INDEX = 24
ADDR_ENTITY_SCRIPT_TABLE = 0x0A62
ADDR_ENTITY_SCREEN_X_TABLE = 0x0B16
ADDR_ENTITY_SCREEN_Y_TABLE = 0x0B52
ADDR_ENTITY_ABS_X_TABLE = 0x0B8E
ADDR_ENTITY_ABS_Y_TABLE = 0x0BCA
ADDR_ENTITY_DIRECTIONS = 0x2AF6
ADDR_ENTITY_NPC_IDS = 0x2C9A
ADDR_ENTITY_SPRITE_IDS = 0x2CD6
ADDR_ENTITY_ENEMY_IDS = 0x2D12

# Overworld / camera / transition state
ADDR_LOADED_MAP_PALETTE = 0x4370
ADDR_LOADED_MAP_TILESET = 0x4372
ADDR_SCREEN_LEFT_X = 0x4374
ADDR_SCREEN_TOP_Y = 0x4376
ADDR_SCREEN_X_PIXELS = 0x4380
ADDR_SCREEN_Y_PIXELS = 0x4382
ADDR_CURRENT_SECTOR_ATTRIBUTES = 0x438E
ADDR_OVERWORLD_ENEMY_COUNT = 0x4A5C
ADDR_CURRENT_BATTLE_GROUP = 0x4A8C
ADDR_BATTLE_MODE = 0x4DC2
ADDR_PARTY_MEMBERS_ALIVE_OVERWORLD = 0x4DC4
ADDR_PLAYER_MOVEMENT_FLAGS = 0x5D56
ADDR_PLAYER_INTANGIBILITY_FRAMES = 0x5D58
ADDR_BATTLE_SWIRL_COUNTDOWN = 0x5D60
ADDR_INPUT_DISABLE_FRAME_COUNTER = 0x5D74
ADDR_CURRENT_LEADER_DIRECTION = 0x5D76
ADDR_CURRENT_LEADING_PARTY_MEMBER_ENTITY = 0x5D78
ADDR_PENDING_INTERACTIONS = 0x5D9A
ADDR_MUSHROOMIZATION_TIMER = 0x5D9C
ADDR_MUSHROOMIZATION_MODIFIER = 0x5D9E
ADDR_MUSHROOMIZED_WALKING_FLAG = 0x5DA0
ADDR_DOOR_FOUND = 0x5DBC
ADDR_USING_DOOR = 0x5DC2

# Windows / dialogue / menus
ADDR_WINDOW_STATS = 0x8650
WINDOW_STATS_SIZE = 82
WINDOW_STATS_COUNT = 8
ADDR_WINDOW_HEAD = 0x88E0
ADDR_OPEN_WINDOW_TABLE = 0x88E4
ADDR_CURRENT_FOCUS_WINDOW = 0x8958
ADDR_BATTLE_MENU_CURRENT_CHARACTER_ID = 0x89CA
ADDR_CURRENT_FLASHING_ROW = 0x89CE
ADDR_CURRENT_FLASHING_ENEMY = 0x89D0
ADDR_CURRENT_FLASHING_ENEMY_ROW = 0x89D2
ADDR_MENU_OPTIONS = 0x89D4
MENU_OPTION_SIZE = 45
MENU_OPTION_COUNT = 70
ADDR_ACTIONSCRIPT_STATE = 0x9641
ADDR_BATTLE_MODE_FLAG = 0x9643
ADDR_TEXT_PROMPT_WAITING_FOR_INPUT = 0x9645
ADDR_BLINKING_TRIANGLE_FLAG = 0x964D

# Persistent game state, party, event flags
ADDR_GAME_STATE = 0x97F5
ADDR_PARTY_CHARACTERS = 0x99CE
CHAR_STRUCT_SIZE = 95
TOTAL_PARTY_COUNT = 6
ADDR_EVENT_FLAGS = 0x9C08
EVENT_FLAG_BYTES = 128
ADDR_RESPAWN_X = 0x9D1F
ADDR_RESPAWN_Y = 0x9D21
ADDR_PAJAMA_FLAG = 0x9F71

# Battle state
ADDR_ENEMIES_IN_BATTLE = 0x9F8A
ADDR_ENEMIES_IN_BATTLE_IDS = 0x9F8C
ADDR_BATTLERS_TABLE = 0x9FAC
BATTLER_SIZE = 78
BATTLER_COUNT = 32
BATTLER_ROW_OFF = 16
BATTLER_IS_FLASHING_OFF = 74
ADDR_GIYGAS_PHASE = 0xA97A
ADDR_SPECIAL_DEFEAT = 0xAA0E
ADDR_NUM_BATTLERS_FRONT_ROW = 0xAD56
ADDR_NUM_BATTLERS_BACK_ROW = 0xAD58
ADDR_FRONT_ROW_BATTLERS = 0xAD7A
ADDR_BACK_ROW_BATTLERS = 0xAD82
ADDR_PSI_TELEPORT_DESTINATION = 0x9F3F
ADDR_PSI_TELEPORT_STYLE = 0x9F41
ADDR_PSI_TELEPORT_STATE = 0x9F43

# Credits & anti-piracy
ADDR_CREDITS_NEXT_CREDIT_POSITION = 0xB4E3
ADDR_CREDITS_SCROLL_POSITION = 0xB4EB
ADDR_CREDITS_CURRENT_ROW = 0xB4F7
ADDR_PIRACY_FLAG = 0xB539
ADDR_CURRENT_MUSIC_TRACK = 0xB53B
CREDITS_LENGTH = 0x11B0
CREDITS_MIN_FRAMES = 120

# Toroidal 64x64 collision grid (8px tiles)
ADDR_LOADED_COLLISION_TILES = 0xE000
SURFACE_SOLID = 0x80
SURFACE_LADDER_STAIRS = 0x10
SURFACE_SHALLOW_WATER = 0x08

# Key 1-indexed event flags (from ebsrc/include/constants/event_flags.asm)
FLG_BUNBUN = 0x012
FLG_POKEY = 0x015
FLG_ONET_KANBANCOP_APPEAR = 0x024
FLG_POLICE_5COP_APPEAR = 0x026
FLG_ONET_GUARDSHARK_DISAPPEAR = 0x028
FLG_TWSN_CHAOSAPPLE_APPEAR = 0x02A
FLG_TWSN_MICHIKO_APPEAR = 0x02B
FLG_POLA = 0x00C
FLG_POLA_GRFD = 0x00D
FLG_WIN_FRANK = 0x040
FLG_TWSN_WIN_TONCHIKI = 0x042
FLG_WIN_CARPAINTER = 0x044
FLG_WIN_MATENT = 0x045
FLG_WIN_GEPPU = 0x047
FLG_WIN_DSRT_BOSS = 0x048
FLG_WIN_GIEGU = 0x049
FLG_WIN_OSCAR = 0x04A
FLG_WIN_MANIMANI = 0x04B
FLG_ITEM_XYZ = 0x04F
FLG_KEY_TABIGOYA = 0x050
FLG_ITEM_PHONE = 0x052
FLG_TWSN_ITEM_TONCHIKI = 0x055
FLG_ITEM_FRANKLINBADGE = 0x056
FLG_MYHOME_MAMA_YEAH = 0x05E
FLG_MYHOME_PHONE = 0x05F
FLG_MYHOME_POKEY = 0x060
FLG_MYHOME_POKEY_ENTER = 0x061
FLG_PAPA_MYHOME = 0x062
FLG_INSEKI = 0x064
FLG_ONET_AMBRAMI = 0x068
FLG_ONET_GATEOPEN = 0x069
FLG_OPEN_TABIGOYA = 0x06C
FLG_TWSN_TACO_DISCOVER = 0x06F
FLG_TWSN_APPLE_THANKS = 0x070
FLG_TWSN_MICHIKO_THANKYOU = 0x073
FLG_TWSN_TONZURA_FREE = 0x077
FLG_INFO_XYZ = 0x084
FLG_SPACETUNNEL2_START = 0x085
FLG_XYZ_OK = 0x086
FLG_DAY_AFTER = 0x0A9
FLG_HAPPY_SWITCH = 0x0AF
FLG_POWR_GIAN = 0x0B6
FLG_WIN_GIAN_BOSS = 0x0BE
FLG_WIN_LLPT_BOSS = 0x0BF
FLG_TLPT_TWSN = 0x0D2
FLG_TLPT_THRK = 0x0D3
FLG_JEFF = 0x00E
FLG_BALLOONMONKEY = 0x016
FLG_WINS_TONY = 0x017
FLG_FLYINGMAN_1 = 0x019
FLG_FLYINGMAN_2 = 0x01A
FLG_FLYINGMAN_3 = 0x01B
FLG_SYS_FLYINGMAN_DEAD_A = 0x0CC
FLG_SYS_FLYINGMAN_DEAD_B = 0x0CD
FLG_THRK_BIKINIZOMBI_APPEAR = 0x02E
FLG_THRK_BROKEN_SKYW_APPEAR = 0x02F
FLG_WINS_BRICK_THANKS_APPEAR = 0x032
FLG_ITEM_GAUS = 0x058
FLG_WINS_ANDONUT = 0x07F
FLG_WINS_START = 0x080
FLG_WINS_TASCO_ACROSS = 0x081
FLG_TLPT_WINS = 0x0D4
FLG_TLPT_BAKA = 0x0D5
FLG_TLPT_GUMI = 0x0DB
FLG_TLPT_DKFD = 0x0DC
FLG_GRFD_LLPT_TACO_DISAPPEAR = 0x11C
FLG_DKFD_END_GET_READY = 0x11D
FLG_WINS_DAYBREAK = 0x11F
FLG_DKFD_ST3_APPEAR = 0x147
FLG_DKFD_ANDONUT_B_APPEAR = 0x14B
FLG_DKFD_ST2_APPEAR = 0x14C
FLG_MYHOME_KNOCK_APPEAR = 0x127
FLG_THRK_BIKINIZOMBI_F_APPEAR = 0x128
FLG_THRK_BIKINIZOMBI_P_APPEAR = 0x129
FLG_THRK_HOTELZOMBI_APPEAR = 0x12A
FLG_ONET_MYHOME_BUNBUN_APPEAR = 0x12F
FLG_TWSN_TONZURABUS_APPEAR = 0x135
FLG_WINS_ROPE_SWITCH = 0x137
FLG_TWSN_CHAOS_STAGE_START = 0x13F
FLG_ITEM_BUBBLE_GUM = 0x143
FLG_WINS_TONY_CROUCH_APPEAR = 0x14F
FLG_BMONKEY_ROPE = 0x152
FLG_WINS_TASSI_ENTER = 0x158
FLG_HAPPY_UPRIGHT_3_DISAPPEAR = 0x161
FLG_STEP_PAST = 0x174
FLG_MYHOME_START = 0x177
FLG_ONET_DAYBREAK = 0x1A6
FLG_MYHOME_DOG_MOVED = 0x1BC
FLG_POLICE_STRONG_B_APPEAR = 0x1C1
FLG_YAZIUMA_POKEY = 0x1D8
FLG_MYHOME_SLEEPNES_APPEAR = 0x1DD
FLG_MYHOME_SLEEP = 0x202
FLG_WIN_FRANK_ONLY = 0x203
FLG_THRK_PRISON_OPEN = 0x21D
FLG_TWSN_FIELD_TONZ_DISAPPEAR = 0x225
FLG_TWSN_APPLE_FOOD = 0x227
FLG_ITEM_KEY_LOCKER = 0x25C
FLG_WINS_LOCKER_FAILED = 0x25D
FLG_ONET_MYHOME_END_MAMA = 0x283
FLG_STEP_HAPPY = 0x2E7
FLG_DOSEI_INFO_EQUIP = 0x2FD

# Key item & enemy IDs (from ebsrc/include/constants/{items,enemies}.asm)
ITEM_FRANKLIN_BADGE = 0x01
ITEM_TEDDY_BEAR = 0x02
ITEM_CRACKED_BAT = 0x11
ITEM_TEE_BALL_BAT = 0x12
ITEM_SAND_LOT_BAT = 0x13
ITEM_MAGICANT_BAT = 0x18
ITEM_LEGENDARY_BAT = 0x19
ITEM_FRY_PAN = 0x1C
ITEM_POP_GUN = 0x24
ITEM_STUN_GUN = 0x25
ITEM_SEA_PENDANT = 0x3D
ITEM_CHEAP_BRACELET = 0x40
ITEM_COPPER_BRACELET = 0x41
ITEM_GODDESS_BAND = 0x48
ITEM_BASEBALL_CAP = 0x4A
ITEM_HOLMES_HAT = 0x4B
ITEM_RIBBON = 0x4E
ITEM_COOKIE = 0x58
ITEM_BAG_OF_FRIES = 0x59
ITEM_HAMBURGER = 0x5A
ITEM_BOILED_EGG = 0x5B
ITEM_CROISSANT = 0x66
ITEM_BREAD_ROLL = 0x67
ITEM_PAK_OF_BUBBLE_GUM = 0x68
ITEM_FRUIT_JUICE = 0x6A
ITEM_COLD_REMEDY = 0x6F
ITEM_BACKSTAGE_PASS = 0x7D
ITEM_SECRET_HERB = 0x81
ITEM_HORN_OF_LIFE = 0x82
ITEM_BOTTLE_ROCKET = 0x90
ITEM_BIG_BOTTLE_ROCKET = 0x91
ITEM_MULTI_BOTTLE_ROCKET = 0x92
ITEM_BAG_OF_DRAGONITE = 0xA0
ITEM_KEY_TO_THE_SHACK = 0xAA
ITEM_KEY_TO_THE_CABIN = 0xAB
ITEM_BAD_KEY_MACHINE = 0xAC
ITEM_ATM_CARD = 0xB1
ITEM_WAD_OF_BILLS = 0xB4
ITEM_RECEIVER_PHONE = 0xB5
ITEM_PENCIL_ERASER = 0xB8
ITEM_BANANA = 0xBE
ITEM_CALORIE_STICK = 0xBF
ITEM_METEORITE_PIECE = 0xC1
ITEM_SOUND_STONE = 0xC4
ITEM_KEY_TO_THE_LOCKER = 0xCD
ITEM_EARTH_PENDANT = 0xC2
ITEM_MAGIC_TART = 0xCF
ITEM_SKIP_SANDWICH = 0xE0
ITEM_CUP_OF_COFFEE = 0xE8
ITEM_DOUBLE_BURGER = 0xE9
ITEM_LUXURY_JERKY = 0xF5
ITEM_PSI_CARAMEL = 0x62
ITEM_MAGIC_PUDDING = 0xF7

FOOD_HEAL_PRIORITY: tuple[int, ...] = (
    ITEM_DOUBLE_BURGER,
    ITEM_CROISSANT,
    ITEM_CALORIE_STICK,
    ITEM_HAMBURGER,
    ITEM_BOILED_EGG,
    ITEM_BREAD_ROLL,
    ITEM_BANANA,
    ITEM_BAG_OF_FRIES,
    ITEM_CUP_OF_COFFEE,
    ITEM_COOKIE,
    ITEM_FRUIT_JUICE,
)

ENEMY_NESS_NIGHTMARE = 21
ENEMY_NESS_NIGHTMARE_IDS = (21, 172)
ENEMY_KRAKEN_IDS = (49, 182)
ENEMY_UW_GRIND_IDS = (35, 36, 127)  # Wetnosaur, Chomposaur, Ego Orb
ENEMY_MR_CARPAINTER = 26
ENEMY_TITANIC_ANT = 37
ENEMY_COP = 54
ENEMY_ZOMBIE_DOG = 78
ENEMY_EVERDRED = 110
ENEMY_YES_MAN_JR = 129
ENEMY_FRANKYSTEIN_MK2 = 130
ENEMY_FRANK = 131
ENEMY_BLACK_ANTOID = 209
ENEMY_STARMAN_JR = 214
ENEMY_HEAVILY_ARMED_POKEY = 216
ENEMY_POKEY_BOSS_IDS = (141, 204, 216, 217)
ENEMY_GIYGAS_4 = 220
ENEMY_GIYGAS_IDS = (34, 218, 219, 220, 221, 229)
ENEMY_CAPTAIN_STRONG = 228

# Window IDs (ebsrc/include/constants/windows.asm)
WIN_NONE = -1
WIN_OVERWORLD_MENU = 0x00
WIN_TEXT_STANDARD = 0x01
WIN_INVENTORY = 0x02
WIN_INVENTORY_MENU = 0x03
WIN_TARGET_DESC = 0x04
WIN_PHONE_TELEPORT_DEST = 0x05
WIN_EQUIP_MENU = 0x06
WIN_EQUIP_MENU_ITEMLIST = 0x07
WIN_CARRIED_MONEY = 0x0A
WIN_SHOP_ITEMS = 0x0C
WIN_TEXT_BATTLE = 0x0E
WIN_BATTLE_MENU = 0x0F
WIN_PSI_CATEGORIES = 0x10
WIN_BATTLE_MENU_JEFF = 0x12
WIN_FILE_SELECT_MAIN = 0x13
WIN_FILE_SELECT_MENU = 0x14
WIN_FILE_SELECT_TEXT_SPEED = 0x18
WIN_FILE_SELECT_MUSIC_MODE = 0x19
WIN_FILE_SELECT_NAMING_NAME_BOX = 0x1A
WIN_FILE_SELECT_NAMING_KEYBOARD = 0x1C
WIN_ITEM_PSI_TARGET = 0x26
WIN_TARGET_PROMPT_HDR = 0x28
WIN_GIVE_TARGET = 0x2C
WIN_EQUIP_MENU_STATS = 0x2D
ADDR_GIVE_TARGET_SLOT = 0x1E9B
WIN_ALLY_SELECT_WINDOWS = (0x29, 0x2A, 0x2B, 0x33)
WIN_BATTLE_MENU_EXT = 0x30
WIN_TARGET_NAME = 0x31
WIN_FILE_SELECT_FLAVOUR_CHOICE = 0x32
WIN_SINGLE_CHAR_SELECT = 0x33

# PSI ability IDs (opt.userdata in WIN_TEXT_STANDARD PSI lists)
PSI_ROCKIN_ALPHA, PSI_ROCKIN_BETA, PSI_ROCKIN_GAMMA = 1, 2, 3
PSI_FIRE_ALPHA, PSI_FIRE_BETA = 5, 6
PSI_FREEZE_ALPHA, PSI_FREEZE_BETA, PSI_FREEZE_GAMMA = 9, 10, 11
PSI_LIFEUP_ALPHA, PSI_LIFEUP_BETA, PSI_LIFEUP_GAMMA, PSI_LIFEUP_OMEGA = 23, 24, 25, 26
PSI_HEALING_ALPHA, PSI_HEALING_BETA, PSI_HEALING_GAMMA = 27, 28, 29
PSI_SHIELD_ALPHA, PSI_SHIELD_SIGMA, PSI_SHIELD_BETA = 31, 32, 33
PSI_PSISHIELD_ALPHA, PSI_PSISHIELD_SIGMA = 35, 36
PSI_TELEPORT_ALPHA, PSI_TELEPORT_BETA = 51, 52

TELEPORT_DEST_IDS = {
    "onett": 1,
    "twoson": 2,
    "threed": 3,
    "saturn_valley": 4,
    "fourside": 5,
    "winters": 6,
    "summers": 7,
    "scaraba": 8,
    "dalaam": 9,
    "deep_darkness": 10,
    "tenda_village": 11,
    "underworld": 12,
    "dusty_dunes": 14,
}


def u8(ram: bytes, off: int) -> int:
    return ram[off]


def u16(ram: bytes, off: int) -> int:
    return int.from_bytes(ram[off : off + 2], "little")


def s16(ram: bytes, off: int) -> int:
    return int.from_bytes(ram[off : off + 2], "little", signed=True)


def u32(ram: bytes, off: int) -> int:
    return int.from_bytes(ram[off : off + 4], "little")


def read_wram(env) -> bytes:
    """Read the complete 128 KiB SNES WRAM block ($7E0000..$7FFFFF)."""
    return bytes(env.data.memory.blocks[0x7E0000])


def event_flag(ram: bytes, flag_id: int) -> bool:
    """Return True if 1-indexed EarthBound event flag ``flag_id`` is set."""
    if flag_id <= 0 or flag_id > EVENT_FLAG_BYTES * 8:
        raise ValueError(f"flag_id out of range: {flag_id}")
    idx = flag_id - 1
    return bool(ram[ADDR_EVENT_FLAGS + (idx >> 3)] & (1 << (idx & 7)))


def collision_byte(ram: bytes, tile_x: int, tile_y: int) -> int:
    """Read the 8x8 tile collision byte from the 64x64 toroidal WRAM ring."""
    idx = ((tile_y & 0x3F) << 6) | (tile_x & 0x3F)
    return ram[ADDR_LOADED_COLLISION_TILES + idx]


def extract_walkability_grid(
    ram: bytes,
    center_x_px: int,
    center_y_px: int,
    radius_tiles: int = 24,
) -> tuple[np.ndarray, int, int]:
    """Extract a local boolean walkability grid (True=walkable) around pixel pos.

    Returns ``(walkable, origin_tx, origin_ty)`` where ``walkable[r, c]``
    corresponds to 8px tile ``(origin_tx + c, origin_ty + r)``.
    Note: EarthBound's WRAM collision buffer holds a 64x64 toroidal window
    around the camera, so ``radius_tiles <= 24`` stays strictly inside the
    loaded viewport without wraparound aliasing.
    """
    cx = center_x_px >> 3
    cy = center_y_px >> 3
    origin_tx = cx - radius_tiles
    origin_ty = cy - radius_tiles
    size = radius_tiles * 2 + 1
    grid = np.zeros((size, size), dtype=bool)
    for r in range(size):
        ty = origin_ty + r
        row_base = ADDR_LOADED_COLLISION_TILES + ((ty & 0x3F) << 6)
        for c in range(size):
            tx = origin_tx + c
            col = ram[row_base + (tx & 0x3F)]
            grid[r, c] = ((col & 0x80) == 0) or ((col & 0x10) != 0)
    return grid, origin_tx, origin_ty


@dataclass(frozen=True)
class PartyMember:
    slot: int
    char_id: int
    level: int
    exp: int
    hp: int
    hp_target: int
    max_hp: int
    pp: int
    pp_target: int
    max_pp: int
    afflictions: tuple[int, ...]
    items: tuple[int, ...]
    equipment: tuple[int, ...]


@dataclass(frozen=True)
class Battler:
    slot: int
    enemy_id: int
    consciousness: int
    is_enemy: bool
    hp: int
    hp_target: int
    hp_max: int
    pp: int
    pp_max: int
    afflictions: tuple[int, ...]


@dataclass(frozen=True)
class MenuOption:
    index: int
    page: int
    text_x: int
    text_y: int
    userdata: int
    label: str


@dataclass(frozen=True)
class MenuState:
    window_id: int
    cursor_x: int
    cursor_y: int
    page: int
    columns: int
    selected_option: int
    options: tuple[MenuOption, ...]
    active: MenuOption | None


def window_open(ram: bytes, window_id: int) -> bool:
    """Return True if ``window_id`` is currently open in OPEN_WINDOW_TABLE."""
    if window_id < 0 or window_id >= 0x35:
        return False
    return s16(ram, ADDR_OPEN_WINDOW_TABLE + window_id * 2) >= 0


def active_battle_char_id(s: Snapshot) -> int:
    """Return 1-based char_id (1=Ness..4=Poo) currently picking a battle command."""
    if 0 <= s.battle_char_id < len(s.party_ids):
        return s.party_ids[s.battle_char_id]
    return s.party_ids[0] if s.party_ids else 1


def flashing_enemy_battler(ram: bytes, s: Snapshot) -> tuple[Battler | None, int]:
    """Return ``(currently_flashing_enemy, row)`` during WIN_TARGET_NAME (0x31)."""
    for b in s.battlers:
        if b.is_enemy and ram[ADDR_BATTLERS_TABLE + b.slot * BATTLER_SIZE + BATTLER_IS_FLASHING_OFF]:
            row = ram[ADDR_BATTLERS_TABLE + b.slot * BATTLER_SIZE + BATTLER_ROW_OFF]
            return b, row
    row = u16(ram, ADDR_CURRENT_FLASHING_ENEMY_ROW)
    idx = u16(ram, ADDR_CURRENT_FLASHING_ENEMY)
    if idx < 8:
        slot = ram[(ADDR_BACK_ROW_BATTLERS if row else ADDR_FRONT_ROW_BATTLERS) + idx]
        b = next((x for x in s.battlers if x.slot == slot), None)
        if b is not None:
            return b, row
    return None, row


def read_menu_state(ram: bytes, window_id: int | None = None) -> MenuState | None:
    """Read live cursor coordinates and MENU_OPTIONS list for a window."""
    if window_id is None:
        window_id = s16(ram, ADDR_CURRENT_FOCUS_WINDOW)
    if window_id < 0 or window_id >= 0x35:
        return None
    ws_idx = s16(ram, ADDR_OPEN_WINDOW_TABLE + window_id * 2)
    if ws_idx < 0 or ws_idx >= WINDOW_STATS_COUNT:
        return None
    wbase = ADDR_WINDOW_STATS + ws_idx * WINDOW_STATS_SIZE
    cursor_x = u16(ram, wbase + 0x0E)
    cursor_y = u16(ram, wbase + 0x10)
    head = s16(ram, wbase + 0x2B)
    selected = s16(ram, wbase + 0x2F)
    columns = u16(ram, wbase + 0x31)
    page = u16(ram, wbase + 0x33)

    opts: list[MenuOption] = []
    seen: set[int] = set()
    idx = head
    while 0 <= idx < MENU_OPTION_COUNT and idx not in seen:
        seen.add(idx)
        obase = ADDR_MENU_OPTIONS + idx * MENU_OPTION_SIZE
        opt_type = u16(ram, obase + 0x00)
        nxt = s16(ram, obase + 0x02)
        if opt_type != 0:
            raw_lbl = ram[obase + 0x13 : obase + 0x2C]
            # EarthBound ASCII is shifted by +0x30 (space=0x50, 'A'=0x71)
            chars = []
            for b in raw_lbl:
                if b == 0:
                    break
                c = b - 0x30
                if 32 <= c < 127:
                    chars.append(chr(c))
            opts.append(
                MenuOption(
                    index=idx,
                    page=u16(ram, obase + 0x06),
                    text_x=u16(ram, obase + 0x08),
                    text_y=u16(ram, obase + 0x0A),
                    userdata=u16(ram, obase + 0x0C),
                    label="".join(chars).strip(),
                )
            )
        idx = nxt

    active = None
    for opt in opts:
        if opt.text_y == cursor_y and opt.text_x in (cursor_x, cursor_x - 1) and (opt.page == page or opt.page == 0):
            active = opt
            break
    if active is None and opts:
        # Fallback: closest option on the same row and page with text_x <= cursor_x
        same_row = [o for o in opts if o.text_y == cursor_y and (o.page == page or o.page == 0) and o.text_x <= cursor_x]
        if same_row:
            active = max(same_row, key=lambda o: o.text_x)
    return MenuState(
        window_id=window_id,
        cursor_x=cursor_x,
        cursor_y=cursor_y,
        page=page,
        columns=columns,
        selected_option=selected,
        options=tuple(opts),
        active=active,
    )


@dataclass(frozen=True)
class OverworldEntity:
    slot: int
    script_id: int
    x: int
    y: int
    direction: int
    npc_id: int
    sprite_id: int
    enemy_id: int


@dataclass(frozen=True)
class Snapshot:
    frame_counter: int
    inidisp: int
    irq_callback: int
    rand_a: int
    rand_b: int
    leader_x: int
    leader_y: int
    leader_dir: int
    walking_style: int
    camera_mode: int
    auto_scroll_frames: int
    tileset: int
    screen_x: int
    screen_y: int
    party_count: int
    party_ids: tuple[int, ...]
    party: tuple[PartyMember, ...]
    cash: int
    bank: int
    text_speed: int
    focus_window: int
    window_option: int
    window_option_count: int
    text_waiting: bool
    blinking_triangle: bool
    input_disable: int
    using_door: int
    battle_mode: int
    battle_swirl: int
    battle_group: int
    battle_char_id: int
    battlers: tuple[Battler, ...]
    giygas_phase: int
    credits_scroll_int: int
    bg3_y: int
    piracy_flag: int
    pajama_flag: int
    onett_daybreak: bool
    onett_gate_open: bool
    giygas_won: bool
    mode: str
    controllable: bool

    def record(self) -> dict:
        return asdict(self)


def read_entities(ram: bytes) -> tuple[OverworldEntity, ...]:
    """Return active overworld entities (slots 0..29 with active script)."""
    out: list[OverworldEntity] = []
    for slot in range(MAX_ENTITIES):
        off = slot * 2
        script_id = u16(ram, ADDR_ENTITY_SCRIPT_TABLE + off)
        if script_id in (0, 0xFFFF):
            continue
        out.append(
            OverworldEntity(
                slot=slot,
                script_id=script_id,
                x=u16(ram, ADDR_ENTITY_ABS_X_TABLE + off),
                y=u16(ram, ADDR_ENTITY_ABS_Y_TABLE + off),
                direction=u16(ram, ADDR_ENTITY_DIRECTIONS + off),
                npc_id=u16(ram, ADDR_ENTITY_NPC_IDS + off),
                sprite_id=u16(ram, ADDR_ENTITY_SPRITE_IDS + off),
                enemy_id=u16(ram, ADDR_ENTITY_ENEMY_IDS + off),
            )
        )
    return tuple(out)


def observe(ram: bytes) -> Snapshot:
    if len(ram) != 0x20000:
        raise ValueError(f"expected 128 KiB WRAM block, got {len(ram)}")

    gs = ADDR_GAME_STATE
    cash = u32(ram, gs + 60)
    bank = u32(ram, gs + 64)
    party_ids = tuple(ram[gs + 122 + i] for i in range(6) if ram[gs + 122 + i])
    leader_x = u16(ram, gs + 130)
    leader_y = u16(ram, gs + 134)
    leader_dir = u16(ram, gs + 138)
    walking_style = u16(ram, gs + 142)
    camera_mode = u16(ram, gs + 176)
    auto_scroll_frames = u16(ram, gs + 178)
    party_count = ram[gs + 174]
    text_speed = ram[gs + 193]

    members: list[PartyMember] = []
    for slot in range(4):
        base = ADDR_PARTY_CHARACTERS + slot * CHAR_STRUCT_SIZE
        raw_cid = u16(ram, base + 53)
        lvl = ram[base + 5]
        if raw_cid == 0 and lvl == 0:
            continue
        # PARTY_CHARACTERS is fixed 0..3 (Ness..Poo); char_struct.character_id is 0-based
        # whereas GAME_STATE.party_members and menu userdata are 1-based (1=Ness..4=Poo).
        cid = slot + 1
        members.append(
            PartyMember(
                slot=slot,
                char_id=cid,
                level=lvl,
                exp=u32(ram, base + 6),
                hp=u16(ram, base + 69),
                hp_target=u16(ram, base + 71),
                max_hp=u16(ram, base + 10),
                pp=u16(ram, base + 75),
                pp_target=u16(ram, base + 77),
                max_pp=u16(ram, base + 12),
                afflictions=tuple(ram[base + 14 : base + 21]),
                items=tuple(b for b in ram[base + 35 : base + 49] if b),
                equipment=tuple(ram[base + 49 : base + 53]),
            )
        )

    focus_window = s16(ram, ADDR_CURRENT_FOCUS_WINDOW)
    win_opt = -1
    win_opt_cnt = 0
    if 0 <= focus_window < 0x35:
        ws_idx = s16(ram, ADDR_OPEN_WINDOW_TABLE + focus_window * 2)
        if 0 <= ws_idx < WINDOW_STATS_COUNT:
            wbase = ADDR_WINDOW_STATS + ws_idx * WINDOW_STATS_SIZE
            win_opt = s16(ram, wbase + 43)
            win_opt_cnt = s16(ram, wbase + 45)

    battle_mode = u16(ram, ADDR_BATTLE_MODE_FLAG) or u16(ram, ADDR_BATTLE_MODE)
    battle_swirl = u16(ram, ADDR_BATTLE_SWIRL_COUNTDOWN)
    battlers: list[Battler] = []
    if battle_mode:
        for slot in range(BATTLER_COUNT):
            bbase = ADDR_BATTLERS_TABLE + slot * BATTLER_SIZE
            cons = ram[bbase + 12]
            bid = u16(ram, bbase + 0)
            if cons == 0 and bid == 0:
                continue
            battlers.append(
                Battler(
                    slot=slot,
                    enemy_id=bid,
                    consciousness=cons,
                    is_enemy=bool(ram[bbase + 14]),
                    hp=u16(ram, bbase + 17),
                    hp_target=u16(ram, bbase + 19),
                    hp_max=u16(ram, bbase + 21),
                    pp=u16(ram, bbase + 23),
                    pp_max=u16(ram, bbase + 27),
                    afflictions=tuple(ram[bbase + 29 : bbase + 36]),
                )
            )

    inidisp = ram[ADDR_INIDISP_MIRROR]
    input_disable = u16(ram, ADDR_INPUT_DISABLE_FRAME_COUNTER)
    using_door = u16(ram, ADDR_USING_DOOR)
    text_waiting = bool(u16(ram, ADDR_TEXT_PROMPT_WAITING_FOR_INPUT))
    blinking = bool(u16(ram, ADDR_BLINKING_TRIANGLE_FLAG))
    credits_scroll_int = u16(ram, ADDR_CREDITS_SCROLL_POSITION + 2)
    bg3_y = u16(ram, ADDR_BG3_Y_POS)
    giygas_phase = u16(ram, ADDR_GIYGAS_PHASE)

    sleeping_intro = event_flag(ram, FLG_MYHOME_SLEEPNES_APPEAR)
    in_file_menu = 0x13 <= focus_window <= 0x24 or focus_window == WIN_FILE_SELECT_FLAVOUR_CHOICE
    if battle_mode or battle_swirl:
        mode = "battle"
    elif in_file_menu:
        mode = "file_select"
    elif party_count == 0 or (leader_x == 0 and leader_y == 0):
        mode = "title_or_intro"
    elif camera_mode != 0 or auto_scroll_frames != 0 or sleeping_intro:
        mode = "cutscene"
    elif focus_window != WIN_NONE:
        mode = "window"
    elif using_door:
        mode = "transition"
    else:
        mode = "overworld"

    controllable = (
        mode == "overworld"
        and focus_window == WIN_NONE
        and camera_mode == 0
        and auto_scroll_frames == 0
        and not sleeping_intro
        and input_disable == 0
        and using_door == 0
        and u16(ram, ADDR_PENDING_INTERACTIONS) == 0
        and not battle_mode
        and battle_swirl == 0
        and inidisp == 0x0F
    )

    return Snapshot(
        frame_counter=ram[ADDR_FRAME_COUNTER],
        inidisp=inidisp,
        irq_callback=u16(ram, ADDR_IRQ_CALLBACK),
        rand_a=u16(ram, ADDR_RAND_A),
        rand_b=u16(ram, ADDR_RAND_B),
        leader_x=leader_x,
        leader_y=leader_y,
        leader_dir=leader_dir,
        walking_style=walking_style,
        camera_mode=camera_mode,
        auto_scroll_frames=auto_scroll_frames,
        tileset=u16(ram, ADDR_LOADED_MAP_TILESET),
        screen_x=u16(ram, ADDR_SCREEN_X_PIXELS),
        screen_y=u16(ram, ADDR_SCREEN_Y_PIXELS),
        party_count=party_count,
        party_ids=party_ids,
        party=tuple(members),
        cash=cash,
        bank=bank,
        text_speed=text_speed,
        focus_window=focus_window,
        window_option=win_opt,
        window_option_count=win_opt_cnt,
        text_waiting=text_waiting,
        blinking_triangle=blinking,
        input_disable=input_disable,
        using_door=using_door,
        battle_mode=battle_mode,
        battle_swirl=battle_swirl,
        battle_group=u16(ram, ADDR_CURRENT_BATTLE_GROUP),
        battle_char_id=u16(ram, ADDR_BATTLE_MENU_CURRENT_CHARACTER_ID),
        battlers=tuple(battlers),
        giygas_phase=giygas_phase,
        credits_scroll_int=credits_scroll_int,
        bg3_y=bg3_y,
        piracy_flag=u16(ram, ADDR_PIRACY_FLAG),
        pajama_flag=u16(ram, ADDR_PAJAMA_FLAG),
        onett_daybreak=event_flag(ram, FLG_ONET_DAYBREAK),
        onett_gate_open=event_flag(ram, FLG_ONET_GATEOPEN),
        giygas_won=event_flag(ram, FLG_WIN_GIEGU),
        mode=mode,
        controllable=controllable,
    )


@dataclass
class CompletionTracker:
    """Latched Giygas defeat followed by sustained PLAY_CREDITS scrolling."""

    giygas_defeated: bool = False
    giygas_defeated_frame: int | None = None
    credits_streak: int = 0
    credits_start_frame: int | None = None
    last_bg3_y: int = 0
    game_complete: bool = False
    game_complete_frame: int | None = None

    def update(self, s: Snapshot, frame: int) -> None:
        if not self.giygas_defeated and s.giygas_won:
            self.giygas_defeated = True
            self.giygas_defeated_frame = frame
        if self.giygas_defeated and not self.game_complete:
            # PLAY_CREDITS scrolls BG3_Y_POS monotonically up to CREDITS_LENGTH ($11B0).
            if 0 < s.bg3_y <= CREDITS_LENGTH and s.bg3_y >= self.last_bg3_y:
                if s.bg3_y > self.last_bg3_y:
                    if self.credits_streak == 0:
                        self.credits_start_frame = frame
                    self.credits_streak += 1
                    if self.credits_streak >= CREDITS_MIN_FRAMES:
                        self.game_complete = True
                        self.game_complete_frame = frame
                self.last_bg3_y = s.bg3_y
            else:
                self.credits_streak = 0
                self.credits_start_frame = None
                self.last_bg3_y = 0
