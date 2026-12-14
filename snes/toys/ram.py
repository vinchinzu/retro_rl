"""Verified WRAM addresses, entity pool parser, and tilemap walkability grid for Toys (SNES, USA).

All offsets are 128 KiB SNES WRAM addresses (banks ``$7E``/``$7F``).
``fastcore`` exposes 128 KiB directly at ``env.wram``; ``stable-retro`` prefixes the 8 KiB
low-WRAM mirror + 1 B SRAM (total 139,265 B) before the full 128 KiB WRAM tail.
:func:`normalize_wram` and :func:`get_wram` normalize both layouts transparently.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from retro_harness.ram_state import GameMode, GameState
from retro_harness.reference_follow import GuidePolyline
from retro_harness.tilemap import extract_guide_from_grid

WRAM_SIZE = 0x20000
RETRO_WRAM_OFFSET = 0x2001

# Core player & frame state (verified on USA ROM)
ADDR_FRAME_COUNTER = 0x0002  # u8 low frame counter
ADDR_JOY1_LO = 0x0004  # u8 SNES JOY1 low byte
ADDR_JOY1_HI = 0x0005  # u8 SNES JOY1 high byte
ADDR_MAP_PTR_LO = 0x0048  # u16 LoROM address of screen-template grid (used by $82:9F4E)
ADDR_MAP_PTR_BANK = 0x004A  # u8 LoROM bank of screen-template grid
ADDR_CAM_TARGET_X = 0x0067  # u16 camera follow target X
ADDR_CAM_TARGET_Y = 0x0069  # u16 camera follow target Y

ADDR_PLAYER_X = 0x022A  # u16 Leslie world X (pixels)
ADDR_PLAYER_Y = 0x022C  # u16 Leslie world Y (feet pixels)

ADDR_MAP_H_SCREENS = 0x0A39  # u8 map height in 256px screens (Level 1 = 6)
ADDR_MAP_W_SCREENS = 0x0A3B  # u8 map width in 256px screens (Level 1 = 10)
ADDR_SCROLL_X = 0x0A4D  # u16 BG scroll X
ADDR_SCROLL_Y = 0x0A55  # u16 BG scroll Y
ADDR_SCREEN_BASE_TBL = 0x0BE5  # u8[] screen block base offset in WRAM (* 0x800)
ADDR_LAYER_IDX = 0x0DC4  # u8 active collision layer index into 0x0BE5

ADDR_HITBOX_X = 0x164E  # u16 Leslie collision X (used by $8E:834B)
ADDR_HITBOX_Y = 0x1650  # u16 Leslie collision Y
ADDR_SELECTED_TOY = 0x1686  # u16 selected toy slot index (0..15; 11 = Peanut Gun)
ADDR_LIVES = 0x168C  # u16 remaining lives (starts at 5)
ADDR_POWER = 0x168E  # u16 current health / POWER pips (0..5)

ADDR_SCORE = 0x1860  # 7 x u16 SNES HUD tilemap score digits (0x2810 + digit)
SCORE_DIGITS = 7
SCORE_TILE_ZERO = 0x2810
ADDR_SELECTED_TOY_OFF = 0x186E  # u16 selected toy byte offset (slot * 2)
ADDR_TOY_INVENTORY = 0x1870  # 16 x s16 ammo counts (-1/0xFFFF = locked, 0x3FFF = infinite)
ADDR_PAUSE_FLAG = 0x18E8  # u16 nonzero when paused (Status / Active Defenders screen)
ADDR_GAME_TICK = 0x18EA  # u16 gameplay frame counter

ADDR_SOLID_THRESH = 0x1905  # u16 tile ID threshold (< threshold & != 0 => solid wall; L1=0x2F)
ADDR_CAROUSEL_X0 = 0x190B  # u16 active carousel collision left origin
ADDR_CAROUSEL_Y0 = 0x190F  # u16 active carousel collision top Y
ADDR_CAROUSEL_Y1 = 0x1911  # u16 active carousel collision bottom Y
ADDR_CAROUSEL_ACTIVE = 0x1913  # s16 negative when carousel oval collision active
ADDR_WORLD_MIN_X = 0x191B  # u16 world left clamp (L1 = 20)
ADDR_WORLD_MAX_X = 0x191D  # u16 world right clamp (L1 = 2536)
ADDR_WORLD_MIN_Y = 0x191F  # u16 world top clamp (L1 = 56)
ADDR_WORLD_MAX_Y = 0x1921  # u16 world bottom clamp (L1 = 1508)

# Security Camera / Defender progression tables (up to 8 cameras, stride 2 bytes)
ADDR_CAMS_DESTROYED = 0x19A9  # u16 count of cameras with status == 3
ADDR_CAM_STATUS = 0x19AB  # u16[8]: 0=defended, 1=tanks active, 2=camera vulnerable, 3=destroyed
ADDR_CAM_DEF_INIT = 0x19BB  # u16[8]: initial active defender count per camera
ADDR_CAM_DEF_LIVE = 0x19CB  # u16[8]: live remaining defenders per camera (decremented by $80:AD91)
ADDR_CAM_TANK_THRESH = 0x19DB  # u16[8]: defender count where inner tanks wake (L1 = 3 each)
ADDR_CAMS_TOTAL = 0x19EB  # u16 total security cameras in current level (L1 = 6)

# Security Camera Water-Spray Minigame state (verified via bank $8E disasm & live trace)
ADDR_MG_ACTIVE_CAM = 0x0295  # u16 active camera byte offset (cam * 2) during confrontation
ADDR_MG_CAMERA_HP = 0x1AED  # u16 CAMERA HP bar (starts at 48 = 0x30; decrements on open-lens hits)
ADDR_MG_WATER = 0x1AEF  # u16 WATER meter (starts at 0x1800; drawn >> 7)
ADDR_MG_CAMERA_ALIVE = 0x1AF7  # u16 remaining camera sub-hits (starts at 144; 0 triggers sink & win)
ADDR_MG_EYE_LEFT = 0x1B07  # u16 nonzero while elephant left eye is sprayed/closed
ADDR_MG_EYE_RIGHT = 0x1B0B  # u16 nonzero while elephant right eye is sprayed/closed
ADDR_MG_CROSSHAIR_SLOT = 0x1B17  # u16 crosshair entity byte offset (slot * 2)
ADDR_MG_SHUTTER = 0x1B29  # u16 camera lens shutter stage (3=closed .. 0=fully open)

# 20-slot Struct-of-Arrays (SoA) active entity pool (stride 2 bytes per slot)
ENTITY_SLOTS = 20
ADDR_ENT_CAM_OWNER = 0x026B  # s16[20]: camera byte offset (0,2,4,6,8,10) or -1 (0xFFFF)
ADDR_ENT_HIT_FLAG = 0x0E36  # u16[20]: 0x00FF when hit
ADDR_ENT_SPRITE = 0x10E8  # u16[20]: current sprite ID
ADDR_ENT_X = 0x1110  # u16[20]: entity world X
ADDR_ENT_Y = 0x1138  # u16[20]: entity world Y
ADDR_ENT_Z = 0x1160  # u16[20]: entity Z / animation state
ADDR_ENT_FLAGS = 0x1480  # u16[20]: active entity flags (0x0000 = phantom/despawned tank slot)
ADDR_ENT_HANDLER_PC = 0x14A8  # u16[20]: handler PC in ROM
ADDR_ENT_HANDLER_BANK = 0x14D0  # u16[20]: handler bank (0x0082 = inactive slot)
ADDR_ENT_SHADOW_SLOT = 0x1520  # u16[20]: paired shadow entity byte offset (slot * 2)
ADDR_ENT_HP = 0x15EC  # u16[20]: enemy hit points (decremented at $88:B1F0)

INACTIVE_HANDLER_BANK = 0x0082

# Known entity handler PCs (bank 0x88 unless noted)
HDL_LESLIE_BODY = (0x8E, 0x80AA)
HDL_LESLIE_GUN = (0x8E, 0x80A0)
HDL_PEANUT_SHOT = (0x88, 0x9F86)
HDL_PEANUT_SHADOW = (0x88, 0x9FD9)
HDL_PEANUT_PUFF = (0x88, 0x8550)
HDL_BOMB_PUFF = (0x88, 0x854B)
HDL_EXPLOSION_PUFF = (0x88, 0x855B)
HDL_CAROUSEL_DECOR = (0x88, 0x8E89)
HDL_FLOOR_BOX = (0x88, 0xB860)
HDL_HEALTH_PICKUP = (0x88, 0xEE64)
HDL_1UP_PICKUP = (0x88, 0xEECF)
HDL_ALL_AMMO_PICKUP = (0x88, 0xEF3B)
HDL_FOOD_COUNTER = (0x88, 0xB74E)
HDL_POWER_ROLLER = (0x88, 0xD9B8)
HDL_JEEP_GUARD = (0x88, 0xB8F8)
HDL_JEEP_TURN = (0x88, 0xBB3D)
HDL_JEEP_DYING = (0x88, 0xBA82)
HDL_POGO_GUARD = (0x88, 0xC56D)
HDL_POGO_SHADOW = (0x88, 0xD037)
HDL_HELICOPTER = (0x88, 0x8160)
HDL_HELI_SHADOW = (0x88, 0x83DA)
HDL_TANK_GUARD = (0x88, 0xE891)
HDL_OUTER_TANK = (0x88, 0xE8E8)
HDL_CAM_BOMB = (0x88, 0xE5CA)
HDL_WALKING_BOMB = (0x88, 0xDE03)
HDL_L3_GUNNER = (0x88, 0xCBA1)
HDL_L3_TURRET = (0x88, 0xE2E4)
HDL_CAMERA_POLE = (0x88, 0xEDE8)
HDL_MG_CROSSHAIR = (0x8E, 0xD14A)

NON_HOSTILE_HANDLERS = frozenset(
    {
        HDL_LESLIE_BODY,
        HDL_LESLIE_GUN,
        HDL_PEANUT_SHOT,
        HDL_PEANUT_SHADOW,
        HDL_PEANUT_PUFF,
        HDL_BOMB_PUFF,
        HDL_EXPLOSION_PUFF,
        HDL_CAROUSEL_DECOR,
        HDL_FLOOR_BOX,
        HDL_HEALTH_PICKUP,
        HDL_1UP_PICKUP,
        HDL_ALL_AMMO_PICKUP,
        HDL_FOOD_COUNTER,
        HDL_POWER_ROLLER,
        HDL_POGO_SHADOW,
        HDL_HELI_SHADOW,
        HDL_JEEP_DYING,
        HDL_CAMERA_POLE,
        (0x88, 0x8C51),  # carousel rolling toy / dispenser slot
        (0x88, 0x8D86),  # carousel dispenser box
        (0x88, 0xE198),  # bomb grate spawner
        (0x88, 0x87C4),  # warehouse harmless ambient toy (fire truck, flg=0x0400)
        (0x88, 0x88CC),  # warehouse harmless ambient toy (clown, flg=0x0400)
        (0x88, 0x89D3),  # warehouse harmless ambient toy (jet plane, flg=0x0400)
    }
)

# Verified 16 toy slots from ROM table ($1870 + 2 * slot)
TOY_NAMES: tuple[str, ...] = (
    "NO TOY",
    "TRAFFIC COP",
    "RACE CAR",
    "WIND-UP DUCK",
    "SPINNING TOP",
    "BOWLING BALL",
    "FLYING DISK",
    "TOMATO",
    "WATER BALLOON",
    "CUSTARD PIE",
    "PIE TIN",
    "PEANUT GUN",
    "TOY CHEF",
    "FOOTBALL PLAYER",
    "TOY ELEPHANT",
    "AIRPLANE",
)

# Level 1 (The Toy Factory) camera bay coordinates from ROM table at 88:F202..88:F225
LEVEL1_CAMERA_POSITIONS: tuple[tuple[int, int], ...] = (
    (2040, 128),  # Camera 1 (top-right)
    (2040, 1384),  # Camera 2 (bottom-right)
    (1272, 128),  # Camera 3 (top-center)
    (1272, 1384),  # Camera 4 (bottom-center)
    (504, 128),  # Camera 5 (top-left)
    (504, 1384),  # Camera 6 (bottom-left)
)
LEVEL1_CAMERA_PERIMETERS: tuple[tuple[int, int], ...] = (
    (1900, 320),  # Camera 1 outer guard corridor
    (1900, 1180),  # Camera 2 outer guard corridor
    (1272, 320),  # Camera 3 outer guard corridor
    (1272, 1180),  # Camera 4 outer guard corridor
    (504, 320),  # Camera 5 outer guard corridor
    (504, 1180),  # Camera 6 outer guard corridor
)
LEVEL1_EXIT_POS: tuple[int, int] = (2470, 740)

# Level 2 (The Cafeteria) coordinates from ROM table $81:9371 & trigger table $83:A4E7
LEVEL2_CAMERA_POSITIONS: tuple[tuple[int, int], ...] = (
    (1536, 128),  # Camera 0 (top-right wall, 8 def = 5 pogo + 3 tanks)
    (1664, 856),  # Camera 1 (mid-right freestanding pole, 9 def = 7 outer + 2 tanks)
    (640, 1368),  # Camera 2 (bottom-left freestanding pole, 9 def = 7 outer + 2 tanks)
    (1536, 1400),  # Camera 3 (bottom-right wall, 10 def = 7 outer + 3 tanks)
)
LEVEL2_CAMERA_POLE_TARGETS: tuple[tuple[int, int], ...] = (
    (1536, 76),
    (1660, 876),
    (636, 1388),
    (1536, 1468),
)
LEVEL2_CAROUSEL_BOXES: tuple[tuple[int, int, int, int], ...] = (
    (812, 156, 980, 244),  # Top-wing food counter (R7)
    (1836, 668, 2004, 756),  # Mid-right food counter (R5)
    (44, 1180, 212, 1268),  # Bottom-left food counter (R6)
    (1012, 1308, 1180, 1396),  # Bottom-center food counter (R8)
)
LEVEL2_EXIT_POS: tuple[int, int] = (1980, 1200)

# Level 3 (The Warehouse) coordinates from ROM table $8F:BBD0 & trigger table $8F:B3BC
LEVEL3_CAMERA_POSITIONS: tuple[tuple[int, int], ...] = (
    (504, 128),  # Camera 0 (top-left wall, 12 def = 9 outer + 3 tanks)
    (2040, 128),  # Camera 1 (top-right wall, 13 def = 10 outer + 3 tanks)
    (2200, 940),  # Camera 2 (mid-right alcove wall, 8 def, 0 inner tanks)
    (632, 1196),  # Camera 3 (mid-left freestanding pole, 10 def = 7 outer + 3 tanks)
    (504, 1896),  # Camera 4 (bottom-left wall, 13 def = 10 outer + 3 tanks)
    (2040, 1896),  # Camera 5 (bottom-right wall, 19 def = 16 outer + 3 tanks)
)
LEVEL3_CAMERA_POLE_TARGETS: tuple[tuple[int, int], ...] = (
    (508, 68),
    (2044, 68),
    (2192, 896),
    (636, 1172),
    (508, 1988),
    (2044, 1988),
)
LEVEL3_EXIT_POS: tuple[int, int] = (2496, 1692)


def normalize_wram(ram: Any) -> np.ndarray:
    """Normalize any emulator RAM buffer to a 1D uint8 array indexed by WRAM offset."""
    arr = np.frombuffer(ram, dtype=np.uint8) if isinstance(ram, (bytes, bytearray, memoryview)) else np.asarray(ram, dtype=np.uint8).ravel()
    if len(arr) >= WRAM_SIZE:
        return arr[-WRAM_SIZE:]
    return arr


def get_wram(env: Any) -> np.ndarray:
    """Extract normalized WRAM from either ``fastcore`` or ``stable-retro`` env."""
    if hasattr(env, "wram"):
        return normalize_wram(env.wram)
    return normalize_wram(env.get_ram())


def u8(wram: np.ndarray, addr: int) -> int:
    return int(wram[addr]) if addr < len(wram) else 0


def u16(wram: np.ndarray, addr: int) -> int:
    if addr + 1 >= len(wram):
        return 0
    return int(wram[addr]) | (int(wram[addr + 1]) << 8)


def s16(wram: np.ndarray, addr: int) -> int:
    val = u16(wram, addr)
    return val - 0x10000 if val >= 0x8000 else val


def read_score(wram: Any) -> int:
    """Decode the 7-digit SNES HUD tilemap score stored at ``$1860..$186D``."""
    w = normalize_wram(wram)
    total = 0
    for i in range(SCORE_DIGITS):
        tile = u16(w, ADDR_SCORE + 2 * i)
        digit = tile - SCORE_TILE_ZERO
        if 0 <= digit <= 9:
            total = total * 10 + digit
        else:
            total *= 10
    return total


@dataclass(frozen=True)
class Entity:
    """One active slot from the 20-slot SoA entity pool."""

    slot: int
    x: int
    y: int
    z: int
    hp: int
    bank: int
    pc: int
    cam_index: int  # 0..7 if owned by a Security Camera, else -1
    sprite_id: int
    flags: int = 0xA800
    shadow_y: int = 0

    @property
    def ground_y(self) -> int:
        return self.shadow_y if self.shadow_y > 0 else self.y

    @property
    def handler(self) -> tuple[int, int]:
        return (self.bank, self.pc)

    @property
    def is_phantom_tank(self) -> bool:
        return self.handler == HDL_TANK_GUARD and self.flags == 0

    @property
    def is_camera_defender(self) -> bool:
        return (
            self.cam_index >= 0
            and self.hp > 0
            and self.handler not in NON_HOSTILE_HANDLERS
            and not self.is_phantom_tank
        )

    @property
    def is_hostile(self) -> bool:
        return (
            self.handler not in NON_HOSTILE_HANDLERS
            and not self.is_phantom_tank
            and self.x > 0
            and self.y > 0
        )


@dataclass(frozen=True)
class ToysSnapshot:
    """Decoded gameplay snapshot for reactive policies and telemetry."""

    x: int
    y: int
    scroll_x: int
    scroll_y: int
    lives: int
    power: int
    selected_toy: int
    paused: bool
    cams_total: int
    cams_destroyed: int
    cam_status: tuple[int, ...]
    cam_defenders: tuple[int, ...]
    game_tick: int

    @property
    def total_defenders_left(self) -> int:
        return sum(self.cam_defenders)

    @property
    def in_gameplay(self) -> bool:
        return (
            self.lives > 0
            and self.cams_total > 0
            and not self.paused
            and self.x > 0
            and self.y > 0
        )


def scan_entities(wram: np.ndarray) -> list[Entity]:
    """Return all currently active entities from the 20-slot SoA pool."""
    w = normalize_wram(wram)
    if len(w) <= ADDR_ENT_HP + 2 * ENTITY_SLOTS:
        return []
    out: list[Entity] = []
    for slot in range(ENTITY_SLOTS):
        off = 2 * slot
        bank = u16(w, ADDR_ENT_HANDLER_BANK + off)
        if bank == INACTIVE_HANDLER_BANK or bank == 0:
            continue
        pc = u16(w, ADDR_ENT_HANDLER_PC + off)
        cam_raw = s16(w, ADDR_ENT_CAM_OWNER + off)
        cam_idx = (cam_raw // 2) if cam_raw >= 0 else -1
        sh_off = u16(w, ADDR_ENT_SHADOW_SLOT + off)
        sh_y = 0
        if 2 <= sh_off < 2 * ENTITY_SLOTS and (sh_off & 1) == 0:
            sh_bank = u16(w, ADDR_ENT_HANDLER_BANK + sh_off)
            sh_pc = u16(w, ADDR_ENT_HANDLER_PC + sh_off)
            if (sh_bank, sh_pc) in (HDL_POGO_SHADOW, HDL_HELI_SHADOW):
                sh_y = u16(w, ADDR_ENT_Y + sh_off)
        out.append(
            Entity(
                slot=slot,
                x=u16(w, ADDR_ENT_X + off),
                y=u16(w, ADDR_ENT_Y + off),
                z=u16(w, ADDR_ENT_Z + off),
                hp=u16(w, ADDR_ENT_HP + off),
                bank=bank,
                pc=pc,
                cam_index=cam_idx,
                sprite_id=u16(w, ADDR_ENT_SPRITE + off),
                flags=u16(w, ADDR_ENT_FLAGS + off),
                shadow_y=sh_y,
            )
        )
    return out


def read_snapshot(ram: Any) -> ToysSnapshot:
    """Parse normalized WRAM into a :class:`ToysSnapshot`."""
    w = normalize_wram(ram)
    cams_total = min(u16(w, ADDR_CAMS_TOTAL), 8)
    cam_status = tuple(u16(w, ADDR_CAM_STATUS + 2 * k) for k in range(cams_total))
    cam_defenders = tuple(u16(w, ADDR_CAM_DEF_LIVE + 2 * k) for k in range(cams_total))
    return ToysSnapshot(
        x=u16(w, ADDR_PLAYER_X),
        y=u16(w, ADDR_PLAYER_Y),
        scroll_x=u16(w, ADDR_SCROLL_X),
        scroll_y=u16(w, ADDR_SCROLL_Y),
        lives=u16(w, ADDR_LIVES),
        power=u16(w, ADDR_POWER),
        selected_toy=u16(w, ADDR_SELECTED_TOY_OFF) // 2,
        paused=u16(w, ADDR_PAUSE_FLAG) != 0,
        cams_total=cams_total,
        cams_destroyed=u16(w, ADDR_CAMS_DESTROYED),
        cam_status=cam_status,
        cam_defenders=cam_defenders,
        game_tick=u16(w, ADDR_GAME_TICK),
    )


@dataclass(frozen=True)
class MinigameSnapshot:
    """Decoded Security Camera water-spray confrontation snapshot."""

    active: bool
    scroll_x: int
    scroll_y: int
    crosshair_x: int
    crosshair_y: int
    camera_hp: int
    camera_alive: int
    water: int
    eye_left_closed: bool
    eye_right_closed: bool
    shutter: int


def read_minigame_snapshot(ram: Any) -> MinigameSnapshot:
    """Parse normalized WRAM into a :class:`MinigameSnapshot`."""
    w = normalize_wram(ram)
    cslot = u16(w, ADDR_MG_CROSSHAIR_SLOT) // 2
    active = False
    cx, cy = 0, 0
    if 0 <= cslot < ENTITY_SLOTS:
        off = 2 * cslot
        bank = u16(w, ADDR_ENT_HANDLER_BANK + off)
        pc = u16(w, ADDR_ENT_HANDLER_PC + off)
        if (bank, pc) == HDL_MG_CROSSHAIR:
            active = True
            cx = u16(w, ADDR_ENT_X + off)
            cy = u16(w, ADDR_ENT_Y + off)
    return MinigameSnapshot(
        active=active,
        scroll_x=u16(w, ADDR_SCROLL_X),
        scroll_y=u16(w, ADDR_SCROLL_Y),
        crosshair_x=cx,
        crosshair_y=cy,
        camera_hp=u16(w, ADDR_MG_CAMERA_HP),
        camera_alive=u16(w, ADDR_MG_CAMERA_ALIVE),
        water=u16(w, ADDR_MG_WATER),
        eye_left_closed=u16(w, ADDR_MG_EYE_LEFT) != 0,
        eye_right_closed=u16(w, ADDR_MG_EYE_RIGHT) != 0,
        shutter=u16(w, ADDR_MG_SHUTTER),
    )


def read_inventory(ram: Any) -> dict[int, int]:
    """Return unlocked toy slots and their ammo counts (excluding locked -1 slots)."""
    w = normalize_wram(ram)
    inv: dict[int, int] = {}
    for slot in range(len(TOY_NAMES)):
        val = s16(w, ADDR_TOY_INVENTORY + 2 * slot)
        if val >= 0:
            inv[slot] = val
    return inv


def parse_game_state(ram: Any, *, frame: int = 0, obs_mean: float | None = None) -> GameState:
    """Shared ``retro_harness.boot_probe`` state parser."""
    snap = read_snapshot(ram)
    bright_ok = True if obs_mean is None else obs_mean > 50.0
    if snap.in_gameplay and bright_ok:
        mode = GameMode.PLAYING
    elif snap.paused:
        mode = GameMode.MENU
    else:
        mode = GameMode.TITLE
    return GameState(
        mode=mode,
        frame=frame,
        player_x=snap.x,
        player_y=snap.y,
        health=snap.power,
        lives=snap.lives,
        extras={
            "cams_total": snap.cams_total,
            "cams_destroyed": snap.cams_destroyed,
            "defenders_left": snap.total_defenders_left,
            "selected_toy": snap.selected_toy,
            "paused": int(snap.paused),
        },
    )


def load_rom_bytes(rom_path: str | Path) -> bytes:
    """Load SNES ROM bytes with any 512-byte SMC copier header stripped."""
    raw = Path(rom_path).read_bytes()
    return raw[512:] if len(raw) % 1024 == 512 else raw


def _lorom_offset(bank: int, addr: int) -> int:
    return ((bank & 0x7F) * 0x8000) + (addr - 0x8000)


def extract_solid_grid_16(wram: Any, rom_bytes: bytes) -> np.ndarray:
    """Build the 16x16-px solid grid (0=walkable, 1=solid) matching engine ``$82:9F4E``.

    Reads the live screen-template pointer (``$0048..$004A``), dimensions (``$0A39/$0A3B``),
    WRAM tilemap screens (``$7E:2000+``), solid threshold (``$1905``), world bounds
    (``$191B..$1921``), and carousel footprints (``tid >= 0x260``; excludes translucent
    glass overlay tile ``0x256``). Accounts for Leslie's feet collision offset (+14 px Y).
    """
    w = normalize_wram(wram)
    map_w = u8(w, ADDR_MAP_W_SCREENS)
    map_h = u8(w, ADDR_MAP_H_SCREENS)
    if map_w == 0 or map_h == 0:
        return np.zeros((1, 1), dtype=np.uint8)

    dc4 = u8(w, ADDR_LAYER_IDX)
    base_scr = u8(w, ADDR_SCREEN_BASE_TBL + dc4)
    solid_thresh = u16(w, ADDR_SOLID_THRESH)
    hi_thresh = max(0x260, u16(w, 0x1907))
    min_x, max_x = u16(w, ADDR_WORLD_MIN_X), u16(w, ADDR_WORLD_MAX_X)
    min_y, max_y = u16(w, ADDR_WORLD_MIN_Y), u16(w, ADDR_WORLD_MAX_Y)
    dp48_addr = u16(w, ADDR_MAP_PTR_LO)
    dp48_bank = u8(w, ADDR_MAP_PTR_BANK)
    rom_off = _lorom_offset(dp48_bank, dp48_addr)
    scr_grid = np.frombuffer(
        rom_bytes[rom_off : rom_off + map_w * map_h], dtype=np.uint8
    ).reshape(map_h, map_w)

    h8, w8 = map_h * 32, map_w * 32
    solid8 = np.zeros((h8, w8), dtype=np.bool_)
    for sy in range(map_h):
        for sx in range(map_w):
            blk = int(scr_grid[sy, sx]) + base_scr
            off = blk * 0x800
            if off + 0x800 <= len(w):
                words = np.frombuffer(w[off : off + 0x800], dtype="<u2").reshape(32, 32) & 0x03FF
                solid = ((words > 0) & (words < solid_thresh)) | (words >= hi_thresh)
                solid8[sy * 32 : (sy + 1) * 32, sx * 32 : (sx + 1) * 32] = solid

    for ty in range(h8):
        if ty * 8 + 4 < min_y or ty * 8 + 4 > max_y:
            solid8[ty, :] = True
    for tx in range(w8):
        if tx * 8 + 4 < min_x or tx * 8 + 4 > max_x:
            solid8[:, tx] = True

    # Leslie's collision probe checks y + 14; shift walls up by 16 px so paths clear lips.
    shifted = solid8.copy()
    shifted[:-2, :] |= solid8[2:, :]
    solid16 = shifted.reshape(h8 // 2, 2, w8 // 2, 2).any(axis=(1, 3))
    dilated = solid16.copy()
    dilated[:, 1:] |= solid16[:, :-1]
    dilated[:, :-1] |= solid16[:, 1:]
    return dilated.astype(np.uint8)


def is_walkable_px(solid_grid_16: np.ndarray, x: float, y: float) -> bool:
    """Return True if world pixel ``(x, y)`` is inside bounds and walkable on the 16x16 grid."""
    ty, tx = int(y) // 16, int(x) // 16
    h, w = solid_grid_16.shape
    return 0 <= ty < h and 0 <= tx < w and int(solid_grid_16[ty, tx]) == 0


def has_line_of_sight(
    solid_grid_16: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
) -> bool:
    """Return True if the interior of ``(x0, y0) -> (x1, y1)`` crosses no solid 16x16 cells.

    Skips the final ~16 px near each endpoint so entities hugging a dilated wall edge
    remain visible within the same room while multi-tile glass walls still block LOS.
    """
    dist = max(abs(x1 - x0), abs(y1 - y0))
    if dist < 24.0:
        return True
    steps = max(2, int(dist // 12))
    h, w = solid_grid_16.shape
    for i in range(1, steps):
        t = i / steps
        if t * dist < 16.0 or (1.0 - t) * dist < 20.0:
            continue
        tx = int(x0 + (x1 - x0) * t) // 16
        ty = int(y0 + (y1 - y0) * t) // 16
        if not (0 <= ty < h and 0 <= tx < w) or int(solid_grid_16[ty, tx]) != 0:
            return False
    return True


def build_camera_hazard_grid_16(
    shape: tuple[int, int],
    cam_positions: tuple[tuple[int, int], ...] = LEVEL1_CAMERA_POSITIONS,
    cam_status: tuple[int, ...] = (),
    *,
    diamond_radius: int = 190,
    include_tank_fire_zone: bool = False,
    full_diamond_indices: tuple[int, ...] = (),
) -> np.ndarray:
    """Build a 16x16 hazard mask covering electrified Security Camera floor zones.

    Top-wall cameras (pole at ``(cx, cy - 68)``) project a downward isometric triangle;
    bottom-wall cameras mirror upward; freestanding mid-room cameras (listed in
    ``full_diamond_indices``) project a full 4-sided diamond centered on ``(cx, cy)``.
    Active while ``cam_status[k] < 2``. Peanuts fly over hazards, so keep separate from walls.
    """
    h, w = shape
    haz = np.zeros((h, w), dtype=np.uint8)
    ys = np.arange(h) * 16 + 8
    xs = np.arange(w) * 16 + 8
    grid_x, grid_y = np.meshgrid(xs, ys)
    for k, (cx, cy) in enumerate(cam_positions):
        stat = cam_status[k] if k < len(cam_status) else 0
        if stat >= 2:
            continue
        if k in full_diamond_indices:
            mask = (np.abs(grid_x - cx) + np.abs(grid_y - cy) * 1.45) <= diamond_radius
            haz[mask] = 1
            continue
        if cy < 768:
            pole_y = cy - 68
            in_bay = (grid_y >= pole_y - 16) & (grid_y < cy + 72)
            dy_term = np.maximum(0, grid_y - pole_y)
            if include_tank_fire_zone and stat == 0:
                haz[(np.abs(grid_x - cx) <= 195) & (grid_y < cy + 128)] = 1
                # Center tank (cx, 148) fires straight down up to 120px (y <= 284)
                haz[(np.abs(grid_x - cx) <= 48) & (grid_y < cy + 172)] = 1
        else:
            pole_y = cy + 84  # Bottom-wall poles sit at y=1468 (cy=1384 -> +84)
            in_bay = (grid_y <= pole_y + 16) & (grid_y > cy - 72)
            dy_term = np.maximum(0, pole_y - grid_y)
            if include_tank_fire_zone and stat == 0:
                haz[(np.abs(grid_x - cx) <= 195) & (grid_y > cy - 128)] = 1
                # Center tank (cx, 1412) fires straight up up to 120px (y >= 1276)
                haz[(np.abs(grid_x - cx) <= 48) & (grid_y > cy - 144)] = 1
        mask = in_bay & ((np.abs(grid_x - cx) + dy_term) <= diamond_radius)
        haz[mask] = 1
    return haz


def mask_boxes_16(
    shape: tuple[int, int],
    boxes: tuple[tuple[int, int, int, int], ...],
    *,
    pad: int = 12,
) -> np.ndarray:
    """Build a 16x16 obstacle mask covering world-pixel bounding boxes ``(x0, y0, x1, y1)``."""
    h, w = shape
    mask = np.zeros((h, w), dtype=np.uint8)
    for x0, y0, x1, y1 in boxes:
        tx0 = max(0, (x0 - pad) // 16)
        tx1 = min(w - 1, (x1 + pad) // 16)
        ty0 = max(0, (y0 - pad) // 16)
        ty1 = min(h - 1, (y1 + pad) // 16)
        mask[ty0 : ty1 + 1, tx0 : tx1 + 1] = 1
    return mask


def plan_path(
    solid_grid_16: np.ndarray,
    start_xy: tuple[int, int],
    goal_xy: tuple[int, int],
) -> GuidePolyline | None:
    """Compute a line-of-sight simplified world-space A* guide on the 16x16 grid."""
    return extract_guide_from_grid(
        solid_grid_16,
        start=(int(start_xy[0]) // 16, int(start_xy[1]) // 16),
        goal=(int(goal_xy[0]) // 16, int(goal_xy[1]) // 16),
        tile_w=16.0,
        tile_h=16.0,
        diagonals=True,
        colinear_only=False,
    )
