"""Read-only ALTTPR v31 WRAM/SRAM inventory, check-bit, and perception layer.

Wraps ``alttp.ram`` constants without forking ``snes/alttp/`` and reads both
128 KiB direct WRAM buffers (``$7E0000-$7FFFFF`` from ``FastEnv.wram`` /
``read_wram``) and 144 KiB ``stable-retro`` ``env.get_ram()`` buffers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from alttp import ram as base_ram

_DATA_DIR = Path(__file__).resolve().parent / "data"

# Core WRAM offsets ($7E:0000..$7E:FFFF)
ADDR_GAME_MODE = base_ram.MODULE
ADDR_SUBMODULE = base_ram.SUBMODULE
ADDR_INDOORS = base_ram.INDOORS
ADDR_LINK_Y = base_ram.LINK_Y
ADDR_LINK_X = base_ram.LINK_X
ADDR_SCREEN_ID = base_ram.SCREEN_ID
ADDR_ROOM_ID = base_ram.ROOM_ID
ADDR_LIVE_ROOM_BITS = 0x0402
ADDR_DUNGEON_ID = base_ram.DUNGEON_ID
ADDR_DARK_WORLD = base_ram.DARK_WORLD_FLAG

# Save-block / ALTTPR v31 SRAM offsets ($7E:F000..$7E:F4FF)
ADDR_SAVE_ROOM_FLAGS = base_ram.SAVE_DUNG_INFO  # $F000..$F27F (0x140 u16 words)
ADDR_SAVE_OW_FLAGS = base_ram.SAVE_OW_EVENT_INFO  # $F280..$F30F (0x80+ bytes)
ADDR_BOW = 0xF340
ADDR_BOOMERANG = 0xF341
ADDR_HOOKSHOT = 0xF342
ADDR_BOMBS = 0xF343
ADDR_POWDER = 0xF344
ADDR_FIRE_ROD = 0xF345
ADDR_ICE_ROD = 0xF346
ADDR_BOMBOS = 0xF347
ADDR_ETHER = 0xF348
ADDR_QUAKE = 0xF349
ADDR_LAMP = 0xF34A
ADDR_HAMMER = 0xF34B
ADDR_FLUTE = 0xF34C
ADDR_NET = 0xF34D
ADDR_BOOK = 0xF34E
ADDR_SOMARIA = 0xF350
ADDR_BYRNA = 0xF351
ADDR_CAPE = 0xF352
ADDR_MIRROR = 0xF353
ADDR_GLOVES = 0xF354
ADDR_BOOTS = 0xF355
ADDR_FLIPPERS = 0xF356
ADDR_MOON_PEARL = 0xF357
ADDR_SWORD = 0xF359
ADDR_SHIELD = 0xF35A
ADDR_ARMOR = 0xF35B
ADDR_BOTTLE_1 = 0xF35C
ADDR_RUPEES_ACTUAL = 0xF360
ADDR_RUPEES_DISPLAY = 0xF362
ADDR_COMPASSES = 0xF364
ADDR_BIG_KEYS = 0xF366
ADDR_MAPS = 0xF368
ADDR_HEART_PIECES = 0xF36B
ADDR_MAX_HP = 0xF36C
ADDR_HP = 0xF36D
ADDR_MAGIC = 0xF36E
ADDR_CUR_KEYS = 0xF36F
ADDR_PENDANTS = 0xF374
ADDR_ARROWS = 0xF377
ADDR_CRYSTALS = 0xF37A
ADDR_DUNGEON_KEYS_BASE = 0xF37C  # ALTTPR v31: 14 per-dungeon small key bytes
ADDR_SPLIT_ITEMS = 0xF38C  # ALTTPR v31: boomerangs/mushroom/powder/shovel/flute
ADDR_SPLIT_BOW = 0xF38E  # ALTTPR v31: 0x80=bow, 0x40=silver arrows
ADDR_PROGRESS = 0xF3C5  # >= 3 after Agahnim 1
ADDR_PROGRESS_FLAGS = 0xF3C6
ADDR_NPC_FLAGS_LEGACY = 0xF3C9
ADDR_ALTTPR_NPC_1 = 0xF410
ADDR_ALTTPR_NPC_2 = 0xF411

DUNGEON_KEY_NAMES: tuple[str, ...] = (
    "sewers",
    "hyrule_castle",
    "eastern",
    "desert",
    "castle_tower",
    "swamp",
    "pod",
    "mire",
    "skull_woods",
    "ice",
    "hera",
    "thieves",
    "turtle_rock",
    "ganons_tower",
)

BIG_KEY_MASKS: dict[str, int] = {
    "sewers": 0x8000,
    "hyrule_castle": 0x4000,
    "eastern": 0x2000,
    "desert": 0x1000,
    "castle_tower": 0x0800,
    "swamp": 0x0400,
    "pod": 0x0200,
    "mire": 0x0100,
    "skull_woods": 0x0080,
    "ice": 0x0040,
    "hera": 0x0020,
    "thieves": 0x0010,
    "turtle_rock": 0x0008,
    "ganons_tower": 0x0004,
}

PENDANT_COURAGE = 0x04
PENDANT_POWER = 0x02
PENDANT_WISDOM = 0x01
ALL_PENDANTS_MASK = 0x07

GAME_MODE_TRIFORCE = 0x19
GAME_MODE_CREDITS = 0x1A


def _wram_idx(buf: bytes | bytearray | memoryview | Any, offset: int) -> int:
    """Resolve a ``$7E:XXXX`` offset for direct 128 KiB WRAM and retro ``get_ram()`` buffers.

    In ``stable-retro``, ``get_ram()`` places the 8 KiB low-WRAM mirror at
    ``0..0x1FFF`` and the full 128 KiB WRAM bank (``$7E0000-$7FFFFF``) at the
    tail ``(len(buf) - 0x20000)..len(buf)`` — giving ``0x4000 + off`` for
    vanilla 8 KiB SRAM (144 KiB total) and ``0xA000 + off`` for ALTTPR v31
    32 KiB SRAM (168 KiB total).
    """
    off = int(offset)
    n = len(buf)
    if n > 0x20000 and off >= 0x2000:
        return (n - 0x20000) + off
    return off


def _u8(buf: Any, offset: int) -> int:
    idx = _wram_idx(buf, offset)
    if idx < 0 or idx >= len(buf):
        return 0
    return int(buf[idx]) & 0xFF


def _u16(buf: Any, offset: int) -> int:
    idx = _wram_idx(buf, offset)
    if idx < 0 or idx + 1 >= len(buf):
        return 0
    return (int(buf[idx]) & 0xFF) | ((int(buf[idx + 1]) & 0xFF) << 8)


def _normalize_cap(name: str) -> str:
    return name.strip().lower().replace("'", "").replace("-", "_").replace(" ", "_")


@dataclass(frozen=True)
class AlttpRandoInventory:
    """Snapshot of all ALTTPR v31 progression, resource, and dungeon items."""

    sword: int = 0
    shield: int = 0
    armor: int = 0
    bow: bool = False
    silver_arrows: bool = False
    boomerang: int = 0  # bit 1 = blue, bit 2 = red
    hookshot: bool = False
    bombs: int = 0
    mushroom: bool = False
    powder: bool = False
    fire_rod: bool = False
    ice_rod: bool = False
    bombos: bool = False
    ether: bool = False
    quake: bool = False
    lamp: bool = False
    hammer: bool = False
    shovel: bool = False
    flute: int = 0  # 0=none, 1=inactive, 2=active
    net: bool = False
    book: bool = False
    bottles: int = 0
    somaria: bool = False
    byrna: bool = False
    cape: bool = False
    mirror: bool = False
    boots: bool = False
    gloves: int = 0  # 0=none, 1=power glove, 2=titan's mitt
    flippers: bool = False
    moon_pearl: bool = False
    pendants: int = 0
    crystals: int = 0
    hp: int = 24
    max_hp: int = 24
    magic: int = 0
    rupees: int = 0
    arrows: int = 0
    dungeon_keys: dict[str, int] = field(default_factory=dict)
    big_keys: int = 0
    maps: int = 0
    compasses: int = 0
    agahnim_1: bool = False

    @property
    def crystal_count(self) -> int:
        return int(self.crystals & 0x7F).bit_count()

    @property
    def pendant_count(self) -> int:
        return int(self.pendants & ALL_PENDANTS_MASK).bit_count()

    def has_big_key(self, dungeon: str) -> bool:
        mask = BIG_KEY_MASKS.get(_normalize_cap(dungeon), 0)
        return bool(mask and (self.big_keys & mask))

    def has(self, name: str) -> bool:
        """Evaluate canonical capability or ALTTPR item name against inventory."""
        key = _normalize_cap(name)
        if not key:
            return True
        if key in ("sword", "fighter_sword", "progressive_sword"):
            return self.sword >= 1
        if key == "master_sword":
            return self.sword >= 2
        if key == "tempered_sword":
            return self.sword >= 3
        if key == "gold_sword":
            return self.sword >= 4
        if key in ("shield", "blue_shield", "progressive_shield"):
            return self.shield >= 1
        if key in ("red_shield", "fire_shield"):
            return self.shield >= 2
        if key == "mirror_shield":
            return self.shield >= 3
        if key in ("blue_mail", "armor"):
            return self.armor >= 1
        if key == "red_mail":
            return self.armor >= 2
        if key == "bow":
            return self.bow
        if key in ("silver_arrows", "silvers", "silver_bow"):
            return self.silver_arrows
        if key == "boomerang":
            return self.boomerang != 0
        if key == "blue_boomerang":
            return bool(self.boomerang & 1)
        if key == "red_boomerang":
            return bool(self.boomerang & 2)
        if key == "hookshot":
            return self.hookshot
        if key in ("bombs", "bomb"):
            return self.bombs > 0
        if key == "mushroom":
            return self.mushroom
        if key in ("powder", "magic_powder"):
            return self.powder
        if key == "fire_rod":
            return self.fire_rod
        if key == "ice_rod":
            return self.ice_rod
        if key == "bombos":
            return self.bombos
        if key == "ether":
            return self.ether
        if key == "quake":
            return self.quake
        if key == "lamp":
            return self.lamp
        if key in ("fire_source", "torch_light"):
            return self.lamp or self.fire_rod
        if key in ("hammer", "magic_hammer"):
            return self.hammer
        if key == "shovel":
            return self.shovel
        if key in ("flute", "ocarina"):
            return self.flute > 0
        if key in ("net", "bug_net", "bug_catching_net"):
            return self.net
        if key in ("book", "book_of_mudora"):
            return self.book
        if key in ("bottle", "bottles"):
            return self.bottles > 0
        if key in ("somaria", "cane_of_somaria"):
            return self.somaria
        if key in ("byrna", "cane_of_byrna"):
            return self.byrna
        if key in ("cape", "magic_cape"):
            return self.cape
        if key in ("mirror", "magic_mirror"):
            return self.mirror
        if key in ("boots", "pegasus_boots"):
            return self.boots
        if key in ("gloves", "glove", "power_glove", "progressive_glove"):
            return self.gloves >= 1
        if key in ("titans_mitt", "titans_mitts", "mitts"):
            return self.gloves >= 2
        if key in ("flippers", "zoras_flippers"):
            return self.flippers
        if key in ("moon_pearl", "pearl"):
            return self.moon_pearl
        if key in ("pendant_courage", "green_pendant"):
            return bool(self.pendants & PENDANT_COURAGE)
        if key in ("pendant_power", "blue_pendant"):
            return bool(self.pendants & PENDANT_POWER)
        if key in ("pendant_wisdom", "red_pendant"):
            return bool(self.pendants & PENDANT_WISDOM)
        if key == "all_pendants":
            return (self.pendants & ALL_PENDANTS_MASK) == ALL_PENDANTS_MASK
        if key == "agahnim_1":
            return self.agahnim_1
        if key.startswith("crystals_"):
            try:
                need = int(key.split("_", 1)[1])
                return self.crystal_count >= need
            except ValueError:
                return False
        if key.startswith("big_key_"):
            return self.has_big_key(key[len("big_key_") :])
        return False

    def owned_items(self) -> frozenset[str]:
        """Compact set of canonical owned progression tokens for diffs & logs."""
        out: set[str] = set()
        if self.sword >= 1:
            out.add(f"sword_{self.sword}")
        if self.shield >= 1:
            out.add(f"shield_{self.shield}")
        if self.armor >= 1:
            out.add(f"armor_{self.armor}")
        if self.gloves >= 1:
            out.add("titans_mitt" if self.gloves >= 2 else "power_glove")
        for flag_name in (
            "bow",
            "silver_arrows",
            "hookshot",
            "mushroom",
            "powder",
            "fire_rod",
            "ice_rod",
            "bombos",
            "ether",
            "quake",
            "lamp",
            "hammer",
            "shovel",
            "net",
            "book",
            "somaria",
            "byrna",
            "cape",
            "mirror",
            "boots",
            "flippers",
            "moon_pearl",
            "agahnim_1",
        ):
            if getattr(self, flag_name):
                out.add(flag_name)
        if self.boomerang & 1:
            out.add("blue_boomerang")
        if self.boomerang & 2:
            out.add("red_boomerang")
        if self.flute > 0:
            out.add("flute")
        if self.bottles > 0:
            out.add(f"bottles_{self.bottles}")
        if self.bombs > 0:
            out.add("bombs")
        return frozenset(out)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sword": self.sword,
            "shield": self.shield,
            "armor": self.armor,
            "bow": self.bow,
            "silver_arrows": self.silver_arrows,
            "boomerang": self.boomerang,
            "hookshot": self.hookshot,
            "bombs": self.bombs,
            "mushroom": self.mushroom,
            "powder": self.powder,
            "fire_rod": self.fire_rod,
            "ice_rod": self.ice_rod,
            "bombos": self.bombos,
            "ether": self.ether,
            "quake": self.quake,
            "lamp": self.lamp,
            "hammer": self.hammer,
            "shovel": self.shovel,
            "flute": self.flute,
            "net": self.net,
            "book": self.book,
            "bottles": self.bottles,
            "somaria": self.somaria,
            "byrna": self.byrna,
            "cape": self.cape,
            "mirror": self.mirror,
            "boots": self.boots,
            "gloves": self.gloves,
            "flippers": self.flippers,
            "moon_pearl": self.moon_pearl,
            "pendants": self.pendants,
            "crystals": self.crystals,
            "hp": self.hp,
            "max_hp": self.max_hp,
            "magic": self.magic,
            "rupees": self.rupees,
            "arrows": self.arrows,
            "dungeon_keys": dict(self.dungeon_keys),
            "big_keys": self.big_keys,
            "maps": self.maps,
            "compasses": self.compasses,
            "agahnim_1": self.agahnim_1,
        }


@dataclass(frozen=True)
class WorldPerception:
    """Live perception snapshot of Link's position, inventory, checks, and region."""

    frame: int
    game_mode: int
    submodule: int
    indoors: bool
    dark_world: bool
    room_id: int
    screen_id: int
    dungeon_id: int
    link_x: int
    link_y: int
    hp: int
    max_hp: int
    inventory: AlttpRandoInventory
    collected_checks: frozenset[str]
    current_region: str

    @property
    def has_control(self) -> bool:
        return self.game_mode in (0x07, 0x09) and self.submodule == 0x00

    @property
    def is_text_mode(self) -> bool:
        return self.game_mode == 0x0E

    @property
    def triforce_reached(self) -> bool:
        return self.game_mode == GAME_MODE_TRIFORCE

    @property
    def credits_reached(self) -> bool:
        return self.game_mode == GAME_MODE_CREDITS

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame": self.frame,
            "game_mode": self.game_mode,
            "submodule": self.submodule,
            "indoors": self.indoors,
            "dark_world": self.dark_world,
            "room_id": self.room_id,
            "screen_id": self.screen_id,
            "dungeon_id": self.dungeon_id,
            "link_x": self.link_x,
            "link_y": self.link_y,
            "hp": self.hp,
            "max_hp": self.max_hp,
            "current_region": self.current_region,
            "collected_checks": sorted(self.collected_checks),
            "inventory": self.inventory.to_dict(),
        }


@lru_cache(maxsize=1)
def _default_locations_raw() -> tuple[dict[str, Any], ...]:
    payload = json.loads((_DATA_DIR / "locations.json").read_text(encoding="utf-8"))
    return tuple(payload.get("locations", ()))


@lru_cache(maxsize=1)
def _region_lookup_tables() -> tuple[dict[int, str], dict[int, str]]:
    payload = json.loads((_DATA_DIR / "regions.json").read_text(encoding="utf-8"))
    room_to_region: dict[int, str] = {}
    screen_to_region: dict[int, str] = {}
    for reg in payload.get("regions", ()):
        rid = str(reg["id"])
        for room in reg.get("rooms", ()):
            room_to_region.setdefault(int(room), rid)
        for screen in reg.get("screens", ()):
            screen_to_region.setdefault(int(screen), rid)
    return room_to_region, screen_to_region


def read_inventory(wram: bytes | bytearray | memoryview | Any) -> AlttpRandoInventory:
    """Parse ALTTPR v31 progression & resource inventory from read-only WRAM."""
    raw_bow = _u8(wram, ADDR_BOW)
    split_bow = _u8(wram, ADDR_SPLIT_BOW)
    bow = bool((split_bow & 0x80) or raw_bow >= 1)
    silver_arrows = bool((split_bow & 0x40) or raw_bow >= 3)

    split_items = _u8(wram, ADDR_SPLIT_ITEMS)
    raw_boom = _u8(wram, ADDR_BOOMERANG)
    blue_boom = bool((split_items & 0x80) or raw_boom == 1)
    red_boom = bool((split_items & 0x40) or raw_boom == 2)
    boomerang = (1 if blue_boom else 0) | (2 if red_boom else 0)

    raw_powder = _u8(wram, ADDR_POWDER)
    mushroom = bool((split_items & 0x20) or raw_powder == 1)
    powder = bool((split_items & 0x10) or raw_powder == 2)

    raw_flute = _u8(wram, ADDR_FLUTE)
    shovel = bool((split_items & 0x04) or raw_flute == 1)
    if (split_items & 0x01) or raw_flute >= 3:
        flute = 2
    elif (split_items & 0x02) or raw_flute == 2:
        flute = 1
    else:
        flute = 0

    raw_sword = _u8(wram, ADDR_SWORD)
    sword = 0 if raw_sword == 0xFF else raw_sword

    bottles = sum(1 for i in range(4) if _u8(wram, ADDR_BOTTLE_1 + i) >= 2)
    rupees_actual = _u16(wram, ADDR_RUPEES_ACTUAL)
    rupees_disp = _u16(wram, ADDR_RUPEES_DISPLAY)
    rupees = rupees_actual if rupees_actual else rupees_disp

    dungeon_keys = {
        name: _u8(wram, ADDR_DUNGEON_KEYS_BASE + idx)
        for idx, name in enumerate(DUNGEON_KEY_NAMES)
    }
    agahnim_1 = _u8(wram, ADDR_PROGRESS) >= 3

    return AlttpRandoInventory(
        sword=sword,
        shield=_u8(wram, ADDR_SHIELD),
        armor=_u8(wram, ADDR_ARMOR),
        bow=bow,
        silver_arrows=silver_arrows,
        boomerang=boomerang,
        hookshot=bool(_u8(wram, ADDR_HOOKSHOT)),
        bombs=_u8(wram, ADDR_BOMBS),
        mushroom=mushroom,
        powder=powder,
        fire_rod=bool(_u8(wram, ADDR_FIRE_ROD)),
        ice_rod=bool(_u8(wram, ADDR_ICE_ROD)),
        bombos=bool(_u8(wram, ADDR_BOMBOS)),
        ether=bool(_u8(wram, ADDR_ETHER)),
        quake=bool(_u8(wram, ADDR_QUAKE)),
        lamp=bool(_u8(wram, ADDR_LAMP)),
        hammer=bool(_u8(wram, ADDR_HAMMER)),
        shovel=shovel,
        flute=flute,
        net=bool(_u8(wram, ADDR_NET)),
        book=bool(_u8(wram, ADDR_BOOK)),
        bottles=bottles,
        somaria=bool(_u8(wram, ADDR_SOMARIA)),
        byrna=bool(_u8(wram, ADDR_BYRNA)),
        cape=bool(_u8(wram, ADDR_CAPE)),
        mirror=bool(_u8(wram, ADDR_MIRROR)),
        boots=bool(_u8(wram, ADDR_BOOTS)),
        gloves=_u8(wram, ADDR_GLOVES),
        flippers=bool(_u8(wram, ADDR_FLIPPERS)),
        moon_pearl=bool(_u8(wram, ADDR_MOON_PEARL)),
        pendants=_u8(wram, ADDR_PENDANTS),
        crystals=_u8(wram, ADDR_CRYSTALS),
        hp=_u8(wram, ADDR_HP),
        max_hp=_u8(wram, ADDR_MAX_HP),
        magic=_u8(wram, ADDR_MAGIC),
        rupees=rupees,
        arrows=_u8(wram, ADDR_ARROWS),
        dungeon_keys=dungeon_keys,
        big_keys=_u16(wram, ADDR_BIG_KEYS),
        maps=_u16(wram, ADDR_MAPS),
        compasses=_u16(wram, ADDR_COMPASSES),
        agahnim_1=agahnim_1,
    )


def _check_is_collected(
    wram: Any,
    check: Mapping[str, Any],
    *,
    indoors: bool,
    current_room: int,
    live_room_bits: int,
) -> bool:
    kind = check.get("kind")
    if kind == "room_bit":
        room = int(check["room"])
        mask = int(check["mask"])
        saved_word = _u16(wram, ADDR_SAVE_ROOM_FLAGS + 2 * room)
        if indoors and current_room == room:
            saved_word |= live_room_bits >> 4
        return bool(saved_word & mask)
    if kind == "ow_bit":
        screen = int(check["screen"])
        mask = int(check.get("mask", 0x40))
        return bool(_u8(wram, ADDR_SAVE_OW_FLAGS + screen) & mask)
    if kind == "sram_bit":
        addr = int(check["addr"])
        mask = int(check["mask"])
        return bool(_u8(wram, addr) & mask)
    return False


def read_collected_checks(
    wram: bytes | bytearray | memoryview | Any,
    *,
    locations: Sequence[Mapping[str, Any]] | None = None,
) -> frozenset[str]:
    """Read collected canonical ALTTPR check names directly from WRAM/SRAM."""
    locs = _default_locations_raw() if locations is None else locations
    indoors = bool(_u8(wram, ADDR_INDOORS))
    current_room = _u16(wram, ADDR_ROOM_ID)
    live_bits = _u16(wram, ADDR_LIVE_ROOM_BITS)
    collected: set[str] = set()
    for loc in locs:
        check = loc.get("check")
        if isinstance(check, Mapping) and _check_is_collected(
            wram,
            check,
            indoors=indoors,
            current_room=current_room,
            live_room_bits=live_bits,
        ):
            collected.add(str(loc["name"]))
    return frozenset(collected)


def infer_region(
    *,
    indoors: bool,
    dark_world: bool,
    room_id: int,
    screen_id: int,
) -> str:
    """Map live room/screen coordinates onto a canonical region ID."""
    room_to_region, screen_to_region = _region_lookup_tables()
    if indoors:
        if room_id in room_to_region:
            return room_to_region[room_id]
        base_room = room_id & 0xFF
        if base_room in room_to_region:
            return room_to_region[base_room]
    if screen_id in screen_to_region:
        return screen_to_region[screen_id]
    return "dark_world_east" if dark_world else "light_world_central"


def read_perception(
    wram: bytes | bytearray | memoryview | Any,
    *,
    frame: int = 0,
) -> WorldPerception:
    """Read full read-only ALTTPR world perception from WRAM."""
    game_mode = _u8(wram, ADDR_GAME_MODE)
    submodule = _u8(wram, ADDR_SUBMODULE)
    indoors = bool(_u8(wram, ADDR_INDOORS))
    dark_world = bool(_u8(wram, ADDR_DARK_WORLD))
    room_id = _u16(wram, ADDR_ROOM_ID)
    screen_id = _u8(wram, ADDR_SCREEN_ID)
    dungeon_id = _u8(wram, ADDR_DUNGEON_ID)
    link_x = _u16(wram, ADDR_LINK_X)
    link_y = _u16(wram, ADDR_LINK_Y)
    inv = read_inventory(wram)
    collected = read_collected_checks(wram)
    region = infer_region(
        indoors=indoors,
        dark_world=dark_world,
        room_id=room_id,
        screen_id=screen_id,
    )
    return WorldPerception(
        frame=int(frame),
        game_mode=game_mode,
        submodule=submodule,
        indoors=indoors,
        dark_world=dark_world,
        room_id=room_id,
        screen_id=screen_id,
        dungeon_id=dungeon_id,
        link_x=link_x,
        link_y=link_y,
        hp=inv.hp,
        max_hp=inv.max_hp,
        inventory=inv,
        collected_checks=collected,
        current_region=region,
    )


__all__ = [
    "ALL_PENDANTS_MASK",
    "AlttpRandoInventory",
    "BIG_KEY_MASKS",
    "DUNGEON_KEY_NAMES",
    "GAME_MODE_CREDITS",
    "GAME_MODE_TRIFORCE",
    "PENDANT_COURAGE",
    "PENDANT_POWER",
    "PENDANT_WISDOM",
    "WorldPerception",
    "infer_region",
    "read_collected_checks",
    "read_inventory",
    "read_perception",
]
