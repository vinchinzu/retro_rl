"""Confirmed UWNH RAM schema.

Keep this schema intentionally small. Add fields here only after they have
been validated against replayable named states.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .market_rates import read_market_rate_snapshot
from retro_harness.ram_state import RAMSchema


CONFIRMED_ADDRESSES: dict[str, tuple[int, str]] = {
    # True player gold (u32_le at env 0x65F4 / WRAM 0x25F4).
    # Verified across Start (0), Lisbon_Dock_0600 (1000), Seville Market (36 -> 14),
    # Bordeaux discovery payout (90855 -> 93355, +2500 exact), and lisbon_meet_king (184588).
    "gold_lo": (0x65F4, "u16"),
    "gold_hi": (0x65F6, "u16"),
    # Bank deposit balance (u32_le at env 0x65F8 / WRAM 0x25F8).
    "bank_gold_lo": (0x65F8, "u16"),
    "bank_gold_hi": (0x65FA, "u16"),
    # All three fame counters (u16_le at env 0x65A0..0x65A5 / WRAM 0x25A0..0x25A5).
    # Verified across Start (0/0/0), Bordeaux (0/0/280), Athens (1180/0/280),
    # and lisbon_meet_king (1180/1000/28060).
    "trade_fame": (0x65A0, "u16"),
    "piracy_fame": (0x65A2, "u16"),
    "adventure_fame": (0x65A4, "u16"),
    # Verified across Start, PortMenu_Lisbon, PortMenu_Seville:
    # 0x40 (64) = town/outdoor, 0x90 (144) = top-level port menu open
    # 0x3C (60) = indoor walkable room, 0x00 (0) = indoor menu, 0x1A (26) = at sea
    "menu_open": (0x0030, "u8"),
    # Alternative menu flag - 0x00 = town, 0x10 (16) = menu open
    "menu_flag_alt": (0x0038, "u8"),
    # Menu indicator - converges to 0x0F (15) when port menu is open
    # Other values: 0x57 (87) / 0x10 (16) in town, 0x46 (70) at sea, 0x09/0x0B in dialogue
    "menu_indicator": (0x0052, "u8"),
    # Town viewport camera origin and player screen-relative tile coordinates.
    # True town tile position is: town_x = camera_x + screen_x, town_y = camera_y + screen_y.
    # Indoors, camera_x == 0 and camera_y == 0 so screen_x/screen_y are indoor room coords.
    "camera_x": (0x601C, "u16"),
    "camera_y": (0x601E, "u16"),
    "screen_x": (0x6020, "u16"),
    "screen_y": (0x6022, "u16"),
    # Legacy aliases kept for backward compatibility with existing callers/tests.
    "local_x": (0x601C, "u8"),
    "local_y": (0x6022, "u8"),
    "indoor_x": (0x6020, "u8"),
    # Quantity value during buy/sell prompts
    # Verified: 0x00 in FishQuantity (0 lots), 0x01 in FishQuantity_One (1 lot)
    "quantity_value": (0x187A, "u8"),
    # Quantity active flag - 0x80 when quantity prompt inactive, 0x81 when active
    "quantity_active": (0x1878, "u8"),
    # Dialog detection - 0x57 in town, 0x09/0x0B when dialogue active
    "dialog_active": (0x0052, "u8"),
    # Story progression (WRAM 0x203C..0x204B -> env 0x603C..0x604B).
    # Verified live across Ch0 beats (Franco/Bar/Guild/ItemShop/Shipyard/CastOff)
    # and across 12 progression states (Start -> Lisbon_Dock -> Bordeaux -> se_asia -> lisbon_meet_king).
    "story_chapter": (0x603C, "u8"),
    "story_stage": (0x603D, "u8"),
    "story_event_flags": (0x603E, "u16"),
    "story_fame_gate": (0x604A, "u16"),
    # Crew count - flagship sailors
    # Found at 0x6444, matches visible crew count
    "crew_count": (0x6444, "u8"),
    # Flagship ship type ID (0xFF when no ship owned, 0x05 = Latino Caravela "Hermes").
    "flagship_type_id": (0xABE9, "u8"),
    # Game mode / screen type
    # 0x40 = town/outdoor, 0x90 = port menu, 0x3C = indoor walk, 0x00 = indoor menu, 0x1A = sea
    "game_mode": (0x0030, "u8"),
    # Scene/subscene code — changes with each facility, not a stable port index.
    # Kept as "port_id" for backward compat with screen detection code.
    "port_id": (0x0120, "u8"),
    # ROM port index — the canonical port number matching UWNHRando port tables.
    # Lisbon=0, Seville=1, Alexandria=18, At Sea=255.
    # Verified across 12 states including Sail_Egypt (Alexandria=18).
    "port_rom_index": (0x6016, "u8"),
    # Menu depth - how many menu levels deep (0 = top level)
    # PortMenu: 1, WorldMap: 2, Start: 4 (controllable outdoor town)
    "menu_depth": (0x0054, "u8"),
    # Flagship current supplies (u16_le, each displayed as value // 10).
    # Verified by Harbor_Lisbon_Supply default-buy route: food/water went
    # 100 -> 400 (+300 raw = +30 displayed units, matching UI 10 -> 40).
    "supplies_food": (0xA619, "u16"),
    "supplies_water": (0xA61B, "u16"),
    "supplies_lumber": (0xA61D, "u16"),
    "supplies_shot": (0xA61F, "u16"),
    # World-map ship position (u16_le) — matches ROM port coordinate system.
    "world_x": (0x81BB, "u16"),
    "world_y": (0x81BD, "u16"),
    # World-map helm/input direction (WRAM 0x7E41D5 -> env 0x81D5).
    "sea_input_dir": (0x81D5, "u8"),
    # At-sea 5-icon action wheel cursor (0=Sail/center, 1=Lookout/up, 2=Anchor/right,
    # 3=Parley/down, 4=Battle/left). Verified live on WorldMap_Near_Lisbon.
    "sea_wheel_cursor": (0x005D, "u8"),
    # At-sea Anchor Red Landing Flag 8-slot clockwise orbit around the ship
    # (0=NNW, 1=NNE, 2=ENE, 3=ESE, 4=SSE, 5=SSW, 6=WSW, 7=WNW; WRAM 0x7EFBD7 -> env 0x13BD7).
    "sea_flag_slot": (0x13BD7, "u8"),
    # Flagship sailing speed (u8). SNES WRAM 0x7E41EB -> env index 0x81EB.
    "flagship_speed": (0x81EB, "u8"),
    # Wind direction in degrees (u16_le). SNES WRAM 0x7E4E33 -> env index 0x8E33.
    "wind_direction": (0x8E33, "u16"),
    # Wind force (u8). SNES WRAM 0x7E49AD -> env index 0x89AD.
    "wind_force": (0x89AD, "u8"),
    # Per-ship navigation angle (u8). SNES WRAM 0x7E4E35 -> env index 0x8E35.
    "nav_angle": (0x8E35, "u8"),
    # Personal duel WRAM fields (verified live on Pirate Antonio Kahn duels in Diu & Lisbon).
    # 0x0066: active card cursor (0..5); 0x1349F: player tug-of-war HP (1..199, enemy = 200 - player);
    # 0x13559: duel state flag (1 while active/initialized).
    "duel_card_cursor": (0x0066, "u8"),
    "duel_player_hp": (0x1349F, "u8"),
    "duel_flag": (0x13559, "u8"),
    # Menu cursor position: linear slot (0xE233), column (0xE235), row (0xE237).
    "menu_cursor_slot": (0xE233, "u8"),
    "menu_cursor_col": (0xE235, "u8"),
    "menu_cursor_pos": (0xE237, "u8"),
    # True in-game calendar & clock (WRAM 0xA05A..0xA05D -> env 0xE05A..0xE05D).
    # Verified across Start (1522-05-17), Lisbon_Dock_0600 (1522-05-22 06:00),
    # Market_Seville_Desk (1522-05-22 08:00), timbuktu (1522-11-01 17:00),
    # timbuktu_2am (1522-11-02 02:00), and lisbon_meet_king (1524-07-31 11:30).
    "calendar_year_offset": (0xE05A, "u8"),  # year = 1501 + value
    "calendar_month_zero": (0xE05B, "u8"),   # month = 1 + value (0=Jan..11=Dec)
    "calendar_day_zero": (0xE05C, "u8"),     # day = 1 + value (0..30)
    "calendar_half_hour": (0xE05D, "u8"),    # half-hours since midnight (0..47)
    # Legacy sub-hour tick field retained for compatibility.
    "time_sub_hour": (0x9EFB, "u8"),
}
CONFIRMED_SCHEMA = RAMSchema(CONFIRMED_ADDRESSES)

# Live 32x32 town tilemap (1 byte per tile) and ASCII dialogue/prompt buffers in WRAM.
TOWN_TILEMAP_ADDR = 0x0E6A7
TOWN_TILEMAP_WIDTH = 32
TOWN_TILEMAP_HEIGHT = 32
SEA_MESSAGE_ADDR = 0x07B0
CUTSCENE_TEXT_ADDR = 0x0750
CUTSCENE_TEXT_LEN = 224
DIALOG_TEXT_ADDR = 0x0DF3E
DIALOG_TEXT_LEN = 224
PROMPT_TEXT_ADDR = 0x0056
PROMPT_TEXT_LEN = 8
NPC_TABLE_ADDR = 0x6024
NPC_MAX_SLOTS = 6
FLAGSHIP_CARGO_QTY_ADDR = 0xA625
FLAGSHIP_CARGO_GOOD_ADDR = 0xA62F
FLAGSHIP_CARGO_SLOTS = 4
# Verified player item inventory (20 x u8 item IDs, 0xFF = empty; WRAM 0x419D -> env 0x819D).
ITEM_INVENTORY_ADDR = 0x819D
ITEM_INVENTORY_SLOTS = 20
# Verified item metadata/flags table (WRAM 0x8FE6 -> env 0xCFE6, stride 0x17 per item_id 0..99).
# Low nibble = item category (1..5 weapons, 6 armor, 7 nav tools, 8 optics, 9 emergency, 0xA gift, 0xB accessory).
# Bit 4 (0x10) = currently equipped on protagonist (verified live on Rapier id=3 @ 0xD02B and Half Plate id=18 @ 0xD184).
ITEM_TABLE_FLAGS_ADDR = 0xCFE6
ITEM_TABLE_STRIDE = 0x17
ITEM_TABLE_COUNT = 100
ITEM_EQUIPPED_BIT = 0x10
# Verified 10-slot fleet roster (stride 0x19 = 25 bytes per ship; WRAM 0x6BD7 -> env 0xABD7).
# Layout per slot: [0..17] name (with 0x1B formatting tags), [18] ship_type_id (0xFF=empty),
# [19] hull_flags, [20] gun_or_min_crew, [21..22] crew_capacity (u16_le), [23..24] cargo_capacity (u16_le).
FLEET_ROSTER_ADDR = 0xABD7
FLEET_ROSTER_STRIDE = 0x19
FLEET_ROSTER_SLOTS = 10
# Verified 98-entry live discovery/village table (WRAM 0x8D14 -> env 0xCD14, stride 7 bytes).
# Layout per entry: [0..1] world_x (u16_le), [2..3] world_y (u16_le), [4] state_byte,
# [5] value/payout tier (10=Stonehenge .. 100=*-tier), [6] flags:
#   bit 7 (0x80)=inactive/not spawned, bit 6 (0x40)=sighted, bit 5 (0x20)=discovered, bit 4 (0x10)=reported.
DISCOVERY_TABLE_ADDR = 0xCD14
DISCOVERY_TABLE_STRIDE = 7
DISCOVERY_TABLE_COUNT = 98
DISCOVERY_FLAG_INACTIVE = 0x80
DISCOVERY_FLAG_SIGHTED = 0x40
DISCOVERY_FLAG_DISCOVERED = 0x20
DISCOVERY_FLAG_REPORTED = 0x10

# Verified personal duel card & HP struct (WRAM 0x7EF49F..0x7EF58F -> env 0x1349F..0x1358F).
# Card types: 0=Thrust/Parry, 1=Lunge/Block, 2=Strike/Dodge; powers stored 0..8 (displayed 1..9).
DUEL_CARD_CURSOR_ADDR = 0x0066
DUEL_PLAYER_HP_ADDR = 0x1349F
DUEL_ACTIVE_ADDR = 0x13559
DUEL_PLAYER_TYPES_ADDR = 0x1355B
DUEL_ENEMY_TYPES_ADDR = 0x13567
DUEL_PLAYER_POWERS_ADDR = 0x13573
DUEL_ENEMY_POWERS_ADDR = 0x1357F
DUEL_TURN_PHASE_ADDR = 0x1358F
DUEL_HAND_SIZE = 6


@dataclass(frozen=True, slots=True)
class DuelState:
    """Decoded live personal duel state from WRAM ``0x1349F..0x1358F``."""

    player_hp: int
    enemy_hp: int
    cursor: int
    is_defense_turn: bool
    player_types: tuple[int, ...]
    player_powers: tuple[int, ...]
    enemy_types: tuple[int, ...]
    enemy_powers: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class DiscoveryEntry:
    """One decoded village/discovery entry from the 98-slot WRAM table at ``0xCD14``."""

    discovery_id: int
    world_x: int
    world_y: int
    state_byte: int
    value: int
    flags: int

    @property
    def active(self) -> bool:
        return not bool(self.flags & DISCOVERY_FLAG_INACTIVE)

    @property
    def sighted(self) -> bool:
        return bool(self.flags & DISCOVERY_FLAG_SIGHTED)

    @property
    def discovered(self) -> bool:
        return bool(self.flags & DISCOVERY_FLAG_DISCOVERED)

    @property
    def reported(self) -> bool:
        return bool(self.flags & DISCOVERY_FLAG_REPORTED)

    @property
    def unreported(self) -> bool:
        return self.discovered and not self.reported


@dataclass(frozen=True, slots=True)
class FleetShip:
    """One decoded ship entry from the 10-slot WRAM fleet roster at 0xABD7."""

    slot: int
    name: str
    ship_type_id: int
    hull_flags: int
    gun_or_min_crew: int
    crew_capacity: int
    cargo_capacity: int


@dataclass(slots=True)
class UwnhState:
    game_mode: int | None = None
    port_id: int | None = None
    port_rom_index: int | None = None
    menu_open: int | None = None
    menu_depth: int | None = None
    menu_cursor_pos: int | None = None
    menu_cursor_col: int | None = None
    menu_cursor_slot: int | None = None
    dialog_active: int | None = None
    text_scrolling: int | None = None
    input_locked: int | None = None
    quantity_active: int | None = None
    quantity_value: int | None = None
    selected_good_id: int | None = None
    gold: int | None = None
    bank_gold: int | None = None
    trade_fame: int | None = None
    piracy_fame: int | None = None
    adventure_fame: int | None = None
    story_chapter: int | None = None
    story_stage: int | None = None
    story_event_flags: int | None = None
    story_fame_gate: int | None = None
    supplies_food: int | None = None
    supplies_water: int | None = None
    supplies_lumber: int | None = None
    supplies_shot: int | None = None
    crew_count: int | None = None
    flagship_type_id: int | None = None
    cargo_holds: tuple[tuple[int, int], ...] = ()
    items: tuple[int, ...] = ()
    equipped_items: tuple[int, ...] = ()
    fleet: tuple[FleetShip, ...] = ()
    camera_x: int | None = None
    camera_y: int | None = None
    screen_x: int | None = None
    screen_y: int | None = None
    town_x: int | None = None
    town_y: int | None = None
    local_x: int | None = None
    local_y: int | None = None
    indoor_x: int | None = None
    npcs: tuple[tuple[int, int, int], ...] = ()
    menu_flag_alt: int | None = None
    menu_indicator: int | None = None
    world_x: int | None = None
    world_y: int | None = None
    sea_input_dir: int | None = None
    sea_wheel_cursor: int | None = None
    sea_flag_slot: int | None = None
    duel_card_cursor: int | None = None
    duel_player_hp: int | None = None
    duel_flag: int | None = None
    flagship_speed: int | None = None
    wind_direction: int | None = None
    wind_force: int | None = None
    nav_angle: int | None = None
    year: int | None = None
    month: int | None = None
    day: int | None = None
    time_hour: int | None = None
    time_minute: int | None = None
    time_sub_hour: int | None = None
    time_day: int | None = None
    market_rate_display_percent: int | None = None
    market_rate_subindices: tuple[int, ...] | None = None

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def confirmed_fields() -> tuple[str, ...]:
    return tuple(CONFIRMED_ADDRESSES)


def read_town_tilemap(ram) -> bytes:
    """Return the live 32x32 (1024-byte) town/indoor tilemap from WRAM."""
    end = TOWN_TILEMAP_ADDR + TOWN_TILEMAP_WIDTH * TOWN_TILEMAP_HEIGHT
    if len(ram) < end:
        return b""
    return bytes(ram[TOWN_TILEMAP_ADDR:end])


def read_dialog_text(ram) -> str:
    """Decode the current/last ASCII dialogue buffer from WRAM 0x0DF3E."""
    end = DIALOG_TEXT_ADDR + DIALOG_TEXT_LEN
    if len(ram) < end:
        return ""
    raw = bytes(ram[DIALOG_TEXT_ADDR:end]).split(b"\x00", 1)[0]
    return "".join(chr(b) if 32 <= b < 127 else (" " if b == 10 else "") for b in raw).strip()


def read_sea_message(ram) -> str:
    """The mate's latest message at sea (WRAM ``0x07B0``); it stays until the next one."""
    return "".join(chr(b) if 32 <= b < 127 else " " for b in bytes(ram[SEA_MESSAGE_ADDR : SEA_MESSAGE_ADDR + 96]))


def read_cutscene_text(ram) -> str:
    """Decode printable ASCII from the low-WRAM cutscene/ending text buffer (``0x0750..0x0830``)."""
    end = CUTSCENE_TEXT_ADDR + CUTSCENE_TEXT_LEN
    if len(ram) < end:
        return ""
    return "".join(chr(b) if 32 <= b < 127 else " " for b in bytes(ram[CUTSCENE_TEXT_ADDR:end]))


def read_prompt_text(ram) -> str:
    """Decode the live null-terminated ASCII input buffer at 0x0056 (quantity / checkout time)."""
    end = PROMPT_TEXT_ADDR + PROMPT_TEXT_LEN
    if len(ram) < end:
        return ""
    raw = bytes(ram[PROMPT_TEXT_ADDR:end]).split(b"\x00", 1)[0]
    return "".join(chr(b) for b in raw if 32 <= b < 127).strip()


def _active_flagship_slot(ram) -> int:
    fleet = read_fleet_roster(ram)
    if not fleet:
        return 0
    for ship in fleet:
        addr = 0x81E6 + ship.slot * 9
        if len(ram) > addr + 1 and (int(ram[addr]) | (int(ram[addr + 1]) << 8)) > 0:
            return ship.slot
    return fleet[0].slot


def read_flagship_cargo(ram) -> tuple[tuple[int, int], ...]:
    """Read non-empty flagship cargo holds as ``(good_id, qty)`` pairs."""
    ship_slot = _active_flagship_slot(ram)
    offset = ship_slot * 0x1E
    if len(ram) < FLAGSHIP_CARGO_GOOD_ADDR + offset + FLAGSHIP_CARGO_SLOTS:
        return ()
    holds: list[tuple[int, int]] = []
    for slot in range(FLAGSHIP_CARGO_SLOTS):
        good_id = int(ram[FLAGSHIP_CARGO_GOOD_ADDR + offset + slot])
        qty_addr = FLAGSHIP_CARGO_QTY_ADDR + offset + slot * 2
        qty = int(ram[qty_addr]) | (int(ram[qty_addr + 1]) << 8)
        if good_id != 0xFF and qty > 0:
            holds.append((good_id, qty))
    return tuple(holds)


def read_npcs(ram) -> tuple[tuple[int, int, int], ...]:
    """Read active outdoor/indoor NPCs as ``(x, y, facing)`` triples."""
    if len(ram) < NPC_TABLE_ADDR + NPC_MAX_SLOTS * 3:
        return ()
    out: list[tuple[int, int, int]] = []
    for slot in range(NPC_MAX_SLOTS):
        off = NPC_TABLE_ADDR + slot * 3
        nx, ny, nd = int(ram[off]), int(ram[off + 1]), int(ram[off + 2])
        if nx == 0xFF and ny == 0xFF:
            break
        out.append((nx, ny, nd))
    return tuple(out)


def read_item_inventory(ram) -> tuple[int, ...]:
    """Read owned non-empty item IDs from the 20-slot inventory at ``0x819D``."""
    end = ITEM_INVENTORY_ADDR + ITEM_INVENTORY_SLOTS
    if len(ram) < end:
        return ()
    return tuple(int(ram[ITEM_INVENTORY_ADDR + i]) for i in range(ITEM_INVENTORY_SLOTS) if int(ram[ITEM_INVENTORY_ADDR + i]) != 0xFF)


def read_equipped_items(ram) -> tuple[int, ...]:
    """Read equipped item IDs (bit ``0x10`` at ``0xCFE6 + item_id * 0x17``)."""
    end = ITEM_TABLE_FLAGS_ADDR + (ITEM_TABLE_COUNT - 1) * ITEM_TABLE_STRIDE + 1
    if len(ram) < end:
        return ()
    return tuple(
        iid
        for iid in range(ITEM_TABLE_COUNT)
        if int(ram[ITEM_TABLE_FLAGS_ADDR + iid * ITEM_TABLE_STRIDE]) & ITEM_EQUIPPED_BIT
    )


def _decode_roster_name(raw: bytes) -> str:
    chars: list[str] = []
    idx = 0
    while idx < len(raw):
        b = raw[idx]
        if b == 0x00:
            break
        if b == 0x1B and idx + 1 < len(raw):
            idx += 2
            continue
        if 32 <= b < 127:
            chars.append(chr(b))
        idx += 1
    return "".join(chars).strip()


def read_fleet_roster(ram) -> tuple[FleetShip, ...]:
    """Read all occupied ship entries from the 10-slot WRAM fleet roster at ``0xABD7``."""
    end = FLEET_ROSTER_ADDR + FLEET_ROSTER_SLOTS * FLEET_ROSTER_STRIDE
    if len(ram) < end:
        return ()
    ships: list[FleetShip] = []
    for slot in range(FLEET_ROSTER_SLOTS):
        off = FLEET_ROSTER_ADDR + slot * FLEET_ROSTER_STRIDE
        ship_type_id = int(ram[off + 18])
        if ship_type_id == 0xFF:
            continue
        raw_name = bytes(ram[off : off + 18])
        hull_flags = int(ram[off + 19])
        gun_or_min_crew = int(ram[off + 20])
        crew_cap = int(ram[off + 21]) | (int(ram[off + 22]) << 8)
        cargo_cap = int(ram[off + 23]) | (int(ram[off + 24]) << 8)
        ships.append(
            FleetShip(
                slot=slot,
                name=_decode_roster_name(raw_name),
                ship_type_id=ship_type_id,
                hull_flags=hull_flags,
                gun_or_min_crew=gun_or_min_crew,
                crew_capacity=crew_cap,
                cargo_capacity=cargo_cap,
            )
        )
    return tuple(ships)


def read_discoveries(ram) -> tuple[DiscoveryEntry, ...]:
    """Read all 98 village/discovery records from the live WRAM table at ``0xCD14``."""
    end = DISCOVERY_TABLE_ADDR + DISCOVERY_TABLE_COUNT * DISCOVERY_TABLE_STRIDE
    if len(ram) < end:
        return ()
    entries: list[DiscoveryEntry] = []
    for idx in range(DISCOVERY_TABLE_COUNT):
        off = DISCOVERY_TABLE_ADDR + idx * DISCOVERY_TABLE_STRIDE
        wx = int(ram[off]) | (int(ram[off + 1]) << 8)
        wy = int(ram[off + 2]) | (int(ram[off + 3]) << 8)
        entries.append(
            DiscoveryEntry(
                discovery_id=idx,
                world_x=wx,
                world_y=wy,
                state_byte=int(ram[off + 4]),
                value=int(ram[off + 5]),
                flags=int(ram[off + 6]),
            )
        )
    return tuple(entries)


def read_active_discoveries(ram, *, undiscovered_only: bool = False) -> tuple[DiscoveryEntry, ...]:
    """Return active (spawned) village/discovery records for the current playthrough."""
    return tuple(
        d
        for d in read_discoveries(ram)
        if d.active and (not undiscovered_only or not d.discovered)
    )


def read_ship_crew(ram, slot: int = 0) -> int | None:
    """Read per-ship sailor count from the fleet supply/crew block (0xA619 + slot*0x1E + 9)."""
    addr = 0xA619 + slot * 0x1E + 9
    if len(ram) <= addr:
        return None
    return int(ram[addr])


def read_flagship_crew(ram) -> int | None:
    """Read active flagship sailor count (WRAM ``0x81E6 + slot*9``, u16_le)."""
    slot = _active_flagship_slot(ram)
    addr = 0x81E6 + slot * 9
    if len(ram) <= addr + 1:
        return None
    return int(ram[addr]) | int(ram[addr + 1]) << 8


def read_duel_state(ram) -> DuelState | None:
    """Read live personal duel HP, cursor, turn phase, and 6-card hands from WRAM."""
    if len(ram) <= DUEL_TURN_PHASE_ADDR:
        return None
    naval_duel = int(ram[0x6016]) == 255
    if int(ram[DUEL_ACTIVE_ADDR]) != 1 and not naval_duel:
        return None
    enemy_initiated = naval_duel and int(ram[0x0120]) in (0x15, 0x92)
    raw_hp = int(ram[DUEL_PLAYER_HP_ADDR])
    if not (1 <= raw_hp <= 199):
        return None
    player_hp = (200 - raw_hp) if enemy_initiated else raw_hp
    cursor = int(ram[DUEL_CARD_CURSOR_ADDR])
    if not (0 <= cursor < DUEL_HAND_SIZE):
        return None
    is_def = bool(int(ram[DUEL_TURN_PHASE_ADDR]) & 1)
    if enemy_initiated:
        is_def = not is_def
    p_types = tuple(int(ram[DUEL_PLAYER_TYPES_ADDR + 2 * k]) for k in range(DUEL_HAND_SIZE))
    e_types = tuple(int(ram[DUEL_ENEMY_TYPES_ADDR + 2 * k]) for k in range(DUEL_HAND_SIZE))
    if any(t > 2 for t in p_types) or any(t > 2 for t in e_types):
        return None
    p_powers = tuple(int(ram[DUEL_PLAYER_POWERS_ADDR + 2 * k]) + 1 for k in range(DUEL_HAND_SIZE))
    e_powers = tuple(int(ram[DUEL_ENEMY_POWERS_ADDR + 2 * k]) + 1 for k in range(DUEL_HAND_SIZE))
    return DuelState(
        player_hp=player_hp,
        enemy_hp=200 - player_hp,
        cursor=cursor,
        is_defense_turn=is_def,
        player_types=p_types,
        player_powers=p_powers,
        enemy_types=e_types,
        enemy_powers=e_powers,
    )


def read_state(ram) -> UwnhState:
    values = CONFIRMED_SCHEMA.read(ram)
    gold_lo = values.get("gold_lo")
    gold_hi = values.get("gold_hi")
    gold = (gold_lo | (gold_hi << 16)) if gold_lo is not None and gold_hi is not None else None
    bank_lo = values.get("bank_gold_lo")
    bank_hi = values.get("bank_gold_hi")
    bank_gold = (bank_lo | (bank_hi << 16)) if bank_lo is not None and bank_hi is not None else None

    cam_x = values.get("camera_x")
    cam_y = values.get("camera_y")
    scr_x = values.get("screen_x")
    scr_y = values.get("screen_y")
    town_x = (cam_x + scr_x) if cam_x is not None and scr_x is not None else None
    town_y = (cam_y + scr_y) if cam_y is not None and scr_y is not None else None

    yr_off = values.get("calendar_year_offset")
    mo_zero = values.get("calendar_month_zero")
    dy_zero = values.get("calendar_day_zero")
    half_hr = values.get("calendar_half_hour")
    year = (1501 + yr_off) if yr_off is not None else None
    month = (1 + mo_zero) if mo_zero is not None else None
    day = (1 + dy_zero) if dy_zero is not None else None
    time_hour = (half_hr // 2) if half_hr is not None else None
    time_minute = ((half_hr % 2) * 30) if half_hr is not None else None

    fleet = read_fleet_roster(ram)
    active_slot = _active_flagship_slot(ram)
    if active_slot > 0 and len(ram) > 0xA619 + active_slot * 0x1E + 7:
        sb = 0xA619 + active_slot * 0x1E
        sup_food = int(ram[sb]) | (int(ram[sb + 1]) << 8)
        sup_water = int(ram[sb + 2]) | (int(ram[sb + 3]) << 8)
        sup_lumber = int(ram[sb + 4]) | (int(ram[sb + 5]) << 8)
        sup_shot = int(ram[sb + 6]) | (int(ram[sb + 7]) << 8)
        flag_type = next((s.ship_type_id for s in fleet if s.slot == active_slot), values.get("flagship_type_id"))
    else:
        sup_food = values.get("supplies_food")
        sup_water = values.get("supplies_water")
        sup_lumber = values.get("supplies_lumber")
        sup_shot = values.get("supplies_shot")
        flag_type = values.get("flagship_type_id")

    state = UwnhState(
        game_mode=values.get("game_mode"),
        port_id=values.get("port_id"),
        port_rom_index=values.get("port_rom_index"),
        menu_open=values.get("menu_open"),
        menu_depth=values.get("menu_depth"),
        menu_cursor_pos=values.get("menu_cursor_pos"),
        menu_cursor_col=values.get("menu_cursor_col"),
        menu_cursor_slot=values.get("menu_cursor_slot"),
        dialog_active=values.get("dialog_active"),
        text_scrolling=values.get("text_scrolling"),
        input_locked=values.get("input_locked"),
        quantity_active=values.get("quantity_active"),
        quantity_value=values.get("quantity_value"),
        selected_good_id=values.get("selected_good_id"),
        gold=gold,
        bank_gold=bank_gold,
        trade_fame=values.get("trade_fame"),
        piracy_fame=values.get("piracy_fame"),
        adventure_fame=values.get("adventure_fame"),
        story_chapter=values.get("story_chapter"),
        story_stage=values.get("story_stage"),
        story_event_flags=values.get("story_event_flags"),
        story_fame_gate=values.get("story_fame_gate"),
        supplies_food=sup_food,
        supplies_water=sup_water,
        supplies_lumber=sup_lumber,
        supplies_shot=sup_shot,
        crew_count=values.get("crew_count"),
        flagship_type_id=flag_type,
        cargo_holds=read_flagship_cargo(ram),
        items=read_item_inventory(ram),
        equipped_items=read_equipped_items(ram),
        fleet=fleet,
        camera_x=cam_x,
        camera_y=cam_y,
        screen_x=scr_x,
        screen_y=scr_y,
        town_x=town_x,
        town_y=town_y,
        local_x=values.get("local_x"),
        local_y=values.get("local_y"),
        indoor_x=values.get("indoor_x"),
        npcs=read_npcs(ram),
        menu_flag_alt=values.get("menu_flag_alt"),
        menu_indicator=values.get("menu_indicator"),
        world_x=values.get("world_x"),
        world_y=values.get("world_y"),
        sea_input_dir=values.get("sea_input_dir"),
        sea_wheel_cursor=values.get("sea_wheel_cursor"),
        sea_flag_slot=values.get("sea_flag_slot"),
        duel_card_cursor=values.get("duel_card_cursor"),
        duel_player_hp=values.get("duel_player_hp"),
        duel_flag=values.get("duel_flag"),
        flagship_speed=values.get("flagship_speed"),
        wind_direction=values.get("wind_direction"),
        wind_force=values.get("wind_force"),
        nav_angle=values.get("nav_angle"),
        year=year,
        month=month,
        day=day,
        time_hour=time_hour,
        time_minute=time_minute,
        time_sub_hour=values.get("time_sub_hour"),
        time_day=day,
    )
    market_rates = read_market_rate_snapshot(ram, state=state)
    if market_rates is not None:
        state.market_rate_display_percent = market_rates.display_percent
        state.market_rate_subindices = market_rates.raw_subindices
    return state
