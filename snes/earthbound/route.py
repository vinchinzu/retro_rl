"""Declarative route table for EarthBound (USA v1.0) clean continuous runs.

Coordinates, door bounds, NPC IDs, and event flags are sourced from
Herringway/ebsrc (USA retail) and verified live on stable-retro.
"""

from __future__ import annotations

from typing import Any

from snes.earthbound.ram import (
    ENEMY_CAPTAIN_STRONG,
    ENEMY_FRANK,
    ENEMY_FRANKYSTEIN_MK2,
    ENEMY_MR_CARPAINTER,
    ENEMY_STARMAN_JR,
    ENEMY_TITANIC_ANT,
    FLG_BALLOONMONKEY,
    FLG_BMONKEY_ROPE,
    FLG_BUNBUN,
    FLG_DAY_AFTER,
    FLG_DKFD_ANDONUT_B_APPEAR,
    FLG_DKFD_END_GET_READY,
    FLG_DKFD_ST2_APPEAR,
    FLG_DKFD_ST3_APPEAR,
    FLG_DOSEI_INFO_EQUIP,
    FLG_FLYINGMAN_1,
    FLG_FLYINGMAN_2,
    FLG_FLYINGMAN_3,
    FLG_SYS_FLYINGMAN_DEAD_A,
    FLG_SYS_FLYINGMAN_DEAD_B,
    FLG_GRFD_LLPT_TACO_DISAPPEAR,
    FLG_HAPPY_SWITCH,
    FLG_HAPPY_UPRIGHT_3_DISAPPEAR,
    FLG_INFO_XYZ,
    FLG_INSEKI,
    FLG_ITEM_BUBBLE_GUM,
    FLG_ITEM_FRANKLINBADGE,
    FLG_ITEM_GAUS,
    FLG_ITEM_KEY_LOCKER,
    FLG_ITEM_PHONE,
    FLG_ITEM_XYZ,
    FLG_JEFF,
    FLG_KEY_TABIGOYA,
    FLG_MYHOME_DOG_MOVED,
    FLG_MYHOME_KNOCK_APPEAR,
    FLG_MYHOME_MAMA_YEAH,
    FLG_MYHOME_PHONE,
    FLG_MYHOME_POKEY,
    FLG_ONET_DAYBREAK,
    FLG_ONET_GATEOPEN,
    FLG_ONET_GUARDSHARK_DISAPPEAR,
    FLG_ONET_MYHOME_BUNBUN_APPEAR,
    FLG_ONET_MYHOME_END_MAMA,
    FLG_OPEN_TABIGOYA,
    FLG_PAPA_MYHOME,
    FLG_POKEY,
    FLG_POLA,
    FLG_POLA_GRFD,
    FLG_POWR_GIAN,
    FLG_SPACETUNNEL2_START,
    FLG_STEP_HAPPY,
    FLG_STEP_PAST,
    FLG_THRK_BIKINIZOMBI_APPEAR,
    FLG_THRK_BIKINIZOMBI_F_APPEAR,
    FLG_THRK_BIKINIZOMBI_P_APPEAR,
    FLG_THRK_HOTELZOMBI_APPEAR,
    FLG_THRK_PRISON_OPEN,
    FLG_TLPT_BAKA,
    FLG_TLPT_DKFD,
    FLG_TLPT_GUMI,
    FLG_TLPT_THRK,
    FLG_TLPT_TWSN,
    FLG_TLPT_WINS,
    FLG_TWSN_APPLE_THANKS,
    FLG_TWSN_CHAOSAPPLE_APPEAR,
    FLG_TWSN_CHAOS_STAGE_START,
    FLG_TWSN_FIELD_TONZ_DISAPPEAR,
    FLG_TWSN_ITEM_TONCHIKI,
    FLG_TWSN_MICHIKO_THANKYOU,
    FLG_TWSN_TACO_DISCOVER,
    FLG_TWSN_TONZURA_FREE,
    FLG_WINS_ANDONUT,
    FLG_WINS_BRICK_THANKS_APPEAR,
    FLG_WINS_DAYBREAK,
    FLG_WINS_LOCKER_FAILED,
    FLG_WINS_ROPE_SWITCH,
    FLG_WINS_START,
    FLG_WINS_TASCO_ACROSS,
    FLG_WINS_TASSI_ENTER,
    FLG_WINS_TONY,
    FLG_WINS_TONY_CROUCH_APPEAR,
    FLG_WIN_CARPAINTER,
    FLG_WIN_FRANK,
    FLG_WIN_GIAN_BOSS,
    FLG_WIN_GIEGU,
    FLG_WIN_OSCAR,
    FLG_XYZ_OK,
    FLG_YAZIUMA_POKEY,
    ITEM_BACKSTAGE_PASS,
    ITEM_BAD_KEY_MACHINE,
    ITEM_BAG_OF_DRAGONITE,
    ITEM_BANANA,
    ITEM_BASEBALL_CAP,
    ITEM_BOTTLE_ROCKET,
    ITEM_BREAD_ROLL,
    ITEM_CALORIE_STICK,
    ITEM_CHEAP_BRACELET,
    ITEM_COOKIE,
    ITEM_CRACKED_BAT,
    ITEM_CROISSANT,
    ITEM_EARTH_PENDANT,
    ITEM_FRANKLIN_BADGE,
    ITEM_GODDESS_BAND,
    ITEM_HAMBURGER,
    ITEM_HOLMES_HAT,
    ITEM_HORN_OF_LIFE,
    ITEM_KEY_TO_THE_CABIN,
    ITEM_KEY_TO_THE_LOCKER,
    ITEM_KEY_TO_THE_SHACK,
    ITEM_LUXURY_JERKY,
    ITEM_MAGIC_PUDDING,
    ITEM_MAGICANT_BAT,
    ITEM_METEORITE_PIECE,
    ITEM_MULTI_BOTTLE_ROCKET,
    ITEM_PAK_OF_BUBBLE_GUM,
    ITEM_PENCIL_ERASER,
    ITEM_POP_GUN,
    ITEM_RECEIVER_PHONE,
    ITEM_SAND_LOT_BAT,
    ITEM_SEA_PENDANT,
    ITEM_SKIP_SANDWICH,
    ITEM_SOUND_STONE,
    ITEM_STUN_GUN,
    ITEM_TEDDY_BEAR,
    ITEM_TEE_BALL_BAT,
    ITEM_WAD_OF_BILLS,
)


def _walk(
    sid: str,
    to: list[int],
    *,
    tol: int = 10,
    goal: dict[str, Any] | None = None,
    timeout: int = 1200,
    astar: bool = True,
    pin: str | None = None,
    avoid_enemies: bool = False,
    flee_trash: bool = False,
    choices: list[int] | None = None,
) -> dict[str, Any]:
    d: dict[str, Any] = {
        "id": sid,
        "kind": "walk",
        "to": to,
        "tol": tol,
        "timeout": timeout,
        "astar": astar,
        "avoid_enemies": avoid_enemies,
        "flee_trash": flee_trash,
    }
    if goal is not None:
        d["goal"] = goal
    if pin is not None:
        d["pin"] = pin
    if choices is not None:
        d["choices"] = choices
    return d


def _talk(
    sid: str,
    npc_id: int,
    to: list[int],
    *,
    r: int = 20,
    face: int | None = None,
    button: str = "L",
    choices: list[int] | None = None,
    give_item: int | list[int] | None = None,
    goal: dict[str, Any] | None = None,
    avoid_enemies: bool = False,
    flee_trash: bool | None = None,
    timeout: int = 1800,
    pin: str | None = None,
) -> dict[str, Any]:
    d: dict[str, Any] = {
        "id": sid,
        "kind": "talk",
        "npc_id": npc_id,
        "to": to,
        "interact_radius": r,
        "button": button,
        "timeout": timeout,
    }
    if avoid_enemies:
        d["avoid_enemies"] = True
    if flee_trash is not None:
        d["flee_trash"] = flee_trash
    if face is not None:
        d["face"] = face
    if choices is not None:
        d["choices"] = choices
    if give_item is not None:
        d["give_item"] = give_item
    if goal is not None:
        d["goal"] = goal
    if pin is not None:
        d["pin"] = pin
    return d


def _atm(
    sid: str,
    npc_id: int,
    to: list[int],
    *,
    min_cash: int,
    r: int = 20,
    face: int = 0,
    button: str = "A",
    timeout: int = 2400,
) -> dict[str, Any]:
    return {
        "id": sid,
        "kind": "atm",
        "npc_id": npc_id,
        "to": to,
        "min_cash": min_cash,
        "interact_radius": r,
        "face": face,
        "button": button,
        "timeout": timeout,
    }


def _shop(
    sid: str,
    npc_id: int,
    to: list[int],
    *,
    buy: list[int] | None = None,
    buy_up_to: dict[int, int] | None = None,
    equip: bool = True,
    sell_old: bool = True,
    has_buy_sell: bool = True,
    require_all: bool = False,
    buyer_char_id: int = 1,
    r: int = 20,
    face: int = 0,
    button: str = "A",
    timeout: int = 3000,
    pin: str | None = None,
) -> dict[str, Any]:
    out = {
        "id": sid,
        "kind": "shop",
        "npc_id": npc_id,
        "to": to,
        "buy": list(buy or ()),
        "buy_up_to": dict(buy_up_to or {}),
        "equip": equip,
        "sell_old": sell_old,
        "has_buy_sell": has_buy_sell,
        "require_all": require_all,
        "buyer_char_id": buyer_char_id,
        "interact_radius": r,
        "face": face,
        "button": button,
        "timeout": timeout,
    }
    if pin:
        out["pin"] = pin
    return out


def _phone_save(sid: str, npc_id: int, to: list[int], *, r: int = 22, face: int | None = 0, button: str = "L", timeout: int = 2400) -> dict[str, Any]:
    return {"id": sid, "kind": "phone_save", "npc_id": npc_id, "to": to, "interact_radius": r, "face": face, "button": button, "timeout": timeout}


def _reload_map(sid: str, *, timeout: int = 900) -> dict[str, Any]:
    return {"id": sid, "kind": "reload_map", "timeout": timeout}


def _teleport_beta(sid: str, dest: str, *, timeout: int = 2400, pin: str | None = None) -> dict[str, Any]:
    d: dict[str, Any] = {"id": sid, "kind": "teleport_beta", "dest": dest, "timeout": timeout}
    if pin is not None:
        d["pin"] = pin
    return d


def _poison_stairs(sid: str, *, timeout: int = 72000, pin: str | None = None) -> dict[str, Any]:
    d: dict[str, Any] = {"id": sid, "kind": "poison_stairs", "timeout": timeout}
    if pin is not None:
        d["pin"] = pin
    return d


def _use_item(
    sid: str,
    item_id: int,
    *,
    to: list[int] | None = None,
    face: int | None = None,
    goal: dict[str, Any] | None = None,
    timeout: int = 1200,
    pin: str | None = None,
) -> dict[str, Any]:
    d: dict[str, Any] = {"id": sid, "kind": "use_item", "item_id": item_id, "timeout": timeout}
    if to is not None:
        d["to"] = to
    if face is not None:
        d["face"] = face
    if goal is not None:
        d["goal"] = goal
    if pin is not None:
        d["pin"] = pin
    return d


def _heal(sid: str, *, min_hp_ratio: float = 0.85, timeout: int = 600) -> dict[str, Any]:
    return {"id": sid, "kind": "heal", "min_hp_ratio": min_hp_ratio, "timeout": timeout}


def _drop(sid: str, items: list[int], *, keep: int = 0, timeout: int = 1800) -> dict[str, Any]:
    return {"id": sid, "kind": "drop", "items": list(items), "keep": keep, "timeout": timeout}


def _grind(
    sid: str,
    *,
    min_level: int,
    patrol: list[list[int]],
    min_money: int = 0,
    char_slot: int = 0,
    timeout: int = 18000,
    soft_after: int = 0,
) -> dict[str, Any]:
    return {
        "id": sid,
        "kind": "grind",
        "min_level": min_level,
        "min_money": min_money,
        "char_slot": char_slot,
        "patrol": patrol,
        "timeout": timeout,
        "soft_after": soft_after,
    }


# Room bounding boxes (pixel coordinates [x0, y0, x1, y1])
_BOX_2F_HALL = [7400, 940, 7720, 1060]
_BOX_1F_HOME = [7350, 280, 7820, 520]
_BOX_TRACY_RM = [7400, 680, 7700, 820]
_BOX_YARD = [2500, 260, 2800, 440]
_BOX_POKEY_HOUSE = [6950, 780, 7350, 960]
_BOX_ONETT_DRUG = [7740, 1440, 7960, 1580]
_BOX_ONETT_BURGER = [7480, 420, 7720, 560]
_BOX_ONETT_ARCADE = [7740, 650, 8020, 800]
_BOX_ONETT_TOWN = [1200, 950, 2200, 1900]
_BOX_FRANK_YARD = [1520, 1560, 1680, 1700]
_BOX_CITYHALL_1F = [7640, 540, 8090, 700]
_BOX_CITYHALL_2F = [7640, 800, 7920, 940]
_BOX_CITYHALL_3F = [7640, 160, 7960, 320]
_BOX_SHACK_INT = [6900, 1420, 7140, 1560]
_BOX_SHACK_NORTH = [1380, 470, 1520, 560]
_BOX_SHACK_SOUTH = [1380, 555, 1540, 650]
_BOX_GIAN_B1 = [1800, 8000, 2820, 8680]
_BOX_GIAN_CLIFF = [960, 380, 1360, 560]
_BOX_GIAN_UPPER = [1880, 8040, 2120, 8240]
_BOX_GIAN_TUNNEL = [5880, 2440, 6120, 2560]
_BOX_GIAN_BOSS = [1020, 2080, 1200, 2560]
_BOX_GIAN_SANCT = [1040, 260, 1320, 450]
_BOX_POLICE_LOBBY = [6900, 310, 7260, 460]
_BOX_POLICE_HALL = [7920, 60, 8220, 180]
_BOX_TWOSON_NORTH = [1040, 5880, 1240, 6080]


# A wipe respawns Ness alone at the last phone save (or an event spot), with half the cash.
# A guarded exit is a skipped no-op in normal play: it only walks out of the respawn building.
def _guarded_exit(sid: str, box: list[int], door: list[int], outside: list[int]) -> dict[str, Any]:
    step = _walk(sid, door, goal={"box": outside, "require_control": True}, timeout=2000)
    return {**step, "only_if_box": box}


# Continue leaves Ness with 0 PP, so every anchor rests before going back into danger.
# Normal play passes these instantly (full PP) or skips them (wrong area).
_BOX_WOKE_AT_HOME = [7950, 1020, 8190, 1180]
_BOX_HOME_RESPAWN = [7640, 310, 7700, 350]  # normal play is never here when a rest step comes up
_BOX_DEPT_DOOR = [1640, 6500, 1740, 6590]
_BOX_HHV_DOOR = [4090, 7590, 4160, 7650]
_BOX_HHV_RESPAWN = [7000, 1725, 7070, 1795]  # phone and ATM, but not the clerk


def _mom_rest(tag: str) -> list[dict[str, Any]]:
    """Wipe anchor at home: Mom (free HP/PP), then back downstairs."""
    # Goal is the bed, not full PP: PP is set while Ness is still downstairs, before he is moved.
    mom = _talk(f"{tag}Mom", 14, [7584, 344], r=18, face=None, button="L", goal={"box": _BOX_WOKE_AT_HOME, "require_control": True}, timeout=3600)
    return [
        {**mom, "only_if_box": _BOX_HOME_RESPAWN, "wipe_resume": _BOX_HOME_RESPAWN, "optional": True},
        {**_walk(f"{tag}BedToHall", [7968, 1104], goal={"box": _BOX_2F_HALL, "require_control": True}, timeout=900), "only_if_box": _BOX_WOKE_AT_HOME},
        {**_walk(f"{tag}HallTo1F", [7432, 1000], goal={"box": _BOX_1F_HOME, "require_control": True}, timeout=900), "only_if_box": _BOX_2F_HALL},
    ]


def _dept_fund(tag: str) -> dict[str, Any]:
    """Wipe anchor in the Twoson dept store: hotel money (cash was halved)."""
    atm = _atm(f"{tag}Cash", 286, [7032, 7464], min_cash=60, r=13, face=0, button="L")
    return {**atm, "only_if_box": _BOX_TWSN_DEPT_1F, "wipe_resume": _BOX_TWSN_DEPT_1F}


def _dept_rest(tag: str) -> list[dict[str, Any]]:
    """_dept_fund, out of the store, then the hotel. Used where no rest follows."""
    def gated(box: list[int], step: dict[str, Any]) -> dict[str, Any]:
        return {**step, "only_if_box": box, "optional": True}

    door = _walk(f"{tag}ExitDept", [7264, 7512], goal={"box": _BOX_TWOSON_TOWN, "require_control": True}, timeout=1500)
    enter = _walk(f"{tag}EnterHotel", [1368, 6512], goal={"box": _BOX_TWSN_HOTEL, "require_control": True}, avoid_enemies=True, flee_trash=True, timeout=4000)
    return [
        _dept_fund(tag),
        {**door, "only_if_box": _BOX_TWSN_DEPT_1F},
        {**gated(_BOX_DEPT_DOOR, enter), "only_if_cash": 50},
        gated(_BOX_TWSN_HOTEL, _walk(f"{tag}StepHotel", [7680, 7272], tol=6, astar=False, timeout=300)),
        gated(_BOX_TWSN_HOTEL, _talk(f"{tag}RestHotel", 0, [7576, 7242], r=10, face=0, button="A", choices=[0], goal={"hp_full": True, "pp_full": True, "require_control": True}, timeout=3500)),
        gated([7150, 7700, 7450, 7900], _walk(f"{tag}HotelRoom", [7408, 7784], goal={"box": [7200, 8220, 7680, 8420], "require_control": True}, timeout=1200)),
        gated([7200, 8220, 7680, 8420], _walk(f"{tag}HotelHall", [7632, 8360], goal={"box": [7400, 7180, 7780, 7360], "require_control": True}, timeout=1500)),
        gated([7400, 7180, 7780, 7360], _walk(f"{tag}HotelExit", [7732, 7272], goal={"box": _BOX_TWOSON_TOWN, "require_control": True}, timeout=2000)),
    ]


def _hhv_rest(tag: str) -> list[dict[str, Any]]:
    """Wipe anchor in the HHV drugstore: ATM, then the inn."""
    atm = _atm(f"{tag}Cash", 406, [7016, 1736], min_cash=70, r=13, face=0, button="L")
    door = _walk(f"{tag}ExitDrug", [7160, 1768], goal={"box": _BOX_HHV_TOWN, "require_control": True}, timeout=1200)
    enter = _walk(f"{tag}EnterInn", [3664, 8120], goal={"box": _BOX_HHV_INN, "require_control": True}, timeout=6000, avoid_enemies=True, flee_trash=True)
    rest = _talk(f"{tag}RestInn", 408, [7088, 1636], r=12, face=None, button="A", choices=[0], goal={"hp_full": True, "pp_full": True, "require_control": True}, timeout=3600)
    out = _walk(f"{tag}ExitInn", [7152, 1640], goal={"box": _BOX_HHV_TOWN, "require_control": True}, timeout=1200)
    return [
        {**atm, "only_if_box": _BOX_HHV_RESPAWN, "wipe_resume": _BOX_HHV_RESPAWN},
        {**door, "only_if_box": _BOX_HHV_RESPAWN},
        {**enter, "only_if_box": _BOX_HHV_DOOR, "only_if_cash": 50, "optional": True},
        {**rest, "only_if_box": _BOX_HHV_INN, "track_npc": True, "optional": True},
        {**out, "only_if_box": _BOX_HHV_INN},
    ]


# Chapter 0: Cold Power-On -> Onett Daybreak (36 steps, verified)
PROLOGUE_ROUTE: list[dict[str, Any]] = [
    {"id": "BootBedroom", "kind": "boot", "timeout": 7000, "pin": "OnettBedroom"},
    # Part 1: Bedroom -> Meteorite Pokey -> Return home -> Wake up to Pokey knock
    _walk("BedroomToHall", [7968, 1104], goal={"box": _BOX_2F_HALL, "require_control": True}, timeout=900, pin="NessHouse2F"),
    _walk("HallTo1F", [7432, 1000], goal={"box": _BOX_1F_HOME, "require_control": True}, timeout=900, pin="NessHouse1F"),
    _walk("HouseToOnett", [7800, 336], goal={"box": _BOX_YARD, "require_control": True}, timeout=1200, pin="OnettFrontYard"),
    _walk("ToMeteorPokey", [2132, 264], tol=18, timeout=3500),
    _talk("TalkPokeyMeteor", 161, [2132, 248], r=20, face=0, goal={"flag": FLG_YAZIUMA_POKEY, "require_control": True}, timeout=1500, pin="OnettMeteorPokey"),
    _walk("MeteorToDoor", [2656, 352], tol=6, timeout=3500),
    _talk("TalkMomPorch", 148, [2656, 344], r=16, face=0, goal={"box": [7950, 1020, 8190, 1180], "flag": FLG_MYHOME_KNOCK_APPEAR, "require_control": True}, timeout=1800, pin="OnettPokeyKnock"),
    # Part 2: Pokey knock -> Change clothes -> Cracked Bat (equip) -> King + Pokey + Dad phone -> Onett night
    _walk("KnockBedToHall", [7968, 1104], goal={"box": _BOX_2F_HALL, "require_control": True}, timeout=900),
    _walk("KnockHallTo1F", [7432, 1000], goal={"box": _BOX_1F_HOME, "require_control": True}, timeout=900),
    _walk("AnswerPokeyDoor", [7800, 336], goal={"flag": FLG_MYHOME_POKEY, "require_control": True}, timeout=2500),
    _talk("TalkMomChange", 14, [7706, 351], r=15, goal={"flag": FLG_MYHOME_MAMA_YEAH, "pajama": False, "require_control": True}, timeout=1800),
    _walk("ChangedBedToHall", [7968, 1104], goal={"box": _BOX_2F_HALL, "require_control": True}, timeout=900),
    _walk("HallToTracyRoom", [7560, 960], goal={"box": _BOX_TRACY_RM, "require_control": True}, timeout=600),
    _talk("GetCrackedBat", 1412, [7464, 744], r=20, goal={"item": ITEM_CRACKED_BAT, "require_control": True}, timeout=900),
    {"id": "EquipCrackedBat", "kind": "equip", "slot": 0, "timeout": 450},
    _walk("TracyToHall", [7690, 744], goal={"box": _BOX_2F_HALL, "require_control": True}, timeout=600),
    _walk("HallTo1FArmed", [7432, 1000], goal={"box": _BOX_1F_HOME, "require_control": True}, timeout=900),
    _talk("RecruitKing", 16, [7684, 346], r=12, face=0, button="A", goal={"flag": FLG_MYHOME_DOG_MOVED, "require_control": True}, timeout=900),
    _walk("PokeyJoinAndPhone", [7800, 336], goal={"flag": FLG_MYHOME_PHONE, "require_control": True}, timeout=1800),
    _walk("WalkToPhone", [7664, 330], tol=4, timeout=600),
    _talk("AnswerDadPhone", 21, [7664, 312], r=24, face=0, goal={"flag": FLG_PAPA_MYHOME, "require_control": True}, timeout=1800),
    _walk("ExitToOnettNight", [7800, 336], goal={"box": _BOX_YARD, "require_control": True}, timeout=1200, pin="OnettNightReady"),
    # Part 3: Night mountain climb -> Rescue Picky -> Buzz Buzz -> Starman Jr. -> Sound Stone -> Onett Daybreak
    _walk("ClimbToBarricades", [2168, 232], tol=26, timeout=14000, avoid_enemies=True),
    _walk("ThroughBarricades", [2216, 176], tol=16, timeout=1200),
    _walk("UpToPlateau", [2216, 120], tol=10, astar=False, timeout=600),
    _walk("WalkToPicky", [1992, 112], tol=14, timeout=1500),
    _talk("RescuePicky", 124, [2008, 112], r=24, goal={"flag": FLG_INSEKI, "require_control": True}, timeout=2000),
    _walk("MeetBuzzBuzz", [2216, 124], goal={"flag": FLG_BUNBUN, "require_control": True}, timeout=4500),
    _walk("LeavePlateau", [2216, 128], tol=12, timeout=1200),
    _walk("DownThroughBarricades", [2168, 240], tol=16, timeout=4000),
    _walk("StarmanAndPokeyHouse", [2392, 344], goal={"box": _BOX_POKEY_HOUSE, "enemy_defeated": ENEMY_STARMAN_JR, "require_control": True}, timeout=10000, pin="OnettAfterStarman"),
    _walk("WalkToMinch", [7056, 858], tol=6, timeout=800),
    _talk("TalkMinch", 44, [7056, 848], r=13, face=0, button="A", goal={"flag": FLG_ONET_MYHOME_BUNBUN_APPEAR, "require_control": True}, timeout=3500),
    _talk("BuzzBuzzSoundStone", 46, [7112, 872], r=20, choices=[0, 1], goal={"item": ITEM_SOUND_STONE, "flag_clear": FLG_ONET_MYHOME_BUNBUN_APPEAR, "require_control": True}, timeout=5000),
    _walk("ExitPokeyDaybreak", [7380, 872], goal={"flag": FLG_ONET_DAYBREAK, "require_control": True}, timeout=2000, pin="OnettDaybreak"),
]


# Chapter 1: Onett Main -> Drugstore -> Mountain Grind (Lv5 + Cheap Bracelet) -> Burgers + Mom Heal -> Guard Shark -> Frank & Mk II -> Mayor Pirkle
ONETT_MAIN_ROUTE: list[dict[str, Any]] = [
    _heal("HealBeforeTown", min_hp_ratio=0.80),
    _walk("ToOnettDrugstore", [1600, 1128], goal={"box": _BOX_ONETT_DRUG, "require_control": True}, timeout=5000),
    _walk("StepIntoOnettDrug", [7872, 1512], tol=6, astar=False, timeout=300),
    _atm("WithdrawDrugATM", 12, [7784, 1482], min_cash=80, r=15, face=0, button="L"),
    _walk("WalkOnettClerk1", [7872, 1496], tol=4, astar=False, timeout=400),
    _shop("BuyOnettGear", 0, [7872, 1494], buy=[ITEM_TEE_BALL_BAT, ITEM_BASEBALL_CAP], equip=True, sell_old=True, r=10),
    _walk("ExitDrugstore", [7920, 1512], goal={"box": _BOX_ONETT_TOWN, "require_control": True}, timeout=1000, pin="OnettGeared"),
    # Safe Hill Lv4 -> Mom Heal -> Hill Lv5 -> 4 Hamburgers -> Mom Heal -> Guard Shark + Frank!
    _walk("ToBurgerSeed", [1736, 1128], goal={"box": _BOX_ONETT_BURGER, "require_control": True}, timeout=1200),
    _walk("ClearBurgerDoor1", [7620, 496], tol=8, astar=False, timeout=200),
    _walk("StepIntoBurger1", [7560, 466], tol=4, timeout=600),
    _shop("BuySeedBurger", 0, [7560, 464], buy_up_to={ITEM_HAMBURGER: 1}, equip=False, sell_old=False, has_buy_sell=False, r=10),
    _walk("ExitBurgerSeed", [7664, 488], goal={"box": _BOX_ONETT_TOWN, "require_control": True}, timeout=1500),
    *_mom_rest("BackHillLv4"),
    _guarded_exit("BackHillLv4", _BOX_1F_HOME, [7800, 336], _BOX_YARD),
    _grind("GrindHillLv4", min_level=4, patrol=[[2480, 360], [2352, 616], [2112, 496]], timeout=90000),
    _walk("MidGrindEnterHome", [2656, 336], goal={"box": _BOX_1F_HOME, "require_control": True}, timeout=5000, avoid_enemies=True),
    _talk("MomMidGrindHeal", 14, [7584, 344], r=18, face=None, button="L", goal={"box": [7950, 1020, 8190, 1180], "require_control": True}, timeout=1800),
    _walk("MidGrindBedToHall", [7968, 1104], goal={"box": _BOX_2F_HALL, "require_control": True}, timeout=900),
    _walk("MidGrindHallTo1F", [7432, 1000], goal={"box": _BOX_1F_HOME, "require_control": True}, timeout=900),
    *_mom_rest("BackMidGrind"),
    _walk("MidGrindExitHome", [7800, 336], goal={"box": _BOX_YARD, "require_control": True}, timeout=2000),
    _grind("GrindHillLv5", min_level=5, min_money=75, patrol=[[2480, 360], [2352, 616], [2112, 496]], timeout=150000, soft_after=30000),
    _walk("ToDrugPreFrank", [1600, 1128], goal={"box": _BOX_ONETT_DRUG, "require_control": True}, timeout=5000, avoid_enemies=True),
    _walk("StepIntoDrugPreFrank", [7872, 1512], tol=6, astar=False, timeout=300),
    _drop("DropCookiesPreFrank", [ITEM_COOKIE]),
    _atm("WithdrawPreFrankATM", 12, [7784, 1482], min_cash=65, r=15, face=0, button="L"),
    _walk("ExitDrugPreFrank", [7920, 1512], goal={"box": _BOX_ONETT_TOWN, "require_control": True}, timeout=1000),
    _walk("ToBurgerPreFrank", [1736, 1128], goal={"box": _BOX_ONETT_BURGER, "require_control": True}, timeout=1200),
    _walk("ClearBurgerDoor2", [7620, 496], tol=8, astar=False, timeout=200),
    _walk("StepIntoBurger2", [7560, 466], tol=4, timeout=600),
    _shop("BuyBurgersPreFrank", 0, [7560, 464], buy_up_to={ITEM_HAMBURGER: 4}, equip=False, sell_old=False, has_buy_sell=False, r=10),
    _walk("ExitBurgerPreFrank", [7664, 488], goal={"box": _BOX_ONETT_TOWN, "require_control": True}, timeout=1500),
    _walk("PreFrankEnterHome", [2656, 336], goal={"box": _BOX_1F_HOME, "require_control": True}, timeout=4500, avoid_enemies=True),
    _talk("MomPreFrankHeal", 14, [7584, 344], r=18, face=None, button="L", goal={"box": [7950, 1020, 8190, 1180], "require_control": True}, timeout=1800),
    _walk("PreFrankBedToHall", [7968, 1104], goal={"box": _BOX_2F_HALL, "require_control": True}, timeout=900),
    _walk("PreFrankHallTo1F", [7432, 1000], goal={"box": _BOX_1F_HOME, "require_control": True}, timeout=900),
    *_mom_rest("BackPreFrank"),
    _walk("PreFrankExitSouth", [7600, 372], tol=16, timeout=800),
    _walk("PreFrankExitHome", [7800, 336], goal={"box": _BOX_YARD, "require_control": True}, timeout=2000),
    # Now Lv5 + Tee Ball Bat + Baseball Cap + 4 Hamburgers + Full HP/PP -> Arcade & Frank in ONE trip!
    _walk("ToOnettArcade", [1576, 1736], goal={"box": _BOX_ONETT_ARCADE, "require_control": True}, timeout=10000, avoid_enemies=True, flee_trash=True),
    _walk("StepIntoArcade", [7940, 712], tol=8, astar=False, timeout=400),
    _talk("FightGuardShark", 1, [7824, 696], r=12, face=0, button="A", choices=[1], goal={"flag": FLG_ONET_GUARDSHARK_DISAPPEAR, "require_control": True}, timeout=4000),
    _heal("HealBeforeFrank", min_hp_ratio=0.85),
    _walk("ExitArcadeBack", [7820, 680], goal={"box": _BOX_FRANK_YARD, "require_control": True}, timeout=1000),
    _talk("DefeatFrankAndMk2", 146, [1616, 1624], r=14, face=0, button="A", goal={"flag": FLG_WIN_FRANK, "require_control": True}, timeout=8000, pin="OnettAfterFrank"),
    _walk("ReturnArcadeBack", [1584, 1680], goal={"box": _BOX_ONETT_ARCADE, "require_control": True}, timeout=1000),
    _walk("ExitArcadeFront", [7984, 712], goal={"box": _BOX_ONETT_TOWN, "require_control": True}, timeout=1200),
    _walk("CityHallApproachWest", [1588, 1464], tol=14, timeout=1500),
    _walk("CityHallCorridor", [1620, 1400], tol=14, timeout=800),
    _walk("ToCityHall", [1656, 1328], goal={"box": _BOX_CITYHALL_1F, "require_control": True}, timeout=3500),
    _walk("CityHall1FTo2F", [7688, 616], goal={"box": _BOX_CITYHALL_2F, "require_control": True}, timeout=1200),
    _walk("CityHall2FTo3F", [7688, 872], goal={"box": _BOX_CITYHALL_3F, "require_control": True}, timeout=1000),
    _walk("WalkPirkleUp", [7740, 218], tol=5, astar=False, timeout=400),
    _walk("WalkPirkleRight", [7816, 218], tol=6, astar=False, timeout=400),
    _walk("WalkToPirkleDesk", [7872, 226], tol=8, astar=False, timeout=400),
    _talk("TalkMayorPirkle", 86, [7872, 224], r=28, face=0, button="A", choices=[0], goal={"flag": FLG_KEY_TABIGOYA, "item": ITEM_KEY_TO_THE_SHACK, "require_control": True}, timeout=2400, pin="OnettKeyToShack"),
    _walk("LeavePirkleMid", [7816, 232], tol=8, astar=False, timeout=400),
    _walk("LeavePirkleLeft", [7740, 218], tol=6, astar=False, timeout=400),
    _walk("CityHall3FTo2F", [7688, 232], goal={"box": _BOX_CITYHALL_2F, "require_control": True}, timeout=1000),
    _walk("CityHall2FTo1F", [7856, 872], goal={"box": _BOX_CITYHALL_1F, "require_control": True}, timeout=1000),
    _walk("ExitCityHall", [8048, 616], goal={"box": _BOX_ONETT_TOWN, "require_control": True}, timeout=1200),
]


# Chapter 2: Prep -> Entertainer's Shack -> Giant Step -> Titanic Ant -> Sanctuary #1 -> Return to Onett
GIANT_STEP_ROUTE: list[dict[str, Any]] = [
    _walk("ToDrugstorePreGian", [1600, 1128], goal={"box": _BOX_ONETT_DRUG, "require_control": True}, timeout=2500),
    _walk("StepIntoDrugPreGian", [7872, 1512], tol=6, astar=False, timeout=300),
    _drop("DropCookiesPreGian", [ITEM_COOKIE]),
    _atm("WithdrawPreGianATM", 12, [7784, 1482], min_cash=180, r=15, face=0, button="L"),
    _walk("WalkOnettClerk2", [7872, 1496], tol=4, astar=False, timeout=400),
    _shop("BuyCheapBracelet", 0, [7872, 1494], buy=[ITEM_CHEAP_BRACELET], equip=True, sell_old=True, r=10),
    _walk("ExitDrugPreGian", [7920, 1512], goal={"box": _BOX_ONETT_TOWN, "require_control": True}, timeout=1000),
    _walk("ToBurgerPreGian", [1736, 1128], goal={"box": _BOX_ONETT_BURGER, "require_control": True}, timeout=1200),
    _walk("ClearBurgerDoor3", [7620, 496], tol=8, astar=False, timeout=200),
    _walk("StepIntoBurger3", [7560, 466], tol=4, timeout=600),
    _shop("BuyBurgersPreGian", 0, [7560, 464], buy_up_to={ITEM_HAMBURGER: 6}, equip=False, sell_old=False, has_buy_sell=False, r=10),
    _walk("ExitBurgerPreGian", [7668, 488], goal={"box": _BOX_ONETT_TOWN, "require_control": True}, timeout=2000),
    _walk("PreGianEnterHome", [2656, 336], goal={"box": _BOX_1F_HOME, "require_control": True}, timeout=5000, avoid_enemies=True),
    _talk("MomPreGianHeal", 14, [7584, 344], r=18, face=None, button="L", goal={"box": [7950, 1020, 8190, 1180], "require_control": True}, timeout=1800),
    _walk("PreGianBedToHall", [7968, 1104], goal={"box": _BOX_2F_HALL, "require_control": True}, timeout=900),
    _walk("PreGianHallTo1F", [7432, 1000], goal={"box": _BOX_1F_HOME, "require_control": True}, timeout=900),
    *_mom_rest("BackPreGian"),
    _walk("PreGianExitHome", [7800, 336], goal={"box": _BOX_YARD, "require_control": True}, timeout=2000),
    _walk("WalkToShackDoor", [1456, 576], tol=8, timeout=5000, avoid_enemies=True),
    _use_item("UnlockShackDoor", ITEM_KEY_TO_THE_SHACK, to=[1456, 576], face=0, goal={"flag": FLG_OPEN_TABIGOYA, "require_control": True}, timeout=1500),
    _walk("EnterShack", [1448, 568], goal={"box": _BOX_SHACK_INT, "require_control": True}, timeout=800),
    _walk("ExitShackBack", [6952, 1480], goal={"box": _BOX_SHACK_NORTH, "require_control": True}, timeout=1000),
    _walk("ApproachGiantStep", [1424, 512], tol=6, timeout=800),
    _walk("EnterGiantStep", [1424, 492], astar=False, goal={"box": _BOX_GIAN_B1, "require_control": True}, timeout=600, pin="GiantStepEntry"),
    _walk("StepIntoGiantStepGrind", [2720, 8608], tol=8, astar=False, timeout=300),
    {
        "id": "GrindGiantStepLv8", "kind": "grind", "min_level": 10, "box": _BOX_GIAN_B1,
        "patrol": [[2540, 8576], [2180, 8560], [2020, 8560]], "min_pp": 6, "timeout": 240000,
        "refill_steps": [
            {**_walk("GianRefillExitCave", [2768, 8608], goal={"box": _BOX_SHACK_NORTH, "require_control": True}, timeout=6000, avoid_enemies=True, flee_trash=True), "only_if_box": _BOX_GIAN_B1},
            {**_walk("GianRefillShackIn", [1456, 544], goal={"box": _BOX_SHACK_INT, "require_control": True}, timeout=1200), "only_if_box": _BOX_SHACK_NORTH},
            {**_walk("GianRefillShackOut", [7096, 1488], goal={"box": _BOX_SHACK_SOUTH, "require_control": True}, timeout=1000), "only_if_box": _BOX_SHACK_INT},
            _walk("GianRefillEnterHome", [2656, 336], goal={"box": _BOX_1F_HOME, "require_control": True}, timeout=5000, avoid_enemies=True, flee_trash=True),
            _talk("GianRefillMom", 14, [7584, 344], r=18, face=None, button="L", goal={"box": [7950, 1020, 8190, 1180], "require_control": True}, timeout=1800),
            _walk("GianRefillBedToHall", [7968, 1104], goal={"box": _BOX_2F_HALL, "require_control": True}, timeout=900),
            _walk("GianRefillHallTo1F", [7432, 1000], goal={"box": _BOX_1F_HOME, "require_control": True}, timeout=900),
            _walk("GianRefillExitHome", [7800, 336], goal={"box": _BOX_YARD, "require_control": True}, timeout=2000),
            _walk("GianRefillReenterShack", [1448, 568], goal={"box": _BOX_SHACK_INT, "require_control": True}, timeout=5000, avoid_enemies=True, flee_trash=True),
            _walk("GianRefillReexitShack", [6952, 1480], goal={"box": _BOX_SHACK_NORTH, "require_control": True}, timeout=1000),
            _walk("GianRefillApproachCave", [1424, 512], tol=6, timeout=800),
            _walk("GianRefillEnterCave", [1424, 492], astar=False, goal={"box": _BOX_GIAN_B1, "require_control": True}, timeout=600),
            _walk("GianRefillStepIn", [2720, 8608], tol=8, astar=False, timeout=300),
        ],
    },
    _walk("PostGrindExitCave", [2768, 8608], goal={"box": _BOX_SHACK_NORTH, "require_control": True}, timeout=4000),
    _walk("PostGrindShackIn", [1456, 544], goal={"box": _BOX_SHACK_INT, "require_control": True}, timeout=1200),
    _walk("PostGrindShackOut", [7096, 1488], goal={"box": _BOX_SHACK_SOUTH, "require_control": True}, timeout=1000),
    _walk("ToDrugPostGrind", [1600, 1128], goal={"box": _BOX_ONETT_DRUG, "require_control": True}, timeout=4500, avoid_enemies=True),
    _walk("StepIntoDrugPostGrind", [7872, 1512], tol=6, astar=False, timeout=300),
    _atm("WithdrawPostGrindATM", 12, [7784, 1482], min_cash=110, r=15, face=0, button="L"),
    _walk("ExitDrugPostGrind", [7920, 1512], goal={"box": _BOX_ONETT_TOWN, "require_control": True}, timeout=1000),
    _walk("ToBurgerPostGrind", [1736, 1128], goal={"box": _BOX_ONETT_BURGER, "require_control": True}, timeout=1200),
    _walk("ClearBurgerDoor3b", [7620, 496], tol=8, astar=False, timeout=200),
    _walk("StepIntoBurger3b", [7560, 466], tol=4, timeout=600),
    _shop("BuyBurgersPostGrind", 0, [7560, 464], buy_up_to={ITEM_HAMBURGER: 7}, equip=False, sell_old=False, has_buy_sell=False, r=10),
    _walk("ExitBurgerPostGrind", [7668, 488], goal={"box": _BOX_ONETT_TOWN, "require_control": True}, timeout=2000),
    _walk("PostGrindEnterHome", [2656, 336], goal={"box": _BOX_1F_HOME, "require_control": True}, timeout=4500, avoid_enemies=True),
    _talk("MomPostGrindHeal", 14, [7584, 344], r=18, face=None, button="L", goal={"box": [7950, 1020, 8190, 1180], "require_control": True}, timeout=1800),
    _walk("PostGrindBedToHall", [7968, 1104], goal={"box": _BOX_2F_HALL, "require_control": True}, timeout=900),
    _walk("PostGrindHallTo1F", [7432, 1000], goal={"box": _BOX_1F_HOME, "require_control": True}, timeout=900),
    *_mom_rest("BackPostGrind"),
    _walk("PostGrindExitHome", [7800, 336], goal={"box": _BOX_YARD, "require_control": True}, timeout=2000),
    _walk("ReenterShackLv8", [1448, 568], goal={"box": _BOX_SHACK_INT, "require_control": True}, timeout=4000),
    _walk("ReexitShackBackLv8", [6952, 1480], goal={"box": _BOX_SHACK_NORTH, "require_control": True}, timeout=1000),
    _walk("ApproachGiantStepLv8", [1424, 512], tol=6, timeout=800),
    _walk("EnterGiantStepLv8", [1424, 492], astar=False, goal={"box": _BOX_GIAN_B1, "require_control": True}, timeout=600, pin="GiantStepLv8"),
    _walk("StepIntoGiantStepLv8", [2720, 8608], tol=8, astar=False, timeout=200, flee_trash=True),
    _walk("GiantStepToBalcony", [2252, 8048], goal={"box": _BOX_GIAN_CLIFF, "require_control": True}, timeout=24000, avoid_enemies=True, flee_trash=True),
    _walk("CliffToUpperCave", [1064, 464], goal={"box": _BOX_GIAN_UPPER, "require_control": True}, timeout=2500),
    _heal("HealBeforeUpperCave", min_hp_ratio=0.90),
    _walk("UpperCaveToTunnel", [2028, 8080], goal={"box": _BOX_GIAN_TUNNEL, "require_control": True}, timeout=7000, avoid_enemies=True, flee_trash=True, pin="GiantStepTunnel"),
    _walk("GiantStepTunnelWalk", [5940, 2504], tol=10, astar=False, timeout=4000, avoid_enemies=False, flee_trash=True),
    _walk("GiantStepTunnelToBoss", [5924, 2496], astar=False, goal={"box": _BOX_GIAN_BOSS, "require_control": True}, timeout=6000, flee_trash=True),
    _walk("ClimbToTitanicAnt", [1088, 2168], tol=16, timeout=6000, avoid_enemies=True, flee_trash=True),
    _heal("HealBeforeTitanicAnt", min_hp_ratio=0.90),
    _talk("DefeatTitanicAnt", 209, [1088, 2152], r=18, face=0, button="A", goal={"flag": FLG_WIN_GIAN_BOSS, "require_control": True}, timeout=12000, pin="GiantStepBossWon"),
    _walk("EnterGiantStepSanct", [1084, 2128], goal={"box": _BOX_GIAN_SANCT, "require_control": True}, timeout=1200),
    _walk("TriggerGiantStepMelody", [1208, 384], goal={"flag": FLG_POWR_GIAN, "require_control": True}, timeout=3000, pin="GiantStepDone"),
    _walk("ApproachSanctExit", [1102, 318], tol=6, timeout=800),
    _walk("ExitSanctToBossRm", [1100, 300], astar=False, goal={"box": _BOX_GIAN_BOSS, "require_control": True}, timeout=800),
    _walk("ExitBossRmToTunnel", [1136, 2504], goal={"box": _BOX_GIAN_TUNNEL, "require_control": True}, timeout=4500, flee_trash=True),
    _walk("ExitTunnelToUpper", [6076, 2504], astar=False, goal={"box": _BOX_GIAN_UPPER, "require_control": True}, timeout=4500, flee_trash=True),
    _walk("ExitUpperToCliff", [1928, 8160], goal={"box": _BOX_GIAN_CLIFF, "require_control": True}, timeout=4500, flee_trash=True),
    _walk("ApproachLowerCave", [1264, 474], tol=4, timeout=1500),
    _walk("CliffToLowerCave", [1264, 452], astar=False, goal={"box": _BOX_GIAN_B1, "require_control": True}, timeout=800),
    _walk("ExitGiantStepCave", [2768, 8608], goal={"box": _BOX_SHACK_NORTH, "require_control": True}, timeout=20000, flee_trash=True),
    _walk("ReenterShackBack", [1456, 544], goal={"box": _BOX_SHACK_INT, "require_control": True}, timeout=2500),
    _walk("ExitShackFront", [7096, 1488], goal={"box": _BOX_SHACK_SOUTH, "require_control": True}, timeout=1000, pin="OnettPostGiantStep"),
]


# Chapter 3: Police Station (5 Cops + Captain Strong) -> Road to Twoson
POLICE_TWOSON_ROUTE: list[dict[str, Any]] = [
    *_mom_rest("BackPolice"),
    _guarded_exit("BackPolice", _BOX_1F_HOME, [7800, 336], _BOX_YARD),
    _walk("ToDrugPrePolice", [1600, 1128], goal={"box": _BOX_ONETT_DRUG, "require_control": True}, timeout=3500),
    _walk("StepIntoDrugPrePolice", [7872, 1512], tol=6, astar=False, timeout=300),
    _atm("WithdrawPrePoliceATM", 12, [7784, 1482], min_cash=135, r=15, face=0, button="L"),
    _walk("ExitDrugPrePolice", [7920, 1512], goal={"box": _BOX_ONETT_TOWN, "require_control": True}, timeout=1000),
    _walk("ToBurgerPrePolice", [1736, 1128], goal={"box": _BOX_ONETT_BURGER, "require_control": True}, timeout=1200),
    _walk("ClearBurgerDoor4", [7620, 496], tol=8, astar=False, timeout=200),
    _walk("StepIntoBurger4", [7560, 466], tol=4, timeout=600),
    _shop("BuyBurgersPrePolice", 0, [7560, 464], buy_up_to={ITEM_HAMBURGER: 9}, equip=False, sell_old=False, has_buy_sell=False, r=10),
    _walk("ExitBurgerPrePolice", [7664, 488], goal={"box": _BOX_ONETT_TOWN, "require_control": True}, timeout=1500),
    _walk("ToPoliceStation", [2016, 1704], goal={"box": _BOX_POLICE_LOBBY, "require_control": True}, timeout=3000),
    _walk("StepIntoPolice", [7168, 392], tol=6, astar=False, timeout=300),
    _talk("DefeatCaptainStrong", 71, [7072, 400], r=14, face=0, button="A", choices=[0], goal={"flag": FLG_ONET_GATEOPEN, "require_control": True}, timeout=24000, pin="OnettGateOpen"),
    _walk("ExitPoliceBackRm", [7640, 208], goal={"box": _BOX_POLICE_HALL, "require_control": True}, timeout=1200),
    _walk("ExitPoliceHall", [8176, 104], goal={"box": _BOX_POLICE_LOBBY, "require_control": True}, timeout=1200),
    _walk("ExitPoliceLobby", [7216, 392], goal={"box": _BOX_ONETT_TOWN, "require_control": True}, timeout=1200),
    # Free full HP/PP rest at Mom's House ($0) so Ness enters Twoson & PRV #1 with 32/32 PP!
    _walk("PostPoliceEnterHome", [2656, 336], goal={"box": _BOX_1F_HOME, "require_control": True}, timeout=8000, avoid_enemies=True, flee_trash=True),
    _talk("MomPostPoliceHeal", 14, [7584, 344], r=18, face=None, button="L", goal={"box": [7950, 1020, 8190, 1180], "require_control": True}, timeout=4500),
    _walk("PostPoliceBedToHall", [7968, 1104], goal={"box": _BOX_2F_HALL, "require_control": True}, timeout=900),
    _walk("PostPoliceHallTo1F", [7432, 1000], goal={"box": _BOX_1F_HOME, "require_control": True}, timeout=900),
    *_mom_rest("BackPostPolice"),
    _walk("PostPoliceExitHome", [7800, 336], goal={"box": _BOX_YARD, "require_control": True}, timeout=2000),
    _walk("WalkOnettToTwoson", [1224, 3200], goal={"flag": FLG_TLPT_TWSN, "box": _BOX_TWOSON_NORTH, "require_control": True}, timeout=18000, avoid_enemies=True, flee_trash=True, pin="TwosonEntry"),
]


# Twoson / Peaceful Rest Valley / Happy Happy Village / Threed bounding boxes
_BOX_TWOSON_TOWN = [1000, 5900, 3660, 7500]
_BOX_TWSN_DEPT_1F = [6900, 7400, 7320, 7580]
_BOX_TWSN_DEPT_2F = [6640, 7200, 6860, 7420]
_BOX_TWSN_DEPT_3F = [6900, 6960, 7240, 7200]
_BOX_TWSN_HOSP = [7700, 8700, 8100, 8880]
_BOX_TWSN_HOTEL = [7480, 7180, 7780, 7360]
_BOX_TWSN_APPLE = [7700, 7820, 7940, 7980]
_BOX_TWSN_PRESCHOOL_1F = [7400, 7440, 7780, 7600]
_BOX_TWSN_PRESCHOOL_2F = [6720, 7700, 6960, 7860]
_BOX_TWSN_THEATER_LOBBY = [7380, 7300, 7720, 7480]
_BOX_TWSN_THEATER_AUD = [6680, 8520, 7180, 8700]
_BOX_TWSN_THEATER_DRESS = [8000, 7460, 8240, 7620]
_BOX_TWSN_THEATER_OFFICE = [7480, 7580, 7720, 7740]
_BOX_PRV_TUNNEL_A = [6880, 9980, 7200, 10120]
_BOX_PRV_TUNNEL_B = [7380, 9980, 7980, 10140]
_BOX_PRV = [4200, 1000, 6040, 2320]
_BOX_HHV_CAVE = [4820, 2420, 5420, 2580]
_BOX_HHV_TOWN = [3460, 7500, 4240, 8240]
_BOX_HHV_DRUG = [7020, 1680, 7200, 1840]
_BOX_HHV_INN = [7000, 1560, 7200, 1700]
_BOX_CABIN_CAVE = [3800, 3320, 4400, 3480]
_BOX_CABIN_EXT = [5740, 1040, 6020, 1380]
_BOX_CABIN_INT = [6920, 9740, 7140, 9900]
_BOX_HQ_MAIN = [7460, 2240, 8140, 2400]
_BOX_HQ_RECEP = [7900, 1660, 8200, 1820]
_BOX_HQ_BOSS = [7400, 1840, 7640, 2020]
_BOX_THREED_TOWN = [5000, 8500, 6100, 9800]


# Chapter 4: Twoson -> Apple Kid -> Pencil Eraser -> Happy Happy Village -> Carpainter -> Paula -> Chaos Theater -> Threed
TWOSON_THREED_ROUTE: list[dict[str, Any]] = [
    # 0. Cure Mushroomization at Twoson Hospital if afflicted (free +$50!)
    _heal("HealOnTwosonEntry", min_hp_ratio=0.50),
    {**_walk("ToTwosonHospCure", [2264, 6248], goal={"box": _BOX_TWSN_HOSP, "require_control": True}, timeout=5000, avoid_enemies=True, flee_trash=True), "only_if_mushroom": True},
    {**_talk("CureMushroomTwoson", 265, [7768, 8804], r=13, face=0, button="A", choices=[0], goal={"not_mushroom": True, "require_control": True}, timeout=3000), "only_if_mushroom": True},
    {**_walk("ExitTwosonHospCure", [8048, 8804], goal={"box": _BOX_TWOSON_TOWN, "require_control": True}, timeout=1500), "only_if_mushroom": False},
    # 1. Twoson Dept Store ATM ($610) + early Teddy Bear ($178) to tank PRV #1 & #2
    _walk("ToTwosonDept", [1680, 6536], goal={"box": _BOX_TWSN_DEPT_1F, "require_control": True}, timeout=4000, avoid_enemies=True, flee_trash=True),
    _atm("WithdrawTwosonATM", 286, [7032, 7464], min_cash=485, r=13, face=0, button="L"),
    # Twoson phone (dept store 1F): wipes respawn here instead of Onett.
    # The receiver only answers from the lower left; nearer the middle a bystander takes the check.
    _walk("TwosonPhoneBelow", [6992, 7504], tol=4, timeout=1200),
    _walk("TwosonPhoneUp", [7000, 7480], tol=4, astar=False, timeout=600),
    _walk("TwosonPhoneLeft", [6984, 7480], tol=4, astar=False, timeout=600),
    _phone_save("SaveTwoson", 287, [6992, 7472], face=None),
    _walk("EarlyBearToRedEsc1", [6960, 7528], tol=8, timeout=1200),
    _walk("EarlyBearUp2F", [6936, 7528], astar=False, goal={"box": _BOX_TWSN_DEPT_2F, "require_control": True}, timeout=1000),
    _walk("EarlyBearToRedEsc2", [6796, 7304], tol=6, timeout=1000),
    _walk("EarlyBearUp3F", [6820, 7304], astar=False, goal={"box": _BOX_TWSN_DEPT_3F, "require_control": True}, timeout=1000),
    _walk("ApproachEarlyBear", [7024, 7044], tol=4, timeout=600),
    _walk("StepToEarlyBear", [7024, 7040], tol=4, astar=False, timeout=200),
    _shop("BuyTeddyBearEarly", 295, [7024, 7016], buy=[ITEM_TEDDY_BEAR], equip=False, sell_old=False, r=28, face=0, button="A", timeout=3500),
    _walk("EarlyBearDown2F", [6944, 7128], goal={"box": _BOX_TWSN_DEPT_2F, "require_control": True}, timeout=1500),
    _walk("ApproachEarlyBurger", [6568, 7312], tol=4, timeout=1500),
    _shop("BuyBurgerAppleKid", 291, [6568, 7288], buy_up_to={ITEM_HAMBURGER: 3}, equip=False, sell_old=False, has_buy_sell=False, r=28, face=0, button="A", timeout=2500),
    _walk("EarlyBearDown1F", [6808, 7352], goal={"box": _BOX_TWSN_DEPT_1F, "require_control": True}, timeout=1500),
    _dept_fund("BackDept"),
    _walk("ExitTwosonDept", [7264, 7512], goal={"box": _BOX_TWOSON_TOWN, "require_control": True}, timeout=1200, pin="TwosonFunded"),
    # Hotel rest ($50) before PRV #1: without PP, Lv11 Ness dies in the valley and on the Burglin road.
    {**_walk("EnterHotelPrePRV1", [1368, 6512], goal={"box": _BOX_TWSN_HOTEL, "require_control": True}, avoid_enemies=True, flee_trash=True, timeout=4000), "only_if_cash": 50},
    {**_walk("StepHotelPrePRV1", [7680, 7272], tol=6, astar=False, timeout=300), "only_if_box": _BOX_TWSN_HOTEL},
    {**_talk("RestHotelPrePRV1", 0, [7576, 7242], r=10, face=0, button="A", choices=[0], goal={"hp_full": True, "pp_full": True, "require_control": True}, timeout=3500), "only_if_box": _BOX_TWSN_HOTEL},
    {**_walk("HotelRoomPrePRV1", [7408, 7784], goal={"box": [7200, 8220, 7680, 8420], "require_control": True}, timeout=1200), "only_if_box": [7150, 7700, 7450, 7900]},
    {**_walk("HotelHallPrePRV1", [7632, 8360], goal={"box": [7400, 7180, 7780, 7360], "require_control": True}, timeout=1500), "only_if_box": [7200, 8220, 7680, 8420]},
    {**_walk("ExitHotelPrePRV1", [7732, 7272], goal={"box": _BOX_TWOSON_TOWN, "require_control": True}, timeout=2000), "only_if_box": [7400, 7180, 7780, 7360]},
    # 2. Apple Kid: feed food + invest $200 + get Receiver Phone from Mouse
    _walk("WalkToAppleKidRoad", [2160, 7200], tol=24, avoid_enemies=True, flee_trash=True, timeout=5000),
    _walk("WalkToAppleKidPath", [1920, 7380], tol=16, avoid_enemies=True, flee_trash=True, timeout=4000),
    _walk("ToAppleKidHouse", [1912, 7344], goal={"box": _BOX_TWSN_APPLE, "require_control": True}, avoid_enemies=True, flee_trash=True, timeout=3000),
    _walk("ApproachAppleKidWest", [7792, 7888], tol=6, timeout=800),
    {**_talk("FeedAndFundAppleKid", 221, [7800, 7880], r=11, face=None, button="A", choices=[0, 0, 0], give_item=[ITEM_HAMBURGER, ITEM_BREAD_ROLL, ITEM_COOKIE, ITEM_BANANA], goal={"flag": FLG_TWSN_APPLE_THANKS, "require_control": True}, timeout=4000), "track_npc": True},
    _walk("WalkToAppleMouse", [7866, 7916], tol=8, timeout=1000),
    _talk("GetReceiverPhone", 222, [7880, 7916], r=22, face=2, button="A", goal={"flag": FLG_ITEM_PHONE, "item": ITEM_RECEIVER_PHONE, "require_control": True}, timeout=2000),
    _walk("ExitAppleKidHouse", [7888, 7912], goal={"box": _BOX_TWOSON_TOWN, "require_control": True}, timeout=1200, pin="TwosonAppleFunded"),
    # 3. Peaceful Rest Valley -> Discover Pencil Statue -> Return for Apple Kid Phone Call -> Pencil Eraser
    _walk("EnterPRVTunnelA", [3632, 7104], goal={"box": _BOX_PRV_TUNNEL_A, "require_control": True}, avoid_enemies=True, flee_trash=True, timeout=12000),
    _walk("PRVTunnelAToB", [7152, 10056], goal={"box": _BOX_PRV_TUNNEL_B, "require_control": True}, flee_trash=True, timeout=10000),
    _heal("HealPRVTunnelB", min_hp_ratio=0.80),
    _walk("PRVTunnelBToPRV", [7920, 10056], goal={"box": _BOX_PRV, "require_control": True}, flee_trash=True, timeout=10000),
    _heal("HealOnPRVEntry", min_hp_ratio=0.80),
    _walk("DiscoverPencilStatue", [4648, 1480], goal={"flag": FLG_TWSN_TACO_DISCOVER, "require_control": True}, flee_trash=True, timeout=12000),
    _heal("HealBeforePRVReturn", min_hp_ratio=0.80),
    _walk("ReturnToPRVTunnelB", [4276, 2240], goal={"box": _BOX_PRV_TUNNEL_B, "require_control": True}, flee_trash=True, timeout=12000),
    _heal("HealInPRVReturn", min_hp_ratio=0.80),
    _walk("PRVReturnBToA", [7432, 10072], goal={"box": _BOX_PRV_TUNNEL_A, "require_control": True}, flee_trash=True, timeout=9000),
    _walk("PRVReturnToTwoson", [6920, 10056], goal={"flag": FLG_TWSN_CHAOSAPPLE_APPEAR, "box": _BOX_TWOSON_TOWN, "require_control": True}, flee_trash=True, timeout=6000, pin="TwosonPhoneAnswered"),
    _walk("StepAwayFromPRVTunnel", [3584, 7104], tol=10, astar=False, timeout=400),
    # Stay south of y=6970 when heading to Burglin Park Apple Kid so Everdred roof does NOT fire!
    # A wipe on this road respawns at the dept store: walk back without replaying PRV.
    *_dept_rest("BackBurglin"),
    _walk("BackBurglinRoad", [1960, 7120], tol=24, avoid_enemies=True, flee_trash=True, timeout=16000),
    _heal("HealBeforeBurglinWalk", min_hp_ratio=0.85),
    _walk("WalkSouthToBurglin", [1312, 7120], tol=18, avoid_enemies=True, flee_trash=True, timeout=10000, pin="BurglinApproach"),
    _talk("GetPencilEraser", 336, [1312, 7084], r=13, face=0, button="A", goal={"item": ITEM_PENCIL_ERASER, "require_control": True}, timeout=2500, pin="TwosonPencilEraser"),
    _shop("BuyBananasBurglin", 318, [1440, 7040], buy_up_to={ITEM_BANANA: 4}, equip=False, sell_old=False, r=24, face=None, button="L", timeout=2000),
    _heal("HealAfterBananas", min_hp_ratio=0.90),
    # Walk east out of Burglin Park (staying south of Everdred!), grind to Lv12 (Lv11 dies in PRV/HHV), then cure Mushroom (+$50)!
    # Money is soft: later shops and rests take what the bank has; soft_after ends the wait.
    _walk("LeaveBurglinEast", [1960, 7120], tol=20, avoid_enemies=True, flee_trash=True, timeout=3000),
    *_dept_rest("BackGrind"),
    _walk("BackGrindPatrol", [1960, 7120], tol=24, avoid_enemies=True, flee_trash=True, timeout=16000),
    {
        "id": "GrindPRVPrep", "kind": "grind", "min_level": 12, "min_money": 250, "soft_after": 90000,
        "patrol": [[1960, 7120], [2780, 7120]], "min_pp": 10, "refill_min_cash": 50,
        "refill_on_mushroom": True, "timeout": 240000,
        "refill_steps": [
            _heal("GrindRefillPreHeal", min_hp_ratio=0.90),
            {**_walk("GrindRefillHospRoad", [1800, 6300], tol=24, avoid_enemies=True, flee_trash=True, timeout=7000), "only_if_mushroom": True},
            {**_walk("GrindRefillToHosp", [2264, 6248], goal={"box": _BOX_TWSN_HOSP, "require_control": True}, avoid_enemies=True, flee_trash=True, timeout=6000), "only_if_mushroom": True},
            {**_talk("GrindRefillCureMush", 265, [7768, 8804], r=13, face=0, button="A", choices=[0], goal={"not_mushroom": True, "require_control": True}, timeout=3000), "only_if_box": _BOX_TWSN_HOSP},
            {**_walk("GrindRefillExitHosp", [8048, 8804], goal={"box": _BOX_TWOSON_TOWN, "require_control": True}, timeout=1500), "only_if_box": _BOX_TWSN_HOSP},
            {**_walk("GrindRefillMainRoad", [1800, 6540], tol=24, avoid_enemies=True, flee_trash=True, timeout=6000), "only_if_cash": 50},
            {**_walk("GrindRefillEnterHotel", [1368, 6512], goal={"box": _BOX_TWSN_HOTEL, "require_control": True}, avoid_enemies=True, flee_trash=True, timeout=8000), "only_if_cash": 50},
            {**_walk("GrindRefillStepHotel", [7680, 7272], tol=6, astar=False, timeout=300), "only_if_box": _BOX_TWSN_HOTEL},
            {**_talk("GrindRefillRestHotel", 0, [7576, 7242], r=10, face=0, button="A", choices=[0], goal={"hp_full": True, "pp_full": True, "require_control": True}, timeout=3500), "only_if_box": _BOX_TWSN_HOTEL},
            {**_walk("GrindRefillHotelHall", [7408, 7784], goal={"box": [7200, 8220, 7680, 8420], "require_control": True}, timeout=1200), "only_if_box": [7150, 7700, 7450, 7900]},
            {**_walk("GrindRefillHotelLobby", [7632, 8360], goal={"box": [7400, 7180, 7780, 7360], "require_control": True}, timeout=1500), "only_if_box": [7200, 8220, 7680, 8420]},
            {**_walk("GrindRefillExitHotel", [7732, 7272], goal={"box": _BOX_TWOSON_TOWN, "require_control": True}, timeout=2000), "only_if_box": [7400, 7180, 7780, 7360]},
            _walk("GrindRefillBackRoad", [1800, 6540], tol=24, avoid_enemies=True, flee_trash=True, timeout=5000),
            _walk("GrindRefillBackPatrol", [2360, 7120], tol=24, avoid_enemies=True, flee_trash=True, timeout=8000),
        ],
    },
    {**_walk("TwosonRoadToHosp2", [1800, 6300], tol=24, avoid_enemies=True, flee_trash=True, timeout=7000), "only_if_mushroom": True},
    {**_walk("ToTwosonHospCure2", [2264, 6248], goal={"box": _BOX_TWSN_HOSP, "require_control": True}, avoid_enemies=True, flee_trash=True, timeout=6000), "only_if_mushroom": True},
    {**_talk("CureMushroomTwoson2", 265, [7768, 8804], r=13, face=0, button="A", choices=[0], goal={"not_mushroom": True, "require_control": True}, timeout=3000), "only_if_mushroom": True},
    {**_walk("ExitTwosonHospCure2", [8048, 8804], goal={"box": _BOX_TWOSON_TOWN, "require_control": True}, timeout=1500), "only_if_mushroom": False},
    # Withdraw bank cash, buy a fresh Teddy Bear ($178) on 3F if >=$228 plus up to 7 Hamburgers ($14 each), buy Hamburgers ($42) on 2F if >=$92, then rest at Twoson Hotel ($50) before PRV #2!
    _walk("TwosonToDept2", [1800, 6540], tol=24, avoid_enemies=True, flee_trash=True, timeout=4000),
    _walk("DeptForBear1F", [1680, 6536], goal={"box": _BOX_TWSN_DEPT_1F, "require_control": True}, timeout=2500),
    _atm("WithdrawTwosonATM2", 286, [7032, 7464], min_cash=310, r=13, face=0, button="L"),
    _walk("DeptBearToRedEsc1", [6960, 7528], tol=8, timeout=1200),
    _walk("DeptBearUp2F", [6936, 7528], astar=False, goal={"box": _BOX_TWSN_DEPT_2F, "require_control": True}, timeout=1000),
    {"id": "DropJunkPrePRV", "kind": "drop", "only_if_cash": 106, "keep_ids": [177, ITEM_SOUND_STONE, ITEM_KEY_TO_THE_SHACK, ITEM_RECEIVER_PHONE, ITEM_PENCIL_ERASER, ITEM_TEDDY_BEAR, ITEM_HAMBURGER], "timeout": 1800},
    {**_walk("DeptBearToRedEsc2", [6796, 7304], tol=6, timeout=1500), "only_if_cash": 228},
    {**_walk("DeptBearUp3F", [6820, 7304], astar=False, goal={"box": _BOX_TWSN_DEPT_3F, "require_control": True}, timeout=1000), "only_if_cash": 228},
    {**_walk("ApproachBearPRV", [7024, 7044], tol=4, timeout=600), "only_if_box": _BOX_TWSN_DEPT_3F},
    {**_walk("StepToBearPRV", [7024, 7040], tol=4, astar=False, timeout=200), "only_if_box": _BOX_TWSN_DEPT_3F},
    {**_shop("BuyTeddyBearPRV", 295, [7024, 7016], buy_up_to={ITEM_TEDDY_BEAR: 1}, equip=False, sell_old=False, r=28, face=0, button="A", timeout=3500), "only_if_box": _BOX_TWSN_DEPT_3F},
    {**_walk("DeptBearDown2F", [6944, 7128], goal={"box": _BOX_TWSN_DEPT_2F, "require_control": True}, timeout=1500), "only_if_box": _BOX_TWSN_DEPT_3F},
    {**_walk("ApproachBurgerPRV", [6568, 7312], tol=4, timeout=1500), "only_if_cash": 92},
    {**_shop("BuyBurgersPRV", 291, [6568, 7288], buy_up_to={ITEM_HAMBURGER: 3}, equip=False, sell_old=False, has_buy_sell=False, r=28, face=0, button="A", timeout=2500), "only_if_cash": 92},
    {**_shop("BuyExtraBurgersPRV", 291, [6568, 7288], buy_up_to={ITEM_HAMBURGER: 5}, equip=False, sell_old=False, has_buy_sell=False, r=28, face=0, button="A", timeout=3500), "only_if_cash": 106},
    {**_walk("DeptBearDown1F", [6808, 7352], goal={"box": _BOX_TWSN_DEPT_1F, "require_control": True}, timeout=2500), "avoid_npcs": True},
    _dept_fund("BackBear"),
    _walk("ExitDeptWithBear", [7264, 7512], goal={"box": _BOX_TWOSON_TOWN, "require_control": True}, timeout=1500, pin="TwosonHasTeddyBear"),
    {**_walk("EnterTwosonHotel", [1368, 6512], goal={"box": _BOX_TWSN_HOTEL, "require_control": True}, avoid_enemies=True, flee_trash=True, timeout=3500), "only_if_cash": 50},
    {**_walk("StepIntoTwosonHotel", [7680, 7272], tol=6, astar=False, timeout=300), "only_if_box": _BOX_TWSN_HOTEL},
    {**_talk("RestTwosonHotel", 0, [7576, 7242], r=10, face=0, button="A", choices=[0], goal={"hp_full": True, "pp_full": True, "require_control": True}, timeout=3500), "only_if_box": _BOX_TWSN_HOTEL},
    {**_walk("Hotel2FRoomToHall", [7408, 7784], goal={"box": [7200, 8220, 7680, 8420], "require_control": True}, timeout=1200), "only_if_box": [7150, 7700, 7450, 7900]},
    {**_walk("Hotel2FHallToLobby", [7632, 8360], goal={"box": [7400, 7180, 7780, 7360], "require_control": True}, timeout=1500), "only_if_box": [7200, 8220, 7680, 8420]},
    {**_walk("ExitTwosonHotel", [7732, 7272], goal={"box": _BOX_TWOSON_TOWN, "require_control": True}, timeout=2000, pin="TwosonRestedForPRV"), "only_if_box": [7400, 7180, 7780, 7360]},
    *_dept_rest("BackPRV"),
    _walk("HotelToEastRoad", [1800, 6540], tol=24, timeout=3000, flee_trash=True),
    # 4. Erase Pencil Statue -> Happy Happy Village -> Shop -> Franklin Badge -> Carpainter -> Paula
    _walk("ReenterPRVTunnelA", [3632, 7104], goal={"box": _BOX_PRV_TUNNEL_A, "require_control": True}, avoid_enemies=True, flee_trash=True, timeout=12000),
    _heal("HealReenterPRVTunnelA", min_hp_ratio=0.90),
    _walk("ReenterPRVTunnelB", [7152, 10056], goal={"box": _BOX_PRV_TUNNEL_B, "require_control": True}, avoid_enemies=True, flee_trash=True, timeout=10000),
    _heal("HealReenterPRVTunnelB", min_hp_ratio=0.80),
    _walk("ReenterPRV", [7920, 10056], goal={"box": _BOX_PRV, "require_control": True}, avoid_enemies=True, flee_trash=True, timeout=10000),
    _heal("HealOnReenterPRV", min_hp_ratio=0.80),
    _walk("WalkToPencilStatue", [4648, 1418], tol=6, avoid_enemies=True, flee_trash=True, timeout=12000),
    _use_item("ErasePencilStatue", ITEM_PENCIL_ERASER, to=[4648, 1410], face=0, goal={"flag": FLG_GRFD_LLPT_TACO_DISAPPEAR, "require_control": True}, timeout=2000),
    _heal("HealAfterPencilErase", min_hp_ratio=0.85),
    _walk("PRVToPinch", [5164, 1256], tol=8, timeout=6000, avoid_enemies=True, flee_trash=True),
    _walk("PRVCrossPinch", [5196, 1248], tol=8, astar=False, timeout=4500, flee_trash=True),
    _walk("PRVEast1", [5376, 1304], tol=24, timeout=14000, avoid_enemies=True, flee_trash=True),
    _heal("HealAfterPRVEast1", min_hp_ratio=0.85),
    _walk("PRVEast2", [5008, 1872], tol=24, timeout=14000, avoid_enemies=True, flee_trash=True),
    _heal("HealAfterPRVEast2", min_hp_ratio=0.85),
    _walk("PRVEast3", [5616, 1184], tol=24, timeout=16000, avoid_enemies=True, flee_trash=True),
    _heal("HealAfterPRVEast3", min_hp_ratio=0.85),
    _walk("PRVToHHVCave", [5960, 1568], goal={"box": _BOX_HHV_CAVE, "require_control": True}, timeout=12000, avoid_enemies=True, flee_trash=True),
    _walk("HHVCaveToTown", [5360, 2504], goal={"flag": FLG_STEP_HAPPY, "box": _BOX_HHV_TOWN, "require_control": True}, timeout=9000, pin="HappyHappyEntry"),
    # HHV Drugstore BEFORE Mountain Cabin (88px east of Cabin Cave): buy Sand Lot Bat + Holmes Hat + Croissants!
    _heal("HealBeforeHHVShop", min_hp_ratio=0.75),
    _walk("ToHHVDrugstore", [4112, 7608], goal={"box": _BOX_HHV_DRUG, "require_control": True}, timeout=6000, avoid_enemies=True, flee_trash=True),
    _walk("StepIntoHHVDrug1", [7104, 1768], tol=6, astar=False, timeout=300),
    _atm("WithdrawHHVATM1", 406, [7016, 1736], min_cash=170, r=13, face=0, button="L"),
    _walk("HHVPhoneBelow", [7042, 1784], tol=8, timeout=1200),
    _phone_save("SaveHHV", 407, [7032, 1776], face=None),
    _walk("ApproachHHVClerk", [7104, 1756], tol=3, timeout=1200),
    _shop("BuyHHVGear", 403, [7104, 1756], buy=[ITEM_SAND_LOT_BAT, ITEM_HOLMES_HAT], equip=True, sell_old=True),
    {**_drop("TrimBurgersForCroissants", [ITEM_HAMBURGER], keep=1), "only_if_cash": 72},
    _walk("WalkHHVFoodClerkPreCabin", [7080, 1754], tol=3, timeout=1200),
    _shop("BuyHHVCroissantsPreCabin", 0, [7080, 1750], buy_up_to={ITEM_CROISSANT: 4}, equip=False, sell_old=False, r=6),
    *_hhv_rest("BackCabin"),
    _walk("ExitHHVDrugstore", [7160, 1768], goal={"box": _BOX_HHV_TOWN, "require_control": True}, timeout=1200),
    # Mountain Cabin -> Franklin Badge -> Pokey's Cultist Ambush (now armed with Sand Lot Bat + Holmes Hat + Croissants!)
    _heal("HealBeforeCabin", min_hp_ratio=0.75),
    _walk("EnterCabinCave", [4024, 7608], goal={"box": _BOX_CABIN_CAVE, "require_control": True}, timeout=6000, avoid_enemies=True, flee_trash=True),
    _walk("CabinCaveToExt", [3848, 3400], goal={"box": _BOX_CABIN_EXT, "require_control": True}, timeout=9000, flee_trash=True),
    _walk("CabinApproach1", [5824, 1256], tol=14, timeout=8000, avoid_enemies=True, flee_trash=True),
    _walk("EnterCabinForBadge", [5816, 1224], astar=False, goal={"box": _BOX_CABIN_INT, "require_control": True}, timeout=1200),
    {"id": "DropJunkForBadge", "kind": "drop", "max_items": 13, "keep_ids": [177, ITEM_SOUND_STONE, ITEM_KEY_TO_THE_SHACK, ITEM_RECEIVER_PHONE, ITEM_PENCIL_ERASER, ITEM_TEDDY_BEAR, ITEM_TEE_BALL_BAT, ITEM_SAND_LOT_BAT, ITEM_BASEBALL_CAP, ITEM_HOLMES_HAT, ITEM_CHEAP_BRACELET, ITEM_CROISSANT, ITEM_HAMBURGER], "timeout": 1200},
    {"id": "FreeOneSlotForBadge", "kind": "drop", "max_items": 13, "items": [ITEM_HAMBURGER, ITEM_CROISSANT], "timeout": 1200},
    _talk("GetFranklinBadge", 436, [7000, 9816], r=18, face=0, button="A", goal={"flag": FLG_ITEM_FRANKLINBADGE, "item": ITEM_FRANKLIN_BADGE, "require_control": True}, timeout=2400, pin="HasFranklinBadge"),
    _heal("HealBeforeAmbush", min_hp_ratio=0.90),
    _walk("ExitCabinWithBadge", [7088, 9832], goal={"box": _BOX_CABIN_EXT, "require_control": True}, timeout=1500),
    _walk("CabinReturnApproach1", [5944, 1120], tol=16, timeout=8000, flee_trash=False),
    _heal("HealBeforeReturnCave", min_hp_ratio=0.80),
    _walk("ReturnCabinCave", [5936, 1096], astar=False, goal={"box": _BOX_CABIN_CAVE, "require_control": True}, timeout=1500),
    _walk("ReturnToHHV", [4336, 3400], goal={"box": _BOX_HHV_TOWN, "require_control": True}, timeout=9000, flee_trash=True),
    # Withdraw HHV Inn cash (drugstore is 88px east of Cabin Cave exit) -> HHV Inn (full HP/PP & Cold cure) -> Cultist HQ
    _walk("ToHHVDrugForInn", [4112, 7608], goal={"box": _BOX_HHV_DRUG, "require_control": True}, timeout=3000),
    _walk("StepIntoHHVDrugForInn", [7104, 1768], tol=6, astar=False, timeout=300),
    _atm("WithdrawHHVInnATM", 406, [7016, 1736], min_cash=60, r=13, face=0, button="L"),
    _walk("ExitHHVDrugForInn", [7160, 1768], goal={"box": _BOX_HHV_TOWN, "require_control": True}, timeout=1200),
    _walk("ToHHVInn", [3664, 8120], goal={"box": _BOX_HHV_INN, "require_control": True}, timeout=6000, avoid_enemies=True, flee_trash=True),
    {**_talk("RestHHVInn", 408, [7088, 1636], r=12, face=None, button="A", choices=[0], goal={"hp_full": True, "pp_full": True, "require_control": True}, timeout=3600), "track_npc": True},
    _walk("ExitHHVInn", [7152, 1640], goal={"box": _BOX_HHV_TOWN, "require_control": True}, timeout=1200, pin="HHVRested"),
    _walk("HHVInnToNorthRoad", [3620, 7780], tol=24, timeout=4000, avoid_enemies=True, flee_trash=True),
    # Blue Cultist HQ -> Mr. Carpainter (Franklin Badge reflects Lightning!)
    _walk("EnterCultistHQ", [3832, 7896], goal={"box": _BOX_HQ_MAIN, "require_control": True}, timeout=6000, avoid_enemies=True, flee_trash=True),
    _walk("HQStepIn", [8008, 2344], tol=2, astar=False, timeout=400),
    _walk("HQWalk380", [8008, 2366], tol=1, astar=False, timeout=300),
    _talk("HQMove380", 380, [8008, 2366], r=12, face=4, button="L", timeout=600),
    _walk("HQSouthAisle", [8008, 2404], tol=4, astar=False, timeout=300),
    _walk("HQWestBottom", [7944, 2404], tol=4, astar=False, timeout=400),
    _walk("HQWalk381", [7944, 2386], tol=1, astar=False, timeout=300),
    _talk("HQMove381", 381, [7944, 2386], r=12, face=0, button="L", timeout=600),
    _walk("HQWalk382", [7944, 2368], tol=1, astar=False, timeout=300),
    _talk("HQMove382", 382, [7944, 2368], r=12, face=0, button="L", timeout=600),
    _walk("HQNorthPast382", [7944, 2344], tol=4, astar=False, timeout=300),
    _walk("HQTo384", [7848, 2318], tol=4, timeout=1000),
    _talk("HQMove384", 384, [7848, 2318], r=12, face=4, button="L", timeout=600),
    _walk("HQStepTo387", [7848, 2336], tol=1, astar=False, timeout=300),
    _heal("HealBeforeHQ387", min_hp_ratio=0.85),
    _talk("HQBeat387", 387, [7848, 2336], r=12, face=4, button="L", goal={"flag": FLG_HAPPY_UPRIGHT_3_DISAPPEAR, "require_control": True}, timeout=12000),
    _walk("HQStepPast387", [7848, 2356], tol=4, astar=False, timeout=300),
    _walk("HQMainToRecep", [7520, 2320], goal={"box": _BOX_HQ_RECEP, "require_control": True}, timeout=2500),
    _walk("HQRecepToBoss", [7968, 1744], goal={"box": _BOX_HQ_BOSS, "require_control": True}, timeout=1500, pin="HQBossEntry"),
    _heal("HealBeforeCarpainter", min_hp_ratio=0.90),
    _walk("ApproachCarpainterStairs", [7552, 1936], tol=4, timeout=600),
    _walk("ClimbCarpainterAltar", [7552, 1912], tol=2, astar=False, timeout=300),
    _talk("DefeatMrCarpainter", 376, [7552, 1912], r=14, face=0, button="L", choices=[0], goal={"flag": FLG_WIN_CARPAINTER, "item": ITEM_KEY_TO_THE_CABIN, "require_control": True}, timeout=14000, pin="CarpainterWon"),
    _walk("StepDownCarpainterAltar", [7552, 1952], tol=4, astar=False, timeout=1500),
    _walk("ExitHQBossToRecep", [7456, 1936], goal={"box": _BOX_HQ_RECEP, "require_control": True}, timeout=1500),
    _walk("ExitHQRecepToMain", [8152, 1744], goal={"box": _BOX_HQ_MAIN, "require_control": True}, timeout=1500),
    _walk("ExitHQTo387", [7848, 2356], tol=4, timeout=1500),
    _walk("ExitHQUp384", [7848, 2316], tol=4, astar=False, timeout=400),
    _walk("ExitHQTo382", [7944, 2344], tol=6, timeout=1000),
    _walk("ExitHQSouthBottom", [7944, 2404], tol=4, astar=False, timeout=400),
    _walk("ExitHQEastBottom", [8008, 2404], tol=4, astar=False, timeout=400),
    _walk("ExitHQNorthOut", [8008, 2344], tol=4, astar=False, timeout=400),
    _walk("ExitHQToHHV", [8088, 2320], goal={"box": _BOX_HHV_TOWN, "require_control": True}, timeout=2500),
    # Unlock Cabin & Recruit Paula
    *_hhv_rest("BackPaula"),
    _walk("ReenterCabinCave", [4024, 7608], goal={"box": _BOX_CABIN_CAVE, "require_control": True}, timeout=6000, avoid_enemies=True, flee_trash=True),
    _walk("ReenterCabinExt", [3848, 3400], goal={"box": _BOX_CABIN_EXT, "require_control": True}, timeout=2500),
    _walk("CabinApproach2", [5824, 1256], tol=14, timeout=8000, flee_trash=True),
    _walk("ReenterCabinPaula", [5816, 1224], astar=False, goal={"box": _BOX_CABIN_INT, "require_control": True}, timeout=1200),
    _use_item("UnlockCabinRecruitPaula", ITEM_KEY_TO_THE_CABIN, to=[7000, 9818], face=0, goal={"flag": FLG_POLA_GRFD, "party_min": 2, "require_control": True}, timeout=3000, pin="PaulaRescued"),
    _walk("ExitCabinWithPaula", [7088, 9832], goal={"box": _BOX_CABIN_EXT, "require_control": True}, timeout=1500),
    _walk("CabinReturnApproach2", [5944, 1120], tol=16, timeout=8000, flee_trash=True),
    _walk("BackToCabinCavePaula", [5936, 1096], astar=False, goal={"box": _BOX_CABIN_CAVE, "require_control": True}, timeout=1500),
    _walk("BackToHHVPaula", [4336, 3400], goal={"box": _BOX_HHV_TOWN, "require_control": True}, timeout=2500),
    # Refill cash at HHV Drugstore ATM & rest at HHV Inn so Ness+Paula have full HP/PP for PRV Back!
    _walk("ToHHVDrugPaula", [4112, 7608], goal={"box": _BOX_HHV_DRUG, "require_control": True}, timeout=2000),
    _walk("StepIntoHHVDrugPaula", [7104, 1768], tol=6, astar=False, timeout=300),
    _atm("WithdrawHHVPaulaATM", 406, [7016, 1736], min_cash=180, r=13, face=0, button="L"),
    _walk("WalkHHVClerkPaula", [7104, 1756], tol=3, timeout=1200),
    _shop("BuyHHVHatPaula", 403, [7104, 1756], buy=[ITEM_HOLMES_HAT], equip=True, sell_old=True),
    _walk("WalkHHVFoodClerk", [7080, 1754], tol=3, timeout=1200),
    _shop("BuyHHVCroissants", 0, [7080, 1750], buy_up_to={ITEM_CROISSANT: 3}, equip=False, sell_old=False, r=6),
    _walk("ExitHHVDrugPaula", [7160, 1768], goal={"box": _BOX_HHV_TOWN, "require_control": True}, timeout=1200),
    _walk("HHVDrugToInnRoad", [3620, 8136], tol=24, timeout=3000),
    _walk("ToHHVInnPaula", [3664, 8120], goal={"box": _BOX_HHV_INN, "require_control": True}, timeout=2500),
    {**_talk("RestHHVInnPaula", 408, [7088, 1636], r=12, face=None, button="A", choices=[0], goal={"hp_full": True, "pp_full": True, "require_control": True}, timeout=3600), "track_npc": True},
    _walk("ExitHHVInnPaula", [7152, 1640], goal={"box": _BOX_HHV_TOWN, "require_control": True}, timeout=1200, pin="HHVPaulaRested"),
    _walk("HHVPaulaToNorthRoad", [3550, 7820], tol=24, timeout=2000),
    # 5. Return HHV -> PRV -> Twoson -> Polestar Preschool -> Everdred (Skip Fight!) -> Chaos Theater -> Bus to Threed
    _walk("HHVBackToCave", [3520, 7584], goal={"box": _BOX_HHV_CAVE, "require_control": True}, timeout=6000, avoid_enemies=True, flee_trash=True),
    _walk("HHVCaveBackToPRV", [4872, 2504], goal={"box": _BOX_PRV, "require_control": True}, timeout=2500),
    _walk("PRVBack1", [5616, 1184], tol=24, timeout=8000, avoid_enemies=True, flee_trash=True),
    _heal("HealPRVBack1", min_hp_ratio=0.90),
    _walk("PRVBack2East", [5232, 1944], tol=20, timeout=10000, avoid_enemies=True, flee_trash=True),
    _heal("HealPRVBack2", min_hp_ratio=0.90),
    _walk("PRVBack2a", [5008, 1956], tol=20, timeout=8000, avoid_enemies=False, flee_trash=True),
    _walk("PRVBack2", [5008, 1872], tol=24, timeout=6000, avoid_enemies=True, flee_trash=True),
    _walk("PRVBack3", [5376, 1304], tol=40, timeout=10000, avoid_enemies=True, flee_trash=True, pin="PRVBackHalfway"),
    _heal("HealPRVBack3", min_hp_ratio=0.90),
    _walk("PRVBackToPinch", [5216, 1252], tol=14, timeout=10000, avoid_enemies=True, flee_trash=False),
    _walk("PRVBackCrossPinch", [5156, 1248], tol=6, astar=False, timeout=6000, flee_trash=False, pin="PRVBackWest"),
    _walk("PRVBack4", [4652, 1404], tol=24, timeout=6000, avoid_enemies=True, flee_trash=True),
    _heal("HealPRVBack4", min_hp_ratio=0.90),
    _walk("PRVBackToTunnelB", [4276, 2240], goal={"box": _BOX_PRV_TUNNEL_B, "require_control": True}, timeout=14000, avoid_enemies=True, flee_trash=True),
    _walk("PRVBackBToA", [7432, 10072], goal={"box": _BOX_PRV_TUNNEL_A, "require_control": True}, timeout=9000, flee_trash=True),
    _walk("PRVBackToTwoson", [6920, 10056], goal={"box": _BOX_TWOSON_TOWN, "require_control": True}, timeout=6000, flee_trash=True),
    _walk("StepAwayFromPRVTunnel2", [3584, 7104], tol=10, astar=False, timeout=400, pin="TwosonBackWithPaula"),
    _heal("HealBeforeDeptPaula", min_hp_ratio=0.85),
    _walk("DeptRoadPaula", [1800, 6540], tol=24, avoid_enemies=True, flee_trash=True, timeout=12000),
    _walk("EnterDeptPaula", [1680, 6536], goal={"box": _BOX_TWSN_DEPT_1F, "require_control": True}, timeout=3000),
    _walk("PaulaPhoneBelow", [6992, 7504], tol=4, timeout=1200),
    _walk("PaulaPhoneUp", [7000, 7480], tol=4, astar=False, timeout=600),
    _walk("PaulaPhoneLeft", [6984, 7480], tol=4, astar=False, timeout=600),
    _phone_save("SaveTwosonPaula", 287, [6992, 7472], face=None),
    *_dept_rest("BackWithPaula"),
    # Cure Mushroomization at Twoson Hospital if afflicted in PRV Back (+$50 & clean Polestar/Theater walks!)
    {**_walk("ToTwosonHospCure3", [2264, 6248], goal={"box": _BOX_TWSN_HOSP, "require_control": True}, avoid_enemies=True, flee_trash=True, timeout=12000), "only_if_mushroom": True},
    {**_talk("CureMushroomTwoson3", 265, [7768, 8804], r=13, face=0, button="A", choices=[0], goal={"not_mushroom": True, "require_control": True}, timeout=3000), "only_if_mushroom": True},
    {**_walk("ExitTwosonHospCure3", [8048, 8804], goal={"box": _BOX_TWOSON_TOWN, "require_control": True}, timeout=1500), "only_if_mushroom": False},
    # Revive Paula at Twoson Hospital if she was knocked out in PRV Back (Paula's Dad requires her alive!)
    {**_walk("ToDeptForReviveCash", [1680, 6536], goal={"box": _BOX_TWSN_DEPT_1F, "require_control": True}, avoid_enemies=True, flee_trash=True, timeout=12000), "only_if_paula_dead": True},
    {**_atm("WithdrawReviveCash", 286, [7032, 7464], min_cash=220, r=13, face=0, button="L"), "only_if_paula_dead": True},
    {**_walk("ExitDeptReviveCash", [7264, 7512], goal={"box": _BOX_TWOSON_TOWN, "require_control": True}, timeout=1500), "only_if_paula_dead": True},
    {**_walk("ToTwosonHospRevive", [2264, 6248], goal={"box": _BOX_TWSN_HOSP, "require_control": True}, avoid_enemies=True, flee_trash=True, timeout=12000), "only_if_paula_dead": True},
    {**_walk("WalkToTwosonNurse", [7920, 8804], tol=6, timeout=800), "only_if_paula_dead": True},
    {**_walk("StepToTwosonNurse", [7920, 8784], tol=3, astar=False, timeout=200), "only_if_paula_dead": True},
    {**_talk("RevivePaulaTwoson", 264, [7920, 8784], r=20, face=0, button="L", choices=[0], goal={"paula_alive": True, "require_control": True}, timeout=3000), "only_if_paula_dead": True, "target_char_id": 2},
    {**_talk("CureMushroomTwosonPostRevive", 265, [7768, 8804], r=18, face=0, button="L", choices=[0], goal={"not_mushroom": True, "require_control": True}, timeout=3000), "only_if_mushroom": True, "only_if_box": _BOX_TWSN_HOSP},
    {**_walk("ExitTwosonHospRevive", [8048, 8804], goal={"box": _BOX_TWOSON_TOWN, "require_control": True}, timeout=1500), "only_if_box": _BOX_TWSN_HOSP},
    _walk("EnterPolestar", [2120, 7056], goal={"box": _BOX_TWSN_PRESCHOOL_1F, "require_control": True}, timeout=10000, avoid_enemies=True, flee_trash=True, pin="Polestar1F"),
    _walk("Polestar1FMid", [7696, 7528], tol=8, astar=False, timeout=300),
    _walk("Polestar1FSouth", [7696, 7544], tol=8, astar=False, timeout=300),
    _walk("Polestar1FWest", [7464, 7544], tol=8, astar=False, timeout=1200),
    _walk("Polestar1FStairAlign", [7464, 7528], tol=8, astar=False, timeout=300),
    _walk("Polestar1FTo2F", [7432, 7528], astar=False, goal={"box": _BOX_TWSN_PRESCHOOL_2F, "require_control": True}, timeout=1000),
    _talk("TalkPaulasDad", 217, [6776, 7772], r=18, face=0, button="A", goal={"flag": FLG_POLA, "require_control": True}, timeout=3000, pin="PaulaOfficial"),
    _walk("Polestar2FTo1F", [6896, 7784], goal={"box": _BOX_TWSN_PRESCHOOL_1F, "require_control": True}, timeout=2400),
    _walk("Polestar1FExitSouth", [7464, 7544], tol=8, astar=False, timeout=400),
    _walk("Polestar1FExitEast", [7696, 7544], tol=8, astar=False, timeout=1200),
    _walk("Polestar1FEast", [7700, 7528], tol=8, astar=False, timeout=400),
    _walk("ExitPolestar", [7728, 7528], astar=False, goal={"box": _BOX_TWOSON_TOWN, "require_control": True}, timeout=1200),
    # Trigger Everdred roof with FLG_POLA set -> skips Everdred battle & receives Wad of Bills!
    _walk("GetWadOfBillsFromEverdred", [1352, 6920], goal={"flag": FLG_TWSN_ITEM_TONCHIKI, "item": ITEM_WAD_OF_BILLS, "require_control": True}, timeout=5000, pin="HasWadOfBills"),
    # Rest at Twoson Hotel ($100 for Ness+Paula) right north of Everdred so we enter Threed at FULL HP & PP!
    {**_walk("EnterTwosonHotelPreThreed", [1368, 6512], goal={"box": _BOX_TWSN_HOTEL, "require_control": True}, avoid_enemies=True, flee_trash=True, timeout=3500), "only_if_cash": 100},
    {**_walk("StepTwosonHotelPreThreed", [7680, 7272], tol=6, astar=False, timeout=300), "only_if_box": _BOX_TWSN_HOTEL},
    {**_talk("RestTwosonHotelPreThreed", 0, [7576, 7242], r=10, face=0, button="A", choices=[0], goal={"hp_full": True, "pp_full": True, "require_control": True}, timeout=3500), "only_if_box": _BOX_TWSN_HOTEL},
    {**_walk("Hotel2FRoomPreThreed", [7408, 7784], goal={"box": [7200, 8220, 7680, 8420], "require_control": True}, timeout=1200), "only_if_box": [7150, 7700, 7450, 7900]},
    {**_walk("Hotel2FHallPreThreed", [7632, 8360], goal={"box": [7400, 7180, 7780, 7360], "require_control": True}, timeout=1500), "only_if_box": [7200, 8220, 7680, 8420]},
    {**_walk("ExitTwosonHotelPreThreed", [7732, 7272], goal={"box": _BOX_TWOSON_TOWN, "require_control": True}, timeout=2000), "only_if_box": [7400, 7180, 7780, 7360]},
    # Chaos Theater -> Backstage Pass -> Ticket Taker -> Michiko -> Dressing Room Show -> Pay Poochyfud -> Bus to Threed
    _talk("GetBackstagePass", 329, [2352, 6524], r=18, face=0, button="A", goal={"item": ITEM_BACKSTAGE_PASS, "require_control": True}, timeout=5000),
    _walk("EnterChaosTheater", [2224, 6528], goal={"box": _BOX_TWSN_THEATER_LOBBY, "require_control": True}, timeout=1500),
    _use_item("ShowBackstagePass", ITEM_BACKSTAGE_PASS, to=[7576, 7384], face=0, goal={"flag": FLG_TWSN_FIELD_TONZ_DISAPPEAR, "require_control": True}, timeout=2500),
    _walk("EnterAuditorium", [7564, 7352], goal={"box": _BOX_TWSN_THEATER_AUD, "require_control": True}, timeout=1500, pin="ChaosAuditorium"),
    _walk("AudSouth", [7040, 8668], tol=14, timeout=800),
    _walk("AudWest", [6784, 8668], tol=18, timeout=1500),
    {**_talk("TalkMichiko", 231, [6784, 8620], r=11, button="A", goal={"flag": FLG_TWSN_MICHIKO_THANKYOU, "require_control": True}, timeout=2500), "track_npc": True},
    _walk("EnterDressingRoom", [6728, 8584], goal={"box": _BOX_TWSN_THEATER_DRESS, "require_control": True}, timeout=1500),
    _walk("ExitDressingTriggerShow", [8176, 7528], goal={"flag": FLG_TWSN_CHAOS_STAGE_START, "box": _BOX_TWSN_THEATER_AUD, "require_control": True}, timeout=6000, pin="PostChaosShow"),
    _walk("AudExitSouth", [6792, 8664], tol=3, timeout=1000),
    {**_walk("AudExitEast", [7040, 8664], tol=14, timeout=1500), "avoid_npcs": True},
    _walk("ExitAuditorium", [7120, 8616], goal={"box": _BOX_TWSN_THEATER_LOBBY, "require_control": True}, timeout=2000),
    _walk("LobbyAlignTicketGirl", [7576, 7366], tol=2, astar=False, timeout=300),
    _talk("LobbyPassTicketGirl", 226, [7576, 7366], r=12, face=4, button="A", timeout=800),
    _walk("LobbyStepSouth", [7576, 7416], tol=8, astar=False, timeout=400),
    _walk("EnterBackstageOffice", [7432, 7400], goal={"box": _BOX_TWSN_THEATER_OFFICE, "require_control": True}, timeout=1500),
    # Walk behind Poochyfud's desk on the east side (7600,7624, facing LEFT) because south side is rejected!
    _walk("ApproachPoochyfudCorner", [7616, 7624], tol=4, timeout=1000),
    _walk("ApproachPoochyfudSide", [7600, 7624], tol=4, astar=False, timeout=600),
    _use_item("PayWadOfBills", ITEM_WAD_OF_BILLS, to=[7600, 7624], face=6, goal={"flag": FLG_TWSN_TONZURA_FREE, "require_control": True}, timeout=3000),
    _walk("LeaveDeskCorner", [7624, 7636], tol=6, astar=False, timeout=2000),
    _walk("LeaveDeskOut", [7632, 7656], tol=8, astar=False, timeout=400),
    _walk("ExitBackstageOffice", [7664, 7656], goal={"box": _BOX_TWSN_THEATER_LOBBY, "require_control": True}, timeout=1200),
    _walk("ExitChaosTheater", [7664, 7400], goal={"box": _BOX_TWOSON_TOWN, "require_control": True}, timeout=1200),
    _talk("AskRideToThreed", 320, [2224, 6580], r=12, face=None, button="A", choices=[0], timeout=2500),
    _walk("BusClearEast", [2264, 6556], tol=8, astar=False, timeout=500),
    _walk("BusClearSouth", [2264, 6604], tol=8, astar=False, timeout=500),
    _walk("StepAroundBusSouth", [2176, 6604], tol=8, astar=False, timeout=800),
    _walk("BoardBusToThreed", [2176, 6576], astar=False, goal={"flag": FLG_TLPT_THRK, "box": _BOX_THREED_TOWN, "require_control": True}, timeout=12000, pin="ThreedEntry"),
]


# Chapter 4B: Threed Hotel Ambush -> Jeff in Winters -> Rescue Ness & Paula (FLG_JEFF == 1, unlocks DOOR_ENTRY_285!)
_BOX_THREED_HOTEL_1F = [6600, 9220, 6960, 9420]
_BOX_THREED_HOTEL_2F = [7680, 9220, 8040, 9400]
_BOX_THREED_PRISON = [6700, 9980, 6940, 10140]
_BOX_THREED_TUNNEL_1209 = [6360, 9540, 6700, 9760]
_BOX_SNOWWOOD_DORM = [7140, 1800, 7420, 1960]
_BOX_SNOWWOOD_2F = [7660, 2960, 8040, 3160]
_BOX_SNOWWOOD_1F = [7660, 2460, 8060, 2640]
_BOX_MAXWELL_ROOM = [7720, 1540, 7960, 1700]
_BOX_LOCKER_ROOM = [7160, 1540, 7400, 1700]
_BOX_WINTERS_OVERWORLD = [100, 2000, 980, 5100]
_BOX_WINTERS_DRUG = [7480, 2440, 7680, 2600]
_BOX_LAKE_TESS_TENT = [7160, 1660, 7320, 1800]
_BOX_BRICK_ROAD = [1020, 3400, 2080, 3840]
_BOX_WINS_CAVE1 = [6120, 4880, 6940, 5140]
_BOX_WINS_CAVE2 = [2800, 8350, 3640, 8850]
_BOX_WINS_ROPE_CAVE = [4850, 100, 5420, 480]
_BOX_ANDONUTS_LAB = [7760, 2760, 8180, 2980]

WINTERS_JEFF_ROUTE: list[dict[str, Any]] = [
    # Part 1: Graveyard Gatekeepers -> Zombie Lady -> Threed Hotel Ambush -> Paula Telepathy -> Jeff
    _heal("HealOnThreedEntry", min_hp_ratio=0.90),
    _walk("WalkThreedNorthRoad", [5536, 9000], tol=24, timeout=3000, avoid_enemies=True, flee_trash=True),
    _walk("TriggerGraveGatekeepers", [5184, 8392], goal={"flag": FLG_THRK_BIKINIZOMBI_APPEAR, "require_control": True}, timeout=12000, avoid_enemies=True, flee_trash=True),
    _walk("TriggerZombieLadyOutside", [5536, 8984], goal={"flag": FLG_THRK_BIKINIZOMBI_F_APPEAR, "require_control": True}, timeout=6000, avoid_enemies=True, flee_trash=True),
    _walk("EnterThreedHotel", [5528, 8968], goal={"box": _BOX_THREED_HOTEL_1F, "require_control": True}, timeout=2000, pin="ThreedHotel1F"),
    _walk("StepIntoThreedHotel", [6848, 9320], tol=8, astar=False, timeout=300),
    _walk("FollowZombieLobby", [6728, 9320], goal={"flag": FLG_THRK_BIKINIZOMBI_P_APPEAR, "require_control": True}, timeout=2500),
    _walk("ThreedHotel1FTo2F", [6664, 9320], goal={"box": _BOX_THREED_HOTEL_2F, "require_control": True}, timeout=2000),
    _walk("StepIntoThreedHotel2F", [7928, 9320], tol=8, astar=False, timeout=300),
    _walk("FollowZombie2F", [7808, 9304], goal={"flag": FLG_THRK_HOTELZOMBI_APPEAR, "require_control": True}, timeout=2500),
    _walk("EnterAmbushRoom", [7784, 9272], goal={"box": _BOX_THREED_PRISON, "require_control": True}, timeout=8000, pin="ThreedPrisonCell"),
    _walk("TriggerPaulaTelepathy", [6864, 10024], goal={"flag": FLG_WINS_START, "box": _BOX_SNOWWOOD_DORM, "require_control": True}, timeout=9000, pin="JeffWintersStart"),
    # Part 2: Snow Wood Boarding School (Tony -> Maxwell -> Locker Key -> Bad Key Machine -> Pop Gun + Holmes Hat -> Gate)
    _walk("WakeTonyDorm", [7312, 1896], goal={"flag": FLG_WINS_TONY, "require_control": True}, timeout=2500),
    _walk("ExitJeffDorm", [7376, 1896], goal={"box": _BOX_SNOWWOOD_2F, "require_control": True}, timeout=1200),
    _walk("SnowWood2FTo1F", [7720, 3080], goal={"box": _BOX_SNOWWOOD_1F, "require_control": True}, timeout=1500),
    _walk("EnterMaxwell1", [7816, 2520], goal={"box": _BOX_MAXWELL_ROOM, "require_control": True}, timeout=1500),
    _talk("TalkMaxwellKey", 0x0252, [7784, 1608], r=20, face=None, button="A", goal={"flag": FLG_ITEM_KEY_LOCKER, "item": ITEM_KEY_TO_THE_LOCKER, "require_control": True}, timeout=2500),
    _walk("ExitMaxwell1", [7888, 1640], goal={"box": _BOX_SNOWWOOD_1F, "require_control": True}, timeout=1200),
    _walk("EnterLockers1", [7888, 2520], goal={"box": _BOX_LOCKER_ROOM, "require_control": True}, timeout=1500),
    _use_item("BreakLockerKey", ITEM_KEY_TO_THE_LOCKER, to=[7260, 1608], face=0, goal={"flag": FLG_WINS_LOCKER_FAILED, "require_control": True}, timeout=2500),
    _walk("ExitLockers1", [7344, 1640], goal={"box": _BOX_SNOWWOOD_1F, "require_control": True}, timeout=1200),
    _walk("EnterMaxwell2", [7816, 2520], goal={"box": _BOX_MAXWELL_ROOM, "require_control": True}, timeout=1500),
    _talk("TalkMaxwellBadKey", 0x0252, [7784, 1608], r=20, face=None, button="A", goal={"flag": FLG_ITEM_GAUS, "item": ITEM_BAD_KEY_MACHINE, "require_control": True}, timeout=2500),
    _walk("ExitMaxwell2", [7888, 1640], goal={"box": _BOX_SNOWWOOD_1F, "require_control": True}, timeout=1200),
    _walk("EnterLockers2", [7888, 2520], goal={"box": _BOX_LOCKER_ROOM, "require_control": True}, timeout=1500),
    _use_item("GetPopGunLocker", ITEM_BAD_KEY_MACHINE, to=[7260, 1608], face=0, goal={"item": ITEM_POP_GUN, "require_control": True}, timeout=2500),
    {"id": "EquipPopGun", "kind": "equip", "slot": 0, "char_id": 3, "item_id": ITEM_POP_GUN, "timeout": 600},
    _use_item("GetHolmesHatLocker", ITEM_BAD_KEY_MACHINE, to=[7200, 1642], face=0, goal={"item": ITEM_HOLMES_HAT, "char_id": 3, "require_control": True}, timeout=2500),
    {"id": "EquipJeffHolmesHat", "kind": "equip", "slot": 3, "char_id": 3, "item_id": ITEM_HOLMES_HAT, "timeout": 600},
    _walk("ExitLockers2", [7344, 1640], goal={"box": _BOX_SNOWWOOD_1F, "require_control": True}, timeout=1200),
    _walk("ExitSnowWood", [8016, 2568], goal={"box": _BOX_WINTERS_OVERWORLD, "require_control": True}, timeout=1500),
    _walk("TriggerTonyGate", [492, 2220], goal={"flag": FLG_WINS_TONY_CROUCH_APPEAR, "require_control": True}, timeout=2500),
    _talk("JumpOverGateTony", 0x027A, [492, 2280], r=12, face=4, button="A", goal={"flag_clear": FLG_WINS_TONY_CROUCH_APPEAR, "require_control": True}, timeout=4000, pin="JeffLeftSnowWood"),
    # Part 3: Winters Drugstore (Bubble Gum -> Bubble Monkey) -> Lake Tess Tent -> Tessie -> Brick Road -> Andonuts Lab -> Sky Runner
    _walk("EnterWintersDrug", [696, 2328], goal={"box": _BOX_WINTERS_DRUG, "require_control": True}, timeout=2500),
    _walk("StepIntoWintersDrug", [7552, 2544], tol=8, astar=False, timeout=400),
    _talk("BuyBubbleGum", 0x025F, [7520, 2504], r=14, face=None, button="A", choices=[0], goal={"flag": FLG_ITEM_BUBBLE_GUM, "item": ITEM_PAK_OF_BUBBLE_GUM, "require_control": True}, timeout=2500),
    _talk("RecruitBubbleMonkey", 0x0261, [7608, 2528], r=18, face=None, button="A", goal={"flag": FLG_BALLOONMONKEY, "require_control": True}, timeout=2500),
    _walk("ExitWintersDrug", [7632, 2536], goal={"box": _BOX_WINTERS_OVERWORLD, "require_control": True}, timeout=1500, pin="JeffWintersDrugDone"),
    _walk("WintersWestBend", [260, 2960], tol=24, timeout=9000, avoid_enemies=True, flee_trash=False),
    _walk("WintersEastBend", [676, 3284], tol=24, timeout=9000, avoid_enemies=True, flee_trash=False),
    _walk("EnterLakeTessTent", [344, 3344], goal={"box": _BOX_LAKE_TESS_TENT, "require_control": True}, timeout=8000, avoid_enemies=True, flee_trash=False),
    _walk("StepIntoLakeTessTent", [7224, 1736], tol=8, astar=False, timeout=400),
    {**_talk("SleepLakeTessTent", 0x0264, [7224, 1736], r=18, face=None, button="A", choices=[0], goal={"flag": FLG_WINS_TASSI_ENTER, "require_control": True}, timeout=3500), "track_npc": True},
    _walk("ExitLakeTessTent", [7272, 1728], goal={"flag": FLG_WINS_DAYBREAK, "box": _BOX_WINTERS_OVERWORLD, "require_control": True}, timeout=2000, pin="JeffLakeTessDaybreak"),
    _walk("StepSouthShore", [480, 3416], tol=16, timeout=1500),
    _walk("TriggerTessieRide", [668, 3444], goal={"flag": FLG_WINS_TASCO_ACROSS, "near": [864, 4240, 80], "require_control": True}, timeout=12000, pin="JeffTessieArrived"),
    _walk("EnterBrickRoad", [780, 4640], goal={"box": _BOX_BRICK_ROAD, "require_control": True}, timeout=5000, avoid_enemies=True, flee_trash=True),
    _walk("StepIntoBrickRoad", [1976, 3552], tol=12, astar=False, timeout=300, flee_trash=True),
    _walk("BrickRoadSouthBend", [1596, 3748], tol=24, timeout=16000, avoid_enemies=True, flee_trash=True),
    _talk("GetBrickRoadCroissant", 1447, [1440, 3656], r=10, face=None, button="L", avoid_enemies=True, flee_trash=True, goal={"item": ITEM_CROISSANT, "char_id": 3, "require_control": True}, timeout=12000),
    {"id": "HealJeffPostCroissant", "kind": "heal", "char_id": 3, "min_hp_ratio": 0.45, "timeout": 1800},
    _walk("BrickRoadHairpinTop", [1296, 3532], tol=20, timeout=12000, avoid_enemies=True, flee_trash=True),
    _walk("BrickRoadHairpinOut", [1380, 3564], tol=14, timeout=6000, avoid_enemies=True, flee_trash=True),
    _talk("GetBrickRoadStunGun", 1445, [1232, 3680], r=14, face=None, button="L", avoid_enemies=True, flee_trash=True, goal={"item": ITEM_STUN_GUN, "char_id": 3, "require_control": True}, timeout=12000),
    {"id": "EquipStunGun", "kind": "equip", "slot": 0, "char_id": 3, "item_id": ITEM_STUN_GUN, "timeout": 1500},
    _walk("ExitBrickRoad", [1096, 3712], goal={"flag": FLG_WINS_BRICK_THANKS_APPEAR, "box": _BOX_WINTERS_OVERWORLD, "require_control": True}, timeout=16000, avoid_enemies=True, flee_trash=True, pin="JeffBrickRoadOut"),
    _talk("HealAtBrickRoad", 0x0277, [712, 4704], r=22, face=None, button="A", choices=[0], goal={"hp_full": True, "require_control": True}, timeout=2500),
    _walk("EnterWintersCave1", [648, 4864], goal={"box": _BOX_WINS_CAVE1, "require_control": True}, timeout=4000, avoid_enemies=True, flee_trash=True),
    _walk("StepIntoCave1", [6860, 4968], tol=10, astar=False, timeout=2500, flee_trash=True),
    _talk("GetCave1Hamburger", 1451, [6264, 4952], r=10, face=0, button="L", avoid_enemies=True, flee_trash=True, goal={"item": ITEM_HAMBURGER, "char_id": 3, "require_control": True}, timeout=12000),
    _walk("ExitCave1ToCave2", [6184, 4960], goal={"box": _BOX_WINS_CAVE2, "require_control": True}, timeout=6000, avoid_enemies=True, flee_trash=True, pin="JeffCave2"),
    _walk("StepIntoCave2", [3520, 8640], tol=12, astar=False, timeout=2500, flee_trash=True),
    {"id": "HealJeffPreCave2", "kind": "heal", "char_id": 3, "min_hp_ratio": 0.55, "timeout": 1800},
    _walk("ExitCave2ToRopeCave", [2856, 8608], goal={"box": _BOX_WINS_ROPE_CAVE, "require_control": True}, timeout=12000, avoid_enemies=True, flee_trash=True, pin="JeffRopeCave3"),
    _walk("StepIntoRC3", [5280, 416], tol=8, astar=False, timeout=3000, flee_trash=True),
    {"id": "HealJeffPreRC3", "kind": "heal", "char_id": 3, "min_hp_ratio": 0.55, "timeout": 1800},
    _walk("WalkToBubbleMonkeyRope", [5028, 396], goal={"flag": FLG_BMONKEY_ROPE, "require_control": True}, timeout=12000, avoid_enemies=True, flee_trash=True),
    _use_item("UseBubbleGumRope", ITEM_PAK_OF_BUBBLE_GUM, to=None, face=None, goal={"flag": FLG_WINS_ROPE_SWITCH, "require_control": True}, timeout=3000),
    _talk("GetRC3BottleRocket", 1450, [4920, 440], r=14, face=0, button="L", avoid_enemies=True, flee_trash=True, goal={"item": ITEM_BOTTLE_ROCKET, "char_id": 3, "require_control": True}, timeout=5000),
    _walk("ApproachWestRope1", [5028, 402], tol=6, timeout=3000, flee_trash=True),
    _walk("ClimbWestRope1", [5028, 336], tol=8, astar=False, timeout=3000, flee_trash=True),
    _walk("ApproachWestRope2", [5044, 290], tol=6, timeout=4000, avoid_enemies=True, flee_trash=True),
    _walk("ClimbWestRope2", [5044, 208], tol=4, astar=False, timeout=3000, flee_trash=True),
    _walk("ExitRopeCaveToStonehenge", [4904, 224], goal={"box": _BOX_WINTERS_OVERWORLD, "require_control": True}, timeout=8000, avoid_enemies=True, flee_trash=True, pin="JeffStonehenge"),
    _walk("ByeBubbleMonkey", [432, 4304], goal={"flag_clear": FLG_BALLOONMONKEY, "require_control": True}, timeout=3500),
    _walk("StonehengePassEast", [400, 4480], tol=16, timeout=6000, avoid_enemies=True, flee_trash=True),
    _walk("EnterAndonutsLab", [320, 4880], goal={"box": _BOX_ANDONUTS_LAB, "require_control": True}, timeout=8000, avoid_enemies=True, flee_trash=True, pin="JeffAndonutsLab"),
    {**_talk("TalkDrAndonutsWinters", 0x0267, [7984, 2896], r=20, face=None, button="A", choices=[0, 0], goal={"flag": FLG_WINS_ANDONUT, "require_control": True}, timeout=4500), "track_npc": True},
    # Cycle Dr. Andonuts off/on-screen so he spawns at x=8008 (if he wandered east to >=8024, he unloads on boarding and softlocks Sky Runner).
    _walk("CycleAndonutsWest", [7824, 2890], tol=8, timeout=1500),
    _walk("CycleAndonutsEast", [7960, 2890], tol=8, timeout=1500),
    _walk("ApproachSkyRunner", [7824, 2890], tol=4, timeout=1500),
    _walk("BoardSkyRunner", [7824, 2872], tol=1, astar=False, choices=[0], goal={"flag": FLG_JEFF, "box": _BOX_THREED_PRISON, "require_control": True}, timeout=16000, pin="JeffJoinedPrison"),
    # Part 4: Unlock Threed Prison with Bad Key Machine -> Exit Tunnel to Threed Graveyard (right below open DOOR_ENTRY_285!)
    _use_item("UnlockPrisonDoor", ITEM_BAD_KEY_MACHINE, to=[6862, 10034], face=2, goal={"flag": FLG_THRK_PRISON_OPEN, "require_control": True}, timeout=3000),
    _walk("ExitPrisonToTunnel", [6868, 10024], goal={"box": _BOX_THREED_TUNNEL_1209, "require_control": True}, timeout=1500),
    _walk("TunnelToStairs", [6472, 9704], tol=6, astar=False, timeout=800),
    _walk("TunnelUpStairs", [6560, 9640], tol=8, astar=False, timeout=1500),
    _walk("TunnelToLadder", [6626, 9640], tol=2, astar=False, timeout=1000),
    _walk("ExitTunnelToGraveyard", [6626, 9600], astar=False, goal={"box": _BOX_THREED_TOWN, "require_control": True}, timeout=2000, pin="ThreedJeffRescued"),
]

# Endgame OOB bounding boxes (verified in ebsrc/data/map/door_config_table.asm)
_BOX_THREED_DRUG = [8000, 9540, 8220, 9760]
_BOX_FLYING_MAN_HOUSE = [7920, 7920, 8220, 8220]
_BOX_MAGICANT = [5000, 3550, 6250, 4800]
_BOX_SEA_OF_EDEN = [100, 8700, 1200, 9900]
_BOX_SATURN_VALLEY = [100, 7300, 700, 8100]
_BOX_SATURN_EXIT_CAVE = [6780, 3440, 6960, 3620]
_BOX_SATURN_INN = [6380, 7920, 6620, 8100]
_BOX_SATURN_DOCTOR = [7120, 7920, 7380, 8100]
_BOX_LOST_UNDERWORLD = [2100, 2200, 3200, 3300]
_BOX_DEEP_DARKNESS = [4400, 6900, 6200, 7600]
_BOX_TENDA_TRANS = [600, 40, 760, 200]
_BOX_PD2_CAVE = [5400, 0, 6250, 480]
_BOX_CAVE_PAST = [100, 5850, 980, 7700]
_BOX_GIYGAS_LAIR = [4140, 860, 4340, 2120]


# Chapter 5: Clean No-Reset Stairs Glitch OOB -> Lost Underworld (FLG_TLPT_DKFD + Horn of Life + Sea Pendant) -> Death Warp -> Magicant -> Phase Distorter -> Giygas -> Credits
ENDGAME_OOB_ROUTE: list[dict[str, Any]] = [
    # Leg A1: Save Slot 1 in Threed Drugstore -> Stairs Glitch #1 -> DOOR_ENTRY_903 (FLG_TLPT_DKFD) + Horn of Life + Sea Pendant -> Death Warp back to Threed!
    # MUST run BEFORE Magicant because DefeatNessNightmare destroys the Sound Stone needed for RELOAD_MAP!
    _walk("LeaveGraveyardSouth", [5920, 8880], tol=24, timeout=5000, avoid_enemies=True, flee_trash=True),
    _walk("GraveyardToMainRoad", [5536, 9020], tol=24, timeout=6000, avoid_enemies=True, flee_trash=True),
    _walk("EnterThreedDrugstore", [5224, 9320], goal={"box": _BOX_THREED_DRUG, "require_control": True}, timeout=9000, avoid_enemies=True, flee_trash=True),
    _walk("StepIntoThreedDrug", [8120, 9704], tol=8, astar=False, timeout=300),
    {"id": "DropJunkPreLU", "kind": "drop", "keep_ids": [177, ITEM_SOUND_STONE, ITEM_KEY_TO_THE_SHACK, ITEM_RECEIVER_PHONE, ITEM_PENCIL_ERASER, ITEM_BACKSTAGE_PASS, ITEM_SAND_LOT_BAT, ITEM_HOLMES_HAT, ITEM_CHEAP_BRACELET, ITEM_FRANKLIN_BADGE, ITEM_HORN_OF_LIFE, ITEM_SEA_PENDANT, ITEM_CROISSANT], "timeout": 2400},
    _drop("DropCroissantsPreLU", [ITEM_CROISSANT], keep=1),
    _phone_save("SaveThreedSlot1", 507, [8056, 9712], r=22, face=6, button="L"),
    _walk("ExitThreedDrugstore", [8176, 9704], goal={"box": _BOX_THREED_TOWN, "require_control": True}, timeout=1200),
    {**_poison_stairs("StairsGlitchLostUW", pin="ThreedGhosted1"), "reloads_older_save": True},
    _walk("OOBToDoor903", [6440, 4824], tol=6, astar=False, timeout=9000),
    _reload_map("ReloadMapDoor903"),
    _walk("EnterDoor903LostUW", [6440, 4808], astar=False, goal={"flag": FLG_TLPT_DKFD, "box": _BOX_LOST_UNDERWORLD, "require_control": True}, timeout=1800, pin="LostUnderworldPreMagicant"),
    _walk("LUWest1", [2704, 3008], tol=16, avoid_enemies=False, flee_trash=True, timeout=4000),
    _walk("LUWest2", [2504, 3008], tol=32, avoid_enemies=False, flee_trash=True, timeout=8000),
    _walk("LUNorth1", [2528, 2816], tol=36, avoid_enemies=False, flee_trash=True, timeout=10000),
    _heal("HealBeforeHornOfLife", min_hp_ratio=0.95),
    _talk("GetHornOfLife", 1569, [2984, 2896], r=10, face=2, button="L", avoid_enemies=False, flee_trash=True, goal={"item": ITEM_HORN_OF_LIFE, "require_control": True}, timeout=16000),
    _heal("HealBeforeSeaPendant", min_hp_ratio=0.95),
    _walk("LUSeaApproach", [2912, 2680], tol=24, avoid_enemies=True, flee_trash=True, timeout=6000),
    _talk("GetSeaPendant", 1570, [2856, 2472], r=10, face=0, button="L", avoid_enemies=True, flee_trash=True, goal={"item": ITEM_SEA_PENDANT, "require_control": True}, timeout=16000),
    {"id": "DeathWarpLU", "kind": "death_warp", "patrol": [[2856, 2600], [2720, 2720], [2570, 3020], [2800, 3184]], "timeout": 24000, "pin": "ThreedPostLU"},
    # Leg A2: Equip Sea Pendant (+20 Def & 100% Fire/Freeze/Flash immunity) -> Save Slot 1 -> Stairs Glitch #2 -> Magicant -> Ness's Nightmare -> Saturn Valley
    {"id": "EnsureSeaPendantOnNess", "kind": "give_to", "item_id": ITEM_SEA_PENDANT, "to_char_id": 1, "keep": [177, ITEM_SOUND_STONE, ITEM_KEY_TO_THE_SHACK, ITEM_RECEIVER_PHONE, ITEM_PENCIL_ERASER, ITEM_BACKSTAGE_PASS, ITEM_SAND_LOT_BAT, ITEM_HOLMES_HAT, ITEM_CHEAP_BRACELET, ITEM_FRANKLIN_BADGE, ITEM_HORN_OF_LIFE], "timeout": 1800},
    {"id": "EquipSeaPendant", "kind": "equip", "slot": 1, "char_id": 1, "item_id": ITEM_SEA_PENDANT, "timeout": 1500},
    _atm("WithdrawCalorieCash", 506, [8040, 9664], min_cash=120, r=12, face=0, button="L"),
    _drop("DropOldFoodPostLU", [ITEM_COOKIE, ITEM_CROISSANT]),
    _walk("WalkThreedClerkFood", [8104, 9690], tol=4, astar=False, timeout=400),
    _shop("BuyCalorieSticks", 505, [8104, 9680], buy_up_to={ITEM_CALORIE_STICK: 3}, equip=False, sell_old=False, r=18, face=0, button="A"),
    # Rest at Threed Hotel ($60): restores Ness to full 120/120 HP & 40/40 PP while keeping Paula & Jeff unconscious (fast solo StairsGlitchMagicant!)
    {**_walk("ExitDrugForHotel", [8176, 9704], goal={"box": _BOX_THREED_TOWN, "require_control": True}, timeout=1200), "only_if_cash": 60},
    {**_walk("EnterThreedHotelPostLU", [5528, 8968], goal={"box": _BOX_THREED_HOTEL_1F, "require_control": True}, timeout=6000, avoid_enemies=True, flee_trash=True), "only_if_box": _BOX_THREED_TOWN, "only_if_cash": 60},
    {**_walk("StepIntoThreedHotelPostLU", [6760, 9320], tol=10, astar=False, timeout=400), "only_if_box": _BOX_THREED_HOTEL_1F},
    {**_talk("RestThreedHotelPostLU", 483, [6744, 9296], r=20, face=0, button="A", choices=[0], goal={"hp_full": True, "pp_full": True, "require_control": True}, timeout=3000), "only_if_box": _BOX_THREED_HOTEL_1F},
    {**_walk("ThreedHotelWakeTo2F", [7664, 9448], goal={"box": _BOX_THREED_HOTEL_2F, "require_control": True}, timeout=1500), "only_if_box": [7400, 9350, 7700, 9520]},
    {**_walk("ThreedHotel2FTo1F", [7984, 9320], goal={"box": _BOX_THREED_HOTEL_1F, "require_control": True}, timeout=1500), "only_if_box": _BOX_THREED_HOTEL_2F},
    {**_walk("ExitThreedHotelPostLU", [6944, 9320], goal={"box": _BOX_THREED_TOWN, "require_control": True}, timeout=1500), "only_if_box": _BOX_THREED_HOTEL_1F},
    {**_walk("EnterThreedDrugPostHotel", [5224, 9320], goal={"box": _BOX_THREED_DRUG, "require_control": True}, timeout=6000, avoid_enemies=True, flee_trash=True), "only_if_box": _BOX_THREED_TOWN},
    {**_walk("StepIntoThreedDrugPostHotel", [8120, 9704], tol=8, astar=False, timeout=300), "only_if_box": _BOX_THREED_DRUG},
    _phone_save("SaveThreedSlot1Magicant", 507, [8056, 9712], r=22, face=6, button="L"),
    _walk("ExitThreedDrugstoreMagicant", [8176, 9704], goal={"box": _BOX_THREED_TOWN, "require_control": True}, timeout=1200),
    _poison_stairs("StairsGlitchMagicant", timeout=140000),
    # OOB straight walk north to 20px south of Flying Man's House (DOOR_ENTRY_949 at 5256,4184)
    _walk("OOBToMagicant", [5256, 4204], tol=6, astar=False, timeout=9000),
    _reload_map("ReloadMapMagicant"),
    _walk("EnterFlyingManHouse", [5256, 4184], astar=False, goal={"box": _BOX_FLYING_MAN_HOUSE, "require_control": True}, timeout=800, pin="MagicantEntered"),
    {**_talk("RecruitFlyingMan1", 1313, [8080, 8160], r=18, face=None, button="A", goal={"flag": FLG_FLYINGMAN_1, "require_control": True}, timeout=2400), "track_npc": True},
    _walk("ApproachFM2", [8062, 8128], tol=4, timeout=600),
    _talk("RecruitFlyingMan2", 1314, [8052, 8128], r=22, face=6, button="L", goal={"flag": FLG_FLYINGMAN_2, "require_control": True}, timeout=2400),
    {**_talk("RecruitFlyingMan3", 1315, [8052, 8152], r=20, face=None, button="L", goal={"flag": FLG_FLYINGMAN_3, "require_control": True}, timeout=2400), "only_if_flag": FLG_SYS_FLYINGMAN_DEAD_B, "only_if_flag_clear": FLG_FLYINGMAN_3, "track_npc": True, "optional": True},
    _drop("DropOneStickMagicant", [ITEM_CALORIE_STICK], keep=2),
    _walk("ExitFlyingManHouse", [8120, 8144], goal={"box": _BOX_MAGICANT, "require_control": True}, timeout=1500),
    # Grind Lv14 -> Lv30+ & $4,800+ at [5720, 4264] with Flying Man #1 (free Hotel + FM2/FM3 refill if PP < 55)
    _walk("FMToField", [5720, 4264], tol=24, avoid_enemies=True, flee_trash=True, timeout=6000),
    _heal("HealBeforeMagicantGrind", min_hp_ratio=0.80),
    {
        "id": "GrindMagicant32", "kind": "grind", "min_level": 30, "min_money": 4800,
        "patrol": [[5720, 4264], [5950, 4200]], "min_pp": 36, "need_flying_man": True, "timeout": 200000, "soft_after": 60000,
        "refill_steps": [
            _walk("MagRefillField", [5976, 4672], tol=32, avoid_enemies=True, flee_trash=True, timeout=6000),
            _walk("MagRefillBridge", [5624, 4536], tol=16, goal={"box": [5400, 4500, 5640, 4580], "require_control": True}, flee_trash=True, timeout=6000),
            _walk("MagRefillBridgeN", [5464, 4536], tol=16, astar=False, timeout=900),
            _walk("MagRefillWalkHotel", [5200, 4744], tol=16, timeout=3000),
            _walk("MagRefillEnterHotel", [5112, 4736], goal={"box": [7400, 7900, 7800, 8250], "require_control": True}, timeout=2500),
            {**_talk("MagRefillRestHotel", 1318, [7532, 8020], r=18, face=None, button="L", choices=[0], goal={"hp_full": True, "pp_full": True, "require_control": True}, timeout=3000), "track_npc": True},
            _walk("MagRefillExitHotel", [7640, 8016], goal={"box": [5000, 4550, 5300, 4850], "require_control": True}, timeout=1500),
            {**_walk("MagRefillBypassKids", [5256, 4192], tol=8, timeout=4000), "avoid_npcs": True},
            {**_walk("EnterFM2", [5256, 4184], astar=False, goal={"box": _BOX_FLYING_MAN_HOUSE, "require_control": True}, timeout=800), "only_if_flag": FLG_SYS_FLYINGMAN_DEAD_A, "only_if_flag_clear": FLG_FLYINGMAN_2},
            {**_talk("RecruitFM2", 1314, [8052, 8128], r=18, face=6, button="L", goal={"flag": FLG_FLYINGMAN_2, "require_control": True}, timeout=2400), "only_if_flag": FLG_SYS_FLYINGMAN_DEAD_A, "only_if_flag_clear": FLG_FLYINGMAN_2},
            {**_walk("ExitFM2", [8120, 8144], goal={"box": _BOX_MAGICANT, "require_control": True}, timeout=4000), "only_if_box": _BOX_FLYING_MAN_HOUSE, "avoid_npcs": True},
            {**_walk("EnterFM3", [5256, 4184], astar=False, goal={"box": _BOX_FLYING_MAN_HOUSE, "require_control": True}, timeout=800), "only_if_flag": FLG_SYS_FLYINGMAN_DEAD_B, "only_if_flag_clear": FLG_FLYINGMAN_3},
            {**_talk("RecruitFM3", 1315, [8052, 8152], r=20, face=None, button="L", goal={"flag": FLG_FLYINGMAN_3, "require_control": True}, timeout=2400), "only_if_flag": FLG_SYS_FLYINGMAN_DEAD_B, "only_if_flag_clear": FLG_FLYINGMAN_3, "track_npc": True},
            {**_walk("ExitFM3", [8120, 8144], goal={"box": _BOX_MAGICANT, "require_control": True}, timeout=4000), "only_if_box": _BOX_FLYING_MAN_HOUSE, "avoid_npcs": True},
            _walk("MagRefillToField", [5720, 4264], tol=24, avoid_enemies=True, flee_trash=False, timeout=8000),
        ],
    },
    _walk("EnterMagicantATM", [5976, 4672], goal={"box": [7900, 7700, 8250, 8000], "require_control": True}, timeout=2500),
    {**_walk("AlignMagicantATM", [8080, 7880], tol=4, timeout=1200), "avoid_npcs": True},
    _atm("WithdrawMagicantCash", 1320, [8080, 7872], min_cash=4700, r=12, face=0, button="L"),
    {"id": "DropOldBatMagicant", "kind": "drop", "inv_settle": 44, "keep_ids": [177, ITEM_SOUND_STONE, ITEM_KEY_TO_THE_SHACK, ITEM_CHEAP_BRACELET, ITEM_RECEIVER_PHONE, ITEM_PENCIL_ERASER, ITEM_BACKSTAGE_PASS, ITEM_SAND_LOT_BAT, ITEM_FRANKLIN_BADGE, ITEM_HOLMES_HAT, ITEM_HORN_OF_LIFE, ITEM_SEA_PENDANT, ITEM_MAGIC_PUDDING, ITEM_MAGICANT_BAT], "timeout": 2400},
    {"id": "StashHornOfLifeOnJeff", "kind": "give_to", "item_id": ITEM_HORN_OF_LIFE, "to_char_id": 3, "timeout": 1800},
    _walk("ExitMagicantATM", [8152, 7888], goal={"box": [5850, 4550, 6100, 4800], "require_control": True}, timeout=1500),
    _walk("EnterMagicantShop", [6104, 4704], goal={"box": [7400, 7650, 7800, 7900], "require_control": True}, timeout=2500),
    _shop("BuyMagicPuddings", 1312, [7568, 7766], buy_up_to={ITEM_MAGIC_PUDDING: 3}, equip=False, sell_old=False, buyer_char_id=1, r=22, face=None, button="L", timeout=6000),
    {"id": "StashPudding1OnPaula", "kind": "give_to", "item_id": ITEM_MAGIC_PUDDING, "to_char_id": 2, "allow_dup": True, "timeout": 1800},
    {"id": "StashPudding2OnPaula", "kind": "give_to", "item_id": ITEM_MAGIC_PUDDING, "to_char_id": 2, "allow_dup": True, "timeout": 1800},
    _shop("BuyMoreMagicPuddings", 1312, [7568, 7766], buy_up_to={ITEM_MAGIC_PUDDING: 3}, equip=False, sell_old=False, buyer_char_id=1, r=22, face=None, button="L", timeout=6000),
    _walk("ExitMagicantShop", [7640, 7760], goal={"box": [5950, 4550, 6250, 4850], "require_control": True}, timeout=1500),
    _walk("BridgeApproach", [5624, 4536], tol=8, timeout=2000),
    _walk("BridgeNorth", [5464, 4536], tol=16, astar=False, timeout=900),
    _walk("WalkHotelSouth", [5200, 4744], tol=16, timeout=3000),
    _walk("EnterMagicantHotel", [5112, 4736], goal={"box": [7400, 7900, 7800, 8250], "require_control": True}, timeout=2500),
    {**_talk("RestMagicantHotel", 1318, [7532, 8020], r=18, face=None, button="L", choices=[0], goal={"hp_full": True, "pp_full": True, "require_control": True}, timeout=3000), "track_npc": True},
    _walk("ExitMagicantHotel", [7640, 8016], goal={"box": [5000, 4550, 5300, 4850], "require_control": True}, timeout=1500),
    {**_walk("BypassMagicantKids", [5256, 4192], tol=8, timeout=4000), "avoid_npcs": True},
    _walk("StepSouthFM", [5256, 4220], tol=8, astar=False, timeout=600),
    _talk("GetMagicantBat", 1581, [5472, 3632], r=18, face=None, button="L", avoid_enemies=True, flee_trash=True, goal={"item": ITEM_MAGICANT_BAT, "require_control": True}, timeout=60000),
    {"id": "EnsureMagicantBatOnNess", "kind": "give_to", "item_id": ITEM_MAGICANT_BAT, "to_char_id": 1, "keep": [177, ITEM_SOUND_STONE, ITEM_KEY_TO_THE_SHACK, ITEM_CHEAP_BRACELET, ITEM_RECEIVER_PHONE, ITEM_PENCIL_ERASER, ITEM_BACKSTAGE_PASS, ITEM_SAND_LOT_BAT, ITEM_FRANKLIN_BADGE, ITEM_HOLMES_HAT, ITEM_HORN_OF_LIFE, ITEM_SEA_PENDANT], "timeout": 1800},
    {"id": "EquipMagicantBat", "kind": "equip", "slot": 0, "char_id": 1, "item_id": ITEM_MAGICANT_BAT, "timeout": 600},
    _heal("HealAfterMagicantBat", min_hp_ratio=0.80),
    {**_walk("StepOffBatBox", [5488, 3664], tol=10, astar=False, flee_trash=True, timeout=4000), "only_if_box": [5400, 3580, 5560, 3700]},
    _walk("ApproachSeaOfEdenWest", [5536, 3912], tol=10, avoid_enemies=True, flee_trash=True, timeout=45000),
    _talk("EnterSeaOfEden", 1353, [5552, 3912], r=22, face=2, button="L", avoid_enemies=True, flee_trash=True, goal={"box": _BOX_SEA_OF_EDEN, "require_control": True}, timeout=18000, pin="SeaOfEdenEntry"),
    _drop("DropSandLotBatSea", [19]),
    {"id": "TakePuddingPaula1", "kind": "give_to", "item_id": ITEM_MAGIC_PUDDING, "to_char_id": 1, "allow_dup": True, "keep": [177, ITEM_SOUND_STONE, ITEM_KEY_TO_THE_SHACK, ITEM_CHEAP_BRACELET, ITEM_RECEIVER_PHONE, ITEM_PENCIL_ERASER, ITEM_BACKSTAGE_PASS, ITEM_FRANKLIN_BADGE, ITEM_HOLMES_HAT, ITEM_HORN_OF_LIFE, ITEM_SEA_PENDANT, ITEM_MAGIC_PUDDING, ITEM_MAGICANT_BAT], "timeout": 1800},
    {"id": "TakePuddingPaula2", "kind": "give_to", "item_id": ITEM_MAGIC_PUDDING, "to_char_id": 1, "allow_dup": True, "keep": [177, ITEM_SOUND_STONE, ITEM_KEY_TO_THE_SHACK, ITEM_CHEAP_BRACELET, ITEM_RECEIVER_PHONE, ITEM_PENCIL_ERASER, ITEM_BACKSTAGE_PASS, ITEM_FRANKLIN_BADGE, ITEM_HOLMES_HAT, ITEM_HORN_OF_LIFE, ITEM_SEA_PENDANT, ITEM_MAGIC_PUDDING, ITEM_MAGICANT_BAT], "timeout": 1800},
    _heal("HealOnSeaOfEdenEntry", min_hp_ratio=0.80),
    _walk("WalkToNessNightmare", [496, 9152], tol=16, timeout=45000),
    _heal("HealBeforeNightmare", min_hp_ratio=0.78),
    _walk("StepOntoNightmarePlatform", [496, 9136], tol=2, astar=False, timeout=200),
    _talk("DefeatNessNightmare", 1358, [496, 9128], r=10, face=0, button="L", goal={"flag": FLG_WIN_OSCAR}, timeout=45000),
    {"id": "WaitPostMagicantSaturn", "kind": "wait", "goal": {"box": [100, 7300, 400, 8100], "require_control": True}, "timeout": 15000, "pin": "PostMagicantSaturn"},
    _heal("HealPostMagicant", min_hp_ratio=0.80),
    # Immediately unlock FLG_TLPT_BAKA via DOOR_ENTRY_470 -> DOOR_ENTRY_460
    {**_walk("EnterSaturnExit470", [200, 7944], goal={"box": _BOX_SATURN_EXIT_CAVE, "require_control": True}, timeout=6000), "avoid_npcs": True},
    _walk("UnlockSaturnTeleport", [6896, 3528], goal={"flag": FLG_TLPT_BAKA, "box": _BOX_SATURN_VALLEY, "require_control": True}, timeout=2500, pin="SaturnTeleportReady"),
    # Leg C: Saturn Valley (npc=728 spawned since FLG_TLPT_DKFD==True!) -> Meteorite Piece -> UW Grind Lv 53 (PSI Healing gamma!) -> Phase Distorter II/III -> Cave of the Past -> Giygas -> Credits
    _walk("EnterSaturnDoctor", [440, 7704], goal={"box": _BOX_SATURN_DOCTOR, "require_control": True}, timeout=3500),
    _walk("StepIntoSaturnDoctor", [7242, 8010], tol=2, astar=False, timeout=400),
    _talk("HealSaturnDoctor", 712, [7240, 7992], r=20, face=0, button="L", choices=[0], goal={"hp_full": True, "char_id": 2, "require_control": True}, timeout=3500),
    _walk("ExitSaturnDoctor", [7272, 8008], goal={"box": _BOX_SATURN_VALLEY, "require_control": True}, timeout=1500),
    _walk("AlignAndonutsPD1", [384, 7660], tol=3, timeout=1500),
    _talk("TalkAndonutsPD1", 728, [384, 7648], r=14, face=0, button="L", timeout=3500),
    {**_walk("BypassAndonutsPD1", [404, 7624], tol=8, timeout=1500), "avoid_npcs": True},
    _walk("TriggerPD1Failure", [384, 7624], tol=4, astar=False, choices=[0], goal={"flag": FLG_INFO_XYZ, "require_control": True}, timeout=4500),
    _walk("StepEastOffPD1", [416, 7624], tol=6, astar=False, timeout=800),
    {**_walk("ClearSpaceSaturnTP2", [320, 7744], tol=8, timeout=2000), "avoid_npcs": True},
    # Quick Twoson ATM stop ($7,300) to buy 4x Horn of Life in Lost Underworld (+1 from Jeff = 5x free 0-PP Paula revives in Giygas Phase 3!)
    _teleport_beta("TeleportToTwosonATM", "twoson"),
    _walk("ToTwosonDeptEndgame", [1680, 6536], goal={"box": _BOX_TWSN_DEPT_1F, "require_control": True}, timeout=4000),
    _atm("WithdrawEndgameATM", 286, [7032, 7464], min_cash=7300, r=13, face=0, button="L"),
    _walk("ExitTwosonDeptEndgame", [7264, 7512], goal={"box": _BOX_TWOSON_TOWN, "require_control": True}, timeout=1200),
    _walk("ClearSpaceTwosonTP", [1760, 6356], tol=8, timeout=2000),
    {"id": "TakePuddingPaulaEndgame", "kind": "give_to", "item_id": ITEM_MAGIC_PUDDING, "to_char_id": 1, "allow_dup": True, "keep": [177, ITEM_SOUND_STONE, ITEM_KEY_TO_THE_SHACK, ITEM_CHEAP_BRACELET, ITEM_RECEIVER_PHONE, ITEM_PENCIL_ERASER, ITEM_BACKSTAGE_PASS, ITEM_FRANKLIN_BADGE, ITEM_HOLMES_HAT, ITEM_HORN_OF_LIFE, ITEM_SEA_PENDANT, ITEM_MAGIC_PUDDING, ITEM_MAGICANT_BAT], "timeout": 1800},
    _heal("HealBeforeOnettMeteor", min_hp_ratio=0.95),
    _teleport_beta("TeleportToOnettMeteor", "onett"),
    {**_walk("MeteorHillYard", [2656, 360], tol=32, avoid_enemies=False, flee_trash=True, timeout=35000), "tp_freeze": True, "tp_dest": 1},
    {"id": "RestorePPAtYard", "kind": "heal", "min_hp_ratio": 0.70, "min_pp": 100, "timeout": 1800},
    {**_walk("MeteorHillPokey", [2392, 344], tol=24, avoid_enemies=False, flee_trash=True, timeout=20000), "tp_freeze": True, "tp_dest": 1},
    {"id": "RestorePPAtPokey", "kind": "heal", "min_hp_ratio": 0.70, "min_pp": 80, "timeout": 1800},
    {**_walk("MeteorHillApproach", [2168, 232], tol=26, avoid_enemies=False, flee_trash=True, timeout=35000), "tp_freeze": True, "tp_dest": 1},
    _talk("GetMeteoritePiece", 198, [2080, 144], r=24, face=0, button="L", choices=[0], avoid_enemies=False, flee_trash=True, goal={"flag": FLG_ITEM_XYZ, "item": ITEM_METEORITE_PIECE, "require_control": True}, timeout=12000, pin="HasMeteoritePiece"),
    {"id": "RestorePPBeforeUWTP", "kind": "heal", "min_hp_ratio": 0.50, "min_pp": 20, "timeout": 1800},
    _walk("ClearSpaceMeteorTP", [2176, 224], tol=8, avoid_enemies=False, flee_trash=True, timeout=4000),
    _teleport_beta("TeleportToUWGrind", "underworld"),
    {"id": "GrindUW53", "kind": "grind", "min_level": 53, "patrol": [[2604, 2808], [2508, 2704], [2576, 2671], [2720, 2671], [2720, 2808]], "heal_pos": [2672, 2992], "min_pp": 150, "timeout": 360000, "pin": "UWGrinded53"},
    _walk("WalkUWShop", [2304, 2624], tol=2, avoid_enemies=False, flee_trash=True, timeout=16000),
    {"id": "DropOldBatUW", "kind": "drop", "keep_ids": [177, ITEM_SOUND_STONE, ITEM_KEY_TO_THE_SHACK, ITEM_RECEIVER_PHONE, ITEM_PENCIL_ERASER, ITEM_BACKSTAGE_PASS, ITEM_CHEAP_BRACELET, ITEM_FRANKLIN_BADGE, ITEM_HOLMES_HAT, ITEM_HORN_OF_LIFE, ITEM_SEA_PENDANT, ITEM_MAGIC_PUDDING, ITEM_MAGICANT_BAT, ITEM_METEORITE_PIECE], "timeout": 2400},
    {**_shop("BuyHornsOfLifeUW", 1282, [2304, 2616], buy_up_to={ITEM_HORN_OF_LIFE: 4}, equip=False, sell_old=False, r=10, face=0, button="L", timeout=5000), "avoid_npcs": True},
    _walk("ExitUWVillage", [2340, 2704], tol=8, avoid_enemies=False, flee_trash=True, timeout=8000),
    _walk("ClearSpaceUWTP", [2696, 2744], tol=10, avoid_enemies=True, flee_trash=True, timeout=10000),
    _teleport_beta("TeleportToSaturnPD2", "saturn_valley"),
    _walk("EnterSaturnDoctor2", [440, 7704], goal={"box": _BOX_SATURN_DOCTOR, "require_control": True}, timeout=3500),
    _walk("StepIntoSaturnDoctor2", [7242, 8010], tol=2, astar=False, timeout=400),
    _talk("HealSaturnDoctor2", 712, [7240, 7992], r=20, face=0, button="L", choices=[0], goal={"hp_full": True, "char_id": 2, "require_control": True}, timeout=3500),
    _walk("ExitSaturnDoctor2", [7272, 8008], goal={"box": _BOX_SATURN_VALLEY, "require_control": True}, timeout=1500),
    _use_item("GiveMeteoriteToAndonuts", ITEM_METEORITE_PIECE, to=[384, 7656], face=0, goal={"flag": FLG_XYZ_OK, "require_control": True}, timeout=3000),
    # Sleep at Saturn Valley free inn to clear FLG_DAY_AFTER
    _walk("EnterSaturnInn", [216, 7768], goal={"box": _BOX_SATURN_INN, "require_control": True}, timeout=2500),
    _walk("StepIntoSaturnInn", [6464, 8024], tol=8, astar=False, timeout=400),
    _talk("SleepSaturnInn", 710, [6448, 8032], r=22, face=None, button="L", choices=[0], goal={"flag_clear": FLG_DAY_AFTER, "require_control": True}, timeout=3500),
    _walk("ExitSaturnInn", [6504, 8008], goal={"box": _BOX_SATURN_VALLEY, "require_control": True}, timeout=1500),
    _walk("AlignAndonutsPD2", [384, 7656], tol=2, timeout=1500),
    _talk("TalkAndonutsPD2Equip", 728, [384, 7648], r=14, face=0, button="L", choices=[0], goal={"flag": FLG_DOSEI_INFO_EQUIP, "require_control": True}, timeout=3500),
    _talk("TalkAndonutsPD2Go", 728, [384, 7648], r=14, face=0, button="L", choices=[0], goal={"flag": FLG_SPACETUNNEL2_START, "require_control": True}, timeout=3500),
    {**_walk("BypassAndonutsPD2", [404, 7624], tol=8, timeout=1500), "avoid_npcs": True},
    _walk("EnterPD2ToCave", [384, 7624], tol=5, astar=False, goal={"flag": FLG_DKFD_ST2_APPEAR, "box": _BOX_PD2_CAVE, "require_control": True}, timeout=6000, pin="PD2CaveArrived"),
    _walk("TriggerHotspot07", [5860, 172], tol=2, timeout=3000),
    _walk("TriggerHotspot08PD3", [5928, 228], tol=6, goal={"flag": FLG_DKFD_ST3_APPEAR, "require_control": True}, timeout=4500),
    {**_walk("StepPastAndonutsPD3", [5932, 256], tol=4, timeout=1200), "avoid_npcs": True},
    {**_talk("TalkAppleKidPD3", 1271, [5952, 256], r=18, face=None, button="L", goal={"flag": FLG_DKFD_END_GET_READY, "require_control": True}, timeout=3000), "track_npc": True},
    _walk("AlignAndonutsPD3", [5938, 235], tol=2, timeout=1200),
    _talk("TalkAndonutsPD3Ready", 1269, [5938, 226], r=14, face=0, button="L", goal={"flag": FLG_DKFD_ANDONUT_B_APPEAR, "require_control": True}, timeout=3000),
    _talk("BoardPD3ToPast", 1270, [5760, 176], r=22, face=6, button="L", choices=[0, 0, 0], goal={"flag": FLG_STEP_PAST, "box": _BOX_CAVE_PAST, "require_control": True}, timeout=16000, pin="CaveOfThePastEntry"),
    # Cave of the Past -> Giygas
    _walk("PastToDoor944", [676, 5976], goal={"box": [780, 7300, 960, 7700], "require_control": True}, timeout=35000, avoid_enemies=True, flee_trash=True, pin="PastRoom2"),
    _walk("StepInPast2", [872, 7640], tol=8, astar=False, timeout=4000, flee_trash=True),
    _walk("PastToDoor946", [900, 7352], goal={"box": [120, 5950, 560, 6450], "require_control": True}, timeout=35000, avoid_enemies=True, flee_trash=True, pin="PastRoom3"),
    _walk("StepInPast3", [410, 6384], tol=14, astar=False, timeout=4000, flee_trash=True),
    _walk("PastToDoor943", [192, 6040], goal={"box": _BOX_GIYGAS_LAIR, "require_control": True}, timeout=35000, avoid_enemies=True, flee_trash=True, pin="GiygasApproach"),
    _drop("DropOldBatGiygas", [19]),
    {"id": "TakeHornOfLifeFromJeff", "kind": "give_to", "item_id": ITEM_HORN_OF_LIFE, "to_char_id": 1, "allow_dup": True, "keep": [177, ITEM_SOUND_STONE, ITEM_KEY_TO_THE_SHACK, ITEM_CHEAP_BRACELET, ITEM_RECEIVER_PHONE, ITEM_PENCIL_ERASER, ITEM_BACKSTAGE_PASS, ITEM_SAND_LOT_BAT, ITEM_FRANKLIN_BADGE, ITEM_HOLMES_HAT, ITEM_HORN_OF_LIFE, ITEM_LUXURY_JERKY, ITEM_SEA_PENDANT, ITEM_MAGIC_PUDDING, ITEM_MAGICANT_BAT], "timeout": 1800},
    _heal("HealBeforeGiygas", min_hp_ratio=0.95),
    _walk("DefeatGiygas", [4224, 920], astar=True, goal={"flag": FLG_WIN_GIEGU, "box": _BOX_SATURN_VALLEY, "require_control": True}, timeout=300000, pin="GiygasDefeated"),
    # Post-Giygas -> Onett -> Ness's House -> Mom x2 -> PLAY_CREDITS!
    {**_walk("ClearSpacePostGiygas", [320, 7744], tol=8, timeout=8000), "avoid_npcs": True},
    _teleport_beta("TeleportToOnettCredits", "onett"),
    _walk("EnterHomeForCredits", [2648, 336], goal={"box": _BOX_1F_HOME, "require_control": True}, timeout=6000),
    {**_talk("TalkMomCredits1", 14, [7584, 344], r=18, face=None, button="L", goal={"flag": FLG_ONET_MYHOME_END_MAMA}, timeout=4000), "track_npc": True},
    {**_talk("TalkMomCredits2", 14, [7584, 344], r=18, face=None, button="L", choices=[0], timeout=4000), "track_npc": True},
    {"id": "WaitPlayCredits", "kind": "wait_credits", "timeout": 60000},
]


# Existing steps that are safe rewind targets after a wipe: step id -> respawn box.
_RESPAWN_JEFF_SCHOOL_GATE = [440, 2270, 540, 2370]
_RESPAWN_JEFF_LAKE_SHORE = [820, 4200, 910, 4280]
_WIPE_RESUME: dict[str, list[int]] = {
    "ExitToOnettNight": _BOX_1F_HOME,
    "WithdrawHHVInnATM": _BOX_HHV_DRUG,
    "WithdrawHHVPaulaATM": _BOX_HHV_DRUG,
    "WalkThreedNorthRoad": _BOX_THREED_TOWN,
    "EnterWintersDrug": _RESPAWN_JEFF_SCHOOL_GATE,
    "EnterBrickRoad": _RESPAWN_JEFF_LAKE_SHORE,
    "ExitPrisonToTunnel": _BOX_THREED_PRISON,
    "ExitThreedDrugstore": _BOX_THREED_DRUG,
    "WithdrawCalorieCash": _BOX_THREED_DRUG,  # replays the hotel rest before the stairs glitch
}

# Give up and continue if these still time out after the runner's retries (heals are always optional).
# Nothing here gates a story flag, a door, or an item a later step requires.
_OPTIONAL = frozenset({
    "DropCookiesPreFrank", "DropCookiesPreGian", "DropJunkPrePRV", "TrimBurgersForCroissants",
    "DropCroissantsPreLU", "DropOldFoodPostLU", "DropOneStickMagicant", "DropSandLotBatSea",
    "BuyOnettGear", "BuySeedBurger", "BuyBurgersPreFrank", "BuyCheapBracelet", "BuyBurgersPreGian",
    "BuyBurgersPostGrind", "BuyBurgersPrePolice", "BuyTeddyBearEarly", "BuyBananasBurglin",
    "BuyTeddyBearPRV", "BuyBurgersPRV", "BuyExtraBurgersPRV", "BuyHHVGear", "BuyHHVCroissantsPreCabin",
    "BuyHHVHatPaula", "BuyHHVCroissants", "BuyCalorieSticks",
    "GrindRefillRestHotel", "RestTwosonHotel", "RestHHVInn", "RestHHVInnPaula",
    "RestTwosonHotelPreThreed", "RestMagicantHotel", "EnterHotelPrePRV1", "RestHotelPrePRV1",
    "GetBrickRoadCroissant", "GetCave1Hamburger", "GetRC3BottleRocket",
    # Flying Men die for good: a replay after a Magicant wipe may find only the grave.
    "RecruitFlyingMan1", "RecruitFlyingMan2",
    # Saves only move the respawn point.
    "SaveTwoson", "SaveHHV", "SaveTwosonPaula", "PaulaPhoneBelow", "PaulaPhoneUp", "PaulaPhoneLeft", "TwosonPhoneBelow", "TwosonPhoneUp", "TwosonPhoneLeft", "HHVPhoneBelow",
})

_SCALED_KINDS = frozenset({"walk", "talk", "use_item", "shop", "atm", "drop", "give_to", "equip", "phone_save", "teleport_beta", "reload_map"})


def _harden(steps: list[dict[str, Any]]) -> None:
    """Apply anchors, optional flags, and generous timeouts (a passing step costs nothing extra)."""
    for step in steps:
        sid, kind = str(step.get("id")), step["kind"]
        if kind in _SCALED_KINDS:
            step["timeout"] = max(3000, 2 * int(step.get("timeout", 2400)))
        if kind == "heal" or sid in _OPTIONAL:
            step["optional"] = True
        if sid in _WIPE_RESUME:
            step["wipe_resume"] = _WIPE_RESUME[sid]
        _harden(step.get("refill_steps", []))


OPENING_ROUTE: list[dict[str, Any]] = PROLOGUE_ROUTE
ONETT_COMPLETE_ROUTE: list[dict[str, Any]] = (
    PROLOGUE_ROUTE + ONETT_MAIN_ROUTE + GIANT_STEP_ROUTE + POLICE_TWOSON_ROUTE
)
THREED_COMPLETE_ROUTE: list[dict[str, Any]] = ONETT_COMPLETE_ROUTE + TWOSON_THREED_ROUTE
M7_COMPLETE_ROUTE: list[dict[str, Any]] = THREED_COMPLETE_ROUTE + WINTERS_JEFF_ROUTE + ENDGAME_OOB_ROUTE
_harden(M7_COMPLETE_ROUTE)  # the shorter routes share these step dicts

# Export milestone enemy constants for report telemetry
BOSS_ENEMY_IDS = {
    "starman_jr": ENEMY_STARMAN_JR,
    "frank": ENEMY_FRANK,
    "frankystein_mk2": ENEMY_FRANKYSTEIN_MK2,
    "titanic_ant": ENEMY_TITANIC_ANT,
    "captain_strong": ENEMY_CAPTAIN_STRONG,
    "mr_carpainter": ENEMY_MR_CARPAINTER,
}
