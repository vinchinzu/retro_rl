"""João Franco: Prester John and Atlantis, ending as Prime Minister of Portugal.

Story points are ``(chapter, stage)`` from WRAM ``0x603C/0x603D``. Segments with
``verified=False`` are routed but have not been cleared live from the state
their predecessor leaves behind; ``docs/STATUS.md`` says how far each one gets.
"""

from __future__ import annotations

from dataclasses import replace

from ..campaign import (
    CampaignBeat,
    Character,
    Segment,
    boot_beat,
    collector_report,
    depart,
    hire_crew,
    ocean_voyage,
    repair,
    sail,
    story_point,
    trade_loop,
    visit,
    wait_day,
)
from ..harbor_entry import HarborDepartTask
from ..items import AQUAMARINE_TIARA, BALM, ERROLS_PLATE, FLAMBERGE, MAGIC_MURAMASA, PLATE_MAIL, RAPIER
from ..port_actions import BarTask, GuildTask, InnRestTask, ItemShopTask, ShipyardTask
from ..sea_nav_tasks import WorldMapRouteTask
from ..story_tasks import BootProfile, RestDaysTask
from ..trade_corridor import MarketTradeTask
from ..uwnh_state import read_discoveries, read_flagship_cargo, read_flagship_crew, read_state
from ..village_tasks import VillageDiscoverTask
from ..xmenu_tasks import AppointFlagshipTask, AssignCrewDutyTask, EquipItemTask

LISBON = 0
MASSAWA = 74
# Lisbon is on screen from the first intro scene; control starts at 9:00.
BOOT = BootProfile(character="joao", start_port=LISBON, control_from_hour=9)

STONEHENGE = 0
ROYAL_CROWN = 44
#: Amazon tile where Martinez's fleet appears.
NEO_ATLANTIS = (1975, 678)

#: Lines of the Prime Minister ending, verbatim from the ROM.
ENDING_LINES = (
    "replace me as Prime Minister of Portugal",
    "Congratulations, my son, and good luck!",
    "welcomed by the enthusiastic cheers of the crowd",
)

LISBON_TO_MASSAWA = ("madeira", "bissau", "san jorge", "luanda", "sofala", "mombasa", "mogadishu", "massawa")
MASSAWA_TO_LISBON = tuple(reversed(LISBON_TO_MASSAWA[:-1])) + ("lisbon",)
LISBON_TO_BASRA = LISBON_TO_MASSAWA[:-1] + ("muscat", "hormuz", "basra")
BASRA_TO_ISTANBUL = (
    "hormuz", "muscat", "mogadishu", "mombasa", "sofala", "luanda",
    "san jorge", "bissau", "madeira", "seville", "naples", "athens", "istanbul",
)  # fmt: skip
MASSAWA_TO_NAGASAKI = ("mogadishu", "calicut", "malacca", "macao", "nagasaki")
NAGASAKI_TO_LISBON = (
    "sakai", "macao", "malacca", "calicut", "mogadishu",
    "sofala", "luanda", "san jorge", "bissau", "madeira", "lisbon",
)  # fmt: skip
LISBON_TO_SAKAI = tuple(reversed(NAGASAKI_TO_LISBON[:-1]))
ZEITON_TO_BORDEAUX = ("malacca", "calicut", "mogadishu", "sofala", "luanda", "san jorge", "bissau", "madeira", "bordeaux")


def _disc_unavailable(discovery_id: int):
    def _skip(ram) -> bool:
        d = read_discoveries(ram)[discovery_id]
        return (not d.active) or d.discovered

    return _skip


def _disc(
    beat_id: str,
    discovery_id: int,
    *,
    max_search_attempts: int = 24,
    route_timeout_frames: int = 55000,
    max_frames: int = 85000,
) -> CampaignBeat:
    return CampaignBeat(
        beat_id,
        f"Discover village #{discovery_id}",
        VillageDiscoverTask(
            discovery_id=discovery_id,
            max_search_attempts=max_search_attempts,
            route_timeout_frames=route_timeout_frames,
            max_frames=max_frames,
        ),
        skip_if=_disc_unavailable(discovery_id),
    )


def _wp(beat_id: str, x: int, y: int, *, route_timeout_frames: int = 80000) -> CampaignBeat:
    return CampaignBeat(
        beat_id,
        f"Chart ocean waypoint ({x},{y})",
        WorldMapRouteTask(
            f"wp_{x}_{y}",
            target_xy=(x, y),
            dock_on_arrival=False,
            require_port_entry=False,
            approach_radius=8,
            route_timeout_frames=route_timeout_frames,
        ),
    )


def _stock_balms(tag: str, port: str, up_to: int = 6) -> list[CampaignBeat]:
    return [
        wait_day(f"{tag}_shop", min_hour=9, max_hour=16),
        CampaignBeat(f"{tag}_balms", f"{port}: stock {up_to} Balms", ItemShopTask(action="buy", item_id=BALM, up_to=up_to)),
    ]


def _mercator_report(tag: str) -> list[CampaignBeat]:
    return [
        CampaignBeat(f"{tag}_ams_rest", "Rest in Amsterdam if Mercator closed", InnRestTask(target_hour=10, only_if_closed=True)),
        CampaignBeat(f"{tag}_ams_report", "Mercator: report world map", GuildTask(building="cartographer", action="report_map")),
    ]


def _skip_beats(beats: list[CampaignBeat], predicate) -> list[CampaignBeat]:
    out: list[CampaignBeat] = []
    for beat in beats:
        if beat.skip_if is None:
            out.append(replace(beat, skip_if=predicate))
        else:
            prev = beat.skip_if
            out.append(replace(beat, skip_if=lambda ram, p=prev, g=predicate: g(ram) or p(ram)))
    return out


def lisbon_setup(*, equip_rapier: bool = True, fund_and_remodel: bool = True) -> list[CampaignBeat]:
    """Chapter 0 in Lisbon: crew, ship, sword, then starting cash and a cargo refit."""
    beats = [
        visit("ch0_franco_house", "mansion", "Franco House: Duke Leon & Rocco"),
        visit("ch0_bar_goodbye", "bar", "Bar: Lucia & Carlotta (+1,000g)"),
        visit("ch0_guild_enrico", "round_earth", "Round Earth Society: Enrico joins"),
        visit("ch0_item_shop_rapier", "item_shop", "Item Shop: free Rapier"),
        visit("ch0_shipyard_hermes", "shipyard", "Shipyard: Hermes II"),
    ]
    if equip_rapier:
        beats.append(CampaignBeat("ch0_equip_rapier", "Equip the Rapier", EquipItemTask(item_id=RAPIER)))
    if fund_and_remodel:
        beats += [
            CampaignBeat("ch0_rest_10pm", "Rest to 22:00, when Christiana is home alone", InnRestTask(target_hour=22)),
            visit("ch0_christiana_tiara", "mansion", "Franco House: Christiana's Aquamarine Tiara"),
            CampaignBeat("ch0_rest_10am", "Rest to 10:00 for the shops", InnRestTask(target_hour=10)),
            CampaignBeat("ch0_sell_tiara", "Sell the tiara (+2,500g)", ItemShopTask(action="sell", item_id=AQUAMARINE_TIARA)),
            CampaignBeat(
                "ch0_remodel_hermes",
                "Remodel Hermes II: 20 crew, no guns, 100 cargo",
                ShipyardTask(action="remodel_capacity", ship_slot=0, crew_bunks=20, gun_ports=0),
            ),
        ]
    return beats


def opening() -> list[CampaignBeat]:
    return [boot_beat(BOOT), *lisbon_setup()]


def ch1_first_discovery() -> list[CampaignBeat]:
    return [
        depart("ch1_depart_lisbon", min_food=350, min_water=350),
        CampaignBeat(
            "ch1_discover_village",
            "Domingo the stowaway, then discover Stonehenge",
            VillageDiscoverTask(discovery_id=STONEHENGE, route_timeout_frames=28000, max_frames=36000),
            story=(1, 0),
        ),
        sail("ch1_sail_bordeaux", "bordeaux", route_timeout_frames=28000),
        *collector_report("ch1", "bordeaux"),
    ]


def ch1_fame_bridge() -> list[CampaignBeat]:
    """Raise adventure fame past 2,000, fund the Oak Galeass, and contract Mercator."""
    return [
        *_stock_balms("ch1b1", "Bordeaux", up_to=1),
        depart("ch1b_dep_d87", supply_all=False, min_food=400, min_water=400),
        _disc("ch1b_disc_87", 87, max_search_attempts=16, route_timeout_frames=36000, max_frames=50000),
        sail("ch1b_ret_bordeaux1", "bordeaux"),
        *collector_report("ch1b1", "bordeaux"),
        *_stock_balms("ch1b2", "Bordeaux", up_to=4),
        *ocean_voyage(("madeira", "bissau", "san jorge"), tag="ch1b_af1", supply_all=False, min_food=400, min_water=400),
        depart("ch1b_dep_d9", supply_all=False, min_food=400, min_water=400),
        _disc("ch1b_disc_9", 9, max_search_attempts=16, route_timeout_frames=36000, max_frames=50000),
        sail("ch1b_sail_luanda", "luanda"),
        depart("ch1b_dep_d12", supply_all=True),
        _disc("ch1b_disc_12", 12, max_search_attempts=16, route_timeout_frames=36000, max_frames=50000),
        sail("ch1b_sail_sofala", "sofala"),
        *repair("ch1b_rep_sof"),
        *hire_crew("ch1b_hire_sof", 20, only_below=16),
        depart("ch1b_dep_d19", supply_all=True),
        _disc("ch1b_disc_19", 19, max_search_attempts=16, route_timeout_frames=36000, max_frames=50000),
        _disc("ch1b_disc_20", 20, max_search_attempts=16, route_timeout_frames=36000, max_frames=50000),
        sail("ch1b_sail_sofala2", "sofala"),
        *hire_crew("ch1b_hire_sof2", 20, only_below=16),
        *ocean_voyage(("luanda",), tag="ch1b_ret0", supply_all=True),
        *hire_crew("ch1b_hire_lua", 20, only_below=16),
        *ocean_voyage(("san jorge", "bissau", "madeira", "bordeaux"), tag="ch1b_ret", supply_all=False, min_food=400, min_water=400),
        *collector_report("ch1b2", "bordeaux"),
        *ocean_voyage(("amsterdam",), tag="ch2_ams", supply_all=False, min_food=250, min_water=250),
        wait_day("ch2_ams_open", min_hour=9, max_hour=16),
        CampaignBeat("ch2_merc_learn", "Learn Cartography from Mercator", GuildTask(building="cartographer", action="learn_skills")),
        CampaignBeat("ch2_merc_contract", "Contract with Mercator", GuildTask(building="cartographer", action="contract")),
    ]


def ch2_rescue() -> list[CampaignBeat]:
    """Prince Alberto's rescue, from any port with a Bar, Inn and Shipyard."""
    return [
        wait_day("ch2_bar_open", min_hour=10, max_hour=23),
        visit("ch2_bar_rumor", "bar", "Bar: the prince was kidnapped"),
        visit("ch2_inn_domingo", "inn", "Inn: Domingo went to the shipyard"),
        visit("ch2_shipyard_kahn", "shipyard", "Shipyard: duel Kahn, Catalina's rescue", max_cutscene_frames=14000),
        CampaignBeat(
            "ch2_harbor_reveal",
            "Cast off: Domingo is Prince Alberto",
            HarborDepartTask(min_food=250, min_water=250),
            story=(1, 2),
        ),
    ]


def ch2_trial() -> list[CampaignBeat]:
    """Duke Franco's trial, from sea (after ch2_rescue) or inside any port."""
    return [
        CampaignBeat(
            "ch2_depart_for_lisbon",
            "Supply & cast off for Lisbon",
            HarborDepartTask(min_food=250, min_water=250),
            skip_if=lambda ram: read_state(ram).port_rom_index == 255,
        ),
        sail("ch2_sail_lisbon", "lisbon"),
        # The Inn refuses João during the trial, so this burns bar visits.
        wait_day("ch2_lisbon_wait_day", min_hour=4, max_hour=16, max_cycles=36),
        visit("ch2_palace_trial", "palace", "Palace: trial notice"),
        visit("ch2_franco_kahn", "mansion", "Franco House: second duel with Kahn", max_cutscene_frames=14000),
        visit("ch2_palace_save_leon", "palace", "Palace: Alberto clears Duke Franco"),
        visit("ch2_franco_flamberge", "mansion", "Franco House: refuse retirement, receive Flamberge", refuse_phrases=("quit sea travel",)),
        CampaignBeat("ch2_equip_flamberge", "Equip Flamberge", EquipItemTask(item_id=FLAMBERGE)),
        visit("ch2_harbor_farewell", "harbor", "Harbor: Prince Alberto's farewell"),
    ]


def ch2_galeass_and_catalina() -> list[CampaignBeat]:
    """Upgrade to a 99/99 Oak Venetian Galeass in Genoa, cross 8,000 fame, and clear 2.0-2.8."""
    return [
        *ocean_voyage(("seville",), tag="ch2u_sev", supply_all=False, min_food=250, min_water=250),
        visit("ch2u_seville_harbor", "harbor", "Seville Harbor: start chapter 2", story=(2, 0)),
        *ocean_voyage(("genoa",), tag="ch2u_gen", supply_all=False, min_food=250, min_water=250),
        wait_day("ch2u_sy1", min_hour=9, max_hour=16),
        CampaignBeat(
            "ch2u_build_vg",
            "Order 99/99 Oak Venetian Galeass (400 crew, 0 guns)",
            ShipyardTask(action="buy_new", ship_slot=6, crew_bunks=400, gun_ports=0, hull_material=3),
        ),
        # While Oak Galeass builds (~45-60d): keep 3 Balms in Barcelona (saving gold for Havana supplies),
        # then Havana (id=40, 38) -> Bordeaux (Mordes + 6 Balms) -> Amsterdam -> Genoa
        *ocean_voyage(("barcelona",), tag="ch2m_bcn", supply_all=False, min_food=250, min_water=250),
        *_stock_balms("ch2m_bcn", "Barcelona", up_to=3),
        *ocean_voyage(("seville", "madeira", "havana"), tag="ch2m_out", supply_all=True),
        *repair("ch2m_rep_hav1"),
        depart("ch2m_dep_d40", supply_all=True),
        _disc("ch2m_disc_40", 40, max_search_attempts=16, route_timeout_frames=36000, max_frames=50000),
        sail("ch2m_sail_hav2", "havana"),
        depart("ch2m_dep_d38", supply_all=True),
        _disc("ch2m_disc_38", 38, max_search_attempts=16, route_timeout_frames=36000, max_frames=50000),
        sail("ch2m_sail_hav3", "havana"),
        *repair("ch2m_rep_hav3"),
        *ocean_voyage(("madeira", "bordeaux"), tag="ch2m_ret", supply_all=True),
        *collector_report("ch2m", "bordeaux"),
        *_stock_balms("ch2m_bdx", "Bordeaux", up_to=6),
        *ocean_voyage(("amsterdam",), tag="ch2m_ams", supply_all=True),
        *_mercator_report("ch2m"),
        *ocean_voyage(("seville", "genoa"), tag="ch2m_gen", supply_all=True),
        wait_day("ch2u_sy_pick", min_hour=9, max_hour=16),
        CampaignBeat("ch2u_pickup_vg", "Pick up finished Oak Venetian Galeass in Genoa", ShipyardTask(action="repair")),
        CampaignBeat("ch2u_appoint_vg", "Appoint Joao Captain of Oak Venetian Galeass", AppointFlagshipTask(ship_slot=1)),
        wait_day("ch2u_sy2", min_hour=9, max_hour=16),
        CampaignBeat("ch2u_sell_hermes", "Sell Hermes II (slot 0)", ShipyardTask(action="sell", ship_slot=0)),
        *hire_crew("ch2u_hire", 65),
        CampaignBeat("ch2u_duty", "Set 80% nav / 20% lookout for fast charting", AssignCrewDutyTask(nav_pct=80, lookout_pct=20)),
        *ocean_voyage(("barcelona",), tag="ch2u_bcn", supply_all=False, min_food=400, min_water=400),
        *_stock_balms("ch2u_bcn", "Barcelona", up_to=6),
        *hire_crew("ch2u_hire_bcn", 65, only_below=55),
        # Ensure >= $40k operating cash before the Indian Ocean voyage (no-op when Havana discoveries funded it).
        *_skip_beats(
            [
                *ocean_voyage(("athens",), tag="ch2u_ath", supply_all=False, min_food=800, min_water=800),
                *trade_loop("athens", "Art", "istanbul", "Carpet", tag="ch2u_tr", cycles=3, buy_quantity=300, min_food=300, min_water=300, sell_final=True),
            ],
            lambda ram: (read_state(ram).gold or 0) >= 40000,
        ),
        # Eastern voyage: Africa -> India -> Dili (id=17, 23, 86 Moa) -> Bordeaux + Amsterdam (>8,000 fame)
        *ocean_voyage(("madeira", "bissau", "san jorge", "luanda"), tag="e4_af1", supply_all=False, min_food=1500, min_water=1500),
        *ocean_voyage(("sofala",), tag="e4_af2", supply_all=True, route_timeout_frames=50000),
        depart("e4_dep_d17", supply_all=True),
        _disc("e4_disc_17", 17),
        sail("e4_sail_mog", "mogadishu", route_timeout_frames=50000),
        *ocean_voyage(("diu",), tag="e4_diu", supply_all=False, min_food=1000, min_water=1000),
        *repair("e4_rep_diu"),
        *hire_crew("e4_hire_diu", 55, only_below=48),
        depart("e4_dep_d23", supply_all=True),
        _disc("e4_disc_23", 23),
        sail("e4_ret_diu", "diu", route_timeout_frames=50000),
        *ocean_voyage(("malacca", "dili"), tag="e4_out", supply_all=True),
        *repair("e4_rep_dili0"),
        *hire_crew("e4_hire_dili0", 55, only_below=48),
        depart("e4_dep_d86", supply_all=True),
        _disc("e4_disc_86", 86, route_timeout_frames=60000, max_frames=85000),
        sail("e4_ret_dili", "dili", route_timeout_frames=60000),
        *repair("e4_rep_dili1"),
        *hire_crew("e4_hire_dili1", 55, only_below=48),
        *ocean_voyage(("malacca", "calicut"), tag="e4_r1", supply_all=False, min_food=1000, min_water=1000),
        *ocean_voyage(
            ("mogadishu", "sofala", "luanda", "san jorge", "bissau", "madeira", "bordeaux"),
            tag="e4_r2",
            supply_all=True,
            route_timeout_frames=55000,
        ),
        *collector_report("e4_mordes", "bordeaux"),
        *_stock_balms("e4_bdx", "Bordeaux", up_to=6),
        *repair("e4_bdx_rep"),
        *ocean_voyage(("amsterdam",), tag="e4_ams", supply_all=False, min_food=800, min_water=800),
        *_mercator_report("e4_merc"),
        # Chapter 2 Catalina ambush sequence (2.0 -> 2.8).
        # Ambush #1/#2 can shift by 1 port depending on where 2.0->2.1 fired; hop
        # major ports (each with Bar/Inn/Shipyard) until Catalina's sea ambush is
        # evaded (2.6), then finish Ali (2.7) and Carlotta in Lisbon (2.8).
        wait_day("c2_ams_bar_open", min_hour=10, max_hour=23, max_cycles=48),
        visit("c2_ams_bar", "bar", "Amsterdam Bar"),
        *hire_crew("c2_hire_ams", 55, only_below=35),
        visit("c2_ams_inn", "inn", "Amsterdam Inn"),
        *[
            beat
            for idx, port in enumerate(("bordeaux", "lisbon", "seville", "bordeaux", "seville", "lisbon", "seville"))
            for beat in _skip_beats(
                [
                    *ocean_voyage((port,), tag=f"c2_h{idx}", supply_all=False, min_food=200, min_water=200, route_timeout_frames=60000, battle_mode="flee"),
                    *_skip_beats(
                        [
                            wait_day(f"c2_h{idx}_bar_open", min_hour=10, max_hour=23, max_cycles=48),
                            visit(f"c2_h{idx}_bar", "bar", f"{port.title()} Bar"),
                            visit(f"c2_h{idx}_inn", "inn", f"{port.title()} Inn"),
                        ],
                        lambda ram: story_point(ram) >= (2, 6),
                    ),
                ],
                lambda ram: story_point(ram) >= (2, 6),
            )
        ],
        *repair("c2_repair_ambush"),
        wait_day("c2_sv_ali_open", min_hour=10, max_hour=23, max_cycles=48),
        visit("c2_sv_bar_ali", "bar", "Bar: Ali rescued Joao", story=(2, 7)),
        *_skip_beats(
            ocean_voyage(("lisbon",), tag="c2_lis3", supply_all=False, min_food=200, min_water=200),
            lambda ram: read_state(ram).port_rom_index == 0,
        ),
        wait_day("c2_lis3_bar_open", min_hour=10, max_hour=23, max_cycles=48),
        visit("c2_lis3_bar_carlotta", "bar", "Lisbon Bar: Carlotta / Ali clue", story=(2, 8)),
        CampaignBeat(
            "c2_lis3_dismiss",
            "Dismiss extra ambush crew down to 55 for Grand Voyage range",
            BarTask(action="dismiss", count=55),
            skip_if=lambda ram: (read_flagship_crew(ram) or 0) <= 60,
        ),
    ]


def ch2_grand_voyage() -> list[CampaignBeat]:
    """Grand Americas / SE Asia / wide-open Pacific discovery loop (~25,000 fame, $450k+ gold)."""
    return [
        *hire_crew("am_hire_lisbon", 55, only_below=50),
        *ocean_voyage(("madeira", "cayenne", "pernambuco"), tag="am_s", min_food=200, min_water=200),
        wait_day("am_pern_shop_open", min_hour=9, max_hour=16),
        CampaignBeat("am_buy_plate_mail", "Pernambuco: buy Plate Mail ($8k)", ItemShopTask(action="buy", item_id=PLATE_MAIL, up_to=1)),
        CampaignBeat("am_equip_plate_mail", "Equip Plate Mail", EquipItemTask(item_id=PLATE_MAIL)),
        *ocean_voyage(("rio de janeiro",), tag="am_rio0", min_food=200, min_water=200),
        *repair("am_repair_rio0"),
        *hire_crew("am_hire_rio0", 55, only_below=48),
        depart("gp_dep_rio54", min_food=200, min_water=200, supply_all=True),
        _disc("gp_d54", 54),
        sail("gp_ret_rio54", "rio de janeiro", route_timeout_frames=50000),
        *ocean_voyage(("luanda",), tag="gp_sa", min_food=200, min_water=200, route_timeout_frames=60000),
        *repair("gp_rep_luanda"),
        *hire_crew("gp_hire_luanda", 55, only_below=48),
        depart("gp_dep_luanda16", min_food=200, min_water=200, supply_all=True),
        _disc("gp_d16", 16),
        sail("gp_sail_sofala", "sofala", route_timeout_frames=50000),
        *ocean_voyage(("mogadishu", "calicut", "malacca"), tag="gp_ind", min_food=200, min_water=200, route_timeout_frames=50000),
        *repair("gp_rep_malacca"),
        *hire_crew("gp_hire_malacca", 55, only_below=48),
        # SE Asia + Australia
        depart("gp_dep_mal", min_food=200, min_water=200, supply_all=True),
        *(_disc(f"gp_d{d}", d) for d in (25, 26, 27, 28, 72)),
        sail("gp_sail_sunda", "sunda", route_timeout_frames=50000),
        *repair("gp_rep_sunda"),
        *hire_crew("gp_hire_sunda", 55, only_below=48),
        depart("gp_dep_sunda", min_food=200, min_water=200, supply_all=True),
        _disc("gp_d83", 83),
        _disc("gp_d73", 73),
        sail("gp_sail_dili", "dili", route_timeout_frames=50000),
        *repair("gp_rep_dili0"),
        *hire_crew("gp_hire_dili0", 55, only_below=48),
        depart("gp_dep_aus", min_food=200, min_water=200, supply_all=True),
        *(_disc(f"gp_d{d}", d) for d in (75, 76, 77)),
        sail("gp_ret_dili", "dili", route_timeout_frames=55000),
        *repair("gp_rep_dili1"),
        *hire_crew("gp_hire_dili1", 55, only_below=48),
        depart("gp_dep_amboa", min_food=200, min_water=200, supply_all=True),
        _disc("gp_d74", 74),
        _disc("gp_d82", 82),
        sail("gp_sail_amboa", "amboa", route_timeout_frames=45000),
        *repair("gp_rep_amboa0"),
        *hire_crew("gp_hire_amboa0", 55, only_below=48),
        depart("gp_dep_amboa_e", min_food=200, min_water=200, supply_all=True),
        *(_disc(f"gp_d{d}", d) for d in (81, 80, 79)),
        sail("gp_ret_amboa_e", "amboa", route_timeout_frames=60000),
        *repair("gp_rep_amboa1"),
        *hire_crew("gp_hire_amboa1", 52, only_below=46),
        # Wide-open Pacific crossing to Panama & Guatemala (avoids Cape Horn)
        depart("gp_dep_pac_e", min_food=200, min_water=200, supply_all=True),
        _disc("gp_d93", 93, route_timeout_frames=60000, max_frames=90000),
        _disc("gp_d94", 94, route_timeout_frames=60000, max_frames=90000),
        _disc("gp_d97_moai", 97, route_timeout_frames=90000, max_frames=120000),
        sail("gp_sail_panama", "panama", route_timeout_frames=70000),
        *repair("gp_rep_panama0"),
        *hire_crew("gp_hire_panama0", 55, only_below=48),
        depart("gp_dep_pan_s", min_food=200, min_water=200, supply_all=True),
        *(_disc(f"gp_d{d}", d) for d in (63, 62, 96, 61, 60)),
        sail("gp_ret_pan_s", "panama", route_timeout_frames=60000),
        *repair("gp_rep_panama1"),
        *hire_crew("gp_hire_panama1", 55, only_below=48),
        *ocean_voyage(("guatemala",), tag="gp_guat", min_food=200, min_water=200),
        depart("gp_dep_guat", min_food=200, min_water=200, supply_all=True),
        *(_disc(f"gp_d{d}", d) for d in (64, 65, 66, 67, 68, 70, 71)),
        sail("gp_ret_guat", "guatemala", route_timeout_frames=60000),
        *repair("gp_rep_guat"),
        *hire_crew("gp_hire_guat", 52, only_below=46),
        *ocean_voyage(("amboa",), tag="gp_pac_w", min_food=200, min_water=200, route_timeout_frames=90000),
        *repair("gp_rep_amboa2"),
        *hire_crew("gp_hire_amboa2", 55, only_below=48),
        # Return via China -> Zeiton (Balms) -> Bordeaux Mordes -> Amsterdam Mercator
        depart("gp_dep_amboa_n", min_food=200, min_water=200, supply_all=True),
        _disc("gp_d85", 85),
        _disc("gp_d84", 84),
        sail("gp_sail_bankao", "bankao", route_timeout_frames=50000),
        *ocean_voyage(("macao", "zeiton"), tag="gp_china", min_food=200, min_water=200, route_timeout_frames=50000),
        *_stock_balms("gp_zeiton", "Zeiton", up_to=6),
        *repair("gp_rep_zeiton"),
        *hire_crew("gp_hire_zeiton", 55, only_below=48),
        *ocean_voyage(ZEITON_TO_BORDEAUX, tag="gp_home", min_food=200, min_water=200, route_timeout_frames=55000),
        *collector_report("gp_mordes", "bordeaux"),
        *_stock_balms("gp_bdx", "Bordeaux", up_to=6),
        *repair("gp_rep_bdx"),
        *hire_crew("gp_hire_bdx", 60, only_below=52),
        *ocean_voyage(("amsterdam",), tag="gp_merc", min_food=200, min_water=200),
        *_mercator_report("gp"),
    ]


def ch3_ali_sapha() -> list[CampaignBeat]:
    return [
        *ocean_voyage(("lisbon",), tag="ch3_to_lis", min_food=200, min_water=200),
        *ocean_voyage(LISBON_TO_BASRA, tag="ch3b", min_food=200, min_water=200, route_timeout_frames=50000),
        wait_day("ch3b_basra_wait_day", min_hour=8),
        visit("ch3b_basra_bar_sapha", "bar", "Basra Bar: Ali's sister Sapha", story=(2, 9)),
        *repair("ch3b_rep_basra"),
        *hire_crew("ch3b_hire_basra", 60, only_below=50),
        *ocean_voyage(BASRA_TO_ISTANBUL, tag="ch3c", min_food=200, min_water=200, route_timeout_frames=50000),
        visit("ch3c_istanbul_inn_ali", "inn", "Istanbul Inn: tell Ali about Sapha", story=(3, 0)),
        *repair("ch3c_rep_ist"),
        *hire_crew("ch3c_hire_ist", 60, only_below=50),
        *ocean_voyage(("athens",), tag="ch3d_ath", min_food=200, min_water=200, route_timeout_frames=50000),
        # One Galeass Art/Carpet trade cycle guarantees $700k+ for both *-grade endgame items on any seed.
        *_skip_beats(
            trade_loop("athens", "Art", "istanbul", "Carpet", tag="ch3_tr", buy_quantity=400, cycles=1, sell_final=True),
            lambda ram: (read_state(ram).gold or 0) >= 620000,
        ),
        *ocean_voyage(("lisbon",), tag="ch3d_lis", min_food=200, min_water=200, route_timeout_frames=50000),
        visit("ch3d_lisbon_inn_ali", "inn", "Lisbon Inn: Ali's Massawa lead", story=(3, 2)),
        *repair("ch3d_rep_lis"),
        *hire_crew("ch3d_hire_lis", 60, only_below=50),
    ]


def ch4_massawa() -> list[CampaignBeat]:
    return [
        *ocean_voyage(LISBON_TO_MASSAWA, tag="ch4a", min_food=200, min_water=200, route_timeout_frames=50000),
        visit("ch4a_massawa_mosque", "church", "Massawa Mosque: Atlantis lead", story=(3, 3)),
        visit("ch4a_massawa_tafari", "mansion", "Massawa Mansion: Lord Tafari & Meconbe", story=(3, 4)),
        visit("ch4a_massawa_harbor", "harbor", "Massawa Harbor: departure scene", story=(3, 5)),
        *repair("ch4a_rep_massawa"),
        *hire_crew("ch4a_hire_massawa", 60, only_below=50),
        *ocean_voyage(MASSAWA_TO_LISBON, tag="ch4b", min_food=200, min_water=200, route_timeout_frames=50000),
        wait_day("ch4b_lisbon_wait_day"),
        visit("ch4b_lisbon_pietro", "mansion", "Franco House: Pietro goes for the Staff", story=(3, 6), max_cutscene_frames=10000),
        *repair("ch4b_rep_lis"),
        *hire_crew("ch4b_hire_lis", 60, only_below=50),
    ]


def ch4_turkish_alert() -> list[CampaignBeat]:
    """Stock Balms in Bordeaux, sail to Massawa, and wait out the 30-day Turkish attack clock."""
    return [
        *ocean_voyage(("bordeaux",), tag="ch4c_bdx", min_food=200, min_water=200),
        *_stock_balms("ch4c_bdx", "Bordeaux", up_to=6),
        *ocean_voyage(LISBON_TO_MASSAWA, tag="ch4c", min_food=200, min_water=200, route_timeout_frames=50000),
        visit("ch4c_massawa_tafari_clock", "mansion", "Massawa Mansion: start the attack clock", max_cutscene_frames=8000),
        CampaignBeat("ch4c_massawa_wait_31d", "Rest 31 days in Massawa", RestDaysTask(days=31)),
        *_skip_beats(
            [
                beat
                for i in range(1, 12)
                for beat in (
                    visit(f"ch4d_tafari_poll_{i}", "mansion", "Massawa Mansion: check if Turks arrived", max_cutscene_frames=8000),
                    CampaignBeat(f"ch4d_tafari_wait_{i}", "Rest 3 more days in Massawa for Turks", RestDaysTask(days=3)),
                )
            ]
            + [visit("ch4d_tafari_alert", "mansion", "Massawa Mansion: the Turks are coming", story=(3, 7), max_cutscene_frames=8000)],
            lambda ram: story_point(ram) >= (3, 7),
        ),
        visit("ch4d_tafari_accept", "mansion", "Massawa Mansion: accept the defense", story=(3, 8), max_cutscene_frames=8000),
        visit("ch4d_harbor_catalina", "harbor", "Massawa Harbor: Catalina stands aside", story=(3, 9), max_cutscene_frames=8000),
        *repair("ch4c_rep_massawa"),
    ]


#: Light stores for the short Massawa - Mecca crossing; a full hold slows the escape.
GALEASS_TURK_LOAD = {"supply_all": False, "min_food": 300, "min_water": 300}


def _turks_evaded(ram) -> bool:
    return story_point(ram) >= (3, 12)


def _in_massawa(ram) -> bool:
    return read_state(ram).port_rom_index == MASSAWA


def _fleet_2_crossing(n: int) -> list[CampaignBeat]:
    return [
        *repair(f"ch4d_rep_mass_{n}"),
        *hire_crew(f"ch4d_hire_mass_{n}", 300, only_below=220),
        *ocean_voyage(("mecca", "massawa"), tag=f"ch4d_crossing_{n}", route_timeout_frames=100000, **GALEASS_TURK_LOAD),
    ]


def ch4_turkish_fleets() -> list[CampaignBeat]:
    """Hire 210+ crew in Massawa/Mecca, evade both Turkish fleets, collect Staff & Royal Crown."""
    return [
        *hire_crew("ch4d_hire_mass0", 300, only_below=220),
        *ocean_voyage(("mecca",), tag="ch4d", **GALEASS_TURK_LOAD),
        *hire_crew("ch4d_hire_mecca_0", 300, only_below=220),
        *(
            beat
            for i in range(1, 5)
            for beat in (
                CampaignBeat(f"ch4d_wait_{i}", "Rest 7d in Mecca (fleets gather + tavern refills)", RestDaysTask(days=7)),
                *hire_crew(f"ch4d_hire_mecca_{i}", 300, only_below=220),
            )
        ),
        depart("ch4d_depart_fleet_1", **GALEASS_TURK_LOAD),
        sail("ch4d_evade_fleet_1", "massawa", route_timeout_frames=100000, story=(3, 10)),
        *(replace(beat, skip_if=_turks_evaded) for n in range(1, 5) for beat in _fleet_2_crossing(n)),
        *(replace(beat, skip_if=_in_massawa) for beat in ocean_voyage(("massawa",), tag="ch4d_home", **GALEASS_TURK_LOAD)),
        visit("ch4d_massawa_staff", "inn", "Massawa Inn: Staff of Poseidon from Pietro", story=(3, 13), max_cutscene_frames=8000),
        visit("ch4d_massawa_crown", "mansion", "Massawa Mansion: Royal Crown", story=(3, 14), max_cutscene_frames=8000),
        visit("ch4d_massawa_peace", "harbor", "Massawa Harbor: Catalina reconciled", story=(4, 0), max_cutscene_frames=8000),
    ]


def _fame_40k(ram) -> bool:
    return (read_state(ram).adventure_fame or 0) >= 40000


def _cayenne_crew_ready(ram) -> bool:
    return (read_flagship_crew(ram) or 0) >= 380


def ch5_neo_atlantis() -> list[CampaignBeat]:
    """Zipangu -> 40,000 fame push -> Errol's Plate + Magic Muramasa -> Martinez -> Ending."""
    hire_cayenne: list[CampaignBeat] = []
    for i in range(1, 70):
        hire_cayenne += [
            CampaignBeat(f"ch5e_cay_wait_hire_{i}", "Rest 7d for Cayenne tavern refresh", RestDaysTask(days=7), skip_if=_cayenne_crew_ready),
            wait_day(f"ch5e_cay_hire_open_{i}", min_hour=10, max_hour=23, skip_if=_cayenne_crew_ready),
            CampaignBeat(f"ch5e_cay_hire_{i}", "Cayenne Bar: hire sailors up to 400", BarTask(action="recruit", up_to=400), skip_if=_cayenne_crew_ready),
        ]

    return [
        # 5a: Massawa (4.1) -> Goa (Balms) -> Nagasaki (5.0) -> Japan discoveries -> Sakai -> Bordeaux + Amsterdam
        wait_day("ch5a_massawa_bar_open", min_hour=10, max_hour=23),
        visit("ch5a_massawa_zipangu", "bar", "Massawa Bar: Enrico wants to see Zipangu", story=(4, 1), max_cutscene_frames=8000),
        *repair("ch5a_rep_massawa"),
        *ocean_voyage(("goa",), tag="ch5a_goa", min_food=200, min_water=200, route_timeout_frames=50000),
        *_stock_balms("ch5a_goa", "Goa", up_to=6),
        *repair("ch5a_rep_goa"),
        *ocean_voyage(("malacca", "macao", "nagasaki"), tag="ch5a_e", min_food=200, min_water=200, route_timeout_frames=55000),
        visit("ch5a_nagasaki_harbor", "harbor", "Nagasaki Harbor: Enrico's farewell", story=(5, 0), max_cutscene_frames=8000),
        *repair("ch5a_rep_nag"),
        depart("ch5a_dep_jp", min_food=200, min_water=200, supply_all=True),
        *(_disc(f"ch5a_d{d}", d) for d in (30, 32, 31)),
        sail("ch5a_sail_sakai", "sakai", route_timeout_frames=50000),
        *repair("ch5a_rep_sakai"),
        *ocean_voyage(("zeiton",), tag="ch5b_z", min_food=200, min_water=200, route_timeout_frames=50000),
        *_stock_balms("ch5b_zeiton", "Zeiton", up_to=6),
        *repair("ch5b_rep_zeiton"),
        *ocean_voyage(ZEITON_TO_BORDEAUX, tag="ch5b_home", min_food=200, min_water=200, route_timeout_frames=55000),
        *collector_report("ch5b_mordes", "bordeaux"),
        *_stock_balms("ch5b_bdx", "Bordeaux", up_to=6),
        *repair("ch5b_rep_bdx"),
        *ocean_voyage(("amsterdam",), tag="ch5b_ams", min_food=200, min_water=200),
        *_mercator_report("ch5b"),
        # 5a-push: Open-ocean Atlantic + Indian + Pacific Mercator sweeps (+ d39 & d69 for Mordes) -> >=40,000 fame
        wait_day("fa_ams_bar_open", min_hour=10, max_hour=23),
        CampaignBeat("fa_ams_dismiss", "Amsterdam Bar: dismiss down to 60 crew", BarTask(action="dismiss", count=60)),
        *_skip_beats(
            [
                # Atlantic + Indian + Pacific Mercator sweeps (avoids high-Arctic ice traps)
                depart("atl_dep_1", min_food=200, min_water=200, supply_all=True),
                _wp("atl_1a", 2050, 330),
                sail("atl_sail_hav", "havana", route_timeout_frames=80000),
                *repair("atl_rep_hav"),
                *hire_crew("atl_hire_hav", 55, only_below=48),
                depart("atl_dep_2", min_food=200, min_water=200, supply_all=True),
                _wp("atl_2a", 2020, 440),
                sail("atl_sail_mad", "madeira", route_timeout_frames=80000),
                *repair("atl_rep_mad"),
                depart("atl_dep_3", min_food=200, min_water=200, supply_all=True),
                _wp("atl_3a", 2080, 540),
                sail("atl_sail_cay", "cayenne", route_timeout_frames=80000),
                *repair("atl_rep_cay"),
                depart("atl_dep_4", min_food=200, min_water=200, supply_all=True),
                _wp("atl_4a", 30, 620),
                sail("atl_sail_sj", "san jorge", route_timeout_frames=80000),
                *repair("atl_rep_sj"),
                depart("atl_dep_5", min_food=200, min_water=200, supply_all=True),
                _wp("atl_5a", 40, 720),
                sail("atl_sail_pern", "pernambuco", route_timeout_frames=80000),
                *repair("atl_rep_pern"),
                depart("atl_dep_6", min_food=200, min_water=200, supply_all=True),
                _wp("atl_6a", 80, 750),
                sail("atl_sail_luanda", "luanda", route_timeout_frames=80000),
                *repair("atl_rep_luanda"),
                depart("atl_dep_7", min_food=200, min_water=200, supply_all=True),
                _wp("atl_7a", 50, 920),
                sail("atl_sail_rio", "rio de janeiro", route_timeout_frames=90000),
                *repair("atl_rep_rio"),
                *hire_crew("atl_hire_rio", 55, only_below=48),
                depart("atl_dep_8", min_food=200, min_water=200, supply_all=True),
                _wp("atl_8a", 200, 930),
                sail("atl_sail_sofala", "sofala", route_timeout_frames=90000),
                *repair("atl_rep_sofala"),
                *hire_crew("atl_hire_sofala", 55, only_below=48),
                depart("io_dep_1", min_food=200, min_water=200, supply_all=True),
                _wp("io_1a", 540, 830),
                _wp("io_1b", 740, 830),
                sail("io_sail_dili1", "dili", route_timeout_frames=90000),
                *repair("io_rep_dili1"),
                depart("io_dep_2", min_food=200, min_water=200, supply_all=True),
                _wp("io_2a", 720, 700),
                _wp("io_2b", 540, 700),
                sail("io_sail_sofala2", "sofala", route_timeout_frames=90000),
                *repair("io_rep_sofala2"),
                depart("io_dep_3", min_food=200, min_water=200, supply_all=True),
                _wp("io_3a", 540, 580),
                _wp("io_3b", 720, 580),
                sail("io_sail_sunda3", "sunda", route_timeout_frames=90000),
                *ocean_voyage(("zeiton",), tag="io_z", min_food=200, min_water=200, route_timeout_frames=55000),
                *_stock_balms("io_z", "Zeiton", up_to=6),
                *ocean_voyage(("sakai",), tag="io_sak", min_food=200, min_water=200, route_timeout_frames=50000),
                *repair("io_rep_sak"),
                *hire_crew("io_hire_sak", 55, only_below=48),
                depart("pac_dep_1", min_food=200, min_water=200, supply_all=True),
                _wp("pac_1a", 1250, 210),
                _wp("pac_1b", 1460, 220),
                sail("pac_sail_guat1", "guatemala", route_timeout_frames=100000),
                *repair("pac_rep_guat1"),
                *hire_crew("pac_hire_guat1", 55, only_below=48),
                depart("pac_dep_2", min_food=200, min_water=200, supply_all=True),
                _wp("pac_2a", 1480, 290),
                _wp("pac_2b", 1220, 290),
                sail("pac_sail_sakai2", "sakai", route_timeout_frames=90000),
                *repair("pac_rep_sakai2"),
                *hire_crew("pac_hire_sakai2", 55, only_below=48),
                depart("pac_dep_3", min_food=200, min_water=200, supply_all=True),
                _wp("pac_3a", 1220, 385),
                _wp("pac_3b", 1500, 385),
                sail("pac_sail_guat3", "guatemala", route_timeout_frames=90000),
                *repair("pac_rep_guat3"),
                *hire_crew("pac_hire_guat3", 55, only_below=48),
                depart("pac_dep_4", min_food=200, min_water=200, supply_all=True),
                _wp("pac_4a", 1500, 480),
                _wp("pac_4b", 1200, 480),
                sail("pac_sail_amboa4", "amboa", route_timeout_frames=90000),
                *repair("pac_rep_amboa4"),
                *hire_crew("pac_hire_amboa4", 55, only_below=48),
                depart("pac_dep_5", min_food=200, min_water=200, supply_all=True),
                _wp("pac_5a", 1280, 760),
                _wp("pac_5b", 1560, 760),
                sail("pac_sail_pan5", "panama", route_timeout_frames=100000),
                *repair("pac_rep_pan5"),
                *hire_crew("pac_hire_pan5", 55, only_below=48),
                depart("pac_dep_6", min_food=200, min_water=200, supply_all=True),
                _wp("pac_6a", 1500, 610),
                _wp("pac_6b", 1200, 610),
                sail("pac_sail_amboa6", "amboa", route_timeout_frames=90000),
                *repair("pac_rep_amboa6"),
                *ocean_voyage(("zeiton",), tag="pac_z", min_food=200, min_water=200, route_timeout_frames=50000),
                *_stock_balms("pac_z", "Zeiton", up_to=6),
                *ocean_voyage(ZEITON_TO_BORDEAUX, tag="pac_home", min_food=200, min_water=200, route_timeout_frames=55000),
                *_stock_balms("pac_bdx", "Bordeaux", up_to=6),
                *repair("pac_rep_bdx"),
                *ocean_voyage(("amsterdam",), tag="pac_ams", min_food=200, min_water=200),
                *_mercator_report("pac"),
            ],
            _fame_40k,
        ),
        # Final Barents + Southern Ocean safety push (only runs if still < 40,000 fame)
        *_skip_beats(
            [
                depart("p40_dep_n", min_food=200, min_water=200, supply_all=True),
                _wp("p40_n1", 420, 45),
                _wp("p40_n2", 420, 105),
                sail("p40_ret_ams1", "amsterdam", route_timeout_frames=80000),
                *repair("p40_rep_ams1"),
                *ocean_voyage(("madeira", "cayenne", "pernambuco", "rio de janeiro"), tag="p40_to_rio", min_food=200, min_water=200, route_timeout_frames=60000),
                *repair("p40_rep_rio"),
                depart("p40_dep_so", min_food=200, min_water=200, supply_all=True),
                _wp("p40_so1", 2100, 1005),
                _wp("p40_so2", 150, 1005),
                _wp("p40_so3", 360, 1005),
                _wp("p40_so4", 600, 1005),
                _wp("p40_so5", 860, 1005),
                _wp("p40_so6", 720, 950),
                _wp("p40_so7", 460, 950),
                sail("p40_sail_sofala", "sofala", route_timeout_frames=100000),
                *repair("p40_rep_sofala"),
                *hire_crew("p40_hire_sofala", 55, only_below=48),
                *ocean_voyage(("luanda", "san jorge", "bissau", "madeira", "bordeaux"), tag="p40_home", min_food=200, min_water=200, route_timeout_frames=55000),
                *_stock_balms("p40_bdx", "Bordeaux", up_to=6),
                *repair("p40_rep_bdx"),
                *ocean_voyage(("amsterdam",), tag="p40_ams", min_food=200, min_water=200),
                *_mercator_report("p40"),
            ],
            _fame_40k,
        ),
        # Final Arctic discovery push (only runs if still < 40,000 fame after ocean sweeps)
        *_skip_beats(
            [
                *ocean_voyage(("bergen",), tag="arc_b1", min_food=200, min_water=200),
                depart("arc_dep_wa", min_food=200, min_water=200, supply_all=True),
                *(_disc(f"arc_d{d}", d, route_timeout_frames=80000, max_frames=110000) for d in (92, 91, 90)),
                sail("arc_ret_bergen", "bergen", route_timeout_frames=80000),
                *repair("arc_rep_bergen"),
                *hire_crew("arc_hire_bergen", 60, only_below=50),
                *ocean_voyage(("bordeaux",), tag="arc_bdx1", min_food=200, min_water=200),
                *collector_report("arc_mordes1", "bordeaux"),
                *_stock_balms("arc_bdx1", "Bordeaux", up_to=6),
                *repair("arc_rep_bdx1"),
                *ocean_voyage(("amsterdam",), tag="arc_ams1", min_food=200, min_water=200),
                *_mercator_report("arc1"),
            ],
            _fame_40k,
        ),
        *_skip_beats(
            [
                *ocean_voyage(("bergen",), tag="ea_b1", min_food=200, min_water=200),
                wait_day("ea_bgn_bar", min_hour=10, max_hour=23),
                CampaignBeat("ea_bgn_dismiss", "Dismiss to 45 crew for 61d East Arctic range", BarTask(action="dismiss", count=45)),
                depart("ea_dep_bgn", min_food=200, min_water=200, supply_all=True),
                _disc("ea_d88", 88, route_timeout_frames=90000, max_frames=120000),
                sail("ea_ret_bgn", "bergen", route_timeout_frames=90000),
                *repair("ea_rep_bgn"),
                *hire_crew("ea_hire_bgn", 60, only_below=52),
                *ocean_voyage(("amsterdam",), tag="ea_ams0", min_food=200, min_water=200),
                *_mercator_report("ea0"),
                *ocean_voyage(("bordeaux",), tag="ea_bdx0", min_food=200, min_water=200),
                *collector_report("ea_mordes0", "bordeaux"),
                *_stock_balms("ea_bdx0", "Bordeaux", up_to=6),
                *repair("ea_rep_bdx0"),
                *ocean_voyage(("amsterdam",), tag="ea_ams_ret", min_food=200, min_water=200),
            ],
            _fame_40k,
        ),
        *_skip_beats(
            [
                depart("na_dep_ams", min_food=200, min_water=200, supply_all=True),
                _wp("na_1", 1980, 240),
                _wp("na_2", 1930, 390),
                sail("na_sail_hav", "havana", route_timeout_frames=80000),
                *repair("na_rep_hav"),
                depart("na_dep_carib", min_food=200, min_water=200, supply_all=True),
                _wp("na_3", 1750, 480),
                _wp("na_4", 1860, 560),
                _wp("na_5", 1920, 560),
                _wp("na_6", 2020, 500),
                _wp("na_7", 2060, 410),
                sail("na_ret_ams", "amsterdam", route_timeout_frames=80000),
                *repair("na_rep_ams"),
                *_mercator_report("na"),
            ],
            _fame_40k,
        ),
        # Final Mediterranean discovery safety net (only runs if still < 40,000 fame after na)
        *_skip_beats(
            [
                *ocean_voyage(("seville",), tag="f40_sev", min_food=200, min_water=200),
                depart("f40_dep_d1", min_food=200, min_water=200, supply_all=True),
                _disc("f40_d1", 1, route_timeout_frames=60000, max_frames=85000),
            ],
            _fame_40k,
        ),
        replace(
            sail("f40_ret_sev", "seville", route_timeout_frames=60000),
            skip_if=lambda ram: read_state(ram).port_rom_index != 255,
        ),
        *_skip_beats(
            [
                *ocean_voyage(("bordeaux",), tag="f40_bdx", min_food=200, min_water=200),
                *collector_report("f40_mordes", "bordeaux"),
            ],
            _fame_40k,
        ),
        # 5b: Sell Royal Crown -> Copenhagen Errol's Plate (* Defense) -> Lisbon Guild Letter (5.2)
        wait_day("ch5b_ams_shop", min_hour=9, max_hour=16),
        CampaignBeat("ch5b_sell_crown", "Sell Royal Crown (+150,000g)", ItemShopTask(action="sell", item_id=ROYAL_CROWN)),
        *ocean_voyage(("copenhagen",), tag="ch5b_cop", min_food=200, min_water=200),
        CampaignBeat("ch5b_cop_rest_2am", "Rest to 2:00 AM in Copenhagen", InnRestTask(target_hour=2)),
        CampaignBeat("ch5b_buy_errol", "Copenhagen 2AM: buy Errol's Plate ($300k)", ItemShopTask(action="buy", item_id=ERROLS_PLATE, up_to=1)),
        CampaignBeat("ch5b_cop_rest_10am", "Rest to 10:00 AM in Copenhagen", InnRestTask(target_hour=10)),
        CampaignBeat("ch5b_equip_errol", "Equip Errol's Plate", EquipItemTask(item_id=ERROLS_PLATE)),
        CampaignBeat("ch5b_sell_plate", "Copenhagen Shop: sell old Plate Mail", ItemShopTask(action="sell", item_id=PLATE_MAIL)),
        *ocean_voyage(("lisbon",), tag="ch5b_lis", min_food=200, min_water=200),
        wait_day("ch5b_lisbon_wait_day"),
        visit("ch5b_lisbon_letter", "guild", "Lisbon Guild: Enrico's letter", story=(5, 2), max_cutscene_frames=8000),
        # 5c: Lisbon -> Sofala (buy Gold if < $420k) -> Sakai (sell Gold -> 5.3 + Magic Muramasa $380k at 2:00 AM)
        *ocean_voyage(("madeira", "bissau", "san jorge"), tag="ch5c_w", min_food=200, min_water=200, route_timeout_frames=55000),
        *ocean_voyage(("luanda", "sofala"), tag="ch5c_sof", supply_all=False, min_food=150, min_water=150, route_timeout_frames=55000),
        *_skip_beats(
            [
                wait_day("ch5c_sof_mkt_open", min_hour=8, max_hour=18),
                CampaignBeat(
                    "ch5c_sof_buy_gold",
                    "Sofala Market: buy up to 250 Gold (550g -> 900g in Sakai)",
                    MarketTradeTask(sell_all=False, buy_good="Gold", buy_quantity=250, reserve_gold=15000, reserve_holds=0),
                ),
            ],
            lambda ram: (read_state(ram).gold or 0) >= 420000,
        ),
        *ocean_voyage(
            ("mogadishu", "calicut", "malacca", "macao", "nagasaki", "sakai"),
            tag="ch5c_e",
            supply_all=True,
            min_food=120,
            min_water=120,
            route_timeout_frames=55000,
        ),
        *_skip_beats(
            [
                wait_day("ch5c_sak_mkt_open", min_hour=8, max_hour=18),
                CampaignBeat("ch5c_sak_sell_gold", "Sakai Market: sell Gold cargo", MarketTradeTask(sell_all=True)),
            ],
            lambda ram: not read_flagship_cargo(ram),
        ),
        visit("ch5c_sakai_enrico", "mansion", "Sakai Mansion: Enrico knows of Neo-Atlantis", story=(5, 3), max_cutscene_frames=8000),
        CampaignBeat("ch5c_sakai_rest_2am", "Rest to 2:00 AM in Sakai", InnRestTask(target_hour=2)),
        CampaignBeat("ch5c_buy_muramasa", "Sakai 2AM: buy Magic Muramasa ($380k)", ItemShopTask(action="buy", item_id=MAGIC_MURAMASA, up_to=1)),
        CampaignBeat("ch5c_sakai_rest_10am", "Rest to 10:00 AM in Sakai", InnRestTask(target_hour=10)),
        CampaignBeat("ch5c_equip_muramasa", "Equip Magic Muramasa", EquipItemTask(item_id=MAGIC_MURAMASA)),
        CampaignBeat("ch5c_sell_flamberge", "Sakai Shop: sell old Flamberge for final-sprint gold", ItemShopTask(action="sell", item_id=FLAMBERGE)),
        *repair("ch5c_rep_sakai"),
        # 5d-e: Sakai -> Zeiton (Balms) -> Luanda -> Pernambuco -> Cayenne -> Rudolph (5.4) -> Harbor (5.5) -> Hire 360+ -> Martinez (5.6 -> 5.7)
        *ocean_voyage(("zeiton",), tag="ch5d_z", min_food=200, min_water=200, route_timeout_frames=50000),
        *_stock_balms("ch5d_z", "Zeiton", up_to=6),
        *ocean_voyage(("malacca", "calicut", "mogadishu", "sofala", "luanda"), tag="ch5d_afr", min_food=200, min_water=200, route_timeout_frames=55000),
        *repair("ch5d_rep_luanda"),
        *ocean_voyage(("pernambuco",), tag="ch5d_pern", min_food=200, min_water=200, route_timeout_frames=70000),
        *repair("ch5d_rep_pern"),
        # Light hold from Pernambuco -> Cayenne -> Amazon so Oak Galeass has full tactical battle speed!
        *ocean_voyage(("cayenne",), tag="ch5d_cay", supply_all=False, min_food=350, min_water=350, route_timeout_frames=50000),
        *repair("ch5d_rep_cay"),
        wait_day("ch5e_cay_bar_open0", min_hour=10, max_hour=23),
        visit("ch5e_cayenne_look", "bar", "Cayenne Bar: nothing yet"),
        CampaignBeat("ch5e_cayenne_wait_7d", "Rest a week in Cayenne", RestDaysTask(days=8)),
        *_skip_beats(
            [
                beat
                for i in range(1, 8)
                for beat in (
                    wait_day(f"ch5e_rudolph_bar_open_{i}", min_hour=10, max_hour=23),
                    visit(f"ch5e_rudolph_poll_{i}", "bar", "Cayenne Bar: check for Rudolph", max_cutscene_frames=14000),
                    CampaignBeat(f"ch5e_rudolph_wait_{i}", "Rest 2 more days in Cayenne for Rudolph", RestDaysTask(days=2)),
                )
            ]
            + [
                wait_day("ch5e_cayenne_bar_open", min_hour=10, max_hour=23),
                visit("ch5e_cayenne_rudolph", "bar", "Cayenne Bar: duel Rudolph for Lucia", story=(5, 4), max_cutscene_frames=14000),
            ],
            lambda ram: story_point(ram) >= (5, 4),
        ),
        visit("ch5e_cayenne_harbor", "harbor", "Cayenne Harbor: Martinez revealed", story=(5, 5), max_cutscene_frames=8000),
        *hire_cayenne,
        *repair("ch5e_rep_cay_final"),
        CampaignBeat("ch5e_battle_duty", "Set 50% nav / 50% combat crew for Martinez", AssignCrewDutyTask(nav_pct=50, lookout_pct=0)),
        CampaignBeat("ch5e_cayenne_wait_1d", "Rest: the fleets attack tomorrow", RestDaysTask(days=1)),
        depart("ch5e_depart_martinez", min_food=250, min_water=250, supply_all=True),
        CampaignBeat(
            "ch5e_sail_amazon",
            "Up the Amazon to Martinez",
            WorldMapRouteTask(
                "neo-atlantis",
                target_xy=NEO_ATLANTIS,
                approach_radius=0,
                dock_on_arrival=False,
                require_port_entry=False,
                battle_mode="board",
                route_timeout_frames=60000,
            ),
            story=(5, 6),
        ),
        sail("ch5e_fight_martinez", "cayenne", story=(5, 7), battle_mode="board", route_timeout_frames=60000),
        *repair("ch5f_rep_cay"),
        CampaignBeat("ch5f_nav100", "Restore 100% navigation crew for fast voyage home", AssignCrewDutyTask(nav_pct=100, lookout_pct=0)),
        wait_day("ch5f_cay_bar_open", min_hour=10, max_hour=23, skip_if=lambda ram: (read_flagship_crew(ram) or 0) <= 100),
        CampaignBeat("ch5f_cay_dismiss", "Dismiss down to 80 crew for fast return home", BarTask(action="dismiss", count=80), skip_if=lambda ram: (read_flagship_crew(ram) or 0) <= 100),
        *ocean_voyage(("madeira", "lisbon"), tag="ch5f_home", min_food=200, min_water=200, route_timeout_frames=60000),
        wait_day("ch5f_lisbon_wait_day"),
        visit("ch5f_ending", "mansion", "Franco House: Prime Minister ending", max_cutscene_frames=16000, end_phrases=ENDING_LINES),
    ]


JOAO = Character(
    id="joao",
    name="João Franco",
    boot=BOOT,
    segments=(
        Segment("opening", "Power-on through the Lisbon refit", opening, verified=True),
        Segment("ch1", "Stonehenge, reported in Bordeaux", ch1_first_discovery, entry=(0, 0), verified=True),
        Segment("fame", "Adventure fame to 2,000 and Mercator contract", ch1_fame_bridge, entry=(1, 0), verified=True),
        Segment("ch2_rescue", "Kahn, Catalina, Prince Alberto", ch2_rescue, entry=(1, 1), verified=True),
        Segment("ch2_trial", "Duke Franco's trial, Flamberge", ch2_trial, entry=(1, 2), verified=True),
        Segment("ch2_galeass", "Oak 99/99 Galeass, 8,000 fame, Catalina ambush (2.0-2.8)", ch2_galeass_and_catalina, entry=(1, 2), verified=True),
        Segment("ch2_grand_voyage", "Americas, SE Asia & wide-open Pacific discovery loop", ch2_grand_voyage, entry=(2, 8), verified=True),
        Segment("ch3", "Sapha in Basra, Ali in Istanbul", ch3_ali_sapha, entry=(2, 8), verified=True),
        Segment("ch4_massawa", "Tafari, then Pietro in Lisbon", ch4_massawa, entry=(3, 2), verified=True),
        Segment("ch4_alert", "Stock Balms and wait out the Turkish attack", ch4_turkish_alert, entry=(3, 6), verified=True),
        Segment("ch4_fleets", "Evade two Turkish fleets, Staff, Crown", ch4_turkish_fleets, entry=(3, 9), verified=True),
        Segment("ch5", "Zipangu, 40,000 fame, *-grade gear, Martinez, Prime Minister ending", ch5_neo_atlantis, entry=(4, 0), verified=True),
    ),
)
