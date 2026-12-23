"""Offline unit tests for alttp_rando state, logic, world planner, and spoiler guide."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from alttp_rando.logic import AlttpLogicIndex, eval_requirement
from alttp_rando.spoiler_guide import SpoilerGuide
from alttp_rando.state import (
    ADDR_ALTTPR_NPC_1,
    ADDR_BIG_KEYS,
    ADDR_BOOTS,
    ADDR_BOW,
    ADDR_CRYSTALS,
    ADDR_DARK_WORLD,
    ADDR_DUNGEON_KEYS_BASE,
    ADDR_FIRE_ROD,
    ADDR_FLIPPERS,
    ADDR_GAME_MODE,
    ADDR_GLOVES,
    ADDR_HP,
    ADDR_INDOORS,
    ADDR_LAMP,
    ADDR_LINK_X,
    ADDR_LINK_Y,
    ADDR_LIVE_ROOM_BITS,
    ADDR_MAX_HP,
    ADDR_MOON_PEARL,
    ADDR_NPC_FLAGS_LEGACY,
    ADDR_PENDANTS,
    ADDR_PROGRESS,
    ADDR_PROGRESS_FLAGS,
    ADDR_ROOM_ID,
    ADDR_SAVE_OW_FLAGS,
    ADDR_SAVE_ROOM_FLAGS,
    ADDR_SCREEN_ID,
    ADDR_SPLIT_BOW,
    ADDR_SPLIT_ITEMS,
    ADDR_SWORD,
    AlttpRandoInventory,
    read_collected_checks,
    read_inventory,
    read_perception,
)
from alttp_rando.world import (
    BlindWorldGraph,
    ExecutionStats,
    GoalStep,
    choose_next_goal,
)


def _blank_wram(size: int = 0x20000) -> bytearray:
    buf = bytearray(size)
    # Controllable indoors in Link's House (room 0x104, screen 0x2C, 3 hearts).
    buf[ADDR_GAME_MODE] = 0x07
    buf[ADDR_INDOORS] = 1
    buf[ADDR_ROOM_ID] = 0x04
    buf[ADDR_ROOM_ID + 1] = 0x01
    buf[ADDR_SCREEN_ID] = 0x2C
    buf[ADDR_HP] = 24
    buf[ADDR_MAX_HP] = 24
    return buf


def _set_u16(buf: bytearray, offset: int, val: int) -> None:
    buf[offset] = val & 0xFF
    buf[offset + 1] = (val >> 8) & 0xFF


def test_read_inventory_and_split_alttpr_v31_fields() -> None:
    wram = _blank_wram()
    wram[ADDR_SWORD] = 2  # Master Sword
    wram[ADDR_LAMP] = 1
    wram[ADDR_GLOVES] = 2  # Titan's Mitt
    wram[ADDR_BOOTS] = 1
    wram[ADDR_FLIPPERS] = 1
    wram[ADDR_MOON_PEARL] = 1
    wram[ADDR_SPLIT_BOW] = 0xC0  # Bow + Silver Arrows via $F38E
    wram[ADDR_SPLIT_ITEMS] = 0x80 | 0x20 | 0x04 | 0x01  # Blue boom + Mushroom + Shovel + Active Flute
    wram[ADDR_PENDANTS] = 0x07
    wram[ADDR_CRYSTALS] = 0x7F
    wram[ADDR_PROGRESS] = 3  # Agahnim 1 defeated
    _set_u16(wram, ADDR_BIG_KEYS, 0x2000)  # Eastern Big Key
    wram[ADDR_DUNGEON_KEYS_BASE + 2] = 3  # Eastern small keys

    inv = read_inventory(wram)
    assert inv.sword == 2
    assert inv.bow and inv.silver_arrows
    assert inv.boomerang == 1
    assert inv.mushroom and not inv.powder
    assert inv.shovel and inv.flute == 2
    assert inv.has("master_sword")
    assert inv.has("titans_mitt")
    assert inv.has("silver_arrows")
    assert inv.has("big_key_eastern")
    assert inv.has("crystals_7")
    assert inv.has("all_pendants")
    assert inv.has("agahnim_1")
    assert inv.dungeon_keys["eastern"] == 3


def test_read_inventory_supports_144k_stable_retro_layout() -> None:
    # 144 KiB retro buffer puts offsets >= 0x2000 at WRAM_IDX (0x4000) + offset.
    buf = bytearray(147456)
    buf[ADDR_GAME_MODE] = 0x07
    buf[ADDR_INDOORS] = 1
    buf[ADDR_ROOM_ID] = 0x04
    buf[ADDR_ROOM_ID + 1] = 0x01
    buf[0x4000 + ADDR_SWORD] = 1
    buf[0x4000 + ADDR_LAMP] = 1
    buf[0x4000 + ADDR_HP] = 24
    buf[0x4000 + ADDR_MAX_HP] = 24

    perc = read_perception(buf, frame=42)
    assert perc.frame == 42
    assert perc.current_region == "links_house"
    assert perc.inventory.sword == 1
    assert perc.inventory.lamp is True


def test_read_collected_checks_room_live_ow_and_npc_bits() -> None:
    wram = _blank_wram()
    # 1) Live $0402 chest bit inside Link's House (room 0x104) before leaving room.
    _set_u16(wram, ADDR_LIVE_ROOM_BITS, 0x0100)  # 0x0100 >> 4 == 0x0010 (chest 0)
    # 2) Saved room bit for Kakariko Tavern (room 0x103 = 259, mask 0x0010).
    _set_u16(wram, ADDR_SAVE_ROOM_FLAGS + 2 * 259, 0x0010)
    # 3) Overworld standing check: Sunken Treasure (screen 0x3B = 59, bit 0x40).
    wram[ADDR_SAVE_OW_FLAGS + 59] = 0x40
    # 4) SRAM NPC checks: Link's Uncle ($F3C6:0x01), Bottle Merchant ($F3C9:0x02), Sahasrahla ($F410:0x04).
    wram[ADDR_PROGRESS_FLAGS] = 0x01
    wram[ADDR_NPC_FLAGS_LEGACY] = 0x02
    wram[ADDR_ALTTPR_NPC_1] = 0x04

    checks = read_collected_checks(wram)
    assert "Link's House" in checks
    assert "Kakariko Tavern" in checks
    assert "Sunken Treasure" in checks
    assert "Link's Uncle" in checks
    assert "Bottle Merchant" in checks
    assert "Sahasrahla" in checks
    assert "Secret Passage" not in checks


def test_logic_index_open_mode_sphere0_and_progression_gates() -> None:
    logic = AlttpLogicIndex()
    empty = AlttpRandoInventory()

    regions = logic.accessible_regions(empty)
    assert "links_house" in regions
    assert "kakariko" in regions
    assert "eastern_overworld" in regions
    assert "south_light_world" in regions
    assert "death_mountain_west" not in regions
    assert "dark_world_east" not in regions

    open_checks = set(logic.accessible_checks(empty))
    for expected in (
        "Link's House",
        "Secret Passage",
        "Link's Uncle",
        "Kakariko Tavern",
        "Chicken House",
        "Blind's Hideout - Top",
        "Kakariko Well - Top",
        "Floodgate Chest",
        "Sunken Treasure",
        "Sahasrahla's Hut - Left",
        "Lost Woods Hideout",
        "Mushroom",
    ):
        assert expected in open_checks

    assert "Library" not in open_checks
    assert "Master Sword Pedestal" not in open_checks
    assert "Eastern Palace - Boss" not in open_checks
    assert not logic.can_beat_ganon(empty)

    # With Boots, Library unlocks; with Lamp+Gloves, Death Mountain West unlocks.
    with_boots = AlttpRandoInventory(boots=True)
    assert "Library" in logic.accessible_checks(with_boots)

    ganon_ready = AlttpRandoInventory(
        sword=2,
        bow=True,
        silver_arrows=True,
        lamp=True,
        gloves=1,
        moon_pearl=True,
        crystals=0x7F,
    )
    assert logic.can_beat_ganon(ganon_ready)
    assert eval_requirement({"crystals": 7}, ganon_ready)


def test_world_planner_prioritizes_links_house_then_routes_and_respects_bans() -> None:
    logic = AlttpLogicIndex()
    world = BlindWorldGraph()
    wram = _blank_wram()
    perc = read_perception(wram)

    plan1 = choose_next_goal(perc, world, logic, supported_checks={"Link's House", "Kakariko Tavern"})
    assert not plan1.is_empty
    assert plan1.steps[-1].kind == "collect_check"
    assert plan1.steps[-1].target_location == "Link's House"

    # Mark Link's House collected -> planner routes to Kakariko Tavern (supported).
    _set_u16(wram, ADDR_SAVE_ROOM_FLAGS + 2 * 260, 0x0010)
    perc2 = read_perception(wram)
    plan2 = choose_next_goal(perc2, world, logic, supported_checks={"Link's House", "Kakariko Tavern"})
    assert plan2.steps[-1].target_location == "Kakariko Tavern"
    assert any(st.kind == "travel" for st in plan2.steps)

    # Banning Kakariko Tavern forces fallback to another reachable check.
    world.ban_edge("kakariko:Kakariko Tavern")
    plan3 = choose_next_goal(perc2, world, logic, supported_checks={"Link's House", "Kakariko Tavern", "Secret Passage"})
    assert plan3.steps[-1].target_location == "Secret Passage"


def test_execution_stats_damage_pooling_and_npz_load(tmp_path: Path) -> None:
    stats = ExecutionStats()
    for loss in (0, 8, 8, 16, 24):
        stats.record_step("kakariko:Kakariko Well - Top", ok=True, frames=600, hp_loss=loss)
    stats.record_step("kakariko:Kakariko Well - Top", ok=False, frames=400, hp_loss=16)

    assert stats.mean_hp_loss("kakariko:Kakariko Well - Top") == pytest.approx(12.0)
    assert stats.p80_hp_loss("kakariko:Kakariko Well - Top") == pytest.approx(16.0)
    assert stats.risk_penalty("kakariko:Kakariko Well - Top") > 0.0

    json_path = tmp_path / "stats.json"
    stats.save(json_path)
    reloaded = ExecutionStats.from_files([json_path])
    assert reloaded.edges["kakariko:Kakariko Well - Top"].attempts == 6

    # Verify loading from a tape-shaped .npz file as well.
    npz_path = tmp_path / "run.npz"
    step_meta = [{"edge_key": "links_house:Link's House", "ok": True, "frames": 120, "hp_start": 24, "hp_end": 16}]
    np.savez_compressed(
        npz_path,
        actions=np.zeros((10, 12), dtype=np.uint8),
        step_meta=json.dumps(step_meta),
    )
    from_npz = ExecutionStats.load(npz_path)
    assert from_npz.mean_hp_loss("links_house:Link's House") == pytest.approx(8.0)


def test_spoiler_guide_follows_playthrough_spheres_and_sets_expected_item(tmp_path: Path) -> None:
    raw_spoiler = {
        "Light World": {
            "Link's House:1": "ThreeBombs:1",
            "Kakariko Tavern:1": "PegasusBoots:1",
            "Library:1": "Bow:1",
            "Mini Moldorm Cave - NPC:1": "Lamp:1",
        },
        "Hyrule Castle": {
            "Secret Passage:1": "ProgressiveSword:1",
        },
        "playthrough": {
            "1": {
                "Light World": {
                    "Kakariko Tavern:1": "PegasusBoots:1",
                }
            },
            "2": {
                "Light World": {
                    "Library:1": "Bow:1",
                }
            },
        },
        "meta": {"mode": "open", "goal": "ganon"},
    }
    sp_path = tmp_path / "spoiler.json"
    sp_path.write_text(json.dumps(raw_spoiler), encoding="utf-8")

    guide = SpoilerGuide(sp_path)
    assert guide.expected_item("Mini Moldorm Cave - Generous Guy") == "Lamp"
    assert guide.expected_item("Kakariko Tavern") == "PegasusBoots"

    wram = _blank_wram()
    perc = read_perception(wram)
    world = BlindWorldGraph()
    plan1 = guide.choose_next_goal(perc, world, supported_checks={"Link's House", "Kakariko Tavern", "Library"})
    assert plan1.source == "spoiler"
    assert plan1.steps[-1].target_location == "Kakariko Tavern"
    assert plan1.steps[-1].expected_item == "PegasusBoots"

    # Once Kakariko Tavern is collected and Boots acquired, sphere 2 Library unlocks!
    _set_u16(wram, ADDR_SAVE_ROOM_FLAGS + 2 * 259, 0x0010)
    wram[ADDR_BOOTS] = 1
    perc2 = read_perception(wram)
    plan2 = guide.choose_next_goal(perc2, world, supported_checks={"Link's House", "Kakariko Tavern", "Library"})
    assert plan2.steps[-1].target_location == "Library"
    assert plan2.steps[-1].expected_item == "Bow"


def test_real_corpus_spoilers_cover_all_light_world_and_early_dungeons() -> None:
    from alttp_rando.paths import MANIFEST_PATH
    from alttp_rando.seed import load_manifest

    if not MANIFEST_PATH.is_file():
        pytest.skip("real ALTTPR corpus not generated in this environment")

    logic = AlttpLogicIndex()
    entries = load_manifest(MANIFEST_PATH)
    assert len(entries) >= 1
    for entry in entries:
        assert entry.spoiler_path is not None and entry.spoiler_path.is_file()
        raw = json.loads(entry.spoiler_path.read_text(encoding="utf-8"))
        for sec in ("Light World", "Hyrule Castle", "Eastern Palace", "Desert Palace", "Tower Of Hera", "Death Mountain"):
            for loc_key in raw.get(sec, {}):
                canon = logic.canonical_location_name(loc_key)
                if canon.endswith("- Prize"):
                    continue
                assert logic.location(canon) is not None, f"missing {sec}: {loc_key!r} -> {canon!r}"
        guide = SpoilerGuide(entry.spoiler_path, logic=logic)
        assert len(guide.locations) >= 200
        assert len(guide.playthrough_spheres) >= 1
        plan = guide.choose_next_goal(read_perception(_blank_wram()), BlindWorldGraph(), logic)
        assert not plan.is_empty
        assert plan.source == "spoiler"
        assert plan.steps[-1].expected_item is not None


def test_locations_table_has_unique_sram_check_bits() -> None:
    logic = AlttpLogicIndex()
    seen: dict[tuple[tuple[str, object], ...], str] = {}
    for loc in logic.locations.values():
        key = tuple(sorted(loc.check.items()))
        assert key not in seen, f"duplicate SRAM check {key}: {seen[key]} vs {loc.name}"
        seen[key] = loc.name


def test_read_perception_supports_168k_alttpr_32k_sram_retro_layout() -> None:
    # Real ALTTPR v31 patched ROMs have 32 KiB cart SRAM -> stable-retro get_ram() is 0x2A000 (172032) bytes,
    # with bank $7E0000-$7FFFFF at tail offset 0xA000..0x2A000 and cart SRAM junk at 0x2000..0xA000.
    buf = bytearray(0x2A000)
    # Fill cart SRAM region (0x2000..0xA000) with 0xFF to catch any stale 0x4000 offset bug.
    for i in range(0x2000, 0xA000):
        buf[i] = 0xFF
    buf[ADDR_GAME_MODE] = 0x07
    buf[ADDR_INDOORS] = 1
    buf[ADDR_ROOM_ID] = 0x04
    buf[ADDR_ROOM_ID + 1] = 0x01
    tail = 0x2A000 - 0x20000  # 0xA000
    buf[tail + ADDR_HP] = 24
    buf[tail + ADDR_MAX_HP] = 24
    buf[tail + ADDR_SWORD] = 1
    buf[tail + ADDR_LAMP] = 1

    perc = read_perception(buf, frame=654)
    assert perc.current_region == "links_house"
    assert perc.hp == 24 and perc.max_hp == 24
    assert perc.inventory.sword == 1 and perc.inventory.lamp is True
    assert perc.collected_checks == frozenset()


def test_all_region_and_location_requirements_resolve_on_maxed_inventory() -> None:
    logic = AlttpLogicIndex()
    maxed = AlttpRandoInventory(
        sword=4,
        shield=3,
        armor=2,
        bow=True,
        silver_arrows=True,
        boomerang=3,
        hookshot=True,
        bombs=10,
        mushroom=True,
        powder=True,
        fire_rod=True,
        ice_rod=True,
        bombos=True,
        ether=True,
        quake=True,
        lamp=True,
        hammer=True,
        shovel=True,
        flute=2,
        net=True,
        book=True,
        bottles=4,
        somaria=True,
        byrna=True,
        cape=True,
        mirror=True,
        boots=True,
        gloves=2,
        flippers=True,
        moon_pearl=True,
        pendants=0x07,
        crystals=0x7F,
        hp=160,
        max_hp=160,
        magic=128,
        rupees=999,
        arrows=30,
        dungeon_keys={k: 10 for k in ("sewers", "hyrule_castle", "eastern", "desert", "castle_tower", "swamp", "pod", "mire", "skull_woods", "ice", "hera", "thieves", "turtle_rock", "ganons_tower")},
        big_keys=0xFFFF,
        maps=0xFFFF,
        compasses=0xFFFF,
        agahnim_1=True,
    )
    assert logic.accessible_regions(maxed) == frozenset(logic.regions.keys())
    assert set(logic.accessible_checks(maxed)) == set(logic.locations.keys())
    assert logic.can_beat_ganon(maxed)


def test_blind_planner_defers_combat_and_bomb_walls_until_equipped() -> None:
    logic = AlttpLogicIndex()
    world = BlindWorldGraph()
    wram = _blank_wram()
    # Mark Link's House already collected, still swordless & bombless.
    _set_u16(wram, ADDR_SAVE_ROOM_FLAGS + 2 * 260, 0x0010)
    perc = read_perception(wram)
    assert perc.inventory.sword == 0 and perc.inventory.bombs == 0

    subset = {
        "Secret Passage",
        "Link's Uncle",
        "Chicken House",
        "Kakariko Well - Top",
        "Kakariko Well - Bottom",
        "Kakariko Well - Left",
        "Kakariko Tavern",
        "Sanctuary",
    }
    plan1 = choose_next_goal(perc, world, logic, supported_checks=subset)
    assert not plan1.is_empty
    chosen = plan1.steps[-1].target_location
    assert chosen not in {"Secret Passage", "Link's Uncle", "Chicken House", "Kakariko Well - Top"}
    assert chosen in {"Kakariko Well - Bottom", "Kakariko Well - Left", "Kakariko Tavern", "Sanctuary"}

    # With Fighter Sword acquired, Secret Passage is no longer combat-deferred.
    wram[ADDR_SWORD] = 1
    perc_sword = read_perception(wram)
    plan2 = choose_next_goal(
        perc_sword,
        BlindWorldGraph(),
        logic,
        supported_checks={"Secret Passage", "Link's Uncle", "Sanctuary"},
    )
    assert plan2.steps[-1].target_location in {"Secret Passage", "Link's Uncle", "Sanctuary"}




