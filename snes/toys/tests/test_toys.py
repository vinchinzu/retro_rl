"""Unit tests for Toys: Let the Toy Wars Begin! (SNES) — ROM-free headless checks."""

from __future__ import annotations

import hashlib

import numpy as np

from retro_harness.ram_state import GameMode
from retro_harness.reference_follow import GuidePolyline
from toys.flight import (
    ADDR_AIRPLANE_FUEL,
    ADDR_FLIGHT_COMPLETE,
    HDL_COIL,
    HDL_HELI_L4,
    HDL_PLANE,
    LEVEL4_MAP_PTR,
    ManhattanFlightPolicy,
    read_flight_snapshot,
)
from toys.level3 import TargetedKitePolicy, make_l3_hazard_grid
from toys.menus import BOOT_SCRIPT_FRAMES, boot_to_stage1_script
from toys.policy import (
    BaySniperParams,
    BaySniperPolicy,
    CombatParams,
    DefenderCombatPolicy,
    GuideNavPolicy,
    HeliPullKillPolicy,
    NavParams,
    TankKiteParams,
    TankKitePolicy,
    WaterSprayPolicy,
    snapshot_dict,
)
from toys.ram import (
    ADDR_CAM_DEF_LIVE,
    ADDR_CAM_STATUS,
    ADDR_CAMS_DESTROYED,
    ADDR_CAMS_TOTAL,
    ADDR_ENT_CAM_OWNER,
    ADDR_ENT_FLAGS,
    ADDR_ENT_HANDLER_BANK,
    ADDR_ENT_HANDLER_PC,
    ADDR_ENT_HP,
    ADDR_ENT_SHADOW_SLOT,
    ADDR_ENT_SPRITE,
    ADDR_ENT_X,
    ADDR_ENT_Y,
    ADDR_LIVES,
    ADDR_MAP_PTR_BANK,
    ADDR_MAP_PTR_LO,
    ADDR_MG_CAMERA_ALIVE,
    ADDR_MG_CAMERA_HP,
    ADDR_MG_CROSSHAIR_SLOT,
    ADDR_MG_EYE_LEFT,
    ADDR_MG_EYE_RIGHT,
    ADDR_MG_SHUTTER,
    ADDR_MG_WATER,
    ADDR_PAUSE_FLAG,
    ADDR_PLAYER_X,
    ADDR_PLAYER_Y,
    ADDR_POWER,
    ADDR_SCORE,
    ADDR_SCROLL_X,
    ADDR_SCROLL_Y,
    ADDR_SELECTED_TOY_OFF,
    ADDR_TOY_INVENTORY,
    SCORE_TILE_ZERO,
    HDL_1UP_PICKUP,
    HDL_CAM_BOMB,
    HDL_FOOD_COUNTER,
    HDL_HELICOPTER,
    HDL_HELI_SHADOW,
    HDL_JEEP_GUARD,
    HDL_L3_TURRET,
    HDL_MG_CROSSHAIR,
    HDL_OUTER_TANK,
    HDL_POGO_SHADOW,
    HDL_POWER_ROLLER,
    HDL_TANK_GUARD,
    INACTIVE_HANDLER_BANK,
    LEVEL2_CAMERA_POSITIONS,
    LEVEL2_CAROUSEL_BOXES,
    WRAM_SIZE,
    build_camera_hazard_grid_16,
    mask_boxes_16,
    normalize_wram,
    parse_game_state,
    plan_path,
    read_inventory,
    read_minigame_snapshot,
    read_score,
    read_snapshot,
    scan_entities,
)
from toys.video import ToysSidebar, ToysTelemetry, format_hms, format_rta


def _put_u16(buf: bytearray, addr: int, val: int) -> None:
    buf[addr] = val & 0xFF
    buf[addr + 1] = (val >> 8) & 0xFF


def _make_gameplay_wram() -> bytearray:
    w = bytearray(WRAM_SIZE)
    _put_u16(w, ADDR_PLAYER_X, 1900)
    _put_u16(w, ADDR_PLAYER_Y, 327)
    _put_u16(w, ADDR_LIVES, 5)
    _put_u16(w, ADDR_POWER, 4)
    _put_u16(w, ADDR_SELECTED_TOY_OFF, 22)  # slot 11 = Peanut Gun
    _put_u16(w, ADDR_PAUSE_FLAG, 0)
    _put_u16(w, ADDR_CAMS_TOTAL, 6)
    _put_u16(w, ADDR_CAMS_DESTROYED, 0)
    for k, cnt in enumerate((8, 9, 8, 8, 9, 9)):
        _put_u16(w, ADDR_CAM_DEF_LIVE + 2 * k, cnt)
        _put_u16(w, ADDR_CAM_STATUS + 2 * k, 0)
    for slot in range(16):
        _put_u16(w, ADDR_TOY_INVENTORY + 2 * slot, 0xFFFF)
    _put_u16(w, ADDR_TOY_INVENTORY + 2 * 11, 0x3FFF)  # Peanut Gun infinite
    for slot in range(20):
        _put_u16(w, ADDR_ENT_HANDLER_BANK + 2 * slot, INACTIVE_HANDLER_BANK)
    return w


def test_factory_tape_includes_cold_boot() -> None:
    from toys.scripts.verify_factory import factory_actions

    tape = factory_actions()
    assert tape.shape == (22339, 12)
    boot = np.stack([frame.action for frame in boot_to_stage1_script()])
    np.testing.assert_array_equal(tape[:BOOT_SCRIPT_FRAMES], boot)


def test_cafeteria_inputs_after_factory() -> None:
    from toys.scripts.verify_factory import cafeteria_actions

    tape = cafeteria_actions()
    assert tape.shape == (11809, 12)
    assert hashlib.sha256(tape.tobytes()).hexdigest() == (
        "29fcabe95608ec15f4b46ec8d678bb668564845b971ed24e3aeb2cab4f9f666d"
    )


def test_warehouse_inputs_after_cafeteria() -> None:
    from toys.scripts.verify_factory import warehouse_actions

    tape = warehouse_actions()
    assert tape.shape == (23559, 12)
    assert hashlib.sha256(tape.tobytes()).hexdigest() == (
        "cb68772c4bfe34275f88c269dc8dc32e3b2c8ae1aa814fcbb8bf2580de5f1910"
    )


def test_manhattan_inputs_after_warehouse() -> None:
    from toys.scripts.verify_factory import manhattan_actions

    tape = manhattan_actions()
    assert tape.shape == (10949, 12)
    # Ending: hold A through the terminal, START 96 and 228 frames after the
    # Command Center triggers (flight frame 10,641) to skip both cutscenes.
    ending = tape[10641:]
    start = np.flatnonzero(ending[:, 3])
    assert start.tolist() == [96, 228]
    assert ending[:, 8].sum() == len(ending) - 2
    assert hashlib.sha256(tape.tobytes()).hexdigest() == (
        "a19c2192e6839e7da844fade3038141b1689996d68d4f8ce301b1ec0abe9ef30"
    )


def test_boot_script_length_and_tail_idle() -> None:
    frames = list(boot_to_stage1_script())
    assert len(frames) == BOOT_SCRIPT_FRAMES
    # Last 60 frames must be idle so Level 1 settles unpaused.
    assert all(f.reason == "boot_wait" for f in frames[-60:])
    assert any(f.reason == "boot_start" for f in frames[:1350])


def test_normalize_wram_and_snapshot() -> None:
    w = _make_gameplay_wram()
    prefixed = bytes(0x2001) + bytes(w)
    assert len(normalize_wram(prefixed)) == WRAM_SIZE

    snap = read_snapshot(prefixed)
    assert (snap.x, snap.y) == (1900, 327)
    assert snap.lives == 5
    assert snap.power == 4
    assert snap.selected_toy == 11
    assert snap.cams_total == 6
    assert snap.total_defenders_left == 51
    assert snap.in_gameplay

    inv = read_inventory(w)
    assert inv == {11: 0x3FFF}

    gs = parse_game_state(w, frame=1410, obs_mean=90.0)
    assert gs.mode is GameMode.PLAYING
    assert gs.extras["defenders_left"] == 51

    _put_u16(w, ADDR_PAUSE_FLAG, 1)
    assert parse_game_state(w, frame=1411, obs_mean=90.0).mode is GameMode.MENU


def test_scan_entities_and_combat_policy_ballistics() -> None:
    w = _make_gameplay_wram()
    # Add a closer invulnerable tank (cam_status == 0 -> must be skipped) outside contact dodge range
    _put_u16(w, ADDR_ENT_HANDLER_BANK + 4, HDL_TANK_GUARD[0])
    _put_u16(w, ADDR_ENT_HANDLER_PC + 4, HDL_TANK_GUARD[1])
    _put_u16(w, ADDR_ENT_X + 4, 1950)
    _put_u16(w, ADDR_ENT_Y + 4, 312)
    _put_u16(w, ADDR_ENT_CAM_OWNER + 4, 0)
    _put_u16(w, ADDR_ENT_FLAGS + 4, 0xA800)
    _put_u16(w, ADDR_ENT_HP + 4, 10)

    # Add an outer Jeep guard in slot 3 at optimal Peanut Gun offset (dx=+84, py = ey + 16)
    _put_u16(w, ADDR_ENT_HANDLER_BANK + 6, HDL_JEEP_GUARD[0])
    _put_u16(w, ADDR_ENT_HANDLER_PC + 6, HDL_JEEP_GUARD[1])
    _put_u16(w, ADDR_ENT_X + 6, 1984)
    _put_u16(w, ADDR_ENT_Y + 6, 311)
    _put_u16(w, ADDR_ENT_CAM_OWNER + 6, 0)
    _put_u16(w, ADDR_ENT_HP + 6, 10)

    ents = scan_entities(w)
    assert len(ents) == 2
    assert ents[1].handler == HDL_JEEP_GUARD
    assert ents[1].cam_index == 0

    policy = DefenderCombatPolicy(cam_index=0, patrol_anchor=(1900, 320), params=CombatParams())
    # At (1900, 327) vs Jeep (1984, 311): dx=+84 in [74,108], ideal_py=327 -> fires R+A!
    act0 = policy(bytes(w), 0)
    assert "A" in act0 and "R" in act0
    assert snapshot_dict(bytes(w))["selected_toy"] == 11


def test_camera_hazard_grid_and_bay_sniper_telegraph() -> None:
    haz_active = build_camera_hazard_grid_16((96, 160), cam_status=(0, 0, 0, 0, 0, 0))
    # Inside Camera 1 electric border (1960, 104) must be masked; safe blue floor (1870, 160) must be clear.
    assert haz_active[104 // 16, 1960 // 16] == 1
    assert haz_active[160 // 16, 1870 // 16] == 0

    haz_unlocked = build_camera_hazard_grid_16((96, 160), cam_status=(2, 0, 0, 0, 0, 0))
    assert haz_unlocked[104 // 16, 1960 // 16] == 0

    # BaySniperPolicy must step left when a Jeep displays machine-gun telegraph spr 0x0145 within range.
    w = _make_gameplay_wram()
    _put_u16(w, ADDR_PLAYER_X, 1900)
    _put_u16(w, ADDR_PLAYER_Y, 168)
    _put_u16(w, ADDR_ENT_HANDLER_BANK + 6, HDL_JEEP_GUARD[0])
    _put_u16(w, ADDR_ENT_HANDLER_PC + 6, HDL_JEEP_GUARD[1])
    _put_u16(w, ADDR_ENT_X + 6, 2000)
    _put_u16(w, ADDR_ENT_Y + 6, 152)
    _put_u16(w, ADDR_ENT_SPRITE + 6, 0x0145)
    _put_u16(w, ADDR_ENT_CAM_OWNER + 6, 0)
    _put_u16(w, ADDR_ENT_HP + 6, 10)
    sniper = BaySniperPolicy(0, BaySniperParams())
    assert sniper(bytes(w), 0) == "L"


def test_tank_kite_blindspot_and_water_spray_policy() -> None:
    w = _make_gameplay_wram()
    _put_u16(w, ADDR_PLAYER_X, 1720)
    _put_u16(w, ADDR_PLAYER_Y, 140)
    _put_u16(w, ADDR_CAM_STATUS, 1)
    _put_u16(w, ADDR_ENT_HANDLER_BANK + 4, HDL_TANK_GUARD[0])
    _put_u16(w, ADDR_ENT_HANDLER_PC + 4, HDL_TANK_GUARD[1])
    _put_u16(w, ADDR_ENT_X + 4, 1850)  # dx = +130 in [121, 144] blindspot (>120px cannon max!)
    _put_u16(w, ADDR_ENT_Y + 4, 124)  # goal_y = 140 -> aligned!
    _put_u16(w, ADDR_ENT_CAM_OWNER + 4, 0)
    _put_u16(w, ADDR_ENT_FLAGS + 4, 0xA800)
    _put_u16(w, ADDR_ENT_HP + 4, 10)

    kiter = TankKitePolicy(0, TankKiteParams())
    act = kiter(bytes(w), 0)
    assert "A" in act and "R" in act

    # Minigame WRAM parsing & WaterSprayPolicy phases: left eye -> right eye -> open lens -> idle when dead.
    w_mg = _make_gameplay_wram()
    _put_u16(w_mg, ADDR_SCROLL_X, 0x100)
    _put_u16(w_mg, ADDR_SCROLL_Y, 0x100)
    _put_u16(w_mg, ADDR_MG_CROSSHAIR_SLOT, 4)  # slot 2
    _put_u16(w_mg, ADDR_ENT_HANDLER_BANK + 4, HDL_MG_CROSSHAIR[0])
    _put_u16(w_mg, ADDR_ENT_HANDLER_PC + 4, HDL_MG_CROSSHAIR[1])
    _put_u16(w_mg, ADDR_ENT_X + 4, 0x66)
    _put_u16(w_mg, ADDR_ENT_Y + 4, 0x5A)
    _put_u16(w_mg, ADDR_MG_CAMERA_HP, 48)
    _put_u16(w_mg, ADDR_MG_CAMERA_ALIVE, 144)
    _put_u16(w_mg, ADDR_MG_WATER, 0x1800)
    _put_u16(w_mg, ADDR_MG_SHUTTER, 3)

    mg = read_minigame_snapshot(w_mg)
    assert mg.active and mg.camera_hp == 48 and mg.shutter == 3

    spray = WaterSprayPolicy(cam_index=0)
    # Crosshair on left eye (0x66, 0x5A) while shutter == 3 -> sprays A!
    assert spray(bytes(w_mg), 0) == "A"
    # Once left eye is closed, moves right toward right eye (0x96, 0x5A).
    _put_u16(w_mg, ADDR_MG_EYE_LEFT, 1)
    assert "R" in spray(bytes(w_mg), 1)
    # Once shutter opens (shutter == 0), moves down-right toward open lens (0x7C, 0x94).
    _put_u16(w_mg, ADDR_MG_SHUTTER, 0)
    assert "D" in spray(bytes(w_mg), 2) and "R" in spray(bytes(w_mg), 2)
    # Once camera_alive == 0, idles during sink animation.
    _put_u16(w_mg, ADDR_MG_CAMERA_ALIVE, 0)
    assert spray(bytes(w_mg), 3) == "-"


def test_guide_nav_and_plan_path() -> None:
    grid = np.zeros((16, 16), dtype=np.uint8)
    grid[8, :12] = 1  # horizontal wall with opening on the right
    guide = plan_path(grid, (32, 192), (32, 32))
    assert guide is not None
    assert len(guide.points) >= 3

    w = _make_gameplay_wram()
    _put_u16(w, ADDR_PLAYER_X, 32)
    _put_u16(w, ADDR_PLAYER_Y, 192)
    nav = GuideNavPolicy(GuidePolyline(((32.0, 192.0), (200.0, 192.0))), NavParams(dodge_radius=0.0))
    assert nav(bytes(w), 0) == "R"


def test_phantom_tank_filter_and_bottom_wall_policies() -> None:
    w = _make_gameplay_wram()
    _put_u16(w, ADDR_CAM_STATUS + 2, 1)  # Camera 2 (idx=1, bottom-right) tanks awake
    # Slot 2: phantom tank (flags=0, spr=0x01D0) must be filtered from is_hostile / is_camera_defender
    _put_u16(w, ADDR_ENT_HANDLER_BANK + 4, HDL_TANK_GUARD[0])
    _put_u16(w, ADDR_ENT_HANDLER_PC + 4, HDL_TANK_GUARD[1])
    _put_u16(w, ADDR_ENT_X + 4, 2048)
    _put_u16(w, ADDR_ENT_Y + 4, 1412)
    _put_u16(w, ADDR_ENT_SPRITE + 4, 0x01D0)
    _put_u16(w, ADDR_ENT_FLAGS + 4, 0)
    _put_u16(w, ADDR_ENT_CAM_OWNER + 4, 2)  # raw = 2 * cam_index (cam 1)
    _put_u16(w, ADDR_ENT_HP + 4, 10)
    # Slot 3: live tank (flags=0xA800) on right-kite side
    _put_u16(w, ADDR_ENT_HANDLER_BANK + 6, HDL_TANK_GUARD[0])
    _put_u16(w, ADDR_ENT_HANDLER_PC + 6, HDL_TANK_GUARD[1])
    _put_u16(w, ADDR_ENT_X + 6, 2128)
    _put_u16(w, ADDR_ENT_Y + 6, 1420)
    _put_u16(w, ADDR_ENT_SPRITE + 6, 0x01CE)
    _put_u16(w, ADDR_ENT_FLAGS + 6, 0xA800)
    _put_u16(w, ADDR_ENT_CAM_OWNER + 6, 2)  # cam 1
    _put_u16(w, ADDR_ENT_HP + 6, 10)
    # Slot 4: Helicopter shadow (88:83DA) must be non-hostile
    _put_u16(w, ADDR_ENT_HANDLER_BANK + 8, HDL_HELI_SHADOW[0])
    _put_u16(w, ADDR_ENT_HANDLER_PC + 8, HDL_HELI_SHADOW[1])
    _put_u16(w, ADDR_ENT_X + 8, 2260)
    _put_u16(w, ADDR_ENT_Y + 8, 1436)

    ents = scan_entities(w)
    assert ents[0].is_phantom_tank and not ents[0].is_hostile
    assert not ents[1].is_phantom_tank and ents[1].is_hostile
    assert not ents[2].is_hostile

    # Right-side TankKitePolicy on bottom-wall Camera 2 fires left into blindspot dx=-130
    _put_u16(w, ADDR_PLAYER_X, 2258)
    _put_u16(w, ADDR_PLAYER_Y, 1436)
    kiter_r = TankKitePolicy(cam_index=1, kite_side="R", params=TankKiteParams(turn_x=2380, x_base=2250, x_cap=2160))
    act = kiter_r(bytes(w), 0)
    assert "A" in act and "L" in act

    # Bottom-wall WaterSprayPolicy targets pole (2048, 1468) and closes both eyes when close_both_eyes=True
    ws_bot = WaterSprayPolicy(cam_index=1, close_both_eyes=True)
    assert ws_bot.pole_target == (2048, 1468)
    haz_tfz = build_camera_hazard_grid_16((96, 160), cam_status=(3, 0, 3, 3, 3, 3), include_tank_fire_zone=True)
    assert haz_tfz[1456 // 16, 2048 // 16] == 1


def test_heli_pull_kill_policy_mid_arc() -> None:
    w = _make_gameplay_wram()
    _put_u16(w, ADDR_PLAYER_X, 340)
    _put_u16(w, ADDR_PLAYER_Y, 342)
    _put_u16(w, ADDR_ENT_HANDLER_BANK + 4, HDL_HELICOPTER[0])
    _put_u16(w, ADDR_ENT_HANDLER_PC + 4, HDL_HELICOPTER[1])
    _put_u16(w, ADDR_ENT_X + 4, 400)  # dx = +60 in [44, 74] mid-arc
    _put_u16(w, ADDR_ENT_Y + 4, 320)  # py = heli.y + 22 = 342
    _put_u16(w, ADDR_ENT_CAM_OWNER + 4, 8)  # raw = 2 * cam_index (cam 4)
    _put_u16(w, ADDR_ENT_HP + 4, 10)
    pol = HeliPullKillPolicy(cam_index=4)
    act = pol(bytes(w), 0)
    assert "A" in act and "R" in act


def test_level2_entities_hazards_and_water_spray_lead() -> None:
    w = _make_gameplay_wram()
    _put_u16(w, ADDR_CAMS_TOTAL, 4)
    # Non-hostile Level 2 entities: 1-UP pickup, food counter, pogo shadow, phantom tank (spr 0x01D1, flags=0)
    for idx, (hdl, spr, flg) in enumerate((
        (HDL_1UP_PICKUP, 0x0001, 0),
        (HDL_FOOD_COUNTER, 0x0163, 0x9006),
        (HDL_POGO_SHADOW, 0x026C, 0),
        (HDL_TANK_GUARD, 0x01D1, 0),
        (HDL_OUTER_TANK, 0x01D0, 0xA800),
    )):
        off = 4 + idx * 2
        _put_u16(w, ADDR_ENT_HANDLER_BANK + off, hdl[0])
        _put_u16(w, ADDR_ENT_HANDLER_PC + off, hdl[1])
        _put_u16(w, ADDR_ENT_X + off, 1500 + idx * 100)
        _put_u16(w, ADDR_ENT_Y + off, 850)
        _put_u16(w, ADDR_ENT_SPRITE + off, spr)
        _put_u16(w, ADDR_ENT_FLAGS + off, flg)
        _put_u16(w, ADDR_ENT_CAM_OWNER + off, 2)
        _put_u16(w, ADDR_ENT_HP + off, 20)

    ents = scan_entities(w)
    assert not ents[0].is_hostile  # 1-UP
    assert not ents[1].is_hostile  # Food counter
    assert not ents[2].is_hostile  # Pogo shadow
    assert ents[3].is_phantom_tank and not ents[3].is_hostile  # L2 phantom tank (flags == 0)
    assert ents[4].is_hostile and ents[4].handler == HDL_OUTER_TANK

    # Full-diamond freestanding camera hazard + food-counter box masking
    haz = build_camera_hazard_grid_16(
        (96, 128),
        cam_positions=LEVEL2_CAMERA_POSITIONS,
        cam_status=(3, 0, 0, 3),
        diamond_radius=170,
        full_diamond_indices=(1, 2),
    )
    assert haz[856 // 16, 1664 // 16] == 1  # Cam 1 center masked
    assert haz[1368 // 16, 640 // 16] == 1  # Cam 2 center masked
    assert haz[60 // 16, 1536 // 16] == 0  # Destroyed Cam 0 unmasked
    boxes = mask_boxes_16((96, 128), LEVEL2_CAROUSEL_BOXES, pad=0)
    assert boxes[200 // 16, 900 // 16] == 1  # R7 food counter masked
    assert boxes[500 // 16, 500 // 16] == 0

    # WaterSprayPolicy scroll-velocity lead tracks moving Level 2 elephant head
    w_mg = _make_gameplay_wram()
    _put_u16(w_mg, ADDR_SCROLL_X, 0x100)
    _put_u16(w_mg, ADDR_SCROLL_Y, 0x100)
    _put_u16(w_mg, ADDR_MG_CROSSHAIR_SLOT, 4)
    _put_u16(w_mg, ADDR_ENT_HANDLER_BANK + 4, HDL_MG_CROSSHAIR[0])
    _put_u16(w_mg, ADDR_ENT_HANDLER_PC + 4, HDL_MG_CROSSHAIR[1])
    _put_u16(w_mg, ADDR_ENT_X + 4, 0x66)
    _put_u16(w_mg, ADDR_ENT_Y + 4, 0x5A)
    _put_u16(w_mg, ADDR_MG_CAMERA_HP, 48)
    _put_u16(w_mg, ADDR_MG_CAMERA_ALIVE, 192)
    _put_u16(w_mg, ADDR_MG_WATER, 0x1800)
    _put_u16(w_mg, ADDR_MG_SHUTTER, 3)
    spray = WaterSprayPolicy(cam_index=1, close_both_eyes=True, lead_frames=10.0, spray_tol=6)
    assert spray(bytes(w_mg), 0) == "A"
    # Scroll shifts +2 in X -> screen target shifts -2*(1 + lead_frames) -> crosshair steers Left
    _put_u16(w_mg, ADDR_SCROLL_X, 0x102)
    act = spray(bytes(w_mg), 1)
    assert "L" in act and "A" not in act


def test_level3_shadow_hazard_and_targeted_kite_policy() -> None:
    w = _make_gameplay_wram()
    _put_u16(w, ADDR_PLAYER_X, 300)
    _put_u16(w, ADDR_PLAYER_Y, 1846)  # shadow_y (1830) + 16 = 1846
    # Slot 2: Level 3 red balloon (HDL_CAM_BOMB) at (354, 1780) paired with shadow in slot 3 (offset 6)
    _put_u16(w, ADDR_ENT_HANDLER_BANK + 4, HDL_CAM_BOMB[0])
    _put_u16(w, ADDR_ENT_HANDLER_PC + 4, HDL_CAM_BOMB[1])
    _put_u16(w, ADDR_ENT_X + 4, 354)
    _put_u16(w, ADDR_ENT_Y + 4, 1780)
    _put_u16(w, ADDR_ENT_FLAGS + 4, 0xA800)
    _put_u16(w, ADDR_ENT_CAM_OWNER + 4, 8)  # cam 4
    _put_u16(w, ADDR_ENT_HP + 4, 1)
    _put_u16(w, ADDR_ENT_SHADOW_SLOT + 4, 6)  # slot 3
    # Slot 3: shadow at y=1830
    _put_u16(w, ADDR_ENT_HANDLER_BANK + 6, HDL_POGO_SHADOW[0])
    _put_u16(w, ADDR_ENT_HANDLER_PC + 6, HDL_POGO_SHADOW[1])
    _put_u16(w, ADDR_ENT_X + 6, 354)
    _put_u16(w, ADDR_ENT_Y + 6, 1830)
    _put_u16(w, ADDR_ENT_FLAGS + 6, 0x0400)
    # Slot 4: non-hostile power roller track
    _put_u16(w, ADDR_ENT_HANDLER_BANK + 8, HDL_POWER_ROLLER[0])
    _put_u16(w, ADDR_ENT_HANDLER_PC + 8, HDL_POWER_ROLLER[1])
    _put_u16(w, ADDR_ENT_FLAGS + 8, 0x0400)

    ents = scan_entities(w)
    bal = next(e for e in ents if e.handler == HDL_CAM_BOMB)
    assert bal.shadow_y == 1830
    assert bal.ground_y == 1830
    roller = next(e for e in ents if e.handler == HDL_POWER_ROLLER)
    assert not roller.is_hostile

    # Level 3 hazard mask covers active Cam 4 bottom-wall triangle and clears destroyed cameras.
    haz = make_l3_hazard_grid((128, 160), cam_status=(3, 3, 3, 3, 0, 0))
    assert haz[1920 // 16, 504 // 16] == 1  # Cam 4 active
    assert haz[128 // 16, 504 // 16] == 0  # Cam 0 destroyed

    solid = np.zeros((128, 160), dtype=np.uint8)
    kite = TargetedKitePolicy(
        cam_index=4,
        patrol_anchors=((300, 1846),),
        solid_grid=solid,
        only_handlers=frozenset({HDL_CAM_BOMB, HDL_L3_TURRET}),
        prefer_side="L",
        jeep_safe_dx=0.0,
    )
    act = kite(bytes(w), 0)
    assert "A" in act and "R" in act


def test_level4_flight_snapshot_and_policy() -> None:
    w = _make_gameplay_wram()
    w[ADDR_MAP_PTR_BANK] = LEVEL4_MAP_PTR[0]
    _put_u16(w, ADDR_MAP_PTR_LO, LEVEL4_MAP_PTR[1])
    _put_u16(w, ADDR_AIRPLANE_FUEL, 8)
    _put_u16(w, ADDR_FLIGHT_COMPLETE, 0)
    # Slot 0: airplane at (1000, 80)
    _put_u16(w, ADDR_ENT_HANDLER_BANK, HDL_PLANE[0])
    _put_u16(w, ADDR_ENT_HANDLER_PC, HDL_PLANE[1])
    _put_u16(w, ADDR_ENT_X, 1000)
    _put_u16(w, ADDR_ENT_Y, 80)
    _put_u16(w, ADDR_ENT_FLAGS, 0x8000)

    fs = read_flight_snapshot(w)
    assert fs.in_flight_map and (fs.x, fs.y) == (1000, 80) and fs.fuel == 8

    skyline = np.full(512, 224, dtype=np.int16)
    pol = ManhattanFlightPolicy(skyline, cruise_y=38, coil_fuel_thresh=11)
    # Clear air -> climbs back to cruise_y=38 at full throttle (U+A)
    assert pol(bytes(w), 0) == "U+A"

    # Place a recharging coil ahead at x=1140 while fuel=8 -> commits and brakes downward (D+B)
    _put_u16(w, ADDR_ENT_HANDLER_BANK + 4, HDL_COIL[0])
    _put_u16(w, ADDR_ENT_HANDLER_PC + 4, HDL_COIL[1])
    _put_u16(w, ADDR_ENT_X + 4, 1140)
    _put_u16(w, ADDR_ENT_Y + 4, 184)
    _put_u16(w, ADDR_ENT_FLAGS + 4, 0x8000)
    assert pol(bytes(w), 1) == "D+B"

    # Remove coil, place helicopter directly ahead at (1040, 40) while plane is at (1000, 38) -> dives to dodge!
    _put_u16(w, ADDR_ENT_FLAGS + 4, 0)
    _put_u16(w, ADDR_ENT_Y, 38)
    _put_u16(w, ADDR_ENT_HANDLER_BANK + 6, HDL_HELI_L4[0])
    _put_u16(w, ADDR_ENT_HANDLER_PC + 6, HDL_HELI_L4[1])
    _put_u16(w, ADDR_ENT_X + 6, 1040)
    _put_u16(w, ADDR_ENT_Y + 6, 40)
    _put_u16(w, ADDR_ENT_FLAGS + 6, 0x8000)
    pol2 = ManhattanFlightPolicy(skyline, cruise_y=38, coil_fuel_thresh=11)
    assert "D" in pol2(bytes(w), 2)


def test_read_score_and_sidebar_compose() -> None:
    w = _make_gameplay_wram()
    for i, d in enumerate((0, 1, 7, 2, 4, 0, 0)):
        _put_u16(w, ADDR_SCORE + 2 * i, SCORE_TILE_ZERO + d)
    assert read_score(w) == 172400

    assert format_rta(179.67) == "02:59.67"
    assert format_rta(4043.083) == "1:07:23.08"
    assert format_hms(83.35) == "0:01:23.35"

    n = 4
    actions = np.zeros((n, 12), dtype=np.int8)
    actions[0, 8] = 1  # A pressed
    t = ToysTelemetry(
        actions=actions,
        pad=np.array([1 << 8, 0, 0, 0], dtype=np.uint16),
        x=np.array([1900, 1900, 14000, 0], dtype=np.uint16),
        y=np.array([320, 320, 120, 0], dtype=np.uint16),
        lives=np.array([5, 5, 4, 1], dtype=np.uint8),
        power=np.array([5, 1, 5, 3], dtype=np.uint8),
        score=np.array([2450, 8450, 170100, 172400], dtype=np.uint32),
        selected_toy=np.full(n, 11, dtype=np.uint8),
        level_id=np.array([1, 1, 4, 5], dtype=np.uint8),
        map_bank=np.array([0x8B, 0x8B, 0x83, 0x80], dtype=np.uint8),
        map_lo=np.array([0x8EBA, 0x8EBA, 0xA8BE, 0xD344], dtype=np.uint16),
        cams_destroyed=np.array([0, 0, 6, 6], dtype=np.uint8),
        cams_total=np.array([6, 6, 0, 0], dtype=np.uint8),
        cam_status=np.zeros((n, 6), dtype=np.uint8),
        cam_defenders=np.full((n, 6), 8, dtype=np.uint8),
        mg_active=np.array([0, 1, 0, 0], dtype=np.uint8),
        mg_cam_idx=np.zeros(n, dtype=np.uint8),
        mg_cam_hp=np.array([0, 40, 0, 0], dtype=np.uint8),
        mg_water=np.array([0, 0x1400, 0, 0], dtype=np.uint16),
        mg_shutter=np.zeros(n, dtype=np.uint8),
        fuel=np.array([0, 0, 12, 0], dtype=np.uint8),
        flight_complete=np.array([0, 0, 0, 14], dtype=np.uint8),
        paused=np.zeros(n, dtype=np.uint8),
        segments=[{"name": "00_boot", "start": 0, "end": 4, "frames": 4, "desc": "Test"}],
        splits={},
        level_starts={0: 0, 1: 0, 4: 2, 5: 3},
        tape_sha256="0" * 64,
        final_wram_sha256="0" * 64,
        screen_rate=60.0988,
        audio_rate=32040.0,
    )
    sb = ToysSidebar(t)
    obs = np.zeros((224, 256, 3), dtype=np.uint8)
    for f in range(n):
        frame = sb.compose(obs, f)
        assert frame.shape == (1080, 1920, 3) and frame.dtype == np.uint8


def test_spray_score_targets_lens_after_eye_closes() -> None:
    from toys.ram import MinigameSnapshot
    from toys.tas import _spray_score

    def snap(cx: int, cy: int, eye: bool) -> MinigameSnapshot:
        return MinigameSnapshot(True, 256, 256, cx, cy, 3, 200, 99, eye, False, 3)

    # Open eyes: the crosshair on the left eye beats one on the lens.
    assert _spray_score(snap(102, 90, False), (256, 256), 8, 3, 300) > _spray_score(
        snap(124, 148, False), (256, 256), 8, 3, 300
    )
    # One eye closed: the lens is the target.
    assert _spray_score(snap(124, 148, True), (256, 256), 8, 3, 300) > _spray_score(
        snap(102, 90, True), (256, 256), 8, 3, 300
    )
