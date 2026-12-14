"""Unit tests for Toys: Let the Toy Wars Begin! (SNES) — ROM-free headless checks."""

from __future__ import annotations

import numpy as np

from retro_harness.ram_state import GameMode
from retro_harness.reference_follow import GuidePolyline
from toys.menus import BOOT_SCRIPT_FRAMES, boot_to_stage1_script
from toys.policy import (
    BaySniperParams,
    BaySniperPolicy,
    CombatParams,
    DefenderCombatPolicy,
    GuideNavPolicy,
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
    ADDR_ENT_HANDLER_BANK,
    ADDR_ENT_HANDLER_PC,
    ADDR_ENT_HP,
    ADDR_ENT_SPRITE,
    ADDR_ENT_X,
    ADDR_ENT_Y,
    ADDR_LIVES,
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
    ADDR_SCROLL_X,
    ADDR_SCROLL_Y,
    ADDR_SELECTED_TOY_OFF,
    ADDR_TOY_INVENTORY,
    HDL_JEEP_GUARD,
    HDL_MG_CROSSHAIR,
    HDL_TANK_GUARD,
    INACTIVE_HANDLER_BANK,
    WRAM_SIZE,
    build_camera_hazard_grid_16,
    normalize_wram,
    parse_game_state,
    plan_path,
    read_inventory,
    read_minigame_snapshot,
    read_snapshot,
    scan_entities,
)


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
