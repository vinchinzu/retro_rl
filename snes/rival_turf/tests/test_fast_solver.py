"""Unit tests for Rival Turf! fast_solver WRAM parsing and combat evaluation."""

from __future__ import annotations

import struct

import numpy as np

from rival_turf.fast_solver import (
    ADDR_AREA_ID,
    ADDR_CAMERA_X,
    ADDR_CONTINUES,
    ADDR_GAME_MODE,
    ADDR_RUN_STATE,
    ADDR_STAGE_ID,
    COMBAT_CHORDS,
    FOE_BASES,
    OFF_ACTIVE,
    OFF_HP,
    OFF_LIVES,
    OFF_MAX_HP,
    OFF_NAME,
    OFF_X,
    OFF_Y,
    PLAYER_BASE,
    chord_to_masks,
    eval_combat_wave,
    expand_chords_snes,
    read_snap,
)


def _make_wram(
    *,
    stage_id: int = 0,
    area_id: int = 1,
    game_mode: int = 0x09,
    run_state: int = 0x01,
    camera_x: int = 200,
    continues: int = 5,
    px: int = 280,
    py: int = 140,
    p_hp: int = 63,
    lives: int = 4,
    foes: list[tuple[int, str, int, int, int]] | None = None,
) -> bytearray:
    buf = bytearray(0x2000)
    buf[ADDR_GAME_MODE] = game_mode
    buf[ADDR_RUN_STATE] = run_state
    buf[ADDR_STAGE_ID] = stage_id
    buf[ADDR_AREA_ID] = area_id
    struct.pack_into("<H", buf, ADDR_CAMERA_X, camera_x)
    buf[ADDR_CONTINUES] = continues

    buf[PLAYER_BASE + OFF_ACTIVE] = 1
    struct.pack_into("<H", buf, PLAYER_BASE + OFF_X, px)
    buf[PLAYER_BASE + OFF_Y] = py
    struct.pack_into("<h", buf, PLAYER_BASE + OFF_HP, p_hp)
    struct.pack_into("<h", buf, PLAYER_BASE + OFF_MAX_HP, 63)
    buf[PLAYER_BASE + OFF_LIVES] = lives
    buf[PLAYER_BASE + OFF_NAME : PLAYER_BASE + OFF_NAME + 8] = b"NELSON  "

    for slot, name, x, y, hp in foes or ():
        base = FOE_BASES[slot]
        buf[base + OFF_ACTIVE] = 1
        struct.pack_into("<H", buf, base + OFF_X, x)
        buf[base + OFF_Y] = y
        struct.pack_into("<h", buf, base + OFF_HP, hp)
        raw = name.encode("ascii").ljust(8, b" ")[:8]
        buf[base + OFF_NAME : base + OFF_NAME + 8] = raw
    return buf


def test_read_snap_parses_boss_hp_above_127() -> None:
    wram = _make_wram(
        stage_id=5,
        foes=[
            (0, "BIG AL", 400, 140, 532),
            (1, "GENIE", 320, 130, 255),
            (2, "BULLET", 310, 130, -3),
        ],
    )
    snap = read_snap(wram)
    assert snap.stage_id == 5
    assert snap.p_name == "NELSON"
    assert snap.in_gameplay
    assert len(snap.living_foes) == 2
    assert snap.boss is not None
    assert snap.boss.name == "BIG AL"
    assert snap.boss.hp == 532


def test_eval_combat_wave_rewards_boss_damage_and_stage_clear() -> None:
    w0 = _make_wram(stage_id=0, foes=[(0, "GENIE", 320, 140, 255)])
    s0 = read_snap(w0)
    ctx = {
        "start_stage": s0.stage_id,
        "start_area": s0.area_id,
        "start_px": s0.px,
        "start_cam": s0.camera_x,
        "start_lives": s0.lives,
        "start_continues": s0.continues,
        "start_hp": s0.p_hp,
        "start_foe_hp": s0.total_foe_hp,
        "start_foe_count": len(s0.living_foes),
        "start_slot_hp": tuple(f.eff_hp for f in s0.foes),
        "had_boss": True,
        "goal_mode": "boss",
    }
    w_hit = _make_wram(stage_id=0, foes=[(0, "GENIE", 320, 140, 200)])
    sc_base, _, done_base, dead_base = eval_combat_wave(w0, 24, ctx)
    sc_hit, _, done_hit, dead_hit = eval_combat_wave(w_hit, 24, ctx)
    assert not done_base and not dead_base
    assert not done_hit and not dead_hit
    assert sc_hit > sc_base + 1000.0

    w_clear = _make_wram(stage_id=1, game_mode=1, run_state=4)
    sc_clr, _, done_clr, dead_clr = eval_combat_wave(w_clear, 48, ctx)
    assert done_clr and not dead_clr and sc_clr > 100000.0


def test_combat_chords_parse_cleanly() -> None:
    for c in COMBAT_CHORDS:
        masks = chord_to_masks(c)
        assert masks.dtype == np.uint16
        assert len(masks) >= 1
    expanded = expand_chords_snes(COMBAT_CHORDS[:3], 12)
    assert expanded.shape == (36, 12)
    assert expanded.dtype == np.int8
