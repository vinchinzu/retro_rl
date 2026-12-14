from __future__ import annotations

import numpy as np

from punch_out.ram import (
    ADDR_CLOCK_ON,
    ADDR_FIGHT_FLAG,
    ADDR_HEALTH,
    ADDR_HEARTS_ONES,
    ADDR_HEARTS_TENS,
    ADDR_KNOCKDOWN,
    ADDR_MAC_ACTION,
    ADDR_OPP_HEALTH,
    ADDR_OPP_ID,
    ADDR_ROUND,
    ADDR_STARS_RAW,
    FIGHT_IN_RING,
)
from punch_out.solver import (
    ADDR_MAC_KD_ROUND,
    ADDR_OPP_KD_TOTAL,
    ADDR_OPP_STATE,
    CHORDS_4F,
    OPPONENTS,
    _mac_action_group,
    default_bout_config,
    eval_kd_stage,
    is_active_combat,
)


def _ram_bytes(**overrides: int) -> bytes:
    arr = np.zeros(0x800, dtype=np.uint8)
    arr[ADDR_FIGHT_FLAG] = FIGHT_IN_RING
    arr[ADDR_CLOCK_ON] = 1
    arr[ADDR_HEALTH] = 96
    arr[ADDR_OPP_HEALTH] = 96
    arr[ADDR_ROUND] = 1
    arr[ADDR_HEARTS_TENS] = 1
    arr[ADDR_HEARTS_ONES] = 5
    arr[ADDR_STARS_RAW] = 0x40
    arr[ADDR_MAC_ACTION] = 1
    arr[ADDR_OPP_STATE] = 1
    for addr, val in overrides.items():
        arr[int(addr)] = val
    return arr.tobytes()


def test_roster_has_all_14_opponents() -> None:
    assert len(OPPONENTS) == 14
    assert OPPONENTS[0][1] == "glass_joe"
    assert OPPONENTS[13][1] == "mike_tyson"
    assert [o[0] for o in OPPONENTS] == list(range(14))


def test_default_bout_configs_use_4f_chords() -> None:
    for opp_id in range(14):
        cfg = default_bout_config(opp_id)
        assert cfg.chunk == 4
        assert cfg.chords == CHORDS_4F
    assert default_bout_config(9).require_star_or_kd is True


def test_is_active_combat() -> None:
    assert is_active_combat(_ram_bytes()) is True
    assert is_active_combat(_ram_bytes(**{str(ADDR_KNOCKDOWN): 1})) is False
    assert is_active_combat(_ram_bytes(**{str(ADDR_OPP_HEALTH): 0})) is False


def test_eval_kd_stage_win_kd_and_bald_bull_2_guard() -> None:
    ctx = {
        "target_opp_id": 9,
        "start_opp_hp": 96,
        "start_mac_hp": 96,
        "start_opp_kd": 0,
        "start_mac_kd": 0,
        "start_round": 1,
        "allow_mac_kd": False,
        "star_weight": 35.0,
        "dmg_taken_weight": 14.0,
        "dmg_dealt_weight": 22.0,
        "require_star_or_kd": True,
    }
    # Normal punch touching opp_hp=0 on Bald Bull 2 must NOT mark done without opp_kd increment
    _, _, done_fake, dead_fake = eval_kd_stage(
        _ram_bytes(**{str(ADDR_OPP_ID): 9, str(ADDR_OPP_HEALTH): 0, str(ADDR_OPP_KD_TOTAL): 0}),
        100,
        ctx,
    )
    assert done_fake is False and dead_fake is False

    # Actual knockdown increment marks done
    score_kd, _, done_kd, dead_kd = eval_kd_stage(
        _ram_bytes(**{str(ADDR_OPP_ID): 9, str(ADDR_OPP_HEALTH): 0, str(ADDR_OPP_KD_TOTAL): 1}),
        100,
        ctx,
    )
    assert done_kd is True and dead_kd is False and score_kd > 3000.0

    # Advancing opp_id marks immediate win
    score_win, _, done_win, dead_win = eval_kd_stage(
        _ram_bytes(**{str(ADDR_OPP_ID): 10}),
        100,
        ctx,
    )
    assert done_win is True and dead_win is False and score_win > 9000.0

    # Mac knockdown prunes when allow_mac_kd=False
    _, _, done_dead, dead_dead = eval_kd_stage(
        _ram_bytes(**{str(ADDR_OPP_ID): 9, str(ADDR_HEALTH): 0, str(ADDR_MAC_KD_ROUND): 1}),
        100,
        ctx,
    )
    assert done_dead is False and dead_dead is True


def test_mac_action_groups_cover_postures() -> None:
    assert _mac_action_group(1) == 0  # idle
    assert _mac_action_group(5) == 1  # dodge left
    assert _mac_action_group(3) == 2  # dodge right
    assert _mac_action_group(7) == 3  # block
    assert _mac_action_group(14) == 3  # duck
    assert _mac_action_group(12) == 4  # face L
    assert _mac_action_group(11) == 5  # face R
    assert _mac_action_group(9) == 6  # body
    assert _mac_action_group(15) == 7  # star / special
