"""Hyrule Castle Tower & Agahnim 1 (C5) Clean route skills.

Clears all 7 rooms from ``0x00E0 -> 0x00D0 -> 0x00C0 -> 0x00B0 -> 0x0040 ->
0x0030 -> 0x0020 Agahnim 1 -> OW 0x5B Dark World Pyramid (progress=3)`` with
zero RAM writes, zero state loads in final replay, and zero deaths.
"""

from alttp.routes.castle_tower.legs import (
    CASTLE_TOWER_LEGS,
    DEFAULT_JOBS,
    RECORDING_DIR,
    SLICE_DIR,
    START_STATE,
    load_state_file,
    play_castle_tower,
    play_ct_01_e0_to_d0,
    play_ct_02_d0_to_c0,
    play_ct_03_c0_to_b0,
    play_ct_04_b0_to_40,
    play_ct_05_40_to_30,
    play_ct_06_30_to_20,
    play_ct_07_20_agahnim_to_dw5b,
    save_state_file,
    verify_castle_tower_replay,
)

__all__ = [
    "CASTLE_TOWER_LEGS",
    "DEFAULT_JOBS",
    "RECORDING_DIR",
    "SLICE_DIR",
    "START_STATE",
    "load_state_file",
    "save_state_file",
    "play_castle_tower",
    "play_ct_01_e0_to_d0",
    "play_ct_02_d0_to_c0",
    "play_ct_03_c0_to_b0",
    "play_ct_04_b0_to_40",
    "play_ct_05_40_to_30",
    "play_ct_06_30_to_20",
    "play_ct_07_20_agahnim_to_dw5b",
    "verify_castle_tower_replay",
]
