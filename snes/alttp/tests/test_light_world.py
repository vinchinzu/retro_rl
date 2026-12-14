"""Offline unit tests for Light World TAS-slice runner and Desert Palace route."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from alttp.routes.light_world.desert_legs import (
    ALL_DESERT_SLICES,
    DESERT_SLICE_DIR,
    PENDANT_POWER_MASK,
)
from alttp.routes.light_world.tas_runner import (
    SliceContract,
    advance_dialogue,
    contract_satisfied,
    infer_slice_contract,
    load_slice_bundle,
    play_tas_slice_leg,
    snes12_mask_to_row,
)
from alttp.routes.skills.tas_follow import pad_action
from alttp.splice.registry import resolve_executor


def _blank_wram() -> bytearray:
    ram = bytearray(0x20000)
    ram[0x0010] = 0x07  # indoors gameplay
    ram[0x0011] = 0x00  # sub 0
    ram[0x001B] = 1     # indoors
    ram[0xF36D] = 24    # 3 hearts
    return ram


def test_snes12_mask_to_row_decoding() -> None:
    # UP = bit 4 (16), DOWN = bit 5 (32), LEFT = bit 6 (64), A = bit 8 (256)
    up = snes12_mask_to_row(16)
    assert up == [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]
    left_a = snes12_mask_to_row(0x0140)
    assert left_a[6] == 1 and left_a[8] == 1 and sum(left_a) == 2


def test_load_slice_bundle_pad_roundtrip_and_contracts() -> None:
    b086 = load_slice_bundle(DESERT_SLICE_DIR / "086_in_lw_r0084.json")
    assert b086.leg_index == 86
    assert b086.contract.src_indoors is True
    assert b086.contract.src_room_id == 0x0084
    assert b086.contract.dest_indoors is True
    assert b086.contract.dest_room_id == 0x0074
    assert b086.contract.beam_goal == "room_exit"
    assert len(b086.guide) >= 2
    # Frame 0 of 086 holds UP (mask 16 -> SNES-12 index 4).
    act0 = pad_action(b086.tas_leg.pads[0])
    assert int(act0[4]) == 1 and int(act0.sum()) == 1

    # 088 gains a Small Key (0 -> 1 via loadout_start/loadout_end, not gains).
    b088 = load_slice_bundle(DESERT_SLICE_DIR / "088_in_lw_r0073.json")
    assert (0xF36F, 1) in b088.contract.min_words
    assert b088.contract.dest_room_id == 0x0074
    assert b088.contract.dest_xy is not None

    # 092 gains Desert Big Key (24576 -> 28672 => added mask 0x1000) + text box.
    b092 = load_slice_bundle(DESERT_SLICE_DIR / "092_in_lw_r0075.json")
    assert b092.contract.goal_mask == 0x1000
    assert (0xF366, 0x1000, 0x1000) in b092.contract.goal_words
    assert any(sub == 2 for _, _, sub in b092.text_spans)

    # 096 gains Power Glove (gloves 0 -> 1) + text box.
    b096 = load_slice_bundle(DESERT_SLICE_DIR / "096_in_lw_r0073.json")
    assert (0xF354, 1) in b096.contract.min_words
    assert b096.contract.dest_room_id == 0x0083

    # 097 exits indoor to OW 0x30; keys 0->255 sentinel must not become a key requirement.
    b097 = load_slice_bundle(DESERT_SLICE_DIR / "097_in_lw_r0083.json")
    assert b097.contract.beam_goal == "exit_outdoor"
    assert b097.contract.dest_indoors is False
    assert b097.contract.dest_screen_id == 0x30
    assert all(addr != 0xF36F for addr, _ in b097.contract.min_words)

    # 098 enters indoor 0x0063 from OW 0x30; keys 255->0 sentinel ignored.
    b098 = load_slice_bundle(DESERT_SLICE_DIR / "098_ow_lw_s30.json")
    assert b098.contract.beam_goal == "enter_indoor"
    assert b098.contract.dest_indoors is True
    assert b098.contract.dest_room_id == 0x0063
    assert all(addr != 0xF36F for addr, _ in b098.contract.min_words)

    # 102 gains Pendant of Power ($F374 & 0x02) and exits to OW 0x30.
    b102 = load_slice_bundle(DESERT_SLICE_DIR / "102_in_lw_r0033.json")
    assert (0xF374, PENDANT_POWER_MASK, PENDANT_POWER_MASK) in b102.contract.goal_words
    assert b102.contract.beam_goal == "exit_outdoor"
    assert b102.contract.dest_screen_id == 0x30


def test_infer_slice_contract_items_and_override() -> None:
    data = {
        "indoors": True,
        "room_id": 0x0105,
        "screen_id": 0,
        "exit": {"next_indoors": False, "next_screen_id": 0x1E},
        "gains": {
            "boots": {"from": 0, "to": 1},
            "book": {"from": 0, "to": 1},
            "crystals": {"from": 0, "to": 0x02},
            "keys": {"from": 0, "to": 1},
        },
    }
    c = infer_slice_contract(data, goal_override="item", goal_words=((0xF355, 0, 1),))
    assert c.beam_goal == "item"
    assert (0xF355, 1) in c.min_words
    assert (0xF34E, 1) in c.min_words
    assert (0xF36F, 1) in c.min_words
    assert (0xF37A, 0x02, 0x02) in c.goal_words
    assert (0xF355, 0, 1) in c.goal_words


def test_contract_satisfied_checks_room_gains_and_liveness() -> None:
    contract = SliceContract(
        src_indoors=True,
        src_room_id=0x0073,
        src_screen_id=0,
        dest_indoors=True,
        dest_room_id=0x0083,
        dest_screen_id=None,
        beam_goal="room_exit",
        goal_mask=0,
        goal_words=((0xF366, 0x1000, 0x1000),),
        min_words=((0xF354, 1),),
        gains={"gloves": (0, 1)},
    )
    ram = _blank_wram()
    ram[0x00A0] = 0x83
    ram[0x00A1] = 0x00
    assert not contract_satisfied(ram, contract)  # missing gloves + big_key

    ram[0xF354] = 1
    ram[0xF366] = 0x00
    ram[0xF367] = 0x10
    assert contract_satisfied(ram, contract)

    # Wrong-door proximity check via dest_xy rejects far exits in same target room.
    with_xy = SliceContract(
        src_indoors=True, src_room_id=0x0085, src_screen_id=0,
        dest_indoors=True, dest_room_id=0x0075, dest_screen_id=None,
        beam_goal="room_exit", goal_mask=0, goal_words=(), min_words=(),
        gains={}, dest_xy=(2600, 3900),
    )
    ram[0x00A0] = 0x75
    ram[0x0022], ram[0x0023] = 2800 & 0xFF, 2800 >> 8
    ram[0x0020], ram[0x0021] = 3900 & 0xFF, 3900 >> 8
    assert not contract_satisfied(ram, with_xy)
    ram[0x0022], ram[0x0023] = 2620 & 0xFF, 2620 >> 8
    assert contract_satisfied(ram, with_xy)

    # Death rejects contract even in target room.
    ram[0x00A0] = 0x83
    ram[0xF36D] = 0
    assert not contract_satisfied(ram, contract)


def test_advance_dialogue_taps_until_control_returns() -> None:
    ram = _blank_wram()
    ram[0x0010] = 0x0E
    ram[0x0011] = 0x02
    steps: list[np.ndarray] = []

    class _FakeSession:
        def wram(self) -> bytearray:
            return ram

        def step(self, act: np.ndarray, reason: str = "") -> SimpleNamespace:
            steps.append(np.asarray(act, dtype=np.int8))
            if len(steps) >= 6:
                ram[0x0010] = 0x07
                ram[0x0011] = 0x00
            return SimpleNamespace()

    frames = advance_dialogue(_FakeSession(), max_frames=20)
    assert frames == 6
    # Pressed A on step 0 and B on step 2.
    assert int(steps[0][8]) == 1
    assert int(steps[2][0]) == 1

    # wait_for_text waits for delayed chest text box to open before returning.
    ram2 = _blank_wram()
    steps2: list[np.ndarray] = []

    class _DelayedTextSession:
        def wram(self) -> bytearray:
            return ram2

        def step(self, act: np.ndarray, reason: str = "") -> SimpleNamespace:
            steps2.append(np.asarray(act, dtype=np.int8))
            if len(steps2) == 3:
                ram2[0x0010], ram2[0x0011] = 0x0E, 0x02
            elif len(steps2) >= 7:
                ram2[0x0010], ram2[0x0011] = 0x07, 0x00
            return SimpleNamespace()

    assert advance_dialogue(_DelayedTextSession(), max_frames=20, wait_for_text=10) == 7


def test_splice_executor_resolves_and_desert_slices_exist() -> None:
    fn = resolve_executor("alttp.routes.light_world.tas_runner:play_tas_slice_leg")
    assert fn is play_tas_slice_leg
    for name in ALL_DESERT_SLICES:
        assert (DESERT_SLICE_DIR / name).is_file(), f"missing slice {name}"
