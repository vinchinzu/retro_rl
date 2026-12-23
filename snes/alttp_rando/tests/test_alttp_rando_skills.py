"""Unit tests for ALTTP Rando reactive_nav, combat_adapter, and skills."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from alttp_rando.combat_adapter import (
    BOSS_SPECS,
    evaluate_boss_readiness,
    fight_boss,
    should_drink_potion,
)
from alttp_rando.paths import SHARED_Z3_JP_ROM, SHARED_Z3_US_ROM
from alttp_rando.reactive_nav import (
    _ATTR_FILE_OFF_JP,
    _ATTR_SIG,
    _CHEST_FILE_OFF_JP,
    _CHEST_ROOM_SIG,
    advance_dialogue,
    chest_table_for_rom,
    ow_tables_for_rom,
    plan_ow_screen_hops,
    read_indoor_tiles,
)
from alttp_rando.skills import (
    RandoSession,
    SkillResult,
    execute_goal_step,
    sanitize_snes12,
    supported_checks,
)


class _MockEnv:
    """Minimal zero-ROM mock emulator exposing 128 KiB WRAM."""

    def __init__(self) -> None:
        self.wram = bytearray(0x20000)
        # Default: indoors Link's House controllable, 24/24 HP.
        self.wram[0x10] = 0x07
        self.wram[0x11] = 0x00
        self.wram[0x1B] = 0x01
        self.wram[0xA0] = 0x04
        self.wram[0xA1] = 0x01
        self.wram[0x22] = 0x78
        self.wram[0x23] = 0x09  # x = 2424
        self.wram[0x20] = 0x78
        self.wram[0x21] = 0x21  # y = 8568
        self.wram[0xF36C] = 24
        self.wram[0xF36D] = 24
        self.stepped: list[np.ndarray] = []
        self.on_step_fn: Any = None

    def step(self, action: np.ndarray) -> None:
        self.stepped.append(np.asarray(action, dtype=np.uint8).copy())
        if self.on_step_fn is not None:
            self.on_step_fn(self.wram, action, len(self.stepped))

    def get_ram(self) -> np.ndarray:
        return np.frombuffer(bytes(self.wram), dtype=np.uint8)


def _synthetic_jp_rom() -> bytes:
    buf = bytearray(0x100000)
    buf[_ATTR_FILE_OFF_JP : _ATTR_FILE_OFF_JP + len(_ATTR_SIG)] = _ATTR_SIG
    for i, rm in enumerate(_CHEST_ROOM_SIG):
        off = _CHEST_FILE_OFF_JP + i * 3
        buf[off] = rm & 0xFF
        buf[off + 1] = (rm >> 8) & 0xFF
        buf[off + 2] = 0x10 + i
    return bytes(buf)


def test_sanitize_snes12_clears_opposing_dpad() -> None:
    # UP(4)+DOWN(5) and LEFT(6)+RIGHT(7) must be cleared; B(0)/A(8) preserved.
    raw = np.array([1, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0], dtype=np.uint8)
    clean = sanitize_snes12(raw)
    assert clean.dtype == np.uint8
    assert clean.shape == (12,)
    assert int(clean[0]) == 1 and int(clean[8]) == 1
    assert int(clean[4]) == 0 and int(clean[5]) == 0
    assert int(clean[6]) == 0 and int(clean[7]) == 0


def test_rando_session_records_and_sanitizes() -> None:
    env = _MockEnv()
    seen: list[np.ndarray] = []
    sess = RandoSession(env, rom_bytes=_synthetic_jp_rom(), on_step=seen.append)
    sess.step(np.array([0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0], dtype=np.uint8))
    sess.step("U+R", 2)
    arr = sess.to_action_array()
    assert arr.shape == (3, 12)
    assert sess.frame_count == 3
    assert len(seen) == 3
    # Row 0 had U+D conflict cleared, RIGHT preserved.
    assert int(arr[0, 4]) == 0 and int(arr[0, 5]) == 0 and int(arr[0, 7]) == 1
    assert int(arr[1, 4]) == 1 and int(arr[1, 7]) == 1
    assert sess.room() == 0x0104
    assert sess.hp() == 24


def test_rom_tables_synthetic_and_real_if_present() -> None:
    rom = _synthetic_jp_rom()
    map16, attrs = ow_tables_for_rom(rom)
    assert map16.shape == (3752 * 4,)
    assert attrs.shape == (512,)
    assert bytes(attrs[: len(_ATTR_SIG)]) == _ATTR_SIG
    chests = chest_table_for_rom(rom)
    assert 0x0055 in chests and chests[0x0055][0][2] == 0x11

    if SHARED_Z3_JP_ROM.is_file() and SHARED_Z3_US_ROM.is_file():
        _, jp_attrs = ow_tables_for_rom(SHARED_Z3_JP_ROM)
        _, us_attrs = ow_tables_for_rom(SHARED_Z3_US_ROM)
        assert np.array_equal(jp_attrs, us_attrs)
        jp_chests = chest_table_for_rom(SHARED_Z3_JP_ROM)
        us_chests = chest_table_for_rom(SHARED_Z3_US_ROM)
        assert set(jp_chests.keys()) == set(us_chests.keys())


def test_read_indoor_tiles_and_dialogue_advance() -> None:
    env = _MockEnv()
    env.wram[0x12000 + 3 * 64 + 5] = 0x20  # layer 0 pit at (5, 3)
    grid = read_indoor_tiles(bytes(env.wram), 0)
    assert grid.shape == (64, 64)
    assert int(grid[3, 5]) == 0x20

    env.wram[0x10] = 0x0E
    env.wram[0x11] = 0x02

    def _clear_text(wram: bytearray, _act: np.ndarray, step: int) -> None:
        if step >= 5:
            wram[0x10] = 0x07
            wram[0x11] = 0x00

    env.on_step_fn = _clear_text
    sess = RandoSession(env, rom_bytes=_synthetic_jp_rom())
    res = advance_dialogue(sess, max_frames=30)
    assert res.ok and res.frames == 5


def test_plan_ow_screen_hops_reaches_light_world_hubs() -> None:
    # Link's House (0x2C) -> Kakariko (0x18), Castle (0x1B), Dam (0x3B), Sahasrahla (0x1E), Lost Woods (0x00)
    for dst in (0x1B, 0x18, 0x3B, 0x1E, 0x00, 0x30):
        hops = plan_ow_screen_hops(0x2C, dst)
        assert hops is not None and len(hops) >= 1
        assert hops[-1][0] == dst
    assert plan_ow_screen_hops(0x2C, 0x2C) == []


def test_supported_checks_and_execute_goal_step_contract() -> None:
    checks = supported_checks()
    assert len(checks) >= 12
    for expected in (
        "Link's House",
        "Secret Passage",
        "Link's Uncle",
        "Kakariko Tavern",
        "Blind's Hideout - Left",
        "Kakariko Well - Bottom",
        "Sahasrahla's Hut - Middle",
        "Floodgate Chest",
        "Sunken Treasure",
        "Lost Woods Hideout",
        "Mushroom",
        "Sanctuary",
    ):
        assert expected in checks

    # Unsupported check returns honest ok=False SkillResult without crashing.
    env = _MockEnv()
    sess = RandoSession(env, rom_bytes=_synthetic_jp_rom())

    @dataclass
    class _StubStep:
        kind: str
        target_location: str | None = None
        screen_id: int | None = None
        to_region: str = ""

    res = execute_goal_step(sess, _StubStep(kind="collect_check", target_location="Nonexistent Check"))
    assert isinstance(res, SkillResult)
    assert not res.ok
    assert "unsupported" in res.reason


def test_combat_adapter_readiness_and_clean_only_controllers() -> None:
    # Never reference legacy RAM-poking alttp.dungeon.bosses
    for spec in BOSS_SPECS.values():
        if spec.clean_controller is not None:
            assert "alttp.dungeon.bosses" not in spec.clean_controller
            assert spec.clean_controller.startswith("alttp.routes.")

    empty_inv = SimpleNamespace(sword=0, bow=0, hammer=0, fire_rod=0, ice_rod=0, silver_arrows=False, hp=24)
    assert not evaluate_boss_readiness("trinexx", empty_inv).ready
    assert not evaluate_boss_readiness("ganon", empty_inv).ready

    ganon_inv = SimpleNamespace(sword=2, bow=3, silver_arrows=True, lamp=1, fire_rod=0, hp=80)
    r_ganon = evaluate_boss_readiness("ganon", ganon_inv)
    assert r_ganon.ready and r_ganon.strategy.startswith("clean_route:")

    # Potion trigger check
    wram = bytearray(0x20000)
    wram[0x10] = 0x07
    wram[0xF36D] = 8
    assert not should_drink_potion(wram)
    wram[0xF35C] = 3  # Red potion
    assert should_drink_potion(wram)

    # fight_boss rejects unready boss cleanly without stepping
    env = _MockEnv()
    sess = RandoSession(env, rom_bytes=_synthetic_jp_rom())
    outcome = fight_boss(sess, "trinexx")
    assert not outcome.ok and outcome.frames == 0

    # Sword 0xFF sentinel is treated as swordless (not Master Sword)
    sentinel_inv = SimpleNamespace(sword=0xFF, bow=3, silver_arrows=True, lamp=1, hp=80)
    assert not evaluate_boss_readiness("ganon", sentinel_inv).ready


def test_extract_wram_32k_sram_get_ram_only_env() -> None:
    """Ensure 168 KiB (0x2A000) stable-retro 32 KiB SRAM get_ram() slices tail 128 KiB."""

    class _Retro32kEnv:
        def __init__(self) -> None:
            self._buf = bytearray(0x2A000)
            # Poison front 0xA000 (mirror + 32 KiB cart SRAM) with garbage
            self._buf[0x4000 + 0xF36D] = 0xEC
            # True WRAM sits in tail 0x20000 ($7E0000..$7FFFFF)
            tail = 0x2A000 - 0x20000
            self._buf[tail + 0x10] = 0x07
            self._buf[tail + 0xA0] = 0x04
            self._buf[tail + 0xA1] = 0x01
            self._buf[tail + 0xF36C] = 24
            self._buf[tail + 0xF36D] = 24

        def step(self, _action: np.ndarray) -> None:
            pass

        def get_ram(self) -> np.ndarray:
            return np.frombuffer(bytes(self._buf), dtype=np.uint8)

    sess = RandoSession(_Retro32kEnv(), rom_bytes=_synthetic_jp_rom())
    assert len(sess.read_wram()) == 0x20000
    assert sess.hp() == 24
    assert sess.room() == 0x0104


@pytest.mark.rom
def test_live_seed1_poweron_multi_check_collection() -> None:
    """Real-ROM power-on smoke: collect >=5 shuffled Light World checks on seed_1 cleanly."""
    from pathlib import Path
    from alttp_rando.boot import boot_alttpr_poweron
    from alttp_rando.env import make_rando_env

    rom_path = Path("roms/alttp_rando/seed_1/alttpr_open_seed1.sfc")
    if not rom_path.is_file():
        pytest.skip("seed_1 ROM not present")
    env = make_rando_env(rom_path, render=False)
    try:
        boot = boot_alttpr_poweron(env, mode="open")
        assert boot.ok
        sess = RandoSession(env, rom_bytes=rom_path.read_bytes())

        @dataclass
        class _Step:
            kind: str
            target_location: str | None = None
            screen_id: int | None = None
            to_region: str = ""

        for loc in ("Link's House", "Sanctuary", "Kakariko Well - Bottom", "Kakariko Tavern"):
            res = execute_goal_step(sess, _Step("collect_check", loc))
            assert res.ok, f"{loc} failed: {res}"
        perc = sess.perception()
        assert len(perc.collected_checks) >= 6
        assert "Link's House" in perc.collected_checks
        assert "Sanctuary" in perc.collected_checks
        assert "Kakariko Tavern" in perc.collected_checks
        # Verify 0 opposing D-pad frames across the entire recorded tape
        acts = sess.to_action_array()
        assert not np.any((acts[:, 4] == 1) & (acts[:, 5] == 1))
        assert not np.any((acts[:, 6] == 1) & (acts[:, 7] == 1))
    finally:
        env.close()
