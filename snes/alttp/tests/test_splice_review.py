"""Tests for ADR-0010 ALttP splice compiler, zero-harness auditor, and review pipeline."""

from __future__ import annotations

import ast
import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from alttp.paths import GAME_DIR
from alttp.ram import (
    DARK_WORLD_FLAG,
    EQUIP_SWORD,
    FOLLOWER,
    INDOORS,
    LINK_ABILITY,
    LINK_HP,
    LINK_ITEM_LAMP,
    LINK_LAYER,
    LINK_MAX_HP,
    LINK_X,
    LINK_Y,
    MODULE,
    NUM_KEYS,
    ROOM_ID,
    SCREEN_ID,
    SRAM_PROGRESS,
    SRAM_PROGRESS_FLAGS,
    SUBMODULE,
    wram_index,
)
from alttp.review.findings import damage, dithers, find_all, location_visits, pauses
from alttp.review.report import location_name, markdown
from alttp.review.telemetry import Telemetry, pack_pad_masks
from alttp.review.video import Sidebar, clean_badge_text, parse_clock
from alttp.splice.assemble import (
    BOOTS_ADDR,
    CRYSTALS_ADDR,
    PENDANTS_ADDR,
    USA_ROM_SHA1,
    endpoint_digest,
    guard_clean_replay,
    load_actions_array,
    replay_tape_chain,
    tape_sha256,
)
from alttp.splice.benchmark import (
    ALL_CRYSTALS,
    CRYSTAL_ICE_PALACE,
    CRYSTAL_MISERY_MIRE,
    CRYSTAL_PALACE_OF_DARKNESS,
    CRYSTAL_SKULL_WOODS,
    CRYSTAL_SWAMP_PALACE,
    CRYSTAL_THIEVES_TOWN,
    CRYSTAL_TURTLE_ROCK,
    NMG_SPLIT_BY_ID,
    NMG_SPLITS,
    PENDANT_COURAGE,
    PENDANT_POWER,
    PENDANT_WISDOM,
)
from alttp.splice.registry import SKILL_REGISTRY, SkillEntry, register_skill, resolve_executor
from alttp.splice.route_policy import (
    LegRule,
    RoutePolicy,
    ab_test_leg,
    build_policy_chain,
    check_leg_expect,
    load_policy,
)

RAM_SIZE = 147456


def _set_u8(ram: np.ndarray, offset: int, val: int) -> None:
    ram[wram_index(offset)] = val & 0xFF


def _set_u16(ram: np.ndarray, offset: int, val: int) -> None:
    idx = wram_index(offset)
    ram[idx] = val & 0xFF
    ram[idx + 1] = (val >> 8) & 0xFF


class _MockMemory:
    def __init__(self, ram: np.ndarray) -> None:
        self.ram = ram
        self.blocks = {0: ram}

    def assign(self, addr: int, fmt: str, val: int) -> None:
        self.ram[addr % len(self.ram)] = val & 0xFF


class _MockData:
    def __init__(self, ram: np.ndarray) -> None:
        self.memory = _MockMemory(ram)

    def set_value(self, key: str, val: Any) -> None:
        _ = (key, val)


class _MockEm:
    def __init__(self, env: "_MockEnv") -> None:
        self._env = env

    def get_state(self) -> bytes:
        return self._env._ram.tobytes()

    def set_state(self, state: bytes) -> None:
        self._env._ram[:] = np.frombuffer(state, dtype=np.uint8)

    def set_ram(self, *_args: Any) -> None:
        pass


class _MockEnv:
    """Minimal deterministic ALttP WRAM emulator for ROM-free unit tests."""

    def __init__(self, *, die_on_frame: int | None = None, credits_on_frame: int | None = None) -> None:
        self._ram = np.zeros(RAM_SIZE, dtype=np.uint8)
        self._die_on_frame = die_on_frame
        self._credits_on_frame = credits_on_frame
        self.em: Any = _MockEm(self)
        self.data: Any = _MockData(self._ram)
        self.reset()

    def reset(self) -> tuple[np.ndarray, dict[str, Any]]:
        self._ram[:] = 0
        _set_u8(self._ram, MODULE, 0x07)
        _set_u8(self._ram, SUBMODULE, 0x00)
        _set_u8(self._ram, INDOORS, 1)
        _set_u16(self._ram, ROOM_ID, 0x12)
        _set_u16(self._ram, LINK_X, 100)
        _set_u16(self._ram, LINK_Y, 200)
        _set_u8(self._ram, LINK_HP, 24)
        _set_u8(self._ram, LINK_MAX_HP, 24)
        _set_u8(self._ram, EQUIP_SWORD, 1)
        _set_u8(self._ram, LINK_ITEM_LAMP, 1)
        _set_u8(self._ram, SRAM_PROGRESS, 2)
        _set_u8(self._ram, SRAM_PROGRESS_FLAGS, 0x04)
        _set_u8(self._ram, NUM_KEYS, 0)
        self._step_count = 0
        return np.zeros((224, 256, 3), dtype=np.uint8), {}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        self._step_count += 1
        x = int(self._ram[LINK_X]) | (int(self._ram[LINK_X + 1]) << 8)
        y = int(self._ram[LINK_Y]) | (int(self._ram[LINK_Y + 1]) << 8)
        if action[7]:  # RIGHT
            x += 2
        if action[6]:  # LEFT
            x = max(0, x - 2)
        if action[5]:  # DOWN
            y += 2
        if action[4]:  # UP
            y = max(0, y - 2)
        if action[8]:  # A -> transition to Eastern Palace Lobby 0xC9
            _set_u16(self._ram, ROOM_ID, 0xC9)
            _set_u8(self._ram, LINK_MAX_HP, 32)
            _set_u8(self._ram, LINK_HP, 28)
        _set_u16(self._ram, LINK_X, x)
        _set_u16(self._ram, LINK_Y, y)
        if self._die_on_frame is not None and self._step_count == self._die_on_frame:
            _set_u8(self._ram, MODULE, 0x12)
            _set_u8(self._ram, LINK_HP, 0)
        if self._credits_on_frame is not None and self._step_count >= self._credits_on_frame:
            _set_u8(self._ram, MODULE, 0x1A)
        return np.zeros((224, 256, 3), dtype=np.uint8), 0.0, False, False, {}

    def get_ram(self) -> np.ndarray:
        return self._ram.copy()

    def close(self) -> None:
        pass


def test_registry_lazy_and_dynamic_resolve() -> None:
    assert "beam.run_leg" in SKILL_REGISTRY
    mod = types.ModuleType("_alttp_test_skill_mod")
    mod.sample_fn = lambda session: np.zeros((3, 12), dtype=np.int8)  # type: ignore[attr-defined]
    sys.modules["_alttp_test_skill_mod"] = mod
    try:
        fn = resolve_executor("_alttp_test_skill_mod:sample_fn")
        assert callable(fn)
        register_skill(SkillEntry("test.sample", "_alttp_test_skill_mod", "sample_fn", "test"))
        assert resolve_executor("test.sample") is fn
        with pytest.raises(KeyError):
            resolve_executor("nonexistent.skill")
    finally:
        SKILL_REGISTRY.pop("test.sample", None)
        sys.modules.pop("_alttp_test_skill_mod", None)


def test_load_nmg_mainline_policy() -> None:
    pol = load_policy("nmg_mainline")
    assert pol.route_id == "nmg_mainline"
    enabled = pol.enabled_legs()
    assert len(enabled) >= 2
    assert enabled[0].leg_id == "c1_sanctuary"
    assert pol.enabled_legs(stop_after="c1_sanctuary")[0].leg_id == "c1_sanctuary"
    toggled = pol.with_toggles(disable=["c2_sanctuary_to_c9"])
    assert "c2_sanctuary_to_c9" not in [l.leg_id for l in toggled.enabled_legs()]
    assert len(toggled.enabled_legs()) == len(enabled) - 1
    roundtrip = RoutePolicy.from_dict(pol.to_dict())
    assert roundtrip == pol


def test_check_leg_expect() -> None:
    before = {"keys": 0}
    after = {
        "indoors": True,
        "dark_world": False,
        "room_id": 0xC9,
        "room_base_id": 0xC9,
        "screen_id": 0,
        "hp": 28,
        "max_hp": 32,
        "sword": 1,
        "lamp": 1,
        "boots": 0,
        "progress": 2,
        "follower": 0,
        "pendants": 0x04,
        "crystals": 0x02,
        "keys": 1,
        "has_control": True,
    }
    expect = {
        "indoors": True,
        "room_id": 0xC9,
        "min_hp": 24,
        "pendants_mask": 0x04,
        "crystals_mask": 0x02,
        "keys_delta": 1,
    }
    assert check_leg_expect(expect, after, before) == []
    errs = check_leg_expect({"room_id": 0x12, "min_hp": 32, "pendants_mask": 0x07}, after, before)
    assert len(errs) == 3


def test_clean_replay_guards_block_loads_and_writes() -> None:
    env = _MockEnv()
    counters = {"state_loads": 0, "ram_writes": 0}
    restore = guard_clean_replay(env, counters)
    try:
        with pytest.raises(RuntimeError, match="state loads"):
            env.em.set_state(b"x")
        with pytest.raises(RuntimeError, match="RAM writes"):
            env.data.memory.assign(0, "|u1", 1)
        with pytest.raises(RuntimeError, match="RAM writes"):
            env.data.set_value("hp", 24)
        assert counters["state_loads"] == 1
        assert counters["ram_writes"] == 2
    finally:
        restore()


def test_replay_tape_chain_synthetic_env() -> None:
    actions = np.zeros((10, 12), dtype=np.int8)
    actions[:, 7] = 1  # RIGHT
    actions[5, 8] = 1  # A -> room 0xC9

    proof1 = replay_tape_chain(actions, env_factory=_MockEnv)
    assert proof1["success"] is True
    assert proof1["state_loads"] == 0
    assert proof1["ram_writes"] == 0
    assert proof1["deaths"] == 0
    assert proof1["final_state"]["room_id"] == 0xC9

    proof2 = replay_tape_chain(
        actions,
        expected_endpoint_sha256=proof1["endpoint_sha256"],
        env_factory=_MockEnv,
    )
    assert proof2["success"] is True
    assert proof2["endpoint_matches"] is True

    bad = replay_tape_chain(actions, expected_endpoint_sha256="0" * 64, env_factory=_MockEnv)
    assert bad["success"] is False
    assert bad["endpoint_matches"] is False

    dead = replay_tape_chain(actions, env_factory=lambda: _MockEnv(die_on_frame=4))
    assert dead["success"] is False
    assert dead["deaths"] == 1

    cred = replay_tape_chain(actions, env_factory=lambda: _MockEnv(credits_on_frame=8))
    assert cred["success"] is True
    assert cred["credits_reached"] is True


def test_build_policy_chain_checkpoint_seeding_and_ab(tmp_path: Path) -> None:
    prefix_tape = tmp_path / "prefix.tape.npz"
    prefix_btns = np.zeros((6, 12), dtype=np.uint8)
    prefix_btns[:, 7] = 1
    np.savez_compressed(prefix_tape, buttons=prefix_btns)
    assert load_actions_array(prefix_tape).dtype == np.int8

    mod = types.ModuleType("_alttp_test_leg_exec")

    def slow_leg(session: Any, steps: int = 6) -> None:
        act = np.zeros(12, dtype=np.int8)
        act[8] = 1
        for _ in range(steps):
            session.step(act)

    def fast_leg(session: Any) -> None:
        act = np.zeros(12, dtype=np.int8)
        act[8] = 1
        for _ in range(3):
            session.step(act)

    mod.slow_leg = slow_leg  # type: ignore[attr-defined]
    mod.fast_leg = fast_leg  # type: ignore[attr-defined]
    sys.modules["_alttp_test_leg_exec"] = mod

    try:
        pol = RoutePolicy(
            route_id="test_route",
            name="Test Route",
            legs=[
                LegRule(
                    leg_id="leg1",
                    name="Prefix walk",
                    mode="prefix",
                    target=str(prefix_tape),
                    expect={"indoors": True, "room_id": 0x12},
                ),
                LegRule(
                    leg_id="leg2",
                    name="Skill jump to C9",
                    mode="skill",
                    target="_alttp_test_leg_exec:slow_leg",
                    params={"steps": 6},
                    expect={"indoors": True, "room_id": 0xC9, "min_hp": 24},
                ),
            ],
        )
        ckpt_dir = tmp_path / "ckpts"
        stem1 = tmp_path / "out_v1"
        ledger1 = build_policy_chain(
            pol,
            stem=stem1,
            checkpoint_dir=ckpt_dir,
            verify_replay=True,
            env_factory=_MockEnv,
        )
        assert ledger1["total_frames"] == 12
        assert ledger1["checkpoint_seeded_legs"] == 0
        assert ledger1["proof"]["success"] is True
        assert (ckpt_dir / "leg_leg1_leave.state").is_file()
        assert (ckpt_dir / "leg_leg2_leave.state").is_file()
        assert (stem1.with_suffix(".npz")).is_file()
        assert (stem1.with_suffix(".json")).is_file()

        # Second build seeds leg1 from checkpoint!
        stem2 = tmp_path / "out_v2"
        ledger2 = build_policy_chain(
            pol,
            stem=stem2,
            checkpoint_dir=ckpt_dir,
            verify_replay=True,
            env_factory=_MockEnv,
        )
        assert ledger2["checkpoint_seeded_legs"] == 1
        assert ledger2["endpoint_sha256"] == ledger1["endpoint_sha256"]

        # Fast local A/B test on leg2 from leg1 checkpoint
        ab = ab_test_leg(
            pol,
            "leg2",
            checkpoint_dir=ckpt_dir,
            candidate_target="_alttp_test_leg_exec:fast_leg",
            candidate_params={},
            env_factory=_MockEnv,
        )
        assert ab["verdict"] == "PASS"
        assert ab["delta_frames"] == -3
        assert ab["faster"] is True
    finally:
        sys.modules.pop("_alttp_test_leg_exec", None)


def test_benchmark_nmg_splits_predicates() -> None:
    assert len(NMG_SPLITS) == 17
    ram = np.zeros(RAM_SIZE, dtype=np.uint8)
    assert not any(s.predicate(ram) for s in NMG_SPLITS)

    _set_u8(ram, MODULE, 0x07)
    _set_u8(ram, SUBMODULE, 0)
    _set_u8(ram, INDOORS, 1)
    _set_u16(ram, ROOM_ID, 0x12)
    _set_u8(ram, SRAM_PROGRESS, 2)
    _set_u8(ram, SRAM_PROGRESS_FLAGS, 0x04)
    assert NMG_SPLIT_BY_ID["hyrule_castle_sanctuary"].predicate(ram)

    _set_u8(ram, PENDANTS_ADDR, PENDANT_COURAGE | PENDANT_POWER | PENDANT_WISDOM)
    assert NMG_SPLIT_BY_ID["eastern_palace"].predicate(ram)
    assert NMG_SPLIT_BY_ID["desert_palace"].predicate(ram)
    assert NMG_SPLIT_BY_ID["tower_of_hera"].predicate(ram)

    _set_u8(ram, BOOTS_ADDR, 1)
    assert NMG_SPLIT_BY_ID["pegasus_boots"].predicate(ram)

    _set_u8(ram, EQUIP_SWORD, 2)
    assert NMG_SPLIT_BY_ID["master_sword"].predicate(ram)

    _set_u8(ram, SRAM_PROGRESS, 3)
    assert NMG_SPLIT_BY_ID["agahnim"].predicate(ram)

    _set_u8(ram, CRYSTALS_ADDR, ALL_CRYSTALS)
    for cid in (
        "palace_of_darkness", "swamp_palace", "skull_woods",
        "thieves_town", "ice_palace", "misery_mire", "turtle_rock",
    ):
        assert NMG_SPLIT_BY_ID[cid].predicate(ram)

    _set_u16(ram, ROOM_ID, 0x0000)
    assert NMG_SPLIT_BY_ID["ganons_tower"].predicate(ram)

    _set_u8(ram, MODULE, 0x19)
    assert NMG_SPLIT_BY_ID["ganon"].predicate(ram)

    _set_u8(ram, MODULE, 0x1A)
    assert NMG_SPLIT_BY_ID["credits"].predicate(ram)


def test_review_findings_report_and_sidebar_compose() -> None:
    n = 300
    actions = np.zeros((n, 12), dtype=np.int8)
    # Frames 0..120: stationary pause (>90f)
    # Frames 140..240: rapid LEFT/RIGHT dither with small travel
    for i in range(140, 240):
        actions[i, 6 if (i // 4) % 2 == 0 else 7] = 1

    cols = {
        "mode": np.full(n, 0x07, dtype=np.uint8),
        "sub": np.zeros(n, dtype=np.uint8),
        "indoors": np.ones(n, dtype=np.uint8),
        "room_id": np.full(n, 0xC9, dtype=np.uint16),
        "screen_id": np.zeros(n, dtype=np.uint8),
        "dark_world": np.zeros(n, dtype=np.uint8),
        "layer": np.zeros(n, dtype=np.uint8),
        "x": np.full(n, 4856, dtype=np.uint16),
        "y": np.full(n, 6616, dtype=np.uint16),
        "hp": np.full(n, 32, dtype=np.uint8),
        "max_hp": np.full(n, 32, dtype=np.uint8),
        "keys": np.zeros(n, dtype=np.uint8),
        "pendants": np.full(n, 0x04, dtype=np.uint8),
        "crystals": np.full(n, 0x02, dtype=np.uint8),
        "progress": np.full(n, 2, dtype=np.uint8),
        "sword": np.ones(n, dtype=np.uint8),
        "lamp": np.ones(n, dtype=np.uint8),
        "boots": np.zeros(n, dtype=np.uint8),
        "pad": pack_pad_masks(actions),
    }
    # Move continuously between frames 120..140 and 240..300 so pause is isolated
    cols["x"][120:140] = np.arange(4856, 4876, dtype=np.uint16)
    cols["x"][140:240] = 4876 + (np.arange(100, dtype=np.uint16) % 4)
    cols["x"][240:300] = np.arange(4880, 4940, dtype=np.uint16)
    # Damage hit at frame 260 (-8 HP = 1 heart)
    cols["hp"][260:] = 24

    legs = [{
        "leg_id": "test_c9",
        "name": "Eastern Lobby Test",
        "mode": "skill",
        "start_frame": 0,
        "end_frame": n,
        "frames": n,
    }]
    report = {
        "proof": {"success": True, "rom_vanilla": True, "state_loads": 0, "ram_writes": 0, "deaths": 0}
    }
    splits = {"splits": {}, "splits_reached": 0, "splits_total": len(NMG_SPLITS)}
    t = Telemetry(cols, actions, legs, splits, report, "synthetic_test")

    p_list = pauses(t, min_frames=90)
    d_list = dithers(t)
    h_list = damage(t)
    assert len(p_list) == 1
    assert len(d_list) >= 1
    assert len(h_list) == 1
    assert len(find_all(t)) == len(p_list) + len(d_list) + len(h_list)
    assert len(location_visits(t)) == 1
    assert "Eastern Palace Lobby" in location_name(True, 0xC9)

    md = markdown(t, find_all(t))
    assert "CLEAN (0L/0W/0D)" in md
    assert "test_c9" in md

    assert clean_badge_text(report) == "CLEAN 0L/0W/0D"
    assert parse_clock("1:05.50") == 3930

    sb = Sidebar(t, title="Test Run")
    obs = np.zeros((224, 256, 3), dtype=np.uint8)
    frame_rgb = sb.compose(obs, 150)
    assert frame_rgb.shape == (1080, 1920, 3)
    assert frame_rgb.dtype == np.uint8


def test_audit_master_tape_has_zero_harness_imports() -> None:
    audit_path = GAME_DIR / "scripts" / "audit_master_tape.py"
    tree = ast.parse(audit_path.read_text())
    forbidden = ("alttp.splice", "alttp.routes", "alttp.opening_route", "alttp.dungeon", "alttp.startup")
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    for mod in imported:
        for bad in forbidden:
            assert not (mod == bad or mod.startswith(bad + ".")), (
                f"audit_master_tape.py must not import {mod!r}"
            )


def test_scan_master_splits_ignores_boot_garbage(tmp_path: Path) -> None:
    """Power-on WRAM contains 0x55 bytes before file load; splits must wait for control."""
    from alttp.splice.benchmark import scan_master_splits

    class _BootGarbageEnv(_MockEnv):
        def reset(self) -> tuple[np.ndarray, dict[str, Any]]:
            self._ram[:] = 0x55  # Snes9x power-on fill
            _set_u8(self._ram, MODULE, 0x00)  # boot/title, not yet controllable
            _set_u8(self._ram, SUBMODULE, 0x00)
            self._step_count = 0
            return np.zeros((224, 256, 3), dtype=np.uint8), {}

        def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
            self._step_count += 1
            if self._step_count == 5:
                # File loaded cleanly: WRAM cleared, Link gains control in Link's House
                self._ram[:] = 0
                _set_u8(self._ram, MODULE, 0x07)
                _set_u8(self._ram, SUBMODULE, 0x00)
                _set_u8(self._ram, INDOORS, 1)
                _set_u16(self._ram, ROOM_ID, 0x104)
            elif self._step_count == 8:
                # Reach Sanctuary completion
                _set_u16(self._ram, ROOM_ID, 0x12)
                _set_u8(self._ram, SRAM_PROGRESS, 2)
                _set_u8(self._ram, SRAM_PROGRESS_FLAGS, 0x04)
            return np.zeros((224, 256, 3), dtype=np.uint8), 0.0, False, False, {}

    tape_path = tmp_path / "boot_test.npz"
    np.savez_compressed(tape_path, actions=np.zeros((10, 12), dtype=np.int8))
    scan = scan_master_splits(tape_path, env_factory=_BootGarbageEnv)
    assert scan["first_control_frame"] == 5
    assert scan["split_order"] == ["hyrule_castle_sanctuary"]
    assert scan["splits"]["hyrule_castle_sanctuary"]["abs_frame"] == 8


def test_audit_blank_sram_matches_startup() -> None:
    import importlib.util

    from alttp.startup import build_blank_sram

    audit_path = GAME_DIR / "scripts" / "audit_master_tape.py"
    spec = importlib.util.spec_from_file_location("_audit_master_tape_test", audit_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.USA_ROM_SHA1 == USA_ROM_SHA1
    assert mod._build_blank_sram() == build_blank_sram()
