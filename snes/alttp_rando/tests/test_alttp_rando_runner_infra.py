"""Offline unit & integration tests for ALTTP Rando runner infrastructure.

Covers:
- ``alttp_rando.tape`` (RouteTape save/load/replay/fork/repro, opposing D-pad check)
- ``alttp_rando.live`` (LiveGuardEnv write/restore/D-pad guards, 60 Hz pacing, telemetry)
- ``alttp_rando.verify_poweron`` (InputOnly wrapper, read-only WRAM milestone tracking, --require-clear)
- ``alttp_rando.audit`` (step pass rate, edge HP/damage stats, low-HP exposure, passed checks)
- ``alttp_rando.runner`` & ``alttp_rando.__main__`` (boot -> plan -> execute -> tape/progress/resume/fork/repro/CLI)
- ``alttp_rando.bench`` (seed discovery, aggregation, timeout recovery, baseline compare)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

from retro_harness.controls import SNES_A, SNES_DOWN, SNES_LEFT, SNES_RIGHT, SNES_UP

from alttp_rando import __main__ as cli_main
from alttp_rando.audit import (
    audit_steps,
    audit_tape_or_progress,
    main as audit_cli_main,
)
from alttp_rando.bench import (
    BenchSeedTarget,
    SeedBenchResult,
    aggregate_totals,
    classify_seed_outcome,
    compare_reports,
    discover_bench_seeds,
    format_report,
    parse_seed_spec,
    run_benchmark,
    run_seed_subprocess,
)
from alttp_rando.live import (
    LiveGuardEnv,
    LiveRestoreViolation,
    OpposingDpadViolation,
    build_failure_diagnostic,
    classify_failure,
    is_live_guarded_env,
    summarize_execution_costs,
)
from alttp_rando.runner import (
    fork_tape,
    pool_execution_stats,
    replay_tape,
    run_seed,
)
from alttp_rando.tape import (
    RouteTape,
    has_opposing_dpad,
    opposing_dpad_frames,
    sanitize_snes_action,
)
from alttp_rando.verify_poweron import (
    InputOnly,
    verify_poweron_tape,
)


# ---------------------------------------------------------------------------
# Deterministic mock emulator & frozen-contract fixtures
# ---------------------------------------------------------------------------


class _MockMemory:
    def __init__(self, wram: bytearray) -> None:
        self.blocks: dict[int, bytearray] = {0x7E0000: wram}

    def assign(self, addr: int, fmt: str, val: int) -> None:
        self.blocks[0x7E0000][addr & 0xFFFF] = val & 0xFF

    def write(self, addr: int, val: int) -> None:
        self.blocks[0x7E0000][addr & 0xFFFF] = val & 0xFF

    def set_value(self, key: str, val: int) -> None:
        raise AssertionError("set_value called")


class _MockData:
    def __init__(self, wram: bytearray) -> None:
        self.memory = _MockMemory(wram)

    def update_ram(self) -> None:
        pass

    def set_value(self, key: str, val: int) -> None:
        raise AssertionError("data.set_value called")


class _MockEm:
    def __init__(self, env: "_MockSnesEnv") -> None:
        self._env = env

    def get_state(self) -> bytes:
        return bytes(self._env._wram[:256]) + self._env.frame_count.to_bytes(4, "little")

    def set_state(self, data: bytes) -> None:
        self._env._wram[:256] = data[:256]
        self._env.frame_count = int.from_bytes(data[256:260], "little")

    def step(self) -> None:
        self._env.frame_count += 1

    def step_mask(self, mask: int) -> None:
        del mask
        self._env.frame_count += 1


class _MockSnesEnv:
    """Deterministic mock SNES environment whose WRAM transitions depend purely on frame+inputs."""

    def __init__(self, *, clear_at_frame: int | None = None) -> None:
        self._wram = bytearray(0x20000)
        self.frame_count = 0
        self.clear_at_frame = clear_at_frame
        self.em = _MockEm(self)
        self.data = _MockData(self._wram)
        self.closed = False
        self.reset()

    @property
    def wram(self) -> memoryview:
        return memoryview(self._wram)

    def reset(self) -> np.ndarray:
        self._wram[:] = b"\x00" * len(self._wram)
        self.frame_count = 0
        # Boot starts on title screen (mode=0x00, max_hp=0)
        return np.zeros((4, 4, 3), dtype=np.uint8)

    def _apply_deterministic_state(self, action: np.ndarray) -> None:
        f = self.frame_count
        # After 3 boot frames, Link enters Link's House (mode=0x07, indoors=1, room=0x0104, hp=24/24)
        if f == 3:
            self._wram[0x0010] = 0x07
            self._wram[0x001B] = 1
            self._wram[0x00A0] = 0x04
            self._wram[0x00A1] = 0x01
            self._wram[0x008A] = 0x2C
            self._wram[0xF36C] = 24
            self._wram[0xF36D] = 24

        # Press A -> open Link's House chest (room 0x104 chest 0 bit 0x0010) + gain Lamp ($F34A=1)
        if f > 3 and int(action[SNES_A]):
            off = 0xF000 + 2 * 0x104
            val = self._wram[off] | (self._wram[off + 1] << 8)
            val |= 0x0010
            self._wram[off] = val & 0xFF
            self._wram[off + 1] = (val >> 8) & 0xFF
            self._wram[0xF34A] = 1

        # Press RIGHT -> move to Kakariko + take 4 HP damage + earn pendant 1 & crystal 1
        if f > 3 and int(action[SNES_RIGHT]):
            self._wram[0x0010] = 0x09
            self._wram[0x001B] = 0
            self._wram[0x008A] = 0x18
            self._wram[0xF36D] = max(8, self._wram[0xF36D] - 4)
            self._wram[0xF374] |= 0x04
            self._wram[0xF37A] |= 0x01

        # Press DOWN -> collect Secret Passage chest (room 0x55 bit 0x0010) + Sword ($F359=1)
        if f > 3 and int(action[SNES_DOWN]):
            off = 0xF000 + 2 * 0x55
            self._wram[off] |= 0x10
            self._wram[0xF359] = 1

        # Optional clear milestone trigger
        if self.clear_at_frame is not None and f >= self.clear_at_frame:
            # Mark Ganon room (0x0000) boss dead bit 0x0800 and transition to Triforce -> Credits
            self._wram[0xF001] |= 0x08
            self._wram[0x0010] = 0x19 if f == self.clear_at_frame else 0x1A

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        arr = np.asarray(action, dtype=np.uint8).reshape(12)
        self.frame_count += 1
        self._apply_deterministic_state(arr)
        return np.zeros((4, 4, 3), dtype=np.uint8), 0.0, False, False, {}

    def get_ram(self) -> np.ndarray:
        return np.frombuffer(self._wram, dtype=np.uint8).copy()

    def get_state(self) -> bytes:
        return self.em.get_state()

    def set_state(self, data: bytes) -> None:
        self.em.set_state(data)

    def close(self) -> None:
        self.closed = True


@dataclass(frozen=True)
class _MockInventory:
    pendants: int = 0
    crystals: int = 0
    lamp: int = 0
    sword: int = 0


@dataclass(frozen=True)
class _MockPerception:
    frame: int
    game_mode: int
    submodule: int
    indoors: bool
    dark_world: bool
    room_id: int
    screen_id: int
    dungeon_id: int
    link_x: int
    link_y: int
    hp: int
    max_hp: int
    inventory: _MockInventory
    collected_checks: frozenset[str]
    current_region: str


@dataclass(frozen=True)
class _MockGoalStep:
    step_id: str
    kind: str
    target_location: str | None
    from_region: str
    to_region: str
    screen_id: int | None = None
    room_id: int | None = None
    edge_key: str = ""
    expected_item: str | None = None
    max_frames: int = 120


@dataclass(frozen=True)
class _MockPlan:
    steps: tuple[_MockGoalStep, ...]
    reason: str = ""
    source: str = "blind"


@dataclass(frozen=True)
class _MockSkillResult:
    ok: bool
    frames: int
    hp_start: int
    hp_end: int
    checks_gained: tuple[str, ...] = ()
    items_gained: tuple[str, ...] = ()
    reason: str = ""
    end_region: str = ""


@dataclass(frozen=True)
class _MockBootResult:
    ok: bool
    actions: np.ndarray
    frames: int
    mode: str
    snapshot: Any = None
    error: str = ""


class _MockSession:
    def __init__(self, env: Any, *, rom_bytes: bytes | None = None, on_step: Any = None) -> None:
        self.env = env
        self.rom_bytes = rom_bytes
        self.on_step = on_step

    def step(self, action: np.ndarray) -> None:
        clean = sanitize_snes_action(action)
        self.env.step(clean)
        if self.on_step is not None:
            self.on_step(clean)


def _mock_boot(env: Any, *, mode: str = "open", max_frames: int = 3600) -> _MockBootResult:
    del max_frames
    env.reset()
    acts = np.zeros((3, 12), dtype=np.uint8)
    for row in acts:
        env.step(row)
    return _MockBootResult(ok=True, actions=acts, frames=3, mode=mode)


def _mock_read_perception(wram: bytes, *, frame: int = 0) -> _MockPerception:
    room_id = wram[0x00A0] | (wram[0x00A1] << 8)
    screen_id = wram[0x008A]
    checks: set[str] = set()
    if (wram[0xF000 + 2 * 0x104] | (wram[0xF000 + 2 * 0x104 + 1] << 8)) & 0x0010:
        checks.add("Link's House")
    if wram[0xF000 + 2 * 0x55] & 0x10:
        checks.add("Secret Passage")
    region = "Links House" if room_id == 0x0104 and wram[0x001B] else "Kakariko Village"
    return _MockPerception(
        frame=frame,
        game_mode=wram[0x0010],
        submodule=wram[0x0011],
        indoors=bool(wram[0x001B]),
        dark_world=bool(wram[0x0FFF]),
        room_id=room_id,
        screen_id=screen_id,
        dungeon_id=wram[0x040C],
        link_x=0,
        link_y=0,
        hp=wram[0xF36D],
        max_hp=wram[0xF36C],
        inventory=_MockInventory(
            pendants=wram[0xF374],
            crystals=wram[0xF37A],
            lamp=wram[0xF34A],
            sword=wram[0xF359],
        ),
        collected_checks=frozenset(checks),
        current_region=region,
    )


class _MockWorld:
    def __init__(self) -> None:
        self.visited_regions: set[str] = set()
        self.collected_checks: set[str] = set()
        self.banned_edges: set[str] = set()
        self.failed_edges: dict[str, int] = {}

    def ban_edge(self, edge: str) -> None:
        self.banned_edges.add(edge)

    def to_dict(self) -> dict[str, Any]:
        return {
            "visited_regions": sorted(self.visited_regions),
            "collected_checks": sorted(self.collected_checks),
            "banned_edges": sorted(self.banned_edges),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "_MockWorld":
        w = cls()
        w.visited_regions = set(data.get("visited_regions", ()))
        w.collected_checks = set(data.get("collected_checks", ()))
        w.banned_edges = set(data.get("banned_edges", ()))
        return w


class _MockLogic:
    def uncollected_reachable_checks(self, perception: _MockPerception) -> list[str]:
        all_checks = ["Link's House", "Secret Passage", "Kakariko Tavern"]
        return [c for c in all_checks if c not in perception.collected_checks]


def _make_dummy_rom(tmp_path: Path, name: str = "seed_1.sfc", content: bytes = b"ALTTPR_SEED_1") -> Path:
    p = tmp_path / name
    p.write_bytes(content)
    return p


# ---------------------------------------------------------------------------
# 1. tape.py tests
# ---------------------------------------------------------------------------


def test_tape_opposing_dpad_and_sanitize() -> None:
    clean = np.zeros(12, dtype=np.uint8)
    clean[SNES_UP] = 1
    assert not has_opposing_dpad(clean)
    assert opposing_dpad_frames(clean) == 0

    bad = np.zeros((3, 12), dtype=np.uint8)
    bad[0, SNES_UP] = 1
    bad[0, SNES_DOWN] = 1
    bad[2, SNES_LEFT] = 1
    bad[2, SNES_RIGHT] = 1
    assert opposing_dpad_frames(bad) == 2

    sanitized = sanitize_snes_action(bad[0])
    assert sanitized[SNES_UP] == 0 and sanitized[SNES_DOWN] == 0
    assert opposing_dpad_frames(sanitized) == 0


def test_tape_save_load_replay_fork_and_repro(tmp_path: Path) -> None:
    rom = _make_dummy_rom(tmp_path)
    tape_path = tmp_path / "seed_1.npz"
    env = _MockSnesEnv()
    tape = RouteTape(tape_path, rom, seed_id="seed_1", boot_frames=3, mode="open")

    # Boot 3 frames
    env.reset()
    for _ in range(3):
        a = np.zeros(12, dtype=np.uint8)
        env.step(a)
        tape.append(a)
    tape.save(env, {"steps": [], "world": {}, "total_frames": 3}, events=["boot"], save_fork_checkpoint=True)

    # Step 1: press A (2 frames)
    for _ in range(2):
        a = np.zeros(12, dtype=np.uint8)
        a[SNES_A] = 1
        env.step(a)
        tape.append(a)
    step1 = {"step_index": 1, "step_id": "s1", "kind": "collect_check", "target_location": "Link's House", "success": True, "frames": 2}
    tape.save(env, {"steps": [step1], "world": {}, "total_frames": 5}, events=["s1"], save_fork_checkpoint=True)

    # Step 2: failed step (press RIGHT 2 frames)
    for _ in range(2):
        a = np.zeros(12, dtype=np.uint8)
        a[SNES_RIGHT] = 1
        env.step(a)
        tape.append(a)
    step2 = {"step_index": 2, "step_id": "s2", "kind": "travel", "from_region": "Links House", "to_region": "Kakariko", "edge_key": "LH->Kak", "success": False, "frames": 2, "detail": "stalled"}
    tape.save(env, {"steps": [step1, step2], "world": {}, "total_frames": 7}, events=["s2"], save_fork_checkpoint=True)

    # Verify raw .npz archive contains all contract keys
    with np.load(tape_path, allow_pickle=False) as z:
        for key in ("actions", "step_boundaries", "step_meta", "rom_sha256", "tape_sha256", "seed_id", "boot_frames", "mode"):
            assert key in z
        assert z["actions"].shape == (7, 12)
        assert z["actions"].dtype == np.uint8
        assert z["step_boundaries"].tolist() == [3, 5, 7]
        assert str(z["seed_id"].item()) == "seed_1"
        assert int(z["boot_frames"].item()) == 3
        assert str(z["mode"].item()) == "open"

    # Load & replay on a fresh emulator
    loaded = RouteTape(tape_path, rom)
    loaded.load()
    assert loaded.tape_sha256 == tape.tape_sha256
    assert loaded.find_last_failed_step_index() == 2
    assert loaded.find_boundary_for_step(1) == 1

    fresh_env = _MockSnesEnv()
    loaded.replay(fresh_env)
    assert fresh_env.frame_count == 7

    # Fork at step 1
    fork_dest = tmp_path / "fork_s1.npz"
    forked = loaded.fork(fork_dest, boundary_index=loaded.find_boundary_for_step(1))
    assert len(forked.frames) == 5
    assert len(forked.checkpoint["steps"]) == 1

    # Extract repro for last failed step (-1 -> step 2)
    repro = loaded.extract_step_repro(_MockSnesEnv(), -1, tmp_path / "repro", rom_path=rom)
    assert repro["step_index"] == 2
    assert repro["entry_frame"] == 5
    assert Path(repro["state_path"]).is_file()
    assert Path(repro["repro_json"]).is_file()
    assert "--steps 1" in repro["command"]

    # Wrong ROM fails load
    other_rom = _make_dummy_rom(tmp_path, "other.sfc", b"DIFFERENT_ROM")
    with pytest.raises(ValueError, match="ROM SHA-256 mismatch"):
        RouteTape(tape_path, other_rom).load()


def test_tape_detects_tampered_actions_sha(tmp_path: Path) -> None:
    rom = _make_dummy_rom(tmp_path)
    tape_path = tmp_path / "tamper.npz"
    env = _MockSnesEnv()
    tape = RouteTape(tape_path, rom, seed_id="s1", boot_frames=1)
    a = np.zeros(12, dtype=np.uint8)
    env.step(a)
    tape.append(a)
    tape.save(env, {"steps": []})

    # Tamper with stored actions while keeping old tape_sha256
    with np.load(tape_path, allow_pickle=False) as z:
        payload = {k: z[k] for k in z.files}
    tampered = payload["actions"].copy()
    tampered[0, SNES_A] = 1
    payload["actions"] = tampered
    np.savez_compressed(tape_path, **payload)

    with pytest.raises(ValueError, match="Tape integrity SHA-256 mismatch"):
        RouteTape(tape_path, rom).load()


# ---------------------------------------------------------------------------
# 2. live.py tests
# ---------------------------------------------------------------------------


def test_live_guard_blocks_restores_ram_writes_and_opposing_dpad() -> None:
    raw = _MockSnesEnv()
    t = [0.0]
    sleeps: list[float] = []

    def fake_clock() -> float:
        return t[0]

    def fake_sleep(dt: float) -> None:
        sleeps.append(dt)
        t[0] += dt

    guard = LiveGuardEnv(raw, clock=fake_clock, sleep=fake_sleep, pace_realtime=True)
    assert is_live_guarded_env(guard)

    # State restores forbidden
    with pytest.raises(LiveRestoreViolation):
        guard.set_state(b"x")
    with pytest.raises(LiveRestoreViolation):
        guard.em.set_state(b"x")
    with pytest.raises(LiveRestoreViolation):
        guard.restore_from(b"x")

    # RAM writes forbidden
    with pytest.raises(LiveRestoreViolation):
        guard.write_ram(0, 1)
    with pytest.raises(LiveRestoreViolation):
        guard.data.set_value("hp", 24)
    with pytest.raises(LiveRestoreViolation):
        guard.data.memory.assign(0x7EF36D, "|u1", 24)
    with pytest.raises(LiveRestoreViolation):
        guard.data.memory.blocks[0x7E0000] = bytearray(10)
    with pytest.raises(LiveRestoreViolation):
        guard.wram[0] = 1
    with pytest.raises(LiveRestoreViolation):
        guard.data.memory.blocks[0x7E0000][0] = 1

    # Opposing D-pad blocked in strict mode (both step() and em.step_mask())
    bad = np.zeros(12, dtype=np.uint8)
    bad[SNES_LEFT] = 1
    bad[SNES_RIGHT] = 1
    with pytest.raises(OpposingDpadViolation):
        guard.step(bad)
    with pytest.raises(OpposingDpadViolation):
        guard.em.step_mask((1 << SNES_UP) | (1 << SNES_DOWN))

    # Guard does not leak raw env via .unwrapped, and get_ram() is read-only
    assert guard.unwrapped is guard
    ram_copy = guard.get_ram()
    assert not ram_copy.flags.writeable
    with pytest.raises(ValueError):
        ram_copy[0] = 1

    # Clean frames paced to 60 Hz with 0 dropped frames
    good = np.zeros(12, dtype=np.uint8)
    good[SNES_A] = 1
    guard.begin_step_metrics()
    for _ in range(5):
        t[0] += 0.002  # 2 ms work per frame
        guard.step(good)
    assert guard.committed_frames == 5
    assert guard.step_committed_frames == 5
    assert guard.dropped_realtime_frames == 0
    assert len(sleeps) == 5
    assert guard.state_restores_blocked == 3
    assert guard.ram_writes_blocked == 6
    assert guard.opposing_dpad_blocked == 2

    # Suspending timing excludes offline I/O pause
    with guard.suspend_timing():
        t[0] += 1.5
    t[0] += 0.002
    guard.step(good)
    assert guard.dropped_realtime_frames == 0

    # Sanitize mode clears opposing D-pad on step() and em.step_mask()
    guard_san = LiveGuardEnv(_MockSnesEnv(), strict_dpad=False)
    guard_san.step(bad)
    guard_san.em.step_mask((1 << SNES_LEFT) | (1 << SNES_RIGHT))
    assert guard_san.opposing_dpad_sanitized == 2

    # Execution summary & failure diagnostics
    diag = build_failure_diagnostic(
        step_id="s1", kind="collect_check", target_location="Link's House",
        from_region="Links House", to_region="Links House", edge_key="LH->LH",
        hp=16, max_hp=24, detail="timeout_reached", seed_id="seed_1", frame=100,
    )
    assert diag.failure_class == "timeout_or_deadline"
    assert classify_failure("opposing_dpad") == "opposing_dpad_violation"

    summary = summarize_execution_costs(
        [{"frames": 60, "committed_frames": 60, "wall_s": 0.5, "state_restores": 0, "max_frame_stall_ms": 5.0}],
        live_mode=True,
    )
    assert summary["live_compliant"] is True
    assert summary["realtime_ratio"] == 2.0


# ---------------------------------------------------------------------------
# 3. verify_poweron.py tests
# ---------------------------------------------------------------------------


def test_verify_poweron_input_only_and_clear_tracking(tmp_path: Path) -> None:
    raw = _MockSnesEnv()
    io = InputOnly(raw)
    assert not hasattr(io, "set_state")
    assert not hasattr(io, "em")
    assert not hasattr(io, "data")
    assert not hasattr(io, "write_ram")
    assert isinstance(io.wram, bytes)

    rom = _make_dummy_rom(tmp_path)
    tape_path = tmp_path / "clear.npz"

    # Record a tape that boots, collects Link's House chest, gets pendant/crystal, defeats Ganon -> Triforce -> Credits
    env = _MockSnesEnv(clear_at_frame=7)
    tape = RouteTape(tape_path, rom, seed_id="seed_1", boot_frames=3, mode="open")
    env.reset()
    seq = [
        np.zeros(12, dtype=np.uint8),
        np.zeros(12, dtype=np.uint8),
        np.zeros(12, dtype=np.uint8),
    ]
    a_press = np.zeros(12, dtype=np.uint8)
    a_press[SNES_A] = 1
    r_press = np.zeros(12, dtype=np.uint8)
    r_press[SNES_RIGHT] = 1
    idle = np.zeros(12, dtype=np.uint8)
    seq.extend([a_press, r_press, idle, idle, idle])

    for act in seq:
        env.step(act)
        tape.append(act)
    tape.save(env, {"steps": [{"success": True, "hp_after": 20}]})

    report = verify_poweron_tape(
        rom, tape_path, require_clear=True, env_factory=lambda _p: _MockSnesEnv(clear_at_frame=7)
    )
    assert report["ok"] is True
    assert report["state_loads"] == 0
    assert report["ram_writes"] == 0
    assert report["opposing_dpad_frames"] == 0
    assert report["pendants_count"] == 1
    assert report["crystals_count"] == 1
    assert report["ganon_defeated"] is True
    assert report["triforce_reached"] is True
    assert report["credits_reached"] is True
    assert report["clear_verified"] is True
    assert report["checks_count"] >= 1
    assert any(it["item"] == "Lamp" for it in report["items_gained"])

    # Partial tape fails --require-clear
    partial_path = tmp_path / "partial.npz"
    env2 = _MockSnesEnv(clear_at_frame=None)
    tape2 = RouteTape(partial_path, rom, seed_id="seed_1", boot_frames=3, mode="open")
    env2.reset()
    for act in seq[:5]:
        env2.step(act)
        tape2.append(act)
    tape2.save(env2, {"steps": []})

    partial_rep = verify_poweron_tape(
        rom, partial_path, require_clear=False, env_factory=lambda _p: _MockSnesEnv()
    )
    assert partial_rep["clear_verified"] is False
    with pytest.raises(ValueError, match="Power-on clear verification failed"):
        verify_poweron_tape(
            rom, partial_path, require_clear=True, env_factory=lambda _p: _MockSnesEnv()
        )


def test_input_only_32k_sram_get_ram_only_and_sword_ff_sentinel() -> None:
    """0x2A000 get_ram()-only env (32 KiB cart SRAM) slices tail 128 KiB WRAM & ignores 0xFF sword."""
    from alttp_rando.tape import read_env_wram_bytes
    from alttp_rando.verify_poweron import _snapshot_core_items

    buf = bytearray(0x2A000)  # 0x2000 mirror + 0x8000 32K SRAM + 0x20000 WRAM
    # Put misleading garbage in cart SRAM ($700000 -> offset 0x2000..0x9FFF)
    buf[0x2000 + 0x736C] = 0xEC
    # Put true WRAM values in the tail 128 KiB block (offset 0xA000..0x29FFF)
    wram_base = 0xA000
    buf[wram_base + 0xF36C] = 0x18  # 3 hearts max HP
    buf[wram_base + 0xF36D] = 0x18  # 3 hearts current HP
    buf[wram_base + 0xF359] = 0xFF  # swordless sentinel
    buf[wram_base + 0xF34A] = 0x01  # Lamp

    class _Retro32kGetRamOnly:
        def reset(self) -> None:
            pass

        def step(self, action: Any) -> None:
            del action

        def get_ram(self) -> np.ndarray:
            return np.frombuffer(buf, dtype=np.uint8).copy()

    raw_env = _Retro32kGetRamOnly()
    io = InputOnly(raw_env)
    wram = read_env_wram_bytes(io)
    assert len(wram) == 0x20000
    assert wram[0xF36C] == 0x18
    assert wram[0xF36D] == 0x18
    assert io.wram == wram

    items = _snapshot_core_items(wram)
    assert "Sword" not in items
    assert items.get("Lamp") == 1


# ---------------------------------------------------------------------------
# 4. audit.py tests
# ---------------------------------------------------------------------------


def test_audit_steps_and_files(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    steps = [
        {
            "step_index": 1, "step_id": "s1", "kind": "collect_check",
            "target_location": "Link's House", "from_region": "Links House", "to_region": "Links House",
            "edge_key": "LH->LH", "success": True, "frames": 60,
            "hp_before": 24, "hp_after": 24, "checks_gained": ["Link's House"], "items_gained": ["Lamp"],
        },
        {
            "step_index": 2, "step_id": "s2", "kind": "travel",
            "target_location": None, "from_region": "Links House", "to_region": "Kakariko",
            "edge_key": "LH->Kak", "success": True, "frames": 180,
            "hp_before": 24, "hp_after": 12, "predicted_damage": 4,
            "reachable_checks": ["Link's House", "Secret Passage"],
        },
        {
            "step_index": 3, "step_id": "s3", "kind": "collect_check",
            "target_location": "Kakariko Tavern", "from_region": "Kakariko", "to_region": "Kakariko",
            "edge_key": "Kak->Tavern", "success": False, "frames": 120,
            "hp_before": 12, "hp_after": 8, "detail": "stalled",
        },
    ]
    report = audit_steps(steps, low_hp_threshold=16, spoiler_locations={"Secret Passage": "Moon Pearl"})
    assert report.total_steps == 3
    assert report.successful_steps == 2
    assert report.failed_steps == 1
    assert report.steps_below_low_hp == 1
    assert report.total_actual_damage == 12
    assert report.checks_gained == ["Link's House"]
    assert report.items_gained == ["Lamp"]
    assert len(report.passed_checks) == 1
    assert report.passed_checks[0].location == "Secret Passage"
    assert report.passed_checks[0].expected_item == "Moon Pearl"
    assert report.edge_damage[0].edge_key == "LH->Kak"
    assert report.edge_damage[0].max_loss == 12

    # Test audit on progress.json via CLI
    prog = tmp_path / "seed_1_progress.json"
    prog.write_text(json.dumps({"steps": steps}), encoding="utf-8")
    loaded_audit = audit_tape_or_progress(prog)
    assert loaded_audit.total_steps == 3
    assert "ALTTP Rando Audit" in loaded_audit.format_summary()

    rc = audit_cli_main([str(prog), "--json"])
    assert rc == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["checks_gained"] == ["Link's House"]


# ---------------------------------------------------------------------------
# 5. runner.py & __main__.py tests
# ---------------------------------------------------------------------------


def test_runner_record_resume_fork_replay_live_and_spoiler(tmp_path: Path) -> None:
    rom = _make_dummy_rom(tmp_path)
    tape_path = tmp_path / "run.npz"
    prog_path = tmp_path / "run_progress.json"
    graph_path = tmp_path / "world.json"

    def mock_planner(perception: _MockPerception, world: _MockWorld, logic: _MockLogic, stats: Any) -> _MockPlan:
        del logic, stats
        if "Link's House" not in perception.collected_checks and "LH->Check" not in world.banned_edges:
            return _MockPlan(steps=(
                _MockGoalStep("s1", "collect_check", "Link's House", "Links House", "Links House", edge_key="LH->Check"),
            ))
        if "Secret Passage" not in perception.collected_checks and "LH->SP" not in world.banned_edges:
            return _MockPlan(steps=(
                _MockGoalStep("s2", "collect_check", "Secret Passage", "Links House", "Kakariko Village", edge_key="LH->SP"),
            ))
        return _MockPlan(steps=(), reason="all_mock_checks_done")

    def mock_exec(session: _MockSession, step: _MockGoalStep, perception: _MockPerception) -> _MockSkillResult:
        act = np.zeros(12, dtype=np.uint8)
        if step.target_location == "Link's House":
            act[SNES_A] = 1
            session.step(act)
            session.step(act)
            return _MockSkillResult(True, 2, perception.hp, 24, ("Link's House",), ("Lamp",), "ok", "Links House")
        act[SNES_DOWN] = 1
        session.step(act)
        act2 = np.zeros(12, dtype=np.uint8)
        act2[SNES_RIGHT] = 1
        session.step(act2)
        return _MockSkillResult(True, 2, perception.hp, 20, ("Secret Passage",), ("Sword",), "ok", "Kakariko Village")

    common_hooks = dict(
        env_factory=lambda _p: _MockSnesEnv(),
        boot_fn=_mock_boot,
        read_perception_fn=_mock_read_perception,
        logic_factory=_MockLogic,
        world_factory=_MockWorld,
        planner_fn=mock_planner,
        session_factory=_MockSession,
        execute_step_fn=mock_exec,
    )

    # Record 1 step in --live mode
    rep1 = run_seed(
        rom,
        max_steps=1,
        tape_path=tape_path,
        live_mode=True,
        progress_file=prog_path,
        save_graph_path=graph_path,
        **common_hooks,
    )
    assert rep1.steps_executed == 1
    assert rep1.steps_succeeded == 1
    assert rep1.checks_collected == ["Link's House"]
    assert rep1.items_gained == ["Lamp"]
    assert rep1.live_mode is True
    assert rep1.realtime_report is not None
    assert tape_path.is_file()
    assert prog_path.is_file()
    assert graph_path.is_file()

    # Resume to 2 steps (collects Secret Passage)
    rep2 = run_seed(
        rom,
        max_steps=2,
        tape_path=tape_path,
        resume=True,
        live_mode=True,
        stats_paths=[prog_path],
        **common_hooks,
    )
    assert rep2.steps_executed == 2
    assert rep2.checks_collected == ["Link's House", "Secret Passage"]
    assert rep2.boot_frames == 3
    assert rep2.total_frames == 7

    # Replay & verify_poweron on the recorded tape!
    replay_info = replay_tape(rom, tape_path, env_factory=lambda _p: _MockSnesEnv())
    assert replay_info["ok"] is True
    assert replay_info["frames"] == 7

    vrep = verify_poweron_tape(rom, tape_path, env_factory=lambda _p: _MockSnesEnv())
    assert vrep["ok"] is True
    assert vrep["state_loads"] == 0
    assert vrep["ram_writes"] == 0

    # Fork at step 1 and run with --ban-edge blocking Secret Passage
    forked = fork_tape(rom, tape_path, fork_step=1)
    assert len(forked.frames) == 5
    rep_banned = run_seed(
        rom,
        max_steps=3,
        tape_path=forked.path,
        resume=True,
        banned_edges=["LH->SP"],
        **common_hooks,
    )
    assert rep_banned.stopped_reason == "all_mock_checks_done"
    assert rep_banned.steps_executed == 1

    # Spoiler guide mode uses guide.choose_next_goal
    class _FakeGuide:
        def __init__(self, _p: Path) -> None:
            self.called = False

        def choose_next_goal(self, perception: Any, world: Any, logic: Any, stats: Any) -> _MockPlan:
            self.called = True
            return mock_planner(perception, world, logic, stats)

    spoiler_file = tmp_path / "spoiler.json"
    spoiler_file.write_text("{}", encoding="utf-8")
    rep_sp = run_seed(
        rom, max_steps=1, spoiler_path=spoiler_file, spoiler_guide_factory=_FakeGuide, **common_hooks
    )
    assert rep_sp.spoiler_path == str(spoiler_file)
    assert rep_sp.steps_executed == 1

    # Stats pooling from tape + progress json
    pooled = pool_execution_stats([tape_path, prog_path])
    assert pooled is not None


def test_cli_argument_validation(tmp_path: Path) -> None:
    rom = _make_dummy_rom(tmp_path)
    parser = cli_main.build_parser()
    parsed = parser.parse_args([
        "--rom", str(rom), "--steps", "5", "--live", "--pace-60hz",
        "--ban-edge", "A->B", "--ban-edge", "C->D", "--json",
    ])
    assert parsed.live is True
    assert parsed.pace_60hz is True
    assert parsed.ban_edge == ["A->B", "C->D"]

    with pytest.raises(SystemExit):
        cli_main.main(["--rom", str(rom), "--state", "foo.state", "--live"])
    with pytest.raises(SystemExit):
        cli_main.main(["--rom", str(rom), "--fork-step", "2"])
    with pytest.raises(SystemExit):
        cli_main.main(["--rom", str(rom), "--repro-step", "1"])


# ---------------------------------------------------------------------------
# 6. bench.py tests
# ---------------------------------------------------------------------------


def test_bench_discovery_aggregation_and_compare(tmp_path: Path) -> None:
    assert parse_seed_spec("1,3-5,3") == [1, 3, 4, 5]
    with pytest.raises(ValueError):
        parse_seed_spec("5-2")

    # Build a tiny manifest
    roms = []
    manifest_entries = []
    for idx in (1, 2, 3):
        sdir = tmp_path / f"seed_{idx}"
        sdir.mkdir()
        rom = sdir / f"alttpr_open_seed{idx}.sfc"
        rom.write_bytes(f"ROM_{idx}".encode())
        (sdir / "spoiler.json").write_text("{}", encoding="utf-8")
        roms.append(rom)
        manifest_entries.append({
            "idx": idx,
            "seed_id": f"seed_{idx}",
            "seed_hash": f"HASH{idx}",
            "mode": "open",
            "rom_path": str(rom),
            "spoiler_path": str(sdir / "spoiler.json"),
        })
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(manifest_entries), encoding="utf-8")

    targets = discover_bench_seeds(manifest_path=manifest, seed_spec="1,3")
    assert [t.seed_id for t in targets] == ["seed_1", "seed_3"]

    def fake_runner(target: BenchSeedTarget, **kw: Any) -> SeedBenchResult:
        del kw
        n_chk = 3 if target.idx == 1 else 2
        return SeedBenchResult(
            seed_id=target.seed_id, idx=target.idx, rom_path=str(target.rom_path), mode="open",
            status="ok", outcome_class="completed_horizon", steps_requested=5, steps_executed=5,
            steps_succeeded=4, steps_failed=1, pass_rate=0.8, checks_count=n_chk,
            checks_collected=[f"chk_{i}" for i in range(n_chk)], items_count=2, items_gained=["Lamp", "Sword"],
            regions_visited_count=2, pendants_count=0, crystals_count=0, ganon_defeated=False,
            boot_frames=654, total_frames=1200, wall_s=1.2, stopped_reason="max_steps_reached",
            live_mode=True, live_compliant=True, verify_poweron={"ok": True, "clear_verified": False},
            top_failure_reasons=[("stalled", 1)],
        )

    report = run_benchmark(targets, steps=5, parallel=2, live_mode=True, verify_poweron=True, runner_fn=fake_runner)
    assert report.totals["seeds_total"] == 2
    assert report.totals["seeds_ok"] == 2
    assert report.totals["total_checks"] == 5
    assert report.totals["verified_poweron_count"] == 2
    assert report.totals["live_compliant_count"] == 2
    assert "ALTTP Rando Benchmark" in format_report(report)

    # Baseline comparison
    base = report.to_dict()
    base["totals"]["total_checks"] = 3
    base["seeds"][0]["checks_count"] = 1
    diff_txt = compare_reports(report, base)
    assert "checks: +2" in diff_txt
    assert "seed_1: checks +2" in diff_txt

    assert classify_seed_outcome({"status": "timeout"}) == "hard_timeout"
    assert classify_seed_outcome({"status": "ok", "stopped_reason": "victory"}) == "victory"
    assert aggregate_totals([])["seeds_total"] == 0


def test_bench_subprocess_timeout_recovers_progress(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rom = _make_dummy_rom(tmp_path)
    target = BenchSeedTarget(idx=1, seed_id="seed_1", rom_path=rom)

    class _FakeTimeoutPopen:
        pid = 999999

        def __init__(self, cmd: list[str], **kwargs: Any) -> None:
            del kwargs
            # Write partial progress file before timing out
            p_idx = cmd.index("--progress-file") + 1
            Path(cmd[p_idx]).write_text(
                json.dumps({
                    "steps_executed": 2,
                    "steps_succeeded": 2,
                    "steps_failed": 0,
                    "checks_collected": ["Link's House"],
                    "items_gained": ["Lamp"],
                    "total_frames": 900,
                    "steps": [{"success": True}, {"success": True}],
                }),
                encoding="utf-8",
            )

        def communicate(self, timeout: float | None = None) -> tuple[str, str]:
            if timeout == 0.1:
                raise subprocess.TimeoutExpired(cmd="fake", timeout=timeout)
            return "", ""

        def kill(self) -> None:
            pass

    monkeypatch.setattr(subprocess, "Popen", _FakeTimeoutPopen)
    res = run_seed_subprocess(target, steps=5, timeout=0.1, python_executable=sys.executable)
    assert res.status == "timeout"
    assert res.outcome_class == "hard_timeout"
    assert res.partial_progress_recovered is True
    assert res.checks_count == 1
    assert res.steps_executed == 2


@pytest.mark.rom
def test_real_seed1_live_record_verify_poweron_and_audit(tmp_path: Path) -> None:
    rom = Path(__file__).resolve().parents[3] / "roms" / "alttp_rando" / "seed_1" / "alttpr_open_seed1.sfc"
    if not rom.is_file():
        pytest.skip(f"Patched corpus ROM not present: {rom}")

    tape_path = tmp_path / "seed_1_live.npz"
    prog_path = tmp_path / "seed_1_progress.json"

    rep = run_seed(
        rom,
        max_steps=2,
        tape_path=tape_path,
        progress_file=prog_path,
        live_mode=True,
    )
    assert rep.steps_executed == 2
    assert rep.steps_succeeded == 2
    assert "Link's House" in rep.checks_collected
    assert rep.boot_frames > 0
    assert tape_path.is_file()
    assert prog_path.is_file()

    # Verify in an isolated subprocess (fresh snes9x power-on, zero shared state).
    proc = subprocess.run(
        [sys.executable, "-m", "alttp_rando.verify_poweron", str(rom), str(tape_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    vrep = json.loads(proc.stdout)
    assert vrep["ok"] is True
    assert vrep["state_loads"] == 0
    assert vrep["ram_writes"] == 0
    assert vrep["opposing_dpad_frames"] == 0
    assert vrep["checks_count"] >= 1
    assert "Link's House" in vrep["collected_checks"]

    audit = audit_tape_or_progress(tape_path)
    assert audit.total_steps == 2
    assert audit.successful_steps == 2
    assert "Link's House" in audit.checks_gained
    assert len(audit.passed_checks) == 0

