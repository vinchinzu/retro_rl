"""Tests for game-agnostic search helpers in retro_harness.search."""

from __future__ import annotations

import pickle
import struct
import time
from typing import Any

import numpy as np
import pytest

from retro_harness.fastcore.pool import rollout_jobs, shutdown_pools
from retro_harness.search import (
    LibretroFastFactory,
    NesFastFactory,
    _beam_tasks,
    _step_cycle_fast,
    action_to_chord,
    beam_search,
    chord,
    chord_cycle,
    expand_chords,
    policy_beam_search,
    race_params,
)


# ---------------------------------------------------------------------------
# Deterministic picklable mock emulator for end-to-end pool search tests
# ---------------------------------------------------------------------------

class _MockData:
    def update_ram(self) -> None:
        pass


class _MockEmulator:
    """1D platformer mock: WRAM holds [x:u16, y:u16, frames:u16, dead:u8, step_mask_calls:u8]."""

    def __init__(self, *, use_step_mask: bool = True, hazard_x: int = -1, step_delay_s: float = 0.0) -> None:
        self._buf = bytearray(16)
        self._mask = 0
        self._hazard_x = int(hazard_x)
        self._step_delay_s = float(step_delay_s)
        self.step_mask_calls = 0
        self.legacy_step_calls = 0
        if not use_step_mask:
            # Remove step_mask attribute on this instance's class view via subclass below.
            pass

    def _sync_ram(self, x: int, y: int, frames: int, dead: int) -> None:
        struct.pack_into("<HHHBB", self._buf, 0, x & 0xFFFF, y & 0xFFFF, frames & 0xFFFF, dead & 0xFF, self.step_mask_calls & 0xFF)

    def _unpack(self) -> tuple[int, int, int, int]:
        x, y, frames, dead = struct.unpack_from("<HHHB", self._buf, 0)
        return x, y, frames, dead

    def set_state(self, blob: bytes) -> bool:
        self._buf[:] = blob[:16]
        return True

    def get_state(self) -> bytes:
        return bytes(self._buf)

    def set_button_mask(self, row: np.ndarray, player: int = 0) -> None:
        bits = 0
        for i, v in enumerate(row):
            if int(v):
                bits |= 1 << i
        self._mask = bits

    def _advance(self, bits: int) -> None:
        if self._step_delay_s > 0.0:
            time.sleep(self._step_delay_s)
        x, y, frames, dead = self._unpack()
        if dead:
            self._sync_ram(x, y, frames + 1, dead)
            return
        # SNES bits: B=0, LEFT=6, RIGHT=7, A=8 (jump)
        right = bool(bits & (1 << 7))
        left = bool(bits & (1 << 6))
        run = bool(bits & (1 << 0))
        jump = bool(bits & (1 << 8))
        dx = (2 if run else 1) if right else (-1 if left else 0)
        x = max(0, x + dx)
        y = 10 if jump else 0
        if self._hazard_x >= 0 and abs(x - self._hazard_x) <= 2 and y == 0:
            dead = 1
        self._sync_ram(x, y, frames + 1, dead)

    def step(self) -> None:
        self.legacy_step_calls += 1
        self._advance(self._mask)

    def step_mask(self, bits: int) -> None:
        self.step_mask_calls += 1
        self._advance(int(bits))


class _LegacyOnlyEmulator(_MockEmulator):
    step_mask = None  # type: ignore[assignment]


class _MockSearchEnv:
    def __init__(self, *, use_step_mask: bool = True, hazard_x: int = -1, step_delay_s: float = 0.0) -> None:
        cls = _MockEmulator if use_step_mask else _LegacyOnlyEmulator
        self.em = cls(use_step_mask=use_step_mask, hazard_x=hazard_x, step_delay_s=step_delay_s)
        self.wram = memoryview(self.em._buf)
        self.data = _MockData()
        self.num_buttons = 12

    def reset(self) -> tuple[None, dict[str, Any]]:
        self.em._buf[:] = bytes(16)
        return None, {}

    def get_ram(self) -> np.ndarray:
        return np.frombuffer(self.em._buf, dtype=np.uint8).copy()

    def close(self) -> None:
        pass


class _MockFactory:
    def __init__(self, *, hazard_x: int = -1, step_delay_s: float = 0.0, tag: str = "default") -> None:
        self.hazard_x = hazard_x
        self.step_delay_s = step_delay_s
        self.tag = tag

    def pool_key(self) -> tuple[Any, ...]:
        return ("mock_search", self.hazard_x, self.step_delay_s, self.tag)

    def __call__(self) -> _MockSearchEnv:
        return _MockSearchEnv(use_step_mask=True, hazard_x=self.hazard_x, step_delay_s=self.step_delay_s)


def _eval_reach_x(ram: bytes, frame: int, goal_x: int) -> tuple[float, Any, bool, bool]:
    x, y, _f, dead = struct.unpack_from("<HHHB", ram, 0)
    return float(x), (x // 4, y // 5), x >= goal_x, bool(dead)


def _eval_constant_score(ram: bytes, frame: int, _ctx: Any) -> tuple[float, Any, bool, bool]:
    return 1.0, None, False, False


def _naive_run_right_policy(ram: bytes | memoryview, frame: int, _ctx: Any) -> str:
    # Always runs right on the ground — dies on hazard unless overridden with jump!
    return "R+B"


def _rollout_param_speed(env: _MockSearchEnv, param: dict[str, Any]) -> dict[str, Any]:
    chord_text = param["chord"]
    target_x = param["target_x"]
    cyc = chord_cycle(chord_text, system="snes")
    for f in range(1, 40):
        _step_cycle_fast(env, cyc, 1, offset=f - 1)
        x, _y, _fr, dead = struct.unpack_from("<HHHB", env.em._buf, 0)
        if dead:
            return {"passed": False, "score": float(x), "frames": f}
        if x >= target_x:
            return {"passed": True, "score": float(param.get("bonus", 10.0)), "frames": f}
    x = struct.unpack_from("<H", env.em._buf, 0)[0]
    return {"passed": False, "score": float(x), "frames": 40}


@pytest.fixture(autouse=True, scope="module")
def _cleanup_pools():
    yield
    shutdown_pools()


# ---------------------------------------------------------------------------
# Existing tests (preserved verbatim)
# ---------------------------------------------------------------------------

def test_chord_snes_and_nes() -> None:
    snes = chord("R+B+A+l", system="snes")
    assert snes.shape == (12,)
    assert snes.dtype == np.int8
    assert snes[0] == 1  # B
    assert snes[7] == 1  # RIGHT
    assert snes[8] == 1  # A
    assert snes[10] == 1  # L
    assert int(snes.sum()) == 4

    nes = chord("R+A+B", system="nes")
    assert nes.shape == (9,)
    assert nes[0] == 1  # B
    assert nes[7] == 1  # RIGHT
    assert nes[8] == 1  # A
    assert int(nes.sum()) == 3

    idle = chord("-", system="nes")
    assert int(idle.sum()) == 0


def test_chord_cycle_and_expand() -> None:
    cyc = chord_cycle("R+A/R/-", system="nes")
    assert cyc.shape == (3, 9)
    assert cyc[0, 7] == 1 and cyc[0, 8] == 1
    assert cyc[1, 7] == 1 and cyc[1, 8] == 0
    assert int(cyc[2].sum()) == 0

    exp = expand_chords(["R", "R+A/R"], chunk=4, system="nes")
    assert exp.shape == (8, 9)
    assert int(exp[:4, 7].sum()) == 4
    assert int(exp[4:, 8].sum()) == 2


# ---------------------------------------------------------------------------
# New tests for upgraded retro_harness.search features
# ---------------------------------------------------------------------------

def test_action_to_chord_round_trip() -> None:
    for text in ("-", "R", "R+B+A+l", "L+Y+X+r+SE+ST"):
        row = chord(text, system="snes")
        rt = action_to_chord(row, system="snes")
        assert np.array_equal(chord(rt, system="snes"), row)
    for text in ("-", "R+A+B", "U+ST"):
        row = chord(text, system="nes")
        rt = action_to_chord(row, system="nes")
        assert np.array_equal(chord(rt, system="nes"), row)


def test_step_cycle_fast_prefers_step_mask_and_falls_back() -> None:
    fast_env = _MockSearchEnv(use_step_mask=True)
    cyc = chord_cycle("R+B/R", system="snes")
    _step_cycle_fast(fast_env, cyc, 6)
    assert fast_env.em.step_mask_calls == 6
    assert fast_env.em.legacy_step_calls == 0
    x_fast = struct.unpack_from("<H", fast_env.em._buf, 0)[0]
    assert x_fast == 9  # 3 * 2 + 3 * 1

    legacy_env = _MockSearchEnv(use_step_mask=False)
    _step_cycle_fast(legacy_env, cyc, 6)
    assert legacy_env.em.legacy_step_calls == 6
    x_legacy = struct.unpack_from("<H", legacy_env.em._buf, 0)[0]
    assert x_legacy == x_fast

    # Also accepts integer masks directly on both fast and legacy envs.
    legacy_env2 = _MockSearchEnv(use_step_mask=False)
    _step_cycle_fast(legacy_env2, [(1 << 7) | (1 << 0), (1 << 7)], 6)
    assert struct.unpack_from("<H", legacy_env2.em._buf, 0)[0] == x_fast


def test_beam_search_goal_and_budget_caps() -> None:
    start = bytes(16)
    factory = _MockFactory(tag="beam_caps")

    # 1) Goal hit
    res = beam_search(
        start,
        factory,
        _eval_reach_x,
        ("-", "R", "R+B"),
        chunk=4,
        width=4,
        max_steps=10,
        jobs=2,
        user_ctx=20,
    )
    assert res.found is True
    assert res.stop_reason == "goal"
    assert res.total_frames_simulated > 0
    assert res.actions.shape == (res.frames, 12)
    assert res.final_state is not None
    assert struct.unpack_from("<H", res.final_state, 0)[0] >= 20

    # 2) Frame budget abort
    res_frames = beam_search(
        start,
        factory,
        _eval_reach_x,
        ("-", "R"),
        chunk=4,
        width=4,
        max_steps=50,
        jobs=2,
        user_ctx=9999,
        max_total_frames=20,
    )
    assert res_frames.found is False
    assert res_frames.stop_reason == "frame_budget"
    assert res_frames.total_frames_simulated >= 20
    assert res_frames.steps_run < 50

    # 3) Stall steps abort
    res_stall = beam_search(
        start,
        factory,
        _eval_constant_score,
        ("-", "R"),
        chunk=4,
        width=2,
        max_steps=50,
        jobs=2,
        stall_steps=2,
    )
    assert res_stall.found is False
    assert res_stall.stop_reason == "stalled"
    assert res_stall.steps_run <= 4

    # 4) Wall-clock budget abort
    slow_factory = _MockFactory(step_delay_s=0.01, tag="slow_wall")
    res_wall = beam_search(
        start,
        slow_factory,
        _eval_constant_score,
        ("-", "R"),
        chunk=4,
        width=2,
        max_steps=50,
        jobs=1,
        max_wall_s=0.05,
    )
    assert res_wall.found is False
    assert res_wall.stop_reason == "wall_budget"
    assert res_wall.steps_run < 50


def test_policy_beam_search_surgical_override_and_clean_replay() -> None:
    start = bytes(16)
    factory = _MockFactory(hazard_x=16, tag="policy_beam")

    res = policy_beam_search(
        start,
        factory,
        _naive_run_right_policy,
        _eval_reach_x,
        override_chords=("R+B+A", "-"),
        chunk=4,
        width=4,
        max_steps=12,
        jobs=2,
        user_ctx=28,
        early_check_every=1,
    )
    assert res.found is True
    assert res.stop_reason == "goal"
    assert "<policy>" in res.chords
    assert "R+B+A" in res.chords
    assert res.actions.dtype == np.int8
    assert res.actions.shape == (res.frames, 12)
    assert res.total_frames_simulated > 0

    # Clean replay from start_state with pure action tape reproduces exact final state!
    verify_env = factory()
    verify_env.em.set_state(start)
    for row in res.actions:
        _step_cycle_fast(verify_env, [row], 1)
    x, _y, _f, dead = struct.unpack_from("<HHHB", verify_env.em._buf, 0)
    assert dead == 0
    assert x >= 28


def test_race_params_picks_highest_score_and_fastest_passing() -> None:
    start = bytes(16)
    factory = _MockFactory(hazard_x=12, tag="race_params")
    grid = [
        {"chord": "R", "target_x": 20, "bonus": 50.0},          # dies on hazard
        {"chord": "R+A", "target_x": 20, "bonus": 10.0},        # passes slow (20 frames)
        {"chord": "R+B+A", "target_x": 20, "bonus": 10.0},      # passes fast (10 frames), same score
    ]
    best_param, best_res, all_results = race_params(start, factory, _rollout_param_speed, grid, jobs=2)
    assert len(all_results) == 3
    assert best_param is not None
    assert best_param["chord"] == "R+B+A"
    assert best_res["passed"] is True
    assert best_res["frames"] == 10


def test_libretro_and_nes_fast_factories_picklable(tmp_path) -> None:
    rom = tmp_path / "dummy.nes"
    rom.write_bytes(b"NES\x1a" + b"\x00" * 16)

    lf = LibretroFastFactory("bsnes", rom, options={"bsnes_entropy": "None"})
    lf2 = pickle.loads(pickle.dumps(lf))
    assert lf2.pool_key() == lf.pool_key()

    nf = NesFastFactory(rom_path=rom)
    assert pickle.loads(pickle.dumps(nf)).pool_key() == nf.pool_key()

    # By game: the ROM linked into its integration.
    link = tmp_path / "custom_integrations" / "Dummy-Nes" / "rom.nes"
    link.parent.mkdir(parents=True)
    link.symlink_to(rom)
    assert NesFastFactory("Dummy-Nes", game_dir=tmp_path).pool_key() == nf.pool_key()
    with pytest.raises(FileNotFoundError, match="setup_rom"):
        NesFastFactory("Missing-Nes", game_dir=tmp_path)()
    with pytest.raises(ValueError):
        NesFastFactory("Dummy-Nes")


def test_beam_tasks_cover_every_branch_once_in_order() -> None:
    for parents, branches, tasks in ((12, 9, 28), (1, 9, 28), (12, 9, 4), (3, 5, 1), (7, 3, 7)):
        runs = _beam_tasks(parents, branches, tasks)
        assert len(runs) == min(tasks, parents * branches)
        pairs = [(p, b) for spans in runs for p, first, stop in spans for b in range(first, stop)]
        assert pairs == [(p, b) for p in range(parents) for b in range(branches)]
        sizes = [sum(stop - first for _, first, stop in spans) for spans in runs]
        assert max(sizes) - min(sizes) <= 1


def test_beam_search_result_does_not_depend_on_worker_count() -> None:
    results = [
        beam_search(
            bytes(16), _MockFactory(hazard_x=30), _eval_reach_x, ("-", "R", "R+B", "R+B+A"),
            chunk=4, width=5, max_steps=40, jobs=jobs, user_ctx=60,
        )
        for jobs in (1, 3)
    ]
    assert results[0].found
    assert results[0].chords == results[1].chords
    assert np.array_equal(results[0].actions, results[1].actions)
    assert results[0].total_frames_simulated == results[1].total_frames_simulated


def test_rollout_jobs_default_and_cap(monkeypatch) -> None:
    monkeypatch.setattr("retro_harness.fastcore.pool.os.cpu_count", lambda: 32)
    monkeypatch.delenv("RETRO_MAX_JOBS", raising=False)
    assert rollout_jobs() == 28
    assert rollout_jobs(6) == 6
    monkeypatch.setenv("RETRO_MAX_JOBS", "8")
    assert rollout_jobs() == 8
    assert rollout_jobs(6) == 6
    assert rollout_jobs(20) == 8


def _dedup_xy_fn(ram: bytes | memoryview, frame: int, _ctx: Any) -> tuple[int, int]:
    x, y = struct.unpack_from("<HH", ram, 0)
    return (x, y)


def test_visited_table_shared_memory_round_trip() -> None:
    from retro_harness.fastcore.pool import VisitedTable

    writer = VisitedTable.create(128)
    try:
        reader = VisitedTable(writer.path, writer.capacity, create=False)
        try:
            assert not reader.contains(0x123456789ABCDEF)
            assert writer.add(0x123456789ABCDEF) is True
            assert writer.add(0x123456789ABCDEF) is False
            assert reader.contains(0x123456789ABCDEF) is True
            assert reader.contains(0x9999) is False
        finally:
            reader.close()
    finally:
        writer.close()


def test_beam_search_dedup_addrs_prunes_revisits_and_is_worker_invariant() -> None:
    # Bytes 0..3 hold (x:u16, y:u16); bytes 4..5 hold frame counter.
    # Hashing only (0, 1, 2, 3) deduplicates states at the same (x, y) across depths!
    start = bytes(16)
    chords = ("-", "L", "R", "R+B", "R+A")
    r1 = beam_search(
        start, _MockFactory(hazard_x=24, tag="dedup_addrs"), _eval_reach_x, chords,
        chunk=4, width=6, max_steps=16, jobs=1, user_ctx=40,
        dedup_addrs=(0, 1, 2, 3),
    )
    r3 = beam_search(
        start, _MockFactory(hazard_x=24, tag="dedup_addrs"), _eval_reach_x, chords,
        chunk=4, width=6, max_steps=16, jobs=3, user_ctx=40,
        dedup_addrs=(0, 1, 2, 3),
    )
    assert r1.found and r3.found
    assert r1.states_deduped > 0 and r3.states_deduped > 0
    assert r1.saves_skipped > 0
    assert r1.chords == r3.chords
    assert np.array_equal(r1.actions, r3.actions)
    assert r1.total_frames_simulated == r3.total_frames_simulated


def test_beam_search_dedup_fn_and_full_ram_worker_invariant() -> None:
    start = bytes(16)
    chords = ("-", "L", "R", "R+B")
    rf1 = beam_search(
        start, _MockFactory(tag="dedup_fn"), _eval_reach_x, chords,
        chunk=4, width=5, max_steps=10, jobs=1, user_ctx=30,
        dedup_fn=_dedup_xy_fn,
    )
    rf3 = beam_search(
        start, _MockFactory(tag="dedup_fn"), _eval_reach_x, chords,
        chunk=4, width=5, max_steps=10, jobs=3, user_ctx=30,
        dedup_fn=_dedup_xy_fn,
    )
    assert rf1.found and rf3.found
    assert rf1.states_deduped > 0 and rf3.states_deduped > 0
    assert rf1.chords == rf3.chords
    assert np.array_equal(rf1.actions, rf3.actions)
    assert rf1.total_frames_simulated == rf3.total_frames_simulated

    rr1 = beam_search(
        start, _MockFactory(tag="dedup_ram"), _eval_reach_x, chords,
        chunk=4, width=5, max_steps=8, jobs=1, user_ctx=30,
        dedup=True,
    )
    rr3 = beam_search(
        start, _MockFactory(tag="dedup_ram"), _eval_reach_x, chords,
        chunk=4, width=5, max_steps=8, jobs=3, user_ctx=30,
        dedup=True,
    )
    assert rr1.found and rr3.found
    assert rr1.chords == rr3.chords
    assert np.array_equal(rr1.actions, rr3.actions)
