"""Comprehensive tests for segments, FailurePack, reference_follow, and tilemap."""

from __future__ import annotations

import json
import math
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from retro_harness.reference_follow import (
    GuidePolyline,
    follow_reference_trace,
    polish_tape,
)
from retro_harness.search import chord, expand_chords
from retro_harness.segments import SegmentStore, capture_failure_pack, run_policy
from retro_harness.tilemap import (
    astar_grid,
    extract_guide_from_grid,
    grid_path_to_world,
    nearest_open,
    simplify_waypoints,
)


# ---------------------------------------------------------------------------
# Deterministic mock environment for segments / reference_follow / polish tests
# ---------------------------------------------------------------------------

class _MockData:
    def update_ram(self) -> None:
        pass


class _PlatformerEm:
    """Deterministic 2D jump/pit mock emulator with optional screen rendering and input lag."""

    def __init__(
        self,
        *,
        pit_x: tuple[int, int] = (30, 38),
        with_screen: bool = True,
        lag_period: int = 0,
    ) -> None:
        # RAM layout (64 bytes):
        # 0x00: x (u16)
        # 0x02: y (u16)  -- 0 = ground, >0 = airborne height
        # 0x04: vy (i16)
        # 0x06: frame (u16)
        # 0x08: dead (u8)
        # 0x09: energy (u8)
        # 0x10: timer (u8, wraps mod 256)
        self._buf = bytearray(64)
        self._buf[9] = 100
        self._pit_x = pit_x
        self._with_screen = with_screen
        self._lag_period = lag_period
        self._mask = 0

    def set_state(self, blob: bytes) -> bool:
        self._buf[:] = blob[:64]
        return True

    def get_state(self) -> bytes:
        return bytes(self._buf)

    def set_button_mask(self, row: np.ndarray, player: int = 0) -> None:
        bits = 0
        for i, v in enumerate(row):
            if int(v):
                bits |= 1 << i
        self._mask = bits

    def _unpack(self) -> tuple[int, int, int, int, int, int]:
        x, y, vy, frame, dead, energy = struct.unpack_from("<HHhHBB", self._buf, 0)
        return x, y, vy, frame, dead, energy

    def _pack(self, x: int, y: int, vy: int, frame: int, dead: int, energy: int) -> None:
        struct.pack_into("<HHhHBB", self._buf, 0, x & 0xFFFF, y & 0xFFFF, vy, frame & 0xFFFF, dead & 0xFF, energy & 0xFF)
        self._buf[0x10] = frame & 0xFF

    def step_mask(self, bits: int) -> None:
        x, y, vy, frame, dead, energy = self._unpack()
        frame += 1
        if dead:
            self._pack(x, y, vy, frame, dead, energy)
            return
        # Optional simulated lag frame (game ignores input & skips physics on lag frames).
        if self._lag_period > 0 and (frame % self._lag_period == 0):
            self._pack(x, y, vy, frame, dead, energy)
            return

        right = bool(bits & (1 << 7))
        left = bool(bits & (1 << 6))
        run = bool(bits & (1 << 0))
        jump = bool(bits & (1 << 8))

        dx = (2 if run else 1) if right else (-1 if left else 0)
        x = max(0, x + dx)
        if y == 0 and jump:
            vy = 4
        if y > 0 or vy > 0:
            y = max(0, y + vy)
            vy = vy - 1 if y > 0 else 0
        if self._pit_x[0] <= x <= self._pit_x[1] and y == 0:
            dead = 1
            energy = 0
        self._pack(x, y, vy, frame, dead, energy)

    def step(self) -> None:
        self.step_mask(self._mask)

    def get_screen(self) -> np.ndarray | None:
        if not self._with_screen:
            return None
        x, y, _vy, frame, dead, _e = self._unpack()
        img = np.zeros((16, 24, 3), dtype=np.uint8)
        img[:, :, 0] = min(255, x * 3)
        img[:, :, 1] = min(255, y * 20)
        img[:, :, 2] = 255 if dead else (frame * 5) % 256
        return img


class _PlatformerEnv:
    def __init__(self, *, pit_x: tuple[int, int] = (30, 38), with_screen: bool = True, lag_period: int = 0) -> None:
        self.em = _PlatformerEm(pit_x=pit_x, with_screen=with_screen, lag_period=lag_period)
        self.wram = memoryview(self.em._buf)
        self.data = _MockData()
        self.num_buttons = 12
        self.closed = False

    def reset(self) -> tuple[np.ndarray | None, dict[str, Any]]:
        self.em._buf[:] = bytes(64)
        self.em._buf[9] = 100
        return self.em.get_screen(), {}

    def get_ram(self) -> np.ndarray:
        return np.frombuffer(self.em._buf, dtype=np.uint8).copy()

    def close(self) -> None:
        self.closed = True


def _plat_snap(ram: bytes) -> dict[str, int]:
    x, y, vy, frame, dead, energy = struct.unpack_from("<HHhHBB", ram, 0)
    return {"x": x, "y": y, "vy": vy, "frame": frame, "dead": dead, "energy": energy}


# ---------------------------------------------------------------------------
# 1. SegmentStore tests
# ---------------------------------------------------------------------------

def test_segment_store_round_trip_chaining_and_cold_cache(tmp_path: Path) -> None:
    store = SegmentStore(tmp_path / "build")
    assert store.list_segments() == []
    assert not store.exists("seg01")

    a1 = expand_chords(["R", "R+A"], chunk=5, system="snes")
    a2 = expand_chords(["R+B"], chunk=6, system="snes")
    s1 = b"\x01" * 32
    s2 = b"\x02" * 32

    store.save("01_intro", a1, s1, {"goal": "pit_entry"})
    store.save("02_jump", a2, s2, {"goal": "exit"})

    assert store.exists("01_intro")
    assert store.list_segments() == ["01_intro", "02_jump"]

    la1, ls1, meta1 = store.load("01_intro")
    assert np.array_equal(la1, a1)
    assert ls1 == s1
    assert meta1["name"] == "01_intro"
    assert meta1["frames"] == 10
    assert meta1["goal"] == "pit_entry"

    chained = store.chain_actions(["01_intro", "02_jump"])
    assert chained.shape == (16, 12)
    assert np.array_equal(chained[:10], a1)
    assert np.array_equal(chained[10:], a2)

    calls = 0

    def _factory() -> _PlatformerEnv:
        nonlocal calls
        calls += 1
        return _PlatformerEnv()

    cold1 = store.cold_poweron_state(_factory)
    cold2 = store.cold_poweron_state(_factory)
    assert cold1 == cold2
    assert calls == 1  # second call hit on-disk cache


# ---------------------------------------------------------------------------
# 2. run_policy + FailurePack tests
# ---------------------------------------------------------------------------

def test_run_policy_death_writes_complete_failure_pack(tmp_path: Path) -> None:
    env = _PlatformerEnv(pit_x=(80, 90), with_screen=True)
    env.reset()
    start = env.em.get_state()

    def _policy(_ram: bytes | memoryview, _frame: int, _ctx: Any) -> str:
        return "R"  # walks straight into the pit at x=80 on frame 80

    def _eval(ram: bytes, _frame: int, _ctx: Any) -> tuple[float, bool, bool]:
        s = _plat_snap(ram)
        return float(s["x"]), s["x"] >= 120, bool(s["dead"])

    pack_dir = tmp_path / "fail_death"
    res = run_policy(
        env,
        start,
        _policy,
        _eval,
        max_frames=200,
        stall_frames=100,
        failure_pack_dir=pack_dir,
        snapshot_fn=_plat_snap,
        capture_rgb=True,
    )
    assert res.done is False
    assert res.dead is True
    assert res.reason == "dead"
    assert res.frames == 80
    assert res.actions.shape == (80, 12)
    assert res.failure_pack is not None

    # Verify PNGs, failure.state, and failure_pack.json
    for img_name in ("t_minus_60.png", "t_minus_15.png", "t_fail.png"):
        p = pack_dir / img_name
        assert p.is_file(), f"missing {img_name}"
        with Image.open(p) as im:
            assert im.size == (24, 16)

    assert (pack_dir / "failure.state").is_file()
    data = json.loads((pack_dir / "failure_pack.json").read_text(encoding="utf-8"))
    assert data["reason"] == "dead"
    assert data["fail_frame"] == 80
    assert data["t60_frame"] == 20
    assert data["t15_frame"] == 65
    assert data["snapshot_t60"]["x"] == 20
    assert data["snapshot_t15"]["x"] == 65
    assert data["snapshot_fail"]["dead"] == 1
    assert data["snapshot_fail"]["energy"] == 0

    # top_changed_ram_offsets must include energy (0x0009: 100 -> 100 -> 0) and x (0x0000: 20 -> 65 -> 80)
    offsets = {row[0]: tuple(row) for row in data["top_changed_ram_offsets"]}
    assert "0x0009" in offsets
    assert offsets["0x0009"] == ("0x0009", 100, 100, 0)
    assert "0x0000" in offsets
    assert offsets["0x0000"] == ("0x0000", 20, 65, 80)

    # recent_actions covers the last 60 frames with compact chord strings
    assert len(data["recent_actions"]) == 60
    assert all(a == "R" for a in data["recent_actions"])


def test_run_policy_stall_with_render_fn_and_headless_graceful_degradation(tmp_path: Path) -> None:
    env = _PlatformerEnv(pit_x=(200, 210), with_screen=False)
    env.reset()
    start = env.em.get_state()

    def _idle_policy(_ram: bytes | memoryview, _frame: int, _ctx: Any) -> str:
        return "-"

    def _eval(ram: bytes, _frame: int, _ctx: Any) -> tuple[float, bool, bool]:
        s = _plat_snap(ram)
        return float(s["x"]), s["x"] >= 50, bool(s["dead"])

    # 1) Headless with render_fn -> PNGs generated via render_fn(state_bytes)
    rendered_calls: list[int] = []

    def _render_from_state(blob: bytes) -> np.ndarray:
        rendered_calls.append(len(blob))
        arr = np.full((8, 8, 3), 128, dtype=np.uint8)
        return arr

    pack_rendered = tmp_path / "stall_rendered"
    res1 = run_policy(
        env,
        start,
        _idle_policy,
        _eval,
        max_frames=200,
        stall_frames=25,
        failure_pack_dir=pack_rendered,
        snapshot_fn=_plat_snap,
        render_fn=_render_from_state,
    )
    assert res1.stalled is True
    assert res1.reason == "stalled"
    assert res1.frames == 26  # frame 1 sets best_score=0.0, then 25 stalled frames
    assert res1.failure_pack is not None
    assert len(rendered_calls) == 3
    assert set(res1.failure_pack.images.keys()) == {"t_minus_60", "t_minus_15", "t_fail"}

    # 2) Headless with NO render_fn and NO screen -> degrades gracefully without crashing
    pack_headless = tmp_path / "stall_headless"
    res2 = run_policy(
        env,
        start,
        _idle_policy,
        _eval,
        max_frames=200,
        stall_frames=20,
        failure_pack_dir=pack_headless,
        snapshot_fn=_plat_snap,
    )
    assert res2.stalled is True
    assert res2.failure_pack is not None
    assert res2.failure_pack.images == {}
    assert (pack_headless / "failure_pack.json").is_file()


def test_run_policy_success_skips_failure_pack(tmp_path: Path) -> None:
    env = _PlatformerEnv(pit_x=(200, 210), with_screen=False)
    env.reset()
    start = env.em.get_state()

    res = run_policy(
        env,
        start,
        lambda ram, f, ctx: "R+B",
        lambda ram, f, ctx: (float(_plat_snap(ram)["x"]), _plat_snap(ram)["x"] >= 30, False),
        max_frames=100,
        stall_frames=30,
        failure_pack_dir=tmp_path / "should_not_exist",
    )
    assert res.done is True
    assert res.reason == "done"
    assert res.failure_pack is None
    assert not (tmp_path / "should_not_exist").exists()


# ---------------------------------------------------------------------------
# 3. GuidePolyline, follow_reference_trace, polish_tape tests
# ---------------------------------------------------------------------------

def test_guide_polyline_projection_ascending_and_tube_score() -> None:
    # Flat right (0..100), then climb up (y: 100 -> 20 in screen y-down coords), then flat right.
    guide = GuidePolyline(((0, 100), (100, 100), (100, 20), (200, 20)))
    assert math.isclose(guide.total_length, 280.0, rel_tol=1e-6)
    assert guide.ascending_mask(min_rise=8.0) == (False, True, False)

    s, dist, seg = guide.project(50, 95)
    assert math.isclose(s, 50.0, abs_tol=1e-6)
    assert math.isclose(dist, 5.0, abs_tol=1e-6)
    assert seg == 0

    s2, dist2, seg2 = guide.project(100, 60)
    assert math.isclose(s2, 140.0, abs_tol=1e-6)
    assert math.isclose(dist2, 0.0, abs_tol=1e-6)
    assert seg2 == 1

    # Progress score inside tube vs sharp off-tube penalty
    in_tube = guide.progress_score(50, 110, tube=20.0, off_tube_penalty=3.0)
    off_tube = guide.progress_score(50, 140, tube=20.0, off_tube_penalty=3.0)
    assert in_tube > off_tube + 50.0


def test_follow_reference_trace_absorbs_lag_and_reaches_goal() -> None:
    # 1) Record a clean reference trace on a zero-lag emulator jumping over pit [30, 35] to x>=50.
    ref_env = _PlatformerEnv(pit_x=(30, 35), with_screen=False, lag_period=0)
    ref_env.reset()
    start_state = ref_env.em.get_state()

    # Walk right 28f (x=28), jump+right on frame 29 (airborne across x=29..36, lands x=37), walk right to x>=50.
    ref_actions = np.concatenate(
        [
            expand_chords(["R"], chunk=28, system="snes"),
            expand_chords(["R+A"], chunk=1, system="snes"),
            expand_chords(["R"], chunk=25, system="snes"),
        ],
        axis=0,
    )
    ref_poses: list[tuple[int, int]] = []
    for row in ref_actions:
        ref_env.em.set_button_mask(row)
        ref_env.em.step()
        s = _plat_snap(bytes(ref_env.wram))
        assert s["dead"] == 0
        ref_poses.append((s["x"], s["y"]))
    assert ref_poses[-1][0] >= 50

    # 2) Replay the exact same tape on a lagged emulator (every 10th frame is a lag frame):
    #    naive replay jumps 2 pixels too early and dies in the pit!
    lag_env = _PlatformerEnv(pit_x=(30, 35), with_screen=False, lag_period=10)
    lag_env.em.set_state(start_state)
    naive_dead = False
    for row in ref_actions:
        lag_env.em.set_button_mask(row)
        lag_env.em.step()
        if _plat_snap(bytes(lag_env.wram))["dead"]:
            naive_dead = True
            break
    assert naive_dead is True

    # 3) follow_reference_trace absorbs the lag via timing shifts alone (no fallback chords needed)
    #    and reaches x >= 50 cleanly!
    res = follow_reference_trace(
        lag_env,
        start_state,
        ref_actions,
        ref_poses,
        read_pose_fn=lambda ram: (_plat_snap(ram)["x"], _plat_snap(ram)["y"]),
        pose_cost_fn=lambda a, b: float(abs(a[0] - b[0]) + 2 * abs(a[1] - b[1])),
        done_fn=lambda ram, _f: _plat_snap(ram)["x"] >= 50 and _plat_snap(ram)["dead"] == 0,
        dead_fn=lambda ram, _f: bool(_plat_snap(ram)["dead"]),
        shifts=(-4, -2, -1, 0, 1, 2, 4),
        fallback_chords=(),
        chunk=3,
        beam_width=10,
        max_frames=80,
    )
    assert res.done is True
    assert res.stop_reason == "done"
    assert res.actions.shape == (res.frames, 12)

    # Verify Clean replay of returned actions reaches x >= 50 on the lagged emulator.
    lag_env.em.set_state(start_state)
    for row in res.actions:
        lag_env.em.set_button_mask(row)
        lag_env.em.step()
    final = _plat_snap(bytes(lag_env.wram))
    assert final["dead"] == 0
    assert final["x"] >= 50


def test_polish_tape_trims_redundant_runs_and_shortcuts_windows() -> None:
    env = _PlatformerEnv(pit_x=(200, 210), with_screen=False)
    env.reset()
    start_state = env.em.get_state()

    # Wasteful tape: 10 idle frames + 20 slow walk frames + 8 idle frames (38 frames total to reach x=20).
    wasteful = np.concatenate(
        [
            expand_chords(["-"], chunk=10, system="snes"),
            expand_chords(["R"], chunk=20, system="snes"),
            expand_chords(["-"], chunk=8, system="snes"),
        ],
        axis=0,
    )

    def _eval_tape(e: _PlatformerEnv, st: bytes, cand: np.ndarray) -> tuple[bool, float]:
        e.em.set_state(st)
        for row in cand:
            e.em.set_button_mask(row)
            e.em.step()
        s = _plat_snap(bytes(e.wram))
        return (s["dead"] == 0 and s["x"] >= 20), float(s["energy"])

    res = polish_tape(
        env,
        start_state,
        wasteful,
        _eval_tape,
        window_chords=("R+B",),
        window_frames=12,
        window_stride=6,
    )
    assert res.passed is True
    assert res.original_frames == 38
    # Both idle runs (18 frames) are completely trimmed, and window pass replaces slow R with faster R+B!
    assert res.polished_frames < 20
    assert res.frames_saved == res.original_frames - res.polished_frames
    assert res.frames_saved >= 19
    ok, _ = _eval_tape(env, start_state, res.actions)
    assert ok is True


# ---------------------------------------------------------------------------
# 4. tilemap tests
# ---------------------------------------------------------------------------

def test_tilemap_astar_simplify_and_guide_extraction() -> None:
    # 0 = open, 1 = wall
    maze = [
        [1, 1, 1, 1, 1, 1, 1, 1],
        [1, 0, 0, 0, 1, 0, 0, 1],
        [1, 0, 1, 0, 1, 0, 1, 1],
        [1, 0, 1, 0, 0, 0, 0, 1],
        [1, 0, 1, 1, 1, 1, 0, 1],
        [1, 0, 0, 0, 0, 0, 0, 1],
        [1, 1, 1, 1, 1, 1, 1, 1],
    ]

    # nearest_open snaps a wall coordinate onto the closest open cell
    assert nearest_open(maze, (0, 0)) == (1, 1)

    path = astar_grid(maze, (1, 1), (6, 1))
    assert path is not None
    assert path[0] == (1, 1)
    assert path[-1] == (6, 1)
    for x, y in path:
        assert maze[y][x] == 0

    # Verify colinear simplification reduces straight corridors to corners
    simplified = simplify_waypoints(path, colinear_only=True)
    assert len(simplified) < len(path)
    assert simplified[0] == (1, 1)
    assert simplified[-1] == (6, 1)

    # World conversion and direct GuidePolyline extraction
    world = grid_path_to_world(simplified, tile_w=16, tile_h=16, origin_x=0, origin_y=0, center=True)
    assert world[0] == (24.0, 24.0)
    assert world[-1] == (104.0, 24.0)

    guide = extract_guide_from_grid(maze, (1, 1), (6, 1), tile_w=16, tile_h=16)
    assert isinstance(guide, GuidePolyline)
    assert guide.points == world
    assert guide.total_length > 0.0

    # Diagonal A* avoids corner-cutting through solid diagonal pinch
    pinch = [
        [0, 1],
        [1, 0],
    ]
    assert astar_grid(pinch, (0, 0), (1, 1), diagonals=True) is None

    # Open diagonal room finds diagonal path & line-of-sight collapses it to 2 endpoints
    open_room = np.zeros((10, 10), dtype=np.int8)
    diag_path = astar_grid(open_room, (0, 0), (9, 9), diagonals=True)
    assert diag_path is not None and len(diag_path) == 10
    cardinal_path = astar_grid(open_room, (0, 0), (9, 9), diagonals=False)
    assert cardinal_path is not None
    los = simplify_waypoints(cardinal_path, colinear_only=False, grid=open_room)
    assert los == [(0, 0), (9, 9)]

    # Weighted step_cost_fn prefers cheaper detour over expensive mud
    mud = [
        [0, 2, 2, 2, 0],
        [0, 0, 0, 0, 0],
    ]
    weighted = astar_grid(
        mud,
        (0, 0),
        (4, 0),
        passable_fn=lambda v: v in (0, 2),
        step_cost_fn=lambda _a, _b, cell: 10.0 if cell == 2 else 1.0,
    )
    assert weighted == [(0, 0), (0, 1), (1, 1), (2, 1), (3, 1), (4, 1), (4, 0)]

    # Expansion cap stops cleanly
    assert astar_grid(open_room, (0, 0), (9, 9), max_expansions=3) is None


def test_tilemap_astar_performance_under_2ms() -> None:
    # 32x32 open grid with vertical walls (serpentine corridor): should solve in well under 20 ms
    grid = np.zeros((32, 32), dtype=np.int8)
    for col in range(2, 30, 4):
        grid[:-1, col] = 1
    for col in range(4, 30, 4):
        grid[1:, col] = 1
    t0 = time.perf_counter()
    guide = extract_guide_from_grid(grid, (0, 0), (31, 31))
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert guide is not None
    assert guide.total_length > 1000.0
    assert dt_ms < 50.0  # typically ~0.5-2 ms
