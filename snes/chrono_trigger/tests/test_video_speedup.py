"""Unit tests for Chrono Trigger sub-10hr video speedup planning and helpers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from snes.chrono_trigger.scripts.video_speedup import (
    SpeedConfig,
    SpeedSegment,
    atempo_filter_chain,
    build_speed_plan,
    format_clock_hms,
    sample_schedule,
    stamp_speed_badge,
    stretch_pcm_s16le,
)


def _synthetic_recording(tmp_path: Path, *, total_hours: float = 12.0) -> Path:
    """Create a realistic synthetic report.json + battles.json."""
    fps = 60
    rows = []
    battles = []
    cur = 0

    def add_row(rid: str, frames: int, *, battle_slices: list[tuple[int, int]] = ()):
        nonlocal cur
        start = cur
        for b0, b1 in battle_slices:
            battles.append({"frame": start + b0, "mode": "battle"})
            battles.append({"frame": start + b1, "mode": "field"})
        cur += frames
        rows.append({
            "id": rid,
            "passed": True,
            "reason": "goal",
            "frames": frames - sum(b1 - b0 for b0, b1 in battle_slices),
            "end_frame": cur,
            "snapshot": {"location": 0, "story": 0},
        })

    # Opening (5m)
    add_row("Bedroom", 5 * 60 * fps)
    add_row("FirstGate", 2 * 60 * fps)
    # Transitions + boring mob fights (3h)
    add_row("Lab16East", 90 * 60 * fps, battle_slices=[(600, 30 * 60 * fps), (40 * 60 * fps, 80 * 60 * fps)])
    add_row("OP_ElevWaves", 90 * 60 * fps, battle_slices=[(600, 85 * 60 * fps)])
    # Climax boss (1h)
    add_row("MagusBoss", 60 * 60 * fps, battle_slices=[(600, 58 * 60 * fps)])
    # Giant's Claw grind (3h)
    for i in range(1, 31):
        add_row(f"GC_F2_{i}", 6 * 60 * fps, battle_slices=[(300, 5 * 60 * fps)])
    # Story cutscene + remaining hours up to total_hours
    remaining = max(60 * fps, int(total_hours * 3600 * fps) - cur - 15 * 60 * fps)
    add_row("Trial", remaining // 2)
    add_row("DenNorth", remaining - remaining // 2, battle_slices=[(600, remaining // 3)])
    # Finale + Ending (15m)
    add_row("EpochTo1999", 2 * 60 * fps)
    add_row("LavosCoreBoss", 8 * 60 * fps, battle_slices=[(300, 7 * 60 * fps)])
    add_row("End_Credits", 5 * 60 * fps)

    report = {
        "frames": cur,
        "rows": rows,
        "route_passed": True,
        "game_complete": True,
        "final": {"location": 0x56, "story": 0xD4},
    }
    (tmp_path / "report.json").write_text(json.dumps(report))
    (tmp_path / "battles.json").write_text(json.dumps(battles))
    return tmp_path / "report.json"


def test_speed_plan_sub_10h_and_preserves_final_frame(tmp_path: Path):
    report_path = _synthetic_recording(tmp_path, total_hours=12.0)
    plan = build_speed_plan(report_path, config=SpeedConfig(target_hours=9.5), mode="speedup")

    assert plan["sub_10h"] is True
    assert plan["output_hours"] <= 9.55
    assert plan["emulated_frames"] == json.loads(report_path.read_text())["frames"]
    assert plan["final_timer"] == format_clock_hms(plan["emulated_frames"], 60.0)
    assert plan["final_emulated_frame_preserved"] is True

    # Opening and ending must remain strictly 1.0x
    assert plan["category_speeds"]["opening"] == 1.0
    assert plan["category_speeds"]["ending"] == 1.0
    assert plan["category_speeds"]["grind_fight"] >= 2.0
    assert plan["category_speeds"]["boring_fight"] >= 2.0

    # Contiguous coverage [0, emulated_frames)
    segs = plan["segments"]
    assert segs[0]["start_frame"] == 0
    assert segs[-1]["end_frame"] == plan["emulated_frames"]
    for a, b in zip(segs, segs[1:]):
        assert a["end_frame"] == b["start_frame"]


def test_speed_plan_1x_mode_keeps_exact_frame_count(tmp_path: Path):
    report_path = _synthetic_recording(tmp_path, total_hours=2.0)
    plan = build_speed_plan(report_path, mode="1x")
    assert plan["output_frames"] == plan["emulated_frames"]
    assert all(s["speed"] == 1.0 for s in plan["segments"])


def test_sample_schedule_monotone_and_lands_on_final_frame():
    segs = [
        SpeedSegment(0, 100, 1.0, "opening", "open"),
        SpeedSegment(100, 500, 2.0, "boring_fight", "mob"),
        SpeedSegment(500, 750, 1.25, "transition", "walk"),
        SpeedSegment(750, 900, 1.0, "ending", "end"),
    ]
    sched = sample_schedule(segs, 900)
    idxs = [f for f, _, _ in sched]
    assert idxs[0] == 0
    assert idxs[-1] == 899
    assert all(b > a for a, b in zip(idxs, idxs[1:]))
    # 100 + 200 + 200 + 150 = 650 output frames
    assert abs(len(sched) - 650) <= 2


def test_atempo_filter_chain():
    assert atempo_filter_chain(1.0) == "anull"
    assert atempo_filter_chain(1.25) == "atempo=1.250000"
    assert atempo_filter_chain(2.0) == "atempo=2.000000"
    assert atempo_filter_chain(3.0) == "atempo=2.0,atempo=1.500000"
    with pytest.raises(ValueError):
        atempo_filter_chain(0.0)


def test_stretch_pcm_exact_sample_count():
    # 1 second of stereo s16le silence/tone at 32040 Hz
    sr = 32040
    t = np.arange(sr, dtype=np.float32) / sr
    tone = (np.sin(2 * np.pi * 440.0 * t) * 8000).astype(np.int16)
    stereo = np.stack([tone, tone], axis=1).tobytes()

    target = sr // 2
    out = stretch_pcm_s16le(stereo, speed=2.0, sample_rate=sr, target_samples=target)
    assert len(out) == target * 4


def test_stamp_speed_badge_only_when_accelerated():
    canvas = np.zeros((1080, 1920, 3), dtype=np.uint8)
    same = stamp_speed_badge(canvas, 1.0, layout="youtube")
    assert np.array_equal(same, canvas)
    badged = stamp_speed_badge(canvas, 2.0, layout="youtube")
    assert not np.array_equal(badged, canvas)
