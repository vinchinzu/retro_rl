"""Tests for ALttP TAS oracle, dev lsnes backend, trace slicer, and breakdown."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from alttp.dev import (
    LsnesEnv,
    emulator_backend,
    endpoint_digest,
    make_dev_env,
    resolve_rom_path,
    rollout_jobs,
    state_backend,
)
from alttp.paths import RECORDINGS_DIR
from alttp.ram import read_inventory, read_snapshot
from alttp.scripts.export_tas_room_refs import (
    FIELDS,
    export_slices,
    location_key,
    segment_series,
    slice_filename,
)
from alttp.tas.breakdown import (
    breakdown_slice,
    extract_guide,
    guide_from_slice,
    load_slice,
    pad_names,
)
from alttp.tas.catalog import REF_DIR, SLICE_DIR, by_filename
from retro_harness.actions import idle_action


def _make_row(
    frame: int,
    *,
    mode: int = 0x07,
    sub: int = 0,
    indoors: int = 1,
    room_id: int = 0x0104,
    screen_id: int = 0x2C,
    dark_world: int = 0,
    x: int = 2368,
    y: int = 8538,
    **overrides: int,
) -> dict[str, int]:
    row = {name: 0 for name in FIELDS}
    row.update(
        frame=frame,
        mode=mode,
        sub=sub,
        indoors=indoors,
        room_id=room_id,
        screen_id=screen_id,
        dark_world=dark_world,
        x=x,
        y=y,
        hp=24,
        max_hp=24,
    )
    row.update(overrides)
    return row


def test_catalog_contains_new_100_and_ace_refs() -> None:
    cal = by_filename("cal_statue_100.lsmv")
    assert cal.kind == "lsmv"
    assert cal.region == "JP"
    assert cal.expected_frames == 264_781
    assert cal.sha256 == "ebd24e3dfdb5549ac6702eb37b33d281fa605b1fb617a8b6f65ca8da46590c98"

    fmp = by_filename("fmp_100_v2.bk2")
    assert fmp.kind == "bk2"
    assert fmp.region == "JP"
    assert fmp.expected_frames == 210_195
    assert fmp.sha256 == "c95bbc74ba68d6181fff4cf7b927395287cb00f623faa09b10820523d5c3b937"

    ace = by_filename("ace_rta_usa.bk2")
    assert ace.kind == "bk2"
    assert ace.region == "US"
    assert ace.expected_frames == 32_618
    assert ace.sha256 == "6bf7ddf46cb5a408eced69d4efaebd1d51acf1e6bf5067fad503a2e79aaf9bab"

    for ref in (cal, fmp, ace):
        if ref.path.exists():
            actual = hashlib.sha256(ref.path.read_bytes()).hexdigest()
            assert actual == ref.sha256


def test_dev_backend_helpers_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RETRO_ALTTP_BACKEND", raising=False)
    assert emulator_backend() == "snes9x"
    assert emulator_backend("lsnes") == "lsnes"
    with pytest.raises(ValueError):
        emulator_backend("bizhawk")

    assert state_backend(b"PK\x03\x04fake") == "lsnes"
    assert state_backend(b"#!s9xsnp:0011") == "snes9x"
    assert rollout_jobs("lsnes") == 2
    assert rollout_jobs("snes9x", requested=4) == 4

    with pytest.raises(ValueError, match="US ROM"):
        make_dev_env(backend="snes9x", region="jp")
    with pytest.raises(ValueError, match="native lsnes movie"):
        make_dev_env(backend="snes9x", movie=Path("dummy.lsmv"))
    with pytest.raises(ValueError, match="unknown ALttP region"):
        make_dev_env(backend="lsnes", region="eu")


def test_pad_names_snes12_layout() -> None:
    assert pad_names(0) == ()
    assert pad_names(0x001) == ("B",)
    assert pad_names(0x008) == ("START",)
    assert pad_names(0x040) == ("LEFT",)
    assert pad_names(0x080) == ("RIGHT",)
    assert pad_names(0x100) == ("A",)
    assert pad_names(0x801) == ("B", "R")
    assert pad_names(0xFFF) == (
        "B", "Y", "SELECT", "START", "UP", "DOWN", "LEFT", "RIGHT", "A", "X", "L", "R"
    )


def test_extract_guide_simplifies_colinear_and_skips_text() -> None:
    rows = [
        _make_row(1, x=100, y=100),
        _make_row(2, x=130, y=100),
        _make_row(3, x=160, y=100),
        _make_row(4, x=160, y=100, mode=0x0E),  # text box ignored
        _make_row(5, x=200, y=100),
        _make_row(6, x=200, y=140),
        _make_row(7, x=200, y=180),
    ]
    guide = extract_guide(rows, step_px=20.0, simplify_eps=4.0)
    assert guide[0] == (100, 100)
    assert guide[-1] == (200, 180)
    # Corner at (200, 100) must be kept; colinear midpoints dropped.
    assert (200, 100) in guide
    assert len(guide) == 3


def test_segment_and_export_synthetic_series(tmp_path: Path) -> None:
    rows = [
        # Boot / title skipped
        _make_row(100, mode=0x01, sub=0, indoors=0, room_id=0, screen_id=0),
        # Leg 0: Link's House (0x0104) with lamp gain, room flag, text box, and exit transition
        _make_row(200, mode=0x07, sub=0, indoors=1, room_id=0x0104, x=2368, y=8538, room_flags=0x0002),
        _make_row(201, mode=0x07, sub=0, indoors=1, room_id=0x0104, x=2400, y=8538, room_flags=0x0002),
        _make_row(202, mode=0x07, sub=0, indoors=1, room_id=0x0104, x=2440, y=8580, lamp=1, room_flags=0x0012),
        _make_row(203, mode=0x0E, sub=0, indoors=1, room_id=0x0104, x=2440, y=8580, lamp=1, room_flags=0x0012),
        _make_row(204, mode=0x07, sub=0, indoors=1, room_id=0x0104, x=2424, y=8660, lamp=1, room_flags=0x0012),
        _make_row(205, mode=0x08, sub=1, indoors=0, room_id=0x0104, screen_id=0x2C, x=2232, y=2800, lamp=1),
        # Leg 1: Overworld 0x2C with sword slash and damage
        _make_row(206, mode=0x09, sub=0, indoors=0, room_id=0x0104, screen_id=0x2C, x=2232, y=2800, lamp=1, sword=1, pad=0x001),
        _make_row(207, mode=0x09, sub=0, indoors=0, room_id=0x0104, screen_id=0x2C, x=2200, y=2760, lamp=1, sword=1, hp=20),
        # Leg 2: Overworld 0x1B
        _make_row(208, mode=0x09, sub=0, indoors=0, room_id=0x0104, screen_id=0x1B, x=2200, y=2000, lamp=1, sword=1, hp=20),
        # Triforce ending stops segmentation
        _make_row(209, mode=0x19, sub=0, indoors=1, room_id=0x0000, screen_id=0x1B, x=0, y=0, lamp=1, sword=1),
    ]

    assert location_key(rows[1]) == (1, 0, 0x0104)
    assert location_key(rows[7]) == (0, 0, 0x2C)
    assert slice_filename(0, (1, 0, 0x0104)) == "000_in_lw_r0104.json"
    assert slice_filename(1, (0, 1, 0x1B)) == "001_ow_dw_s1b.json"

    crossings = segment_series(rows)
    assert len(crossings) == 3
    assert [k for k, _ in crossings] == [(1, 0, 0x0104), (0, 0, 0x2C), (0, 0, 0x1B)]

    series_file = tmp_path / "series.jsonl"
    series_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    out_dir = tmp_path / "slices"
    plan = export_slices(series_file, out_dir, movie="unit.lsmv")

    assert plan["schema_kind"] == "alttp_route_plan"
    assert plan["schema_version"] == 1
    assert plan["num_legs"] == 3
    assert (out_dir / "leg_plan.json").exists()

    leg0 = plan["legs"][0]
    assert leg0["slice_file"] == "000_in_lw_r0104.json"
    assert leg0["gains"] == {"lamp": {"from": 0, "to": 1}}
    assert leg0["exit"]["next_indoors"] is False
    assert leg0["exit"]["next_screen_id"] == 0x2C
    assert len(leg0["guide"]) >= 2

    meta, loaded_rows = load_slice(out_dir / leg0["slice_file"])
    assert meta["schema_kind"] == "alttp_tas_slice"
    assert len(loaded_rows) == 6

    bd0 = breakdown_slice(out_dir / leg0["slice_file"])
    assert bd0.indoors is True
    assert bd0.room_id == 0x0104
    assert "gain_lamp" in bd0.techniques
    assert "room_flag" in bd0.techniques
    assert "text_box" in bd0.techniques
    assert "000_in_lw_r0104.json" in bd0.format_summary()
    assert guide_from_slice(out_dir / leg0["slice_file"])[0] == (2368, 8538)

    bd1 = breakdown_slice(out_dir / plan["legs"][1]["slice_file"])
    assert "sword_slash" in bd1.techniques
    assert "damage_taken" in bd1.techniques


def test_lsnes_env_jp_playback_and_checkpoint_if_available() -> None:
    movie = REF_DIR / "cal_statue_100.lsmv"
    if not movie.exists():
        pytest.skip("cal_statue_100.lsmv missing")
    try:
        resolve_rom_path(region="jp")
    except (FileNotFoundError, ValueError):
        pytest.skip("JP ROM missing")
    if not (shutil.which("lsnes") or (Path.home() / ".local/bin/lsnes").exists()):
        pytest.skip("native lsnes missing")
    if not (shutil.which("Xvfb") or (Path.home() / ".local/bin/Xvfb").exists()):
        pytest.skip("Xvfb missing")

    with LsnesEnv(region="jp", movie=movie) as env:
        env.reset()
        for _ in range(5):
            env.step(idle_action())
        ram = env.get_ram()
        assert ram.shape == (147456,)
        snap = read_snapshot(ram)
        inv = read_inventory(ram)
        assert snap.game_mode >= 0
        assert inv.sword >= 0

        state = env.em.get_state()
        digest_before = endpoint_digest(env)
        for _ in range(5):
            env.step(idle_action())
        env.em.set_state(state)
        assert endpoint_digest(env) == digest_before


def test_cal_statue_100_oracle_artifacts_if_present() -> None:
    proof_path = RECORDINGS_DIR / "tas_oracle" / "cal_statue_100" / "proof.json"
    plan_path = SLICE_DIR / "cal_statue_100" / "leg_plan.json"
    if not proof_path.exists() or not plan_path.exists():
        pytest.skip("full cal_statue_100 oracle dump/slices not generated yet")

    proof = json.loads(proof_path.read_text(encoding="utf-8"))
    assert proof["status"] == "GREEN"
    ms = proof["milestones"]
    for key in (
        "first_control_frame",
        "lamp_frame",
        "sword_frame",
        "zelda_follower_frame",
        "sanctuary_enter_frame",
        "sanctuary_clear_frame",
        "eastern_pendant_frame",
        "desert_pendant_frame",
        "hera_pendant_frame",
        "master_sword_frame",
        "agahnim_frame",
        "crystal_1_pod_frame",
        "crystal_2_swamp_frame",
        "crystal_4_thieves_frame",
        "tempered_sword_frame",
    ):
        assert ms[key] is not None, f"missing milestone {key}"

    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    assert plan["schema_kind"] == "alttp_route_plan"
    assert plan["schema_version"] == 1
    assert plan["num_legs"] >= 350
    first_slice = plan_path.parent / plan["legs"][0]["slice_file"]
    assert first_slice.exists()
    bd = breakdown_slice(first_slice)
    assert bd.room_id == 0x0104
    assert len(guide_from_slice(first_slice)) >= 2
