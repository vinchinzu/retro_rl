"""ROM-free checks for the beam kit and lineage flattening."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from super_metroid.routes.skills.beam import BeamSpec, chord, is_goal
from super_metroid.splice.route_policy import flatten_lineage


def test_chord_uses_snes12_order() -> None:
    assert chord("-").tolist() == [0] * 12
    row = chord("L+B+A")
    assert [i for i, v in enumerate(row) if v] == [0, 6, 8]  # B, LEFT, A
    assert [i for i, v in enumerate(chord("l+r+SE")) if v] == [2, 10, 11]


def _spec(**kw) -> BeamSpec:
    base = dict(room=0xA7DE, guide=((0, 0), (10, 0)), chords=("L",), goal_x=(40, 90), goal_y=(880, 935))
    return BeamSpec(**(base | kw))


def _feat(**kw) -> dict:
    return {"x": 60.0, "y": 920.0, "gs": 8, "room": 0xA7DE, "vdir": 0, "yspd": 0.0} | kw


def test_region_goal_needs_room_box_and_optionally_ground() -> None:
    assert is_goal(_spec(), _feat())
    assert not is_goal(_spec(), _feat(x=120.0))
    assert not is_goal(_spec(), _feat(room=0xA815))
    assert is_goal(_spec(), _feat(vdir=2, yspd=1.5))
    assert not is_goal(_spec(goal_grounded=True), _feat(vdir=2, yspd=1.5))


def test_door_goal_needs_transition_state() -> None:
    assert not is_goal(_spec(goal="door"), _feat())
    assert is_goal(_spec(goal="door"), _feat(gs=9))


def _write_stem(tmp: Path, rows: list[dict]) -> Path:
    actions = np.zeros((sum(r["frames"] for r in rows), 12), dtype=np.int8)
    stem = tmp / "fake_clean"
    np.savez_compressed(stem.with_suffix(".npz"), actions=actions)
    report = {"rows": rows, "tape_sha256": hashlib.sha256(actions.tobytes()).hexdigest()}
    stem.with_suffix(".json").write_text(json.dumps(report))
    return stem


def test_flatten_recovers_only_rows_whose_executor_ran(tmp_path: Path) -> None:
    skill = "super_metroid.routes.skills.beam:chord"  # any importable callable stands in for a skill
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    rule = lambda rid, row, target: {  # noqa: E731
        "rule_id": rid, "start_row": row, "end_row": row, "from_room": "0x0001", "to_room": "0x0002",
        "mode": "skill", "target": target,
    }
    (profiles / "old.json").write_text(json.dumps({"policy_id": "old", "rules": [
        rule("ran", 5, skill), rule("copied", 6, skill), rule("later", 9, skill),
    ]}))
    stem = _write_stem(tmp_path, [
        {"row": 5, "frames": 3, "method": "room-controller", "policy_rule_id": "ran", "controller_id": skill},
        {"row": 6, "frames": 2, "method": "saved+idle:0", "policy_rule_id": "copied", "controller_id": skill},
        {"row": 7, "frames": 2, "method": "tape+idle:0"},
        {"row": 9, "frames": 2, "method": "room-controller", "policy_rule_id": "later", "controller_id": skill},
    ])
    rules, problems = flatten_lineage(stem, search_dirs=(profiles,))
    assert [r.rule_id for r in rules] == ["ran", "later"]
    assert not problems
    rules, _ = flatten_lineage(stem, from_row=8, search_dirs=(profiles,))
    assert [r.rule_id for r in rules] == ["later"]
