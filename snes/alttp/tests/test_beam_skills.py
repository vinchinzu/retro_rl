"""Unit and live-ROM tests for the ALttP parallel beam & TAS-follow skill kit."""

from __future__ import annotations

from pathlib import Path
import json
import time
from typing import Any

import numpy as np
import pytest

from alttp.paths import INTEGRATION_DIR
from alttp.ram import AlttpInventory, AlttpSnapshot, ROOM_FLAG_CHEST
from alttp.routes.leg_plan import LegPlan, RouteLeg, SCHEMA_KIND, SCHEMA_VERSION, check_loadout
from alttp.routes.runtime import ControllerSession, make_alttp_env
from alttp.routes.skills.beam import (
    BeamSpec,
    COMBAT_CHORDS,
    DASH_CHORDS,
    WALK_CHORDS,
    _is_alive,
    _progress,
    chord,
    guide_cum_lengths,
    is_goal,
    play_beam,
)
from alttp.routes.skills.race import RolloutSession, race
from alttp.routes.skills.tas_follow import (
    FIELDS,
    Finish,
    Follow,
    Replay,
    TasLeg,
    TracePose,
    pad_action,
    pose_cost,
)

_HAS_ROM = (INTEGRATION_DIR / "rom.sfc").exists() or (INTEGRATION_DIR / "rom.smc").exists()
_HAS_C9_STATE = (INTEGRATION_DIR / "Play_eog9_6.state").exists()
_HAS_A9_STATE = (INTEGRATION_DIR / "Dev_B9PowerOnA9_20261025.state").exists()


# ---------------------------------------------------------------- helpers/fakes
class _FakeEm:
    def __init__(self, env: _FakeEnv) -> None:
        self._env = env

    def get_state(self) -> bytes:
        return bytes([self._env.steps & 0xFF])

    def set_state(self, blob: bytes) -> None:
        self._env.steps = int(blob[0])


class _FakeEnv:
    def __init__(self) -> None:
        self.steps = 0
        self.em = _FakeEm(self)
        self._ram = np.zeros(0x24000, dtype=np.uint8)
        self._ram[0x10] = 0x07
        self._ram[0x1B] = 1
        self._ram[0xA0] = 0xC9

    def step(self, action: np.ndarray) -> tuple[None, float, bool, bool, dict[str, Any]]:
        assert action.shape == (12,)
        self.steps += 1
        return None, 0.0, False, False, {}

    def get_ram(self) -> np.ndarray:
        return self._ram


def _sample_feat(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "mode": 0x07, "sub": 0, "indoors": 1, "room": 0xB9, "screen": 0x1E, "layer": 0,
        "x": 4856.0, "y": 6000.0, "dir": 0, "state": 0, "hp": 28, "iframes": 0,
        "knockback": 0, "keys": 0, "big_key": 0, "pendants": 0, "crystals": 0,
        "room_flags": 0, "carry": 0, "shutter": 0, "sword_swing": 0, "enemies": 0, "enemy_hp": 0,
    }
    base.update(overrides)
    return base


def _race_walk_north(session: RolloutSession, hold_frames: int) -> None:
    up = chord("U")
    for _ in range(hold_frames):
        session.step(up, "race_up")
    if session.state.link_y > 5540:
        raise TimeoutError("did not walk far enough north")


# ---------------------------------------------------------------- unit tests
def test_chord_parsing_and_palettes() -> None:
    assert np.array_equal(chord("-"), np.zeros(12, dtype=np.int8))
    assert np.array_equal(chord(""), np.zeros(12, dtype=np.int8))
    ulb = chord("U+L+B")
    assert ulb.dtype == np.int8 and ulb.shape == (12,)
    assert ulb[0] == 1 and ulb[4] == 1 and ulb[6] == 1 and int(ulb.sum()) == 3
    shoulders = chord("l+r+SE+ST")
    assert shoulders[2] == 1 and shoulders[3] == 1 and shoulders[10] == 1 and shoulders[11] == 1
    for palette in (WALK_CHORDS, COMBAT_CHORDS, DASH_CHORDS):
        for text in palette:
            row = chord(text)
            assert row.shape == (12,) and row.dtype == np.int8
    with pytest.raises(ValueError):
        chord("U+INVALID")


def test_progress_monotonic_no_switchback_skip() -> None:
    # Hairpin / multi-layer loop like Cannonball Hall 0xB9:
    # seg 0: (100, 300)->(100, 100) [layer 1]
    # seg 1: (100, 100)->(180, 100) [layer 1 east to stairs]
    # seg 2: (180, 100)->(180, 40)  [stairs 1->0]
    # seg 3: (180, 40) ->(100, 40)  [layer 0 west above seg 0!]
    guide = ((100, 300, 1), (100, 100, 1), (180, 100, 1), (180, 40, 0), (100, 40, 0))
    spec = BeamSpec(room=0xB9, guide=guide, tube=96.0)
    cum = guide_cum_lengths(guide)
    # Link is at (100, 120) on layer 1 — within 96px of seg 3 (y=40), MUST NOT skip to seg 3!
    along, seg, dist = _progress(spec, cum, 0, 100.0, 120.0, layer=1)
    assert seg in (0, 1)
    assert dist < 25.0
    assert along < cum[2]
    # At stair top (180, 40) on layer 1 (wrong layer for seg 3), stays on seg 2.
    _, seg_wrong, _ = _progress(spec, cum, 2, 180.0, 42.0, layer=1)
    assert seg_wrong == 2
    # On layer 0 at (175, 40), advances cleanly to seg 3.
    _, seg_right, _ = _progress(spec, cum, 2, 175.0, 40.0, layer=0)
    assert seg_right == 3


def test_is_goal_and_is_alive_all_modes() -> None:
    entry = _sample_feat(keys=0, big_key=0, pendants=0, crystals=0)
    assert is_goal(BeamSpec(indoors=True, room=0xB9, goal="region", goal_x=(4840, 4870), goal_y=(5980, 6020)), _sample_feat())
    assert not is_goal(BeamSpec(indoors=True, room=0xB9, goal="region", goal_layer=1), _sample_feat(layer=0))
    assert is_goal(BeamSpec(indoors=True, room=0xB9, goal="room_exit", goal_room=0xA9), _sample_feat(room=0xA9, sub=2))
    assert is_goal(BeamSpec(indoors=False, screen=0x1E, goal="screen_exit", goal_screen=0x1F), _sample_feat(indoors=0, mode=9, screen=0x1F))
    assert is_goal(BeamSpec(indoors=False, screen=0x1E, goal="enter_indoor", goal_room=0xC9), _sample_feat(indoors=1, mode=6, room=0xC9))
    assert is_goal(BeamSpec(indoors=True, room=0xC9, goal="exit_outdoor", goal_screen=0x1E), _sample_feat(indoors=0, mode=8, screen=0x1E))
    assert is_goal(BeamSpec(goal="key"), _sample_feat(keys=1), entry=entry)
    assert is_goal(BeamSpec(goal="big_key", goal_mask=0x2000), _sample_feat(big_key=0x2000), entry=entry)
    assert is_goal(BeamSpec(goal="chest"), _sample_feat(room_flags=ROOM_FLAG_CHEST), entry=entry)
    assert is_goal(BeamSpec(goal="pendant", goal_mask=0x04), _sample_feat(pendants=0x04), entry=entry)
    assert is_goal(BeamSpec(goal="crystal", goal_mask=0x02), _sample_feat(crystals=0x02), entry=entry)
    assert is_goal(BeamSpec(goal="item", goal_words=((0xF359, 0xFF, 1),)), _sample_feat())

    # Liveness: indoor transition sub!=0 stays alive; death (mode 0x12 or hp 0) rejected.
    b9_spec = BeamSpec(indoors=True, room=0xB9, goal="room_exit", goal_room=0xA9)
    assert _is_alive(b9_spec, _sample_feat(room=0xB9, sub=0x10))
    assert _is_alive(b9_spec, _sample_feat(room=0xB9, sub=0x08))
    assert not _is_alive(b9_spec, _sample_feat(room=0xB9, mode=0x12))
    assert not _is_alive(b9_spec, _sample_feat(room=0xB9, hp=0))
    assert not _is_alive(b9_spec, _sample_feat(room=0xC9, sub=2))


def test_leg_plan_roundtrip_and_validation(tmp_path: Path) -> None:
    leg0 = RouteLeg(
        leg_index=0, from_indoors=False, from_room=None, from_screen=0x1E,
        to_indoors=True, to_room=0xC9, to_screen=None,
        from_name="Eastern Palace Forecourt", split_id="ow_1e_to_c9",
        reference_frames=(100, 420), guide=((3920, 1580), (3920, 1520)),
        loadout_on_entry={"sword": 1, "lamp": 1}, loadout_on_exit={"sword": 1, "lamp": 1},
    )
    leg1 = RouteLeg(
        leg_index=1, from_indoors=True, from_room=0xC9, from_screen=None,
        to_indoors=True, to_room=0xB9, to_screen=None,
        from_name="Eastern Palace Lobby", split_id="c9_to_b9",
        reference_frames=(420, 970), guide=((4856, 6616), (4856, 6176)),
        loadout_on_entry={"sword": 1, "lamp": 1}, loadout_on_exit={"sword": 1, "lamp": 1},
    )
    plan = LegPlan(route_id="eastern_palace_entry", legs=(leg0, leg1))
    assert plan.validate() == []
    out = plan.save(tmp_path / "eastern_plan.json")
    loaded = LegPlan.load(out)
    assert loaded.schema_kind == SCHEMA_KIND and loaded.schema_version == SCHEMA_VERSION
    assert loaded == plan

    # Discontinuous leg plan fails validation.
    bad_leg1 = RouteLeg(
        leg_index=1, from_indoors=True, from_room=0xA9, from_screen=None,
        to_indoors=True, to_room=0xAA, to_screen=None,
        from_name="Broken", split_id="broken",
    )
    broken = LegPlan(route_id="broken", legs=(leg0, bad_leg1))
    errs = broken.validate()
    assert any("discontinuity" in e for e in errs)

    # Wrong schema rejected.
    bad_payload = plan.to_dict()
    bad_payload["schema_kind"] = "wrong_schema"
    with pytest.raises(ValueError, match="unsupported ALttP leg plan schema"):
        LegPlan.from_dict(bad_payload)


def test_check_loadout_snapshot_and_inventory() -> None:
    snap = AlttpSnapshot(
        game_mode=7, submodule=0, room_id=0xC9, indoors=True, screen_id=0,
        link_x=4856, link_y=6616, link_direction=0, link_action=0, camera_x=0, camera_y=0,
        dark_world=False, sword_level=1, lamp_level=1, num_keys=1, follower=0, hp=28, max_hp=32,
    )
    assert check_loadout({"sword": 1, "lamp": 1, "keys": 1, "min_hp": 24}, snap) == []
    assert check_loadout({"sword": 2, "min_hp": 32}, snap) != []
    assert any("unavailable" in f for f in check_loadout({"pendants_mask": "0x04"}, snap))

    inv = AlttpInventory(**{
        f.name: 0 for f in AlttpInventory.__dataclass_fields__.values()
    } | {"sword": 1, "lamp": 1, "big_key": 0x4000, "pendants": 0x04, "hp": 28, "max_hp": 32, "keys": 2})
    assert check_loadout({"sword": 1, "big_key_mask": "0x4000", "pendants_mask": 0x04, "min_keys": 1}, inv) == []
    assert len(check_loadout({"pendants_mask": 0x07}, inv)) == 1


def test_tas_leg_loading_and_pad_action(tmp_path: Path) -> None:
    # Bit 11 = UP, Bit 15 = B.
    up_word = 1 << 11
    up_b_word = (1 << 11) | (1 << 15)
    assert np.array_equal(pad_action(up_word), chord("U"))
    assert np.array_equal(pad_action(up_b_word), chord("U+B"))

    frames = [
        [up_word, 7, 0, 1, 0xC9, 0, 0, 4856, 0, 6616, 0, 0, 0],
        [up_word, 7, 0, 1, 0xC9, 0, 0, 4856, 0, 6616, 0, 0, 0],  # lag repeat (deduped)
        [up_word, 7, 0, 1, 0xC9, 0, 0, 4856, 0, 6614, 128, 0, 0],
        [0, 7, 2, 1, 0xB9, 0, 0, 4856, 0, 6104, 0, 0, 0],  # exit transition
        [0, 7, 0, 1, 0xB9, 0, 0, 4856, 0, 6104, 0, 0, 0],  # settled entry
    ]
    slice_path = tmp_path / "00C9.json"
    slice_path.write_text(json.dumps({"fields": list(FIELDS), "frames": frames}), encoding="utf-8")
    leg = TasLeg.load(slice_path)
    assert leg.indoors is True and leg.room_id == 0xC9
    assert leg.dest_indoors is True and leg.dest_room_id == 0xB9
    assert len(leg.raw_pads) == 3
    assert len(leg.states) == 2  # lag repeat deduplicated
    assert leg.entry == TracePose(4856.0, 6104.0, 0, 7, 0, 0, 0)
    assert pose_cost(leg.states[0], leg.states[0]) == 0.0
    assert pose_cost(leg.states[0], TracePose(4856.0, 6616.0, 1, 7, 0, 0, 0)) == 40.0
    assert Follow(goal=None).shifts == (-4, -2, -1, 0, 1, 2, 4)
    assert Replay(goal=10).offsets == (-3, -2, -1, 0, 1, 2, 3)
    assert Finish(legs=(BeamSpec(room=0xC9),)).seeds == 2


def test_controller_session_records_actions_and_tracks_restores() -> None:
    env = _FakeEnv()
    sess = ControllerSession(env)
    assert sess.frame_count == 0 and sess.rollout_restores == 0
    assert sess.recorded_actions().shape == (0, 12)
    sess.step(chord("U"), reason="walk")
    sess.step_actions(np.stack([chord("R"), chord("A")]), reason="combo")
    assert sess.frame_count == 3 and sess.frame == 3
    arr = sess.recorded_actions()
    assert arr.shape == (3, 12) and arr.dtype == np.int8
    blob = sess.save_state()
    sess.load_state(blob)
    assert sess.rollout_restores == 1


# ---------------------------------------------------------------- live ROM proof
@pytest.mark.rom
@pytest.mark.skipif(not (_HAS_ROM and _HAS_C9_STATE), reason="Zelda3-Snes ROM or Play_eog9_6 state unavailable")
def test_live_rom_eastern_palace_c9_b9_a9_aa_chain() -> None:
    """Live ROM proof: continuous 0xC9 -> 0xB9 -> 0xA9 -> 0xAA via play_beam + clean replay."""
    env = make_alttp_env("Play_eog9_6")
    try:
        env.reset()
        sess = ControllerSession(env)
        s0 = sess.snapshot()
        assert s0.room_id == 0xC9 and s0.has_control

        # Leg 1: 0xC9 -> 0xB9 (Eastern Palace Lobby)
        spec_c9 = BeamSpec(
            indoors=True, room=0xC9,
            guide=((4856, 6616), (4856, 6508), (4856, 6488), (4856, 6336), (4856, 6282), (4856, 6176)),
            chords=WALK_CHORDS + ("A", "U+A"),
            goal="room_exit", goal_room=0xB9,
            chunk=5, width=96, per_cell=6, cell_size=16, tube=96.0, no_damage=True,
            reward=((0x12B1E, 0xFF, 0x23, 150.0), (0x0021, 0xFF, 0x18, 250.0), (0x0468, 0xFF, 0, 120.0)),
            max_frames=600, extra_frames=5, smooth=True, settle_transition=True,
        )
        t0 = time.perf_counter()
        hit_c9 = play_beam(sess, spec_c9, label="C9->B9")
        dt_c9 = time.perf_counter() - t0
        assert sess.snapshot().room_id == 0xB9 and sess.snapshot().hp >= s0.hp

        # Leg 2: 0xB9 -> 0xA9 (Cannonball Hall — naturally chained from C9!)
        spec_b9 = BeamSpec(
            indoors=True, room=0xB9,
            guide=(
                (4856, 6104), (4856, 6064), (4808, 6064), (4808, 6006),
                (4872, 6006), (4872, 5984), (4888, 5744), (4920, 5744),
                (4920, 5760), (4952, 5760), (4952, 5696), (4856, 5696), (4856, 5620),
            ),
            chords=WALK_CHORDS,
            goal="room_exit", goal_room=0xA9,
            chunk=6, width=104, per_cell=10, cell_size=16, tube=96.0, no_damage=True,
            max_frames=1000, extra_frames=6, smooth=True, settle_transition=True,
        )
        t1 = time.perf_counter()
        hit_b9 = play_beam(sess, spec_b9, label="B9->A9")
        dt_b9 = time.perf_counter() - t1
        assert sess.snapshot().room_id == 0xA9 and sess.snapshot().hp >= s0.hp

        # Leg 3: 0xA9 -> 0xAA (Big-Chest Hall -> East Wing — naturally chained from B9!)
        spec_a9 = BeamSpec(
            indoors=True, room=0xA9,
            guide=(
                (4856, 5592), (4856, 5472), (5016, 5472),
                (5024, 5439), (5057, 5435), (5056, 5372), (5096, 5372),
            ),
            chords=WALK_CHORDS + ("A", "R+A", "U+A"),
            goal="room_exit", goal_room=0xAA,
            chunk=6, width=96, per_cell=6, cell_size=16, tube=96.0, no_damage=True,
            reward=((0x12A36, 0xFF, 0, 150.0), (0x0468, 0xFF, 0, 400.0)),
            max_frames=600, extra_frames=6, smooth=True, settle_transition=True,
        )
        t2 = time.perf_counter()
        hit_a9 = play_beam(sess, spec_a9, label="A9->AA")
        dt_a9 = time.perf_counter() - t2
        end_snap = sess.snapshot()
        assert end_snap.room_id == 0xAA and end_snap.has_control and end_snap.hp >= s0.hp
        tape = sess.recorded_actions()
    finally:
        env.close()

    # Exact clean replay verification: ZERO restores, ZERO RAM writes!
    env_rep = make_alttp_env("Play_eog9_6")
    try:
        env_rep.reset()
        rep = ControllerSession(env_rep)
        rep.step_actions(tape, reason="clean_replay")
        rs = rep.snapshot()
        assert rep.rollout_restores == 0
        assert rep.frame_count == len(tape)
        assert rs.room_id == 0xAA and rs.has_control and rs.hp >= s0.hp
        print(
            f"\n[LIVE PROOF] C9->B9: {hit_c9.frames}f ({dt_c9:.2f}s) | "
            f"B9->A9: {hit_b9.frames}f ({dt_b9:.2f}s) | "
            f"A9->AA: {hit_a9.frames}f ({dt_a9:.2f}s) | "
            f"total={len(tape)}f clean_replay restores={rep.rollout_restores} hp={rs.hp}/{rs.max_hp}",
            flush=True,
        )
    finally:
        env_rep.close()


@pytest.mark.rom
@pytest.mark.skipif(not (_HAS_ROM and _HAS_A9_STATE), reason="Zelda3-Snes ROM or Dev_B9PowerOnA9_20261025 unavailable")
def test_live_rom_race_skill() -> None:
    env = make_alttp_env("Dev_B9PowerOnA9_20261025")
    try:
        env.reset()
        sess = ControllerSession(env)
        best_job, best_frames, clears = race(
            sess, _race_walk_north, [10, 20, 35, 50, 70], label="race_north", jobs=4,
        )
        assert best_job == 35
        assert best_frames == 35
        assert clears == 3
    finally:
        env.close()
