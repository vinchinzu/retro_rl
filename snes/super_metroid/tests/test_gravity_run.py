"""Searched Wrecked Ship to Gravity legs: no emulator."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from super_metroid.routes import controller_common
from super_metroid.routes.kpdr.wrecked_ship import gravity_run
from super_metroid.routes.skills import beam
from super_metroid.routes.skills.beam import BeamSpec, ClearSpec


def test_block_words_address_level_data_row_major() -> None:
    watch, reward = gravity_run._blocks(80, ((66, 12),), 80.0)
    word = 0x10002 + 2 * (12 * 80 + 66)
    assert watch == ((word, 0x1000),)
    assert reward == ((word, 0x1000, 0, 80.0),)
    assert gravity_run._open_words(80, ((66, 12),)) == ((word, 0x1000, 0),)


def test_goal_words_must_all_hold() -> None:
    ram = bytearray(0x20000)
    env = SimpleNamespace(data=SimpleNamespace(memory=SimpleNamespace(blocks={0x7E0000: ram})))
    spec = BeamSpec(
        room=1, guide=((0, 0), (1, 0)), chords=("-",), goal_x=(0, 1), goal_y=(0, 1),
        goal_words=((0x10, 1, 7), (0x20, 0x1000, 0)),
    )
    ram[0x10] = 7
    assert beam._words_hold(env, spec)
    ram[0x21] = 0xC0  # that block is a shot block again
    assert not beam._words_hold(env, spec)


def test_damage_budget_drops_paths_that_lose_too_much(monkeypatch) -> None:
    def feat(energy: int) -> dict:
        return {"x": 10, "y": 0, "gs": 8, "room": 1, "E": energy, "pose": 0, "vdir": 0, "mx": 0,
                "spd": 0.0, "yspd": 0.0}

    class Pool:
        """Two chords from the start: a fast one costing 40, a slow one costing 30."""

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def apply(self, _fn, _args):
            return feat(100)

        def map(self, _fn, jobs):
            return [(key, blob, [(0, 1, feat(60), footing), (1, 2, feat(70), footing)])
                    for key, blob, _last, footing in jobs]

    context = SimpleNamespace(Pool=lambda *_a, **_kw: Pool())
    monkeypatch.setattr(beam.multiprocessing, "get_context", lambda *_: context)
    spec = BeamSpec(
        room=1, guide=((0, 0), (20, 0)), chords=("-", "R"), goal_x=(0, 20), goal_y=(0, 1),
        extra_frames=0,
    )
    assert [hit.energy for hit in beam.beam_search(b"", spec)] == [60, 70]
    assert [hit.energy for hit in beam.beam_search(b"", replace(spec, max_damage=35))] == [70]


def _room(x: int, killed: int, hps: tuple[tuple[int, int], ...], ammo=(299, 6, 2, 5)) -> dict:
    return {
        "x": x, "y": 190, "have": ammo, "selected": 0, "charge": 0, "killed": killed, "need": 2,
        "foes": tuple((slot, hp, ex, 100) for slot, (hp, ex) in enumerate(hps)),
    }


def test_clear_score_values_damage_then_the_walk_back_to_the_door() -> None:
    spec = ClearSpec(room=1, targets=(0xEB3F,), exit_x=0)
    start = _room(1000, 0, ((360, 1400), (250, 500)))
    score = lambda node: beam._clear_score(spec, node, start)
    assert score(_room(1000, 0, ((180, 1400), (250, 500)))) > score(start)
    # Closing on the far target before it dies beats walking away from it.
    assert score(_room(1304, 0, ((360, 1400), (250, 500)))) > score(_room(700, 0, ((360, 1400), (250, 500))))
    # Once the count is met only the door matters.
    done = ((0, 0), (0, 0))
    assert score(_room(100, 2, done)) > score(_room(900, 2, done))
    # A Super spent costs less than the damage it deals.
    assert score(_room(1000, 0, ((60, 1400), (250, 500)), ammo=(299, 6, 1, 5))) > score(start)


def test_attic_leaves_with_the_ammo_the_rows_back_press_select_past() -> None:
    spec = gravity_run.ATTIC_CLEAR
    assert spec.keep == (0, 1, 0)  # a Super never spent, so Select still passes three weapons
    assert all(floor <= leave for floor, leave in zip(spec.keep, spec.reserve))


def test_item_box_waits_for_the_box_then_the_suit(monkeypatch) -> None:
    handler = iter([0xE695, 0xE695, 0xE713, 0xE713, 0xE695])
    pressed: list[tuple[str, ...]] = []
    session = SimpleNamespace(env=None, frame=0, state=None)

    def hold(live, frames, *buttons, reason=""):
        pressed.append(buttons)
        live.frame += 1

    monkeypatch.setattr(controller_common, "read_wram_u16", lambda _env, _addr: next(handler))
    monkeypatch.setattr(controller_common, "hold", hold)
    closed = controller_common.wait_item_box(session, label="t")
    assert closed == 2 and session.frame == 3
    assert pressed == [("A",), (), ()]


def test_item_box_that_never_closes_is_an_error(monkeypatch) -> None:
    session = SimpleNamespace(env=None, frame=0, state=None)
    monkeypatch.setattr(controller_common, "read_wram_u16", lambda _env, _addr: 0xE695)
    monkeypatch.setattr(controller_common, "hold", lambda live, *_a, **_kw: None)
    with pytest.raises(TimeoutError, match="never closed"):
        controller_common.wait_item_box(session, label="t")


def test_aim_error_is_the_distance_to_a_firing_line() -> None:
    assert beam._aim_error(120, 0) == 0  # level
    assert beam._aim_error(80, -80) == 0  # diagonal
    assert beam._aim_error(3, -90) == 3  # straight up
    assert beam._aim_error(3, 90) == 87  # nothing fires straight down at a stand
