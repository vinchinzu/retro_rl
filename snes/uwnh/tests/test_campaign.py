"""The campaign composer, the character registry, and João's live runs."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from retro_harness.protocol import ActionResult, TaskResult, TaskStatus
from uwnh.campaign import CampaignBeat, ocean_voyage, run_beats, trade_loop
from uwnh.characters import CHARACTERS
from uwnh.map_config import PORT_BY_NAME
from uwnh.paths import GAME_ID, PROJECT_DIR
from uwnh.rom_manager import _state_path, integration_ready
from uwnh.sea_nav_tasks import WorldMapRouteTask
from uwnh.sea_nav_utils import _normalize_port_ref
from uwnh.uwnh_screens import is_controllable_town
from uwnh.uwnh_state import read_discoveries, read_state

STORY_CHAPTER, STORY_STAGE = 0x603C, 0x603D


@pytest.mark.parametrize("character", CHARACTERS.values(), ids=lambda c: c.id)
def test_character_is_well_formed(character) -> None:
    beats = [b for seg in character.segments for b in seg.build()]
    ids = [b.id for b in beats]
    assert len(ids) == len(set(ids)), "beat ids name checkpoints, so they must be unique"
    assert character.segments[0].entry is None and beats[0].id == "boot"
    assert all(callable(getattr(b.task, m)) for b in beats for m in ("reset", "step", "can_start"))
    ports = {_normalize_port_ref(name) for name in PORT_BY_NAME}
    assert {_normalize_port_ref(b.task.target_port_ref) for b in beats if isinstance(b.task, WorldMapRouteTask) and b.task.explicit_target_xy is None} <= ports
    # The story only moves forward, both between segments and between beats.
    points = [p for seg in character.segments for p in (seg.entry, *(b.story for b in seg.build())) if p]
    assert points == sorted(points)


def test_character_slice() -> None:
    joao = CHARACTERS["joao"]
    assert [s.id for s in joao.slice(last="ch1")] == ["opening", "ch1"]
    assert joao.slice() == joao.segments
    with pytest.raises(ValueError):
        joao.slice("ch1", "opening")
    with pytest.raises(KeyError):
        joao.slice("nope")


def test_shared_builders() -> None:
    voyage = ocean_voyage(("madeira", "san jorge"), tag="t")
    assert [b.id for b in voyage] == ["t_depart_to_madeira", "t_sail_madeira", "t_depart_to_san_jorge", "t_sail_san_jorge"]
    assert voyage[0].task.supply_all
    mended = ocean_voyage(("madeira",), tag="t", refit=True)
    assert [b.id for b in mended[2:]] == ["t_repair_madeira_open", "t_repair_madeira", "t_hire_madeira_open", "t_hire_madeira"]
    ram = np.zeros(0x20000, dtype=np.uint8)
    ram[0x81E6] = 99
    assert not any(b.skip_if and b.skip_if(ram) for b in mended)
    ram[0x81E6] = 100
    assert [bool(b.skip_if and b.skip_if(ram)) for b in mended] == [False] * 4 + [True] * 2
    assert len(trade_loop("athens", "Art", "istanbul", "Carpet")) == 10
    assert len(trade_loop("athens", "Art", "istanbul", "Carpet", cycles=2, sell_final=False)) == 16


class _FakeEnv:
    """Steps through a scripted list of ``(chapter, stage)`` story points."""

    def __init__(self, points) -> None:
        self.ram = np.zeros(0x20000, dtype=np.uint8)
        self.points = list(points)
        self._load()

    def _load(self) -> None:
        self.ram[STORY_CHAPTER], self.ram[STORY_STAGE] = self.points.pop(0)

    def get_ram(self):
        return self.ram

    def step(self, _action):
        self._load()
        return None, 0, False, False, {}


class _CountTask:
    name = "count"

    def __init__(self, frames: int) -> None:
        self.frames = frames

    def reset(self, _world) -> None:
        self.left = self.frames

    def can_start(self, _world) -> bool:
        return True

    def step(self, _world) -> TaskResult:
        if self.left == 0:
            return TaskResult(status=TaskStatus.SUCCESS)
        self.left -= 1
        return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=np.zeros(12, dtype=np.int8), reason=""))


def test_runner_checks_story_and_catches_game_over() -> None:
    beat = CampaignBeat("b", "", _CountTask(1), story=(3, 7))
    assert run_beats(_FakeEnv([(3, 6), (3, 7)]), None, {}, [beat])[-1].ok
    missed = run_beats(_FakeEnv([(3, 6), (3, 6)]), None, {}, [beat, replace(beat, id="never")])
    assert len(missed) == 1 and "expected (3, 7)" in missed[0].reason
    # A lost battle resets to the attract demo, whose sea and towns look playable.
    lost = run_beats(_FakeEnv([(3, 10), (1, 2)]), None, {}, [replace(beat, story=None)])
    assert not lost[-1].ok and "game over" in lost[-1].reason


def test_runner_skips_beats_with_nothing_left_to_do() -> None:
    beat = CampaignBeat("again", "", _CountTask(1), skip_if=lambda ram: ram[STORY_STAGE] >= 12)
    assert not run_beats(_FakeEnv([(3, 12)]), None, {}, [beat])
    assert [r.beat.id for r in run_beats(_FakeEnv([(3, 11), (3, 11)]), None, {}, [beat])] == ["again"]


def test_runner_stops_when_the_ship_is_lost(monkeypatch) -> None:
    # Sinking leaves the story point and position untouched; only the title screen shows it.
    monkeypatch.setattr("uwnh.campaign._at_title", lambda ram: True)
    sunk = run_beats(_FakeEnv([(5, 0)] * 500), None, {}, [CampaignBeat("b", "", _CountTask(400))])
    assert not sunk[-1].ok and "title screen" in sunk[-1].reason and sunk[-1].frames < 100


def _run(state: str, beats):
    from retro_harness.env import make_env

    if not integration_ready() or (state != "NONE" and not _state_path(state).exists()):
        pytest.skip(f"ROM or {state} not present")
    env = make_env(game=GAME_ID, state=state, game_dir=PROJECT_DIR, render_mode="rgb_array")
    seen = {}
    try:
        obs, info = env.reset()
        results = run_beats(env, obs, info, beats, on_beat=lambda r: seen.__setitem__(r.beat.id, (read_state(env.get_ram()), read_discoveries(env.get_ram()))))
    finally:
        env.close()
    assert results[-1].ok, f"{results[-1].beat.id}: {results[-1].reason}"
    return seen


@pytest.mark.rom
def test_power_on_to_first_report() -> None:
    joao = CHARACTERS["joao"]
    seen = _run("NONE", [b for seg in joao.slice(last="ch1") for b in seg.build()])
    assert 3 in seen["ch0_equip_rapier"][0].equipped_items
    assert 52 in seen["ch0_christiana_tiara"][0].items
    assert seen["ch0_sell_tiara"][0].gold == 3500
    ship = seen["ch0_remodel_hermes"][0].fleet[0]
    assert (ship.crew_capacity, ship.cargo_capacity) == (20, 100)
    end, discoveries = seen["ch1_report_bordeaux"]
    assert end.port_rom_index == 27 and is_controllable_town(end)
    assert end.adventure_fame == 130 and end.gold >= 4900
    assert discoveries[0].reported


@pytest.mark.rom
@pytest.mark.parametrize("refit", [False, True])
def test_power_on_round_trip(refit) -> None:
    from uwnh.campaign import boot_beat
    from uwnh.characters.joao import BOOT, lisbon_setup

    beats = [
        boot_beat(BOOT),
        *lisbon_setup(equip_rapier=False, fund_and_remodel=refit),
        *ocean_voyage(("seville", "lisbon"), tag="trip", supply_all=False, min_food=300, min_water=300),
    ]
    seen = _run("NONE", beats)
    assert seen["trip_sail_seville"][0].port_rom_index == 1
    end = seen["trip_sail_lisbon"][0]
    assert end.port_rom_index == 0 and is_controllable_town(end)


@pytest.mark.rom
def test_trade_loop_profits() -> None:
    seen = _run("sail_to_athens", trade_loop("athens", "Art", "istanbul", "Carpet", buy_quantity=50))
    assert seen["athens_final_sell"][0].gold > 29720 + 3000
