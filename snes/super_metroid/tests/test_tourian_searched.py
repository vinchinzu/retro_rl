"""Searched Tourian rows 320-327: leg specs, the red hatch run and the profile. No emulator."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np

from super_metroid.paths import GAME_DIR
from super_metroid.routes.kpdr.tourian import searched
from super_metroid.splice.route_policy import resolve_skill

_A_BUTTON, _SELECT, _X = 8, 2, 9


def test_legs_start_at_the_room_entry() -> None:
    entries = {
        "HOPPER_WEST": (361, 95),
        "DUST_WEST": (471, 142),
        "BIG_BOY_EXIT": (435, 179),
        "SEAWEED_DOWN": (216, 125),
        "RECHARGE_EXIT": (75, 171),
        "SEAWEED_APPROACH": (39, 395),
        "EYE_APPROACH": (39, 141),
    }
    for name, (x, y) in entries.items():
        specs = getattr(searched, name)
        for spec in specs if isinstance(specs, tuple) else (specs,):
            gx, gy = spec.guide[0]
            assert abs(gx - x) <= 8 and abs(gy - y) <= 8, name
    # A shot on the way to the eye would waste the selected Super.
    assert not any("X" in chord for spec in searched.EYE_APPROACH for chord in spec.chords)


def test_red_hatch_run_selects_a_super_and_fires_it_once(monkeypatch) -> None:
    pressed: list[np.ndarray] = []
    monkeypatch.setattr(searched, "wait_ordinary_room", lambda *_a, **_k: None)

    class Session:
        state = SimpleNamespace(
            room_id=searched.ROOM_SEAWEED, game_state=8, door_transition=0, samus_x=180, selected_item=0
        )

        def step(self, action, _reason):
            pressed.append(action)
            state = self.state
            selects = sum(int(a[_SELECT]) for a in pressed)
            state.selected_item = min(selects, 2)
            state.samus_x += 2
            if state.samus_x >= 236:
                state.room_id = searched.ROOM_EYE_DOOR
            return state

    searched._red_hatch(Session(), (178, 200, 4))
    shots = [i for i, a in enumerate(pressed) if a[_X]]
    assert len(shots) == 1
    assert sum(int(a[_SELECT]) for a in pressed[: shots[0]]) == 2
    assert sum(int(a[_A_BUTTON]) for a in pressed) == 4


def test_v11_replays_no_tape_from_hopper_to_the_eye_door() -> None:
    profile = json.loads((GAME_DIR / "policies/route_profiles/v11_mainline.json").read_text())
    covered: set[int] = set()
    for rule in profile["rules"]:
        if rule.get("enabled", True) and 320 <= rule["start_row"] <= 327:
            assert rule["mode"] == "skill", rule["rule_id"]
            resolve_skill(rule["target"])
            covered.update(range(rule["start_row"], rule["end_row"] + 1))
    assert covered == set(range(320, 328))
