"""Real-ROM acceptance test for EarthBound (USA v1.0) cold power-on opening route."""

from __future__ import annotations

from pathlib import Path

import pytest

from snes.earthbound.bot import OPENING_ROUTE, ROM_PATH, run_route

pytestmark = [pytest.mark.rom, pytest.mark.rom_smoke]


def test_opening_route_from_power_on(tmp_path: Path) -> None:
    if not ROM_PATH.is_file():
        pytest.skip(f"ROM not installed at {ROM_PATH}")
    report = run_route(OPENING_ROUTE, state=None, save_pins=False, output=tmp_path)
    assert report["ok"] is True
    assert report["state_loads"] == 0
    assert report["ram_writes"] == 0
    assert report["text_speed"] == 1
    assert report["piracy_flag"] == 0
    assert report["pajama_flag"] == 0
    assert report["onett_daybreak"] is True
    assert report["cracked_bat_equipped"] is True
    assert report["has_sound_stone"] is True
    assert report["starman_jr_defeated"] is True
    assert report["battles_won"] >= 1
    assert report["game_complete"] is False
    assert len(report["steps"]) == 36
    assert report["steps"][0]["id"] == "boot_new_game"
    assert report["steps"][-1]["id"] == "ExitPokeyDaybreak"
    assert all(s["passed"] for s in report["steps"])
