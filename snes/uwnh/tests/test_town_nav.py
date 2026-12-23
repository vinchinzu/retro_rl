"""Tests for the item catalog, clock fields, and menu cursor."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = PROJECT_DIR.parent
for path in (ROOT_DIR, PROJECT_DIR):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("SDL_SOFTWARE_RENDERER", "1")


from uwnh.rom_manager import GAME_ID, integration_ready
from uwnh.uwnh_state import read_state


def _has_real_retro() -> bool:
    """Check if stable_retro is actually installed (not the conftest stub)."""
    try:
        import stable_retro
        # The stub's make raises RuntimeError; real module has a proper make
        return hasattr(stable_retro, "__file__") and stable_retro.__file__ is not None
    except ImportError:
        return False


HAS_EMULATOR = _has_real_retro() and integration_ready()


def _make_env(state: str):
    from retro_harness.env import make_env

    return make_env(
        game=GAME_ID,
        state=state,
        game_dir=PROJECT_DIR,
        render_mode="rgb_array",
    )


def _state_exists(name: str) -> bool:
    return (
        PROJECT_DIR / "custom_integrations" / GAME_ID / f"{name}.state"
    ).exists()


# ---------------------------------------------------------------------------
# Unit tests (no emulator needed)
# ---------------------------------------------------------------------------


class TestItemTable(unittest.TestCase):
    """Test item name lookup."""

    def test_known_items(self) -> None:
        from uwnh.items import item_name

        self.assertEqual(item_name(0), "Dagger")
        self.assertEqual(item_name(24), "Telescope")
        self.assertEqual(item_name(99), "Treasure Chest")

    def test_unknown_item(self) -> None:
        from uwnh.items import item_name

        self.assertIn("???", item_name(255))

    def test_item_categories(self) -> None:
        from uwnh.items import WEAPON_IDS, ARMOR_IDS, NAV_TOOL_IDS

        self.assertEqual(len(list(WEAPON_IDS)), 16)
        self.assertEqual(len(list(ARMOR_IDS)), 4)
        self.assertEqual(len(list(NAV_TOOL_IDS)), 5)


class TestTimeFields(unittest.TestCase):
    """Test that time fields are in the confirmed schema."""

    def test_time_fields_in_schema(self) -> None:
        from uwnh.uwnh_state import CONFIRMED_ADDRESSES

        self.assertIn("calendar_year_offset", CONFIRMED_ADDRESSES)
        self.assertIn("calendar_month_zero", CONFIRMED_ADDRESSES)
        self.assertIn("calendar_day_zero", CONFIRMED_ADDRESSES)
        self.assertIn("calendar_half_hour", CONFIRMED_ADDRESSES)

    def test_time_hour_address(self) -> None:
        from uwnh.uwnh_state import CONFIRMED_ADDRESSES

        addr, dtype = CONFIRMED_ADDRESSES["calendar_half_hour"]
        self.assertEqual(addr, 0xE05D)  # WRAM 0xA05D -> env.get_ram() index 0xE05D (= WRAM + 0x4000)
        self.assertEqual(dtype, "u8")


class TestMenuCursorPos(unittest.TestCase):
    """Test that menu_cursor_pos is in schema with the correct address."""

    def test_in_schema(self) -> None:
        from uwnh.uwnh_state import CONFIRMED_ADDRESSES

        self.assertIn("menu_cursor_pos", CONFIRMED_ADDRESSES)

    def test_address_and_dtype(self) -> None:
        from uwnh.uwnh_state import CONFIRMED_ADDRESSES

        addr, dtype = CONFIRMED_ADDRESSES["menu_cursor_pos"]
        # WRAM 0xA237 → env.get_ram() index 0xE237 (= WRAM + 0x4000)
        self.assertEqual(addr, 0xE237)
        self.assertEqual(dtype, "u8")

    def test_cursor_from_save_states(self) -> None:
        """Verify cursor pos reads correctly from the SelectMenu state archive."""
        from uwnh.save_state_tools import SaveStateArchive

        path = PROJECT_DIR / "custom_integrations" / GAME_ID / "Lisbon_Dock_0600_SelectMenu.state"
        if not path.exists():
            self.skipTest("Lisbon_Dock_0600_SelectMenu.state not found")
        ram = SaveStateArchive.load(path).require_block("RAM")
        # Archive RAM is WRAM[0:0x20000]; cursor WRAM offset = 0xA237
        self.assertEqual(ram[0xA237], 0)  # cursor at position 0 (Save)


# ---------------------------------------------------------------------------
# Emulator-based tests (require ROM + states)
# ---------------------------------------------------------------------------


class TestTimeFromSaveStates(unittest.TestCase):
    """Verify time_hour via save state RAM dumps (no emulator needed)."""

    def _load_ram(self, name: str) -> bytes:
        from uwnh.save_state_tools import SaveStateArchive

        path = PROJECT_DIR / "custom_integrations" / GAME_ID / f"{name}.state"
        if not path.exists():
            self.skipTest(f"{name}.state not found")
        return SaveStateArchive.load(path).require_block("RAM")

    def test_start_hour_6(self) -> None:
        ram = self._load_ram("Start")
        self.assertEqual(ram[0x5EFA], 6)

    def test_lisbon_dock_0600_hour_6(self) -> None:
        ram = self._load_ram("Lisbon_Dock_0600")
        self.assertEqual(ram[0x5EFA], 6)

    def test_timbuktu_hour_2(self) -> None:
        ram = self._load_ram("timbuktu")
        self.assertEqual(ram[0x5EFA], 2)

    def test_timbuktu_2am_hour_2(self) -> None:
        ram = self._load_ram("timbuktu_2am")
        self.assertEqual(ram[0x5EFA], 2)

    def test_sail_egypt_hour_4(self) -> None:
        ram = self._load_ram("Sail_Egypt")
        self.assertEqual(ram[0x5EFA], 4)

    def test_bordeaux_hour_0(self) -> None:
        ram = self._load_ram("Bordeaux_Town_AfterDiscoveryPayout")
        self.assertEqual(ram[0x5EFA], 0)

    def test_day_counter_start_is_1(self) -> None:
        ram = self._load_ram("Start")
        self.assertEqual(ram[0x5EFC], 1)

    def test_day_counter_sail_egypt(self) -> None:
        ram = self._load_ram("Sail_Egypt")
        self.assertEqual(ram[0x5EFC], 49)


@unittest.skipUnless(HAS_EMULATOR, "stable_retro not installed or ROM not available")
class TestTimeFromStates(unittest.TestCase):
    """Verify real calendar/clock fields read correctly from known states."""

    def test_start_state_calendar(self) -> None:
        if not _state_exists("Start"):
            self.skipTest("Start state not available")
        env = _make_env("Start")
        try:
            env.reset()
            for _ in range(8):
                env.step([0] * env.action_space.shape[0])
            state = read_state(env.get_ram())
            self.assertEqual((state.year, state.month, state.day), (1522, 5, 17))
            self.assertEqual(state.time_hour, 9)
        finally:
            env.close()

    def test_lisbon_dock_0600_hour_6(self) -> None:
        if not _state_exists("Lisbon_Dock_0600"):
            self.skipTest("Lisbon_Dock_0600 state not available")
        env = _make_env("Lisbon_Dock_0600")
        try:
            env.reset()
            for _ in range(8):
                env.step([0] * env.action_space.shape[0])
            state = read_state(env.get_ram())
            self.assertEqual((state.year, state.month, state.day), (1522, 5, 22))
            self.assertEqual(state.time_hour, 6)
        finally:
            env.close()

    def test_timbuktu_calendar_and_2am(self) -> None:
        if not _state_exists("timbuktu") or not _state_exists("timbuktu_2am"):
            self.skipTest("timbuktu states not available")
        env = _make_env("timbuktu")
        try:
            env.reset()
            state = read_state(env.get_ram())
            self.assertEqual((state.year, state.month, state.day, state.time_hour), (1522, 11, 1, 17))
        finally:
            env.close()
        env = _make_env("timbuktu_2am")
        try:
            env.reset()
            state = read_state(env.get_ram())
            self.assertEqual((state.year, state.month, state.day, state.time_hour), (1522, 11, 2, 2))
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
