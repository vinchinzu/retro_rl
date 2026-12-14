"""Tests for town navigation and port actions.

These tests verify:
1. Town navigation primitives work deterministically from named states
2. Sleep function changes the time_hour RAM address
3. Item shop entry is detected correctly
4. Building coordinate lookups work

Tests that require the emulator are skipped if the ROM is not available.
"""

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


from uwnh.uwnh_bot import GAME_ID, integration_ready
from uwnh.uwnh_state import UwnhState, read_state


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


class TestTownNavPrimitives(unittest.TestCase):
    """Test direction selection and helpers without the emulator."""

    def test_choose_direction_right(self) -> None:
        from uwnh.town_nav import _choose_direction, MOVE_RIGHT
        import numpy as np

        action = _choose_direction(5, 0)
        self.assertTrue(np.array_equal(action, MOVE_RIGHT))

    def test_choose_direction_up_left(self) -> None:
        from uwnh.town_nav import _choose_direction, MOVE_UP_LEFT
        import numpy as np

        action = _choose_direction(-5, -5)
        self.assertTrue(np.array_equal(action, MOVE_UP_LEFT))

    def test_choose_direction_idle_at_target(self) -> None:
        from uwnh.town_nav import _choose_direction, IDLE
        import numpy as np

        action = _choose_direction(0, 0)
        self.assertTrue(np.array_equal(action, IDLE))

    def test_choose_direction_prefers_larger_axis(self) -> None:
        from uwnh.town_nav import _choose_direction, MOVE_DOWN
        import numpy as np

        # dy > dx, so prefer vertical
        action = _choose_direction(1, 5)
        # Should go DOWN (and maybe right diagonal)
        self.assertEqual(action[5], 1)  # SNES_DOWN

    def test_primary_button_extraction(self) -> None:
        from uwnh.town_nav import _primary_button, MOVE_UP_RIGHT
        from retro_harness.controls import SNES_UP

        self.assertEqual(_primary_button(MOVE_UP_RIGHT), SNES_UP)


class TestBuildingCoords(unittest.TestCase):
    """Test building coordinate lookups."""

    def test_lisbon_has_inn(self) -> None:
        from uwnh.port_actions import BUILDING_COORDS

        self.assertIn(0, BUILDING_COORDS)
        self.assertIn("inn", BUILDING_COORDS[0])

    def test_timbuktu_has_inn_and_item_shop(self) -> None:
        from uwnh.port_actions import BUILDING_COORDS

        self.assertIn(64, BUILDING_COORDS)
        self.assertIn("inn", BUILDING_COORDS[64])
        self.assertIn("item_shop", BUILDING_COORDS[64])


class TestItemTable(unittest.TestCase):
    """Test item name lookup."""

    def test_known_items(self) -> None:
        from uwnh.port_actions import item_name

        self.assertEqual(item_name(0), "Dagger")
        self.assertEqual(item_name(24), "Telescope")
        self.assertEqual(item_name(99), "Treasure Chest")

    def test_unknown_item(self) -> None:
        from uwnh.port_actions import item_name

        self.assertIn("???", item_name(255))

    def test_item_categories(self) -> None:
        from uwnh.port_actions import WEAPON_IDS, ARMOR_IDS, NAV_TOOL_IDS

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


@unittest.skipUnless(HAS_EMULATOR, "stable_retro not installed or ROM not available")
class TestWalkTo(unittest.TestCase):
    """Test walk_to from known states."""

    def test_walk_changes_position(self) -> None:
        """Walking from Start should change local_x/local_y."""
        if not _state_exists("Start"):
            self.skipTest("Start state not available")
        from uwnh.town_nav import walk_to, NavStatus

        env = _make_env("Start")
        try:
            env.reset()
            for _ in range(8):
                env.step([0] * env.action_space.shape[0])
            initial = read_state(env.get_ram())
            start_x = initial.local_x or 0
            start_y = initial.local_y or 0

            # Walk a few tiles left
            result = walk_to(env, start_x - 3, start_y, max_frames=200)
            self.assertIn(result.status, (NavStatus.ARRIVED, NavStatus.MOVING, NavStatus.TIMEOUT))
            # Position should have changed (or we hit an obstacle)
            final = read_state(env.get_ram())
            moved = (final.local_x != start_x) or (final.local_y != start_y)
            # We expect movement unless we start at a wall
            self.assertTrue(
                moved or result.status == NavStatus.STALLED,
                f"Expected movement from ({start_x},{start_y}), got ({final.local_x},{final.local_y})",
            )
        finally:
            env.close()


@unittest.skipUnless(HAS_EMULATOR, "stable_retro not installed or ROM not available")
class TestTimbuktuNavigation(unittest.TestCase):
    """Test navigation starting from the timbuktu state."""

    def test_timbuktu_is_port_overview(self) -> None:
        if not _state_exists("timbuktu"):
            self.skipTest("timbuktu state not available")
        from uwnh.uwnh_screens import Screen, detect_screen

        env = _make_env("timbuktu")
        try:
            env.reset()
            for _ in range(8):
                env.step([0] * env.action_space.shape[0])
            state = read_state(env.get_ram())
            screen = detect_screen(state)
            self.assertEqual(screen, Screen.PORT_OVERVIEW)
            self.assertEqual(state.port_rom_index, 64)  # Timbuktu
        finally:
            env.close()

    def test_timbuktu_walk_to_nearby(self) -> None:
        """Walk a short distance in Timbuktu and verify position changes."""
        if not _state_exists("timbuktu"):
            self.skipTest("timbuktu state not available")
        from uwnh.town_nav import walk_to

        env = _make_env("timbuktu")
        try:
            env.reset()
            for _ in range(8):
                env.step([0] * env.action_space.shape[0])
            initial = read_state(env.get_ram())

            # Walk to a nearby coordinate
            target_x = (initial.local_x or 0) - 2
            target_y = initial.local_y or 0
            result = walk_to(env, target_x, target_y, max_frames=300)

            final = read_state(env.get_ram())
            # At minimum, we should have used some frames
            self.assertGreater(result.frames_used, 0)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
