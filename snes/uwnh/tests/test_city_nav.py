from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

PROJECT_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = PROJECT_DIR.parent
for path in (ROOT_DIR, PROJECT_DIR):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from uwnh.uwnh_screens import Screen
from uwnh.city_nav import CityNavigator, ManagementMenuOption, MenuInfo, NavigationResult, PortMenuOption


class MockEnv:
    """Mock environment for testing."""
    
    def __init__(self):
        self.action_space = MagicMock()
        self.action_space.shape = [12]
        self._ram = bytearray(147456)
        self._frame = 0
        
    def step(self, action):
        self._frame += 1
        return None, 0, False, False, {}
    
    def get_ram(self):
        return bytes(self._ram)
    
    def reset(self):
        self._frame = 0
        return None, {}


class TestCityNavigatorBasics(unittest.TestCase):
    """Test CityNavigator basic functionality."""
    
    def test_create_navigator(self):
        env = MockEnv()
        nav = CityNavigator(env)
        self.assertEqual(nav.action_space_size, 12)
        self.assertIsNone(nav.last_menu_info)
    
    def test_make_action(self):
        env = MockEnv()
        nav = CityNavigator(env)
        
        # Test single button
        action = nav._make_action([0])
        self.assertEqual(action[0], 1)
        self.assertEqual(sum(action), 1)
        
        # Test multiple buttons
        action = nav._make_action([0, 3, 7])
        self.assertEqual(action[0], 1)
        self.assertEqual(action[3], 1)
        self.assertEqual(action[7], 1)
        self.assertEqual(sum(action), 3)
    
    def test_make_action_bounds(self):
        env = MockEnv()
        nav = CityNavigator(env)
        
        # Test out of bounds
        action = nav._make_action([100])
        self.assertEqual(sum(action), 0)  # Invalid index ignored


class TestMenuInfo(unittest.TestCase):
    """Test MenuInfo dataclass."""
    
    def test_menu_info_creation(self):
        info = MenuInfo(
            is_open=True,
            cursor_pos=2,
            menu_depth=1,
            option_count=9,
            current_option_name="Market",
            submenu_active=True
        )
        
        self.assertTrue(info.is_open)
        self.assertEqual(info.cursor_pos, 2)
        self.assertEqual(info.current_option_name, "Market")


class TestManagementMenuOption(unittest.TestCase):
    """Test ManagementMenuOption enum (X-button management menu)."""

    def test_option_values(self):
        self.assertEqual(ManagementMenuOption.FLEET, 0)
        self.assertEqual(ManagementMenuOption.CARGO, 1)
        self.assertEqual(ManagementMenuOption.CREW, 2)
        self.assertEqual(ManagementMenuOption.CHARACTER, 3)

    def test_option_names(self):
        from uwnh.city_nav import MENU_OPTION_NAMES
        self.assertEqual(MENU_OPTION_NAMES[ManagementMenuOption.FLEET], "Fleet")
        self.assertEqual(MENU_OPTION_NAMES[ManagementMenuOption.CARGO], "Cargo")

    def test_port_menu_option_alias_still_works(self):
        """PortMenuOption is kept as an alias for backwards compat."""
        self.assertIs(PortMenuOption, ManagementMenuOption)


class TestNavigationResult(unittest.TestCase):
    """Test NavigationResult."""
    
    def test_success_result(self):
        result = NavigationResult(
            success=True,
            screen=Screen.PORT_MENU,
            message="Menu opened",
            steps_taken=15
        )
        self.assertTrue(result.success)
        self.assertEqual(result.steps_taken, 15)
    
    def test_failure_result(self):
        result = NavigationResult(
            success=False,
            screen=Screen.DIALOGUE,
            message="Blocked by dialogue",
            steps_taken=0
        )
        self.assertFalse(result.success)
        self.assertEqual(result.screen, Screen.DIALOGUE)


class TestReadMenuInfo(unittest.TestCase):
    """Test reading menu information."""
    
    def test_read_menu_closed(self):
        env = MockEnv()
        nav = CityNavigator(env)
        
        # Simulate town state (no menu open)
        # menu_open at 0x0030 = 64 (town mode)
        env._ram[0x0030] = 64
        
        info = nav.read_menu_info()
        
        self.assertFalse(info.is_open)
        self.assertIsNone(info.cursor_pos)
    
    def test_read_menu_open(self):
        env = MockEnv()
        nav = CityNavigator(env)
        
        # Simulate menu open
        # menu_open at 0x0030 = 144 (menu mode)
        env._ram[0x0030] = 144
        env._ram[0x0052] = 15  # menu_indicator
        
        info = nav.read_menu_info()
        
        self.assertTrue(info.is_open)
        self.assertFalse(info.submenu_active)


@unittest.skip("Integration tests require actual game environment")
class TestCityNavigatorIntegration(unittest.TestCase):
    """Integration tests with real game - skipped in CI."""
    
    def test_open_port_menu_from_start(self):
        """Test opening menu from Start state."""
        pass
    
    def test_navigate_to_market(self):
        """Test navigating to Market option."""
        pass
    
    def test_enter_harbor(self):
        """Test entering Harbor from port menu."""
        pass


if __name__ == "__main__":
    unittest.main()
