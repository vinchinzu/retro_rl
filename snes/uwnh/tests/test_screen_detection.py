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

from retro_harness.env import make_env
from uwnh.rom_manager import GAME_ID, integration_ready
from uwnh.uwnh_screens import (
    Screen,
    ScreenInfo,
    detect_screen,
    detect_screen_detailed,
    wait_for_screen,
    get_transition_hint,
    CANONICAL_STATES,
)
from uwnh.uwnh_state import UwnhState, read_state


class TestScreenDetection(unittest.TestCase):
    """Test screen detection logic."""
    
    def test_dialogue_wins_over_other_flags(self) -> None:
        state = UwnhState(dialog_active=1, menu_open=1, quantity_active=1, port_id=7)
        self.assertEqual(detect_screen(state), Screen.DIALOGUE)
    
    def test_quantity_prompt_wins_over_menu(self) -> None:
        state = UwnhState(quantity_active=1, menu_open=1, menu_depth=2)
        self.assertEqual(detect_screen(state), Screen.QUANTITY_PROMPT)
    
    def test_submenu_requires_menu_depth(self) -> None:
        state = UwnhState(menu_open=1, menu_depth=1)
        self.assertEqual(detect_screen(state), Screen.SUBMENU)
    
    def test_port_menu_without_depth(self) -> None:
        state = UwnhState(menu_open=1, menu_depth=0)
        self.assertEqual(detect_screen(state), Screen.PORT_MENU)
    
    def test_port_overview_uses_port_id(self) -> None:
        state = UwnhState(port_id=12)
        self.assertEqual(detect_screen(state), Screen.PORT_OVERVIEW)
    
    def test_world_map_with_port_id_255(self) -> None:
        state = UwnhState(port_id=255)
        self.assertEqual(detect_screen(state), Screen.WORLD_MAP)
    
    def test_unknown_without_signals(self) -> None:
        state = UwnhState()
        self.assertEqual(detect_screen(state), Screen.UNKNOWN)
    
    def test_dialogue_with_zero_values(self) -> None:
        # Test that dialog_active=0 doesn't trigger dialogue
        state = UwnhState(dialog_active=0, menu_open=1)
        self.assertEqual(detect_screen(state), Screen.PORT_MENU)

    def test_select_system_menu_signature(self) -> None:
        state = UwnhState(
            game_mode=0x40,
            menu_indicator=0x50,
            menu_depth=0x90,
            port_id=0x05,
        )
        self.assertEqual(detect_screen(state), Screen.SYSTEM_MENU)

    def test_start_world_map_overlay_signature(self) -> None:
        state = UwnhState(
            game_mode=0x78,
            menu_indicator=0x10,
            menu_depth=0,
        )
        self.assertEqual(detect_screen(state), Screen.WORLD_MAP_OVERLAY)


class TestScreenInfo(unittest.TestCase):
    """Test detailed screen detection."""
    
    def test_detect_screen_detailed_returns_info(self) -> None:
        state = UwnhState(dialog_active=1, menu_open=1)
        info = detect_screen_detailed(state)
        
        self.assertEqual(info.screen, Screen.DIALOGUE)
        self.assertFalse(info.stable)  # No history provided
        self.assertGreater(len(info.reasons), 0)
        # Confidence is 0.7 when not stable, 1.0 only when stable for dialogue
        self.assertEqual(info.confidence, 0.7)
    
    def test_detect_screen_detailed_with_history(self) -> None:
        state = UwnhState(port_id=5)
        history = [Screen.PORT_OVERVIEW, Screen.PORT_OVERVIEW, Screen.PORT_OVERVIEW]
        info = detect_screen_detailed(state, history)
        
        self.assertEqual(info.screen, Screen.PORT_OVERVIEW)
        self.assertTrue(info.stable)
        self.assertEqual(info.confidence, 1.0)
    
    def test_confidence_for_unknown(self) -> None:
        state = UwnhState()
        info = detect_screen_detailed(state)
        
        self.assertEqual(info.screen, Screen.UNKNOWN)
        self.assertEqual(info.confidence, 0.0)
    
    def test_confidence_for_unstable(self) -> None:
        state = UwnhState(menu_open=1, menu_depth=1)
        history = [Screen.PORT_MENU, Screen.SUBMENU]  # Inconsistent
        info = detect_screen_detailed(state, history)
        
        self.assertEqual(info.screen, Screen.SUBMENU)
        self.assertFalse(info.stable)
        # Confidence is 0.6 for generic SUBMENU (not a specific submenu type)
        self.assertEqual(info.confidence, 0.6)


class TestTransitionHints(unittest.TestCase):
    """Test screen transition hints."""
    
    def test_known_transition_hint(self) -> None:
        hint = get_transition_hint(Screen.PORT_OVERVIEW, Screen.PORT_MENU)
        self.assertIsNotNone(hint)
        self.assertIsInstance(hint, str)
        if hint:
            self.assertIn("X", hint)
    
    def test_unknown_transition_hint(self) -> None:
        hint = get_transition_hint(Screen.UNKNOWN, Screen.BATTLE)
        self.assertIsNone(hint)
    
    def test_dialog_dismiss_hint(self) -> None:
        hint = get_transition_hint(Screen.DIALOGUE, Screen.PORT_OVERVIEW)
        self.assertIsNotNone(hint)
        self.assertIsInstance(hint, str)
        if hint:
            self.assertIn("dismiss", hint.lower())


class TestCanonicalStates(unittest.TestCase):
    """Test canonical state mappings."""
    
    def test_canonical_states_not_empty(self) -> None:
        self.assertGreater(len(CANONICAL_STATES), 0)
    
    def test_start_state_mapped(self) -> None:
        self.assertIn(Screen.PORT_OVERVIEW, CANONICAL_STATES)
    
    def test_port_menu_mapped(self) -> None:
        self.assertIn(Screen.PORT_MENU, CANONICAL_STATES)

    def test_system_menu_mapped(self) -> None:
        self.assertIn(Screen.SYSTEM_MENU, CANONICAL_STATES)

    def test_world_map_overlay_mapped(self) -> None:
        self.assertIn(Screen.WORLD_MAP_OVERLAY, CANONICAL_STATES)


class TestWaitForScreen(unittest.TestCase):
    """Test wait_for_screen functionality."""
    
    def test_wait_immediate_match(self) -> None:
        call_count = 0
        
        def mock_get_state():
            nonlocal call_count
            call_count += 1
            return UwnhState(port_id=5)
        
        success, screen = wait_for_screen(
            mock_get_state,
            Screen.PORT_OVERVIEW,
            timeout_frames=10,
            required_stable_frames=1,
        )
        
        self.assertTrue(success)
        self.assertEqual(screen, Screen.PORT_OVERVIEW)
    
    def test_wait_timeout(self) -> None:
        def mock_get_state():
            return UwnhState(port_id=5)  # Always PORT_OVERVIEW
        
        success, screen = wait_for_screen(
            mock_get_state,
            Screen.WORLD_MAP,  # Target we won't reach
            timeout_frames=5,
        )
        
        self.assertFalse(success)
        self.assertEqual(screen, Screen.PORT_OVERVIEW)
    
    def test_wait_interrupted_by_dialog(self) -> None:
        dialog_frame = 3
        frame_count = 0
        
        def mock_get_state():
            nonlocal frame_count
            frame_count += 1
            if frame_count >= dialog_frame:
                return UwnhState(dialog_active=1)
            return UwnhState(port_id=5)
        
        success, screen = wait_for_screen(
            mock_get_state,
            Screen.WORLD_MAP,
            timeout_frames=10,
        )
        
        self.assertFalse(success)
        self.assertEqual(screen, Screen.DIALOGUE)


class TestNoncanonicalBranches(unittest.TestCase):
    """Regression tests for screens reachable from existing anchors.

    These use synthetic UwnhState objects built from known RAM signatures
    (BranchAnchors in xmenu_tasks.py) to verify the screen classifier
    handles intermediate/transition states correctly.
    """

    def test_seville_market_desk_is_market_menu(self):
        """Market desk state (game_mode=0x3C, indicator=0x55) → MARKET_MENU."""
        state = UwnhState(
            game_mode=0x3C, menu_indicator=0x55,
            local_y=9, indoor_x=10, port_id=0xC8,
        )
        self.assertEqual(detect_screen(state), Screen.MARKET_MENU)

    def test_seville_price_list_is_market_menu(self):
        """Price list (game_mode=0x00, indicator=0x0F, port_id=0xC8) → MARKET_MENU."""
        state = UwnhState(
            game_mode=0x00, menu_indicator=0x0F,
            port_id=0xC8, local_y=9, indoor_x=10,
        )
        self.assertEqual(detect_screen(state), Screen.MARKET_MENU)

    def test_istanbul_market_choice_menu_is_market_menu(self):
        """Static-choice market menu (Buy/Sell/Invest/Rate) → MARKET_MENU."""
        state = UwnhState(
            game_mode=0x00,
            menu_indicator=0x50,
            menu_depth=0x78,
            port_rom_index=2,
            local_y=9,
            indoor_x=7,
        )
        self.assertEqual(detect_screen(state), Screen.MARKET_MENU)

    def test_fish_quantity_prompt_is_quantity(self):
        """Seville fish quantity (game_mode=0x08, indicator=0x10, depth=3) → QUANTITY_PROMPT."""
        state = UwnhState(
            game_mode=0x08, menu_indicator=0x10,
            menu_depth=3, local_y=9, indoor_x=10,
            quantity_active=1,
        )
        self.assertEqual(detect_screen(state), Screen.QUANTITY_PROMPT)

    def test_lisbon_harbor_supply_is_harbor(self):
        """Lisbon harbor supply (port_id=0x64, indoor_x=7, local_y=8) → HARBOR_MENU."""
        state = UwnhState(
            game_mode=0x00, menu_indicator=0x0F,
            port_id=0x64, local_y=8, indoor_x=7,
        )
        self.assertEqual(detect_screen(state), Screen.HARBOR_MENU)

    def test_athens_harbor_departure_menu_is_harbor(self):
        """Athens Sail/Supply menu (port_id=0x03, depth=0xA0) → HARBOR_MENU."""
        state = UwnhState(
            game_mode=0x00,
            menu_indicator=0x50,
            menu_depth=0xA0,
            port_id=0x03,
            local_y=8,
            indoor_x=5,
        )
        self.assertEqual(detect_screen(state), Screen.HARBOR_MENU)

    def test_lisbon_bar_hire_is_quantity_or_bar(self):
        """Bar hire prompt (game_mode=0x08, indicator=0x10, depth=3) → QUANTITY_PROMPT."""
        state = UwnhState(
            game_mode=0x08, menu_indicator=0x10,
            menu_depth=3, local_y=6, indoor_x=5,
            quantity_active=1,
        )
        # The hire prompt is a quantity-style prompt, so QUANTITY_PROMPT takes precedence
        self.assertEqual(detect_screen(state), Screen.QUANTITY_PROMPT)

    def test_lisbon_inn_checkout_is_inn(self):
        """Inn checkout (port_id=0x2F, indoor_x=4, local_y=10) → INN_MENU."""
        state = UwnhState(
            game_mode=0x00, menu_indicator=0x0F,
            port_id=0x2F, local_y=10, indoor_x=4,
        )
        self.assertEqual(detect_screen(state), Screen.INN_MENU)

    def test_lisbon_inn_save_prompt_is_inn(self):
        """Inn save prompt (indicator=0x50, port_id=0x02) → INN_MENU."""
        state = UwnhState(
            game_mode=0x00, menu_indicator=0x50,
            port_id=0x02, local_y=10, indoor_x=4,
        )
        self.assertEqual(detect_screen(state), Screen.INN_MENU)

    def test_bank_dialogue_is_dialogue(self):
        """Bank clerk dialogue (game_mode=0x90, flag_alt=0, indicator=0x0F) → DIALOGUE."""
        state = UwnhState(
            game_mode=0x90, menu_indicator=0x0F,
            menu_flag_alt=0, port_id=0x2C, local_y=9, indoor_x=7,
        )
        self.assertEqual(detect_screen(state), Screen.DIALOGUE)

    def test_shipyard_dialogue_is_dialogue(self):
        """Shipyard dialogue (same RAM signature pattern as bank) → DIALOGUE."""
        state = UwnhState(
            game_mode=0x90, menu_indicator=0x0F,
            menu_flag_alt=0, port_id=0x20, local_y=9, indoor_x=7,
        )
        self.assertEqual(detect_screen(state), Screen.DIALOGUE)

    def test_guild_menu_with_correct_signature(self):
        """Guild menu (port_id=0x03, indoor_x=11, local_y=7, indicator=0x50) → GUILD_MENU."""
        state = UwnhState(
            game_mode=0x00, menu_indicator=0x50,
            port_id=0x03, local_y=7, indoor_x=11,
        )
        self.assertEqual(detect_screen(state), Screen.GUILD_MENU)


class TestCanonicalStateClassification(unittest.TestCase):
    """Verify RAM-only classification on real published states when available."""

    _EXPECTED = {
        "Start": Screen.PORT_OVERVIEW,
        "Lisbon_Dock_0600": Screen.PORT_OVERVIEW,
        "Lisbon_Dock_0600_HighGold": Screen.PORT_OVERVIEW,
        "Lisbon_Dock_0600_SelectMenu": Screen.SYSTEM_MENU,
        "Lisbon_Dock_0600_AfterFieldSave": Screen.PORT_OVERVIEW,
        "PortMenu_Lisbon": Screen.PORT_MENU,
        "Bank_Lisbon_Menu": Screen.BANK_MENU,
        "Bank_Lisbon_Deposit": Screen.DIALOGUE,
        "Bank_Lisbon_Borrow": Screen.DIALOGUE,
        "Bank_Lisbon_DepositPrompt": Screen.QUANTITY_PROMPT,
        "Bank_Lisbon_BorrowPrompt": Screen.QUANTITY_PROMPT,
        "Market_Lisbon_Buy": Screen.MARKET_MENU,
        "Harbor_Lisbon_Supply": Screen.HARBOR_MENU,
        "Shipyard_Lisbon_Menu": Screen.SHIPYARD_MENU,
        "Shipyard_Lisbon_NewShip": Screen.DIALOGUE,
        "Shipyard_Lisbon_NewShipPrompt": Screen.SUBMENU,
        "Shipyard_Lisbon_UsedShipPrompt": Screen.SUBMENU,
        "Shipyard_Lisbon_Repair": Screen.SUBMENU,
        "Shipyard_Lisbon_Remodel": Screen.SUBMENU,
        "Guild_Lisbon_Menu": Screen.GUILD_MENU,
        "Inn_Lisbon_Menu": Screen.INN_MENU,
        "Inn_Lisbon_SaveMenu": Screen.INN_MENU,
        "Dialogue_Lisbon": Screen.DIALOGUE,
        "WorldMap_Near_Lisbon": Screen.WORLD_MAP,
        "WorldMap_Near_Lisbon_SelectOverlay": Screen.SYSTEM_MENU,
        "WorldMap_Near_Lisbon_StartOverlayLong": Screen.WORLD_MAP_OVERLAY,
        "Market_Seville_FishQuantity": Screen.QUANTITY_PROMPT,
        "Market_Seville_SellQuantity": Screen.QUANTITY_PROMPT,
        "Market_Seville_AfterPorcelainSell": Screen.DIALOGUE,
    }

    def _skip_if_missing(self, state_name: str) -> None:
        if not integration_ready():
            self.skipTest("ROM bootstrap is not ready")
        state_path = PROJECT_DIR / "custom_integrations" / GAME_ID / f"{state_name}.state"
        if not state_path.exists():
            self.skipTest(f"{state_name}.state is not present")

    def test_canonical_states_classify_correctly(self) -> None:
        for state_name, expected in self._EXPECTED.items():
            with self.subTest(state_name=state_name):
                self._skip_if_missing(state_name)
                try:
                    env = make_env(
                        game=GAME_ID,
                        state=state_name,
                        game_dir=PROJECT_DIR,
                        render_mode="rgb_array",
                    )
                except Exception as exc:  # pragma: no cover - local emulator dependent
                    self.skipTest(str(exc))
                try:
                    env.reset()
                    self.assertEqual(detect_screen(read_state(env.get_ram())), expected)
                finally:
                    env.close()


if __name__ == "__main__":
    unittest.main()
