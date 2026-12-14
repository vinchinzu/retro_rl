"""City/port navigation and menu traversal for UWNH.

IMPORTANT: The X-button menu in UWNH is a **management menu**
(Fleet / Cargo / Crew / Character), NOT a facility picker.
Entering facilities (Market, Harbor, Bar, etc.) requires walking
the character to a building and pressing A — those routes must be
captured as recorded anchors.

This module provides:
1. Management menu (X menu) navigation
2. Generic cursor movement and option selection
3. Menu state reading from RAM
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import IntEnum
from typing import Callable

from .uwnh_state import UwnhState, read_state
from .uwnh_screens import Screen, detect_screen

# Import retro_harness types with fallback for testing
try:
    from retro_harness.env import RetroEnv
except ImportError:
    RetroEnv = None  # type: ignore


class ManagementMenuOption(IntEnum):
    """X-button management menu options (top to bottom).

    This is the menu opened by pressing X in town. It manages the
    player's fleet, cargo, crew, and character — it does NOT list
    facilities like Market or Harbor.
    """
    FLEET = 0
    CARGO = 1
    CREW = 2
    CHARACTER = 3


# Keep the old name available so downstream code doesn't break on import.
PortMenuOption = ManagementMenuOption

MENU_OPTION_NAMES: dict[int, str] = {
    ManagementMenuOption.FLEET: "Fleet",
    ManagementMenuOption.CARGO: "Cargo",
    ManagementMenuOption.CREW: "Crew",
    ManagementMenuOption.CHARACTER: "Character",
}


@dataclass
class MenuInfo:
    """Information about the current menu state."""
    is_open: bool
    cursor_pos: int | None
    menu_depth: int | None
    option_count: int | None
    current_option_name: str | None
    submenu_active: bool


@dataclass
class NavigationResult:
    """Result of a navigation attempt."""
    success: bool
    screen: Screen
    message: str
    steps_taken: int


class CityNavigator:
    """Navigate the X management menu and generic cursor-based menus.

    This class handles:
    - Opening/closing the X management menu
    - Moving cursor to specific options
    - Selecting options with A
    - Reading menu state from RAM

    It does NOT handle facility entry (Market, Harbor, etc.) — those
    require walking routes from recorded branch anchors.
    """

    def __init__(self, env: RetroEnv) -> None:
        self.env = env
        self.action_space_size = env.action_space.shape[0]
        self.last_menu_info: MenuInfo | None = None

    def _make_action(self, button_indices: list[int]) -> list[int]:
        action = [0] * self.action_space_size
        for idx in button_indices:
            if 0 <= idx < self.action_space_size:
                action[idx] = 1
        return action

    def _step_frames(self, action: list[int], frames: int) -> UwnhState:
        for _ in range(frames):
            obs, reward, terminated, truncated, info = self.env.step(action)
            if terminated or truncated:
                break
        return read_state(self.env.get_ram())

    def read_menu_info(self) -> MenuInfo:
        """Read current menu information from RAM."""
        ram = self.env.get_ram()
        state = read_state(ram)

        menu_open_val = state.menu_open if state.menu_open is not None else ram[0x0030]
        is_open = menu_open_val == 144  # 0x90 = management menu open
        submenu_active = menu_open_val == 0  # Indoor/submenu = 0

        cursor_pos = state.menu_cursor_pos if is_open else None
        menu_depth = state.menu_depth

        option_count = None
        current_option_name = None
        if cursor_pos is not None and cursor_pos in MENU_OPTION_NAMES:
            current_option_name = MENU_OPTION_NAMES[cursor_pos]

        self.last_menu_info = MenuInfo(
            is_open=is_open,
            cursor_pos=cursor_pos,
            menu_depth=menu_depth,
            option_count=option_count,
            current_option_name=current_option_name,
            submenu_active=submenu_active,
        )
        return self.last_menu_info

    def open_port_menu(self, max_wait_frames: int = 120) -> NavigationResult:
        """Open the X management menu."""
        initial_state = read_state(self.env.get_ram())
        initial_screen = detect_screen(initial_state)

        if initial_screen == Screen.PORT_MENU:
            return NavigationResult(
                success=True, screen=Screen.PORT_MENU,
                message="Menu already open", steps_taken=0,
            )

        if initial_screen not in (Screen.PORT_OVERVIEW, Screen.WORLD_MAP):
            return NavigationResult(
                success=False, screen=initial_screen,
                message=f"Cannot open menu from {initial_screen}", steps_taken=0,
            )

        from retro_harness.controls import SNES_X
        action = self._make_action([SNES_X])

        for frame in range(max_wait_frames):
            state = self._step_frames(action, 1)
            screen = detect_screen(state)

            if screen == Screen.PORT_MENU:
                return NavigationResult(
                    success=True, screen=Screen.PORT_MENU,
                    message=f"Menu opened after {frame + 1} frames",
                    steps_taken=frame + 1,
                )

            if frame > 10:
                action = self._make_action([])

        final_state = read_state(self.env.get_ram())
        return NavigationResult(
            success=False, screen=detect_screen(final_state),
            message=f"Failed to open menu within {max_wait_frames} frames",
            steps_taken=max_wait_frames,
        )

    def close_menu(self, max_wait_frames: int = 60) -> NavigationResult:
        """Close the current menu by pressing B."""
        from retro_harness.controls import SNES_B

        action = self._make_action([SNES_B])

        for frame in range(max_wait_frames):
            state = self._step_frames(action, 1)
            screen = detect_screen(state)

            if screen not in (Screen.PORT_MENU, Screen.SUBMENU, Screen.QUANTITY_PROMPT):
                return NavigationResult(
                    success=True, screen=screen,
                    message=f"Menu closed after {frame + 1} frames",
                    steps_taken=frame + 1,
                )

            if frame > 10:
                action = self._make_action([])

        final_state = read_state(self.env.get_ram())
        return NavigationResult(
            success=False, screen=detect_screen(final_state),
            message=f"Failed to close menu within {max_wait_frames} frames",
            steps_taken=max_wait_frames,
        )

    def move_cursor_to(self, target_option: int | ManagementMenuOption, max_attempts: int = 20) -> NavigationResult:
        """Move cursor to a specific menu option.

        Works for any cursor-based vertical menu, not just the X menu.
        """
        from retro_harness.controls import SNES_DOWN, SNES_UP

        if isinstance(target_option, ManagementMenuOption):
            target_option = int(target_option)

        menu_info = self.read_menu_info()
        if not menu_info.is_open:
            result = self.open_port_menu()
            if not result.success:
                return result

        menu_info = self.read_menu_info()
        if menu_info.cursor_pos is None:
            return NavigationResult(
                success=False,
                screen=detect_screen(read_state(self.env.get_ram())),
                message="Cannot read cursor position",
                steps_taken=0,
            )

        current = menu_info.cursor_pos
        steps = 0

        for _ in range(max_attempts):
            if current == target_option:
                return NavigationResult(
                    success=True, screen=Screen.PORT_MENU,
                    message=f"Cursor at position {target_option}",
                    steps_taken=steps,
                )

            if current < target_option:
                action = self._make_action([SNES_DOWN])
                current += 1
            else:
                action = self._make_action([SNES_UP])
                current -= 1

            self._step_frames(action, 12)
            self._step_frames(self._make_action([]), 6)
            steps += 1

        return NavigationResult(
            success=False, screen=Screen.PORT_MENU,
            message=f"Failed to reach position {target_option} from {current}",
            steps_taken=steps,
        )

    def select_option(self, option: int | ManagementMenuOption, confirm_wait_frames: int = 60) -> NavigationResult:
        """Move to and select a menu option with A."""
        from retro_harness.controls import SNES_A

        nav_result = self.move_cursor_to(option)
        if not nav_result.success:
            return nav_result

        action = self._make_action([SNES_A])

        for frame in range(confirm_wait_frames):
            state = self._step_frames(action, 1)
            screen = detect_screen(state)

            if screen in (Screen.SUBMENU, Screen.MARKET_MENU, Screen.HARBOR_MENU):
                return NavigationResult(
                    success=True, screen=screen,
                    message=f"Selected option {option}, reached {screen}",
                    steps_taken=nav_result.steps_taken + frame + 1,
                )

            if frame > 10:
                action = self._make_action([])

        final_state = read_state(self.env.get_ram())
        return NavigationResult(
            success=False, screen=detect_screen(final_state),
            message=f"No screen transition after selecting option {option}",
            steps_taken=nav_result.steps_taken + confirm_wait_frames,
        )


def create_navigator(env: RetroEnv) -> CityNavigator:
    """Factory function to create a CityNavigator."""
    return CityNavigator(env)
