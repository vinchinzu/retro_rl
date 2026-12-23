"""UWNH screen classification for Level 2.

Provides deterministic screen detection based on RAM fields.
Follows the precedence:
1. DIALOGUE (overlays everything)
2. BATTLE
3. Quantity/modal prompts
4. Facility submenus (MARKET, HARBOR, etc.)
5. PORT_MENU
6. PORT_OVERVIEW
7. WORLD_MAP
8. UNKNOWN
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Callable

from .uwnh_state import UwnhState


_PORT_OVERVIEW_MODE = 0x40
_PORT_MENU_MODE = 0x90
_WORLD_MAP_MODE = 0x1A
_MARKET_INTERIOR_MODE = 0x3C
_QUANTITY_MODE = 0x08

_MENU_INDICATOR_DIALOGUE = {0x09, 0x0B}
_MENU_INDICATOR_PORT_MENU = 0x0F
_MENU_INDICATOR_PORT_OVERVIEW = 0x57
_MENU_INDICATOR_WORLD_MAP = 0x46
_MENU_INDICATOR_QUANTITY = 0x10
_MENU_INDICATOR_STATIC_CHOICE = 0x50
_WORLD_MAP_OVERLAY_MODE = 0x78
_SYSTEM_MENU_DEPTH = 0x90

_MARKET_PORT_IDS = {0x17, 0x19, 0x1E, 0x32, 0x3A, 0x72, 0xC8, 0xED}
_HARBOR_PORT_IDS = {0x03, 0x64}
_BAR_PORT_IDS = {0x03, 0x64}
_GUILD_PORT_IDS = {0x03}
_INN_PORT_IDS = {0x02, 0x2F, 0x31}
_BANK_PORT_IDS = {0x04}
_SHIPYARD_PORT_IDS = {0x06}


class Screen(StrEnum):
    """Game screen/mode classification."""
    UNKNOWN = "UNKNOWN"
    TITLE_MENU = "TITLE_MENU"
    CHARACTER_SELECT = "CHARACTER_SELECT"
    NAME_ENTRY = "NAME_ENTRY"
    WORLD_MAP = "WORLD_MAP"
    WORLD_MAP_OVERLAY = "WORLD_MAP_OVERLAY"
    PORT_OVERVIEW = "PORT_OVERVIEW"
    INDOOR_WALK = "INDOOR_WALK"
    PORT_MENU = "PORT_MENU"
    SYSTEM_MENU = "SYSTEM_MENU"
    MARKET_MENU = "MARKET_MENU"
    HARBOR_MENU = "HARBOR_MENU"
    BAR_MENU = "BAR_MENU"
    BANK_MENU = "BANK_MENU"
    GUILD_MENU = "GUILD_MENU"
    INN_MENU = "INN_MENU"
    ITEM_SHOP_MENU = "ITEM_SHOP_MENU"
    CHURCH_MENU = "CHURCH_MENU"
    PALACE_MENU = "PALACE_MENU"
    SHIPYARD_MENU = "SHIPYARD_MENU"
    SUBMENU = "SUBMENU"  # Generic submenu when specific type unknown
    QUANTITY_PROMPT = "QUANTITY_PROMPT"
    DUEL = "DUEL"
    BATTLE = "BATTLE"
    DIALOGUE = "DIALOGUE"


#: Any counter menu a clerk can open (story scenes back out of these with B).
FACILITY_MENU_SCREENS = frozenset({
    Screen.MARKET_MENU, Screen.HARBOR_MENU, Screen.BAR_MENU, Screen.BANK_MENU,
    Screen.GUILD_MENU, Screen.INN_MENU, Screen.ITEM_SHOP_MENU, Screen.CHURCH_MENU,
    Screen.PALACE_MENU, Screen.SHIPYARD_MENU, Screen.SUBMENU,
})


@dataclass(frozen=True)
class ScreenInfo:
    """Detailed screen detection result."""
    screen: Screen
    stable: bool  # Has this been consistent for multiple frames?
    reasons: tuple[str, ...]
    confidence: float  # 0.0 to 1.0


def _is_duel(state: UwnhState) -> bool:
    """Return True when the personal sword duel card-selection UI is active."""
    if (
        state.duel_player_hp is None
        or not (1 <= state.duel_player_hp <= 199)
        or (state.duel_card_cursor is not None and not (0 <= state.duel_card_cursor < 6))
        or state.game_mode not in (0x00, 0x30, 0xA0, 0xB0)
    ):
        return False
    if state.port_id == 0x00:
        return (
            state.duel_flag == 1
            and state.menu_indicator == 0x09
            and state.menu_depth == 0x00
        )
    return (
        state.port_rom_index == 255
        and state.port_id in (0x0F, 0x15, 0x8C, 0x92)
        and state.menu_indicator in (0x09, 0x0F, 0x72)
        and state.menu_depth in (0x00, 0x01)
    )


def _is_naval_battle(state: UwnhState) -> bool:
    """Return True on tactical naval battle command menu (0xC8..0xCD), target (0xBD), or move (0xEF) cursor."""
    return (
        state.port_rom_index == 255
        and state.game_mode in (0x40, 0xF8)
        and state.menu_indicator == _MENU_INDICATOR_PORT_MENU
        and state.menu_depth == 0x01
        and state.port_id in (0xC8, 0xC9, 0xCA, 0xCB, 0xCC, 0xCD, 0xBD, 0xEF)
    )


def _is_dialogue(state: UwnhState) -> bool:
    if state.dialog_active in _MENU_INDICATOR_DIALOGUE:
        return True
    if (
        state.port_rom_index != 255
        and state.game_mode == _PORT_MENU_MODE
        and state.menu_indicator == _MENU_INDICATOR_PORT_MENU
        and state.menu_flag_alt == 0
        and state.indoor_x is not None
        and state.local_y is not None
    ):
        return True
    return state.dialog_active == 1


def _is_quantity_prompt(state: UwnhState) -> bool:
    if (
        state.game_mode == _QUANTITY_MODE
        and state.menu_indicator == _MENU_INDICATOR_QUANTITY
        and state.menu_depth == 3
    ):
        return True
    return state.quantity_active == 1


def _is_port_menu(state: UwnhState) -> bool:
    if (
        state.game_mode == _PORT_MENU_MODE
        and state.menu_flag_alt == 0x10
        and state.menu_indicator == _MENU_INDICATOR_PORT_MENU
    ):
        return True
    return state.menu_open == 1 and state.menu_depth in (None, 0)


def _is_world_map(state: UwnhState) -> bool:
    if (
        state.game_mode == _WORLD_MAP_MODE
        and state.menu_indicator == _MENU_INDICATOR_WORLD_MAP
    ):
        return True
    return state.port_id == 255


def _is_world_map_overlay(state: UwnhState) -> bool:
    return (
        state.game_mode == _WORLD_MAP_OVERLAY_MODE
        and state.menu_indicator == _MENU_INDICATOR_QUANTITY
        and state.menu_depth == 0
    )


def _is_system_menu(state: UwnhState) -> bool:
    return (
        state.menu_indicator == _MENU_INDICATOR_STATIC_CHOICE
        and state.menu_depth == _SYSTEM_MENU_DEPTH
        and state.port_id == 0x05
    )


def _is_title_menu(state: UwnhState) -> bool:
    return (
        state.port_rom_index == 255
        and state.game_mode == 0x10
        and state.menu_indicator == 0x03
        and state.menu_depth == 0x0F
    )


def _is_character_select(state: UwnhState) -> bool:
    return (
        state.port_rom_index == 255
        and state.game_mode == 0x00
        and state.menu_indicator == _MENU_INDICATOR_PORT_MENU
        and state.menu_depth == 0x01
        and state.port_id == 0x06
    )


def _is_name_entry(state: UwnhState) -> bool:
    return (
        state.port_rom_index == 255
        and state.menu_indicator == 0x26
        and state.menu_depth == 0x1C
    )


def _is_indoor_walk(state: UwnhState) -> bool:
    return (
        state.game_mode == _MARKET_INTERIOR_MODE
        and state.menu_indicator in (0x10, 0x55)
        and state.camera_x == 0
        and state.camera_y == 0
        and state.port_rom_index not in (None, 255)
    )


def is_controllable_town(state: UwnhState) -> bool:
    """Return True when the player is outdoors in a port town with free player control."""
    return (
        state.port_rom_index not in (None, 255)
        and state.game_mode == _PORT_OVERVIEW_MODE
        and state.menu_indicator in (0x07, 0x10, 0x45, _MENU_INDICATOR_PORT_OVERVIEW)
        and state.menu_depth in (0x01, 0x02, 0x03, 0x04)
    )


def _is_harbor_menu(state: UwnhState) -> bool:
    if (
        state.game_mode == 0x00
        and state.port_id in _HARBOR_PORT_IDS
        and state.menu_indicator in {_MENU_INDICATOR_STATIC_CHOICE, _MENU_INDICATOR_PORT_MENU}
        and state.indoor_x == 7
        and state.local_y == 8
    ):
        return True
    if (
        state.game_mode == 0x00
        and state.port_id == 0x03
        and state.menu_indicator == _MENU_INDICATOR_STATIC_CHOICE
        and state.menu_depth in {0x78, 0x80, 0x88, 0x90, 0xA0}
    ):
        return True
    if (
        state.game_mode == 0x00
        and state.port_id == 0x64
        and state.menu_indicator == _MENU_INDICATOR_PORT_MENU
        and state.menu_depth == 1
    ):
        return True
    return False


def _is_bar_menu(state: UwnhState) -> bool:
    if (
        state.game_mode == 0x00
        and state.port_id == 0x03
        and state.menu_indicator == _MENU_INDICATOR_STATIC_CHOICE
        and state.menu_depth == 0x70
    ):
        return True
    if state.game_mode == 0x00 and state.port_id in _BAR_PORT_IDS and state.indoor_x == 5 and state.local_y == 6:
        return True
    return False


def _is_bank_menu(state: UwnhState) -> bool:
    if (
        state.game_mode == 0x00
        and state.port_id in _BANK_PORT_IDS
        and state.menu_indicator == _MENU_INDICATOR_STATIC_CHOICE
        and state.menu_depth == 0x90
    ):
        return True
    if (
        state.port_id in _BANK_PORT_IDS
        and state.indoor_x == 7
        and state.local_y == 9
        and state.menu_indicator == _MENU_INDICATOR_STATIC_CHOICE
        and state.menu_depth == 0x90
    ):
        return True
    return False


def _is_item_shop_menu(state: UwnhState) -> bool:
    if (
        state.game_mode == 0x00
        and state.menu_indicator == _MENU_INDICATOR_STATIC_CHOICE
        and (
            (state.port_id == 0x02 and state.menu_depth == 0xB8)
            or (state.port_id == 0x05 and state.menu_depth == 0x20)
        )
    ):
        return True
    return False


def _is_church_menu(state: UwnhState) -> bool:
    return (
        state.game_mode == 0x00
        and state.port_id == 0x02
        and state.menu_indicator == _MENU_INDICATOR_STATIC_CHOICE
        and state.menu_depth == 0xA0
    )


def _is_inn_menu(state: UwnhState) -> bool:
    if (
        state.game_mode == 0x00
        and state.port_id in {0x2F, 0x31}
        and state.menu_indicator in {
            _MENU_INDICATOR_PORT_MENU,
            _MENU_INDICATOR_QUANTITY,
            _MENU_INDICATOR_STATIC_CHOICE,
        }
    ):
        return True
    if (
        state.game_mode == 0x00
        and state.port_id == 0x02
        and state.menu_indicator == _MENU_INDICATOR_STATIC_CHOICE
        and state.menu_depth == 0x90
    ):
        return True
    if state.indoor_x == 4 and state.local_y == 10 and state.menu_indicator == _MENU_INDICATOR_STATIC_CHOICE:
        return True
    return False


def _is_guild_menu(state: UwnhState) -> bool:
    if (
        state.game_mode == 0x00
        and state.port_id in _GUILD_PORT_IDS
        and state.menu_indicator == _MENU_INDICATOR_STATIC_CHOICE
        and state.menu_depth in {0x60, 0x68}
    ):
        return True
    if (
        state.port_id in _GUILD_PORT_IDS
        and state.indoor_x == 11
        and state.local_y == 7
        and state.menu_indicator == _MENU_INDICATOR_STATIC_CHOICE
    ):
        return True
    return False


def _is_market_menu(state: UwnhState) -> bool:
    if state.game_mode == _PORT_OVERVIEW_MODE:
        return False
    if state.game_mode == _MARKET_INTERIOR_MODE and state.menu_indicator == 0x10:
        return False
    if state.port_id in _MARKET_PORT_IDS and state.indoor_x in {10, 11}:
        return True
    if (
        state.game_mode == 0x00
        and state.port_id == 0xC8
        and state.menu_indicator == _MENU_INDICATOR_PORT_MENU
    ):
        return True
    if (
        state.game_mode == _MARKET_INTERIOR_MODE
        and state.menu_indicator == 0x55
        and state.indoor_x == 10
        and state.local_y == 9
    ):
        return True
    if (
        state.game_mode == 0x00
        and state.port_id != 0x03
        and state.menu_indicator == _MENU_INDICATOR_STATIC_CHOICE
        and state.menu_depth == 0x78
    ):
        return True
    return False


def _is_shipyard_menu(state: UwnhState) -> bool:
    if (
        state.game_mode == 0x00
        and state.port_id in _SHIPYARD_PORT_IDS
        and state.menu_indicator == _MENU_INDICATOR_STATIC_CHOICE
        and state.menu_depth == 0x88
    ):
        return True
    if (
        state.port_id in _SHIPYARD_PORT_IDS
        and state.indoor_x == 7
        and state.local_y == 9
        and state.menu_indicator == _MENU_INDICATOR_STATIC_CHOICE
        and state.menu_depth == 0x88
    ):
        return True
    return False


def _is_port_overview(state: UwnhState) -> bool:
    if (
        state.game_mode == _PORT_OVERVIEW_MODE
        and state.menu_indicator not in {
            _MENU_INDICATOR_PORT_MENU,
            _MENU_INDICATOR_WORLD_MAP,
        }
    ):
        return True
    if state.game_mode is None:
        return state.port_id is not None and state.port_id != 255
    return False


def _is_facility_submenu(state: UwnhState) -> bool:
    if (
        state.game_mode == 0x00
        and state.menu_indicator == _MENU_INDICATOR_STATIC_CHOICE
        and state.menu_depth is not None
        and state.menu_depth > 0
    ):
        return True
    return False


def detect_screen(state: UwnhState) -> Screen:
    """Detect current screen from RAM state.
    
    Uses precedence rules where dialogue overrides everything.
    """
    # Check if we have any signals at all
    has_signals = any([
        state.dialog_active is not None and state.dialog_active != 0,
        state.quantity_active is not None and state.quantity_active != 0,
        state.menu_open is not None and state.menu_open != 0,
        state.game_mode is not None and state.game_mode != 0,
        state.menu_indicator is not None and state.menu_indicator != 0,
        state.port_id is not None,
    ])
    
    if not has_signals:
        return Screen.UNKNOWN
    
    # 1. Boot / pre-game screens (only when port_rom_index == 255)
    if _is_title_menu(state):
        return Screen.TITLE_MENU
    if _is_name_entry(state):
        return Screen.NAME_ENTRY
    if _is_character_select(state):
        return Screen.CHARACTER_SELECT

    # 2. Personal duel card-selection (shares menu_indicator == 0x09 with dialogue)
    if _is_duel(state):
        return Screen.DUEL

    # 3. Dialogue takes precedence over other in-game screens
    if _is_dialogue(state):
        return Screen.DIALOGUE

    # 4. Tactical naval battle (command menu / target hex / move hex)
    if _is_naval_battle(state):
        return Screen.BATTLE

    if _is_world_map_overlay(state):
        return Screen.WORLD_MAP_OVERLAY

    if _is_system_menu(state):
        return Screen.SYSTEM_MENU

    # 4. Quantity prompts
    if _is_quantity_prompt(state):
        return Screen.QUANTITY_PROMPT
    
    # 5. Facility menus and submenus
    if _is_bar_menu(state):
        return Screen.BAR_MENU
    if _is_harbor_menu(state):
        return Screen.HARBOR_MENU
    if _is_bank_menu(state):
        return Screen.BANK_MENU
    if _is_guild_menu(state):
        return Screen.GUILD_MENU
    if _is_item_shop_menu(state):
        return Screen.ITEM_SHOP_MENU
    if _is_church_menu(state):
        return Screen.CHURCH_MENU
    if _is_inn_menu(state):
        return Screen.INN_MENU
    if _is_shipyard_menu(state):
        return Screen.SHIPYARD_MENU
    if _is_market_menu(state):
        return Screen.MARKET_MENU
    if _is_facility_submenu(state):
        return Screen.SUBMENU

    if _is_port_menu(state):
        return Screen.PORT_MENU

    if state.game_mode == _PORT_OVERVIEW_MODE and state.menu_indicator == 0x03:
        return Screen.SUBMENU
    if state.menu_open == 1 and state.menu_depth is not None and state.menu_depth > 0:
        return Screen.SUBMENU

    # 6. Indoor walkable room (between door and clerk counter)
    if _is_indoor_walk(state):
        return Screen.INDOOR_WALK

    # 7. World map (at sea)
    if _is_world_map(state):
        return Screen.WORLD_MAP
    
    # 8. Port overview (in town but no menu open)
    # Note: We check port_id but also need to distinguish from world map
    if _is_port_overview(state):
        return Screen.PORT_OVERVIEW
    
    return Screen.UNKNOWN


def describe_screen(state: UwnhState) -> str:
    """One-line screen signature for timeout reports and logs."""
    fields = ("game_mode", "menu_indicator", "menu_depth", "menu_flag_alt", "port_id")
    sig = " ".join(f"{k}={v:#04x}" for k in fields if (v := getattr(state, k)) is not None)
    return (
        f"{detect_screen(state)} {sig} port={state.port_rom_index} "
        f"town=({state.town_x},{state.town_y}) sea=({state.world_x},{state.world_y})"
    )


def detect_screen_detailed(state: UwnhState, history: list[Screen] | None = None) -> ScreenInfo:
    """Detect screen with additional metadata.
    
    Args:
        state: Current RAM state
        history: Optional list of recent screen detections for stability check
    
    Returns:
        ScreenInfo with confidence and reasoning
    """
    screen = detect_screen(state)
    reasons: list[str] = []
    
    # Build reasons list
    if state.dialog_active:
        reasons.append(f"dialog_active={state.dialog_active}")
    if state.quantity_active:
        reasons.append(f"quantity_active={state.quantity_active}")
    if state.menu_open:
        reasons.append(f"menu_open={state.menu_open}")
        if state.menu_depth is not None:
            reasons.append(f"menu_depth={state.menu_depth}")
        if state.menu_cursor_pos is not None:
            reasons.append(f"cursor_pos={state.menu_cursor_pos}")
    if state.port_id is not None:
        reasons.append(f"port_id={state.port_id}")
    
    # Calculate stability
    stable = False
    if history and len(history) >= 3:
        # Screen is stable if last 3 detections are the same
        stable = all(s == screen for s in history[-3:])
    
    # Calculate confidence
    confidence = 1.0
    if screen == Screen.UNKNOWN:
        confidence = 0.0
    elif screen == Screen.SUBMENU:
        # Lower confidence for generic submenu without specific type
        confidence = 0.6
    elif not stable:
        confidence = 0.7
    
    return ScreenInfo(
        screen=screen,
        stable=stable,
        reasons=tuple(reasons) if reasons else ("no signals",),
        confidence=confidence,
    )


def wait_for_screen(
    get_state: Callable[[], UwnhState],
    target: Screen,
    timeout_frames: int = 180,
    required_stable_frames: int = 3,
) -> tuple[bool, Screen]:
    """Wait for a specific screen to be detected.
    
    Args:
        get_state: Function that returns current UwnhState
        target: Target screen to wait for
        timeout_frames: Maximum frames to wait
        required_stable_frames: How many consecutive frames target must be detected
    
    Returns:
        (success, final_screen)
    """
    history: list[Screen] = []
    
    for frame in range(timeout_frames):
        state = get_state()
        current = detect_screen(state)
        history.append(current)
        
        # Check if we have stable detection of target
        if current == target and len(history) >= required_stable_frames:
            if all(s == target for s in history[-required_stable_frames:]):
                return True, target
        
        # Check for dialogue interruption
        if current == Screen.DIALOGUE and target != Screen.DIALOGUE:
            return False, current
    
    # Timeout - return last detected
    final = history[-1] if history else Screen.UNKNOWN
    return False, final


def dismiss_dialog(
    step_func: Callable[[list[int]], UwnhState],
    timeout_frames: int = 240,
) -> tuple[bool, Screen]:
    """Dismiss an active dialogue box by pressing A.
    
    Args:
        step_func: Function that takes action and returns new state
        timeout_frames: Maximum frames to attempt dismissal
    
    Returns:
        (success, final_screen)
    """
    from retro_harness.controls import SNES_A
    
    for frame in range(timeout_frames):
        # Press A briefly
        action = [0] * 12  # SNES action space size
        action[SNES_A] = 1
        
        state = step_func(action)
        current = detect_screen(state)
        
        if current != Screen.DIALOGUE:
            # Dialogue dismissed
            return True, current
        
        # Brief pause between presses
        if frame % 15 == 0:
            action = [0] * 12
            for _ in range(10):
                state = step_func(action)
    
    final = detect_screen(step_func([0] * 12))
    return False, final


# Screen transition helpers
SCREEN_TRANSITIONS: dict[tuple[Screen, Screen], str] = {
    (Screen.PORT_OVERVIEW, Screen.PORT_MENU): "Press X to open menu",
    (Screen.PORT_OVERVIEW, Screen.SYSTEM_MENU): "Press SELECT to open Save / Load / Options / Port / End game",
    (Screen.PORT_MENU, Screen.SUBMENU): "Select option with A",
    (Screen.SUBMENU, Screen.PORT_MENU): "Press B to go back",
    (Screen.PORT_MENU, Screen.PORT_OVERVIEW): "Press B to close menu",
    (Screen.SYSTEM_MENU, Screen.PORT_OVERVIEW): "Press B to close the system menu",
    (Screen.PORT_OVERVIEW, Screen.WORLD_MAP): "Use Harbor > Departure",
    (Screen.WORLD_MAP, Screen.SYSTEM_MENU): "Press SELECT to open Save / Load / Options / Port / End game",
    (Screen.WORLD_MAP, Screen.WORLD_MAP_OVERLAY): "Press START to open the zoomed-out world map",
    (Screen.WORLD_MAP_OVERLAY, Screen.WORLD_MAP): "Press B to return to sea view",
    (Screen.WORLD_MAP, Screen.PORT_OVERVIEW): "Sail to port and dock",
    (Screen.DIALOGUE, Screen.PORT_OVERVIEW): "Press A to dismiss",
    (Screen.DIALOGUE, Screen.PORT_MENU): "Press A to dismiss",
    (Screen.QUANTITY_PROMPT, Screen.SUBMENU): "Press B to cancel",
}


def get_transition_hint(from_screen: Screen, to_screen: Screen) -> str | None:
    """Get a hint for transitioning between screens."""
    return SCREEN_TRANSITIONS.get((from_screen, to_screen))


# Common screen patterns for testing
CANONICAL_STATES: dict[Screen, str] = {
    Screen.PORT_OVERVIEW: "Start",
    Screen.PORT_MENU: "PortMenu_Lisbon",
    Screen.SYSTEM_MENU: "Lisbon_Dock_0600_SelectMenu",
    Screen.MARKET_MENU: "Market_Lisbon_Buy",
    Screen.HARBOR_MENU: "Harbor_Lisbon_Supply",
    Screen.BANK_MENU: "Bank_Lisbon_Menu",
    Screen.INN_MENU: "Inn_Lisbon_Menu",
    Screen.SHIPYARD_MENU: "Shipyard_Lisbon_Menu",
    Screen.DIALOGUE: "Dialogue_Lisbon",
    Screen.WORLD_MAP: "WorldMap_Near_Lisbon",
    Screen.WORLD_MAP_OVERLAY: "WorldMap_Near_Lisbon_StartOverlayLong",
    Screen.QUANTITY_PROMPT: "Market_Seville_FishQuantity",
}
