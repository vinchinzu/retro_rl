"""Obstacle-aware town navigation for UWNH.

Provides reactive navigation within port towns using local_x / local_y
RAM feedback.  Unlike sea_navigation (which follows pre-planned paths on
a reference map), town_nav works by:

1. Choosing a direction toward the target each frame.
2. Detecting stalls (position unchanged) to route around obstacles / NPCs.
3. Offering building entry (walk UP + A) as a first-class primitive.

This is intentionally simple — UWNH town maps are small and mostly
open, so a stall-and-retry heuristic is sufficient.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from retro_harness.controls import (
    SNES_A,
    SNES_B,
    SNES_DOWN,
    SNES_LEFT,
    SNES_RIGHT,
    SNES_UP,
)
from .uwnh_screens import Screen, detect_screen
from .uwnh_state import UwnhState, read_state

from .nav_primitives import (
    NavStatus,
    NavResult,
    make_action,
    step_frames as _step,
    get_position as _pos,
    DETOUR_SEQUENCES as _DETOUR_SEQUENCES,
    choose_direction as _choose_direction,
    ACTION_SIZE,
    IDLE,
    MOVE_UP,
    MOVE_DOWN,
    MOVE_LEFT,
    MOVE_RIGHT,
    MOVE_UP_LEFT,
    MOVE_UP_RIGHT,
    MOVE_DOWN_LEFT,
    MOVE_DOWN_RIGHT,
    PRESS_A,
    PRESS_B,
)

if TYPE_CHECKING:
    from retro_harness.env import RetroEnv


def _action(button: int) -> np.ndarray:
    """Single-button action vector (used by port_actions)."""
    return make_action(button)


def _primary_button(action: np.ndarray) -> int | None:
    """Return the dominant direction button from a compound action."""
    for btn in (SNES_UP, SNES_DOWN, SNES_LEFT, SNES_RIGHT):
        if action[btn]:
            return btn
    return None


# ---------------------------------------------------------------------------
# Core navigation
# ---------------------------------------------------------------------------


def walk_to(
    env: "RetroEnv",
    target_x: int,
    target_y: int,
    *,
    tolerance: int = 1,
    max_frames: int = 600,
    hold_frames: int = 6,
    settle_frames: int = 4,
    stall_threshold: int = 3,
) -> NavResult:
    """Walk the character to (target_x, target_y) in the current town.

    Uses local_x / local_y RAM feedback to steer, and retries with
    alternate directions when blocked by obstacles or NPCs.

    Parameters
    ----------
    env : RetroEnv
        Active emulator environment.
    target_x, target_y : int
        Target local coordinates.
    tolerance : int
        How close we need to be (Manhattan distance per axis).
    max_frames : int
        Maximum total frames before giving up.
    hold_frames : int
        How many frames to hold a direction before checking progress.
    settle_frames : int
        Idle frames between movement pulses.
    stall_threshold : int
        Consecutive no-progress pulses before trying a detour.
    """
    total_frames = 0
    stall_count = 0
    detour_idx = 0
    last_action: np.ndarray | None = None

    state = read_state(env.get_ram())
    screen = detect_screen(state)

    # Bail if we're not in a walkable screen
    if screen not in (Screen.PORT_OVERVIEW, Screen.UNKNOWN):
        return NavResult(
            status=NavStatus.ERROR,
            state=state,
            screen=screen,
            frames_used=0,
            message=f"Cannot walk from screen {screen}",
        )

    while total_frames < max_frames:
        x, y = _pos(state)
        dx = target_x - x
        dy = target_y - y

        # Check arrival
        if abs(dx) <= tolerance and abs(dy) <= tolerance:
            return NavResult(
                status=NavStatus.ARRIVED,
                state=state,
                screen=detect_screen(state),
                frames_used=total_frames,
                message=f"Arrived at ({x}, {y})",
            )

        # Choose direction
        if stall_count >= stall_threshold and last_action is not None:
            # Try a detour direction
            primary = _primary_button(last_action)
            detours = _DETOUR_SEQUENCES.get(primary, [MOVE_UP, MOVE_DOWN])
            action = detours[detour_idx % len(detours)]
            detour_idx += 1
            # After cycling detours, reset stall
            if detour_idx % len(detours) == 0:
                stall_count = 0
        else:
            action = _choose_direction(dx, dy)
            detour_idx = 0

        # Move
        old_x, old_y = x, y
        state = _step(env, action, hold_frames)
        total_frames += hold_frames

        # Settle
        state = _step(env, IDLE, settle_frames)
        total_frames += settle_frames

        # Check if screen changed (building entry, dialogue, etc.)
        screen = detect_screen(state)
        if screen == Screen.DIALOGUE:
            return NavResult(
                status=NavStatus.ENTERED_BUILDING,
                state=state,
                screen=screen,
                frames_used=total_frames,
                message="Hit dialogue (NPC or building entry)",
            )
        if screen not in (Screen.PORT_OVERVIEW, Screen.UNKNOWN):
            return NavResult(
                status=NavStatus.ENTERED_BUILDING,
                state=state,
                screen=screen,
                frames_used=total_frames,
                message=f"Screen changed to {screen}",
            )

        # Check progress
        new_x, new_y = _pos(state)
        if new_x == old_x and new_y == old_y:
            stall_count += 1
        else:
            stall_count = 0
            last_action = action

    return NavResult(
        status=NavStatus.TIMEOUT,
        state=state,
        screen=detect_screen(state),
        frames_used=total_frames,
        message=f"Timed out after {max_frames} frames at ({_pos(state)})",
    )


def enter_building(
    env: "RetroEnv",
    *,
    approach_frames: int = 20,
    talk_frames: int = 10,
    settle_frames: int = 120,
) -> NavResult:
    """Walk UP into a building door and press A to enter/talk.

    Call this when the character is positioned at a building entrance
    (typically after walk_to placed us at the door coordinates).
    """
    total = 0

    # Walk up into the door
    state = _step(env, MOVE_UP, approach_frames)
    total += approach_frames

    state = _step(env, IDLE, 15)
    total += 15

    # Press A to talk to clerk / trigger entry
    state = _step(env, PRESS_A, talk_frames)
    total += talk_frames

    state = _step(env, IDLE, settle_frames)
    total += settle_frames

    screen = detect_screen(state)
    if screen in (Screen.DIALOGUE, Screen.INN_MENU, Screen.MARKET_MENU,
                  Screen.HARBOR_MENU, Screen.BAR_MENU, Screen.GUILD_MENU,
                  Screen.BANK_MENU, Screen.SHIPYARD_MENU, Screen.ITEM_SHOP_MENU,
                  Screen.SUBMENU):
        return NavResult(
            status=NavStatus.ENTERED_BUILDING,
            state=state,
            screen=screen,
            frames_used=total,
            message=f"Entered building, screen={screen}",
        )

    return NavResult(
        status=NavStatus.ERROR,
        state=state,
        screen=screen,
        frames_used=total,
        message=f"Failed to enter building, screen={screen}",
    )


def dismiss_all_dialogue(
    env: "RetroEnv",
    *,
    max_presses: int = 20,
    press_frames: int = 8,
    settle_frames: int = 60,
) -> tuple[UwnhState, Screen, int]:
    """Press A repeatedly until dialogue clears. Returns (state, screen, total_frames)."""
    total = 0
    for _ in range(max_presses):
        state = read_state(env.get_ram())
        screen = detect_screen(state)
        if screen != Screen.DIALOGUE:
            return state, screen, total

        _step(env, PRESS_A, press_frames)
        total += press_frames
        state = _step(env, IDLE, settle_frames)
        total += settle_frames

    state = read_state(env.get_ram())
    return state, detect_screen(state), total


def exit_building(
    env: "RetroEnv",
    *,
    max_presses: int = 10,
    press_frames: int = 8,
    settle_frames: int = 60,
) -> NavResult:
    """Press B repeatedly to exit menus, then walk DOWN to leave building."""
    total = 0

    # Press B to close menus
    for _ in range(max_presses):
        state = read_state(env.get_ram())
        screen = detect_screen(state)
        if screen == Screen.PORT_OVERVIEW:
            return NavResult(
                status=NavStatus.ARRIVED,
                state=state,
                screen=screen,
                frames_used=total,
                message="Back outside",
            )

        _step(env, PRESS_B, press_frames)
        total += press_frames
        state = _step(env, IDLE, settle_frames)
        total += settle_frames

    # Walk down to leave the building
    state = _step(env, MOVE_DOWN, 40)
    total += 40
    state = _step(env, IDLE, 30)
    total += 30

    screen = detect_screen(state)
    return NavResult(
        status=NavStatus.ARRIVED if screen == Screen.PORT_OVERVIEW else NavStatus.ERROR,
        state=state,
        screen=screen,
        frames_used=total,
        message=f"Exit attempt done, screen={screen}",
    )


# ---------------------------------------------------------------------------
# Universal live-WRAM 32x32 town tilemap navigation (all 100 ports)
# ---------------------------------------------------------------------------

# Verified sign tile IDs embedded directly in the 32x32 WRAM tilemap at 0x0E6A7.
# 0x06/0x07 are Church / Mosque / Round Earth Society (Study / Donate);
# 0x09 is the Adventurer's Guild (Job Assignment / Country Info / Port Location).
BUILDING_SIGN_IDS: dict[str, tuple[int, ...]] = {
    "harbor": (0x01,),
    "inn": (0x02,),
    "lodge": (0x02,),
    "bar": (0x03,),
    "pub": (0x03,),
    "cafe": (0x03,),
    "fortune_teller": (0x04,),
    "item_shop": (0x05,),
    "church": (0x06, 0x07),
    "mosque": (0x06, 0x07),
    "round_earth": (0x06, 0x07),
    "academy": (0x06, 0x07),
    "market": (0x08,),
    "guild": (0x09,),
    "adventurer_guild": (0x09,),
    "mansion": (0x0A,),
    "house": (0x0A,),
    "franco_house": (0x0A,),
    "collector": (0x0A,),
    "bank": (0x0B,),
    "shipyard": (0x0C,),
    "cartographer": (0x0D,),
    "mercator": (0x0D,),
    "mapmaker": (0x0D,),
    "palace": (0x0E,),
    "castle": (0x0E,),
}

_SIGN_ID_TO_CANONICAL: dict[int, str] = {
    0x01: "harbor",
    0x02: "inn",
    0x03: "bar",
    0x04: "fortune_teller",
    0x05: "item_shop",
    0x06: "church",
    0x07: "church",
    0x08: "market",
    0x09: "guild",
    0x0A: "mansion",
    0x0B: "bank",
    0x0C: "shipyard",
    0x0D: "cartographer",
    0x0E: "palace",
}

_DOOR_TILES: frozenset[int] = frozenset({0x87, 0x89, 0x8A, 0x8B})

# Walkable outdoor tiles across European, Mediterranean, Middle Eastern, and African tilesets.
TOWN_WALKABLE_TILES: frozenset[int] = frozenset({
    0x10, 0x13, 0x16, 0x18, 0x1C, 0x20, 0x28,
    0x2F, 0x33, 0x37, 0x38, 0x39, 0x3A, 0x3B, 0x3C, 0x3D,
})


def find_building_doors(ram) -> dict[str, tuple[int, int]]:
    """Scan the live 32x32 WRAM town tilemap and return standing tiles before each door.

    Maps canonical building name (e.g. ``"harbor"``, ``"market"``, ``"shipyard"``,
    ``"mansion"``) to ``(stand_x, stand_y)`` directly south of the building doorway.
    Works across all 100 ports without hardcoded per-port coordinate tables.
    """
    from .uwnh_state import (
        TOWN_TILEMAP_HEIGHT,
        TOWN_TILEMAP_WIDTH,
        read_town_tilemap,
    )

    grid = read_town_tilemap(ram)
    if len(grid) < TOWN_TILEMAP_WIDTH * TOWN_TILEMAP_HEIGHT:
        return {}

    doors: dict[str, tuple[int, int]] = {}
    w, h = TOWN_TILEMAP_WIDTH, TOWN_TILEMAP_HEIGHT
    for y in range(h):
        for x in range(w):
            tile = grid[y * w + x]
            canonical = _SIGN_ID_TO_CANONICAL.get(tile)
            if canonical is None or canonical in doors:
                continue
            found: tuple[int, int] | None = None
            for dy in (1, 2, 3, 4, 0):
                for dx in (0, -1, 1, 2, -2):
                    if dy == 0 and dx == 0:
                        continue
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < w and 0 <= ny < h and grid[ny * w + nx] in _DOOR_TILES:
                        while ny + 1 < h and grid[(ny + 1) * w + nx] in _DOOR_TILES:
                            ny += 1
                        found = (nx, min(h - 1, ny + 1))
                        break
                if found is not None:
                    break
            if found is None:
                # Non-European tileset fallback (e.g. African/Asian door tile IDs)
                if tile == 0x03:
                    found = (max(0, x - 1), min(h - 1, y + 2))
                elif tile == 0x0E:
                    found = (x, min(h - 1, y + 4))
                else:
                    found = (x, min(h - 1, y + 3))
            doors[canonical] = found
    return doors


def resolve_building_door(ram, building: str) -> tuple[int, int] | None:
    """Resolve a building name or alias to its live ``(stand_x, stand_y)`` tile."""
    key = building.strip().lower()
    doors = find_building_doors(ram)
    if key in doors:
        return doors[key]
    sign_ids = BUILDING_SIGN_IDS.get(key)
    if sign_ids:
        for sid in sign_ids:
            canonical = _SIGN_ID_TO_CANONICAL.get(sid)
            if canonical and canonical in doors:
                return doors[canonical]
    return None


def find_town_path(
    ram,
    start: tuple[int, int],
    goal: tuple[int, int],
    *,
    blocked_extra: frozenset[tuple[int, int]] = frozenset(),
    avoid_npcs: bool = True,
) -> list[tuple[int, int]] | None:
    """Compute shortest 4-way tile path on the live 32x32 WRAM town tilemap."""
    from collections import deque
    from .uwnh_state import (
        TOWN_TILEMAP_HEIGHT,
        TOWN_TILEMAP_WIDTH,
        read_npcs,
        read_town_tilemap,
    )

    grid = read_town_tilemap(ram)
    w, h = TOWN_TILEMAP_WIDTH, TOWN_TILEMAP_HEIGHT
    if len(grid) < w * h:
        return None
    if start == goal:
        return [start]

    # Include the player's current tile value as walkable for non-European tilesets.
    walkable = set(TOWN_WALKABLE_TILES)
    if 0 <= start[0] < w and 0 <= start[1] < h:
        walkable.add(grid[start[1] * w + start[0]])
    if 0 <= goal[0] < w and 0 <= goal[1] < h:
        walkable.add(grid[goal[1] * w + goal[0]])

    npc_tiles: set[tuple[int, int]] = set()
    if avoid_npcs:
        for nx, ny, _ in read_npcs(ram):
            if (nx, ny) != start and (nx, ny) != goal:
                npc_tiles.add((nx, ny))

    def _bfs(blocked: set[tuple[int, int]]) -> list[tuple[int, int]] | None:
        q = deque([start])
        prev: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
        while q:
            cx, cy = q.popleft()
            if (cx, cy) == goal:
                path: list[tuple[int, int]] = []
                cur: tuple[int, int] | None = goal
                while cur is not None:
                    path.append(cur)
                    cur = prev[cur]
                path.reverse()
                return path
            for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
                nx, ny = cx + dx, cy + dy
                if not (0 <= nx < w and 0 <= ny < h):
                    continue
                if (nx, ny) in prev or (nx, ny) in blocked:
                    continue
                if grid[ny * w + nx] in walkable or (nx, ny) == goal:
                    prev[(nx, ny)] = (cx, cy)
                    q.append((nx, ny))
        return None

    path = _bfs(set(blocked_extra) | npc_tiles)
    if path is None and npc_tiles:
        # Retry without NPC blocking if a wandering NPC temporarily fills a choke point.
        path = _bfs(set(blocked_extra))
    return path
