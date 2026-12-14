"""North Palace Exit -> Town of Rauru -> Shield Spell reactive policy.

M3 isolated segment: from ``NorthPalaceExit`` (overworld tile 23, 52), follow
the West Hyrule road to Town of Rauru (46, 54) with zero random encounters,
cross East Rauru (area 2) to West Rauru (area 1), talk to the Shield lady at
the white house (page 2, x ~ 22..40), enter her house (area 48), and descend
to the Wise Man (area 36) to learn the Shield spell (``$077B == 1``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from retro_harness.input_script import FrameAction
from retro_harness.nes import nes_action, nes_idle_action

from zelda_ii.ram import (
    AREA_RAURU_EAST,
    AREA_RAURU_SHIELD_BASEMENT,
    AREA_RAURU_SHIELD_HOUSE,
    AREA_RAURU_WEST,
    has_shield_spell,
    read_snapshot,
)

SEGMENT_MAX_FRAMES = 3600
STALL_FRAMES = 450
SETTLE_FRAMES = 10

# Strictly road tiles from North Palace (23, 52) to Town of Rauru (46, 54).
# Staying on road tiles prevents random overworld shadow encounters.
RAURU_ROAD_WAYPOINTS: tuple[tuple[int, int], ...] = (
    (35, 52),
    (35, 51),
    (36, 51),
    (36, 50),
    (37, 50),
    (37, 49),
    (38, 49),
    (38, 48),
    (39, 48),
    (39, 47),
    (40, 47),
    (40, 46),
    (41, 46),
    (41, 45),
    (47, 45),
    (47, 54),
    (46, 54),
)

SHIELD_DOOR_WAIT_X = 2 * 256 + 40  # page 2, px 40 (outside white house)
SHIELD_DOOR_ENTER_X = 2 * 256 + 24  # page 2, px 24 (doorway center)
DIALOGUE_READ_FRAMES = 170
DOOR_OPEN_WAIT_FRAMES = 135


@dataclass
class RauruShieldPolicy:
    """Closed-loop controller from ``NorthPalaceExit`` to learning Shield."""

    wp_idx: int = 0
    west_wait_frames: int = 0
    dlg_frames: int = 0
    invited: bool = False
    post_invite_frames: int = 0
    indoor_frames: int = 0
    reasons: dict[str, int] = field(default_factory=dict)

    def _emit(self, action, reason: str) -> FrameAction:
        self.reasons[reason] = self.reasons.get(reason, 0) + 1
        return FrameAction(action, reason)

    def tick(self, ram: Any, frame: int = 0) -> FrameAction:
        snap = read_snapshot(ram)
        if snap.dead:
            return self._emit(nes_idle_action(), "dead")
        if snap.has_shield:
            return self._emit(nes_idle_action(), "clear_hold")
        if snap.in_transition:
            return self._emit(nes_idle_action(), "transition")

        if snap.overworld:
            return self._tick_overworld(snap.ow_x, snap.ow_y)

        if not snap.side_scroll or snap.player_y == 0:
            return self._emit(nes_idle_action(), "spawn_wait")

        if snap.area == AREA_RAURU_EAST:
            return self._emit(nes_action("LEFT"), "rauru_east_left")

        if snap.area == AREA_RAURU_WEST:
            return self._tick_rauru_west(snap.world_x, snap.in_dialogue)

        if snap.area in (AREA_RAURU_SHIELD_HOUSE, AREA_RAURU_SHIELD_BASEMENT):
            return self._tick_shield_house(snap.in_dialogue)

        return self._emit(nes_idle_action(), "unexpected_area")

    def _tick_overworld(self, ox: int, oy: int) -> FrameAction:
        while self.wp_idx < len(RAURU_ROAD_WAYPOINTS):
            wx, wy = RAURU_ROAD_WAYPOINTS[self.wp_idx]
            if (ox, oy) == (wx, wy):
                self.wp_idx += 1
            else:
                if ox < wx:
                    return self._emit(nes_action("RIGHT"), "ow_east")
                if ox > wx:
                    return self._emit(nes_action("LEFT"), "ow_west")
                if oy < wy:
                    return self._emit(nes_action("DOWN"), "ow_south")
                return self._emit(nes_action("UP"), "ow_north")
        return self._emit(nes_action("LEFT"), "ow_enter_rauru")

    def _tick_rauru_west(self, world_x: int, in_dialogue: bool) -> FrameAction:
        if in_dialogue:
            self.dlg_frames += 1
            if self.dlg_frames >= DIALOGUE_READ_FRAMES and self.dlg_frames % 12 == 0:
                self.invited = True
                return self._emit(nes_action("B"), "dismiss_invite")
            return self._emit(nes_idle_action(), "read_invite")

        if not self.invited:
            if world_x > SHIELD_DOOR_WAIT_X:
                return self._emit(nes_action("LEFT"), "approach_white_house")
            self.west_wait_frames += 1
            if self.west_wait_frames > 40 and self.west_wait_frames % 10 == 0:
                return self._emit(nes_action("B"), "talk_shield_lady")
            return self._emit(nes_idle_action(), "wait_shield_lady")

        self.post_invite_frames += 1
        if self.post_invite_frames < DOOR_OPEN_WAIT_FRAMES:
            return self._emit(nes_idle_action(), "wait_door_open")
        if self.post_invite_frames % 2 == 0:
            return self._emit(nes_action("UP"), "enter_shield_house")
        if world_x > SHIELD_DOOR_ENTER_X + 2:
            return self._emit(nes_action("LEFT"), "align_door_left")
        if world_x < SHIELD_DOOR_ENTER_X - 2:
            return self._emit(nes_action("RIGHT"), "align_door_right")
        return self._emit(nes_idle_action(), "align_door_hold")

    def _tick_shield_house(self, in_dialogue: bool) -> FrameAction:
        self.indoor_frames += 1
        if in_dialogue:
            if self.indoor_frames % 24 == 0:
                return self._emit(nes_action("B"), "advance_wise_man")
            return self._emit(nes_idle_action(), "read_wise_man")
        return self._emit(nes_action("RIGHT"), "walk_to_wise_man")

    def __call__(self, ram: Any, frame: int, _ctx: Any = None):
        """Adapter for ``retro_harness.segments.run_policy``."""
        return self.tick(ram, frame).action


def eval_rauru_shield(ram: bytes, _frame: int, ctx: RauruShieldPolicy | None = None) -> tuple[float, bool, bool]:
    """Progress score, done flag, and death flag for ``run_policy``."""
    snap = read_snapshot(ram)
    if snap.dead:
        return -1.0, False, True
    if has_shield_spell(ram):
        return 1000.0, True, False

    if snap.overworld:
        wp_idx = ctx.wp_idx if ctx is not None else 0
        if wp_idx < len(RAURU_ROAD_WAYPOINTS):
            wx, wy = RAURU_ROAD_WAYPOINTS[wp_idx]
            dist = abs(snap.ow_x - wx) + abs(snap.ow_y - wy)
        else:
            dist = 0
        return float(wp_idx * 5.0 - dist * 0.1), False, False

    if not snap.side_scroll or snap.player_y == 0:
        return 0.0, False, False

    if snap.area == AREA_RAURU_EAST:
        return 120.0 + max(0, 1024 - snap.world_x) * 0.05, False, False
    if snap.area == AREA_RAURU_WEST:
        bonus = 0.0
        if ctx is not None:
            if ctx.invited:
                bonus += 40.0 + min(ctx.post_invite_frames, DOOR_OPEN_WAIT_FRAMES) * 0.1
            elif snap.in_dialogue:
                bonus += 20.0 + min(ctx.dlg_frames, DIALOGUE_READ_FRAMES) * 0.1
            else:
                bonus += min(ctx.west_wait_frames, 120) * 0.05
        return 200.0 + max(0, 1024 - snap.world_x) * 0.05 + bonus, False, False
    if snap.area == AREA_RAURU_SHIELD_HOUSE:
        return 350.0 + snap.world_x * 0.05, False, False
    if snap.area == AREA_RAURU_SHIELD_BASEMENT:
        return 450.0 + snap.world_x * 0.05, False, False
    return 100.0, False, False
