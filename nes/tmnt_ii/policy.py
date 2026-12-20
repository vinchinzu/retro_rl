"""Reactive combat policies for TMNT II: The Arcade Game (NES).

Includes:
- ``Stage1Policy``: legacy M3 score-gated Stage 1 wave policy (kept for unit tests).
- ``reactive_policy``: full-game WRAM-aware beat-'em-up policy used as Branch 0
  of ``policy_beam_search`` across Scenes 1-11 (including bosses, skateboard
  auto-scrollers, and Shredder's real-vs-clone rule).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from retro_harness.input_script import FrameAction
from retro_harness.nes import nes_action, nes_idle_action
from tmnt_ii.ram import (
    ADDR_HEALTH,
    ADDR_P1_IFRAMES,
    ADDR_PLAYER_FLAGS,
    ADDR_PLAYER_STATE,
    ADDR_SCREEN_LOCK,
    ADDR_SCROLL_FREE,
    ADDR_STAGE,
    STAGE_SAFE_Y,
    find_boss,
    read_entities,
    read_player_pos,
    read_scroll_x,
    read_shredder_clone,
)

# NES 9-button bitmask constants matching retro_harness.search (_row_to_mask):
# [B, NULL, SELECT, START, UP, DOWN, LEFT, RIGHT, A]
MASK_B = 1 << 0
MASK_SELECT = 1 << 2
MASK_START = 1 << 3
MASK_UP = 1 << 4
MASK_DOWN = 1 << 5
MASK_LEFT = 1 << 6
MASK_RIGHT = 1 << 7
MASK_A = 1 << 8


@dataclass
class Stage1Policy:
    """Score-gated Stage 1 combat policy (legacy M3)."""

    target_score: int = 5

    def tick(self, *, frame: int, score: int, health: int) -> FrameAction:
        """Choose one frame of controller input."""
        if health <= 0:
            return FrameAction(nes_idle_action(), "dead")
        if score < 3:
            return self._open(frame)
        if score < self.target_score:
            return self._face_left_lock(frame)
        return self._push(frame)

    def _open(self, frame: int) -> FrameAction:
        phase = frame % 25
        if phase < 5:
            return FrameAction(nes_action("RIGHT"), "open_walk")
        if phase < 8:
            return FrameAction(nes_action("A"), "open_jump")
        if phase < 16:
            return FrameAction(nes_action("B"), "open_attack")
        if phase < 20:
            return FrameAction(nes_action("RIGHT", "B"), "open_rb")
        return FrameAction(nes_action("B"), "open_attack")

    def _face_left_lock(self, frame: int) -> FrameAction:
        phase = frame % 20
        if phase < 4:
            return FrameAction(nes_action("LEFT"), "lock_face")
        if phase < 12:
            return FrameAction(nes_action("B"), "lock_attack")
        if phase < 15:
            return FrameAction(nes_action("LEFT", "B"), "lock_lb")
        if phase < 17:
            return FrameAction(nes_action("A"), "lock_jump")
        return FrameAction(nes_action("B"), "lock_attack")

    def _push(self, frame: int) -> FrameAction:
        phase = frame % 30
        if phase < 8:
            return FrameAction(nes_action("RIGHT"), "push_walk")
        if phase < 18:
            return FrameAction(nes_action("B"), "push_attack")
        if phase < 22:
            return FrameAction(nes_action("LEFT"), "push_face")
        return FrameAction(nes_action("B"), "push_attack")


def _clamp(val: int, lo: int, hi: int) -> int:
    return lo if val < lo else (hi if val > hi else val)


def _jump_kick_mask(dx: int, phase: int) -> int:
    """Rising-edge jump-kick (A -> B + horizontal dir) with 3-frame pulses for lag safety."""
    hdir = MASK_RIGHT if dx >= 0 else MASK_LEFT
    p = phase % 16
    if p < 3:
        return hdir | MASK_A
    if p < 7:
        return hdir
    if p < 11:
        return hdir | MASK_B
    return hdir


def _special_mask(dx: int, phase: int) -> int:
    """0-HP-cost special attack (2f dir+A -> 2f dir+A+B; 4 HP damage, lag-safe 1-shot)."""
    hdir = MASK_RIGHT if dx >= 0 else MASK_LEFT
    p = phase % 10
    if p < 2:
        return hdir
    if p < 4:
        return hdir | MASK_A
    if p < 6:
        return hdir | MASK_A | MASK_B
    return 0


def reactive_policy(ram: bytes | memoryview, frame: int, ctx: dict[str, Any] | None = None) -> int:
    """Full-game WRAM-aware reactive beat-'em-up policy returning a NES 9-bit mask.

    Designed to be fast (<30 us/frame) and picklable for ``policy_beam_search`` Branch 0.
    """
    hp = int(ram[ADDR_HEALTH])
    if hp == 0:
        return 0

    stage = int(ram[ADDR_STAGE])
    if stage >= 12:
        return 0

    px, py, pz = read_player_pos(ram)
    y_min, y_max = STAGE_SAFE_Y.get(stage, (136, 212))
    y_mid = (y_min + y_max) // 2

    # Stage 7: Highway / Skateboard auto-scrolling section (Stage 6 is on-foot highway!).
    if stage == 7:
        entities = read_entities(ram)
        # Filter nearby oncoming enemies
        near = [e for e in entities if 12 <= e.x <= 244]
        if near:
            tgt = min(near, key=lambda e: abs(e.x - px) + 2 * abs(e.y - py))
            dx = tgt.x - px
            ty = _clamp(tgt.y, y_min, y_max)
            dy = ty - py
            if abs(dy) <= 10 and -20 <= dx <= 42:
                # Jump-kick airborne / fast skateboard enemies, A+B for close grounded ones
                if (tgt.y - tgt.vis_y) > 10 or abs(dx) > 26:
                    return _jump_kick_mask(dx, frame)
                return _special_mask(dx, frame)
            mask = 0
            if dy > 4:
                mask |= MASK_DOWN
            elif dy < -4:
                mask |= MASK_UP
            if px > 120:
                mask |= MASK_LEFT
            elif px < 72:
                mask |= MASK_RIGHT
            return mask
        # Keep turtle positioned near left-mid lane with safe Y
        mask = 0
        if px > 110:
            mask |= MASK_LEFT
        elif px < 72:
            mask |= MASK_RIGHT
        if py > y_mid + 8:
            mask |= MASK_UP
        elif py < y_mid - 8:
            mask |= MASK_DOWN
        return mask

    # Boss combat mode (when a verified stage boss is active).
    boss = find_boss(ram)
    if boss is not None:
        # Clear close non-boss minions (e.g., Baxter's Mousers) if they crowd us
        minions = [
            e
            for e in read_entities(ram)
            if e.slot != boss.slot and 8 <= e.x <= 248 and abs(e.x - px) <= 36 and abs(e.y - py) <= 18
        ]
        if minions:
            m = min(minions, key=lambda e: abs(e.x - px) + abs(e.y - py))
            dx = m.x - px
            dy = _clamp(m.y, y_min, y_max) - py
            if abs(dy) <= 7 and abs(dx) <= 32:
                return _special_mask(dx, frame)
            mask = 0
            if dx > 16:
                mask |= MASK_RIGHT
            elif dx < -16:
                mask |= MASK_LEFT
            if dy > 3:
                mask |= MASK_DOWN
            elif dy < -3:
                mask |= MASK_UP
            return mask

        # Stage 11 Shredder rule: avoid the clone in slot 10, only attack Real Shredder (slot 7)!
        clone = read_shredder_clone(ram)
        if clone is not None and abs(clone.y - py) <= 16 and abs(clone.x - px) <= 64:
            # Peel vertically away from clone's horizontal beam plane
            evade_y = MASK_UP if py >= y_mid else MASK_DOWN
            evade_x = MASK_LEFT if clone.x > px else MASK_RIGHT
            return evade_y | evade_x

        bx = _clamp(boss.x, 16, 240)
        by = _clamp(boss.y, y_min, y_max)
        bz = max(0, boss.y - boss.vis_y)
        dx = bx - px
        dy = by - py

        # Aerial bosses (Baxter Human/Fly) or mid-range boss approach: use Jump-Kick!
        use_jump_kick = (
            boss.etype in (85, 87, 103, 109)
            or bz > 10
            or (ctx is not None and ctx.get("boss_style") == "jump_kick")
        )

        # Hit-and-run cycle: attack when aligned, peel off vertically on recovery frames
        if abs(dy) <= 8 and 10 <= abs(dx) <= 44:
            if use_jump_kick:
                return _jump_kick_mask(dx, frame)
            if abs(dx) <= 34:
                return _special_mask(dx, frame)
            return _jump_kick_mask(dx, frame)

        # If we are too close horizontally (<10px) or lined up from afar (>52px), offset Y to dodge!
        mask = 0
        if abs(dx) > 56:
            # Approach diagonally off-axis so lasers/charges/beams miss!
            target_y = _clamp(by - 26 if by > y_mid else by + 26, y_min, y_max)
            mask |= MASK_RIGHT if dx > 0 else MASK_LEFT
            if target_y > py + 4:
                mask |= MASK_DOWN
            elif target_y < py - 4:
                mask |= MASK_UP
            return mask

        # Within strike band: align X to ~26px flank and align Y to boss!
        tx = _clamp(bx - 28 if px <= bx else bx + 28, 20, 236)
        if tx > px + 4:
            mask |= MASK_RIGHT
        elif tx < px - 4:
            mask |= MASK_LEFT
        if by > py + 3:
            mask |= MASK_DOWN
        elif by < py - 3:
            mask |= MASK_UP
        return mask

    # Normal beat-'em-up wave combat.
    entities = read_entities(ram)
    if entities:
        # Prefer enemies actually on screen, closest weighted by Y-depth
        on_screen = [e for e in entities if 6 <= e.x <= 250]
        pool = on_screen if on_screen else entities
        tgt = min(pool, key=lambda e: abs(e.x - px) + 2.2 * abs(e.y - py))
        ex = _clamp(tgt.x, 12, 244)
        ey = _clamp(tgt.y, y_min, y_max)
        ez = max(0, tgt.y - tgt.vis_y)
        dx = ex - px
        dy = ey - py

        if abs(dy) <= 8 and abs(dx) <= 38:
            if ez > 14:
                return _jump_kick_mask(dx, frame)
            return _special_mask(dx, frame)

        mask = 0
        tx = _clamp(ex - 22 if px <= ex else ex + 22, 18, 238)
        if tx > px + 4:
            mask |= MASK_RIGHT
        elif tx < px - 4:
            mask |= MASK_LEFT
        if ey > py + 3:
            mask |= MASK_DOWN
        elif ey < py - 3:
            mask |= MASK_UP
        return mask

    # No active enemies: advance RIGHT (or DOWN+RIGHT on 0x0043&0x80 diagonal alleys!).
    mask = 0
    locked = int(ram[ADDR_SCREEN_LOCK]) != 0
    diag_scroll = (int(ram[ADDR_SCROLL_FREE]) & 0x80) != 0
    if diag_scroll and not locked:
        # Diagonal down-right street (e.g., Stage 2 alley): hold DOWN+RIGHT cleanly!
        return MASK_DOWN | MASK_RIGHT

    # Stage 10 Technodrome red boss door at scroll_x >= 2800: smash it open to spawn General Traag!
    if stage == 10 and not locked and read_scroll_x(ram) >= 2800:
        if px < 185:
            return MASK_RIGHT
        if py < 194:
            return MASK_DOWN | MASK_RIGHT
        if py > 210:
            return MASK_UP | MASK_RIGHT
        return _special_mask(1, frame)

    # Jump cleanly over floor spike/laser hazards (e.g., Stage 9 Dojo bamboo spikes type 161)
    if not locked:
        for i in range(4, 18):
            htype = int(ram[0x424 + i])
            if htype in (160, 161):
                hx = int(ram[0x47E + i])
                hy = int(ram[0x4A2 + i])
                if -4 <= hx - px <= 38 and abs(hy - py) <= 22:
                    return MASK_RIGHT | MASK_A

    if locked and px > 180:
        mask |= MASK_LEFT
    elif locked and px < 80:
        mask |= MASK_RIGHT
    else:
        mask |= MASK_RIGHT

    # Keep Y safely inside the walkable band
    if py > y_max - 10:
        mask |= MASK_UP
    elif py < y_min + 10:
        mask |= MASK_DOWN
    return mask
