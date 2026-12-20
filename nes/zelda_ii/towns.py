"""Town navigation, NPC quest, healer, and spell-learning policies for Zelda II."""

from __future__ import annotations

from zelda_ii.checkpoints import TapeRecorder
from zelda_ii.menus import boot_to_level1_script
from zelda_ii.north_palace import LeavePalacePolicy
from zelda_ii.overworld import walk_overworld
from zelda_ii.ram import (
    AREA_RAURU_EAST,
    AREA_RAURU_SHIELD_BASEMENT,
    AREA_RAURU_SHIELD_HOUSE,
    AREA_RAURU_WEST,
    OW_RAURU_TOWN,
    read_snapshot,
)
from zelda_ii.rauru import RauruShieldPolicy
from zelda_ii.sidescroll import (
    dismiss_dialogue,
    enter_door,
    wait_transition,
    walk_to_x,
    walk_until_exit,
)


def run_cold_boot_to_north_palace_exit(rec: TapeRecorder) -> bool:
    """Cold power-on -> Slot 1 -> North Palace -> Overworld (23, 52)."""
    for fa in boot_to_level1_script():
        rec.step_row(fa.action)
        s = read_snapshot(rec.read_ram())
        if s.side_scroll and s.flag == 1 and s.health == 127 and s.player_y == 176:
            break
    else:
        return False

    lp = LeavePalacePolicy()
    for _ in range(900):
        fa = lp.tick(rec.read_ram())
        rec.step_row(fa.action)
        if read_snapshot(rec.read_ram()).overworld:
            rec.idle(8)
            return True
    return False


def run_rauru_shield_and_exit(rec: TapeRecorder) -> bool:
    """From North Palace Exit (23, 52), walk road to Rauru, learn Shield, exit town."""
    if not walk_overworld(rec, OW_RAURU_TOWN, expect_enter=True):
        return False
    if not wait_transition(rec):
        return False

    # Use proven indoor RauruShieldPolicy to learn Shield ($077B == 1)
    rp = RauruShieldPolicy()
    for f in range(3000):
        fa = rp.tick(rec.read_ram(), f)
        rec.step_row(fa.action)
        if read_snapshot(rec.read_ram()).has_shield:
            break
    else:
        return False

    # Dismiss remaining dialogue and walk left out of basement -> house -> Rauru West -> Overworld
    dismiss_dialogue(rec)
    for _ in range(8):
        s = read_snapshot(rec.read_ram())
        if s.overworld:
            rec.idle(8)
            return True
        if s.area in (AREA_RAURU_SHIELD_BASEMENT, AREA_RAURU_SHIELD_HOUSE, AREA_RAURU_WEST):
            if not walk_until_exit(rec, "L", max_frames=1200, jump_obstacles=True):
                return False
            wait_transition(rec)
        elif s.area == AREA_RAURU_EAST:
            if not walk_until_exit(rec, "R", max_frames=1200, jump_obstacles=True):
                return False
            wait_transition(rec)
        else:
            if not walk_until_exit(rec, "L", max_frames=1200, jump_obstacles=True):
                return False
            wait_transition(rec)

    return read_snapshot(rec.read_ram()).overworld


def finish_wise_man_spell(rec: TapeRecorder, max_frames: int = 800) -> None:
    """Wait out Wise Man spell fanfare/dialogue ($074C -> 0) and close the spell popup."""
    # Phase 1: Wait for Wise Man dialogue ($074C) to finish completely
    for f in range(max_frames):
        s = read_snapshot(rec.read_ram())
        if not s.in_dialogue and f > 40:
            break
        if f > 50 and f % 30 == 0:
            rec.step_chord("B", 2)
        else:
            rec.idle(1)

    # Phase 2: Wait briefly for spell popup, then close with START until L moves Link!
    rec.idle(40)
    for _ in range(8):
        wx0 = read_snapshot(rec.read_ram()).world_x
        rec.step_chord("L", 16)
        if read_snapshot(rec.read_ram()).world_x != wx0:
            return
        rec.step_chord("ST", 2)
        rec.idle(24)


def exit_town_to_overworld(rec: TapeRecorder, direction: str = "L") -> bool:
    """Exit any town interior/exterior back to the overworld."""
    for _ in range(10):
        s = read_snapshot(rec.read_ram())
        if s.overworld:
            rec.idle(6)
            return True
        if s.in_dialogue:
            dismiss_dialogue(rec)
            continue
        if not walk_until_exit(rec, direction, max_frames=1500, jump_obstacles=True):
            return False
        wait_transition(rec)
    return read_snapshot(rec.read_ram()).overworld


def talk_npc_and_enter_door(
    rec: TapeRecorder,
    *,
    wait_x: int,
    door_x: int,
    wait_before_talk: int = 40,
    door_open_wait: int = 135,
    max_frames: int = 900,
) -> bool:
    """Generic town Wise Man / Healer lady invite pattern.

    Walks to ``wait_x``, taps B until dialogue opens, reads/dismisses it, waits
    for the NPC to open the door, then aligns at ``door_x`` and presses UP.
    """
    if not walk_to_x(rec, wait_x, tol=6, max_frames=max_frames, jump_obstacles=False):
        return False

    # Tap B periodically to talk to the NPC standing near the door
    for f in range(360):
        s = read_snapshot(rec.read_ram())
        if s.in_dialogue:
            break
        if f >= wait_before_talk and f % 10 == 0:
            rec.step_chord("B", 2)
        else:
            rec.idle(1)
    else:
        return False

    # Read and dismiss invite dialogue
    dismiss_dialogue(rec, max_frames=360)
    # Wait for NPC to walk inside and open the door
    rec.idle(door_open_wait)
    return enter_door(rec, door_x, tol=4, max_frames=300)
