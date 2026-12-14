"""Deterministic cold power-on to Level 1 (The Toy Factory) menu script for Toys (SNES)."""

from __future__ import annotations

from collections.abc import Iterator

from retro_harness.actions import buttons, idle_action
from retro_harness.input_script import FrameAction

# Verified cold power-on -> settled unpaused Level 1 frame count (taps START through logos/intro).
BOOT_SCRIPT_FRAMES = 1410


def boot_to_stage1_script() -> Iterator[FrameAction]:
    """Yield Clean controller inputs from power-on to settled unpaused Level 1.

    Taps START every 80 frames between frames 150 and 1349 to advance the Absolute
    Entertainment logo, copyright screen, General Zevo intro, and Zevo TV wall, then
    holds idle for 60 frames so Level 1 finishes fading in without triggering Pause.
    """
    for frame in range(1, BOOT_SCRIPT_FRAMES + 1):
        if 150 <= frame < 1350 and (frame % 80) in (0, 1, 2):
            yield FrameAction(buttons("START"), "boot_start")
        else:
            yield FrameAction(idle_action(), "boot_wait")
