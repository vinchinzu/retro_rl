#!/usr/bin/env python3
"""Record baseline menu sequences for UWNH.

This tool records human gameplay of menu actions and saves them as
reproducible task sequences in tasks/*.json.

Usage:
    uv run python scripts/record_menu_sequence.py \
      --action sell_goods \
      --state Market_Seville_PriceList \
      --save-state Market_Seville_SellQuantity
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(PROJECT_DIR.parent))

from retro_harness.controls import (
    describe_input_mapping,
    format_input_mapping,
    pressed_snes_buttons,
)
from retro_harness.env import make_env
from retro_harness.play_session import PlaySession
from uwnh.rom_manager import GAME_ID
from uwnh.uwnh_screens import detect_screen
from uwnh.uwnh_state import read_state


IDLE_LABEL = "IDLE"


@dataclass
class SequenceRecorder:
    """Compress per-frame actions into label@frames segments."""

    inputs: list[tuple[str, int]] = field(default_factory=list)
    total_frames: int = 0
    current_label: str | None = None
    current_frames: int = 0

    def observe_action(self, action: list[int]) -> None:
        label = format_action_label(action)
        self.total_frames += 1

        if self.current_label is None:
            self.current_label = label
            self.current_frames = 1
            return

        if label == self.current_label:
            self.current_frames += 1
            return

        self.flush_current()
        self.current_label = label
        self.current_frames = 1

    def flush_current(self) -> None:
        if self.current_label is None or self.current_frames <= 0:
            return
        self.inputs.append((self.current_label, self.current_frames))
        self.current_label = None
        self.current_frames = 0


def format_action_label(action: list[int]) -> str:
    buttons = pressed_snes_buttons(action)
    if not buttons:
        return IDLE_LABEL
    return "+".join(buttons)


def snapshot_env(env) -> dict[str, object]:
    ram = env.get_ram()
    state = read_state(ram)
    return {
        "ram_sha256": hashlib.sha256(bytes(ram)).hexdigest(),
        "screen": detect_screen(state).value,
        "state": state.as_dict(),
    }


def task_input_metadata() -> dict[str, object]:
    return {
        "label_semantics": (
            "SNES internal button names after controller mapping and direction sanitization"
        ),
        "mapping": describe_input_mapping(),
    }


def record_sequence(
    action_name: str,
    from_state: str,
    note: str | None = None,
    save_state_name: str | None = None,
):
    """Record a menu sequence interactively.
    
    The user plays through the menu action, and we capture:
    - Initial RAM state hash
    - Input sequence with frame counts
    - Final RAM state hash
    - Duration
    """
    env = make_env(
        game=GAME_ID,
        state=from_state,
        game_dir=PROJECT_DIR,
        render_mode="rgb_array",
    )
    
    env.reset()
    initial_snapshot = snapshot_env(env)

    session = PlaySession(
        env,
        game_dir=str(PROJECT_DIR),
        game=GAME_ID,
        scale=3,
        title=f"Record: {action_name} (from {from_state})",
    )
    session.on_trigger_load = lambda _slot: None
    session.on_trigger_save = lambda _slot: None

    recorder = SequenceRecorder()
    final_snapshot = initial_snapshot
    completed_with_f6 = False
    input_metadata = task_input_metadata()

    def on_step(_obs, _reward, _done, _info):
        recorder.observe_action(session._last_action_post_sanitize)

    def on_hud(_info):
        lines = [
            f"Recording: {action_name}",
            f"From: {from_state}",
            f"Pad: {format_input_mapping(input_metadata['mapping'])}",
            f"Segments: {len(recorder.inputs)}",
            f"Current: {recorder.current_label or IDLE_LABEL}@{recorder.current_frames}",
            "",
            "Instructions:",
            "1. Navigate menus to complete action",
            "2. Press F6 to finalize recording",
            "3. F5=quicksave, F1=reload quicksave, F7/F8 disabled",
            "4. ESC closes without a final-state save",
        ]
        if save_state_name:
            lines.append(f"F6 also saves state: {save_state_name}")
        return lines

    def on_key_down(key):
        import pygame

        nonlocal completed_with_f6
        if key == pygame.K_F6:
            completed_with_f6 = True
            if save_state_name:
                session.save_state(save_state_name)
            session.running = False
            return True

        if key == pygame.K_F5:
            session.save_state()
            return True

        if key == pygame.K_F1:
            session.load_state()
            return True

        if key in (pygame.K_F7, pygame.K_F8):
            print("[RECORD] F7/F8 disabled here; use F5 to quicksave, F1 to reload.")
            return True

        return False

    def on_close():
        nonlocal final_snapshot
        final_snapshot = snapshot_env(env)

    session.on_step = on_step
    session.on_hud = on_hud
    session.on_key_down = on_key_down
    session.on_close = on_close

    print(f"Recording sequence: {action_name}")
    print(f"From state: {from_state}")
    print(f"[INPUT] {format_input_mapping(input_metadata['mapping'])}")
    print("Play through the menu action, then press F6 to finalize the JSON trace.")
    if save_state_name:
        print(f"F6 will also save final state: {save_state_name}")
    
    session.run()

    recorder.flush_current()
    
    task_data = {
        "action": action_name,
        "from_state": from_state,
        "final_state_name": save_state_name,
        "recorded_at": datetime.now().isoformat(),
        "completed_with_f6": completed_with_f6,
        "total_frames": recorder.total_frames,
        "inputs": recorder.inputs,
        "input_metadata": input_metadata,
        "initial_snapshot": initial_snapshot,
        "final_snapshot": final_snapshot,
        "note": note or f"Manual recording of {action_name}",
    }
    
    output_path = PROJECT_DIR / "tasks" / f"{action_name}.json"
    output_path.parent.mkdir(exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(task_data, f, indent=2)
    
    print(f"\nSaved to: {output_path}")
    print(f"Recorded {len(recorder.inputs)} input segments over {recorder.total_frames} frames")
    if not completed_with_f6:
        print("Warning: session ended without F6; JSON trace was saved anyway.")


def main():
    parser = argparse.ArgumentParser(
        description="Record menu action sequences"
    )
    parser.add_argument(
        "--action",
        required=True,
        help="Action name (e.g., buy_food, hire_crew)"
    )
    parser.add_argument(
        "--state",
        default="PortMenu_Lisbon",
        help="Starting state name"
    )
    parser.add_argument(
        "--note",
        help="Optional description"
    )
    parser.add_argument(
        "--save-state",
        help="Optional final state name to save in custom_integrations/ when F6 is pressed",
    )
    
    args = parser.parse_args()
    record_sequence(args.action, args.state, args.note, args.save_state)


if __name__ == "__main__":
    main()
