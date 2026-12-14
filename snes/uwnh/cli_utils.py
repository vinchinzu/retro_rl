#!/usr/bin/env python3
"""Shared CLI utilities for UWNH command handlers."""

from __future__ import annotations

import sys
from typing import Iterable

from .rom_manager import (
    ROOT_DIR,
    available_states,
    _state_path,
)


def ensure_root_on_path() -> None:
    root = str(ROOT_DIR)
    if root not in sys.path:
        sys.path.insert(0, root)


def missing_state_message(state: str) -> str:
    states = available_states()
    extra = f"Available states: {', '.join(states)}" if states else "No named states are published yet."
    return (
        f"State '{state}' was requested but {_state_path(state)} does not exist.\n"
        f"{extra}\n"
        "Use '--state NONE' for a cold boot or 'capture-state' to publish a named state."
    )


def apply_requested_cheats(env, cheat_specs: Iterable[str]):
    from .uwnh_cheats import apply_cheats

    applied = apply_cheats(env, cheat_specs)
    if applied:
        labels = ", ".join(preset.name for preset in applied)
        print(f"[CHEATS] {labels}")
    return applied
