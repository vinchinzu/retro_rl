"""Helpers for static vertical facility menus."""

from __future__ import annotations

from dataclasses import dataclass

from retro_harness.controls import action_from_snes_button_names
from .uwnh_state import UwnhState, read_state


MacroStep = tuple[tuple[str, ...], int]


@dataclass(frozen=True)
class StaticMenuConfig:
    move_button: str = "DOWN"
    move_frames: int = 8
    move_settle_frames: int = 20
    confirm_button: str = "A"
    confirm_frames: int = 8
    final_settle_frames: int = 120


def build_static_menu_macro(
    option_index: int,
    config: StaticMenuConfig | None = None,
) -> tuple[MacroStep, ...]:
    """Build a simple DOWN...A macro for a vertical static-choice menu."""
    if option_index < 0:
        raise ValueError(f"option_index must be >= 0, got {option_index}")

    cfg = config or StaticMenuConfig()
    steps: list[MacroStep] = []
    for _ in range(option_index):
        steps.append(((cfg.move_button,), cfg.move_frames))
        if cfg.move_settle_frames > 0:
            steps.append((("IDLE",), cfg.move_settle_frames))

    steps.append(((cfg.confirm_button,), cfg.confirm_frames))
    if cfg.final_settle_frames > 0:
        steps.append((("IDLE",), cfg.final_settle_frames))
    return tuple(steps)


def run_button_macro(
    env,
    macro: tuple[MacroStep, ...],
) -> UwnhState:
    """Replay a button macro and return the final RAM state."""
    for button_names, frames in macro:
        action = action_from_snes_button_names(
            button_names,
            action_size=env.action_space.shape[0],
        )
        for _ in range(frames):
            _obs, _reward, terminated, truncated, _info = env.step(action)
            if terminated or truncated:
                return read_state(env.get_ram())
    return read_state(env.get_ram())


def run_static_menu_selection(
    env,
    option_index: int,
    config: StaticMenuConfig | None = None,
) -> UwnhState:
    """Select one option from a static vertical menu and return the final state."""
    return run_button_macro(env, build_static_menu_macro(option_index, config=config))
