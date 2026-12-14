"""Helpers for loading and replaying recorded task JSON traces."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from retro_harness.controls import (
    SNES_BUTTON_NAME_TO_INDEX,
    action_from_snes_button_names,
    parse_snes_button_label,
)


PROJECT_DIR = Path(__file__).resolve().parent
TASKS_DIR = PROJECT_DIR / "tasks"

@dataclass(frozen=True)
class TaskSegment:
    label: str
    button_names: tuple[str, ...]
    frames: int

    @property
    def buttons(self) -> tuple[int, ...]:
        values: list[int] = []
        for name in self.button_names:
            button = SNES_BUTTON_NAME_TO_INDEX[name]
            if button is not None:
                values.append(button)
        return tuple(values)

    @property
    def is_idle(self) -> bool:
        return self.button_names == ("IDLE",)


@dataclass(frozen=True)
class RecordedTask:
    action: str
    from_state: str
    final_state_name: str | None
    completed_with_f6: bool
    total_frames: int
    inputs: tuple[TaskSegment, ...]
    raw: dict[str, object]

    @property
    def leading_idle_frames(self) -> int:
        total = 0
        for segment in self.inputs:
            if not segment.is_idle:
                break
            total += segment.frames
        return total

    @property
    def trailing_idle_frames(self) -> int:
        total = 0
        for segment in reversed(self.inputs):
            if not segment.is_idle:
                break
            total += segment.frames
        return total

    @property
    def non_idle_segments(self) -> tuple[TaskSegment, ...]:
        return tuple(segment for segment in self.inputs if not segment.is_idle)


def parse_button_label(label: str) -> tuple[str, ...]:
    return parse_snes_button_label(label)


def load_recorded_task(action_or_path: str | Path, task_dir: Path = TASKS_DIR) -> RecordedTask:
    path = Path(action_or_path)
    if not path.exists():
        path = task_dir / f"{action_or_path}.json"

    data = json.loads(path.read_text())
    inputs = tuple(
        TaskSegment(
            label=label,
            button_names=parse_button_label(label),
            frames=int(frames),
        )
        for label, frames in data.get("inputs", [])
    )
    return RecordedTask(
        action=str(data["action"]),
        from_state=str(data["from_state"]),
        final_state_name=data.get("final_state_name"),
        completed_with_f6=bool(data.get("completed_with_f6", False)),
        total_frames=int(data.get("total_frames", sum(segment.frames for segment in inputs))),
        inputs=inputs,
        raw=data,
    )


def replay_recorded_task(env, task: RecordedTask) -> None:
    """Replay a recorded task on an already-reset environment."""
    for segment in task.inputs:
        action = action_from_snes_button_names(
            segment.button_names,
            action_size=env.action_space.shape[0],
        )
        for _ in range(segment.frames):
            _obs, _reward, terminated, truncated, _info = env.step(action)
            if terminated or truncated:
                return
