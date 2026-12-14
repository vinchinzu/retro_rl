"""Reusable discovery helpers for outdoor building entry and clerk/menu probes.

These helpers are meant to replace one-off manual probing when we want to:

- sweep an outdoor town/dock anchor for reachable building-entry points
- record the RAM signature for each discovered entry
- walk a simple shop/harbor interior up to the clerk and advance the first
  one or two dialogue/menu steps
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

from retro_harness.controls import SNES_BUTTON_NAME_TO_INDEX
from .uwnh_screens import Screen, detect_screen
from .uwnh_state import UwnhState, read_state

if TYPE_CHECKING:
    from retro_harness.env import RetroEnv


@dataclass(frozen=True)
class StateFingerprint:
    screen: str
    game_mode: int | None
    port_id: int | None
    port_rom_index: int | None
    menu_indicator: int | None
    menu_depth: int | None
    local_x: int | None
    local_y: int | None
    indoor_x: int | None
    quantity_value: int | None
    gold: int | None

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class CapturedState:
    fingerprint: StateFingerprint
    snapshot: bytes

    def as_dict(self) -> dict[str, object]:
        payload = self.fingerprint.as_dict()
        payload["snapshot_size"] = len(self.snapshot)
        return payload


@dataclass(frozen=True)
class OutdoorPosition:
    path: tuple[str, ...]
    state: CapturedState

    def as_dict(self) -> dict[str, object]:
        return {
            "path": list(self.path),
            "state": self.state.as_dict(),
        }


@dataclass(frozen=True)
class EntryProbe:
    source_path: tuple[str, ...]
    action: str
    source: CapturedState
    outcome: CapturedState

    def as_dict(self) -> dict[str, object]:
        return {
            "sourcePath": list(self.source_path),
            "action": self.action,
            "source": self.source.as_dict(),
            "outcome": self.outcome.as_dict(),
        }


@dataclass(frozen=True)
class CounterInteraction:
    entry: CapturedState
    approach: CapturedState
    after_first_talk: CapturedState
    after_second_talk: CapturedState | None

    def as_dict(self) -> dict[str, object]:
        return {
            "entry": self.entry.as_dict(),
            "approach": self.approach.as_dict(),
            "afterFirstTalk": self.after_first_talk.as_dict(),
            "afterSecondTalk": (
                self.after_second_talk.as_dict() if self.after_second_talk is not None else None
            ),
        }


def fingerprint_state(state: UwnhState) -> StateFingerprint:
    return StateFingerprint(
        screen=detect_screen(state).value,
        game_mode=state.game_mode,
        port_id=state.port_id,
        port_rom_index=state.port_rom_index,
        menu_indicator=state.menu_indicator,
        menu_depth=state.menu_depth,
        local_x=state.local_x,
        local_y=state.local_y,
        indoor_x=state.indoor_x,
        quantity_value=state.quantity_value,
        gold=state.gold,
    )


def capture_state(env: "RetroEnv") -> CapturedState:
    return CapturedState(
        fingerprint=fingerprint_state(read_state(env.get_ram())),
        snapshot=env.em.get_state(),
    )


def restore_snapshot(env: "RetroEnv", snapshot: bytes) -> CapturedState:
    env.em.set_state(snapshot)
    return capture_state(env)


def pulse_button(
    env: "RetroEnv",
    button_name: str | None,
    *,
    hold_frames: int,
    settle_frames: int,
) -> CapturedState:
    action = [0] * env.action_space.shape[0]
    if button_name is not None:
        button_index = SNES_BUTTON_NAME_TO_INDEX[button_name]
        if button_index is not None:
            action[button_index] = 1

    for _ in range(hold_frames):
        _obs, _reward, terminated, truncated, _info = env.step(action)
        if terminated or truncated:
            break

    idle_action = [0] * env.action_space.shape[0]
    for _ in range(settle_frames):
        _obs, _reward, terminated, truncated, _info = env.step(idle_action)
        if terminated or truncated:
            break

    return capture_state(env)


def discover_outdoor_positions(
    env: "RetroEnv",
    *,
    directions: tuple[str, ...] = ("LEFT", "RIGHT"),
    max_pulses_per_direction: int = 12,
    hold_frames: tuple[int, ...] = (8, 12, 20),
    settle_frames: int = 30,
) -> tuple[OutdoorPosition, ...]:
    """Walk left/right from the current outdoor anchor and record unique spots."""

    root = capture_state(env)
    positions: list[OutdoorPosition] = [OutdoorPosition(path=(), state=root)]
    seen = {
        (
            root.fingerprint.screen,
            root.fingerprint.local_x,
            root.fingerprint.local_y,
            root.fingerprint.indoor_x,
        )
    }

    for direction in directions:
        current_path: tuple[str, ...] = ()
        current_snapshot = root.snapshot
        for _ in range(max_pulses_per_direction):
            current_state = restore_snapshot(env, current_snapshot)
            moved: CapturedState | None = None
            current_key = (
                current_state.fingerprint.screen,
                current_state.fingerprint.local_x,
                current_state.fingerprint.local_y,
                current_state.fingerprint.indoor_x,
            )
            for hold_frame_count in hold_frames:
                candidate = pulse_button(
                    env,
                    direction,
                    hold_frames=hold_frame_count,
                    settle_frames=settle_frames,
                )
                candidate_key = (
                    candidate.fingerprint.screen,
                    candidate.fingerprint.local_x,
                    candidate.fingerprint.local_y,
                    candidate.fingerprint.indoor_x,
                )
                if candidate_key != current_key:
                    moved = candidate
                    break
                restore_snapshot(env, current_snapshot)
            if moved is None:
                break
            if moved.fingerprint.screen != Screen.PORT_OVERVIEW.value:
                break

            key = (
                moved.fingerprint.screen,
                moved.fingerprint.local_x,
                moved.fingerprint.local_y,
                moved.fingerprint.indoor_x,
            )
            if key in seen:
                break

            current_path = current_path + (direction,)
            positions.append(OutdoorPosition(path=current_path, state=moved))
            seen.add(key)
            current_snapshot = moved.snapshot

    return tuple(positions)


def discover_outdoor_entry_probes(
    env: "RetroEnv",
    positions: tuple[OutdoorPosition, ...],
    *,
    probe_actions: tuple[str, ...] = ("UP", "A"),
    action_timings: dict[str, tuple[int, int]] | None = None,
) -> tuple[EntryProbe, ...]:
    """Probe each recorded outdoor position for building entry or dialogue."""

    timings = action_timings or {
        "UP": (20, 240),
        "A": (10, 120),
    }
    probes: list[EntryProbe] = []

    for position in positions:
        for action in probe_actions:
            hold_frames, settle_frames = timings[action]
            restore_snapshot(env, position.state.snapshot)
            outcome = pulse_button(
                env,
                action,
                hold_frames=hold_frames,
                settle_frames=settle_frames,
            )
            if outcome.fingerprint == position.state.fingerprint:
                continue
            probes.append(
                EntryProbe(
                    source_path=position.path,
                    action=action,
                    source=position.state,
                    outcome=outcome,
                )
            )

    return tuple(probes)


def approach_counter_and_talk(
    env: "RetroEnv",
    entry_snapshot: bytes,
    *,
    approach_button: str = "UP",
    max_approach_pulses: int = 4,
    approach_hold_frames: int = 12,
    approach_settle_frames: int = 30,
    talk_hold_frames: int = 10,
    talk_settle_frames: int = 120,
) -> CounterInteraction:
    """Walk upward inside an entry, then advance one or two talk/menu beats."""

    entry = restore_snapshot(env, entry_snapshot)
    approach = entry
    for _ in range(max_approach_pulses):
        candidate = pulse_button(
            env,
            approach_button,
            hold_frames=approach_hold_frames,
            settle_frames=approach_settle_frames,
        )
        if candidate.fingerprint.screen == Screen.DIALOGUE.value:
            approach = candidate
            break
        if (
            candidate.fingerprint.local_y == approach.fingerprint.local_y
            and candidate.fingerprint.indoor_x == approach.fingerprint.indoor_x
        ):
            break
        approach = candidate

    restore_snapshot(env, approach.snapshot)
    after_first_talk = pulse_button(
        env,
        "A",
        hold_frames=talk_hold_frames,
        settle_frames=talk_settle_frames,
    )

    after_second_talk: CapturedState | None = None
    if after_first_talk.fingerprint.screen == Screen.DIALOGUE.value:
        restore_snapshot(env, after_first_talk.snapshot)
        after_second_talk = pulse_button(
            env,
            "A",
            hold_frames=talk_hold_frames,
            settle_frames=talk_settle_frames,
        )

    return CounterInteraction(
        entry=entry,
        approach=approach,
        after_first_talk=after_first_talk,
        after_second_talk=after_second_talk,
    )
