"""Shared building blocks for every closed-loop UWNH task.

``PulseTask`` owns the bookkeeping all menu/story/battle tasks need: a frame
budget, a named phase, and rising-edge button pulses (hold ``n`` frames, then
settle). ``PromptInputDriver`` types into the game's one live digit prompt.

A subclass calls ``_reset_base()`` from ``reset`` and ``_begin_step()`` first
thing in ``step``; a non-``None`` return means the base already decided this
frame (timeout, held button, or settle).
"""

from __future__ import annotations

from retro_harness.protocol import ActionResult, TaskResult, TaskStatus, WorldState

from .nav_primitives import IDLE, PRESS_A, PRESS_DOWN, PRESS_RIGHT, PRESS_UP
from .uwnh_screens import describe_screen
from .uwnh_state import UwnhState


class PulseTask:
    """Frame budget + phase + pulse/settle bookkeeping for closed-loop tasks."""

    name: str = "task"
    max_frames: int = 6000
    #: Default pulse shape; override per class when a screen needs other timing.
    HOLD = 5
    SETTLE = 18

    _frames = 0
    _phase = "init"
    _phase_frames = 0
    _cooldown = 0
    _hold_btn = None
    _hold_left = 0
    _error: str | None = None

    # -- lifecycle ----------------------------------------------------------

    def can_start(self, world: WorldState) -> bool:
        del world
        return True

    def _reset_base(self, phase: str = "init") -> None:
        self._frames = 0
        self._error = None
        self._enter_phase(phase)

    def _enter_phase(self, phase: str) -> None:
        self._phase = phase
        self._phase_frames = 0
        self._cooldown = 0
        self._hold_btn = None
        self._hold_left = 0

    def _tick(self, state: UwnhState | None = None) -> TaskResult | None:
        """Count the frame; fail on a recorded error or an exhausted budget.

        Pass ``state`` so a timeout reports the screen signature it died on.
        """
        if self._error is not None:
            return self._fail(self._error)
        self._frames += 1
        self._phase_frames += 1
        if self._frames > self.max_frames:
            seen = f" [{describe_screen(state)}]" if state is not None else ""
            return self._fail(f"timeout phase={self._phase} after {self.max_frames} frames{seen}")
        return None

    def _tick_hold_or_cooldown(self) -> TaskResult | None:
        if self._hold_left > 0 and self._hold_btn is not None:
            self._hold_left -= 1
            return self._run(self._hold_btn, "hold")
        if self._cooldown > 0:
            self._cooldown -= 1
            return self._run(IDLE, "settle")
        return None

    def _begin_step(self, state: UwnhState | None = None) -> TaskResult | None:
        return self._tick(state) or self._tick_hold_or_cooldown()

    # -- results ------------------------------------------------------------

    def _run(self, action, reason: str) -> TaskResult:
        return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=action, reason=f"{self.name}: {reason}"))

    def _ok(self, reason: str) -> TaskResult:
        return TaskResult(status=TaskStatus.SUCCESS, action=ActionResult(action=IDLE, reason=f"{self.name}: {reason}"))

    def _fail(self, reason: str) -> TaskResult:
        return TaskResult(status=TaskStatus.FAILURE, reason=f"{self.name}: {reason}")

    # -- buttons ------------------------------------------------------------

    def _pulse(self, btn, reason: str, *, hold: int | None = None, settle: int | None = None) -> TaskResult:
        """Press ``btn`` for ``hold`` frames, then idle ``settle`` frames."""
        self._hold_btn = btn
        self._hold_left = max(0, (self.HOLD if hold is None else hold) - 1)
        self._cooldown = self.SETTLE if settle is None else settle
        return self._run(btn, reason)

    def _beat(self, btn, reason: str, *, period: int, on: int = 4, clock: int | None = None) -> TaskResult:
        """Press ``btn`` for ``on`` of every ``period`` frames (dialogue mashing)."""
        clock = self._phase_frames if clock is None else clock
        return self._run(btn if (clock % period) < on else IDLE, reason)

    def _step_vertical_menu(self, cur_pos: int, target_pos: int, label: str, *, settle_confirm: int = 30) -> tuple[bool, TaskResult]:
        """Move a vertical cursor to ``target_pos``; press A once aligned."""
        if cur_pos != target_pos:
            btn = PRESS_DOWN if cur_pos < target_pos else PRESS_UP
            return False, self._pulse(btn, f"{label} cursor {cur_pos}->{target_pos}", settle=14)
        return True, self._pulse(PRESS_A, f"select {label}", settle=settle_confirm)


def format_inn_checkout_prompt(target_hour: int) -> str:
    """Format a wake-up hour (0..23) as the 3-char Inn prompt (``'02A'``, ``'12P'``)."""
    hour = target_hour % 24
    hh12 = 12 if (hour % 12) == 0 else (hour % 12)
    return f"{hh12:02d}{'A' if hour < 12 else 'P'}"


class PromptInputDriver:
    """Drive the live ASCII digit/AM-PM prompt (``0x0056``) to a target and confirm.

    The same prompt serves market quantities, inn checkout times, crew counts,
    remodel bunks/guns, investments, donations, and crew-duty percentages.
    """

    def __init__(self, target_text: str) -> None:
        self.target_text = target_text
        self._col = 0
        self._cooldown = 0
        self._pending_btn = None
        self._hold_left = 0
        self.confirmed = False

    def _press(self, btn, hold_left: int, cooldown: int, reason: str) -> tuple[object, str]:
        self._pending_btn = btn
        self._hold_left = hold_left
        self._cooldown = cooldown
        return btn, reason

    def _confirm(self) -> tuple[object, str]:
        self.confirmed = True
        return self._press(PRESS_A, 4, 24, f"prompt: confirm {self.target_text}")

    def step(self, current_text: str) -> tuple[object, str]:
        if self._hold_left > 0 and self._pending_btn is not None:
            self._hold_left -= 1
            return self._pending_btn, f"prompt: hold ({current_text}->{self.target_text})"
        if self._cooldown > 0:
            self._cooldown -= 1
            return IDLE, f"prompt: settle ({current_text}->{self.target_text})"
        if current_text == self.target_text:
            return self._confirm()
        if len(current_text) != len(self.target_text) or self._col >= len(self.target_text):
            return IDLE, f"prompt: wait buffer {current_text!r}"

        cur_ch, want_ch = current_text[self._col], self.target_text[self._col]
        if cur_ch == want_ch:
            self._col += 1
            if self._col >= len(self.target_text):
                return self._confirm()
            return self._press(PRESS_RIGHT, 3, 16, f"prompt: next col {self._col}")
        up = True
        if cur_ch.isdigit() and want_ch.isdigit():
            up = (int(want_ch) - int(cur_ch)) % 10 <= 5
        return self._press(PRESS_UP if up else PRESS_DOWN, 3, 16, f"prompt: col {self._col} {cur_ch}->{want_ch}")
