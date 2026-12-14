"""Closed-loop personal duel and tactical naval combat policies for UWNH.

Personal duels (e.g. Pirate Antonio Kahn, Catalina, Rudolph, enemy flagships):
  Reads live WRAM ``0x1349F..0x1358F`` (``read_duel_state``) and steers the
  6-card hand cursor (``0x0066``) to pick the highest-value card (with
  enemy-hand type-aware tie-breaking).

Naval battles (tactical 15-column hex grid):
  Detects ``Screen.BATTLE`` (``port_rom_index == 255``, ``menu_indicator == 0x0F``,
  ``menu_depth == 0x01``, ``port_id in (0xC8, 0xBD, 0xEF)``) and drives the 2x3
  command menu (``Move=0, Attk=1, Info=2, Order=3, Item=4, Flee=5`` via
  ``0xE233/0xE235/0xE237``) for ``flee`` or ``board``/``duel`` strategies.
"""

from __future__ import annotations

from retro_harness.controls import SNES_DOWN, SNES_LEFT, SNES_RIGHT, SNES_UP
from retro_harness.protocol import ActionResult, TaskResult, TaskStatus, WorldState

from .nav_primitives import IDLE, PRESS_A, PRESS_B, make_action
from .sea_nav_utils import has_free_sailing_signature
from .uwnh_screens import Screen, detect_screen, is_controllable_town
from .uwnh_state import DuelState, UwnhState, read_duel_state, read_state

_PRESS_UP = make_action(SNES_UP)
_PRESS_DOWN = make_action(SNES_DOWN)
_PRESS_LEFT = make_action(SNES_LEFT)
_PRESS_RIGHT = make_action(SNES_RIGHT)

# Naval battle 2x3 command menu slots on 0xE233 (row=0xE237, col=0xE235).
NAVAL_CMD_MOVE = 0
NAVAL_CMD_ATTK = 1
NAVAL_CMD_INFO = 2
NAVAL_CMD_ORDER = 3
NAVAL_CMD_ITEM = 4
NAVAL_CMD_FLEE = 5

# UWNH personal duel RPS:
# Attack types:  0=Thrust, 1=Lunge, 2=Strike
# Defense types: 0=Parry,  1=Block, 2=Dodge
# Matching defense type mitigates matching attack type (Parry->Thrust, Block->Lunge, Dodge->Strike).


def pick_duel_card(duel: DuelState) -> int:
    """Choose the optimal card slot ``0..5`` from the live ``DuelState``.

    Primary objective is raw card power (which dominates damage/mitigation in
    UWNH duels). When multiple cards tie or sit within 1 point of the top power,
    prefer cards that counter (on defense) or evade (on attack) the enemy's
    highest-power card type.
    """
    n = min(len(duel.player_powers), len(duel.player_types))
    if n <= 0:
        return 0

    enemy_top_type: int | None = None
    if duel.enemy_powers and duel.enemy_types:
        e_idx = max(range(min(len(duel.enemy_powers), len(duel.enemy_types))), key=lambda i: duel.enemy_powers[i])
        enemy_top_type = duel.enemy_types[e_idx]

    def _score(slot: int) -> tuple[float, int]:
        power = duel.player_powers[slot]
        ctype = duel.player_types[slot]
        bonus = 0.0
        if enemy_top_type is not None:
            if duel.is_defense_turn:
                # Match enemy's strongest attack type for maximum defense mitigation.
                if ctype == enemy_top_type:
                    bonus = 0.75
            else:
                # Avoid matching enemy's strongest defense type when attacking.
                if ctype != enemy_top_type:
                    bonus = 0.75
        return (power + bonus, power)

    return max(range(n), key=_score)


class PersonalDuelTask:
    """Closed-loop controller that plays an active personal sword duel to completion."""

    name = "personal_duel"

    def __init__(self, *, max_frames: int = 8000, max_turns: int = 40) -> None:
        self.max_frames = max_frames
        self.max_turns = max_turns
        self._frames = 0
        self._turns = 0
        self._cooldown = 0
        self._hold_btn = None
        self._hold_left = 0
        self._non_duel_stable = 0

    def reset(self, world: WorldState) -> None:
        del world
        self._frames = 0
        self._turns = 0
        self._cooldown = 0
        self._hold_btn = None
        self._hold_left = 0
        self._non_duel_stable = 0

    def can_start(self, world: WorldState) -> bool:
        return detect_screen(read_state(world.ram)) == Screen.DUEL

    def _pulse(self, btn, reason: str, *, hold: int = 6, settle: int = 16) -> TaskResult:
        self._hold_btn = btn
        self._hold_left = max(0, hold - 1)
        self._cooldown = settle
        return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=btn, reason=f"{self.name}: {reason}"))

    def step(self, world: WorldState) -> TaskResult:
        state = read_state(world.ram)
        screen = detect_screen(state)
        self._frames += 1

        if self._frames > self.max_frames or self._turns > self.max_turns:
            return TaskResult(
                status=TaskStatus.FAILURE,
                reason=f"{self.name}: timeout frames={self._frames} turns={self._turns} screen={screen}",
            )

        if self._hold_left > 0 and self._hold_btn is not None:
            self._hold_left -= 1
            return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=self._hold_btn, reason="duel: hold"))
        if self._cooldown > 0:
            self._cooldown -= 1
            return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason="duel: settle"))

        if is_controllable_town(state) or has_free_sailing_signature(state):
            self._non_duel_stable += 1
            if self._non_duel_stable >= 8:
                return TaskResult(
                    status=TaskStatus.SUCCESS,
                    action=ActionResult(action=IDLE, reason=f"{self.name}: finished after {self._turns} turns"),
                )
            return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason="duel: verify exit"))
        self._non_duel_stable = 0

        if screen == Screen.DUEL:
            duel = read_duel_state(world.ram)
            if duel is not None and 0 <= duel.cursor < len(duel.player_powers):
                target = pick_duel_card(duel)
                if duel.cursor != target:
                    btn = _PRESS_RIGHT if target > duel.cursor else _PRESS_LEFT
                    return self._pulse(btn, f"cursor {duel.cursor}->{target}", settle=14)
                self._turns += 1
                return self._pulse(
                    PRESS_A,
                    f"play slot={target} pow={duel.player_powers[target]} hp={duel.player_hp}/{duel.enemy_hp}",
                    settle=55,
                )

        # Advance duel intro/clash/outro dialogue & animations.
        act = PRESS_A if (self._frames % 18) < 4 else IDLE
        return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=act, reason="duel: advance"))


def _is_naval_command_menu(state: UwnhState) -> bool:
    return (
        state.port_rom_index == 255
        and state.game_mode == 0x40
        and state.menu_indicator == 0x0F
        and state.menu_depth == 0x01
        and state.port_id == 0xC8
    )


class NavalBattleTask:
    """Closed-loop tactical naval combat controller (``flee`` or ``board``).

    - ``mode="flee"``: selects ``Flee`` (slot 5) when available, otherwise uses
      ``Move`` (slot 0) to sail toward the southern edge of the tactical grid
      until the fleet escapes cleanly back to open sea.
    - ``mode="board"``: selects ``Attk`` (slot 1) against adjacent enemy ships
      (steering any triggered personal duel via ``pick_duel_card``) and uses
      ``Move`` to close distance until combat ends.
    """

    def __init__(self, *, mode: str = "flee", max_frames: int = 12000) -> None:
        if mode not in ("flee", "board"):
            raise ValueError(f"Unsupported NavalBattleTask mode: {mode!r}")
        self.mode = mode
        self.name = f"naval_battle({mode})"
        self.max_frames = max_frames
        self._frames = 0
        self._cooldown = 0
        self._hold_btn = None
        self._hold_left = 0
        self._sea_stable = 0
        self._flee_attempts = 0
        self._move_steps = 0

    def reset(self, world: WorldState) -> None:
        del world
        self._frames = 0
        self._cooldown = 0
        self._hold_btn = None
        self._hold_left = 0
        self._sea_stable = 0
        self._flee_attempts = 0
        self._move_steps = 0

    def can_start(self, world: WorldState) -> bool:
        return detect_screen(read_state(world.ram)) == Screen.BATTLE

    def _pulse(self, btn, reason: str, *, hold: int = 6, settle: int = 18) -> TaskResult:
        self._hold_btn = btn
        self._hold_left = max(0, hold - 1)
        self._cooldown = settle
        return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=btn, reason=f"{self.name}: {reason}"))

    def step(self, world: WorldState) -> TaskResult:
        state = read_state(world.ram)
        screen = detect_screen(state)
        self._frames += 1

        if self._frames > self.max_frames:
            return TaskResult(
                status=TaskStatus.FAILURE,
                reason=f"{self.name}: timeout frames={self._frames} screen={screen} pid={state.port_id}",
            )

        if self._hold_left > 0 and self._hold_btn is not None:
            self._hold_left -= 1
            return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=self._hold_btn, reason="naval: hold"))
        if self._cooldown > 0:
            self._cooldown -= 1
            return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason="naval: settle"))

        if has_free_sailing_signature(state) or is_controllable_town(state):
            self._sea_stable += 1
            if self._sea_stable >= 10:
                return TaskResult(
                    status=TaskStatus.SUCCESS,
                    action=ActionResult(action=IDLE, reason=f"{self.name}: returned to sea/town"),
                )
            return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason="naval: verify exit"))
        self._sea_stable = 0

        # If a flagship boarding triggers a personal duel, drive it optimally.
        if screen == Screen.DUEL:
            duel = read_duel_state(world.ram)
            if duel is not None and 0 <= duel.cursor < len(duel.player_powers):
                target = pick_duel_card(duel)
                if duel.cursor != target:
                    btn = _PRESS_RIGHT if target > duel.cursor else _PRESS_LEFT
                    return self._pulse(btn, f"duel cursor {duel.cursor}->{target}", settle=14)
                return self._pulse(PRESS_A, f"duel play slot={target}", settle=55)

        # Command menu (2x3: Move=0, Attk=1, Info=2, Order=3, Item=4, Flee=5).
        if _is_naval_command_menu(state):
            cur_row = state.menu_cursor_pos or 0
            cur_col = state.menu_cursor_col or 0
            if self.mode == "flee":
                # Try Flee first; if dimmed/rejected (cursor didn't leave menu), Move toward edge.
                want_flee = (self._flee_attempts % 2 == 0)
                target_row, target_col = (2, 1) if want_flee else (0, 0)
            else:
                target_row, target_col = (0, 1) if (self._move_steps % 2 == 0) else (0, 0)

            if cur_row != target_row:
                btn = _PRESS_DOWN if target_row > cur_row else _PRESS_UP
                return self._pulse(btn, f"menu row {cur_row}->{target_row}")
            if cur_col != target_col:
                btn = _PRESS_RIGHT if target_col > cur_col else _PRESS_LEFT
                return self._pulse(btn, f"menu col {cur_col}->{target_col}")
            if self.mode == "flee":
                self._flee_attempts += 1
            else:
                self._move_steps += 1
            return self._pulse(PRESS_A, f"select ({target_row},{target_col})", settle=40)

        # Move hex selector (port_id == 0xEF): push away (DOWN) on flee or UP on board and confirm.
        if state.port_rom_index == 255 and state.menu_indicator == 0x0F and state.port_id == 0xEF:
            btn = _PRESS_DOWN if self.mode == "flee" else _PRESS_UP
            if (self._frames % 36) < 18:
                return self._pulse(btn, "aim move hex", settle=14)
            return self._pulse(PRESS_A, "confirm move hex", settle=50)

        # Attack target hex selector (port_id == 0xBD): move UP onto adjacent enemy & confirm, else B.
        if state.port_rom_index == 255 and state.menu_indicator == 0x0F and state.port_id == 0xBD:
            if self.mode == "flee":
                return self._pulse(PRESS_B, "cancel target selector", settle=24)
            if (self._frames % 40) < 20:
                return self._pulse(_PRESS_UP, "aim adjacent target", settle=14)
            return self._pulse(PRESS_A, "confirm board/attack", settle=55)

        act = PRESS_A if (self._frames % 18) < 4 else IDLE
        return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=act, reason="naval: advance turn/dialog"))
