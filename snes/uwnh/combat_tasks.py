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

from collections import Counter

from retro_harness.protocol import TaskResult, WorldState

from .nav_primitives import (
    IDLE,
    PRESS_A,
    PRESS_B,
    PRESS_DOWN,
    PRESS_LEFT,
    PRESS_RIGHT,
    PRESS_UP,
)
from .naval_grid import GRID_WIDTH, HEX_ACTIONS, MOVE_STEPS_ADDR, in_battle, plan_approach, plan_escape, read_battle_map
from .sea_nav_utils import has_free_sailing_signature
from .task_base import PulseTask
from .uwnh_screens import Screen, detect_screen, is_controllable_town
from .uwnh_state import DuelState, UwnhState, read_duel_state, read_flagship_crew, read_state



# Naval battle 2x3 command menu slots on 0xE233 (row=0xE237, col=0xE235).
NAVAL_CMD_MOVE = 0
NAVAL_CMD_ATTK = 1
NAVAL_CMD_INFO = 2
NAVAL_CMD_ORDER = 3
NAVAL_CMD_ITEM = 4
NAVAL_CMD_FLEE = 5

# Personal duels: card types 0=Thrust/Parry, 1=Lunge/Block, 2=Strike/Dodge. A
# duel is a tug-of-war over 200 HP and stops, undecided, after 20 turns.
#
# Fitted on 751 turns of random play against Siddarth (Claymore + Half Plate vs
# Scimitar + Half Plate). Card type outweighs card power, and the defender gains
# most by naming the attacker's type.
#: How often the enemy plays each slot of its (game-sorted) hand.
DUEL_ENEMY_SLOT_ODDS = (0.40, 0.23, 0.11, 0.12, 0.12, 0.02)
#: HP swing per type, per point of power, and when both sides pick one type.
DUEL_ATTACK = ((5, -3, 16), 2, -10)
DUEL_DEFEND = ((-57, -50, -68), 3, 28)


def pick_duel_card(duel: DuelState, enemy_played_type: int | None = None) -> int:
    """Slot ``0..5`` with the best expected HP swing this turn.

    When ``enemy_played_type`` is known (via hand-diffing between turns, since
    the AI draws a replacement card into ``0x13567/0x1357F`` before the player
    cursor appears), defense matches it with our weakest matching card (0 dmg)
    and offense plays our strongest card of a non-matching type. On turn 1 (or
    when unknown), falls back to ``DUEL_ENEMY_SLOT_ODDS`` over the enemy hand.
    """
    if not duel.player_powers:
        return 0
    if enemy_played_type is not None:
        if duel.is_defense_turn:
            matches = [i for i, t in enumerate(duel.player_types) if t == enemy_played_type]
            if matches:
                return min(matches, key=lambda i: duel.player_powers[i])
            return max(range(len(duel.player_powers)), key=lambda i: duel.player_powers[i])
        base_atk = (5.0, 0.0, 12.0)  # Strike > Thrust > Lash
        non_matches = [i for i, t in enumerate(duel.player_types) if t != enemy_played_type]
        if non_matches:
            return max(non_matches, key=lambda i: duel.player_powers[i] * 6.0 + base_atk[duel.player_types[i]])
        return min(range(len(duel.player_powers)), key=lambda i: duel.player_powers[i])

    e_weights = [0.0, 0.0, 0.0]
    for slot, card_type in enumerate(duel.enemy_types):
        if 0 <= card_type < 3:
            w = DUEL_ENEMY_SLOT_ODDS[slot] if slot < len(DUEL_ENEMY_SLOT_ODDS) else 0.02
            e_weights[card_type] += w
    total = sum(e_weights) or 1.0
    enemy_odds = [w / total for w in e_weights]

    if duel.is_defense_turn:
        return max(
            range(len(duel.player_powers)),
            key=lambda i: enemy_odds[duel.player_types[i]] * 120.0 + duel.player_powers[i] * 4.0,
        )
    return max(
        range(len(duel.player_powers)),
        key=lambda i: (
            duel.player_powers[i] * 6.0
            - enemy_odds[duel.player_types[i]] * 35.0
            + (8.0 if duel.player_types[i] == 2 else 0.0)
        ),
    )


class DuelDriver:
    """Card play shared by story duels, naval boarding duels, and ``PersonalDuelTask``."""

    def __init__(self) -> None:
        self.turns = 0
        self._prev_enemy_hand: Counter[tuple[int, int]] | None = None
        self._turn_enemy_type: int | None = None
        self._turn_sig: tuple | None = None

    def next_press(self, ram, screen: Screen):
        """Return ``(button, settle_frames, reason)``, or ``None`` when no hand is live."""
        duel = read_duel_state(ram) if screen == Screen.DUEL else None
        if duel is None or not 0 <= duel.cursor < len(duel.player_powers):
            return None
        sig = (
            duel.player_hp,
            duel.is_defense_turn,
            duel.enemy_types,
            duel.enemy_powers,
            duel.player_types,
            duel.player_powers,
        )
        if sig != self._turn_sig:
            curr_hand = Counter(zip(duel.enemy_types, duel.enemy_powers))
            enemy_type = None
            if self._prev_enemy_hand is not None:
                missing = list((self._prev_enemy_hand - curr_hand).elements())
                if len(missing) == 1:
                    enemy_type = missing[0][0]
            self._turn_enemy_type = enemy_type
            self._turn_sig = sig
        target = pick_duel_card(duel, self._turn_enemy_type)
        if duel.cursor != target:
            btn = PRESS_RIGHT if target > duel.cursor else PRESS_LEFT
            return btn, 14, f"duel cursor {duel.cursor}->{target}"
        self.turns += 1
        self._prev_enemy_hand = Counter(zip(duel.enemy_types, duel.enemy_powers))
        self._turn_sig = None
        return PRESS_A, 55, f"duel play slot={target} pow={duel.player_powers[target]} hp={duel.player_hp}/{duel.enemy_hp}"


class PersonalDuelTask(PulseTask):
    """Play an active personal sword duel to completion."""

    name = "personal_duel"
    HOLD = 6

    def __init__(self, *, max_frames: int = 8000, max_turns: int = 40) -> None:
        self.max_frames = max_frames
        self.max_turns = max_turns

    def reset(self, world: WorldState) -> None:
        del world
        self._reset_base("duel")
        self._driver = DuelDriver()
        self._non_duel_stable = 0

    def can_start(self, world: WorldState) -> bool:
        return detect_screen(read_state(world.ram)) == Screen.DUEL

    def step(self, world: WorldState) -> TaskResult:
        state = read_state(world.ram)
        screen = detect_screen(state)
        early = self._begin_step(state)
        if early is not None:
            return early
        if self._driver.turns > self.max_turns:
            return self._fail(f"no result after {self.max_turns} turns")

        if screen != Screen.DUEL and (
            is_controllable_town(state)
            or (has_free_sailing_signature(state) and state.game_mode == 0x1A and state.menu_indicator == 0x46)
        ):
            self._non_duel_stable += 1
            if self._non_duel_stable >= 8:
                return self._ok(f"finished after {self._driver.turns} turns")
            return self._run(IDLE, "verify exit")
        self._non_duel_stable = 0

        move = self._driver.next_press(world.ram, screen)
        if move is not None:
            btn, settle, reason = move
            return self._pulse(btn, reason, settle=settle)
        return self._beat(PRESS_A, "advance duel intro/clash/outro", period=18, clock=self._frames)


def _is_naval_command_menu(state: UwnhState) -> bool:
    return (
        state.port_rom_index == 255
        and state.game_mode in (0x40, 0xF8)
        and state.menu_indicator == 0x0F
        and state.menu_depth == 0x01
        and state.port_id is not None
        and 0xC8 <= state.port_id <= 0xCD
    )


class NavalBattleTask(PulseTask):
    """Closed-loop tactical naval combat controller (``flee`` or ``board``).

    The UWNH tactical battle map uses a vertical-column hex grid (6 headings:
    ``N=UP, NE=UP+RIGHT, SE=DOWN+RIGHT, S=DOWN, SW=DOWN+LEFT, NW=UP+LEFT``; no
    pure East/West steps).

    - ``mode="flee"``: sails to the nearest edge of the battlefield along
      ``plan_escape``, trying ``Flee`` between moves. Boxed in, it attacks a
      neighbour, since a turn cannot end without a move or an attack.
    - ``mode="board"``: sails to the enemy flagship along ``plan_approach``, boards
      it and plays the duel, then hunts the escorts. The battle ends only when
      every enemy ship has lost its crew.
    """

    def __init__(self, *, mode: str = "flee", max_frames: int = 40000) -> None:
        if mode not in ("flee", "board"):
            raise ValueError(f"Unsupported NavalBattleTask mode: {mode!r}")
        self.mode = mode
        self.name = f"naval_battle({mode})"
        self.max_frames = max_frames

    def reset(self, world: WorldState) -> None:
        del world
        self._reset_base("battle")
        self._duel = DuelDriver()
        self._fought = False
        self._flee_attempts = 0
        self._duel_declined = False
        self._move_phase = "idle"
        self._move_phase_frames = 0
        self._target: int | None = None
        self._cursor_origin: tuple[int, int] | None = None
        self._attack_refused = False
        self._selector_stable = 0
        self._target_presses = 0
        self._path: tuple[int, ...] = ()
        self._accepted = 0
        self._refusals = 0

    def can_start(self, world: WorldState) -> bool:
        return in_battle(world.ram)

    def step(self, world: WorldState) -> TaskResult:
        state = read_state(world.ram)
        screen = detect_screen(state)
        self._move_phase_frames += 1
        early = self._begin_step(state)
        if early is not None:
            return early

        if not in_battle(world.ram):
            if self._fought:
                lost = read_flagship_crew(world.ram) == 0
                return self._fail("flagship lost") if lost else self._ok("battle over")
            return self._run(IDLE, "wait for the battle to load")
        self._fought = True

        # If a flagship boarding triggers a personal duel, drive it optimally.
        if screen == Screen.DUEL:
            self._move_phase = "idle"
            move = self._duel.next_press(world.ram, screen)
            if move is not None:
                btn, settle, reason = move
                return self._pulse(btn, reason, settle=settle)

        # Post-victory ship-seize & loot-unloading menus:
        # back out with B from ship list (pid=0x26), ship card (pid=0x58),
        # unloading ship list (pid=0x64), and unloading quantity prompt (gm=0x40, mi=0x10, md=0x03, pid=0x00),
        # then confirm "Is this OK?" with A (default beat).
        if state.port_rom_index == 255 and (
            (state.port_id == 0x58 and state.menu_indicator in (0x0F, 0x10))
            or (state.port_id == 0x26 and state.menu_indicator == 0x50)
            or (state.port_id == 0x64 and state.menu_indicator in (0x0F, 0x50) and state.game_mode == 0x00)
            or (state.game_mode == 0x40 and state.menu_indicator == 0x10 and state.menu_depth == 0x03 and state.port_id == 0x00)
            or (state.port_id == 0x2B and state.menu_indicator == 0x50)
        ):
            self._move_phase = "idle"
            return self._pulse(PRESS_B, "skip post-battle seize/unload", settle=28)

        # Duel challenge/proposal prompt (pid=0x2C): wait while drawing, then accept
        # with A in board mode (Martinez) or decline with B in flee mode (Catalina/Turks).
        # Never intercept while planning our own move (aim_hex also uses pid=0x2C).
        if self._move_phase == "idle" and state.port_rom_index == 255 and state.port_id == 0x2C:
            if state.menu_indicator in (0x09, 0x0B, 0x0D):
                self._move_phase = "idle"
                return self._run(IDLE, "wait duel prompt draw")
            if state.menu_indicator == 0x0F and state.menu_depth == 0x01 and state.game_mode in (0x00, 0x40, 0x90):
                self._move_phase = "idle"
                if self.mode == "board":
                    return self._pulse(PRESS_A, "accept flagship duel", settle=40)
                return self._pulse(PRESS_B, "decline flagship duel", settle=40)

        # Flee confirmation prompt ("Are you sure you want to flee?" + Thumbs Up/Down).
        if (
            self.mode == "flee"
            and state.port_rom_index == 255
            and state.port_id == 0x40
            and state.menu_indicator in (0x07, 0x09, 0x0B, 0x0F)
        ):
            self._move_phase = "idle"
            return self._pulse(PRESS_A, "confirm flee", settle=35)

        # Command menu (2x3: Move=0, Attk=1, Info=2, Order=3, Item=4, Flee=5).
        # Do not require menu_depth == 1 because md flickers to 0 for 1 frame while the cursor moves.
        if (
            state.port_rom_index == 255
            and state.game_mode in (0x40, 0xF8)
            and state.menu_indicator == 0x0F
            and state.port_id is not None
            and 0xC8 <= state.port_id <= 0xCD
        ):
            if state.menu_depth != 0x01:
                return self._run(IDLE, "wait menu cursor")
            self._move_phase = "idle"
            cur_row = state.menu_cursor_pos or 0
            cur_col = state.menu_cursor_col or 0
            self._plan_turn(world.ram)
            if self.mode == "flee" and self._flee_attempts % 2 == 0:
                target_row, target_col = (2, 1)  # refused until we reach the edge
            else:
                target_row, target_col = (0, 1) if self._target is not None else (0, 0)

            if cur_row != target_row:
                btn = PRESS_DOWN if target_row > cur_row else PRESS_UP
                return self._pulse(btn, f"menu row {cur_row}->{target_row}", settle=16)
            if cur_col != target_col:
                btn = PRESS_RIGHT if target_col > cur_col else PRESS_LEFT
                return self._pulse(btn, f"menu col {cur_col}->{target_col}", settle=16)
            self._flee_attempts += 1
            self._cursor_origin = None
            self._accepted = self._refusals = 0
            self._attack_refused = self._target is not None  # cleared once the selector opens
            self._move_phase = "wait_dest_dialog" if (target_row, target_col) == (0, 0) else "idle"
            self._move_phase_frames = 0
            return self._pulse(PRESS_A, f"select ({target_row},{target_col})", settle=45)

        # Move sub-flow: dismiss "Select your destination." -> diagonal hex path -> Thumbs Up confirm.
        if self._move_phase == "wait_dest_dialog":
            if state.port_id == 0x15 or self._move_phase_frames >= 75:
                self._move_phase = "aim_hex"
                self._move_phase_frames = 0
                return self._pulse(PRESS_A, "dismiss destination dialog", settle=60)
            return self._run(IDLE, "wait dest dialog")

        if self._move_phase == "aim_hex":
            # Count the steps the game accepted. The overlay opens slowly, so the first
            # one gets more tries; later refusals mean no movement is left.
            accepted = int(world.ram[MOVE_STEPS_ADDR])
            if accepted > self._accepted:
                self._accepted, self._refusals = accepted, 0
            if accepted < len(self._path) and self._refusals < (3 if accepted else 8):
                self._refusals += 1
                heading = self._path[accepted]
                return self._pulse(HEX_ACTIONS[heading], f"step {accepted + 1}/{len(self._path)}", hold=5, settle=18)
            self._move_phase = "confirm_move"
            self._move_phase_frames = 0
            return self._pulse(PRESS_A, "open move confirm", settle=32)

        if self._move_phase == "confirm_move":
            if self._move_phase_frames <= 120:
                return self._pulse(PRESS_A, "confirm move Thumbs Up", settle=35)
            self._move_phase = "idle"

        # Target selector: opened by Attk, or by the game itself after a move that ends
        # beside an enemy. Its cursor starts mid-map; the command menu has columns 0-1.
        selector = state.game_mode == 0x40 and state.menu_indicator == 0x0F and (state.menu_cursor_col or 0) > 1
        self._selector_stable = self._selector_stable + 1 if selector else 0
        if self._selector_stable >= 10:
            return self._pick_target(state, world.ram)

        return self._beat(PRESS_A, "advance turn/dialog", period=24, clock=self._frames)

    def _plan_turn(self, ram) -> None:
        """Choose this turn's target ship, or a path when none should be attacked."""
        battle = read_battle_map(ram)
        self._target, self._path = None, ()
        if battle is None:
            return
        if self.mode == "flee":
            self._path = plan_escape(battle)
            ship = battle.target_in_reach(avoid_flagship=True)
            if not self._path and ship is not None:
                self._target = ship.cell  # boxed in: only an attack ends the turn
            return
        self._path = plan_approach(battle)
        ship = battle.target_in_reach()
        if self._attack_refused:
            self._attack_refused = False
        elif ship is not None and (ship.flagship or battle.flagship is None or not self._path):
            self._target = ship.cell

    def _pick_target(self, state: UwnhState, ram) -> TaskResult:
        """Walk the 4-way target cursor, which opens on our own ship, to the target."""
        battle = read_battle_map(ram)
        cursor = (state.menu_cursor_col or 0, state.menu_cursor_pos or 0)
        if self._cursor_origin is None:
            self._cursor_origin = cursor
            self._attack_refused = False
            self._target_presses = 0
            ship = None
            if battle is not None and self.mode == "board":
                ship = battle.target_in_reach()
            elif battle is not None and not plan_escape(battle):
                ship = battle.target_in_reach(avoid_flagship=True)
            self._target = ship.cell if ship is not None else None
        self._target_presses += 1
        if battle is None or self._target is None or self._target_presses > 20:
            self._cursor_origin = self._target = None
            return self._pulse(PRESS_B, "skip attack", settle=24)
        want = (
            self._cursor_origin[0] + self._target % GRID_WIDTH - battle.own % GRID_WIDTH,
            self._cursor_origin[1] + self._target // GRID_WIDTH - battle.own // GRID_WIDTH,
        )
        if cursor[0] != want[0]:
            return self._pulse(PRESS_RIGHT if want[0] > cursor[0] else PRESS_LEFT, f"target {cursor}->{want}", settle=14)
        if cursor[1] != want[1]:
            return self._pulse(PRESS_DOWN if want[1] > cursor[1] else PRESS_UP, f"target {cursor}->{want}", settle=14)
        return self._pulse(PRESS_A, f"attack ship at {self._target}", settle=45)
