"""Clean, deterministic João Franco campaign Composer (M1 -> M6+).

Composes verified automation layers into reusable Task-protocol campaign beats
with zero RAM writes and zero save-state loads during execution:

- ``BootJoaoNewGameTask``: M1 cold boot from ``retro.State.NONE`` -> New Game
  -> João Franco -> default name -> opening cutscene -> controllable Lisbon.
- ``CutsceneBuildingVisitTask``: walk via live 32x32 WRAM tilemap into a
  building, advance story cutscenes cleanly, and return to controllable town.
- ``build_joao_opening_beats``: chains M1 boot -> Chapter 0 Lisbon setup
  (Franco House, Bar goodbye, Round Earth Society Enrico, Item Shop Rapier,
  Shipyard Hermes II, optional Christiana's Aquamarine Tiara + Item Shop sell +
  Shipyard remodel) -> Harbor supply & cast-off -> Domingo stowaway clearing ->
  world-map sailing & docking.
- ``build_trade_loop_beats``: Clean repeatable two-port trade loop (e.g.
  Athens <-> Istanbul Art/Carpet).

Port-agnostic facility skills (``HarborDepartTask``, ``InnRestTask``,
``MarketTradeTask``, ``ItemShopTask``, ``ShipyardTask``, ``GuildTask``,
``BarTask``) live in ``port_actions.py`` and are re-exported here for callers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from retro_harness.bot_runner import TaskSequencer
from retro_harness.controls import (
    SNES_DOWN,
    SNES_LEFT,
    SNES_RIGHT,
    SNES_START,
    SNES_UP,
)
from retro_harness.protocol import ActionResult, TaskResult, TaskStatus, WorldState

from .nav_primitives import (
    IDLE,
    MOVE_DOWN,
    MOVE_UP,
    PRESS_A,
    PRESS_B,
    make_action,
)
from .combat_tasks import NavalBattleTask, PersonalDuelTask, pick_duel_card  # noqa: F401
from .port_actions import (  # noqa: F401 — re-exported for callers
    BarTask,
    EquipItemTask,
    GuildTask,
    HarborDepartTask,
    InnRestTask,
    ItemShopTask,
    MarketTradeTask,
    ShipyardTask,
    _PromptInputDriver,
    _format_inn_checkout_prompt,
    resolve_market_buy_slot,
)
from .sea_nav_tasks import WorldMapRouteTask, _DIRECTIONAL_BUTTONS, _button_action
from .sea_nav_utils import (
    WORLD_MAP_HEIGHT,
    WORLD_MAP_WIDTH,
    _load_water_mask,
    _rotate_heading,
    choose_heading_for_target,
    has_free_sailing_signature,
    world_distance,
)
from .town_tasks import ExitBuildingWalkTask, TilemapWalkTask
from .uwnh_screens import Screen, detect_screen, is_controllable_town
from .uwnh_state import (
    DiscoveryEntry,
    UwnhState,
    read_active_discoveries,
    read_dialog_text,
    read_discoveries,
    read_duel_state,
    read_state,
)

PRESS_START = make_action(SNES_START)
_PRESS_UP = make_action(SNES_UP)
_PRESS_DOWN = make_action(SNES_DOWN)
_PRESS_LEFT = make_action(SNES_LEFT)
_PRESS_RIGHT = make_action(SNES_RIGHT)

# Verified Chapter 0 event bits in WRAM 0x203E..0x203F (env 0x603E..0x603F, story_event_flags).
JOAO_CHAPTER0_FLAGS: dict[str, int] = {
    "franco_house": 0x0001,
    "christiana_tiara": 0x0002,
    "guild_enrico": 0x0004,
    "shipyard_hermes": 0x0008,
    "intro_complete": 0x0010,
    "bar_goodbye": 0x0020,
    "item_shop_rapier": 0x0200,
}

# Verbatim ROM ending/epilogue dialogue phrases (ROM 0xE8470..0xE8B80) for M6-M8 completion detection.
JOAO_ENDING_PHRASES: tuple[str, ...] = (
    "replace me as Prime Minister of Portugal",
    "Congratulations, my son, and good luck!",
    "welcomed by the enthusiastic cheers of the crowd",
    "acknowledged that I am an experienced seafarer",
)


def is_joao_ending_dialog(ram) -> bool:
    """Return True when the live dialogue buffer contains João's Prime Minister ending text."""
    text = read_dialog_text(ram)
    return any(phrase in text for phrase in JOAO_ENDING_PHRASES)


# ---------------------------------------------------------------------------
# Layer 3: M1 Cold-Boot João Startup (retro.State.NONE -> controllable Lisbon)
# ---------------------------------------------------------------------------


class BootJoaoNewGameTask:
    """Clean M1 cold boot from ``retro.State.NONE`` to controllable Lisbon town.

    Drives:
      splash skip (START) -> Title Menu (NEW GAME) -> Character Select (João)
      -> Confirm João (Thumbs Up) -> Change Name? (No via B) -> Ready? (Yes)
      -> Opening mansion/bar cutscene -> controllable Lisbon at (27, 19).
    """

    name = "boot_joao_new_game"

    def __init__(self, *, max_frames: int = 12000) -> None:
        self.max_frames = max_frames
        self._frames = 0
        self._phase = "splash"
        self._phase_frames = 0
        self._town_stable_frames = 0

    def reset(self, world: WorldState) -> None:
        del world
        self._frames = 0
        self._phase = "splash"
        self._phase_frames = 0
        self._town_stable_frames = 0

    def can_start(self, world: WorldState) -> bool:
        del world
        return True

    def _enter(self, phase: str) -> None:
        self._phase = phase
        self._phase_frames = 0

    def step(self, world: WorldState) -> TaskResult:
        state = read_state(world.ram)
        screen = detect_screen(state)
        self._frames += 1
        self._phase_frames += 1

        if self._frames > self.max_frames:
            return TaskResult(
                status=TaskStatus.FAILURE,
                reason=f"{self.name}: timeout in phase={self._phase} frame={self._frames} screen={screen}",
            )

        if (
            self._phase == "intro_cutscene"
            and state.port_rom_index == 0
            and state.game_mode == 0x40
            and state.menu_indicator in (0x10, 0x57)
            and state.menu_depth in (0x01, 0x04)
            and (state.time_hour or 0) >= 9
        ):
            self._town_stable_frames += 1
            if self._town_stable_frames >= 8:
                return TaskResult(
                    status=TaskStatus.SUCCESS,
                    action=ActionResult(action=IDLE, reason=f"{self.name}: Lisbon controllable at ({state.town_x},{state.town_y})"),
                )
            return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason="boot: verify stable town"))
        self._town_stable_frames = 0

        if self._phase == "splash":
            if screen == Screen.TITLE_MENU:
                self._enter("title_select")
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=PRESS_A, reason="boot: NEW GAME"))
            if self._frames > 120 and (self._frames % 60) < 6:
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=PRESS_START, reason="boot: skip splash"))
            return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason="boot: wait title"))

        if self._phase == "title_select":
            if self._phase_frames <= 8:
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=PRESS_A, reason="boot: confirm NEW GAME"))
            if screen == Screen.CHARACTER_SELECT:
                self._enter("char_select")
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=PRESS_A, reason="boot: select Joao"))
            return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason="boot: wait char select"))

        if self._phase == "char_select":
            if self._phase_frames <= 8:
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=PRESS_A, reason="boot: pick Joao"))
            if (
                self._phase_frames > 90
                and state.port_rom_index == 255
                and state.game_mode == 0x00
                and state.menu_indicator == 0x0F
                and state.menu_depth == 0x01
                and state.port_id == 0x56
            ):
                self._enter("confirm_joao")
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=PRESS_A, reason="boot: confirm Joao"))
            return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason="boot: wait Joao confirm"))

        if self._phase == "confirm_joao":
            if self._phase_frames <= 8:
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=PRESS_A, reason="boot: thumbs up Joao"))
            if self._phase_frames >= 120:
                self._enter("decline_rename")
            return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason="boot: wait name prompt"))

        if self._phase == "decline_rename":
            if self._phase_frames <= 8:
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=PRESS_B, reason="boot: keep default name"))
            if self._phase_frames >= 68:
                self._enter("confirm_ready")
            return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason="boot: wait ready prompt"))

        if self._phase == "confirm_ready":
            if self._phase_frames <= 8:
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=PRESS_A, reason="boot: start game"))
            if self._phase_frames >= 68:
                self._enter("intro_cutscene")
            return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason="boot: entering intro"))

        act = PRESS_A if (self._phase_frames % 14) < 4 else IDLE
        return TaskResult(
            status=TaskStatus.RUNNING,
            action=ActionResult(action=act, reason="boot: advance intro cutscene"),
        )


# ---------------------------------------------------------------------------
# Layer 4/5: Story / Cutscene Building Visit
# ---------------------------------------------------------------------------


class WaitForDaytimeTask:
    """Ensure town clock is inside ``[min_hour, max_hour]`` before visiting daytime-only buildings.

    Uses ``InnRestTask`` when available; if the Inn is blocked by a story lockout
    (e.g. Lisbon during Chapter 2 Duke Franco's trial), cycles brief bar visits
    to advance the town clock until the target window opens.
    """

    def __init__(
        self,
        *,
        min_hour: int = 6,
        max_hour: int = 17,
        target_hour: int = 10,
        max_cycles: int = 24,
        name: str = "wait_for_daytime",
    ) -> None:
        self.min_hour = min_hour
        self.max_hour = max_hour
        self.target_hour = target_hour
        self.max_cycles = max_cycles
        self.name = name
        self._sub: object | None = None
        self._mode = "inn"
        self._cycles = 0

    def _in_window(self, state: UwnhState) -> bool:
        hr = state.time_hour
        return hr is not None and self.min_hour <= hr <= self.max_hour

    def can_start(self, world: WorldState) -> bool:
        return is_controllable_town(read_state(world.ram))

    def reset(self, world: WorldState) -> None:
        self._cycles = 0
        self._mode = "inn"
        state = read_state(world.ram)
        if self._in_window(state):
            self._sub = None
            return
        self._sub = InnRestTask(target_hour=self.target_hour, only_if_closed=False)
        self._sub.reset(world)

    def step(self, world: WorldState) -> TaskResult:
        state = read_state(world.ram)
        if self._in_window(state) and is_controllable_town(state):
            return TaskResult(
                status=TaskStatus.SUCCESS,
                action=ActionResult(action=IDLE, reason=f"{self.name}: daytime ({state.time_hour:02d}:{state.time_minute or 0:02d})"),
            )
        if self._sub is None:
            self._sub = CutsceneBuildingVisitTask("bar", max_cutscene_frames=2000, name=f"{self.name}_bar")
            self._sub.reset(world)
            self._mode = "bar"
        res = self._sub.step(world)
        if res.status == TaskStatus.RUNNING:
            return res
        # Inn failed (e.g. Ch2 story lockout) or one bar visit finished -> check clock / continue via bar.
        self._cycles += 1
        if self._cycles > self.max_cycles:
            return TaskResult(status=TaskStatus.FAILURE, reason=f"{self.name}: clock did not reach {self.min_hour}..{self.max_hour}")
        now = read_state(world.ram)
        if self._in_window(now) and is_controllable_town(now):
            return TaskResult(status=TaskStatus.SUCCESS, action=ActionResult(action=IDLE, reason=f"{self.name}: daytime"))
        self._mode = "bar"
        self._sub = CutsceneBuildingVisitTask("bar", max_cutscene_frames=2000, name=f"{self.name}_bar_{self._cycles}")
        self._sub.reset(world)
        return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: advance clock cycle {self._cycles}"))


class CutsceneBuildingVisitTask:
    """Walk to a building via tilemap, enter, clear its story cutscene (including duels/prompts), and return to town."""

    def __init__(
        self,
        building: str,
        *,
        max_cutscene_frames: int = 12000,
        handle_duel: bool = True,
        refuse_phrases: tuple[str, ...] = (),
        name: str | None = None,
    ) -> None:
        self.building = building
        self.max_cutscene_frames = max_cutscene_frames
        self.handle_duel = handle_duel
        self.refuse_phrases = tuple(p.lower() for p in refuse_phrases)
        self.name = name or f"story_visit_{building}"
        self._walk: TilemapWalkTask | None = None
        self._exit: ExitBuildingWalkTask | None = None
        self._phase = "walk"
        self._phase_frames = 0
        self._indoor_stable = 0
        self._town_stable = 0
        self._cooldown = 0
        self._hold_btn = None
        self._hold_left = 0

    def reset(self, world: WorldState) -> None:
        self._walk = TilemapWalkTask(building=self.building, name=f"walk_{self.building}")
        self._walk.reset(world)
        self._exit = ExitBuildingWalkTask()
        self._phase = "walk"
        self._phase_frames = 0
        self._indoor_stable = 0
        self._town_stable = 0
        self._cooldown = 0
        self._hold_btn = None
        self._hold_left = 0

    def can_start(self, world: WorldState) -> bool:
        return is_controllable_town(read_state(world.ram))

    def _pulse(self, btn, reason: str, *, hold: int = 6, settle: int = 18) -> TaskResult:
        self._hold_btn = btn
        self._hold_left = max(0, hold - 1)
        self._cooldown = settle
        return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=btn, reason=f"{self.name}: {reason}"))

    def step(self, world: WorldState) -> TaskResult:
        state = read_state(world.ram)
        screen = detect_screen(state)
        self._phase_frames += 1

        if self._hold_left > 0 and self._hold_btn is not None:
            self._hold_left -= 1
            return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=self._hold_btn, reason=f"{self.name}: hold"))
        if self._cooldown > 0:
            self._cooldown -= 1
            return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: settle"))

        if self._phase == "walk":
            assert self._walk is not None
            res = self._walk.step(world)
            if res.status == TaskStatus.SUCCESS:
                self._phase = "enter_door"
                self._phase_frames = 0
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=MOVE_UP, reason=f"{self.name}: enter"))
            return res

        if self._phase == "enter_door":
            if self._phase_frames <= 24:
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=MOVE_UP, reason=f"{self.name}: step UP"))
            self._phase = "cutscene"
            self._phase_frames = 0
            self._indoor_stable = 0
            self._town_stable = 0
            return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: fade in"))

        if self._phase == "cutscene":
            if self._phase_frames > self.max_cutscene_frames:
                return TaskResult(
                    status=TaskStatus.FAILURE,
                    reason=f"{self.name}: cutscene timeout screen={screen}",
                )
            if self._phase_frames > 220 and is_controllable_town(state):
                self._town_stable += 1
                if self._town_stable >= 8:
                    return TaskResult(
                        status=TaskStatus.SUCCESS,
                        action=ActionResult(action=IDLE, reason=f"{self.name}: returned to town"),
                    )
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: verify town"))
            self._town_stable = 0

            # Active personal sword duel inside a story cutscene (e.g. Pirate Antonio Kahn).
            if self.handle_duel and screen == Screen.DUEL:
                duel = read_duel_state(world.ram)
                if duel is not None and 0 <= duel.cursor < len(duel.player_powers):
                    target = pick_duel_card(duel)
                    if duel.cursor != target:
                        btn = _PRESS_RIGHT if target > duel.cursor else _PRESS_LEFT
                        return self._pulse(btn, f"duel cursor {duel.cursor}->{target}", settle=14)
                    return self._pulse(PRESS_A, f"duel play slot={target} pow={duel.player_powers[target]}", settle=55)

            # Story Yes/No refusal prompt (e.g. reject Duke Leon's retirement -> receive Flamberge).
            if self.refuse_phrases:
                dlg_low = read_dialog_text(world.ram).lower()
                if any(p in dlg_low for p in self.refuse_phrases):
                    if state.menu_indicator in (0x0D, 0x0F):
                        return self._pulse(PRESS_B, "refuse story Yes/No prompt", settle=28)
                    if state.menu_indicator not in (0x09, 0x0B):
                        return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: wait Yes/No prompt"))

            if self._phase_frames > 220 and screen == Screen.INDOOR_WALK:
                self._indoor_stable += 1
                if self._indoor_stable >= 16:
                    assert self._exit is not None
                    self._exit.reset(world)
                    self._phase = "exit"
                    self._phase_frames = 0
                    return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=MOVE_DOWN, reason=f"{self.name}: exit indoor"))
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=IDLE, reason=f"{self.name}: check indoor stable"))
            self._indoor_stable = 0
            if screen in (
                Screen.GUILD_MENU, Screen.ITEM_SHOP_MENU, Screen.CHURCH_MENU,
                Screen.MARKET_MENU, Screen.HARBOR_MENU, Screen.BAR_MENU,
                Screen.INN_MENU, Screen.BANK_MENU, Screen.SHIPYARD_MENU,
                Screen.SUBMENU,
            ):
                act = PRESS_B if (self._phase_frames % 18) < 4 else IDLE
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=act, reason=f"{self.name}: close {screen}"))
            act = PRESS_A if (self._phase_frames % 14) < 4 else IDLE
            return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=act, reason=f"{self.name}: advance cutscene"))

        # Exit phase: if exiting triggers an exit-time story cutscene (e.g. Ch2 Bar rumor),
        # seamlessly switch back to cutscene mode instead of timing out on DIALOGUE.
        if screen in (Screen.DIALOGUE, Screen.DUEL):
            self._phase = "cutscene"
            self._phase_frames = 221
            self._indoor_stable = 0
            self._town_stable = 0
            return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(action=PRESS_A, reason=f"{self.name}: exit-triggered cutscene"))
        assert self._exit is not None
        return self._exit.step(world)


# ---------------------------------------------------------------------------
# Layer 6: At-Sea Village Disembarkation & Discovery (Anchor -> Red Flag -> Search/Entertain)
# ---------------------------------------------------------------------------


def _desired_flag_slot(ship_xy: tuple[int, int], target_xy: tuple[int, int]) -> int:
    """Map ship->target vector to the 8-slot Red Landing Flag ring (``0x13BD7``).

    Ring is clockwise: ``0=NNW, 1=NNE, 2=ENE, 3=ESE, 4=SSE, 5=SSW, 6=WSW, 7=WNW``.
    """
    dx = target_xy[0] - ship_xy[0]
    dy = target_xy[1] - ship_xy[1]
    if dx == 0 and dy == 0:
        return 0
    bearing = math.degrees(math.atan2(dx, -dy)) % 360.0
    return int((bearing + 45.0) // 45.0) % 8


class VillageDiscoverTask:
    """Clean closed-loop at-sea village disembarkation and discovery task.

    Reads the live 98-entry WRAM discovery table (``0xCD14``) to locate the
    target village (either explicit ``discovery_id`` or nearest active
    undiscovered village), sails there via ``WorldMapRouteTask(target_xy=...)``,
    steers the Sea Wheel onto Anchor (``0x005D == 2``), aims the Red Landing
    Flag (``0x13BD7``) onto the village, runs ``Search`` (alternating with
    ``Entertain`` / Give Food when needed) until live WRAM ``flags & 0x20``
    confirms the discovery, and casts off back to open sea.
    """

    def __init__(
        self,
        *,
        discovery_id: int | None = None,
        min_value: int = 0,
        strategy: str = "nearest",
        coastal_only: bool = False,
        max_distance: float | None = None,
        entertain_on_miss: bool = True,
        max_search_attempts: int = 8,
        cast_off_after: bool = True,
        route_timeout_frames: int = 24000,
        max_frames: int = 32000,
        name: str | None = None,
    ) -> None:
        self.discovery_id = discovery_id
        self.min_value = min_value
        self.strategy = strategy
        self.coastal_only = coastal_only
        self.max_distance = max_distance
        self.entertain_on_miss = entertain_on_miss
        self.max_search_attempts = max_search_attempts
        self.cast_off_after = cast_off_after
        self.route_timeout_frames = route_timeout_frames
        self.max_frames = max_frames
        self.name = name or (
            f"village_discover(id={discovery_id})" if discovery_id is not None else f"village_discover({strategy})"
        )

        self._frames = 0
        self._phase = "init"
        self._phase_frames = 0
        self._cooldown = 0
        self._hold_btn = None
        self._hold_left = 0
        self._entry: DiscoveryEntry | None = None
        self._already_done = False
        self._error: str | None = None
        self._sail_task: WorldMapRouteTask | None = None
        self._last_pos: tuple[int, int] | None = None
        self._approach_stall = 0
        self._approach_unstick_frames = 0
        self._approach_unstick_attempt = 0
        self._land_retry = 0
        self._last_anchor_xy: tuple[int, int] | None = None
        self._search_attempts = 0
        self._need_entertain = False
        self._village_menu_stable = 0
        self._sea_stable = 0

    @staticmethod
    def _is_village_menu(state: UwnhState) -> bool:
        return (
            state.port_rom_index == 255
            and state.menu_indicator == 0x50
            and state.menu_depth == 0x90
            and state.port_id == 0x05
        )

    @staticmethod
    def _is_coast_menu(state: UwnhState) -> bool:
        return (
            state.port_rom_index == 255
            and state.menu_indicator == 0x50
            and state.menu_depth == 0xA0
            and state.port_id == 0x04
        )

    @staticmethod
    def _is_sea_wheel(state: UwnhState) -> bool:
        if state.port_rom_index != 255:
            return False
        if (
            state.menu_indicator == 0x0F
            and state.game_mode in (0x50, 0x80, 0x90, 0xF0)
            and state.port_id not in (0x48, 0x51, 0x5B)
        ):
            return True
        return (
            state.menu_indicator == 0x10
            and state.menu_depth == 0x00
            and state.port_id == 0x05
            and state.game_mode in (0x50, 0x80, 0x90, 0xF0)
        )

    @staticmethod
    def _is_red_flag(state: UwnhState) -> bool:
        return (
            state.port_rom_index == 255
            and state.menu_indicator == 0x0F
            and state.menu_flag_alt == 0x00
            and state.game_mode in (0x50, 0x80, 0xF0)
            and state.port_id not in (0x48, 0x51, 0x5B)
        )

    @staticmethod
    def _is_at_open_sea(state: UwnhState) -> bool:
        if state.port_rom_index != 255:
            return False
        if state.menu_indicator in (0x0F, 0x50) or state.menu_depth in (0x90, 0xA0):
            return False
        if has_free_sailing_signature(state):
            return True
        return state.menu_indicator in (0x46, 0x54, 0x55, 0x57)

    def can_start(self, world: WorldState) -> bool:
        state = read_state(world.ram)
        return state.port_rom_index == 255

    @staticmethod
    def _has_nearby_water(wx: int, wy: int, radius: int = 4) -> bool:
        mask = _load_water_mask()
        w, h = WORLD_MAP_WIDTH, WORLD_MAP_HEIGHT
        for dy in range(-radius, radius + 1):
            ny = wy + dy
            if not (0 <= ny < h):
                continue
            row = ny * w
            for dx in range(-radius, radius + 1):
                if mask[row + ((wx + dx) % w)]:
                    return True
        return False

    def _resolve_entry(self, ram, state: UwnhState) -> DiscoveryEntry | None:
        all_disc = read_discoveries(ram)
        if not all_disc:
            return None
        if self.discovery_id is not None:
            if 0 <= self.discovery_id < len(all_disc):
                return all_disc[self.discovery_id]
            return None
        ship_xy = (state.world_x or 0, state.world_y or 0)
        cands = [
            d
            for d in read_active_discoveries(ram, undiscovered_only=True)
            if d.value >= self.min_value
            and (self.max_distance is None or world_distance(ship_xy, (d.world_x, d.world_y)) <= self.max_distance)
            and (not self.coastal_only or self._has_nearby_water(d.world_x, d.world_y))
        ]
        if not cands:
            return None
        if self.strategy == "value_per_dist":
            return max(
                cands,
                key=lambda d: d.value / max(15.0, world_distance(ship_xy, (d.world_x, d.world_y))),
            )
        return min(cands, key=lambda d: world_distance(ship_xy, (d.world_x, d.world_y)))

    def _enter(self, phase: str) -> None:
        self._phase = phase
        self._phase_frames = 0
        self._cooldown = 0
        self._hold_btn = None
        self._hold_left = 0

    def _run(self, action, reason: str) -> TaskResult:
        return TaskResult(
            status=TaskStatus.RUNNING,
            action=ActionResult(action=action, reason=f"{self.name}: {reason}"),
        )

    def _pulse(self, btn, reason: str, *, hold: int = 6, settle: int = 24) -> TaskResult:
        self._hold_btn = btn
        self._hold_left = max(0, hold - 1)
        self._cooldown = settle
        return self._run(btn, reason)

    def reset(self, world: WorldState) -> None:
        state = read_state(world.ram)
        self._frames = 0
        self._phase_frames = 0
        self._cooldown = 0
        self._hold_btn = None
        self._hold_left = 0
        self._already_done = False
        self._error = None
        self._sail_task = None
        self._last_pos = None
        self._approach_stall = 0
        self._approach_unstick_frames = 0
        self._approach_unstick_attempt = 0
        self._land_retry = 0
        self._last_anchor_xy = None
        self._search_attempts = 0
        self._need_entertain = False
        self._village_menu_stable = 0
        self._sea_stable = 0

        entry = self._resolve_entry(world.ram, state)
        self._entry = entry
        if entry is None:
            self._error = f"no matching active discovery found (id={self.discovery_id})"
            return
        if not entry.active:
            self._error = f"discovery {entry.discovery_id} is inactive in this playthrough"
            return
        if entry.discovered:
            self._already_done = True
            return

        if self._is_village_menu(state):
            self._enter("village_menu")
            return

        ship_xy = (state.world_x or 0, state.world_y or 0)
        cheb = max(abs(ship_xy[0] - entry.world_x), abs(ship_xy[1] - entry.world_y))
        if cheb <= 3:
            self._enter("approach")
        else:
            try:
                sail_task = WorldMapRouteTask(
                    f"village_{entry.discovery_id}",
                    target_xy=(entry.world_x, entry.world_y),
                    dock_on_arrival=False,
                    require_port_entry=False,
                    approach_radius=1,
                    route_timeout_frames=self.route_timeout_frames,
                )
                sail_task.reset(world)
            except ValueError:
                # Narrow river channels (e.g. Niger / Nile / Amazon) can be invisible on the
                # coarse water mask; fall back to direct coastal/river approach steering.
                self._sail_task = None
                self._enter("approach")
            else:
                self._sail_task = sail_task
                self._enter("sail")

    def _current_discovered(self, ram) -> bool:
        assert self._entry is not None
        entries = read_discoveries(ram)
        if not entries:
            return False
        return entries[self._entry.discovery_id].discovered

    def step(self, world: WorldState) -> TaskResult:
        if self._error is not None:
            return TaskResult(status=TaskStatus.FAILURE, reason=f"{self.name}: {self._error}")
        if self._already_done:
            return TaskResult(
                status=TaskStatus.SUCCESS,
                action=ActionResult(action=IDLE, reason=f"{self.name}: already discovered"),
            )

        assert self._entry is not None
        state = read_state(world.ram)
        self._frames += 1
        self._phase_frames += 1

        if self._frames > self.max_frames:
            return TaskResult(
                status=TaskStatus.FAILURE,
                reason=(
                    f"{self.name}: timeout phase={self._phase} pos=({state.world_x},{state.world_y}) "
                    f"target=({self._entry.world_x},{self._entry.world_y}) "
                    f"gm={state.game_mode:#04x} mi={state.menu_indicator:#04x} pid={state.port_id:#04x}"
                ),
            )

        if self._hold_left > 0 and self._hold_btn is not None:
            self._hold_left -= 1
            return self._run(self._hold_btn, "hold")
        if self._cooldown > 0:
            self._cooldown -= 1
            return self._run(IDLE, "settle")

        target_xy = (self._entry.world_x, self._entry.world_y)
        cur_xy = (state.world_x or 0, state.world_y or 0)

        if self._phase == "sail":
            assert self._sail_task is not None
            cheb = max(abs(cur_xy[0] - target_xy[0]), abs(cur_xy[1] - target_xy[1]))
            if cheb <= 2 and self._is_at_open_sea(state):
                self._enter("approach")
                return self._run(IDLE, f"near village {target_xy}")
            res = self._sail_task.step(world)
            if res.status == TaskStatus.SUCCESS:
                self._enter("approach")
                return self._run(IDLE, f"sail arrived near {target_xy}")
            return res

        if self._phase == "approach":
            if self._is_village_menu(state):
                self._enter("village_menu")
                return self._run(IDLE, "landed on village")
            if self._is_coast_menu(state):
                self._enter("abort_coast")
                return self._run(IDLE, "unexpected coast menu")
            if state.menu_indicator in (0x09, 0x0B):
                return self._pulse(PRESS_A, "clear sea dialog", settle=18)
            if self._is_sea_wheel(state):
                cheb_now = max(abs(cur_xy[0] - target_xy[0]), abs(cur_xy[1] - target_xy[1]))
                if cheb_now <= 2:
                    self._enter("open_wheel")
                    return self._run(IDLE, f"wheel already open near village ({cur_xy})")
                return self._pulse(PRESS_B, "close auto-opened sea wheel", settle=24)
            if not self._is_at_open_sea(state):
                return self._run(IDLE, "wait open sea")
            cheb = max(abs(cur_xy[0] - target_xy[0]), abs(cur_xy[1] - target_xy[1]))
            if cur_xy == self._last_pos:
                self._approach_stall += 1
            else:
                self._approach_stall = 0
                self._approach_unstick_frames = 0
                self._last_pos = cur_xy
            if cheb <= 1 or (cheb <= 3 and self._approach_stall >= 60):
                self._approach_stall = 0
                self._enter("open_wheel")
                return self._run(IDLE, f"stop to anchor at {cur_xy} (cheb={cheb})")
            if cheb > 3 and self._approach_stall >= 90:
                self._approach_unstick_attempt += 1
                self._approach_unstick_frames = 60
                self._approach_stall = 0
            heading = choose_heading_for_target(cur_xy, target_xy)
            if heading is None:
                self._enter("open_wheel")
                return self._run(IDLE, "on target tile")
            if self._approach_unstick_frames > 0:
                offsets = (-1, 1, -2, 2, -3, 3)
                heading = _rotate_heading(heading, offsets[(self._approach_unstick_attempt - 1) % len(offsets)])
                self._approach_unstick_frames -= 1
            return self._run(_button_action(_DIRECTIONAL_BUTTONS[heading]), f"approach {target_xy} ({heading})")

        if self._phase == "open_wheel":
            if self._is_village_menu(state):
                self._enter("village_menu")
                return self._run(IDLE, "village menu open")
            if state.menu_indicator in (0x09, 0x0B):
                return self._pulse(PRESS_A, "clear dialog before wheel", settle=18)
            cheb = max(abs(cur_xy[0] - target_xy[0]), abs(cur_xy[1] - target_xy[1]))
            if cheb > 2:
                if self._is_sea_wheel(state):
                    return self._pulse(PRESS_B, f"close wheel after drift (cheb={cheb})", settle=24)
                self._enter("approach")
                return self._run(IDLE, f"re-approach village from {cur_xy} (cheb={cheb})")
            if self._last_anchor_xy != cur_xy:
                self._last_anchor_xy = cur_xy
                self._land_retry = 0
            if self._phase_frames < 28:
                return self._run(IDLE, "settle ship before wheel")
            if self._is_sea_wheel(state):
                cur = state.sea_wheel_cursor or 0
                if cur == 2:
                    self._enter("aim_flag")
                    return self._pulse(PRESS_A, "confirm Anchor", settle=42)
                if cur == 1:
                    return self._pulse(_PRESS_DOWN, "wheel center from Lookout", settle=18)
                if cur == 3:
                    return self._pulse(_PRESS_UP, "wheel center from Parley", settle=18)
                return self._pulse(_PRESS_RIGHT, f"wheel Anchor from {cur}", settle=18)
            return self._pulse(PRESS_A, "open sea wheel", settle=38)

        if self._phase == "aim_flag":
            if self._is_village_menu(state):
                self._enter("village_menu")
                return self._run(IDLE, "landed on village")
            if self._is_coast_menu(state):
                self._enter("abort_coast")
                return self._run(IDLE, "landed on empty coast -> retry slot")
            if state.game_mode == 0x90 and state.menu_indicator == 0x0F:
                self._enter("open_wheel")
                return self._run(IDLE, "still on sea wheel -> select Anchor")
            if self._is_red_flag(state):
                self._phase_frames = 0
                base_slot = _desired_flag_slot(cur_xy, target_xy)
                offsets = (0, -1, 1, -2, 2, -3, 3, 4)
                desired = (base_slot + offsets[self._land_retry % len(offsets)]) % 8
                cur_slot = (state.sea_flag_slot or 0) % 8
                delta = ((desired - cur_slot + 4) % 8) - 4
                if delta != 0:
                    btn = _PRESS_RIGHT if delta > 0 else _PRESS_LEFT
                    return self._pulse(btn, f"aim flag {cur_slot}->{desired}", settle=18)
                self._enter("confirm_land")
                return self._pulse(PRESS_A, f"select Red Flag slot={desired}", settle=60)
            if self._phase_frames > 140:
                self._land_retry += 1
                self._enter("open_wheel")
                return self._run(IDLE, "red flag did not open -> retry")
            return self._run(IDLE, "wait red flag")

        if self._phase == "confirm_land":
            if self._is_village_menu(state):
                self._village_menu_stable = 0
                self._enter("village_menu")
                return self._run(IDLE, "village menu open")
            if self._is_coast_menu(state):
                self._enter("abort_coast")
                return self._run(IDLE, "missed onto empty coast -> cast off & retry")
            if state.port_id == 0x5B and state.menu_indicator == 0x0F:
                return self._pulse(PRESS_A, "confirm 'Shall we land here?'", settle=95)
            if self._is_at_open_sea(state) and self._phase_frames > 45:
                self._land_retry += 1
                self._enter("open_wheel")
                return self._run(IDLE, f"landing rejected -> retry slot #{self._land_retry}")
            if self._phase_frames > 220:
                self._land_retry += 1
                self._enter("open_wheel")
                return self._pulse(PRESS_B, "cancel stuck land prompt", settle=28)
            return self._pulse(PRESS_A, "advance land prompt/dialog", settle=40)

        if self._phase == "abort_coast":
            if self._phase_frames >= 70 and state.port_id != 0x51 and self._is_at_open_sea(state):
                self._land_retry += 1
                if self._land_retry >= 16:
                    return TaskResult(
                        status=TaskStatus.FAILURE,
                        reason=f"{self.name}: failed to find village landing tile after {self._land_retry} slots",
                    )
                if self._land_retry % 3 == 0:
                    # Slide along coast to a closer adjacent water tile before trying more flag slots.
                    self._approach_unstick_attempt += 1
                    self._approach_unstick_frames = 45
                self._enter("approach")
                return self._run(IDLE, f"re-approach for slot retry #{self._land_retry}")
            if self._is_coast_menu(state):
                cur_pos = state.menu_cursor_pos or 0
                if cur_pos != 0:
                    return self._pulse(_PRESS_UP, f"coast menu Sail ({cur_pos}->0)", settle=16)
                return self._pulse(PRESS_A, "coast Sail", settle=55)
            return self._pulse(PRESS_A, "confirm coast cast off", settle=55)

        if self._phase == "village_menu":
            if not self._is_village_menu(state):
                if self._current_discovered(world.ram) and self._is_at_open_sea(state):
                    return TaskResult(
                        status=TaskStatus.SUCCESS,
                        action=ActionResult(action=IDLE, reason=f"{self.name}: discovered & at sea"),
                    )
                return self._pulse(PRESS_A, "return to village menu", settle=38)
            self._village_menu_stable += 1
            if self._village_menu_stable < 8:
                return self._run(IDLE, "settle village menu")
            if self._current_discovered(world.ram):
                if not self.cast_off_after:
                    return TaskResult(
                        status=TaskStatus.SUCCESS,
                        action=ActionResult(action=IDLE, reason=f"{self.name}: discovered id={self._entry.discovery_id}"),
                    )
                cur_pos = state.menu_cursor_pos or 0
                if cur_pos != 0:
                    return self._pulse(_PRESS_UP, f"village Sail ({cur_pos}->0)", settle=16)
                self._enter("cast_off")
                return self._pulse(PRESS_A, "village Sail after discovery", settle=55)

            if self._need_entertain and self.entertain_on_miss and (state.supplies_food or 0) > 20:
                target_opt = 2  # Entertain (Give Food)
            else:
                target_opt = 1  # Search
            cur_pos = state.menu_cursor_pos or 0
            if cur_pos != target_opt:
                btn = _PRESS_DOWN if cur_pos < target_opt else _PRESS_UP
                return self._pulse(btn, f"village opt {cur_pos}->{target_opt}", settle=16)
            if target_opt == 2:
                self._need_entertain = False
                self._enter("village_action")
                return self._pulse(PRESS_A, "select Entertain", settle=55)
            self._search_attempts += 1
            if self._search_attempts > self.max_search_attempts:
                return TaskResult(
                    status=TaskStatus.FAILURE,
                    reason=f"{self.name}: discovery {self._entry.discovery_id} not found after {self.max_search_attempts} searches",
                )
            self._need_entertain = True
            self._enter("village_action")
            return self._pulse(PRESS_A, f"select Search #{self._search_attempts}", settle=70)

        if self._phase == "village_action":
            if self._is_village_menu(state) and self._phase_frames > 20:
                self._village_menu_stable = 0
                self._enter("village_menu")
                return self._run(IDLE, "back on village menu")
            return self._pulse(PRESS_A, "advance Search/Entertain cutscene", settle=48)

        # Phase: cast_off (Sail -> Shall we cast off? -> back at open sea)
        if self._phase_frames >= 75 and state.port_id != 0x51 and self._is_at_open_sea(state):
            self._sea_stable += 1
            if self._sea_stable >= 8:
                return TaskResult(
                    status=TaskStatus.SUCCESS,
                    action=ActionResult(
                        action=IDLE,
                        reason=f"{self.name}: discovered id={self._entry.discovery_id} & cast off at {cur_xy}",
                    ),
                )
            return self._run(IDLE, "verify open sea")
        self._sea_stable = 0
        if self._is_village_menu(state):
            cur_pos = state.menu_cursor_pos or 0
            if cur_pos != 0:
                return self._pulse(_PRESS_UP, f"cast_off Sail ({cur_pos}->0)", settle=16)
            return self._pulse(PRESS_A, "select Sail", settle=55)
        return self._pulse(PRESS_A, "confirm 'Shall we cast off?'", settle=60)


# ---------------------------------------------------------------------------
# Layer 7: João Campaign Composer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CampaignBeat:
    """One named milestone in João Franco's campaign."""

    id: str
    description: str
    task: object


def build_joao_opening_beats(
    *,
    include_boot: bool = True,
    target_port: str = "seville",
    return_port: str | None = None,
    require_port_entry: bool = True,
    min_food: int = 300,
    min_water: int = 300,
    collect_tiara_and_remodel: bool = False,
    equip_rapier: bool = False,
) -> list[CampaignBeat]:
    """Build the ordered Clean João Franco opening campaign beats.

    Full sequence from power-on (``retro.State.NONE``):
      1. ``boot``: M1 cold boot -> New Game -> João Franco -> controllable Lisbon
      2. ``ch0_franco_house``: Meet Duke Leon & Rocco Alemkel
      3. ``ch0_bar_goodbye``: Say goodbye to Lucia & Carlotta -> receive 1,000 gold
      4. ``ch0_guild_enrico``: Round Earth Society (sign ``0x06``) -> recruit Enrico
      5. ``ch0_item_shop_rapier``: Item Shop -> receive free Rapier
      6. ``ch0_shipyard_hermes``: Shipyard -> receive Latino Caravela "Hermes II"
      7. (Optional ``collect_tiara_and_remodel=True``):
         - Rest to 10:00 AM if needed -> Franco House (Christiana's Aquamarine Tiara)
         - Item Shop -> sell Aquamarine Tiara (item 52) for ~3,000+ gold
         - Shipyard -> remodel Hermes II to min crew (10) / 0 guns for max cargo (100)
      8. ``voyage_1_depart``: Harbor -> buy supplies -> cast off to open sea
      9. ``voyage_1_sail``: Clear Domingo stowaway dialogue at sea -> sail & dock
     10. (Optional) ``voyage_2_return``: Depart ``target_port`` -> sail & dock at ``return_port``
    """
    beats: list[CampaignBeat] = []
    if include_boot:
        beats.append(CampaignBeat("boot", "M1 cold boot -> controllable Lisbon", BootJoaoNewGameTask()))

    beats.extend([
        CampaignBeat("ch0_franco_house", "Visit Franco House (Leon & Rocco)", CutsceneBuildingVisitTask("mansion")),
        CampaignBeat("ch0_bar_goodbye", "Visit Bar (Lucia & Carlotta, +1000g)", CutsceneBuildingVisitTask("bar")),
        CampaignBeat("ch0_guild_enrico", "Visit Round Earth Society (recruit Enrico)", CutsceneBuildingVisitTask("round_earth")),
        CampaignBeat("ch0_item_shop_rapier", "Visit Item Shop (receive Rapier)", CutsceneBuildingVisitTask("item_shop")),
        CampaignBeat("ch0_shipyard_hermes", "Visit Shipyard (receive Hermes II)", CutsceneBuildingVisitTask("shipyard")),
    ])

    if equip_rapier:
        beats.append(
            CampaignBeat(
                "ch0_equip_rapier",
                "Equip free Rapier (id=3) via X-menu",
                EquipItemTask(item_id=3),
            )
        )

    if collect_tiara_and_remodel:
        beats.extend([
            CampaignBeat(
                "ch0_rest_10pm",
                "Rest to 10:00 PM for Christiana's Aquamarine Tiara window",
                InnRestTask(target_hour=22),
            ),
            CampaignBeat(
                "ch0_christiana_tiara",
                "Re-visit Franco House (Christiana's Aquamarine Tiara)",
                CutsceneBuildingVisitTask("mansion"),
            ),
            CampaignBeat(
                "ch0_rest_10am",
                "Rest to 10:00 AM so Lisbon Item Shop is open",
                InnRestTask(target_hour=10),
            ),
            CampaignBeat(
                "ch0_sell_tiara",
                "Sell Aquamarine Tiara at Lisbon Item Shop (+2,500g)",
                ItemShopTask(action="sell", item_id=52),
            ),
            CampaignBeat(
                "ch0_remodel_hermes",
                "Remodel Hermes II to 20 crew (full sailing speed) and 0 guns for 100 cargo",
                ShipyardTask(action="remodel_capacity", ship_slot=0, crew_bunks=20, gun_ports=0),
            ),
        ])

    beats.extend([
        CampaignBeat(
            "voyage_1_depart",
            "Lisbon Harbor -> supply & cast off",
            HarborDepartTask(min_food=min_food, min_water=min_water),
        ),
        CampaignBeat(
            f"voyage_1_sail_{target_port}",
            f"Clear Domingo stowaway & sail to {target_port}",
            WorldMapRouteTask(
                target_port,
                dock_on_arrival=True,
                require_port_entry=require_port_entry,
            ),
        ),
    ])

    if return_port is not None:
        beats.extend([
            CampaignBeat(
                f"voyage_2_depart_{target_port}",
                f"{target_port} Harbor -> supply & cast off",
                HarborDepartTask(min_food=min_food, min_water=min_water),
            ),
            CampaignBeat(
                f"voyage_2_sail_{return_port}",
                f"Sail & dock at {return_port}",
                WorldMapRouteTask(
                    return_port,
                    dock_on_arrival=True,
                    require_port_entry=require_port_entry,
                ),
            ),
        ])

    return beats


def build_trade_loop_beats(
    port_a: str,
    good_a: int | str,
    port_b: str,
    good_b: int | str,
    *,
    cycles: int = 1,
    buy_quantity: int | None = None,
    reserve_gold: int = 300,
    reserve_holds: int = 20,
    min_food: int = 120,
    min_water: int = 120,
    sell_final: bool = True,
) -> list[CampaignBeat]:
    """Build a Clean repeatable two-port trade loop (e.g. Athens <-> Istanbul Art/Carpet)."""
    beats: list[CampaignBeat] = []
    for cycle in range(cycles):
        tag = f"c{cycle + 1}_" if cycles > 1 else ""
        beats.extend([
            CampaignBeat(f"{tag}{port_a}_rest", f"Rest in {port_a} if market closed", InnRestTask(target_hour=8, only_if_closed=True)),
            CampaignBeat(
                f"{tag}{port_a}_trade",
                f"Market in {port_a}: buy {good_a}",
                MarketTradeTask(
                    sell_all=(cycle > 0),
                    buy_good=good_a,
                    buy_quantity=buy_quantity,
                    reserve_gold=reserve_gold,
                    reserve_holds=reserve_holds,
                ),
            ),
            CampaignBeat(f"{tag}{port_a}_depart", f"Depart {port_a}", HarborDepartTask(min_food=min_food, min_water=min_water)),
            CampaignBeat(
                f"{tag}sail_{port_b}",
                f"Sail & dock at {port_b}",
                WorldMapRouteTask(port_b, dock_on_arrival=True, require_port_entry=True),
            ),
            CampaignBeat(f"{tag}{port_b}_rest", f"Rest in {port_b} if market closed", InnRestTask(target_hour=8, only_if_closed=True)),
            CampaignBeat(
                f"{tag}{port_b}_trade",
                f"Market in {port_b}: sell all & buy {good_b}",
                MarketTradeTask(
                    sell_all=True,
                    buy_good=good_b,
                    buy_quantity=buy_quantity,
                    reserve_gold=reserve_gold,
                    reserve_holds=reserve_holds,
                ),
            ),
            CampaignBeat(f"{tag}{port_b}_depart", f"Depart {port_b}", HarborDepartTask(min_food=min_food, min_water=min_water)),
            CampaignBeat(
                f"{tag}sail_{port_a}",
                f"Sail & dock at {port_a}",
                WorldMapRouteTask(port_a, dock_on_arrival=True, require_port_entry=True),
            ),
        ])
    if sell_final:
        beats.extend([
            CampaignBeat(f"{port_a}_final_rest", f"Rest in {port_a} before final sale", InnRestTask(target_hour=8, only_if_closed=True)),
            CampaignBeat(f"{port_a}_final_sell", f"Sell all cargo in {port_a}", MarketTradeTask(sell_all=True)),
        ])
    return beats


def build_ch1_discovery_beats(
    *,
    include_boot: bool = True,
    collect_tiara_and_remodel: bool = True,
    equip_rapier: bool = True,
    discovery_id: int | None = 0,
    discovery_ids: tuple[int | None, ...] | None = None,
    collector_port: str = "bordeaux",
    visit_mercator: bool = False,
    min_food: int = 350,
    min_water: int = 350,
) -> list[CampaignBeat]:
    """Build Clean Chapter 0 -> Chapter 1 discovery & collector payout beats.

    Chains power-on Ch0 setup (with optional Rapier equip, Tiara sale, and
    Hermes II remodel) -> Lisbon departure -> Domingo stowaway clearing ->
    one or more at-sea village discoveries (default ``id=0`` Stonehenge) ->
    sail & dock at ``collector_port`` (default Bordeaux) -> auto-contract &
    report discoveries to Professor Mordes -> optional sail to Amsterdam Mercator.
    """
    beats: list[CampaignBeat] = []
    if include_boot:
        beats.append(CampaignBeat("boot", "M1 cold boot -> controllable Lisbon", BootJoaoNewGameTask()))

    beats.extend([
        CampaignBeat("ch0_franco_house", "Visit Franco House (Leon & Rocco)", CutsceneBuildingVisitTask("mansion")),
        CampaignBeat("ch0_bar_goodbye", "Visit Bar (Lucia & Carlotta, +1000g)", CutsceneBuildingVisitTask("bar")),
        CampaignBeat("ch0_guild_enrico", "Visit Round Earth Society (recruit Enrico)", CutsceneBuildingVisitTask("round_earth")),
        CampaignBeat("ch0_item_shop_rapier", "Visit Item Shop (receive Rapier)", CutsceneBuildingVisitTask("item_shop")),
        CampaignBeat("ch0_shipyard_hermes", "Visit Shipyard (receive Hermes II)", CutsceneBuildingVisitTask("shipyard")),
    ])
    if equip_rapier:
        beats.append(CampaignBeat("ch0_equip_rapier", "Equip Rapier (id=3) via X-menu", EquipItemTask(item_id=3)))
    if collect_tiara_and_remodel:
        beats.extend([
            CampaignBeat("ch0_rest_10pm", "Rest to 10:00 PM for Christiana's Aquamarine Tiara", InnRestTask(target_hour=22)),
            CampaignBeat("ch0_christiana_tiara", "Re-visit Franco House (Aquamarine Tiara)", CutsceneBuildingVisitTask("mansion")),
            CampaignBeat("ch0_rest_10am", "Rest to 10:00 AM for Lisbon Item Shop", InnRestTask(target_hour=10)),
            CampaignBeat("ch0_sell_tiara", "Sell Aquamarine Tiara (+2,500g)", ItemShopTask(action="sell", item_id=52)),
            CampaignBeat("ch0_remodel_hermes", "Remodel Hermes II to 20 crew / 100 cargo", ShipyardTask(action="remodel_capacity", ship_slot=0, crew_bunks=20, gun_ports=0)),
        ])

    targets = discovery_ids if discovery_ids is not None else (discovery_id,)
    beats.append(
        CampaignBeat("ch1_depart_lisbon", "Depart Lisbon Harbor with discovery supplies", HarborDepartTask(min_food=min_food, min_water=min_water))
    )
    for idx, did in enumerate(targets):
        beat_id = "ch1_discover_village" if idx == 0 and len(targets) == 1 else f"ch1_discover_village_{idx + 1}"
        beats.append(
            CampaignBeat(
                beat_id,
                f"Discover village (id={did}) via Anchor -> Red Flag -> Search",
                VillageDiscoverTask(
                    discovery_id=did,
                    strategy="value_per_dist" if did is None else "nearest",
                    coastal_only=(did is None),
                    route_timeout_frames=28000,
                    max_frames=36000,
                ),
            )
        )
    beats.extend([
        CampaignBeat(
            f"ch1_sail_{collector_port}",
            f"Sail & dock at {collector_port}",
            WorldMapRouteTask(collector_port, dock_on_arrival=True, require_port_entry=True, route_timeout_frames=28000),
        ),
        CampaignBeat(
            f"ch1_rest_{collector_port}",
            f"Rest in {collector_port} if collector mansion closed",
            InnRestTask(target_hour=10, only_if_closed=True),
        ),
        CampaignBeat(
            f"ch1_report_{collector_port}",
            f"Auto-contract & report discovery at {collector_port} collector mansion",
            GuildTask(building="mansion", action="report_discovery"),
        ),
    ])

    if visit_mercator:
        beats.extend([
            CampaignBeat("ch1_depart_collector", f"Depart {collector_port} for Amsterdam", HarborDepartTask(min_food=min_food, min_water=min_water)),
            CampaignBeat("ch1_sail_amsterdam", "Sail & dock at Amsterdam", WorldMapRouteTask("amsterdam", dock_on_arrival=True, require_port_entry=True)),
            CampaignBeat("ch1_rest_amsterdam", "Rest in Amsterdam if Mercator closed", InnRestTask(target_hour=10, only_if_closed=True)),
            CampaignBeat("ch1_mercator_learn", "Learn Cartography from Mercator", GuildTask(building="cartographer", action="learn_skills")),
            CampaignBeat("ch1_mercator_contract", "Sign Cartography contract with Mercator", GuildTask(building="cartographer", action="contract")),
            CampaignBeat("ch1_mercator_report", "Report explored sea maps to Mercator", GuildTask(building="cartographer", action="report_map")),
        ])

    return beats


def build_ch2_prince_alberto_beats(
    *,
    include_rescue: bool = True,
    include_sail_lisbon: bool = True,
    include_lisbon_finale: bool = True,
    equip_flamberge: bool = True,
    min_food: int = 250,
    min_water: int = 250,
) -> list[CampaignBeat]:
    """Build Clean Chapter 2 Prince Alberto rescue & Lisbon trial beats (``adv >= 2000``).

    - Part 1 (``include_rescue``, from any port with Bar/Inn/Shipyard at ``ch=1.1``):
      Bar (Rocco rumor -> ``fl=0x0001``) -> Inn (Domingo to shipyard -> ``fl=0x0101``) ->
      Shipyard (Kahn personal duel #1 + Catalina rescue -> ``fl=0x0102``) ->
      Harbor depart (Domingo reveals Prince Alberto -> ``ch=1.2, fl=0x0102``).
    - Transit (``include_sail_lisbon``):
      Sail & dock at Lisbon (or depart current port if ``include_rescue=False``).
    - Part 2 (``include_lisbon_finale``, in Lisbon at ``ch=1.2``):
      Palace (trial notice) -> Franco House (Christiana + Kahn duel #2 victory ->
      ``fl=0x0122``) -> Palace (Prince Alberto saves Duke Franco -> ``fl=0x0126``) ->
      Franco House (reject Leon's retirement via ``B`` -> receive Flamberge ``id=12``
      + ``+1,000`` piracy fame -> ``fl=0x012E``) -> optional equip Flamberge.
    """
    beats: list[CampaignBeat] = []
    if include_rescue:
        beats.extend([
            CampaignBeat("ch2_bar_rumor", "Visit Bar (Prince Alberto kidnapped rumor)", CutsceneBuildingVisitTask("bar")),
            CampaignBeat("ch2_inn_domingo", "Visit Inn (Domingo went to shipyard)", CutsceneBuildingVisitTask("inn")),
            CampaignBeat(
                "ch2_shipyard_kahn_catalina",
                "Visit Shipyard (Pirate Kahn duel #1 & Catalina rescue)",
                CutsceneBuildingVisitTask("shipyard", max_cutscene_frames=14000, handle_duel=True),
            ),
            CampaignBeat(
                "ch2_harbor_reveal",
                "Enter Harbor & cast off (Domingo reveals Prince Alberto, ch=1.2)",
                HarborDepartTask(min_food=min_food, min_water=min_water),
            ),
        ])
    elif include_sail_lisbon:
        beats.append(
            CampaignBeat(
                "ch2_depart_for_lisbon",
                "Depart current port for Lisbon",
                HarborDepartTask(min_food=min_food, min_water=min_water),
            )
        )

    if include_sail_lisbon:
        beats.append(
            CampaignBeat(
                "ch2_sail_lisbon",
                "Sail & dock at Lisbon for Duke Franco's trial",
                WorldMapRouteTask("lisbon", dock_on_arrival=True, require_port_entry=True, route_timeout_frames=36000),
            )
        )

    if include_lisbon_finale:
        beats.extend([
            CampaignBeat("ch2_lisbon_wait_day", "Ensure daytime before Lisbon Palace trial", WaitForDaytimeTask(min_hour=4, max_hour=16, max_cycles=36)),
            CampaignBeat("ch2_lisbon_palace_trial", "Visit Lisbon Palace (trial notice)", CutsceneBuildingVisitTask("palace")),
            CampaignBeat(
                "ch2_lisbon_franco_kahn",
                "Visit Franco House (defeat Pirate Kahn in personal duel #2)",
                CutsceneBuildingVisitTask("mansion", max_cutscene_frames=14000, handle_duel=True),
            ),
            CampaignBeat("ch2_lisbon_palace_save_leon", "Visit Lisbon Palace (Prince Alberto clears Duke Franco)", CutsceneBuildingVisitTask("palace")),
            CampaignBeat(
                "ch2_lisbon_franco_flamberge",
                "Visit Franco House (reject Leon's retirement -> receive Flamberge)",
                CutsceneBuildingVisitTask("mansion", refuse_phrases=("quit sea travel",)),
            ),
        ])
        if equip_flamberge:
            beats.append(CampaignBeat("ch2_equip_flamberge", "Equip Flamberge sword (id=12) via X-menu", EquipItemTask(item_id=12)))

    return beats


def build_joao_opening_campaign(
    *,
    include_boot: bool = True,
    target_port: str = "seville",
    return_port: str | None = None,
    require_port_entry: bool = True,
    min_food: int = 300,
    min_water: int = 300,
    collect_tiara_and_remodel: bool = False,
) -> TaskSequencer:
    """Return a ready-to-run ``TaskSequencer`` for João's Clean opening campaign."""
    beats = build_joao_opening_beats(
        include_boot=include_boot,
        target_port=target_port,
        return_port=return_port,
        require_port_entry=require_port_entry,
        min_food=min_food,
        min_water=min_water,
        collect_tiara_and_remodel=collect_tiara_and_remodel,
    )
    return TaskSequencer([b.task for b in beats])
