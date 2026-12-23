"""At-sea village landing and discovery (Anchor -> Red Flag -> Search)."""

from __future__ import annotations

import math

from retro_harness.protocol import TaskResult, TaskStatus, WorldState

from .combat_tasks import NavalBattleTask
from .items import BALM
from .naval_grid import in_battle
from .nav_primitives import HEADING_ACTIONS, IDLE, PRESS_A, PRESS_B, PRESS_DOWN, PRESS_LEFT, PRESS_RIGHT, PRESS_UP
from .sea_nav_tasks import STORM_BOX_FRAMES, WorldMapRouteTask, _is_dock_prompt
from .sea_nav_utils import (
    WORLD_MAP_HEIGHT,
    WORLD_MAP_WIDTH,
    _load_water_mask,
    _rotate_heading,
    choose_heading_for_target,
    has_free_sailing_signature,
    world_distance,
)
from .task_base import PulseTask
from .uwnh_state import DiscoveryEntry, UwnhState, read_active_discoveries, read_discoveries, read_sea_message, read_state
from .xmenu_tasks import UseItemTask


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


class VillageDiscoverTask(PulseTask):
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
        if state.menu_indicator == 0x09 and state.game_mode == 0x90 and state.menu_depth == 0x00:
            return True
        return (
            state.menu_indicator == 0x10
            and state.menu_depth == 0x00
            and state.port_id not in (0x48, 0x51, 0x5B)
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
        if state.menu_indicator in (0x09, 0x0B, 0x0F, 0x50) or state.menu_depth in (0x90, 0xA0):
            return False
        if VillageDiscoverTask._is_sea_wheel(state):
            return False
        if has_free_sailing_signature(state):
            return True
        return state.menu_indicator in (0x10, 0x46, 0x54, 0x55, 0x57)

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

    def reset(self, world: WorldState) -> None:
        state = read_state(world.ram)
        self._reset_base()
        self._already_done = False
        self._sail_task = None
        self._fight: NavalBattleTask | None = None
        self._storm_frames = 0
        self._balm: UseItemTask | None = None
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
        self._dialog_stable = 0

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
            self._enter_phase("village_menu")
            return

        ship_xy = (state.world_x or 0, state.world_y or 0)
        cheb = max(abs(ship_xy[0] - entry.world_x), abs(ship_xy[1] - entry.world_y))
        if cheb <= 1:
            self._enter_phase("approach")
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
                self._enter_phase("approach")
            else:
                self._sail_task = sail_task
                self._enter_phase("sail")

    def _current_discovered(self, ram) -> bool:
        assert self._entry is not None
        entries = read_discoveries(ram)
        if not entries:
            return False
        return entries[self._entry.discovery_id].discovered

    def step(self, world: WorldState) -> TaskResult:
        if self._error is not None:
            return self._fail(f"{self._error}")
        if self._already_done:
            return self._ok("already discovered")

        assert self._entry is not None
        state = read_state(world.ram)
        early = self._begin_step(state)
        if early is not None:
            return early

        if self._fight is not None or (self._phase != "sail" and in_battle(world.ram)):
            if self._fight is None:
                self._fight = NavalBattleTask(mode="flee")
                self._fight.reset(world)
            res = self._fight.step(world)
            if res.status == TaskStatus.RUNNING:
                return res
            self._fight = None
            if res.status == TaskStatus.FAILURE:
                return self._fail(res.reason or "battle lost during discovery")
            return self._run(IDLE, "escaped battle during discovery")

        if self._phase != "sail":
            if self._balm is not None:
                res = self._balm.step(world)
                if res.status == TaskStatus.RUNNING:
                    return res
                self._balm = None
                return self._run(IDLE, "calmed storm during discovery")
            self._storm_frames = self._storm_frames + 1 if "it's a storm" in read_sea_message(world.ram) else 0
            if self._storm_frames == STORM_BOX_FRAMES:
                balm = UseItemTask(BALM)
                if balm.can_start(world):
                    balm.reset(world)
                    self._balm = balm
                    return self._run(IDLE, "use Balm during discovery storm")

        target_xy = (self._entry.world_x, self._entry.world_y)
        cur_xy = (state.world_x or 0, state.world_y or 0)

        if self._phase == "sail":
            assert self._sail_task is not None
            cheb = max(abs(cur_xy[0] - target_xy[0]), abs(cur_xy[1] - target_xy[1]))
            if cheb <= 2 and self._is_at_open_sea(state):
                self._enter_phase("approach")
                return self._run(IDLE, f"near village {target_xy}")
            res = self._sail_task.step(world)
            if res.status == TaskStatus.SUCCESS:
                self._enter_phase("approach")
                return self._run(IDLE, f"sail arrived near {target_xy}")
            return res

        if self._phase == "approach":
            if self._is_village_menu(state):
                self._enter_phase("village_menu")
                return self._run(IDLE, "landed on village")
            if self._is_coast_menu(state):
                self._enter_phase("abort_coast")
                return self._run(IDLE, "unexpected coast menu")
            if state.port_id == 0xF7 and state.menu_indicator == 0x50:
                return self._pulse(PRESS_B, "close Region/Port List", settle=24)
            if _is_dock_prompt(state) or (state.port_id in (0x2C, 0x5B) and state.menu_indicator == 0x0F):
                self._approach_unstick_attempt += 1
                self._approach_unstick_frames = 60
                if self._phase != "approach":
                    self._enter_phase("approach")
                return self._pulse(PRESS_B, "decline nearby port/land prompt", settle=24)
            if (
                state.menu_indicator in (0x09, 0x0B)
                and state.game_mode in (0x00, 0x50, 0x80, 0x90, 0xF0)
                and not self._is_sea_wheel(state)
            ):
                self._dialog_stable += 1
                if self._dialog_stable >= 6:
                    self._dialog_stable = 0
                    return self._pulse(PRESS_A, "clear sea dialog", settle=32)
                return self._run(IDLE, "settle sea dialog")
            self._dialog_stable = 0
            if (
                state.port_id in (0x64, 0x6C, 0x81)
                and state.menu_indicator == 0x0F
                and state.game_mode in (0x50, 0x90, 0xF0)
            ):
                return self._pulse(PRESS_A, f"dismiss sea banner pid={state.port_id:#x}", settle=24)
            if self._is_sea_wheel(state):
                cheb_now = max(abs(cur_xy[0] - target_xy[0]), abs(cur_xy[1] - target_xy[1]))
                if cheb_now <= 3:
                    self._enter_phase("open_wheel")
                    return self._run(IDLE, f"wheel already open near village ({cur_xy})")
                return self._pulse(PRESS_B, "close auto-opened sea wheel", settle=24)
            if not self._is_at_open_sea(state):
                if state.port_id in (0x2C, 0x5B) and state.menu_indicator == 0x0F:
                    return self._pulse(PRESS_B, "decline stray port/land prompt", settle=24)
                if self._phase_frames > 45 and state.menu_indicator == 0x0F:
                    return self._pulse(PRESS_A, "dismiss sea message during approach", settle=30)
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
                self._enter_phase("open_wheel")
                return self._run(IDLE, f"stop to anchor at {cur_xy} (cheb={cheb})")
            if cheb > 3 and self._approach_stall >= 90:
                self._approach_unstick_attempt += 1
                self._approach_unstick_frames = 120
                self._approach_stall = 0
                if self._approach_unstick_attempt % 7 == 0:
                    try:
                        sail_task = WorldMapRouteTask(
                            f"village_{self._entry.discovery_id}",
                            target_xy=target_xy,
                            dock_on_arrival=False,
                            require_port_entry=False,
                            approach_radius=1,
                            route_timeout_frames=self.route_timeout_frames,
                        )
                        sail_task.reset(world)
                    except ValueError:
                        pass
                    else:
                        self._sail_task = sail_task
                        self._enter_phase("sail")
                        return self._run(IDLE, f"re-plan sail from cove {cur_xy}")
            heading = choose_heading_for_target(cur_xy, target_xy)
            if heading is None:
                self._enter_phase("open_wheel")
                return self._run(IDLE, "on target tile")
            if self._approach_unstick_frames > 0:
                offsets = (-2, 2, -3, 3, 4, -1, 1)
                heading = _rotate_heading(heading, offsets[(self._approach_unstick_attempt - 1) % len(offsets)])
                self._approach_unstick_frames -= 1
            return self._run(HEADING_ACTIONS[heading], f"approach {target_xy} ({heading})")

        if self._phase == "open_wheel":
            if self._is_village_menu(state):
                self._enter_phase("village_menu")
                return self._run(IDLE, "village menu open")
            if state.port_id == 0xF7 and state.menu_indicator == 0x50:
                return self._pulse(PRESS_B, "close Region/Port List", settle=24)
            if _is_dock_prompt(state) or (state.port_id in (0x2C, 0x5B) and state.menu_indicator == 0x0F):
                self._approach_unstick_attempt += 1
                self._approach_unstick_frames = 60
                if self._phase != "approach":
                    self._enter_phase("approach")
                return self._pulse(PRESS_B, "decline nearby port/land prompt", settle=24)
            if state.menu_indicator in (0x09, 0x0B) and state.game_mode != 0x90:
                return self._pulse(PRESS_A, "clear dialog before wheel", settle=32)
            cheb = max(abs(cur_xy[0] - target_xy[0]), abs(cur_xy[1] - target_xy[1]))
            if cheb > 3:
                if self._is_sea_wheel(state):
                    return self._pulse(PRESS_B, f"close wheel after drift (cheb={cheb})", settle=24)
                self._enter_phase("approach")
                return self._run(IDLE, f"re-approach village from {cur_xy} (cheb={cheb})")
            if self._last_anchor_xy != cur_xy:
                self._last_anchor_xy = cur_xy
                self._land_retry = 0
            if self._phase_frames < 28:
                return self._run(IDLE, "settle ship before wheel")
            if self._is_sea_wheel(state):
                cur = state.sea_wheel_cursor or 0
                if cur == 2:
                    self._enter_phase("aim_flag")
                    return self._pulse(PRESS_A, "confirm Anchor", settle=42)
                if cur == 1:
                    return self._pulse(PRESS_DOWN, "wheel center from Lookout", settle=18)
                if cur == 3:
                    return self._pulse(PRESS_UP, "wheel center from Parley", settle=18)
                return self._pulse(PRESS_RIGHT, f"wheel Anchor from {cur}", settle=18)
            return self._pulse(PRESS_A, "open sea wheel", settle=38)

        if self._phase == "aim_flag":
            if self._is_village_menu(state):
                self._enter_phase("village_menu")
                return self._run(IDLE, "landed on village")
            if self._is_coast_menu(state):
                self._enter_phase("abort_coast")
                return self._run(IDLE, "landed on empty coast -> retry slot")
            if state.game_mode == 0x90 and state.menu_indicator == 0x0F:
                self._enter_phase("open_wheel")
                return self._run(IDLE, "still on sea wheel -> select Anchor")
            if self._is_red_flag(state):
                self._phase_frames = 0
                base_slot = _desired_flag_slot(cur_xy, target_xy)
                offsets = (0, -1, 1, -2, 2, -3, 3, 4)
                desired = (base_slot + offsets[self._land_retry % len(offsets)]) % 8
                cur_slot = (state.sea_flag_slot or 0) % 8
                delta = ((desired - cur_slot + 4) % 8) - 4
                if delta != 0:
                    btn = PRESS_RIGHT if delta > 0 else PRESS_LEFT
                    return self._pulse(btn, f"aim flag {cur_slot}->{desired}", settle=18)
                self._enter_phase("confirm_land")
                return self._pulse(PRESS_A, f"select Red Flag slot={desired}", settle=60)
            if self._phase_frames > 140:
                self._land_retry += 1
                self._enter_phase("open_wheel")
                return self._run(IDLE, "red flag did not open -> retry")
            return self._run(IDLE, "wait red flag")

        if self._phase == "confirm_land":
            if self._is_village_menu(state):
                self._village_menu_stable = 0
                self._enter_phase("village_menu")
                return self._run(IDLE, "village menu open")
            if self._is_coast_menu(state):
                self._enter_phase("abort_coast")
                return self._run(IDLE, "missed onto empty coast -> cast off & retry")
            if state.port_id == 0x5B and state.menu_indicator == 0x0F:
                return self._pulse(PRESS_A, "confirm 'Shall we land here?'", settle=95)
            if self._is_at_open_sea(state) and self._phase_frames > 45:
                self._land_retry += 1
                self._enter_phase("open_wheel")
                return self._run(IDLE, f"landing rejected -> retry slot #{self._land_retry}")
            if self._phase_frames > 220:
                self._land_retry += 1
                self._enter_phase("open_wheel")
                return self._pulse(PRESS_B, "cancel stuck land prompt", settle=28)
            return self._pulse(PRESS_A, "advance land prompt/dialog", settle=40)

        if self._phase == "abort_coast":
            if self._phase_frames >= 70 and state.port_id != 0x51 and self._is_at_open_sea(state):
                self._land_retry += 1
                if self._land_retry >= 16:
                    return self._fail(f"failed to find village landing tile after {self._land_retry} slots")
                if self._land_retry % 3 == 0:
                    # Slide along coast to a closer adjacent water tile before trying more flag slots.
                    self._approach_unstick_attempt += 1
                    self._approach_unstick_frames = 45
                self._enter_phase("approach")
                return self._run(IDLE, f"re-approach for slot retry #{self._land_retry}")
            if state.port_id == 0xF7 and state.menu_indicator == 0x50:
                return self._pulse(PRESS_B, "close Region/Port List in abort_coast", settle=24)
            if self._is_sea_wheel(state):
                return self._pulse(PRESS_B, "close stray sea wheel in abort_coast", settle=24)
            if self._is_at_open_sea(state):
                return self._run(IDLE, "settle open sea after coast cast off")
            if self._is_coast_menu(state):
                cur_pos = state.menu_cursor_pos or 0
                if cur_pos != 0:
                    return self._pulse(PRESS_UP, f"coast menu Sail ({cur_pos}->0)", settle=16)
                return self._pulse(PRESS_A, "coast Sail", settle=55)
            return self._pulse(PRESS_A, "confirm coast cast off", settle=55)

        if self._phase == "village_menu":
            if not self._is_village_menu(state):
                if self._current_discovered(world.ram) and self._is_at_open_sea(state):
                    return self._ok("discovered & at sea")
                return self._pulse(PRESS_A, "return to village menu", settle=38)
            self._village_menu_stable += 1
            if self._village_menu_stable < 8:
                return self._run(IDLE, "settle village menu")
            if self._current_discovered(world.ram):
                if not self.cast_off_after:
                    return self._ok(f"discovered id={self._entry.discovery_id}")
                cur_pos = state.menu_cursor_pos or 0
                if cur_pos != 0:
                    return self._pulse(PRESS_UP, f"village Sail ({cur_pos}->0)", settle=16)
                self._enter_phase("cast_off")
                return self._pulse(PRESS_A, "village Sail after discovery", settle=55)

            if self._need_entertain and self.entertain_on_miss and (state.supplies_food or 0) > 20:
                target_opt = 2  # Entertain (Give Food)
            else:
                target_opt = 1  # Search
            cur_pos = state.menu_cursor_pos or 0
            if cur_pos != target_opt:
                btn = PRESS_DOWN if cur_pos < target_opt else PRESS_UP
                return self._pulse(btn, f"village opt {cur_pos}->{target_opt}", settle=16)
            if target_opt == 2:
                self._need_entertain = False
                self._enter_phase("village_action")
                return self._pulse(PRESS_A, "select Entertain", settle=55)
            self._search_attempts += 1
            if self._search_attempts > self.max_search_attempts:
                return self._fail(f"discovery {self._entry.discovery_id} not found after {self.max_search_attempts} searches")
            self._need_entertain = True
            self._enter_phase("village_action")
            return self._pulse(PRESS_A, f"select Search #{self._search_attempts}", settle=70)

        if self._phase == "village_action":
            if self._is_village_menu(state) and self._phase_frames > 20:
                self._village_menu_stable = 0
                self._enter_phase("village_menu")
                return self._run(IDLE, "back on village menu")
            return self._pulse(PRESS_A, "advance Search/Entertain cutscene", settle=48)

        # Phase: cast_off (Sail -> Shall we cast off? -> back at open sea)
        if state.port_id == 0xF7 and state.menu_indicator == 0x50:
            self._sea_stable = 0
            return self._pulse(PRESS_B, "close Region/Port List in cast_off", settle=24)
        if self._is_sea_wheel(state):
            self._sea_stable = 0
            return self._pulse(PRESS_B, "close stray sea wheel in cast_off", settle=24)
        if (
            self._phase_frames >= 120
            and state.port_rom_index == 255
            and state.port_id != 0x51
            and state.menu_indicator not in (0x09, 0x0B, 0x50)
            and not self._is_sea_wheel(state)
            and not self._is_village_menu(state)
            and not self._is_coast_menu(state)
        ):
            self._sea_stable += 1
            if self._sea_stable >= 8:
                return self._ok(f"discovered id={self._entry.discovery_id} & cast off at {cur_xy}")
            return self._run(IDLE, "verify open sea")
        self._sea_stable = 0
        if self._is_at_open_sea(state) and state.port_id != 0x51:
            return self._run(IDLE, "settle open sea after cast off")
        if self._is_village_menu(state):
            cur_pos = state.menu_cursor_pos or 0
            if cur_pos != 0:
                return self._pulse(PRESS_UP, f"cast_off Sail ({cur_pos}->0)", settle=16)
            return self._pulse(PRESS_A, "select Sail", settle=55)
        if state.port_id in (0x51, 0x64, 0x6C, 0x81) or self._phase_frames < 90:
            return self._pulse(PRESS_A, "confirm 'Shall we cast off?'", settle=60)
        return self._run(IDLE, "wait open sea after cast off")
