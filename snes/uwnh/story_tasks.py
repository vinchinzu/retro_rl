"""Character-agnostic story tasks: new game, story building visits, waiting.

Nothing here knows which protagonist is playing. ``BootNewGameTask`` takes a
``BootProfile``; story conversations take the building to walk into.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from retro_harness.protocol import TaskResult, TaskStatus, WorldState

from .combat_tasks import DuelDriver
from .nav_primitives import IDLE, PRESS_A, PRESS_B, PRESS_DOWN, PRESS_START, PRESS_UP
from .port_actions import InnRestTask
from .task_base import PulseTask
from .town_tasks import ExitBuildingWalkTask, TilemapWalkTask
from .uwnh_screens import FACILITY_MENU_SCREENS, Screen, detect_screen, is_controllable_town
from .uwnh_state import UwnhState, read_cutscene_text, read_dialog_text, read_state


@dataclass(frozen=True)
class BootProfile:
    """What differs between protagonists from power-on to first control."""

    character: str
    #: ROM port index of the town the intro hands control over in.
    start_port: int
    #: D-pad presses on the character-select screen before confirming.
    select_moves: tuple = ()
    #: Earliest clock hour at which that town is really controllable (the intro
    #: shows the same town earlier with the player locked).
    control_from_hour: int = 0


class BootNewGameTask(PulseTask):
    """Clean M1 boot: ``State.NONE`` -> New Game -> character -> first control."""

    max_frames = 12000

    def __init__(self, profile: BootProfile) -> None:
        self.profile = profile
        self.name = f"boot_{profile.character}"

    def reset(self, world: WorldState) -> None:
        del world
        self._reset_base("splash")
        self._town_stable = 0
        self._moves_done = 0

    def _in_start_town(self, state: UwnhState) -> bool:
        return (
            state.port_rom_index == self.profile.start_port
            and state.game_mode == 0x40
            and state.menu_indicator in (0x10, 0x57)
            and state.menu_depth in (0x01, 0x04)
            and (state.time_hour or 0) >= self.profile.control_from_hour
        )

    def step(self, world: WorldState) -> TaskResult:
        state = read_state(world.ram)
        screen = detect_screen(state)
        done = self._tick()
        if done is not None:
            return done

        if self._phase == "intro_cutscene" and self._in_start_town(state):
            self._town_stable += 1
            if self._town_stable >= 8:
                return self._ok(f"controllable at ({state.town_x},{state.town_y})")
            return self._run(IDLE, "verify stable town")
        self._town_stable = 0

        if self._phase == "splash":
            if screen == Screen.TITLE_MENU:
                self._enter_phase("title_select")
                return self._run(PRESS_A, "NEW GAME")
            if self._frames > 120:
                return self._beat(PRESS_START, "skip splash", period=60, on=6, clock=self._frames)
            return self._run(IDLE, "wait title")

        if self._phase == "title_select":
            if self._phase_frames <= 8:
                return self._run(PRESS_A, "confirm NEW GAME")
            if screen == Screen.CHARACTER_SELECT:
                self._enter_phase("char_select")
                return self._run(IDLE if self.profile.select_moves else PRESS_A, "character select")
            return self._run(IDLE, "wait character select")

        if self._phase == "char_select":
            moves = self.profile.select_moves
            if self._moves_done < len(moves):
                held = self._tick_hold_or_cooldown()
                if held is not None:
                    return held
                btn = moves[self._moves_done]
                self._moves_done += 1
                if self._moves_done == len(moves):
                    self._phase_frames = -30  # settle, then the A press below
                return self._pulse(btn, "move to character", settle=20)
            if self._phase_frames <= 8:
                return self._run(PRESS_A if self._phase_frames > 0 else IDLE, "pick character")
            if (
                self._phase_frames > 90
                and state.port_rom_index == 255
                and state.game_mode == 0x00
                and state.menu_indicator == 0x0F
                and state.menu_depth == 0x01
                and state.port_id == 0x56
            ):
                self._enter_phase("confirm_character")
                return self._run(PRESS_A, "confirm character")
            return self._run(IDLE, "wait character confirm")

        # Three prompts with no distinguishing RAM signature: press, then wait.
        for phase, btn, wait, nxt in (
            ("confirm_character", PRESS_A, 120, "decline_rename"),
            ("decline_rename", PRESS_B, 68, "confirm_ready"),
            ("confirm_ready", PRESS_A, 68, "intro_cutscene"),
        ):
            if self._phase == phase:
                if self._phase_frames <= 8:
                    return self._run(btn, phase)
                if self._phase_frames >= wait:
                    self._enter_phase(nxt)
                return self._run(IDLE, f"after {phase}")

        return self._beat(PRESS_A, "advance intro cutscene", period=14)


class CutsceneBuildingVisitTask(PulseTask):
    """Walk to a building, play its story scene (duels, prompts), return to town.

    ``refuse_phrases`` marks Yes/No prompts to answer No. ``end_phrases`` is for
    an ending, which never returns to town: seeing one in the dialogue succeeds.
    """

    HOLD = 6

    def __init__(
        self,
        building: str,
        *,
        max_cutscene_frames: int = 12000,
        handle_duel: bool = True,
        refuse_phrases: tuple[str, ...] = (),
        end_phrases: tuple[str, ...] = (),
        name: str | None = None,
    ) -> None:
        self.building = building
        self.max_cutscene_frames = max_cutscene_frames
        self.max_frames = max_cutscene_frames + 6000
        self.handle_duel = handle_duel
        self.refuse_phrases = tuple(p.lower() for p in refuse_phrases)
        self.end_phrases = tuple(p.lower() for p in end_phrases)
        self.name = name or f"story_visit_{building}"

    def can_start(self, world: WorldState) -> bool:
        return is_controllable_town(read_state(world.ram))

    def reset(self, world: WorldState) -> None:
        self._reset_base("walk")
        self._walk = TilemapWalkTask(building=self.building, name=f"walk_{self.building}")
        self._walk.reset(world)
        self._exit = ExitBuildingWalkTask()
        self._duel = DuelDriver()
        self._indoor_stable = 0
        self._town_stable = 0

    def _enter_cutscene(self, *, phase_frames: int = 0) -> None:
        self._enter_phase("cutscene")
        self._phase_frames = phase_frames
        self._indoor_stable = 0
        self._town_stable = 0

    def step(self, world: WorldState) -> TaskResult:
        state = read_state(world.ram)
        screen = detect_screen(state)
        early = self._begin_step()
        if early is not None:
            return early

        if self._phase == "walk":
            res = self._walk.step(world)
            if res.status == TaskStatus.SUCCESS:
                self._enter_phase("enter_door")
                return self._run(PRESS_UP, "enter")
            return res

        if self._phase == "enter_door":
            if self._phase_frames <= 24:
                return self._run(PRESS_UP, "step UP")
            self._enter_cutscene()
            return self._run(IDLE, "fade in")

        if self._phase == "cutscene":
            return self._step_cutscene(world, state, screen)

        # Leaving can itself trigger a scene (Ch2 Bar rumor): go back to playing it.
        if screen in (Screen.DIALOGUE, Screen.DUEL):
            self._enter_cutscene(phase_frames=221)
            return self._run(PRESS_A, "exit-triggered cutscene")
        return self._exit.step(world)

    def _step_cutscene(self, world: WorldState, state: UwnhState, screen: Screen) -> TaskResult:
        if self._phase_frames > self.max_cutscene_frames:
            return self._fail(f"cutscene timeout screen={screen}")
        dialog = read_dialog_text(world.ram).lower() if self.refuse_phrases or self.end_phrases else ""
        if self.end_phrases:
            ending_buf = f"{dialog} {read_cutscene_text(world.ram).lower()}"
            if any(p in ending_buf for p in self.end_phrases):
                return self._ok("ending reached")
        if self._phase_frames > 220 and is_controllable_town(state):
            self._town_stable += 1
            if self._town_stable >= 8:
                return self._fail("back in town: no ending") if self.end_phrases else self._ok("returned to town")
            return self._run(IDLE, "verify town")
        self._town_stable = 0

        if self.handle_duel:
            move = self._duel.next_press(world.ram, screen)
            if move is not None:
                btn, settle, reason = move
                return self._pulse(btn, reason, settle=settle)

        if any(p in dialog for p in self.refuse_phrases):
            if state.menu_indicator in (0x0D, 0x0F):
                return self._pulse(PRESS_B, "refuse story Yes/No prompt", settle=28)
            if state.menu_indicator not in (0x09, 0x0B):
                return self._run(IDLE, "wait Yes/No prompt")

        if self._phase_frames > 220 and screen == Screen.INDOOR_WALK:
            self._indoor_stable += 1
            if self._indoor_stable >= 16:
                self._exit.reset(world)
                self._enter_phase("exit")
                return self._run(PRESS_DOWN, "exit indoor")
            return self._run(IDLE, "check indoor stable")
        self._indoor_stable = 0
        if screen in FACILITY_MENU_SCREENS:
            return self._beat(PRESS_B, f"close {screen}", period=18)
        return self._beat(PRESS_A, "advance cutscene", period=14)


class WaitForDaytimeTask(PulseTask):
    """Advance the clock into ``[min_hour, max_hour]`` for daytime-only buildings.

    Rests at the Inn; if a story lockout refuses the Inn (Lisbon during the Ch2
    trial), burns the clock with bar visits instead.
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

    def _ready(self, state: UwnhState) -> bool:
        hr = state.time_hour
        return hr is not None and self.min_hour <= hr <= self.max_hour and is_controllable_town(state)

    def can_start(self, world: WorldState) -> bool:
        return is_controllable_town(read_state(world.ram))

    def reset(self, world: WorldState) -> None:
        self._cycles = 0
        self._sub = InnRestTask(target_hour=self.target_hour)
        self._sub.reset(world)

    def step(self, world: WorldState) -> TaskResult:
        state = read_state(world.ram)
        if self._ready(state):
            return self._ok(f"daytime ({state.time_hour:02d}:{state.time_minute or 0:02d})")
        res = self._sub.step(world)
        if res.status == TaskStatus.RUNNING:
            return res
        self._cycles += 1
        if self._cycles > self.max_cycles:
            return self._fail(f"clock did not reach {self.min_hour}..{self.max_hour}")
        if self._cycles == 1:
            # First Inn visit may have played a one-shot story cutscene; retry Inn rest once.
            self._sub = InnRestTask(target_hour=self.target_hour)
        else:
            bldg = "harbor" if (state.time_hour or 0) < 10 else "bar"
            self._sub = CutsceneBuildingVisitTask(bldg, max_cutscene_frames=2000, name=f"{self.name}_{bldg}_{self._cycles}")
        self._sub.reset(world)
        return self._run(IDLE, f"advance clock cycle {self._cycles}")


class RestDaysTask(PulseTask):
    """Rest at this port's Inn until ``days`` have passed."""

    def __init__(self, *, days: int = 31, target_hour: int = 10, name: str | None = None) -> None:
        self.days = days
        self.target_hour = target_hour
        self.name = name or f"rest_days({days})"

    @staticmethod
    def _day_ord(state: UwnhState) -> int:
        year = max(1, state.year or 1522)
        month = min(12, max(1, state.month or 1))
        day = max(1, state.day or 1)
        try:
            return date(year, month, day).toordinal()
        except ValueError:
            return ((year * 12) + month) * 31 + day

    def can_start(self, world: WorldState) -> bool:
        return is_controllable_town(read_state(world.ram))

    def _begin_rest(self, world: WorldState, state: UwnhState) -> None:
        # Resting "until now" is a no-op, so aim one hour later when already there.
        late = int(state.time_hour == self.target_hour)
        self._sub = InnRestTask(target_hour=(self.target_hour + late) % 24)
        self._sub.reset(world)

    def reset(self, world: WorldState) -> None:
        state = read_state(world.ram)
        self._start_ord = self._day_ord(state)
        self._begin_rest(world, state)

    def step(self, world: WorldState) -> TaskResult:
        state = read_state(world.ram)
        if self._day_ord(state) - self._start_ord >= self.days and is_controllable_town(state):
            return self._ok(f"waited {self.days}d ({state.year}-{state.month:02d}-{state.day:02d})")
        res = self._sub.step(world)
        if res.status != TaskStatus.SUCCESS:
            return res
        self._begin_rest(world, state)
        return self._run(IDLE, "next rest")
