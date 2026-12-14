"""Multi-day day-plan orchestrator."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from typing import Optional, Sequence, Tuple

import numpy as np

from retro_harness import ActionResult, Task, TaskResult, TaskStatus, WorldState
from harvest.core.recovery import LATE_WORK_PHASES, DayFloor
from harvest.core.scene import (
    SceneGuard,
    classify_scene_from_ram,
    in_sleep_transition,
    morning_scene_ready,
    scene_indicates_ending,
    unowned_scene_press,
)
from harvest.core.shipping_credit import SHIPPING_SCENE_HOUR
from harvest.core.task_progress import ProgressSnapshot, task_progress_snapshot
from harvest.core.tile_catalog import ADDR_TILEMAP
from harvest.planner.day_plan_decision import (
    DayPlanAdvisor,
    DayPlanDecision,
    auto_day_plan_decision,
)
from harvest.planner.campaign_composer import (
    apply_block_order,
    arbitration_journal,
    day_intents_for_morning,
    morning_index,
)
from harvest.planner import run_strategy
from harvest.planner.day_plan_phases import DayPlannerPolicy
from harvest.planner.day_plan_status import (
    TASKS_DIR,
    is_farm_tilemap,
    is_house_tilemap,
    read_world_date,
    read_world_day_time,
    read_world_year,
    read_world_ymd,
)
from harvest.planner.day_plan_tasks import (
    FarmShippingWaitTask,
    GoToSleepTask,
    ReturnHomeTask,
)
from harvest.planner.tasks.festival_escape import (
    FESTIVAL_MAPS, FestivalEscapeTask, StarNightSceneTask, day_plan_owns_festival, star_night_menu_press,
    star_night_scene_map,
)
from harvest.tasks.nav import make_action
from harvest.tasks.primitives import dismiss_dialogue_result
from harvest.tools.pr999_report import day_end_economy, journal_census

@dataclass
class MultiDayPlannerTask(Task):
    """Run day plans repeatedly, sleeping between days until a target date."""

    name: str = "multi_day_planner"
    seed_type: str = "potato"
    crop_rotation: Optional[dict[int, str]] = None
    tasks_dir: str = TASKS_DIR
    until_season: int = 0
    until_day: int = 30
    # Year is 0-based; the target date is exclusive.
    until_year: int = 0
    target_days: Optional[int] = None
    max_days: int = 40
    morning_settle_frames: int = 10
    policy: DayPlannerPolicy = field(default_factory=DayPlannerPolicy)
    plan_advisor: Optional[DayPlanAdvisor] = None
    perfect_rancher: bool = False
    _pending_intents: dict[str, dict] = field(default_factory=dict, init=False)
    _completed_intents: set[str] = field(default_factory=set, init=False)
    _day_intents: list[dict] = field(default_factory=list, init=False)
    _captured_intents: set[tuple] = field(default_factory=set, init=False)

    _phase: str = field(default="plan_day", init=False)
    _current_task: Optional[Task] = field(default=None, init=False)
    _days_completed: int = field(default=0, init=False)
    _step_count: int = field(default=0, init=False)
    _settle_count: int = field(default=0, init=False)
    _settle_started_at: int = field(default=0, init=False)
    _active_day: Tuple[int, int] = field(default=(0, 0), init=False)
    _last_day_decision: Optional[DayPlanDecision] = field(default=None, init=False)
    _last_day_phase_results: list[dict[str, object]] = field(default_factory=list, init=False)
    _last_day_deferred: list[dict[str, object]] = field(default_factory=list, init=False)
    _day_failures: list[dict[str, object]] = field(default_factory=list, init=False)
    _day_journal: list[dict[str, object]] = field(default_factory=list, init=False)
    _return_home_retries: int = field(default=0, init=False)
    _was_storm_yesterday: bool = field(default=False, init=False)
    _festival_escape: Optional[Task] = field(default=None, init=False)
    _star_night: dict = field(default_factory=dict, init=False)
    # Phase and task the festival map interrupted. Restored when it lets go.
    _festival_resume: Optional[Tuple[str, Optional[Task]]] = field(default=None, init=False)
    _festival_started_at: int = field(default=0, init=False)
    _cow_route_failures: int = field(default=0, init=False)
    _cow_failure_season: int = field(default=-1, init=False)
    # Rebuild navigation before abandoning a stranded return-home.
    max_return_home_retries: int = 3
    # The ROM caps at 18:00; the floor rescues stalls and finished days sleep.
    sleep_when_done: bool = field(
        default_factory=lambda: os.environ.get("HARVEST_SLEEP_WHEN_DONE", "1") != "0"
    )
    floor: DayFloor = field(default_factory=DayFloor.from_env)
    scene_guard: SceneGuard = field(default_factory=SceneGuard)
    _child_pressed: bool = field(default=False, init=False)
    _day_bad: bool = field(default=False, init=False)
    _floor_abandoned: bool = field(default=False, init=False)
    _dog_released_today: bool = field(default=False, init=False)
    _feed_checked: bool = field(default=False, init=False)
    _floor_reason: str = field(default="", init=False)
    _eod_economy: dict | None = field(default=None, init=False)
    _max_days_warned: bool = field(default=False, init=False)
    _evening_cleared_today: bool = field(default=False, init=False)

    def reset(self, world: WorldState) -> None:
        self._phase = "plan_day"
        self._current_task = None
        self._days_completed = 0
        self._step_count = 0
        self._settle_count = 0
        self._settle_started_at = 0
        self._active_day = read_world_date(world.ram)
        self._plan_year = read_world_year(world.ram)
        self._evening_cleared_today = False
        self._last_day_decision = None
        self._last_day_phase_results.clear()
        self._last_day_deferred.clear()
        self._pending_intents.clear()
        self._completed_intents.clear()
        self._day_intents.clear()
        self._captured_intents.clear()
        self._day_failures.clear()
        self._day_journal.clear()
        self._was_storm_yesterday = False
        self._day_bad = False
        self._floor_abandoned = False
        self._dog_released_today = False
        self._festival_escape = None
        self._festival_resume = None

    def can_start(self, world: WorldState) -> bool:
        return True

    @property
    def phase_text(self) -> str:
        return self._phase.upper()

    @property
    def progress_text(self) -> str:
        season, day = self._active_day
        target = self.target_days if self.target_days is not None else self.max_days
        return f"date={season}:{day} completed={self._days_completed}/{target}"

    @property
    def last_day_decision(self) -> Optional[DayPlanDecision]: return self._last_day_decision
    @property
    def day_failures(self) -> tuple[dict[str, object], ...]: return tuple(dict(item) for item in self._day_failures)
    @property
    def day_journal(self) -> tuple[dict[str, object], ...]: return tuple(dict(item) for item in self._day_journal)
    @property
    def floor_report(self) -> dict[str, object]:
        return {"consecutive_bad_days": self.floor.bad_days, "total_bad_days": self.floor.total_bad_days, "scene_guard": [dict(row) for row in self.scene_guard.log]}
    @property
    def current_task(self) -> Optional[Task]: return self._current_task
    @property
    def step_count(self) -> int: return self._step_count

    def progress_snapshot(self) -> ProgressSnapshot:
        child = self.current_task
        child_snap = task_progress_snapshot(child) if child is not None else None
        return ProgressSnapshot(
            task_name=self.__class__.__name__,
            phase_text=self.phase_text,
            step_count=self.step_count,
            details=(("days_completed", self._days_completed),),
            child=child_snap,
        )

    def _target_reached(self, ram: np.ndarray) -> bool:
        if self.target_days is not None:
            return self._days_completed >= self.target_days
        return read_world_ymd(ram) > (self.until_year, self.until_season, self.until_day)

    def _build_day_task(self, world: WorldState):
        from harvest.planner.day_phase_types import day_planner_policy_for_season
        from harvest.planner.day_plan_orchestrator import DayPlanTask
        from harvest.planner.day_plan_status import resolve_seed_type_from_ram

        season, day = read_world_date(world.ram)
        from harvest.planner.world_probe import WorldProbe

        year = WorldProbe.from_inputs(ram=world.ram).year()
        day_policy = day_planner_policy_for_season(
            season,
            replace(self.policy, include_end_day=False),
            year=year,
        )
        cow_key = int(year) * 4 + int(season)
        if self._cow_failure_season not in (-1, cow_key):
            self._cow_failure_season, self._cow_route_failures = cow_key, 0
        if self._cow_route_failures >= COW_ROUTE_MAX_FAILURES:
            day_policy = replace(day_policy, include_animal_purchases=False)
        if not COW_PURCHASE_ENABLED and day_policy.include_cows:
            from harvest.planner.day_plan_status import ram_has_cows

            # Owned cows still get chores; the unproven purchase route stays off.
            if not ram_has_cows(world.ram):
                day_policy = replace(day_policy, include_cows=False)
        from harvest.planner.day_phase_calendar import default_crop_for_season
        target_seed = (self.crop_rotation or {}).get(season) or (
            self.seed_type if season == 0 else default_crop_for_season(season) or self.seed_type)
        resolved_seed = resolve_seed_type_from_ram(world.ram) or target_seed
        # The calendar default wins over the shipped-room pick unless the strategy balances crops
        # (without this, Summer was corn every year and tomatoes never reached the bin).
        if target_seed and resolved_seed != target_seed and not run_strategy.active().balance_crops:
            from harvest.planner.crop_planner import resolve_seed_type_for_date
            if resolve_seed_type_for_date(season, day, inventory={target_seed: 1}) == target_seed:
                resolved_seed = target_seed
        if run_strategy.active().balance_crops and season in (0, 1):
            # The plan's seed, the shop's bag and the ring planter must name one crop: s2 labelled
            # 42 Summer days "tomato" while the shop still sold corn, so those days planted nothing.
            from harvest.planner.crop_planner import resolve_seed_type_for_date
            picked = resolve_seed_type_from_ram(world.ram)
            if picked is not None:
                day_policy = replace(day_policy, **{"spring_crop" if season == 0 else "summer_crop": picked})
            elif picked is None and resolve_seed_type_for_date(season, day) is not None:
                # A crop could still mature but every one the shop sells is at its cap: sow nothing.
                day_policy = replace(day_policy, include_planting=False)

        probe = WorldProbe.from_inputs(ram=world.ram)
        is_storm = probe.is_storm()
        is_festival = probe.is_festival()
        festival_name = probe.festival_name()

        picked = day_intents_for_morning(int(year), int(season), int(day))
        if self.perfect_rancher:
            for intent in picked:
                if intent["id"] not in self._completed_intents:
                    self._pending_intents[str(intent["id"])] = dict(intent)
            picked = [{**row, "attempt_index": morning_index(year, season, day)}
                      for row in self._pending_intents.values()]
        self._day_intents = picked
        self._captured_intents.clear()

        decision = auto_day_plan_decision(
            ram=world.ram,
            policy=day_policy,
            advisor=self.plan_advisor,
            is_storm=is_storm,
            is_post_storm=self._was_storm_yesterday,
            is_festival=is_festival,
            festival_name=festival_name,
            milestone_intents=picked if self.perfect_rancher else (),
            intent_completed=tuple(self._completed_intents),
        )
        ordered = apply_block_order(decision.phases, storm=bool(is_storm)) if self.perfect_rancher else decision.phases
        if list(ordered) != list(decision.phases):
            decision = replace(decision, phases=tuple(ordered))
        self._last_day_decision = decision
        phase_names = ", ".join(phase.phase for phase in decision.phases) or "none"
        intent_ids = ",".join(str(item["id"]) for item in picked) or "none"
        block_ids = ",".join(
            row["block"] for row in arbitration_journal(decision.phases).get("blocks", ()) if row["phases"]
        ) or "none"
        deferred = "; ".join(f"{item.phase}:{item.reason}" for item in decision.deferred) or "none"
        print(f"[MULTI_DAY] Plan {season}:{day} seed={resolved_seed} "
              f"phases={phase_names} blocks={block_ids} intents={intent_ids} deferred={deferred}")
        return DayPlanTask(
            seed_type=resolved_seed,
            tasks_dir=self.tasks_dir,
            phase_sequence=list(decision.phases),
            policy=day_policy,
            arbitrate=self.perfect_rancher,
        )

    def _build_return_home_task(self) -> ReturnHomeTask:
        return ReturnHomeTask(tasks_dir=self.tasks_dir)

    def _build_sleep_task(self) -> GoToSleepTask:
        storm = bool(self._last_day_decision and self._last_day_decision.facts.is_storm)
        if storm or self._floor_abandoned or self.sleep_when_done or self._day_was_idle():
            return GoToSleepTask(tasks_dir=self.tasks_dir, earliest_sleep_hour=0)
        return GoToSleepTask(tasks_dir=self.tasks_dir)

    def _sync_festival_phase(self, world: WorldState) -> None:
        """Phase ``festival`` on a map the day plan did not script."""
        tilemap = int(world.ram[ADDR_TILEMAP]) if ADDR_TILEMAP < len(world.ram) else 0
        if day_plan_owns_festival(self._current_task):
            return
        star_scene = star_night_scene_map(world.ram)
        if tilemap not in FESTIVAL_MAPS and not star_scene:
            if self._phase == "festival":
                elapsed = self._step_count - self._festival_started_at
                self.floor._started_at += elapsed
                if self.floor._late_since is not None:
                    self.floor._late_since += elapsed
                self._resume_festival_day()
            self._festival_resume = None
            self._festival_escape = None
            return
        if self._phase != "festival":
            self._festival_started_at = self._step_count
            self._festival_resume = (self._phase, self._current_task)
            self._phase = "festival"
        if self._festival_escape is None:
            self._festival_escape = (StarNightSceneTask() if star_scene
                                     else FestivalEscapeTask(seed=int(self._active_day[1])))
            self._festival_escape.reset(world)
            print(f"[MULTI_DAY] Festival map 0x{tilemap:02X}: roaming until the ROM sends us home")
        self._current_task = self._festival_escape

    def _resume_festival_day(self) -> None:
        self._phase, self._current_task = self._festival_resume or ("plan_day", None)

    def _day_was_idle(self) -> bool:
        """Off-season day with no real work: bed at once instead of at 18:00.

        The bed takes A at 06:00 outside storms (measured: Winter D1, Spring
        D3, Summer D13 all advance in 650-1700 frames); the 18:00 wait only
        exists so the 5pm ShippingScene can pay goods already in the bin.
        """
        decision = self._last_day_decision
        if decision is None or decision.facts.is_storm:
            return False
        from harvest.planner.day_phase_calendar import SEASON_FALL, SEASON_WINTER

        season, _day = self._active_day
        if int(season) not in (SEASON_FALL, SEASON_WINTER):
            return False
        return not any(
            r.get("status") == "success" and r.get("phase") not in _MOVEMENT_PHASES
            for r in self._last_day_phase_results
        )

    def _continue_d2_clear(self, world: WorldState) -> TaskResult | None:
        """Keep --stop-after-d2-clear from idling after an unfinished day plan."""
        from harvest.planner.day_plan_orchestrator import DayPlanTask
        from harvest.planner.d2_work import observe_d2_farm

        current = self._current_task
        if isinstance(current, DayPlanTask):
            planned = current.phases
            if len(planned) == 1 and planned[0].phase == "D2_FARM_CLEAR":
                return None
        status = observe_d2_farm(world.ram, self._last_day_phase_results)
        if not status.farm_map_loaded or status.is_complete:
            return None
        self._activate("plan_day", self._build_d2_clear_task(), world)
        plan = self._current_task
        assert isinstance(plan, DayPlanTask)
        plan._phase_results.extend(dict(row) for row in self._last_day_phase_results)
        return plan.step(world)

    def _build_d2_clear_task(self):
        from harvest.planner.day_plan_orchestrator import DayPlanTask
        from harvest.planner.d2_work import d2_farm_clear_phase

        return DayPlanTask(
            tasks_dir=self.tasks_dir,
            phase_sequence=[d2_farm_clear_phase()],
            policy=self.policy,
        )

    def _build_farm_shipping_wait_task(self) -> FarmShippingWaitTask:
        return FarmShippingWaitTask(
            name="wait_farm_shipping",
            target_hour=SHIPPING_SCENE_HOUR,
            timeout=25000,
        )

    def _needs_farm_shipping_wait(self, world: WorldState) -> bool:
        """True when bin has goods and farm 5pm ShippingScene has not fired yet.

        Day09 path (rr-53g / rr-y8n): stay on farm through hour 17 so
        ShippingScene dialogue runs before return-home/sleep. Wallet credit is
        still NightReset ``AddMoney``; this wait is the farm-side window.
        """
        if self.sleep_when_done:
            return False
        try:
            from harvest.tasks.harvest_task import read_shipping_money

            shipping_money = int(read_shipping_money(world.ram))
        except Exception:
            shipping_money = 0
        if shipping_money <= 0:
            # Also honor journaled harvest ships if RAM already zeroed (edge).
            shipped = 0
            for row in self._last_day_phase_results:
                if str(row.get("phase")) == "HARVEST_ROUTE":
                    try:
                        shipped += int(row.get("shipped_count") or 0)
                    except Exception:
                        pass
            if shipped <= 0:
                return False
        _day, hour, _minute = read_world_day_time(world.ram)
        if hour >= SHIPPING_SCENE_HOUR:
            return False
        tilemap = int(world.ram[ADDR_TILEMAP]) if ADDR_TILEMAP < len(world.ram) else 0
        return is_farm_tilemap(tilemap)

    def _needs_evening_clear(self, world: WorldState) -> bool:
        if self._evening_cleared_today or not self.policy.include_end_day:
            return False
        from harvest.planner.day_phase_calendar import is_festival_day
        season, day = self._active_day
        year = read_world_year(world.ram)
        if is_festival_day(season, day, year) or season == 3:
            return False
        tilemap = int(world.ram[ADDR_TILEMAP]) if ADDR_TILEMAP < len(world.ram) else 0
        if not is_farm_tilemap(tilemap):
            return False
        from harvest.planner.d2_work import d2_defer_clear_enabled

        if d2_defer_clear_enabled():
            return bool(self._cover_phases(world))
        from harvest.planner.world_probe import WorldProbe
        probe = WorldProbe.from_inputs(ram=world.ram)
        has_debris = probe.has_farm_debris()
        first_days = season == 0 and day <= 5
        fall = season == 2
        spring_till = season == 0 and bool(getattr(self.policy, "include_spring_till", True))
        return bool(
            (has_debris and (self.policy.include_field_clear or self.policy.include_bush_clear))
            or (self.policy.include_bush_clear and (first_days or fall))
            or spring_till
            or self._cover_phases(world)
        )

    def _cover_phases(self, world: WorldState):
        from harvest.planner.field_cover import field_cover_phases   # tonight's whole-field errand; empty off the score family

        return field_cover_phases(world.ram) if self.policy.include_pasture else []

    def _build_evening_clear_task(self, world: WorldState):
        from harvest.planner.day_phase_stamina import evening_clear_phases
        from harvest.planner.day_plan_orchestrator import DayPlanTask
        from harvest.planner.world_probe import WorldProbe

        probe = WorldProbe.from_inputs(ram=world.ram)
        season, day = self._active_day
        phases = evening_clear_phases(
            has_debris=probe.has_farm_debris(),
            late_day=True,
            policy=self.policy,
            stamina=probe.stamina(),
            season=season,
            day=day,
        )
        phases = [*phases, *self._cover_phases(world)]   # last: the crops are done and the clock freezes at 18:xx
        self._evening_cleared_today = True
        return DayPlanTask(
            seed_type=self.seed_type,
            tasks_dir=self.tasks_dir,
            phase_sequence=phases,
            policy=replace(self.policy, include_end_day=False),
        )

    def _activate(self, phase: str, task: Task, world: WorldState) -> None:
        self._phase = phase
        self._current_task = task
        self._active_day = read_world_date(world.ram)
        print(f"[MULTI_DAY] Start {phase} date={self._active_day[0]}:{self._active_day[1]}")
        if phase == "plan_day":
            self._last_day_phase_results.clear()
            self._last_day_deferred.clear()
            self._plan_year = read_world_year(world.ram)
            self.floor.begin_day(self._step_count)
            self._floor_abandoned = False
            self._dog_released_today = False
            self._feed_checked = False
            self._evening_cleared_today = False
            self._floor_reason = ""
        self._eod_economy = day_end_economy(phase, self._eod_economy, world.ram)
        task.reset(world)

    def _record_day_failure(self, world: WorldState, status: TaskStatus | str, reason: str) -> None:
        season, day = read_world_date(world.ram)
        status_text = status.value if isinstance(status, TaskStatus) else str(status)
        row = {"season": int(season), "day": int(day), "phase": self._phase, "status": status_text, "reason": reason, "step": int(self._step_count)}
        self._day_failures.append(row)
        self._day_bad = True
        self.floor.note_bad()
        print(f"[MULTI_DAY] Failed day checkpoint date={season}:{day} phase={self._phase} status={status_text}: {reason}")

    def _force_return_home_after_failure(self, world: WorldState, status: TaskStatus | str, reason: str) -> TaskResult:
        self._record_day_failure(world, status, reason)
        self._phase, self._current_task, self._active_day = self._home_phase(world), None, read_world_date(world.ram)
        print(f"[MULTI_DAY] Forcing {self._phase} after failed day work")
        return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(make_action()))

    def force_end_day(self, world: WorldState, reason: str) -> bool:
        if self._target_reached(world.ram): return False
        if self._phase in {"sleep", "rescue", "return_home"} and not self.floor.next_rescue(): return False
        self._capture_day_plan_outcomes(world)
        self._record_day_failure(world, "watchdog", reason)
        self._floor_abandoned, self._phase, self._current_task = True, "return_home", None
        self._return_home_retries, self._active_day = 0, read_world_date(world.ram)
        print(f"[MULTI_DAY] Watchdog forced return_home: {reason}")
        return True

    def _abandon_day(self, world: WorldState, reason: str) -> TaskResult:
        self._capture_day_plan_outcomes(world)
        self._record_day_failure(world, "floor", reason)
        self._floor_abandoned, self._floor_reason, self._return_home_retries = True, reason, 0
        self._phase, self._current_task = self._home_phase(world), None
        print(f"[MULTI_DAY] Day floor: {reason}; abandoning phases, {self._phase}")
        return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(make_action()))

    def _home_phase(self, world: WorldState) -> str:
        """``return_home``, after one barn retry if a barn adult is still unfed."""
        from harvest.planner.tasks.home_recover import barn_feed_check_needed

        if self._feed_checked or not barn_feed_check_needed(world.ram):
            return "return_home"
        self._feed_checked = True
        return "feed_check"

    def _switch(self, phase: str) -> TaskResult:
        """Start ``phase`` on the next frame; this one idles."""
        self._phase = phase
        self._current_task = None
        return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(make_action()))

    def _feed_check_done(self, world: WorldState, status: str, reason: str) -> TaskResult:
        self._last_day_phase_results.append({
            "phase": "BARN_FEED_CHECK", "kind": "barn_feed_check", "status": status,
            "reason": reason, "step": int(self._step_count),
        })
        print(f"[MULTI_DAY] Barn feed check {status}: {reason}")
        return self._switch("return_home")

    def _rescue(self, world: WorldState, reason: str) -> TaskResult:
        """Return-home or sleep failed for good: shake loose and try again.

        Only a farmer that is still stuck after ``floor.max_rescues`` fresh
        attempts on one day is failed as wedged; nothing else ends the run.
        """
        self._record_day_failure(world, "rescue", reason)
        if not self.floor.next_rescue():
            return TaskResult(
                status=TaskStatus.FAILURE,
                reason=f"wedged after {self.floor.max_rescues} rescues: {reason}",
            )
        self._floor_abandoned = True
        self._phase = "rescue"
        self._current_task = None
        print(
            f"[MULTI_DAY] Rescue {self.floor.rescues}/{self.floor.max_rescues}: {reason}"
        )
        return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(make_action()))

    def _capture_day_plan_outcomes(self, interrupted_world: WorldState | None = None) -> None:
        """Snapshot DayPlanTask phase results before switching to return/sleep."""
        from harvest.planner.day_plan_orchestrator import DayPlanTask

        child = self._current_task
        if not isinstance(child, DayPlanTask):
            return
        if interrupted_world is not None and child._current_task is not None:
            spec = child._schedule.current_at(child._phase_index)
            child._record_phase_result(spec, "interrupted", "day floor/watchdog", interrupted_world)
        self._last_day_phase_results.extend(row for row in child.phase_results if row not in self._last_day_phase_results)
        for row in self._last_day_phase_results:
            key = (row.get("intent_id"), row.get("step"))
            if not key[0] or key in self._captured_intents:
                continue
            self._captured_intents.add(key)
            if row.get("intent_id") and row.get("status") == "success" and row.get("receipt", {}).get("verified"):
                ident = str(row["intent_id"])
                self._completed_intents.add(ident)
                self._pending_intents.pop(ident, None)
            elif row.get("status") in {"failure", "skipped", "blocked"}:
                pending = self._pending_intents.get(str(key[0]))
                if pending is not None:
                    pending["runtime_failures"] = int(pending.get("runtime_failures", 0)) + 1
        self._last_day_deferred = _merge_deferred_rows(self._last_day_deferred, [
            {
                "phase": item.phase,
                "reason": item.reason,
                "retry": item.retry,
            }
            for item in child.deferred_plans
        ])

    def _journal_day_complete(self, world: WorldState, *, sleep_reason: str) -> None:
        """Record phase outcomes for the day that just ended."""
        season, day = self._active_day
        end_season, end_day = read_world_date(world.ram)
        money, shipping_money = 0, 0
        try:
            from harvest.core.ram_catalog import read_ram_value
            from harvest.tasks.harvest_task import read_shipping_money
            money = int(read_ram_value(world.ram, "money"))
            shipping_money = int(read_shipping_money(world.ram))
        except Exception:
            pass
        self._capture_day_plan_outcomes()
        phase_results = list(self._last_day_phase_results)
        planned_deferred = [item.to_jsonable() for item in self._last_day_decision.deferred] if self._last_day_decision else []
        deferred = _merge_deferred_rows(planned_deferred, self._last_day_deferred)
        if any(str(row.get("phase")) in _COW_ROUTE_PHASES and not str(row.get("reason", "")).startswith("shop_closed") for row in self._last_day_deferred):
            cow_key = int(getattr(self, "_plan_year", 0)) * 4 + int(season)
            if self._cow_failure_season != cow_key:
                self._cow_failure_season, self._cow_route_failures = cow_key, 0
            self._cow_route_failures += 1
            print(f"[MULTI_DAY] Cow route failed ({self._cow_route_failures}/{COW_ROUTE_MAX_FAILURES} this season)")
        planned = [p.phase for p in self._last_day_decision.phases] if self._last_day_decision else []
        shipped_total, harvested_total, establish_planted = 0, 0, 0
        for pr in phase_results:
            if str(pr.get("phase")) == "HARVEST_ROUTE":
                try:
                    shipped_total += int(pr.get("shipped_count") or 0)
                    harvested_total += int(pr.get("harvested_count") or 0)
                except Exception:
                    pass
            if str(pr.get("phase")) == "CROP_ESTABLISH" and str(pr.get("status")) == "success":
                reason = str(pr.get("reason") or "")
                if "planted=" in reason:
                    try:
                        establish_planted += int(reason.split("planted=")[1].split()[0])
                    except Exception:
                        establish_planted += 1
        is_storm_day = bool(self._last_day_decision and self._last_day_decision.facts.is_storm)
        is_post_storm_day = bool(self._last_day_decision and self._last_day_decision.facts.is_post_storm)
        is_fest_day = bool(self._last_day_decision and self._last_day_decision.facts.is_festival)
        fest_name = self._last_day_decision.facts.festival_name if self._last_day_decision else None
        row = {
            "plan_season": int(season), "plan_day": int(day), "end_season": int(end_season), "end_day": int(end_day),
            "is_storm": is_storm_day, "is_post_storm": is_post_storm_day, "is_festival": is_fest_day, "festival_name": fest_name,
            "overnights_completed": int(self._days_completed + 1), "sleep_reason": sleep_reason,
            "money": money, "shipping_money": shipping_money, "shipped_count": shipped_total, "harvested_count": harvested_total,
            "establish_planted": establish_planted, "planned_phases": planned, "bad_day": bool(self._day_bad),
            "floor_reason": self._floor_reason, "rescues": int(self.floor.rescues), "consecutive_bad_days": int(self.floor.bad_days),
            "phase_results": phase_results, "deferred": deferred, "intent_source": "milestones.yaml",
            "intents": list(self._day_intents) or day_intents_for_morning(int(getattr(self, "_plan_year", 0)), int(season), int(day)),
            "perfect_rancher": self.perfect_rancher,
            "intent_outcomes": [item for item in phase_results if item.get("intent_id")],
            "pending_intents": list(self._pending_intents), "completed_intents": sorted(self._completed_intents),
            "step": int(self._step_count),
            "arbitration": arbitration_journal(() if self._last_day_decision is None else self._last_day_decision.phases, phase_results),
        }
        from harvest.core.ranch_master import morning_score_ledger

        row["score_ledger"] = morning_score_ledger(world.ram)
        census = journal_census(world.ram, eod=self._eod_economy)
        row.update(census)
        tiles = census["development_census"]
        print(
            f"[MULTI_DAY] Census counted={tiles['counted_tiles']} "
            f"gap_to_2950={tiles['gap_to_2950']} uncovered={tiles['uncovered_count']}"
        )
        print(f"[MULTI_DAY] {tiles['ledger_line']}")
        self._day_journal.append(row)
        self.floor.end_day(clean=not self._day_bad)
        self._day_bad = False
        self._was_storm_yesterday = is_storm_day
        succeeded = [r["phase"] for r in phase_results if r.get("status") == "success"]
        skipped = [r["phase"] for r in phase_results if r.get("status") == "skipped"]
        no_work = [r["phase"] for r in phase_results if r.get("status") == "no_work"]
        print(
            f"[MULTI_DAY] Day journal {season}:{day} -> {end_season}:{end_day} "
            f"ok={succeeded or ['(none)']} skipped={skipped or ['(none)']} "
            f"no_work={no_work or ['(none)']} money={money} "
            f"bad_days={self.floor.bad_days}"
        )

    def _finish_sleep(self, world: WorldState, reason: str = "day advanced") -> TaskResult:
        self._journal_day_complete(world, sleep_reason=reason)
        self._days_completed += 1
        season, day = read_world_date(world.ram)
        print(
            f"[MULTI_DAY] Completed sleep {self._days_completed}: "
            f"now date={season}:{day} ({reason})"
        )
        scene = classify_scene_from_ram(world.ram)
        if scene_indicates_ending(scene) or reason == "ending reached":
            return TaskResult(status=TaskStatus.SUCCESS, reason="ending reached")
        # Settle the final overnight before the caller reads the terminal RAM.
        self._phase = "settle_morning"
        self._current_task = None
        self._settle_count = 0
        self._settle_started_at = self._step_count
        self._active_day = read_world_date(world.ram)
        if self._target_reached(world.ram):
            print("[MULTI_DAY] Settling morning scene before target success")
        else:
            print("[MULTI_DAY] Settling morning scene before next day plan")
        return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(make_action()))

    def journal_ending_day(self, world: WorldState) -> bool:
        """Flush the last overnight after the runner's credits waiter settles."""
        if not scene_indicates_ending(classify_scene_from_ram(world.ram)):
            return False
        current = read_world_date(world.ram)
        if current == self._active_day or self._phase == "settle_morning":
            return False
        self._finish_sleep(world, "ending reached")
        self._active_day = current
        return True

    def _step_settle_morning(self, world: WorldState) -> TaskResult:
        scene = classify_scene_from_ram(world.ram)
        if scene_indicates_ending(scene):
            return TaskResult(status=TaskStatus.SUCCESS, reason="ending reached")
        _day, hour, _minute = read_world_day_time(world.ram)
        if morning_scene_ready(scene, hour):
            self._settle_count += 1
            if self._settle_count >= self.morning_settle_frames:
                self._active_day = read_world_date(world.ram)
                print(f"[MULTI_DAY] Morning settled: {scene.summary()}")
                if self._target_reached(world.ram):
                    return TaskResult(
                        status=TaskStatus.SUCCESS,
                        reason="target date reached",
                    )
                self._phase = "plan_day"
                self._current_task = None
                self._return_home_retries = 0
                return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(make_action()))
            return TaskResult(
                status=TaskStatus.RUNNING,
                action=ActionResult(make_action()),
                reason=f"morning settle {self._settle_count}/{self.morning_settle_frames}",
            )

        self._settle_count = 0
        if self._step_count - self._settle_started_at >= 3600:
            return self._rescue(world, f"morning settle timeout: {scene.summary()}")
        if scene.needs_input_dismiss:
            return dismiss_dialogue_result(
                self._step_count,
                buttons=("a", "b"),
                pulse_every=1,
                reason=f"morning {scene.mode.value}",
            )
        return TaskResult(
            status=TaskStatus.RUNNING,
            action=ActionResult(make_action()),
            reason=f"waiting for morning: {scene.summary()}",
        )

    def _observe_running_side_effects(
        self,
        world: WorldState,
        result: TaskResult,
    ) -> TaskResult:
        """Catch overnight/ending transitions while a child task is still RUNNING."""
        scene = classify_scene_from_ram(world.ram)
        phases = getattr(self._current_task, "phases", ())
        index = getattr(self._current_task, "_phase_index", 0)
        if self._phase == "plan_day" and 0 <= index < len(phases) and phases[index].params.get("ends_day"):
            return result  # The event owns its date roll and final house transition.
        if scene_indicates_ending(scene):
            if self._phase == "sleep":
                return self._finish_sleep(world, "ending reached")
            return TaskResult(status=TaskStatus.SUCCESS, reason="ending reached")
        if self._phase in {"plan_day", "evening_clear", "wait_shipping", "return_home", "rescue"} and read_world_date(
            world.ram
        ) != self._active_day:
            if self._phase in {"plan_day", "evening_clear"}:
                self._capture_day_plan_outcomes()
            self._record_day_failure(
                world,
                "overnight",
                f"day advanced during {self._phase}: {result.reason or 'running'}",
            )
            return self._finish_sleep(world, f"advanced during {self._phase}")
        if (
            self._phase == "return_home"
            and in_sleep_transition(world.ram)
        ):
            self._phase = "sleep"
            self._current_task = None
            print("[MULTI_DAY] Return home entered sleep transition; switching to sleep")
            return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(make_action()))
        return result

    def _start_phase(self, world: WorldState) -> TaskResult:
        if self._phase == "plan_day" and self._target_reached(world.ram):
            return TaskResult(status=TaskStatus.SUCCESS, reason="target date reached")
        if self._days_completed >= self.max_days:
            if self.target_days is not None:
                return TaskResult(status=TaskStatus.FAILURE, reason="max_days reached")
            # A date target ends on the date; a day counter must not end a
            # 300-day run that is still moving.
            if not self._max_days_warned:
                self._max_days_warned = True
                print(f"[MULTI_DAY] max_days={self.max_days} passed; date target still governs")

        if self._phase == "plan_day":
            self._activate("plan_day", self._build_day_task(world), world)
        elif self._phase == "evening_clear":
            self._activate("evening_clear", self._build_evening_clear_task(world), world)
        elif self._phase == "rescue":
            if not self._dog_release_if_stuck(world):
                from harvest.planner.tasks.home_recover import RescueWalkTask

                self._activate("rescue", RescueWalkTask(attempt=self.floor.rescues), world)
        elif self._phase == "wait_shipping":
            self._activate(
                "wait_shipping", self._build_farm_shipping_wait_task(), world
            )
        elif self._phase == "return_home":
            self._activate("return_home", self._build_return_home_task(), world)
        elif self._phase == "feed_check":
            from harvest.planner.tasks.home_recover import BarnFeedCheckTask

            self._activate("feed_check", BarnFeedCheckTask(self.tasks_dir), world)
        elif self._phase == "sleep":
            if not self._dog_release_if_stuck(world):
                self._activate("sleep", self._build_sleep_task(), world)
        else:
            return TaskResult(status=TaskStatus.FAILURE, reason=f"unknown planner phase {self._phase}")
        return self._safe_step(world)

    def _dog_release_if_stuck(self, world: WorldState) -> bool:
        """Sleep and rescue both start from this predicate. Once per sleep."""
        from harvest.planner.tasks.home_recover import DogReleaseTask, dog_pickup_stuck

        if self._phase == "sleep" and self._dog_released_today:
            return False
        if not dog_pickup_stuck(world.ram):
            return False
        if self._phase == "sleep":
            self._dog_released_today = True
        print("[MULTI_DAY] Dog pickup flag (0x0800) stuck; releasing dog")
        self._activate("rescue", DogReleaseTask(), world)
        return True

    def _safe_step(self, world: WorldState) -> TaskResult:
        result = self._current_task.step(world)
        action = getattr(getattr(result, "action", None), "action", None)
        self._child_pressed = action is not None and bool(np.any(np.asarray(action)))
        return result

    def _handle_result(self, world: WorldState, result: TaskResult) -> TaskResult:
        if result.status == TaskStatus.RUNNING:
            return self._observe_running_side_effects(world, result)
        if result.status in (TaskStatus.FAILURE, TaskStatus.BLOCKED):
            reason = result.reason or "unknown"
            scene = classify_scene_from_ram(world.ram)
            if scene_indicates_ending(scene) or "ending" in reason:
                return TaskResult(status=TaskStatus.SUCCESS, reason="ending reached")
            if self._phase in {"plan_day", "evening_clear"}:
                self._capture_day_plan_outcomes()
                if any(p.phase == "D2_FARM_CLEAR" for p in getattr(self._current_task, "phases", ())):
                    return result  # Required clearing must fail visibly, never sleep past it.
                if not self.policy.include_end_day:
                    return TaskResult(status=result.status, reason=reason)
                return self._force_return_home_after_failure(world, result.status, reason)
            if self._phase == "feed_check":
                return self._feed_check_done(world, "failure", reason)
            if self._phase == "wait_shipping":
                # Optional window — go home even if 5pm wait fails.
                self._record_day_failure(world, result.status, f"wait_shipping: {reason}")
                print("[MULTI_DAY] Farm shipping wait failed; forcing return_home")
                return self._switch(self._home_phase(world))
            if self._phase == "rescue":
                self._return_home_retries = 0
                return self._switch("return_home")
            if self._phase == "sleep":
                return self._rescue(world, f"sleep failed: {reason}")
            if self._phase == "return_home":
                tilemap = int(world.ram[ADDR_TILEMAP]) if ADDR_TILEMAP < len(world.ram) else 0
                if read_world_date(world.ram) != self._active_day:
                    self._record_day_failure(world, result.status, f"return_home became overnight transition: {reason}")
                    return self._finish_sleep(world, "advanced during return_home")
                if in_sleep_transition(world.ram):
                    self._record_day_failure(world, result.status, f"return_home entered sleep transition: {reason}")
                    return self._switch("sleep")
                if is_house_tilemap(tilemap):
                    self._record_day_failure(world, result.status, f"return_home failed in house: {reason}")
                    return self._switch("sleep")
                if self._return_home_retries < self.max_return_home_retries:
                    self._return_home_retries += 1
                    print(f"[MULTI_DAY] return_home outdoor failure "
                          f"({self._return_home_retries}/{self.max_return_home_retries}); rebuilding: {reason}")
                    return self._switch("return_home")
                return self._rescue(world, f"return_home failed: {reason}")
            return TaskResult(status=result.status, reason=f"{self._phase} failed: {reason}")

        if self._phase == "plan_day":
            self._capture_day_plan_outcomes()
            if read_world_date(world.ram) != self._active_day:
                return self._finish_sleep(world, "day ended by completed event")
            if self._needs_farm_shipping_wait(world):
                self._phase = "wait_shipping"
                self._current_task = None
                print(
                    "[MULTI_DAY] Day work done with shipping bin goods; "
                    "staying on farm for 5pm ShippingScene (Day09 path)"
                )
            elif not self.policy.include_end_day:
                continued = self._continue_d2_clear(world)
                if continued is not None:
                    return continued
                return TaskResult(
                    status=TaskStatus.SUCCESS,
                    reason=result.reason or "day work complete",
                )
            elif self._needs_evening_clear(world):
                self._phase = "evening_clear"
                self._current_task = None
            else:
                self._phase = self._home_phase(world)
                self._current_task = None
            return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(make_action()))
        if self._phase == "evening_clear":
            self._capture_day_plan_outcomes()
            self._phase = self._home_phase(world)
            self._current_task = None
            return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(make_action()))
        if self._phase == "feed_check":
            return self._feed_check_done(world, "success", result.reason or "fed")
        if self._phase == "wait_shipping":
            # Journal as a synthetic phase result for Gate A evidence.
            self._last_day_phase_results.append(
                {
                    "phase": "WAIT_FARM_SHIPPING",
                    "kind": "farm_shipping_wait",
                    "status": "success",
                    "reason": result.reason or "SUCCESS",
                    "step": int(self._step_count),
                }
            )
            print(f"[MULTI_DAY] Farm shipping wait done: {result.reason or 'success'}")
            if not self.policy.include_end_day:
                return TaskResult(
                    status=TaskStatus.SUCCESS,
                    reason=result.reason or "shipping wait done",
                )
            if self._needs_evening_clear(world):
                self._phase = "evening_clear"
                self._current_task = None
            else:
                self._phase = self._home_phase(world)
                self._current_task = None
            return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(make_action()))
        if self._phase == "rescue":
            self._phase = "return_home"
            self._current_task = None
            self._return_home_retries = 0
            return TaskResult(status=TaskStatus.RUNNING, action=ActionResult(make_action()))
        if self._phase == "return_home":
            return self._switch("sleep")
        if self._phase == "sleep":
            reason = result.reason or "day advanced"
            return self._finish_sleep(world, reason)

        return TaskResult(status=TaskStatus.FAILURE, reason=f"unknown planner phase {self._phase}")

    def step(self, world: WorldState) -> TaskResult:
        result = self._step_inner(world)
        from harvest.core.scene import peddler_decline_action

        declined = peddler_decline_action(world.ram, self._step_count)
        if declined is not None:
            return TaskResult(
                status=TaskStatus.RUNNING,
                action=ActionResult(declined),
                reason="decline the peddler's 20,000G seed",
            )
        action = getattr(getattr(result, "action", None), "action", None)
        if action is None or getattr(self._current_task, "allows_dog_a", False):
            return result
        from harvest.planner.tasks.home_recover import sanitize_action

        fixed = sanitize_action(action, world.ram)
        if fixed is not action:
            result = replace(result, action=ActionResult(fixed))
        return result

    def _step_inner(self, world: WorldState) -> TaskResult:
        self._step_count += 1
        # Star Night's 06:00 menu, before the morning settle and the scene guard press A on it (index 0).
        star = star_night_menu_press(world.ram, self._star_night, self._step_count)
        if star is not None:
            return star
        self._sync_festival_phase(world)
        if self._phase == "festival":
            result = self._safe_step(world)
            if result.status == TaskStatus.RUNNING:
                return result
            # Failed escape: this frame continues the interrupted day.
            self._resume_festival_day()
        if self._phase == "settle_morning":
            return self._step_settle_morning(world)
        if self._phase != "sleep" and not day_plan_owns_festival(self._current_task):
            choice = unowned_scene_press(
                world.ram, self.scene_guard, self._step_count, self._child_pressed
            )
            if choice is not None:
                buttons, reason = choice
                return dismiss_dialogue_result(
                    self._step_count, buttons=buttons, pulse_every=2, reason=reason
                )
        required_clear = any(p.phase == "D2_FARM_CLEAR" for p in getattr(self._current_task, "phases", ()))
        if self._current_task is not None and self.policy.include_end_day and self._phase in {"plan_day", "wait_shipping"} and not day_plan_owns_festival(self._current_task) and not required_clear:
            _day, hour, _minute = read_world_day_time(world.ram)
            floor_reason = self.floor.check(self._step_count, hour, allow_late_work=getattr(self._current_task, "phase_text", "") in LATE_WORK_PHASES)
            if floor_reason is not None:
                return self._abandon_day(world, floor_reason)
        if self._current_task is None:
            return self._handle_result(world, self._start_phase(world))
        result = self._safe_step(world)
        return self._handle_result(world, result)


# Failures are per year-season (year*4+season). Four misses, then chores only.
COW_ROUTE_MAX_FAILURES = 4
COW_PURCHASE_ENABLED = True
_COW_ROUTE_PHASES = frozenset({"NAV_TO_ANIMAL_SHOP", "BUY_COW_VENDOR"})
# Phases that only move or equip the farmer; a day of just these did no work.
_MOVEMENT_PHASES = frozenset(
    {"EXIT_TO_FARM", "EXIT_HOUSE", "ENSURE_WATERING_CAN", "NAV_CROP", "DYNAMIC_OUTDOOR_PLAN"}
)


def _merge_deferred_rows(
    planned: Sequence[dict[str, object]],
    runtime: Sequence[dict[str, object]],
) -> list[dict[str, object]]:
    """Keep the richer planning row for a duplicate runtime deferral."""
    merged: list[dict[str, object]] = []
    seen: set[tuple[str, str, str]] = set()
    for row in (*planned, *runtime):
        clean = dict(row)
        key = (str(clean.get("phase", "")), str(clean.get("reason", "")),
               str(clean.get("retry", "tomorrow")))
        if key in seen:
            continue
        seen.add(key)
        merged.append(clean)
    return merged
