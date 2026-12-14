#!/usr/bin/env python3
"""Autoplay command handlers."""

from __future__ import annotations

import argparse

import numpy as np

from .cli_utils import ensure_root_on_path, missing_state_message, apply_requested_cheats
from .rom_manager import GAME_ID, PROJECT_DIR, DEFAULT_STATE, _state_path


def cmd_autoplay(args: argparse.Namespace) -> int:
    ensure_root_on_path()
    from retro_harness.env import make_env
    from retro_harness.protocol import TaskStatus, WorldState
    from retro_harness.play_session import PlaySession

    from .map_config import PORT_BY_INDEX, nearest_port
    from .sea_navigation import WorldMapRouteTask, build_autoplay_task
    from .uwnh_state import read_state

    if args.state != "NONE" and not _state_path(args.state).exists():
        raise SystemExit(missing_state_message(args.state))

    env = make_env(
        game=GAME_ID,
        state=args.state,
        game_dir=PROJECT_DIR,
        render_mode="rgb_array",
    )
    applied = apply_requested_cheats(env, args.cheat)
    env.reset()
    start_state = read_state(env.get_ram())
    try:
        if args.visit:
            from .mission_planner import build_autoplay_plan, PortStep
            steps = [PortStep.visit(b.strip()) for b in args.visit.split(",") if b.strip()]
            task = build_autoplay_plan(
                start_state,
                port_visit_steps=steps,
                target_port_ref=args.target_port,
                dock_on_arrival=args.dock,
            )
        else:
            task = build_autoplay_task(
                start_state,
                target_port_ref=args.target_port,
                dock_on_arrival=args.dock,
            )
    except ValueError as exc:
        env.close()
        raise SystemExit(str(exc))

    class AutoplayRunner:
        def __init__(self, autoplay_task) -> None:
            self.task = autoplay_task
            self._frame = 0
            self._initialized = False
            self.finished = False
            self.failed = False
            self.final_reason: str | None = None

        def __call__(self, obs, info):
            world = WorldState(
                frame=self._frame,
                ram=info.get("ram", env.get_ram()),
                info=info,
                obs=obs,
                meta={},
            )
            if not self._initialized:
                self.task.reset(world)
                self._initialized = True

            result = self.task.step(world)
            self._frame += 1
            if result.status in (TaskStatus.SUCCESS, TaskStatus.FAILURE):
                self.finished = True
                self.failed = result.status == TaskStatus.FAILURE
                self.final_reason = result.reason
                return None
            if result.action is None:
                return np.zeros(env.action_space.shape[0], dtype=np.int8)
            return np.asarray(result.action.action, dtype=np.int8)

        def mission_status(self):
            current = getattr(self.task, "current_task", None) or self.task
            phase = getattr(current, "name", current.__class__.__name__)
            objective = f"frame={self._frame}"
            if hasattr(self.task, "current_task_index"):
                objective = f"task={self.task.current_task_index} frame={self._frame}"
            from retro_harness.mission_control import MissionSnapshot

            return MissionSnapshot(
                mission_id=getattr(self.task, "name", "autoplay"),
                phase=phase,
                objective=objective,
            )

        def on_human_takeover(self) -> None:
            return None

        def on_autopilot_resume(self) -> None:
            return None

    runner = AutoplayRunner(task)
    session = PlaySession(
        env,
        game_dir=str(PROJECT_DIR),
        game=GAME_ID,
        scale=args.scale,
        title=f"{GAME_ID}: autoplay",
        bot=runner,
        headless=args.headless,
    )
    if args.headless:
        session._turbo = True

    def active_route_task() -> WorldMapRouteTask | None:
        current = getattr(task, "current_task", None)
        if isinstance(current, WorldMapRouteTask):
            return current
        if isinstance(task, WorldMapRouteTask):
            return task
        return None

    def on_hud(_info: dict) -> list[str]:
        state = read_state(env.get_ram())
        lines = [
            f"Autoplay start: {args.state}",
            (
                f"Target: {args.target_port}"
                if args.target_port
                else "Target: cast off / reach free sailing"
            ),
            "Hot-swap: ` keyboard | controller L+R+SELECT",
        ]

        if state.port_rom_index is not None:
            if state.port_rom_index == 255:
                lines.append("Current port: At Sea")
            elif state.port_rom_index in PORT_BY_INDEX:
                lines.append(
                    f"Current port: {PORT_BY_INDEX[state.port_rom_index][0]} "
                    f"({state.port_rom_index})"
                )
            else:
                lines.append(f"Current port: ? ({state.port_rom_index})")

        if state.world_x is not None and state.world_y is not None:
            nearby = nearest_port(state.world_x, state.world_y, limit=1)
            nearest_name = nearby[0][1] if nearby else "?"
            lines.append(f"Pos: ({state.world_x},{state.world_y}) near {nearest_name}")

        if state.supplies_food is not None and state.supplies_water is not None:
            lines.append(
                f"Supplies: food={state.supplies_food // 10} "
                f"water={state.supplies_water // 10}"
            )

        route_task = active_route_task()
        if route_task is not None and getattr(route_task, "_plan", None) is not None:
            plan = route_task._plan
            lines.append(
                f"Route: {plan.source_name} -> {plan.target_name} "
                f"segments={len(plan.segments)}"
            )

        if applied:
            lines.append(f"Cheats: {', '.join(preset.name for preset in applied)}")
        return lines

    def on_step(_obs, _reward, _done, _info) -> None:
        if runner.finished:
            if runner.final_reason:
                print(f"[AUTOPLAY] {runner.final_reason}")
            session.running = False

    session.on_step = on_step
    session.on_hud = on_hud
    session.run()
    return 0


def cmd_joao_run(args: argparse.Namespace) -> int:
    """Run Clean João Franco campaign automation from power-on NONE (or a named state)."""
    ensure_root_on_path()
    from retro_harness.env import make_env
    from retro_harness.protocol import TaskStatus, WorldState

    from .joao_campaign import (
        build_ch1_discovery_beats,
        build_joao_opening_beats,
        build_trade_loop_beats,
    )
    from .uwnh_screens import detect_screen
    from .uwnh_state import read_dialog_text, read_state

    if args.state != "NONE" and not _state_path(args.state).exists():
        raise SystemExit(missing_state_message(args.state))

    env = make_env(
        game=GAME_ID,
        state=args.state,
        game_dir=PROJECT_DIR,
        render_mode="rgb_array",
    )
    try:
        obs, info = env.reset()
        start_gold = read_state(env.get_ram()).gold or 0
        trade_spec = getattr(args, "trade_loop", None)
        if trade_spec:
            parts = [p.strip() for p in trade_spec.split(":")]
            if len(parts) != 4:
                raise SystemExit("--trade-loop must be PORT_A:GOOD_A:PORT_B:GOOD_B")
            beats = build_trade_loop_beats(
                parts[0],
                parts[1],
                parts[2],
                parts[3],
                cycles=max(1, int(getattr(args, "cycles", 1))),
                buy_quantity=getattr(args, "buy_qty", None),
            )
        elif bool(getattr(args, "ch1_discovery", False)):
            beats = build_ch1_discovery_beats(
                include_boot=(args.state == "NONE"),
                collect_tiara_and_remodel=True,
                equip_rapier=True,
                visit_mercator=bool(getattr(args, "visit_mercator", False)),
            )
        else:
            beats = build_joao_opening_beats(
                include_boot=(args.state == "NONE"),
                target_port=args.target_port,
                return_port=args.return_port,
                require_port_entry=True,
                collect_tiara_and_remodel=bool(getattr(args, "tiara_remodel", False)),
                equip_rapier=bool(getattr(args, "equip_rapier", False)),
            )
        frame = 0
        for idx, beat in enumerate(beats):
            start_f = frame
            world = WorldState(frame=frame, ram=env.get_ram(), info=info, obs=obs, meta={})
            beat.task.reset(world)
            status = TaskStatus.RUNNING
            reason = ""
            while status == TaskStatus.RUNNING:
                world = WorldState(frame=frame, ram=env.get_ram(), info=info, obs=obs, meta={})
                res = beat.task.step(world)
                status = res.status
                reason = res.reason or ""
                if status == TaskStatus.RUNNING:
                    act = res.action.action if res.action is not None else np.zeros(env.action_space.shape[0], dtype=np.int8)
                    obs, _rew, term, trunc, info = env.step(act)
                    frame += 1
                    if term or trunc:
                        status = TaskStatus.FAILURE
                        reason = "env terminated"
                        break
            st = read_state(env.get_ram())
            print(
                f"[{idx:02d}] {beat.id:24s} -> {status.name:7s} "
                f"df={frame - start_f:5d} (total={frame:6d}) | "
                f"port={st.port_rom_index} scr={detect_screen(st)} gold={st.gold} "
                f"cargo={st.cargo_holds} food={st.supplies_food} water={st.supplies_water} "
                f"pos=({st.town_x},{st.town_y}) sea=({st.world_x},{st.world_y}) "
                f"ch={st.story_chapter}.{st.story_stage} "
                f"date={st.year}-{st.month:02d}-{st.day:02d} {st.time_hour:02d}:{st.time_minute:02d}"
            )
            if status != TaskStatus.SUCCESS:
                print(f"  FAILED: {reason} | dialog={read_dialog_text(env.get_ram())!r}")
                return 1
        end_gold = read_state(env.get_ram()).gold or 0
        if trade_spec:
            print(f"TRADE LOOP COMPLETE: gold {start_gold} -> {end_gold} ({end_gold - start_gold:+d}g) in {frame} frames")
        return 0
    finally:
        env.close()
