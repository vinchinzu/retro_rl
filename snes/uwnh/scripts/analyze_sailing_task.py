#!/usr/bin/env python3
"""Replay a sailing task, capture drift, and compare against adaptive routing."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np


PROJECT_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = PROJECT_DIR.parent
for path in (ROOT_DIR, PROJECT_DIR):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from uwnh.map_config import PORT_BY_INDEX, PORT_BY_NAME
from retro_harness.controls import action_from_snes_button_names
from retro_harness.env import make_env
from retro_harness.protocol import WorldState
from uwnh.sea_navigation import (
    DEFAULT_ROUTE_TIMEOUT,
    PortRoutePlan,
    WorldMapRouteTask,
    choose_heading_for_target,
    estimate_environment_bias,
    has_at_sea_transition_signature,
    has_free_sailing_signature,
    heading_from_button_names,
    plan_route_from_path,
)
from uwnh.sea_nav_utils import _wrap_dx
from uwnh.task_routes import load_recorded_task
from uwnh.uwnh_bot import GAME_ID
from uwnh.uwnh_screens import detect_screen
from uwnh.uwnh_state import read_state


def _heading_from_delta(previous_xy: tuple[int, int], current_xy: tuple[int, int]) -> str | None:
    dx = _wrap_dx(previous_xy[0], current_xy[0])
    dy = current_xy[1] - previous_xy[1]
    sx = 0 if dx == 0 else (1 if dx > 0 else -1)
    sy = 0 if dy == 0 else (1 if dy > 0 else -1)
    if sx == 0 and sy == 0:
        return None
    lookup = {
        (0, -1): "N",
        (1, -1): "NE",
        (1, 0): "E",
        (1, 1): "SE",
        (0, 1): "S",
        (-1, 1): "SW",
        (-1, 0): "W",
        (-1, -1): "NW",
    }
    return lookup[(sx, sy)]


def _resolve_target_port(task, explicit_target: str | None) -> tuple[str, int, tuple[int, int]]:
    if explicit_target:
        port_ref = explicit_target.lower()
        if port_ref not in PORT_BY_NAME:
            raise SystemExit(f"Unknown target port: {explicit_target}")
        port_index, x, y = PORT_BY_NAME[port_ref]
        return explicit_target.title(), port_index, (x, y)

    final_snapshot = task.raw.get("final_snapshot", {})
    final_state = final_snapshot.get("state", {}) if isinstance(final_snapshot, dict) else {}
    port_index = final_state.get("port_rom_index")
    if isinstance(port_index, int) and port_index in PORT_BY_INDEX:
        name, x, y = PORT_BY_INDEX[port_index]
        return name, port_index, (x, y)

    raise SystemExit("Could not infer a target port; pass --target-port explicitly.")


def _load_saved_state_sha(task) -> tuple[bool | None, str | None]:
    if not task.final_state_name:
        return None, None
    state_path = PROJECT_DIR / "custom_integrations" / GAME_ID / f"{task.final_state_name}.state"
    if not state_path.exists():
        return None, None
    with gzip.open(state_path, "rb") as fh:
        state_bytes = fh.read()
    return True, hashlib.sha256(state_bytes).hexdigest()


def _run_route_from_state(
    env,
    state_bytes: bytes,
    target_port_name: str,
    *,
    route_plan: PortRoutePlan | None = None,
) -> dict[str, object]:
    env.em.set_state(state_bytes)
    route = WorldMapRouteTask(target_port_name, dock_on_arrival=True, route_plan=route_plan)
    world = WorldState(frame=0, ram=env.get_ram(), info={"ram": env.get_ram()})
    route.reset(world)

    for frame in range(DEFAULT_ROUTE_TIMEOUT):
        world = WorldState(frame=frame, ram=env.get_ram(), info={"ram": env.get_ram()})
        result = route.step(world)
        if result.status is not None and result.status.value in {"success", "failure"}:
            state = read_state(env.get_ram())
            return {
                "status": result.status.value,
                "frames": frame,
                "reason": result.reason,
                "start_reference": "free_sailing",
                "screen": detect_screen(state).value,
                "port_rom_index": state.port_rom_index,
                "world": [state.world_x, state.world_y],
            }

        action = (
            result.action.action
            if result.action is not None
            else np.zeros(env.action_space.shape[0], dtype=np.int8)
        )
        env.step(action.tolist())

    state = read_state(env.get_ram())
    return {
        "status": "failure",
        "frames": DEFAULT_ROUTE_TIMEOUT,
        "reason": f"Timed out after {DEFAULT_ROUTE_TIMEOUT} frames",
        "start_reference": "free_sailing",
        "screen": detect_screen(state).value,
        "port_rom_index": state.port_rom_index,
        "world": [state.world_x, state.world_y],
    }


def analyze_sailing_task(action_name: str, *, target_port: str | None, label: str | None) -> Path:
    task = load_recorded_task(action_name)
    target_port_name, target_port_index, target_xy = _resolve_target_port(task, target_port)
    saved_state_exists, saved_state_sha256 = _load_saved_state_sha(task)

    env = make_env(game=GAME_ID, state=task.from_state, game_dir=PROJECT_DIR, render_mode="rgb_array")
    try:
        env.reset()

        transition_frame: int | None = None
        free_sailing_frame: int | None = None
        arrival_frame: int | None = None
        transition_state_bytes: bytes | None = None
        free_sailing_state_bytes: bytes | None = None
        first_move_frame: int | None = None
        last_move_frame: int | None = None

        heading_frame_counts: Counter[str] = Counter()
        stationary_heading_frames: Counter[str] = Counter()
        movement_heading_counts: Counter[str] = Counter()
        sea_idle_frames = 0
        best_heading_matches = 0
        best_heading_mismatches = 0
        bias_events: list[dict[str, object]] = []
        observed_path: list[tuple[int, int]] = []
        current_bias: tuple[float, float] | None = None

        frame = 0
        replay_terminated = False
        for segment in task.inputs:
            action = action_from_snes_button_names(
                segment.button_names,
                action_size=env.action_space.shape[0],
            )
            commanded_heading = heading_from_button_names(segment.button_names)

            for _ in range(segment.frames):
                previous_state = read_state(env.get_ram())
                previous_xy = (
                    (previous_state.world_x, previous_state.world_y)
                    if previous_state.world_x is not None and previous_state.world_y is not None
                    else None
                )
                _obs, _reward, terminated, truncated, _info = env.step(action)
                frame += 1
                state = read_state(env.get_ram())

                if transition_frame is None and has_at_sea_transition_signature(state):
                    transition_frame = frame
                    transition_state_bytes = env.em.get_state()
                if free_sailing_frame is None and has_free_sailing_signature(state):
                    free_sailing_frame = frame
                    free_sailing_state_bytes = env.em.get_state()
                    if state.world_x is not None and state.world_y is not None:
                        observed_path.append((state.world_x, state.world_y))
                if arrival_frame is None and state.port_rom_index == target_port_index:
                    arrival_frame = frame

                if free_sailing_frame is not None and arrival_frame is None:
                    if commanded_heading is None:
                        sea_idle_frames += 1
                    else:
                        heading_frame_counts[commanded_heading] += 1

                    current_xy = (
                        (state.world_x, state.world_y)
                        if state.world_x is not None and state.world_y is not None
                        else None
                    )
                    if previous_xy is not None and current_xy is not None and previous_xy != current_xy:
                        if first_move_frame is None:
                            first_move_frame = frame
                        last_move_frame = frame
                        if not observed_path or observed_path[-1] != current_xy:
                            observed_path.append(current_xy)
                        observed_heading = _heading_from_delta(previous_xy, current_xy)
                        if observed_heading is not None:
                            movement_heading_counts[observed_heading] += 1
                        if commanded_heading is not None:
                            current_bias = estimate_environment_bias(
                                previous_xy,
                                current_xy,
                                commanded_heading,
                            )
                            bias_events.append(
                                {
                                    "frame": frame,
                                    "commanded_heading": commanded_heading,
                                    "observed_heading": observed_heading,
                                    "previous_xy": list(previous_xy),
                                    "current_xy": list(current_xy),
                                    "environment_bias": [current_bias[0], current_bias[1]],
                                }
                            )
                            best_heading = choose_heading_for_target(
                                current_xy,
                                target_xy,
                                environment_bias=current_bias,
                            )
                            if best_heading == commanded_heading:
                                best_heading_matches += 1
                            else:
                                best_heading_mismatches += 1
                    elif commanded_heading is not None:
                        stationary_heading_frames[commanded_heading] += 1

                if terminated or truncated:
                    replay_terminated = True
                    break

            if replay_terminated:
                break

        final_ram = bytes(env.get_ram())
        final_state = read_state(final_ram)
        replay_state_bytes = env.em.get_state()

        optimized = None
        if free_sailing_state_bytes is not None and observed_path:
            observed_plan = plan_route_from_path(tuple(observed_path), target_port_name)
            optimized = _run_route_from_state(
                env,
                free_sailing_state_bytes,
                target_port_name,
                route_plan=observed_plan,
            )

    finally:
        env.close()

    bias_average = None
    if bias_events:
        avg_x = sum(event["environment_bias"][0] for event in bias_events) / len(bias_events)
        avg_y = sum(event["environment_bias"][1] for event in bias_events) / len(bias_events)
        bias_average = [round(avg_x, 3), round(avg_y, 3)]

    manual_transition_frames = (
        arrival_frame - transition_frame
        if arrival_frame is not None and transition_frame is not None
        else None
    )
    manual_free_sailing_frames = (
        arrival_frame - free_sailing_frame
        if arrival_frame is not None and free_sailing_frame is not None
        else None
    )

    analysis: dict[str, object] = {
        "action": task.action,
        "from_state": task.from_state,
        "target_port": {
            "name": target_port_name,
            "rom_index": target_port_index,
            "world": list(target_xy),
        },
        "input_metadata": task.raw.get("input_metadata"),
        "replay": {
            "screen": detect_screen(final_state).value,
            "state": {k: v for k, v in final_state.as_dict().items() if v is not None},
            "ram_sha256": hashlib.sha256(final_ram).hexdigest(),
            "state_bytes_sha256": hashlib.sha256(replay_state_bytes).hexdigest(),
            "saved_state_present": saved_state_exists,
            "saved_state_sha256": saved_state_sha256,
        },
        "manual": {
            "transition_frame": transition_frame,
            "free_sailing_frame": free_sailing_frame,
            "arrival_frame": arrival_frame,
            "frames_transition_to_arrival": manual_transition_frames,
            "frames_free_sailing_to_arrival": manual_free_sailing_frames,
            "first_move_frame": first_move_frame,
            "last_move_frame": last_move_frame,
            "observed_path_points": len(observed_path),
            "sea_idle_frames": sea_idle_frames,
            "heading_frame_counts": dict(heading_frame_counts),
            "stationary_heading_frames": dict(stationary_heading_frames),
            "movement_heading_counts": dict(movement_heading_counts),
            "best_heading_matches": best_heading_matches,
            "best_heading_mismatches": best_heading_mismatches,
            "bias_average": bias_average,
            "bias_events": bias_events,
        },
        "optimized": optimized,
    }

    replay_state_path = PROJECT_DIR / "custom_integrations" / GAME_ID / f"{task.final_state_name}.state"
    if task.final_state_name and replay_state_path.exists():
        with gzip.open(replay_state_path, "rb") as fh:
            saved_state_bytes = fh.read()
        analysis["replay"]["matches_saved_state"] = replay_state_bytes == saved_state_bytes
    else:
        analysis["replay"]["matches_saved_state"] = None

    if optimized is not None:
        optimized_frames = optimized.get("frames")
        if isinstance(optimized_frames, int) and manual_free_sailing_frames is not None:
            analysis["optimized"]["frame_delta_vs_manual_free_sailing"] = (
                manual_free_sailing_frames - optimized_frames
            )

    out_dir = PROJECT_DIR / "debug_ram" / "task_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{label or task.action}_sailing.json"
    out_path.write_text(json.dumps(analysis, indent=2))

    print(f"Task: {task.action}")
    print(f"Target: {target_port_name}")
    print(f"Replay matches saved state: {analysis['replay']['matches_saved_state']}")
    print(
        "Manual:"
        f" transition={transition_frame}"
        f" free_sailing={free_sailing_frame}"
        f" arrival={arrival_frame}"
        f" transition_to_arrival={manual_transition_frames}"
        f" free_sailing_to_arrival={manual_free_sailing_frames}"
    )
    if optimized is not None:
        print(
            "Optimized:"
            f" status={optimized['status']}"
            f" frames={optimized['frames']}"
            f" reason={optimized.get('reason')}"
            f" delta_vs_manual_free_sailing={optimized.get('frame_delta_vs_manual_free_sailing')}"
        )
    print(out_path)
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze a recorded sailing task")
    parser.add_argument("--action", required=True, help="Task name in tasks/<action>.json")
    parser.add_argument("--target-port", help="Override target port name")
    parser.add_argument("--label", help="Optional output label")
    args = parser.parse_args(argv)
    analyze_sailing_task(args.action, target_port=args.target_port, label=args.label)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
