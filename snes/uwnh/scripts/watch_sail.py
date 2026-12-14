#!/usr/bin/env python3
"""Watch the sailing bot run with a visual window.

Runs the same task pipeline as the integration tests so you can visually
verify the automation before trusting headless test results.

Usage:
    ./run_bot.sh scripts/watch_sail.py [--state STATE] [--dest PORT] [--scale N]

Examples:
    ./run_bot.sh scripts/watch_sail.py --state Genoa_Dock_Harbor --dest Athens
    ./run_bot.sh scripts/watch_sail.py --state Harbor_Lisbon_Supply_65535Gold --dest Genoa

Default state: Harbor_Lisbon_Supply_65535Gold (buy supplies → cast off → free sailing)
TAB = turbo, ~ = hand off to manual, F5/F7/F8 = save/load slot
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = PROJECT_DIR.parent
for _p in (ROOT_DIR, PROJECT_DIR):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

import numpy as np

from retro_harness.env import make_env
from retro_harness.play_session import PlaySession
from retro_harness.protocol import TaskStatus, WorldState
from retro_harness.bot_runner import TaskSequencer
from uwnh.uwnh_bot import GAME_ID
from uwnh.uwnh_state import read_state
from uwnh.sea_navigation import (
    build_autoplay_task,
    CastOffTask,
    get_harbor_buy_supplies_macro,
    ReplayMacroTask,
    has_loaded_departure_supplies,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--state",
        default="Harbor_Lisbon_Supply_65535Gold",
        help="Save state to start from (default: %(default)s)",
    )
    p.add_argument(
        "--dest",
        default=None,
        metavar="PORT",
        help="Target port to sail to (e.g. Athens, Genoa, Lisbon). "
             "If omitted with the default state, just does buy-supplies + cast-off.",
    )
    p.add_argument("--scale", type=int, default=3, help="Window scale (default: 3)")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    env = make_env(
        game=GAME_ID,
        state=args.state,
        game_dir=PROJECT_DIR,
        render_mode="rgb_array",
    )

    title_dest = f" → {args.dest}" if args.dest else ""
    task: list[object] = [None]  # populated on first frame
    frame_count = [0]
    done_status = [None]
    last_action: list[np.ndarray] = [np.zeros(12, dtype=np.int8)]

    _BTN_NAMES = ["B", "Y", "Sel", "St", "Up", "Dn", "Lt", "Rt", "A", "X", "L", "R"]

    def bot(obs, info) -> np.ndarray | None:
        ram = env.get_ram()
        world = WorldState(frame=frame_count[0], ram=ram, info={"ram": ram})
        frame_count[0] += 1

        # Build task on first frame so we have live RAM to inspect
        if task[0] is None:
            state = read_state(ram)
            try:
                task[0] = build_autoplay_task(state, target_port_ref=args.dest)
                task[0].reset(world)
                print(f"[watch_sail] task built: {task[0].__class__.__name__}  dest={args.dest!r}")
            except ValueError as e:
                # Fallback: legacy Lisbon supply + cast-off
                print(f"[watch_sail] build_autoplay_task failed ({e}), using legacy supply+castoff")
                task[0] = TaskSequencer([
                    ReplayMacroTask(
                        name="buy_supplies",
                        steps=get_harbor_buy_supplies_macro(None),
                        success_predicate=has_loaded_departure_supplies,
                    ),
                    CastOffTask(),
                ])
                task[0].reset(world)

        result = task[0].step(world)

        if result.status in (TaskStatus.SUCCESS, TaskStatus.FAILURE):
            if done_status[0] is None:
                done_status[0] = result.status
                print(f"[watch_sail] {result.status.value} at frame {frame_count[0]}")
            return None  # hand off to manual

        if frame_count[0] % 300 == 0:
            current = getattr(task[0], "current_task", task[0])
            phase = getattr(current, "name", current.__class__.__name__)
            print(f"[watch_sail] f={frame_count[0]} task={phase}", flush=True)

        action = np.array(result.action.action, dtype=np.int8) if result.action is not None else np.zeros(12, dtype=np.int8)
        last_action[0] = action
        return action

    def on_hud(_info: dict) -> list[str]:
        if task[0] is None:
            return ["task: initializing..."]
        current = getattr(task[0], "current_task", task[0])
        phase = getattr(current, "name", current.__class__.__name__)
        try:
            s = read_state(env.get_ram())
            pos = f"({s.world_x},{s.world_y})" if s.world_x is not None else "n/a"
            port = s.port_rom_index
        except Exception:
            pos, port = "?", "?"
        active_btns = [_BTN_NAMES[i] for i, v in enumerate(last_action[0]) if v > 0]
        lines = [
            f"task: {phase}  frame: {frame_count[0]}",
            f"port_idx={port}  world={pos}",
            f"btns: {' '.join(active_btns) or '-'}",
        ]
        if args.dest:
            lines.insert(0, f"dest: {args.dest}")
        if done_status[0] is not None:
            lines.append(f"DONE ({done_status[0].value}) — manual control")
        return lines

    session = PlaySession(
        env,
        game_dir=str(PROJECT_DIR),
        game=GAME_ID,
        scale=args.scale,
        title=f"UWNH watch-sail: {args.state}{title_dest}",
        bot=bot,
        headless=False,
    )
    session.on_hud = on_hud
    session.run()


if __name__ == "__main__":
    main()
