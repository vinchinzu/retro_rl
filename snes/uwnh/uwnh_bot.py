#!/usr/bin/env python3
"""Bootstrap and manual-play entrypoints for UWNH."""

from __future__ import annotations

import argparse

from .rom_manager import (
    DEFAULT_STATE,
    GAME_ID,
    INTEGRATION_DIR,
    PROJECT_DIR,
    REQUIRED_STATES,
    cmd_bootstrap_rom,
    cmd_list_states,
    integration_ready,
)
from .playback_cmds import (
    cmd_capture_state,
    cmd_play,
    cmd_probe_controller,
    cmd_replay,
    cmd_replay_task,
)
from .analysis_cmds import (
    cmd_inspect,
    cmd_list_cheats,
    cmd_plan_route,
    cmd_plan_trade_route,
    cmd_rank_good_destinations,
)
from .autoplay_cmds import cmd_autoplay, cmd_joao_run


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="UWNH bootstrap and manual-play tools")
    subparsers = parser.add_subparsers(dest="command", required=True)

    bootstrap = subparsers.add_parser(
        "bootstrap-rom",
        help="Create canonical ROM symlinks and rom.sha from a local ROM file",
    )
    bootstrap.add_argument("--rom", help="Explicit path to the ROM file")
    bootstrap.add_argument(
        "--force",
        action="store_true",
        help="Replace an existing canonical ROM symlink if it points elsewhere",
    )
    bootstrap.set_defaults(func=cmd_bootstrap_rom)

    play = subparsers.add_parser("play", help="Launch manual play")
    play.add_argument("--state", default=DEFAULT_STATE, help="Named state or NONE for cold boot")
    play.add_argument("--scale", type=int, default=3, help="Window scale factor")
    play.add_argument(
        "--headless",
        action="store_true",
        help="Run without opening a display window",
    )
    play.add_argument(
        "--cheat",
        action="append",
        default=[],
        help="Named cheat preset or raw emulator cheat code; repeatable",
    )
    play.set_defaults(func=cmd_play)

    capture = subparsers.add_parser(
        "capture-state",
        help="Launch a manual session and save a named state with F6",
    )
    capture.add_argument(
        "--from-state",
        default="NONE",
        help="Named source state or NONE for a cold boot capture run",
    )
    capture.add_argument("--save", required=True, help="Name of the state to write on F6")
    capture.add_argument("--note", help="Optional HUD note while capturing")
    capture.add_argument("--scale", type=int, default=3, help="Window scale factor")
    capture.add_argument(
        "--headless",
        action="store_true",
        help="Run without opening a display window",
    )
    capture.add_argument(
        "--cheat",
        action="append",
        default=[],
        help="Named cheat preset or raw emulator cheat code; repeatable",
    )
    capture.set_defaults(func=cmd_capture_state)

    probe = subparsers.add_parser(
        "probe-controller",
        help="Show raw controller inputs and their mapped SNES buttons",
    )
    probe.add_argument(
        "--state",
        default="TitleMenu_NewGame",
        help="Named state or NONE for a cold boot probe",
    )
    probe.add_argument("--scale", type=int, default=3, help="Window scale factor")
    probe.add_argument(
        "--headless",
        action="store_true",
        help="Run without opening a display window",
    )
    probe.add_argument(
        "--cheat",
        action="append",
        default=[],
        help="Named cheat preset or raw emulator cheat code; repeatable",
    )
    probe.set_defaults(func=cmd_probe_controller)

    states = subparsers.add_parser("list-states", help="List required and available states")
    states.set_defaults(func=cmd_list_states)

    replay_task = subparsers.add_parser(
        "replay-task",
        help="Replay a recorded task JSON headlessly and verify the final RAM snapshot",
    )
    replay_task.add_argument(
        "--task",
        required=True,
        help="Path or action name for the task JSON (e.g. sell_goods or tasks/sell_goods.json)",
    )
    replay_task.add_argument(
        "--from-state",
        default=None,
        help="Override starting state (defaults to task's from_state field)",
    )
    replay_task.add_argument(
        "--save-state",
        default=None,
        help="Save final state to this name after replay",
    )
    replay_task.set_defaults(func=cmd_replay_task)

    replay = subparsers.add_parser(
        "replay",
        help="Play a state interactively with a live RAM HUD overlay",
    )
    replay.add_argument("--state", default=DEFAULT_STATE, help="Named state to load")
    replay.add_argument("--scale", type=int, default=3, help="Window scale factor")
    replay.add_argument(
        "--cheat",
        action="append",
        default=[],
        help="Named cheat preset or raw emulator cheat code; repeatable",
    )
    replay.set_defaults(func=cmd_replay)

    inspect = subparsers.add_parser(
        "inspect",
        help="Load a state and print all confirmed RAM fields",
    )
    inspect.add_argument("state", help="Named state to inspect")
    inspect.set_defaults(func=cmd_inspect)

    cheats = subparsers.add_parser("list-cheats", help="List named dev-cheat presets")
    cheats.set_defaults(func=cmd_list_cheats)

    route = subparsers.add_parser(
        "plan-route",
        help="Plan a sea route between two ports using the local world-map reference",
    )
    route.add_argument("--from-port", required=True, help="Source port name")
    route.add_argument("--to-port", required=True, help="Target port name")
    route.set_defaults(func=cmd_plan_route)

    trade_route = subparsers.add_parser(
        "plan-trade-route",
        help="Combine the sea route with the best direct source->target trade opportunities",
    )
    trade_route.add_argument("--from-port", required=True, help="Source port name")
    trade_route.add_argument("--to-port", required=True, help="Target port name")
    trade_route.add_argument("--top", type=int, default=5, help="Number of goods to print.")
    trade_route.add_argument("--economy", type=int, help="Optional live economy value.")
    trade_route.add_argument("--industry", type=int, help="Optional live industry value.")
    trade_route.add_argument(
        "--include-locked",
        action="store_true",
        help="Include goods whose gates are not yet confirmed in the live save.",
    )
    trade_route.add_argument(
        "--no-specialty",
        action="store_true",
        help="Exclude specialty goods from the summary.",
    )
    trade_route.add_argument(
        "--include-losses",
        action="store_true",
        help="Include non-profitable source->target goods too.",
    )
    trade_route.set_defaults(func=cmd_plan_trade_route)

    good_destinations = subparsers.add_parser(
        "rank-good-destinations",
        help="Rank sell destinations for one good, optionally from a named state",
    )
    source_group = good_destinations.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--from-port", help="Source port name.")
    source_group.add_argument("--state", help="Named state whose current port should be used.")
    good_destinations.add_argument("--good", required=True, help="Good name, e.g. Carpet.")
    good_destinations.add_argument("--top", type=int, default=10, help="Number of destinations to print.")
    good_destinations.add_argument("--economy", type=int, help="Optional live economy value.")
    good_destinations.add_argument("--industry", type=int, help="Optional live industry value.")
    good_destinations.add_argument(
        "--include-locked",
        action="store_true",
        help="Include goods whose gates are not yet confirmed in the live save.",
    )
    good_destinations.add_argument(
        "--no-specialty",
        action="store_true",
        help="Exclude specialty goods from the ranking.",
    )
    good_destinations.add_argument(
        "--include-losses",
        action="store_true",
        help="Include non-profitable destinations too.",
    )
    good_destinations.add_argument(
        "--reachable-only",
        action="store_true",
        help="Only keep destinations the current route planner can connect to.",
    )
    good_destinations.set_defaults(func=cmd_rank_good_destinations)

    autoplay = subparsers.add_parser(
        "autoplay",
        help=(
            "Run replayable sea-navigation/autoplay with live human hot-swap. "
            "Use ` or controller L+R+SELECT to toggle human control."
        ),
    )
    autoplay.add_argument(
        "--state",
        default="Harbor_Lisbon_Supply",
        help="Named state to load. Validated starts: Lisbon dock/harbor or an at-sea state.",
    )
    autoplay.add_argument(
        "--target-port",
        help="Optional target port. Omit to stop after a validated cast-off into free sailing.",
    )
    autoplay.add_argument(
        "--dock",
        action="store_true",
        help="Attempt to dock automatically when the route reaches the target approach water.",
    )
    autoplay.add_argument(
        "--visit",
        default=None,
        metavar="BUILDINGS",
        help=(
            "Comma-separated town buildings to visit before departing, e.g. "
            "'guild,market'.  Uses VisitBuildingTask (walk+enter+exit) for each. "
            "Requires the state to start at PORT_OVERVIEW."
        ),
    )
    autoplay.add_argument("--scale", type=int, default=3, help="Window scale factor")
    autoplay.add_argument(
        "--headless",
        action="store_true",
        help="Run without opening a display window",
    )
    autoplay.add_argument(
        "--cheat",
        action="append",
        default=[],
        help="Named cheat preset or raw emulator cheat code; repeatable",
    )
    autoplay.set_defaults(func=cmd_autoplay)

    joao_run = subparsers.add_parser(
        "joao-run",
        help="Run Clean automated João Franco opening campaign from power-on NONE",
    )
    joao_run.add_argument(
        "--state",
        default="NONE",
        help="Starting state (default: NONE for Clean M1 power-on)",
    )
    joao_run.add_argument(
        "--target-port",
        default="seville",
        help="First destination port after Lisbon Chapter 0 setup (default: seville)",
    )
    joao_run.add_argument(
        "--return-port",
        default=None,
        help="Optional return port to complete a natural-entry round trip (e.g. lisbon)",
    )
    joao_run.add_argument(
        "--trade-loop",
        default=None,
        help="Run a Clean 2-port trade loop 'PORT_A:GOOD_A:PORT_B:GOOD_B' (e.g. athens:Art:istanbul:Carpet)",
    )
    joao_run.add_argument(
        "--cycles",
        type=int,
        default=1,
        help="Number of trade-loop cycles when --trade-loop is set (default: 1)",
    )
    joao_run.add_argument(
        "--buy-qty",
        type=int,
        default=None,
        help="Optional fixed lot quantity per leg for --trade-loop (default: auto max with reserve)",
    )
    joao_run.add_argument(
        "--tiara-remodel",
        action="store_true",
        help="Collect & sell Christiana's Aquamarine Tiara (+2500g) and remodel Hermes II (100 cargo) before departing Lisbon",
    )
    joao_run.add_argument(
        "--equip-rapier",
        action="store_true",
        help="Equip the free Rapier (id=3) via X-menu after visiting Lisbon Item Shop",
    )
    joao_run.add_argument(
        "--ch1-discovery",
        action="store_true",
        help="Run Clean Ch0 -> Ch1 Stonehenge discovery & Bordeaux Professor Mordes auto-contract payout campaign",
    )
    joao_run.add_argument(
        "--visit-mercator",
        action="store_true",
        help="When --ch1-discovery is set, continue from Bordeaux to Amsterdam Mercator (Cartography + Contract + Map Report)",
    )
    joao_run.set_defaults(func=cmd_joao_run)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
