#!/usr/bin/env python3
"""Analysis and planning command handlers."""

from __future__ import annotations

import argparse

from .cli_utils import ensure_root_on_path, missing_state_message, apply_requested_cheats
from .rom_manager import GAME_ID, PROJECT_DIR, _state_path


def cmd_inspect(args: argparse.Namespace) -> int:
    """Load a state, read all confirmed RAM fields, and print a summary."""
    ensure_root_on_path()
    from retro_harness.env import make_env

    from .map_config import nearest_port, PORT_BY_INDEX
    from .uwnh_state import read_state

    if not _state_path(args.state).exists():
        raise SystemExit(missing_state_message(args.state))

    env = make_env(
        game=GAME_ID,
        state=args.state,
        game_dir=PROJECT_DIR,
        render_mode="rgb_array",
    )
    env.reset()
    # Settle RAM for a few frames
    action = [0] * env.action_space.shape[0]
    for _ in range(8):
        env.step(action)

    state = read_state(env.get_ram())
    env.close()

    print(f"=== {args.state} ===\n")

    # Port identification
    rom_idx = state.port_rom_index
    if rom_idx is not None and rom_idx in PORT_BY_INDEX:
        name, px, py = PORT_BY_INDEX[rom_idx]
        print(f"Port:        {name} (ROM index {rom_idx})")
    elif rom_idx == 255:
        print(f"Port:        At Sea (ROM index 255)")
    else:
        print(f"Port:        unknown (ROM index {rom_idx})")

    # World position + nearest ports
    if state.world_x is not None and state.world_y is not None:
        print(f"World pos:   ({state.world_x}, {state.world_y})")
        nearby = nearest_port(state.world_x, state.world_y)
        print(f"Nearest:     {', '.join(f'{n} ({d:.0f})' for _, n, d in nearby)}")
    print()

    # Resources
    print(f"Gold:        {state.gold}")
    if state.adventure_fame is not None:
        print(f"Adventure:   {state.adventure_fame}")
    if state.supplies_food is not None:
        print(f"Food:        {state.supplies_food} (display {state.supplies_food // 10})")
        print(f"Water:       {state.supplies_water} (display {state.supplies_water // 10})")
        print(f"Lumber:      {state.supplies_lumber} (display {state.supplies_lumber // 10})")
        print(f"Shot:        {state.supplies_shot} (display {state.supplies_shot // 10})")
    print(f"Crew:        {state.crew_count}")
    print()

    # Time
    if state.time_hour is not None:
        print(f"Time:        {state.time_hour:02d}:00 (day {state.time_day})")
    print()

    # Screen/mode
    print(f"Game mode:   0x{state.game_mode:02X} ({state.game_mode})" if state.game_mode is not None else "Game mode:   None")
    print(f"Port ID:     0x{state.port_id:02X} ({state.port_id})" if state.port_id is not None else "Port ID:     None")
    print(f"Menu open:   0x{state.menu_open:02X}" if state.menu_open is not None else "Menu open:   None")
    print(f"Menu depth:  {state.menu_depth}")
    print(f"Menu ind:    0x{state.menu_indicator:02X}" if state.menu_indicator is not None else "Menu ind:    None")
    print(f"Dialog:      0x{state.dialog_active:02X}" if state.dialog_active is not None else "Dialog:      None")
    print()

    # Position
    print(f"Local:       ({state.local_x}, {state.local_y})")
    print(f"Indoor X:    {state.indoor_x}")
    if state.sea_input_dir is not None:
        dir_names = {0: "N", 1: "NE", 2: "E", 3: "SE", 4: "S", 5: "SW", 6: "W", 7: "NW"}
        print(f"Sea heading: {dir_names.get(state.sea_input_dir, '?')} ({state.sea_input_dir})")
    if state.market_rate_display_percent is not None:
        print()
        print(f"Market %:    {state.market_rate_display_percent}")
        print(f"Rate bytes:  {list(state.market_rate_subindices or ())}")

    return 0


def cmd_list_cheats(_args: argparse.Namespace) -> int:
    from .uwnh_cheats import cheat_listing_lines

    for line in cheat_listing_lines():
        print(line)
    return 0


def cmd_plan_route(args: argparse.Namespace) -> int:
    ensure_root_on_path()
    from .sea_navigation import plan_route_between_ports

    plan = plan_route_between_ports(args.from_port, args.to_port)
    print(
        f"{plan.source_name} ({plan.source_index}) -> "
        f"{plan.target_name} ({plan.target_index})"
    )
    print(f"start_water: {plan.start_water}")
    print(f"target_water: {plan.target_water}")
    print(f"path_tiles:   {len(plan.path)}")
    print(f"segments:     {len(plan.segments)}")
    print()
    for index, segment in enumerate(plan.segments, start=1):
        print(
            f"{index:02d}. {segment.heading:<2} "
            f"steps={segment.steps:<3} "
            f"{segment.start} -> {segment.end}"
        )
    return 0


def cmd_plan_trade_route(args: argparse.Namespace) -> int:
    ensure_root_on_path()
    from .trade_corridor import summarize_trade_corridor

    summary = summarize_trade_corridor(
        args.from_port,
        args.to_port,
        economy=args.economy,
        industry=args.industry,
        include_locked=args.include_locked,
        include_specialty=not args.no_specialty,
        positive_only=not args.include_losses,
        top_n=args.top,
    )
    plan = summary.route_plan

    print(
        f"{summary.source_port_name} ({plan.source_index}) -> "
        f"{summary.target_port_name} ({plan.target_index})"
    )
    print(f"start_water: {plan.start_water}")
    print(f"target_water: {plan.target_water}")
    print(f"path_tiles:   {len(plan.path)}")
    print(f"segments:     {len(plan.segments)}")
    print()
    print("Best direct trade opportunities:")
    if not summary.opportunities:
        print("- none")
    for opportunity in summary.opportunities:
        gate = "always"
        if opportunity.required_economy is not None:
            gate = f"economy>={opportunity.required_economy}"
        if opportunity.required_industry is not None:
            gate = f"industry>={opportunity.required_industry}"
        source_kind = "specialty" if opportunity.is_specialty else "market"
        print(
            f"- {opportunity.good_name}: buy={opportunity.buy_price} "
            f"sell={opportunity.sell_price} profit={opportunity.unit_profit} "
            f"({source_kind}, gate={gate})"
        )
    return 0


def cmd_rank_good_destinations(args: argparse.Namespace) -> int:
    ensure_root_on_path()

    from .map_config import PORT_BY_INDEX
    from retro_harness.env import make_env
    from .trade_corridor import rank_good_destinations
    from .uwnh_state import read_state

    source_port = args.from_port
    if args.state is not None:
        if not _state_path(args.state).exists():
            raise SystemExit(missing_state_message(args.state))
        env = make_env(
            game=GAME_ID,
            state=args.state,
            game_dir=PROJECT_DIR,
            render_mode="rgb_array",
        )
        try:
            env.reset()
            state = read_state(env.get_ram())
        finally:
            env.close()

        port_rom_index = state.port_rom_index
        if port_rom_index is None or port_rom_index not in PORT_BY_INDEX:
            raise SystemExit(f"Could not resolve a port from state {args.state}")
        source_port = PORT_BY_INDEX[port_rom_index][0]

    assert source_port is not None
    ranks = rank_good_destinations(
        source_port,
        args.good,
        economy=args.economy,
        industry=args.industry,
        include_locked=args.include_locked,
        include_specialty=not args.no_specialty,
        positive_only=not args.include_losses,
        reachable_only=args.reachable_only,
        top_n=args.top,
    )

    if not ranks:
        print("No destinations matched the current filters.")
        return 0

    print(f"Source: {source_port}")
    print(f"Good:   {ranks[0].good_name}")
    print()
    for row in ranks:
        route_str = (
            f"tiles={row.route_tiles} segments={row.route_segments}"
            if row.route_tiles is not None
            else "route=unavailable"
        )
        source_kind = "specialty" if row.is_specialty else "market"
        print(
            f"- {row.target_port_name}: profit={row.unit_profit} "
            f"(buy {row.buy_price}, sell {row.sell_price}, {source_kind}, {route_str})"
        )
    return 0
