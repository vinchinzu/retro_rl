from __future__ import annotations

import argparse
import sys
from pathlib import Path

GAME_DIR = Path(__file__).resolve().parents[1]
PARENT_DIR = GAME_DIR.parent
for _p in (PARENT_DIR, GAME_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from uwnh.trade_model import load_rom_trade_model


def cmd_port(args: argparse.Namespace) -> None:
    model = load_rom_trade_model()
    port = model.get_port(args.port)
    offers = port.available_goods(
        economy=args.economy,
        industry=args.industry,
        include_locked=args.include_locked,
        include_specialty=not args.no_specialty,
    )

    print(
        f"{port.port_name} (port_id={port.port_id}, market_type={port.market_type_id}, "
        f"shipyard_type={port.shipyard_type_id})"
    )
    for offer in offers:
        gate = "always"
        if offer.required_industry is not None:
            gate = f"industry>={offer.required_industry}"
        if offer.required_economy is not None:
            gate = f"economy>={offer.required_economy}"
        label = "specialty" if offer.is_specialty else f"slot {offer.slot}"
        print(
            f"- {label}: {offer.name} buy={offer.sale_price} "
            f"port_buys_back={offer.buy_back_price} gate={gate}"
        )


def cmd_routes(args: argparse.Namespace) -> None:
    model = load_rom_trade_model()
    opportunities = model.best_static_opportunities(
        args.port,
        economy=args.economy,
        industry=args.industry,
        include_locked=args.include_locked,
        include_specialty=not args.no_specialty,
        positive_only=not args.include_losses,
        top_n=args.top,
    )

    if not opportunities:
        print("No trade opportunities matched the current filters.")
        return

    for opportunity in opportunities:
        source_kind = "specialty" if opportunity.is_specialty else "market"
        print(
            f"- {opportunity.good_name}: {opportunity.source_port_name} -> "
            f"{opportunity.target_port_name} profit={opportunity.unit_profit} "
            f"(buy {opportunity.buy_price}, sell {opportunity.sell_price}, {source_kind})"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inspect the shared ROM trade model used by the UWNH bot."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--port", required=True, help="Port id or port name.")
    common.add_argument(
        "--economy",
        type=int,
        help="Known live port economy value. Required to unlock specialty goods conservatively.",
    )
    common.add_argument(
        "--industry",
        type=int,
        help="Known live port industry value. Required to unlock market slots conservatively.",
    )
    common.add_argument(
        "--include-locked",
        action="store_true",
        help="Show offers even when the live threshold value is unknown or unmet.",
    )
    common.add_argument(
        "--no-specialty",
        action="store_true",
        help="Exclude specialty goods from the output.",
    )

    port_parser = subparsers.add_parser(
        "port",
        parents=[common],
        help="Show the market goods/specialty data for one port.",
    )
    port_parser.set_defaults(func=cmd_port)

    route_parser = subparsers.add_parser(
        "routes",
        parents=[common],
        help="Show the best static trade opportunities from one source port.",
    )
    route_parser.add_argument("--top", type=int, default=10, help="Number of routes to print.")
    route_parser.add_argument(
        "--include-losses",
        action="store_true",
        help="Include non-profitable routes too.",
    )
    route_parser.set_defaults(func=cmd_routes)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
