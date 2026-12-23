#!/usr/bin/env python3
"""UWNH RAM discovery helper."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = PROJECT_DIR.parent
for path in (ROOT_DIR, PROJECT_DIR):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from retro_harness.env import make_env
from retro_harness.play_session import PlaySession
from uwnh.rom_manager import GAME_ID
from uwnh.uwnh_state import confirmed_fields, read_state


class RawDiffTracker:
    def __init__(self, limit: int = 12) -> None:
        self.limit = limit
        self.prev_ram = None
        self.recent_changes: list[tuple[int, int, int]] = []
        self.activity: dict[int, int] = {}

    def update(self, ram) -> None:
        if self.prev_ram is None:
            self.prev_ram = ram.copy()
            return

        limit = min(len(ram), len(self.prev_ram))
        changes: list[tuple[int, int, int]] = []
        for idx in range(limit):
            old = int(self.prev_ram[idx])
            new = int(ram[idx])
            if old == new:
                continue
            if len(changes) < self.limit:
                changes.append((idx, old, new))
            self.activity[idx] = self.activity.get(idx, 0) + 1

        self.recent_changes = changes
        self.prev_ram = ram.copy()

    def top_activity(self, top_n: int) -> list[tuple[int, int]]:
        return sorted(self.activity.items(), key=lambda item: item[1], reverse=True)[:top_n]


def parse_int(text: str) -> int:
    return int(text, 0)


def snapshot_ram(state: str):
    env = make_env(
        game=GAME_ID,
        state=state,
        game_dir=PROJECT_DIR,
        render_mode="rgb_array",
    )
    try:
        env.reset()
        return env.get_ram().copy()
    finally:
        env.close()


def format_slice(ram, start: int, count: int, width: int = 16) -> list[str]:
    end = min(len(ram), start + count)
    lines: list[str] = []
    for offset in range(start, end, width):
        chunk = ram[offset:min(end, offset + width)]
        hex_bytes = " ".join(f"{int(value):02X}" for value in chunk)
        lines.append(f"0x{offset:04X}: {hex_bytes}")
    return lines


def group_contiguous(indices: list[int]) -> list[list[int]]:
    if not indices:
        return []
    groups: list[list[int]] = [[indices[0]]]
    for idx in indices[1:]:
        if idx == groups[-1][-1] + 1:
            groups[-1].append(idx)
        else:
            groups.append([idx])
    return groups


def cmd_dump(args: argparse.Namespace) -> int:
    ram = snapshot_ram(args.state)
    state = read_state(ram)
    values = {name: value for name, value in state.as_dict().items() if value is not None}

    print(f"State: {args.state}")
    if values:
        print("Confirmed fields:")
        for name, value in values.items():
            print(f"  {name} = {value}")
    else:
        print("Confirmed fields: none yet")

    print(f"Raw slice 0x{args.start:04X}-0x{min(len(ram) - 1, args.start + args.count - 1):04X}")
    for line in format_slice(ram, args.start, args.count):
        print(line)
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    ram = snapshot_ram(args.state)
    matches: list[int] = []
    if args.width == "u8":
        for idx, value in enumerate(ram):
            if int(value) == args.value:
                matches.append(idx)
    elif args.width == "u16":
        for idx in range(len(ram) - 1):
            value = int(ram[idx]) | (int(ram[idx + 1]) << 8)
            if value == args.value:
                matches.append(idx)
    else:
        for idx in range(len(ram) - 1):
            value = (int(ram[idx]) << 8) | int(ram[idx + 1])
            if value == args.value:
                matches.append(idx)

    print(f"State: {args.state}")
    print(f"Search width: {args.width}")
    print(f"Value: {args.value}")
    print(f"Matches: {len(matches)}")
    for idx in matches[:args.limit]:
        print(f"  0x{idx:04X}")
    return 0


def cmd_diff(args: argparse.Namespace) -> int:
    ram_a = snapshot_ram(args.state_a)
    ram_b = snapshot_ram(args.state_b)
    limit = min(len(ram_a), len(ram_b))
    changed = [idx for idx in range(limit) if int(ram_a[idx]) != int(ram_b[idx])]
    groups = group_contiguous(changed)

    print(f"A: {args.state_a}")
    print(f"B: {args.state_b}")
    print(f"Changed bytes: {len(changed)}")
    print(f"Changed ranges: {len(groups)}")

    for group in groups[:args.limit]:
        start = group[0]
        end = group[-1]
        before = " ".join(f"{int(ram_a[idx]):02X}" for idx in group[:8])
        after = " ".join(f"{int(ram_b[idx]):02X}" for idx in group[:8])
        print(f"0x{start:04X}-0x{end:04X} | before {before} | after {after}")
    return 0


def cmd_watch(args: argparse.Namespace) -> int:
    env = make_env(
        game=GAME_ID,
        state=args.state,
        game_dir=PROJECT_DIR,
        render_mode="rgb_array",
    )
    session = PlaySession(
        env,
        game_dir=str(PROJECT_DIR),
        game=GAME_ID,
        scale=args.scale,
        title=f"UWNH RAM Watch: {args.state}",
    )
    tracker = RawDiffTracker(limit=args.change_limit)

    def on_hud(_info: dict) -> list[str]:
        ram = env.get_ram()
        lines = [
            f"Watch state: {args.state}",
            f"Confirmed fields: {len(confirmed_fields())}",
        ]
        state_values = read_state(ram).as_dict()
        shown = False
        for name, value in state_values.items():
            if value is None:
                continue
            shown = True
            lines.append(f"{name}={value}")
        if not shown:
            lines.append("No confirmed UWNH addresses yet")
            if tracker.recent_changes:
                lines.append("Recent RAM changes:")
                for idx, old, new in tracker.recent_changes[:args.change_limit]:
                    lines.append(f"0x{idx:04X}: {old:02X}->{new:02X}")
            elif tracker.activity:
                lines.append("Recent RAM changes: none on the last frame")
            activity = tracker.top_activity(top_n=args.change_limit)
            if activity:
                lines.append("Top active RAM bytes:")
                for idx, count in activity:
                    lines.append(f"0x{idx:04X}: {count} changes")
        lines.append(f"Raw 0x{args.start:04X}-0x{min(len(ram) - 1, args.start + args.count - 1):04X}")
        lines.extend(format_slice(ram, args.start, args.count, width=8)[:8])
        return lines

    def on_step(_obs, _reward, _done, _info) -> None:
        tracker.update(env.get_ram())

    session.on_hud = on_hud
    session.on_step = on_step
    session.run()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="UWNH RAM discovery helper")
    subparsers = parser.add_subparsers(dest="command", required=True)

    dump = subparsers.add_parser("dump", help="Dump confirmed fields and a RAM slice")
    dump.add_argument("--state", required=True)
    dump.add_argument("--start", type=parse_int, default=0)
    dump.add_argument("--count", type=parse_int, default=128)
    dump.set_defaults(func=cmd_dump)

    search = subparsers.add_parser("search", help="Search RAM for a specific value")
    search.add_argument("--state", required=True)
    search.add_argument("--value", type=parse_int, required=True)
    search.add_argument("--width", choices=("u8", "u16", "u16_be"), default="u8")
    search.add_argument("--limit", type=int, default=64)
    search.set_defaults(func=cmd_search)

    diff = subparsers.add_parser("diff", help="Diff two named states")
    diff.add_argument("--state-a", required=True)
    diff.add_argument("--state-b", required=True)
    diff.add_argument("--limit", type=int, default=32, help="Max contiguous ranges to print")
    diff.set_defaults(func=cmd_diff)

    watch = subparsers.add_parser("watch", help="Live watch confirmed values during manual play")
    watch.add_argument("--state", required=True)
    watch.add_argument("--start", type=parse_int, default=0)
    watch.add_argument("--count", type=parse_int, default=64)
    watch.add_argument("--scale", type=int, default=3)
    watch.add_argument("--change-limit", type=int, default=8)
    watch.set_defaults(func=cmd_watch)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
