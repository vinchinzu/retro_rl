#!/usr/bin/env python3
"""Autosail north from a world-map state until a port/dialog appears.

Typical use from the ``uwnh/`` directory:

    uv run python scripts/sail_north.py \\
        --from-state WorldMap_Near_Lisbon \\
        --label north_from_lisbon_20260405 \\
        --max-frames 3000 --checkpoint-interval 150 \\
        --publish-state WorldMap_North_Of_Lisbon_Landing

Outputs:

- Screenshots:  ``debug_screens/sail_north/<label>/fNNNNN_yNNNNN_*.png``
- Trace CSV:    ``debug_screens/sail_north/<label>/trace.csv``
- Optional published ``.state`` in
  ``custom_integrations/UnchartedWatersNewHorizons-Snes/<name>.state``
"""

from __future__ import annotations

import argparse
import gzip
import sys
from pathlib import Path

import pygame


PROJECT_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = PROJECT_DIR.parent
for path in (ROOT_DIR, PROJECT_DIR):
    text = str(path)
    if text not in sys.path:
        sys.path.insert(0, text)

from uwnh.autosail import (  # noqa: E402
    SEA_DIR_BY_NAME,
    autosail,
    save_obs_png,
    settled_ram,
    write_trace_csv,
)
from retro_harness.env import make_env  # noqa: E402
from uwnh.uwnh_bot import GAME_ID  # noqa: E402
from uwnh.uwnh_cheats import apply_cheats  # noqa: E402


def publish_named_state(name: str, state_bytes: bytes) -> Path:
    integration_dir = (
        PROJECT_DIR / "custom_integrations" / GAME_ID
    )
    integration_dir.mkdir(parents=True, exist_ok=True)
    path = integration_dir / f"{name}.state"
    with path.open("wb") as raw_fh:
        with gzip.GzipFile(
            filename=f"{name}.state",
            mode="wb",
            fileobj=raw_fh,
            compresslevel=9,
            mtime=0,
        ) as fh:
            fh.write(state_bytes)
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Autosail a single compass heading from a world-map state.",
    )
    parser.add_argument("--from-state", default="WorldMap_Near_Lisbon")
    parser.add_argument("--label", required=True, help="Output folder name")
    parser.add_argument(
        "--heading",
        default="N",
        choices=sorted(SEA_DIR_BY_NAME),
        help="Compass heading to hold (default: N)",
    )
    parser.add_argument("--max-frames", type=int, default=3000)
    parser.add_argument("--checkpoint-interval", type=int, default=150)
    parser.add_argument(
        "--idle-settle-frames",
        type=int,
        default=8,
        help="IDLE frames between checkpoints for RAM to stabilise",
    )
    parser.add_argument(
        "--cheat",
        action="append",
        default=[],
        help="Cheat preset name (repeatable). Default: sea-dev",
    )
    parser.add_argument(
        "--no-cheats",
        action="store_true",
        help="Skip default sea-dev cheat activation",
    )
    parser.add_argument(
        "--publish-state",
        help="Name for a published .state at the final position",
    )
    parser.add_argument(
        "--stop-on-stall",
        action="store_true",
        help=(
            "Stop when Y progress stalls (ship hit land). NOTE: 0x0830 "
            "wraps mid-journey, so this is off by default."
        ),
    )
    parser.add_argument(
        "--stall-delta",
        type=int,
        default=20,
        help="Minimum absolute Y advance per checkpoint to count as moving",
    )
    parser.add_argument(
        "--capture-start-overlay",
        action="store_true",
        help="At each checkpoint, open START, save the zoomed-out world map, then close it with B.",
    )
    parser.add_argument(
        "--overlay-settle-frames",
        type=int,
        default=180,
        help="Idle frames to wait for the START world-map overlay to finish opening.",
    )
    parser.add_argument(
        "--overlay-close-frames",
        type=int,
        default=180,
        help="Idle frames to wait after pressing B to return from the START world-map overlay.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    out_dir = PROJECT_DIR / "debug_screens" / "sail_north" / args.label
    out_dir.mkdir(parents=True, exist_ok=True)

    pygame.init()
    env = make_env(
        game=GAME_ID,
        state=args.from_state,
        game_dir=PROJECT_DIR,
        render_mode="rgb_array",
    )
    obs, _ = env.reset()

    if not args.no_cheats:
        presets = args.cheat or ["sea-dev"]
        apply_cheats(env, presets)

    # Let the state settle before the first screenshot.
    settled_ram(env, idle_frames=args.idle_settle_frames)
    save_obs_png(obs, out_dir / "f00000_start.png")

    result = autosail(
        env,
        heading=args.heading,
        max_frames=args.max_frames,
        checkpoint_interval=args.checkpoint_interval,
        screenshot_dir=out_dir,
        stop_on_stall=args.stop_on_stall,
        stall_delta=args.stall_delta,
        idle_settle_frames=args.idle_settle_frames,
        overlay_dir=(out_dir / "start_overlay") if args.capture_start_overlay else None,
        overlay_settle_frames=args.overlay_settle_frames,
        overlay_close_frames=args.overlay_close_frames,
    )

    write_trace_csv(result, out_dir / "trace.csv")

    print(f"heading: {args.heading}")
    print(f"frames held: {result.frames}")
    print(f"stop_reason: {result.stop_reason}")
    print(f"start_y: {result.start_y}  end_y: {result.end_y}  "
          f"delta_y: {result.end_y - result.start_y}")
    print(f"checkpoints: {len(result.checkpoints)}")
    if args.capture_start_overlay:
        print(f"start_overlay_dir: {out_dir / 'start_overlay'}")
    print(f"output: {out_dir}")

    if args.publish_state:
        state_path = publish_named_state(args.publish_state, env.em.get_state())
        print(f"published: {state_path}")

    env.close()
    pygame.quit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
