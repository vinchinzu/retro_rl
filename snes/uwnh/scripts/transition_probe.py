#!/usr/bin/env python3
"""Replay a short input macro from a named state and save checkpoints."""

from __future__ import annotations

import argparse
import csv
import gzip
import sys
from pathlib import Path

import pygame


PROJECT_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = PROJECT_DIR.parent
for path in (ROOT_DIR, PROJECT_DIR):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from retro_harness.controls import (
    SNES_BUTTON_NAME_TO_INDEX,
    action_from_snes_button_names,
    parse_snes_button_label,
)
from retro_harness.env import make_env
from uwnh.uwnh_bot import GAME_ID


def parse_segment(text: str) -> tuple[str, list[int], int]:
    try:
        buttons_text, frames_text = text.split("@", 1)
    except ValueError as exc:  # pragma: no cover - CLI parsing
        raise argparse.ArgumentTypeError(f"Invalid segment: {text}") from exc

    frames = int(frames_text)
    button_names = list(parse_snes_button_label(buttons_text))
    if not button_names:
        raise argparse.ArgumentTypeError(f"No buttons in segment: {text}")

    if button_names == ["IDLE"]:
        return buttons_text, [], frames

    buttons: list[int] = []
    for name in button_names:
        if name not in SNES_BUTTON_NAME_TO_INDEX or SNES_BUTTON_NAME_TO_INDEX[name] is None:
            raise argparse.ArgumentTypeError(f"Unknown button name: {name}")
        buttons.append(SNES_BUTTON_NAME_TO_INDEX[name])
    label = "_".join(button_names).lower()
    return label, buttons, frames


def save_checkpoint(out_dir: Path, index: int, frame: int, label: str, obs, state_bytes: bytes) -> Path:
    png_path = out_dir / f"{index:02d}_{frame:05d}_{label}.png"
    state_path = out_dir / f"{index:02d}_{frame:05d}_{label}.state.gz"
    surf = pygame.surfarray.make_surface(obs.swapaxes(0, 1))
    pygame.image.save(surf, str(png_path))
    with gzip.open(state_path, "wb") as fh:
        fh.write(state_bytes)
    return png_path


def publish_named_state(state_name: str, state_bytes: bytes) -> Path:
    path = PROJECT_DIR / "custom_integrations" / GAME_ID / f"{state_name}.state"
    with path.open("wb") as raw_fh:
        with gzip.GzipFile(
            filename=f"{state_name}.state",
            mode="wb",
            fileobj=raw_fh,
            compresslevel=9,
            mtime=0,
        ) as fh:
            fh.write(state_bytes)
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Probe a short transition macro from a named state")
    parser.add_argument("--state", required=True, help="Starting named state")
    parser.add_argument(
        "--sequence",
        required=True,
        help="Comma-separated segments like RIGHT@30,IDLE@15,A@10",
    )
    parser.add_argument("--label", required=True, help="Output folder label")
    parser.add_argument(
        "--publish-state",
        help="Optional canonical state name to publish from the final checkpoint",
    )
    args = parser.parse_args(argv)

    segments = [parse_segment(part.strip()) for part in args.sequence.split(",") if part.strip()]
    out_dir = PROJECT_DIR / "debug_screens" / "transition_probe" / args.label
    out_dir.mkdir(parents=True, exist_ok=True)

    pygame.init()
    env = make_env(
        game=GAME_ID,
        state=args.state,
        game_dir=PROJECT_DIR,
        render_mode="rgb_array",
    )
    obs, info = env.reset()
    frame = 0
    rows: list[tuple[int, int, str, int]] = []

    save_checkpoint(out_dir, 0, frame, "reset", obs, env.em.get_state())
    rows.append((0, frame, "reset", 0))

    for index, (label, buttons, frames) in enumerate(segments, start=1):
        button_names = ["IDLE"] if not buttons else [name for name in label.upper().split("_") if name]
        action = action_from_snes_button_names(button_names, action_size=env.action_space.shape[0])

        for _ in range(frames):
            obs, reward, terminated, truncated, info = env.step(action)
            frame += 1
            if terminated or truncated:
                break

        save_checkpoint(out_dir, index, frame, label, obs, env.em.get_state())
        rows.append((index, frame, label, frames))
        if terminated or truncated:
            break

    with (out_dir / "checkpoints.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["index", "frame", "label", "held_frames"])
        writer.writerows(rows)

    if args.publish_state:
        path = publish_named_state(args.publish_state, env.em.get_state())
        print(path)

    env.close()
    pygame.quit()
    print(out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
