#!/usr/bin/env bash
set -euo pipefail
timeout --kill-after=10s 90s uv run --no-sync python snes/alttp/scripts/pin_probe.py \
  Dev_B9PowerOnA9_20261025 --doors --chests --tiles
