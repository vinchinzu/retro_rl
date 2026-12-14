#!/usr/bin/env bash
set -euo pipefail
timeout --kill-after=15s 55m uv run --no-sync pytest snes/chrono_trigger/tests -m rom -q
