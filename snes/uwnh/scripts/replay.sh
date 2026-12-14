#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

STATE="${1:-Start}"
SCALE="${SCALE:-3}"

usage() {
  cat <<'EOF'
Usage:
  ./scripts/replay.sh STATE_NAME
  ./scripts/replay.sh Sail_Egypt
  SCALE=4 ./scripts/replay.sh WorldMap_Near_Lisbon

Loads the named state with a live RAM HUD showing port, position, resources.
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

cd "$PROJECT_DIR"
exec ./run_bot.sh replay --state "$STATE" --scale "$SCALE"
