#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

usage() {
  cat <<'EOF'
Usage:
  ./scripts/inspect.sh STATE_NAME       # inspect one state
  ./scripts/inspect.sh --all            # inspect all states

Loads a state headlessly and prints confirmed RAM fields + port info.
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

cd "$PROJECT_DIR"

if [[ "${1:-}" == "--all" ]]; then
  for state_file in custom_integrations/UnchartedWatersNewHorizons-Snes/*.state; do
    state="$(basename "$state_file" .state)"
    echo ""
    ./run_bot.sh inspect "$state" 2>/dev/null || echo "  (failed to load $state)"
    echo "---"
  done
else
  exec ./run_bot.sh inspect "${1:?STATE_NAME required}"
fi
