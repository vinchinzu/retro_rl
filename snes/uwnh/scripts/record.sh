#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

FROM_STATE="${FROM_STATE:-}"
SAVE_NAME="${SAVE_NAME:-}"
NOTE="${NOTE:-}"
SCALE="${SCALE:-3}"
ANCHOR="${ANCHOR:-}"
TASK_ACTION="${TASK_ACTION:-}"

DEFAULT_NOTE="Move to the target screen, wait until it is stable, then press F6 to save."

apply_anchor() {
  case "$1" in
    after-big-ship)
      [[ -n "$FROM_STATE" ]] || FROM_STATE="Shipyard_Lisbon_AfterBigShip"
      [[ -n "$SAVE_NAME" ]] || SAVE_NAME="AfterBigShip_Working"
      [[ -n "$NOTE" ]] || NOTE="Leave the Lisbon shipyard after buying the Carrack, navigate to the target screen, wait until it is stable, then press F6 to save."
      ;;
    after-big-ship-working)
      [[ -n "$FROM_STATE" ]] || FROM_STATE="AfterBigShip_Working"
      [[ -n "$SAVE_NAME" ]] || SAVE_NAME="AfterBigShip_PriceProbe"
      [[ -n "$NOTE" ]] || NOTE="From the current AfterBigShip_Working anchor, navigate to the target screen, wait until it is stable, then press F6 to save."
      ;;
    "")
      ;;
    *)
      echo "Unknown anchor preset: $1" >&2
      echo "Known anchors: after-big-ship, after-big-ship-working" >&2
      exit 2
      ;;
  esac
}

apply_input_defaults() {
  export SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS="${SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS:-1}"
}

usage() {
  cat <<'EOF'
Usage:
  ./scripts/record.sh
  ./scripts/record.sh SAVE_NAME
  ./scripts/record.sh FROM_STATE SAVE_NAME
  ./scripts/record.sh --from-state STATE --save NAME [--note TEXT] [--scale N]
  ./scripts/record.sh --anchor NAME [SAVE_NAME]
  ./scripts/record.sh --task ACTION [FROM_STATE] [SAVE_STATE]

Defaults can also be provided with env vars:
  FROM_STATE, SAVE_NAME, NOTE, SCALE, ANCHOR, TASK_ACTION

Anchor presets:
  after-big-ship          Shipyard_Lisbon_AfterBigShip -> default save AfterBigShip_Working
  after-big-ship-working  AfterBigShip_Working -> default save AfterBigShip_PriceProbe

Task mode:
  --task ACTION           Record tasks/ACTION.json through record_menu_sequence.py
                          SAVE_NAME becomes the optional final named state written on F6
EOF
}

POSITIONAL=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --from-state)
      FROM_STATE="$2"
      shift 2
      ;;
    --anchor)
      ANCHOR="$2"
      shift 2
      ;;
    --task)
      TASK_ACTION="$2"
      shift 2
      ;;
    --save|--to-state|--output)
      SAVE_NAME="$2"
      shift 2
      ;;
    --save-state)
      SAVE_NAME="$2"
      shift 2
      ;;
    --note)
      NOTE="$2"
      shift 2
      ;;
    --scale)
      SCALE="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      while [[ $# -gt 0 ]]; do
        POSITIONAL+=("$1")
        shift
      done
      ;;
    -*)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
    *)
      POSITIONAL+=("$1")
      shift
      ;;
  esac
done

case "${#POSITIONAL[@]}" in
  0)
    ;;
  1)
    SAVE_NAME="${POSITIONAL[0]}"
    ;;
  2)
    FROM_STATE="${POSITIONAL[0]}"
    SAVE_NAME="${POSITIONAL[1]}"
    ;;
  *)
    echo "Too many positional arguments." >&2
    usage >&2
    exit 2
    ;;
esac

if [[ -n "$TASK_ACTION" && "${#POSITIONAL[@]}" -eq 1 && -z "$FROM_STATE" ]]; then
  FROM_STATE="$SAVE_NAME"
  SAVE_NAME=""
fi

apply_anchor "$ANCHOR"

[[ -n "$FROM_STATE" ]] || FROM_STATE="Start"
[[ -n "$SAVE_NAME" ]] || SAVE_NAME="Start_Working"
[[ -n "$NOTE" ]] || NOTE="$DEFAULT_NOTE"

cd "$PROJECT_DIR"
apply_input_defaults

if [[ -n "$TASK_ACTION" ]]; then
  CMD=(
    ./run_bot.sh scripts/record_menu_sequence.py
    --action "$TASK_ACTION"
    --state "$FROM_STATE"
  )
  if [[ -n "$NOTE" && "$NOTE" != "$DEFAULT_NOTE" ]]; then
    CMD+=(--note "$NOTE")
  fi
  if [[ -n "$SAVE_NAME" && "$SAVE_NAME" != "Start_Working" ]]; then
    CMD+=(--save-state "$SAVE_NAME")
  fi
  exec "${CMD[@]}"
fi

exec ./run_bot.sh capture-state \
  --from-state "$FROM_STATE" \
  --save "$SAVE_NAME" \
  --note "$NOTE" \
  --scale "$SCALE"
