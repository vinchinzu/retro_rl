#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PARENT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
GRANDPARENT_DIR="$(cd "$PARENT_DIR/.." && pwd)"

VENV_CANDIDATES=(
    "$GRANDPARENT_DIR/.venv/bin/python"
    "$PARENT_DIR/.venv/bin/python"
    "$GRANDPARENT_DIR/retro/.venv/bin/python"
)

VENV_PYTHON=""
for candidate in "${VENV_CANDIDATES[@]}"; do
    if [[ -x "$candidate" ]]; then
        VENV_PYTHON="$candidate"
        break
    fi
done

if [[ -z "$VENV_PYTHON" ]]; then
    echo "No virtual environment found. Run ./setup.sh from the retro monorepo root."
    exit 1
fi

if [[ "${HEADLESS:-}" == "1" ]]; then
    export SDL_VIDEODRIVER="dummy"
    export SDL_AUDIODRIVER="dummy"
    export SDL_SOFTWARE_RENDERER="1"
    export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-offscreen}"
elif [[ -z "${SDL_VIDEODRIVER:-}" ]]; then
    if [[ -n "${WAYLAND_DISPLAY:-}" ]]; then
        export SDL_VIDEODRIVER="wayland"
    else
        export SDL_VIDEODRIVER="x11"
    fi
fi

# Keep controller input live even when Hyprland/Wayland focus gets weird.
export SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS="${SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS:-1}"

# Ensure both `retro_harness` and `import uwnh` resolve whether running
# under retro/snes/uwnh/ or standalone in snes_editor/uwnh/.
EXTRA_PATH="${PARENT_DIR}"
if [[ -d "$GRANDPARENT_DIR/retro_harness" ]]; then
    EXTRA_PATH="${GRANDPARENT_DIR}:${EXTRA_PATH}"
elif [[ -d "$GRANDPARENT_DIR/retro/retro_harness" ]]; then
    EXTRA_PATH="${GRANDPARENT_DIR}/retro:${EXTRA_PATH}"
fi
export PYTHONPATH="${EXTRA_PATH}:${PYTHONPATH:-}"

# Allow an explicit script as first arg, e.g.: ./run_bot.sh scripts/watch_sail.py [args...]
if [[ $# -gt 0 && "$1" == *.py ]]; then
    TARGET="$1"; shift
    exec "$VENV_PYTHON" "$TARGET" "$@"
fi

exec "$VENV_PYTHON" -m uwnh "$@"
