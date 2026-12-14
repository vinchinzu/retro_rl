#!/usr/bin/env bash
set -euo pipefail
exec /usr/bin/python "$(dirname -- "${BASH_SOURCE[0]}")/schedule.py" launch "$@"
