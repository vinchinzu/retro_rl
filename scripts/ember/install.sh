#!/usr/bin/env bash
set -euo pipefail
kit=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
unit_dir=${XDG_CONFIG_HOME:-"$HOME/.config"}/systemd/user
install -d "$unit_dir"
/usr/bin/python - "$kit" "$unit_dir" <<'PY'
from pathlib import Path
import sys

kit, dest = map(Path, sys.argv[1:])
root = str(kit.parents[1]).replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%")
for name in ("ember.service", "ember.timer", "ember-fill.service", "ember-fill.timer"):
    (dest / name).write_text((kit / name).read_text().replace("@ROOT@", root))
PY
systemctl --user daemon-reload
systemctl --user enable --now ember.timer ember-fill.timer
