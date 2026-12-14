"""Extract and link the shared ROM for Uncharted Waters: New Horizons (SNES)."""

from __future__ import annotations

import sys
from pathlib import Path

_GAME_DIR = Path(__file__).resolve().parent.parent
_PARENT_DIR = _GAME_DIR.parent
if str(_PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(_PARENT_DIR))

try:
    from retro_harness.repo import ensure_import_paths

    ensure_import_paths()
except Exception:
    pass

from retro_harness.setup_rom_cli import main_setup_rom
from uwnh.paths import GAME_DIR, INTEGRATION, SHARED_ROM_ZIP


def main() -> None:
    """Wire the shared zip into this game's custom integration."""
    raise SystemExit(
        main_setup_rom(
            shared_zip=SHARED_ROM_ZIP,
            game_dir=GAME_DIR,
            integration_name=INTEGRATION,
        )
    )


if __name__ == "__main__":
    main()
