"""Extract and link the shared ROM for Toys: Let the Toy Wars Begin! (SNES)."""

from __future__ import annotations

from retro_harness.repo import ensure_import_paths

ensure_import_paths()

from retro_harness.setup_rom_cli import main_setup_rom
from toys.paths import GAME_DIR, INTEGRATION, SHARED_ROM_ZIP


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
