"""Filesystem and integration constants for Toys: Let the Toy Wars Begin! (SNES)."""

from __future__ import annotations

from retro_harness.game_layout import game_paths

_paths = game_paths(__file__, "Toys-Snes")
GAME_DIR = _paths.game_dir
REPO_ROOT = _paths.repo_root
INTEGRATION = _paths.integration
GAME = INTEGRATION
INTEGRATION_DIR = _paths.integration_dir
RECORDINGS_DIR = _paths.recordings_dir
ROMS_DIR = _paths.roms_dir
DOCS_DIR = _paths.docs_dir
STAGE1_STATE = "Stage1"
SHARED_ROM_ZIP = REPO_ROOT / "roms" / "Super Nintendo" / "Toys - Let the Toy Wars Begin!.zip"
