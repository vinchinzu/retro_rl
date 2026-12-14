"""Filesystem and integration constants for Uncharted Waters: New Horizons (SNES)."""

from __future__ import annotations

from pathlib import Path

from retro_harness.game_layout import game_paths

_paths = game_paths(__file__, "UnchartedWatersNewHorizons-Snes")
GAME_DIR: Path = _paths.game_dir
PROJECT_DIR: Path = GAME_DIR
REPO_ROOT: Path = _paths.repo_root
INTEGRATION: str = _paths.integration
GAME: str = INTEGRATION
GAME_ID: str = INTEGRATION
INTEGRATION_DIR: Path = _paths.integration_dir
RECORDINGS_DIR: Path = _paths.recordings_dir
ROMS_DIR: Path = _paths.roms_dir
DOCS_DIR: Path = _paths.docs_dir
MAPS_DIR: Path = GAME_DIR / "maps"
DATASETS_DIR: Path = GAME_DIR / "datasets"
TASKS_DIR: Path = GAME_DIR / "tasks"

DEFAULT_STATE = "Start"
CANONICAL_ROM_NAME = "uwnh.sfc"
REQUIRED_STATES: tuple[str, ...] = (
    "Start",
    "PortMenu_Lisbon",
    "Market_Lisbon_Buy",
    "Dialogue_Lisbon",
    "WorldMap_Near_Lisbon",
    "Harbor_Lisbon_Supply",
)

_SHARED_ZIP_NAME = "Uncharted Waters - New Horizons.zip"
_RETRO_SHARED_ZIP = REPO_ROOT / "roms" / "Super Nintendo" / _SHARED_ZIP_NAME
_SIBLING_SHARED_ZIP = REPO_ROOT / "Super Nintendo" / _SHARED_ZIP_NAME
SHARED_ROM_ZIP: Path = _RETRO_SHARED_ZIP if _RETRO_SHARED_ZIP.exists() else _SIBLING_SHARED_ZIP
