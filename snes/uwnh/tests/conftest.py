"""Ensure ``import uwnh`` works whether run standalone or inside ``retro/snes/uwnh``."""

from __future__ import annotations

import sys
from pathlib import Path

_GAME_DIR = Path(__file__).resolve().parent.parent
_PARENT_DIR = _GAME_DIR.parent
if str(_PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(_PARENT_DIR))
