"""Protagonist registry. Add ``characters/<name>.py`` and list it here."""

from __future__ import annotations

from ..campaign import Character
from .joao import JOAO

CHARACTERS: dict[str, Character] = {c.id: c for c in (JOAO,)}
