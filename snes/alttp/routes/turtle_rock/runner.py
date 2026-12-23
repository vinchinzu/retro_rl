"""Shared constants and Turtle Rock runner preset (delegates to ``alttp.routes.runtime``)."""

from __future__ import annotations

from typing import Any, Callable

from alttp.routes.runtime import (
    DEFAULT_PASS_TILES as _PASS_TILES,
    DungeonRunner as _Runner,
    SessionCompat as _SessionCompat,
    commit_runner,
    compat_session as _compat,
    dir_chord as _dir_chord,
    load_state_file,
    save_state_file,
    steer_xy as _steer_xy,
    u16 as _u16,
)

ITEM_BOW, ITEM_BOOMERANG, ITEM_HOOKSHOT, ITEM_BOMBS = 1, 2, 3, 4
ITEM_FIRE_ROD, ITEM_ICE_ROD, ITEM_LAMP, ITEM_HAMMER, ITEM_SOMARIA = 6, 7, 11, 12, 17
TROCK_BIG_KEY_MASK, CRYSTAL_7_MASK = 0x0008, 0x08


def _commit_runner(session: Any, fn: Callable[[_Runner], str], label: str) -> tuple[str, int]:
    return commit_runner(session, fn, label, waits=(0, 12, 24, 36, 52), prefer_hp=True)


def _ride_pipe(r: _Runner, tx: int, ty: int, push_dir: str, *, max_f: int = 560) -> tuple[int, int]:
    return r.ride_pipe(tx, ty, push_dir, max_f=max_f)
