"""Shared constants and Ice Palace runner preset (delegates to ``alttp.routes.runtime``)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from alttp.paths import GAME_DIR
from alttp.routes.runtime import (
    DungeonRunner,
    ICE_PASS_TILES as _PASS_TILES,
    SessionCompat as _SessionCompat,
    commit_runner,
    compat_session as _compat,
    dir_chord as _dir_chord,
    load_state_file,
    make_alttp_env,
    s8 as _s8,
    save_state_file,
    steer_xy as _steer_xy,
    u16 as _u16,
)

RECORDING_DIR = GAME_DIR / "recordings" / "ice_palace_c10_dev"
BASE_PIN_STATE = GAME_DIR / "custom_integrations" / "Zelda3-Snes" / "IcePalaceEntry.state"
START_STATE = RECORDING_DIR / "ice_palace_dev_entry.state"
DEFAULT_JOBS = 4

ITEM_BOOMERANG = 2
ITEM_HOOKSHOT = 3
ITEM_BOMBS = 4
ITEM_FIRE_ROD = 6
ITEM_HAMMER = 12

ICE_BIG_KEY_MASK = 0x0040
CRYSTAL_5_MASK = 0x04


class _Runner(DungeonRunner):
    def __init__(self, env: Any) -> None:
        super().__init__(env, pass_tiles=_PASS_TILES, diagonal_astar=True, avoid_hazards=True)


def ensure_dev_start_state(*, force: bool = False) -> Path:
    """Create local dev entry state from ``IcePalaceEntry.state`` with post-Skull Woods NMG inventory."""
    if START_STATE.exists() and not force:
        return START_STATE
    env = make_alttp_env("NONE")
    try:
        env.reset()
        env.em.set_state(load_state_file(BASE_PIN_STATE))
        for addr, val in (
            (0x0FFF, 1), (0xF3CA, 0x40), (0xF3C5, 3), (0xF3CC, 0), (0xF379, 0xFC),
            (0xF36C, 80), (0xF36D, 80), (0xF36E, 128), (0xF36F, 0),
            (0xF366, 0), (0xF367, 0), (0xF37A, 0),
            (0xF340, 2), (0xF341, 1), (0xF342, 1), (0xF343, 10), (0xF345, 1),
            (0xF34A, 1), (0xF34B, 1), (0xF34E, 1), (0xF350, 0), (0xF351, 0),
            (0xF352, 0), (0xF353, 2), (0xF354, 2), (0xF355, 1), (0xF356, 1),
            (0xF357, 1), (0xF359, 2), (0xF35A, 1), (0xF35B, 0), (0xF377, 30),
        ):
            env.data.memory.assign(0x7E0000 + addr, "|u1", int(val) & 0xFF)
        save_state_file(START_STATE, bytes(env.em.get_state()))
    finally:
        env.close()
    return START_STATE


def _commit_runner(session: Any, fn: Callable[[DungeonRunner], str], label: str) -> tuple[str, int]:
    return commit_runner(
        session,
        fn,
        label,
        waits=(0, 6, 12, 18, 24, 36, 48),
        prefer_hp=True,
        runner_kwargs={"pass_tiles": _PASS_TILES, "diagonal_astar": True, "avoid_hazards": True},
    )
