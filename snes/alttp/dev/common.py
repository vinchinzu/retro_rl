"""Shared development-only environment helpers for ALttP (snes9x + lsnes)."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

from alttp.paths import GAME, GAME_DIR
from alttp.ram import read_inventory, read_snapshot
from retro_harness.actions import idle_action
from retro_harness.env import make_env, read_state_bytes, write_state_bytes

BACKENDS = ("snes9x", "lsnes")
REGIONS = ("us", "jp")
BACKEND_ENV = "RETRO_ALTTP_BACKEND"


def emulator_backend(recorded: str | None = None) -> str:
    backend = os.environ.get(BACKEND_ENV) or recorded or "snes9x"
    if backend not in BACKENDS:
        raise ValueError(f"unknown ALttP backend {backend!r}; choose from {BACKENDS}")
    return backend


def make_dev_env(
    *,
    backend: str | None = None,
    region: str = "us",
    movie: Path | None = None,
    state: str = "NONE",
    rom: Path | None = None,
) -> Any:
    """Create an ALttP emulator env on either snes9x (stable-retro) or native lsnes."""
    selected = backend or emulator_backend()
    reg = region.lower()
    if reg not in REGIONS:
        raise ValueError(f"unknown ALttP region {region!r}; choose from {REGIONS}")
    if selected == "lsnes":
        from alttp.dev.lsnes import LsnesEnv

        return LsnesEnv(region=reg, rom=rom, movie=movie)
    if selected != "snes9x":
        raise ValueError(f"unknown ALttP backend {selected!r}; choose from {BACKENDS}")
    if movie is not None:
        raise ValueError("snes9x backend does not support native lsnes movie playback")
    if reg != "us":
        raise ValueError("snes9x integration Zelda3-Snes only ships the US ROM; use backend='lsnes' for JP")
    if rom is not None:
        raise ValueError("snes9x backend uses the registered Zelda3-Snes ROM; omit rom")
    return make_env(GAME, state, GAME_DIR, render_mode="rgb_array")


def endpoint_digest(env: Any) -> str:
    """Hash core state without lsnes movie history or save-file metadata."""
    native_digest = getattr(env, "snapshot_digest", None)
    return native_digest() if native_digest else hashlib.sha256(env.em.get_state()).hexdigest()


def state_backend(state: bytes) -> str:
    """Choose the core for a worker receiving serialized state bytes."""
    return "lsnes" if state.startswith(b"PK\x03\x04") else "snes9x"


def rollout_jobs(backend: str, requested: int = 0) -> int:
    """Use a small default pool for the process-backed native emulator."""
    return requested or (2 if backend == "lsnes" else max(1, (os.cpu_count() or 8) - 4))


def load_dev_state(env: Any, source: Path | str) -> None:
    state = read_state_bytes(source)
    recorded = state_backend(state)
    backend = getattr(env, "backend", "snes9x")
    if recorded != backend:
        raise ValueError(f"{source} belongs to {recorded}; select that backend to load it")
    env.em.set_state(state)


def save_dev_state(env: Any, path: Path) -> Path:
    """Write the current emulator state to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    write_state_bytes(path, env.em.get_state())
    return path


def boot_from_state(env: Any, source: Path, *, settle_frames: int = 5) -> Any:
    """Reset, load a save state, and idle a few frames."""
    env.reset()
    load_dev_state(env, source)
    snap = read_snapshot(env.get_ram())
    for _ in range(settle_frames):
        env.step(idle_action())
        snap = read_snapshot(env.get_ram())
    return snap


def state_summary(env: Any, *, frame: int = 0) -> dict[str, object]:
    """Compact room/inventory snapshot for probe reports."""
    ram = env.get_ram()
    snap = read_snapshot(ram)
    inv = read_inventory(ram)
    return {
        "frame": frame,
        "backend": getattr(env, "backend", "snes9x"),
        "mode": snap.game_mode,
        "sub": snap.submodule,
        "indoors": snap.indoors,
        "darkWorld": snap.dark_world,
        "roomIdHex": f"0x{snap.room_id:04X}",
        "screenIdHex": f"0x{snap.screen_id:02X}",
        "linkX": snap.link_x,
        "linkY": snap.link_y,
        "hp": f"{inv.hp}/{inv.max_hp}",
        "sword": inv.sword,
        "lamp": inv.lamp,
        "pendantsHex": f"0x{inv.pendants:02X}",
        "crystalsHex": f"0x{inv.crystals:02X}",
        "follower": snap.follower,
        "developmentOnly": True,
    }
