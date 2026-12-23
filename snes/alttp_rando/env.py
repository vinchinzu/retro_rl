"""Emulator creation, safe WRAM access, and hashing for ALTTP Randomizer.

ALTTPR v31 patched ROMs are 2 MiB (or larger) expanded LoROM images with
expanded SRAM (typically 32 KiB vs vanilla 8 KiB). Loading them directly via
``retro_harness.fastcore`` (or ``libretro``) avoids mutating a single shared
``custom_integrations/`` symlink and lets multi-seed benchmarks run each seed
in an isolated subprocess (one snes9x instance per process).

Always read 128 KiB WRAM (``$7E0000-$7FFFFF``) through :func:`read_wram` so
differences in cart SRAM size never shift WRAM offsets.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from alttp.ram import (
    AlttpSnapshot,
    BG2_VOFS,
    CAMERA_X,
    DARK_WORLD_FLAG,
    DUNGEON_FLOOR,
    DUNGEON_ID,
    EQUIP_SWORD,
    FOLLOWER,
    INDOORS,
    LINK_ACTION,
    LINK_DIRECTION,
    LINK_HP,
    LINK_IFRAMES,
    LINK_ITEM_LAMP,
    LINK_LAYER,
    LINK_MAX_HP,
    LINK_X,
    LINK_Y,
    MODULE,
    NUM_KEYS,
    ROOM_ID,
    SCREEN_ID,
    SUBMODULE,
)

WRAM_SIZE = 0x20000  # 128 KiB ($7E0000-$7FFFFF)
_LEGACY_SRAM_OFFSET = 0x4000  # 0x2000 mirror + 0x2000 vanilla 8 KiB SRAM
# Cached frame-0 power-on state per ROM path for fastcore's in-process singleton,
# ensuring each make_rando_env() call begins from a clean power-on + blank SRAM.
_FASTCORE_POWERON_STATES: dict[Path, bytes] = {}


def compute_file_sha256(path: Path | str) -> str:
    """Return lowercase hex SHA-256 of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _make_render_retro_env(resolved: Path) -> Any:
    """Create a render-capable ``stable-retro`` env for an arbitrary ``.sfc`` ROM."""
    from retro_harness.env import link_rom_into_integration, make_env
    from alttp_rando.paths import INTEGRATION_DIR

    tmp_dir = tempfile.TemporaryDirectory(prefix="alttpr_render_")
    tmp_root = Path(tmp_dir.name)
    # Unique integration name per ROM hash avoids stable-retro path cache collisions.
    tag = hashlib.sha1(str(resolved).encode("utf-8")).hexdigest()[:8]
    game_name = f"ALTTPRandoPlay_{tag}-Snes"
    idir = tmp_root / "custom_integrations" / game_name
    idir.mkdir(parents=True, exist_ok=True)
    link_rom_into_integration(resolved, idir)
    for fname in ("data.json", "scenario.json"):
        src = INTEGRATION_DIR / fname
        if src.is_file():
            shutil.copy2(src, idir / fname)
    if not (idir / "data.json").is_file():
        (idir / "data.json").write_text('{"info": {}}\n', encoding="utf-8")
    if not (idir / "scenario.json").is_file():
        (idir / "scenario.json").write_text(
            '{"done": {"condition": "never"}, "reward": {"variables": {}}}\n',
            encoding="utf-8",
        )
    (idir / "metadata.json").write_text(
        json.dumps(
            {"default_state": "NONE", "whitelist": {"data.json": ["*"]}},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    env = make_env(game_name, None, tmp_root, render_mode="rgb_array")
    orig_close = env.close

    def _close_with_cleanup() -> None:
        try:
            orig_close()
        finally:
            tmp_dir.cleanup()

    env.close = _close_with_cleanup  # type: ignore[method-assign]
    env.rom_path = resolved  # type: ignore[attr-defined]
    return env


def make_rando_env(
    rom_path: Path | str,
    *,
    render: bool = False,
    skip_dsp: bool = True,
    backend: str | None = None,
) -> Any:
    """Create an emulator instance directly for any patched ALTTPR ``.sfc`` ROM.

    Uses ``retro_harness.fastcore`` (in-process compiled snes9x, one ROM per
    process) by default for headless runs, a temporary ``stable-retro``
    integration when ``render=True`` (same snes9x core, RGB frames + state
    compatibility), and ``retro_harness.libretro`` when explicitly requested.
    """
    resolved = Path(rom_path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"ALTTPR ROM not found: {resolved}")

    selected = (backend or os.environ.get("ALTTP_RANDO_BACKEND", "")).strip().lower()
    if selected in ("bsnes", "snes9x_libretro", "libretro", "mesen"):
        from retro_harness.libretro import make_libretro_env

        libretro_backend = "snes9x" if selected in ("snes9x_libretro", "libretro") else selected
        return make_libretro_env(resolved, backend=libretro_backend, render=render, audio=False)

    if render or selected in ("retro", "stable_retro"):
        return _make_render_retro_env(resolved)

    from retro_harness import fastcore

    if fastcore.available() and os.environ.get("FASTCORE", "1") != "0":
        env = fastcore.make_fast_env(
            resolved,
            render=False,
            idle_loop=0,
            skip_dsp=skip_dsp,
        )
        cached = _FASTCORE_POWERON_STATES.get(resolved)
        if cached is None:
            _FASTCORE_POWERON_STATES[resolved] = env.em.get_state()
        else:
            if not env.em.set_state(cached):
                raise RuntimeError(f"fastcore: failed to restore power-on state for {resolved}")
        return env

    return _make_render_retro_env(resolved)


def read_wram(env: Any) -> bytes:
    """Return a clean 128 KiB copy of SNES WRAM (``$7E0000-$7FFFFF``).

    Prefers direct ``env.wram`` (``FastEnv`` / ``LibretroEnv``) or
    ``env.data.memory.blocks[0x7E0000]`` (``stable-retro`` / ``FastEnv``), so
    expanded ALTTPR cart SRAM (32 KiB) never shifts WRAM indices.
    """
    wram_attr = getattr(env, "wram", None)
    if wram_attr is not None:
        raw = bytes(wram_attr)
        if len(raw) >= WRAM_SIZE:
            return raw[:WRAM_SIZE]

    data = getattr(env, "data", None)
    memory = getattr(data, "memory", None)
    blocks = getattr(memory, "blocks", None)
    if blocks is not None:
        try:
            block = blocks[0x7E0000]
            raw = bytes(block)
            if len(raw) >= WRAM_SIZE:
                return raw[:WRAM_SIZE]
        except Exception:
            pass

    get_ram = getattr(env, "get_ram", None)
    if callable(get_ram):
        arr = np.asarray(get_ram(), dtype=np.uint8)
        n = int(arr.size)
        if n >= WRAM_SIZE:
            # Bank $7E/$7F is always the final 128 KiB block in stable-retro's
            # address-sorted concatenation (0x000000 mirror, 0x700000 SRAM, 0x7E0000 WRAM).
            return arr[n - WRAM_SIZE : n].tobytes()
        if n >= _LEGACY_SRAM_OFFSET:
            out = bytearray(WRAM_SIZE)
            tail = arr[_LEGACY_SRAM_OFFSET:]
            out[: len(tail)] = tail.tobytes()
            return bytes(out)

    raise RuntimeError(f"Cannot read 128 KiB WRAM from env {type(env).__name__}")


def _u8(wram: bytes | bytearray | memoryview, addr: int) -> int:
    return int(wram[addr]) if 0 <= addr < len(wram) else 0


def _u16(wram: bytes | bytearray | memoryview, addr: int) -> int:
    if 0 <= addr and addr + 1 < len(wram):
        return int(wram[addr]) | (int(wram[addr + 1]) << 8)
    return 0


def read_snapshot_from_wram(wram: bytes | bytearray | memoryview) -> AlttpSnapshot:
    """Build an :class:`alttp.ram.AlttpSnapshot` directly from 128 KiB WRAM."""
    raw_sword = _u8(wram, EQUIP_SWORD)
    sword_level = 0 if raw_sword == 0xFF else raw_sword
    return AlttpSnapshot(
        game_mode=_u8(wram, MODULE),
        submodule=_u8(wram, SUBMODULE),
        room_id=_u16(wram, ROOM_ID),
        indoors=bool(_u8(wram, INDOORS)),
        screen_id=_u8(wram, SCREEN_ID),
        link_x=_u16(wram, LINK_X),
        link_y=_u16(wram, LINK_Y),
        link_direction=_u8(wram, LINK_DIRECTION),
        link_action=_u8(wram, LINK_ACTION),
        camera_x=_u16(wram, CAMERA_X),
        camera_y=_u16(wram, BG2_VOFS),
        dark_world=bool(_u8(wram, DARK_WORLD_FLAG)),
        sword_level=sword_level,
        lamp_level=_u8(wram, LINK_ITEM_LAMP),
        num_keys=_u8(wram, NUM_KEYS),
        follower=_u8(wram, FOLLOWER),
        dungeon_id=_u8(wram, DUNGEON_ID),
        floor=_u8(wram, DUNGEON_FLOOR),
        layer=_u8(wram, LINK_LAYER),
        hp=_u8(wram, LINK_HP),
        max_hp=_u8(wram, LINK_MAX_HP),
        iframes=_u8(wram, LINK_IFRAMES),
        knockback=_u8(wram, 0x0046),
    )


def read_env_snapshot(env: Any) -> AlttpSnapshot:
    """Read an :class:`alttp.ram.AlttpSnapshot` safely from any ALTTPR env."""
    return read_snapshot_from_wram(read_wram(env))


__all__ = [
    "WRAM_SIZE",
    "compute_file_sha256",
    "make_rando_env",
    "read_wram",
    "read_snapshot_from_wram",
    "read_env_snapshot",
]
