"""Power-on environment boot, endpoint digest, and guarded Clean tape replay.

Matches the exact ``State.NONE`` + blank SRAM boot of ``audit_power_on.py`` so
verified prefix tapes (``clean_escape_20261002``, ``ember/01-rebuild-c9``)
replay bit-exact with zero state loads and zero RAM writes.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Callable, NoReturn

import numpy as np

from alttp.paths import INTEGRATION_DIR
from alttp.ram import (
    DARK_WORLD_FLAG,
    DUNGEON_FLOOR,
    DUNGEON_ID,
    EQUIP_SWORD,
    FOLLOWER,
    INDOORS,
    LINK_ABILITY,
    LINK_HP,
    LINK_ITEM_LAMP,
    LINK_LAYER,
    LINK_MAX_HP,
    LINK_X,
    LINK_Y,
    MODULE,
    NUM_KEYS,
    ROOM_ID,
    SCREEN_ID,
    SRAM_PROGRESS,
    SRAM_PROGRESS_FLAGS,
    SUBMODULE,
    wram_index,
)
from alttp.startup import build_blank_sram, build_boot_env, inject_sram_into_env

USA_ROM_SHA1 = "6d4f10a8b10e10dbe624cb23cf03b88bb8252973"
SNES_BUTTONS = 12
FPS = 60.0

# Additional ALttP WRAM offsets (high WRAM, mapped via wram_index).
PENDANTS_ADDR = 0xF374
CRYSTALS_ADDR = 0xF37A
BOOTS_ADDR = 0xF355
MAP_INDICATOR_ADDR = 0xF3C7
RUPEES_ADDR = 0xF362
BIG_KEY_ADDR = 0xF366
BOW_ADDR = 0xF340
BOOMERANG_ADDR = 0xF341
HOOKSHOT_ADDR = 0xF342
BOMBS_ADDR = 0xF343
HAMMER_ADDR = 0xF34B
MIRROR_ADDR = 0xF353
GLOVES_ADDR = 0xF354
FLIPPERS_ADDR = 0xF356
PEARL_ADDR = 0xF357

GAME_MODE_INDOORS = 0x07
GAME_MODE_OVERWORLD = 0x09
GAME_MODE_DEATH = 0x12
GAME_MODE_CREDITS = (0x19, 0x1A)


def rom_path() -> Path:
    return INTEGRATION_DIR / "rom.sfc"


def verify_rom_sha1(path: Path | None = None) -> tuple[str, bool]:
    """Return ``(sha1_hex, is_usa_vanilla)`` for the integration ROM."""
    target = path or rom_path()
    sha1 = hashlib.sha1(target.read_bytes()).hexdigest()
    return sha1, sha1 == USA_ROM_SHA1


def _u8(ram: np.ndarray, offset: int) -> int:
    idx = wram_index(offset)
    if 0 <= idx < len(ram):
        return int(ram[idx])
    return 0


def _u16(ram: np.ndarray, offset: int) -> int:
    idx = wram_index(offset)
    if 0 <= idx and idx + 1 < len(ram):
        return int(ram[idx]) | (int(ram[idx + 1]) << 8)
    return 0


def read_ram_summary(ram: Any) -> dict[str, Any]:
    """Read canonical ALttP RAM state fields from a ``get_ram()`` buffer."""
    buf = np.asarray(ram, dtype=np.uint8)
    room_id = _u16(buf, ROOM_ID)
    game_mode = _u8(buf, MODULE)
    submodule = _u8(buf, SUBMODULE)
    indoors = bool(_u8(buf, INDOORS))
    return {
        "game_mode": game_mode,
        "submodule": submodule,
        "has_control": game_mode in (GAME_MODE_INDOORS, GAME_MODE_OVERWORLD) and submodule == 0,
        "indoors": indoors,
        "room_id": room_id,
        "room_base_id": room_id & 0xFF,
        "screen_id": _u8(buf, SCREEN_ID),
        "dark_world": bool(_u8(buf, DARK_WORLD_FLAG)),
        "x": _u16(buf, LINK_X),
        "y": _u16(buf, LINK_Y),
        "layer": _u8(buf, LINK_LAYER),
        "floor": _u8(buf, DUNGEON_FLOOR),
        "dungeon_id": _u8(buf, DUNGEON_ID),
        "hp": _u8(buf, LINK_HP),
        "max_hp": _u8(buf, LINK_MAX_HP),
        "sword": _u8(buf, EQUIP_SWORD),
        "lamp": _u8(buf, LINK_ITEM_LAMP),
        "boots": _u8(buf, BOOTS_ADDR),
        "ability": _u8(buf, LINK_ABILITY),
        "keys": _u8(buf, NUM_KEYS),
        "pendants": _u8(buf, PENDANTS_ADDR),
        "crystals": _u8(buf, CRYSTALS_ADDR),
        "progress": _u8(buf, SRAM_PROGRESS),
        "progress_flags": _u8(buf, SRAM_PROGRESS_FLAGS),
        "map_indicator": _u8(buf, MAP_INDICATOR_ADDR),
        "follower": _u8(buf, FOLLOWER),
        "rupees": _u16(buf, RUPEES_ADDR),
        "big_key": _u16(buf, BIG_KEY_ADDR),
        "bow": _u8(buf, BOW_ADDR),
        "boomerang": _u8(buf, BOOMERANG_ADDR),
        "hookshot": _u8(buf, HOOKSHOT_ADDR),
        "bombs": _u8(buf, BOMBS_ADDR),
        "hammer": _u8(buf, HAMMER_ADDR),
        "mirror": _u8(buf, MIRROR_ADDR),
        "gloves": _u8(buf, GLOVES_ADDR),
        "flippers": _u8(buf, FLIPPERS_ADDR),
        "pearl": _u8(buf, PEARL_ADDR),
    }


def endpoint_digest(env: Any) -> str:
    """Deterministic SHA-256 of full WRAM buffer + emulator core snapshot."""
    ram = np.asarray(env.get_ram(), dtype=np.uint8)
    digest = hashlib.sha256()
    digest.update(ram.tobytes())
    em = getattr(env, "em", None)
    if em is not None and hasattr(em, "get_state"):
        digest.update(em.get_state())
    return digest.hexdigest()


def prepare_power_on_env(*, render_mode: str | None = "rgb_array") -> Any:
    """Boot ``Zelda3-Snes`` from ``State.NONE`` with blank SRAM before frame 1."""
    env = build_boot_env(state_name="NONE", render_mode=render_mode)
    env.reset()
    inject_sram_into_env(env, build_blank_sram())
    return env


def guard_clean_replay(
    env: Any,
    counters: dict[str, int] | None = None,
) -> Callable[[], None]:
    """Block all state loads and RAM writes on ``env`` during Clean playback."""
    counts = counters if counters is not None else {"state_loads": 0, "ram_writes": 0}
    counts.setdefault("state_loads", 0)
    counts.setdefault("ram_writes", 0)

    def block_load(*_args: Any, **_kwargs: Any) -> NoReturn:
        counts["state_loads"] += 1
        raise RuntimeError("Clean tape playback forbids state loads")

    def block_write(*_args: Any, **_kwargs: Any) -> NoReturn:
        counts["ram_writes"] += 1
        raise RuntimeError("Clean tape playback forbids RAM writes")

    patched: list[tuple[Any, str, Any]] = []
    orig_em = getattr(env, "em", None)
    orig_data = getattr(env, "data", None)

    if orig_em is not None:
        class _ReadOnlyEmulator:
            set_state = staticmethod(block_load)
            load_state = staticmethod(block_load)
            set_ram = staticmethod(block_write)

            def __getattr__(self, name: str) -> Any:
                return getattr(orig_em, name)

        env.em = _ReadOnlyEmulator()

    if orig_data is not None:
        orig_mem = getattr(orig_data, "memory", None)

        class _ReadOnlyMemory:
            assign = staticmethod(block_write)

            @property
            def blocks(self) -> Any:
                if orig_mem is None:
                    return {}
                return {
                    key: memoryview(block).toreadonly()
                    for key, block in orig_mem.blocks.items()
                }

            def __getattr__(self, name: str) -> Any:
                return getattr(orig_mem, name)

        class _ReadOnlyData:
            memory = _ReadOnlyMemory()
            set_value = staticmethod(block_write)

            def __getattr__(self, name: str) -> Any:
                return getattr(orig_data, name)

        env.data = _ReadOnlyData()

    for attr, blocker in (
        ("set_state", block_load),
        ("load_state", block_load),
        ("set_value", block_write),
        ("set_ram", block_write),
    ):
        existing = getattr(env, attr, None)
        if callable(existing):
            try:
                setattr(env, attr, blocker)
                patched.append((env, attr, existing))
            except (AttributeError, TypeError):
                pass

    def restore() -> None:
        for obj, attr, orig in patched:
            try:
                setattr(obj, attr, orig)
            except (AttributeError, TypeError):
                pass
        if orig_em is not None:
            env.em = orig_em
        if orig_data is not None:
            env.data = orig_data

    return restore


def normalize_actions(actions: Any) -> np.ndarray:
    """Validate and coerce an action array to contiguous ``int8`` ``(N, 12)``."""
    arr = np.ascontiguousarray(np.asarray(actions, dtype=np.int8))
    if arr.ndim != 2 or arr.shape[1] != SNES_BUTTONS:
        raise ValueError(f"actions must have shape (N, {SNES_BUTTONS}), got {arr.shape}")
    if len(arr) > 0 and not np.isin(arr, (0, 1)).all():
        raise ValueError("actions must contain binary 0/1 button states only")
    return arr


def load_actions_array(path: Path | str) -> np.ndarray:
    """Load SNES-12 actions from either ``actions`` (master) or ``buttons`` (legacy) NPZ."""
    with np.load(path, allow_pickle=False) as data:
        if "actions" in data.files:
            raw = data["actions"]
        elif "buttons" in data.files:
            raw = data["buttons"]
        else:
            raise KeyError(
                f"{path}: expected 'actions' or 'buttons' key, found {data.files}"
            )
    return normalize_actions(raw)


def tape_sha256(actions: np.ndarray) -> str:
    """Canonical SHA-256 of an ``int8 (N, 12)`` action array."""
    arr = normalize_actions(actions)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def replay_tape_chain(
    tape_path_or_actions: Path | str | np.ndarray,
    *,
    expected_endpoint_sha256: str | None = None,
    check_zero_deaths: bool = True,
    record_video: Path | None = None,
    env_factory: Callable[[], Any] | None = None,
    on_frame: Callable[[int, np.ndarray, Any], None] | None = None,
) -> dict[str, Any]:
    """Replay a tape from ``State.NONE`` + blank SRAM under strict load/write guards."""
    if isinstance(tape_path_or_actions, (str, Path)):
        actions = load_actions_array(tape_path_or_actions)
    else:
        actions = normalize_actions(tape_path_or_actions)

    digest_tape = tape_sha256(actions)
    rom_sha1 = USA_ROM_SHA1
    rom_vanilla = True
    if env_factory is None:
        rom_sha1, rom_vanilla = verify_rom_sha1()

    env = env_factory() if env_factory is not None else prepare_power_on_env()
    counters = {"state_loads": 0, "ram_writes": 0}
    restore = guard_clean_replay(env, counters)

    writer = None
    death_frames: list[int] = []
    damage_events: list[dict[str, Any]] = []
    transitions: list[dict[str, Any]] = []
    credits_reached = False
    min_hp: int | None = None
    prev_hp: int | None = None
    prev_loc: tuple[bool, int, bool] | None = None
    in_death = False

    try:
        if record_video is not None:
            from retro_harness.video import FrameVideoWriter, VideoCaptureConfig

            cfg = VideoCaptureConfig(scale=3, preset="veryfast")
            obs_shape = getattr(getattr(env, "observation_space", None), "shape", (224, 256, 3))
            h, w = int(obs_shape[0]), int(obs_shape[1])
            em = getattr(env, "em", None)
            audio_rate = (
                em.get_audio_rate() * cfg.fps / em.get_screen_rate()
                if em is not None and hasattr(em, "get_audio_rate")
                else None
            )
            writer = FrameVideoWriter(
                record_video,
                width=w,
                height=h,
                fps=cfg.fps,
                scale=cfg.scale,
                crf=cfg.crf,
                preset=cfg.preset,
                audio_rate=audio_rate,
                footer=cfg.footer,
                layout=cfg.layout,
            )

        for idx, action in enumerate(actions):
            step_out = env.step(action)
            obs = step_out[0] if isinstance(step_out, tuple) else step_out
            if writer is not None:
                em = getattr(env, "em", None)
                audio = em.get_audio() if em is not None and hasattr(em, "get_audio") else None
                writer.write(obs, audio=audio, action=action, frame_index=idx)

            ram = np.asarray(env.get_ram(), dtype=np.uint8)
            frame_no = idx + 1
            if on_frame is not None:
                on_frame(frame_no, ram, env)

            mode = int(ram[MODULE])
            sub = int(ram[SUBMODULE])
            indoors = bool(ram[INDOORS])
            hp = _u8(ram, LINK_HP)

            if mode in GAME_MODE_CREDITS:
                credits_reached = True

            is_dead = mode == GAME_MODE_DEATH or (
                mode in (GAME_MODE_INDOORS, GAME_MODE_OVERWORLD)
                and hp == 0
                and prev_hp is not None
                and prev_hp > 0
            )
            if is_dead and not in_death:
                death_frames.append(frame_no)
                in_death = True
            elif not is_dead and mode in (GAME_MODE_INDOORS, GAME_MODE_OVERWORLD) and hp > 0:
                in_death = False

            if mode in (GAME_MODE_INDOORS, GAME_MODE_OVERWORLD):
                if hp > 0:
                    min_hp = hp if min_hp is None else min(min_hp, hp)
                if prev_hp is not None and hp < prev_hp:
                    room_val = _u16(ram, ROOM_ID) if indoors else _u8(ram, SCREEN_ID)
                    damage_events.append({
                        "frame": frame_no,
                        "indoors": indoors,
                        "location": room_val,
                        "damage": prev_hp - hp,
                        "hp_after": hp,
                    })
                prev_hp = hp

                if sub == 0:
                    loc_id = _u16(ram, ROOM_ID) if indoors else _u8(ram, SCREEN_ID)
                    dw = bool(ram[DARK_WORLD_FLAG])
                    loc = (indoors, loc_id, dw)
                    if loc != prev_loc:
                        transitions.append({
                            "frame": frame_no,
                            "indoors": indoors,
                            "location": loc_id,
                            "dark_world": dw,
                            "x": _u16(ram, LINK_X),
                            "y": _u16(ram, LINK_Y),
                            "hp": hp,
                        })
                        prev_loc = loc

        if writer is not None:
            writer.close()

        final_state = read_ram_summary(env.get_ram())
        actual_endpoint = endpoint_digest(env)
    finally:
        restore()
        env.close()

    endpoint_matches = (
        True if expected_endpoint_sha256 is None else actual_endpoint == expected_endpoint_sha256
    )
    deaths_ok = (len(death_frames) == 0) if check_zero_deaths else True
    success = bool(
        rom_vanilla
        and counters["state_loads"] == 0
        and counters["ram_writes"] == 0
        and deaths_ok
        and endpoint_matches
    )
    return {
        "success": success,
        "rom_sha1": rom_sha1,
        "rom_vanilla": rom_vanilla,
        "tape_sha256": digest_tape,
        "total_frames": int(len(actions)),
        "state_loads": counters["state_loads"],
        "ram_writes": counters["ram_writes"],
        "deaths": len(death_frames),
        "death_frames": death_frames,
        "min_hp": min_hp,
        "damage_count": len(damage_events),
        "damage_events": damage_events,
        "credits_reached": credits_reached,
        "endpoint_sha256": actual_endpoint,
        "endpoint_matches": endpoint_matches,
        "final_state": final_state,
        "transitions": transitions,
    }


__all__ = [
    "FPS",
    "GAME_MODE_CREDITS",
    "GAME_MODE_DEATH",
    "GAME_MODE_INDOORS",
    "GAME_MODE_OVERWORLD",
    "SNES_BUTTONS",
    "USA_ROM_SHA1",
    "endpoint_digest",
    "guard_clean_replay",
    "load_actions_array",
    "normalize_actions",
    "prepare_power_on_env",
    "read_ram_summary",
    "replay_tape_chain",
    "rom_path",
    "tape_sha256",
    "verify_rom_sha1",
]
