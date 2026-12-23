"""Direct libretro driver for SNES Battle Clash using snes9x_fast_libretro.so.

`stable-retro`'s Python wrapper only exposes the standard 12-button SNES joypad
and omits Super Scope input. This module drives the repository's existing
`retro_harness/fastcore/snes9x_fast_libretro.so` directly via the standard
libretro C API, exposing:

- Port 0: SNES Joypad (12-bit mask)
- Port 1: SNES Super Scope (`device=260` from SET_CONTROLLER_INFO)
  - Relative pointer deltas queried on `(port=1, device=260, index=0, id=0|1)`
  - Trigger/Cursor/Turbo/Pause queried on `(port=1, device=4, index=0, id=2..5)`
- Full 128 KB WRAM access (`RETRO_MEMORY_SYSTEM_RAM`)
- Save/load state (`retro_serialize` / `retro_unserialize`)
- Headless fast-stepping (`fs_set_render(0)`) and RGB frame capture (`fs_set_render(1)`)
"""

from __future__ import annotations

import ctypes
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORE_PATH = REPO_ROOT / "retro_harness" / "fastcore" / "snes9x_fast_libretro.so"
DEFAULT_ROM_PATH = Path(__file__).resolve().parent / "roms" / "Battle Clash.smc"

# Libretro constants
RETRO_ENVIRONMENT_GET_CAN_DUPE = 3
RETRO_ENVIRONMENT_GET_SYSTEM_DIRECTORY = 9
RETRO_ENVIRONMENT_SET_PIXEL_FORMAT = 10
RETRO_ENVIRONMENT_SET_ROTATION = 14
RETRO_ENVIRONMENT_GET_VARIABLE = 15
RETRO_ENVIRONMENT_SET_CONTROLLER_INFO = 35
RETRO_ENVIRONMENT_SET_SERIALIZATION_QUIRKS = 44
RETRO_ENVIRONMENT_SET_MEMORY_MAPS = 65572

RETRO_PIXEL_FORMAT_0RGB1555 = 0
RETRO_PIXEL_FORMAT_XRGB8888 = 1
RETRO_PIXEL_FORMAT_RGB565 = 2

RETRO_MEMORY_SYSTEM_RAM = 2

RETRO_DEVICE_JOYPAD = 1
RETRO_DEVICE_LIGHTGUN = 4
RETRO_DEVICE_SUPER_SCOPE = (1 << 8) | RETRO_DEVICE_LIGHTGUN  # 260

# Joypad bit positions (matches libretro SNES joypad IDs 0..11)
BTN_B = 1 << 0
BTN_Y = 1 << 1
BTN_SELECT = 1 << 2
BTN_START = 1 << 3
BTN_UP = 1 << 4
BTN_DOWN = 1 << 5
BTN_LEFT = 1 << 6
BTN_RIGHT = 1 << 7
BTN_A = 1 << 8
BTN_X = 1 << 9
BTN_L = 1 << 10
BTN_R = 1 << 11

# Lightgun / Super Scope IDs queried by Snes9x 1.54.1
LG_ID_X = 0
LG_ID_Y = 1
LG_ID_TRIGGER = 2
LG_ID_CURSOR = 3
LG_ID_TURBO = 4
LG_ID_PAUSE = 5

# Screen bounds in SNES standard 256x224 mode
SCREEN_W = 256
SCREEN_H = 224


class _RetroControllerDescription(ctypes.Structure):
    _fields_ = [("desc", ctypes.c_char_p), ("id", ctypes.c_uint)]


class _RetroControllerInfo(ctypes.Structure):
    _fields_ = [
        ("types", ctypes.POINTER(_RetroControllerDescription)),
        ("num_types", ctypes.c_uint),
    ]


class _RetroGameInfo(ctypes.Structure):
    _fields_ = [
        ("path", ctypes.c_char_p),
        ("data", ctypes.c_void_p),
        ("size", ctypes.c_size_t),
        ("meta", ctypes.c_char_p),
    ]


_ENV_CB = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_uint, ctypes.c_void_p)
_VIDEO_CB = ctypes.CFUNCTYPE(
    None, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_size_t
)
_AUDIO_CB = ctypes.CFUNCTYPE(None, ctypes.c_int16, ctypes.c_int16)
_AUDIO_BATCH_CB = ctypes.CFUNCTYPE(
    ctypes.c_size_t, ctypes.POINTER(ctypes.c_int16), ctypes.c_size_t
)
_POLL_CB = ctypes.CFUNCTYPE(None)
_INPUT_CB = ctypes.CFUNCTYPE(
    ctypes.c_int16, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint
)


@dataclass(frozen=True)
class ScopeAction:
    """Single-frame input for Battle Clash (Port 0 joypad + Port 1 Super Scope)."""

    dx: int = 0
    dy: int = 0
    trigger: int = 0
    cursor: int = 0
    turbo: int = 0
    pause: int = 0
    joypad: int = 0

    def to_tuple(self) -> tuple[int, int, int, int, int, int, int]:
        return (
            int(self.dx),
            int(self.dy),
            int(bool(self.trigger)),
            int(bool(self.cursor)),
            int(bool(self.turbo)),
            int(bool(self.pause)),
            int(self.joypad) & 0x0FFF,
        )

    @classmethod
    def from_tuple(cls, t: tuple[int, ...]) -> "ScopeAction":
        if len(t) == 6:
            dx, dy, trig, cur, turb, pause = t
            joy = 0
        else:
            dx, dy, trig, cur, turb, pause, joy = t[:7]
        return cls(
            dx=int(dx),
            dy=int(dy),
            trigger=int(bool(trig)),
            cursor=int(bool(cur)),
            turbo=int(bool(turb)),
            pause=int(bool(pause)),
            joypad=int(joy) & 0x0FFF,
        )


def _decode_frame(
    data_ptr: int, width: int, height: int, pitch: int, pixel_fmt: int
) -> np.ndarray:
    """Decode libretro framebuffer into (height, width, 3) uint8 RGB array."""
    raw = ctypes.string_at(data_ptr, pitch * height)
    if pixel_fmt == RETRO_PIXEL_FORMAT_XRGB8888:
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(height, pitch)
        pixels = arr[:, : width * 4].reshape(height, width, 4)
        # Little-endian XRGB8888 is stored in memory as B, G, R, X
        return pixels[:, :, [2, 1, 0]].copy()
    if pixel_fmt == RETRO_PIXEL_FORMAT_RGB565:
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(height, pitch)
        u16 = np.frombuffer(arr[:, : width * 2].tobytes(), dtype=np.uint16).reshape(
            height, width
        )
        r = ((u16 >> 11) & 0x1F) * 255 // 31
        g = ((u16 >> 5) & 0x3F) * 255 // 63
        b = (u16 & 0x1F) * 255 // 31
        return np.stack([r, g, b], axis=-1).astype(np.uint8)
    # RETRO_PIXEL_FORMAT_0RGB1555
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(height, pitch)
    u16 = np.frombuffer(arr[:, : width * 2].tobytes(), dtype=np.uint16).reshape(
        height, width
    )
    r = ((u16 >> 10) & 0x1F) * 255 // 31
    g = ((u16 >> 5) & 0x1F) * 255 // 31
    b = (u16 & 0x1F) * 255 // 31
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


class SuperScopeEnv:
    """Deterministic SNES libretro runner with Port 1 Super Scope support.

    Note: Snes9x stores emulation state in C globals inside the loaded `.so`,
    so keep at most one live instance per process.
    """

    def __init__(
        self,
        rom_path: Path | str = DEFAULT_ROM_PATH,
        core_path: Path | str = DEFAULT_CORE_PATH,
        *,
        render: bool = True,
        smp_idle_skip: bool = True,
        skip_dsp: bool = False,
        capture_audio: bool = False,
    ) -> None:
        self.rom_path = Path(rom_path).resolve()
        self.core_path = Path(core_path).resolve()
        if not self.rom_path.exists():
            raise FileNotFoundError(f"ROM not found: {self.rom_path}")
        if not self.core_path.exists():
            raise FileNotFoundError(f"Libretro core not found: {self.core_path}")

        self._lib = ctypes.CDLL(str(self.core_path))
        self._bind_symbols()

        self._sysdir_buf = ctypes.create_string_buffer(str(self.rom_path.parent).encode())
        self._pixel_fmt = RETRO_PIXEL_FORMAT_RGB565
        self._controller_info: dict[int, list[tuple[str, int]]] = {}
        self._frame: np.ndarray | None = None
        self._frame_dims: tuple[int, int, int] = (SCREEN_W, SCREEN_H, 0)
        self._render_enabled = bool(render)
        self._capture_audio = bool(capture_audio)
        self._audio_chunks: list[bytes] = []
        self._closed = False

        # Current frame input state
        self._joypad: int = 0
        self._dx: int = 0
        self._dy: int = 0
        self._trigger: int = 0
        self._cursor: int = 0
        self._turbo: int = 0
        self._pause: int = 0

        # Tracked logical cursor for convenience (sync with verified RAM addrs if needed)
        self.cursor_x: int = 0
        self.cursor_y: int = 0
        self.frame_count: int = 0
        self.loads: int = 0
        self.ram_writes: int = 0

        # Keep callback objects alive for the lifetime of the env
        self._cb_env = _ENV_CB(self._on_env)
        self._cb_vid = _VIDEO_CB(self._on_video)
        self._cb_aud = _AUDIO_CB(self._on_audio)
        self._cb_audb = _AUDIO_BATCH_CB(self._on_audio_batch)
        self._cb_poll = _POLL_CB(self._on_poll)
        self._cb_in = _INPUT_CB(self._on_input)

        self._lib.retro_set_environment(self._cb_env)
        self._lib.retro_set_video_refresh(self._cb_vid)
        self._lib.retro_set_audio_sample(self._cb_aud)
        self._lib.retro_set_audio_sample_batch(self._cb_audb)
        self._lib.retro_set_input_poll(self._cb_poll)
        self._lib.retro_set_input_state(self._cb_in)
        self._lib.retro_init()

        self._rom_bytes = self.rom_path.read_bytes()
        self._rom_buf = ctypes.create_string_buffer(self._rom_bytes, len(self._rom_bytes))
        self._game_info = _RetroGameInfo(
            path=str(self.rom_path).encode(),
            data=ctypes.cast(self._rom_buf, ctypes.c_void_p),
            size=len(self._rom_bytes),
            meta=None,
        )
        if not self._lib.retro_load_game(ctypes.byref(self._game_info)):
            raise RuntimeError(f"retro_load_game failed for {self.rom_path}")

        self.superscope_device_id = self._detect_superscope_id()
        self._lib.retro_set_controller_port_device(0, RETRO_DEVICE_JOYPAD)
        self._lib.retro_set_controller_port_device(1, self.superscope_device_id)

        self._wram_ptr = self._lib.retro_get_memory_data(RETRO_MEMORY_SYSTEM_RAM)
        self._wram_size = int(self._lib.retro_get_memory_size(RETRO_MEMORY_SYSTEM_RAM))
        if not self._wram_ptr or self._wram_size != 0x20000:
            raise RuntimeError(
                f"Unexpected WRAM pointer/size: ptr={self._wram_ptr} size={self._wram_size}"
            )
        wram_arr_type = ctypes.c_uint8 * self._wram_size
        self._wram_arr = wram_arr_type.from_address(self._wram_ptr)
        self._wram_view = memoryview(self._wram_arr).cast("B")

        self._has_fs_render = hasattr(self._lib, "fs_set_render")
        if hasattr(self._lib, "fs_set_smp_idle_skip"):
            self._lib.fs_set_smp_idle_skip(1 if smp_idle_skip else 0)
        if hasattr(self._lib, "fs_set_skip_dsp"):
            self._lib.fs_set_skip_dsp(1 if skip_dsp else 0)
        self.set_render(render)

        self._state_size = int(self._lib.retro_serialize_size())
        self.reset()

    def _bind_symbols(self) -> None:
        lib = self._lib
        lib.retro_load_game.argtypes = [ctypes.POINTER(_RetroGameInfo)]
        lib.retro_load_game.restype = ctypes.c_bool
        lib.retro_set_controller_port_device.argtypes = [ctypes.c_uint, ctypes.c_uint]
        lib.retro_get_memory_data.argtypes = [ctypes.c_uint]
        lib.retro_get_memory_data.restype = ctypes.c_void_p
        lib.retro_get_memory_size.argtypes = [ctypes.c_uint]
        lib.retro_get_memory_size.restype = ctypes.c_size_t
        lib.retro_serialize_size.restype = ctypes.c_size_t
        lib.retro_serialize.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.retro_serialize.restype = ctypes.c_bool
        lib.retro_unserialize.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.retro_unserialize.restype = ctypes.c_bool
        if hasattr(lib, "fs_set_render"):
            lib.fs_set_render.argtypes = [ctypes.c_int]
        if hasattr(lib, "fs_set_smp_idle_skip"):
            lib.fs_set_smp_idle_skip.argtypes = [ctypes.c_int]
        if hasattr(lib, "fs_set_skip_dsp"):
            lib.fs_set_skip_dsp.argtypes = [ctypes.c_int]

    def _detect_superscope_id(self) -> int:
        for name, dev_id in self._controller_info.get(1, []):
            if "scope" in name.lower():
                return dev_id
        return RETRO_DEVICE_SUPER_SCOPE

    def _on_env(self, cmd: int, data: int | None) -> bool:
        if cmd == RETRO_ENVIRONMENT_SET_PIXEL_FORMAT and data:
            self._pixel_fmt = int(
                ctypes.cast(data, ctypes.POINTER(ctypes.c_uint)).contents.value
            )
            return True
        if cmd == RETRO_ENVIRONMENT_GET_SYSTEM_DIRECTORY and data:
            ctypes.cast(data, ctypes.POINTER(ctypes.c_void_p))[0] = ctypes.cast(
                self._sysdir_buf, ctypes.c_void_p
            )
            return True
        if cmd == RETRO_ENVIRONMENT_GET_CAN_DUPE and data:
            ctypes.cast(data, ctypes.POINTER(ctypes.c_bool))[0] = True
            return True
        if cmd == RETRO_ENVIRONMENT_GET_VARIABLE:
            return False
        if cmd == RETRO_ENVIRONMENT_SET_CONTROLLER_INFO and data:
            arr = ctypes.cast(data, ctypes.POINTER(_RetroControllerInfo))
            for port in range(2):
                entry = arr[port]
                if not entry.types or entry.num_types == 0:
                    break
                items: list[tuple[str, int]] = []
                for idx in range(entry.num_types):
                    desc = entry.types[idx]
                    label = desc.desc.decode("utf-8", "replace") if desc.desc else ""
                    items.append((label, int(desc.id)))
                self._controller_info[port] = items
            return True
        if cmd in (
            RETRO_ENVIRONMENT_SET_ROTATION,
            RETRO_ENVIRONMENT_SET_SERIALIZATION_QUIRKS,
            RETRO_ENVIRONMENT_SET_MEMORY_MAPS,
        ):
            return True
        return False

    def _on_video(self, data: int | None, width: int, height: int, pitch: int) -> None:
        if not self._render_enabled or not data:
            return
        self._frame_dims = (int(width), int(height), int(pitch))
        self._frame = _decode_frame(
            int(data), int(width), int(height), int(pitch), self._pixel_fmt
        )

    def _on_audio(self, _left: int, _right: int) -> None:
        pass

    def _on_audio_batch(self, data: Any, frames: int) -> int:
        if self._capture_audio and data and frames > 0:
            self._audio_chunks.append(ctypes.string_at(data, int(frames) * 4))
        return frames

    def drain_audio(self) -> np.ndarray | None:
        """Return buffered stereo int16 PCM samples `(N, 2)` and clear buffer."""
        if not self._audio_chunks:
            return None
        raw = b"".join(self._audio_chunks)
        self._audio_chunks.clear()
        return np.frombuffer(raw, dtype=np.int16).reshape(-1, 2)

    def _on_poll(self) -> None:
        pass

    def _on_input(self, port: int, device: int, _index: int, input_id: int) -> int:
        if port == 0 and device == RETRO_DEVICE_JOYPAD and input_id < 12:
            return 1 if (self._joypad >> input_id) & 1 else 0
        if port == 1:
            if device == self.superscope_device_id or device == RETRO_DEVICE_SUPER_SCOPE:
                if input_id == LG_ID_X:
                    return self._dx
                if input_id == LG_ID_Y:
                    return self._dy
            if device == RETRO_DEVICE_LIGHTGUN:
                if input_id == LG_ID_TRIGGER:
                    return self._trigger
                if input_id == LG_ID_CURSOR:
                    return self._cursor
                if input_id == LG_ID_TURBO:
                    return self._turbo
                if input_id == LG_ID_PAUSE:
                    return self._pause
        return 0

    @property
    def controller_info(self) -> dict[int, list[tuple[str, int]]]:
        return dict(self._controller_info)

    @property
    def pixel_format(self) -> int:
        return self._pixel_fmt

    @property
    def wram(self) -> memoryview:
        return self._wram_view

    def read_u8(self, addr: int) -> int:
        return self._wram_view[addr]

    def read_u16(self, addr: int) -> int:
        return self._wram_view[addr] | (self._wram_view[addr + 1] << 8)

    def read_bytes(self, addr: int, length: int) -> bytes:
        return bytes(self._wram_view[addr : addr + length])

    def wram_bytes(self) -> bytes:
        return bytes(self._wram_view)

    def wram_sha256(self) -> str:
        return hashlib.sha256(self._wram_view).hexdigest()

    def set_render(self, on: bool) -> None:
        self._render_enabled = bool(on)
        if self._has_fs_render:
            self._lib.fs_set_render(1 if on else 0)

    def reset(self) -> None:
        """Cold power-on reset matching Snes9x libretro startup."""
        self._lib.retro_reset()
        self._lib.retro_set_controller_port_device(0, RETRO_DEVICE_JOYPAD)
        self._lib.retro_set_controller_port_device(1, self.superscope_device_id)
        self._joypad = 0
        self._dx = 0
        self._dy = 0
        self._trigger = 0
        self._cursor = 0
        self._turbo = 0
        self._pause = 0
        self.cursor_x = 0
        self.cursor_y = 0
        self._cursor_synced = False
        self.frame_count = 0
        self.loads = 0
        self.ram_writes = 0
        self._frame = None
        self._audio_chunks.clear()

    def sync_cursor(self) -> None:
        """Clamp Snes9x's internal Super Scope cursor to (0, 0) in 1 frame."""
        self.step(dx=-500, dy=-500)
        self.cursor_x = 0
        self.cursor_y = 0
        self._cursor_synced = True

    def aim_delta(self, target_x: int, target_y: int) -> tuple[int, int]:
        """Compute `(dx, dy)` delta from tracked cursor position to `(target_x, target_y)`."""
        tx = max(0, min(SCREEN_W - 1, int(target_x)))
        ty = max(0, min(SCREEN_H - 1, int(target_y)))
        return tx - self.cursor_x, ty - self.cursor_y

    def aim_step(
        self,
        target_x: int,
        target_y: int,
        *,
        trigger: int = 0,
        cursor: int = 0,
        turbo: int = 0,
        pause: int = 0,
        joypad: int = 0,
    ) -> None:
        """Move Super Scope directly to `(target_x, target_y)` and advance 1 frame."""
        if not self._cursor_synced:
            self.sync_cursor()
        dx, dy = self.aim_delta(target_x, target_y)
        self.step(
            dx=dx,
            dy=dy,
            trigger=trigger,
            cursor=cursor,
            turbo=turbo,
            pause=pause,
            joypad=joypad,
        )

    def step(
        self,
        action: ScopeAction | tuple[int, ...] | None = None,
        *,
        dx: int = 0,
        dy: int = 0,
        trigger: int = 0,
        cursor: int = 0,
        turbo: int = 0,
        pause: int = 0,
        joypad: int = 0,
    ) -> None:
        if action is not None:
            if isinstance(action, ScopeAction):
                dx, dy, trigger, cursor, turbo, pause, joypad = action.to_tuple()
            else:
                dx, dy, trigger, cursor, turbo, pause, joypad = ScopeAction.from_tuple(
                    action
                ).to_tuple()
        self._dx = max(-32768, min(32767, int(dx)))
        self._dy = max(-32768, min(32767, int(dy)))
        self._trigger = 1 if trigger else 0
        self._cursor = 1 if cursor else 0
        self._turbo = 1 if turbo else 0
        self._pause = 1 if pause else 0
        self._joypad = int(joypad) & 0x0FFF
        self._lib.retro_run()
        self.cursor_x = max(0, min(SCREEN_W - 1, self.cursor_x + self._dx))
        self.cursor_y = max(0, min(SCREEN_H - 1, self.cursor_y + self._dy))
        self.frame_count += 1

    def step_many(
        self,
        n: int,
        action: ScopeAction | None = None,
    ) -> None:
        act = action if action is not None else ScopeAction()
        for _ in range(n):
            self.step(act)

    def get_frame(self) -> np.ndarray:
        if not self._render_enabled or self._frame is None:
            self.set_render(True)
            self._lib.retro_run()
            self.frame_count += 1
        if self._frame is None:
            raise RuntimeError("No video frame captured yet")
        return self._frame.copy()

    def save_png(self, path: Path | str) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(self.get_frame(), mode="RGB").save(out)
        return out

    def save_state(self) -> bytes:
        buf = ctypes.create_string_buffer(self._state_size)
        if not self._lib.retro_serialize(buf, self._state_size):
            raise RuntimeError("retro_serialize failed")
        return buf.raw

    def load_state(self, state: bytes) -> None:
        if len(state) != self._state_size:
            raise ValueError(
                f"State size mismatch: expected {self._state_size}, got {len(state)}"
            )
        buf = ctypes.create_string_buffer(state, len(state))
        if not self._lib.retro_unserialize(buf, len(state)):
            raise RuntimeError("retro_unserialize failed")
        self.loads += 1

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._lib.retro_unload_game()
            self._lib.retro_deinit()

    def __enter__(self) -> "SuperScopeEnv":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
