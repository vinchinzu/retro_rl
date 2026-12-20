"""Generic in-process libretro core host and community core discovery.

Loads any standard ``*_libretro.{so,dylib}`` core through ``libretro_host.c``
with zero per-frame Python callbacks, exposing the same environment surface as
``stable-retro`` + ``retro_harness.fastcore``:

* ``em.step``, ``em.step_mask``, ``em.step_read_u16``, ``em.rollout_u16``,
  ``em.set_button_mask``, ``em.get_state``, ``em.set_state``, ``em.save_into``,
  ``em.restore_from``, ``em.reset``, ``em.get_audio``, ``em.get_audio_rate``,
  ``em.get_screen_rate``
* live ``wram`` / ``sram`` ``memoryview``s, ``data.memory.blocks``,
  ``data.memory.assign``, ``data.update_ram``, ``get_ram``
* optional ``super_metroid_editor`` (SMEDIT) CPU debug ABI probing
  (``supports_cpu_debugging``, ``read_cpu_debug_state``, ``read_bus``,
  ``step_instruction``)

Core discovery intentionally mirrors ``super_metroid_editor``'s
``LibretroCoreDiscovery`` (``SMEDIT_LIBRETRO_CORE``, ``~/.smedit/cores``,
``tools/snes9x/libretro``, ``/usr/lib/libretro``, RetroArch user dirs, etc.)
so both repositories share installed cores out of the box.
"""

from __future__ import annotations

import ctypes
import gzip
import json
import os
import platform
import shutil
import struct
import subprocess
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from retro_harness.cores import (
    CoreSpec,
    NTSC_NES_FPS,
    NTSC_SNES_FPS,
    STATE_ENVELOPE_MAGIC,
    detect_state_backend,
    get_core,
    tag_state,
    unwrap_state,
)

WRAM_SIZE = 0x20000
SRAM_DEFAULT_SIZE = 0x2000
NES_RAM_SIZE = 0x800
NES_SRAM_BASE = 0x6000
SNES_WRAM_BASE = 0x7E0000
SNES_SRAM_BASE = 0x700000
SNES_NUM_BUTTONS = 12
NES_NUM_BUTTONS = 9
# Libretro RETRO_DEVICE_ID_JOYPAD_* bits:
#   B=0, Y/NULL=1, SELECT=2, START=3, UP=4, DOWN=5, LEFT=6, RIGHT=7, A=8, X=9, L=10, R=11.
# Mask off bit 1 (NULL) and bits >= 9 for NES so unused slots never trigger core turbo bindings.
NES_JOYPAD_MASK = 0x1FD
SNES_JOYPAD_MASK = 0x0FFF

SNES_LIBRETRO_CORE_NAMES: tuple[str, ...] = ("bsnes", "bsnes_hd_beta", "mesen-s", "snes9x")
NES_LIBRETRO_CORE_NAMES: tuple[str, ...] = ("mesen", "nestopia", "fceumm")
DEFAULT_LIBRETRO_CORE_NAMES: tuple[str, ...] = SNES_LIBRETRO_CORE_NAMES + NES_LIBRETRO_CORE_NAMES

_SNES_BUTTONS: tuple[str, ...] = ("B", "Y", "SELECT", "START", "UP", "DOWN", "LEFT", "RIGHT", "A", "X", "L", "R")
_NES_BUTTONS: tuple[str | None, ...] = ("B", None, "SELECT", "START", "UP", "DOWN", "LEFT", "RIGHT", "A")
_BITS = 1 << np.arange(16, dtype=np.int64)
_FAST_MASK_DTYPES = (np.dtype(np.int8), np.dtype(np.uint8), np.dtype(np.bool_))

HOST_SRC = Path(__file__).with_name("libretro_host.c")
HOST_LIB = Path(__file__).with_name("libretro_host.so")


def buttons_to_joypad_mask(action: Any, *, system: str = "snes") -> int:
    """Convert a controller button row (SNES-12 or NES-9) into a libretro joypad bitmask.

    Matches ``RETRO_DEVICE_ID_JOYPAD_*`` bit positions:
    ``B=0, Y/NULL=1, SELECT=2, START=3, UP=4, DOWN=5, LEFT=6, RIGHT=7, A=8, X=9, L=10, R=11``.
    For NES (``system="nes"``), bit 1 (``NULL``) and bits >= 9 are masked out.
    """
    row = np.asarray(action)
    if row.ndim != 1:
        row = row.ravel()
    if system.lower() == "nes":
        n = min(len(row), NES_NUM_BUTTONS)
        return int(_BITS[:n][row[:n] != 0].sum()) & NES_JOYPAD_MASK
    n = min(len(row), 16)
    return int(_BITS[:n][row[:n] != 0].sum())


def core_extension() -> str:
    sys_name = platform.system().lower()
    if "darwin" in sys_name:
        return ".dylib"
    if "windows" in sys_name:
        return ".dll"
    return ".so"


def find_smedit_root() -> Path | None:
    """Locate a local ``super_metroid_editor`` checkout if present."""
    env_root = os.environ.get("SMEDIT_ROOT")
    if env_root:
        p = Path(env_root).expanduser().resolve()
        if p.is_dir():
            return p
    here = Path(__file__).resolve()
    candidates = [
        here.parents[2] / "super_metroid_editor",
        here.parents[2] / "snes_editor" / "super_metroid_rl" / "super_metroid_editor",
        here.parents[1] / "super_metroid_editor",
    ]
    for cand in candidates:
        if (cand / "tools" / "snes9x" / "libretro").is_dir():
            return cand
    return None


def core_search_dirs(*, include_smedit: bool = True) -> list[Path]:
    """Ordered directories searched for libretro SNES cores (SMEDIT + RetroArch compatible)."""
    home = Path.home()
    repo_root = Path(__file__).resolve().parents[1]
    dirs: list[Path] = []

    for env_key in ("RETRO_CORES_DIR", "SMEDIT_CORES_DIR"):
        raw = os.environ.get(env_key)
        if raw:
            for item in raw.split(os.pathsep):
                if item.strip():
                    dirs.append(Path(item.strip()).expanduser())

    dirs.extend(
        [
            repo_root / "cores",
            repo_root / "retro_harness" / "cores",
            repo_root / "retro_harness" / "fastcore",  # our own builds
            home / ".smedit" / "cores",
        ]
    )

    if include_smedit:
        smedit = find_smedit_root()
        if smedit is not None:
            dirs.append(smedit / "tools" / "snes9x" / "libretro")

    dirs.extend(
        [
            Path("/usr/lib/libretro"),
            Path("/usr/lib64/libretro"),
            Path("/usr/local/lib/libretro"),
            Path("/opt/homebrew/lib/retroarch/cores"),
            Path("/usr/local/lib/retroarch/cores"),
            Path("/Applications/RetroArch.app/Contents/Resources/cores"),
            home / ".config" / "retroarch" / "cores",
            home / ".var" / "app" / "org.libretro.RetroArch" / "config" / "retroarch" / "cores",
        ]
    )
    return dirs


def find_smedit_core() -> Path | None:
    """Locate ``super_metroid_editor``'s libretro core (env → ``~/.smedit/config.json`` → repo build)."""
    ext = core_extension()
    for env_key in ("RETRO_CORE_SMEDIT_SNES9X", "SMEDIT_LIBRETRO_CORE"):
        raw = os.environ.get(env_key)
        if raw:
            p = Path(raw).expanduser()
            if p.is_file():
                return p.resolve()
    cfg_path = Path.home() / ".smedit" / "config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            configured = cfg.get("libretroCorePath")
            if configured:
                p = Path(str(configured)).expanduser()
                if p.is_file():
                    return p.resolve()
        except (OSError, ValueError, TypeError):
            pass
    smedit = find_smedit_root()
    if smedit is not None:
        cand = smedit / "tools" / "snes9x" / "libretro" / f"snes9x_libretro{ext}"
        if cand.is_file():
            return cand.resolve()
    return None


def find_libsnes_core(*, env_var: str | None = "RETRO_CORE_BSNES_V085") -> Path | None:
    """Locate patched ``bsnes v085`` ``libsnes.{so,dylib}`` (env → cores → SMEDIT → lsnes source tree)."""
    ext = core_extension()
    for key in (env_var, "RETRO_LIBSNES_CORE"):
        if not key:
            continue
        raw = os.environ.get(key)
        if raw:
            p = Path(raw).expanduser()
            if p.is_file():
                return p.resolve()

    home = Path.home()
    repo_root = Path(__file__).resolve().parents[1]
    candidates: list[Path] = []
    for env_key in ("RETRO_CORES_DIR", "SMEDIT_CORES_DIR"):
        raw = os.environ.get(env_key)
        if raw:
            for item in raw.split(os.pathsep):
                if item.strip():
                    d = Path(item.strip()).expanduser()
                    candidates.extend([d / f"bsnes_v085_libretro{ext}", d / f"libsnes{ext}"])

    for base in (repo_root / "cores", repo_root / "retro_harness" / "cores", home / ".smedit" / "cores"):
        candidates.extend([base / f"bsnes_v085_libretro{ext}", base / f"libsnes{ext}"])

    smedit = find_smedit_root()
    if smedit is not None:
        candidates.append(smedit / "tools" / "lsnes" / "bsnes" / "out" / f"libsnes{ext}")

    src_root = home / ".local" / "src"
    if src_root.is_dir():
        for entry in sorted(src_root.glob("lsnes-rr2-*"), reverse=True):
            candidates.append(entry / "bsnes" / "out" / f"libsnes{ext}")

    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    return None


def find_libretro_core(
    core_names: Sequence[str] = ("bsnes", "snes9x", "mesen-s"),
    *,
    explicit_path: str | Path | None = None,
    env_var: str | None = None,
    include_smedit: bool = True,
) -> Path | None:
    """Discover a libretro core shared library across explicit, env, SMEDIT, and system paths."""
    ext = core_extension()
    if explicit_path:
        p = Path(explicit_path).expanduser()
        if p.is_file():
            return p.resolve()
        raise FileNotFoundError(f"explicit libretro core not found: {explicit_path}")

    env_keys = [k for k in (env_var, "RETRO_LIBRETRO_CORE") if k]
    if include_smedit:
        env_keys.append("SMEDIT_LIBRETRO_CORE")
    for key in env_keys:
        raw = os.environ.get(key)
        if raw:
            p = Path(raw).expanduser()
            if p.is_file():
                return p.resolve()

    search = core_search_dirs(include_smedit=include_smedit)
    for name in core_names:
        filename = name if name.endswith(ext) else f"{name}_libretro{ext}"
        for directory in search:
            cand = directory / filename
            if cand.is_file():
                return cand.resolve()
    return None


def list_libretro_cores(
    core_names: Sequence[str] | None = None,
    *,
    system: str | None = None,
) -> list[tuple[str, Path]]:
    """Return every ``(name, path)`` libretro core discovered on disk.

    When ``core_names`` is omitted, searches both SNES and NES cores (or only
    the specified ``system``: ``"snes"`` or ``"nes"``).
    """
    if core_names is None:
        if system is None:
            names: Sequence[str] = DEFAULT_LIBRETRO_CORE_NAMES
        elif system.lower() == "snes":
            names = SNES_LIBRETRO_CORE_NAMES
        elif system.lower() == "nes":
            names = NES_LIBRETRO_CORE_NAMES
        else:
            raise ValueError(f"unknown system {system!r}; expected 'snes' or 'nes'")
    else:
        names = core_names

    ext = core_extension()
    seen: set[Path] = set()
    found: list[tuple[str, Path]] = []
    for name in names:
        filename = f"{name}_libretro{ext}"
        for directory in core_search_dirs(include_smedit=True):
            cand = directory / filename
            if cand.is_file():
                resolved = cand.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    found.append((name, resolved))
    return found


def ensure_host_library() -> Path:
    """Compile ``libretro_host.c`` into ``libretro_host.so`` if missing or stale."""
    if HOST_LIB.is_file() and HOST_LIB.stat().st_mtime >= HOST_SRC.stat().st_mtime:
        return HOST_LIB
    cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not cc:
        raise RuntimeError("cannot compile retro_harness/libretro_host.c: no C compiler found on PATH")
    tmp = HOST_LIB.with_name(f".libretro_host.{os.getpid()}.so")
    cmd = [cc, "-O3", "-fPIC", "-shared", str(HOST_SRC), "-ldl", "-o", str(tmp)]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        os.replace(tmp, HOST_LIB)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return HOST_LIB


class _SmeditCpuStateStruct(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("pc", ctypes.c_uint32),
        ("a", ctypes.c_uint16),
        ("x", ctypes.c_uint16),
        ("y", ctypes.c_uint16),
        ("d", ctypes.c_uint16),
        ("s", ctypes.c_uint16),
        ("p", ctypes.c_uint16),
        ("db", ctypes.c_uint8),
        ("pb", ctypes.c_uint8),
        ("memory_width", ctypes.c_uint8),
        ("index_width", ctypes.c_uint8),
        ("emulation", ctypes.c_uint8),
        ("waiting_for_interrupt", ctypes.c_uint8),
        ("halted", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8),
        ("cycles", ctypes.c_int32),
        ("v_counter", ctypes.c_int32),
        ("core_frame", ctypes.c_uint32),
        ("instructions", ctypes.c_uint64),
    ]


@dataclass(frozen=True)
class SmeditCpuDebugState:
    """Snapshot of the SNES 65816 CPU state exposed by ``super_metroid_editor`` cores."""

    pc: int
    a: int
    x: int
    y: int
    d: int
    s: int
    p: int
    db: int
    pb: int
    memory_width: int
    index_width: int
    emulation: bool
    waiting_for_interrupt: bool
    halted: bool
    cycles: int
    v_counter: int
    core_frame: int
    instructions: int


def _load_host_cdll() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(ensure_host_library()))
    lib.lh_clear_options.argtypes = []
    lib.lh_set_option.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    lib.lh_set_option.restype = ctypes.c_int
    lib.lh_set_dirs.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    lib.lh_set_reset_on_open.argtypes = [ctypes.c_int]
    lib.lh_open.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.lh_open.restype = ctypes.c_int
    lib.lh_close.argtypes = []
    lib.lh_last_error.restype = ctypes.c_char_p
    lib.lh_library_name.restype = ctypes.c_char_p
    lib.lh_library_version.restype = ctypes.c_char_p
    lib.lh_fps.restype = ctypes.c_double
    lib.lh_sample_rate.restype = ctypes.c_double
    lib.lh_base_width.restype = ctypes.c_uint
    lib.lh_base_height.restype = ctypes.c_uint
    lib.lh_set_capture.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.lh_set_buttons.argtypes = [ctypes.c_uint, ctypes.c_uint]
    lib.lh_set_button_mask.argtypes = [ctypes.c_uint16]
    lib.lh_power.argtypes = []
    lib.lh_reset.argtypes = []
    lib.lh_step.argtypes = []
    lib.lh_step_mask.argtypes = [ctypes.c_uint16]
    lib.lh_run_cycle.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.lh_step_read_u16.argtypes = [ctypes.c_uint16, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    lib.lh_state_size.restype = ctypes.c_size_t
    lib.lh_fast_state_size.restype = ctypes.c_size_t
    lib.lh_save.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.lh_save.restype = ctypes.c_int
    lib.lh_save_fast.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.lh_save_fast.restype = ctypes.c_int
    lib.lh_restore.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.lh_restore.restype = ctypes.c_int
    lib.lh_hash_wram.argtypes = [ctypes.c_int]
    lib.lh_hash_wram.restype = ctypes.c_uint64
    lib.lh_hash_addrs.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.lh_hash_addrs.restype = ctypes.c_uint64
    lib.lh_rollout_u16.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.lh_rollout_u16.restype = ctypes.c_int
    lib.lh_wram.restype = ctypes.c_void_p
    lib.lh_wram_size.restype = ctypes.c_size_t
    lib.lh_sram.restype = ctypes.c_void_p
    lib.lh_sram_size.restype = ctypes.c_size_t
    lib.lh_rgb_ptr.restype = ctypes.c_void_p
    lib.lh_rgb_width.restype = ctypes.c_uint
    lib.lh_rgb_height.restype = ctypes.c_uint
    lib.lh_audio_ptr.restype = ctypes.c_void_p
    lib.lh_audio_frames.restype = ctypes.c_size_t
    lib.lh_smedit_debug_version.restype = ctypes.c_int
    lib.lh_smedit_get_cpu_state.argtypes = [ctypes.POINTER(_SmeditCpuStateStruct)]
    lib.lh_smedit_get_cpu_state.restype = ctypes.c_int
    lib.lh_smedit_step_instruction.restype = ctypes.c_int
    lib.lh_smedit_read_bus.argtypes = [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_int]
    lib.lh_smedit_read_bus.restype = ctypes.c_int
    return lib


class _ObservationSpace:
    """Minimal ``observation_space`` surface compatible with video/headed helpers."""

    def __init__(self, height: int, width: int) -> None:
        self.shape = (height, width, 3)
        self.dtype = np.dtype(np.uint8)


class _Blocks(Mapping[int, bytes]):
    def __init__(self, views: dict[int, memoryview], refresh: Any = None) -> None:
        self._views = views
        self._refresh = refresh

    def __getitem__(self, address: int) -> bytes:
        if self._refresh is not None:
            self._refresh()
        return bytes(self._views[address])

    def __iter__(self) -> Iterator[int]:
        return iter(self._views)

    def __len__(self) -> int:
        return len(self._views)


class _Memory:
    def __init__(self, views: dict[int, memoryview], *, writable: bool = True, refresh: Any = None) -> None:
        self._views = views
        self._writable = writable
        self.blocks = _Blocks(views, refresh=refresh)

    def assign(self, address: int, dtype: str, value: int) -> None:
        if not self._writable:
            raise RuntimeError("this libretro core exposes read-only snapshot WRAM; WRAM writes require live memory maps")
        fmt_map = {"|u1": "<B", "|i1": "<b", "<u2": "<H", "<i2": "<h", "<u4": "<I", "<i4": "<i"}
        fmt = fmt_map.get(dtype)
        if fmt is None:
            raise ValueError(f"unsupported memory assign dtype: {dtype!r}")
        packed = struct.pack(fmt, value)
        for base, view in sorted(self._views.items(), reverse=True):
            if base <= address and address + len(packed) <= base + len(view):
                off = address - base
                view[off : off + len(packed)] = packed
                return
        raise KeyError(f"address 0x{address:X} not mapped in libretro memory blocks")


class _Data:
    def __init__(self, memory: _Memory, refresh: Any = None) -> None:
        self.memory = memory
        self._refresh = refresh

    def update_ram(self) -> None:
        """Refresh WRAM view if snapshot-backed; no-op for live pointers."""
        if self._refresh is not None:
            self._refresh()


# Offset of uncompressed 128 KiB WRAM inside bsnes v115 BST1 savestates
# when a distro build (e.g. Arch libretro-bsnes) omits retro_get_memory_data.
_BST1_V115_WRAM_OFFSET = 0x2284


class LibretroEmulator:
    """``env.em`` surface over ``libretro_host.so``."""

    def __init__(
        self,
        lib: ctypes.CDLL,
        backend_id: str,
        *,
        tag_states: bool = True,
        on_mutate: Any = None,
        system: str = "snes",
    ) -> None:
        self._lib = lib
        self._backend_id = backend_id
        self._tag_states = tag_states
        self._on_mutate = on_mutate
        self._system = system.lower()
        self._bit_mask = NES_JOYPAD_MASK if self._system == "nes" else 0xFFFF
        self._lib.lh_set_button_mask(self._bit_mask)
        self._default_fps = float(NTSC_NES_FPS if self._system == "nes" else NTSC_SNES_FPS)
        self._default_audio_rate = 44100.0 if self._system == "nes" else 32040.5
        self.state_size = int(lib.lh_state_size())
        self.fast_state_size = int(lib.lh_fast_state_size()) or self.state_size
        self._has_fast_state = self.fast_state_size != self.state_size
        self._out = ctypes.create_string_buffer(max(1, self.state_size))
        self._fast_out = ctypes.create_string_buffer(max(1, self.fast_state_size))
        self._masks: dict[tuple[str, tuple[int, ...], bytes], int] = {}

    def _ensure_buf(self) -> int:
        size = int(self._lib.lh_state_size())
        if size > len(self._out):
            self._out = ctypes.create_string_buffer(size)
        self.state_size = size
        fast_sz = int(self._lib.lh_fast_state_size()) or size
        if fast_sz > len(self._fast_out):
            self._fast_out = ctypes.create_string_buffer(fast_sz)
        self.fast_state_size = fast_sz
        self._has_fast_state = fast_sz != size
        return size

    def _raw_state(self) -> bytes:
        size = self._ensure_buf()
        if size <= 0 or not self._lib.lh_save(self._out, size):
            raise RuntimeError(f"libretro ({self._backend_id}): retro_serialize failed")
        return self._out.raw[:size]

    def _unwrap_slot_pointer(self, address: int, cap: int) -> tuple[int, int]:
        hdr_len = len(STATE_ENVELOPE_MAGIC)
        if address and cap > hdr_len + 1:
            head = ctypes.string_at(address, hdr_len + 1)
            if head.startswith(STATE_ENVELOPE_MAGIC):
                id_len = head[hdr_len]
                prefix_len = hdr_len + 1 + id_len
                if prefix_len <= cap:
                    ident = ctypes.string_at(address + hdr_len + 1, id_len).decode("utf-8", errors="replace")
                    if ident != self._backend_id:
                        raise ValueError(
                            f"save state belongs to backend {ident!r}; cannot load into {self._backend_id!r}"
                        )
                    return address + prefix_len, cap - prefix_len
        return address, cap

    def get_state(self) -> bytes:
        raw = self._raw_state()
        return tag_state(self._backend_id, raw) if self._tag_states else raw

    def get_fast_state(self) -> bytes:
        """Flat raw snapshot (accepted by ``set_state`` / ``restore_from`` on the same core)."""
        if not self._has_fast_state:
            return self.get_state()
        sz = self.fast_state_size
        if sz <= 0 or not self._lib.lh_save_fast(self._fast_out, sz):
            raise RuntimeError(f"libretro ({self._backend_id}): save_fast failed")
        return self._fast_out.raw[:sz]

    def set_state(self, blob: bytes) -> bool:
        if len(blob) >= 2 and blob[0] == 0x1F and blob[1] == 0x8B:
            blob = gzip.decompress(blob)
        ident, raw = unwrap_state(blob)
        if ident is not None and ident != self._backend_id:
            raise ValueError(
                f"save state belongs to backend {ident!r}; cannot load into {self._backend_id!r}"
            )
        if not self._lib.lh_restore(raw, len(raw)):
            raise RuntimeError(f"libretro ({self._backend_id}): retro_unserialize failed")
        if self._on_mutate is not None:
            self._on_mutate()
        return True

    def save_into(self, address: int, size: int | None = None) -> None:
        if self._has_fast_state:
            needed = self.fast_state_size
            cap = needed if size is None else int(size)
            if cap < needed:
                raise ValueError(
                    f"libretro ({self._backend_id}): slot capacity {cap} < fast_state_size {needed}"
                )
            if not self._lib.lh_save_fast(ctypes.c_void_p(address), needed):
                raise RuntimeError(f"libretro ({self._backend_id}): save_into (fast) failed")
            return
        needed = self._ensure_buf()
        cap = needed if size is None else int(size)
        if cap < needed:
            raise ValueError(
                f"libretro ({self._backend_id}): slot capacity {cap} < state_size {needed}"
            )
        if not self._lib.lh_save(ctypes.c_void_p(address), needed):
            raise RuntimeError(f"libretro ({self._backend_id}): save_into failed")

    def restore_from(self, address: int, size: int | None = None) -> None:
        cap = self.state_size if size is None else int(size)
        ptr, raw_cap = self._unwrap_slot_pointer(address, cap)
        if not self._lib.lh_restore(ctypes.c_void_p(ptr), raw_cap):
            if raw_cap != self.state_size and self.state_size > 0 and self._lib.lh_restore(
                ctypes.c_void_p(ptr), self.state_size
            ):
                pass
            else:
                raise RuntimeError(f"libretro ({self._backend_id}): restore_from failed")
        if self._on_mutate is not None:
            self._on_mutate()

    def set_button_mask(self, mask: Any, player: int = 0) -> None:
        row = np.asarray(mask)
        key = (row.dtype.str, row.shape, row.tobytes())
        bits = self._masks.get(key)
        if bits is None:
            bits = self._masks[key] = buttons_to_joypad_mask(row, system=self._system)
        self._lib.lh_set_buttons(player, bits)

    def power(self) -> None:
        self._lib.lh_power()
        if self._on_mutate is not None:
            self._on_mutate()

    def reset(self) -> None:
        self._lib.lh_reset()
        if self._on_mutate is not None:
            self._on_mutate()

    def step(self) -> None:
        self._lib.lh_step()
        if self._on_mutate is not None:
            self._on_mutate()

    def step_mask(self, mask: int) -> None:
        self._lib.lh_step_mask(int(mask) & self._bit_mask)
        if self._on_mutate is not None:
            self._on_mutate()

    def run_masks(self, masks: np.ndarray, frames: int, offset: int = 0) -> None:
        """Step ``frames`` frames cycling ``masks`` from ``offset``, without returning to Python between frames."""
        if (
            isinstance(masks, np.ndarray)
            and masks.dtype == np.uint16
            and masks.flags.c_contiguous
        ):
            cycle = masks
        else:
            cycle = np.ascontiguousarray(masks, dtype=np.uint16)
        self._lib.lh_run_cycle(cycle.ctypes.data, len(cycle), int(frames), int(offset))
        if self._on_mutate is not None:
            self._on_mutate()

    def hash_ram(self, addrs: np.ndarray | None = None, *, include_sram: bool = False) -> int:
        """Fast non-zero 64-bit C hash of live WRAM (or selected byte offsets)."""
        if addrs is not None:
            arr = addrs if (isinstance(addrs, np.ndarray) and addrs.dtype == np.uint32 and addrs.flags.c_contiguous) else np.ascontiguousarray(addrs, dtype=np.uint32)
            return int(self._lib.lh_hash_addrs(arr.ctypes.data, len(arr)))
        return int(self._lib.lh_hash_wram(1 if include_sram else 0))

    def set_capture(self, *, video: bool, audio: bool) -> None:
        """Turn pixel and sample capture on or off between frames."""
        self._lib.lh_set_capture(int(video), int(audio))

    def step_read_u16(self, mask: int, addrs_ptr: int, n_addrs: int, out_ptr: int) -> None:
        self._lib.lh_step_read_u16(
            int(mask) & self._bit_mask, ctypes.c_void_p(addrs_ptr), n_addrs, ctypes.c_void_p(out_ptr)
        )

    def rollout_u16(
        self,
        state_addr: int,
        masks_ptr: int,
        cycle_len: int,
        frames: int,
        addrs_ptr: int,
        n_addrs: int,
        out_ptr: int,
        *,
        state_size: int | None = None,
    ) -> bool:
        cap = self.state_size if state_size is None else int(state_size)
        ptr, raw_cap = self._unwrap_slot_pointer(state_addr, cap) if state_addr else (0, cap)
        return bool(
            self._lib.lh_rollout_u16(
                ctypes.c_void_p(ptr) if ptr else None,
                raw_cap,
                ctypes.c_void_p(masks_ptr),
                cycle_len,
                frames,
                ctypes.c_void_p(addrs_ptr),
                n_addrs,
                ctypes.c_void_p(out_ptr),
            )
        )

    def get_screen_rate(self) -> float:
        fps = float(self._lib.lh_fps())
        return fps if fps > 0 else self._default_fps

    def get_audio_rate(self) -> float:
        rate = float(self._lib.lh_sample_rate())
        return rate if rate > 0 else self._default_audio_rate

    def get_audio(self) -> np.ndarray:
        frames = int(self._lib.lh_audio_frames())
        ptr = self._lib.lh_audio_ptr()
        if frames <= 0 or not ptr:
            return np.zeros((0, 2), dtype=np.int16)
        buf = (ctypes.c_int16 * (frames * 2)).from_address(ptr)
        return np.ctypeslib.as_array(buf).reshape(frames, 2).copy()


_ACTIVE_LIBRETRO_ENVS: list[LibretroEnv] = []


class LibretroEnv:
    """In-process libretro environment matching ``RetroEnv`` + ``FastEnv``."""

    def __init__(
        self,
        *,
        core_path: Path,
        rom_path: Path,
        backend: str,
        options: Mapping[str, str] | None = None,
        render: bool = False,
        audio: bool = False,
        boot_idle_frames: int = 0,
        tag_states: bool = True,
        system: str = "snes",
        reset_on_open: bool = True,
    ) -> None:
        self._reset_on_open = bool(reset_on_open)
        self._power_on: bytes | None = None
        self.core_path = Path(core_path).resolve()
        self.rom_path = Path(rom_path).resolve()
        self.backend = backend
        self.system = system.lower()
        self._options = dict(options or {})
        self._render = bool(render)
        self._audio = bool(audio)
        self._boot_idle_frames = int(boot_idle_frames)
        self._tag_states = bool(tag_states)
        self._lib = _load_host_cdll()
        self._tmpdir = tempfile.TemporaryDirectory(prefix=f"retro-lr-{backend}-")
        self._closed = False
        self.players = 1
        self.num_buttons = NES_NUM_BUTTONS if self.system == "nes" else SNES_NUM_BUTTONS
        self.buttons = _NES_BUTTONS if self.system == "nes" else _SNES_BUTTONS
        self.movie = None
        self._step_masks: dict[tuple[str, bytes], int] = {}

        self._open_core()
        _ACTIVE_LIBRETRO_ENVS.append(self)

    def _open_core(self) -> None:
        self._lib.lh_clear_options()
        for k, v in self._options.items():
            self._lib.lh_set_option(k.encode("utf-8"), str(v).encode("utf-8"))
        sys_dir = Path(self._tmpdir.name) / "system"
        save_dir = Path(self._tmpdir.name) / "saves"
        sys_dir.mkdir(exist_ok=True)
        save_dir.mkdir(exist_ok=True)
        self._lib.lh_set_dirs(str(sys_dir).encode("utf-8"), str(save_dir).encode("utf-8"))

        from retro_harness.fastcore.nes import blank_cartridge_ram

        rom_bytes = self.rom_path.read_bytes()
        self._lib.lh_set_reset_on_open(int(self._reset_on_open))
        with blank_cartridge_ram() if self.system == "nes" else nullcontext():
            ok = self._lib.lh_open(
                str(self.core_path).encode("utf-8"),
                str(self.rom_path).encode("utf-8"),
                rom_bytes,
                len(rom_bytes),
                1 if self._render else 0,
                1 if self._audio else 0,
                self._boot_idle_frames,
            )
        if not ok:
            err = (self._lib.lh_last_error() or b"unknown error").decode("utf-8", errors="replace")
            raise RuntimeError(f"failed to open libretro core {self.core_path}: {err}")

        self.library_name = (self._lib.lh_library_name() or b"").decode("utf-8", errors="replace")
        self.library_version = (self._lib.lh_library_version() or b"").decode("utf-8", errors="replace")
        self._wram_dirty = False
        self._wram_snapshot_offset: int | None = None
        self._wram_backing: bytearray | None = None

        wram_ptr = self._lib.lh_wram()
        wram_sz = int(self._lib.lh_wram_size())
        min_ram = NES_RAM_SIZE if self.system == "nes" else 0x2000
        if wram_ptr and wram_sz >= min_ram:
            self.em = LibretroEmulator(
                self._lib, self.backend, tag_states=self._tag_states, system=self.system
            )
            self._wram_view = memoryview((ctypes.c_uint8 * wram_sz).from_address(wram_ptr)).cast("B")
            wram_writable = True
            refresh_cb = None
        elif self.system != "nes":
            # Fallback for distro bsnes v115 builds that omit retro_get_memory_data:
            # read uncompressed 128 KiB WRAM directly from the BST1 savestate.
            self.em = LibretroEmulator(
                self._lib,
                self.backend,
                tag_states=self._tag_states,
                on_mutate=self._mark_wram_dirty,
                system=self.system,
            )
            probe = self.em._raw_state()
            if (
                probe.startswith(b"BST1")
                and b"115" in probe[8:24]
                and len(probe) >= _BST1_V115_WRAM_OFFSET + WRAM_SIZE
            ):
                self._wram_snapshot_offset = _BST1_V115_WRAM_OFFSET
                self._wram_backing = bytearray(probe[_BST1_V115_WRAM_OFFSET : _BST1_V115_WRAM_OFFSET + WRAM_SIZE])
                self._wram_view = memoryview(self._wram_backing)
                wram_writable = False
                refresh_cb = self._refresh_wram
            else:
                raise RuntimeError(
                    f"libretro core {self.core_path} did not expose SNES WRAM "
                    f"(ptr={wram_ptr}, size={wram_sz}, state_magic={probe[:8]!r})"
                )
        else:
            raise RuntimeError(
                f"libretro core {self.core_path} did not expose NES system RAM "
                f"(ptr={wram_ptr}, size={wram_sz}, expected >= {NES_RAM_SIZE})"
            )

        if self.system == "nes":
            views: dict[int, memoryview] = {
                0x0000: self._wram_view,
            }
            sram_base = NES_SRAM_BASE
        else:
            views = {
                0x0: self._wram_view[:0x2000],
                SNES_WRAM_BASE: self._wram_view,
            }
            sram_base = SNES_SRAM_BASE

        sram_ptr = self._lib.lh_sram()
        sram_sz = int(self._lib.lh_sram_size())
        if sram_ptr and sram_sz > 0:
            self.sram: memoryview | None = memoryview((ctypes.c_uint8 * sram_sz).from_address(sram_ptr)).cast("B")
            views[sram_base] = self.sram
        else:
            self.sram = None
        self.data = _Data(_Memory(views, writable=wram_writable, refresh=refresh_cb), refresh=refresh_cb)

        default_h = 240 if self.system == "nes" else 224
        bw = int(self._lib.lh_base_width()) or 256
        bh = int(self._lib.lh_base_height()) or default_h
        self.observation_space = _ObservationSpace(bh, bw)
        ver = int(self._lib.lh_smedit_debug_version())
        self.cpu_debug_api_version: int | None = ver if ver > 0 else None
        if not self._reset_on_open:
            self._power_on = self.em.get_state()

    def _mark_wram_dirty(self) -> None:
        self._wram_dirty = True

    def _refresh_wram(self) -> None:
        if self._wram_dirty and self._wram_snapshot_offset is not None and self._wram_backing is not None:
            raw = self.em._raw_state()
            off = self._wram_snapshot_offset
            self._wram_backing[:] = raw[off : off + WRAM_SIZE]
            self._wram_dirty = False

    @property
    def wram(self) -> memoryview:
        if self._wram_dirty:
            self._refresh_wram()
        return self._wram_view

    @property
    def supports_cpu_debugging(self) -> bool:
        return self.cpu_debug_api_version is not None

    def read_cpu_debug_state(self) -> SmeditCpuDebugState:
        """Read 65816 CPU registers from a ``super_metroid_editor`` debug-enabled core."""
        if not self.supports_cpu_debugging:
            raise RuntimeError(f"core {self.core_path.name} does not export SMEDIT CPU debug API")
        st = _SmeditCpuStateStruct()
        if not self._lib.lh_smedit_get_cpu_state(ctypes.byref(st)):
            raise RuntimeError("smedit_debug_get_cpu_state failed")
        return SmeditCpuDebugState(
            pc=st.pc & 0xFFFFFF,
            a=st.a,
            x=st.x,
            y=st.y,
            d=st.d,
            s=st.s,
            p=st.p,
            db=st.db,
            pb=st.pb,
            memory_width=st.memory_width,
            index_width=st.index_width,
            emulation=bool(st.emulation),
            waiting_for_interrupt=bool(st.waiting_for_interrupt),
            halted=bool(st.halted),
            cycles=st.cycles,
            v_counter=st.v_counter,
            core_frame=st.core_frame,
            instructions=st.instructions,
        )

    def step_instruction(self) -> int:
        if not self.supports_cpu_debugging:
            raise RuntimeError(f"core {self.core_path.name} does not export SMEDIT CPU debug API")
        return int(self._lib.lh_smedit_step_instruction())

    def read_bus(self, address: int, size: int) -> bytes:
        """Read ``size`` bytes from the 24-bit SNES CPU bus (SMEDIT debug cores)."""
        if not self.supports_cpu_debugging:
            raise RuntimeError(f"core {self.core_path.name} does not export SMEDIT CPU debug API")
        if size <= 0:
            return b""
        buf = ctypes.create_string_buffer(size)
        if not self._lib.lh_smedit_read_bus(int(address), buf, int(size)):
            raise RuntimeError(f"smedit_debug_read_bus(0x{address:06X}, {size}) failed")
        return buf.raw

    def _current_rgb(self) -> np.ndarray | None:
        if not self._render:
            return None
        w = int(self._lib.lh_rgb_width())
        h = int(self._lib.lh_rgb_height())
        ptr = self._lib.lh_rgb_ptr()
        if w <= 0 or h <= 0 or not ptr:
            return np.zeros(self.observation_space.shape, dtype=np.uint8)
        arr = (ctypes.c_uint8 * (w * h * 3)).from_address(ptr)
        rgb = np.ctypeslib.as_array(arr).reshape(h, w, 3).copy()
        if (h, w, 3) != self.observation_space.shape:
            self.observation_space = _ObservationSpace(h, w)
        return rgb

    def reset(self) -> tuple[np.ndarray | None, dict[str, Any]]:
        if self._power_on is not None:
            self.em.set_state(self._power_on)
            return self._current_rgb(), {}
        self.em.power()
        for _ in range(self._boot_idle_frames):
            self.em.step()
        return self._current_rgb(), {}

    def action_to_array(self, action: Any) -> list[np.ndarray]:
        bits = buttons_to_joypad_mask(action[: self.num_buttons], system=self.system)
        return [((bits >> np.arange(self.num_buttons)) & 1).astype(np.uint8)]

    def step(self, action: Any) -> tuple[np.ndarray | None, float, bool, bool, dict[str, Any]]:
        if (
            isinstance(action, np.ndarray)
            and action.ndim == 1
            and action.shape == (self.num_buttons,)
            and action.dtype in _FAST_MASK_DTYPES
        ):
            key = (action.dtype.str, action.tobytes())
            bits = self._step_masks.get(key)
            if bits is None:
                bits = self._step_masks[key] = buttons_to_joypad_mask(action, system=self.system)
            self.em.step_mask(bits)
            return self._current_rgb(), 0.0, False, False, {}
        rows = self.action_to_array(action)
        if len(rows) == 1:
            self.em.step_mask(buttons_to_joypad_mask(rows[0], system=self.system))
        else:
            for player, row in enumerate(rows):
                self.em.set_button_mask(row, player)
            self.em.step()
        return self._current_rgb(), 0.0, False, False, {}

    def read_ram(self) -> bytes:
        """RAM bytes in the layout evaluators index (NES: stable-retro's ``get_ram``; SNES: WRAM)."""
        if self.system == "nes" and self.sram is not None:
            return b"".join((self._wram_view, self.sram))
        return bytes(self.wram)

    def get_ram(self) -> np.ndarray:
        """Return stable-retro-shaped concatenated RAM blocks (low WRAM at offset 0)."""
        blocks = self.data.memory.blocks
        return np.concatenate([np.frombuffer(blocks[k], dtype=np.uint8) for k in sorted(blocks)])

    def render(self) -> np.ndarray | None:
        return self._current_rgb()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                _ACTIVE_LIBRETRO_ENVS.remove(self)
            except ValueError:
                pass
            # libretro_host.so holds a single active core/ROM per process; do not
            # tear it down if another live LibretroEnv still owns the same core+ROM.
            still_in_use = any(
                (not e._closed) and e.core_path == self.core_path and e.rom_path == self.rom_path
                for e in _ACTIVE_LIBRETRO_ENVS
            )
            if not still_in_use:
                self._lib.lh_close()
            self._tmpdir.cleanup()


def make_libretro_env(
    rom_path: str | Path,
    *,
    backend: str = "bsnes",
    core_path: str | Path | None = None,
    options: Mapping[str, str] | None = None,
    render: bool = False,
    audio: bool = False,
    boot_idle_frames: int | None = None,
    system: str | None = None,
) -> LibretroEnv:
    """Create a :class:`LibretroEnv` from a registered libretro core ID or explicit ``.so`` path."""
    spec: CoreSpec | None = None
    try:
        spec = get_core(backend)
    except ValueError:
        if core_path is None:
            raise

    resolved_core: Path | None
    if core_path is not None:
        resolved_core = find_libretro_core(explicit_path=core_path)
    elif spec is not None and spec.prefer_libsnes:
        resolved_core = find_libsnes_core(env_var=spec.env_var)
    elif spec is not None and spec.prefer_smedit:
        resolved_core = find_smedit_core()
    elif spec is not None:
        resolved_core = find_libretro_core(
            spec.core_names,
            env_var=spec.env_var,
            include_smedit=False,
        )
    else:
        resolved_core = None

    if resolved_core is None:
        hint = (
            "set SMEDIT_LIBRETRO_CORE or build super_metroid_editor's tools/snes9x/libretro"
            if spec and spec.prefer_smedit
            else (
                "set RETRO_CORE_BSNES_V085 or build libsnes.so in super_metroid_editor/tools/lsnes/bsnes/out/"
                if spec and spec.prefer_libsnes
                else f"install a libretro core for {backend!r} or set {spec.env_var if spec else 'RETRO_LIBRETRO_CORE'}"
            )
        )
        raise FileNotFoundError(f"could not locate libretro core for backend {backend!r}: {hint}")

    merged_opts = dict(spec.default_options) if spec is not None else {}
    if options:
        merged_opts.update(options)
    idle_frames = (
        boot_idle_frames
        if boot_idle_frames is not None
        else (spec.boot_idle_frames if spec is not None else 0)
    )
    tag = spec.tag_states if spec is not None else True
    resolved_system = system if system is not None else (spec.system if spec is not None else "snes")

    return LibretroEnv(
        core_path=resolved_core,
        rom_path=Path(rom_path),
        backend=backend,
        options=merged_opts,
        render=render,
        audio=audio,
        boot_idle_frames=idle_frames,
        tag_states=tag,
        system=resolved_system,
        reset_on_open=spec.reset_on_open if spec is not None else True,
    )


__all__ = [
    "DEFAULT_LIBRETRO_CORE_NAMES",
    "HOST_LIB",
    "HOST_SRC",
    "LibretroEmulator",
    "LibretroEnv",
    "NES_JOYPAD_MASK",
    "NES_LIBRETRO_CORE_NAMES",
    "NES_NUM_BUTTONS",
    "NES_RAM_SIZE",
    "NES_SRAM_BASE",
    "SNES_JOYPAD_MASK",
    "SNES_LIBRETRO_CORE_NAMES",
    "SNES_NUM_BUTTONS",
    "SNES_SRAM_BASE",
    "SNES_WRAM_BASE",
    "SmeditCpuDebugState",
    "buttons_to_joypad_mask",
    "core_extension",
    "core_search_dirs",
    "ensure_host_library",
    "find_libretro_core",
    "find_libsnes_core",
    "find_smedit_core",
    "find_smedit_root",
    "list_libretro_cores",
    "make_libretro_env",
]
