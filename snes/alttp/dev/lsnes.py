"""Headless native lsnes/bsnes v085 adapter for A Link to the Past."""

from __future__ import annotations

import hashlib
import os
import select
import shutil
import subprocess
import tempfile
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import BinaryIO
from zipfile import BadZipFile, ZipFile

import numpy as np

from alttp.paths import REPO_ROOT
from alttp.ram import WRAM_IDX
from alttp.tas.catalog import JP_SHA1, USA_SHA1
from retro_harness.actions import SNES_ACTION_SIZE

BACKEND = "lsnes"
CORE = "bsnes v085 (Compatibility core)"
SNES_WRAM_BANK = 0x7E0000
LOW_WRAM = 0x2000
SAVE_WRAM_OFFSET = 0xF000
SAVE_WRAM_SIZE = 0x1000
FAST_RAM_SIZE = LOW_WRAM + SAVE_WRAM_SIZE
WRAM_SIZE = 0x20000
RETRO_RAM_SIZE = WRAM_IDX + WRAM_SIZE
TIMEOUT = 30
BUTTON_WEIGHTS = 1 << np.arange(SNES_ACTION_SIZE)

ROM_BY_REGION: dict[str, tuple[Path, str]] = {
    "us": (REPO_ROOT / "roms" / "zelda3.sfc", USA_SHA1.lower()),
    "jp": (REPO_ROOT / "roms" / "zelda3_jp.sfc", JP_SHA1.lower()),
}


def _find_binary(env_var: str | None, name: str) -> str | None:
    if env_var and (custom := os.environ.get(env_var)):
        found = shutil.which(custom)
        if found:
            return str(Path(found).resolve())
    found = shutil.which(name)
    if found:
        return str(Path(found).resolve())
    local = Path.home() / ".local" / "bin" / name
    if local.is_file() and os.access(local, os.X_OK):
        return str(local.resolve())
    return None


def resolve_rom_path(*, region: str = "us", rom: Path | None = None) -> tuple[Path, str]:
    """Return ``(rom_path, rom_sha256)`` for ALttP US or JP ROM."""
    if rom is not None:
        rom_path = Path(rom).resolve(strict=True)
        return rom_path, hashlib.sha256(rom_path.read_bytes()).hexdigest()
    key = region.lower()
    if key not in ROM_BY_REGION:
        raise ValueError(f"unknown ALttP region {region!r}; choose from {tuple(ROM_BY_REGION)}")
    rom_path, expected_sha1 = ROM_BY_REGION[key]
    if not rom_path.is_file():
        raise FileNotFoundError(f"ALttP {key.upper()} ROM missing: {rom_path}")
    data = rom_path.read_bytes()
    actual_sha1 = hashlib.sha1(data).hexdigest().lower()
    if actual_sha1 != expected_sha1:
        raise ValueError(
            f"ALttP {key.upper()} ROM SHA1 mismatch: {actual_sha1} != {expected_sha1}"
        )
    return rom_path.resolve(), hashlib.sha256(data).hexdigest()


class _Memory:
    def __init__(self, env: LsnesEnv):
        self._env = env

    @property
    def blocks(self) -> dict[int, bytes]:
        return {SNES_WRAM_BANK: self._env._full_wram()}

    def assign(self, *args: object) -> None:
        raise RuntimeError("lsnes sessions expose read-only WRAM")


class _Core:
    def __init__(self, env: LsnesEnv):
        self._env = env
        self._mask = 0

    def set_button_mask(self, action: np.ndarray, player: int) -> None:
        values = np.asarray(action)
        if (
            player != 0
            or values.shape != (SNES_ACTION_SIZE,)
            or not ((values == 0) | (values == 1)).all()
        ):
            raise ValueError("lsnes requires a binary SNES-12 action for player 1")
        self._mask = int(values @ BUTTON_WEIGHTS)

    def step(self) -> None:
        self._env._step(self._mask)

    def get_state(self) -> bytes:
        self._env._request("save")
        return self._env._checkpoint.read_bytes()

    def set_state(self, state: bytes) -> None:
        try:
            with ZipFile(BytesIO(state)) as archive:
                if (
                    "savestate" not in archive.namelist()
                    or archive.read("coreversion").decode().strip() != CORE
                    or archive.read("rom.sha256").decode().strip() != self._env.rom_sha256
                ):
                    raise ValueError("lsnes checkpoint does not match this ROM and core")
        except (BadZipFile, KeyError) as exc:
            raise ValueError("lsnes requires a native lsnes save state") from exc
        self._env._checkpoint.write_bytes(state)
        self._env._request("load")
        self._env._read_ram()
        self._mask = 0


class LsnesEnv:
    """Controller-facing subset of RetroEnv backed by native lsnes + bsnes v085.

    ``get_ram()`` exposes the exact 147,456-byte layout expected by
    ``alttp.ram.read_snapshot()`` and ``alttp.ram.read_inventory()`` (low WRAM
    at ``[0:0x2000]`` and save/inventory/flag WRAM ``$F000..$FFFF`` at
    ``[WRAM_IDX+0xF000:WRAM_IDX+0x10000]``). Full 128KB WRAM is available via
    ``env.data.memory.blocks[0x7E0000]`` or ``env.read_full_wram()``.
    """

    backend = BACKEND
    movie = None

    def __init__(
        self,
        *,
        region: str = "us",
        rom: Path | None = None,
        movie: Path | None = None,
    ):
        self.region = region.lower()
        self._movie = Path(movie).resolve(strict=True) if movie else None
        self._lsnes = _find_binary("RETRO_ALTTP_LSNES", "lsnes")
        self._xvfb = _find_binary(None, "Xvfb")
        if not self._lsnes or not self._xvfb:
            raise RuntimeError(
                "lsnes backend requires native lsnes on PATH (or RETRO_ALTTP_LSNES) and Xvfb"
            )
        self.rom_path, self.rom_sha256 = resolve_rom_path(region=self.region, rom=rom)
        self.em = _Core(self)
        self.data = SimpleNamespace(memory=_Memory(self), update_ram=lambda: None)
        self._wram = b""
        self._ram = np.zeros(RETRO_RAM_SIZE, dtype=np.uint8)
        self._lsnes_process: subprocess.Popen | None = None
        self._display_process: subprocess.Popen | None = None
        self._directory: tempfile.TemporaryDirectory | None = None
        self._requests: BinaryIO | None = None
        self._responses: BinaryIO | None = None
        self._log: Path | None = None

    def __enter__(self) -> LsnesEnv:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @staticmethod
    def _pipe(*, read: bool) -> tuple[BinaryIO, int]:
        reader, writer = os.pipe()
        if read:
            return os.fdopen(reader, "rb"), writer
        return os.fdopen(writer, "wb"), reader

    def reset(self) -> tuple[None, dict]:
        self.close()
        self._directory = tempfile.TemporaryDirectory(prefix="retro-alttp-lsnes-")
        directory = Path(self._directory.name)
        self._checkpoint = directory / "checkpoint.lsmv"
        self._log = directory / "lsnes.log"
        env = dict(os.environ)
        env.pop("WAYLAND_DISPLAY", None)
        env.pop("WAYLAND_SOCKET", None)
        env.update(
            GDK_BACKEND="x11",
            SDL_AUDIODRIVER="dummy",
            XDG_CONFIG_HOME=str(directory / "config"),
            XDG_DATA_HOME=str(directory / "data"),
            XDG_CACHE_HOME=str(directory / "cache"),
        )
        try:
            display, display_fd = self._pipe(read=True)
            with display:
                try:
                    self._display_process = subprocess.Popen(
                        [
                            self._xvfb,
                            "-displayfd",
                            str(display_fd),
                            "-screen",
                            "0",
                            "800x600x24",
                            "-nolisten",
                            "tcp",
                            "-ac",
                            "-terminate",
                        ],
                        pass_fds=(display_fd,),
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                finally:
                    os.close(display_fd)
                if not select.select([display], [], [], TIMEOUT)[0] or not (
                    number := display.readline().strip()
                ):
                    raise RuntimeError("Xvfb did not start")
            env["DISPLAY"] = ":" + number.decode()
            self._requests, input_fd = self._pipe(read=False)
            self._responses, output_fd = self._pipe(read=True)
            try:
                env.update(
                    RETRO_ALTTP_LSNES_REQUESTS=f"/proc/self/fd/{input_fd}",
                    RETRO_ALTTP_LSNES_REPLIES=f"/proc/self/fd/{output_fd}",
                )
                script = Path(__file__).with_name("lsnes_bridge.lua")
                args = [self._lsnes, f"--rom-a={self.rom_path}", f"--lua={script}"]
                args += [str(self._movie)] if self._movie else ["--rom-type=snes"]
                with (directory / "stdout.log").open("wb") as log:
                    self._lsnes_process = subprocess.Popen(
                        args,
                        cwd=directory,
                        env=env,
                        pass_fds=(input_fd, output_fd),
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
            finally:
                os.close(input_fd)
                os.close(output_fd)
            mode = self._reply().decode()
            if (mode == "playback") != bool(self._movie):
                raise RuntimeError(f"unexpected lsnes startup mode {mode}")
            if CORE not in self._log.read_text(errors="replace"):
                raise RuntimeError(f"lsnes did not boot {CORE}")
            self._read_ram()
            self.em._mask = 0
            return None, {}
        except BaseException:
            self.close()
            raise

    def _failure(self, message: str) -> RuntimeError:
        details = []
        if self._log:
            for path in (self._log, self._log.with_name("stdout.log")):
                if path.is_file():
                    details.extend(path.read_text(errors="replace").splitlines()[-8:])
        return RuntimeError("\n".join([message, *details]))

    def _reply(self) -> bytes:
        assert self._responses is not None
        if not select.select([self._responses], [], [], TIMEOUT)[0]:
            raise self._failure("lsnes bridge response timed out")
        header = self._responses.readline()
        if not header or header[:1] not in (b"+", b"-"):
            raise self._failure("lsnes bridge exited or sent an invalid response")
        size = int(header[1:])
        payload = self._responses.read(size)
        if len(payload) != size:
            raise self._failure("lsnes bridge returned a truncated response")
        if header.startswith(b"-"):
            raise self._failure(payload.decode())
        return payload

    def _request(self, command: str) -> bytes:
        if self._requests is None:
            raise RuntimeError("reset the lsnes environment before use")
        try:
            self._requests.write(command.encode() + b"\n")
            self._requests.flush()
        except BrokenPipeError as exc:
            raise self._failure("lsnes bridge exited") from exc
        return self._reply()

    def _set_ram(self, fast_ram: bytes) -> None:
        if len(fast_ram) != FAST_RAM_SIZE:
            raise self._failure(
                f"lsnes returned {len(fast_ram)} bytes for a {FAST_RAM_SIZE}-byte ALttP RAM read"
            )
        ram = np.zeros(RETRO_RAM_SIZE, dtype=np.uint8)
        low = np.frombuffer(fast_ram[:LOW_WRAM], dtype=np.uint8)
        high = np.frombuffer(fast_ram[LOW_WRAM:], dtype=np.uint8)
        ram[:LOW_WRAM] = low
        ram[WRAM_IDX : WRAM_IDX + LOW_WRAM] = low
        ram[WRAM_IDX + SAVE_WRAM_OFFSET : WRAM_IDX + SAVE_WRAM_OFFSET + SAVE_WRAM_SIZE] = high
        self._ram = ram
        self._wram = b""

    def _read_ram(self) -> None:
        self._set_ram(self._request("snap"))

    def _full_wram(self) -> bytes:
        if not self._wram:
            self._wram = self._ram[:LOW_WRAM].tobytes() + self._request(
                f"read {LOW_WRAM} {WRAM_SIZE - LOW_WRAM}"
            )
        return self._wram

    def read_full_wram(self) -> bytes:
        """Read the full 128KB WRAM bank ($7E0000..$7FFFFF) from lsnes."""
        return self._full_wram()

    def get_ram(self) -> np.ndarray:
        return self._ram

    def snapshot_digest(self) -> str:
        return self._request("digest").decode()

    def _step(self, mask: int) -> None:
        self._set_ram(self._request(f"step {mask}"))

    def step(self, action: np.ndarray) -> tuple[None, float, bool, bool, dict]:
        self.em.set_button_mask(action, 0)
        self.em.step()
        return None, 0.0, False, False, {}

    def action_to_array(self, action: np.ndarray) -> list[np.ndarray]:
        return [action]

    def close(self) -> None:
        if self._requests is not None:
            try:
                self._requests.write(b"quit\n")
                self._requests.flush()
            except BrokenPipeError:
                pass
            finally:
                self._requests.close()
            self._requests = None
        for process in (self._lsnes_process, self._display_process):
            if process is None:
                continue
            try:
                process.wait(timeout=1 if process is self._lsnes_process else 0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        self._lsnes_process = self._display_process = None
        if self._responses is not None:
            self._responses.close()
            self._responses = None
        if self._directory is not None:
            self._directory.cleanup()
            self._directory = None
