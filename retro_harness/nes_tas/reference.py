"""Run a movie in the installed FCEUX, headless, and read back RAM and lag per frame.

This is the outside check on :mod:`retro_harness.nes_tas.replay`. It needs ``fceux``
and ``Xvfb``. FCEUX gets a throwaway home directory, so the user's settings and
saves stay as they are. It crashes on exit after a script; the data is complete
by then, so the output size decides, not the exit code.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from retro_harness.nes_tas.movie import NesMovie, parse_movie, write_fm2
from retro_harness.nes_tas.replay import RAM, Trace, contact_sheet

LUA = Path(__file__).with_name("fceux_dump.lua")
_FPS_FLOOR = 400  # slowest FCEUX seen under a full machine, for the timeout


def available() -> bool:
    return bool(shutil.which("fceux") and shutil.which("Xvfb"))


def _start_display(home: Path) -> tuple[subprocess.Popen[bytes], str]:
    read, write = os.pipe()
    server = subprocess.Popen(
        ["Xvfb", "-displayfd", str(write), "-screen", "0", "640x480x24", "-nolisten", "tcp"],
        pass_fds=(write,), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=home,
    )
    os.close(write)
    with os.fdopen(read) as pipe:
        number = pipe.readline().strip()
    if not number:
        server.wait()
        raise RuntimeError("Xvfb did not start")
    return server, f":{number}"


def run_fceux(movie: NesMovie | Path | str, rom: Path | str, *, tail: int = 0, sheet: Path | None = None) -> Trace:
    """Play ``movie`` in FCEUX and return RAM and poll flags aligned with :func:`replay`."""
    if not available():
        raise RuntimeError("the FCEUX check needs fceux and Xvfb on PATH")
    if not isinstance(movie, NesMovie):
        movie = parse_movie(movie)
    frames = movie.num_frames + tail
    with tempfile.TemporaryDirectory(prefix="fceux-") as tmp:
        home = Path(tmp)
        (home / ".fceux").mkdir()
        (home / ".fceux" / "fceux.cfg").write_text("")  # its absence opens a setup dialog
        tape = movie.path
        if tape.suffix.lower() != ".fm2" or tape.read_bytes()[:2] in (b"PK", b"\x1f\x8b"):
            tape = write_fm2(movie, home / "movie.fm2", rom=rom)
        out = home / "trace.bin"
        server, display = _start_display(home)
        env = {
            **os.environ, "HOME": str(home), "XDG_CONFIG_HOME": str(home / ".config"), "DISPLAY": display,
            "QT_QPA_PLATFORM": "xcb", "SDL_AUDIODRIVER": "dummy", "LIBGL_ALWAYS_SOFTWARE": "1",
            "TAS_OUT": str(out), "TAS_FRAMES": str(frames + 1), "TAS_SHOTS": "32" if sheet else "0",
        }
        size = (frames + 1) * (RAM + 1)
        emulator = subprocess.Popen(
            ["fceux", "--sound", "0", "--playmov", str(tape.resolve()), "--loadlua", str(LUA), str(Path(rom).resolve())],
            env=env, cwd=home, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, preexec_fn=_no_core_dump,
        )
        try:
            deadline = time.monotonic() + 30 + frames / _FPS_FLOOR
            while emulator.poll() is None and time.monotonic() < deadline:
                time.sleep(0.2)
        finally:
            if emulator.poll() is None:
                emulator.kill()
            emulator.wait()
            server.terminate()
            server.wait()
        got = out.stat().st_size if out.exists() else 0
        if got != size:
            raise RuntimeError(f"FCEUX stopped after {got // (RAM + 1)} of {frames + 1} frames")
        data = np.fromfile(out, np.uint8).reshape(-1, RAM + 1)
        if sheet:
            contact_sheet(_read_gd(Path(f"{out}.gd").read_bytes()), sheet)
    # The script's first row is the machine before the movie's first frame.
    return Trace(data[1:, 1:], data[1:, 0] == 0)


def _no_core_dump() -> None:
    import resource

    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def _read_gd(blob: bytes) -> list[np.ndarray]:
    """Truecolor gd images back to back: 11 header bytes, then ARGB."""
    pictures, at = [], 0
    while at + 11 <= len(blob):
        width, height = int.from_bytes(blob[at + 2 : at + 4], "big"), int.from_bytes(blob[at + 4 : at + 6], "big")
        end = at + 11 + width * height * 4
        pictures.append(np.frombuffer(blob[at + 11 : end], np.uint8).reshape(height, width, 4)[..., 1:])
        at = end
    return pictures
