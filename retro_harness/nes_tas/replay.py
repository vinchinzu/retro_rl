"""Play NES movies on our own core, exactly as FCEUX does or re-timed for stable-retro.

Two timings, one core (``retro_harness.fastcore.nes``):

* **movie timing** (:func:`replay`): the core's FCEUX switch, ``fn_set_fceux``. It
  changes the two things in which fceumm differs from FCEUX: the RAM pattern at
  power-on and one CPU cycle per sprite DMA. Movies made on FCEU/FCEUX's old PPU
  then run frame for frame. Save states from it load in stable-retro.
* **stock timing** (:func:`retime`): the machine stable-retro runs. Movie input is
  fed per controller poll, not per frame, so a lag frame more or less does not
  shift the rest of the tape. Games whose random numbers count CPU cycles or read
  power-on RAM still leave the movie's path; :class:`Retimed` says where.

A movie is a reference, not a clear of ours: label anything derived from one.
"""

from __future__ import annotations

import ctypes
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import numpy as np

from retro_harness.controls import NES_RIGHT
from retro_harness.nes_tas.movie import CMD_POWER, CMD_RESET, NesMovie, masks_to_rows, rows_to_masks

RAM = 0x800
BOOT_IDLE = 3  # frames stable-retro has already run when reset() returns
SYNC_FLOOR = 0.85  # share of RAM equal to the movie's; a run that has left it sits near 0.6
SYNC_WINDOW = 60
# _pad_works: look every 10 frames, hold Right for 24
PROBE_EVERY, PROBE_HOLD = 10, 24
PROBE_BLANK = 0.97  # one colour over more than this share is an empty screen
PROBE_FADE = 0.15  # change of brightness while idle that counts as a fade
PROBE_PIXELS = 30


def fresh_pool(workers: int = 1) -> ProcessPoolExecutor:
    """A pool that gives every job its own process, which each :class:`MovieCore` needs."""
    return ProcessPoolExecutor(workers, mp_context=get_context("spawn"), max_tasks_per_child=1)


class MovieCore:
    """One NES at power-on that takes movie rows.

    One per process: the core keeps sound and cartridge state in globals that a
    second load does not clear, which is enough to send a replay off course.
    """

    _opened = False

    def __init__(self, rom: Path | str, *, stock: bool = False) -> None:
        from retro_harness.fastcore.nes import blank_cartridge_ram, core_path, make_nes_env
        from retro_harness.libretro import make_libretro_env

        if MovieCore._opened:
            raise RuntimeError("this process has already run a movie; use a fresh one (see replay.fresh_pool)")
        self._lib = ctypes.CDLL(str(core_path()))
        for name in ("fn_polls", "fn_set_fceux"):
            if not hasattr(self._lib, name):
                raise RuntimeError(f"{core_path()} lacks {name}; run retro_harness/fastcore/build_nes.sh")
        self._lib.fn_polls.restype = ctypes.c_uint
        # Set before the ROM loads: power-on reads it, and a second power cycle
        # would keep what the first one left in cartridge RAM and the APU.
        self._lib.fn_set_fceux(ctypes.c_int(0 if stock else 1))
        if stock:
            self.env = make_nes_env(rom)
            self.env.reset()
        else:
            with blank_cartridge_ram():
                self.env = make_libretro_env(rom, backend="fceumm", core_path=core_path(), boot_idle_frames=0)
        MovieCore._opened = True
        self.em = self.env.em
        self._polls = self._lib.fn_polls()

    def step(self, p1: int, p2: int = 0, command: int = 0) -> bool:
        """Run one frame; returns True when the game read the pad (False = lag frame)."""
        if command & CMD_POWER:
            raise NotImplementedError("a power cycle in the middle of a movie")
        if command & CMD_RESET:
            self.em.reset()
        self.em._lib.lh_set_buttons(1, int(p2))
        self.em.step_mask(int(p1))
        before, self._polls = self._polls, self._lib.fn_polls()
        return self._polls != before

    def ram(self) -> np.ndarray:
        return np.frombuffer(self.env.wram, dtype=np.uint8)[:RAM].copy()

    def sync_polls(self) -> None:
        """Forget polls made while looking ahead from a state."""
        self._polls = self._lib.fn_polls()

    def screen(self) -> np.ndarray:
        """Picture of the next frame, without advancing the run."""
        state = self.em.get_state()
        self.em.set_capture(video=True, audio=False)
        self.em.step_mask(0)
        self.env._render = True
        picture = np.array(self.env.render())
        self.env._render = False
        self.em.set_capture(video=False, audio=False)
        self.em.set_state(state)
        self.sync_polls()
        return picture

    def close(self) -> None:
        self.env.close()
        self._lib.fn_set_fceux(ctypes.c_int(0))


@dataclass
class Trace:
    """RAM after each movie frame, and whether that frame read the pad."""

    ram: np.ndarray  # (frames, 2048) uint8
    polled: np.ndarray  # (frames,) bool


def _inputs(movie: NesMovie) -> tuple[np.ndarray, np.ndarray, list[int]]:
    # The command on the first row is the power-on the core has just done.
    return movie.masks(), rows_to_masks(movie.frames_p2 or [[0] * 9] * movie.num_frames), [0, *movie.commands[1:]]


def play(movie: NesMovie, core: MovieCore, *, tail: int = 0) -> Iterator[tuple[int, bool]]:
    """Feed the movie to ``core``; yields ``(frame, polled)`` after every frame, ``tail`` idle frames last."""
    p1, p2, commands = _inputs(movie)
    for i in range(movie.num_frames):
        yield i, core.step(p1[i], p2[i], commands[i])
    for i in range(tail):
        yield movie.num_frames + i, core.step(0)


def replay(movie: NesMovie, rom: Path | str, *, tail: int = 0) -> Trace:
    """Run a movie frame for frame in movie timing and record RAM."""
    core = MovieCore(rom)
    total = movie.num_frames + tail
    trace = Trace(np.zeros((total, RAM), np.uint8), np.zeros(total, bool))
    for i, polled in play(movie, core, tail=tail):
        trace.ram[i], trace.polled[i] = core.ram(), polled
    core.close()
    return trace


def first_difference(ours: Trace, reference: Trace) -> int | None:
    """First frame whose RAM or lag flag is not the reference's, or None."""
    n = min(len(ours.ram), len(reference.ram))
    same = (ours.ram[:n] == reference.ram[:n]).all(axis=1) & (ours.polled[:n] == reference.polled[:n])
    bad = np.flatnonzero(~same)
    return int(bad[0]) if len(bad) else None


@dataclass
class Retimed:
    """A movie as a stable-retro tape."""

    actions: np.ndarray  # (frames, 9) int8, from env.reset() at State.NONE
    actions_p2: np.ndarray  # the second pad; some one-player movies use it too
    sync: np.ndarray  # share of RAM equal to the movie's, at each controller poll
    left_at: int | None  # movie frame where the run leaves the movie's path
    frame_of_poll: np.ndarray

    @property
    def share(self) -> float:
        """How much of the movie the tape follows, 0 to 1."""
        if self.left_at is None:
            return 1.0
        return float(np.searchsorted(self.frame_of_poll, self.left_at) / max(1, len(self.frame_of_poll)))


def retime(movie: NesMovie, rom: Path | str, reference: Trace) -> Retimed:
    """Re-time a movie for stable-retro, one movie input per controller poll."""
    p1, p2, commands = _inputs(movie)
    live = np.flatnonzero(reference.polled[: movie.num_frames])
    core = MovieCore(rom, stock=True)
    at = int(np.searchsorted(live, BOOT_IDLE))
    live = live[at:]
    fed: list[int] = []  # movie frame whose input each of our frames took
    sync = np.zeros(len(live), np.float32)
    done = 0
    limit = movie.num_frames + 6000
    while done < len(live) and len(fed) < limit:
        frame = live[done]
        fed.append(int(frame))
        if core.step(p1[frame], p2[frame], commands[frame]):
            sync[done] = (core.ram() == reference.ram[frame]).mean()
            done += 1
    core.close()
    sync, live = sync[:done], live[:done]
    left = None
    if done >= SYNC_WINDOW:
        mean = np.convolve(sync, np.ones(SYNC_WINDOW) / SYNC_WINDOW, "valid")
        low = np.flatnonzero(mean < SYNC_FLOOR)
        left = int(live[low[0]]) if len(low) else None
    return Retimed(masks_to_rows(p1[fed]), masks_to_rows(p2[fed]), sync, left, live)


# ---------------------------------------------------------------- pins


def change_frames(trace: Trace, address: int, *, hold: int = 30) -> list[tuple[int, int]]:
    """``(frame, value)`` each time RAM ``address`` takes a new value and keeps it ``hold`` frames."""
    column = trace.ram[:, address]
    starts = np.flatnonzero(np.diff(column, prepend=~column[:1]))
    ends = np.append(starts[1:], len(column))
    found: list[tuple[int, int]] = []
    for start, end in zip(starts, ends):
        if end - start >= hold and (not found or found[-1][1] != int(column[start])):
            found.append((int(start), int(column[start])))
    return found


def _pad_works(core: MovieCore) -> bool:
    """Whether the game is on screen and holding Right changes the picture: False in fades and cutscenes."""
    now = core.screen().astype(np.int16)
    _, counts = np.unique(now.reshape(-1, 3), axis=0, return_counts=True)
    if counts.max() > PROBE_BLANK * counts.sum():
        return False
    state, seen = core.em.get_state(), []
    for mask in (0, 1 << NES_RIGHT):
        for _ in range(PROBE_HOLD):
            core.step(mask)
        seen.append(core.screen().astype(np.int16))
        core.em.set_state(state)
    core.sync_polls()
    idle, held = seen
    steady = abs(idle.mean() - now.mean()) <= PROBE_FADE * now.mean()
    return bool(steady and (idle != held).any(axis=2).sum() >= PROBE_PIXELS)


@dataclass
class Pin:
    path: Path
    stage: int
    stage_from: int  # movie frame where the stage byte took this value
    frame: int  # movie frame the state was saved after
    playable: bool  # False: the pad never did anything here, saved at stage_from


def save_pins(
    movie: NesMovie, rom: Path | str, stages: Sequence[tuple[int, int]], out_dir: Path | str, *, stem: str
) -> list[Pin]:
    """Save a stable-retro state for each ``(frame, stage)``, at the first frame where the pad works."""
    from retro_harness.env import write_state_bytes

    stages = sorted(stages)
    ends = [start for start, _ in stages[1:]] + [movie.num_frames]
    core = MovieCore(rom)
    pins: list[Pin] = []
    fallback = b""

    def save(frame: int, playable: bool, state: bytes) -> None:
        start, stage = stages[len(pins)]
        path = Path(out_dir) / f"{stem}_s{stage:02X}_f{frame:06d}.state"
        write_state_bytes(path, state)
        pins.append(Pin(path, stage, start, frame, playable))

    for i, _ in play(movie, core):
        if len(pins) == len(stages):
            break
        start, end = stages[len(pins)][0], ends[len(pins)]
        if i < start:
            continue
        if i == start:
            fallback = core.em.get_state()
        if (i - start) % PROBE_EVERY == 0 and _pad_works(core):
            save(i, True, core.em.get_state())
        elif i == end - 1:
            save(start, False, fallback)
    core.close()
    return pins


def contact_sheet(pictures: list[np.ndarray], out: Path | str, *, columns: int = 8) -> Path:
    from PIL import Image

    cell = (160, 150)
    rows = (len(pictures) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * cell[0], rows * cell[1]))
    for i, picture in enumerate(pictures):
        sheet.paste(Image.fromarray(picture).resize(cell), ((i % columns) * cell[0], (i // columns) * cell[1]))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out


def film(
    movie: NesMovie, rom: Path | str, out: Path | str, *, at: Iterable[int] = (), shots: int = 32, tail: int = 900
) -> Path:
    """Contact sheet of a replay in movie timing: at the given frames, or evenly to ``tail`` past the end."""
    total = movie.num_frames + tail
    wanted = set(at) or set(range(total // shots - 1, total, max(1, total // shots)))
    core = MovieCore(rom)
    pictures = [core.screen() for i, _ in play(movie, core, tail=tail) if i in wanted]
    core.close()
    return contact_sheet(pictures, out)
