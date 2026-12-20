"""Fast NES core for rollout workers: stable-retro's own fceumm, built for search.

``build_nes.sh`` compiles the fceumm source of the stable-retro wheel in the venv
with ``fceumm_fast.patch``. With video and audio off it draws only the pixels
that sprite-0 hit reads, synthesises no audio, and fast-forwards wait-for-NMI
loops. CPU, RAM, PPU, mapper and APU state stay equal to the wheel's core, so
its save states are interchangeable with stable-retro's and a tape found here
plays back there unchanged. Without a build (or with ``FASTCORE=0``) the same
host loads the wheel's core, which is slower and otherwise the same.

    python -m retro_harness.fastcore.nes verify [ROM[:STATE] ...]
    python -m retro_harness.fastcore.nes bench  [ROM[:STATE] ...]
    python -m retro_harness.fastcore.nes replay [TAPE.npz ...]
    python -m retro_harness.fastcore.nes train  ROM[:STATE] ...   (build_nes.sh --pgo runs this)

``verify`` plays the same seeded buttons on the wheel's core and the fast core
and compares the whole save state after every frame, plus the picture on the
frames it draws. The only bytes allowed to differ are ``NREG``, the noise
channel's shift register, which only the audio synthesis reads. With no
arguments it covers every ROM under ``nes/*/roms`` from power-on.

``replay`` plays power-on tapes (``actions``, one row per frame) from reset on
both cores and compares the final RAM with the ``final_ram_sha256`` of the
manifest beside the tape. Stable-retro's line is the proof; the fast core's is
the quick check while a route is being built. With no arguments it takes every
tape under ``nes/*/recordings`` that a manifest there names by ``tape_sha256``.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.util
import json
import os
import shutil
import struct
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
BUILT_LIB = Path(__file__).with_name("fceumm_fast_libretro.so")

_RIGHT, _LEFT, _UP, _DOWN, _A, _B, _START, _SELECT = 128, 64, 16, 32, 256, 1, 8, 4
# Held chords a search tries; START shows up often enough to leave menus.
_CHORDS = (
    0, _RIGHT, _RIGHT | _B, _RIGHT | _A, _RIGHT | _A | _B, _LEFT, _LEFT | _B, _LEFT | _A, _DOWN, _DOWN | _B,
    _UP, _UP | _B, _A, _B, _A | _B, _RIGHT | _UP, _RIGHT | _DOWN, _START, _START, _SELECT,
)


def wheel_core() -> Path:
    """The fceumm core shipped inside the installed stable-retro wheel."""
    spec = importlib.util.find_spec("stable_retro")  # importing it costs each worker 0.3 s
    if spec is None or spec.origin is None:
        raise RuntimeError("stable-retro is not installed; run `uv sync`")
    return Path(spec.origin).parent / "cores" / "fceumm_libretro.so"


@contextmanager
def blank_cartridge_ram() -> Iterator[None]:
    """Power an NES core on with zeroed battery RAM, as a new cartridge has.

    fceumm leaves battery-backed RAM as ``malloc`` returned it, so Kirby's
    Adventure and Zelda II booted differently in every process and no power-on
    tape could be replayed exactly. glibc's ``M_PERTURB`` fills new blocks with
    the complement of its argument: 0xFF gives zeros.
    """
    m_perturb = -6
    mallopt = getattr(ctypes.CDLL(None), "mallopt", None)
    if mallopt is None:  # not glibc
        yield
        return
    mallopt(m_perturb, 0xFF)
    try:
        yield
    finally:
        mallopt(m_perturb, 0)


def core_path() -> Path:
    """``FASTCORE_NES_LIB``, else our build, else the wheel's core."""
    override = os.environ.get("FASTCORE_NES_LIB")
    if override:
        return Path(override)
    if os.environ.get("FASTCORE", "1") != "0" and BUILT_LIB.is_file():
        return BUILT_LIB
    return wheel_core()


def is_fast() -> bool:
    return core_path() != wheel_core()


_PRIVATE: tempfile.TemporaryDirectory | None = None


def _private_wheel_core() -> Path:
    """A copy of the wheel's core: dlopen of the same file would share stable-retro's live globals."""
    global _PRIVATE
    if _PRIVATE is None:
        _PRIVATE = tempfile.TemporaryDirectory(prefix="fastnes-")
        shutil.copy(wheel_core(), Path(_PRIVATE.name) / "fceumm_libretro.so")
    return Path(_PRIVATE.name) / "fceumm_libretro.so"


def make_nes_env(rom_path: str | Path, *, render: bool = False, audio: bool = False) -> Any:
    """A ``LibretroEnv`` whose power-on and save states match stable-retro's."""
    from retro_harness.libretro import make_libretro_env

    lib = core_path() if is_fast() else _private_wheel_core()
    return make_libretro_env(rom_path, backend="fceumm", core_path=lib, render=render, audio=audio)


# ---------------------------------------------------------------- checking


def nreg_offset(blob: bytes) -> int:
    """Offset of the two ``NREG`` bytes in a raw fceumm state."""
    at = 16
    while at + 5 <= len(blob):
        size = struct.unpack_from("<I", blob, at + 1)[0]
        entry, end = at + 5, at + 5 + size
        while entry + 8 <= end:
            width = struct.unpack_from("<I", blob, entry + 4)[0]
            if blob[entry : entry + 4] == b"NREG":
                return entry + 8
            entry += 8 + width
        at = end
    raise ValueError("no NREG entry: not an fceumm state")


def field_at(blob: bytes, offset: int) -> str:
    """Name of the state entry holding ``offset`` (for mismatch reports)."""
    at = 16
    while at + 5 <= len(blob):
        size = struct.unpack_from("<I", blob, at + 1)[0]
        entry, end = at + 5, at + 5 + size
        while entry + 8 <= end:
            width = struct.unpack_from("<I", blob, entry + 4)[0]
            if entry <= offset < entry + 8 + width:
                name = blob[entry : entry + 4].rstrip(b"\0").decode("latin-1")
                return f"{name}+0x{offset - entry - 8:X}"
            entry += 8 + width
        at = end
    return f"@{offset}"


def _split(case: str) -> tuple[str, str | None]:
    rom, sep, state = case.partition(".nes:")
    return (rom + ".nes", state) if sep else (case, None)


def _label(case: str) -> str:
    rom, state = _split(case)
    return Path(rom).stem + (f" : {Path(state).stem}" if state else " : power-on")


def _masks(frames: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    held = rng.choice(np.array(_CHORDS, dtype=np.uint16), size=frames // 4 + 1)
    return np.repeat(held, 4)[:frames]


def _rows(masks: np.ndarray) -> np.ndarray:
    return ((masks[:, None] >> np.arange(9)) & 1).astype(np.uint8)


def _rgb565(rgb: np.ndarray) -> np.ndarray:
    """The bits the core drew; the two hosts fill the low ones differently."""
    return rgb >> np.array([3, 2, 3], dtype=np.uint8)


def default_cases() -> list[str]:
    return [str(p) for p in sorted(REPO_ROOT.glob("nes/*/roms/*.nes")) if p.exists()]


def _verify_one(args: tuple[str, int, int, int]) -> tuple[str, int | None, str]:
    """First differing frame (or None) and what differs."""
    case, frames, seed, draw_every = args
    import stable_retro

    from retro_harness.env import read_state_bytes

    rom, state = _split(case)
    stock = stable_retro.RetroEmulator(rom)
    fast = make_nes_env(rom)
    start = read_state_bytes(state) if state else stock.get_state()
    stock.set_state(start)
    fast.em.set_state(start)
    noise = nreg_offset(start)
    masks = _masks(frames, seed)
    for frame, (mask, row) in enumerate(zip(masks.tolist(), _rows(masks))):
        # Frames drawn now and then prove the switch leaves nothing behind.
        draw = draw_every > 0 and frame % draw_every == draw_every - 1
        if draw:
            fast.em.set_capture(video=True, audio=False)
        stock.set_button_mask(row, 0)
        stock.step()
        fast.em.step_mask(mask)
        if frame > 0 and frame % 113 == 0:
            # Prove flat fast snapshots match stock save/restore byte-for-byte
            # (both run GameStateRestore, e.g. MMC1 resetting lreset = 0).
            stock.set_state(stock.get_state())
            fast.em.set_state(fast.em.get_fast_state())
        a, b = bytearray(stock.get_state()), bytearray(fast.em.get_state())
        a[noise : noise + 2] = b[noise : noise + 2] = b"\0\0"
        if a != b:
            diff = np.flatnonzero(np.frombuffer(a, np.uint8) != np.frombuffer(b, np.uint8))
            return case, frame, ", ".join(dict.fromkeys(field_at(bytes(a), int(i)) for i in diff[:40]))
        if draw:
            fast._render = True
            same = np.array_equal(_rgb565(stock.get_screen()), _rgb565(fast.render()))
            fast._render = False
            fast.em.set_capture(video=False, audio=False)
            if not same:
                return case, frame, "picture"
    return case, None, ""


def verify(cases: Sequence[str], frames: int, seed: int, jobs: int, draw_every: int = 97) -> int:
    """Compare the fast core with the wheel's on every case; returns how many differ."""
    bad = 0
    work = [(case, frames, seed + i, draw_every) for i, case in enumerate(cases)]
    # One process per case: both cores keep global state.
    with ProcessPoolExecutor(jobs, mp_context=get_context("spawn"), max_tasks_per_child=1) as pool:
        for case, frame, what in pool.map(_verify_one, work):
            bad += frame is not None
            print(f"{'OK ' if frame is None else 'BAD'} {_label(case)}: "
                  f"{frames if frame is None else frame} frames identical{'' if frame is None else ' then ' + what}",
                  flush=True)
    return bad


def _bench_one(args: tuple[str, int]) -> tuple[str, float, float, float]:
    case, frames = args
    import stable_retro

    from retro_harness.env import read_state_bytes

    rom, state = _split(case)
    masks = _masks(frames, 1)
    rows = _rows(masks)
    stock = stable_retro.RetroEmulator(rom)
    fast = make_nes_env(rom)
    if state:
        start = read_state_bytes(state)
    else:
        for row in _rows(_masks(1500, 1)):  # get past the title
            stock.set_button_mask(row, 0)
            stock.step()
        start = stock.get_state()
    best = [0.0, 0.0]
    for _ in range(3):
        stock.set_state(start)
        t0 = time.perf_counter()
        for row in rows:
            stock.set_button_mask(row, 0)
            stock.step()
        best[0] = max(best[0], frames / (time.perf_counter() - t0))
        fast.em.set_state(start)
        t0 = time.perf_counter()
        fast.em.run_masks(masks, frames)
        best[1] = max(best[1], frames / (time.perf_counter() - t0))
    lib = ctypes.CDLL(str(core_path()))
    idle = 0.0
    if hasattr(lib, "fn_idle_cycles"):
        before = lib.fn_idle_cycles()
        fast.em.run_masks(masks, 300)
        idle = ((lib.fn_idle_cycles() - before) % 2**32) / (300 * 29780.5)
    # Measure save+restore round-trip latency (fast raw slot vs stock FCS).
    fsz = fast.em.fast_state_size
    c_buf = (ctypes.c_uint8 * fsz)()
    addr = ctypes.addressof(c_buf)
    t0 = time.perf_counter()
    for _ in range(500):
        fast.em.save_into(addr, fsz)
        fast.em.restore_from(addr, fsz)
    fast_sr_us = (time.perf_counter() - t0) / 500 * 1e6
    return case, best[0], best[1], idle, fast_sr_us


def bench(cases: Sequence[str], frames: int, jobs: int) -> None:
    with ProcessPoolExecutor(jobs, mp_context=get_context("spawn"), max_tasks_per_child=1) as pool:
        for case, stock, fast, idle, fast_sr_us in pool.map(_bench_one, [(c, frames) for c in cases]):
            print(
                f"{_label(case):52s} stock {stock:6.0f} fps  fast {fast:6.0f} fps  "
                f"{fast / stock:5.2f}x  idle {idle:4.0%}  s+r {fast_sr_us:4.2f}us",
                flush=True,
            )


def _claims(folder: Path) -> dict[str, str | None]:
    """``tape_sha256 -> final_ram_sha256`` of the manifests in ``folder``."""
    out: dict[str, str | None] = {}
    for path in folder.glob("*.json"):
        try:
            meta = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(meta, dict) and meta.get("tape_sha256"):
            out[meta["tape_sha256"]] = meta.get("final_ram_sha256") or out.get(meta["tape_sha256"])
    return out


def _load_tape(path: Path) -> np.ndarray | None:
    with np.load(path) as data:
        return np.ascontiguousarray(data["actions"], dtype=np.int8) if "actions" in data.files else None


def default_tapes() -> list[str]:
    tapes = []
    for path in sorted(REPO_ROOT.glob("nes/*/recordings/**/*.npz")):
        claims = _claims(path.parent)
        tape = _load_tape(path) if claims else None
        if tape is not None and hashlib.sha256(tape.tobytes()).hexdigest() in claims:
            tapes.append(str(path))
    return tapes


def _replay_one(args: tuple[str, str]) -> tuple[str, str, int, str, str | None, float]:
    """Final RAM hash of one tape on one core, and the one its manifest claims."""
    path, core = args
    tape = _load_tape(Path(path).resolve())
    if tape is None or tape.ndim != 2:
        raise ValueError(f"{path}: no (frames, buttons) `actions` array")
    game_dir = next(p for p in Path(path).resolve().parents if (p / "custom_integrations").is_dir())
    rom = next((game_dir / "custom_integrations").glob("*-Nes/rom.nes"))
    t0 = time.perf_counter()
    if core == "stock":
        import stable_retro

        from retro_harness.env import make_env

        env = make_env(rom.parent.name, stable_retro.State.NONE, game_dir, render_mode=None)
        env.reset()
        for row in tape.astype(np.uint8):
            env.em.set_button_mask(row, 0)
            env.em.step()
        env.data.update_ram()
    else:
        env = make_nes_env(rom)
        env.reset()
        env.em.run_masks(((tape != 0) << np.arange(tape.shape[1])).sum(1), len(tape))
    digest = hashlib.sha256(env.get_ram().tobytes()).hexdigest()
    claim = _claims(Path(path).resolve().parent).get(hashlib.sha256(tape.tobytes()).hexdigest())
    return path, core, len(tape), digest, claim, time.perf_counter() - t0


def replay(tapes: Sequence[str], jobs: int) -> int:
    """Play each tape from power-on on both cores; returns how many disagree with each other or the manifest."""
    bad = 0
    work = [(tape, core) for tape in tapes for core in ("stock", "fast")]
    with ProcessPoolExecutor(jobs, mp_context=get_context("spawn"), max_tasks_per_child=1) as pool:
        results = list(pool.map(_replay_one, work))
    for (path, _, frames, stock, claim, slow), (_, _, _, fast, _, quick) in zip(results[::2], results[1::2]):
        ok = stock == fast and claim in (None, stock)
        bad += not ok
        verdict = "no final RAM in a manifest" if claim is None else "manifest agrees" if claim == stock else "MANIFEST DIFFERS"
        print(f"{'OK ' if ok else 'BAD'} {Path(path).name}: {frames} frames, RAM {stock[:16]} on stable-retro ({slow:.0f} s), "
              f"{'same' if fast == stock else fast[:16]} on the fast core ({quick:.0f} s); {verdict}", flush=True)
    return bad


def _train_one(case: str) -> None:
    from retro_harness.env import read_state_bytes

    rom, state = _split(case)
    env = make_nes_env(rom)
    if state:
        env.em.set_state(read_state_bytes(state))
    masks = _masks(4000, 7)
    fsz = env.em.fast_state_size
    c_buf = (ctypes.c_uint8 * fsz)()
    addr = ctypes.addressof(c_buf)
    for at in range(0, len(masks), 8):  # save, hash and restore as often as a beam does
        env.em.run_masks(masks[at : at + 8], 8)
        env.em.hash_ram()
        env.em.save_into(addr, fsz)
        env.em.restore_from(addr, fsz)
    env.close()


def train(cases: Sequence[str]) -> None:
    for case in cases:  # one process per ROM; gcc merges the profiles at exit
        proc = get_context("spawn").Process(target=_train_one, args=(case,))
        proc.start()
        proc.join()
        if proc.exitcode:
            raise RuntimeError(f"training run failed on {case}")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="retro_harness.fastcore.nes", description=__doc__.split("\n\n")[0])
    ap.add_argument("mode", choices=("verify", "bench", "replay", "train"))
    ap.add_argument("cases", nargs="*", help="ROM.nes or ROM.nes:STATE (default: every ROM under nes/*/roms); replay: tapes")
    ap.add_argument("--frames", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=0, help="processes (0 = cpu_count - 4; bench: 1)")
    args = ap.parse_args(argv)
    jobs = args.jobs or max(1, (os.cpu_count() or 8) - 4)
    if args.mode == "replay":
        return 1 if replay(args.cases or default_tapes(), jobs) else 0
    cases = args.cases or default_cases()
    if not cases:
        ap.error("no ROMs found under nes/*/roms; run the game's scripts/setup_rom.py")
    if args.mode == "train":
        train(cases)
        return 0
    if not is_fast():
        print(f"no fast build at {BUILT_LIB}; run retro_harness/fastcore/build_nes.sh", file=sys.stderr)
        return 2
    if args.mode == "bench":
        bench(cases, args.frames, args.jobs or 1)
        return 0
    return 1 if verify(cases, args.frames, args.seed, jobs) else 0


if __name__ == "__main__":
    raise SystemExit(main())
