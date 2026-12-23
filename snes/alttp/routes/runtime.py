"""Clean live-session runtime and env factory for ALttP route skills.

Read-only WRAM access only: nothing in this module ever writes emulator RAM.
``save_state`` / ``load_state`` exist solely for planning lookahead and are
counted in ``rollout_restores`` so published clean replays can assert zero
restores and zero RAM writes.
"""

from __future__ import annotations

from collections import Counter
import gzip
import heapq
import os
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from alttp.dungeon.tilemap import read_room_tiles
from alttp.paths import GAME, GAME_DIR
from alttp.primitives import active_sprites
from alttp.ram import AlttpInventory, AlttpSnapshot, read_inventory, read_snapshot
from retro_harness.env import make_env

SNES_BUTTON_COUNT = 12
_SNES_NAMES: tuple[str, ...] = (
    "B", "Y", "SELECT", "START", "UP", "DOWN", "LEFT", "RIGHT", "A", "X", "L", "R",
)
_SNES_SHORT: dict[str, str] = {
    "U": "UP", "D": "DOWN", "L": "LEFT", "R": "RIGHT",
    "SE": "SELECT", "ST": "START", "l": "L", "r": "R",
}


def chord(text: str) -> np.ndarray:
    """Parse ``"U+L+B"`` into a SNES-12 ``int8`` row; ``"-"``/``""`` is idle."""
    row = np.zeros(SNES_BUTTON_COUNT, dtype=np.int8)
    cleaned = text.strip()
    if cleaned in ("", "-"):
        return row
    for part in cleaned.split("+"):
        token = part.strip()
        if not token:
            continue
        name = _SNES_SHORT.get(token, token)
        if name not in _SNES_NAMES:
            raise ValueError(f"unknown SNES button token {token!r} in chord {text!r}")
        row[_SNES_NAMES.index(name)] = 1
    return row

DEFAULT_PASS_TILES: frozenset[int] = frozenset({
    0x00, 0x09, 0x0F, 0x1C, 0x1D, 0x22, 0x23, 0x24, 0x26,
    0x30, 0x31, 0x32, 0x33, 0x34, 0x38, 0x39, 0x3A, 0x3B, 0x3E,
    0x5E, 0x5F, 0x62, 0x66, 0x68, 0x69, 0x6A, 0x6B,
    0x80, 0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x8E, 0x95,
})

ICE_PASS_TILES: frozenset[int] = frozenset({
    0x00, 0x09, 0x0E, 0x0F, 0x10, 0x11, 0x12, 0x13, 0x1C, 0x1D, 0x23, 0x24, 0x26,
    0x30, 0x34, 0x3E, 0x5E, 0x62, 0x66, 0x80, 0x81, 0x82, 0x83, 0x8E,
})


def u16(ram: bytes | bytearray, addr: int) -> int:
    """Read an unsigned 16-bit little-endian value from WRAM."""
    return int(ram[addr]) | (int(ram[addr + 1]) << 8)


def s8(value: int) -> int:
    """Convert an unsigned byte to a signed 8-bit integer."""
    return value - 256 if value >= 128 else value


def dir_chord(dx: int, dy: int) -> str:
    """Return the dominant cardinal chord string for ``(dx, dy)``."""
    return ("R" if dx > 0 else "L") if abs(dx) >= abs(dy) else ("D" if dy > 0 else "U")


def steer_xy(dx: int, dy: int, dead: int = 1) -> np.ndarray:
    """Return a SNES-12 D-pad vector steering toward ``(dx, dy)``."""
    act = np.zeros(SNES_BUTTON_COUNT, dtype=np.int8)
    if dx < -dead:
        act[6] = 1
    elif dx > dead:
        act[7] = 1
    if dy < -dead:
        act[4] = 1
    elif dy > dead:
        act[5] = 1
    return act


def load_state_file(path: Path | str) -> bytes:
    """Read a raw or gzip-compressed ``stable-retro`` ``.state`` checkpoint."""
    raw = Path(path).read_bytes()
    return gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw


def save_state_file(path: Path | str, blob: bytes) -> None:
    """Write a gzip-compressed ``stable-retro`` ``.state`` checkpoint."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(gzip.compress(blob, compresslevel=6))


class SessionCompat:
    """Adapter ensuring ``_LegSession`` exposes ``ControllerSession`` methods."""

    def __init__(self, session: Any) -> None:
        self._s = session

    def recorded_actions(self) -> np.ndarray:
        fn = getattr(self._s, "recorded_actions", None)
        if callable(fn):
            return fn()
        acts = getattr(self._s, "actions", ())
        if isinstance(acts, np.ndarray):
            return acts
        if not acts:
            return np.zeros((0, SNES_BUTTON_COUNT), dtype=np.int8)
        return np.stack(acts, axis=0).astype(np.int8, copy=True)

    @property
    def frame_count(self) -> int:
        fc = getattr(self._s, "frame_count", None)
        return int(fc) if fc is not None else int(len(self.recorded_actions()))

    def wram(self) -> bytes | bytearray:
        fn = getattr(self._s, "wram", None)
        return fn() if callable(fn) else self._s.env.data.memory.blocks[0x7E0000]

    def save_state(self) -> bytes:
        fn = getattr(self._s, "save_state", None)
        return fn() if callable(fn) else bytes(self._s.env.em.get_state())

    def load_state(self, blob: bytes) -> None:
        fn = getattr(self._s, "load_state", None)
        if callable(fn):
            fn(blob)
        else:
            self._s.env.em.set_state(blob)

    def step_actions(self, actions: Any, *, reason: str = "replay") -> None:
        fn = getattr(self._s, "step_actions", None)
        if callable(fn):
            fn(actions, reason=reason)
        else:
            for row in np.asarray(actions, dtype=np.int8):
                self._s.step(row, reason=reason)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._s, name)


def compat_session(session: Any) -> Any:
    """Wrap *session* in :class:`SessionCompat` if it lacks ``ControllerSession`` methods."""
    if (
        callable(getattr(session, "recorded_actions", None))
        and callable(getattr(session, "wram", None))
        and callable(getattr(session, "step_actions", None))
    ):
        return session
    return SessionCompat(session)


def make_alttp_env(
    state: str = "NONE",
    region: str = "us",
    *,
    render_mode: str | None = None,
) -> Any:
    """Create a standalone headless ``Zelda3-Snes`` stable-retro environment."""
    if region.lower() != "us":
        raise ValueError(f"unsupported ALttP region {region!r}; only 'us' is integrated")
    return make_env(GAME, state, GAME_DIR, render_mode=render_mode)


def rollout_jobs(jobs: int = 0) -> int:
    """Default parallel worker count leaving headroom on multi-core hosts."""
    if jobs > 0:
        return int(jobs)
    cores = os.cpu_count() or 4
    return max(1, min(28, cores - 4))


class ControllerSession:
    """Live ALttP session recording SNES-12 inputs with read-only WRAM access."""

    def __init__(self, env: Any, *, track_actions: bool = True) -> None:
        self.env = env
        self.track_actions = bool(track_actions)
        self.frame_count: int = 0
        self.rollout_restores: int = 0
        self.action_reasons: Counter[str] = Counter()
        self._actions: list[np.ndarray] = []
        self._cache: AlttpSnapshot | None = None

    @property
    def frame(self) -> int:
        """Alias for ``frame_count`` matching shared route skill protocols."""
        return self.frame_count

    @property
    def state(self) -> AlttpSnapshot:
        """Cached read-only snapshot (populated lazily on first read)."""
        return self.snapshot(refresh=False)

    @property
    def actions(self) -> np.ndarray:
        """Recorded SNES-12 actions as an ``(N, 12)`` ``int8`` array."""
        return self.recorded_actions()

    def recorded_actions(self) -> np.ndarray:
        """Return a copy of all recorded SNES-12 actions, shape ``(N, 12)`` int8."""
        if not self._actions:
            return np.zeros((0, SNES_BUTTON_COUNT), dtype=np.int8)
        return np.stack(self._actions, axis=0).astype(np.int8, copy=True)

    def wram(self) -> bytes:
        """Read-only 128 KiB live WRAM block (``$7E0000..$7FFFFF``)."""
        data = getattr(self.env, "data", None)
        memory = getattr(data, "memory", None)
        blocks = getattr(memory, "blocks", None)
        if blocks is not None and 0x7E0000 in blocks:
            return blocks[0x7E0000]
        return bytes(np.asarray(self.env.get_ram(), dtype=np.uint8))

    def snapshot(self, *, refresh: bool = True) -> AlttpSnapshot:
        """Read an :class:`~alttp.ram.AlttpSnapshot` without modifying RAM."""
        if refresh or self._cache is None:
            ram = np.asarray(self.env.get_ram(), dtype=np.uint8)
            self._cache = read_snapshot(ram)
        return self._cache

    def inventory(self) -> AlttpInventory:
        """Read the save-block :class:`~alttp.ram.AlttpInventory` (read-only)."""
        ram = np.asarray(self.env.get_ram(), dtype=np.uint8)
        return read_inventory(ram)

    def step(
        self,
        action: Sequence[int] | np.ndarray,
        reason: str = "",
    ) -> AlttpSnapshot:
        """Advance one frame, record the SNES-12 action, and return snapshot."""
        row = np.asarray(action, dtype=np.int8)
        if row.shape != (SNES_BUTTON_COUNT,):
            raise ValueError(
                f"expected SNES-12 action of shape ({SNES_BUTTON_COUNT},), got {row.shape}"
            )
        self.env.step(row)
        self.frame_count += 1
        if self.track_actions:
            self._actions.append(row.copy())
        if reason:
            self.action_reasons[reason] += 1
        self._cache = None
        return self.snapshot(refresh=True)

    def step_actions(
        self,
        actions: Sequence[Sequence[int]] | np.ndarray,
        reason: str = "",
    ) -> AlttpSnapshot:
        """Play a sequence of SNES-12 action rows through :meth:`step`."""
        arr = np.asarray(actions, dtype=np.int8)
        if arr.size == 0:
            return self.snapshot(refresh=False)
        if arr.ndim != 2 or arr.shape[1] != SNES_BUTTON_COUNT:
            raise ValueError(
                f"expected actions of shape (N, {SNES_BUTTON_COUNT}), got {arr.shape}"
            )
        snap = self.snapshot(refresh=False)
        for row in arr:
            snap = self.step(row, reason=reason)
        return snap

    def save_state(self) -> bytes:
        """Capture an emulator state blob for planning/search lookahead."""
        em = getattr(self.env, "em", None)
        if em is None:
            raise RuntimeError("save_state requires a stable-retro env with .em")
        return bytes(em.get_state())

    def load_state(self, blob: bytes) -> AlttpSnapshot:
        """Restore an emulator state blob (planning/rollout lookahead only)."""
        em = getattr(self.env, "em", None)
        if em is None:
            raise RuntimeError("load_state requires a stable-retro env with .em")
        em.set_state(blob)
        self.rollout_restores += 1
        self._cache = None
        return self.snapshot(refresh=True)


class DungeonRunner:
    """Thin SNES-12 action recorder over an env (no RAM writes, no state loads)."""

    def __init__(
        self,
        env: Any,
        *,
        pass_tiles: frozenset[int] = DEFAULT_PASS_TILES,
        diagonal_astar: bool = False,
        avoid_hazards: bool = False,
        settle_quad: bool = False,
    ) -> None:
        self.env = env
        self.actions: list[np.ndarray] = []
        self.pass_tiles = pass_tiles
        self.diagonal_astar = diagonal_astar
        self.avoid_hazards = avoid_hazards
        self.settle_quad = settle_quad

    def wram(self) -> bytes | bytearray:
        return self.env.data.memory.blocks[0x7E0000]

    def room(self) -> int:
        return u16(self.wram(), 0xA0)

    def xy(self) -> tuple[int, int]:
        r = self.wram()
        return u16(r, 0x22), u16(r, 0x20)

    def hp(self) -> int:
        return int(self.wram()[0xF36D])

    def magic(self) -> int:
        return int(self.wram()[0xF36E])

    def step(self, act: str | np.ndarray, n: int = 1) -> None:
        row = chord(act) if isinstance(act, str) else np.asarray(act, dtype=np.int8)
        for _ in range(n):
            self.env.step(row)
            self.actions.append(row)

    def tape(self) -> np.ndarray:
        return np.stack(self.actions, axis=0) if self.actions else np.zeros((0, 12), dtype=np.int8)

    def wait_settled(self, max_f: int = 420) -> None:
        for _ in range(max_f):
            r = self.wram()
            if int(r[0x10]) == 0x07 and int(r[0x11]) == 0 and int(r[0x5D]) == 0:
                return
            self.step("-")

    def advance_dialogue(self, max_f: int = 420) -> None:
        for f in range(max_f):
            r = self.wram()
            if int(r[0x10]) == 0x0E and int(r[0x11]) == 2:
                self.step("A" if f % 4 == 0 else "-")
            elif int(r[0x10]) in (0x07, 0x09) and int(r[0x11]) == 0 and int(r[0x5D]) not in (19, 21):
                return
            else:
                self.step("-")

    def equip(self, item_id: int) -> None:
        if int(self.wram()[0x0202]) == item_id:
            return
        for _ in range(12):
            self.step("ST", 2)
            for _ in range(42):
                self.step("-", 1)
                r = self.wram()
                if int(r[0x10]) == 0x0E and int(r[0x11]) == 1:
                    break
            r = self.wram()
            if int(r[0x10]) == 0x0E and int(r[0x11]) == 1:
                break
        self.step("-", 6)
        for _ in range(24):
            if int(self.wram()[0x0202]) == item_id:
                break
            self.step("R", 2)
            self.step("-", 4)
        for _ in range(4):
            self.step("ST", 2)
            for _ in range(55):
                self.step("-", 1)
                r = self.wram()
                if int(r[0x10]) in (0x07, 0x09) and int(r[0x11]) == 0:
                    return

    def walk_direct(self, tx: int, ty: int, *, max_f: int = 240, tol: int = 3) -> bool:
        rm0 = self.room()
        for _ in range(max_f):
            r = self.wram()
            if int(r[0x10]) == 0x12 or int(r[0xF36D]) <= 0:
                return False
            if self.room() != rm0:
                return True
            if int(r[0x10]) == 0x0E and int(r[0x11]) == 2:
                self.advance_dialogue()
                continue
            if int(r[0x11]) != 0:
                self.step("-")
                continue
            lx, ly = self.xy()
            if abs(lx - tx) <= tol and abs(ly - ty) <= tol:
                return True
            self.step(steer_xy(tx - lx, ty - ly, dead=tol))
        return False

    def dash_straight(
        self,
        move_dir: str,
        stop_fn: Callable[[], bool],
        *,
        max_f: int = 240,
        align_x: int | None = None,
        align_y: int | None = None,
    ) -> bool:
        """Pegasus Boots dash along a straight corridor until ``stop_fn()`` is true."""
        r0 = self.wram()
        if not (int(r0[0xF379]) & 0x04):
            return False
        rm0 = self.room()
        if align_x is not None or align_y is not None:
            lx, ly = self.xy()
            self.walk_direct(
                align_x if align_x is not None else lx,
                align_y if align_y is not None else ly,
                max_f=60,
                tol=2,
            )
        self.step(move_dir, 2)
        for _ in range(max_f):
            r = self.wram()
            if int(r[0x10]) == 0x12 or int(r[0xF36D]) <= 0:
                return False
            if stop_fn() or self.room() != rm0:
                return True
            if int(r[0x11]) != 0:
                self.step("-")
                continue
            self.step(f"{move_dir}+A")
        return stop_fn()

    def path(self, pts: Sequence[tuple[int, int]], *, max_f: int = 220, tol: int = 2) -> None:
        for tx, ty in pts:
            self.walk_direct(tx, ty, max_f=max_f, tol=tol)

    def astar_walk(
        self,
        tx: int,
        ty: int,
        *,
        max_f: int = 600,
        tol: int = 4,
        extra_pass: frozenset[int] = frozenset(),
    ) -> bool:
        """Route around indoor obstacles using the live 64x64 WRAM tilemap."""
        rm0 = self.room()
        ox, oy = (rm0 & 0xF) * 512, (rm0 >> 4) * 512
        gc, gr = max(1, min(61, (tx - ox) // 8)), max(1, min(61, (ty - oy) // 8))
        allowed = self.pass_tiles | extra_pass
        dirs = (
            ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
            if self.diagonal_astar
            else ((1, 0), (-1, 0), (0, 1), (0, -1))
        )

        def plan() -> list[tuple[int, int]]:
            g = read_room_tiles(self.env.get_ram(), int(self.wram()[0xEE]) & 1)
            lx, ly = self.xy()
            sc, sr = max(1, min(61, (lx - ox) // 8)), max(1, min(61, (ly - oy) // 8))

            def ok(c: int, r: int) -> bool:
                if not (1 <= c <= 61 and 1 <= r <= 60):
                    return False
                return (
                    int(g[r + 1, c]) in allowed and int(g[r + 1, c + 1]) in allowed
                    and int(g[r + 2, c]) in allowed and int(g[r + 2, c + 1]) in allowed
                )

            def hazard_pen(c: int, r: int) -> int:
                if not self.avoid_hazards:
                    return 0
                for rr in (r, r + 1, r + 2, r + 3):
                    for cc in (c - 1, c, c + 1, c + 2):
                        if 0 <= rr < 64 and 0 <= cc < 64 and int(g[rr, cc]) in (0x20, 0x22, 0x44):
                            return 25
                return 0

            scale = 10 if self.diagonal_astar else 1
            pq: list[tuple[int, int, int, int]] = [(scale * (abs(sc - gc) + abs(sr - gr)), 0, sc, sr)]
            prev: dict[tuple[int, int], tuple[int, int] | None] = {(sc, sr): None}
            dist: dict[tuple[int, int], int] = {(sc, sr): 0}
            best, best_d = (sc, sr), abs(sc - gc) + abs(sr - gr)
            while pq:
                _, d, c, r = heapq.heappop(pq)
                if d > dist.get((c, r), 999999):
                    continue
                hd = abs(c - gc) + abs(r - gr)
                if hd < best_d:
                    best_d, best = hd, (c, r)
                if (c, r) == (gc, gr):
                    break
                for dc, dr in dirs:
                    nc, nr = c + dc, r + dr
                    if ok(nc, nr) or (nc, nr) == (gc, gr):
                        if dc and dr and not (ok(c + dc, r) and ok(c, r + dr)):
                            continue
                        step_cost = (14 if dc and dr else 10) if self.diagonal_astar else 1
                        nd = d + step_cost + hazard_pen(nc, nr)
                        if nd < dist.get((nc, nr), 999999):
                            dist[(nc, nr)] = nd
                            prev[(nc, nr)] = (c, r)
                            heapq.heappush(pq, (nd + scale * (abs(nc - gc) + abs(nr - gr)), nd, nc, nr))
            path_out, cur = [], best
            while cur is not None:
                path_out.append(cur)
                cur = prev[cur]
            path_out.reverse()
            return path_out

        path_pts, idx = plan(), 0
        for f in range(max_f):
            r = self.wram()
            if int(r[0x10]) == 0x12 or int(r[0xF36D]) <= 0:
                return False
            if self.room() != rm0:
                return True
            if int(r[0x10]) == 0x0E and int(r[0x11]) == 2:
                self.advance_dialogue()
                continue
            if int(r[0x11]) != 0:
                self.step("-")
                continue
            lx, ly = self.xy()
            if abs(lx - tx) <= tol and abs(ly - ty) <= tol:
                return True
            if f > 0 and f % 48 == 0:
                path_pts, idx = plan(), 0
            while idx + 1 < len(path_pts):
                wx, wy = ox + path_pts[idx][0] * 8, oy + path_pts[idx][1] * 8
                if abs(lx - wx) <= 6 and abs(ly - wy) <= 6:
                    idx += 1
                else:
                    break
            wx, wy = (tx, ty) if idx >= len(path_pts) - 1 else (ox + path_pts[idx][0] * 8, oy + path_pts[idx][1] * 8)
            self.step(steer_xy(wx - lx, wy - ly, dead=2))
        return False

    def wait_room(
        self,
        target_room: int,
        move_dir: str,
        *,
        max_f: int = 420,
        align_x: int | None = None,
        align_y: int | None = None,
    ) -> bool:
        for _ in range(max_f):
            r = self.wram()
            if int(r[0x10]) == 0x12 or int(r[0xF36D]) <= 0:
                return False
            if self.room() == target_room and int(r[0x10]) == 0x07 and int(r[0x11]) == 0 and int(r[0x5D]) == 0:
                return True
            if int(r[0x11]) != 0 or self.room() == target_room or int(r[0x5D]) in (1, 19, 21):
                self.step("-")
                continue
            lx, ly = self.xy()
            if align_x is not None and abs(lx - align_x) > 3:
                self.step("L" if lx > align_x else "R")
            elif align_y is not None and abs(ly - align_y) > 3:
                self.step("U" if ly > align_y else "D")
            else:
                self.step(move_dir)
        return False

    def cross_quad(
        self,
        move_dir: str,
        align: int,
        stop_val: int,
        *,
        max_f: int = 160,
        settle: bool | None = None,
    ) -> None:
        horiz = move_dir in ("L", "R")
        for _ in range(max_f):
            lx, ly = self.xy()
            if int(self.wram()[0x11]) == 0 and (
                (move_dir == "L" and lx < stop_val) or (move_dir == "R" and lx > stop_val)
                or (move_dir == "U" and ly < stop_val) or (move_dir == "D" and ly > stop_val)
            ):
                break
            if horiz:
                self.step(move_dir if abs(ly - align) <= 3 else ("U" if ly > align else "D"))
            else:
                self.step(move_dir if abs(lx - align) <= 3 else ("L" if lx > align else "R"))
        if self.settle_quad if settle is None else settle:
            self.wait_settled(180)

    def lift_pot(self, face_or_x: str | int, ty: int | None = None, face: str = "U") -> None:
        if isinstance(face_or_x, int):
            assert ty is not None
            self.astar_walk(face_or_x, ty, max_f=140, tol=2)
            self.walk_direct(face_or_x, ty, max_f=60, tol=2)
            face_dir = face
        else:
            face_dir = face_or_x
        self.step(face_dir, 4)
        self.step("A", 4)
        self.step("-", 22)
        self.step("A", 4)
        self.step("-", 8)

    def open_chest(self, tx_or_face: int | str = "U", ty: int | None = None, *, astar: bool = True) -> None:
        if isinstance(tx_or_face, int):
            assert ty is not None
            if astar:
                self.astar_walk(tx_or_face, ty, max_f=240, tol=3)
            self.walk_direct(tx_or_face, ty, max_f=140, tol=2)
            face_dir = "U"
        else:
            face_dir = tx_or_face
        self.step(face_dir, 4)
        self.step("A", 3)
        # Wait up to 90f for the chest dialogue box (0x0E/2) to appear (handles both small & big chests).
        for _ in range(90):
            r = self.wram()
            if int(r[0x10]) == 0x0E and int(r[0x11]) == 2:
                break
            self.step("-")
        self.advance_dialogue(max_f=420)

    def wait_safe(
        self,
        frames: int,
        *,
        stop_when: Callable[[], bool] | None = None,
        enemies: tuple[int, ...] = (0x23, 0x24, 0x99, 0x9D),
    ) -> None:
        cd = 0
        for _ in range(frames):
            if stop_when is not None and stop_when():
                return
            r = self.wram()
            if int(r[0x10]) == 0x12 or int(r[0xF36D]) <= 0:
                return
            cd = max(0, cd - 1)
            if cd == 0 and int(r[0x11]) == 0 and int(r[0x5D]) == 0:
                lx, ly = self.xy()
                near = [
                    s for s in active_sprites(self.env)
                    if int(s.sprite_type) in enemies and int(s.hp) > 0
                    and max(abs(int(s.x) - lx), abs(int(s.y) - ly)) <= 28
                ]
                if near:
                    t = min(near, key=lambda s: abs(int(s.x) - lx) + abs(int(s.y) - ly))
                    self.step(dir_chord(int(t.x) - lx, int(t.y) - ly), 1)
                    self.step("B", 2)
                    cd = 16
                    continue
            self.step("-")

    def drop_bomb(self) -> bool:
        b0 = int(self.wram()[0xF343])
        if b0 <= 0:
            return False
        for _ in range(12):
            self.step("Y", 2)
            self.step("-", 4)
            if int(self.wram()[0xF343]) < b0:
                return True
        return False

    def kill_sprites(
        self,
        types: tuple[int, ...],
        *,
        stop_when: Callable[[], bool] | None = None,
        max_f: int = 800,
        use_fire: bool = False,
    ) -> bool:
        for _ in range(max_f):
            r = self.wram()
            if int(r[0x10]) == 0x12 or int(r[0xF36D]) <= 0:
                return False
            if stop_when is not None and stop_when():
                return True
            if int(r[0x11]) != 0:
                self.step("-")
                continue
            sprs = active_sprites(self.env)
            key = next((s for s in sprs if int(s.sprite_type) == 0xE4), None)
            if key is not None:
                lx, ly = self.xy()
                self.step(steer_xy(int(key.x) - lx, int(key.y) - ly, dead=1), 2)
                continue
            targets = [s for s in sprs if int(s.sprite_type) in types and int(s.hp) > 0]
            if not targets:
                if stop_when is None:
                    return True
                self.step("-", 2)
                continue
            lx, ly = self.xy()
            t = min(targets, key=lambda s: abs(int(s.x) - lx) + abs(int(s.y) - ly))
            dx, dy = int(t.x) - lx, int(t.y) - ly
            if use_fire and (abs(dx) <= 10 or abs(dy) <= 10) and max(abs(dx), abs(dy)) <= 96:
                self.step(dir_chord(dx, dy), 2)
                self.step("Y", 2)
                self.step("-", 20)
            elif abs(dx) <= 26 and abs(dy) <= 26:
                self.step(dir_chord(dx, dy), 2)
                self.step("B", 2)
                self.step("-", 10)
            else:
                self.step(steer_xy(dx, dy, dead=4), 2)
        return stop_when() if stop_when is not None else False

    def sword_clear(
        self,
        x0: int,
        x1: int,
        y0: int,
        y1: int,
        types: tuple[int, ...],
        *,
        max_f: int = 900,
    ) -> None:
        for _ in range(max_f):
            w = self.wram()
            if int(w[0x10]) == 0x12 or int(w[0xF36D]) <= 0:
                raise TimeoutError(f"sword_clear: died in rm=0x{self.room():04X}")
            foes = [
                s for s in active_sprites(self.env)
                if int(s.sprite_type) in types and int(w[0x0DD0 + s.slot]) == 9
                and 0 < int(s.hp) < 200 and x0 <= int(s.x) < x1 and y0 <= int(s.y) < y1
            ]
            if not foes:
                for _ in range(90):
                    drops = [
                        s for s in active_sprites(self.env)
                        if int(s.sprite_type) in (0xD8, 0xE3, 0xDF, 0xE0)
                        and x0 <= int(s.x) < x1 and y0 <= int(s.y) < y1
                    ]
                    if not drops:
                        break
                    lx, ly = self.xy()
                    d = min(drops, key=lambda s: abs(int(s.x) - lx) + abs(int(s.y) - ly))
                    self.step(steer_xy(int(d.x) - lx, int(d.y) - ly, dead=1))
                return
            lx, ly = self.xy()
            haz = [
                s for s in active_sprites(self.env)
                if int(s.sprite_type) in (0x61, 0x62, 0x5B, 0x9F, 0x26)
                and x0 <= int(s.x) < x1 and y0 <= int(s.y) < y1
                and abs(int(s.x) - lx) < 38 and abs(int(s.y) - ly) < 38
            ]
            if haz:
                hx = sum(lx - int(s.x) for s in haz)
                hy = sum(ly - int(s.y) for s in haz)
                if lx < x0 + 44 and hx < 0:
                    hx = 0
                if lx > x1 - 44 and hx > 0:
                    hx = 0
                if ly < y0 + 52 and hy < 0:
                    hy = 0
                if ly > y1 - 44 and hy > 0:
                    hy = 0
                self.step(steer_xy(hx, hy, dead=1))
                continue
            t = min(foes, key=lambda s: abs(int(s.x) - lx) + abs(int(s.y) - ly))
            dx, dy = int(t.x) - lx, int(t.y) - ly
            if max(abs(dx), abs(dy)) <= 34:
                self.step(dir_chord(dx, dy), 1)
                self.step("B", 2)
                self.step("-", 5)
            else:
                self.step(steer_xy(dx, dy, dead=3))
        raise TimeoutError(f"sword_clear: timed out in rm=0x{self.room():04X}")

    def ride_pipe(self, tx: int, ty: int, push_dir: str, *, max_f: int = 560) -> tuple[int, int]:
        """Walk to a pipe mouth, enter it, and wait until the pipe ride lands."""
        self.astar_walk(tx, ty, max_f=180, tol=2)
        prev: tuple[int, int] | None = None
        still = 0
        for f in range(max_f):
            self.step(push_dir if f < 35 else "-")
            cur = self.xy()
            if f > 45 and cur == prev:
                still += 1
                if still >= 8:
                    break
            else:
                still = 0
            prev = cur
        return self.xy()


def commit_runner(
    session: Any,
    fn: Callable[[DungeonRunner], str],
    label: str,
    *,
    waits: Sequence[int] = (0,),
    prefer_hp: bool = False,
    runner_kwargs: dict[str, Any] | None = None,
) -> tuple[str, int]:
    """Run *fn* on a scratch rollback with optional idle offsets, then commit cleanly."""
    s = compat_session(session)
    before = s.frame_count
    start_blob = s.save_state()
    hp0 = int(s.wram()[0xF36D])
    kw = dict(runner_kwargs or {})
    best_key: tuple[int, int] | None = None
    best_strat, best_acts, last_err = "", None, None
    for wait_f in waits:
        s.load_state(start_blob)
        runner = DungeonRunner(s.env, **kw)
        try:
            if wait_f > 0:
                runner.step("-", wait_f)
            strat = fn(runner)
            acts = runner.tape()
            hp_end = int(s.wram()[0xF36D])
            key = (hp_end, -len(acts)) if prefer_hp else (0, -len(acts))
            if best_key is None or key > best_key:
                best_key, best_strat, best_acts = key, strat, acts
            if not prefer_hp or hp_end >= hp0:
                break
        except Exception as exc:
            last_err = exc
    s.load_state(start_blob)
    if best_acts is None:
        raise last_err if last_err is not None else RuntimeError(f"{label}: all waits failed")
    if len(best_acts):
        s.step_actions(best_acts, reason=label)
    return best_strat, s.frame_count - before


__all__ = [
    "ControllerSession",
    "DEFAULT_PASS_TILES",
    "DungeonRunner",
    "ICE_PASS_TILES",
    "SNES_BUTTON_COUNT",
    "SessionCompat",
    "chord",
    "commit_runner",
    "compat_session",
    "dir_chord",
    "load_state_file",
    "make_alttp_env",
    "rollout_jobs",
    "s8",
    "save_state_file",
    "steer_xy",
    "u16",
]
