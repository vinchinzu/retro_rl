"""Shared SNES-12 runner and state helpers for Turtle Rock Clean NMG legs."""

from __future__ import annotations

import gzip
import heapq
from pathlib import Path
from typing import Any, Callable

import numpy as np

from alttp.dungeon.tilemap import read_room_tiles
from alttp.routes.skills.beam import chord

ITEM_BOW, ITEM_BOOMERANG, ITEM_HOOKSHOT, ITEM_BOMBS = 1, 2, 3, 4
ITEM_FIRE_ROD, ITEM_ICE_ROD, ITEM_LAMP, ITEM_HAMMER, ITEM_SOMARIA = 6, 7, 11, 12, 17
TROCK_BIG_KEY_MASK, CRYSTAL_7_MASK = 0x0008, 0x08

_PASS_TILES = frozenset({
    0x00, 0x09, 0x0F, 0x1C, 0x1D, 0x22, 0x23, 0x24, 0x26,
    0x30, 0x31, 0x32, 0x33, 0x34, 0x38, 0x39, 0x3A, 0x3B, 0x3E,
    0x5E, 0x5F, 0x62, 0x66, 0x68, 0x69, 0x6A, 0x6B,
    0x80, 0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x8E, 0x95,
})


class _SessionCompat:
    """Adapter ensuring ``_LegSession`` exposes ``recorded_actions()``."""

    def __init__(self, session: Any) -> None:
        self._s = session

    def recorded_actions(self) -> np.ndarray:
        fn = getattr(self._s, "recorded_actions", None)
        if callable(fn):
            return fn()
        acts = getattr(self._s, "actions", ())
        if isinstance(acts, np.ndarray):
            return acts
        return np.zeros((0, 12), dtype=np.int8) if not acts else np.stack(acts, axis=0).astype(np.int8, copy=True)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._s, name)


def _compat(session: Any) -> Any:
    return session if hasattr(session, "recorded_actions") else _SessionCompat(session)


def load_state_file(path: Path | str) -> bytes:
    """Read a raw or gzip-compressed ``stable-retro`` ``.state`` checkpoint."""
    raw = Path(path).read_bytes()
    return gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw


def save_state_file(path: Path | str, blob: bytes) -> None:
    """Write a gzip-compressed ``stable-retro`` ``.state`` checkpoint."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(gzip.compress(blob, compresslevel=6))


def _u16(ram: bytes | bytearray, addr: int) -> int:
    return int(ram[addr]) | (int(ram[addr + 1]) << 8)


def _dir_chord(dx: int, dy: int) -> str:
    return ("R" if dx > 0 else "L") if abs(dx) >= abs(dy) else ("D" if dy > 0 else "U")


def _steer_xy(dx: int, dy: int, dead: int = 1) -> np.ndarray:
    act = np.zeros(12, dtype=np.int8)
    act[6] = 1 if dx < -dead else 0
    act[7] = 1 if dx > dead else 0
    act[4] = 1 if dy < -dead else 0
    act[5] = 1 if dy > dead else 0
    return act


class _Runner:
    """Thin SNES-12 action recorder over an env (no RAM writes, no state loads)."""

    def __init__(self, env: Any) -> None:
        self.env, self.actions = env, []

    def wram(self) -> bytes | bytearray:
        return self.env.data.memory.blocks[0x7E0000]

    def room(self) -> int:
        return _u16(self.wram(), 0xA0)

    def xy(self) -> tuple[int, int]:
        r = self.wram()
        return _u16(r, 0x22), _u16(r, 0x20)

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
        self.step("-", 12)
        for _ in range(24):
            if int(self.wram()[0x0202]) == item_id:
                break
            self.step("R", 2)
            self.step("-", 6)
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
            self.step(_steer_xy(tx - lx, ty - ly, dead=tol))
        return False

    def astar_walk(self, tx: int, ty: int, *, max_f: int = 420, tol: int = 4, extra_pass: frozenset[int] = frozenset()) -> bool:
        """Route cleanly around indoor obstacles using the live 64x64 WRAM tilemap."""
        rm0 = self.room()
        ox, oy = (rm0 & 0xF) * 512, (rm0 >> 4) * 512
        gc, gr = max(1, min(61, (tx - ox) // 8)), max(1, min(61, (ty - oy) // 8))
        allowed = _PASS_TILES | extra_pass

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

            pq: list[tuple[int, int, int, int]] = [(abs(sc - gc) + abs(sr - gr), 0, sc, sr)]
            prev: dict[tuple[int, int], tuple[int, int] | None] = {(sc, sr): None}
            dist: dict[tuple[int, int], int] = {(sc, sr): 0}
            best, best_d = (sc, sr), abs(sc - gc) + abs(sr - gr)
            while pq:
                _, d, c, r = heapq.heappop(pq)
                if d > dist.get((c, r), 9999):
                    continue
                hd = abs(c - gc) + abs(r - gr)
                if hd < best_d:
                    best_d, best = hd, (c, r)
                if (c, r) == (gc, gr):
                    break
                for dc, dr in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nc, nr = c + dc, r + dr
                    if ok(nc, nr) or (nc, nr) == (gc, gr):
                        nd = d + 1
                        if nd < dist.get((nc, nr), 9999):
                            dist[(nc, nr)] = nd
                            prev[(nc, nr)] = (c, r)
                            heapq.heappush(pq, (nd + abs(nc - gc) + abs(nr - gr), nd, nc, nr))
            path, cur = [], best
            while cur is not None:
                path.append(cur)
                cur = prev[cur]
            path.reverse()
            return path

        path, idx = plan(), 0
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
                path, idx = plan(), 0
            while idx + 1 < len(path):
                wx, wy = ox + path[idx][0] * 8, oy + path[idx][1] * 8
                if abs(lx - wx) <= 6 and abs(ly - wy) <= 6:
                    idx += 1
                else:
                    break
            wx, wy = (tx, ty) if idx >= len(path) - 1 else (ox + path[idx][0] * 8, oy + path[idx][1] * 8)
            self.step(_steer_xy(wx - lx, wy - ly, dead=2))
        return False

    def wait_room(self, target_room: int, move_dir: str, *, max_f: int = 360, align_x: int | None = None, align_y: int | None = None) -> bool:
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

    def path(self, pts: tuple[tuple[int, int], ...], *, max_f: int = 200, tol: int = 2) -> None:
        for tx, ty in pts:
            self.walk_direct(tx, ty, max_f=max_f, tol=tol)

    def cross_quad(self, move_dir: str, align: int, stop_val: int, *, max_f: int = 160) -> None:
        horiz = move_dir in ("L", "R")
        for _ in range(max_f):
            lx, ly = self.xy()
            if int(self.wram()[0x11]) == 0 and (
                (move_dir == "L" and lx < stop_val) or (move_dir == "R" and lx > stop_val)
                or (move_dir == "U" and ly < stop_val) or (move_dir == "D" and ly > stop_val)
            ):
                return
            if horiz:
                self.step(move_dir if abs(ly - align) <= 3 else ("U" if ly > align else "D"))
            else:
                self.step(move_dir if abs(lx - align) <= 3 else ("L" if lx > align else "R"))

    def open_chest(self, tx: int, ty: int) -> None:
        self.astar_walk(tx, ty, max_f=240, tol=3)
        self.walk_direct(tx, ty, max_f=90, tol=2)
        self.step("U", 4)
        self.step("A", 3)
        self.step("-", 60)
        self.advance_dialogue(max_f=420)

    def lift_pot(self, tx: int, ty: int, face: str = "U") -> None:
        self.astar_walk(tx, ty, max_f=140, tol=2)
        self.walk_direct(tx, ty, max_f=60, tol=2)
        self.step(face, 4)
        self.step("A", 3)
        self.step("-", 22)
        self.step("A", 3)
        self.step("-", 10)


def _commit_runner(session: Any, fn: Callable[[_Runner], str], label: str) -> tuple[str, int]:
    s = _compat(session)
    before = s.frame_count
    start_blob = s.save_state()
    runner = _Runner(s.env)
    strat = fn(runner)
    acts = runner.tape()
    s.load_state(start_blob)
    if len(acts):
        s.step_actions(acts, reason=label)
    return strat, s.frame_count - before


def _ride_pipe(r: _Runner, tx: int, ty: int, push_dir: str, *, max_f: int = 560) -> tuple[int, int]:
    """Walk to a pipe mouth, enter it, and wait until the pipe ride lands."""
    r.astar_walk(tx, ty, max_f=180, tol=2)
    prev: tuple[int, int] | None = None
    still = 0
    for f in range(max_f):
        r.step(push_dir if f < 35 else "-")
        cur = r.xy()
        if f > 45 and cur == prev:
            still += 1
            if still >= 8:
                break
        else:
            still = 0
        prev = cur
    return r.xy()
