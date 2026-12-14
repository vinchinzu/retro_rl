"""Shared SNES-12 runner, constants, and state helpers for Ice Palace Clean NMG."""

from __future__ import annotations

import gzip
import heapq
from pathlib import Path
from typing import Any, Callable

import numpy as np

from alttp.dungeon.tilemap import read_room_tiles
from alttp.paths import GAME_DIR
from alttp.primitives import active_sprites
from alttp.routes.runtime import make_alttp_env
from alttp.routes.skills.beam import chord

RECORDING_DIR = GAME_DIR / "recordings" / "ice_palace_c10_dev"
BASE_PIN_STATE = GAME_DIR / "custom_integrations" / "Zelda3-Snes" / "IcePalaceEntry.state"
START_STATE = RECORDING_DIR / "ice_palace_dev_entry.state"
DEFAULT_JOBS = 4

ITEM_BOOMERANG = 2
ITEM_HOOKSHOT = 3
ITEM_BOMBS = 4
ITEM_FIRE_ROD = 6
ITEM_HAMMER = 12

ICE_BIG_KEY_MASK = 0x0040
CRYSTAL_5_MASK = 0x04

_PASS_TILES = frozenset({
    0x00, 0x09, 0x0E, 0x0F, 0x10, 0x11, 0x12, 0x13, 0x1C, 0x1D, 0x23, 0x24, 0x26,
    0x30, 0x34, 0x3E, 0x5E, 0x62, 0x66, 0x80, 0x81, 0x82, 0x83, 0x8E,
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


def ensure_dev_start_state(*, force: bool = False) -> Path:
    """Create local dev entry state from ``IcePalaceEntry.state`` with post-Skull Woods NMG inventory."""
    if START_STATE.exists() and not force:
        return START_STATE
    env = make_alttp_env("NONE")
    try:
        env.reset()
        env.em.set_state(load_state_file(BASE_PIN_STATE))
        w = lambda a, v: env.data.memory.assign(0x7E0000 + a, "|u1", int(v) & 0xFF)
        for addr, val in (
            (0x0FFF, 1), (0xF3CA, 0x40), (0xF3C5, 3), (0xF3CC, 0), (0xF379, 0xFC),
            (0xF36C, 80), (0xF36D, 80), (0xF36E, 128), (0xF36F, 0),
            (0xF366, 0), (0xF367, 0), (0xF37A, 0),
            (0xF340, 2), (0xF341, 1), (0xF342, 1), (0xF343, 10), (0xF345, 1),
            (0xF34A, 1), (0xF34B, 1), (0xF34E, 1), (0xF350, 0), (0xF351, 0),
            (0xF352, 0), (0xF353, 2), (0xF354, 2), (0xF355, 1), (0xF356, 1),
            (0xF357, 1), (0xF359, 2), (0xF35A, 1), (0xF35B, 0), (0xF377, 30),
        ):
            w(addr, val)
        save_state_file(START_STATE, bytes(env.em.get_state()))
    finally:
        env.close()
    return START_STATE


def _u16(ram: bytes | bytearray, addr: int) -> int:
    return int(ram[addr]) | (int(ram[addr + 1]) << 8)


def _s8(v: int) -> int:
    return v - 256 if v >= 128 else v


def _dir_chord(dx: int, dy: int) -> str:
    return ("R" if dx > 0 else "L") if abs(dx) >= abs(dy) else ("D" if dy > 0 else "U")


def _steer_xy(dx: int, dy: int, dead: int = 1) -> np.ndarray:
    act = np.zeros(12, dtype=np.int8)
    if dx < -dead:
        act[6] = 1
    elif dx > dead:
        act[7] = 1
    if dy < -dead:
        act[4] = 1
    elif dy > dead:
        act[5] = 1
    return act


class _Runner:
    """Thin SNES-12 action recorder over an env (no RAM writes, no state loads)."""

    def __init__(self, env: Any) -> None:
        self.env = env
        self.actions: list[np.ndarray] = []

    def wram(self) -> bytes | bytearray:
        return self.env.data.memory.blocks[0x7E0000]

    def room(self) -> int:
        return _u16(self.wram(), 0xA0)

    def xy(self) -> tuple[int, int]:
        r = self.wram()
        return _u16(r, 0x22), _u16(r, 0x20)

    def hp(self) -> int:
        return int(self.wram()[0xF36D])

    def step(self, act: str | np.ndarray, n: int = 1) -> None:
        row = chord(act) if isinstance(act, str) else np.asarray(act, dtype=np.int8)
        for _ in range(n):
            self.env.step(row)
            self.actions.append(row)

    def tape(self) -> np.ndarray:
        return np.stack(self.actions, axis=0) if self.actions else np.zeros((0, 12), dtype=np.int8)

    def lift_pot(self, face_dir: str) -> None:
        self.step(face_dir, 4)
        self.step("A", 4)
        self.step("-", 22)
        self.step("A", 4)
        self.step("-", 8)

    def open_chest(self, face_dir: str = "U") -> None:
        self.step(face_dir, 4)
        self.step("A", 4)
        self.step("-", 20)
        self.advance_dialogue(max_f=420)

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

            def hazard_pen(c: int, r: int) -> int:
                for rr in (r, r + 1, r + 2, r + 3):
                    for cc in (c - 1, c, c + 1, c + 2):
                        if 0 <= rr < 64 and 0 <= cc < 64 and int(g[rr, cc]) in (0x20, 0x22, 0x44):
                            return 25
                return 0

            pq: list[tuple[int, int, int, int]] = [(10 * (abs(sc - gc) + abs(sr - gr)), 0, sc, sr)]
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
                for dc, dr in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                    nc, nr = c + dc, r + dr
                    if ok(nc, nr) or (nc, nr) == (gc, gr):
                        if dc and dr and not (ok(c + dc, r) and ok(c, r + dr)):
                            continue
                        nd = d + (14 if dc and dr else 10) + hazard_pen(nc, nr)
                        if nd < dist.get((nc, nr), 999999):
                            dist[(nc, nr)] = nd
                            prev[(nc, nr)] = (c, r)
                            heapq.heappush(pq, (nd + 10 * (abs(nc - gc) + abs(nr - gr)), nd, nc, nr))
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

    def wait_safe(self, frames: int, *, stop_when: Callable[[], bool] | None = None, enemies: tuple[int, ...] = (0x23, 0x24, 0x99, 0x9D)) -> None:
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
                near = [s for s in active_sprites(self.env) if int(s.sprite_type) in enemies and int(s.hp) > 0 and max(abs(int(s.x) - lx), abs(int(s.y) - ly)) <= 28]
                if near:
                    t = min(near, key=lambda s: abs(int(s.x) - lx) + abs(int(s.y) - ly))
                    d = _dir_chord(int(t.x) - lx, int(t.y) - ly)
                    self.step(d, 1)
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

    def kill_sprites(self, types: tuple[int, ...], *, stop_when: Callable[[], bool] | None = None, max_f: int = 800, use_fire: bool = False) -> bool:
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
                self.step(_steer_xy(int(key.x) - lx, int(key.y) - ly, dead=1), 2)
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
                d = _dir_chord(dx, dy)
                self.step(d, 2)
                self.step("Y", 2)
                self.step("-", 20)
            elif abs(dx) <= 26 and abs(dy) <= 26:
                d = _dir_chord(dx, dy)
                self.step(d, 2)
                self.step("B", 2)
                self.step("-", 10)
            else:
                self.step(_steer_xy(dx, dy, dead=4), 2)
        return stop_when() if stop_when is not None else False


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
