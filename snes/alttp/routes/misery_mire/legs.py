"""Misery Mire (Crystal 6 — Big Key + Cane of Somaria + Vitreous) Clean NMG skills.

Clears Misery Mire from ``IN 0x0098`` through Big Key (``$F366 & 0x0100``),
Cane of Somaria (``$F350 >= 1``), Vitreous (``0x0090``), Heart Container, and
Crystal 6 (``$F37A & 0x01``) to Dark World Overworld ``0x70`` strictly via
SNES-12 inputs and read-only WRAM inspection (zero RAM writes, zero state
loads in replay, zero deaths, No Major Glitches).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gzip
import heapq
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from alttp.dungeon.tilemap import read_room_tiles
from alttp.paths import GAME_DIR
from alttp.primitives import active_sprites
from alttp.routes.runtime import ControllerSession, make_alttp_env
from alttp.routes.skills.beam import chord
from alttp.splice.assemble import guard_clean_replay, read_ram_summary

RECORDING_DIR = GAME_DIR / "recordings" / "misery_mire_c11_dev"
BASE_PIN_STATE = GAME_DIR / "custom_integrations" / "Zelda3-Snes" / "MiseryMireEntry.state"
START_STATE = RECORDING_DIR / "mire_dev_entry.state"
DEFAULT_JOBS = 4

ITEM_BOW, ITEM_HOOKSHOT, ITEM_BOMBS, ITEM_LAMP, ITEM_SOMARIA = 1, 3, 4, 11, 17
MIRE_BIG_KEY_MASK, CRYSTAL_6_MASK = 0x0100, 0x01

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


def ensure_dev_start_state(*, force: bool = False) -> Path:
    """Create local dev entry state from ``MiseryMireEntry.state`` with post-Ice-Palace NMG gear."""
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
            (0xF348, 1), (0xF34A, 1), (0xF34B, 1), (0xF34C, 3), (0xF34E, 1),
            (0xF350, 0), (0xF351, 0), (0xF352, 0), (0xF353, 2), (0xF354, 2),
            (0xF355, 1), (0xF356, 1), (0xF357, 1), (0xF359, 2), (0xF35A, 1),
            (0xF35B, 1), (0xF377, 30),
        ):
            w(addr, val)
        save_state_file(START_STATE, bytes(env.em.get_state()))
    finally:
        env.close()
    return START_STATE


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


def _commit_runner(session: Any, fn: Callable[[_Runner], str], label: str) -> tuple[str, int]:
    s = _compat(session)
    before, start_blob = s.frame_count, s.save_state()
    hp0 = int(s.wram()[0xF36D])
    best: tuple[int, int, str, np.ndarray] | None = None
    last_err: Exception | None = None
    for wait in (0, 16, 32, 48, 64):
        s.load_state(start_blob)
        runner = _Runner(s.env)
        if wait:
            runner.step("-", wait)
        try:
            strat = fn(runner)
            hp_end = runner.hp()
            acts = runner.tape()
            cand = (hp_end, -len(acts), strat, acts)
            if best is None or cand[:2] > best[:2]:
                best = cand
            if wait == 0 and hp_end >= hp0 - 8:
                break
        except Exception as exc:
            last_err = exc
    s.load_state(start_blob)
    if best is None:
        assert last_err is not None
        raise last_err
    _, _, strat, acts = best
    if len(acts):
        s.step_actions(acts, reason=label)
    return strat, s.frame_count - before


def _leg_01_98_d2_to_c2(r: _Runner) -> str:
    """0x0098 Entrance Hookshot gap -> 0x00D2 kill-room -> 0x00C2 Main Hub."""
    r.equip(ITEM_HOOKSHOT)
    r.step("U", 2)
    r.step("A", 80)
    r.walk_direct(4216, 4912, max_f=60, tol=2)
    r.step("R", 2)
    r.step("A", 35)
    for _ in range(80):
        if r.xy()[0] >= 4356:
            break
        r.step("A")
    r.step("L", 3)
    r.step("-", 6)
    r.step("R", 2)
    r.step("Y", 3)
    r.step("-", 55)
    r.walk_direct(4432, 4936, max_f=80, tol=2)
    r.walk_direct(4488, 4936, max_f=100, tol=2)
    if not r.wait_room(0x00D2, "U", max_f=360, align_x=4488):
        raise TimeoutError(f"0x0098: failed to reach 0x00D2 (rm=0x{r.room():04X} xy={r.xy()} hp={r.hp()})")
    for _ in range(1200):
        w = r.wram()
        if int(w[0x10]) == 0x12 or int(w[0xF36D]) <= 0:
            raise TimeoutError("0x00D2: died during kill-room")
        if int(read_room_tiles(r.env.get_ram(), 0)[5, 47]) != 0xF0:
            break
        lx, ly = r.xy()
        targs = [
            s for s in active_sprites(r.env)
            if int(s.sprite_type) in (0x9B, 0x4E) and int(w[0x0DD0 + s.slot]) == 9 and 0 < int(s.hp) < 200
        ]
        hittable = [s for s in targs if int(s.sprite_type) == 0x4E or int(w[0x0D80 + s.slot]) in (1, 2)] or targs
        if not hittable:
            r.step("-", 2)
            continue
        t = min(hittable, key=lambda s: abs(int(s.x) - lx) + abs(int(s.y) - ly))
        dx, dy = int(t.x) - lx, int(t.y) - ly
        if max(abs(dx), abs(dy)) <= 30:
            d = _dir_chord(dx, dy)
            r.step(d, 2)
            r.step("B", 2)
            r.step("-", 8)
        else:
            tx, ty = int(t.x), int(t.y)
            if abs(lx - 1408) < 28 and abs(ly - 6816) < 28:
                tx = 1344 if lx <= 1408 else 1472
            r.step(_steer_xy(tx - lx, ty - ly, dead=4), 2)
    r.astar_walk(1400, 6700, max_f=240, tol=4)
    if not r.wait_room(0x00C2, "U", max_f=240, align_x=1400):
        raise TimeoutError(f"0x00D2: failed to enter 0x00C2 (rm=0x{r.room():04X} xy={r.xy()} hp={r.hp()})")
    return "hookshot_d2_kill_to_c2"


def _leg_02_c2_b3key_to_c1(r: _Runner) -> str:
    """0x00C2 Main Hub -> 0x00B2 -> 0x00B3 pot key -> 0x00C2 -> unlock SW key door -> 0x00C1."""
    r.path(((1400, 6488), (1200, 6488), (1200, 6272), (1352, 6272), (1352, 6200), (1400, 6192)), max_f=220, tol=4)
    if not r.wait_room(0x00B2, "U", max_f=240, align_x=1400):
        raise TimeoutError(f"0x00C2: failed to reach 0x00B2 (rm=0x{r.room():04X} xy={r.xy()})")
    r.astar_walk(1510, 6008, max_f=240, tol=4)
    if not r.wait_room(0x00B3, "R", max_f=240, align_y=6008):
        raise TimeoutError(f"0x00B2: failed to reach 0x00B3 (rm=0x{r.room():04X} xy={r.xy()})")
    r.walk_direct(1584, 5964, max_f=120, tol=2)
    r.step("U", 6); r.step("A", 2); r.step("-", 22); r.step("U", 12); r.step("A", 2); r.step("-", 8)
    if int(r.wram()[0xF36F]) < 1:
        raise TimeoutError("0x00B3: failed to obtain pot small key")
    r.walk_direct(1552, 6008, max_f=100, tol=3)
    if not r.wait_room(0x00B2, "L", max_f=240, align_y=6008):
        raise TimeoutError("0x00B3: failed to return to 0x00B2")
    r.astar_walk(1400, 6104, max_f=200, tol=4)
    if not r.wait_room(0x00C2, "D", max_f=240, align_x=1400):
        raise TimeoutError("0x00B2: failed to return to 0x00C2")
    r.path(((1352, 6224), (1352, 6272), (1144, 6272), (1144, 6216), (1064, 6216), (1064, 6520)), max_f=260, tol=4)
    if not r.wait_room(0x00C1, "L", max_f=240, align_y=6520):
        raise TimeoutError(f"0x00C2: failed to unlock SW key door to 0x00C1 (rm=0x{r.room():04X} k={int(r.wram()[0xF36F])})")
    return "b3_pot_key_to_c1"


def _leg_03_c1_97_d1_bigkey(r: _Runner) -> str:
    """0x00C1 Bari key -> 0x00D1 NW stairs -> 0x0097 4-torch moving wall -> 0x00D1 Big Key."""
    r.equip(ITEM_LAMP)
    r.walk_direct(888, 6520, max_f=100, tol=2)
    for _ in range(360):
        w = r.wram()
        if int(w[0xF36F]) >= 1:
            break
        ks = [s for s in active_sprites(r.env) if int(s.sprite_type) == 0xE4 and int(w[0x0DD0 + s.slot]) == 9]
        if ks:
            lx, ly = r.xy()
            dx, dy = int(ks[0].x) - lx, int(ks[0].y) - 4 - ly
            if max(abs(dx), abs(dy)) <= 16:
                r.step(_dir_chord(dx, dy), 2)
                r.step("B", 2)
            r.step(_steer_xy(dx, dy, dead=0), 4)
            continue
        baris = [s for s in active_sprites(r.env) if int(s.sprite_type) == 0x24 and int(w[0x0DD0 + s.slot]) == 9]
        if not baris:
            r.step("-", 4)
            continue
        b = next((s for s in baris if int(w[0x0CBA + s.slot]) == 1), baris[0])
        ai = int(w[0x0D80 + b.slot])
        lx, ly = r.xy()
        dx, dy = int(b.x) - lx, int(b.y) - ly
        if max(abs(dx), abs(dy)) <= 30 and ai == 0:
            r.step(_dir_chord(dx, dy), 2)
            r.step("B", 2)
            r.step("-", 10)
        elif max(abs(dx), abs(dy)) <= 22:
            r.step(_dir_chord(-dx, -dy), 4)
        else:
            r.step(_steer_xy(dx, dy, dead=3), 2)
    if int(r.wram()[0xF36F]) < 1:
        raise TimeoutError("0x00C1 SE: failed to obtain Blue Bari small key")
    # Flip crystal switch at (848, 6512) to 1 (lowers Blue pegs for 0x00C3 Big Chest!)
    if int(r.wram()[0xC172]) == 0:
        r.astar_walk(830, 6514, max_f=120, tol=3)
        r.step("R", 3)
        r.step("B", 2)
        r.step("-", 16)
    r.astar_walk(808, 6520, max_f=180, tol=3)
    r.cross_quad("L", 6520, 736, max_f=140)
    r.astar_walk(632, 6600, max_f=180, tol=4)
    if not r.wait_room(0x00D1, "D", max_f=240, align_x=632):
        raise TimeoutError("0x00C1 SW: failed to enter 0x00D1 NW")
    r.astar_walk(680, 6720, max_f=360, tol=3)
    if not r.wait_room(0x0097, "U", max_f=360, align_x=680):
        raise TimeoutError("0x00D1 NW: failed to take stairs to 0x0097")
    # Push all 4 block sets in 0x0097 first so timed 4-torch sprint succeeds cleanly
    for bx, by, bd, use_astar in (
        (3712, 4760, "R", True), (3712, 4792, "R", False), (3728, 4792, "U", False),
        (3696, 4760, "L", True), (3696, 4792, "L", False), (3680, 4792, "U", False),
    ):
        (r.astar_walk if use_astar else r.walk_direct)(bx, by, max_f=160, tol=2)
        r.step(bd, 45)
    r.astar_walk(3704, 4808, max_f=140, tol=3)
    r.cross_quad("D", 3704, 4940, max_f=160)
    for bx, by, bd, use_astar in (
        (3696, 4920, "L", True), (3696, 4952, "L", False), (3680, 4920, "D", False),
        (3712, 4920, "R", True), (3712, 4952, "R", False), (3728, 4920, "D", False),
    ):
        (r.astar_walk if use_astar else r.walk_direct)(bx, by, max_f=140, tol=2)
        r.step(bd, 45)
    # Fast 4-torch sprint with Lamp (16 magic total)
    r.walk_direct(3704, 4920, max_f=100, tol=2)
    r.cross_quad("U", 3704, 4816, max_f=160)
    for tx, ty, fd in ((3774, 4776, "D"), (3634, 4776, "D")):
        r.walk_direct(tx, ty, max_f=140, tol=2)
        r.step(fd, 4); r.step("Y", 3); r.step("-", 10)
    r.walk_direct(3704, 4776, max_f=100, tol=2)
    r.cross_quad("D", 3704, 4940, max_f=160)
    for tx, ty, fd in ((3634, 4936, "U"), (3774, 4936, "U")):
        r.walk_direct(tx, ty, max_f=140, tol=2)
        r.step(fd, 4); r.step("Y", 3); r.step("-", 10)
    # Wait for moving wall animation to complete
    x0 = r.xy()[0]
    for f in range(1100):
        r.step("L" if f % 4 == 0 else "-")
        if r.xy()[0] < x0:
            break
    r.path(((3704, 4936), (3704, 4984), (3780, 4984)), max_f=120, tol=3)
    r.cross_quad("R", 4984, 3880, max_f=160)
    r.walk_direct(3960, 4976, max_f=120, tol=1)
    r.step("R", 50)
    for _ in range(140):
        r.step("-")
        if r.room() == 0x00D1 and int(r.wram()[0x11]) == 0:
            break
    if r.room() != 0x00D1:
        raise TimeoutError(f"0x0097 East: failed to drop into 0x00D1 SE (rm=0x{r.room():04X} xy={r.xy()})")
    r.open_chest(888, 7040)
    if (_u16(r.wram(), 0xF366) & MIRE_BIG_KEY_MASK) != MIRE_BIG_KEY_MASK:
        raise TimeoutError("0x00D1 SE: failed to obtain Misery Mire Big Key")
    return "0x97_torches_d1_bigkey"


def _leg_04_d1_somaria_to_b2(r: _Runner) -> str:
    """0x00D1 Big Key -> warp 0x00B1 -> 0x00C2 -> 0x00C3 Big Chest (Cane of Somaria) -> 0x00B2."""
    r.equip(ITEM_HOOKSHOT)
    r.astar_walk(808, 7032, max_f=160, tol=4)
    r.cross_quad("L", 7032, 736, max_f=140)
    r.astar_walk(640, 7016, max_f=200, tol=2)
    for _ in range(240):
        r.step("-")
        if r.room() == 0x00B1 and int(r.wram()[0x11]) == 0:
            break
    if r.room() != 0x00B1:
        raise TimeoutError(f"0x00D1 SW: warp tile failed (rm=0x{r.room():04X} xy={r.xy()})")
    r.astar_walk(720, 6008, max_f=180, tol=4)
    r.cross_quad("R", 6008, 800, max_f=140)
    r.astar_walk(888, 6090, max_f=200, tol=4)
    if not r.wait_room(0x00C1, "D", max_f=240, align_x=888):
        raise TimeoutError("0x00B1 SE: failed to enter 0x00C1 NE")
    r.astar_walk(968, 6264, max_f=200, tol=4)
    if not r.wait_room(0x00C2, "R", max_f=240, align_y=6264):
        raise TimeoutError("0x00C1 NE: failed to enter 0x00C2 NW")
    r.path(
        ((1064, 6264), (1064, 6216), (1144, 6216), (1144, 6272), (1200, 6272),
         (1200, 6488), (1400, 6488), (1400, 6592), (1480, 6592), (1480, 6520)),
        max_f=220, tol=2,
    )
    if not r.wait_room(0x00C3, "R", max_f=240, align_y=6520):
        raise TimeoutError("0x00C2 SE: failed to enter 0x00C3 SW")
    r.astar_walk(1752, 6520, max_f=200, tol=4)
    r.cross_quad("R", 6520, 1824, max_f=140)
    r.walk_direct(1856, 6552, max_f=60, tol=2)
    r.step("R", 3); r.step("Y", 3); r.step("-", 45)
    r.walk_direct(1912, 6548, max_f=80, tol=2)
    r.walk_direct(1912, 6216, max_f=340, tol=2)
    r.step("U", 4); r.step("A", 3); r.step("-", 60)
    r.advance_dialogue(max_f=420)
    if int(r.wram()[0xF350]) < 1:
        raise TimeoutError(f"0x00C3 NE: failed to obtain Cane of Somaria (xy={r.xy()})")
    r.astar_walk(1836, 6264, max_f=200, tol=3)
    r.cross_quad("L", 6264, 1760, max_f=140)
    r.astar_walk(1656, 6192, max_f=200, tol=4)
    if not r.wait_room(0x00B3, "U", max_f=240, align_x=1656):
        raise TimeoutError("0x00C3 NW: failed to exit north to 0x00B3")
    r.astar_walk(1552, 6008, max_f=220, tol=4)
    if not r.wait_room(0x00B2, "L", max_f=240, align_y=6008):
        raise TimeoutError("0x00B3: failed to exit west to 0x00B2")
    return "c3_bigchest_somaria_to_b2"


def _leg_05_b2_bigkey_to_93(r: _Runner) -> str:
    """0x00B2 -> 0x00A2 Bridge Chest key -> 0x00B3 -> 0x00B2 Big Key Door -> 0x00A2 -> 0x0093."""
    r.path(((1440, 5992), (1400, 5992)), max_f=120, tol=2)
    r.step("L", 20)
    r.astar_walk(1400, 5920, max_f=160, tol=3)
    r.cross_quad("U", 1400, 5840, max_f=140)
    r.walk_direct(1400, 5680, max_f=180, tol=3)
    if not r.wait_room(0x00A2, "U", max_f=240, align_x=1400):
        raise TimeoutError("0x00B2 NE: failed to enter 0x00A2")
    r.walk_direct(1400, 5276, max_f=340, tol=2)
    r.step("U", 4); r.step("A", 3); r.step("-", 60)
    r.advance_dialogue(max_f=420)
    if int(r.wram()[0xF36F]) < 1:
        raise TimeoutError("0x00A2: failed to obtain Bridge Chest small key")
    r.walk_direct(1400, 5580, max_f=340, tol=2)
    if not r.wait_room(0x00B2, "D", max_f=240, align_x=1400):
        raise TimeoutError("0x00A2: failed to return to 0x00B2")
    r.walk_direct(1400, 5880, max_f=200, tol=3)
    r.cross_quad("D", 1400, 5950, max_f=140)
    r.step("D", 45)
    r.astar_walk(1510, 6008, max_f=200, tol=4)
    if not r.wait_room(0x00B3, "R", max_f=240, align_y=6008):
        raise TimeoutError("0x00B2 SE: failed to enter 0x00B3")
    r.astar_walk(1656, 5952, max_f=200, tol=3)
    r.cross_quad("U", 1656, 5840, max_f=140)
    r.path(((1712, 5832), (1712, 5696), (1656, 5696), (1656, 5752)), max_f=160, tol=2)
    if not r.wait_room(0x00B2, "L", max_f=240, align_y=5752):
        raise TimeoutError("0x00B3 N: failed to enter 0x00B2 N lower floor")
    r.path(((1420, 5800), (1312, 5800), (1312, 5752), (1272, 5752)), max_f=160, tol=2)
    if not r.wait_room(0x00A2, "U", max_f=240, align_x=1272):
        raise TimeoutError("0x00B2 N: failed to unlock Big Key Door to 0x00A2 center")
    r.walk_direct(1272, 5184, max_f=420, tol=2)
    if not r.wait_room(0x0093, "U", max_f=300, align_x=1272):
        raise TimeoutError("0x00A2 center: failed to descend stairs to 0x0093")
    return "b2_bigkey_a2_to_93"


def _leg_06_93_92_91_a0_to_boss(r: _Runner) -> str:
    """0x0093 Somaria switch -> 0x0092 Bow+Bomb switches -> 0x0091 -> 0x00A0 -> 0x0090 Vitreous."""
    r.equip(ITEM_SOMARIA)
    r.astar_walk(1648, 4736, max_f=240, tol=2)
    r.walk_direct(1648, 4736, max_f=60, tol=2)
    r.step("U", 6); r.step("A", 3); r.step("-", 22)
    r.step("D", 6); r.step("A", 3); r.step("-", 12)
    r.walk_direct(1648, 4740, max_f=60, tol=1)
    r.step("U", 1); r.step("Y", 3); r.step("-", 24)
    r.astar_walk(1656, 4830, max_f=200, tol=3)
    r.cross_quad("D", 1656, 4920, max_f=140)
    r.astar_walk(1656, 4964, max_f=120, tol=3)
    r.astar_walk(1552, 4984, max_f=240, tol=4)
    if not r.wait_room(0x0092, "L", max_f=240, align_y=4984):
        raise TimeoutError("0x0093: failed to enter 0x0092")
    r.equip(ITEM_BOW)
    r.path(((1472, 4984), (1472, 4912)), max_f=120, tol=2)
    prev_x: int | None = None
    for _ in range(240):
        w = r.wram()
        sp = [s for s in active_sprites(r.env) if int(s.sprite_type) == 0x8A and int(w[0x0DD0 + s.slot]) == 9]
        if not sp:
            break
        sx = int(sp[0].x)
        if prev_x is not None and sx < prev_x and 1434 <= sx <= 1444:
            break
        prev_x = sx
        r.step("-", 1)
    r.walk_direct(1472, 4898, max_f=40, tol=1)
    r.path(((1416, 4898), (1416, 4958)), max_f=80, tol=2)
    r.step("D", 6); r.step("A", 3); r.step("-", 22); r.step("U", 4); r.step("A", 3); r.step("-", 10)
    r.path(((1416, 5052), (1328, 5052), (1328, 4856), (1408, 4856)), max_f=260, tol=2)
    r.step("U", 2); r.step("Y", 3); r.step("-", 42)
    r.equip(ITEM_BOMBS)
    r.path(((1328, 4856), (1328, 4984)), max_f=200, tol=2)
    r.cross_quad("L", 4984, 1248, max_f=140)
    r.path(((1144, 4984), (1144, 4916)), max_f=160, tol=2)
    r.step("U", 2); r.step("Y", 3)
    r.walk_direct(1112, 4984, max_f=90, tol=3)
    r.step("-", 110)
    r.walk_direct(1144, 4912, max_f=120, tol=2)
    r.cross_quad("U", 1144, 4820, max_f=140)
    r.walk_direct(1088, 4800, max_f=120, tol=2)
    r.step("L", 2); r.step("B", 2); r.step("-", 16)
    r.walk_direct(1144, 4800, max_f=120, tol=2)
    r.cross_quad("D", 1144, 4920, max_f=140)
    r.path(((1144, 4984), (1048, 4984)), max_f=160, tol=2)
    if not r.wait_room(0x0091, "L", max_f=240, align_y=4984):
        raise TimeoutError("0x0092: failed to enter 0x0091")
    r.path(((968, 4984), (968, 4672), (944, 4672)), max_f=340, tol=2)
    r.step("L", 6); r.step("A", 3); r.step("-", 22); r.step("R", 4); r.step("A", 3); r.step("-", 10)
    r.walk_direct(912, 4672, max_f=100, tol=2)
    r.step("L", 2); r.step("B", 2); r.step("-", 16)
    r.path(((968, 4672), (968, 4784), (888, 4784)), max_f=180, tol=2)
    if not r.wait_room(0x00A0, "U", max_f=360, align_x=888):
        raise TimeoutError("0x0091: failed to enter 0x00A0")
    r.path(((448, 5300), (448, 5184), (312, 5184), (312, 5248)), max_f=200, tol=2)
    r.cross_quad("L", 5248, 204, max_f=180)
    r.astar_walk(120, 5180, max_f=260, tol=3)
    if not r.wait_room(0x0090, "U", max_f=240, align_x=120):
        raise TimeoutError(f"0x00A0: failed to enter 0x0090 Vitreous (rm=0x{r.room():04X} xy={r.xy()} hp={r.hp()})")
    return "somaria_92_91_a0_to_boss"


def _leg_07_90_vitreous_to_ow70(r: _Runner) -> str:
    """0x0090 Vitreous (BR corner Master Sword + Bow finish) -> Heart Container -> Crystal 6 -> OW 0x70."""
    r.walk_direct(198, 5066, max_f=100, tol=1)
    r.step("D", 15); r.step("R", 15); r.step("U", 2)
    idle_f, prev_sum = 0, 9999
    for f in range(3600):
        w = r.wram()
        if int(w[0x10]) == 0x12 or r.hp() <= 0:
            raise TimeoutError(f"0x0090 Vitreous Phase 1A: died at f={f}")
        eyes = [s for s in active_sprites(r.env) if int(s.sprite_type) == 0xBE and int(w[0x0DD0 + s.slot]) == 9 and 0 < int(s.hp) < 200]
        cur_sum = sum(int(e.hp) for e in eyes)
        if cur_sum < prev_sum:
            prev_sum, idle_f = cur_sum, 0
        else:
            idle_f += 1
        if not eyes or (len(eyes) <= 4 and idle_f >= 150) or idle_f >= 280:
            break
        r.step("B" if f % 2 == 0 else "-")
    r.equip(ITEM_BOW)
    shoot_cd = 0
    for f in range(6500):
        w = r.wram()
        if int(w[0x10]) == 0x12 or r.hp() <= 0:
            raise TimeoutError(f"0x0090 Vitreous Phase 2: died at f={f} xy={r.xy()}")
        if int(w[0x1B]) == 0:
            if int(w[0x10]) == 0x09 and int(w[0x11]) == 0 and int(w[0x8A]) == 0x70:
                return "corner_sword_bow_vitreous_ow70"
            r.step("-")
            continue
        if int(w[0x10]) == 0x0E and int(w[0x11]) == 2:
            r.step("A" if f % 4 == 0 else "-")
            continue
        if int(w[0x11]) != 0:
            r.step("-")
            continue
        shoot_cd = max(0, shoot_cd - 1)
        sps = [s for s in active_sprites(r.env) if int(w[0x0DD0 + s.slot]) == 9]
        boss = [s for s in sps if int(s.sprite_type) == 0xBD and 0 < int(s.hp) < 200]
        eyes = [s for s in sps if int(s.sprite_type) == 0xBE and 0 < int(s.hp) < 200]
        bolts = [s for s in sps if int(s.sprite_type) == 0xBF]
        lx, ly = r.xy()
        if not boss and not eyes:
            prizes = [s for s in sps if int(s.sprite_type) in (0xEA, 0xEB, 0xEF, 0xF1)]
            tx, ty = (int(prizes[0].x), int(prizes[0].y)) if prizes else (120, 4980)
            r.step(_steer_xy(tx - lx, ty - ly, dead=2))
            continue
        if eyes:
            if bolts or (boss and int(w[0x0D80 + boss[0].slot]) == 1):
                r.step(_steer_xy(200 - lx, 5053 - ly, dead=2))
            elif any(int(e.y) >= 4978 for e in eyes):
                if abs(lx - 200) <= 6 and abs(ly - 5053) <= 6:
                    r.step("U", 1); r.step("B", 1)
                else:
                    r.step(_steer_xy(200 - lx, 5053 - ly, dead=2))
            else:
                t = min(eyes, key=lambda s: (int(w[0x0EF0 + s.slot]) != 0, int(s.hp), abs(int(s.x) - lx)))
                if abs(int(t.x) - lx) <= 6 and abs(ly - 5052) <= 6 and int(w[0x0EF0 + t.slot]) == 0 and shoot_cd == 0:
                    r.step("U", 1); r.step("Y", 2); shoot_cd = 18
                else:
                    r.step(_steer_xy(int(t.x) - lx, 5052 - ly, dead=2))
            continue
        b = boss[0]
        bx, by = int(b.x), int(b.y)
        dx, dy = bx - lx, by - ly
        dist, arr = (dx * dx + dy * dy) ** 0.5, int(w[0xF377])
        if dist < 44:
            r.step(_steer_xy((52 if bx > 120 else 188) - lx, (5056 if by < 5032 else 5012) - ly, dead=2))
        elif arr > 0 and int(w[0x0EF0 + b.slot]) == 0 and shoot_cd == 0 and (abs(dx) <= 10 or abs(dy) <= 10):
            r.step(("R" if dx > 0 else "L") if abs(dy) <= 10 else ("D" if dy > 0 else "U"), 1)
            r.step("Y", 2); shoot_cd = 18
        elif arr > 0:
            gx = max(50, min(190, bx - 64 if lx < bx else bx + 64))
            if abs(bx - gx) < 42:
                gx = 50 if bx > 120 else 190
            r.step(_steer_xy(gx - lx, max(5008, min(5058, by)) - ly, dead=2))
        elif dist <= 34 and shoot_cd == 0:
            r.step(_dir_chord(dx, dy), 1); r.step("B", 2); shoot_cd = 10
        else:
            r.step(_steer_xy(bx - lx, (by + 28) - ly, dead=2))
    raise TimeoutError(f"0x0090 Vitreous: timed out waiting for OW 0x70 (rm=0x{r.room():04X} hp={r.hp()})")


@dataclass(frozen=True)
class MireLegSpec:
    name: str
    fn: Callable[[_Runner], str]


MIRE_SPECS: tuple[MireLegSpec, ...] = (
    MireLegSpec("01_98_d2_to_c2", _leg_01_98_d2_to_c2),
    MireLegSpec("02_c2_b3key_to_c1", _leg_02_c2_b3key_to_c1),
    MireLegSpec("03_c1_97_d1_bigkey", _leg_03_c1_97_d1_bigkey),
    MireLegSpec("04_d1_somaria_to_b2", _leg_04_d1_somaria_to_b2),
    MireLegSpec("05_b2_bigkey_to_93", _leg_05_b2_bigkey_to_93),
    MireLegSpec("06_93_92_91_a0_to_boss", _leg_06_93_92_91_a0_to_boss),
    MireLegSpec("07_90_vitreous_to_ow70", _leg_07_90_vitreous_to_ow70),
)


def _run_spec(session: Any, spec: MireLegSpec, *, jobs: int = DEFAULT_JOBS) -> tuple[str, int]:
    _ = jobs
    return _commit_runner(session, spec.fn, spec.name)


def _make_leg_fn(spec: MireLegSpec) -> Callable[[Any], None]:
    def _fn(session: Any, *, jobs: int = DEFAULT_JOBS) -> None:
        _run_spec(session, spec, jobs=jobs)
    _fn.__name__ = f"play_mire_{spec.name}"
    return _fn


MIRE_LEGS: tuple[tuple[str, Callable[[Any], None]], ...] = tuple((s.name, _make_leg_fn(s)) for s in MIRE_SPECS)


def play_misery_mire(session: Any, *, jobs: int = DEFAULT_JOBS) -> None:
    """Clear all Misery Mire legs continuously from ``0x0098`` to OW ``0x70``."""
    for spec in MIRE_SPECS:
        _run_spec(session, spec, jobs=jobs)


def verify_misery_mire_replay(
    actions: np.ndarray, *, start_state: Path = START_STATE, save_final_state: Path | None = None,
) -> dict[str, Any]:
    """Replay full tape from ``start_state`` under ``guard_clean_replay``."""
    env = make_alttp_env("NONE")
    env.reset()
    env.em.set_state(load_state_file(start_state))
    counters, deaths, min_hp = {"state_loads": 0, "ram_writes": 0}, 0, 255
    restore = guard_clean_replay(env, counters)
    try:
        for row in np.asarray(actions, dtype=np.int8):
            env.step(row)
            ram = env.data.memory.blocks[0x7E0000]
            hp = int(ram[0xF36D])
            min_hp = min(min_hp, hp)
            if int(ram[0x10]) == 0x12 or hp <= 0:
                deaths += 1
        wram, summary = env.data.memory.blocks[0x7E0000], read_ram_summary(env.get_ram())
        summary.update({
            "dark_world": bool(wram[0xF3CA]), "somaria": int(wram[0xF350]),
            "big_key": _u16(wram, 0xF366), "crystals": int(wram[0xF37A]), "magic": int(wram[0xF36E]),
        })
        if save_final_state is not None:
            save_state_file(save_final_state, bytes(env.em.get_state()))
    finally:
        restore()
        env.close()
    checks = {
        "zero_state_loads": counters["state_loads"] == 0, "zero_ram_writes": counters["ram_writes"] == 0,
        "zero_deaths": deaths == 0, "outdoors": bool(summary["indoors"]) is False,
        "dark_world": bool(summary["dark_world"]) is True, "screen_0x70": int(summary["screen_id"]) == 0x70,
        "has_control": bool(summary["has_control"]) is True,
        "big_key": (int(summary["big_key"]) & MIRE_BIG_KEY_MASK) == MIRE_BIG_KEY_MASK,
        "somaria_ge_1": int(summary["somaria"]) >= 1,
        "crystal_6": (int(summary["crystals"]) & CRYSTAL_6_MASK) == CRYSTAL_6_MASK,
        "hp_gt_0": int(summary["hp"]) > 0,
    }
    return {
        "ok": all(checks.values()), "checks": checks, "frames": int(len(actions)),
        "min_hp": int(min_hp), "deaths": deaths, "counters": counters, "final": summary,
    }


def _run_cli() -> None:
    p = argparse.ArgumentParser(description="Build/run Misery Mire clean NMG legs")
    p.add_argument("--start-state", type=Path, default=START_STATE)
    p.add_argument("--out", "--out-dir", dest="out_dir", type=Path, default=RECORDING_DIR)
    p.add_argument("--start", type=int, default=1)
    p.add_argument("--end", type=int, default=len(MIRE_SPECS))
    p.add_argument("--jobs", type=int, default=DEFAULT_JOBS)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--init-dev-state", action="store_true")
    args = p.parse_args()
    out_dir, start_state = Path(args.out_dir), Path(args.start_state)
    out_dir.mkdir(parents=True, exist_ok=True)
    if start_state == START_STATE or args.init_dev_state:
        ensure_dev_start_state(force=args.init_dev_state)
    jobs = max(1, min(int(args.jobs), DEFAULT_JOBS))
    if args.verify:
        full_acts = np.concatenate([np.load(out_dir / f"{s.name}.npz")["actions"] for s in MIRE_SPECS], axis=0)
        np.savez_compressed(out_dir / "misery_mire_full.npz", actions=full_acts)
        res = verify_misery_mire_replay(full_acts, start_state=start_state, save_final_state=out_dir / "misery_mire_done_ow70.state")
        (out_dir / "summary.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print("VERIFY:", json.dumps(res, indent=2), flush=True)
        if not res["ok"]:
            raise SystemExit(1)
        return
    prog_path = out_dir / "progress.json"
    progress: dict[str, Any] = json.loads(prog_path.read_text(encoding="utf-8")) if prog_path.exists() else {"legs": {}}
    prev_state = start_state if args.start <= 1 else (out_dir / f"{MIRE_SPECS[args.start - 2].name}.state")
    env = make_alttp_env("NONE")
    env.reset()
    env.em.set_state(load_state_file(prev_state))
    session = ControllerSession(env)
    try:
        for idx in range(args.start, args.end + 1):
            spec = MIRE_SPECS[idx - 1]
            hp0, before = int(session.wram()[0xF36D]), session.frame_count
            print(f"[mire] leg {idx:02d}/{len(MIRE_SPECS)} ({spec.name}) ...", flush=True)
            strat, _ = _run_spec(session, spec, jobs=jobs)
            acts = session.recorded_actions()[before:]
            np.savez_compressed(out_dir / f"{spec.name}.npz", actions=acts)
            save_state_file(out_dir / f"{spec.name}.state", bytes(env.em.get_state()))
            sm, wram = read_ram_summary(env.get_ram()), env.data.memory.blocks[0x7E0000]
            rec = {
                "leg": idx, "name": spec.name, "strategy": strat, "frames": int(len(acts)),
                "hp": f"{hp0}->{int(wram[0xF36D])}", "indoors": bool(sm["indoors"]),
                "room": f"0x{int(sm['room_id']):04X}", "screen": f"0x{int(sm['screen_id']):02X}",
                "xy": [_u16(wram, 0x22), _u16(wram, 0x20)], "keys": int(wram[0xF36F]),
                "big_key": f"0x{_u16(wram, 0xF366):04X}", "somaria": int(wram[0xF350]),
                "crystals": f"0x{int(wram[0xF37A]):02X}", "bombs": int(wram[0xF343]),
                "arrows": int(wram[0xF377]), "magic": int(wram[0xF36E]), "y_item": int(wram[0x0202]),
            }
            progress["legs"][spec.name] = rec
            prog_path.write_text(json.dumps(progress, indent=2) + "\n", encoding="utf-8")
            loc = f"IN {rec['room']}" if rec["indoors"] else f"OW {rec['screen']}"
            print(f"  OK {spec.name}: {strat} {rec['frames']}f hp={rec['hp']} {loc} xy={tuple(rec['xy'])} k={rec['keys']} bk={rec['big_key']} som={rec['somaria']} cry={rec['crystals']} b={rec['bombs']} arr={rec['arrows']} mag={rec['magic']} y={rec['y_item']}", flush=True)
    finally:
        env.close()


__all__ = [
    "CRYSTAL_6_MASK", "DEFAULT_JOBS", "MIRE_BIG_KEY_MASK", "MIRE_LEGS", "MIRE_SPECS",
    "RECORDING_DIR", "START_STATE", "ensure_dev_start_state", "load_state_file",
    "play_misery_mire", "save_state_file", "verify_misery_mire_replay",
]

if __name__ == "__main__":
    _run_cli()
