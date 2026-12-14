"""Ganon's Tower + Ganon + Triforce/Credits (C13-C15 -> M8 Endgame) Clean NMG skills.

Clears Ganon's Tower 100% glitchless NMG from ``IN 0x000C`` through Bob's Torch
Key #1, Firesnake Key #2, Armos Knights 2 (``0x001C``), Big Key (``$F366 & 0x0004``),
Red Mail (``$F35B >= 2``), Lanmolas 2 (``0x006C``), Pre-Moldorm Key #3,
Moldorm 2 (``0x004D``), Agahnim 2 (``0x000D``), Pyramid Hole (``OW 0x5B``),
Ganon (``IN 0x0000``), Triforce Room (``mode == 0x19``), and Credits
(``mode == 0x1A``) strictly via SNES-12 inputs and read-only WRAM inspection
(zero RAM writes, zero state loads in replay, zero deaths, No Major Glitches).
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
from alttp.routes.ganons_tower.boss import (
    fight_agahnim_2,
    fight_armos_knights_2,
    fight_ganon_and_credits,
    fight_lanmolas_2,
    fight_moldorm_2,
)
from alttp.routes.runtime import ControllerSession, make_alttp_env
from alttp.routes.skills.beam import chord
from alttp.splice.assemble import guard_clean_replay, read_ram_summary

RECORDING_DIR = GAME_DIR / "recordings" / "ganons_tower_c13_dev"
BASE_PIN_STATE = GAME_DIR / "custom_integrations" / "Zelda3-Snes" / "GanonsTowerEntry.state"
START_STATE = RECORDING_DIR / "gt_dev_entry.state"
DEFAULT_JOBS = 4

ITEM_BOW, ITEM_HOOKSHOT, ITEM_BOMBS, ITEM_FIRE_ROD, ITEM_LAMP, ITEM_HAMMER, ITEM_SOMARIA = 1, 3, 4, 6, 11, 12, 17
GT_BIG_KEY_MASK = 0x0004

_PASS_TILES = frozenset({
    0x00, 0x09, 0x0F, 0x1C, 0x1D, 0x22, 0x23, 0x24, 0x26,
    0x30, 0x31, 0x32, 0x33, 0x34, 0x38, 0x39, 0x3A, 0x3B, 0x3E,
    0x5E, 0x5F, 0x62, 0x66, 0x67, 0x68, 0x69, 0x6A, 0x6B,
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
    return session if callable(getattr(session, "recorded_actions", None)) else _SessionCompat(session)


def _u16(ram: bytes | bytearray, addr: int) -> int:
    return int(ram[addr]) | (int(ram[addr + 1]) << 8)


def load_state_file(path: Path) -> bytes:
    raw = path.read_bytes()
    return gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw


def save_state_file(path: Path, blob: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(blob))


def ensure_dev_start_state(*, force: bool = False) -> Path:
    """Create realistic post-7-Crystals + Pyramid-Fairy NMG dev entry at ``IN 0x000C``.

    Tested loadout: Gold Sword (``sw=4``) + Silver Arrows (``$F340=4``, 30 arrows)
    from Pyramid Fairy, Blue Mail (``mail=1``, upgraded to Red Mail ``2`` inside GT),
    Mirror Shield (``3``), 13 hearts (``104/104``, conservative vs 14-heart NMG),
    128 MP, 10 bombs, 7 Crystals (``0x7F``), 3 Pendants (``0x07``), ``prog=3``, ``dw=0x40``.
    """
    if START_STATE.exists() and not force:
        return START_STATE
    env = make_alttp_env("NONE")
    try:
        env.reset()
        env.em.set_state(load_state_file(BASE_PIN_STATE))
        patches = (
            (0x0FFF, 1), (0xF3CA, 0x40), (0xF3C5, 3), (0xF3C6, 0x35), (0xF3CC, 0), (0xF379, 0xFC),
            (0xF36C, 104), (0xF36D, 104), (0xF36E, 128), (0xF36F, 0), (0xF366, 0), (0xF367, 0),
            (0xF37A, 0x7F), (0xF374, 0x07),
            (0xF340, 4), (0xF341, 1), (0xF342, 1), (0xF343, 10), (0xF345, 1), (0xF346, 1),
            (0xF347, 1), (0xF348, 1), (0xF349, 1), (0xF34A, 1), (0xF34B, 1), (0xF34C, 3),
            (0xF34E, 1), (0xF350, 1), (0xF351, 0), (0xF352, 0), (0xF353, 2), (0xF354, 2),
            (0xF355, 1), (0xF356, 1), (0xF357, 1), (0xF359, 4), (0xF35A, 3), (0xF35B, 1),
            (0xF377, 30), (0x0202, ITEM_HOOKSHOT),
        )
        for addr, val in patches:
            env.data.memory.assign(0x7E0000 + addr, "|u1", val)
        env.step(chord("-"))
        save_state_file(START_STATE, bytes(env.em.get_state()))
    finally:
        env.close()
    return START_STATE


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

    def walk_direct(self, tx: int, ty: int, *, max_f: int = 240, tol: int = 2) -> bool:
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

    def path(self, pts: tuple[tuple[int, int], ...], *, max_f: int = 220, tol: int = 2) -> None:
        for tx, ty in pts:
            self.walk_direct(tx, ty, max_f=max_f, tol=tol)

    def astar_walk(self, tx: int, ty: int, *, max_f: int = 600, tol: int = 4, extra_pass: frozenset[int] = frozenset()) -> bool:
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

    def wait_room(self, target_room: int, move_dir: str, *, max_f: int = 420, align_x: int | None = None, align_y: int | None = None) -> bool:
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

    def cross_quad(self, move_dir: str, align: int, stop_val: int, *, max_f: int = 160) -> None:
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
        self.wait_settled(180)

    def lift_pot(self, face_dir: str) -> None:
        self.step(face_dir, 4)
        self.step("A", 4)
        self.step("-", 25)
        self.step("A", 4)
        self.step("-", 10)

    def open_chest(self, tx: int, ty: int) -> None:
        self.walk_direct(tx, ty, max_f=140, tol=2)
        self.step("U", 6)
        self.step("A", 3)
        self.step("-", 55)
        self.advance_dialogue(max_f=420)

    def sword_clear(self, x0: int, x1: int, y0: int, y1: int, types: tuple[int, ...], *, max_f: int = 900) -> None:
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
                    self.step(_steer_xy(int(d.x) - lx, int(d.y) - ly, dead=1))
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
                if lx < x0 + 44 and hx < 0: hx = 0
                if lx > x1 - 44 and hx > 0: hx = 0
                if ly < y0 + 52 and hy < 0: hy = 0
                if ly > y1 - 44 and hy > 0: hy = 0
                self.step(_steer_xy(hx, hy, dead=1))
                continue
            t = min(foes, key=lambda s: abs(int(s.x) - lx) + abs(int(s.y) - ly))
            dx, dy = int(t.x) - lx, int(t.y) - ly
            if max(abs(dx), abs(dy)) <= 34:
                self.step(_dir_chord(dx, dy), 1)
                self.step("B", 2)
                self.step("-", 5)
            else:
                self.step(_steer_xy(dx, dy, dead=3))
        raise TimeoutError(f"sword_clear: timed out in rm=0x{self.room():04X}")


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


# ---------------------------------------------------------------------------
# Lower Ganon's Tower (Legs 01..06: 0x000C -> Big Key + Red Mail -> 0x006B)
# ---------------------------------------------------------------------------


def _leg_01_0c_bobs_torch_key1(r: _Runner) -> str:
    """0x000C -> 0x008C TL Bob's Torch Boots Bonk (Key #1) -> 0x008B TR."""
    r.path(((6392, 340), (6264, 340), (6264, 100)), max_f=220, tol=3)
    if not r.wait_room(0x008C, "U", max_f=360, align_x=6264):
        raise TimeoutError(f"0x000C: failed to enter 0x008C TL (rm=0x{r.room():04X} xy={r.xy()})")
    # Pegasus Boots dash bonk right torch (6288, 4208) from north to drop Key #1 (sprite 0x3B)
    r.walk_direct(6288, 4168, max_f=120, tol=2)
    r.step("D", 2)
    r.step("A", 55)
    r.step("-", 30)
    for _ in range(120):
        if int(r.wram()[0xF36F]) >= 1:
            break
        ks = [s for s in active_sprites(r.env) if int(s.sprite_type) in (0x3B, 0xE4)]
        if ks:
            lx, ly = r.xy()
            r.step(_steer_xy(int(ks[0].x) - lx, int(ks[0].y) - ly, dead=1))
        else:
            r.step("D")
    if int(r.wram()[0xF36F]) < 1:
        raise TimeoutError(f"0x008C TL: failed to grab Bob's Torch Key #1 (xy={r.xy()})")
    r.astar_walk(6184, 4216, max_f=240, tol=3)
    if not r.wait_room(0x008B, "L", max_f=300, align_y=4216):
        raise TimeoutError(f"0x008C TL: failed to enter 0x008B TR (rm=0x{r.room():04X} xy={r.xy()})")
    return "bobs_torch_key1_to_8b"


def _leg_02_8b_moles_hookshot_9b(r: _Runner) -> str:
    """0x008B TR Moles/Star -> TL->BL 3-Pull Hookshot + Bomb-back -> 0x009B TL."""
    r.equip(ITEM_HAMMER)
    r.path(((6080, 4170), (6016, 4186)), max_f=160, tol=2)
    r.step("D", 3); r.step("Y", 3); r.step("-", 20)
    r.path(((6080, 4170), (6080, 4280), (6016, 4280), (6016, 4248)), max_f=180, tol=2)
    r.step("U", 3); r.step("Y", 3); r.step("-", 20)
    r.walk_direct(6016, 4236, max_f=100, tol=2)
    r.step("U", 40)
    r.path(((6016, 4212), (6016, 4280), (5936, 4280), (5936, 4218)), max_f=180, tol=2)
    r.step("L", 70)
    r.wait_settled(120)
    # 3-Pull Hookshot across 0x008B TL -> BL
    r.equip(ITEM_HOOKSHOT)
    r.walk_direct(5804, 4224, max_f=160, tol=2)
    r.step("D", 2); r.step("Y", 2); r.step("-", 42)
    r.path(((5824, 4284), (5824, 4296)), max_f=120, tol=1)
    r.step("D", 2); r.step("Y", 2); r.step("-", 52)
    r.path(((5792, 4372), (5792, 4384)), max_f=160, tol=1)
    r.step("D", 2); r.step("Y", 2); r.step("-", 48)
    r.wait_settled(120)
    # 0x008B BL: slash switch, drop bomb, run behind blue pegs, wait for bomb flip, exit SOUTH
    r.equip(ITEM_BOMBS)
    r.walk_direct(5808, 4464, max_f=120, tol=2)
    r.step("D", 2); r.step("B", 2); r.step("-", 28)
    b0 = int(r.wram()[0xF343])
    r.step("Y", 4); r.step("-", 6)
    if int(r.wram()[0xF343]) == b0:
        r.walk_direct(5808, 4458, max_f=60, tol=2)
        r.step("Y", 4); r.step("-", 6)
    r.path(((5776, 4450), (5776, 4488), (5752, 4488), (5752, 4545)), max_f=160, tol=2)
    for _ in range(180):
        if int(read_room_tiles(r.env.get_ram(), 0)[52, 16]) == 0x67:
            break
        r.step("-")
    r.walk_direct(5752, 4552, max_f=60, tol=2)
    if not r.wait_room(0x009B, "D", max_f=300, align_x=5752):
        raise TimeoutError(f"0x008B BL: failed to enter 0x009B TL (rm=0x{r.room():04X} xy={r.xy()})")
    return "8b_3pull_bombback_to_9b"


def _leg_03_9b_somaria_key1_to_7d(r: _Runner) -> str:
    """0x009B TL Somaria switch + Key Door #1 -> TR Switch + Gold Warp -> 0x007D Top."""
    r.equip(ITEM_SOMARIA)
    r.walk_direct(5696, 4720, max_f=160, tol=2)
    r.step("D", 2); r.step("Y", 3); r.step("-", 22)
    r.path(((5696, 4672), (5808, 4676)), max_f=180, tol=2)
    r.step("Y", 3); r.step("-", 38)
    r.walk_direct(5812, 4736, max_f=120, tol=2)
    r.step("R", 140)
    r.wait_settled(120)
    r.walk_direct(5936, 4736, max_f=120, tol=2)
    r.step("R", 2); r.step("B", 3); r.step("-", 24)
    r.path(((5936, 4666), (6080, 4666)), max_f=220, tol=2)
    for _ in range(120):
        sp = [int(s.x) for s in active_sprites(r.env) if int(s.sprite_type) == 0x8A and 4680 <= int(s.y) <= 4745]
        if not sp or max(sp) < 6035:
            break
        r.step("-")
    r.walk_direct(6080, 4726, max_f=120, tol=2)
    for _ in range(260):
        if r.room() == 0x007D and int(r.wram()[0x11]) == 0 and int(r.wram()[0x5D]) == 0:
            return "9b_somaria_warp_to_7d"
        r.step("-")
    raise TimeoutError(f"0x009B TR: failed to warp to 0x007D (rm=0x{r.room():04X} xy={r.xy()})")


def _leg_04_7d_firesnake_key2_warps(r: _Runner) -> str:
    """0x007D Firesnake Key #2 + Key Door #2 -> 5-Hop Warp Chain -> 0x009C."""
    r.astar_walk(6850, 3768, max_f=360, tol=3)
    r.lift_pot("L")
    r.path(((6836, 3768), (6880, 3768), (6880, 3744)), max_f=120, tol=2)
    r.step("U", 32)
    r.path(((6864, 3744), (6864, 3704), (6836, 3704)), max_f=120, tol=2)
    r.equip(ITEM_HOOKSHOT)
    r.step("L", 4); r.step("Y", 3)
    for _ in range(90):
        r.step("-")
    r.wait_settled(120)
    r.open_chest(6760, 3726)
    if int(r.wram()[0xF36F]) < 1:
        raise TimeoutError(f"0x007D: failed to obtain Firesnake Key #2 (xy={r.xy()})")
    r.walk_direct(6776, 3784, max_f=120, tol=2)
    r.step("D", 140)
    r.wait_settled(120)
    # 5-Hop Warp Chain (0x007D BL <-> 0x009B Bottom) -> East Door -> 0x009C
    def _warp_step(tx: int, ty: int, target_rm: int) -> None:
        r.walk_direct(tx, ty, max_f=180, tol=2)
        for _ in range(240):
            if r.room() == target_rm and int(r.wram()[0x11]) == 0 and int(r.wram()[0x5D]) == 0:
                return
            r.step("-")
        raise TimeoutError(f"Warp chain failed targeting rm=0x{target_rm:04X} (rm=0x{r.room():04X} xy={r.xy()})")

    _warp_step(6800, 3916, 0x009B)
    r.path(((5784, 5020), (5728, 5020)), max_f=140, tol=2)
    _warp_step(5728, 4996, 0x007D)
    r.path(((6752, 4032), (6704, 4032)), max_f=140, tol=2)
    _warp_step(6704, 4020, 0x009B)
    # Walk east along south wall y=5056 to (6045, 5056) -> warp cage -> 0x007D -> 0x009B east door!
    for _ in range(280):
        lx, ly = r.xy()
        if lx >= 6042:
            break
        r.step("D+R" if ly < 5056 else "R")
    r.path(((6008, 5056), (6008, 4964), (6048, 4964)), max_f=160, tol=2)
    _warp_step(6048, 4936, 0x007D)
    _warp_step(7072, 3896, 0x009B)
    r.path(((6080, 4932), (6080, 4984)), max_f=140, tol=2)
    if not r.wait_room(0x009C, "R", max_f=300, align_y=4984):
        raise TimeoutError(f"0x009B BR: failed to enter 0x009C (rm=0x{r.room():04X} xy={r.xy()})")
    return "firesnake_key2_warps_to_9c"


def _leg_05_9c_8c_br_to_1c(r: _Runner) -> str:
    """0x009C Invisible Maze + Skull Pots -> 0x008C BR Bomb Floor -> Drop to 0x001C."""
    r.astar_walk(6352, 4724, max_f=1200, tol=3)
    r.walk_direct(6352, 4724, max_f=80, tol=1)
    r.lift_pot("R")
    r.walk_direct(6352, 4740, max_f=80, tol=1)
    r.lift_pot("R")
    r.astar_walk(6520, 4664, max_f=1500, tol=4)
    if not r.wait_room(0x008C, "U", max_f=300, align_x=6520):
        raise TimeoutError(f"0x009C: failed to enter 0x008C BR (rm=0x{r.room():04X} xy={r.xy()})")
    r.path(((6520, 4488), (6560, 4488), (6560, 4494)), max_f=160, tol=2)
    r.lift_pot("D")
    r.equip(ITEM_BOMBS)
    r.path(((6560, 4532), (6572, 4532)), max_f=120, tol=2)
    r.step("Y", 2); r.step("-", 6)
    r.path(((6560, 4532), (6560, 4488), (6520, 4488)), max_f=160, tol=2)
    r.step("-", 130)
    r.path(((6560, 4488), (6560, 4532), (6572, 4532)), max_f=200, tol=2)
    for _ in range(260):
        if r.room() == 0x001C and int(r.wram()[0x11]) == 0 and int(r.wram()[0x5D]) == 0:
            return "9c_8cbr_drop_to_1c"
        r.step("-")
    raise TimeoutError(f"0x008C BR: failed to drop into 0x001C (rm=0x{r.room():04X} xy={r.xy()})")


def _leg_06_1c_armos2_bigkey_redmail_0c(r: _Runner) -> str:
    """0x001C Armos Knights 2 + Big Key + +10 Arrows -> 0x008C BL Red Mail -> 0x000C -> 0x006B."""
    r.step("-", 50)
    boss_s = fight_armos_knights_2(r)
    # Enter TR north door (x=6520 on ice floor) -> Big Key Chest + +10 Arrows Chest
    r.walk_direct(6520, 840, max_f=240, tol=2)
    r.cross_quad("U", 6520, 720, max_f=240)
    r.open_chest(6520, 616)
    if (_u16(r.wram(), 0xF366) & GT_BIG_KEY_MASK) == 0:
        raise TimeoutError(f"0x001C TR: failed to collect GT Big Key (bk=0x{_u16(r.wram(), 0xF366):04X})")
    r.open_chest(6496, 588)
    # Exit south -> west door y=888 -> BL stairs (6200, 816) -> 0x008C BL (Red Mail Big Chest!)
    r.walk_direct(6520, 720, max_f=160, tol=4)
    r.cross_quad("D", 6520, 810)
    r.walk_direct(6416, 888, max_f=220, tol=4)
    r.cross_quad("L", 888, 6340)
    r.walk_direct(6200, 816, max_f=220, tol=3)
    if not r.wait_room(0x008C, "U", max_f=360, align_x=6200):
        raise TimeoutError(f"0x001C BL: failed to climb stairs to 0x008C BL (rm=0x{r.room():04X})")
    # Push right block r40 c10 right 42f -> open Red Mail Big Chest ($F35B == 2)!
    r.walk_direct(6216, 4416, max_f=160, tol=2)
    r.step("R", 42)
    r.path(((6288, 4416), (6288, 4492)), max_f=180, tol=2)
    r.open_chest(6264, 4492)
    if int(r.wram()[0xF35B]) < 2:
        raise TimeoutError(f"0x008C BL: failed to obtain Red Mail (mail={int(r.wram()[0xF35B])})")
    r.path(((6288, 4492), (6288, 4416), (6264, 4402)), max_f=180, tol=2)
    r.cross_quad("U", 6264, 4300, max_f=220)
    r.walk_direct(6264, 4168, max_f=180, tol=3)
    if not r.wait_room(0x000C, "U", max_f=360, align_x=6264):
        raise TimeoutError(f"0x008C TL: failed to return to 0x000C (rm=0x{r.room():04X})")
    r.path(((6264, 320), (6392, 320), (6392, 160)), max_f=200, tol=3)
    if not r.wait_room(0x006B, "U", max_f=420, align_x=6392):
        raise TimeoutError(f"0x000C: failed to unlock Big Key door to 0x006B (rm=0x{r.room():04X})")
    return f"{boss_s}_bk_redmail_to_6b"


# ---------------------------------------------------------------------------
# Upper Ganon's Tower (Legs 07..13: 0x006B -> Agahnim 2 -> OW 0x5B)
# ---------------------------------------------------------------------------


def _leg_07_6b_mimics_to_5b(r: _Runner) -> str:
    """0x006B TL Peg/Pot Switch + BL/BR Red Mimics + TR -> 0x005B."""
    def _lift(d: str) -> None:
        r.step(d, 12); r.step("A", 4); r.step("-", 24); r.step("A", 4); r.step("-", 12)

    r.equip(ITEM_HOOKSHOT)
    r.walk_direct(5880, 3126, max_f=40, tol=1); r.step("L", 2); r.step("Y", 3); r.step("-", 30)
    r.walk_direct(5880, 3132, max_f=40, tol=1); r.step("L", 2); r.step("Y", 3); r.step("-", 30)
    r.walk_direct(5824, 3144, max_f=80, tol=1); _lift("L")
    r.walk_direct(5808, 3144, max_f=80, tol=0)
    if int(r.wram()[0xC172]) != 0:
        r.step("U", 2); r.step("B", 2); r.step("-", 24)
    r.walk_direct(5760, 3144, max_f=140, tol=1); _lift("L")
    r.walk_direct(5744, 3144, max_f=80, tol=0)
    if int(r.wram()[0xC172]) != 0:
        r.step("U", 2); r.step("B", 2); r.step("-", 24)
    r.walk_direct(5744, 3180, max_f=140, tol=1); _lift("D")
    r.path(((5744, 3192), (5680, 3192), (5680, 3172)), max_f=160, tol=1)
    _lift("U")
    r.walk_direct(5680, 3158, max_f=60, tol=2)
    r.path(((5680, 3192), (5744, 3192)), max_f=160, tol=1)
    r.equip(ITEM_BOW)
    for _ in range(4):
        if int(r.wram()[0xC172]) == 1:
            break
        r.walk_direct(5744, 3192, max_f=40, tol=0)
        r.step("U", 2); r.step("Y", 3); r.step("-", 28)
    r.walk_direct(5744, 3232, max_f=140, tol=1); _lift("D")
    r.path(((5744, 3240), (5754, 3264)), max_f=140, tol=1)
    r.cross_quad("D", 5754, 3350, max_f=240)

    def _clear_mimics(x0: int, x1: int, y0: int, y1: int, bx0: int, bx1: int, by0: int, by1: int) -> None:
        cd = 0
        for _ in range(900):
            w = r.wram()
            if int(w[0x10]) == 0x12 or int(w[0xF36D]) <= 0:
                raise TimeoutError("0x006B: died to Red Mimics")
            ms = [
                s for s in active_sprites(r.env)
                if int(s.sprite_type) == 0x84 and int(w[0x0DD0 + s.slot]) == 9
                and 0 < int(s.hp) < 200 and x0 <= int(s.x) < x1 and y0 <= int(s.y) < y1
            ]
            if not ms:
                return
            if cd > 0:
                cd -= 1
                r.step("-")
                continue
            lx, ly = r.xy()
            # Keep clear of nearby Mimics & Spike rollers (0x8A)
            haz = [
                s for s in active_sprites(r.env)
                if int(s.sprite_type) in (0x84, 0x8A, 0x61) and x0 <= int(s.x) < x1 and y0 <= int(s.y) < y1
                and abs(int(s.x) - lx) < 34 and abs(int(s.y) - ly) < 34
            ]
            if haz:
                hx = sum(lx - int(s.x) for s in haz)
                hy = sum(ly - int(s.y) for s in haz)
                if lx <= bx0 + 4 and hx < 0: hx = 0
                if lx >= bx1 - 4 and hx > 0: hx = 0
                if ly <= by0 + 4 and hy < 0: hy = 0
                if ly >= by1 - 4 and hy > 0: hy = 0
                r.step(_steer_xy(hx, hy, dead=1))
                continue
            shot = False
            for m in ms:
                dx, dy = int(m.x) - lx, int(m.y) - ly
                if abs(dx) <= 6 and 20 <= abs(dy) <= 170:
                    r.step("D" if dy > 0 else "U", 2); r.step("Y", 3); cd = 24; shot = True; break
                if abs(dy - 2) <= 6 and 20 <= abs(dx) <= 170:
                    r.step("R" if dx > 0 else "L", 2); r.step("Y", 3); cd = 24; shot = True; break
            if not shot:
                m = ms[0]
                dx, dy = int(m.x) - lx, int(m.y) - ly
                if abs(dx) < abs(dy):
                    tx = max(bx0, min(bx1, int(m.x)))
                    r.step(_steer_xy(tx - lx, 0, dead=2))
                else:
                    ty = max(by0, min(by1, int(m.y) - 2))
                    r.step(_steer_xy(0, ty - ly, dead=2))
        raise TimeoutError(f"0x006B: timed out clearing mimics in [{x0}..{x1}]")

    # BL Mimics: shoot M1 from east lane, M2 from alcove (dodging 0x8A) -> enter BR
    r.path(((5752, 3408), (5816, 3408)), max_f=140, tol=2)
    def _wait_spike(y0: int, y1: int, lo: int, hi: int, moving_right: bool) -> None:
        prev_x: int | None = None
        for _ in range(180):
            sp = [int(s.x) for s in active_sprites(r.env) if int(s.sprite_type) == 0x8A and y0 <= int(s.y) < y1]
            if not sp:
                return
            if prev_x is not None and lo <= sp[0] <= hi and ((sp[0] > prev_x) if moving_right else (sp[0] < prev_x)):
                return
            prev_x = sp[0]
            r.step("-")

    for _ in range(4):
        w = r.wram()
        ms = [s for s in active_sprites(r.env) if int(s.sprite_type) == 0x84 and int(w[0x0DD0 + s.slot]) == 9 and int(s.x) < 5888 and 3430 <= int(s.y) < 3480 and int(s.hp) > 0]
        if not ms:
            break
        _wait_spike(3430, 3480, 5680, 5795, False)
        r.walk_direct(5816, max(3448, min(3464, int(ms[0].y) - 2)), max_f=50, tol=1)
        r.step("L", 2); r.step("Y", 3); r.step("-", 18)
        r.walk_direct(5816, 3408, max_f=70, tol=2)
    r.walk_direct(5816, 3408, max_f=70, tol=2)
    _wait_spike(3430, 3480, 5765, 5810, False)
    r.path(((5816, 3452), (5736, 3452), (5736, 3480)), max_f=180, tol=2)
    for _ in range(4):
        w = r.wram()
        ms = [s for s in active_sprites(r.env) if int(s.sprite_type) == 0x84 and int(w[0x0DD0 + s.slot]) == 9 and int(s.x) < 5888 and 3480 <= int(s.y) < 3584 and int(s.hp) > 0]
        if not ms:
            break
        _wait_spike(3480, 3584, 5742, 5770, True)
        r.walk_direct(5736, max(3496, min(3512, int(ms[0].y) - 2)), max_f=50, tol=1)
        r.step("R" if int(ms[0].x) > r.xy()[0] else "L", 2); r.step("Y", 3); r.step("-", 12)
        r.walk_direct(5736, 3480, max_f=60, tol=2)
        r.step("-", 14)
    r.step("-", 25)
    _wait_spike(3430, 3480, 5742, 5770, True)
    r.path(((5736, 3452), (5824, 3452)), max_f=140, tol=2)
    r.cross_quad("R", 3452, 5910, max_f=220)
    # BR Mimics -> enter TR -> exit NORTH to 0x005B
    r.walk_direct(5960, 3464, max_f=120, tol=3)
    _clear_mimics(5888, 6144, 3328, 3584, 5936, 6080, 3440, 3512)
    r.step("-", 25)
    r.astar_walk(6008, 3380, max_f=240, tol=2)
    r.cross_quad("U", 6008, 3290, max_f=220)
    r.walk_direct(6008, 3140, max_f=180, tol=3)
    if not r.wait_room(0x005B, "U", max_f=300, align_x=6008):
        raise TimeoutError(f"0x006B TR: failed to enter 0x005B (rm=0x{r.room():04X})")
    return "6b_mimics_to_5b"


def _leg_08_5b_5c_to_5d(r: _Runner) -> str:
    """0x005B Under-Roof Somaria Switch -> 0x005C Ice Bridge + Stairs -> 0x005D (4F)."""
    def _lift(d: str) -> None:
        r.step(d, 12); r.step("A", 4); r.step("-", 24); r.step("A", 4); r.step("-", 12)

    r.equip(ITEM_SOMARIA)
    r.path(((6008, 2944), (5952, 2944)), max_f=160, tol=2)
    r.step("-", 10)
    r.walk_direct(5952, 2644, max_f=260, tol=2)
    for _ in range(120):
        ms = [s for s in active_sprites(r.env) if int(s.sprite_type) == 0x83 and int(s.hp) > 0]
        if not ms:
            break
        lx, ly = r.xy()
        dx, dy = int(ms[0].x) - lx, int(ms[0].y) - ly
        if abs(dx) < 28 and abs(dy) < 28:
            d = "R" if abs(dx) >= abs(dy) and dx > 0 else ("L" if abs(dx) >= abs(dy) else ("D" if dy > 0 else "U"))
            r.step(d, 1); r.step("B", 2); r.step("-", 12)
        else:
            r.step("R" if dx > 4 else ("L" if dx < -4 else ("D" if dy > 4 else "U")))
    r.walk_direct(5976, 2644, max_f=80, tol=1)
    _lift("R"); r.walk_direct(5992, 2644, max_f=60, tol=1)
    _lift("R")
    r.walk_direct(5982, 2636, max_f=60, tol=0)
    r.step("R", 2); r.step("Y", 3); r.step("-", 18)
    for _ in range(44):
        if int(read_room_tiles(r.env.get_ram(), 0)[16, 59]) != 0xF1:
            break
        r.step("R")
    r.walk_direct(5952, 2636, max_f=120, tol=2)
    r.walk_direct(5952, 2928, max_f=280, tol=2)
    r.walk_direct(6008, 2928, max_f=140, tol=2)
    for _ in range(160):
        lx, ly = r.xy()
        if ly > 2995 and int(r.wram()[0x00EE]) == 0:
            break
        a = np.zeros(12, dtype=np.int8); a[5] = 1
        if lx < 6007: a[7] = 1
        elif lx > 6009: a[6] = 1
        r.step(a)
    r.path(((6072, 3008), (6072, 2680)), max_f=260, tol=3)
    if not r.wait_room(0x005C, "R", max_f=300, align_y=2680):
        raise TimeoutError(f"0x005B: failed to enter 0x005C (rm=0x{r.room():04X})")
    # Cross 0x005C cannon bridge -> climb stairs (6520, 2616) -> 0x005D (4F)
    r.walk_direct(6520, 2688, max_f=420, tol=4)
    r.walk_direct(6520, 2616, max_f=200, tol=3)
    if not r.wait_room(0x005D, "U", max_f=420, align_x=6520):
        raise TimeoutError(f"0x005C: failed to climb stairs to 0x005D (rm=0x{r.room():04X})")
    return "5b_somaria_5c_bridge_to_5d"


def _leg_09_5d_6d_to_6c(r: _Runner) -> str:
    """0x005D 3-Quad Gauntlet (Sword, 0 MP!) -> 0x006D 2-Quad Gauntlet -> 0x006C."""
    foe_types = (0xA5, 0xA6, 0xA7, 0x13, 0x43, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4A, 0x4B, 0x4C, 0x4D, 0x4E, 0x8F, 0x9B)
    haz_types = (0x61, 0x62, 0x5B, 0x9F)

    def _safe_clear(x0: int, x1: int, y0: int, y1: int, dodge_r: int = 48, max_f: int = 900) -> bool:
        for _ in range(max_f):
            w = r.wram()
            if int(w[0x10]) == 0x12 or int(w[0xF36D]) <= 0:
                return False
            all_s = [s for s in active_sprites(r.env) if x0 <= int(s.x) < x1 and y0 <= int(s.y) < y1]
            foes = [s for s in all_s if int(s.sprite_type) in foe_types and int(w[0x0DD0 + s.slot]) == 9 and 0 < int(s.hp) < 200]
            if not foes:
                return True
            lx, ly = r.xy()
            b61 = [(int(s.x), int(s.y)) for s in all_s if int(s.sprite_type) in haz_types]
            t = min(foes, key=lambda s: abs(int(s.x) - lx) + abs(int(s.y) - ly))
            dx, dy = int(t.x) - lx, int(t.y) - ly
            if all(((bx - lx) ** 2 + (by - ly) ** 2) ** 0.5 >= dodge_r - 12 for bx, by in b61) and max(abs(dx), abs(dy)) <= 34:
                r.step(_dir_chord(dx, dy), 1); r.step("B", 2); r.step("-", 5)
                continue
            best_a, best_sc = "-", -1e9
            for name, mdx, mdy in (("-", 0, 0), ("U", 0, -1), ("D", 0, 1), ("L", -1, 0), ("R", 1, 0), ("U+L", -1, -1), ("U+R", 1, -1), ("D+L", -1, 1), ("D+R", 1, 1)):
                nx, ny = lx + mdx * 8, ly + mdy * 8
                if not (x0 + 36 <= nx <= x1 - 36 and y0 + 48 <= ny <= y1 - 36):
                    continue
                sc = -0.35 * (abs(int(t.x) - nx) + abs(int(t.y) - ny))
                for bx, by in b61:
                    d = ((bx - nx) ** 2 + (by - ny) ** 2) ** 0.5
                    if d < dodge_r:
                        sc -= (dodge_r - d) * 40.0
                if sc > best_sc:
                    best_sc, best_a = sc, name
            r.step(best_a)
        return False

    def _walk_safe(tx: int, ty: int, x0: int, x1: int, y0: int, y1: int, max_f: int = 180) -> None:
        for _ in range(max_f):
            lx, ly = r.xy()
            if abs(lx - tx) <= 3 and abs(ly - ty) <= 3:
                return
            b61 = [(int(s.x), int(s.y)) for s in active_sprites(r.env) if int(s.sprite_type) in haz_types and x0 <= int(s.x) < x1 and y0 <= int(s.y) < y1]
            best_a, best_sc = "-", -1e9
            for name, mdx, mdy in (("-", 0, 0), ("U", 0, -1), ("D", 0, 1), ("L", -1, 0), ("R", 1, 0), ("U+L", -1, -1), ("U+R", 1, -1), ("D+L", -1, 1), ("D+R", 1, 1)):
                nx, ny = lx + mdx * 8, ly + mdy * 8
                sc = -(abs(tx - nx) + abs(ty - ny))
                for bx, by in b61:
                    d = ((bx - nx) ** 2 + (by - ny) ** 2) ** 0.5
                    if d < 42:
                        sc -= (42 - d) * 40.0
                if sc > best_sc:
                    best_sc, best_a = sc, name
            r.step(best_a)

    def _pick_quad(label: str, x0: int, x1: int, y0: int, y1: int, post_fn: Callable[[], bool]) -> None:
        s0, n0, hp0 = r.env.em.get_state(), len(r.actions), int(r.wram()[0xF36D])
        best_hp, best_st, best_tail = -1, None, None
        for wf, dr in ((0, 46), (12, 44), (24, 50), (36, 46), (48, 42), (60, 52), (16, 44), (40, 48)):
            r.env.em.set_state(s0)
            del r.actions[n0:]
            r.step("-", wf)
            if _safe_clear(x0, x1, y0, y1, dodge_r=dr) and post_fn():
                hp = int(r.wram()[0xF36D])
                if hp > best_hp:
                    best_hp, best_st, best_tail = hp, r.env.em.get_state(), list(r.actions[n0:])
                    if hp >= hp0 - 1:
                        break
        if best_st is None or best_tail is None:
            raise TimeoutError(f"Leg 09 {label}: failed to clear gauntlet quadrant")
        r.env.em.set_state(best_st)
        del r.actions[n0:]
        r.actions.extend(best_tail)

    r.walk_direct(7032, 2652, max_f=140, tol=3)
    if not _safe_clear(6912, 7168, 2560, 2816):
        raise TimeoutError("0x005D TR: failed to clear")
    r.step("-", 25)
    r.path(((6952, 2622), (6952, 2680)), max_f=180, tol=3)
    r.cross_quad("L", 2680, 6870)
    _pick_quad("5D_TL", 6656, 6912, 2560, 2816, lambda: (_walk_safe(6776, 2768, 6656, 6912, 2560, 2816), r.cross_quad("D", 6776, 2860), r.xy()[1] >= 2830)[2])
    _pick_quad("5D_BL", 6656, 6912, 2816, 3072, lambda: (_walk_safe(6776, 3024, 6656, 6912, 2816, 3072), r.wait_room(0x006D, "D", max_f=300, align_x=6776))[1])
    _pick_quad("6D_TL", 6656, 6912, 3072, 3328, lambda: (_walk_safe(6776, 3264, 6656, 6912, 3072, 3328), r.cross_quad("D", 6776, 3350), r.xy()[1] >= 3340)[2])
    _pick_quad("6D_BL", 6656, 6912, 3328, 3584, lambda: (_walk_safe(6720, 3448, 6656, 6912, 3328, 3584), r.wait_room(0x006C, "L", max_f=300, align_y=3448))[1])
    return "5d_6d_sword_clear_to_6c"


def _leg_10_6c_lanmolas2_to_a5(r: _Runner) -> str:
    """0x006C Lanmolas 2 + Stairs -> 0x00A5 (GT 5F)."""
    r.walk_direct(6432, 3448, max_f=180, tol=3)
    r.cross_quad("L", 3448, 6360)
    boss_s = fight_lanmolas_2(r)
    r.walk_direct(6264, 3380, max_f=160, tol=3)
    r.cross_quad("U", 6264, 3290)
    # Grab heart (+8 HP), +5 arrows, and full magic pots in 0x006C TL!
    for px, py, d in ((6240, 3160, "L"), (6288, 3160, "R"), (6288, 3224, "R")):
        r.walk_direct(px, py, max_f=120, tol=2)
        r.step(d, 12); r.step("A", 4); r.step("-", 24); r.step("A", 4); r.step("-", 12)
        r.walk_direct(px + (-16 if d == "L" else 16), py, max_f=60, tol=2)
    r.walk_direct(6264, 3128, max_f=180, tol=3)
    if not r.wait_room(0x00A5, "U", max_f=420, align_x=6264):
        raise TimeoutError(f"0x006C TL: failed to climb stairs to 0x00A5 (rm=0x{r.room():04X})")
    return f"{boss_s}_to_a5"


def _leg_11_a5_95_96_to_3d(r: _Runner) -> str:
    """0x00A5 Wizzrobes -> 0x0095 Knight Bridge -> 0x0096 4-Torch Firebar -> 0x003D BR (6F)."""
    def _kill_wizzrobes(slots: set[int], stand_pts: list[tuple[int, int]], bounds: tuple[int, int, int, int], max_f: int = 1600) -> bool:
        x0, x1, y0, y1 = bounds
        slash_cd = 0
        for _ in range(max_f):
            w = r.wram()
            if int(w[0x10]) == 0x12 or r.hp() <= 0:
                return False
            sprs = [s for s in active_sprites(r.env) if int(w[0x0DD0 + s.slot]) == 9]
            wiz = [s for s in sprs if s.slot in slots and int(s.sprite_type) == 0x9B and 0 < int(s.hp) < 200]
            if not wiz:
                return True
            if slash_cd > 0:
                slash_cd -= 1
            lx, ly = r.xy()
            # Collect any dropped hearts (0xD8) when safe
            hearts = [s for s in sprs if int(s.sprite_type) == 0xD8 and x0 <= int(s.x) <= x1 and y0 <= int(s.y) <= y1]
            solids_h = [(int(s.x), int(s.y)) for s in sprs if int(s.sprite_type) == 0x8A]
            beams = [(int(s.x), int(s.y)) for s in sprs if int(s.sprite_type) == 0x9B and s.slot not in slots]
            near_h = [h for h in solids_h if ((h[0] - lx) ** 2 + (h[1] - ly) ** 2) ** 0.5 < 42]
            if near_h:
                best_a, best_sc = "-", -1e9
                for name, mdx, mdy in (("-", 0, 0), ("U", 0, -1), ("D", 0, 1), ("L", -1, 0), ("R", 1, 0), ("U+L", -1, -1), ("U+R", 1, -1), ("D+L", -1, 1), ("D+R", 1, 1)):
                    nx, ny = lx + mdx * 8, ly + mdy * 8
                    if not (x0 <= nx <= x1 and y0 <= ny <= y1):
                        continue
                    sc = min(((nx - hx) ** 2 + (ny - hy) ** 2) ** 0.5 for hx, hy in solids_h) * 20.0
                    for bx, by in beams:
                        d = ((nx - bx) ** 2 + (ny - by) ** 2) ** 0.5
                        if d < 32:
                            sc -= (32 - d) * 30.0
                    if sc > best_sc:
                        best_sc, best_a = sc, name
                r.step(best_a, 2)
                continue
            solid = [s for s in wiz if int(w[0x0D80 + s.slot]) == 2]
            t = min(solid or wiz, key=lambda s: abs(int(s.x) - lx) + abs(int(s.y) - ly))
            sx, sy = min(stand_pts, key=lambda p: abs(p[0] - int(t.x)) + abs(p[1] - int(t.y)))
            dx, dy = int(t.x) - lx, int(t.y) - ly
            if int(w[0x0D80 + t.slot]) == 2 and max(abs(dx), abs(dy)) <= 28 and slash_cd == 0:
                r.step(_dir_chord(dx, dy), 1); r.step("B", 2); slash_cd = 10
                continue
            near_b = [b for b in beams if ((b[0] - lx) ** 2 + (b[1] - ly) ** 2) ** 0.5 < 34]
            if near_b:
                bx, by = min(near_b, key=lambda b: (b[0] - lx) ** 2 + (b[1] - ly) ** 2)
                r.step(_dir_chord(bx - lx, by - ly), 2)
                continue
            if hearts and r.hp() < int(w[0xF36C]):
                r.astar_walk(int(hearts[0].x), int(hearts[0].y), max_f=12, tol=3)
                continue
            if abs(sx - lx) <= 3 and abs(sy - ly) <= 3:
                r.step(_dir_chord(dx, dy), 1)
            else:
                r.astar_walk(sx, sy, max_f=12, tol=3)
        return False

    # 0x00A5 TL Wizzrobes -> BL -> BR -> TR
    if not _kill_wizzrobes({2, 3, 7}, [(2640, 5232), (2688, 5280), (2736, 5252)], (2616, 2744, 5200, 5312)):
        raise TimeoutError(f"0x00A5 TL: failed to clear Wizzrobes (hp={r.hp()})")
    r.step("-", 25)
    r.astar_walk(2680, 5296, max_f=160, tol=2)
    r.walk_direct(2680, 5328, max_f=120, tol=2)
    r.cross_quad("D", 2680, 5410)
    r.path(((2680, 5444), (2620, 5444), (2620, 5500)), max_f=240, tol=3)
    for f in range(360):
        lx, ly = r.xy()
        if lx >= 2932:
            break
        w = r.wram()
        foes = [s for s in active_sprites(r.env) if int(s.sprite_type) in (0x41, 0x43) and int(w[0x0DD0 + s.slot]) == 9 and abs(int(s.x) - lx) < 28 and abs(int(s.y) - ly) < 28]
        if foes and f % 8 == 0:
            r.step(_dir_chord(int(foes[0].x) - lx, int(foes[0].y) - ly), 1); r.step("B", 2)
            continue
        r.step("R" if abs(ly - 5500) <= 3 else ("U" if ly > 5500 else "D"))
    r.walk_direct(2936, 5420, max_f=180, tol=3)
    r.cross_quad("U", 2936, 5330)
    # 0x00A5 TR Wizzrobes + Spike Block (0x8A) dodge -> 0x0095 (phase-searched for max HP)
    s0, n0 = r.env.em.get_state(), len(r.actions)
    best_hp, best_st, best_tail = -1, None, None
    for wf in (0, 15, 30, 45, 60):
        r.env.em.set_state(s0)
        del r.actions[n0:]
        if wf:
            r.step("-", wf)
        if not _kill_wizzrobes({0, 1, 5, 6}, [(2896, 5286), (2976, 5286), (2912, 5222), (2960, 5222)], (2860, 3010, 5180, 5320)):
            continue
        r.step("-", 25)
        for _ in range(260):
            lx, ly = r.xy()
            if abs(lx - 2936) <= 4 and abs(ly - 5176) <= 4:
                break
            w = r.wram()
            sp = [(int(s.x), int(s.y)) for s in active_sprites(r.env) if int(s.sprite_type) == 0x8A and int(w[0x0DD0 + s.slot]) == 9]
            if sp and ((sp[0][0] - lx) ** 2 + (sp[0][1] - ly) ** 2) ** 0.5 < 36:
                gx = max(2860, min(3010, lx + (36 if lx >= sp[0][0] else -36)))
                gy = max(5176, min(5312, ly + (36 if ly >= sp[0][1] else -36)))
                r.step(_steer_xy(gx - lx, gy - ly, dead=2))
            else:
                r.step(_steer_xy(2936 - lx, 5176 - ly, dead=2))
        if r.wait_room(0x0095, "U", max_f=240, align_x=2936) and r.hp() > best_hp:
            best_hp, best_st, best_tail = r.hp(), r.env.em.get_state(), list(r.actions[n0:])
            if best_hp >= 22:
                break
    if best_st is None or best_tail is None:
        raise TimeoutError(f"0x00A5: failed to enter 0x0095 (rm=0x{r.room():04X} hp={r.hp()})")
    r.env.em.set_state(best_st)
    del r.actions[n0:]
    r.actions.extend(best_tail)

    # 0x0095 Knight Bridge
    for f in range(480):
        lx, ly = r.xy()
        if ly <= 4684:
            break
        foes = [s for s in active_sprites(r.env) if int(s.sprite_type) == 0x43 and int(s.hp) > 0 and abs(int(s.y) - ly) < 32 and abs(int(s.x) - lx) < 28]
        if foes and f % 10 == 0:
            r.step("U+B", 3)
            continue
        a = np.zeros(12, dtype=np.int8); a[4] = 1
        if lx < 2934: a[7] = 1
        elif lx > 2938: a[6] = 1
        r.step(a)
    r.path(((3016, 4684), (3016, 4728)), max_f=140, tol=3)
    if not r.wait_room(0x0096, "R", max_f=300, align_y=4728):
        raise TimeoutError(f"0x0095: failed to enter 0x0096 (rm=0x{r.room():04X})")

    # 0x0096 4-Torch Firebar Room (Clockwise Firebar $0E80: 0=N -> 64=E -> 128=S -> 192=W)
    def _wait_fb(lo: int, hi: int, max_f: int = 320) -> None:
        for _ in range(max_f):
            w = r.wram()
            ang = -1
            for i in range(16):
                if w[0x0DD0 + i] and w[0x0E20 + i] == 0x7E:
                    ang = int(w[0x0E80 + i])
                    break
            if ang != -1 and ((lo <= ang <= hi) if lo <= hi else (ang >= lo or ang <= hi)):
                return
            r.step("-")

    # Lap 1: Hammer 3 skull blocks (0x72, 0x73, 0x74)
    r.equip(ITEM_HAMMER)
    r.walk_direct(3116, 4748, max_f=160, tol=2)
    _wait_fb(242, 252)
    r.path(((3140, 4776), (3184, 4776), (3184, 4762), (3200, 4762), (3200, 4700)), max_f=160, tol=2)
    r.step("U", 2); r.step("Y", 4); r.step("-", 18)
    r.path(((3200, 4762), (3214, 4762), (3214, 4776), (3240, 4776)), max_f=140, tol=2)
    r.step("R", 2); r.step("Y", 4); r.step("-", 18)
    r.path(((3214, 4776), (3214, 4792), (3200, 4792), (3200, 4860)), max_f=140, tol=2)
    r.step("D", 2); r.step("Y", 4); r.step("-", 18)
    r.path(((3200, 4792), (3184, 4792), (3184, 4776), (3140, 4776), (3140, 4748)), max_f=180, tol=2)

    # Lap 2: Light W with Lamp (4 MP, saves 12 MP!) + N, E, S with Fire Rod (48 MP) -> sprint to r48 c27!
    r.equip(ITEM_LAMP)
    r.walk_direct(3120, 4748, max_f=100, tol=2)
    _wait_fb(210, 222)
    r.step("D", 2); r.step("Y", 2); r.step("-", 4)
    r.equip(ITEM_FIRE_ROD)
    r.path(((3140, 4748), (3140, 4776), (3184, 4776), (3184, 4762), (3200, 4762)), max_f=140, tol=2)
    r.step("U", 2); r.step("Y", 2); r.step("-", 4)
    r.path(((3200, 4764), (3214, 4764), (3214, 4776)), max_f=80, tol=2)
    r.step("R", 2); r.step("Y", 2); r.step("-", 4)
    r.path(((3214, 4776), (3214, 4792), (3200, 4792)), max_f=80, tol=2)
    r.step("D", 2); r.step("Y", 2); r.step("-", 4)
    # Sprint straight to opened timed door r48 c27 -> BR -> UP stairs to 0x003D (GT 6F)
    r.path(((3184, 4792), (3184, 4776), (3140, 4776), (3112, 4848), (3112, 4966), (3264, 4966), (3272, 4984)), max_f=220, tol=3)
    r.cross_quad("R", 4984, 3330)
    r.path(((3384, 4984), (3384, 5036), (3448, 5036)), max_f=180, tol=2)
    if not r.wait_room(0x003D, "U", max_f=420, align_x=3448):
        raise TimeoutError(f"0x0096 BR: failed to climb stairs to 0x003D (rm=0x{r.room():04X} xy={r.xy()})")
    return "a5_95_96_firebar_to_3d"


def _leg_12_3d_6f_torches_key3_to_4d(r: _Runner) -> str:
    """0x003D BR Torches -> TR Mini-Helmasaur Key -> TL Conveyor Bomb -> BL Key #3 Pot -> 0x004D."""
    # BR: Fast zero-pause CW ring -> Lamp SE+SW -> Fire Rod NW+NE -> TR
    r.equip(ITEM_LAMP)
    r.walk_direct(7032, 1912, max_f=80, tol=0)
    r.walk_direct(7088, 1912, max_f=120, tol=0)
    r.walk_direct(7088, 1960, max_f=120, tol=0)
    r.step("D", 2); r.step("Y", 2); r.step("-", 6)
    r.walk_direct(6976, 1960, max_f=160, tol=0)
    r.step("D", 2); r.step("Y", 2); r.step("-", 6)
    r.walk_direct(6976, 1868, max_f=160, tol=0)
    r.walk_direct(7032, 1868, max_f=120, tol=0)
    r.equip(ITEM_FIRE_ROD)
    r.step("L", 2); r.step("Y", 2); r.step("-", 18)
    r.step("R", 2); r.step("Y", 2); r.step("-", 18)
    r.cross_quad("U", 7032, 1740)
    # TR: Hammer both Mini-Helmasaurs -> grab dropped Key (0xE4) -> safe y=1670 band -> unlock west 0xF1 at y=1656!
    r.equip(ITEM_HAMMER)
    for f in range(260):
        w = r.wram()
        if int(w[0x10]) == 0x12 or r.hp() <= 0:
            raise TimeoutError("0x003D TR: died fighting Mini-Helmasaurs")
        foes = [s for s in active_sprites(r.env) if int(s.sprite_type) == 0x13 and int(w[0x0DD0 + s.slot]) == 9 and 0 < int(s.hp) < 200]
        if not foes:
            break
        if f % 14 == 0:
            r.step("U", 1); r.step("Y", 2); r.step("-", 11)
        else:
            r.step("-")
    for _ in range(90):
        w = r.wram()
        if any(int(s.sprite_type) == 0xE4 and int(w[0x0DD0 + s.slot]) == 9 for s in active_sprites(r.env)):
            break
        r.step("-")
    r.step("-", 10)
    w = r.wram()
    keys = [s for s in active_sprites(r.env) if int(s.sprite_type) == 0xE4 and int(w[0x0DD0 + s.slot]) == 9]
    if keys:
        r.walk_direct(int(keys[0].x), int(keys[0].y) - 4, max_f=100, tol=2)
    if int(r.wram()[0xF36F]) < 1:
        raise TimeoutError(f"0x003D TR: failed to collect Mini-Helmasaur Small Key (hp={r.hp()} xy={r.xy()})")
    r.path(((7032, 1670), (6964, 1670)), max_f=140, tol=2)
    # Mirror-Shield face RIGHT briefly to absorb Medusa fireball before unlocking 0xF1!
    r.step("R", 2); r.step("-", 35)
    r.walk_direct(6952, 1656, max_f=80, tol=1)
    for _ in range(240):
        lx, ly = r.xy()
        if lx <= 6860 and int(r.wram()[0x11]) == 0:
            break
        if int(r.wram()[0x11]) != 0:
            r.step("-")
        else:
            r.step(("U" if ly > 1656 else "D") if abs(ly - 1656) > 2 else "L")
    # TL: Conveyor-assisted bomb throw from (6824, 1700) -> conveyor slides bomb west onto 0xFB -> phase-search 0x8A/0x7D!
    r.equip(ITEM_BOMBS)
    r.walk_direct(6824, 1656, max_f=80, tol=2)
    st_tl, n_tl = r.env.em.get_state(), len(r.actions)
    blown = False
    for wf in (45, 30, 60, 15, 75, 0, 90, 105, 120, 135, 150, 165, 180):
        r.env.em.set_state(st_tl)
        del r.actions[n_tl:]
        if wf:
            r.step("-", wf)
        r.step("D", 2); r.step("Y", 2); r.step("-", 8); r.step("A", 3); r.step("-", 14)
        for _ in range(90):
            lx, ly = r.xy()
            if abs(lx - 6824) <= 3 and ly >= 1698:
                break
            r.step(_steer_xy(6824 - lx, 1700 - ly, dead=2))
        r.step("D", 2); r.step("A", 3)
        r.walk_direct(6824, 1656, max_f=120, tol=2)
        r.step("-", 110)
        if r.hp() > 0 and int(r.wram()[0x10]) != 0x12 and read_room_tiles(r.env.get_ram(), 0)[27, 15] == 0x82:
            blown = True
            break
    if not blown:
        raise TimeoutError(f"0x003D TL: failed to bomb south wall 0xFB (hp={r.hp()} xy={r.xy()})")
    # Phase-search crossing through blown south doorway c15..16 (x=6776, dead=0 against conveyor) into BL!
    st_bl_x, n_bl_x = r.env.em.get_state(), len(r.actions)
    in_bl = False
    for wf2 in (90, 75, 105, 60, 120, 45, 135, 30, 150, 15, 165, 0, 180):
        r.env.em.set_state(st_bl_x)
        del r.actions[n_bl_x:]
        if wf2:
            r.step("-", wf2)
        for _ in range(180):
            lx, ly = r.xy()
            if r.hp() <= 0 or int(r.wram()[0x10]) == 0x12 or ly > 1790:
                break
            if int(r.wram()[0x11]) != 0:
                r.step("-")
            else:
                r.step(_steer_xy(6776 - lx, 1820 - ly, dead=0))
        if r.hp() > 0 and int(r.wram()[0x10]) != 0x12 and r.xy()[1] > 1790:
            r.wait_settled(180)
            in_bl = True
            break
    if not in_bl:
        raise TimeoutError(f"0x003D TL: failed to enter BL through blown wall (hp={r.hp()} xy={r.xy()})")
    # BL: Outer 0x66 is DOWN (c172==0) -> walk inside to (6736, 1924) -> flip switch -> lift Key #3 pot (5A5A) -> flip back -> 0x004D!
    st_bl, n_bl = r.env.em.get_state(), len(r.actions)
    entered_4d = False
    for wf3 in (0, 20, 40, 60, 80, 100):
        r.env.em.set_state(st_bl)
        del r.actions[n_bl:]
        if wf3:
            r.step("-", wf3)
        r.path(((6776, 1856), (6736, 1856), (6736, 1880), (6704, 1880), (6704, 1924), (6736, 1924)), max_f=220, tol=2)
        if int(r.wram()[0xC172]) == 0:
            r.step("U", 2); r.step("B", 3); r.step("-", 25)
        r.path(((6736, 1936), (6768, 1936), (6768, 1930)), max_f=160, tol=1)
        r.step("U", 4); r.step("A", 4); r.step("-", 22); r.step("A", 4); r.step("-", 10)
        if int(r.wram()[0xF36F]) < 1 or r.hp() <= 0:
            continue
        r.path(((6736, 1928), (6736, 1924)), max_f=120, tol=2)
        if int(r.wram()[0xC172]) == 1:
            r.step("U", 2); r.step("B", 3); r.step("-", 25)
        r.path(((6704, 1924), (6704, 1988), (6776, 1988)), max_f=220, tol=2)
        if r.hp() > 0 and r.wait_room(0x004D, "D", max_f=360, align_x=6776):
            entered_4d = True
            break
    if not entered_4d:
        raise TimeoutError(f"0x003D BL: failed to grab Key #3 and enter 0x004D (rm=0x{r.room():04X} hp={r.hp()} k={int(r.wram()[0xF36F])})")
    return "3d_6f_torches_key3_to_4d"


def _leg_13_4d_moldorm2_4c_1d_agahnim2(r: _Runner) -> str:
    """0x004D Moldorm 2 + Hookshot Gap + 3 Blocks -> 0x004C -> 0x001D -> 0x000D Agahnim 2 -> OW 0x5B."""
    st_m2, n_m2 = r.env.em.get_state(), len(r.actions)
    m_s = ""
    best_m2: tuple[int, bytes, list[np.ndarray], str] | None = None
    for wait0 in (0, 8, 16, 24, 36, 48, 64):
        r.env.em.set_state(st_m2)
        del r.actions[n_m2:]
        if wait0:
            r.step("-", wait0)
        try:
            r.walk_direct(6776, 2170, max_f=140, tol=2)
            r.step("D", 35)
            r.wait_settled(120)
            r.path(((6784, 2264), (6880, 2264)), max_f=160, tol=3)
            cand_s = fight_moldorm_2(r)
            hp_now = r.hp()
            if best_m2 is None or hp_now > best_m2[0]:
                best_m2 = (hp_now, bytes(r.env.em.get_state()), list(r.actions[n_m2:]), cand_s)
            if hp_now >= int(r.wram()[0xF36D]) and wait0 == 0:
                break
            if best_m2 is not None and best_m2[0] >= 2:
                break
        except Exception:
            continue
    if best_m2 is None:
        raise TimeoutError("0x004D Moldorm 2: all phase waits failed")
    r.env.em.set_state(best_m2[1])
    del r.actions[n_m2:]
    r.actions.extend(best_m2[2])
    m_s = best_m2[3]
    r.step("-", 235)
    r.equip(ITEM_HOOKSHOT)
    r.path(((6952, 2296), (6952, 2332), (6936, 2332)), max_f=160, tol=1)
    r.step("D", 3); r.step("Y", 3)
    for _ in range(90):
        r.step("-")
    r.wait_settled(120)
    # 3 Push Blocks LEFT in south corridor -> West Door into 0x004C
    r.path(((6904, 2400), (6904, 2480), (6864, 2480)), max_f=160, tol=2)
    r.step("L", 45)
    r.path(((6848, 2496), (6832, 2496)), max_f=100, tol=2)
    r.step("L", 45)
    r.path(((6816, 2480), (6800, 2480)), max_f=100, tol=2)
    r.step("L", 45)
    r.path(((6784, 2496), (6728, 2496), (6728, 2424)), max_f=160, tol=2)
    if not r.wait_room(0x004C, "L", max_f=300, align_y=2424):
        raise TimeoutError(f"0x004D: failed to enter 0x004C (rm=0x{r.room():04X} xy={r.xy()})")
    st_4c, n_4c = r.env.em.get_state(), len(r.actions)
    entered_1d = False
    for weave, lane, wf in (
        (False, 6520, 0), (False, 6520, 25), (False, 6520, 50),
        (True, 6520, 0), (True, 6520, 20), (True, 6520, 40), (True, 6488, 0), (True, 6548, 0),
    ):
        r.env.em.set_state(st_4c)
        del r.actions[n_4c:]
        if wf:
            r.step("-", wf)
        for f4c in range(900):
            w = r.wram()
            if int(w[0x10]) == 0x12 or r.hp() <= 0:
                break
            if r.room() == 0x001D and int(w[0x11]) == 0 and int(w[0x5D]) == 0:
                entered_1d = True
                break
            if int(w[0x11]) != 0:
                r.step("-")
                continue
            lx, ly = r.xy()
            if ly > 2396 and lx > 6526:
                r.step("U+L")
                continue
            tx = lane
            if weave:
                for s in active_sprites(r.env):
                    tp = int(s.sprite_type)
                    if tp in (0x13, 0x93, 0x8A) and int(w[0x0DD0 + s.slot]) == 9:
                        dx, dy = int(s.x) - lx, int(s.y) - ly
                        if -36 <= dy <= 14 and abs(dx) < 28:
                            tx = 6480 if int(s.x) >= 6520 else 6556
                            break
            if ly <= 2128:
                tx = 6520
            r.step(_steer_xy(tx - lx, 2040 - ly, dead=2))
        if entered_1d:
            break
    if not entered_1d:
        raise TimeoutError(f"0x004C: failed to reach 0x001D (rm=0x{r.room():04X} xy={r.xy()} hp={r.hp()})")
    r.step("-", 15)
    r.path(((7032, 624), (6776, 624), (6776, 568)), max_f=420, tol=2)
    if not r.wait_room(0x000D, "U", max_f=360, align_x=6776):
        raise TimeoutError(f"0x001D: failed to enter 0x000D Agahnim 2 (rm=0x{r.room():04X} xy={r.xy()})")
    a_s = fight_agahnim_2(r)
    return f"{m_s}_{a_s}"


# ---------------------------------------------------------------------------
# Spec Table, Runner, Replay Verification & CLI
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GTLegSpec:
    name: str
    fn: Callable[[_Runner], str] | None = None
    session_fn: Callable[..., tuple[str, int]] | None = None


GT_SPECS: tuple[GTLegSpec, ...] = (
    GTLegSpec("01_0c_bobs_torch_key1", _leg_01_0c_bobs_torch_key1),
    GTLegSpec("02_8b_moles_hookshot_9b", _leg_02_8b_moles_hookshot_9b),
    GTLegSpec("03_9b_somaria_key1_to_7d", _leg_03_9b_somaria_key1_to_7d),
    GTLegSpec("04_7d_firesnake_key2_warps", _leg_04_7d_firesnake_key2_warps),
    GTLegSpec("05_9c_8c_br_to_1c", _leg_05_9c_8c_br_to_1c),
    GTLegSpec("06_1c_armos2_bigkey_redmail_0c", _leg_06_1c_armos2_bigkey_redmail_0c),
    GTLegSpec("07_6b_mimics_to_5b", _leg_07_6b_mimics_to_5b),
    GTLegSpec("08_5b_5c_to_5d", _leg_08_5b_5c_to_5d),
    GTLegSpec("09_5d_6d_to_6c", _leg_09_5d_6d_to_6c),
    GTLegSpec("10_6c_lanmolas2_to_a5", _leg_10_6c_lanmolas2_to_a5),
    GTLegSpec("11_a5_95_96_to_3d", _leg_11_a5_95_96_to_3d),
    GTLegSpec("12_3d_6f_torches_key3_to_4d", _leg_12_3d_6f_torches_key3_to_4d),
    GTLegSpec("13_4d_moldorm2_4c_1d_agahnim2", _leg_13_4d_moldorm2_4c_1d_agahnim2),
    GTLegSpec("14_ow5b_ganon_triforce_credits", session_fn=fight_ganon_and_credits),
)


def _run_spec(session: Any, spec: GTLegSpec, *, jobs: int = DEFAULT_JOBS) -> tuple[str, int]:
    if spec.session_fn is not None:
        return spec.session_fn(_compat(session), jobs=jobs)
    assert spec.fn is not None
    return _commit_runner(session, spec.fn, spec.name)


def _make_leg_fn(spec: GTLegSpec) -> Callable[[Any], None]:
    def _fn(session: Any, *, jobs: int = DEFAULT_JOBS) -> None:
        _run_spec(session, spec, jobs=jobs)
    _fn.__name__ = f"play_gt_{spec.name}"
    return _fn


GT_LEGS: tuple[tuple[str, Callable[[Any], None]], ...] = tuple((s.name, _make_leg_fn(s)) for s in GT_SPECS)


def play_ganons_tower(session: Any, *, jobs: int = DEFAULT_JOBS) -> None:
    """Clear all Ganon's Tower + Ganon + Triforce/Credits legs from ``0x000C`` to ``mode == 0x1A``."""
    for spec in GT_SPECS:
        _run_spec(session, spec, jobs=jobs)


def verify_ganons_tower_replay(
    actions: np.ndarray, *, start_state: Path = START_STATE, save_final_state: Path | None = None,
) -> dict[str, Any]:
    """Replay full tape from ``start_state`` under ``guard_clean_replay``."""
    acts = np.asarray(actions, dtype=np.int8)
    no_opposing_dpad = bool(not np.any((acts[:, 4] & acts[:, 5]) | (acts[:, 6] & acts[:, 7]))) if len(acts) else True
    env = make_alttp_env("NONE")
    env.reset()
    env.em.set_state(load_state_file(start_state))
    counters, deaths, min_hp = {"state_loads": 0, "ram_writes": 0}, 0, 255
    big_key_seen = red_mail_seen = triforce_reached = credits_reached = False
    restore = guard_clean_replay(env, counters)
    try:
        for row in acts:
            env.step(row)
            ram = env.data.memory.blocks[0x7E0000]
            mode = int(ram[0x10])
            hp = int(ram[0xF36D])
            if mode not in (0x19, 0x1A):
                min_hp = min(min_hp, hp)
            if mode == 0x12 or (mode in (0x07, 0x09) and hp <= 0):
                deaths += 1
            if (_u16(ram, 0xF366) & GT_BIG_KEY_MASK) == GT_BIG_KEY_MASK:
                big_key_seen = True
            if int(ram[0xF35B]) >= 2:
                red_mail_seen = True
            if mode == 0x19:
                triforce_reached = True
            if mode == 0x1A:
                credits_reached = True
        wram, summary = env.data.memory.blocks[0x7E0000], read_ram_summary(env.get_ram())
        final_mode = int(wram[0x10])
        summary.update({
            "final_mode": f"0x{final_mode:02X}", "big_key": _u16(wram, 0xF366),
            "red_mail": int(wram[0xF35B]), "magic": int(wram[0xF36E]), "arrows": int(wram[0xF377]),
        })
        if save_final_state is not None:
            save_state_file(save_final_state, bytes(env.em.get_state()))
    finally:
        restore()
        env.close()
    checks = {
        "zero_state_loads": counters["state_loads"] == 0,
        "zero_ram_writes": counters["ram_writes"] == 0,
        "zero_deaths": deaths == 0,
        "no_opposing_dpad": no_opposing_dpad,
        "big_key": big_key_seen,
        "red_mail": red_mail_seen,
        "triforce_reached": triforce_reached,
        "credits_reached": credits_reached,
        "final_mode_0x1a": int(summary["final_mode"], 16) == 0x1A,
        "hp_gt_0": min_hp > 0,
    }
    return {
        "ok": all(checks.values()), "checks": checks, "frames": int(len(acts)),
        "min_hp": int(min_hp), "deaths": deaths, "counters": counters,
        "triforce_reached": triforce_reached, "credits_reached": credits_reached,
        "final": summary,
    }


def _run_cli() -> None:
    p = argparse.ArgumentParser(description="Build/run Ganon's Tower + Ganon + Credits clean NMG legs")
    p.add_argument("--start", type=int, default=1)
    p.add_argument("--end", type=int, default=len(GT_SPECS))
    p.add_argument("--jobs", type=int, default=DEFAULT_JOBS)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--init-dev-state", action="store_true")
    p.add_argument("--start-state", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=RECORDING_DIR)
    args = p.parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    start_state = args.start_state if args.start_state is not None else ensure_dev_start_state(force=args.init_dev_state)
    jobs = max(1, min(int(args.jobs), DEFAULT_JOBS))
    if args.verify:
        full_acts = np.concatenate([np.load(out_dir / f"{s.name}.npz")["actions"] for s in GT_SPECS], axis=0)
        np.savez_compressed(out_dir / "ganons_tower_full.npz", actions=full_acts)
        res = verify_ganons_tower_replay(full_acts, start_state=start_state, save_final_state=out_dir / "ganons_tower_credits_0x1a.state")
        (out_dir / "summary.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print("VERIFY:", json.dumps(res, indent=2), flush=True)
        if not res["ok"]:
            raise SystemExit(1)
        return
    prog_path = out_dir / "progress.json"
    progress: dict[str, Any] = json.loads(prog_path.read_text(encoding="utf-8")) if prog_path.exists() else {"legs": {}}
    prev_state = start_state if args.start <= 1 else (out_dir / f"{GT_SPECS[args.start - 2].name}.state")
    env = make_alttp_env("NONE")
    env.reset()
    env.em.set_state(load_state_file(prev_state))
    session = ControllerSession(env)
    try:
        for idx in range(args.start, args.end + 1):
            spec = GT_SPECS[idx - 1]
            hp0, before = int(session.wram()[0xF36D]), session.frame_count
            print(f"[gt] leg {idx:02d}/{len(GT_SPECS)} ({spec.name}) ...", flush=True)
            strat, _ = _run_spec(session, spec, jobs=jobs)
            acts = session.recorded_actions()[before:]
            np.savez_compressed(out_dir / f"{spec.name}.npz", actions=acts)
            save_state_file(out_dir / f"{spec.name}.state", bytes(env.em.get_state()))
            sm, wram = read_ram_summary(env.get_ram()), env.data.memory.blocks[0x7E0000]
            rec = {
                "leg": idx, "name": spec.name, "strategy": strat, "frames": int(len(acts)),
                "hp": f"{hp0}->{int(wram[0xF36D])}", "mode": f"0x{int(wram[0x10]):02X}",
                "indoors": bool(sm["indoors"]), "room": f"0x{int(sm['room_id']):04X}",
                "screen": f"0x{int(sm['screen_id']):02X}", "xy": [_u16(wram, 0x22), _u16(wram, 0x20)],
                "keys": int(wram[0xF36F]), "big_key": f"0x{_u16(wram, 0xF366):04X}",
                "mail": int(wram[0xF35B]), "bombs": int(wram[0xF343]),
                "arrows": int(wram[0xF377]), "magic": int(wram[0xF36E]), "y_item": int(wram[0x0202]),
            }
            progress["legs"][spec.name] = rec
            prog_path.write_text(json.dumps(progress, indent=2) + "\n", encoding="utf-8")
            loc = f"IN {rec['room']}" if rec["indoors"] else f"OW {rec['screen']}"
            print(f"  OK {spec.name}: {strat} {rec['frames']}f hp={rec['hp']} m={rec['mode']} {loc} xy={tuple(rec['xy'])} k={rec['keys']} bk={rec['big_key']} mail={rec['mail']} b={rec['bombs']} arr={rec['arrows']} mag={rec['magic']}", flush=True)
    finally:
        env.close()


__all__ = [
    "DEFAULT_JOBS", "GT_BIG_KEY_MASK", "GT_LEGS", "GT_SPECS", "RECORDING_DIR",
    "START_STATE", "ensure_dev_start_state", "load_state_file",
    "play_ganons_tower", "save_state_file", "verify_ganons_tower_replay",
]

if __name__ == "__main__":
    _run_cli()
