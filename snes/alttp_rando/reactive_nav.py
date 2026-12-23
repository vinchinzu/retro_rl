"""Tier 0 live WRAM tilemap navigation for ALTTP Randomizer.

Reuses ``alttp.overworld`` (OwTiles, find_overworld_path) and ``alttp.dungeon``
(read_room_tiles, WalkCommit) strictly read-only on WRAM (zero RAM writes, zero
state loads). Handles JP 1.0, USA 1.0, and patched 2 MiB ALTTPR v31 ROM table
offsets automatically so overworld/chest decoding never misreads JP or patched
ROMs.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from functools import lru_cache
import heapq
from pathlib import Path
from typing import Any

import numpy as np

from alttp.overworld import (
    OwTiles,
    _LIFTABLE_ATTR,
    _LIFTABLE_MAP16,
    _MAP16_COUNT,
    _OW_BASE_X,
    _OW_BASE_Y,
    _OW_BIG,
    _OW_MAP16,
    _OW_MASK_X,
    _OW_MASK_Y,
    _TILE,
    _path_segments,
    _short_of,
    find_overworld_path,
    standing_screen,
)
from alttp.routes.runtime import DEFAULT_PASS_TILES, chord, steer_xy
from alttp_rando.paths import SHARED_Z3_JP_ROM, SHARED_Z3_US_ROM

# Known file offsets (headerless LoROM) for vanilla US 1.0 and JP 1.0 / ALTTPR.
_MAP16_FILE_OFF = 0x078000
_ATTR_FILE_OFF_JP = 0x07FD94
_ATTR_FILE_OFF_US = 0x071459
_ATTR_SIZE = 512
_ATTR_SIG = bytes.fromhex("27272727272702020101010000000000")

_CHEST_FILE_OFF_JP = 0x00E96C
_CHEST_FILE_OFF_US = 0x00E96E
_CHEST_RECORDS = 168
# First 4 room IDs in the vanilla & ALTTPR chest table (item bytes vary in rando).
_CHEST_ROOM_SIG = (0x0032, 0x0055, 0x0071, 0x00A8)

_ATTR_G_RAM = 0x12000  # $7F2000 inside 128 KiB WRAM block ($7E0000..$7FFFFF)
_LAYER_BYTES = 0x1000

_BTN_MAP = {"UP": "U", "DOWN": "D", "LEFT": "L", "RIGHT": "R"}
_DIR_FACE = {"UP": 0, "DOWN": 2, "LEFT": 4, "RIGHT": 6}
_OPP_BTN = {"UP": "D", "DOWN": "U", "LEFT": "R", "RIGHT": "L"}


@dataclass(frozen=True)
class ReactiveNavResult:
    """Outcome of a single live reactive navigation step."""

    ok: bool
    frames: int
    reason: str
    end_room: int
    end_screen: int
    link_x: int
    link_y: int


def _u16(wram: bytes | bytearray, addr: int) -> int:
    return int(wram[addr]) | (int(wram[addr + 1]) << 8)


def _strip_smc_header(rom_bytes: bytes) -> bytes:
    if (len(rom_bytes) & 0xFFFFF) == 0x200:
        return rom_bytes[0x200:]
    return rom_bytes


@lru_cache(maxsize=2)
def _default_rom_bytes() -> bytes:
    for path in (SHARED_Z3_JP_ROM, SHARED_Z3_US_ROM):
        if path.is_file():
            return _strip_smc_header(path.read_bytes())
    raise FileNotFoundError(
        f"No ALttP ROM found at {SHARED_Z3_JP_ROM} or {SHARED_Z3_US_ROM}"
    )


def _find_attr_offset(data: bytes) -> int:
    for cand in (_ATTR_FILE_OFF_JP, _ATTR_FILE_OFF_US):
        if cand + _ATTR_SIZE <= len(data) and data[cand : cand + len(_ATTR_SIG)] == _ATTR_SIG:
            return cand
    found = data.find(_ATTR_SIG)
    if found >= 0 and found + _ATTR_SIZE <= len(data):
        return found
    # Fallback to JP offset on unknown/synthetic byte buffers if in range.
    if _ATTR_FILE_OFF_JP + _ATTR_SIZE <= len(data):
        return _ATTR_FILE_OFF_JP
    if _ATTR_FILE_OFF_US + _ATTR_SIZE <= len(data):
        return _ATTR_FILE_OFF_US
    raise ValueError(f"ROM buffer too small ({len(data)} bytes) for map8 attr table")


def _matches_chest_rooms(data: bytes, off: int) -> bool:
    if off < 0 or off + _CHEST_RECORDS * 3 > len(data):
        return False
    for i, expected_room in enumerate(_CHEST_ROOM_SIG):
        pos = off + i * 3
        room = (data[pos] | (data[pos + 1] << 8)) & 0x7FFF
        if room != expected_room:
            return False
    return True


def _find_chest_offset(data: bytes) -> int:
    for cand in (_CHEST_FILE_OFF_JP, _CHEST_FILE_OFF_US):
        if _matches_chest_rooms(data, cand):
            return cand
    # Scan bank 1 ($008000..$010000) for shifted patch tables.
    scan_end = min(len(data) - _CHEST_RECORDS * 3, 0x010000)
    for off in range(0x008000, max(0x008000, scan_end)):
        if _matches_chest_rooms(data, off):
            return off
    if _CHEST_FILE_OFF_JP + _CHEST_RECORDS * 3 <= len(data):
        return _CHEST_FILE_OFF_JP
    raise ValueError(f"ROM buffer too small ({len(data)} bytes) for chest table")


def ow_tables_for_rom(
    rom_bytes: bytes | Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode ``(map16_words, map8_attrs)`` for JP 1.0, US 1.0, or ALTTPR v31."""
    if isinstance(rom_bytes, Path):
        data = _strip_smc_header(rom_bytes.read_bytes())
    elif rom_bytes is None:
        data = _default_rom_bytes()
    else:
        data = _strip_smc_header(rom_bytes)
    map16_end = _MAP16_FILE_OFF + _MAP16_COUNT * 8
    if map16_end > len(data):
        raise ValueError(f"ROM buffer too small ({len(data)} bytes) for map16 table")
    attr_off = _find_attr_offset(data)
    map16 = np.frombuffer(data[_MAP16_FILE_OFF:map16_end], dtype="<u2").copy()
    attrs = np.frombuffer(data[attr_off : attr_off + _ATTR_SIZE], dtype=np.uint8).copy()
    return map16, attrs


def chest_table_for_rom(
    rom_bytes: bytes | Path | None = None,
) -> dict[int, list[tuple[int, bool, int]]]:
    """Return ``room_id -> [(file_offset, is_big, item_byte), ...]`` for any ALttP ROM."""
    if isinstance(rom_bytes, Path):
        data = _strip_smc_header(rom_bytes.read_bytes())
    elif rom_bytes is None:
        data = _default_rom_bytes()
    else:
        data = _strip_smc_header(rom_bytes)
    base = _find_chest_offset(data)
    by_room: dict[int, list[tuple[int, bool, int]]] = {}
    for i in range(_CHEST_RECORDS):
        off = base + i * 3
        word = data[off] | (data[off + 1] << 8)
        item = data[off + 2]
        by_room.setdefault(word & 0x7FFF, []).append((off, bool(word & 0x8000), item))
    return by_room


def read_ow_tiles(
    wram: bytes | bytearray,
    rom_bytes: bytes | None = None,
    *,
    tables: tuple[np.ndarray, np.ndarray] | None = None,
) -> OwTiles:
    """Decode live ``$7E2000`` map16 buffer directly from 128 KiB WRAM (vectorized)."""
    base_y = _u16(wram, _OW_BASE_Y)
    mask_y = _u16(wram, _OW_MASK_Y)
    base_x = _u16(wram, _OW_BASE_X)
    mask_x = _u16(wram, _OW_MASK_X)
    cols = (mask_x | 1) + 1
    rows = ((mask_y | 0xF) + 1) // _TILE
    if (cols, rows) not in ((64, 64), (128, 128)):
        raise ValueError(f"overworld mask {mask_x:#06x}/{mask_y:#06x} is not 64 or 128")
    words = np.frombuffer(bytes(wram[_OW_MAP16 : _OW_MAP16 + 0x2000]), dtype="<u2")
    map16_tab, attr_tab = tables if tables is not None else ow_tables_for_rom(rom_bytes)
    origin_x = base_x << 3

    row_idx = np.arange(rows, dtype=np.int32)[:, None]
    col_idx = np.arange(cols, dtype=np.int32)[None, :]
    y = base_y + row_idx * _TILE
    y_part = ((y - base_y) & mask_y) * _TILE
    y_bit = (y & 8) >> 2
    x_unit = base_x + col_idx
    index = (y_part | ((x_unit - base_x) & mask_x)) >> 1
    map16 = words[index].astype(np.uint16, copy=True)

    valid = map16 < _MAP16_COUNT
    safe_tile = np.where(valid, map16, 0).astype(np.int32)
    word = map16_tab[safe_tile * 4 + (y_bit | (x_unit & 1))]
    value = attr_tab[word & 0x1FF].astype(np.uint8)
    slope_mask = (value >= 0x10) & (value < 0x1C)
    value = np.where(slope_mask, value | ((word >> 14) & 1).astype(np.uint8), value)
    attr = np.where(valid, value, np.uint8(1))

    lift_attr = np.isin(attr, tuple(_LIFTABLE_ATTR))
    lift_m16 = np.isin(map16, tuple(_LIFTABLE_MAP16))
    liftable = valid & (lift_attr | lift_m16)
    return OwTiles(
        origin_x=origin_x,
        origin_y=base_y,
        cols=cols,
        rows=rows,
        screen=int(wram[0x8A]),
        big=_u16(wram, _OW_BIG) != 0,
        attr=attr,
        map16=map16,
        liftable=liftable,
    )


def read_indoor_tiles(wram: bytes | bytearray, layer: int) -> np.ndarray:
    """Read live 64x64 indoor attribute grid from bank ``$7F`` inside 128 KiB WRAM."""
    which = int(layer) & 1
    start = _ATTR_G_RAM + which * _LAYER_BYTES
    raw = np.frombuffer(bytes(wram[start : start + _LAYER_BYTES]), dtype=np.uint8).copy()
    if raw.shape[0] != _LAYER_BYTES:
        raise ValueError(f"WRAM too small for bank $7F layer {which}")
    return raw.reshape(64, 64)


def _nav_result(wram: bytes | bytearray, ok: bool, frames: int, reason: str) -> ReactiveNavResult:
    return ReactiveNavResult(
        ok, frames, reason, _u16(wram, 0xA0), int(wram[0x8A]), _u16(wram, 0x22), _u16(wram, 0x20),
    )


def _nearby_hostile(wram: bytes | bytearray, lx: int, ly: int, radius: int = 28) -> tuple[int, int] | None:
    best: tuple[int, int] | None = None
    best_d = radius + 1
    for slot in range(16):
        if int(wram[0x0DD0 + slot]) == 0:
            continue
        stype = int(wram[0x0E20 + slot])
        hp = int(wram[0x0E50 + slot])
        if stype in (0x0D, 0xD8, 0xD9, 0xDA, 0xDB, 0xDF, 0xE0, 0xE3, 0xE4, 0xE5):
            continue
        if not (0 < hp < 200):
            continue
        sx = int(wram[0x0D10 + slot]) | (int(wram[0x0D30 + slot]) << 8)
        sy = int(wram[0x0D00 + slot]) | (int(wram[0x0D20 + slot]) << 8)
        dx, dy = sx - lx, sy - ly
        d = max(abs(dx), abs(dy))
        if d < best_d:
            best_d, best = d, (dx, dy)
    return best


def _steer_btn(dx: int, dy: int, dead: int = 1) -> str:
    btn = ("D" if dy > 0 else "U") if abs(dy) > dead else ""
    if abs(dx) > dead:
        btn += ("+" if btn else "") + ("R" if dx > 0 else "L")
    return btn or "-"


def advance_dialogue(
    session: Any,
    *,
    max_frames: int = 480,
    stop_fn: Callable[[bytes | bytearray], bool] | None = None,
    reason: str = "dialogue",
) -> ReactiveNavResult:
    """Advance ``mode == 0x0E`` text/item boxes cleanly until control returns."""
    f0 = session.frame_count
    tap_a, tap_b, idle = chord("A"), chord("B"), chord("-")
    for k in range(max_frames):
        wram = session.read_wram()
        mode, sub, hp = int(wram[0x10]), int(wram[0x11]), int(wram[0xF36D])
        if mode == 0x12 or hp <= 0:
            return _nav_result(wram, False, session.frame_count - f0, "Link died")
        if stop_fn is not None and stop_fn(wram):
            return _nav_result(wram, True, session.frame_count - f0, "stop_fn")
        if mode in (0x07, 0x09) and sub == 0 and int(wram[0x5D]) not in (19, 21):
            return _nav_result(wram, True, session.frame_count - f0, "control ready")
        if mode == 0x0E and sub == 2:
            act = tap_a if k % 4 == 0 else (tap_b if k % 4 == 2 else idle)
        else:
            act = idle
        session.step(act, reason=reason)
    return _nav_result(session.read_wram(), False, session.frame_count - f0, "dialogue timeout")


def walk_ow_to(
    session: Any,
    goal_xy: tuple[int, int],
    *,
    stop_fn: Callable[[bytes | bytearray], bool] | None = None,
    tol: int = 8,
    max_frames: int = 1800,
    slash: bool = True,
    dash: bool = True,
    allow_lift: bool = False,
    reason: str = "ow_walk",
) -> ReactiveNavResult:
    """Navigate current overworld screen to ``goal_xy`` via live ``$7E2000`` tile BFS."""
    f0 = session.frame_count
    tables = getattr(session, "ow_tables", None)
    segs: list[tuple[str, tuple[int, int]]] = []
    si = 0
    stall = 0
    prev_xy: tuple[int, int] | None = None
    slash_cd = 0
    dash_frames = 0
    dash_slow = 0
    dash_cd = 0

    cached_tiles: tuple[int, OwTiles] | None = None
    replan_cd = 0

    def replan(wram: bytes | bytearray, lx: int, ly: int) -> None:
        nonlocal segs, si, cached_tiles, replan_cd
        try:
            scr = int(wram[0x8A])
            if cached_tiles is None or cached_tiles[0] != scr:
                tiles = read_ow_tiles(wram, getattr(session, "rom_bytes", None), tables=tables)
                cached_tiles = (scr, tiles)
            else:
                tiles = cached_tiles[1]
            pts = find_overworld_path(tiles, (lx, ly), goal_xy, allow_lift=allow_lift)
            segs = _path_segments(pts) if pts else []
        except Exception:
            segs = []
        si = 0
        replan_cd = 18

    for k in range(max_frames):
        wram = session.read_wram()
        mode, sub, hp = int(wram[0x10]), int(wram[0x11]), int(wram[0xF36D])
        if mode == 0x12 or hp <= 0:
            return _nav_result(wram, False, session.frame_count - f0, "Link died")
        if stop_fn is not None and stop_fn(wram):
            return _nav_result(wram, True, session.frame_count - f0, "stop_fn")
        if mode == 0x0E and sub == 2:
            session.step(chord("A") if k % 4 == 0 else chord("-"), reason=f"{reason}_txt")
            continue
        if mode != 0x09 or sub != 0:
            session.step(chord("-"), reason=f"{reason}_wait")
            dash_frames = dash_slow = 0
            continue
        lx, ly = _u16(wram, 0x22), _u16(wram, 0x20)
        if abs(goal_xy[0] - lx) <= tol and abs(goal_xy[1] - ly) <= tol:
            if int(wram[0x5D]) == 0x11:
                session.step(chord("-"), reason=f"{reason}_stop")
            return _nav_result(session.read_wram(), True, session.frame_count - f0, "reached")

        st = int(wram[0x5D])
        sw = int(wram[0xF359])
        has_sword = 0 < sw < 0xFF
        if st == 0x11:
            dash_frames += 1
            if dash_frames > 34 and prev_xy is not None and (abs(lx - prev_xy[0]) + abs(ly - prev_xy[1])) < 2:
                dash_slow += 1
            else:
                dash_slow = 0
        else:
            dash_frames = dash_slow = 0
        dash_cd = max(0, dash_cd - 1)
        slash_cd = max(0, slash_cd - 1)
        replan_cd = max(0, replan_cd - 1)

        if (not segs and replan_cd == 0) or (stall >= 12 and replan_cd == 0):
            if stall >= 12 and slash and has_sword:
                session.step(chord("B"), reason=f"{reason}_cut")
            replan(wram, lx, ly)
            if not segs:
                replan_cd = 60
            stall = 0

        if slash and has_sword and slash_cd == 0 and st == 0:
            en = _nearby_hostile(wram, lx, ly)
            if en is not None:
                edx, edy = en
                d_str = ("R" if edx > 0 else "L") if abs(edx) >= abs(edy) else ("D" if edy > 0 else "U")
                session.step(chord(d_str), reason=f"{reason}_aim")
                session.step(chord(f"{d_str}+B"), reason=f"{reason}_slash")
                slash_cd = 16
                prev_xy = (lx, ly)
                continue

        while si < len(segs) and not _short_of(lx, ly, segs[si][1], segs[si][0]):
            si += 1
        if si < len(segs):
            seg_dir, (cx, cy) = segs[si]
            vert = seg_dir in ("UP", "DOWN")
            off = abs(lx - cx) if vert else abs(ly - cy)
            rem = abs(cy - ly) if vert else abs(cx - lx)
            if off > 12:
                if st == 0x11:
                    session.step(chord(_OPP_BTN[seg_dir]), reason=f"{reason}_dcancel")
                replan(wram, lx, ly)
                continue
            can_boots = (
                dash
                and dash_cd == 0
                and bool(wram[0xF379] & 0x04)
                and int(wram[0xF3CC]) != 13
                and st in (0, 0x11)
            )
            if st == 0x11:
                if rem <= 20 or dash_slow >= 4 or off > 6 or not can_boots:
                    session.step(chord(_OPP_BTN[seg_dir]), reason=f"{reason}_dcancel")
                    dash_cd = 60 if dash_slow >= 4 else 8
                    prev_xy = (lx, ly)
                    continue
                session.step(chord(f"{_BTN_MAP[seg_dir]}+A"), reason=f"{reason}_dash")
                prev_xy = (lx, ly)
                continue
            if (
                can_boots
                and stall == 0
                and rem >= 80
                and off <= 2
                and int(wram[0x2F]) == _DIR_FACE[seg_dir]
                and _nearby_hostile(wram, lx, ly, radius=44) is None
            ):
                session.step(chord(f"{_BTN_MAP[seg_dir]}+A"), reason=f"{reason}_dash")
                prev_xy = (lx, ly)
                continue
            btn = _BTN_MAP[seg_dir] + (
                (("+R" if cx > lx else "+L") if abs(cx - lx) >= 2 else "")
                if vert
                else (("+D" if cy > ly else "+U") if abs(cy - ly) >= 2 else "")
            )
        else:
            if st == 0x11:
                session.step(chord("-"), reason=f"{reason}_dcancel")
            btn = _steer_btn(goal_xy[0] - lx, goal_xy[1] - ly, dead=1)

        session.step(chord(btn), reason=reason)
        stall = (stall + 1) if prev_xy == (lx, ly) else 0
        prev_xy = (lx, ly)

    return _nav_result(session.read_wram(), False, session.frame_count - f0, f"ow timeout toward {goal_xy}")


def cross_ow_screen(
    session: Any, target_screen: int, exit_xy: tuple[int, int], push_dir: str,
    *, max_frames: int = 1600, slash: bool = True, reason: str = "ow_cross",
) -> ReactiveNavResult:
    """Walk to ``exit_xy`` on current OW screen and push into ``target_screen``."""
    f0 = session.frame_count
    arrived = lambda w: (not bool(w[0x1B])) and int(w[0x8A]) == target_screen and int(w[0x10]) == 9 and int(w[0x11]) == 0
    walk = walk_ow_to(session, exit_xy, stop_fn=arrived, tol=8, max_frames=max_frames, slash=slash, reason=f"{reason}_to")
    if not walk.ok:
        return ReactiveNavResult(False, session.frame_count - f0, walk.reason, walk.end_room, walk.end_screen, walk.link_x, walk.link_y)
    if arrived(session.read_wram()):
        return _nav_result(session.read_wram(), True, session.frame_count - f0, f"reached 0x{target_screen:02X}")
    push, idle = chord(push_dir), chord("-")
    for _ in range(280):
        w = session.read_wram()
        mode, sub, hp = int(w[0x10]), int(w[0x11]), int(w[0xF36D])
        if mode == 0x12 or hp <= 0:
            return _nav_result(w, False, session.frame_count - f0, "Link died")
        if arrived(w):
            return _nav_result(w, True, session.frame_count - f0, f"reached 0x{target_screen:02X}")
        session.step(push if (mode == 9 and sub == 0) else idle, reason=f"{reason}_push")
    return _nav_result(session.read_wram(), False, session.frame_count - f0, f"cross 0x{target_screen:02X} timeout")


def walk_ow_hops(session: Any, hops: Sequence[tuple[int, tuple[int, int], str]], *, reason: str = "ow_hops") -> ReactiveNavResult:
    """Execute a chain of ``(target_screen, exit_xy, push_dir)`` transitions."""
    f0 = session.frame_count
    if not hops:
        return _nav_result(session.read_wram(), True, 0, "already at target")
    cur_scr = int(session.read_wram()[0x8A])
    start_idx = 0
    for idx, (tgt, _, _) in enumerate(hops):
        if tgt == cur_scr:
            start_idx = idx + 1
    for tgt, xy, d in hops[start_idx:]:
        res = cross_ow_screen(session, tgt, xy, d, reason=f"{reason}_{tgt:02x}")
        if not res.ok:
            return ReactiveNavResult(False, session.frame_count - f0, res.reason, res.end_room, res.end_screen, res.link_x, res.link_y)
    return _nav_result(session.read_wram(), True, session.frame_count - f0, "hops complete")


def enter_ow_door(
    session: Any, door_xy: tuple[int, int], want_room: int,
    *, push_dir: str = "U", tol: int = 6, max_frames: int = 1200, slash: bool = True, reason: str = "enter_door",
) -> ReactiveNavResult:
    """Walk to an overworld doorway ``door_xy`` and enter indoor ``want_room``."""
    f0 = session.frame_count
    entered = lambda w: bool(w[0x1B]) and _u16(w, 0xA0) == want_room and int(w[0x10]) == 7 and int(w[0x11]) == 0
    walk = walk_ow_to(session, door_xy, stop_fn=entered, tol=tol, max_frames=max_frames, slash=slash, reason=f"{reason}_to")
    if not walk.ok:
        return ReactiveNavResult(False, session.frame_count - f0, walk.reason, walk.end_room, walk.end_screen, walk.link_x, walk.link_y)
    push, idle = chord(push_dir), chord("-")
    for _ in range(280):
        w = session.read_wram()
        mode, sub, hp = int(w[0x10]), int(w[0x11]), int(w[0xF36D])
        if mode == 0x12 or hp <= 0:
            return _nav_result(w, False, session.frame_count - f0, "Link died")
        if entered(w):
            return _nav_result(w, True, session.frame_count - f0, f"entered 0x{want_room:04X}")
        session.step(push if (not bool(w[0x1B]) and mode == 9 and sub == 0) else idle, reason=f"{reason}_in")
    return _nav_result(session.read_wram(), False, session.frame_count - f0, f"enter 0x{want_room:04X} timeout")


def walk_indoor_to(
    session: Any,
    tx: int,
    ty: int,
    *,
    use_astar: bool = True,
    tol: int = 3,
    max_frames: int = 480,
    extra_pass: frozenset[int] = frozenset(),
    stop_fn: Callable[[bytes | bytearray], bool] | None = None,
    reason: str = "in_walk",
) -> ReactiveNavResult:
    """Walk indoors to ``(tx, ty)`` using live ``$7F`` 64x64 tilemap A* or direct steer."""
    f0 = session.frame_count
    wram0 = session.read_wram()
    rm0 = _u16(wram0, 0xA0)
    ox, oy = (rm0 & 0xF) * 512, (rm0 >> 4) * 512
    gc, gr = max(1, min(61, (tx - ox) // 8)), max(1, min(61, (ty - oy) // 8))
    allowed = DEFAULT_PASS_TILES | extra_pass
    if int(wram0[0xF356]) >= 1:
        allowed = allowed | frozenset({0x08})  # Flippers -> deep water passable

    def _plan(wram: bytes | bytearray) -> list[tuple[int, int]]:
        if not use_astar:
            return [(gc, gr)]
        try:
            g = read_indoor_tiles(wram, int(wram[0xEE]) & 1)
        except Exception:
            return [(gc, gr)]
        lx, ly = _u16(wram, 0x22), _u16(wram, 0x20)
        sc, sr = max(1, min(61, (lx - ox) // 8)), max(1, min(61, (ly - oy) // 8))

        def ok(c: int, r: int) -> bool:
            if not (1 <= c <= 61 and 1 <= r <= 60):
                return False
            return (
                int(g[r + 1, c]) in allowed
                and int(g[r + 1, c + 1]) in allowed
                and int(g[r + 2, c]) in allowed
                and int(g[r + 2, c + 1]) in allowed
            )

        pq: list[tuple[int, int, int, int]] = [(abs(sc - gc) + abs(sr - gr), 0, sc, sr)]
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
            for dc, dr in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nc, nr = c + dc, r + dr
                if ok(nc, nr) or (nc, nr) == (gc, gr):
                    nd = d + 1
                    if nd < dist.get((nc, nr), 999999):
                        dist[(nc, nr)] = nd
                        prev[(nc, nr)] = (c, r)
                        heapq.heappush(pq, (nd + abs(nc - gc) + abs(nr - gr), nd, nc, nr))
        out: list[tuple[int, int]] = []
        cur: tuple[int, int] | None = best
        while cur is not None:
            out.append(cur)
            cur = prev[cur]
        out.reverse()
        return out

    path_pts, idx = _plan(wram0), 0
    for f in range(max_frames):
        wram = session.read_wram()
        mode, sub, hp = int(wram[0x10]), int(wram[0x11]), int(wram[0xF36D])
        if mode == 0x12 or hp <= 0:
            return _nav_result(wram, False, session.frame_count - f0, "Link died")
        if stop_fn is not None and stop_fn(wram):
            return _nav_result(wram, True, session.frame_count - f0, "stop_fn")
        if _u16(wram, 0xA0) != rm0:
            return _nav_result(wram, True, session.frame_count - f0, "room changed")
        if mode == 0x0E and sub == 2:
            session.step(chord("A") if f % 4 == 0 else chord("-"), reason=f"{reason}_txt")
            continue
        if mode != 0x07 or sub != 0:
            session.step(chord("-"), reason=f"{reason}_wait")
            continue
        lx, ly = _u16(wram, 0x22), _u16(wram, 0x20)
        if abs(lx - tx) <= tol and abs(ly - ty) <= tol:
            return _nav_result(wram, True, session.frame_count - f0, "reached")
        if use_astar and f > 0 and f % 48 == 0:
            path_pts, idx = _plan(wram), 0
        while idx + 1 < len(path_pts):
            wx, wy = ox + path_pts[idx][0] * 8, oy + path_pts[idx][1] * 8
            if abs(lx - wx) <= 6 and abs(ly - wy) <= 6:
                idx += 1
            else:
                break
        if idx >= len(path_pts) - 1:
            wx, wy = tx, ty
        else:
            wx, wy = ox + path_pts[idx][0] * 8, oy + path_pts[idx][1] * 8
        session.step(steer_xy(wx - lx, wy - ly, dead=min(tol, 2)), reason=reason)
    return _nav_result(session.read_wram(), False, session.frame_count - f0, f"indoor timeout ({tx},{ty})")


def exit_indoor_south(
    session: Any,
    door_x: int,
    want_screen: int,
    *,
    min_y: int = 0,
    max_frames: int = 420,
    reason: str = "exit_south",
) -> ReactiveNavResult:
    """Align to ``door_x``, walk south out the doorway, and settle on ``want_screen``."""
    f0 = session.frame_count
    down, idle = chord("D"), chord("-")
    for _ in range(max_frames):
        wram = session.read_wram()
        mode, sub, hp = int(wram[0x10]), int(wram[0x11]), int(wram[0xF36D])
        if mode == 0x12 or hp <= 0:
            return _nav_result(wram, False, session.frame_count - f0, "Link died")
        if (
            (not bool(wram[0x1B]))
            and int(wram[0x8A]) == want_screen
            and mode == 0x09
            and sub == 0
            and _u16(wram, 0x20) >= min_y
        ):
            return _nav_result(wram, True, session.frame_count - f0, f"exited to 0x{want_screen:02X}")
        if bool(wram[0x1B]) and mode == 0x07 and sub == 0:
            lx = _u16(wram, 0x22)
            act = chord("D+R") if lx < door_x - 2 else (chord("D+L") if lx > door_x + 2 else down)
            session.step(act, reason=reason)
        else:
            session.step(idle, reason=f"{reason}_wait")
    return _nav_result(session.read_wram(), False, session.frame_count - f0, f"exit to 0x{want_screen:02X} timeout")


# Verified Light World overworld screen-to-screen transitions (from alttp M8 routes).
# Format: (from_screen, to_screen): (exit_xy, push_dir, required_caps)
LW_SCREEN_EDGES: dict[tuple[int, int], tuple[tuple[int, int], str, frozenset[str]]] = {
    # Link's House (0x2C) hub (prefer 0x34 south over 0x2B to avoid Haunted Grove wall)
    (0x2C, 0x34): ((2256, 3040), "D", frozenset()),
    (0x2C, 0x1B): ((2392, 2568), "U", frozenset()),
    (0x2C, 0x2D): ((2540, 2967), "R", frozenset()),
    (0x2C, 0x2B): ((2052, 2937), "L", frozenset()),
    # Hyrule Castle (0x1B) <-> Link's House / Sanctuary
    (0x1B, 0x2C): ((2392, 2548), "D", frozenset()),
    # Sanctuary (0x13) -> Kakariko (0x18)
    (0x13, 0x12): ((1560, 1416), "L", frozenset()),
    (0x12, 0x11): ((1048, 1144), "L", frozenset()),
    (0x11, 0x18): ((776, 1516), "D", frozenset()),
    (0x12, 0x13): ((1520, 1416), "R", frozenset()),
    (0x11, 0x12): ((1008, 1144), "R", frozenset()),
    # South / Swamp / Dam (0x34, 0x33, 0x3B, 0x32, 0x2B)
    (0x34, 0x2C): ((2256, 3076), "U", frozenset()),
    (0x34, 0x33): ((2064, 3511), "L", frozenset()),
    (0x33, 0x34): ((2028, 3511), "R", frozenset()),
    (0x33, 0x3B): ((1696, 3552), "D", frozenset()),
    (0x3B, 0x33): ((1696, 3588), "U", frozenset()),
    (0x2B, 0x2C): ((2028, 2937), "R", frozenset()),
    (0x2B, 0x33): ((1711, 3040), "D", frozenset()),
    (0x33, 0x2B): ((1711, 3076), "U", frozenset()),
    (0x33, 0x32): ((1540, 3257), "L", frozenset()),
    (0x32, 0x33): ((1516, 3257), "R", frozenset()),
    (0x32, 0x2A): ((1123, 3076), "U", frozenset()),
    (0x2A, 0x32): ((1123, 3040), "D", frozenset()),
    # Haunted Grove / Library / Kakariko (0x2A, 0x29, 0x18)
    (0x2A, 0x29): ((1028, 2967), "L", frozenset()),
    (0x29, 0x2A): ((1008, 2967), "R", frozenset()),
    (0x29, 0x18): ((904, 2564), "U", frozenset()),
    (0x18, 0x29): ((904, 2532), "D", frozenset()),
    # Kakariko (0x18) <-> Lost Woods (0x10, 0x00)
    (0x18, 0x10): ((144, 1540), "U", frozenset()),
    (0x10, 0x18): ((144, 1516), "D", frozenset()),
    (0x10, 0x00): ((88, 1028), "U", frozenset()),
    (0x00, 0x10): ((376, 996), "D", frozenset()),
    # East / Sahasrahla / Eastern Palace (0x2D, 0x2E, 0x1E, 0x25, 0x1D)
    (0x2D, 0x2C): ((2564, 2922), "L", frozenset()),
    (0x2D, 0x2E): ((3048, 2665), "R", frozenset()),
    (0x2E, 0x2D): ((3076, 2665), "L", frozenset()),
    (0x2E, 0x1E): ((3186, 2564), "U", frozenset()),
    (0x1E, 0x2E): ((3186, 2532), "D", frozenset()),
    (0x2D, 0x25): ((2800, 2564), "U", frozenset()),
    (0x25, 0x1D): ((2816, 2052), "U", frozenset()),
    # Desert (0x3B -> 0x3A -> 0x30)
    (0x3B, 0x3A): ((1540, 3840), "L", frozenset()),
    (0x3A, 0x30): ((1028, 3840), "L", frozenset()),
}


def plan_ow_screen_hops(
    start_screen: int,
    target_screen: int,
    caps: Collection[str] = (),
) -> list[tuple[int, tuple[int, int], str]] | None:
    """BFS over verified Light World screen edges, returning ``[(to_screen, exit_xy, dir)]``."""
    src, dst = int(start_screen) & 0xFF, int(target_screen) & 0xFF
    if src == dst:
        return []
    owned = frozenset(caps)
    adj: dict[int, list[tuple[int, tuple[int, int], str]]] = {}
    for (u, v), (xy, d, req) in LW_SCREEN_EDGES.items():
        if req <= owned:
            adj.setdefault(u, []).append((v, xy, d))
    q: deque[int] = deque([src])
    parent: dict[int, tuple[int, tuple[int, int], str] | None] = {src: None}
    while q:
        cur = q.popleft()
        for nxt, xy, d in adj.get(cur, ()):
            if nxt in parent:
                continue
            parent[nxt] = (cur, xy, d)
            if nxt == dst:
                hops: list[tuple[int, tuple[int, int], str]] = []
                node = dst
                while parent[node] is not None:
                    prev_node, hxy, hd = parent[node]  # type: ignore[misc]
                    hops.append((node, hxy, hd))
                    node = prev_node
                hops.reverse()
                return hops
            q.append(nxt)
    return None


__all__ = [
    "LW_SCREEN_EDGES",
    "OwTiles",
    "ReactiveNavResult",
    "advance_dialogue",
    "chest_table_for_rom",
    "cross_ow_screen",
    "enter_ow_door",
    "exit_indoor_south",
    "ow_tables_for_rom",
    "plan_ow_screen_hops",
    "read_indoor_tiles",
    "read_ow_tiles",
    "standing_screen",
    "walk_indoor_to",
    "walk_ow_hops",
    "walk_ow_to",
]
