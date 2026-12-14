"""Ice Palace finale legs (Legs 15-17): crystal-switch block puzzle + Clean NMG Kholdstare."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from typing import Any

import numpy as np

from alttp.dungeon.tilemap import read_room_tiles
from alttp.primitives import active_ancillae, active_sprites
from alttp.routes.ice_palace.runner import (
    CRYSTAL_5_MASK,
    ITEM_FIRE_ROD,
    ITEM_HAMMER,
    ITEM_HOOKSHOT,
    _Runner,
    _compat,
    _s8,
)
from alttp.routes.runtime import make_alttp_env

_MIN_X, _MAX_X, _MIN_Y, _MAX_Y = 7472, 7616, 6720, 6828
_MOVES: tuple[tuple[str, int, int], ...] = (
    ("-", 0, 0), ("U", 0, -1), ("D", 0, 1), ("L", -1, 0), ("R", 1, 0),
    ("U+L", -1, -1), ("U+R", 1, -1), ("D+L", -1, 1), ("D+R", 1, 1),
)
_CHUNK_CFGS: tuple[tuple[int, tuple[int, int], float, float, float], ...] = (
    (0, (0, 27), 20.0, 29.0, 3.0),
    (0, (0, -27), 20.0, 29.0, 3.0),
    (0, (-27, 0), 20.0, 29.0, 3.0),
    (0, (27, 0), 20.0, 29.0, 3.0),
    (1, (0, 27), 20.0, 29.0, 3.0),
    (0, (0, 27), 23.0, 34.0, 1.5),
    (0, (0, 0), 26.0, 42.0, 0.2),
    (2, (-27, 0), 19.0, 27.0, 4.0),
)


def leg_15_be_switch_to_8e(r: _Runner) -> str:
    """0x00BE -> 0x00BF (c172=1 + magic) -> 0x004F Fairy Fountain (80 HP) -> 0x009E -> 0x009F -> 0x00AF -> 0x00AE -> 0x008E."""
    r.step("-", 60)
    r.walk_direct(7544, 5832, tol=2, max_f=150)
    for _ in range(180):
        if r.xy()[1] >= 5960 and int(r.wram()[0x11]) == 0:
            break
        r.step("D")
    r.walk_direct(7544, 6008, tol=3, max_f=80)
    r.walk_direct(7624, 6008, tol=2, max_f=150)
    r.step("R", 12)
    r.step("-", 18)
    if not r.wait_room(0x00BF, "R", max_f=220, align_y=6008):
        raise TimeoutError("0x00BE SE: failed to unlock east door to 0x00BF")
    r.walk_direct(7832, 6008, tol=2, max_f=120)
    r.step("R", 3)
    r.step("B", 4)
    r.step("-", 14)
    if int(r.wram()[0xC172]) != 1:
        raise TimeoutError("0x00BF: failed to flip crystal switch to 1")
    r.walk_direct(7824, 6008, tol=2, max_f=80)
    r.walk_direct(7824, 6052, tol=2, max_f=120)
    r.walk_direct(7856, 6052, tol=2, max_f=80)
    r.lift_pot("D")
    for _ in range(4):
        if int(r.wram()[0x0308]) == 0:
            break
        r.step("-", 8)
        r.step("A", 4)
        r.step("-", 12)
    r.walk_direct(7856, 6068, tol=2, max_f=60)
    r.walk_direct(7824, 6068, tol=2, max_f=80)
    r.walk_direct(7824, 6008, tol=2, max_f=120)
    if not r.wait_room(0x00BE, "L", max_f=240, align_y=6008):
        raise TimeoutError("0x00BF: failed to exit west back to 0x00BE SE")

    # 0x00BE -> 0x009E NE -> west hole -> 0x004F Fairy Fountain (full 80/80 HP!) -> 0x4B warp back to 0x00BE.
    r.walk_direct(7544, 6008, tol=3, max_f=140)
    r.walk_direct(7544, 5920, tol=3, max_f=120)
    for _ in range(200):
        if r.xy()[1] <= 5820 and int(r.wram()[0x11]) == 0:
            break
        r.step("U")
    for _ in range(220):
        spr0 = [s for s in active_sprites(r.env) if s.slot == 0]
        if not spr0 or (spr0[0].x >= 7575 and spr0[0].y >= 5750):
            break
        r.step("-", 1)
    r.walk_direct(7528, 5704, tol=3, max_f=140)
    r.walk_direct(7544, 5704, tol=2, max_f=60)
    r.equip(ITEM_FIRE_ROD)
    if not r.wait_room(0x009E, "U", max_f=300, align_x=7544):
        raise TimeoutError("0x00BE NE: failed to climb to 0x009E NE")
    r.step("D", 2)
    r.step("Y", 2)
    r.step("-", 16)
    r.walk_direct(7544, 4712, tol=3, max_f=120)
    r.walk_direct(7504, 4712, tol=4, max_f=120)
    for _ in range(420):
        if r.room() == 0x004F and r.xy()[0] > 7680 and int(r.wram()[0x11]) == 0 and int(r.wram()[0x5D]) == 0:
            break
        r.step("-", 1)
    if r.room() != 0x004F:
        raise TimeoutError("0x009E NE: failed to drop into 0x004F Fairy Fountain")
    r.walk_direct(8000, 2176, tol=4, max_f=160)
    target_hp = max(80, int(r.wram()[0xF36C]))
    for _ in range(220):
        if r.hp() >= target_hp:
            break
        fs = [s for s in active_sprites(r.env) if s.sprite_type == 0xE3]
        if fs:
            f0 = min(fs, key=lambda s: abs(s.x - r.xy()[0]) + abs(s.y - r.xy()[1]))
            r.walk_direct(f0.x, f0.y - 8, tol=4, max_f=8)
        else:
            r.step("-", 4)
    r.step("-", 20)
    r.walk_direct(8048, 2160, tol=3, max_f=120)
    for ty in (2192, 2200, 2208):
        if r.room() != 0x004F:
            break
        r.walk_direct(8048, ty, tol=2, max_f=60)
        r.step("-", 15)
    for _ in range(240):
        if r.room() == 0x00BE and int(r.wram()[0x11]) == 0 and int(r.wram()[0x5D]) == 0:
            break
        r.step("-", 1)
    if r.room() != 0x00BE:
        raise TimeoutError("0x004F: failed to warp back to 0x00BE")

    # 0x00BE -> 0x009E NE -> 0x009E SE -> 0x009F -> 0x00AF -> 0x00AE -> 0x008E.
    for _ in range(220):
        spr0 = [s for s in active_sprites(r.env) if s.slot == 0]
        if not spr0 or (spr0[0].x >= 7575 and spr0[0].y >= 5750):
            break
        r.step("-", 1)
    r.walk_direct(7544, 5704, tol=2, max_f=140)
    if not r.wait_room(0x009E, "U", max_f=300, align_x=7544):
        raise TimeoutError("0x00BE: failed to climb to 0x009E NE (2nd pass)")
    r.equip(ITEM_HOOKSHOT)
    r.step("D", 2)
    for _ in range(4):
        r.step("Y", 2)
        r.step("-", 28)
    r.walk_direct(7544, 4800, tol=2, max_f=180)
    for _ in range(200):
        if r.xy()[1] >= 4920 and int(r.wram()[0x11]) == 0:
            break
        r.step("D")
    r.walk_direct(7600, 4928, tol=2, max_f=100)
    r.walk_direct(7600, 4984, tol=2, max_f=100)
    if not r.wait_room(0x009F, "R", max_f=240, align_y=4984):
        raise TimeoutError("0x009E SE: failed to enter 0x009F (2nd pass)")

    r.walk_direct(7720, 4960, max_f=80, tol=3)
    r.lift_pot("U")
    r.walk_direct(7720, 4944, max_f=60, tol=3)
    r.lift_pot("U")
    r.walk_direct(7720, 4928, max_f=60, tol=3)
    r.lift_pot("U")
    r.walk_direct(7720, 4912, max_f=60, tol=3)
    for _ in range(120):
        if r.xy()[0] >= 7830:
            break
        r.step("R")
    r.step("D", 14)
    for _ in range(3):
        t = read_room_tiles(r.env.get_ram(), 0)
        if int(t[42, 20]) != 0x7D:
            break
        lx, _ = r.xy()
        if lx < 7838:
            r.step("R", 2)
        elif lx > 7842:
            r.step("L", 2)
        r.lift_pot("D")
    for _ in range(80):
        t = read_room_tiles(r.env.get_ram(), 0)
        if int(t[59, 15]) != 0xF1:
            break
        lx, ly = r.xy()
        r.step("D" if ly < 4932 else ("R" if lx < 7840 else "L"))
    r.walk_direct(7720, 4912, max_f=140, tol=4)
    r.walk_direct(7720, 5024, max_f=140, tol=3)
    r.lift_pot("D")
    r.walk_direct(7720, 5040, max_f=60, tol=3)
    r.lift_pot("D")
    r.walk_direct(7720, 5056, max_f=60, tol=3)
    r.step("-", 20)
    r.walk_direct(7800, 5066, max_f=140, tol=4)
    if not r.wait_room(0x00AF, "D", max_f=240, align_x=7800):
        raise TimeoutError("0x009F: failed to enter 0x00AF (2nd pass)")

    r.walk_direct(7824, 5184, max_f=100, tol=4)
    r.walk_direct(7824, 5276, max_f=120, tol=4)
    r.walk_direct(7744, 5276, max_f=140, tol=4)
    r.walk_direct(7724, 5240, max_f=100, tol=2)
    r.step("-", 18)
    if not r.wait_room(0x00AE, "L", max_f=240, align_y=5240):
        raise TimeoutError("0x00AF: failed to enter 0x00AE (2nd pass)")
    r.walk_direct(7516, 5240, tol=3)
    r.walk_direct(7516, 5180, tol=3)
    r.walk_direct(7496, 5180, tol=3)
    if not r.wait_room(0x008E, "U", max_f=360, align_x=7496):
        raise TimeoutError("0x00AE: failed to climb to 0x008E (2nd pass)")
    return "switch_bf_fairy_4f_loop_to_8e"


def leg_16_8e_loop_to_de(r: _Runner) -> str:
    """0x008E -> 0x007E -> 0x007F -> 0x005F -> 0x005E -> 0x007E SW -> 0x009E SE block drop -> 0x00BE SE -> 0x00CE -> 0x00DE."""
    r.astar_walk(7544, 4164, max_f=420, tol=4)
    if not r.wait_room(0x007E, "U", max_f=240, align_x=7544):
        raise TimeoutError("0x008E: failed to enter 0x007E (2nd pass)")
    r.walk_direct(7544, 3980, max_f=120, tol=4)
    r.astar_walk(7616, 3704, max_f=460, tol=4)
    r.step("-", 12)
    if not r.wait_room(0x007F, "R", max_f=360, align_y=3704):
        raise TimeoutError("0x007E NE: failed to enter 0x007F (2nd pass)")

    r.equip(ITEM_HOOKSHOT)
    r.walk_direct(7732, 3696, max_f=60, tol=1)
    r.step("R", 1)
    for _ in range(5):
        w = r.wram()
        if int(w[0x0DD0]) == 0 and int(w[0x0DD1]) == 0:
            break
        r.step("Y", 2)
        r.step("-", 36)
    for _ in range(5):
        if r.xy()[0] > 7840:
            break
        r.walk_direct(7766, 3696, max_f=60, tol=1)
        r.step("R", 1)
        r.step("Y", 2)
        r.step("-", 42)
    if r.xy()[0] <= 7840:
        raise TimeoutError(f"0x007F NW: failed Hookshot crossing (xy={r.xy()} hp={r.hp()})")
    r.step("D+R", 30)
    r.walk_direct(7880, 3772, max_f=120, tol=3)
    r.walk_direct(7800, 3772, max_f=120, tol=3)
    for _ in range(180):
        if r.xy()[1] > 3890 and int(r.wram()[0x11]) == 0:
            break
        r.step("D")

    def sx(slot: int) -> int:
        w = r.wram()
        return int(w[0x0D10 + slot]) | (int(w[0x0D30 + slot]) << 8)

    for _ in range(180):
        if sx(4) >= 7845:
            break
        r.step("-")
    r.walk_direct(7800, 3948, max_f=100, tol=2)
    r.walk_direct(7800, 3926, max_f=60, tol=2)
    for _ in range(180):
        if sx(5) >= 7820:
            break
        r.step("-")
    r.walk_direct(7800, 3952, max_f=60, tol=2)
    r.walk_direct(7756, 3952, max_f=80, tol=2)
    r.walk_direct(7756, 3928, max_f=60, tol=2)
    r.walk_direct(7744, 3900, max_f=100, tol=3)
    if not r.wait_room(0x005F, "U", max_f=360, align_x=7744):
        raise TimeoutError("0x007F SW: failed to climb to 0x005F (2nd pass)")

    r.step("D", 1)
    for _ in range(5):
        if int(r.wram()[0x0DD0]) == 0:
            break
        r.step("Y", 2)
        r.step("-", 34)
    r.walk_direct(7724, 2936, max_f=120, tol=2)
    if not r.wait_room(0x005E, "L", max_f=300, align_y=2936):
        raise TimeoutError("0x005F: failed to enter 0x005E SE (2nd pass)")

    def sy2() -> int:
        w = r.wram()
        return int(w[0x0D02]) | (int(w[0x0D22]) << 8)

    for _ in range(180):
        if sy2() >= 2970:
            break
        r.step("-")
    r.walk_direct(7504, 2944, max_f=140, tol=3)
    for _ in range(180):
        if r.xy()[0] < 7350 and int(r.wram()[0x11]) == 0:
            break
        r.step("L")
    for _ in range(100):
        if r.xy()[1] >= 2992 or r.hp() <= 0:
            break
        r.step("D+L")
    r.walk_direct(7240, 3008, max_f=100, tol=4)
    for _ in range(260):
        if int(r.wram()[0x0E83]) == 0x20:
            break
        r.step("-")
    r.walk_direct(7272, 3004, max_f=100, tol=4)
    r.walk_direct(7272, 2916, max_f=120, tol=4)
    r.walk_direct(7232, 2916, max_f=120, tol=2)
    r.step("-", 25)
    for _ in range(12):
        lx, _ = r.xy()
        if 7231 <= lx <= 7233:
            break
        r.step("R" if lx < 7232 else "L", 3)
        r.step("-", 12)
    for _ in range(200):
        w = r.wram()
        if r.room() == 0x007E and int(w[0x10]) == 0x07 and int(w[0x11]) == 0 and int(w[0x5D]) == 0:
            break
        r.step("D" if r.room() == 0x005E else "-")
    if r.room() != 0x007E:
        raise TimeoutError("0x005E SW: failed to descend to 0x007E SW (2nd pass)")

    # Drop normal hole -> 0x009E SW -> 0x009E SE west -> push block 71 RIGHT into hole -> drop into 0x00BE SE.
    r.walk_direct(7296, 4013, tol=4)
    r.walk_direct(7344, 3964, tol=4)
    if not r.wait_room(0x009E, "U", max_f=360):
        raise TimeoutError("0x007E SW: failed to drop to 0x009E SW")
    for _ in range(180):
        if r.xy()[0] > 7450 and int(r.wram()[0x11]) == 0:
            break
        r.step("R")
    r.walk_direct(7504, 4984, tol=1, max_f=120)
    r.step("R", 50)
    if not r.wait_room(0x00BE, "R", max_f=360, align_y=4984):
        raise TimeoutError("0x009E SE: failed to drop block 71 + Link into 0x00BE SE")

    # Lift pot 70 (46,50) revealing hold-down switch 23 23, push fallen block 71 DOWN onto switch -> 0x00CE.
    r.walk_direct(7516, 6000, tol=2, max_f=80)
    r.walk_direct(7516, 6024, tol=1, max_f=80)
    r.lift_pot("R")
    r.walk_direct(7516, 5984, tol=2, max_f=80)
    r.walk_direct(7536, 5984, tol=1, max_f=60)
    r.step("D", 45)
    r.step("-", 20)
    r.walk_direct(7568, 6008, tol=3, max_f=80)
    r.walk_direct(7568, 6064, tol=3, max_f=100)
    r.walk_direct(7544, 6084, tol=2, max_f=80)
    if not r.wait_room(0x00CE, "D", max_f=260, align_x=7544):
        raise TimeoutError("0x00BE SE: failed to open shutter and enter 0x00CE")

    # 0x00CE: magic pots -> pull statue 0x1C -> Hammer peg 77 -> lift hole pot 73 -> equip Fire Rod -> drop into 0x00DE!
    r.walk_direct(7544, 6248, tol=3, max_f=80)
    r.walk_direct(7488, 6248, tol=2, max_f=100)
    r.lift_pot("D")
    r.walk_direct(7472, 6248, tol=2, max_f=60)
    r.lift_pot("D")
    r.walk_direct(7488, 6276, tol=1, max_f=80)
    r.step("D+A", 14)
    for _ in range(180):
        st3 = [s for s in active_sprites(r.env) if s.slot == 3]
        if not st3 or st3[0].y <= 6252:
            break
        r.step("U+A", 1)
    r.step("-", 8)
    r.walk_direct(7468, 6232, tol=2, max_f=80)
    r.walk_direct(7468, 6264, tol=2, max_f=80)
    r.walk_direct(7488, 6264, tol=2, max_f=80)
    r.walk_direct(7488, 6288, tol=1, max_f=80)
    r.equip(ITEM_HAMMER)
    r.step("D", 3)
    r.step("Y", 2)
    r.step("-", 22)
    r.walk_direct(7488, 6304, tol=1, max_f=60)
    r.lift_pot("D")
    for _ in range(4):
        if int(r.wram()[0x0308]) == 0:
            break
        r.step("-", 8)
        r.step("A", 4)
        r.step("-", 12)
    r.equip(ITEM_FIRE_ROD)
    for _ in range(260):
        w = r.wram()
        if r.room() == 0x00DE and int(w[0x10]) == 0x07 and int(w[0x11]) == 0 and int(w[0x5D]) == 0:
            break
        r.step("D" if r.room() == 0x00CE else "-")
    if r.room() != 0x00DE:
        raise TimeoutError(f"0x00CE: failed to drop into 0x00DE Kholdstare (rm=0x{r.room():04X} xy={r.xy()})")
    return "block_drop_be_ce_to_de"


def _bounce(val: float, lo: float, hi: float) -> float:
    while val < lo or val > hi:
        if val < lo:
            val = lo + (lo - val)
        if val > hi:
            val = hi - (val - hi)
    return val


def _boss_state(r: _Runner) -> tuple[list[tuple[int, ...]], list[tuple[int, ...]], tuple[int, int] | None, tuple[int, int] | None]:
    w = r.wram()
    eyes, ice, heart, crystal = [], [], None, None
    for s in active_sprites(r.env):
        if s.state == 0:
            continue
        vx = _s8(int(w[0x0D50 + s.slot]))
        vy = _s8(int(w[0x0D40 + s.slot]))
        z = int(w[0x0F70 + s.slot])
        if s.sprite_type == 0xA2 and s.hp > 0:
            eyes.append((s.slot, s.ai_state, s.x, s.y, vx, vy, s.hp, s.hit_timer))
        elif s.sprite_type == 0xA4 and int(w[0x0DB0 + s.slot]) != 0 and int(w[0x0F00 + s.slot]) == 0:
            ice.append((s.x, s.y, z, vx, vy))
        elif s.sprite_type == 0xEA:
            heart = (s.x, s.y)
        elif s.sprite_type == 0xEF:
            crystal = (s.x, s.y)
    return eyes, ice, heart, crystal


def _future_min_dist(
    px: int, py: int, dx: int, dy: int,
    eyes: list[tuple[int, ...]], ice: list[tuple[int, ...]],
    horizon: int = 14, speed: float = 1.5,
) -> float:
    best = 999.0
    for t in range(1, horizon + 1):
        nx = max(7464.0, min(7624.0, px + dx * t * speed))
        ny = max(6710.0, min(6836.0, py + dy * t * speed))
        for _, _ai, ex, ey, vx, vy, _, _ in eyes:
            fx = _bounce(ex + (vx * t) / 16.0, 7464.0, 7624.0)
            fy = _bounce(ey + (vy * t) / 16.0, 6712.0, 6832.0)
            d = max(abs(nx - fx), abs(ny - fy))
            if d < best:
                best = d
        for ix, iy, z, ivx, ivy in ice:
            fx = ix + (ivx * t) / 16.0
            fy = iy + (ivy * t) / 16.0
            d = max(abs(nx - fx), abs(ny - fy))
            if 0 < z <= 64:
                d -= 6.0
            elif z > 64:
                d += 4.0
            if d < best:
                best = d
    return best


def _slash_dir(lx: int, ly: int, eyes: list[tuple[int, ...]]) -> str | None:
    best_d, best_n = None, 0
    for face in ("U", "D", "L", "R"):
        n = 0
        for _, ai, ex, ey, vx, vy, _hp, ht in eyes:
            if ai not in (0, 1) or ht != 0:
                continue
            fx = _bounce(ex + (vx * 4) / 16.0, 7464.0, 7624.0)
            fy = _bounce(ey + (vy * 4) / 16.0, 6712.0, 6832.0)
            dx, dy = fx - lx, fy - ly
            if face == "U" and abs(dx) <= 14 and -36 <= dy <= -18:
                n += 1
            elif face == "D" and abs(dx) <= 14 and 18 <= dy <= 36:
                n += 1
            elif face == "R" and abs(dy) <= 14 and 18 <= dx <= 36:
                n += 1
            elif face == "L" and abs(dy) <= 14 and -36 <= dx <= -18:
                n += 1
        if n > best_n:
            best_n, best_d = n, face
    return best_d


def _phase1_melt_shell(r: _Runner) -> None:
    """Wait for landing in 0x00DE and melt Kholdstare's shell (0xA3) with 8 Fire Rod shots."""
    for _ in range(180):
        w = r.wram()
        if int(w[0x10]) == 0x07 and int(w[0x11]) == 0 and int(w[0x5D]) == 0:
            break
        r.step("-", 1)
    for _ in range(1200):
        w = r.wram()
        sprs = active_sprites(r.env)
        shell = next((s for s in sprs if s.sprite_type == 0xA3 and s.state != 0 and s.hp > 0), None)
        if shell is None:
            return
        ice = [
            (s.x, s.y, int(w[0x0F70 + s.slot]))
            for s in sprs
            if s.sprite_type == 0xA4 and s.state != 0
            and int(w[0x0DB0 + s.slot]) != 0 and int(w[0x0F00 + s.slot]) == 0
        ]
        lx, ly = r.xy()
        spots = ((shell.x, shell.y + 40, "U"), (shell.x - 42, shell.y, "R"), (shell.x + 42, shell.y, "L"))

        def risk(tx: int, ty: int) -> int:
            return 999 if not ice else min(max(abs(ix - tx), abs(iy - ty)) for ix, iy, _ in ice)

        danger = any(
            (z > 16 and max(abs(ix - lx), abs(iy - ly)) <= 30)
            or (z <= 16 and max(abs(ix - lx), abs(iy - ly)) <= 22)
            for ix, iy, z in ice
        )
        fire_active = any(a.ancilla_type == 0x02 for a in active_ancillae(r.env))
        dx, dy = shell.x - lx, shell.y - ly
        aligned_u = abs(dx) <= 4 and 20 <= -dy <= 48
        aligned_lr = abs(dy) <= 4 and 24 <= abs(dx) <= 48
        if not danger and not fire_active and shell.hit_timer == 0 and (aligned_u or aligned_lr) and int(w[0xF36E]) >= 16:
            r.step("U" if aligned_u else ("R" if dx > 0 else "L"), 1)
            r.step("Y", 2)
            continue
        tx, ty, _ = max(spots, key=lambda sp: (min(risk(sp[0], sp[1]), 48), -abs(sp[0] - lx) - abs(sp[1] - ly)))
        if danger:
            cands = [(sp[0], sp[1]) for sp in spots] + [(7480, 6808), (7608, 6808), (7480, 6756), (7608, 6756)]
            tx, ty = max(cands, key=lambda c: risk(c[0], c[1]))
        acts = []
        if abs(tx - lx) > 2:
            acts.append("R" if tx > lx else "L")
        if abs(ty - ly) > 2:
            acts.append("D" if ty > ly else "U")
        if "U" in acts and abs(lx - shell.x) < 26 and ly <= shell.y + 32:
            acts.remove("U")
        r.step("+".join(acts) if acts else "-", 1)
    raise TimeoutError("0x00DE: failed to melt Kholdstare shell in Phase 1")


def _rollout_p2_chunk(
    env: Any, blob: bytes, n_frames: int, cfg: tuple[int, tuple[int, int], float, float, float],
) -> tuple[np.ndarray, bytes, float, bool, int, int]:
    env.em.set_state(blob)
    r = _Runner(env)
    target_idx, pocket_dir, slash_safe, safe_cap, pull_w = cfg
    min_hp = r.hp()
    while len(r.actions) < n_frames:
        w = r.wram()
        hp = r.hp()
        min_hp = min(min_hp, hp)
        if hp <= 0:
            break
        if int(w[0x10]) != 0x07 or int(w[0x11]) != 0x00:
            r.step("-", 1)
            continue
        eyes, ice, _, _ = _boss_state(r)
        if not eyes:
            break
        lx, ly = r.xy()
        face = _slash_dir(lx, ly, eyes)
        still_safe = _future_min_dist(lx, ly, 0, 0, eyes, ice, horizon=13, speed=0.0)
        if face is not None and still_safe >= slash_safe and int(w[0x5D]) == 0 and int(w[0x3C]) == 0:
            r.step(face, 1)
            r.step("B", 2)
            r.step("-", 9)
            continue
        vuln = [e for e in eyes if e[1] in (0, 1)]
        target = sorted(vuln, key=lambda e: (e[6], abs(e[2] - lx) + abs(e[3] - ly)))[target_idx % len(vuln)] if vuln else None
        best_act, best_score = "-", -1e9
        for name, dx, dy in _MOVES:
            nx, ny = lx + dx * 2, ly + dy * 2
            md = _future_min_dist(lx, ly, dx, dy, eyes, ice, horizon=14, speed=1.5)
            sc = min(md, safe_cap) * 20.0 - (max(0.0, 24.0 - md) * 160.0)
            ex10, ey10 = lx + dx * 12, ly + dy * 12
            if ex10 < _MIN_X:
                sc -= (_MIN_X - ex10) * 10.0
            if ex10 > _MAX_X:
                sc -= (ex10 - _MAX_X) * 10.0
            if ey10 < _MIN_Y:
                sc -= (_MIN_Y - ey10) * 10.0
            if ey10 > _MAX_Y:
                sc -= (ey10 - _MAX_Y) * 10.0
            if target is not None and md >= 24.0:
                tx = _bounce(target[2] + (target[4] * 5) / 16.0, _MIN_X + 10, _MAX_X - 10)
                ty = _bounce(target[3] + (target[5] * 5) / 16.0, _MIN_Y + 10, _MAX_Y - 10)
                ptx = max(_MIN_X, min(_MAX_X, tx + pocket_dir[0]))
                pty = max(_MIN_Y, min(_MAX_Y, ty + pocket_dir[1]))
                sc -= (abs(nx - ptx) + abs(ny - pty)) * pull_w
            if sc > best_score:
                best_score, best_act = sc, name
        r.step(best_act, 1)
    eyes, _, _, _ = _boss_state(r)
    rem_hp = sum(e[6] for e in eyes)
    hp_now = r.hp()
    score = -1e9 if hp_now <= 0 else (hp_now * 50.0 + min_hp * 20.0 - rem_hp * 18.0 - len(eyes) * 40.0)
    return r.tape(), bytes(env.em.get_state()), score, (len(eyes) == 0 and hp_now > 0), hp_now, rem_hp


def _solve_kholdstare_tape(start_blob: bytes) -> np.ndarray:
    """Solve Kholdstare Phase 1-3 in an isolated emulator process and return pure SNES-12 tape."""
    scratch = make_alttp_env("NONE")
    try:
        scratch.reset()
        scratch.em.set_state(start_blob)
        r1 = _Runner(scratch)
        _phase1_melt_shell(r1)
        tapes: list[np.ndarray] = [r1.tape()]

        cur_blob = bytes(scratch.em.get_state())
        done_p2 = False
        for _ in range(55):
            best = max(
                (_rollout_p2_chunk(scratch, cur_blob, 110, cfg) for cfg in _CHUNK_CFGS),
                key=lambda item: item[2],
            )
            tapes.append(best[0])
            cur_blob = best[1]
            if best[3]:
                done_p2 = True
                break
            if best[4] <= 0:
                raise TimeoutError("0x00DE: Link died during Kholdstare Phase 2")
        if not done_p2:
            raise TimeoutError("0x00DE: Kholdstare eyes not defeated within chunk budget")

        scratch.em.set_state(cur_blob)
        r3 = _Runner(scratch)
        reached_ow = False
        for f in range(6000):
            w = r3.wram()
            mode, sub = int(w[0x10]), int(w[0x11])
            if (
                int(w[0x1B]) == 0
                and bool(w[0xF3CA])
                and int(w[0x8A]) == 0x75
                and mode == 0x09
                and sub == 0x00
                and (int(w[0xF37A]) & CRYSTAL_5_MASK) == CRYSTAL_5_MASK
            ):
                reached_ow = True
                break
            if mode == 0x0E:
                r3.step("A" if (f % 6) < 2 else ("B" if (f % 6) == 3 else "-"), 1)
                continue
            if mode != 0x07 or sub != 0x00:
                r3.step("-", 1)
                continue
            _, _, heart, crystal = _boss_state(r3)
            lx, ly = r3.xy()
            tx, ty = heart if heart is not None else (crystal if crystal is not None else (7544, 6782))
            acts = []
            if abs(tx - lx) > 2:
                acts.append("R" if tx > lx else "L")
            if abs(ty - ly) > 2:
                acts.append("D" if ty > ly else "U")
            r3.step("+".join(acts) if acts else "-", 1)
        if not reached_ow:
            w = r3.wram()
            raise TimeoutError(
                f"0x00DE P3: failed to reach OW 0x75 (rm=0x{r3.room():04X} scr=0x{int(w[0x8A]):02X} "
                f"c5=0x{int(w[0xF37A]):02X} mode=0x{int(w[0x10]):02X} sub=0x{int(w[0x11]):02X})"
            )
        tapes.append(r3.tape())
    finally:
        scratch.close()
    return np.concatenate([t for t in tapes if len(t) > 0], axis=0).astype(np.int8, copy=False)


def play_leg_17_kholdstare_to_ow75(session: Any) -> tuple[str, int]:
    """Solve Kholdstare (0x00DE) -> Heart Container -> Crystal 5 -> OW 0x75 cleanly and commit pure SNES-12 tape."""
    sess = _compat(session)
    start_blob = bytes(sess.env.em.get_state())
    with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as pool:
        full_tape = pool.submit(_solve_kholdstare_tape, start_blob).result()
    for row in full_tape:
        sess.step(row)
    return "kholdstare_crystal5_to_ow75", int(len(full_tape))
