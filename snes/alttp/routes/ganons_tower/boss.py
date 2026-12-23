"""Clean NMG boss controllers for Ganon's Tower + Ganon + Triforce/Credits.

All controllers operate strictly via SNES-12 inputs and read-only WRAM
inspection (zero RAM writes, zero state loads during replay, zero deaths,
no opposing D-pad).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from typing import Any

import numpy as np

from alttp.primitives import active_sprites
from alttp.ram import wram_index
from alttp.routes.runtime import chord, dir_chord as _dir_chord, make_alttp_env, steer_xy, u16 as _u16

ITEM_BOW, ITEM_HOOKSHOT, ITEM_FIRE_ROD, ITEM_LAMP = 1, 3, 6, 11


def _steer_xy(dx: int, dy: int, dead: int = 2) -> np.ndarray:
    return steer_xy(dx, dy, dead)


def fight_armos_knights_2(r: Any) -> str:
    """0x001C: Defeat 6x Armos Knights 2 (0x53) cleanly with Silver Arrows."""
    r.wait_settled(max_f=180)
    r.equip(ITEM_BOW)
    shoot_cd = 0
    for f in range(3200):
        w = r.wram()
        if int(w[0x10]) == 0x12 or int(w[0xF36D]) <= 0:
            raise TimeoutError("0x001C Armos Knights 2: died")
        if int(w[0x11]) != 0:
            r.step("-")
            continue
        if shoot_cd > 0:
            shoot_cd -= 1
        knights = [
            s for s in active_sprites(r.env)
            if int(s.sprite_type) == 0x53 and int(w[0x0DD0 + s.slot]) == 9 and 0 < int(s.hp) < 200
        ]
        if not knights:
            r.step("-", 45)
            return f"armos2_arrows_{f}f"
        lx, ly = r.xy()
        # Safe center-south kiting box on ice floor [6440..6600] x [768..944]
        near = [k for k in knights if abs(int(k.x) - lx) < 34 and abs(int(k.y) - ly) < 34]
        if near:
            k = min(near, key=lambda s: abs(int(s.x) - lx) + abs(int(s.y) - ly))
            tx = 6444 if int(k.x) > 6520 else 6596
            ty = 940 if int(k.y) < 860 else 792
            r.step(_steer_xy(tx - lx, ty - ly, dead=3))
            continue
        t = min(knights, key=lambda s: (int(s.hp), abs(int(s.x) - lx) + abs(int(s.y) - ly)))
        dx, dy = int(t.x) - lx, int(t.y) - ly
        if shoot_cd == 0 and int(w[0xF377]) > 0 and (abs(dx) <= 10 or abs(dy) <= 10):
            if abs(dx) <= 10:
                want = 2 if dy > 0 else 0
                if int(w[0x2F]) != want:
                    r.step("D" if dy > 0 else "U", 2)
                else:
                    r.step("Y", 2)
                    shoot_cd = 20
            else:
                want = 6 if dx > 0 else 4
                if int(w[0x2F]) != want:
                    r.step("R" if dx > 0 else "L", 2)
                else:
                    r.step("Y", 2)
                    shoot_cd = 20
        elif int(w[0xF377]) > 0:
            # Align closer axis at safe distance
            if abs(dx) < abs(dy):
                tx = max(6440, min(6600, int(t.x)))
                ty = max(784, min(944, int(t.y) + (60 if ly >= int(t.y) else -60)))
            else:
                tx = max(6440, min(6600, int(t.x) + (60 if lx >= int(t.x) else -60)))
                ty = max(784, min(944, int(t.y)))
            r.step(_steer_xy(tx - lx, ty - ly, dead=3))
        else:
            if max(abs(dx), abs(dy)) <= 28:
                r.step(_dir_chord(dx, dy), 2)
                r.step("B", 2)
                r.step("-", 8)
            else:
                r.step(_steer_xy(int(t.x) - lx, int(t.y) - ly, dead=3))
    raise TimeoutError(f"0x001C Armos Knights 2: timed out (hp={r.hp()})")


def fight_lanmolas_2(r: Any) -> str:
    """0x006C BL: Defeat 3x Lanmolas 2 (0x54) cleanly with 9-way dodge + Gold Sword."""
    for f in range(3600):
        w = r.wram()
        if int(w[0x10]) == 0x12 or int(w[0xF36D]) <= 0:
            raise TimeoutError("0x006C Lanmolas 2: died")
        if int(w[0x11]) != 0:
            r.step("-")
            continue
        worms = [
            (s.slot, int(s.x), int(s.y), int(s.hp), int(w[0x0D80 + s.slot]), int(w[0x0F70 + s.slot]))
            for s in active_sprites(r.env)
            if int(s.sprite_type) == 0x54 and int(w[0x0DD0 + s.slot]) == 9 and 0 < int(s.hp) < 200
        ]
        if not worms:
            for _ in range(40):
                if r.hp() <= 0:
                    raise TimeoutError("0x006C Lanmolas 2: died after final kill")
                lx, ly = r.xy()
                rocks = [s for s in active_sprites(r.env) if int(s.sprite_type) == 0x55 and abs(int(s.x) - lx) < 32 and abs(int(s.y) - ly) < 32]
                r.step(_steer_xy(lx - int(rocks[0].x), ly - int(rocks[0].y), dead=1) if rocks else "-")
            return f"lanmolas2_sword_{f}f"
        lx, ly = r.xy()
        haz = [(int(s.x), int(s.y), 30.0) for s in active_sprites(r.env) if int(s.sprite_type) == 0x55]
        for wm in worms:
            if wm[5] <= 18:
                haz.append((wm[1], wm[2], 22.0))
        vuln = [wm for wm in worms if wm[4] in (2, 3) and wm[5] <= 14]
        t = min(vuln or worms, key=lambda wm: (wm[3], abs(wm[1] - lx) + abs(wm[2] - ly)))
        dx, dy = t[1] - lx, t[2] - ly
        dist = max(abs(dx), abs(dy))
        rock_close = any(((hx - lx) ** 2 + (hy - ly) ** 2) ** 0.5 < 28 for hx, hy, wt in haz if wt > 25)
        if not rock_close and t[4] in (2, 3) and t[5] <= 14 and 18 <= dist <= 34:
            r.step(_dir_chord(dx, dy), 1)
            r.step("B", 2)
            r.step("-", 5)
            continue
        tx = max(6184, min(6344, t[1] + (-28 if lx < t[1] else 28)))
        ty = max(3384, min(3520, t[2]))
        best_a, best_sc = "-", -1e9
        for name, mdx, mdy in (("-", 0, 0), ("U", 0, -1), ("D", 0, 1), ("L", -1, 0), ("R", 1, 0), ("U+L", -1, -1), ("U+R", 1, -1), ("D+L", -1, 1), ("D+R", 1, 1)):
            nx, ny = lx + mdx * 8, ly + mdy * 8
            if not (6180 <= nx <= 6352 and 3380 <= ny <= 3524):
                continue
            sc = -0.4 * (abs(tx - nx) + abs(ty - ny))
            for hx, hy, wt in haz:
                d = ((hx - nx) ** 2 + (hy - ny) ** 2) ** 0.5
                rad = 36 if wt > 25 else 24
                if d < rad:
                    sc -= (rad - d) * wt
            if sc > best_sc:
                best_sc, best_a = sc, name
        r.step(best_a)
    raise TimeoutError(f"0x006C Lanmolas 2: timed out (hp={r.hp()})")


def fight_moldorm_2(r: Any) -> str:
    """0x004D: Defeat Moldorm 2 (0x09) inside safe inner box using $1FC00 tail ring buffer."""
    xlo, xhi, ylo, yhi = 6836, 6972, 2252, 2292
    slash_cd = 0
    for f in range(3600):
        w = r.wram()
        if int(w[0x10]) == 0x12 or int(w[0xF36D]) <= 0:
            raise TimeoutError("0x004D Moldorm 2: died")
        if r.room() != 0x004D:
            raise TimeoutError(f"0x004D Moldorm 2: fell off platform into rm=0x{r.room():04X}")
        if int(w[0x11]) != 0:
            r.step("-")
            continue
        if slash_cd > 0:
            slash_cd -= 1
        bosses = [
            s for s in active_sprites(r.env)
            if int(s.sprite_type) == 0x09 and int(w[0x0DD0 + s.slot]) == 9 and 0 < int(s.hp) < 200
        ]
        if not bosses:
            return f"moldorm2_0dmg_{f}f"
        b = bosses[0]
        hx, hy = int(b.x), int(b.y)
        full = r.env.get_ram()
        idx = (int(w[0x0E80 + b.slot]) - 0x30) & 0x7F
        tx = int(full[wram_index(0x1FC00 + idx)]) | (int(full[wram_index(0x1FC80 + idx)]) << 8)
        ty = int(full[wram_index(0x1FD00 + idx)]) | (int(full[wram_index(0x1FD80 + idx)]) << 8)
        lx, ly = r.xy()
        dist_h = ((hx - lx) ** 2 + (hy - ly) ** 2) ** 0.5
        dist_t = ((tx - lx) ** 2 + (ty - ly) ** 2) ** 0.5
        if dist_h < 30:
            gx = max(xlo, min(xhi, lx + (36 if lx >= hx else -36)))
            gy = max(ylo, min(yhi, ly + (24 if ly >= hy else -24)))
            r.step(_steer_xy(gx - lx, gy - ly, dead=2))
        elif dist_t <= 22 and slash_cd == 0:
            r.step(_dir_chord(tx - lx, ty - ly), 1)
            r.step("B", 2)
            slash_cd = 10
        else:
            gx = max(xlo, min(xhi, tx))
            gy = max(ylo, min(yhi, ty))
            r.step(_steer_xy(gx - lx, gy - ly, dead=2))
    raise TimeoutError(f"0x004D Moldorm 2: timed out (hp={r.hp()})")


def _s8(v: int) -> int:
    return v - 256 if v >= 128 else v


def _reflect_agahnim2_ball(env: Any, ball_slot: int, faces: tuple[str, ...]) -> list[np.ndarray] | None:
    """Planning lookahead finding a 0-damage sword swing that reflects ``ball_slot`` (and prefers hitting slot 0)."""
    blob = bytes(env.em.get_state())
    r0 = env.data.memory.blocks[0x7E0000]
    hp0, bhp0 = int(r0[0xF36D]), int(r0[0x0E50 + 0])
    vx0, vy0 = _s8(int(r0[0x0D50 + ball_slot])), _s8(int(r0[0x0D40 + ball_slot]))
    fallback: list[np.ndarray] | None = None
    try:
        for seq in ([chord("B")], *([chord(f), chord("B")] for f in faces)):
            env.em.set_state(blob)
            ok = True
            for act in seq:
                env.em.set_button_mask(act, 0); env.em.step()
                if int(env.data.memory.blocks[0x7E0000][0xF36D]) < hp0:
                    ok = False; break
            if not ok:
                continue
            reversed_ok = False
            for k in range(72):
                env.em.set_button_mask(chord("-"), 0); env.em.step()
                r = env.data.memory.blocks[0x7E0000]
                if int(r[0xF36D]) < hp0:
                    ok = False; break
                if int(r[0x0E50 + 0]) < bhp0:
                    return list(seq)
                if k == 8 and int(r[0x0DD0 + ball_slot]) != 0 and int(r[0x0E20 + ball_slot]) == 0x7B:
                    if _s8(int(r[0x0D50 + ball_slot])) * vx0 + _s8(int(r[0x0D40 + ball_slot])) * vy0 < -200:
                        reversed_ok = True
            if ok and reversed_ok and fallback is None:
                fallback = list(seq)
        return fallback
    finally:
        env.em.set_state(blob)


def _safe_move_agahnim2(env: Any, pref_act: np.ndarray, tx: int, ty: int, horizon: int = 12) -> np.ndarray:
    """Pick a 0-damage movement action (preferring ``pref_act``) via short planning lookahead."""
    blob = bytes(env.em.get_state())
    r0 = env.data.memory.blocks[0x7E0000]
    hp0 = int(r0[0xF36D])
    cands = [pref_act] + [chord(c) for c in ("-", "U", "D", "L", "R", "U+L", "U+R", "D+L", "D+R")]
    best_act, best_sc = pref_act, -1e9
    try:
        for idx, act in enumerate(cands):
            env.em.set_state(blob)
            ok = True
            for _ in range(horizon):
                env.em.set_button_mask(act, 0); env.em.step()
                r = env.data.memory.blocks[0x7E0000]
                if int(r[0xF36D]) < hp0 or int(r[0x10]) == 0x12:
                    ok = False; break
            if ok:
                if idx == 0:
                    return act
                r = env.data.memory.blocks[0x7E0000]
                nx, ny = _u16(r, 0x22), _u16(r, 0x20)
                sc = -(abs(tx - nx) + abs(ty - ny))
                if sc > best_sc:
                    best_sc, best_act = sc, act
        return best_act
    finally:
        env.em.set_state(blob)


def fight_agahnim_2(r: Any) -> str:
    """0x000D: Defeat Agahnim 2 (real slot 0) -> Flute Bird cutscene -> OW 0x5B Pyramid."""
    r.walk_direct(6776, 404, max_f=120, tol=3)
    r.advance_dialogue(max_f=420)
    swing_cd = 0
    for f in range(12000):
        w = r.wram()
        m, sub = int(w[0x10]), int(w[0x11])
        if m == 0x12 or int(w[0xF36D]) <= 0:
            raise TimeoutError(f"0x000D Agahnim 2: died at f={f} ahp={int(w[0x0E50])} xy={r.xy()}")
        # Arrived on Dark World Pyramid OW 0x5B with control!
        if m == 0x09 and sub == 0 and int(w[0x8A]) == 0x5B and int(w[0x1B]) == 0:
            return f"agahnim2_to_ow5b_{f}f"
        if m == 0x0E and sub == 2:
            r.step("A" if f % 4 == 0 else "-")
            continue
        if m != 0x07 or sub != 0:
            r.step("-")
            continue
        if swing_cd > 0:
            swing_cd -= 1
        # Real Agahnim 2 is slot 0 (0x7A); once slot 0 state != 9 or hp == 0, wait for Flute Bird cutscene!
        if int(w[0x0DD0 + 0]) != 9 or int(w[0x0E50 + 0]) <= 0:
            r.step("-")
            continue
        lx, ly = r.xy()
        ax = int(w[0x0D10 + 0]) | (int(w[0x0D30 + 0]) << 8)
        ay = int(w[0x0D00 + 0]) | (int(w[0x0D20 + 0]) << 8)
        sprs = active_sprites(r.env)
        # Scan active 0x7B yellow reflectable balls ($0D80 == 0)
        if swing_cd == 0:
            balls = [
                s for s in sprs
                if int(s.sprite_type) == 0x7B and int(w[0x0D80 + s.slot]) == 0
                and ((lx - int(s.x)) * _s8(int(w[0x0D50 + s.slot])) + (ly - int(s.y)) * _s8(int(w[0x0D40 + s.slot]))) > 0
            ]
            for ball in sorted(balls, key=lambda b: max(abs(int(b.x) - lx), abs(int(b.y) - ly))):
                bdx, bdy = int(ball.x) - lx, int(ball.y) - ly
                if max(abs(bdx), abs(bdy)) <= 36:
                    pref = _dir_chord(bdx, bdy)
                    swing = _reflect_agahnim2_ball(r.env, int(ball.slot), tuple(dict.fromkeys((pref, "U", "L", "R", "D"))))
                    if swing is not None:
                        for act in swing:
                            r.step(act)
                        swing_cd = 12
                        break
            if swing_cd == 12:
                continue
        # Stand ~56px from Real Agahnim 2 (biasing toward center), protected by 24f 0-damage lookahead!
        tx = max(6724, min(6828, ax))
        ty = max(324, min(426, ay + 56 if ay < 378 else ay - 56))
        pref_act = _steer_xy(tx - lx, ty - ly, dead=3)
        act = _safe_move_agahnim2(r.env, pref_act, tx, ty, horizon=24)
        r.step(act)
    raise TimeoutError(f"0x000D Agahnim 2: timed out waiting for OW 0x5B (m=0x{int(r.wram()[0x10]):02X})")


# ---------------------------------------------------------------------------
# Ganon (0x0000) + Triforce (0x19) + Credits (0x1A) — 4-Stage Reactive Race
# ---------------------------------------------------------------------------


def _ganon_stage_worker(args: tuple[bytes, int, tuple[Any, ...]]) -> dict[str, Any]:
    """Run one deterministic reactive Ganon stage from ``state_bytes`` (no RAM writes)."""
    state_bytes, stage, cfg = args
    env = make_alttp_env("NONE")
    env.reset()
    env.em.set_state(state_bytes)
    acts: list[np.ndarray] = []

    def wram() -> bytes | bytearray:
        return env.data.memory.blocks[0x7E0000]

    def xy() -> tuple[int, int]:
        r = wram()
        return _u16(r, 0x22), _u16(r, 0x20)

    def step(c: str | np.ndarray = "-", n: int = 1) -> None:
        row = chord(c) if isinstance(c, str) else np.asarray(c, dtype=np.int8)
        for _ in range(n):
            env.step(row)
            acts.append(row)

    def equip(item_id: int) -> None:
        if int(wram()[0x0202]) == item_id:
            return
        for _ in range(12):
            step("ST", 2)
            for _ in range(42):
                step("-", 1)
                r = wram()
                if int(r[0x10]) == 0x0E and int(r[0x11]) == 1:
                    break
            if int(wram()[0x10]) == 0x0E and int(wram()[0x11]) == 1:
                break
        step("-", 12)
        for _ in range(24):
            if int(wram()[0x0202]) == item_id:
                break
            step("R", 2)
            step("-", 6)
        for _ in range(4):
            step("ST", 2)
            for _ in range(55):
                step("-", 1)
                r = wram()
                if int(r[0x10]) in (0x07, 0x09) and int(r[0x11]) == 0:
                    return

    def walk(tx: int, ty: int, max_f: int = 120, tol: int = 2) -> None:
        for wf in range(max_f):
            r = wram()
            if int(r[0x10]) == 0x12 or int(r[0xF36D]) <= 0 or _u16(r, 0xA0) != 0x0000:
                return
            if int(r[0x10]) == 0x0E and int(r[0x11]) == 2:
                step("A" if wf % 4 == 0 else "-")
                continue
            if int(r[0x11]) != 0:
                step("-")
                continue
            lx, ly = xy()
            if abs(lx - tx) <= tol and abs(ly - ty) <= tol:
                return
            step(_steer_xy(tx - lx, ty - ly, dead=tol))

    def light_torches() -> None:
        w = wram()
        if int(w[0xF36E]) >= 64 or (int(w[0xF36E]) >= 32 and int(w[0x0E50]) <= 48):
            equip(ITEM_FIRE_ROD)
            walk(384, 194, 140, 2)
            step("L", 2); step("Y", 2); step("-", 18)
            if int(wram()[0x045A]) < 3:
                step("R", 2); step("Y", 2); step("-", 18)
            walk(384, 150, 80, 4)
        else:
            # $045A is 1 when both torches are out, 2 when one is lit, 3 when both are lit.
            # Verified 0-damage coords inside torch collision bounds: (312, 192) L and (440, 192) R.
            equip(ITEM_LAMP)
            if int(wram()[0x045A]) < 3 and int(wram()[0xF36E]) >= 4:
                walk(312, 192, 140, 2)
                step("L", 2); step("Y", 2); step("-", 8)
            if int(wram()[0x045A]) < 3 and int(wram()[0xF36E]) >= 4:
                walk(440, 192, 160, 2)
                step("R", 2); step("Y", 2); step("-", 8)
            walk(384, 148, 90, 4)
        equip(ITEM_BOW)

    def collect_hazards(r: bytes | bytearray, ignore_p2_sparks: bool) -> list[tuple[int, int, float, float]]:
        out = []
        for i in range(1, 16):
            if int(r[0x0DD0 + i]) != 9 or int(r[0x0E20 + i]) == 0xD6:
                continue
            if ignore_p2_sparks and int(r[0x0E20 + i]) == 0xC9 and int(r[0x0D80 + i]) == 0:
                continue
            hx = int(r[0x0D10 + i]) | (int(r[0x0D30 + i]) << 8)
            hy = int(r[0x0D00 + i]) | (int(r[0x0D20 + i]) << 8)
            if 250 < hx < 530 and 15 < hy < 260:
                vx = int(r[0x0D50 + i]); vx = vx - 256 if vx >= 128 else vx
                vy = int(r[0x0D40 + i]); vy = vy - 256 if vy >= 128 else vy
                out.append((hx, hy, vx / 16.0, vy / 16.0))
        return out

    def dodge_step(
        lx: int, ly: int, tx_g: int, ty_g: int, gcx: int, gcy: int,
        hazards: list[tuple[int, int, float, float]],
        bounds: tuple[int, int, int, int], pull: float, r1: int, gd_lim: int,
    ) -> None:
        xlo, xhi, ylo, yhi = bounds
        best_c, best_sc = "-", -1e9
        for c, mx, my in (
            ("-", 0, 0), ("U", 0, -1), ("D", 0, 1), ("L", -1, 0), ("R", 1, 0),
            ("U+L", -1, -1), ("U+R", 1, -1), ("D+L", -1, 1), ("D+R", 1, 1),
        ):
            nx, ny = lx + mx * 6, ly + my * 6
            if not (xlo <= nx <= xhi and ylo <= ny <= yhi):
                continue
            sc = -(((nx - tx_g) ** 2 + (ny - ty_g) ** 2) ** 0.5) * pull
            for hx, hy, hvx, hvy in hazards:
                for t in (0, 4, 9, 15):
                    px, py = hx + hvx * t, hy + hvy * t
                    d = ((nx - px) ** 2 + (ny - py) ** 2) ** 0.5
                    if d < r1:
                        sc -= (r1 - d) * 85.0
                    elif d < r1 + 12:
                        sc -= (r1 + 12 - d) * 8.0
            gd = ((nx - gcx) ** 2 + (ny - gcy) ** 2) ** 0.5
            if gd < gd_lim:
                sc -= (gd_lim - gd) * 45.0
            if sc > best_sc:
                best_sc, best_c = sc, c
        step(best_c)

    ok = False
    min_hp = int(wram()[0xF36D])
    shoot_cd = slash_cd = relight_cd = 0

    wait0 = int(cfg[0])
    if wait0 > 0:
        step("-", wait0)
    if stage == 1:
        walk(383, 102, 120, 3)

    max_frames = 5500 if stage < 4 else 14000
    for f in range(max_frames):
        r = wram()
        m, sub = int(r[0x10]), int(r[0x11])
        hp = int(r[0xF36D])
        min_hp = min(min_hp, hp)
        if m == 0x12 or hp <= 0:
            break
        if stage in (4, 5, 6) and m == 0x19:
            ok = True
            break
        if m == 0x0E and sub == 2:
            step("A" if f % 4 == 0 else "-")
            continue
        if sub != 0:
            step("-")
            continue
        if _u16(r, 0xA0) != 0x0000:
            if _u16(r, 0xA0) == 0x0010 or m == 0x09:
                break
            step("U")
            continue
        if shoot_cd > 0: shoot_cd -= 1
        if slash_cd > 0: slash_cd -= 1
        if relight_cd > 0: relight_cd -= 1

        g_st, g_hp, g_ai = int(r[0x0DD0]), int(r[0x0E50]), int(r[0x0D80])
        if stage == 1 and g_hp <= 208:
            ok = True
            break
        if stage == 2 and g_ai >= 12:
            ok = True
            break
        if stage == 3 and g_ai >= 17:
            ok = True
            break
        if stage == 4 and g_hp <= 72 and g_ai != 19:
            ok = True
            break
        if stage == 5 and g_hp <= 24 and g_ai != 19:
            ok = True
            break

        lx, ly = xy()
        if g_st == 0:
            step("L" if lx > 379 else ("R" if lx < 373 else "U"))
            continue
        if g_st != 9:
            step("-")
            continue

        gx = int(r[0x0D10]) | (int(r[0x0D30]) << 8)
        gy = int(r[0x0D00]) | (int(r[0x0D20]) << 8)
        gcx, gcy = gx + 12, gy + 8

        if stage in (4, 5, 6) and g_ai == 19:
            ax, ay = gx + 4, gy + 0
            dx, dy = ax - lx, ay - ly
            can_x, can_y = 312 <= ax <= 444, 60 <= ay <= 182
            if shoot_cd == 0 and (abs(dx) <= 6 or abs(dy) <= 6):
                if abs(dy) <= 6:
                    want = 6 if (gx - lx) > 0 else 4
                    if int(r[0x2F]) != want:
                        step("R" if want == 6 else "L", 2)
                    else:
                        step("Y", 2)
                        shoot_cd = 22
                else:
                    want = 2 if (gy - ly) > 0 else 0
                    if int(r[0x2F]) != want:
                        step("D" if want == 2 else "U", 2)
                    else:
                        step("Y", 2)
                        shoot_cd = 22
            else:
                if can_y and (not can_x or abs(dy) <= abs(dx)):
                    tx, ty = max(316, min(440, lx)), ay
                elif can_x:
                    tx, ty = ax, max(64, min(174, ly))
                else:
                    tx, ty = max(316, min(440, ax)), max(64, min(174, ay))
                step(_steer_xy(tx - lx, ty - ly, dead=2))
            continue

        need_mp = 4 if int(r[0x045A]) == 2 else 8
        if stage in (4, 5, 6) and int(r[0x045A]) < 3 and relight_cd == 0 and int(r[0xF36E]) >= need_mp and (gy < 150 or abs(gx - 384) > 55):
            light_torches()
            relight_cd = 80
            continue

        if stage == 3 and g_ai in (15, 16):
            step(_steer_xy(384 - lx, 120 - ly, dead=4))
            continue

        hazards = collect_hazards(r, ignore_p2_sparks=(stage == 2 and g_ai == 7))
        if stage in (1, 2):
            bounds = (296, 464, 44, 190)
            invuln = (g_hp <= 160) or g_ai in (5, 10, 11)
            s_off = int(cfg[1])
            tx_atk = max(bounds[0], min(bounds[1], gx + 12))
            ty_atk = max(bounds[2], min(bounds[3], (gy + s_off) if gy < 120 else (gy - 20)))
            min_hd = min((((lx - hx) ** 2 + (ly - hy) ** 2) ** 0.5 for hx, hy, _, _ in hazards), default=999.0)
            if not invuln and abs(tx_atk - lx) <= 14 and abs(ty_atk - ly) <= 14 and f % 6 < 2 and min_hd >= 20:
                a = np.zeros(12, dtype=np.int8)
                a[4 if gy < 120 else 5] = 1
                a[0] = 1
                step(a)
                continue
            tx_g, ty_g = (384, 120) if invuln else (tx_atk, ty_atk)
            pull = (0.0 if g_ai in (8, 9) else 0.6) if invuln else float(cfg[2])
            dodge_step(lx, ly, tx_g, ty_g, gcx, gcy, hazards, bounds, pull, int(cfg[3]), 20)
        else:
            bounds = (316, 440, 64, 176)
            invuln = (stage in (4, 5, 6) and int(r[0x045A]) < 3) or g_ai in (5, 10, 11)
            dx, dy = (gx + 12) - lx, (gy + 12) - ly
            gdist = (dx * dx + dy * dy) ** 0.5
            if not invuln and gdist <= int(cfg[1]) and slash_cd == 0 and (stage in (4, 5, 6) or g_ai == 12):
                step(_dir_chord(dx, dy), 1)
                step("B", 2)
                slash_cd = 10
                continue
            tx_g, ty_g = (384, 120) if invuln else (max(bounds[0], min(bounds[1], gx + 12)), max(bounds[2], min(bounds[3], gy + 12)))
            dodge_step(lx, ly, tx_g, ty_g, gcx, gcy, hazards, bounds, 0.5 if invuln else float(cfg[2]), int(cfg[3]), int(cfg[4]))

    w_end = wram()
    final_hp = int(w_end[0xF36D])
    end_info = (
        f"m=0x{int(w_end[0x10]):02X} rm=0x{_u16(w_end,0xA0):04X} "
        f"xy=({_u16(w_end,0x22)},{_u16(w_end,0x20)}) hp={final_hp} "
        f"mag={int(w_end[0xF36E])} arr={int(w_end[0xF377])} "
        f"ghp={int(w_end[0x0E50])} gai={int(w_end[0x0D80])} t={int(w_end[0x045A])}"
    )
    end_state = bytes(env.em.get_state()) if ok else b""
    env.close()
    tape = np.stack(acts, axis=0) if acts else np.zeros((0, 12), dtype=np.int8)
    return {"ok": ok, "hp": final_hp, "min_hp": min_hp, "frames": int(len(tape)), "tape": tape, "state": end_state, "cfg": cfg, "end_info": end_info}


def _race_ganon_stage(state_bytes: bytes, stage: int, cfgs: list[tuple[Any, ...]], jobs: int) -> dict[str, Any]:
    work = [(state_bytes, stage, c) for c in cfgs]
    if jobs <= 1 or len(work) <= 1:
        results = [_ganon_stage_worker(w) for w in work]
    else:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=min(jobs, 4), mp_context=ctx) as ex:
            results = list(ex.map(_ganon_stage_worker, work))
    winners = [res for res in results if res["ok"]]
    if not winners:
        sample = "; ".join(f"{r['cfg']}:{r['frames']}f({r['end_info']})" for r in results[:4])
        raise TimeoutError(f"Ganon stage {stage}: all {len(cfgs)} reactive candidates failed [{sample}]")
    return max(winners, key=lambda res: (res["hp"], res["min_hp"], -res["frames"]))


def _heal_ow5b_via_links_house(session: Any, *, min_hp: int = 96) -> None:
    """When entering Ganon low on HP, mirror DW 0x5B -> LW 0x1B -> Flute #2 Witch's Hut Free Sample (100% HP!) -> Flute #4 -> Castle Gate Portal -> DW 0x5B."""
    from alttp.routes.dark_world_ow.ice_to_mire import _flute_fly
    from alttp.routes.dark_world_ow.pod_to_swamp import (
        _compat,
        _exit_indoor_south,
        _ow_bfs_to,
        _ow_wps,
        _use_mirror_to_lw,
        _walk_indoor,
    )

    s = _compat(session)

    def wram() -> bytes | bytearray:
        return s.wram()

    # Walk around west edge of Pyramid Hole (x=2024..2048, y=1656..1680) -> down stairs -> hop south ledge -> safe Mirror tile
    _ow_wps(s, ((2008, 1632), (2008, 1672), (2020, 1684), (2036, 1684), (2036, 1792)), tol=3, max_frames=480, reason="ganon_heal_stairs")
    for _ in range(180):
        r = wram()
        if int(r[0x10]) == 0x09 and int(r[0x11]) == 0 and _u16(r, 0x20) >= 1910:
            break
        s.step(chord("D"), reason="ganon_heal_hop")
    _ow_bfs_to(s, (2040, 2244), tol=6, max_frames=900, reason="ganon_heal_mirror_spot")
    _use_mirror_to_lw(s, want_screen=0x1B, reason="ganon_heal_mirror")
    _ow_bfs_to(s, (2176, 2500), tol=8, max_frames=600, reason="ganon_heal_flute_spot")
    # Flute #2 -> Witch's Hut (0x0109) Free Sample refills 100% HP in one single visit!
    _flute_fly(s, 2, want_screen=0x16, reason="ganon_heal_flute2")
    for _ in range(180):
        r = wram()
        if bool(r[0x1B]) and int(r[0x10]) == 0x07 and int(r[0x11]) == 0:
            break
        s.step(chord("U"), reason="ganon_heal_enter_witch")
    _walk_indoor(s, 4768, 8640, tol=2, reason="ganon_heal_sample_pos")
    for _ in range(6):
        s.step(chord("U"), reason="ganon_heal_face_sample")
    for k in range(360):
        r = wram()
        if int(r[0xF36D]) >= min(int(r[0xF36C]), max(min_hp, int(r[0xF36C]))) and int(r[0x10]) == 0x07 and int(r[0x11]) == 0:
            break
        s.step(chord("A" if k % 6 == 0 else "-"), reason="ganon_heal_sample_drink")
    _walk_indoor(s, 4728, 8656, tol=2, reason="ganon_heal_witch_door")
    _exit_indoor_south(s, door_x=4728, want_screen=0x16, min_y=1340, reason="ganon_heal_witch_exit")
    # Flute #4 -> Link's House (0x2C) -> walk north LW 0x1B -> Castle Gate Portal (2040, 1764) -> DW 0x5B
    _flute_fly(s, 4, want_screen=0x2C, reason="ganon_heal_flute4")
    _ow_bfs_to(
        s, (2240, 2580),
        stop_fn=lambda ram: int(ram[0x8A]) == 0x1B and int(ram[0x10]) == 0x09 and int(ram[0x11]) == 0,
        tol=8, max_frames=900, reason="ganon_heal_2c_to_1b",
    )
    _ow_bfs_to(
        s, (2040, 1764),
        stop_fn=lambda ram: int(ram[0x8A]) == 0x5B and int(ram[0x10]) == 0x09 and int(ram[0x11]) == 0,
        tol=6, max_frames=1800, reason="ganon_heal_to_portal",
    )
    for _ in range(300):
        r = wram()
        if int(r[0x8A]) == 0x5B and int(r[0x10]) == 0x09 and int(r[0x11]) == 0:
            break
        s.step(chord("-"), reason="ganon_heal_warp_settle")
    _ow_bfs_to(s, (2032, 1792), tol=3, max_frames=1200, reason="ganon_heal_realign")
    _ow_wps(s, ((2032, 1784),), tol=2, max_frames=180, reason="ganon_heal_stair_align")


def fight_ganon_and_credits(session: Any, *, jobs: int = 4) -> tuple[str, int]:
    """OW 0x5B Pyramid Hole -> Ganon (0x0000) -> Triforce (0x19) -> Credits (0x1A)."""
    before = session.frame_count
    env = session.env

    def wram() -> bytes | bytearray:
        return env.data.memory.blocks[0x7E0000]

    healed = False
    if int(wram()[0xF36D]) < 56 and int(wram()[0x8A]) == 0x5B:
        from alttp.routes.dark_world_ow.pod_to_swamp import _save_and_quit

        _save_and_quit(session, choice=0, reason="ganon_sq_heal")
        healed = True

    # 1-2. Walk into Pyramid Hole -> race Ganon stages (retry a few entry phases if a stage hits a bad boundary)
    start_blob = bytes(env.em.get_state())
    stage_cfgs: dict[int, list[tuple[Any, ...]]] = {
        1: [(w, s, 1.5, 24) for w in (0, 6, 12, 18) for s in (28, 40)],
        2: [(w, s, p, r1) for w in (0, 4, 8, 14, 20, 28) for s in (32, 40) for p, r1 in ((1.4, 28), (2.0, 24), (2.8, 24), (2.0, 30))],
        3: [(w, gd, 2.2, r1, 18) for w in (0, 5, 10, 15, 22, 30) for gd, r1 in ((30, 26), (34, 28))],
        4: [(w, gd, 2.0, r1, 18) for w in (0, 6, 12, 18, 24, 32) for gd, r1 in ((34, 28), (32, 26))],
        5: [(w, gd, p, r1, 18) for w in (0, 6, 12, 18, 26, 36) for gd, r1, p in ((32, 26, 2.0), (34, 28, 2.0), (36, 30, 1.8))],
        6: [(w, gd, p, r1, 18) for w in (0, 6, 12, 18, 26, 36) for gd, r1, p in ((32, 26, 2.0), (34, 28, 2.0), (36, 30, 1.8))],
    }
    tapes: list[np.ndarray] = []
    hp_trace: list[int] = []
    cur_state = b""
    last_err: Exception | None = None
    for entry_w in (0, 12, 24, 36, 48, 60, 72, 84):
        env.em.set_state(start_blob)
        pre_acts: list[np.ndarray] = []
        for _ in range(entry_w):
            row = chord("-")
            env.step(row)
            pre_acts.append(row)
        for _ in range(420):
            r = wram()
            if int(r[0x10]) == 0x07 and int(r[0x11]) == 0 and _u16(r, 0xA0) == 0x0000:
                break
            if int(r[0x11]) != 0:
                row = chord("-")
            else:
                lx, ly = _u16(r, 0x22), _u16(r, 0x20)
                row = _steer_xy(2032 - lx, 1660 - ly, dead=2)
            env.step(row)
            pre_acts.append(row)
        if _u16(wram(), 0xA0) != 0x0000:
            last_err = TimeoutError(f"OW 0x5B: failed to enter Pyramid Hole 0x0000 (rm=0x{_u16(wram(), 0xA0):04X})")
            continue
        cur_state = bytes(env.em.get_state())
        tapes = [np.stack(pre_acts, axis=0) if pre_acts else np.zeros((0, 12), dtype=np.int8)]
        hp_trace = [int(wram()[0xF36D])]
        try:
            for st in (1, 2, 3, 4, 5, 6):
                if st >= 5:
                    env.em.set_state(cur_state)
                    if int(wram()[0x10]) == 0x19:
                        break
                win = _race_ganon_stage(cur_state, st, stage_cfgs[st], jobs=jobs)
                tapes.append(win["tape"])
                cur_state = win["state"]
                hp_trace.append(win["hp"])
            last_err = None
            break
        except TimeoutError as exc:
            last_err = exc
    if last_err is not None:
        raise last_err

    # 3. Advance Triforce Room (mode == 0x19) -> Credits (mode == 0x1A)
    env.em.set_state(cur_state)
    tf_acts: list[np.ndarray] = []
    reached_credits = False
    for f in range(7200):
        r = wram()
        if int(r[0x10]) == 0x1A:
            reached_credits = True
            break
        row = chord("A" if f % 4 == 0 else "-")
        env.step(row)
        tf_acts.append(row)
    if not reached_credits:
        raise TimeoutError(f"Triforce Room: failed to reach Credits mode=0x1A (m=0x{int(wram()[0x10]):02X})")
    tapes.append(np.stack(tf_acts, axis=0) if tf_acts else np.zeros((0, 12), dtype=np.int8))

    # 4. Commit ONE single continuous clean SNES-12 action tape to session!
    full_tape = np.concatenate([t for t in tapes if len(t)], axis=0)
    env.em.set_state(start_blob)
    session.step_actions(full_tape, reason="14_ow5b_ganon_triforce_credits")
    tag = "heal+" if healed else ""
    return f"{tag}ganon_4stage_credits_hp{'->'.join(map(str, hp_trace))}", session.frame_count - before
