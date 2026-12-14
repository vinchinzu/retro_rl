"""Clean NMG Trinexx boss + Heart Container + Crystal 7 -> OW 0x47 controller."""

from __future__ import annotations

from collections import deque
import math

from alttp.primitives import active_sprites
from alttp.routes.turtle_rock.runner import (
    CRYSTAL_7_MASK,
    ITEM_FIRE_ROD,
    ITEM_HAMMER,
    ITEM_ICE_ROD,
    _Runner,
    _dir_chord,
    _steer_xy,
)


def _finish_equip_from_open(r: _Runner, item_id: int) -> None:
    """Finish Y-item selection once the pause menu has opened (``mode == 0x0E``)."""
    for _ in range(45):
        w = r.wram()
        if int(w[0x10]) == 0x0E and int(w[0x11]) == 1:
            break
        r.step("-", 1)
    r.step("-", 12)
    for _ in range(24):
        if int(r.wram()[0x0202]) == item_id:
            break
        r.step("R", 2)
        r.step("-", 6)
    for _ in range(4):
        r.step("ST", 2)
        for _ in range(55):
            r.step("-", 1)
            w = r.wram()
            if int(w[0x10]) in (0x07, 0x09) and int(w[0x11]) == 0:
                return


def _kill_fire_head(r: _Runner) -> None:
    """Phase 1A: defeat Fire Head (slot 1, 0xCC) first using Ice Rod + Hammer."""
    r.equip(ITEM_ICE_ROD)
    r.step("-", 48)
    r.walk_direct(2096, 5548, max_f=100, tol=2)
    cd, patrol_dir, want_item, sh, prev_fhp = 0, -1, ITEM_ICE_ROD, 0, 40
    for f in range(1200):
        w = r.wram()
        if int(w[0x10]) == 0x12 or r.hp() <= 0:
            raise TimeoutError(f"0x00A4 Trinexx P1A: died at f={f} xy={r.xy()}")
        if int(w[0x10]) == 0x0E:
            _finish_equip_from_open(r, want_item)
            continue
        sps = {s.slot: s for s in active_sprites(r.env)}
        fire, body = sps.get(1), sps.get(0)
        if fire is None or int(w[0x0D80 + 1]) == 128 or int(fire.hp) == 0 or int(fire.hp) > 128:
            return
        if int(fire.hp) != prev_fhp:
            prev_fhp = int(fire.hp)
            sh += 1
        lx, ly = r.xy()
        fx, fy = int(fire.x), int(fire.y)
        bx, by = (int(body.x), int(body.y)) if body else (2168, 5484)
        fai = int(w[0x0D80 + 1])
        if fai != 4:
            sh = 0
        hazards = [
            (int(s.x), int(s.y))
            for s in sps.values()
            if s.slot >= 3 and int(w[0x0DD0 + s.slot]) == 9
        ]
        if cd > 0:
            cd -= 1
        if ly >= 5552:
            patrol_dir = -1
        elif ly <= 5452:
            patrol_dir = 1
        want_item = ITEM_HAMMER if (fai == 4 and sh < 3) else ITEM_ICE_ROD
        cur_item = int(w[0x0202])
        if cur_item != want_item and ((fai == 4 and sh < 3) or f % 16 == 0):
            r.step("ST", 2)
            continue
        near = [h for h in hazards if abs(h[0] - lx) <= 36 and abs(h[1] - ly) <= 36]
        if fai == 4 and sh < 3:
            tx = fx - 18 if fx - 18 >= 2088 else fx + 18
            ty = fy - 4
            if abs(tx - bx) < 34 and abs(ty - by) < 34:
                tx = min(2130, fx - 16)
            if abs(lx - tx) <= 10 and abs(ly - ty) <= 10:
                r.step(_dir_chord(fx - lx, fy - ly), 1)
                r.step("Y", 2)
                r.step("-", 10)
            else:
                r.step(_steer_xy(tx - lx, ty - ly, dead=2))
        elif near or (fai == 4 and sh >= 3):
            r.step(_steer_xy(2090 - lx, (5558 if patrol_dir > 0 else 5450) - ly, dead=2))
        elif cur_item == ITEM_ICE_ROD and cd == 0 and fai in (2, 3) and abs(ly - (fy - 4)) <= 4 and lx < fx - 20:
            r.step("R", 1)
            r.step("Y", 2)
            cd = 48
        else:
            r.step(_steer_xy(max(2090, min(2116, fx - 28)) - lx, max(5446, min(5558, fy - 4)) - ly, dead=2))
    raise TimeoutError(f"0x00A4 Trinexx P1A: timed out (fhp={prev_fhp} hp={r.hp()} mag={r.magic()})")


def _kill_ice_head(r: _Runner) -> None:
    """Phase 1B: cross to east wall and defeat Ice Head (slot 2, 0xCD) hitless."""
    for _ in range(300):
        if int(r.wram()[0x10]) == 0x12 or r.hp() <= 0:
            raise TimeoutError(f"0x00A4 Trinexx P1B cross: died xy={r.xy()}")
        lx, ly = r.xy()
        if lx >= 2236:
            break
        if ly < 5548 and lx < 2116:
            r.step(_steer_xy(2092 - lx, 5558 - ly, dead=2))
        else:
            r.step(_steer_xy(2246 - lx, 5558 - ly, dead=2))
    cd, want_item, prev_bai, dodge_tgt, sh, prev_ihp = 0, ITEM_FIRE_ROD, 0, (2246, 5436), 0, 40
    for f in range(1800):
        w = r.wram()
        if int(w[0x10]) == 0x12 or r.hp() <= 0:
            raise TimeoutError(f"0x00A4 Trinexx P1B: died at f={f} xy={r.xy()}")
        if int(w[0x10]) == 0x0E:
            _finish_equip_from_open(r, want_item)
            continue
        sps = {s.slot: s for s in active_sprites(r.env)}
        ice, body = sps.get(2), sps.get(0)
        if (
            ice is None
            or int(ice.sprite_type) != 0xCD
            or int(w[0x0DD0 + 2]) != 9
            or int(w[0x0D80 + 2]) == 128
            or int(ice.hp) == 0
            or int(ice.hp) > 128
        ):
            return
        if int(ice.hp) != prev_ihp:
            prev_ihp = int(ice.hp)
            sh += 1
        lx, ly = r.xy()
        ix, iy = int(ice.x), int(ice.y)
        bx, by = (int(body.x), int(body.y)) if body else (2168, 5484)
        iai, bai = int(w[0x0D80 + 2]), int(w[0x0D80 + 0])
        if iai != 4:
            sh = 0
        hazards = [
            (int(s.x), int(s.y))
            for s in sps.values()
            if s.slot >= 3 and int(w[0x0DD0 + s.slot]) == 9
        ]
        if cd > 0:
            cd -= 1
        if bai == 3 and prev_bai != 3:
            dodge_tgt = (2246, 5436 if ly > 5495 else 5558)
        prev_bai = bai
        body_near = abs(bx - lx) <= 44 and abs(by - ly) <= 44
        near = [h for h in hazards if abs(h[0] - lx) <= 34 and abs(h[1] - ly) <= 34]
        want_item = ITEM_HAMMER if (iai == 4 and sh < 3) else ITEM_FIRE_ROD
        cur_item = int(w[0x0202])
        if cur_item != want_item and bai != 3 and (iai == 4 or (f % 8 == 0 and not (body_near or near))):
            r.step("ST", 2)
            continue
        if bai == 3:
            r.step(_steer_xy(dodge_tgt[0] - lx, dodge_tgt[1] - ly, dead=2))
        elif bai == 2 and iai == 4 and sh >= 1:
            r.step(_steer_xy(2246 - lx, 5558 - ly, dead=2))
        elif iai == 4 and sh < 3 and not body_near:
            tx = ix + 18 if ix + 18 <= 2248 else ix - 18
            ty = iy - 4
            if abs(tx - bx) < 36 and abs(ty - by) < 36:
                tx = max(2204, ix + 16)
            if abs(lx - tx) <= 10 and abs(ly - ty) <= 10:
                r.step(_dir_chord(ix - lx, iy - ly), 1)
                r.step("Y", 2)
                r.step("-", 10)
            else:
                r.step(_steer_xy(tx - lx, ty - ly, dead=2))
        elif body_near or near or (iai == 4 and sh >= 3):
            r.step(_steer_xy(2246 - lx, 5558 - ly, dead=2))
        elif lx < 2212:
            r.step(_steer_xy(2246 - lx, 5558 - ly, dead=2))
        elif cur_item == ITEM_FIRE_ROD and cd == 0 and iai in (2, 3) and abs(ly - (iy - 4)) <= 4 and lx > ix + 20:
            r.step("L", 1)
            r.step("Y", 2)
            cd = 48
        else:
            r.step(_steer_xy(max(2216, min(2244, ix + 28)) - lx, max(5436, min(5558, iy - 4)) - ly, dead=2))
    raise TimeoutError(f"0x00A4 Trinexx P1B: timed out (ihp={prev_ihp} hp={r.hp()} mag={r.magic()})")


def _kill_phase2_worm(
    r: _Runner,
    *,
    wf_spin: int = 0,
    pad_x: int = 26,
    pad_y: int = 22,
    spd_thr: float = 0.95,
    chase_core_dist: int = 0,
) -> None:
    """Phase 2: pre-charged Spin Attack opener + Hammer stalled-turn kills on 0xCB Worm."""
    # Wait through shell explosion (ai == 255 -> emerges), staging beside descent with Spin charged.
    seen_255 = False
    prev_bai, dodge_tgt = 0, (2246, 5558)
    for _ in range(900):
        w = r.wram()
        if int(w[0x10]) == 0x12 or r.hp() <= 0:
            raise TimeoutError(f"0x00A4 Trinexx P2 transition: died xy={r.xy()}")
        lx, ly = r.xy()
        sps = {s.slot: s for s in active_sprites(r.env)}
        s0 = sps.get(0)
        bai = int(w[0x0D80 + 0]) if s0 else -1
        if bai == 255:
            seen_255 = True
        if seen_255 and bai != 255:
            break
        if not seen_255:
            wall_x = 2246 if lx >= 2168 else 2090
            if bai == 3 and prev_bai != 3:
                dodge_tgt = (wall_x, 5436 if ly > 5495 else 5558)
            prev_bai = bai
            if bai == 3:
                r.step(_steer_xy(dodge_tgt[0] - lx, dodge_tgt[1] - ly, dead=2))
            else:
                r.step(_steer_xy(wall_x - lx, 5558 - ly, dead=2))
        else:
            sx = int(s0.x) if s0 else 2168
            stage_x = sx + 26 if sx < 2168 else sx - 26
            if abs(lx - stage_x) > 3 or abs(ly - 5528) > 3:
                r.step(_steer_xy(stage_x - lx, 5528 - ly, dead=2))
            else:
                act = _steer_xy(0, 0)
                act[0] = 1
                r.step(act)

    trail: deque[tuple[int, int]] = deque(maxlen=64)
    prev_hp, cd = 40, 0
    # Hit #1: release pre-charged 360-degree Master Sword Spin Attack (40 -> 32 HP, 0 dmg).
    for f in range(34 + wf_spin):
        w = r.wram()
        if int(w[0x10]) == 0x12 or r.hp() <= 0:
            raise TimeoutError(f"0x00A4 Trinexx P2 spin: died xy={r.xy()}")
        s0 = next((s for s in active_sprites(r.env) if s.slot == 0), None)
        if s0 is not None:
            trail.append((int(s0.x), int(s0.y)))
        act = _steer_xy(0, 0)
        if f < 24 + wf_spin:
            act[0] = 1
        r.step(act)
        if s0 is not None and int(s0.hp) != prev_hp:
            prev_hp = int(s0.hp)

    # Hits #2..#4: punish stalled U-turns and i-frame window with Hammer (8 dmg/hit -> 8 HP).
    for f in range(2000):
        w = r.wram()
        if int(w[0x10]) == 0x12 or r.hp() <= 0:
            raise TimeoutError(f"0x00A4 Trinexx P2: died at f={f} whp={prev_hp} xy={r.xy()}")
        s0 = next((s for s in active_sprites(r.env) if s.slot == 0), None)
        if (
            s0 is None
            or int(s0.sprite_type) != 0xCB
            or int(w[0x0DD0 + 0]) != 9
            or int(w[0x0D80 + 0]) == 128
            or int(s0.hp) == 0
            or int(s0.hp) > 128
        ):
            return
        hx, hy = int(s0.x), int(s0.y)
        trail.append((hx, hy))
        lx, ly = r.xy()
        if int(s0.hp) != prev_hp:
            prev_hp = int(s0.hp)
        if prev_hp <= 8 and chase_core_dist == 0:
            # Hit #5 killing blow: step north-east around head and smash core with Hammer!
            r.step("U", 10)
            r.step("R", 20)
            r.step("U", 1)
            r.step("Y", 2)
            r.step("-", 15)
            w2 = r.wram()
            s2 = next((s for s in active_sprites(r.env) if s.slot == 0), None)
            if (
                s2 is None
                or int(w2[0x0D80 + 0]) == 128
                or int(s2.hp) == 0
                or int(s2.hp) > 128
            ):
                return
            continue
        if cd > 0:
            cd -= 1
        ef0, ifr = int(w[0x0EF0]), int(w[0x031F])
        ox, oy = trail[max(0, len(trail) - 6)]
        spd = math.hypot((hx - ox) / 5.0, (hy - oy) / 5.0)
        cx_t, cy_t = trail[max(0, len(trail) - 9)]
        d_head = math.hypot(lx - hx, ly - hy)
        d_core = math.hypot(lx - cx_t, ly - cy_t)
        if ifr >= 18 and ef0 == 0 and cd == 0:
            if d_core <= 25:
                r.step(_dir_chord(cx_t - lx, cy_t - ly), 1)
                r.step("Y", 2)
                cd = 18
                continue
            r.step(_steer_xy(cx_t - lx, cy_t - ly, dead=2))
            continue
        if ef0 == 0 and cd == 0 and d_core <= 25 and d_head >= 15:
            r.step(_dir_chord(cx_t - lx, cy_t - ly), 1)
            r.step("Y", 2)
            cd = 18
            continue
        if ef0 == 0 and cd == 0 and (spd <= spd_thr or d_core <= chase_core_dist):
            dvx, dvy = 2168 - cx_t, 5500 - cy_t
            dn = math.hypot(dvx, dvy) + 1e-3
            gx = max(2092, min(2244, int(cx_t + (dvx / dn) * 18)))
            gy = max(5442, min(5554, int(cy_t + (dvy / dn) * 18)))
        else:
            gx = (2090 + pad_x) if hx >= 2168 else (2246 - pad_x)
            gy = (5438 + pad_y) if hy >= 5500 else (5556 - pad_y)
        r.step(_steer_xy(gx - lx, gy - ly, dead=2))
    raise TimeoutError(f"0x00A4 Trinexx P2: timed out (whp={prev_hp} hp={r.hp()})")


def _phase_best(r: _Runner, fn, waits: tuple[int, ...], label: str) -> None:
    """Try small initial wait phases for a Trinexx stage and commit the highest-HP survivor."""
    s0, n0, hp0 = r.env.em.get_state(), len(r.actions), r.hp()
    best_hp, best_st, best_tail = -1, None, None
    last_err: Exception | None = None
    for wf in waits:
        r.env.em.set_state(s0)
        del r.actions[n0:]
        if wf:
            r.step("-", wf)
        try:
            fn(r)
            if r.hp() > best_hp and int(r.wram()[0x10]) != 0x12 and r.room() == 0x00A4:
                best_hp, best_st, best_tail = r.hp(), r.env.em.get_state(), list(r.actions[n0:])
                if best_hp >= hp0:
                    break
        except Exception as e:
            last_err = e
    if best_st is None or best_tail is None:
        raise TimeoutError(f"0x00A4 Trinexx {label}: all phases failed ({last_err})")
    r.env.em.set_state(best_st)
    del r.actions[n0:]
    r.actions.extend(best_tail)


def play_trinexx_to_ow47(r: _Runner) -> str:
    """Defeat Trinexx (0x00A4), collect Heart Container + Crystal 7, exit to OW 0x47."""
    s0, n0 = r.env.em.get_state(), len(r.actions)
    last_err: Exception | None = None
    p2_profiles = (
        (0, 26, 22, 0.95, 0),
        (18, 32, 24, 1.3, 45),
        (12, 32, 24, 1.3, 45),
        (6, 20, 20, 1.3, 45),
    )
    for wf1 in (0, 12, 24, 36, 48):
        r.env.em.set_state(s0)
        del r.actions[n0:]
        if wf1:
            r.step("-", wf1)
        try:
            _kill_fire_head(r)
        except Exception as e:
            last_err = e
            continue
        s1, n1 = r.env.em.get_state(), len(r.actions)
        won = False
        for wf2 in (0, 12, 24, 36, 48):
            r.env.em.set_state(s1)
            del r.actions[n1:]
            if wf2:
                r.step("-", wf2)
            try:
                _kill_ice_head(r)
            except Exception as e:
                last_err = e
                continue
            s2, n2 = r.env.em.get_state(), len(r.actions)
            for wf_spin, pad_x, pad_y, spd_thr, ccd in p2_profiles:
                r.env.em.set_state(s2)
                del r.actions[n2:]
                try:
                    _kill_phase2_worm(
                        r, wf_spin=wf_spin, pad_x=pad_x, pad_y=pad_y, spd_thr=spd_thr, chase_core_dist=ccd,
                    )
                    if r.hp() > 0 and int(r.wram()[0x10]) != 0x12 and r.room() == 0x00A4:
                        won = True
                        break
                except Exception as e:
                    last_err = e
                    continue
            if won:
                break
        if won:
            break
    else:
        raise TimeoutError(f"0x00A4 Trinexx: all phases failed ({last_err})")
    # Wait through death explosion -> collect Heart Container (0xEA) -> Crystal 7 -> Zelda cutscene -> OW 0x47.
    for f in range(6000):
        w = r.wram()
        if int(w[0x10]) == 0x12 or r.hp() <= 0:
            raise TimeoutError(f"0x00A4 post-boss: died at f={f} xy={r.xy()}")
        if int(w[0x1B]) == 0:
            if (
                int(w[0x10]) == 0x09
                and int(w[0x11]) == 0
                and int(w[0x8A]) == 0x47
                and (int(w[0xF37A]) & CRYSTAL_7_MASK) == CRYSTAL_7_MASK
                and int(w[0x5D]) == 0
            ):
                return "trinexx_rod_hammer_spin_crystal7_ow47"
            r.step("-")
            continue
        if int(w[0x10]) == 0x0E and int(w[0x11]) == 2:
            r.step("A" if f % 4 == 0 else "-")
            continue
        if int(w[0x11]) != 0:
            r.step("-")
            continue
        sps = [s for s in active_sprites(r.env) if int(w[0x0DD0 + s.slot]) == 9]
        prizes = [s for s in sps if int(s.sprite_type) in (0xEA, 0xEB, 0xEF, 0xF1)]
        if prizes:
            lx, ly = r.xy()
            r.step(_steer_xy(int(prizes[0].x) - lx, int(prizes[0].y) - ly, dead=2))
        elif f >= 660:
            # Crystal 7 drops as ancilla 0x29 at the arena center (2168, 5510) once Heart Container is collected.
            lx, ly = r.xy()
            r.step(_steer_xy(2168 - lx, 5510 - ly, dead=2))
        else:
            r.step("-")
    raise TimeoutError(
        f"0x00A4 post-boss: timed out waiting for OW 0x47 "
        f"(indoors={int(r.wram()[0x1B])} mode=0x{int(r.wram()[0x10]):02X} "
        f"screen=0x{int(r.wram()[0x8A]):02X} cry=0x{int(r.wram()[0xF37A]):02X})"
    )


__all__ = ["play_trinexx_to_ow47"]
