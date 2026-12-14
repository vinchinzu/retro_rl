"""World 8 Fortress door-to-door solver (Blue Room <-> Grey Room -> Boom Boom)."""

from __future__ import annotations

import os
import sys

os.environ.setdefault("PYGLET_HEADLESS", "1")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np

from smb3.route import ram_extra as rx
from smb3.route.pipeline import (
    SNAPS_DIR,
    factory,
    load_state,
    load_tape,
    make_smb3_env,
    replay_from_power_on,
    save_segment,
)
from smb3.route.w8_solver import eval_boss_clear
from retro_harness.search import beam_search, chord
from retro_harness.segment_runner import save_rgb_png


def eval_reach_point(ram: bytes, frame: int, ctx: dict) -> tuple[float, tuple, bool, bool]:
    """Reach (target_x, target_y) safely; optionally require grounded."""
    lives0 = ctx["lives0"]
    if rx.is_dead(ram, lives0):
        return -1e9, None, False, True
    x = rx.player_x(ram)
    y = rx.player_y(ram)
    if ram[rx.ADDR_X_HI] >= 0x18 or y > 432:
        return -1e9, None, False, True
    tx, ty = ctx["target_x"], ctx["target_y"]
    tol_x = ctx.get("tol_x", 7)
    tol_y = ctx.get("tol_y", 10)
    dx = abs(x - tx)
    dy = abs(y - ty)
    need_ground = ctx.get("need_ground", True)
    grounded = (ram[rx.ADDR_IN_AIR] == 0) if need_ground else True
    done = dx <= tol_x and dy <= tol_y and grounded
    # Optional waypoint bonus when navigating around barriers
    wx = ctx.get("min_x", 0)
    pen = 0.0
    if x < wx:
        pen = (wx - x) * 5.0
    score = -dx * 2.0 - dy * 2.5 - pen + (1000.0 if done else 0.0) - frame * 0.08
    bucket = (x // 20, y // 20)
    return score, bucket, done, False


def eval_push_right(ram: bytes, frame: int, ctx: dict) -> tuple[float, tuple, bool, bool]:
    """Push right to target_x (optionally targeting a y band)."""
    lives0 = ctx["lives0"]
    if rx.is_dead(ram, lives0):
        return -1e9, None, False, True
    x = rx.player_x(ram)
    y = rx.player_y(ram)
    if ram[rx.ADDR_X_HI] >= 0x18 or y > 432:
        return -1e9, None, False, True
    tx = ctx["target_x"]
    ty = ctx.get("target_y")
    dy_pen = abs(y - ty) * ctx.get("y_weight", 0.5) if ty is not None else 0.0
    done = x >= tx and (ty is None or abs(y - ty) <= ctx.get("tol_y", 40))
    score = x * 2.5 - dy_pen + (2000.0 if done else 0.0) - frame * 0.05
    bucket = (x // 20, y // 24)
    return score, bucket, done, False


def eval_hit_pswitch(ram: bytes, frame: int, ctx: dict) -> tuple[float, tuple, bool, bool]:
    """Hit P-switch block / stomp P-switch so P-switch timer ($0566) becomes > 0."""
    lives0 = ctx["lives0"]
    if rx.is_dead(ram, lives0):
        return -1e9, None, False, True
    x = rx.player_x(ram)
    y = rx.player_y(ram)
    if ram[rx.ADDR_X_HI] >= 0x18 or y > 432:
        return -1e9, None, False, True
    pswitch_timer = int(ram[0x0566])
    if pswitch_timer > 0:
        return 1_000_000.0 - frame, None, True, False
    tx, ty = ctx["target_x"], ctx["target_y"]
    dx = abs(x - tx)
    dy = abs(y - ty)
    score = -dx * 2.0 - dy * 2.5 - frame * 0.08
    bucket = (x // 16, y // 16)
    return score, bucket, False, False


def dump_wram_ascii(ram: np.ndarray, c0: int = 0, c1: int = 240, step: int = 80) -> None:
    wram = ram[0x0800:]
    for cs in range(c0, c1, step):
        ce = min(c1, cs + step)
        print(f"-- cols {cs}..{ce} (x={cs*16}..{ce*16}) --")
        for r in range(15, 27):
            row = []
            for c in range(cs, ce):
                t = int(wram[(c // 16) * 0x1B0 + r * 16 + (c % 16)])
                if t in (0x02, 0x40, 0x41, 0x8C):
                    ch = "."
                elif t in (0xE4, 0xE5):
                    ch = "#"
                elif t == 0x43:
                    ch = "D"
                elif t == 0x44:
                    ch = "d"
                elif t == 0x67:
                    ch = "B"
                elif t in (0x34, 0x35):
                    ch = "="
                elif t in (0x60, 0x68, 0x69, 0x6B, 0x6E, 0x70):
                    ch = "P"
                elif t == 0x9E:
                    ch = "~"
                else:
                    ch = "?"
                row.append(ch)
            print(f"r{r:02d}(y={r*16:3d}): " + "".join(row))


def step_enter_door(
    base_state: bytes,
    pre_actions: np.ndarray | list,
    snap_name: str | None = None,
) -> tuple[np.ndarray, bytes, np.ndarray, bool]:
    """From base_state, replay pre_actions, press UP to enter door, wait for room load."""
    env = make_smb3_env(render_mode="rgb_array")
    env.reset()
    env.em.set_state(base_state)
    acts = list(pre_actions)
    for a in acts:
        env.em.set_button_mask(a)
        env.em.step()
    env.data.update_ram()
    r_before = env.get_ram().copy()
    x0, y0 = rx.player_x(r_before), rx.player_y(r_before)
    w0 = r_before[0x0800 : 0x0800 + 15 * 0x1B0].copy()

    c_u = chord("U", system="nes")
    c_i = chord("-", system="nes")
    entered = False
    for f in range(110):
        a = c_u if f < 8 else c_i
        env.em.set_button_mask(a)
        env.em.step()
        acts.append(a)
        env.data.update_ram()
        r = env.get_ram()
        # Door transition happens when screen fades or player teleports or WRAM reloads
        if f == 8 and (r[0x0578] != 0 or r[0x057A] != 0 or r[0x00CE] not in (0, 1)):
            entered = True
        if f >= 10:
            w_cur = r[0x0800 : 0x0800 + 15 * 0x1B0]
            if not np.array_equal(w0, w_cur):
                entered = True
            if abs(rx.player_x(r) - x0) > 20 or abs(rx.player_y(r) - y0) > 24:
                entered = True
        if entered and f >= 45 and r[0x00CE] == 0 and r[0x0578] == 0 and r[0x057A] == 0:
            # Extra settle frames
            for _ in range(10):
                env.em.set_button_mask(c_i)
                env.em.step()
                acts.append(c_i)
            break

    env.data.update_ram()
    r_after = env.get_ram().copy()
    w_diffs = int(np.sum(w0 != r_after[0x0800 : 0x0800 + 15 * 0x1B0]))
    if snap_name:
        save_rgb_png(env.em.get_screen(), SNAPS_DIR / snap_name)
    st_after = env.em.get_state()
    env.close()
    print(
        f"  Door enter from ({x0},{y0}) -> ({rx.player_x(r_after)},{rx.player_y(r_after)}) "
        f"entered={entered} wram_diffs={w_diffs} lives={r_after[rx.ADDR_LIVES]} 00CE={r_after[0xCE]}"
    )
    return np.asarray(acts, dtype=np.int8), st_after, r_after, entered


def reach_and_enter_door(
    state_name: str,
    tx: int,
    ty: int,
    save_as: str | None = None,
    snap_name: str | None = None,
    max_steps: int = 70,
    width: int = 20,
    chunk: int = 8,
) -> tuple[np.ndarray, bytes, np.ndarray, bool]:
    st = load_state(state_name)
    res = beam_search(
        st,
        factory(),
        eval_reach_point,
        ("R+B", "R+B+A", "R+A", "R", "L+B", "L+A", "L", "A", "-"),
        system="nes",
        chunk=chunk,
        width=width,
        max_steps=max_steps,
        jobs=4,
        user_ctx={"lives0": 5, "target_x": tx, "target_y": ty, "tol_x": 6, "tol_y": 8},
        early_check_every=4,
        stop_on_first=True,
        log_every=20,
    )
    print(f"{state_name} -> stand({tx},{ty}): found={res.found} frames={res.frames} dt={res.elapsed_s:.1f}s")
    acts, st_after, r_after, entered = step_enter_door(st, res.actions, snap_name=snap_name)
    if save_as and entered and not rx.is_dead(r_after, 5):
        save_segment(save_as, acts, st_after)
    return acts, st_after, r_after, entered


def eval_grab_mushroom(ram: bytes, frame: int, ctx: dict) -> tuple[float, tuple, bool, bool]:
    """Hit ? block (544, 304) and collect the Super Mushroom (suit >= 1, growth done)."""
    if rx.is_dead(ram, ctx["lives0"]):
        return -1e9, None, False, True
    if ram[rx.ADDR_SUIT] >= 1 and ram[rx.ADDR_HURT_ANIM] == 0:
        return 1_000_000.0 - frame, None, True, False
    x, y = rx.player_x(ram), rx.player_y(ram)
    if ram[rx.ADDR_X_HI] >= 0x18 or y > 432:
        return -1e9, None, False, True
    hit_block = ram[0x0800 + 2 * 0x1B0 + 19 * 16 + 2] == 0x5F
    tx = 544 if not hit_block else 585
    ty = 304 if not hit_block else 336
    score = (
        (500.0 if hit_block else 0.0)
        + (2000.0 if ram[rx.ADDR_SUIT] >= 1 else 0.0)
        - abs(x - tx) * 2.0
        - abs(y - ty) * 2.0
        - frame * 0.1
    )
    return score, (int(hit_block), int(ram[rx.ADDR_SUIT]), x // 20, y // 20), False, False


def eval_break_and_reach_848(ram: bytes, frame: int, ctx: dict) -> tuple[float, tuple, bool, bool]:
    """As Big Mario, break bricks at col 54 (r22, r21) or col 52 (r22, r21) and stand at Door (848, 336)."""
    if rx.is_dead(ram, ctx["lives0"]):
        return -1e9, None, False, True
    x, y = rx.player_x(ram), rx.player_y(ram)
    if ram[rx.ADDR_X_HI] >= 0x18 or y > 432:
        return -1e9, None, False, True
    b54_22 = ram[0x0800 + 3 * 0x1B0 + 22 * 16 + 6] != 0x67
    b54_21 = ram[0x0800 + 3 * 0x1B0 + 21 * 16 + 6] != 0x67
    b52_22 = ram[0x0800 + 3 * 0x1B0 + 22 * 16 + 4] != 0x67
    b52_21 = ram[0x0800 + 3 * 0x1B0 + 21 * 16 + 4] != 0x67
    broken = int(b54_22) + int(b54_21) + int(b52_22) + int(b52_21)
    side_open = (b54_22 and b54_21) or (b52_22 and b52_21)
    # 11b1_big_mario already finished growing (suit=1, 00CE=0), so prune immediately if Big Mario gets hit!
    if ram[rx.ADDR_SUIT] == 0 and broken == 0:
        return -1e9, None, False, True
    # Standing on grey ball (y=368): both Small and Big Mario have y=336 (feet at 368)!
    done = abs(x - 848) <= 6 and abs(y - 336) <= 8 and ram[rx.ADDR_IN_AIR] == 0
    if side_open or (ram[rx.ADDR_SUIT] == 0 and (b54_22 or b52_22)):
        tx, ty = 848, 336
    else:
        tx, ty = 864, 368
    score = (
        broken * 800.0
        + (1200.0 if side_open else 0.0)
        + int(ram[rx.ADDR_SUIT]) * 300.0
        - abs(x - tx) * 2.0
        - abs(y - ty) * 2.0
        + (5000.0 if done else 0.0)
        - frame * 0.08
    )
    vx_b = rx.s8(ram[rx.ADDR_X_VEL]) // 16
    return score, (broken, int(side_open), int(ram[rx.ADDR_SUIT]), x // 16, y // 24, vx_b), done, False


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "probe_doors"
    if mode == "to_grey_848":
        st0 = load_state("11b_fort_after_448")
        res1 = beam_search(
            st0,
            factory(),
            eval_grab_mushroom,
            ("R+B", "R+B+A", "R+A", "R", "L+B", "L+A", "L", "A", "-"),
            system="nes",
            chunk=8,
            width=20,
            max_steps=45,
            jobs=4,
            user_ctx={"lives0": 5},
            early_check_every=4,
            stop_on_first=True,
            log_every=15,
        )
        print(f"Grab Mushroom: found={res1.found} frames={res1.frames} dt={res1.elapsed_s:.1f}s")
        if not res1.found:
            return
        # Step past Mushroom growth countdown ($00CE: 44->0 passes through 1!)
        env = make_smb3_env()
        env.reset()
        env.em.set_state(res1.final_state)
        c_i = chord("-", system="nes")
        grow_acts = []
        for _ in range(55):
            env.em.set_button_mask(c_i)
            env.em.step()
            grow_acts.append(c_i)
            env.data.update_ram()
            if env.get_ram()[0x00CE] == 0:
                break
        st_big = env.em.get_state()
        r_big = env.get_ram()
        print(f"After grow settle ({len(grow_acts)}f): x={rx.player_x(r_big)} y={rx.player_y(r_big)} suit={r_big[rx.ADDR_SUIT]} 00CE={r_big[0xCE]}")
        env.close()
        acts_to_big = np.concatenate([load_tape("11b_fort_after_448"), res1.actions, np.asarray(grow_acts, dtype=np.int8)], axis=0)
        save_segment("11b1_big_mario", acts_to_big, st_big)

        res2 = beam_search(
            st_big,
            factory(),
            eval_break_and_reach_848,
            ("R+B", "R+B+A", "R+A", "R", "L+B", "L+B+A", "L+A", "L", "A", "-"),
            system="nes",
            chunk=8,
            width=24,
            max_steps=95,
            jobs=4,
            user_ctx={"lives0": 5},
            early_check_every=4,
            stop_on_first=True,
            log_every=20,
        )
        print(f"Break bricks & reach Door (848,336): found={res2.found} frames={res2.frames} dt={res2.elapsed_s:.1f}s")
        acts, st_grey, r_grey, entered = step_enter_door(st_big, res2.actions, snap_name="w8_fort_grey_848.png")
        if entered and not rx.is_dead(r_grey, 5):
            full = np.concatenate([acts_to_big, acts], axis=0)
            save_segment("11c_grey_848", full, st_grey)
    elif mode == "probe_doors":
        # Test Door 2 (544, 384) from 11b_fort_after_448!
        _, _, r2, ok2 = reach_and_enter_door(
            "11b_fort_after_448", 544, 384, snap_name="w8_fort_after_544.png", max_steps=35
        )
        if ok2:
            dump_wram_ascii(r2, 0, 240, 80)
        # Also test Door 1 (448, 272 -> standing y=272) from 11a_enter_w8_fort!
        _, _, r1, ok1 = reach_and_enter_door(
            "11a_enter_w8_fort", 448, 272, snap_name="w8_fort_after_448_real.png", max_steps=65
        )
        # Also test Door 3 (656, 272) from 11b_fort_after_448!
        _, _, r3, ok3 = reach_and_enter_door(
            "11b_fort_after_448", 656, 272, snap_name="w8_fort_after_656.png", max_steps=50
        )


if __name__ == "__main__":
    main()
