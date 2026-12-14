"""Beam-search boss killer and endgame helper for Star Fox (SNES) Venom / Andross."""

from __future__ import annotations

import argparse
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np

from retro_harness.segment_runner import configure_headless

configure_headless()

from retro_harness.env import add_custom_integrations, make_env  # noqa: E402
import route1_solver as rs  # noqa: E402


PROJ_SHAPES = (0xBABC, 0xB219, 0xB34D, 0xB369, 0xB11D)


def _step_boss_policy(
    env: Any,
    policy: dict[str, Any],
    frames: int,
    start_lives: int,
    x_lim: int,
    y_min: int,
    y_max: int,
) -> tuple[np.ndarray, bool, bool]:
    """Run one boss policy for `frames`, returning (actions, killed, died)."""
    acts = np.zeros((frames, 12), dtype=np.int8)
    gone = 0
    mode = policy["mode"]
    xs = float(policy.get("x_scale", 0.9))
    xb = float(policy.get("x_bias", 0.0))
    ty_base = float(policy.get("ty", -260.0))
    use_boss_y = bool(policy.get("use_boss_y", False))
    y_off = float(policy.get("y_off", 0.0))
    rp = int(policy.get("roll_p", 50))
    dodge = bool(policy.get("dodge", False))
    fire_mod = int(policy.get("fire_mod", 4))

    for f in range(frames):
        w = rs.read_wram(env)
        st = rs.parse_wram(w)
        if st["lives"] < start_lives or st["hp"] <= 0:
            return acts[:f], False, True
        if not st["boss_active"] or (st["boss_hp"] == 0 and st["boss_parts_hp"] == 0):
            gone += 1
            if gone >= 45:
                return acts[:f], True, False
        else:
            gone = 0

        act = acts[f]
        if f % fire_mod < (fire_mod // 2):
            act[rs.SNES_IDX["Y"]] = 1

        if mode == "evade":
            tx = xb
            ty = ty_base
        else:
            tx = st["boss_x"] * xs + xb
            ty = (st["boss_y"] + y_off) if use_boss_y else ty_base

        if dodge:
            for k in range(4, rs.OBJ_SLOTS):
                b = rs.ADDR_OBJ_BASE + k * rs.OBJ_STRIDE
                if b == st["boss_ptr"] or b + rs.OBJ_STRIDE > 0x1800:
                    continue
                nxt, prv = struct.unpack_from("<HH", w, b)
                if nxt == 0 and prv == 0:
                    continue
                shp = struct.unpack_from("<H", w, b + 4)[0]
                if shp not in PROJ_SHAPES:
                    continue
                oz = struct.unpack_from("<H", w, b + 0x10)[0]
                dz = (oz - st["pz"]) & 0xFFFF
                if 25 < dz < 700:
                    ox, oy = struct.unpack_from("<hh", w, b + 0x0C)
                    if abs(ox - st["px"]) < 100 and abs(oy - st["py"]) < 90:
                        tx = st["px"] + (200.0 if st["px"] >= ox else -200.0)
                        break

        tx = max(-x_lim, min(x_lim, tx))
        ty = max(y_min, min(y_max, ty))
        if st["px"] < tx - 8:
            act[rs.SNES_IDX["RIGHT"]] = 1
        elif st["px"] > tx + 8:
            act[rs.SNES_IDX["LEFT"]] = 1
        if st["py"] < ty - 8:
            act[rs.SNES_IDX["UP"]] = 1
        elif st["py"] > ty + 8:
            act[rs.SNES_IDX["DOWN"]] = 1

        if rp > 0:
            rm = f % rp
            if (0 <= rm < 4) or (8 <= rm < 12):
                act[rs.SNES_IDX["L" if (f // rp) % 2 == 0 else "R"]] = 1

        env.em.set_button_mask(act)
        env.em.step()

    return acts, False, False


def cmd_beam_boss(args: argparse.Namespace) -> int:
    add_custom_integrations(rs.GAME_DIR)
    env = make_env(game=rs.GAME, state=args.state, game_dir=rs.GAME_DIR, render_mode=None)
    env.reset()
    st0 = rs.parse_wram(rs.read_wram(env))
    start_lives = st0["lives"]
    start_bhp = st0["boss_total_hp"]

    xs_base = float(args.x_scale)
    policies = [
        {"name": "center", "mode": "track", "x_scale": xs_base, "x_bias": 0.0, "ty": args.ty, "use_boss_y": args.use_boss_y, "y_off": args.y_off, "roll_p": 50, "dodge": False, "fire_mod": 4},
        {"name": "dodge", "mode": "track", "x_scale": xs_base, "x_bias": 0.0, "ty": args.ty, "use_boss_y": args.use_boss_y, "y_off": args.y_off, "roll_p": 55, "dodge": True, "fire_mod": 4},
        {"name": "xs_lo", "mode": "track", "x_scale": max(0.30, xs_base - 0.10), "x_bias": 0.0, "ty": args.ty, "use_boss_y": args.use_boss_y, "y_off": args.y_off, "roll_p": 45, "dodge": False, "fire_mod": 4},
        {"name": "xs_hi", "mode": "track", "x_scale": min(1.0, xs_base + 0.10), "x_bias": 0.0, "ty": args.ty, "use_boss_y": args.use_boss_y, "y_off": args.y_off, "roll_p": 45, "dodge": False, "fire_mod": 4},
        {"name": "evade_l", "mode": "evade", "x_bias": -float(args.x_lim), "ty": args.ty, "roll_p": 40, "dodge": False, "fire_mod": 4},
        {"name": "evade_r", "mode": "evade", "x_bias": float(args.x_lim), "ty": args.ty, "roll_p": 40, "dodge": False, "fire_mod": 4},
        {"name": "evade_low_l", "mode": "evade", "x_bias": -float(args.x_lim), "ty": float(args.evade_y), "roll_p": 45, "dodge": False, "fire_mod": 4},
        {"name": "evade_low_r", "mode": "evade", "x_bias": float(args.x_lim), "ty": float(args.evade_y), "roll_p": 45, "dodge": False, "fire_mod": 4},
        {"name": "evade_low", "mode": "evade", "x_bias": 0.0, "ty": float(args.evade_y), "roll_p": 50, "dodge": False, "fire_mod": 4},
    ]

    chunk = int(args.chunk)
    width = int(args.width)
    max_steps = int(args.max_frames // chunk)
    frontier: list[tuple[float, bytes, list[np.ndarray], int, int, int, bool]] = [
        (0.0, env.em.get_state(), [], 0, st0["hp"], start_bhp, False)
    ]
    winner = None
    t0 = time.monotonic()

    for step_i in range(max_steps):
        cands = []
        for _, s_bytes, act_list, cur_f, _, _, _ in frontier:
            for pol in policies:
                env.em.set_state(s_bytes)
                c_acts, killed, died = _step_boss_policy(
                    env, pol, chunk, start_lives, args.x_lim, args.y_min, args.y_max
                )
                if died:
                    continue
                st = rs.parse_wram(rs.read_wram(env))
                nf = cur_f + len(c_acts)
                bhp = 0 if killed else st["boss_total_hp"]
                sc = (1_000_000.0 if killed else 0.0) + (start_bhp - bhp) * 2000.0 + st["hp"] * 750.0 - nf * 0.2
                ns = env.em.get_state()
                item = (sc, ns, act_list + [c_acts], nf, st["hp"], bhp, killed)
                cands.append(item)
                if killed and (winner is None or sc > winner[0]):
                    winner = item
        if winner is not None:
            print(f"[beam-boss] KILLED at step={step_i+1} f={winner[3]} hp={winner[4]} dt={time.monotonic()-t0:.1f}s", flush=True)
            break
        if not cands:
            print(f"[beam-boss] ALL DIED at step={step_i+1}", flush=True)
            break
        cands.sort(key=lambda c: c[0], reverse=True)
        # Keep diverse states: best overall + best with different HP or bhp
        chosen = [cands[0]]
        for c in cands[1:]:
            if len(chosen) >= width:
                break
            if all(abs(c[5] - ch[5]) >= 2 or c[4] != ch[4] for ch in chosen):
                chosen.append(c)
        if len(chosen) < width:
            chosen = cands[:width]
        frontier = chosen
        print(
            f"[beam-boss] step={step_i+1:2d}/{max_steps} f={frontier[0][3]:4d} "
            f"best_bhp={frontier[0][5]:2d} hp={frontier[0][4]} "
            f"top2=({[(c[5], c[4]) for c in frontier]}) dt={time.monotonic()-t0:.1f}s",
            flush=True,
        )

    best = winner if winner is not None else frontier[0]
    full_acts = np.concatenate(best[2], axis=0) if best[2] else np.zeros((0, 12), dtype=np.int8)
    env.close()
    out_npz = rs.ROUTE_DIR / f"{args.out}.npz"
    st_end = rs.replay_and_save_end(
        args.state,
        full_acts,
        out_npz,
        save_next_state=args.save_state or None,
        screenshot_path=rs.ROUTE_DIR / f"{args.out}.png",
    )
    print(f"Saved {out_npz} ({len(full_acts)}f) -> hp={st_end['hp']} bhp={st_end['boss_hp']} active={st_end['boss_active']}", flush=True)
    return 0 if winner is not None else 1


def _andross_state(w: Any) -> tuple[int, int, int, int, bool]:
    """Return (shp, left_eye_hp, right_eye_hp, core_hp, alive) for Andross at 0x062a."""
    nxt, prv = struct.unpack_from("<HH", w, 0x062A)
    alive = (nxt != 0 or prv != 0)
    shp = struct.unpack_from("<H", w, 0x062A + 4)[0]
    b22 = w[0x062A + 0x22]
    b23 = w[0x062A + 0x23]
    b24 = w[0x062A + 0x24]
    return shp, b22, b23, b24, alive


def _step_andross_policy(
    env: Any,
    pol: tuple[str, float, float, int, bool],
    frames: int,
    start_lives: int,
    seen_core: bool,
) -> tuple[np.ndarray, bool, bool, bool]:
    """Run one Andross policy for `frames`; returns (actions, killed, died, seen_core)."""
    _, tx, ty, rp, use_bomb = pol
    acts = np.zeros((frames, 12), dtype=np.int8)
    dead_streak = 0
    for f in range(frames):
        w = rs.read_wram(env)
        st = rs.parse_wram(w)
        if st["lives"] < start_lives or st["hp"] <= 0:
            return acts[:f], False, True, seen_core
        shp, b22, b23, b24, alive = _andross_state(w)
        if b24 == 30 and shp in (0xD144, 0xD160):
            seen_core = True
        if seen_core and (not alive or (b22 == 0 and b23 == 0 and b24 == 0)):
            dead_streak += 1
            if dead_streak >= 60:
                return acts[:f], True, False, seen_core
        else:
            dead_streak = 0

        act = acts[f]
        if f % 4 < 2:
            act[rs.SNES_IDX["Y"]] = 1
        if use_bomb and st["bombs"] > 0 and ((10 <= f < 15) or (55 <= f < 60)):
            act[rs.SNES_IDX["A"]] = 1
        if st["px"] < tx - 4:
            act[rs.SNES_IDX["RIGHT"]] = 1
        elif st["px"] > tx + 4:
            act[rs.SNES_IDX["LEFT"]] = 1
        if st["py"] < ty - 4:
            act[rs.SNES_IDX["UP"]] = 1
        elif st["py"] > ty + 4:
            act[rs.SNES_IDX["DOWN"]] = 1
        if rp > 0:
            rm = f % rp
            if (0 <= rm < 4) or (8 <= rm < 12):
                act[rs.SNES_IDX["L" if (f // rp) % 2 == 0 else "R"]] = 1
        env.em.set_button_mask(act)
        env.em.step()
    return acts, False, False, seen_core


def cmd_kill_andross(args: argparse.Namespace) -> int:
    add_custom_integrations(rs.GAME_DIR)
    env = make_env(game=rs.GAME, state=args.state, game_dir=rs.GAME_DIR, render_mode=None)
    env.reset()
    st0 = rs.parse_wram(rs.read_wram(env))
    start_lives = st0["lives"]

    eye_policies = [
        ("reye_hi", 35.0, -200.0, 0, False),
        ("reye_wide", 110.0, -160.0, 0, False),
        ("reye_mid", 70.0, -180.0, 50, False),
        ("leye_hi", -70.0, -200.0, 0, False),
        ("leye_wide", -110.0, -160.0, 0, False),
        ("evade_l", -210.0, -160.0, 45, False),
        ("evade_r", 210.0, -160.0, 45, False),
        ("evade_low", 0.0, 40.0, 50, False),
    ]
    cube_policies = [
        ("cube_c", 0.0, -100.0, 0, False),
        ("cube_hi", 0.0, -170.0, 0, False),
        ("cube_lo", 0.0, -30.0, 0, False),
        ("cube_bomb", 0.0, -100.0, 0, True),
        ("cube_l", -70.0, -100.0, 50, False),
        ("cube_r", 70.0, -100.0, 50, False),
        ("evade_l", -210.0, -150.0, 45, False),
        ("evade_r", 210.0, -150.0, 45, False),
    ]

    chunk = int(args.chunk)
    width = int(args.width)
    max_steps = int(args.max_frames // chunk)
    # (score, state_bytes, acts_list, frames, hp, b22, b23, b24, seen_core, killed)
    frontier: list[tuple[float, bytes, list[np.ndarray], int, int, int, int, int, bool, bool]] = [
        (0.0, env.em.get_state(), [], 0, st0["hp"], 16, 16, 30, False, False)
    ]
    winner = None
    t0 = time.monotonic()

    for step_i in range(max_steps):
        cands = []
        for _, s_bytes, act_list, cur_f, _, b22_prev, b23_prev, _, sc_prev, _ in frontier:
            pols = cube_policies if (b22_prev == 0 and b23_prev == 0) else eye_policies
            for pol in pols:
                env.em.set_state(s_bytes)
                c_acts, killed, died, sc_now = _step_andross_policy(
                    env, pol, chunk, start_lives, sc_prev
                )
                if died:
                    continue
                w = rs.read_wram(env)
                st = rs.parse_wram(w)
                shp, b22, b23, b24, alive = _andross_state(w)
                nf = cur_f + len(c_acts)
                eff_b24 = 0 if killed else (b24 if sc_now else 30)
                eye_dmg = (16 - min(16, b22)) + (16 - min(16, b23))
                core_dmg = 30 - min(30, eff_b24)
                sc = (
                    (5_000_000.0 if killed else 0.0)
                    + eye_dmg * 6000.0
                    + core_dmg * 12000.0
                    + st["hp"] * 1200.0
                    + st["bombs"] * 400.0
                    - nf * 0.2
                )
                ns = env.em.get_state()
                item = (sc, ns, act_list + [c_acts], nf, st["hp"], b22, b23, eff_b24, sc_now, killed)
                cands.append(item)
                if killed and (winner is None or sc > winner[0]):
                    winner = item
        if winner is not None:
            print(f"[andross] KILLED at step={step_i+1} f={winner[3]} hp={winner[4]} dt={time.monotonic()-t0:.1f}s", flush=True)
            break
        if not cands:
            print(f"[andross] ALL DIED at step={step_i+1}", flush=True)
            break
        cands.sort(key=lambda c: c[0], reverse=True)
        chosen = [cands[0]]
        for c in cands[1:]:
            if len(chosen) >= width:
                break
            if all((c[5], c[6], c[7], c[4]) != (ch[5], ch[6], ch[7], ch[4]) for ch in chosen):
                chosen.append(c)
        if len(chosen) < width:
            chosen = cands[:width]
        frontier = chosen
        b0 = frontier[0]
        print(
            f"[andross] step={step_i+1:2d}/{max_steps} f={b0[3]:4d} hp={b0[4]:2d} "
            f"eyes=({b0[5]:2d},{b0[6]:2d}) core={b0[7]:2d} dt={time.monotonic()-t0:.1f}s",
            flush=True,
        )

    best = winner if winner is not None else frontier[0]
    full_acts = np.concatenate(best[2], axis=0) if best[2] else np.zeros((0, 12), dtype=np.int8)
    env.close()
    out_npz = rs.ROUTE_DIR / f"{args.out}.npz"
    st_end = rs.replay_and_save_end(
        args.state,
        full_acts,
        out_npz,
        save_next_state=args.save_state or None,
        screenshot_path=rs.ROUTE_DIR / f"{args.out}.png",
    )
    print(f"Saved {out_npz} ({len(full_acts)}f) -> hp={st_end['hp']} bombs={st_end['bombs']} lives={st_end['lives']}", flush=True)
    return 0 if winner is not None else 1


def main() -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    pb = sub.add_parser("beam-boss")
    pb.add_argument("--state", required=True)
    pb.add_argument("--out", required=True)
    pb.add_argument("--save-state", default="")
    pb.add_argument("--max-frames", type=int, default=6000)
    pb.add_argument("--chunk", type=int, default=260)
    pb.add_argument("--width", type=int, default=2)
    pb.add_argument("--ty", type=float, default=-260.0)
    pb.add_argument("--x-scale", type=float, default=0.50)
    pb.add_argument("--use-boss-y", action="store_true")
    pb.add_argument("--y-off", type=float, default=0.0)
    pb.add_argument("--evade-y", type=float, default=-120.0)
    pb.add_argument("--x-lim", type=int, default=460)
    pb.add_argument("--y-min", type=int, default=-280)
    pb.add_argument("--y-max", type=int, default=-60)

    pa = sub.add_parser("kill-andross")
    pa.add_argument("--state", required=True)
    pa.add_argument("--out", required=True)
    pa.add_argument("--save-state", default="")
    pa.add_argument("--max-frames", type=int, default=6000)
    pa.add_argument("--chunk", type=int, default=180)
    pa.add_argument("--width", type=int, default=2)

    args = p.parse_args()
    if args.cmd == "beam-boss":
        return cmd_beam_boss(args)
    if args.cmd == "kill-andross":
        return cmd_kill_andross(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
