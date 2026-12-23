"""Stage 6-4 boss rush, Emperor Pete, and ending solver for The Magical Quest (SNES)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

from magical_quest.evaluators import eval_area_advance, eval_boss_fight
from magical_quest.route_builder import (
    ROOT,
    _row_to_mask,
    dump_screenshot,
    load_segment,
    make_mq_fast_env,
    mq_beam_search,
    mq_snapshot,
    save_segment,
    u16,
)
from magical_quest.scripts.advance import inspect_actors, wait_until_controllable
from retro_harness.search import chord


def solve_rush2_boss() -> None:
    _, st_sp, _ = load_segment("101_s6_4_rush2_spawn")
    env = make_mq_fast_env(st_sp)
    print("Start 101:", mq_snapshot(env.wram), "b00=", env.wram[0x07B0], "b11=", env.wram[0x07C1], flush=True)
    ctx = {
        "boss_addr": 0x07B0,
        "hp_off": 0x11,
        "max_boss_hp": 55,
        "min_hp": 2,
        "min_lives": 2,
        "dmg_weight": 5000.0,
        "hp_weight": 1000.0,
        "dist_weight": 0.4,
        "y_bonus": 1.2,
        "bucket_hp_div": 4,
        "orig_stage": 6,
        "orig_sub_a": 7,
    }
    chords = ("R+B", "L+B", "B", "R", "L", "R+Y", "L+Y", "Y", "-")
    res = mq_beam_search(
        st_sp,
        eval_boss_fight,
        chords,
        chunk=10,
        width=18,
        max_steps=180,
        jobs=2,
        user_ctx=ctx,
        early_check_every=5,
        log_every=20,
        stall_steps=45,
    )
    print(f"result: found={res.found} f={res.frames} score={res.best_score:.1f} dt={res.elapsed_s:.1f}s", flush=True)
    assert res.final_state is not None
    env.em.set_state(res.final_state)
    snap = mq_snapshot(env.wram)
    print("end snap:", snap, "b00=", env.wram[0x07B0], "b11=", env.wram[0x07C1], flush=True)
    save_segment(
        "102_s6_4_rush2_kill",
        res.actions,
        res.final_state,
        {"snap": snap, "found": res.found, "parent": "101_s6_4_rush2_spawn"},
    )
    dump_screenshot(res.final_state, ROOT / "logs/probe/seg102_s6_4_rush2_kill.png")


def solve_rush2_p2() -> None:
    _, st, _ = load_segment("102_s6_4_rush2_kill")
    env = make_mq_fast_env(st)
    print("Start 102:", mq_snapshot(env.wram), "b00=", env.wram[0x07B0], "b11=", env.wram[0x07C1], flush=True)
    ctx = {
        "boss_addr": 0x07B0,
        "hp_off": 0x11,
        "max_boss_hp": 22,
        "min_hp": 2,
        "min_lives": 2,
        "dmg_weight": 5000.0,
        "hp_weight": 1000.0,
        "dist_weight": 0.4,
        "y_bonus": 1.2,
        "bucket_hp_div": 4,
        "orig_stage": 6,
        "orig_sub_a": 7,
    }
    chords = ("R+B", "L+B", "B", "R", "L", "R+Y", "L+Y", "Y", "-")
    res = mq_beam_search(
        st,
        eval_boss_fight,
        chords,
        chunk=10,
        width=18,
        max_steps=160,
        jobs=2,
        user_ctx=ctx,
        early_check_every=5,
        log_every=20,
        stall_steps=45,
    )
    print(f"result: found={res.found} f={res.frames} score={res.best_score:.1f} dt={res.elapsed_s:.1f}s", flush=True)
    assert res.final_state is not None
    env.em.set_state(res.final_state)
    snap = mq_snapshot(env.wram)
    print("end snap:", snap, "b00=", env.wram[0x07B0], "b11=", env.wram[0x07C1], flush=True)
    save_segment(
        "103_s6_4_rush2_p2",
        res.actions,
        res.final_state,
        {"snap": snap, "found": res.found, "parent": "102_s6_4_rush2_kill"},
    )
    dump_screenshot(res.final_state, ROOT / "logs/probe/seg103_s6_4_rush2_p2.png")


def climb_from_104() -> None:
    _, st, _ = load_segment("104_s6_4_to_rush3")
    env = make_mq_fast_env(st)
    print("Start 104:", mq_snapshot(env.wram), flush=True)
    ctx = {
        "mode": "up",
        "orig_stage": 6,
        "orig_sub_a": 3,
        "min_lives": 2,
        "min_hp": 2,
        "min_x": 920,
        "detect_transition": False,
        "hp_weight": 200.0,
        "x_bias": 0.05,
        "target_y": 150,
        "min_trans_frame": 30,
        "bucket_x": 16,
        "bucket_y": 16,
        "max_y": 550,
    }
    chords = ("R+B", "L+B", "B", "R", "L", "R+Y", "L+Y", "Y", "U", "-")
    res = mq_beam_search(
        st,
        eval_area_advance,
        chords,
        chunk=10,
        width=20,
        max_steps=140,
        jobs=2,
        user_ctx=ctx,
        early_check_every=5,
        log_every=20,
        stall_steps=35,
    )
    print(f"result: found={res.found} f={res.frames} score={res.best_score:.1f} dt={res.elapsed_s:.1f}s", flush=True)
    assert res.final_state is not None
    env.em.set_state(res.final_state)
    snap = mq_snapshot(env.wram)
    print("end snap:", snap, flush=True)
    save_segment(
        "105_s6_3_climb_top",
        res.actions,
        res.final_state,
        {"snap": snap, "found": res.found, "parent": "104_s6_4_to_rush3"},
    )
    dump_screenshot(res.final_state, ROOT / "logs/probe/seg105_s6_3_climb_top.png")


def climb_as_climber() -> None:
    _, st, _ = load_segment("104_s6_4_to_rush3")
    env = make_mq_fast_env(st)
    from magical_quest.route_builder import BTN_A, BTN_R, BTN_RIGHT
    def mk(*idxs):
        r = np.zeros(12, dtype=np.int8)
        for i in idxs: r[i] = 1
        return r, _row_to_mask(r)
    rN, mN = mk()
    rR1, mR1 = mk(BTN_R)
    rA, mA = mk(BTN_A)
    base = []
    def bstep(r, m, n=1):
        for _ in range(n):
            env.em.step_mask(m); base.append(r)
    bstep(rN, mN, 10); bstep(rR1, mR1, 2); bstep(rN, mN, 15); bstep(rA, mA, 2); bstep(rN, mN, 140)
    st_c = env.em.get_state()
    ctx = {
        "mode": "right",
        "orig_stage": 6,
        "orig_sub_a": 3,
        "min_lives": 2,
        "min_hp": 2,
        "min_x": 930,
        "max_y": 540,
        "detect_transition": False,
        "hp_weight": 150.0,
        "y_bias": 3.0,
        "target_x": 1400,
        "bucket_x": 16,
        "bucket_y": 16,
    }
    chords = ("R+B", "R+Y", "R+B+Y", "R", "U", "B", "Y", "-")
    res = mq_beam_search(
        st_c,
        eval_area_advance,
        chords,
        chunk=8,
        width=20,
        max_steps=100,
        jobs=2,
        user_ctx=ctx,
        early_check_every=4,
        log_every=20,
        stall_steps=30,
    )
    print(f"result: found={res.found} f={res.frames} score={res.best_score:.1f} dt={res.elapsed_s:.1f}s", flush=True)
    assert res.final_state is not None
    acts = np.concatenate([np.stack(base).astype(np.int8), res.actions], axis=0)
    env.em.set_state(res.final_state)
    snap = mq_snapshot(env.wram)
    print("end snap:", snap, flush=True)
    save_segment("105_s6_3_climber_r", acts, res.final_state, {"snap": snap, "found": res.found, "parent": "104_s6_4_to_rush3"})
    dump_screenshot(res.final_state, ROOT / "logs/probe/seg105_s6_3_climber_r.png")


def advance_from_96_367() -> None:
    _, st, _ = load_segment("96_s6_3_on_367")
    env = make_mq_fast_env(st)
    print("Start 96_s6_3_on_367:", mq_snapshot(env.wram), flush=True)
    ctx = {
        "mode": "right",
        "orig_stage": 6,
        "orig_sub_a": 3,
        "min_lives": 2,
        "min_hp": 3,
        "max_y": 420,
        "hp_weight": 300.0,
        "magic_weight": 200.0,
        "bucket_x": 20,
        "bucket_y": 24,
    }
    chords = ("R", "R+B", "R+Y", "R+B+Y", "B", "L+B", "Y", "-")
    res = mq_beam_search(
        st,
        eval_area_advance,
        chords,
        chunk=12,
        width=18,
        max_steps=180,
        jobs=2,
        user_ctx=ctx,
        early_check_every=6,
        log_every=20,
        stall_steps=35,
    )
    print(f"result: found={res.found} f={res.frames} score={res.best_score:.1f} dt={res.elapsed_s:.1f}s", flush=True)
    assert res.final_state is not None
    acts = res.actions
    st_end = res.final_state
    if res.found:
        w_acts, st_end = wait_until_controllable(st_end, max_frames=300)
        if len(w_acts):
            acts = np.concatenate([acts, w_acts], axis=0)
    env.em.set_state(st_end)
    snap = mq_snapshot(env.wram)
    print("end snap:", snap, flush=True)
    save_segment(
        "97b_s6_3_to_pete",
        acts,
        st_end,
        {"snap": snap, "found": res.found, "parent": "96_s6_3_on_367"},
    )
    dump_screenshot(st_end, ROOT / "logs/probe/seg97b_s6_3_to_pete.png")


def climb_from_97b() -> None:
    _, st, _ = load_segment("97b_s6_3_to_pete")
    env = make_mq_fast_env(st)
    print("Start 97b:", mq_snapshot(env.wram), flush=True)
    ctx = {
        "mode": "up",
        "orig_stage": 6,
        "orig_sub_a": 3,
        "min_lives": 2,
        "min_hp": 3,
        "max_y": 460,
        "hp_weight": 300.0,
        "magic_weight": 200.0,
        "bucket_x": 20,
        "bucket_y": 20,
        "target_y": 50,
    }
    chords = ("L+B", "R+B", "B", "L", "R", "L+Y", "R+Y", "Y", "-")
    res = mq_beam_search(
        st,
        eval_area_advance,
        chords,
        chunk=10,
        width=20,
        max_steps=160,
        jobs=2,
        user_ctx=ctx,
        early_check_every=5,
        log_every=20,
        stall_steps=35,
    )
    print(f"result: found={res.found} f={res.frames} score={res.best_score:.1f} dt={res.elapsed_s:.1f}s", flush=True)
    assert res.final_state is not None
    acts = res.actions
    st_end = res.final_state
    if res.found:
        w_acts, st_end = wait_until_controllable(st_end, max_frames=300)
        if len(w_acts):
            acts = np.concatenate([acts, w_acts], axis=0)
    env.em.set_state(st_end)
    snap = mq_snapshot(env.wram)
    print("end snap:", snap, flush=True)
    save_segment(
        "98b_s6_3_climb_up",
        acts,
        st_end,
        {"snap": snap, "found": res.found, "parent": "97b_s6_3_to_pete"},
    )
    dump_screenshot(st_end, ROOT / "logs/probe/seg98b_s6_3_climb_up.png")


def enter_pete_from_98b() -> None:
    _, st, _ = load_segment("98b_s6_3_climb_up")
    env = make_mq_fast_env(st)
    print("Start 98b:", mq_snapshot(env.wram), flush=True)
    ctx = {
        "mode": "left",
        "orig_stage": 6,
        "orig_sub_a": 3,
        "min_lives": 2,
        "min_hp": 3,
        "max_y": 210,
        "y_bias": 2.5,
        "hp_weight": 300.0,
        "magic_weight": 200.0,
        "bucket_x": 18,
        "bucket_y": 18,
    }
    chords = ("L+B", "L", "R+B", "B", "L+Y", "R", "Y", "-")
    res = mq_beam_search(
        st,
        eval_area_advance,
        chords,
        chunk=10,
        width=20,
        max_steps=160,
        jobs=2,
        user_ctx=ctx,
        early_check_every=5,
        log_every=20,
        stall_steps=35,
    )
    print(f"result: found={res.found} f={res.frames} score={res.best_score:.1f} dt={res.elapsed_s:.1f}s", flush=True)
    assert res.final_state is not None
    acts = res.actions
    st_end = res.final_state
    if res.found:
        w_acts, st_end = wait_until_controllable(st_end, max_frames=350)
        if len(w_acts):
            acts = np.concatenate([acts, w_acts], axis=0)
    env.em.set_state(st_end)
    snap = mq_snapshot(env.wram)
    print("end snap:", snap, flush=True)
    save_segment(
        "99b_s6_4_pete_entry",
        acts,
        st_end,
        {"snap": snap, "found": res.found, "parent": "98b_s6_3_climb_up"},
    )
    dump_screenshot(st_end, ROOT / "logs/probe/seg99b_s6_4_pete_entry.png")


def solve_pete_phase(prev_seg: str, new_seg: str, max_steps: int = 180, min_hp: int = 2) -> None:
    _, st, _ = load_segment(prev_seg)
    env = make_mq_fast_env(st)
    cur_hp = int(env.wram[0x07C1])
    print(
        f"=== {new_seg} from {prev_seg}: {mq_snapshot(env.wram)} "
        f"pete_b00={env.wram[0x07B0]} pete_hp(b11)={cur_hp} min_hp={min_hp} ===",
        flush=True,
    )
    ctx = {
        "boss_addr": 0x07B0,
        "hp_off": 0x11,
        "max_boss_hp": cur_hp if 0 < cur_hp <= 220 else 180,
        "min_hp": min_hp,
        "min_lives": 2,
        "dmg_weight": 8000.0,
        "hp_weight": 25000.0,
        "magic_weight": 1800.0,
        "dist_weight": 0.1,
        "bucket_hp_div": 5,
        "orig_stage": 6,
        "orig_sub_a": 4,
    }
    chords = ("Y", "B+Y", "R+Y", "L+Y", "B", "R+B", "L+B", "R", "L", "-")
    res = mq_beam_search(
        st,
        eval_boss_fight,
        chords,
        chunk=10,
        width=32,
        max_steps=max_steps,
        jobs=2,
        user_ctx=ctx,
        early_check_every=5,
        log_every=20,
        stall_steps=60,
    )
    print(f"result: found={res.found} f={res.frames} score={res.best_score:.1f} dt={res.elapsed_s:.1f}s", flush=True)
    assert res.final_state is not None
    env.em.set_state(res.final_state)
    snap = mq_snapshot(env.wram)
    print(
        f"end snap: {snap} pete_b00={env.wram[0x07B0]} pete_hp(b11)={env.wram[0x07C1]}",
        flush=True,
    )
    save_segment(
        new_seg,
        res.actions,
        res.final_state,
        {"snap": snap, "found": res.found, "parent": prev_seg, "pete_hp": int(env.wram[0x07C1])},
    )
    dump_screenshot(res.final_state, ROOT / f"logs/probe/seg_{new_seg}.png")


def solve_pete_ff(new_seg: str = "100b_s6_4_pete_ff", max_steps: int = 200) -> None:
    _, st99, _ = load_segment("99c_s6_4_left_door")
    env = make_mq_fast_env(st99)
    from magical_quest.route_builder import BTN_LEFT, BTN_RIGHT
    mN, mL, mR = 0, 1 << BTN_LEFT, 1 << BTN_RIGHT
    rN, rL, rR = np.zeros(12, dtype=np.int8), np.zeros(12, dtype=np.int8), np.zeros(12, dtype=np.int8)
    rL[BTN_LEFT] = 1
    rR[BTN_RIGHT] = 1
    pre: list[np.ndarray] = []
    def step(r, m, n=1):
        for _ in range(n):
            env.em.step_mask(m)
            pre.append(r)
    step(rN, mN, 150)
    for _ in range(60):
        step(rL, mL, 1)
        if u16(env.wram, 0x049C) <= 44:
            break
    step(rR, mR, 2)
    for f in range(400):
        step(rN, mN, 1)
        if env.wram[0x07B0] != 0 and env.wram[0x07B1] != 0 and f >= 120:
            break
    st_ff = env.em.get_state()
    cur_hp = int(env.wram[0x07C1])
    print(f"=== {new_seg} FF start: {mq_snapshot(env.wram)} pete_hp={cur_hp} pre_f={len(pre)} ===", flush=True)
    ctx = {
        "boss_addr": 0x07B0,
        "hp_off": 0x11,
        "max_boss_hp": cur_hp if 0 < cur_hp <= 220 else 180,
        "min_hp": 2,
        "min_lives": 2,
        "dmg_weight": 8000.0,
        "hp_weight": 8000.0,
        "water_weight": 600.0,
        "magic_weight": 500.0,
        "dist_weight": 0.1,
        "bucket_hp_div": 4,
        "orig_stage": 6,
        "orig_sub_a": 4,
    }
    chords = ("Y", "B+Y", "R+Y", "L+Y", "B", "R+B", "L+B", "R", "L", "-")
    res = mq_beam_search(
        st_ff,
        eval_boss_fight,
        chords,
        chunk=10,
        width=20,
        max_steps=max_steps,
        jobs=2,
        user_ctx=ctx,
        early_check_every=5,
        log_every=20,
        stall_steps=50,
    )
    print(f"result: found={res.found} f={res.frames} score={res.best_score:.1f} dt={res.elapsed_s:.1f}s", flush=True)
    assert res.final_state is not None
    acts = np.concatenate([np.stack(pre).astype(np.int8), res.actions], axis=0)
    env.em.set_state(res.final_state)
    snap = mq_snapshot(env.wram)
    print(f"end snap: {snap} pete_b00={env.wram[0x07B0]} pete_hp={env.wram[0x07C1]}", flush=True)
    save_segment(
        new_seg,
        acts,
        res.final_state,
        {"snap": snap, "found": res.found, "parent": "99c_s6_4_left_door", "pete_hp": int(env.wram[0x07C1])},
    )
    dump_screenshot(res.final_state, ROOT / f"logs/probe/seg_{new_seg}.png")


def solve_pete_ff_cont(prev_seg: str, new_seg: str, max_steps: int = 220, min_hp: int = 2) -> None:
    _, st, _ = load_segment(prev_seg)
    env = make_mq_fast_env(st)
    cur_hp = int(env.wram[0x07C1])
    print(f"=== {new_seg} from {prev_seg}: {mq_snapshot(env.wram)} pete_hp={cur_hp} min_hp={min_hp} ===", flush=True)
    ctx = {
        "boss_addr": 0x07B0,
        "hp_off": 0x11,
        "max_boss_hp": cur_hp if 0 < cur_hp <= 220 else 180,
        "min_hp": min_hp,
        "min_lives": 2,
        "dmg_weight": 8000.0,
        "hp_weight": 15000.0,
        "water_weight": 600.0,
        "magic_weight": 500.0,
        "dist_weight": 0.1,
        "bucket_hp_div": 4,
        "orig_stage": 6,
        "orig_sub_a": 4,
    }
    chords = ("Y", "B+Y", "R+Y", "L+Y", "B", "R+B", "L+B", "R", "L", "-")
    res = mq_beam_search(
        st,
        eval_boss_fight,
        chords,
        chunk=10,
        width=32,
        max_steps=max_steps,
        jobs=2,
        user_ctx=ctx,
        early_check_every=5,
        log_every=20,
        stall_steps=60,
    )
    print(f"result: found={res.found} f={res.frames} score={res.best_score:.1f} dt={res.elapsed_s:.1f}s", flush=True)
    assert res.final_state is not None
    env.em.set_state(res.final_state)
    snap = mq_snapshot(env.wram)
    print(f"end snap: {snap} pete_b00={env.wram[0x07B0]} pete_hp={env.wram[0x07C1]}", flush=True)
    save_segment(
        new_seg,
        res.actions,
        res.final_state,
        {"snap": snap, "found": res.found, "parent": prev_seg, "pete_hp": int(env.wram[0x07C1])},
    )
    dump_screenshot(res.final_state, ROOT / f"logs/probe/seg_{new_seg}.png")


if __name__ == "__main__":
    os.environ.setdefault("RETRO_MAX_JOBS", "3")
    cmd = sys.argv[1] if len(sys.argv) > 1 else "rush2"
    if cmd == "rush2":
        solve_rush2_boss()
    elif cmd == "rush2_p2":
        solve_rush2_p2()
    elif cmd == "climb104":
        climb_from_104()
    elif cmd == "climber_r":
        climb_as_climber()
    elif cmd == "adv96":
        advance_from_96_367()
    elif cmd == "climb97b":
        climb_from_97b()
    elif cmd == "to_pete":
        enter_pete_from_98b()
    elif cmd == "pete":
        prev_s = sys.argv[2] if len(sys.argv) > 2 else "100_s6_4_pete_ready"
        new_s = sys.argv[3] if len(sys.argv) > 3 else "101_s6_4_pete_p1"
        ms = int(sys.argv[4]) if len(sys.argv) > 4 else 180
        mh = int(sys.argv[5]) if len(sys.argv) > 5 else 2
        solve_pete_phase(prev_s, new_s, ms, mh)
    elif cmd == "pete_ff":
        solve_pete_ff()
    elif cmd == "pete_ff_cont":
        prev_s = sys.argv[2]
        new_s = sys.argv[3]
        ms = int(sys.argv[4]) if len(sys.argv) > 4 else 220
        mh = int(sys.argv[5]) if len(sys.argv) > 5 else 2
        solve_pete_ff_cont(prev_s, new_s, ms, mh)
