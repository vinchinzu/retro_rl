#!/usr/bin/env python3
"""Full-game Clean Bronze M7 solver for Mega Man 2 (NES).

Chains verified checkpoints strictly from cold power-on (0 RAM writes, 0 mid-run
state loads on final replay) across:
  1. Metal Man  -> Metal Blade
  2. Wood Man   -> Leaf Shield
  3. Air Man    -> Air Shooter + Item-2
  4. Crash Man  -> Crash Bomber
  5. Flash Man  -> Time Stopper + Item-3
  6. Quick Man  -> Quick Boomerang
  7. Bubble Man -> Bubble Lead
  8. Heat Man   -> Atomic Fire + Item-1
  9. Wily 1..6  -> Mecha Dragon, Picopico-kun, Guts Tank, Boobeam Trap,
                   Boss Rush + Wily Machine 2, Alien -> Ending & Credits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("PYGLET_HEADLESS", "1")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from mega_man_2.paths import GAME, GAME_DIR, RECORDINGS_DIR
from mega_man_2.solver import (
    ROM_PATH,
    ADDR_AMMO_AIR,
    ADDR_AMMO_BUBBLE,
    ADDR_AMMO_CRASH,
    ADDR_AMMO_FLASH,
    ADDR_AMMO_HEAT,
    ADDR_AMMO_ITEM1,
    ADDR_AMMO_ITEM2,
    ADDR_AMMO_ITEM3,
    ADDR_AMMO_METAL,
    ADDR_AMMO_QUICK,
    ADDR_AMMO_WOOD,
    ADDR_BOSS_HP,
    ADDR_ITEMS,
    ADDR_PLAYER_HP,
    ADDR_PRG_BANK,
    ADDR_STAGE,
    ADDR_WEAPONS,
    BOSS_CHORDS,
    BOSS_DEDUP_ADDRS,
    CURSOR_AIR,
    CURSOR_BUBBLE,
    CURSOR_CRASH,
    CURSOR_FLASH,
    CURSOR_HEAT,
    CURSOR_METAL,
    CURSOR_QUICK,
    CURSOR_WOOD,
    DEFAULT_DEDUP_ADDRS,
    ITEM_CHORDS,
    LADDER_DOWN_CHORDS,
    LADDER_UP_CHORDS,
    LEFT_CHORDS,
    METAL_BOSS_CHORDS,
    RIGHT_CHORDS,
    SEGMENTS_DIR,
    STAGE_AIR,
    STAGE_BUBBLE,
    STAGE_CRASH,
    STAGE_FLASH,
    STAGE_HEAT,
    STAGE_METAL,
    STAGE_QUICK,
    STAGE_WILY1,
    STAGE_WILY2,
    STAGE_WILY3,
    STAGE_WILY4,
    STAGE_WILY5,
    STAGE_WILY6,
    STAGE_WOOD,
    WEAP_AIR,
    WEAP_BUBBLE,
    WEAP_BUSTER,
    WEAP_CRASH,
    WEAP_FLASH,
    WEAP_HEAT,
    WEAP_ITEM1,
    WEAP_ITEM2,
    WEAP_ITEM3,
    WEAP_METAL,
    WEAP_QUICK,
    WEAP_WOOD,
    advance_post_robot_master,
    advance_to_boss_active,
    advance_wily5_return_to_hub,
    advance_wily_transition,
    build_boot_to_stage_select,
    eval_boobeam,
    eval_boss,
    eval_stage,
    eval_wily5_pod,
    has_checkpoint,
    load_checkpoint,
    make_mm2_env,
    make_mm2_factory,
    replay_power_on,
    run_segment,
    save_checkpoint,
    select_stage_from_menu,
    snap_ram,
    switch_weapon,
    wait_scroll,
)

JOBS = min(2, int(os.environ.get("RETRO_MAX_JOBS", "2")))


def _cat(parts: Sequence[np.ndarray]) -> np.ndarray:
    non_empty = [p for p in parts if len(p) > 0]
    if not non_empty:
        return np.zeros((0, 9), dtype=np.int8)
    return np.concatenate(non_empty, axis=0).astype(np.int8, copy=False)


def _fmt_info(info: dict[str, Any]) -> str:
    return (
        f"stg={info['stage']} scr={info['scr']} pscr={info['pscr']} "
        f"sx={info['sx']} sy={info['sy']} hp={info['hp']} bhp={info['boss_hp']} "
        f"weap={info['weap']} w={hex(info['weapons'])} it={hex(info['items'])} "
        f"cam_st={info['cam_st']}"
    )


def solve_leg(
    env: Any,
    factory: Any,
    cur_st: bytes,
    label: str,
    *,
    ctx: dict[str, Any],
    chords: Sequence[str] = RIGHT_CHORDS,
    eval_fn: Any = eval_stage,
    chunk: int = 8,
    width: int = 18,
    max_steps: int = 160,
    early_check_every: int = 2,
    max_per_bucket: int = 2,
    dedup_addrs: Sequence[int] | None = DEFAULT_DEDUP_ADDRS,
    dedup_scope: str = "global",
    log_every: int = 40,
    allow_partial: bool = False,
    stall_steps: int = 0,
    max_wall_s: float = 0.0,
) -> tuple[np.ndarray, bytes, dict[str, int], bool]:
    res = run_segment(
        cur_st,
        factory,
        ctx=ctx,
        chords=chords,
        eval_fn=eval_fn,
        chunk=chunk,
        width=width,
        max_steps=max_steps,
        jobs=JOBS,
        early_check_every=early_check_every,
        max_per_bucket=max_per_bucket,
        dedup_addrs=dedup_addrs,
        dedup_scope=dedup_scope,
        log_every=log_every,
        stall_steps=stall_steps,
        max_wall_s=max_wall_s,
    )
    if res.final_state is None:
        raise RuntimeError(f"[{label}] beam_search returned no state (stop={res.stop_reason})")
    env.em.set_state(res.final_state)
    end_info = snap_ram(env.read_ram())
    print(
        f"[{label}] found={res.found} f={res.frames} dt={res.elapsed_s:.1f}s "
        f"dedup={res.states_deduped} -> {_fmt_info(end_info)}",
        flush=True,
    )
    if not res.found and not allow_partial:
        raise RuntimeError(f"[{label}] did not reach goal (stop={res.stop_reason})")
    return res.actions, res.final_state, end_info, res.found


def crawl_stage_to_boss(
    env: Any,
    factory: Any,
    start_st: bytes,
    stage_id: int,
    name: str,
    *,
    screen_modes: dict[int, str] | None = None,
    screen_extra_ctx: dict[int, dict[str, Any]] | None = None,
    default_mode: str = "right",
    screen_step: int = 2,
    max_legs: int = 28,
    width: int = 20,
    chunk: int = 8,
    max_steps: int = 150,
    min_hp: int = 1,
    min_ammo: dict[int, int] | None = None,
    preserve_ammo_addr: int | None = None,
    forbid_screens_fn: Any = None,
    stop_at_scr: int | None = None,
) -> tuple[np.ndarray, bytes, dict[str, int]]:
    """Crawl a Mega Man 2 stage leg-by-leg using automatic scroll/door handling.

    ``screen_modes`` maps screen index -> one of ``"right"``, ``"left"``,
    ``"up"``, ``"down"``, ``"right_up"``, ``"left_up"``, ``"right_down"``,
    ``"left_down"``, ``"item2"``. If a horizontal leg stalls on a screen,
    automatically tries ``"up"``, ``"down"``, ``"left"`` to discover ladders/shafts.
    """
    modes = dict(screen_modes or {})
    parts: list[np.ndarray] = []
    st = start_st
    visited_scr_history: list[int] = []
    # Track which vertical entry we just used on the current screen so we never ping-pong back!
    entry_dir_by_scr: dict[int, str] = {}

    def _mode_params(mode: str, cur: dict[str, int]) -> tuple[dict[str, Any], Sequence[str], int]:
        scr = cur["scr"]
        base_forbid: tuple[int, ...] = ()
        if forbid_screens_fn is not None:
            base_forbid = tuple(forbid_screens_fn(scr))
        elif scr > 0 and mode in ("right", "up", "down"):
            base_forbid = tuple(range(0, max(0, scr - 1)))
        ed = entry_dir_by_scr.get(scr, "")
        common: dict[str, Any] = {
            "start_stage": stage_id,
            "start_lives": cur["lives"],
            "goal_type": "boss_room",
            "stop_on_vscroll": True,
            "forbid_vscroll_up": (ed == "from_top") or (mode in ("down", "right_down", "left_down")),
            "forbid_vscroll_down": (ed == "from_bottom") or (mode in ("up", "right_up", "left_up")),
            "hp_weight": 60.0,
            "min_hp": min_hp,
            "forbid_screens": base_forbid,
        }
        if min_ammo is not None:
            common["min_ammo"] = min_ammo
        if preserve_ammo_addr is not None:
            common["preserve_ammo_addr"] = preserve_ammo_addr
            common["ammo_weight"] = 20.0

        def _finish(chords_out: Sequence[str], ms: int) -> tuple[dict[str, Any], Sequence[str], int]:
            if screen_extra_ctx and scr in screen_extra_ctx:
                common.update(screen_extra_ctx[scr])
            return common, chords_out, ms

        if mode == "right":
            common.update(goal_scr=scr + screen_step, dir_x=1.0, use_wx=True, use_cam_prog=True)
            if scr in modes:
                common["forbid_vscroll_up"] = True
            return _finish(RIGHT_CHORDS, max_steps)
        if mode == "right_high":
            common.update(goal_scr=scr + screen_step, dir_x=1.0, dir_y=-0.8, use_wx=True, use_cam_prog=True)
            air_chords = (
                "R+U+B/R/R", "U+B/-/-", "R+B/R/R", "R+A+B/R+A/R+A", "R+A", "R+A/R+A/R/R",
                "R", "L", "L+A", "A", "A+B/A/A", "-",
            )
            return _finish(air_chords, max(max_steps, 220))
        if mode == "left":
            common.update(goal_scr=scr + 1, dir_x=-1.0, use_wx=False, use_cam_prog=False)
            return _finish(LEFT_CHORDS, max_steps)
        if mode == "up":
            common.update(goal_scr=scr + 1, dir_x=0.0, dir_y=-1.0, use_wx=False, ladder_bonus=500.0)
            ch = tuple(c for c in LADDER_UP_CHORDS if "B" not in c) if preserve_ammo_addr in (ADDR_AMMO_ITEM1, ADDR_AMMO_ITEM3) else LADDER_UP_CHORDS
            return _finish(ch, max(max_steps, 200))
        if mode == "right_up":
            common.update(goal_scr=scr + 1, dir_x=1.0, dir_y=-1.0, use_wx=False, ladder_bonus=500.0)
            ch = tuple(c for c in LADDER_UP_CHORDS if "B" not in c) if preserve_ammo_addr in (ADDR_AMMO_ITEM1, ADDR_AMMO_ITEM3) else LADDER_UP_CHORDS
            return _finish(ch, max(max_steps, 180))
        if mode == "left_up":
            common.update(goal_scr=scr + 1, dir_x=-0.5, dir_y=-1.0, use_wx=False, ladder_bonus=500.0)
            ch = tuple(c for c in LADDER_UP_CHORDS if "B" not in c) if preserve_ammo_addr in (ADDR_AMMO_ITEM1, ADDR_AMMO_ITEM3) else LADDER_UP_CHORDS
            return _finish(ch, max_steps)
        if mode == "down":
            common.update(goal_scr=scr + 1, dir_x=0.0, dir_y=1.0, use_wx=False, ladder_bonus=200.0)
            return _finish(LADDER_DOWN_CHORDS, max_steps)
        if mode == "right_down":
            common.update(goal_scr=scr + 1, dir_x=0.6, dir_y=1.0, use_wx=True)
            return _finish(LADDER_DOWN_CHORDS, max_steps)
        if mode == "left_down":
            common.update(goal_scr=scr + 1, dir_x=-0.6, dir_y=1.0, use_wx=False)
            return _finish(LADDER_DOWN_CHORDS, max_steps)
        if mode == "laser_drop":
            common.update(goal_scr=scr + 1, dir_x=0.0, dir_y=1.5, use_wx=False)
            laser_chords = ("L", "R", "L+A", "R+A", "L+A/L+A/L/L", "R+A/R+A/R/R", "A", "D", "-")
            return _finish(laser_chords, max_steps)
        if mode == "water_right":
            common.update(goal_scr=scr + screen_step, dir_x=1.0, use_wx=True, use_cam_prog=True)
            water_chords = (
                "R", "R+A/R/R/R", "R+A/R+A/R/R", "R+A",
                "R+B/R/R", "R+U+B/R/R", "R+A+B/R+A/R+A", "U+B/-/-",
                "L", "L+A", "-",
            )
            return _finish(water_chords, max(max_steps, 240))
        if mode == "item_climb":
            common.update(
                goal_scr=scr + 1,
                dir_x=0.3,
                dir_y=-1.2,
                use_wx=False,
                ladder_bonus=400.0,
                stop_on_vscroll=True,
                forbid_vscroll_up=False,
            )
            return _finish(ITEM_CHORDS, max(max_steps, 220))
        if mode == "item2":
            common.update(
                goal_scr=scr + screen_step,
                dir_x=1.0,
                use_wx=True,
                use_cam_prog=True,
                require_grounded=False,
                stop_on_vscroll=False,
                forbid_vscroll_up=False,
                forbid_vscroll_down=False,
            )
            return _finish(ITEM_CHORDS, max(max_steps, 220))
        raise ValueError(f"Unknown mode {mode!r}")

    for leg in range(1, max_legs + 1):
        env.em.set_state(st)
        cur = snap_ram(env.read_ram())
        if cur["boss_hp"] > 0:
            break
        if stop_at_scr is not None and cur["scr"] >= stop_at_scr and cur["cam_st"] == 0:
            break
        if cur["cam_st"] in (2, 0x80):
            prev_scr = cur["scr"]
            wact, st, cur = wait_scroll(env, st)
            print(f"[{name}_scroll] f={len(wact)} -> {_fmt_info(cur)}", flush=True)
            parts.append(wact)
            if cur["scr"] != prev_scr:
                if cur["sy"] < 48:
                    entry_dir_by_scr[cur["scr"]] = "from_top"
                elif cur["sy"] > 190:
                    entry_dir_by_scr[cur["scr"]] = "from_bottom"
            if cur["boss_hp"] > 0:
                break
            if stop_at_scr is not None and cur["scr"] >= stop_at_scr:
                break

        scr = cur["scr"]
        visited_scr_history.append(scr)
        primary_mode = modes.get(scr, default_mode)
        fallbacks = [primary_mode]
        if scr not in modes:
            for alt in ("up", "down", "left", "right"):
                if alt not in fallbacks:
                    fallbacks.append(alt)

        advanced = False
        for mode in fallbacks:
            ctx, chords, msteps = _mode_params(mode, cur)
            # Use stall_steps=45 on fallback probes so we don't waste time on wrong directions
            st_cap = 45 if (mode != primary_mode) else (95 if mode == "right_high" else 65)
            use_chunk = 4 if mode == "laser_drop" else chunk
            use_width = max(width, 36) if mode in ("laser_drop", "water_right", "item_climb") else width
            try:
                act, nxt_st, nxt_info, found = solve_leg(
                    env, factory, st, f"{name}_l{leg}_s{scr}_{mode}",
                    ctx=ctx, chords=chords, chunk=use_chunk, width=use_width, max_steps=msteps,
                    allow_partial=True, stall_steps=st_cap,
                )
            except RuntimeError:
                continue
            moved = (
                found
                or nxt_info["boss_hp"] > 0
                or nxt_info["cam_st"] in (2, 0x80)
                or nxt_info["scr"] > cur["scr"]
                or abs(nxt_info["wx"] - cur["wx"]) > 24
            )
            good_partial = (
                nxt_info["scr"] > cur["scr"]
                and (nxt_info["tile"] in (1, 2, 5, 7) or (nxt_info["status"] in (0, 3, 4, 5) and nxt_info["sy"] < 192))
            )
            if found or good_partial or (mode == fallbacks[-1] and moved):
                parts.append(act)
                st = nxt_st
                cur = nxt_info
                advanced = True
                break
        if not advanced:
            from retro_harness.nes_campaign import dump_stall_png
            stall_png = RECORDINGS_DIR / "debug" / f"stall_{name}_l{leg}_s{scr}.png"
            dump_stall_png(ROM_PATH, st, stall_png)
            print(f"[{name}] saved stall png: {stall_png}", flush=True)
            raise RuntimeError(f"[{name}] stalled at leg {leg}: {_fmt_info(cur)}")

    # Ensure we finish any trailing scroll into boss room
    env.em.set_state(st)
    cur = snap_ram(env.read_ram())
    if cur["cam_st"] in (2, 0x80) or (cur["boss_hp"] > 0 and cur["boss_hp"] < 28):
        wact, st, cur = wait_scroll(env, st)
        print(f"[{name}_boss_scroll] f={len(wact)} -> {_fmt_info(cur)}", flush=True)
        parts.append(wact)
    return _cat(parts), st, cur


def ensure_boot(env: Any, force: bool = False) -> tuple[np.ndarray, bytes, dict[str, int]]:
    if not force and has_checkpoint("00_boot"):
        return load_checkpoint("00_boot")
    act, st, info = build_boot_to_stage_select(env)
    print(f"[00_boot] f={len(act)} {_fmt_info(info)}", flush=True)
    save_checkpoint("00_boot", act, st, info)
    return act, st, info


def solve_robot_master(
    env: Any,
    factory: Any,
    prev_st: bytes,
    *,
    ckpt: str,
    name: str,
    cursor: int,
    stage_id: int,
    stage_weapon: int,
    boss_weapon: int,
    boss_chords: Sequence[str] = BOSS_CHORDS,
    screen_modes: dict[int, str] | None = None,
    screen_extra_ctx: dict[int, dict[str, Any]] | None = None,
    default_mode: str = "right",
    screen_step: int = 2,
    width: int = 20,
    chunk: int = 8,
    boss_width: int = 24,
    boss_chunk: int = 6,
    expect_wily_cutscene: bool = False,
    force: bool = False,
) -> tuple[np.ndarray, bytes, dict[str, int]]:
    if not force and has_checkpoint(ckpt):
        return load_checkpoint(ckpt)

    entry_ckpt = f"{ckpt}_boss_entry"
    if not force and has_checkpoint(entry_ckpt):
        stage_act, st, info = load_checkpoint(entry_ckpt)
        parts = [stage_act]
        print(f"[{name}] loaded cached boss entry: {_fmt_info(info)}", flush=True)
    else:
        parts = []
        sel_act, st, info = select_stage_from_menu(env, prev_st, cursor, expected_stage=stage_id)
        print(f"[{name}_start] f={len(sel_act)} {_fmt_info(info)}", flush=True)
        parts.append(sel_act)

        if stage_weapon != WEAP_BUSTER:
            sw_act, st, info = switch_weapon(env, st, stage_weapon)
            print(f"[{name}_equip_stage] f={len(sw_act)} weap={info['weap']}", flush=True)
            parts.append(sw_act)

        pres_ammo = ADDR_AMMO_METAL if stage_weapon == WEAP_METAL else None
        crawl_act, st, info = crawl_stage_to_boss(
            env, factory, st, stage_id, name,
            screen_modes=screen_modes, screen_extra_ctx=screen_extra_ctx,
            default_mode=default_mode,
            screen_step=screen_step, width=width, chunk=chunk,
            preserve_ammo_addr=pres_ammo,
        )
        parts.append(crawl_act)

        if info["boss_hp"] == 0:
            act_fill, st, info = advance_to_boss_active(env, st, max_frames=300, walk_right_if_idle=True)
            print(f"[{name}_boss_ready] f={len(act_fill)} {_fmt_info(info)}", flush=True)
            parts.append(act_fill)
        if info["boss_hp"] == 0:
            raise RuntimeError(f"[{name}] did not reach boss: {_fmt_info(info)}")
        save_checkpoint(entry_ckpt, _cat(parts), st, info)

    # Switch to boss weakness weapon if different!
    env.em.set_state(st)
    info = snap_ram(env.read_ram())
    if info["weap"] != boss_weapon:
        sw_act, st, info = switch_weapon(env, st, boss_weapon)
        print(f"[{name}_equip_boss] f={len(sw_act)} weap={info['weap']}", flush=True)
        parts.append(sw_act)

    boss_ctx = {
        "start_stage": stage_id,
        "start_lives": info["lives"],
        "start_boss_hp": info["boss_hp"],
        "hp_weight": 50.0,
        "ideal_boss_dist": 85,
    }
    act_boss, st, info, _ = solve_leg(
        env, factory, st, f"{name}_boss",
        ctx=boss_ctx, chords=boss_chords, eval_fn=eval_boss,
        chunk=boss_chunk, width=boss_width, max_steps=320,
        early_check_every=2, dedup_addrs=BOSS_DEDUP_ADDRS,
    )
    parts.append(act_boss)

    act_post, st, info = advance_post_robot_master(
        env, st, expect_wily_cutscene=expect_wily_cutscene
    )
    print(f"[{name}_post] f={len(act_post)} {_fmt_info(info)}", flush=True)
    parts.append(act_post)

    full = _cat(parts)
    info["frames"] = len(full)
    save_checkpoint(ckpt, full, st, info)
    return full, st, info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    factory = make_mm2_factory()
    env = make_mm2_env()
    try:
        _, st, _ = ensure_boot(env, force=args.force)

        if args.stage in ("metal", "rm", "all"):
            _, st, _ = solve_robot_master(
                env, factory, st,
                ckpt="01_metal", name="metal",
                cursor=CURSOR_METAL, stage_id=STAGE_METAL,
                stage_weapon=WEAP_BUSTER, boss_weapon=WEAP_BUSTER,
                boss_chords=BOSS_CHORDS, force=args.force and args.stage == "metal",
            )
        elif has_checkpoint("01_metal"):
            _, st, _ = load_checkpoint("01_metal")

        if args.stage in ("wood", "rm", "all"):
            _, st, _ = solve_robot_master(
                env, factory, st,
                ckpt="02_wood", name="wood",
                cursor=CURSOR_WOOD, stage_id=STAGE_WOOD,
                stage_weapon=WEAP_METAL, boss_weapon=WEAP_METAL,
                boss_chords=METAL_BOSS_CHORDS, force=args.force and args.stage == "wood",
            )
        elif has_checkpoint("02_wood"):
            _, st, _ = load_checkpoint("02_wood")

        if args.stage in ("air", "rm", "all"):
            _, st, _ = solve_robot_master(
                env, factory, st,
                ckpt="03_air", name="air",
                cursor=CURSOR_AIR, stage_id=STAGE_AIR,
                stage_weapon=WEAP_METAL, boss_weapon=WEAP_WOOD,
                boss_chords=BOSS_CHORDS,
                default_mode="right_high",
                screen_step=1, width=28, chunk=8,
                force=args.force and args.stage == "air",
            )
        elif has_checkpoint("03_air"):
            _, st, _ = load_checkpoint("03_air")

        if args.stage in ("crash", "rm", "all"):
            _, st, _ = solve_robot_master(
                env, factory, st,
                ckpt="04_crash", name="crash",
                cursor=CURSOR_CRASH, stage_id=STAGE_CRASH,
                stage_weapon=WEAP_METAL, boss_weapon=WEAP_AIR,
                boss_chords=BOSS_CHORDS, default_mode="up",
                screen_modes={
                    7: "right",
                    12: "right_up",
                    13: "right_up",
                },
                screen_extra_ctx={
                    12: {"min_sx_vscroll": 150},
                    13: {"min_sx_vscroll": 150},
                },
                force=args.force and args.stage == "crash",
            )
        elif has_checkpoint("04_crash"):
            _, st, _ = load_checkpoint("04_crash")

        if args.stage in ("flash", "rm", "all"):
            ckpt = "05_flash"
            if not (args.force and args.stage == "flash") and has_checkpoint(ckpt):
                _, st, _ = load_checkpoint(ckpt)
            else:
                entry_ckpt = f"{ckpt}_boss_entry"
                if not (args.force and args.stage == "flash") and has_checkpoint(entry_ckpt):
                    stage_act, st, info = load_checkpoint(entry_ckpt)
                    fparts = [stage_act]
                    print(f"[flash] loaded cached boss entry: {_fmt_info(info)}", flush=True)
                else:
                    fparts = []
                    sel_act, st, info = select_stage_from_menu(env, st, CURSOR_FLASH, expected_stage=STAGE_FLASH)
                    print(f"[flash_start] f={len(sel_act)} {_fmt_info(info)}", flush=True)
                    fparts.append(sel_act)
                    sw_m, st, info = switch_weapon(env, st, WEAP_METAL)
                    fparts.append(sw_m)
                    # Crawl to scr=3 (right before Crash Wall!)
                    c1, st, info = crawl_stage_to_boss(
                        env, factory, st, STAGE_FLASH, "flash_p1",
                        screen_modes={2: "right_down"}, screen_step=1, width=20,
                        preserve_ammo_addr=ADDR_AMMO_METAL, stop_at_scr=3,
                    )
                    fparts.append(c1)
                    # Equip Crash Bomber to blast right through the Crash Wall into scr=4!
                    sw_c, st, info = switch_weapon(env, st, WEAP_CRASH)
                    print(f"[flash_equip_crash] f={len(sw_c)} weap={info['weap']}", flush=True)
                    fparts.append(sw_c)
                    # Walk up to Crash Wall (wx >= 1090), fire Crash Bomber, wait for blast, cross into scr=4!
                    act_wall, st, info, _ = solve_leg(
                        env, factory, st, "flash_to_wall",
                        ctx={"start_stage": STAGE_FLASH, "start_lives": info["lives"], "goal_type": "wx", "goal_wx": 1092, "dir_x": 1.0, "use_wx": True},
                        chords=RIGHT_CHORDS, chunk=8, width=20, max_steps=100,
                    )
                    fparts.append(act_wall)
                    from mega_man_2.solver import _step_btns
                    env.em.set_state(st)
                    cb_rows: list[np.ndarray] = []
                    _step_btns(env, cb_rows, "R+B", 4)
                    _step_btns(env, cb_rows, "-", 110)
                    st = env.em.get_state()
                    fparts.append(np.stack(cb_rows).astype(np.int8))
                    c2, st, info = crawl_stage_to_boss(
                        env, factory, st, STAGE_FLASH, "flash_p2",
                        screen_modes={3: "right"}, screen_step=1, width=20,
                        stop_at_scr=4,
                    )
                    fparts.append(c2)
                    # Switch back to Metal Blade for rest of stage + Flash Man!
                    sw_m2, st, info = switch_weapon(env, st, WEAP_METAL)
                    fparts.append(sw_m2)
                    c3, st, info = crawl_stage_to_boss(
                        env, factory, st, STAGE_FLASH, "flash_p3",
                        screen_modes={5: "up", 13: "right_down", 14: "right_down"},
                        screen_extra_ctx={5: {"max_sy": 120}},
                        screen_step=1, width=20, preserve_ammo_addr=ADDR_AMMO_METAL,
                        stop_at_scr=17,
                    )
                    fparts.append(c3)
                    # On scr=17, hop left onto Sniper ledge (wx<=4408, sy<=156) -> middle ledge (sy<=124) -> boss door!
                    act_left, st, info, _ = solve_leg(
                        env, factory, st, "flash_s17_leftledge",
                        ctx={
                            "start_stage": STAGE_FLASH, "start_lives": info["lives"],
                            "goal_type": "wx", "goal_wx": 4408, "dir_sign": -1,
                            "max_sy": 156, "require_grounded": True,
                            "use_wx": True, "dir_x": -0.2, "target_y": 148, "y_weight": 25.0, "scr_weight": 0.0,
                            "forbid_screens": (15,),
                        },
                        chords=LEFT_CHORDS, chunk=6, width=24, max_steps=100,
                    )
                    fparts.append(act_left)
                    act_mid, st, info, _ = solve_leg(
                        env, factory, st, "flash_s17_midledge",
                        ctx={
                            "start_stage": STAGE_FLASH, "start_lives": info["lives"],
                            "goal_type": "wx", "goal_wx": 4500, "dir_sign": 1,
                            "max_sy": 124, "require_grounded": True,
                            "use_wx": True, "dir_x": 0.5, "target_y": 116, "y_weight": 25.0, "scr_weight": 0.0,
                            "forbid_screens": (15,),
                        },
                        chords=RIGHT_CHORDS, chunk=6, width=24, max_steps=100,
                    )
                    fparts.append(act_mid)
                    c4, st, info = crawl_stage_to_boss(
                        env, factory, st, STAGE_FLASH, "flash_p4",
                        screen_step=1, width=20, preserve_ammo_addr=ADDR_AMMO_METAL,
                    )
                    fparts.append(c4)
                    if info["boss_hp"] == 0:
                        act_fill, st, info = advance_to_boss_active(env, st, max_frames=300, walk_right_if_idle=True)
                        fparts.append(act_fill)
                    if info["boss_hp"] == 0:
                        raise RuntimeError(f"[flash] did not reach boss: {_fmt_info(info)}")
                    save_checkpoint(entry_ckpt, _cat(fparts), st, info)
                env.em.set_state(st)
                info = snap_ram(env.read_ram())
                if info["weap"] != WEAP_METAL:
                    sw_b, st, info = switch_weapon(env, st, WEAP_METAL)
                    fparts.append(sw_b)
                boss_ctx = {
                    "start_stage": STAGE_FLASH,
                    "start_lives": info["lives"],
                    "start_boss_hp": info["boss_hp"],
                    "hp_weight": 50.0,
                    "ideal_boss_dist": 85,
                }
                act_boss, st, info, _ = solve_leg(
                    env, factory, st, "flash_boss",
                    ctx=boss_ctx, chords=METAL_BOSS_CHORDS, eval_fn=eval_boss,
                    chunk=6, width=24, max_steps=300,
                    early_check_every=2, dedup_addrs=BOSS_DEDUP_ADDRS,
                )
                fparts.append(act_boss)
                act_post, st, info = advance_post_robot_master(env, st)
                print(f"[flash_post] f={len(act_post)} {_fmt_info(info)}", flush=True)
                fparts.append(act_post)
                full = _cat(fparts)
                info["frames"] = len(full)
                save_checkpoint(ckpt, full, st, info)
        elif has_checkpoint("05_flash"):
            _, st, _ = load_checkpoint("05_flash")

        if args.stage in ("quick", "rm", "all"):
            # Quick Man: Metal Blade through 1st shaft + dark rooms -> Time Stopper freezes 2nd laser shaft -> Crash Bomber melts Quick Man (4 hits on Normal)!
            ckpt = "06_quick"
            if not (args.force and args.stage == "quick") and has_checkpoint(ckpt):
                _, st, _ = load_checkpoint(ckpt)
            else:
                entry_ckpt = f"{ckpt}_boss_entry"
                if not (args.force and args.stage == "quick") and has_checkpoint(entry_ckpt):
                    stage_act, st, info = load_checkpoint(entry_ckpt)
                    qparts = [stage_act]
                    print(f"[quick] loaded cached boss entry: {_fmt_info(info)}", flush=True)
                else:
                    qparts = []
                    sel_act, st, info = select_stage_from_menu(env, st, CURSOR_QUICK, expected_stage=STAGE_QUICK)
                    print(f"[quick_start] f={len(sel_act)} {_fmt_info(info)}", flush=True)
                    qparts.append(sel_act)
                    sw_act, st, info = switch_weapon(env, st, WEAP_METAL)
                    qparts.append(sw_act)
                    c1, st, info = crawl_stage_to_boss(
                        env, factory, st, STAGE_QUICK, "quick_p1",
                        screen_modes={1: "down", 6: "down", 12: "laser_drop"},
                        default_mode="right", screen_step=1, width=24, chunk=6,
                        preserve_ammo_addr=ADDR_AMMO_METAL,
                        stop_at_scr=13,
                    )
                    qparts.append(c1)
                    # Freeze 2nd laser shaft (scr 13..18) with Time Stopper!
                    sw_f, st, info = switch_weapon(env, st, WEAP_FLASH)
                    qparts.append(sw_f)
                    from mega_man_2.solver import _step_btns
                    env.em.set_state(st)
                    ts_on: list[np.ndarray] = []
                    _step_btns(env, ts_on, "B", 2)
                    st = env.em.get_state()
                    qparts.append(np.stack(ts_on).astype(np.int8))
                    print(f"[quick_timestopper_shaft] {_fmt_info(snap_ram(env.read_ram()))}", flush=True)
                    c2, st, info = crawl_stage_to_boss(
                        env, factory, st, STAGE_QUICK, "quick_p2",
                        screen_modes={
                            13: "laser_drop",
                            14: "laser_drop",
                            15: "laser_drop",
                            16: "laser_drop",
                            17: "laser_drop",
                        },
                        screen_extra_ctx={16: {"min_sx_vscroll": 84}, 17: {"min_sx_vscroll": 88}},
                        default_mode="right", screen_step=1, width=24, chunk=6,
                        preserve_ammo_addr=ADDR_AMMO_FLASH,
                        stop_at_scr=18,
                    )
                    qparts.append(c2)
                    # On scr=18: step right off top ledge (sy~85) -> immediately drift LEFT into bottom-left shaft -> scr=19!
                    act_s18a, st, info, _ = solve_leg(
                        env, factory, st, "quick_s18_floor",
                        ctx={
                            "start_stage": STAGE_QUICK, "start_lives": info["lives"],
                            "goal_type": "waypoint", "goal_scr": 18, "goal_y": 85,
                            "tol_y": 20, "require_grounded": False,
                            "use_wx": False, "dir_x": 1.0, "dir_y": 1.0,
                        },
                        chords=RIGHT_CHORDS, chunk=4, width=28, max_steps=80,
                    )
                    qparts.append(act_s18a)
                    act_s18b, st, info, _ = solve_leg(
                        env, factory, st, "quick_s18_shaft",
                        ctx={
                            "start_stage": STAGE_QUICK, "start_lives": info["lives"],
                            "goal_type": "boss_room", "goal_scr": 19, "stop_on_vscroll": True,
                            "forbid_vscroll_up": True,
                            "use_wx": False, "dir_x": -1.0, "dir_y": 1.0,
                        },
                        chords=LEFT_CHORDS, chunk=4, width=28, max_steps=100,
                    )
                    qparts.append(act_s18b)
                    w18, st, info = wait_scroll(env, st)
                    print(f"[quick_s18_scroll] f={len(w18)} -> {_fmt_info(info)}", flush=True)
                    qparts.append(w18)
                    # Switch back to Metal Blade for final corridor -> Quick Man!
                    sw_m2, st, info = switch_weapon(env, st, WEAP_METAL)
                    qparts.append(sw_m2)
                    c3, st, info = crawl_stage_to_boss(
                        env, factory, st, STAGE_QUICK, "quick_p3",
                        default_mode="right", screen_step=1, width=24, chunk=6,
                        preserve_ammo_addr=ADDR_AMMO_METAL,
                    )
                    qparts.append(c3)
                    if info["boss_hp"] == 0:
                        act_fill, st, info = advance_to_boss_active(env, st, max_frames=300, walk_right_if_idle=True)
                        qparts.append(act_fill)
                    if info["boss_hp"] == 0:
                        raise RuntimeError(f"[quick] did not reach boss: {_fmt_info(info)}")
                    save_checkpoint(entry_ckpt, _cat(qparts), st, info)
                # Switch to Crash Bomber (8 dmg/hit = 4 hits on Normal!)
                sw_c, st, info = switch_weapon(env, st, WEAP_CRASH)
                print(f"[quick_equip_boss] f={len(sw_c)} weap={info['weap']} ammo_c={info['ammo_c']}", flush=True)
                qparts.append(sw_c)
                boss_ctx = {
                    "start_stage": STAGE_QUICK,
                    "start_lives": info["lives"],
                    "start_boss_hp": info["boss_hp"],
                    "hp_weight": 50.0,
                    "ideal_boss_dist": 85,
                }
                act_boss, st, info, _ = solve_leg(
                    env, factory, st, "quick_boss",
                    ctx=boss_ctx, chords=BOSS_CHORDS, eval_fn=eval_boss,
                    chunk=6, width=28, max_steps=320,
                    early_check_every=2, dedup_addrs=BOSS_DEDUP_ADDRS,
                )
                qparts.append(act_boss)
                act_post, st, info = advance_post_robot_master(env, st)
                print(f"[quick_post] f={len(act_post)} {_fmt_info(info)}", flush=True)
                qparts.append(act_post)
                full = _cat(qparts)
                info["frames"] = len(full)
                save_checkpoint(ckpt, full, st, info)
        elif has_checkpoint("06_quick"):
            _, st, _ = load_checkpoint("06_quick")

        if args.stage in ("bubble", "rm", "all"):
            _, st, _ = solve_robot_master(
                env, factory, st,
                ckpt="07_bubble", name="bubble",
                cursor=CURSOR_BUBBLE, stage_id=STAGE_BUBBLE,
                stage_weapon=WEAP_METAL, boss_weapon=WEAP_METAL,
                boss_chords=METAL_BOSS_CHORDS,
                screen_modes={5: "down", 6: "down", 7: "down", 12: "water_right"},
                screen_extra_ctx={
                    12: {"goal_scr": 15, "ammo_weight": 5.0, "hp_weight": 80.0},
                },
                screen_step=1, width=24, chunk=6,
                force=args.force and args.stage == "bubble",
            )
        elif has_checkpoint("07_bubble"):
            _, st, _ = load_checkpoint("07_bubble")

        if args.stage in ("heat", "rm", "all"):
            # Heat Man: Metal Blade early, Item-2 flies over Yoku lava pit, Bubble Lead melts Heat Man!
            ckpt = "08_heat"
            if not (args.force and args.stage == "heat") and has_checkpoint(ckpt):
                _, st, _ = load_checkpoint(ckpt)
            else:
                entry_ckpt = f"{ckpt}_boss_entry"
                if not (args.force and args.stage == "heat") and has_checkpoint(entry_ckpt):
                    stage_act, st, info = load_checkpoint(entry_ckpt)
                    hparts = [stage_act]
                    print(f"[heat] loaded cached boss entry: {_fmt_info(info)}", flush=True)
                else:
                    hparts = []
                    sel_act, st, info = select_stage_from_menu(env, st, CURSOR_HEAT, expected_stage=STAGE_HEAT)
                    print(f"[heat_start] f={len(sel_act)} {_fmt_info(info)}", flush=True)
                    hparts.append(sel_act)
                    sw_act, st, info = switch_weapon(env, st, WEAP_METAL)
                    hparts.append(sw_act)
                    # Crawl to screen 7 (overhang wall -> hop up-left then over to right ladder!)
                    crawl1, st, info = crawl_stage_to_boss(
                        env, factory, st, STAGE_HEAT, "heat_p1",
                        default_mode="right", screen_step=1, width=24, chunk=8,
                        preserve_ammo_addr=ADDR_AMMO_METAL,
                        stop_at_scr=7,
                    )
                    hparts.append(crawl1)
                    act_s7_top, st, info, _ = solve_leg(
                        env, factory, st, "heat_s7_top",
                        ctx={
                            "start_stage": STAGE_HEAT, "start_lives": info["lives"],
                            "goal_type": "wx", "goal_wx": 7 * 256 + 172, "dir_sign": 1,
                            "max_sy": 104, "require_grounded": True,
                            "use_wx": False, "dir_x": 0.0, "dir_y": -1.2, "scr_weight": 0.0,
                            "forbid_screens": (5,),
                        },
                        chords=RIGHT_CHORDS, chunk=6, width=28, max_steps=140,
                    )
                    hparts.append(act_s7_top)
                    crawl1b, st, info = crawl_stage_to_boss(
                        env, factory, st, STAGE_HEAT, "heat_p1b",
                        screen_modes={7: "right_down"},
                        default_mode="right", screen_step=1, width=24, chunk=8,
                        stop_at_scr=8,
                    )
                    hparts.append(crawl1b)
                    # On scr=8: hop up-left over Yoku blocks to top of left ladder (sx=40, sy<=68)
                    act_s8_lad, st, info, _ = solve_leg(
                        env, factory, st, "heat_s8_lad",
                        ctx={
                            "start_stage": STAGE_HEAT, "start_lives": info["lives"],
                            "goal_type": "waypoint", "goal_scr": 8, "goal_x": 40, "goal_y": 52,
                            "tol_x": 14, "tol_y": 32, "require_grounded": False,
                            "forbid_vscroll_up": True,
                            "use_wx": False, "dir_x": -1.0, "dir_y": -0.6,
                        },
                        chords=LEFT_CHORDS, chunk=6, width=32, max_steps=160,
                    )
                    hparts.append(act_s8_lad)
                    crawl1c, st, info = crawl_stage_to_boss(
                        env, factory, st, STAGE_HEAT, "heat_p1c",
                        screen_modes={8: "down"},
                        default_mode="right", screen_step=1, width=24, chunk=8,
                        preserve_ammo_addr=ADDR_AMMO_METAL,
                        stop_at_scr=11,
                    )
                    hparts.append(crawl1c)
                    # Switch to Item-2 and fly over the entire Yoku lava pit (scr 11..15) in one ride!
                    sw_i2, st, info = switch_weapon(env, st, WEAP_ITEM2)
                    print(f"[heat_equip_item2] f={len(sw_i2)} {_fmt_info(info)}", flush=True)
                    hparts.append(sw_i2)
                    act_fly, st, info, _ = solve_leg(
                        env, factory, st, "heat_item2_lava",
                        ctx={
                            "start_stage": STAGE_HEAT,
                            "start_lives": info["lives"],
                            "goal_type": "boss_room",
                            "goal_scr": 15,
                            "stop_on_vscroll": False,
                            "require_grounded": True,
                            "use_wx": True,
                            "use_cam_prog": True,
                            "dir_x": 1.0,
                            "hp_weight": 60.0,
                        },
                        chords=ITEM_CHORDS, chunk=8, width=32, max_steps=200,
                    )
                    hparts.append(act_fly)
                    # Finish corridor -> Heat Man boss room!
                    crawl2, st, info = crawl_stage_to_boss(
                        env, factory, st, STAGE_HEAT, "heat_p2",
                        default_mode="right", screen_step=1, width=24, chunk=8,
                    )
                    hparts.append(crawl2)
                    if info["boss_hp"] == 0:
                        act_fill, st, info = advance_to_boss_active(env, st, max_frames=300, walk_right_if_idle=True)
                        hparts.append(act_fill)
                    if info["boss_hp"] == 0:
                        raise RuntimeError(f"[heat] did not reach boss: {_fmt_info(info)}")
                    save_checkpoint(entry_ckpt, _cat(hparts), st, info)
                sw_b, st, info = switch_weapon(env, st, WEAP_BUBBLE)
                print(f"[heat_equip_boss] f={len(sw_b)} weap={info['weap']}", flush=True)
                hparts.append(sw_b)
                boss_ctx = {
                    "start_stage": STAGE_HEAT,
                    "start_lives": info["lives"],
                    "start_boss_hp": info["boss_hp"],
                    "hp_weight": 50.0,
                    "ideal_boss_dist": 85,
                }
                act_boss, st, info, _ = solve_leg(
                    env, factory, st, "heat_boss",
                    ctx=boss_ctx, chords=BOSS_CHORDS, eval_fn=eval_boss,
                    chunk=6, width=24, max_steps=300,
                    early_check_every=2, dedup_addrs=BOSS_DEDUP_ADDRS,
                )
                hparts.append(act_boss)
                act_post, st, info = advance_post_robot_master(env, st, expect_wily_cutscene=True)
                print(f"[heat_post_wily1] f={len(act_post)} {_fmt_info(info)}", flush=True)
                hparts.append(act_post)
                full = _cat(hparts)
                info["frames"] = len(full)
                save_checkpoint(ckpt, full, st, info)
        elif has_checkpoint("08_heat"):
            _, st, _ = load_checkpoint("08_heat")

        if args.stage in ("wily1", "wily", "all"):
            # Wily 1: Item-1 climbs outside castle wall -> Metal Blade through stage -> Quick Boomerang shreds Mecha Dragon!
            ckpt = "09_wily1"
            if not (args.force and args.stage == "wily1") and has_checkpoint(ckpt):
                _, st, _ = load_checkpoint(ckpt)
            else:
                entry_ckpt = f"{ckpt}_boss_entry"
                if not (args.force and args.stage == "wily1") and has_checkpoint(entry_ckpt):
                    stage_act, st, info = load_checkpoint(entry_ckpt)
                    w1parts = [stage_act]
                    print(f"[wily1] loaded cached boss entry: {_fmt_info(info)}", flush=True)
                else:
                    mid_ckpt = "09_wily1_s32"
                    if not (args.force and args.stage == "wily1") and has_checkpoint(mid_ckpt):
                        mid_act, st, info = load_checkpoint(mid_ckpt)
                        w1parts = [mid_act]
                        print(f"[wily1] loaded cached s32: {_fmt_info(info)} i1={info['ammo_i1']} i3={info['ammo_i3']}", flush=True)
                    else:
                        w1parts = []
                        # Equip Metal Blade to crawl Wily 1 up to the castle wall at scr=27!
                        sw_m, st, info = switch_weapon(env, st, WEAP_METAL)
                        print(f"[wily1_equip_metal] f={len(sw_m)} {_fmt_info(info)}", flush=True)
                        w1parts.append(sw_m)
                        c1, st, info = crawl_stage_to_boss(
                            env, factory, st, STAGE_WILY1, "wily1_p1",
                            default_mode="right", screen_step=1, width=28, chunk=6, max_steps=180,
                            preserve_ammo_addr=ADDR_AMMO_METAL,
                            stop_at_scr=27,
                        )
                        w1parts.append(c1)
                        # Equip Item-3 (wall climber!) to scale the tall castle wall at scr=27/28!
                        sw_i3, st, info = switch_weapon(env, st, WEAP_ITEM3)
                        print(f"[wily1_equip_item3] f={len(sw_i3)} {_fmt_info(info)}", flush=True)
                        w1parts.append(sw_i3)
                        c1b, st, info = crawl_stage_to_boss(
                            env, factory, st, STAGE_WILY1, "wily1_p1b",
                            default_mode="item_climb",
                            screen_extra_ctx={27: {"use_wx": True, "dir_x": 0.8, "dir_y": -1.2, "goal_scr": 29}},
                            screen_step=1, width=36, chunk=6, max_steps=240,
                            min_ammo={ADDR_AMMO_ITEM3: 18}, preserve_ammo_addr=ADDR_AMMO_ITEM3,
                            stop_at_scr=29,
                        )
                        w1parts.append(c1b)
                        # Switch back to Metal Blade up to second castle wall at scr=30!
                        sw_m2, st, info = switch_weapon(env, st, WEAP_METAL)
                        print(f"[wily1_equip_metal2] f={len(sw_m2)} {_fmt_info(info)}", flush=True)
                        w1parts.append(sw_m2)
                        c2, st, info = crawl_stage_to_boss(
                            env, factory, st, STAGE_WILY1, "wily1_p2",
                            default_mode="right", screen_step=1, width=28, chunk=6, max_steps=180,
                            preserve_ammo_addr=ADDR_AMMO_METAL,
                            stop_at_scr=30,
                        )
                        w1parts.append(c2)
                        # Equip Item-1 for scr=30..31 -> scr=32!
                        sw_i1, st, info = switch_weapon(env, st, WEAP_ITEM1)
                        print(f"[wily1_equip_item1] f={len(sw_i1)} {_fmt_info(info)}", flush=True)
                        w1parts.append(sw_i1)
                        c2b, st, info = crawl_stage_to_boss(
                            env, factory, st, STAGE_WILY1, "wily1_p2b",
                            screen_modes={30: "item_climb", 31: "down"},
                            default_mode="item_climb",
                            screen_extra_ctx={
                                30: {"use_wx": True, "dir_x": 0.6, "dir_y": -1.4, "goal_scr": 32},
                            },
                            screen_step=1, width=36, chunk=6, max_steps=260,
                            min_ammo={ADDR_AMMO_ITEM1: 18}, preserve_ammo_addr=ADDR_AMMO_ITEM1,
                            stop_at_scr=32,
                        )
                        w1parts.append(c2b)
                        save_checkpoint(mid_ckpt, _cat(w1parts), st, info)
                        print(f"[wily1_s32] saved: {_fmt_info(info)} i1={info['ammo_i1']} i3={info['ammo_i3']}", flush=True)
                    # On scr=32, switch to Item-3 to climb the third castle wall AND climb tower to scr=36!
                    sw_i3b, st, info = switch_weapon(env, st, WEAP_ITEM3)
                    print(f"[wily1_equip_item3b] f={len(sw_i3b)} {_fmt_info(info)} i3={info['ammo_i3']}", flush=True)
                    w1parts.append(sw_i3b)
                    c2c, st, info = crawl_stage_to_boss(
                        env, factory, st, STAGE_WILY1, "wily1_p2c",
                        screen_modes={32: "item_climb", 33: "up", 34: "left_up", 35: "up"},
                        default_mode="right",
                        screen_extra_ctx={
                            32: {"use_wx": True, "dir_x": 0.5, "dir_y": -1.4, "goal_scr": 33, "ammo_weight": 80.0},
                            33: {"ammo_weight": 300.0},
                            34: {"use_wx": False, "dir_x": -0.8, "dir_y": -1.0, "ladder_bonus": 300.0, "ammo_weight": 300.0},
                            35: {"ammo_weight": 300.0},
                        },
                        screen_step=1, width=32, chunk=6, max_steps=220,
                        min_ammo={ADDR_AMMO_ITEM3: 12}, preserve_ammo_addr=ADDR_AMMO_ITEM3,
                        stop_at_scr=36,
                    )
                    w1parts.append(c2c)
                    # Climb up bottom-right ladder on scr=36 (away from bottom scroll edge) before switching to Item-1!
                    act_s36_up, st, info, _ = solve_leg(
                        env, factory, st, "wily1_s36_ladup",
                        ctx={
                            "start_stage": STAGE_WILY1, "start_lives": info["lives"],
                            "goal_type": "waypoint", "goal_scr": 36, "goal_y": 175,
                            "tol_y": 16, "require_grounded": False, "forbid_vscroll_down": True,
                            "use_wx": False, "dir_x": 0.0, "dir_y": -1.0, "ladder_bonus": 300.0,
                        },
                        chords=LADDER_UP_CHORDS, chunk=6, width=16, max_steps=60,
                    )
                    w1parts.append(act_s36_up)
                    sw_i1b, st, info = switch_weapon(env, st, WEAP_ITEM1)
                    print(f"[wily1_equip_item1_s36] f={len(sw_i1b)} {_fmt_info(info)} i1={info['ammo_i1']}", flush=True)
                    w1parts.append(sw_i1b)
                    # Use Item-1 to climb up-left across scr=36 to the top-left ladder -> scr=37!
                    item1_left_chords = (
                        "L", "L+A", "L+B/L/L/L/L/L", "B/-/-/-/-/-",
                        "L+A+B/L+A/L+A/L+A", "A", "U", "U+L", "U+A", "R", "R+A", "-",
                    )
                    act_s36_climb, st, info, _ = solve_leg(
                        env, factory, st, "wily1_s36_item1",
                        ctx={
                            "start_stage": STAGE_WILY1, "start_lives": info["lives"],
                            "goal_type": "boss_room", "goal_scr": 37, "stop_on_vscroll": True,
                            "forbid_vscroll_down": True,
                            "use_wx": False, "dir_x": -1.0, "dir_y": -1.4, "ladder_bonus": 500.0,
                            "hp_weight": 40.0,
                            "min_ammo": {ADDR_AMMO_ITEM1: 8},
                        },
                        chords=item1_left_chords, chunk=6, width=40, max_steps=260,
                    )
                    w1parts.append(act_s36_climb)
                    # Climb scr=37..38 -> sky blocks to scr=42 -> wait for Mecha Dragon!
                    c3, st, info = crawl_stage_to_boss(
                        env, factory, st, STAGE_WILY1, "wily1_p3",
                        screen_modes={37: "up", 38: "right_up"},
                        screen_extra_ctx={
                            38: {"use_wx": True, "dir_x": 1.0, "dir_y": -0.6, "goal_scr": 39},
                        },
                        default_mode="right", screen_step=1, width=32, chunk=6, max_steps=200,
                        preserve_ammo_addr=ADDR_AMMO_ITEM1,
                        stop_at_scr=42,
                    )
                    w1parts.append(c3)
                    act_s42, st, info, _ = solve_leg(
                        env, factory, st, "wily1_s42_dragon",
                        ctx={
                            "start_stage": STAGE_WILY1, "start_lives": info["lives"],
                            "goal_type": "boss_room", "goal_scr": 43, "stop_on_vscroll": True,
                            "use_wx": False, "target_x": 208, "target_y": 100, "hp_weight": 60.0,
                            "max_sy": 104,
                        },
                        chords=("R", "R+A", "L", "L+A", "A", "-"), chunk=6, width=28, max_steps=180,
                        dedup_addrs=BOSS_DEDUP_ADDRS,
                    )
                    w1parts.append(act_s42)
                    if info["boss_hp"] < 28:
                        act_fill, st, info = advance_to_boss_active(env, st, max_frames=600, walk_right_if_idle=False)
                        print(f"[wily1_boss_fill_pre] f={len(act_fill)} {_fmt_info(info)}", flush=True)
                        w1parts.append(act_fill)
                    if info["boss_hp"] == 0:
                        raise RuntimeError(f"[wily1] did not reach boss: {_fmt_info(info)}")
                    save_checkpoint(entry_ckpt, _cat(w1parts), st, info)
                if info["boss_hp"] < 28:
                    act_fill, st, info = advance_to_boss_active(env, st, max_frames=360, walk_right_if_idle=False)
                    print(f"[wily1_boss_fill] f={len(act_fill)} {_fmt_info(info)}", flush=True)
                    w1parts.append(act_fill)
                sw_q, st, info = switch_weapon(env, st, WEAP_QUICK)
                print(f"[wily1_equip_boss] f={len(sw_q)} weap={info['weap']}", flush=True)
                w1parts.append(sw_q)
                boss_ctx = {
                    "start_stage": STAGE_WILY1,
                    "start_lives": info["lives"],
                    "start_boss_hp": info["boss_hp"],
                    "hp_weight": 50.0,
                    "ideal_boss_dist": 70,
                }
                act_boss, st, info, _ = solve_leg(
                    env, factory, st, "wily1_boss",
                    ctx=boss_ctx, chords=BOSS_CHORDS, eval_fn=eval_boss,
                    chunk=6, width=28, max_steps=320,
                    early_check_every=2, dedup_addrs=BOSS_DEDUP_ADDRS,
                )
                w1parts.append(act_boss)
                act_post, st, info = advance_wily_transition(env, st, expected_next_stage=STAGE_WILY2)
                print(f"[wily1_post] f={len(act_post)} {_fmt_info(info)}", flush=True)
                w1parts.append(act_post)
                full = _cat(w1parts)
                info["frames"] = len(full)
                save_checkpoint(ckpt, full, st, info)
        elif has_checkpoint("09_wily1"):
            _, st, _ = load_checkpoint("09_wily1")

        if args.stage in ("wily2", "wily", "all"):
            # Wily 2: Metal Blade through stage -> Metal Blade shreds Picopico-kun!
            ckpt = "10_wily2"
            if not (args.force and args.stage == "wily2") and has_checkpoint(ckpt):
                _, st, _ = load_checkpoint(ckpt)
            else:
                entry_ckpt = f"{ckpt}_boss_entry"
                if not (args.force and args.stage == "wily2") and has_checkpoint(entry_ckpt):
                    stage_act, st, info = load_checkpoint(entry_ckpt)
                    w2parts = [stage_act]
                    print(f"[wily2] loaded cached boss entry: {_fmt_info(info)}", flush=True)
                else:
                    mid_w2 = "10_wily2_s33"
                    if not (args.force and args.stage == "wily2") and has_checkpoint(mid_w2):
                        mid_act, st, info = load_checkpoint(mid_w2)
                        w2parts = [mid_act]
                        print(f"[wily2] loaded cached s33: {_fmt_info(info)}", flush=True)
                    else:
                        w2parts = []
                        sw_m, st, info = switch_weapon(env, st, WEAP_METAL)
                        print(f"[wily2_equip_metal] f={len(sw_m)} {_fmt_info(info)} m={info['ammo_m']} c={info['ammo_c']} b={info['ammo_b']} i2={info['ammo_i2']}", flush=True)
                        w2parts.append(sw_m)
                        c1, st, info = crawl_stage_to_boss(
                            env, factory, st, STAGE_WILY2, "wily2_p1",
                            default_mode="right", screen_step=1, width=28, chunk=6, max_steps=180,
                            preserve_ammo_addr=ADDR_AMMO_METAL,
                            stop_at_scr=23,
                        )
                        w2parts.append(c1)
                        # Fly over Wily 2's spike pit (scr 23..27) with Item-2!
                        sw_i2, st, info = switch_weapon(env, st, WEAP_ITEM2)
                        print(f"[wily2_equip_item2] f={len(sw_i2)} {_fmt_info(info)} i2={info['ammo_i2']}", flush=True)
                        w2parts.append(sw_i2)
                        act_fly, st, info, _ = solve_leg(
                            env, factory, st, "wily2_item2_spikes",
                            ctx={
                                "start_stage": STAGE_WILY2, "start_lives": info["lives"],
                                "goal_type": "boss_room", "goal_scr": 27, "max_sy": 100,
                                "stop_on_vscroll": False, "require_grounded": True, "strict_tile": True,
                                "use_wx": True, "use_cam_prog": True, "dir_x": 1.0,
                                "hp_weight": 60.0,
                            },
                            chords=ITEM_CHORDS, chunk=8, width=32, max_steps=200,
                        )
                        w2parts.append(act_fly)
                        sw_m2, st, info = switch_weapon(env, st, WEAP_METAL)
                        print(f"[wily2_equip_metal2] f={len(sw_m2)} {_fmt_info(info)}", flush=True)
                        w2parts.append(sw_m2)
                        c2a, st, info = crawl_stage_to_boss(
                            env, factory, st, STAGE_WILY2, "wily2_p2a",
                            screen_modes={27: "right_down", 28: "down", 29: "down", 30: "down"},
                            screen_extra_ctx={27: {"forbid_screens": (26,), "min_sx_vscroll": 150}},
                            default_mode="right", screen_step=1, width=28, chunk=6, max_steps=200,
                            preserve_ammo_addr=ADDR_AMMO_METAL,
                            stop_at_scr=33,
                        )
                        w2parts.append(c2a)
                        save_checkpoint(mid_w2, _cat(w2parts), st, info)
                    # Walk under 1st crusher to wall base at pscr=34 sx=113, then ride Item-3 up the vertical wall!
                    act_w2_ladbase, st, info, _ = solve_leg(
                        env, factory, st, "wily2_s34_wallbase",
                        ctx={
                            "start_stage": STAGE_WILY2, "start_lives": info["lives"],
                            "goal_type": "wx", "goal_wx": 34 * 256 + 112, "dir_sign": 1,
                            "require_grounded": False, "use_wx": True, "dir_x": 1.0, "dir_y": 0.0,
                            "hp_weight": 60.0,
                        },
                        chords=RIGHT_CHORDS, chunk=6, width=28, max_steps=100,
                    )
                    w2parts.append(act_w2_ladbase)
                    sw_i3, st, info = switch_weapon(env, st, WEAP_ITEM3)
                    print(f"[wily2_equip_item3] f={len(sw_i3)} {_fmt_info(info)} i3={info['ammo_i3']}", flush=True)
                    w2parts.append(sw_i3)
                    act_w2_climb, st, info, _ = solve_leg(
                        env, factory, st, "wily2_s34_item3",
                        ctx={
                            "start_stage": STAGE_WILY2, "start_lives": info["lives"],
                            "goal_type": "wx", "goal_wx": 34 * 256 + 190, "dir_sign": 1,
                            "max_sy": 68, "require_grounded": True,
                            "use_wx": True, "dir_x": 0.6, "dir_y": -1.4,
                            "hp_weight": 60.0, "preserve_ammo_addr": ADDR_AMMO_ITEM3, "ammo_weight": 50.0,
                        },
                        chords=ITEM_CHORDS, chunk=6, width=36, max_steps=200,
                    )
                    w2parts.append(act_w2_climb)
                    sw_m3, st, info = switch_weapon(env, st, WEAP_METAL)
                    w2parts.append(sw_m3)
                    c2, st, info = crawl_stage_to_boss(
                        env, factory, st, STAGE_WILY2, "wily2_p2",
                        screen_modes={37: "down"},
                        default_mode="right", screen_step=1, width=28, chunk=6, max_steps=200,
                        min_hp=12, preserve_ammo_addr=ADDR_AMMO_METAL,
                    )
                    w2parts.append(c2)
                    if info["boss_hp"] < 28:
                        act_fill, st, info = advance_to_boss_active(env, st, max_frames=360, walk_right_if_idle=True)
                        print(f"[wily2_boss_fill] f={len(act_fill)} {_fmt_info(info)}", flush=True)
                        w2parts.append(act_fill)
                    if info["boss_hp"] == 0:
                        raise RuntimeError(f"[wily2] did not reach boss: {_fmt_info(info)}")
                    save_checkpoint(entry_ckpt, _cat(w2parts), st, info)
                if info["boss_hp"] < 28:
                    act_fill, st, info = advance_to_boss_active(env, st, max_frames=360, walk_right_if_idle=False)
                    w2parts.append(act_fill)
                if info["weap"] != WEAP_METAL:
                    sw_m2, st, info = switch_weapon(env, st, WEAP_METAL)
                    w2parts.append(sw_m2)
                pico_chords = METAL_BOSS_CHORDS + ("A+U+B/A/A", "R+A+U+B/R+A/R+A", "L+A+U+B/L+A/L+A", "A")
                for phase_idx, g_bhp in enumerate((20, 12, 4, 0), start=1):
                    if info["boss_hp"] <= g_bhp:
                        continue
                    boss_ctx = {
                        "start_stage": STAGE_WILY2,
                        "start_lives": info["lives"],
                        "start_boss_hp": info["boss_hp"],
                        "goal_boss_hp": g_bhp,
                        "min_hp": 12 if g_bhp >= 12 else (4 if g_bhp >= 4 else 1),
                        "hp_weight": 800.0,
                        "ideal_boss_dist": 95,
                        "preserve_ammo_addr": ADDR_AMMO_METAL,
                        "ammo_weight": 300.0,
                    }
                    act_boss, st, info, _ = solve_leg(
                        env, factory, st, f"wily2_boss_p{phase_idx}",
                        ctx=boss_ctx, chords=pico_chords, eval_fn=eval_boss,
                        chunk=6, width=44, max_steps=340,
                        early_check_every=2, max_per_bucket=4, dedup_addrs=None,
                    )
                    w2parts.append(act_boss)
                act_post, st, info = advance_wily_transition(env, st, expected_next_stage=STAGE_WILY3)
                print(f"[wily2_post] f={len(act_post)} {_fmt_info(info)}", flush=True)
                w2parts.append(act_post)
                full = _cat(w2parts)
                info["frames"] = len(full)
                save_checkpoint(ckpt, full, st, info)
        elif has_checkpoint("10_wily2"):
            _, st, _ = load_checkpoint("10_wily2")

        if args.stage in ("wily3", "wily", "all"):
            # Wily 3: Underwater spike drop + corridor -> Quick Boomerang shreds Guts Tank!
            ckpt = "11_wily3"
            if not (args.force and args.stage == "wily3") and has_checkpoint(ckpt):
                _, st, _ = load_checkpoint(ckpt)
            else:
                entry_ckpt = f"{ckpt}_boss_entry"
                if not (args.force and args.stage == "wily3") and has_checkpoint(entry_ckpt):
                    stage_act, st, info = load_checkpoint(entry_ckpt)
                    w3parts = [stage_act]
                    print(f"[wily3] loaded cached boss entry: {_fmt_info(info)}", flush=True)
                else:
                    w3parts = []
                    # Keep Buster in Wily 3 to save Metal Blade for Wily 5 Boss Rush!
                    mid_w3 = "11_wily3_s35"
                    if not (args.force and args.stage == "wily3") and has_checkpoint(mid_w3):
                        mid_act, st, info = load_checkpoint(mid_w3)
                        w3parts.append(mid_act)
                        print(f"[wily3] loaded cached s35: {_fmt_info(info)}", flush=True)
                    else:
                        env.em.set_state(st)
                        info = snap_ram(env.read_ram())
                        print(f"[wily3_start] {_fmt_info(info)} m={info['ammo_m']} q={info['ammo_q']} c={info['ammo_c']} b={info['ammo_b']} i1={info['ammo_i1']} i3={info['ammo_i3']}", flush=True)
                        c1a, st, info = crawl_stage_to_boss(
                            env, factory, st, STAGE_WILY3, "wily3_p1a",
                            screen_modes={
                                24: "down", 25: "down", 26: "down",
                                27: "water_right", 28: "right_high", 29: "right_high", 30: "right_high",
                                32: "laser_drop", 33: "laser_drop", 34: "laser_drop",
                            },
                            screen_extra_ctx={
                                27: {"strict_tile": True},
                                28: {"strict_tile": True},
                                29: {"strict_tile": True},
                                30: {"strict_tile": True},
                                32: {"min_sx_vscroll": 140, "max_sx_vscroll": 156},
                            },
                            default_mode="right", screen_step=1, width=32, chunk=6, max_steps=220,
                            stop_at_scr=35,
                        )
                        w3parts.append(c1a)
                        save_checkpoint(mid_w3, _cat(w3parts), st, info)
                        print(f"[wily3_s35] saved: {_fmt_info(info)}", flush=True)
                    # On scr=35: drop onto middle ledge -> walk right to lower ledge -> walk left into exit shaft -> scr=36!
                    from mega_man_2.solver import _step_btns
                    env.em.set_state(st)
                    s35_rows: list[np.ndarray] = []
                    for btn, n in (("-", 15), ("R", 70), ("-", 30), ("L", 120)):
                        _step_btns(env, s35_rows, btn, n)
                    st = env.em.get_state()
                    w3parts.append(np.stack(s35_rows).astype(np.int8))
                    w35, st, info = wait_scroll(env, st)
                    print(f"[wily3_s35_scroll] f={len(s35_rows)+len(w35)} -> {_fmt_info(info)}", flush=True)
                    w3parts.append(w35)
                    c1, st, info = crawl_stage_to_boss(
                        env, factory, st, STAGE_WILY3, "wily3_p1b",
                        default_mode="right", screen_step=1, width=32, chunk=6, max_steps=220,
                    )
                    w3parts.append(c1)
                    if info["boss_hp"] < 28:
                        act_fill, st, info = advance_to_boss_active(env, st, max_frames=360, walk_right_if_idle=True)
                        print(f"[wily3_boss_fill] f={len(act_fill)} {_fmt_info(info)}", flush=True)
                        w3parts.append(act_fill)
                    if info["boss_hp"] == 0:
                        raise RuntimeError(f"[wily3] did not reach boss: {_fmt_info(info)}")
                    save_checkpoint(entry_ckpt, _cat(w3parts), st, info)
                if info["boss_hp"] < 28:
                    act_fill, st, info = advance_to_boss_active(env, st, max_frames=360, walk_right_if_idle=False)
                    w3parts.append(act_fill)
                sw_q, st, info = switch_weapon(env, st, WEAP_QUICK)
                print(f"[wily3_equip_boss] f={len(sw_q)} weap={info['weap']} q={info['ammo_q']}", flush=True)
                w3parts.append(sw_q)
                boss_ctx = {
                    "start_stage": STAGE_WILY3,
                    "start_lives": info["lives"],
                    "start_boss_hp": info["boss_hp"],
                    "hp_weight": 50.0,
                    "ideal_boss_dist": 60,
                }
                act_boss, st, info, _ = solve_leg(
                    env, factory, st, "wily3_boss",
                    ctx=boss_ctx, chords=BOSS_CHORDS, eval_fn=eval_boss,
                    chunk=6, width=32, max_steps=360,
                    early_check_every=2, dedup_addrs=BOSS_DEDUP_ADDRS,
                    dedup_scope="layer", stall_steps=60, max_wall_s=45.0,
                )
                w3parts.append(act_boss)
                act_post, st, info = advance_wily_transition(env, st, expected_next_stage=STAGE_WILY4)
                print(f"[wily3_post] f={len(act_post)} {_fmt_info(info)}", flush=True)
                w3parts.append(act_post)
                full = _cat(w3parts)
                info["frames"] = len(full)
                save_checkpoint(ckpt, full, st, info)
        elif has_checkpoint("11_wily3"):
            _, st, _ = load_checkpoint("11_wily3")

        if args.stage in ("wily4", "wily", "all"):
            # Wily 4: Keep Buster through invisible floors & lifts to conserve 28/28 Crash Bomber + Item-1/3 for Boobeam Trap!
            ckpt = "12_wily4"
            if not (args.force and args.stage == "wily4") and has_checkpoint(ckpt):
                _, st, _ = load_checkpoint(ckpt)
            else:
                entry_ckpt = f"{ckpt}_boss_entry"
                if not (args.force and args.stage == "wily4") and has_checkpoint(entry_ckpt):
                    stage_act, st, info = load_checkpoint(entry_ckpt)
                    w4parts = [stage_act]
                    print(f"[wily4] loaded cached boss entry: {_fmt_info(info)} c={info['ammo_c']} i1={info['ammo_i1']} i3={info['ammo_i3']}", flush=True)
                else:
                    w4parts = []
                    mid_w4 = "12_wily4_s28"
                    if not (args.force and args.stage == "wily4") and has_checkpoint(mid_w4):
                        mid_act, st, info = load_checkpoint(mid_w4)
                        w4parts.append(mid_act)
                        print(f"[wily4] loaded cached s28: {_fmt_info(info)}", flush=True)
                    else:
                        env.em.set_state(st)
                        info = snap_ram(env.read_ram())
                        print(f"[wily4_start] {_fmt_info(info)} c={info['ammo_c']} i1={info['ammo_i1']} i3={info['ammo_i3']} m={info['ammo_m']} q={info['ammo_q']} b={info['ammo_b']}", flush=True)
                        c1a, st, info = crawl_stage_to_boss(
                            env, factory, st, STAGE_WILY4, "wily4_p1a",
                            screen_modes={23: "up", 24: "up", 25: "up", 26: "up", 27: "up"},
                            default_mode="right", screen_step=1, width=32, chunk=6, max_steps=200,
                            stop_at_scr=28,
                        )
                        w4parts.append(c1a)
                        save_checkpoint(mid_w4, _cat(w4parts), st, info)
                        print(f"[wily4_s28] saved: {_fmt_info(info)}", flush=True)
                    mid_w4_31 = "12_wily4_s31"
                    if not (args.force and args.stage == "wily4") and has_checkpoint(mid_w4_31):
                        mid31_act, st, info = load_checkpoint(mid_w4_31)
                        w4parts = [mid31_act]
                        print(f"[wily4] loaded cached s31: {_fmt_info(info)}", flush=True)
                    else:
                        c1b, st, info = crawl_stage_to_boss(
                            env, factory, st, STAGE_WILY4, "wily4_p1b",
                            screen_modes={28: "right_up"},
                            screen_extra_ctx={
                                28: {"use_wx": True, "dir_x": 1.0, "dir_y": -0.6, "ladder_bonus": 80.0, "goal_scr": 29},
                            },
                            default_mode="right", screen_step=1, width=32, chunk=6, max_steps=220,
                            stop_at_scr=30,
                        )
                        w4parts.append(c1b)
                        # On scr=30: ride moving rail lift over spikes to bottom-left ladder top (sx=40, sy=180)!
                        lift_chords = ("L", "L+A", "R", "R+A", "D", "D+L", "U", "A", "L+B/L/L", "-")
                        act_s30, st, info, _ = solve_leg(
                            env, factory, st, "wily4_s30_lift",
                            ctx={
                                "start_stage": STAGE_WILY4, "start_lives": info["lives"],
                                "goal_type": "waypoint", "goal_scr": 30, "goal_x": 40, "goal_y": 180,
                                "tol_x": 14, "tol_y": 24, "require_grounded": False,
                                "forbid_vscroll_up": True,
                                "use_wx": False, "dir_x": -1.2, "target_y": 145, "y_weight": 3.0,
                                "ladder_bonus": 1500.0, "hp_weight": 60.0,
                            },
                            chords=lift_chords, chunk=8, width=36, max_steps=120,
                            dedup_addrs=DEFAULT_DEDUP_ADDRS, dedup_scope="layer",
                            stall_steps=60, max_wall_s=30.0,
                        )
                        w4parts.append(act_s30)
                        c_s30_dn, st, info = crawl_stage_to_boss(
                            env, factory, st, STAGE_WILY4, "wily4_s30_dn",
                            screen_modes={30: "down"},
                            screen_extra_ctx={30: {"max_sx_vscroll": 80}},
                            default_mode="down", screen_step=1, width=20, chunk=6, max_steps=80,
                            stop_at_scr=31,
                        )
                        w4parts.append(c_s30_dn)
                        save_checkpoint(mid_w4_31, _cat(w4parts), st, info)
                        print(f"[wily4_s31] saved: {_fmt_info(info)}", flush=True)
                    mid_w4_32 = "12_wily4_s32"
                    if not (args.force and args.stage == "wily4") and has_checkpoint(mid_w4_32):
                        mid32_act, st, info = load_checkpoint(mid_w4_32)
                        w4parts = [mid32_act]
                        print(f"[wily4] loaded cached s32: {_fmt_info(info)}", flush=True)
                    else:
                        # On scr=31: ride moving rail lift over spikes to top-right roof -> drop into right shaft (sx=232) -> scr=32!
                        lift31_chords = ("R", "R+A", "L", "L+A", "D", "D+R", "U", "A", "R+B/R/R", "-")
                        act_s31, st, info, _ = solve_leg(
                            env, factory, st, "wily4_s31_lift",
                            ctx={
                                "start_stage": STAGE_WILY4, "start_lives": info["lives"],
                                "goal_type": "waypoint", "goal_scr": 31, "goal_x": 232, "goal_y": 140,
                                "tol_x": 16, "tol_y": 90, "require_grounded": False,
                                "forbid_vscroll_up": True,
                                "use_wx": False, "dir_x": 1.4, "target_y": 75, "y_weight": 2.0,
                                "hp_weight": 60.0,
                            },
                            chords=lift31_chords, chunk=8, width=40, max_steps=180,
                            dedup_addrs=DEFAULT_DEDUP_ADDRS, dedup_scope="layer",
                            stall_steps=80, max_wall_s=35.0,
                        )
                        w4parts.append(act_s31)
                        c_s31_dn, st, info = crawl_stage_to_boss(
                            env, factory, st, STAGE_WILY4, "wily4_s31_dn",
                            screen_modes={31: "down"},
                            screen_extra_ctx={31: {"min_sx_vscroll": 200, "forbid_vscroll_up": True}},
                            default_mode="down", screen_step=1, width=20, chunk=6, max_steps=80,
                            stop_at_scr=32,
                        )
                        w4parts.append(c_s31_dn)
                        save_checkpoint(mid_w4_32, _cat(w4parts), st, info)
                        print(f"[wily4_s32] saved: {_fmt_info(info)}", flush=True)
                    mid_w4_33 = "12_wily4_s33"
                    if not (args.force and args.stage == "wily4") and has_checkpoint(mid_w4_33):
                        mid33_act, st, info = load_checkpoint(mid_w4_33)
                        w4parts = [mid33_act]
                        print(f"[wily4] loaded cached s33: {_fmt_info(info)}", flush=True)
                    else:
                        # Wait ~500f on top-right entry ladder until the moving rail lift arrives directly underneath at sx=232!
                        from mega_man_2.solver import _step_btns
                        env.em.set_state(st)
                        wait32: list[np.ndarray] = []
                        _step_btns(env, wait32, "-", 500)
                        st = env.em.get_state()
                        w4parts.append(np.stack(wait32).astype(np.int8))
                        # On scr=32: ride moving rail lift LEFT past middle spikes -> then DOWN+RIGHT underneath into central gap (x=108..146) -> scr=33!
                        lift32_chords = ("L", "L+A", "R", "R+A", "D", "D+L", "U", "A", "L+B/L/L", "-")
                        act_s32a, st, info, _ = solve_leg(
                            env, factory, st, "wily4_s32_left",
                            ctx={
                                "start_stage": STAGE_WILY4, "start_lives": info["lives"],
                                "goal_type": "waypoint", "goal_scr": 32, "goal_x": 52, "goal_y": 145,
                                "tol_x": 28, "tol_y": 50, "require_grounded": False,
                                "forbid_vscroll_up": True,
                                "use_wx": False, "dir_x": -1.4, "target_y": 120, "y_weight": 1.5,
                                "hp_weight": 60.0,
                            },
                            chords=lift32_chords, chunk=8, width=40, max_steps=180,
                            dedup_addrs=DEFAULT_DEDUP_ADDRS, dedup_scope="layer",
                            stall_steps=100, max_wall_s=35.0,
                        )
                        w4parts.append(act_s32a)
                        act_s32b, st, info, _ = solve_leg(
                            env, factory, st, "wily4_s32_drop",
                            ctx={
                                "start_stage": STAGE_WILY4, "start_lives": info["lives"],
                                "goal_type": "boss_room", "goal_scr": 33, "stop_on_vscroll": True,
                                "forbid_vscroll_up": True, "min_sx_vscroll": 106, "max_sx_vscroll": 150,
                                "use_wx": False, "target_x": 126, "target_y": 215, "y_weight": 3.0,
                                "hp_weight": 60.0,
                            },
                            chords=lift32_chords, chunk=8, width=40, max_steps=160,
                            dedup_addrs=DEFAULT_DEDUP_ADDRS, dedup_scope="layer",
                            stall_steps=80, max_wall_s=35.0,
                        )
                        w4parts.append(act_s32b)
                        w32, st, info = wait_scroll(env, st)
                        print(f"[wily4_s32_scroll] f={len(w32)} -> {_fmt_info(info)}", flush=True)
                        w4parts.append(w32)
                        save_checkpoint(mid_w4_33, _cat(w4parts), st, info)
                        print(f"[wily4_s33] saved: {_fmt_info(info)}", flush=True)
                    mid_w4_34 = "12_wily4_s34"
                    if not (args.force and args.stage == "wily4") and has_checkpoint(mid_w4_34):
                        mid34_act, st, info = load_checkpoint(mid_w4_34)
                        w4parts = [mid34_act]
                        print(f"[wily4] loaded cached s34: {_fmt_info(info)}", flush=True)
                    else:
                        # Wait ~450f on safe top ledge until rail lift rises up the right side to (220, 80), then drop onto it and ride left to ladder (40, 170)!
                        from mega_man_2.solver import _step_btns
                        env.em.set_state(st)
                        wait33: list[np.ndarray] = []
                        _step_btns(env, wait33, "-", 450)
                        st = env.em.get_state()
                        w4parts.append(np.stack(wait33).astype(np.int8))
                        lift33_chords = ("L", "L+A", "R", "R+A", "D", "D+L", "U", "A", "-")
                        act_s33a, st, info, _ = solve_leg(
                            env, factory, st, "wily4_s33_board",
                            ctx={
                                "start_stage": STAGE_WILY4, "start_lives": info["lives"],
                                "goal_type": "waypoint", "goal_scr": 33, "goal_x": 220, "goal_y": 84,
                                "tol_x": 20, "tol_y": 30, "require_grounded": False,
                                "forbid_vscroll_up": True,
                                "use_wx": False, "dir_x": 1.2, "target_y": 84, "y_weight": 2.0,
                                "hp_weight": 60.0,
                            },
                            chords=lift33_chords, chunk=8, width=32, max_steps=100,
                            dedup_addrs=DEFAULT_DEDUP_ADDRS, dedup_scope="layer",
                            stall_steps=60, max_wall_s=25.0,
                        )
                        w4parts.append(act_s33a)
                        act_s33, st, info, _ = solve_leg(
                            env, factory, st, "wily4_s33_lift",
                            ctx={
                                "start_stage": STAGE_WILY4, "start_lives": info["lives"],
                                "goal_type": "waypoint", "goal_scr": 33, "goal_x": 40, "goal_y": 170,
                                "tol_x": 20, "tol_y": 32, "require_grounded": False,
                                "forbid_vscroll_up": True,
                                "use_wx": False, "dir_x": -1.0, "target_y": 72, "y_weight": 8.0,
                                "ladder_bonus": 2500.0, "hp_weight": 60.0,
                            },
                            chords=lift33_chords, chunk=8, width=40, max_steps=180,
                            dedup_addrs=DEFAULT_DEDUP_ADDRS, dedup_scope="layer",
                            stall_steps=100, max_wall_s=35.0,
                        )
                        w4parts.append(act_s33)
                        c_s33_dn, st, info = crawl_stage_to_boss(
                            env, factory, st, STAGE_WILY4, "wily4_s33_dn",
                            screen_modes={33: "down"},
                            screen_extra_ctx={33: {"max_sx_vscroll": 80, "forbid_vscroll_up": True}},
                            default_mode="down", screen_step=1, width=20, chunk=6, max_steps=80,
                            stop_at_scr=34,
                        )
                        w4parts.append(c_s33_dn)
                        save_checkpoint(mid_w4_34, _cat(w4parts), st, info)
                        print(f"[wily4_s34] saved: {_fmt_info(info)}", flush=True)
                    c1, st, info = crawl_stage_to_boss(
                        env, factory, st, STAGE_WILY4, "wily4_p1c",
                        screen_extra_ctx={34: {"forbid_vscroll_up": True}},
                        default_mode="right", screen_step=1, width=32, chunk=6, max_steps=220,
                        min_hp=12,
                    )
                    w4parts.append(c1)
                    if info["boss_hp"] < 28:
                        act_fill, st, info = advance_to_boss_active(env, st, max_frames=360, walk_right_if_idle=True)
                        print(f"[wily4_boss_fill] f={len(act_fill)} {_fmt_info(info)}", flush=True)
                        w4parts.append(act_fill)
                    if info["boss_hp"] == 0:
                        raise RuntimeError(f"[wily4] did not reach boss: {_fmt_info(info)}")
                    save_checkpoint(entry_ckpt, _cat(w4parts), st, info)
                # Boobeam Trap: exact 7-shot Crash Bomber + Item-1 precision solver!
                env.em.set_state(st)
                info = snap_ram(env.read_ram())
                bb_mid_ckpt = "12_wily4_bb_6done"
                if not (args.force and args.stage == "wily4") and has_checkpoint(bb_mid_ckpt):
                    mid_bb_act, st, info = load_checkpoint(bb_mid_ckpt)
                    w4parts = [mid_bb_act]
                    print(f"[wily4] loaded cached bb_6done: {_fmt_info(info)} c={info['ammo_c']} i1={info['ammo_i1']}", flush=True)
                else:
                    # Step 0: Use 1 Item-1 to hop from ground floor (33,180) up onto center platform (112,100)!
                    sw_i0, st, info = switch_weapon(env, st, WEAP_ITEM1)
                    print(f"[wily4_equip_i1_start] f={len(sw_i0)} weap={info['weap']} i1={info['ammo_i1']}", flush=True)
                    w4parts.append(sw_i0)
                    item_dedup = DEFAULT_DEDUP_ADDRS + (ADDR_AMMO_ITEM1, 0x04A2, 0x04A3, 0x04A4)
                    act_center, st, info, _ = solve_leg(
                        env, factory, st, "bb_i1_center",
                        ctx={
                            "start_stage": STAGE_WILY4, "start_lives": info["lives"],
                            "goal_x": 112, "goal_y": 100, "tol_x": 20, "tol_y": 14,
                            "require_grounded": True,
                            "min_crash_ammo": 28, "min_ammo": {ADDR_AMMO_ITEM1: 10},
                            "min_hp": 10, "hp_weight": 150.0, "i1_weight": 0.0,
                            "target_x": 82, "target_y": 96, "x_weight": 4.0, "y_weight": 20.0,
                        },
                        chords=ITEM_CHORDS, eval_fn=eval_boobeam,
                        chunk=6, width=40, max_steps=150,
                        early_check_every=2, dedup_addrs=item_dedup,
                        dedup_scope="layer", stall_steps=60, max_wall_s=30.0,
                    )
                    w4parts.append(act_center)
                    sw_c, st, info = switch_weapon(env, st, WEAP_CRASH)
                    print(f"[wily4_equip_crash] f={len(sw_c)} weap={info['weap']} c={info['ammo_c']} i1={info['ammo_i1']}", flush=True)
                    w4parts.append(sw_c)
                    boobeam_chords = (
                        "R", "L", "R+A", "L+A", "A", "-",
                        "R+B/R/R/R/R/R", "L+B/L/L/L/L/L",
                        "R+A+B/R+A/R+A/R+A", "L+A+B/L+A/L+A/L+A",
                        "A+B/A/A/A", "B/-/-/-/-/-",
                    )
                    bb_targets = [
                        ("bb_wall29", 29, 24, 104, 100, 115, 9),
                        ("bb_tur20",  20, 20,  56, 100, 115, 9),
                        ("bb_tur21",  21, 16,  84,  52, 115, 5),
                        ("bb_tur22",  22, 12, 152,  76, 115, 1),
                        ("bb_wall26", 26,  8, 164, 180, None, 1),
                        ("bb_tur24",  24,  4, 184, 180, None, 1),
                    ]
                    for bb_name, slot_id, min_c, tx, ty, msy, mhp in bb_targets:
                        if bb_name == "bb_tur22" and info["sy"] < 70:
                            # Step left off upper-center platform around Barrier 28 back onto center platform (124,100)!
                            act_drop, st, info, _ = solve_leg(
                                env, factory, st, "bb_drop_center",
                                ctx={
                                    "start_stage": STAGE_WILY4, "start_lives": info["lives"],
                                    "goal_x": 124, "goal_y": 100, "tol_x": 24, "tol_y": 12,
                                    "require_grounded": True, "max_sy": 115,
                                    "min_crash_ammo": info["ammo_c"], "min_hp": 5,
                                    "target_x": 80, "target_y": 104, "x_weight": 6.0, "y_weight": 14.0,
                                },
                                chords=("L", "R", "L+A", "R+A", "-"), eval_fn=eval_boobeam,
                                chunk=6, width=28, max_steps=60,
                                early_check_every=2, dedup_addrs=DEFAULT_DEDUP_ADDRS,
                                dedup_scope="layer", stall_steps=30, max_wall_s=15.0,
                            )
                            w4parts.append(act_drop)
                        bctx: dict[str, Any] = {
                            "start_stage": STAGE_WILY4, "start_lives": info["lives"],
                            "target_slot": slot_id,
                            "start_crash_ammo": info["ammo_c"],
                            "min_crash_ammo": min_c,
                            "target_x": tx, "target_y": ty,
                            "min_hp": mhp, "hp_weight": 150.0,
                        }
                        if msy is not None:
                            bctx["max_sy"] = msy
                            bctx["require_grounded"] = True
                        if bb_name == "bb_tur24":
                            bctx["require_blast_done"] = True
                        act_bb, st, info, _ = solve_leg(
                            env, factory, st, bb_name,
                            ctx=bctx,
                            chords=boobeam_chords, eval_fn=eval_boobeam,
                            chunk=6, width=40, max_steps=200,
                            early_check_every=2, dedup_addrs=BOSS_DEDUP_ADDRS,
                            dedup_scope="layer", stall_steps=80, max_wall_s=35.0,
                        )
                        w4parts.append(act_bb)
                    save_checkpoint(bb_mid_ckpt, _cat(w4parts), st, info)
                    print(f"[wily4_bb_6done] saved: {_fmt_info(info)} c={info['ammo_c']} i1={info['ammo_i1']}", flush=True)
                boobeam_chords = (
                    "R", "L", "R+A", "L+A", "A", "-",
                    "R+B/R/R/R/R/R", "L+B/L/L/L/L/L",
                    "R+A+B/R+A/R+A/R+A", "L+A+B/L+A/L+A/L+A",
                    "A+B/A/A/A", "B/-/-/-/-/-",
                )
                # Switch to Item-1 to climb from bottom-right (164,180) -> ledge (168,72) -> over pillar -> alcove (224,108)!
                sw_i1, st, info = switch_weapon(env, st, WEAP_ITEM1)
                print(f"[wily4_equip_i1] f={len(sw_i1)} weap={info['weap']} i1={info['ammo_i1']}", flush=True)
                w4parts.append(sw_i1)
                item_dedup = DEFAULT_DEDUP_ADDRS + (ADDR_AMMO_ITEM1, 0x04A2, 0x04A3, 0x04A4)
                act_climb1, st, info, _ = solve_leg(
                    env, factory, st, "bb_i1_ledge",
                    ctx={
                        "start_stage": STAGE_WILY4, "start_lives": info["lives"],
                        "goal_x": 168, "goal_y": 72, "tol_x": 16, "tol_y": 18,
                        "require_grounded": True,
                        "min_crash_ammo": 4, "min_ammo": {ADDR_AMMO_ITEM1: 4},
                        "min_hp": 1, "hp_weight": 150.0, "i1_weight": 0.0,
                        "target_x": 164, "target_y": 70, "x_weight": 4.0, "y_weight": 20.0,
                    },
                    chords=ITEM_CHORDS, eval_fn=eval_boobeam,
                    chunk=6, width=44, max_steps=180,
                    early_check_every=2, dedup_addrs=item_dedup,
                    dedup_scope="layer", stall_steps=70, max_wall_s=35.0,
                )
                w4parts.append(act_climb1)
                act_climb2, st, info, _ = solve_leg(
                    env, factory, st, "bb_i1_alcove",
                    ctx={
                        "start_stage": STAGE_WILY4, "start_lives": info["lives"],
                        "goal_x": 216, "goal_y": 116, "tol_x": 6, "tol_y": 14,
                        "require_grounded": True,
                        "min_crash_ammo": 4, "min_ammo": {ADDR_AMMO_ITEM1: 0},
                        "min_hp": 1, "hp_weight": 150.0, "i1_weight": 0.0,
                        "target_x": 216, "target_y": 40, "x_weight": 14.0, "y_weight": 16.0,
                    },
                    chords=ITEM_CHORDS, eval_fn=eval_boobeam,
                    chunk=6, width=44, max_steps=180,
                    early_check_every=2, dedup_addrs=item_dedup,
                    dedup_scope="layer", stall_steps=70, max_wall_s=35.0,
                )
                w4parts.append(act_climb2)
                # Switch back to Crash Bomber for final turret (slot 23)!
                sw_c2, st, info = switch_weapon(env, st, WEAP_CRASH)
                print(f"[wily4_equip_crash2] f={len(sw_c2)} weap={info['weap']} c={info['ammo_c']} scr={info['scr']} hp={info['hp']} lives={info['lives']}", flush=True)
                if info["scr"] != 38 or info["boss_hp"] == 0:
                    raise RuntimeError(f"[wily4] died during equip_crash2: {_fmt_info(info)}")
                w4parts.append(sw_c2)
                final_bb_chords = boobeam_chords + ("R+B/L/L/L/L/L", "R+B/L+A/L+A/L+A", "L+A", "A")
                act_bb_final, st, info, _ = solve_leg(
                    env, factory, st, "bb_tur23_final",
                    ctx={
                        "start_stage": STAGE_WILY4, "start_lives": info["lives"],
                        "target_slot": 23, "is_final": True,
                        "start_crash_ammo": info["ammo_c"],
                        "min_crash_ammo": 0,
                        "target_x": 214, "target_y": 116,
                        "min_hp": 1, "hp_weight": 150.0,
                    },
                    chords=final_bb_chords, eval_fn=eval_boobeam,
                    chunk=4, width=48, max_steps=200,
                    early_check_every=2, dedup_addrs=BOSS_DEDUP_ADDRS,
                    dedup_scope="layer", stall_steps=80, max_wall_s=35.0,
                )
                w4parts.append(act_bb_final)
                act_post, st, info = advance_wily_transition(env, st, expected_next_stage=STAGE_WILY5)
                print(f"[wily4_post] f={len(act_post)} {_fmt_info(info)}", flush=True)
                w4parts.append(act_post)
                full = _cat(w4parts)
                info["frames"] = len(full)
                save_checkpoint(ckpt, full, st, info)
        elif has_checkpoint("12_wily4"):
            _, st, _ = load_checkpoint("12_wily4")

        if args.stage in ("wily5", "wily", "all"):
            # Wily 5: 8-Boss Rush (optimal weakness order preserving Bubble Lead for Wily 6!) -> Wily Machine 2!
            ckpt = "13_wily5"
            if not (args.force and args.stage == "wily5") and has_checkpoint(ckpt):
                _, st, _ = load_checkpoint(ckpt)
            else:
                rush_ckpt = "13_wily5_rush_done"
                if not (args.force and args.stage == "wily5") and has_checkpoint(rush_ckpt):
                    rush_act, st, info = load_checkpoint(rush_ckpt)
                    w5parts = [rush_act]
                    print(f"[wily5] loaded cached rush_done: {_fmt_info(info)} h={info['ammo_h']} a={info['ammo_a']} w={info['ammo_w']} b={info['ammo_b']} q={info['ammo_q']} m={info['ammo_m']}", flush=True)
                else:
                    w5parts = []
                    env.em.set_state(st)
                    info = snap_ram(env.read_ram())
                    print(f"[wily5_start] {_fmt_info(info)} h={info['ammo_h']} a={info['ammo_a']} w={info['ammo_w']} b={info['ammo_b']} q={info['ammo_q']} f={info['ammo_f']} m={info['ammo_m']}", flush=True)
                    hub_chords = ("L", "R", "L+A", "R+A", "A", "-")
                    rush_plan = [
                        ("metal",  224, 132, 6, WEAP_METAL,  METAL_BOSS_CHORDS, ADDR_AMMO_METAL,  None),
                        ("flash",  224,  68, 5, WEAP_METAL,  METAL_BOSS_CHORDS, ADDR_AMMO_METAL,  None),
                        ("bubble", 104, 196, 3, WEAP_METAL,  METAL_BOSS_CHORDS, ADDR_AMMO_METAL,  None),
                        ("crash",  224, 196, 7, WEAP_AIR,    BOSS_CHORDS,       ADDR_AMMO_AIR,    None),
                        ("wood",    32, 196, 2, WEAP_AIR,    BOSS_CHORDS,       ADDR_AMMO_AIR,    None),
                        ("quick",  152, 196, 4, WEAP_FLASH,  BOSS_CHORDS,       ADDR_AMMO_AIR,    None),
                        ("air",     32, 132, 1, WEAP_WOOD,   BOSS_CHORDS,       ADDR_AMMO_WOOD,   None),
                        ("heat",    32,  68, 0, WEAP_BUBBLE, BOSS_CHORDS,       ADDR_AMMO_BUBBLE, {ADDR_AMMO_BUBBLE: 22}),
                    ]
                    for rname, px, py, expected_bt, weap_id, bchords, pres_addr, min_am in rush_plan:
                        # Equip weapon before entering pod (faster & avoids getting hit while opening pause in boss room!)
                        if info["weap"] != weap_id:
                            sw_r, st, info = switch_weapon(env, st, weap_id)
                            print(f"[wily5_equip_{rname}] f={len(sw_r)} weap={info['weap']}", flush=True)
                            w5parts.append(sw_r)
                        # Navigate hub scr=24 into exact pod (px, py)
                        act_pod, st, info, _ = solve_leg(
                            env, factory, st, f"wily5_pod_{rname}",
                            ctx={"start_lives": info["lives"], "pod_x": px, "pod_y": py},
                            chords=hub_chords, eval_fn=eval_wily5_pod,
                            chunk=6, width=28, max_steps=120,
                            early_check_every=2, dedup_addrs=DEFAULT_DEDUP_ADDRS,
                            stall_steps=50, max_wall_s=25.0,
                        )
                        w5parts.append(act_pod)
                        act_fill, st, info = advance_to_boss_active(env, st, max_frames=360, walk_right_if_idle=False)
                        bt_now = int(env.read_ram()[0x00B3])
                        print(f"[wily5_enter_{rname}] f={len(act_fill)} bt={bt_now} {_fmt_info(info)}", flush=True)
                        if bt_now != expected_bt or info["boss_hp"] == 0:
                            raise RuntimeError(f"[wily5] pod mismatch for {rname}: expected bt={expected_bt}, got bt={bt_now}, {_fmt_info(info)}")
                        w5parts.append(act_fill)
                        # Quick Man special: fire Time Stopper (halves HP 28->14 while frozen), wait until Time Stopper finishes, switch to Air Shooter!
                        if rname == "quick":
                            from mega_man_2.solver import _step_btns
                            env.em.set_state(st)
                            ts_rows: list[np.ndarray] = []
                            _step_btns(env, ts_rows, "B", 2)
                            for _ in range(400):
                                _step_btns(env, ts_rows, "-", 1)
                                if int(env.read_ram()[ADDR_AMMO_FLASH]) == 0:
                                    break
                            _step_btns(env, ts_rows, "-", 6)
                            st = env.em.get_state()
                            w5parts.append(np.stack(ts_rows).astype(np.int8))
                            sw_q2, st, info = switch_weapon(env, st, WEAP_AIR)
                            print(f"[wily5_quick_post_ts] f={len(ts_rows)+len(sw_q2)} bhp={info['boss_hp']} a={info['ammo_a']}", flush=True)
                            w5parts.append(sw_q2)
                        bctx: dict[str, Any] = {
                            "start_stage": STAGE_WILY5,
                            "start_lives": info["lives"],
                            "start_boss_hp": info["boss_hp"],
                            "hp_weight": 80.0,
                            "ideal_boss_dist": 70 if rname == "wood" else 85,
                        }
                        if min_am is not None:
                            bctx["min_ammo"] = min_am
                        act_b, st, info, _ = solve_leg(
                            env, factory, st, f"wily5_boss_{rname}",
                            ctx=bctx, chords=bchords, eval_fn=eval_boss,
                            chunk=6, width=32, max_steps=340,
                            early_check_every=2, dedup_addrs=BOSS_DEDUP_ADDRS,
                            dedup_scope="layer", stall_steps=110, max_wall_s=45.0,
                        )
                        w5parts.append(act_b)
                        act_ret, st, info = advance_wily5_return_to_hub(env, st)
                        print(f"[wily5_return_{rname}] f={len(act_ret)} {_fmt_info(info)}", flush=True)
                        w5parts.append(act_ret)
                    save_checkpoint(rush_ckpt, _cat(w5parts), st, info)
                    print(f"[wily5_rush_done] saved: {_fmt_info(info)} h={info['ammo_h']} a={info['ammo_a']} w={info['ammo_w']} b={info['ammo_b']} q={info['ammo_q']} m={info['ammo_m']}", flush=True)
                # Enter 9th teleporter (center at (128, 68)) -> Wily Machine 2 (Phase 1 + Phase 2)!
                wm_entry_ckpt = "13_wily5_wm_entry"
                if not (args.force and args.stage == "wily5") and has_checkpoint(wm_entry_ckpt):
                    wme_act, st, info = load_checkpoint(wm_entry_ckpt)
                    w5parts = [wme_act]
                    print(f"[wily5] loaded cached wm_entry: {_fmt_info(info)} h={info['ammo_h']} q={info['ammo_q']} b={info['ammo_b']}", flush=True)
                else:
                    # Equip Atomic Fire BEFORE entering Wily Machine 2 (1 charged blast = 27/28 dmg on Phase 1!)
                    sw_wm, st, info = switch_weapon(env, st, WEAP_HEAT)
                    print(f"[wily5_equip_wm] f={len(sw_wm)} weap={info['weap']} h={info['ammo_h']} q={info['ammo_q']} b={info['ammo_b']}", flush=True)
                    w5parts.append(sw_wm)
                    hub_chords = ("L", "R", "L+A", "R+A", "A", "-")
                    act_pod9, st, info, _ = solve_leg(
                        env, factory, st, "wily5_pod_wilymachine",
                        ctx={"start_lives": info["lives"], "pod_x": 128, "pod_y": 68, "tol_x": 28, "tol_y": 28},
                        chords=hub_chords, eval_fn=eval_wily5_pod,
                        chunk=6, width=28, max_steps=120,
                        early_check_every=2, dedup_addrs=DEFAULT_DEDUP_ADDRS,
                        stall_steps=50, max_wall_s=25.0,
                    )
                    w5parts.append(act_pod9)
                    w9_scroll, st, info = wait_scroll(env, st, max_frames=360)
                    print(f"[wily5_wm_land] f={len(w9_scroll)} {_fmt_info(info)}", flush=True)
                    w5parts.append(w9_scroll)
                    if info["boss_hp"] < 28:
                        c_wm, st, info = crawl_stage_to_boss(
                            env, factory, st, STAGE_WILY5, "wily5_wm_walk",
                            default_mode="right", screen_step=1, width=24, chunk=6, max_steps=160,
                        )
                        w5parts.append(c_wm)
                    if info["boss_hp"] < 28:
                        act_fill_wm, st, info = advance_to_boss_active(env, st, max_frames=400, walk_right_if_idle=True)
                        print(f"[wily5_wm_fill] f={len(act_fill_wm)} {_fmt_info(info)}", flush=True)
                        w5parts.append(act_fill_wm)
                    if info["boss_hp"] == 0:
                        raise RuntimeError(f"[wily5] did not reach Wily Machine 2: {_fmt_info(info)}")
                    save_checkpoint(wm_entry_ckpt, _cat(w5parts), st, info)
                    print(f"[wily5_wm_entry] saved: {_fmt_info(info)}", flush=True)
                wm_p2_ckpt = "13_wily5_wm_p2"
                if not (args.force and args.stage == "wily5") and has_checkpoint(wm_p2_ckpt):
                    wmp2_act, st, info = load_checkpoint(wm_p2_ckpt)
                    w5parts = [wmp2_act]
                    print(f"[wily5] loaded cached wm_p2: {_fmt_info(info)} h={info['ammo_h']} q={info['ammo_q']} b={info['ammo_b']}", flush=True)
                else:
                    # Phase 1: Fully charged Atomic Fire blast (27 dmg -> 1 HP!) + 1 finishing tap!
                    from mega_man_2.solver import _step_btns
                    env.em.set_state(st)
                    chg_rows: list[np.ndarray] = []
                    _step_btns(env, chg_rows, "B", 180)
                    _step_btns(env, chg_rows, "A+B", 20)
                    _step_btns(env, chg_rows, "A", 4)
                    _step_btns(env, chg_rows, "-", 26)
                    st = env.em.get_state()
                    info = snap_ram(env.read_ram())
                    print(f"[wily5_wm_p1_nuke] f={len(chg_rows)} {_fmt_info(info)} h={info['ammo_h']}", flush=True)
                    w5parts.append(np.stack(chg_rows).astype(np.int8))
                    if info["boss_hp"] > 0:
                        wm1_ctx = {
                            "start_stage": STAGE_WILY5,
                            "start_lives": info["lives"],
                            "start_boss_hp": info["boss_hp"],
                            "hp_weight": 120.0,
                            "ideal_boss_dist": 45,
                            "min_hp": 14,
                        }
                        act_wm1, st, info, _ = solve_leg(
                            env, factory, st, "wily5_wm_phase1",
                            ctx=wm1_ctx, chords=BOSS_CHORDS, eval_fn=eval_boss,
                            chunk=6, width=32, max_steps=160,
                            early_check_every=2, dedup_addrs=BOSS_DEDUP_ADDRS,
                            dedup_scope="layer", stall_steps=60, max_wall_s=30.0,
                        )
                        w5parts.append(act_wm1)
                    # Wait for Phase 2 canopy break & HP refill (boss_hp 0 -> 28)!
                    act_p2_fill, st, info = advance_to_boss_active(env, st, max_frames=400, walk_right_if_idle=False)
                    print(f"[wily5_wm_phase2_ready] f={len(act_p2_fill)} {_fmt_info(info)} h={info['ammo_h']} q={info['ammo_q']} b={info['ammo_b']}", flush=True)
                    w5parts.append(act_p2_fill)
                    save_checkpoint(wm_p2_ckpt, _cat(w5parts), st, info)
                # Switch to Quick Boomerang for Phase 2 (or Buster/Heat — preserve Bubble Lead for Wily 6 Alien!)
                sw_q_p2, st, info = switch_weapon(env, st, WEAP_QUICK)
                print(f"[wily5_equip_p2] f={len(sw_q_p2)} weap={info['weap']} q={info['ammo_q']} b={info['ammo_b']}", flush=True)
                w5parts.append(sw_q_p2)
                wm2_ctx = {
                    "start_stage": STAGE_WILY5,
                    "start_lives": info["lives"],
                    "start_boss_hp": info["boss_hp"],
                    "hp_weight": 120.0,
                    "ideal_boss_dist": 45,
                }
                act_wm2, st, info, _ = solve_leg(
                    env, factory, st, "wily5_wm_phase2",
                    ctx=wm2_ctx, chords=BOSS_CHORDS, eval_fn=eval_boss,
                    chunk=6, width=36, max_steps=380,
                    early_check_every=2, dedup_addrs=BOSS_DEDUP_ADDRS,
                    dedup_scope="layer", stall_steps=120, max_wall_s=50.0,
                )
                w5parts.append(act_wm2)
                act_post, st, info = advance_wily_transition(env, st, expected_next_stage=STAGE_WILY6)
                print(f"[wily5_post] f={len(act_post)} {_fmt_info(info)} b={info['ammo_b']}", flush=True)
                w5parts.append(act_post)
                full = _cat(w5parts)
                info["frames"] = len(full)
                save_checkpoint(ckpt, full, st, info)
        elif has_checkpoint("13_wily5"):
            _, st, _ = load_checkpoint("13_wily5")

        if args.stage in ("wily6", "wily", "all"):
            # Wily 6: Dripping cave -> Alien (Bubble Lead ONLY!) -> Ending & Staff Credits!
            ckpt = "14_wily6"
            if not (args.force and args.stage == "wily6") and has_checkpoint(ckpt):
                _, st, _ = load_checkpoint(ckpt)
            else:
                ko_ckpt = "14_wily6_ko"
                if not (args.force and args.stage == "wily6") and has_checkpoint(ko_ckpt):
                    ko_act, st, info = load_checkpoint(ko_ckpt)
                    w6parts = [ko_act]
                    print(f"[wily6] loaded cached ko: {_fmt_info(info)} b={info['ammo_b']}", flush=True)
                else:
                    entry_ckpt = f"{ckpt}_boss_entry"
                    if not (args.force and args.stage == "wily6") and has_checkpoint(entry_ckpt):
                        stage_act, st, info = load_checkpoint(entry_ckpt)
                        w6parts = [stage_act]
                        print(f"[wily6] loaded cached boss entry: {_fmt_info(info)} b={info['ammo_b']}", flush=True)
                    else:
                        w6parts = []
                        env.em.set_state(st)
                        info = snap_ram(env.read_ram())
                        print(f"[wily6_start] {_fmt_info(info)} b={info['ammo_b']}", flush=True)
                        c1, st, info = crawl_stage_to_boss(
                            env, factory, st, STAGE_WILY6, "wily6_p1",
                            default_mode="right", screen_step=1, width=28, chunk=6, max_steps=200,
                            stop_at_scr=31,
                        )
                        w6parts.append(c1)
                        if info["boss_hp"] < 28:
                            act_fill, st, info = advance_to_boss_active(env, st, max_frames=1200, walk_right_if_idle=False)
                            print(f"[wily6_boss_fill] f={len(act_fill)} {_fmt_info(info)}", flush=True)
                            w6parts.append(act_fill)
                        if info["boss_hp"] == 0:
                            raise RuntimeError(f"[wily6] did not reach Alien: {_fmt_info(info)}")
                        save_checkpoint(entry_ckpt, _cat(w6parts), st, info)
                        print(f"[wily6_boss_entry] saved: {_fmt_info(info)} b={info['ammo_b']}", flush=True)
                    if info["weap"] != WEAP_BUBBLE:
                        sw_b, st, info = switch_weapon(env, st, WEAP_BUBBLE)
                        print(f"[wily6_equip_bubble] f={len(sw_b)} weap={info['weap']} b={info['ammo_b']}", flush=True)
                        w6parts.append(sw_b)
                    alien_chords = BOSS_CHORDS + ("R+A/R+A/R+A+B/R+A", "L+A/L+A/L+A+B/L+A", "A/A/A+B/A")
                    alien_ctx = {
                        "start_stage": STAGE_WILY6,
                        "start_lives": info["lives"],
                        "start_boss_hp": info["boss_hp"],
                        "hp_weight": 120.0,
                        "ideal_boss_dist": 55,
                    }
                    act_alien, st, info, _ = solve_leg(
                        env, factory, st, "wily6_alien",
                        ctx=alien_ctx, chords=alien_chords, eval_fn=eval_boss,
                        chunk=6, width=40, max_steps=420,
                        early_check_every=2, dedup_addrs=BOSS_DEDUP_ADDRS,
                        dedup_scope="layer", stall_steps=140, max_wall_s=60.0,
                    )
                    w6parts.append(act_alien)
                    save_checkpoint(ko_ckpt, _cat(w6parts), st, info)
                    print(f"[wily6_ko] ALIEN DEFEATED! {_fmt_info(info)} b={info['ammo_b']}", flush=True)
                # Advance through Wily bowing -> 4 Seasons Ending -> Helmet on Hill -> Full Staff Credits -> PRESENTED BY CAPCOM U.S.A.!
                from mega_man_2.solver import _step_btns
                env.em.set_state(st)
                end_rows: list[np.ndarray] = []
                _step_btns(env, end_rows, "-", 13000)
                st = env.em.get_state()
                info = snap_ram(env.read_ram())
                w6parts.append(np.stack(end_rows).astype(np.int8))
                full = _cat(w6parts)
                info["frames"] = len(full)
                save_checkpoint(ckpt, full, st, info)
                print(f"[wily6_complete] f={len(full)} {_fmt_info(info)}", flush=True)
        elif has_checkpoint("14_wily6"):
            _, st, _ = load_checkpoint("14_wily6")

        if args.stage in ("finalize", "all"):
            from retro_harness.nes_campaign import finalize_nes_m7

            chain = [
                ("00_boot", "Boot -> NORMAL -> Stage Select"),
                ("01_metal", "Metal Man"),
                ("02_wood", "Wood Man"),
                ("03_air", "Air Man"),
                ("04_crash", "Crash Man"),
                ("05_flash", "Flash Man"),
                ("06_quick", "Quick Man"),
                ("07_bubble", "Bubble Man"),
                ("08_heat", "Heat Man -> Wily Castle Intro"),
                ("09_wily1", "Wily Stage 1 (Mecha Dragon)"),
                ("10_wily2", "Wily Stage 2 (Picopico-kun)"),
                ("11_wily3", "Wily Stage 3 (Guts Tank)"),
                ("12_wily4", "Wily Stage 4 (Boobeam Trap)"),
                ("13_wily5", "Wily Stage 5 (8-Boss Rush + Wily Machine 2)"),
                ("14_wily6", "Wily Stage 6 (Alien -> Ending & Staff Credits)"),
            ]
            all_parts: list[np.ndarray] = []
            splits: list[dict[str, Any]] = []
            cursor = 0
            for seg_name, seg_label in chain:
                act_s, _, seg_info = load_checkpoint(seg_name)
                n_s = int(len(act_s))
                all_parts.append(act_s)
                splits.append(
                    {
                        "segment": seg_name,
                        "label": seg_label,
                        "start_frame": cursor,
                        "end_frame": cursor + n_s,
                        "frames": n_s,
                        "duration_s": round(n_s / 60.0, 2),
                        "end_stage": int(seg_info["stage"]),
                        "end_hp": int(seg_info["hp"]),
                        "end_lives": int(seg_info["lives"]),
                        "end_weapons_mask": hex(int(seg_info["weapons"])),
                        "end_items_mask": hex(int(seg_info["items"])),
                    }
                )
                cursor += n_s

            full_tape = _cat(all_parts)
            # Release main env before finalize_nes_m7 spawns its clean replay + dual-core verification
            env.close()
            env = None

            def _ending_ok(ram: bytes) -> bool:
                return (
                    int(ram[ADDR_PRG_BANK]) == 13
                    and int(ram[ADDR_STAGE]) == 5
                    and int(ram[ADDR_WEAPONS]) == 0xFF
                    and int(ram[ADDR_ITEMS]) == 0x07
                    and int(ram[ADDR_BOSS_HP]) == 0
                    and int(ram[ADDR_PLAYER_HP]) > 0
                )

            def _ending_summary(ram: bytes) -> dict[str, Any]:
                r = snap_ram(ram)
                return {
                    "prg_bank": r["bank"],
                    "stage_reg": r["stage"],
                    "screen": r["scr"],
                    "weapons_mask": hex(r["weapons"]),
                    "items_mask": hex(r["items"]),
                    "player_hp": r["hp"],
                    "boss_hp": r["boss_hp"],
                    "lives": r["lives"],
                    "difficulty": "NORMAL" if r["diff"] == 0 else "DIFFICULT",
                    "credits_screen": "PRESENTED BY CAPCOM U.S.A.",
                }

            manifest = finalize_nes_m7(
                game_slug="mega_man_2",
                game_id=GAME,
                game_dir=GAME_DIR,
                actions=full_tape,
                ending_predicate=_ending_ok,
                splits=splits,
                ending_summary_fn=_ending_summary,
                screenshot_frames={
                    "ending_wily_begging.png": len(full_tape) - 11000,
                    "ending_helmet.png": len(full_tape) - 7000,
                    "ending_thank_you.png": len(full_tape) - 600,
                },
                extra_manifest={
                    "difficulty": "NORMAL",
                    "route": "Metal -> Wood -> Air -> Crash -> Flash -> Quick -> Bubble -> Heat -> Wily 1..6 -> Ending & Staff Credits",
                },
                verify_dual_core=True,
                replay_jobs=JOBS,
            )
            print(
                f"[M7 FINALIZED] frames={manifest['frames']} ({manifest['duration_s']}s) "
                f"tape_sha256={manifest['tape_sha256']} "
                f"final_ram_sha256={manifest['final_ram_sha256']}",
                flush=True,
            )
    finally:
        if env is not None:
            env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
