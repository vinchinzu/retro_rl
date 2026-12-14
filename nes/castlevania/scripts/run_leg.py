"""Generic CLI helper to advance one room, waypoint, or boss leg from a saved checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from castlevania.paths import GAME_DIR
from castlevania.solver import (
    BOSS_CHORDS,
    LEFT_CHORDS,
    RIGHT_CHORDS,
    STAIR_CHORDS,
    advance_cutscene,
    auto_finish_stairs,
    eval_boss,
    eval_room,
    load_checkpoint,
    make_castlevania_env,
    make_castlevania_factory,
    run_room,
    save_checkpoint,
    snap_ram,
)
from retro_harness.search import chord

SEG_DIR = GAME_DIR / "logs" / "segments"
PALETTES = {
    "right": RIGHT_CHORDS,
    "left": LEFT_CHORDS,
    "stair": STAIR_CHORDS,
    "boss": BOSS_CHORDS,
    "whip_boss": (
        "R+A+B/R+A",
        "L+A+B/L+A",
        "A+B/A",
        "B/-",
        "R",
        "L",
        "R+A",
        "L+A",
        "A",
        "D",
        "-",
    ),
    "crystal": ("R", "L", "R+A", "L+A", "A", "-"),
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True, help="Source checkpoint name")
    p.add_argument("--dst", required=True, help="Destination checkpoint name")
    p.add_argument("--mode", choices=("room", "waypoint", "boss", "boss_clear"), default="room")
    p.add_argument("--palette", choices=tuple(PALETTES), default="auto")
    p.add_argument("--dir-x", type=float, default=None)
    p.add_argument("--goal-x", type=int, default=None)
    p.add_argument("--goal-x-dir", type=int, default=0)
    p.add_argument("--goal-y", type=int, default=None)
    p.add_argument("--tol-x", type=int, default=24)
    p.add_argument("--tol-y", type=int, default=24)
    p.add_argument("--target-x", type=int, default=None)
    p.add_argument("--target-y", type=int, default=None)
    p.add_argument("--y-weight", type=float, default=2.0)
    p.add_argument("--hp-weight", type=float, default=25.0)
    p.add_argument("--score-weight", type=float, default=0.35)
    p.add_argument("--stairs-bonus", type=float, default=120.0)
    p.add_argument("--forbid", type=str, default="", help="Comma-sep stage:room pairs")
    p.add_argument("--chunk", type=int, default=10)
    p.add_argument("--width", type=int, default=10)
    p.add_argument("--max-steps", type=int, default=150)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--finish-stairs", action="store_true")
    p.add_argument("--append-src", action="store_true", help="Concatenate src actions before new leg")
    p.add_argument("--allow-deaths", type=int, default=0)
    p.add_argument("--arena-cx", type=int, default=None)
    p.add_argument("--engage-x", type=int, default=None)
    p.add_argument("--track-boss-x", action="store_true")
    p.add_argument("--ideal-boss-dist", type=int, default=52)
    p.add_argument("--dracula-p2", action="store_true")
    p.add_argument("--allow-room-exit", action="store_true")
    p.add_argument("--req-sub", type=int, default=None)
    p.add_argument("--min-hp", type=int, default=1)
    p.add_argument("--shot", type=str, default="", help="Screenshot filename under logs/")
    args = p.parse_args()

    src_acts, st, info = load_checkpoint(SEG_DIR, args.src)
    env = make_castlevania_env()
    env.reset()
    factory = make_castlevania_factory()

    prefix: list[np.ndarray] = []
    if args.append_src:
        prefix.append(src_acts)
    if args.finish_stairs:
        off_acts, st, info = auto_finish_stairs(env, st)
        if len(off_acts) > 0:
            prefix.append(off_acts)
            print(f"[finish_stairs] f={len(off_acts)} -> {info}", flush=True)

    print(f"[start {args.dst}] {info}", flush=True)

    forbid: list[tuple[int, int]] = []
    if args.forbid:
        for item in args.forbid.split(","):
            s_str, r_str = item.split(":")
            forbid.append((int(s_str), int(r_str)))

    if args.mode in ("room", "waypoint"):
        dir_x = args.dir_x
        if dir_x is None:
            dir_x = 1.0 if info["wx"] < 240 else -1.0
        pal_name = args.palette
        if pal_name == "auto":
            pal_name = "right" if dir_x > 0 else ("left" if dir_x < 0 else "stair")
        chords = PALETTES[pal_name]
        ctx: dict[str, Any] = {
            "start_stage": info["stage"],
            "start_room": info["room"],
            "start_lives": info["lives"],
            "allow_deaths": args.allow_deaths,
            "goal_type": "next_room" if args.mode == "room" else "waypoint",
            "dir_x": dir_x,
            "y_weight": args.y_weight,
            "hp_weight": args.hp_weight,
            "score_weight": args.score_weight,
            "stairs_bonus": args.stairs_bonus,
            "forbid_rooms": tuple(forbid),
            "allow_room_exit": args.allow_room_exit,
            "min_hp": args.min_hp,
        }
        if args.goal_x is not None:
            ctx["goal_x"] = args.goal_x
            ctx["goal_x_dir"] = args.goal_x_dir
            ctx["tol_x"] = args.tol_x
        if args.goal_y is not None:
            ctx["goal_y"] = args.goal_y
            ctx["tol_y"] = args.tol_y
        if args.target_x is not None:
            ctx["target_x"] = args.target_x
        if args.target_y is not None:
            ctx["target_y"] = args.target_y
        if args.req_sub is not None:
            ctx["req_sub"] = args.req_sub

        res = run_room(
            st,
            factory,
            ctx=ctx,
            chords=chords,
            eval_fn=eval_room,
            chunk=args.chunk,
            width=args.width,
            max_steps=args.max_steps,
            jobs=args.jobs,
            log_every=25,
        )
        print(
            f"[done {args.dst}] found={res.found} f={res.frames} dt={res.elapsed_s:.1f}s score={res.best_score:.1f}",
            flush=True,
        )
        assert res.final_state is not None
        cut, st_end, info_end = advance_cutscene(env, res.final_state)
        acts = np.concatenate([*prefix, res.actions, cut], axis=0)
        print(f"[after {args.dst}] {info_end} cut_f={len(cut)} total_f={len(acts)}", flush=True)
        out_name = args.dst if res.found else f"{args.dst}_partial"
        save_checkpoint(SEG_DIR, out_name, acts, st_end, info_end)
    else:
        # Boss fight (kill + optional crystal grab + cutscene advance)
        pal_name = "boss" if args.palette == "auto" else args.palette
        ctx_k: dict[str, Any] = {
            "start_stage": info["stage"],
            "start_room": info["room"],
            "start_lives": info["lives"],
            "start_hearts": info["hearts"],
            "allow_deaths": args.allow_deaths,
            "stop_on_boss_zero": not args.dracula_p2,
            "dracula_phase2": args.dracula_p2,
        }
        if args.arena_cx is not None:
            ctx_k["arena_center_x"] = args.arena_cx
        if args.engage_x is not None:
            ctx_k["engage_x"] = args.engage_x
        if args.track_boss_x:
            ctx_k["track_boss_x"] = True
            ctx_k["ideal_boss_dist"] = args.ideal_boss_dist
        res_k = run_room(
            st,
            factory,
            ctx=ctx_k,
            chords=PALETTES[pal_name],
            eval_fn=eval_boss,
            chunk=args.chunk,
            width=args.width,
            max_steps=args.max_steps,
            jobs=args.jobs,
            log_every=20,
        )
        print(
            f"[boss {args.dst}] found={res_k.found} f={res_k.frames} dt={res_k.elapsed_s:.1f}s score={res_k.best_score:.1f}",
            flush=True,
        )
        assert res_k.final_state is not None
        st_cur = res_k.final_state
        parts = [*prefix, res_k.actions]
        env.em.set_state(st_cur)
        env.data.update_ram()
        info_k = snap_ram(env.get_ram())
        print(f"[boss_end {args.dst}] {info_k}", flush=True)

        if res_k.found and args.mode == "boss_clear" and not args.dracula_p2:
            save_checkpoint(SEG_DIR, f"{args.dst}_killed", np.concatenate(parts, axis=0), st_cur, info_k)
            res_c = run_room(
                st_cur,
                factory,
                ctx={
                    "start_stage": info_k["stage"],
                    "start_room": info_k["room"],
                    "start_lives": info_k["lives"],
                    "stop_on_boss_zero": False,
                },
                chords=PALETTES["crystal"],
                eval_fn=eval_boss,
                chunk=8,
                width=10,
                max_steps=90,
                jobs=args.jobs,
                log_every=20,
            )
            print(f"[crystal {args.dst}] found={res_c.found} f={res_c.frames} dt={res_c.elapsed_s:.1f}s", flush=True)
            assert res_c.found and res_c.final_state is not None
            parts.append(res_c.actions)
            cut, st_end, info_end = advance_cutscene(env, res_c.final_state, max_frames=2500)
            parts.append(cut)
        else:
            cut, st_end, info_end = advance_cutscene(env, st_cur, max_frames=2500, stop_on_ending=args.dracula_p2)
            parts.append(cut)
        acts = np.concatenate(parts, axis=0)
        print(f"[after {args.dst}] {info_end} total_f={len(acts)}", flush=True)
        out_name = args.dst if res_k.found else f"{args.dst}_partial"
        save_checkpoint(SEG_DIR, out_name, acts, st_end, info_end)

    if args.shot:
        env.em.set_state(st_end)
        for _ in range(15):
            env.em.set_button_mask(chord("-", system="nes"))
            env.em.step()
        Image.fromarray(env.em.get_screen()).save(GAME_DIR / "logs" / args.shot)

    env.close()


if __name__ == "__main__":
    main()
