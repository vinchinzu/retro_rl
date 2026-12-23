"""Incremental full-game Clean power-on solver for Metroid (NES).

Chains verified controller-only segments from cold power-on (0 RAM writes,
0 mid-run state loads during final replay) through the full Any% route defined
in ``nes/metroid/route_legs.json``.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("PYGLET_HEADLESS", "1")

import numpy as np

from metroid.paths import GAME_DIR, RECORDINGS_DIR
from metroid.solver import (
    BOMB_CHORDS,
    BOSS_CHORDS,
    CLIMB_CHORDS,
    DEFAULT_DEDUP_ADDRS,
    DESCEND_CHORDS,
    DOOR_MISSILE_CHORDS,
    ELEVATOR_CHORDS,
    LEFT_CHORDS,
    MB_BOSS_CHORDS,
    MB_CHORDS,
    ORANGE_CLIMB_CHORDS,
    RIGHT_CHORDS,
    ROM_PATH,
    build_boot_tape,
    climb_orange_column,
    enter_escape_shaft,
    eval_boss,
    eval_mother_brain,
    eval_nav,
    idle_ending_frames,
    load_checkpoint,
    make_metroid_factory,
    open_missile_door,
    open_ridley_left_door,
    raise_and_cross_tourian_bridge,
    run_segment_search,
    save_checkpoint,
    set_weapon,
    settle_transitions,
    snap_ram,
)
from retro_harness.fastcore.nes import make_nes_env
from retro_harness.nes_campaign import dump_stall_png, finalize_nes_m7

SEG_DIR = RECORDINGS_DIR / "segments"
ROUTE_LEGS_PATH = GAME_DIR / "route_legs.json"

_CHORD_PALETTES: dict[str, tuple[str, ...]] = {
    "LEFT_CHORDS": LEFT_CHORDS,
    "RIGHT_CHORDS": RIGHT_CHORDS,
    "CLIMB_CHORDS": CLIMB_CHORDS,
    "ORANGE_CLIMB_CHORDS": ORANGE_CLIMB_CHORDS,
    "DESCEND_CHORDS": DESCEND_CHORDS,
    "BOMB_CHORDS": BOMB_CHORDS,
    "DOOR_MISSILE_CHORDS": DOOR_MISSILE_CHORDS,
    "MB_CHORDS": MB_CHORDS,
    "MB_BOSS_CHORDS": MB_BOSS_CHORDS,
    "ELEVATOR_CHORDS": ELEVATOR_CHORDS,
    "BOSS_CHORDS": BOSS_CHORDS,
}
_EVAL_FNS: dict[str, Any] = {
    "eval_nav": eval_nav,
    "eval_boss": eval_boss,
    "eval_mother_brain": eval_mother_brain,
}
_POLICY_FNS: dict[str, Any] = {
    "climb_orange_column": climb_orange_column,
    "open_ridley_left_door": open_ridley_left_door,
    "raise_and_cross_tourian_bridge": raise_and_cross_tourian_bridge,
    "open_missile_door": open_missile_door,
    "enter_escape_shaft": enter_escape_shaft,
    "idle_ending_frames": idle_ending_frames,
}


@dataclass(frozen=True)
class Leg:
    """Declarative specification for one room/item/boss/elevator segment."""

    name: str
    ctx: dict[str, Any]
    chords: Sequence[str] = RIGHT_CHORDS
    eval_fn: Any = eval_nav
    chunk: int = 6
    width: int = 28
    max_steps: int = 240
    stall_steps: int = 70
    early_check_every: int = 2
    max_per_bucket: int = 2
    dedup_addrs: Sequence[int] | None = DEFAULT_DEDUP_ADDRS
    dedup_scope: str = "global"
    max_wall_s: float = 0.0
    want_missiles: bool | None = None
    policy_fn: Any = None
    settle: bool = True
    settle_max_frames: int = 800
    milestone: str | None = None


def _decode_val(val: Any) -> Any:
    if isinstance(val, dict):
        if "__tuple__" in val and len(val) == 1:
            return tuple(_decode_val(x) for x in val["__tuple__"])
        return {k: _decode_val(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_decode_val(x) for x in val]
    return val


def build_all_legs() -> list[Leg]:
    """Load all declarative route legs from ``route_legs.json``."""
    raw = json.loads(ROUTE_LEGS_PATH.read_text(encoding="utf-8"))
    legs: list[Leg] = []
    for item in raw:
        chords_spec = item.get("chords", "RIGHT_CHORDS")
        chords = _CHORD_PALETTES[chords_spec] if isinstance(chords_spec, str) else tuple(chords_spec)
        d_spec = item.get("dedup_addrs", "DEFAULT")
        dedup_addrs = DEFAULT_DEDUP_ADDRS if d_spec == "DEFAULT" else (None if d_spec is None else tuple(d_spec))
        p_spec = item.get("policy_fn")
        legs.append(
            Leg(
                name=item["name"],
                ctx=_decode_val(item["ctx"]),
                chords=chords,
                eval_fn=_EVAL_FNS[item.get("eval_fn", "eval_nav")],
                chunk=int(item.get("chunk", 6)),
                width=int(item.get("width", 28)),
                max_steps=int(item.get("max_steps", 240)),
                stall_steps=int(item.get("stall_steps", 70)),
                early_check_every=int(item.get("early_check_every", 2)),
                max_per_bucket=int(item.get("max_per_bucket", 2)),
                dedup_addrs=dedup_addrs,
                dedup_scope=str(item.get("dedup_scope", "global")),
                max_wall_s=float(item.get("max_wall_s", 0.0)),
                want_missiles=item.get("want_missiles"),
                policy_fn=_POLICY_FNS[p_spec] if p_spec is not None else None,
                settle=bool(item.get("settle", True)),
                settle_max_frames=int(item.get("settle_max_frames", 800)),
                milestone=item.get("milestone"),
            )
        )
    return legs


def run_leg(
    env: Any,
    factory: Any,
    leg: Leg,
    start_state: bytes,
    *,
    jobs: int = 5,
    log_every: int = 30,
) -> tuple[np.ndarray, bytes, dict[str, Any]]:
    """Execute one leg: optional weapon toggle -> beam search -> optional settle."""
    chunks: list[np.ndarray] = []
    st = start_state
    if leg.want_missiles is not None:
        a_w, st, _ = set_weapon(env, st, want_missiles=leg.want_missiles)
        if len(a_w):
            chunks.append(a_w)

    if leg.policy_fn is not None:
        a_p, st, info = leg.policy_fn(env, st, leg.ctx)
        if len(a_p):
            chunks.append(a_p)
        acts = np.concatenate(chunks, axis=0).astype(np.int8) if chunks else np.zeros((0, 9), dtype=np.int8)
        return acts, st, {
            "name": leg.name, "frames": int(len(acts)), "search_frames": int(len(a_p)),
            "elapsed_s": 0.05, "total_frames_simulated": int(len(a_p)),
            "states_deduped": 0, "milestone": leg.milestone, "end_ram": info,
        }

    ctx = dict(leg.ctx)
    if ctx.get("auto_start_missiles"):
        env.em.set_state(st)
        ctx["start_missiles"] = snap_ram(env.read_ram())["missiles"]

    res = run_segment_search(
        st, factory, ctx=ctx, chords=leg.chords, eval_fn=leg.eval_fn,
        chunk=leg.chunk, width=leg.width, max_steps=leg.max_steps, jobs=jobs,
        early_check_every=leg.early_check_every, max_per_bucket=leg.max_per_bucket,
        stall_steps=leg.stall_steps, max_wall_s=leg.max_wall_s, log_every=log_every,
        dedup_addrs=leg.dedup_addrs, dedup_scope=leg.dedup_scope,
    )
    if not res.found or res.final_state is None:
        stuck = {}
        if res.final_state is not None:
            env.em.set_state(res.final_state)
            stuck = snap_ram(env.read_ram())
            env.close()
            dump_stall_png(ROM_PATH, res.final_state, f"/tmp/stuck_{leg.name}.png")
        raise RuntimeError(
            f"Leg {leg.name} FAILED (stop={res.stop_reason}, frames={res.frames}, "
            f"elapsed={res.elapsed_s:.2f}s, sim={res.total_frames_simulated}, stuck={stuck})"
        )

    chunks.append(res.actions)
    st = res.final_state
    if leg.settle:
        a_s, st, info = settle_transitions(
            env, st, max_frames=leg.settle_max_frames,
            stop_on_ending=bool(leg.ctx.get("target_game_beaten")),
        )
        if len(a_s):
            chunks.append(a_s)
    else:
        env.em.set_state(st)
        info = snap_ram(env.read_ram())

    acts = np.concatenate(chunks, axis=0).astype(np.int8) if chunks else np.zeros((0, 9), dtype=np.int8)
    return acts, st, {
        "name": leg.name, "frames": int(len(acts)), "search_frames": int(res.frames),
        "elapsed_s": round(float(res.elapsed_s), 2),
        "total_frames_simulated": int(res.total_frames_simulated),
        "states_deduped": int(res.states_deduped), "milestone": leg.milestone, "end_ram": info,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Metroid (NES) Clean power-on solver")
    parser.add_argument("--force-from", type=str, default=None, help="Re-solve from this leg name onward")
    parser.add_argument("--stop-after", type=str, default=None, help="Stop after this leg name")
    parser.add_argument("--jobs", type=int, default=2, help="Worker process count")
    parser.add_argument("--finalize", action="store_true", help="Stitch cold power-on tape and run finalize_nes_m7")
    args = parser.parse_args()

    max_jobs = int(os.environ.get("RETRO_MAX_JOBS", "8"))
    jobs = max(1, min(args.jobs, max_jobs))
    SEG_DIR.mkdir(parents=True, exist_ok=True)

    boot_name = "00_boot"
    force = args.force_from == boot_name
    if not force and (SEG_DIR / f"{boot_name}.npz").is_file():
        boot_acts, st, boot_meta = load_checkpoint(SEG_DIR, boot_name)
        print(f"[CACHE] {boot_name}: {len(boot_acts)}f -> ({boot_meta['end_ram']['mx']},{boot_meta['end_ram']['my']}) hp={boot_meta['end_ram']['hp']}")
    else:
        boot_acts, st, info = build_boot_tape()
        boot_meta = {"name": boot_name, "frames": int(len(boot_acts)), "milestone": "Boot", "end_ram": info}
        save_checkpoint(SEG_DIR, boot_name, boot_acts, st, boot_meta)
        print(f"[SOLVE] {boot_name}: {len(boot_acts)}f -> ({info['mx']},{info['my']}) hp={info['hp']}")

    all_chunks: list[np.ndarray] = [boot_acts]
    splits: list[dict[str, Any]] = [
        {"name": "Boot", "segment": boot_name, "frame": int(len(boot_acts)), "duration_s": round(len(boot_acts) / 60.0, 2)}
    ]
    total_frames = len(boot_acts)
    env = make_nes_env(ROM_PATH)
    factory = make_metroid_factory()
    try:
        for leg in build_all_legs():
            if args.force_from == leg.name:
                force = True
            if not force and (SEG_DIR / f"{leg.name}.npz").is_file():
                acts, st, meta = load_checkpoint(SEG_DIR, leg.name)
                tag = "CACHE"
            else:
                acts, st, meta = run_leg(env, factory, leg, st, jobs=jobs)
                save_checkpoint(SEG_DIR, leg.name, acts, st, meta)
                tag = "SOLVE"
            total_frames += len(acts)
            er = meta["end_ram"]
            print(
                f"[{tag}] {leg.name:24s} +{len(acts):4d}f (tot {total_frames:6d}f) "
                f"pos=({er['mx']:2d},{er['my']:2d}) area=0x{er['area']:02X} "
                f"hp={er['hp']:3d} m={er['missiles']:3d}/{er['mcap']:3d} eq=0x{er['equip']:02X} t={er['tanks']}",
                flush=True,
            )
            all_chunks.append(acts)
            if leg.milestone:
                splits.append({
                    "name": leg.milestone, "segment": leg.name,
                    "frame": int(total_frames), "duration_s": round(total_frames / 60.0, 2),
                })
            if args.stop_after == leg.name:
                break
    finally:
        env.close()

    print(f"Done! Total frames so far: {total_frames} ({total_frames / 60.0988:.1f}s)")

    if args.finalize and args.stop_after is None:
        full_tape = np.concatenate(all_chunks, axis=0).astype(np.int8)

        def _is_ending(ram: bytes) -> bool:
            r = snap_ram(ram)
            return r["beaten"] > 0 and r["mode"] == 7 and r["engine"] == 1 and r["title"] >= 0x1D

        manifest = finalize_nes_m7(
            game_slug="metroid", game_id="Metroid-Nes", game_dir=GAME_DIR,
            actions=full_tape, ending_predicate=_is_ending, splits=splits,
            ending_summary_fn=snap_ram,
            extra_manifest={
                "segments_count": len(all_chunks),
                "route": "Any% (Morph Ball -> First Missiles -> Bombs -> E-Tank -> Kraid -> High Jump -> Ice Beam -> Ridley -> Tourian -> Mother Brain -> Escape)",
            },
            verify_dual_core=True, replay_jobs=jobs,
        )
        print(
            f"[M7 FINALIZED] frames={manifest['frames']} ({manifest['duration_s']}s) "
            f"tape_sha256={manifest['tape_sha256']} final_ram_sha256={manifest['final_ram_sha256']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
