"""Incremental full-game Clean solver for Kirby's Adventure (NES).

Saves per-stage/world checkpoints under ``nes/kirby_adventure/recordings/checkpoints/``
so progress is resumable, and supports cold power-on full-tape replay & MP4 export
with 0 state loads and 0 RAM writes.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYGLET_HEADLESS", "1")

import numpy as np
from PIL import Image

from kirby_adventure.paths import RECORDINGS_DIR
from kirby_adventure.ram import (
    ADDR_ABILITY,
    ADDR_DOOR_A,
    ADDR_DOOR_B,
    ADDR_GAME_SUBMODE,
    ADDR_HP,
    ADDR_KIRBY_ACTION,
    ADDR_LIVES,
    ADDR_ROOM_ID,
    ADDR_SCORE_LO,
    ROOM_GOAL_BONUS,
    kirby_x,
    kirby_y,
)
from kirby_adventure.solver import (
    BOSS_CHORDS,
    DOOR_CHORDS,
    FAST_RIGHT_CHORDS,
    RIGHT_CHORDS,
    TRAV_CHORDS,
    build_boot_tape,
    eval_traverse_room,
    make_kirby_env,
    make_kirby_factory,
    wait_transition_idle,
)
from retro_harness.search import beam_search, chord

CKPT_DIR = RECORDINGS_DIR / "checkpoints"


def save_ckpt(
    name: str, actions: np.ndarray, state_bytes: bytes, meta: dict[str, Any]
) -> None:
    """Save resumable search checkpoint (tape + emulator state + metadata)."""
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CKPT_DIR / f"{name}.npz", actions=actions.astype(np.int8))
    (CKPT_DIR / f"{name}.state").write_bytes(state_bytes)
    (CKPT_DIR / f"{name}.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )


def load_ckpt(name: str) -> tuple[np.ndarray, bytes, dict[str, Any]] | None:
    """Load a previously saved checkpoint if present."""
    npz = CKPT_DIR / f"{name}.npz"
    st = CKPT_DIR / f"{name}.state"
    js = CKPT_DIR / f"{name}.json"
    if not (npz.exists() and st.exists()):
        return None
    acts = np.load(npz)["actions"].astype(np.int8)
    meta = json.loads(js.read_text(encoding="utf-8")) if js.exists() else {}
    return acts, st.read_bytes(), meta


def step_frames(env: Any, btn: str, count: int) -> np.ndarray:
    """Step ``count`` frames of a single chord and return action rows."""
    a = chord(btn, system="nes")
    for _ in range(count):
        env.em.set_button_mask(a)
        env.em.step()
    return np.repeat(a[None, :], count, axis=0).astype(np.int8)


def snap_screen(env: Any, state_bytes: bytes, path: str) -> None:
    """Save an accurate rendered screenshot for ``state_bytes`` (stepping 1 dummy frame on a copy)."""
    env.em.set_state(state_bytes)
    env.step(chord("-", system="nes"))
    Image.fromarray(env.em.get_screen()).save(path)
    env.em.set_state(state_bytes)


def finish_bonus_jump(
    env: Any,
    start_state: bytes,
    hub_room: int,
) -> tuple[bool, np.ndarray, bytes]:
    """Complete Goal/Bonus Jump room (0x2A) and wait until back in ``hub_room`` settled."""
    env.em.set_state(start_state)
    parts: list[np.ndarray] = []
    # Wait for bonus room fade-in & Kirby to walk onto trampoline
    parts.append(step_frames(env, "-", 120))
    returned = False
    for k in range(36):
        parts.append(step_frames(env, "A", 4))
        parts.append(step_frames(env, "-", 26))
        env.data.update_ram()
        rk = env.get_ram()
        if int(rk[ADDR_ROOM_ID]) == hub_room:
            # Wait for hub door-unlock animation to complete
            parts.append(step_frames(env, "-", 210))
            returned = True
            break
    return returned, np.concatenate(parts, axis=0), env.em.get_state()


def solve_single_room(
    env: Any,
    factory: Any,
    start_state: bytes,
    *,
    visited: set[int],
    direction: str = "right",
    max_legs: int = 5,
    leg_steps: int = 42,
    width: int = 5,
    chunk: int = 14,
    jobs: int = 4,
    sweep_w: int = 140,
    prefer_high: float = 0.8,
    min_hp_raw: int = 7,
) -> tuple[bool, np.ndarray, bytes, int, int]:
    """Traverse one room via beam_search legs + multi-height door_sweep.

    Returns ``(entered_exit, actions, final_state, new_room, new_submode)``.
    """
    cur_state = start_state
    chunks: list[np.ndarray] = []

    env.em.set_state(cur_state)
    env.data.update_ram()
    rm0 = env.get_ram()
    cur_room = int(rm0[ADDR_ROOM_ID])
    cur_sub = int(rm0[ADDR_GAME_SUBMODE])
    start_door = (int(rm0[ADDR_DOOR_A]), int(rm0[ADDR_DOOR_B]))
    chords = FAST_RIGHT_CHORDS if direction == "right" else TRAV_CHORDS

    for leg in range(max_legs):
        env.em.set_state(cur_state)
        env.data.update_ram()
        rm = env.get_ram()
        cur_wx = kirby_x(rm)
        cur_wy = kirby_y(rm)
        cur_lives = int(rm[ADDR_LIVES])

        res = beam_search(
            cur_state,
            factory,
            eval_traverse_room,
            chords,
            system="nes",
            chunk=chunk,
            width=width,
            max_steps=leg_steps,
            max_per_bucket=1,
            jobs=jobs,
            user_ctx={
                "start_room": cur_room,
                "start_submode": cur_sub,
                "start_door": start_door,
                "forbidden_rooms": tuple(visited),
                "start_lives": cur_lives,
                "min_hp_raw": min_hp_raw,
                "direction": direction,
                "stop_on_room_change": True,
                "stop_on_submode_change": True,
                "prefer_high": prefer_high,
            },
            log_every=25,
        )
        if res.final_state is None:
            print(f"  [room 0x{cur_room:02X}] leg={leg} dead!", flush=True)
            break

        env.em.set_state(res.final_state)
        env.data.update_ram()
        rm_end = env.get_ram()
        end_room = int(rm_end[ADDR_ROOM_ID])
        end_sub = int(rm_end[ADDR_GAME_SUBMODE])
        end_wx = kirby_x(rm_end)
        end_wy = kirby_y(rm_end)
        print(
            f"  [room 0x{cur_room:02X}] leg={leg} ({direction}) found={res.found} "
            f"f={res.frames} pos=({cur_wx},{cur_wy})->({end_wx},{end_wy}) "
            f"hp={rm_end[ADDR_HP]} room=0x{end_room:02X} sub=0x{end_sub:02X} dt={res.elapsed_s:.1f}s",
            flush=True,
        )
        chunks.append(res.actions)
        cur_state = res.final_state

        if res.found:
            return True, np.concatenate(chunks, axis=0), cur_state, end_room, end_sub

        made_prog = (
            (direction == "right" and end_wx > cur_wx + 40)
            or (direction == "left" and end_wx < cur_wx - 40)
            or (direction == "up" and end_wy < cur_wy - 40)
            or (direction == "down" and end_wy > cur_wy + 40)
        )
        if not made_prog:
            break

    # Multi-height door sweep near the end position!
    env.em.set_state(cur_state)
    env.data.update_ram()
    rm_d = env.get_ram()
    end_wx = kirby_x(rm_d)
    dres = beam_search(
        cur_state,
        factory,
        eval_traverse_room,
        DOOR_CHORDS,
        system="nes",
        chunk=10,
        width=10,
        max_steps=40,
        max_per_bucket=2,
        jobs=jobs,
        user_ctx={
            "start_room": cur_room,
            "start_submode": cur_sub,
            "start_door": start_door,
            "forbidden_rooms": tuple(visited),
            "start_lives": int(rm_d[ADDR_LIVES]),
            "min_hp_raw": min_hp_raw,
            "direction": "door_sweep",
            "target_x": end_wx,
            "sweep_w": sweep_w,
            "stop_on_room_change": True,
            "stop_on_submode_change": True,
        },
        log_every=20,
    )
    if dres.final_state is not None:
        env.em.set_state(dres.final_state)
        env.data.update_ram()
        rm_f = env.get_ram()
        print(
            f"  [room 0x{cur_room:02X}] door_sweep found={dres.found} f={dres.frames} "
            f"wx={kirby_x(rm_f)} wy={kirby_y(rm_f)} room=0x{rm_f[ADDR_ROOM_ID]:02X} "
            f"sub=0x{rm_f[ADDR_GAME_SUBMODE]:02X} door=({rm_f[ADDR_DOOR_A]:02X},{rm_f[ADDR_DOOR_B]:02X}) "
            f"dt={dres.elapsed_s:.1f}s",
            flush=True,
        )
        if dres.found:
            chunks.append(dres.actions)
            return (
                True,
                np.concatenate(chunks, axis=0),
                dres.final_state,
                int(rm_f[ADDR_ROOM_ID]),
                int(rm_f[ADDR_GAME_SUBMODE]),
            )

    all_acts = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 9), dtype=np.int8)
    env.em.set_state(cur_state)
    env.data.update_ram()
    rm_x = env.get_ram()
    return False, all_acts, cur_state, int(rm_x[ADDR_ROOM_ID]), int(rm_x[ADDR_GAME_SUBMODE])


def enter_hub_door(
    env: Any,
    factory: Any,
    hub_state: bytes,
    *,
    hub_room: int,
    forbidden_rooms: set[int],
    direction: str = "right",
    target_x: int | None = None,
    target_y: int | None = None,
    max_steps: int = 55,
    width: int = 10,
    chunk: int = 8,
    jobs: int = 4,
) -> tuple[bool, np.ndarray, bytes, int]:
    """Navigate inside a World Hub and enter a stage/boss door (not in ``forbidden_rooms``)."""
    env.em.set_state(hub_state)
    env.data.update_ram()
    rm = env.get_ram()
    start_door = (int(rm[ADDR_DOOR_A]), int(rm[ADDR_DOOR_B]))
    ctx: dict[str, Any] = {
        "start_room": hub_room,
        "start_door": start_door,
        "forbidden_rooms": tuple(forbidden_rooms),
        "start_lives": int(rm[ADDR_LIVES]),
        "direction": direction,
        "stop_on_room_change": True,
        "prefer_high": 0.1,
    }
    if target_x is not None:
        ctx["target_x"] = target_x
    if target_y is not None:
        ctx["target_y"] = target_y
    res = beam_search(
        hub_state,
        factory,
        eval_traverse_room,
        DOOR_CHORDS,
        system="nes",
        chunk=chunk,
        width=width,
        max_steps=max_steps,
        max_per_bucket=2,
        jobs=jobs,
        user_ctx=ctx,
        log_every=15,
    )
    if not res.found or res.final_state is None:
        return False, res.actions, hub_state, hub_room
    env.em.set_state(res.final_state)
    env.data.update_ram()
    new_room = int(env.get_ram()[ADDR_ROOM_ID])
    idle_acts, settled = wait_transition_idle(env, res.final_state, max_frames=150)
    return True, np.concatenate([res.actions, idle_acts], axis=0), settled, new_room


def solve_regular_stage(
    env: Any,
    factory: Any,
    start_state: bytes,
    *,
    stage_name: str,
    hub_room: int,
    room_dirs: dict[int, str] | None = None,
    max_rooms: int = 8,
    jobs: int = 4,
) -> tuple[bool, np.ndarray, bytes, set[int]]:
    """Solve all rooms of a regular stage until Goal/Bonus room (0x2A) -> back to ``hub_room``."""
    cur_state = start_state
    parts: list[np.ndarray] = []
    visited: set[int] = {hub_room}
    room_dirs = room_dirs or {}

    for r_idx in range(max_rooms):
        env.em.set_state(cur_state)
        env.data.update_ram()
        rm = env.get_ram()
        cur_room = int(rm[ADDR_ROOM_ID])
        cur_sub = int(rm[ADDR_GAME_SUBMODE])
        print(
            f"=== [{stage_name}] Room {r_idx}: id=0x{cur_room:02X} sub=0x{cur_sub:02X} "
            f"pos=({kirby_x(rm)},{kirby_y(rm)}) hp={rm[ADDR_HP]} lives={rm[ADDR_LIVES]} ===",
            flush=True,
        )
        if cur_room == ROOM_GOAL_BONUS:
            ok_b, b_acts, cur_state = finish_bonus_jump(env, cur_state, hub_room)
            parts.append(b_acts)
            return ok_b, np.concatenate(parts, axis=0), cur_state, visited

        # Try primary direction (hinted or right), with auto-fallback to up/down/left if stuck!
        primary_dir = room_dirs.get(cur_room, "right")
        try_dirs = [primary_dir] + [d for d in ("up", "down", "left") if d != primary_dir]
        entered = False
        new_room = cur_room
        for d_idx, d_try in enumerate(try_dirs):
            ok, r_acts, nxt_state, nxt_room, nxt_sub = solve_single_room(
                env,
                factory,
                cur_state,
                visited=visited,
                direction=d_try,
                max_legs=5 if d_idx == 0 else 3,
                jobs=jobs,
            )
            if ok:
                parts.append(r_acts)
                cur_state = nxt_state
                new_room = nxt_room
                entered = True
                break
            if d_idx == 0:
                # Save screenshot of stuck room for inspection
                snap_screen(env, nxt_state, f"/tmp/kb_{stage_name}_stuck_0x{cur_room:02X}.png")
        if not entered:
            print(f"!!! [{stage_name}] STUCK in room 0x{cur_room:02X}!", flush=True)
            return False, np.concatenate(parts, axis=0) if parts else np.zeros((0, 9), dtype=np.int8), cur_state, visited

        visited.add(cur_room)
        if new_room == ROOM_GOAL_BONUS:
            print(f"  [{stage_name}] REACHED GOAL ROOM 0x2A!", flush=True)
            ok_b, b_acts, cur_state = finish_bonus_jump(env, cur_state, hub_room)
            parts.append(b_acts)
            return ok_b, np.concatenate(parts, axis=0), cur_state, visited

        idle_acts, cur_state = wait_transition_idle(env, cur_state, max_frames=140)
        parts.append(idle_acts)

    return False, np.concatenate(parts, axis=0), cur_state, visited


def run_world1() -> None:
    """Solve World 1 (Vegetable Valley: 1-1, 1-2, 1-3, 1-4, Whispy Woods -> World 2)."""
    factory = make_kirby_factory()
    ck = load_ckpt("w1_s1")
    boot_data = None
    if ck is None:
        t0 = time.monotonic()
        boot_data = build_boot_tape()
        print(f"Boot done in {time.monotonic() - t0:.1f}s: {boot_data[2]}", flush=True)

    env = make_kirby_env()
    env.reset()

    try:
        # Load or create w1_s1 checkpoint
        if ck is not None:
            full_tape, state, meta = ck
            print(f"Loaded checkpoint w1_s1: {meta}", flush=True)
        else:
            assert boot_data is not None
            boot_acts, state, _info = boot_data
            ok, enter_acts, s11_state, r11 = enter_hub_door(
                env, factory, state, hub_room=0x00, forbidden_rooms=set(), direction="left", max_steps=20, chunk=6
            )
            assert ok, "Failed to enter 1-1"
            ok_s, s11_acts, state, vis11 = solve_regular_stage(
                env, factory, s11_state, stage_name="1-1", hub_room=0x00
            )
            assert ok_s, "Failed to clear 1-1"
            full_tape = np.concatenate([boot_acts, enter_acts, s11_acts], axis=0)
            env.em.set_state(state)
            env.data.update_ram()
            rm = env.get_ram()
            save_ckpt(
                "w1_s1",
                full_tape,
                state,
                {
                    "stage": "1-1",
                    "entry_room": r11,
                    "frames": int(len(full_tape)),
                    "hub_pos": [kirby_x(rm), kirby_y(rm)],
                    "lives": int(rm[ADDR_LIVES]),
                },
            )
            snap_screen(env, state, "/tmp/kb_w1_after_s1.png")
            print(f"SAVED w1_s1 ({len(full_tape)}f) hub_pos=({kirby_x(rm)},{kirby_y(rm)})", flush=True)

        # Now inspect Hub after 1-1 and try clearing 1-2, 1-3, 1-4!
        cleared_entries = {0x2B}
        for stg_num, ck_name, hub_dir in [
            ("1-2", "w1_s2", "right"),
            ("1-3", "w1_s3", "right"),
            ("1-4", "w1_s4", "right"),
        ]:
            ck_next = load_ckpt(ck_name)
            if ck_next is not None:
                full_tape, state, meta = ck_next
                if "entry_room" in meta:
                    cleared_entries.add(int(meta["entry_room"]))
                print(f"Loaded checkpoint {ck_name}: {meta}", flush=True)
                continue

            env.em.set_state(state)
            env.data.update_ram()
            rm = env.get_ram()
            print(
                f"\n>>> Hub before {stg_num}: room=0x{rm[ADDR_ROOM_ID]:02X} "
                f"pos=({kirby_x(rm)},{kirby_y(rm)}) lives={rm[ADDR_LIVES]} "
                f"forbidden={[hex(x) for x in cleared_entries]}",
                flush=True,
            )
            snap_screen(env, state, f"/tmp/kb_hub_before_{stg_num}.png")
            ok, enter_acts, stg_state, entry_r = enter_hub_door(
                env,
                factory,
                state,
                hub_room=0x00,
                forbidden_rooms=cleared_entries,
                direction=hub_dir,
                max_steps=65,
                width=10,
                chunk=10,
            )
            print(f"Hub->{stg_num}: ok={ok} entry_room=0x{entry_r:02X}", flush=True)
            if not ok:
                break
            snap_screen(env, stg_state, f"/tmp/kb_enter_{stg_num}_0x{entry_r:02X}.png")
            ok_s, stg_acts, state, vis = solve_regular_stage(
                env, factory, stg_state, stage_name=stg_num, hub_room=0x00
            )
            if not ok_s:
                print(f"Stopped during {stg_num} (entry_room=0x{entry_r:02X})", flush=True)
                break
            full_tape = np.concatenate([full_tape, enter_acts, stg_acts], axis=0)
            cleared_entries.add(entry_r)
            env.em.set_state(state)
            env.data.update_ram()
            rm = env.get_ram()
            save_ckpt(
                ck_name,
                full_tape,
                state,
                {
                    "stage": stg_num,
                    "entry_room": entry_r,
                    "frames": int(len(full_tape)),
                    "hub_pos": [kirby_x(rm), kirby_y(rm)],
                    "lives": int(rm[ADDR_LIVES]),
                },
            )
            snap_screen(env, state, f"/tmp/kb_w1_after_{stg_num}.png")
            print(f"SAVED {ck_name} ({len(full_tape)}f) hub_pos=({kirby_x(rm)},{kirby_y(rm)})", flush=True)
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--world1", action="store_true")
    args = parser.parse_args()
    if args.world1:
        run_world1()


if __name__ == "__main__":
    main()
