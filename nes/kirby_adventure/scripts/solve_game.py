"""Incremental full-game Clean solver for Kirby's Adventure (NES).

Saves per-stage and per-world checkpoints under
``nes/kirby_adventure/recordings/checkpoints/`` (``w{W}_s{S}``, ``w{W}_boss``)
so progress is always resumable, using ``fceumm_fast_libretro.so`` (bit-exact
with ``stable-retro`` from cold power-on, 0 state loads, 0 RAM writes).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYGLET_HEADLESS", "1")

import numpy as np
from PIL import Image

from kirby_adventure.paths import GAME, GAME_DIR, RECORDINGS_DIR
from kirby_adventure.ram import (
    ADDR_ABILITY,
    ADDR_BOSS_BAR_MAX,
    ADDR_BOSS_HP,
    ADDR_DOOR_A,
    ADDR_DOOR_B,
    ADDR_DOOR_FADE,
    ADDR_ENTITY_HP_BASE,
    ADDR_GAME_SUBMODE,
    ADDR_HP,
    ADDR_KIRBY_ACTION,
    ADDR_KIRBY_X_HI,
    ADDR_KIRBY_X_LO,
    ADDR_KIRBY_Y_HI,
    ADDR_KIRBY_Y_LO,
    ADDR_LIVES,
    ADDR_MOUTH_FULL,
    ADDR_ROOM_ID,
    ADDR_SCORE_LO,
    ADDR_WARP_STAR,
    ROOM_GOAL_BONUS,
    is_ending_complete,
    kirby_x,
    kirby_y,
    room_id,
)
from retro_harness.nes_campaign import finalize_nes_m7
from kirby_adventure.solver import (
    BOMB_SWEEP_CHORDS,
    BOSS_CHORDS,
    DOOR_CHORDS,
    FAST_RIGHT_CHORDS,
    NIGHTMARE_ORB_CHORDS,
    NIGHTMARE_WIZARD_CHORDS,
    RIGHT_CHORDS,
    TRAV_CHORDS,
    build_boot_tape,
    eval_boss,
    eval_traverse_room,
    make_kirby_factory,
    make_kirby_fast_env,
    solve_nightmare_wizard,
)
from retro_harness.search import beam_search, chord

CKPT_DIR = RECORDINGS_DIR / "checkpoints"
HUB_ROOMS: set[int] = {0, 1, 2, 3, 4, 5, 6, 7}

# Declarative 7-world structure for Kirby's Adventure (NES)
WORLDS: dict[int, dict[str, Any]] = {
    1: {"name": "Vegetable Valley", "hub": 0x00, "stages": 4, "boss": "Whispy Woods", "boss_dirs": ("down", "right")},
    2: {"name": "Ice Cream Island", "hub": 0x01, "stages": 5, "boss": "Paint Roller", "boss_dirs": ("right", "up", "down")},
    3: {"name": "Butter Building", "hub": 0x02, "stages": 6, "boss": "Mr. Shine & Mr. Bright", "boss_dirs": ("right", "up", "down")},
    4: {"name": "Grape Garden", "hub": 0x03, "stages": 6, "boss": "Kracko", "boss_dirs": ("up", "right", "down")},
    5: {"name": "Yogurt Yard", "hub": 0x04, "stages": 6, "boss": "Heavy Mole", "boss_dirs": ("right", "down", "up")},
    6: {"name": "Orange Ocean", "hub": 0x05, "stages": 6, "boss": "Meta Knight", "boss_dirs": ("down", "right", "up")},
    7: {"name": "Rainbow Resort", "hub": 0x06, "stages": 6, "boss": "King Dedede & Nightmare", "boss_dirs": ("right", "up", "down")},
}

# Optional per-room direction overrides if a specific room prefers a non-right start
ROOM_DIR_HINTS: dict[int, str] = {
    0x57: "up",
    0x5E: "up",
    0xB2: "right_low",
    0xC4: "up",
    0xCC: "up",
    0xCE: "up",
    0xCF: "up",
    0xD5: "up",
    0xD6: "up",
    0xD7: "left",
    0xF2: "up",
    0xF4: "down",
    0x101: "down",
    0x10B: "up",
    0x122: "down",
    0x125: "up",
}

# Optional per-room waypoint sequences for intricate underwater / Bomb-Block puzzle rooms
# Each entry is a list of (direction, target_x, target_y, break_bomb) steps run before normal room solve
ROOM_WAYPOINTS: dict[int, list[tuple[str, int | None, int | None, bool]]] = {
    0x57: [
        ("pos", 260, 60, False),
        ("pos", 330, 182, False),
        ("pos", 482, 360, False),
        ("pos", 176, 380, True),
        ("pos", 654, 486, False),
        ("pos", 713, 215, False),
        ("pos", 561, 220, True),
    ],
    0x5E: [
        ("down", None, None, False),
        ("pos", 34, 297, True),
        ("pos", 195, 250, False),
    ],
    0x6E: [
        ("pos", 169, 105, "tile"),
    ],
    0xA1: [
        ("pos", 22, 505, False),
        ("pos", 80, 535, False),
        ("pos", 185, 535, False),
        ("pos", 225, 460, False),
        ("pos", 225, 374, False),
        ("pos", 22, 352, False),
        ("pos", 230, 294, False),
        ("pos", 172, 226, False),
        ("pos", 40, 165, False),
        ("pos", 40, 80, False),
        ("pos", 136, 100, False),
    ],
    0x10B: [
        ("pos", 210, 64, True),
        ("down", None, None, False),
        ("pos", 76, 233, False),
        ("pos", 136, 265, False),
        ("pos", 82, 265, False),
        ("pos", 82, 336, False),
        ("pos", 272, 310, False),
        ("pos", 272, 260, False),
        ("pos", 350, 240, False),
        ("pos", 304, 225, True),
        ("pos", 250, 175, False),
    ],
}
# Known optional secret / Big-Switch dead-end rooms to skip directly
KNOWN_DEAD_ENDS: set[int] = {
    0x59,
    0xA2,
    0xC3,
    0xF5,
    0x135,
}


def _row_mask(row: np.ndarray) -> int:
    return int(((row != 0) << np.arange(len(row))).sum())


def _tape_masks(tape: np.ndarray) -> np.ndarray:
    return ((tape != 0) << np.arange(tape.shape[1])).sum(1).astype(np.uint16)


def save_ckpt(
    name: str, actions: np.ndarray, state_bytes: bytes, meta: dict[str, Any]
) -> None:
    """Save resumable search checkpoint (tape + emulator state + metadata)."""
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    arr = np.ascontiguousarray(actions, dtype=np.int8)
    np.savez_compressed(CKPT_DIR / f"{name}.npz", actions=arr)
    (CKPT_DIR / f"{name}.state").write_bytes(state_bytes)
    meta = dict(meta)
    meta["tape_sha256"] = hashlib.sha256(arr.tobytes()).hexdigest()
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


def replay_tape_to_state(env: Any, tape: np.ndarray) -> bytes:
    """Replay ``tape`` from cold power-on on ``env`` and return exact state."""
    env.reset()
    if len(tape) > 0:
        env.em.run_masks(_tape_masks(tape), len(tape))
    return env.em.get_state()


def step_frames(env: Any, btn: str, count: int) -> np.ndarray:
    """Step ``count`` frames of a single chord on fast env and return action rows."""
    a = chord(btn, system="nes")
    if count <= 0:
        return np.zeros((0, 9), dtype=np.int8)
    mask = _row_mask(a)
    env.em.run_masks(np.full(count, mask, dtype=np.uint16), count)
    return np.repeat(a[None, :], count, axis=0).astype(np.int8)


def snap_screen(env: Any, state_bytes: bytes, path: str) -> None:
    """No-op unless KIRBY_DEBUG_SNAPS=1 is set (avoids cluttering /tmp)."""
    if os.environ.get("KIRBY_DEBUG_SNAPS") != "1":
        return
    env.em.set_state(state_bytes)
    env.em.set_capture(video=True, audio=False)
    env._render = True
    env.em.step_mask(0)
    Image.fromarray(env.render()).save(path)
    env._render = False
    env.em.set_capture(video=False, audio=False)
    env.em.set_state(state_bytes)


def wait_settle(
    env: Any,
    cur_state: bytes,
    *,
    start_room: int | None = None,
    max_frames: int = 380,
) -> tuple[np.ndarray, bytes]:
    """Wait out door fade-in OR multi-room Warp Star ride until Kirby is settled."""
    env.em.set_state(cur_state)
    idle = chord("-", system="nes")
    rows = 0
    was_warp = int(env.get_ram()[ADDR_WARP_STAR]) == 4
    room_changed = False
    post_warp_frames = 0

    for i in range(max_frames):
        env.em.step_mask(0)
        rows += 1
        rm = env.get_ram()
        cur_room = room_id(rm)
        ws = int(rm[ADDR_WARP_STAR])
        act = int(rm[ADDR_KIRBY_ACTION])
        if start_room is not None and cur_room != start_room:
            room_changed = True
        if ws == 4:
            was_warp = True
            post_warp_frames = 0
            continue
        if was_warp:
            post_warp_frames += 1
            if post_warp_frames >= 65 and act == 0 and (start_room is None or room_changed):
                break
        else:
            df = int(rm[ADDR_DOOR_FADE])
            if (i >= 120 and act == 0 and df != 0x03) or (i >= 190 and act == 0):
                break

    acts = np.repeat(idle[None, :], rows, axis=0).astype(np.int8)
    return acts, env.em.get_state()


def finish_bonus_jump(
    env: Any,
    start_state: bytes,
    hub_room: int,
) -> tuple[bool, np.ndarray, bytes]:
    """Complete Goal/Bonus Jump room (0x2A) and wait until back in ``hub_room`` settled."""
    env.em.set_state(start_state)
    parts: list[np.ndarray] = []
    parts.append(step_frames(env, "-", 120))
    returned = False
    for _ in range(45):
        parts.append(step_frames(env, "A", 4))
        parts.append(step_frames(env, "-", 26))
        rk = env.get_ram()
        if room_id(rk) == hub_room:
            parts.append(step_frames(env, "-", 220))
            returned = True
            break
    return returned, np.concatenate(parts, axis=0), env.em.get_state()


def wait_boss_hp_fill(env: Any, cur_state: bytes, max_wait: int = 200) -> tuple[np.ndarray, bytes]:
    """Wait while a Boss/Ambush intro plays and HP bar fills until Kirby is controllable."""
    env.em.set_state(cur_state)
    parts: list[np.ndarray] = []
    prev_hp = int(env.get_ram()[ADDR_BOSS_HP])
    stable = 0
    for i in range(max_wait):
        rm = env.get_ram()
        cur_hp = int(rm[ADDR_BOSS_HP])
        if cur_hp > prev_hp:
            prev_hp = cur_hp
            stable = 0
        else:
            stable += 1
        # Check controllability every 10 frames once HP bar is filled/stable
        if stable >= 20 and cur_hp > 0 and i % 10 == 0:
            st_t = env.em.get_state()
            x0, y0 = kirby_x(rm), kirby_y(rm)
            env.em.run_masks(np.full(10, 128, dtype=np.uint16), 10)  # R
            rm_r = env.get_ram()
            moved = (kirby_x(rm_r) != x0) or (kirby_y(rm_r) != y0)
            if not moved:
                env.em.set_state(st_t)
                env.em.run_masks(np.full(10, 64, dtype=np.uint16), 10)  # L
                rm_l = env.get_ram()
                moved = (kirby_x(rm_l) != x0) or (kirby_y(rm_l) != y0)
            env.em.set_state(st_t)
            if moved:
                break
        parts.append(step_frames(env, "-", 1))
    return (
        np.concatenate(parts, axis=0) if parts else np.zeros((0, 9), dtype=np.int8),
        env.em.get_state(),
    )


def solve_boss_fight(
    env: Any,
    factory: Any,
    start_state: bytes,
    *,
    label: str = "boss",
    max_hits: int = 35,
    leg_steps: int = 125,
    width: int = 22,
    chunk: int = 12,
    jobs: int = 2,
    min_hp_raw: int = 7,
    chords: tuple[str, ...] = BOSS_CHORDS,
) -> tuple[bool, np.ndarray, bytes]:
    """Defeat ANY mid-boss, Meta-Knight ambush, or world boss hit-by-hit."""
    fill_acts, cur_state = wait_boss_hp_fill(env, start_state, max_wait=200)
    parts: list[np.ndarray] = [fill_acts] if len(fill_acts) > 0 else []

    env.em.set_state(cur_state)
    rm_init = env.get_ram().copy()
    # Track multi-boss entity HP slots ONLY when 2+ bosses spawn simultaneously (e.g. Double Poppy Bros Sr.)
    raw_boss_slots: list[int] = [
        ADDR_ENTITY_HP_BASE + i
        for i in range(1, 16)
        if 20 <= int(rm_init[ADDR_ENTITY_HP_BASE + i]) <= 90
    ]
    boss_slots: list[int] = raw_boss_slots if len(raw_boss_slots) >= 2 else []
    boss_hp_addr = ADDR_BOSS_HP

    for hit in range(max_hits):
        env.em.set_state(cur_state)
        rm = env.get_ram().copy()
        cur_room = room_id(rm)
        cur_boss_hp = int(rm[boss_hp_addr])
        cur_lives = int(rm[ADDR_LIVES])
        cur_hp = int(rm[ADDR_HP])
        mhp_zero = max(min_hp_raw, cur_hp)
        mhp_keep = max(min_hp_raw, cur_hp - 8) if cur_hp > 15 else min_hp_raw
        if cur_room == 0x10:
            configs = (
                {"ty": None, "hpw": 45.0, "w": min(width, 16), "steps": min(leg_steps, 100), "mhp": mhp_zero, "chase": 0.0},
                {"ty": None, "hpw": 30.0, "w": 16, "steps": min(leg_steps, 120), "mhp": mhp_keep, "chase": 0.0},
                {"ty": 100, "hpw": 25.0, "w": 16, "steps": min(leg_steps, 120), "mhp": mhp_keep, "chase": 0.0},
                {"ty": None, "hpw": 15.0, "w": 16, "steps": min(leg_steps, 140), "mhp": min_hp_raw, "chase": 0.0},
                {"ty": None, "hpw": 5.0, "w": 16, "steps": min(leg_steps, 160), "mhp": 1, "chase": 0.0},
            )
        else:
            configs = (
                {"ty": None, "hpw": 65.0, "w": min(width, 18), "steps": leg_steps, "mhp": mhp_zero, "chase": 0.45},
                {"ty": 80, "hpw": 45.0, "w": 16, "steps": leg_steps + 25, "mhp": mhp_zero, "chase": 0.25},
                {"ty": 148, "hpw": 45.0, "w": 16, "steps": leg_steps + 25, "mhp": mhp_zero, "chase": 0.15},
                {"ty": None, "hpw": 35.0, "w": 16, "steps": leg_steps + 25, "mhp": mhp_keep, "chase": 0.35},
                {"ty": 80, "hpw": 20.0, "w": 16, "steps": leg_steps + 35, "mhp": min_hp_raw, "chase": 0.25},
                {"ty": 148, "hpw": 15.0, "w": 16, "steps": leg_steps + 35, "mhp": min_hp_raw, "chase": 0.15},
                {"ty": 40, "hpw": 5.0, "w": 16, "steps": leg_steps + 55, "mhp": 1, "chase": 0.0},
                {"ty": None, "hpw": 5.0, "w": 18, "steps": leg_steps + 90, "mhp": 1, "chase": 0.0},
            )
        if cur_boss_hp == 0 or cur_boss_hp == 0xFF:
            boss_slots = [s for s in boss_slots if s != boss_hp_addr and 5 <= int(rm[s]) <= 90]
            next_slot = boss_slots[0] if boss_slots else None
            if next_slot is not None:
                boss_hp_addr = next_slot
                cur_boss_hp = int(rm[boss_hp_addr])
                print(
                    f"  [{label}] Switching to surviving boss slot 0x{boss_hp_addr:04X} (hp={cur_boss_hp})",
                    flush=True,
                )
            else:
                parts.append(step_frames(env, "-", 120))
                return True, np.concatenate(parts, axis=0), env.em.get_state()

        got_hit = False
        boss_dedup = (
            ADDR_KIRBY_X_LO,
            ADDR_KIRBY_X_HI,
            ADDR_KIRBY_Y_LO,
            ADDR_KIRBY_Y_HI,
            ADDR_KIRBY_ACTION,
            ADDR_HP,
            boss_hp_addr,
            ADDR_MOUTH_FULL,
            ADDR_ABILITY,
        )
        for cfg in configs:
            rb = beam_search(
                cur_state,
                factory,
                eval_boss,
                chords,
                system="nes",
                chunk=chunk,
                width=cfg["w"],
                max_steps=cfg["steps"],
                max_per_bucket=1,
                jobs=jobs,
                user_ctx={
                    "start_room": cur_room,
                    "start_lives": cur_lives,
                    "start_boss_hp": cur_boss_hp,
                    "boss_hp_addr": boss_hp_addr,
                    "min_hp_raw": cfg["mhp"],
                    "stop_on_any_dmg": True,
                    "target_y": cfg["ty"],
                    "hp_weight": cfg["hpw"],
                    "chase_weight": cfg["chase"] if cur_room == 0x0C else 0.0,
                },
                dedup_addrs=boss_dedup,
                dedup_scope="layer",
                max_wall_s=25.0,
                log_every=0,
            )
            if rb.found and rb.final_state is not None:
                env.em.set_state(rb.final_state)
                rme = env.get_ram().copy()
                end_bhp = int(rme[boss_hp_addr])
                # Guard against suicidal point-blank hits at 1 HP where Kirby dies on frame 1 of next hit!
                if (
                    room_id(rme) == cur_room
                    and end_bhp > 0
                    and end_bhp != 0xFF
                    and int(rme[ADDR_HP]) <= 7
                ):
                    surv_hit = False
                    for chk_mask in (16, 80, 144, 0, 1):
                        env.em.set_state(rb.final_state)
                        env.em.run_masks(np.full(48, chk_mask, dtype=np.uint16), 48)
                        rm_chk = env.get_ram()
                        if (
                            0 < int(rm_chk[ADDR_HP]) < 0xF0
                            and int(rm_chk[ADDR_LIVES]) >= cur_lives
                        ):
                            surv_hit = True
                            break
                    env.em.set_state(rb.final_state)
                    if not surv_hit:
                        print(
                            f"  [{label}] Rejecting suicidal hit={hit} (ty={cfg['ty']}) at 1 HP!",
                            flush=True,
                        )
                        continue
                print(
                    f"  [{label}] hit={hit} (ty={cfg['ty']}) f={rb.frames} "
                    f"boss_hp={cur_boss_hp}->{end_bhp} hp={rme[ADDR_HP]} "
                    f"ab={rme[ADDR_ABILITY]} pos=({kirby_x(rme)},{kirby_y(rme)}) dt={rb.elapsed_s:.2f}s",
                    flush=True,
                )
                parts.append(rb.actions)
                cur_state = rb.final_state
                got_hit = True
                if room_id(rme) != cur_room:
                    parts.append(step_frames(env, "-", 90))
                    return True, np.concatenate(parts, axis=0), env.em.get_state()
                if end_bhp == 0 or end_bhp == 0xFF:
                    # In 7-2's mid-boss gauntlet, inhale & swallow Bonkers (0x7C) for Hammer (ab=21) before Fire Lion (0x7E)!
                    if cur_room == 0x7C and int(rme[ADDR_ABILITY]) == 0xFF:
                        r_ab = beam_search(
                            cur_state,
                            factory,
                            eval_boss,
                            BOSS_CHORDS,
                            system="nes",
                            chunk=8,
                            width=14,
                            max_steps=32,
                            max_per_bucket=1,
                            jobs=jobs,
                            user_ctx={
                                "start_room": cur_room,
                                "start_lives": cur_lives,
                                "start_boss_hp": 0,
                                "min_hp_raw": max(1, int(rme[ADDR_HP]) - 8),
                                "stop_on_ability": True,
                            },
                            dedup_scope="layer",
                            max_wall_s=12.0,
                            log_every=0,
                        )
                        if r_ab.found and r_ab.final_state is not None:
                            parts.append(r_ab.actions)
                            cur_state = r_ab.final_state
                            env.em.set_state(cur_state)
                            print(
                                f"  [{label}] Swallowed stunned mid-boss! ab={env.get_ram()[ADDR_ABILITY]} "
                                f"hp={env.get_ram()[ADDR_HP]} dt={r_ab.elapsed_s:.2f}s",
                                flush=True,
                            )
                    # Wait for death explosion or Phase-2 / Double Mid-Boss!
                    env.em.set_state(cur_state)
                    parts.append(step_frames(env, "-", 90))
                    cur_state = env.em.get_state()
                    rm_post = env.get_ram().copy()
                    post_bhp = int(rm_post[ADDR_BOSS_HP])
                    post_bbar = int(rm_post[ADDR_BOSS_BAR_MAX])
                    if (
                        room_id(rm_post) == cur_room
                        and post_bbar != 0xFF
                        and 0 < post_bhp < 0xFF
                    ):
                        boss_hp_addr = ADDR_BOSS_HP
                        print(
                            f"  [{label}] Phase 2 / second boss active! boss_hp={post_bhp} hp={rm_post[ADDR_HP]}",
                            flush=True,
                        )
                        break
                    boss_slots = [s for s in boss_slots if s != boss_hp_addr and 5 <= int(rm_post[s]) <= 90]
                    next_slot = boss_slots[0] if boss_slots else None
                    if room_id(rm_post) == cur_room and next_slot is not None:
                        boss_hp_addr = next_slot
                        print(
                            f"  [{label}] Second mid-boss alive at slot 0x{boss_hp_addr:04X} (hp={rm_post[boss_hp_addr]})!",
                            flush=True,
                        )
                        break
                    # Wait extra 150f for final mid-boss explosion & Goal Door spawn
                    parts.append(step_frames(env, "-", 150))
                    return True, np.concatenate(parts, axis=0), env.em.get_state()
                break

        if not got_hit:
            print(f"  [{label}] stalled at boss_hp={cur_boss_hp}!", flush=True)
            break

    all_acts = np.concatenate(parts, axis=0) if parts else np.zeros((0, 9), dtype=np.int8)
    return False, all_acts, cur_state


def solve_single_room(
    env: Any,
    factory: Any,
    start_state: bytes,
    *,
    visited: set[int],
    visited_zones: set[tuple[int, int, int]] | None = None,
    direction: str = "right",
    max_legs: int = 4,
    leg_steps: int = 90,
    width: int = 12,
    chunk: int = 14,
    jobs: int = 2,
    sweep_w: int = 340,
    prefer_high: float = 0.25,
    min_hp_raw: int = 7,
    allow_midboss: bool = True,
    bomb_depth: int = 3,
    uturn_depth: int = 1,
    forbidden_door_spots: tuple[tuple[int, int], ...] = (),
) -> tuple[bool, np.ndarray, bytes, int, int]:
    """Traverse one room via deduped beam_search legs + auto mid-boss + L-turns + door_sweep."""
    cur_state = start_state
    chunks: list[np.ndarray] = []

    env.em.set_state(cur_state)
    rm0 = env.get_ram().copy()
    cur_room = room_id(rm0)
    cur_sub = int(rm0[ADDR_GAME_SUBMODE])
    spawn_pos = (kirby_x(rm0), kirby_y(rm0))
    start_door = (int(rm0[ADDR_DOOR_A]), int(rm0[ADDR_DOOR_B]))
    chords = RIGHT_CHORDS if direction == "right" else TRAV_CHORDS
    room_dedup = (
        ADDR_KIRBY_X_LO,
        ADDR_KIRBY_X_HI,
        ADDR_KIRBY_Y_LO,
        ADDR_KIRBY_Y_HI,
        ADDR_KIRBY_ACTION,
        ADDR_HP,
    )
    midboss_done = False
    detours_without_prog = 0
    local_bad_spots: list[tuple[int, int]] = list(forbidden_door_spots)
    if cur_room == 0xA1:
        local_bad_spots.append((168, 56))  # Avoid 7-6 secret Moon door -> enter Goal Door at (128, 121)!

    for leg in range(max_legs):
        env.em.set_state(cur_state)
        rm = env.get_ram().copy()
        cur_wx = kirby_x(rm)
        cur_wy = kirby_y(rm)
        cur_lives = int(rm[ADDR_LIVES])

        if (
            allow_midboss
            and not midboss_done
            and int(rm[ADDR_BOSS_BAR_MAX]) != 0xFF
            and int(rm[ADDR_BOSS_HP]) > 0
        ):
            print(
                f"  [room 0x{cur_room:02X}] Mid-boss detected! boss_hp={rm[ADDR_BOSS_HP]}",
                flush=True,
            )
            ok_b, b_acts, cur_state = solve_boss_fight(
                env, factory, cur_state, label=f"midboss_0x{cur_room:02X}", jobs=jobs, min_hp_raw=min_hp_raw
            )
            chunks.append(b_acts)
            midboss_done = True
            spawn_pos = None  # Goal Door often spawns right at arena center (old spawn_pos)!
            visited_zones = None  # Let solve_regular_stage check REAL post-settle zone!
            env.em.set_state(cur_state)
            rm_after_mb = env.get_ram()
            start_door = (int(rm_after_mb[ADDR_DOOR_A]), int(rm_after_mb[ADDR_DOOR_B]))
            if not ok_b:
                print(f"  [room 0x{cur_room:02X}] Mid-boss failed!", flush=True)
                break
            continue

        ctx_leg = {
            "start_room": cur_room,
            "start_submode": cur_sub,
            "start_door": start_door,
            "start_door_fade": int(rm[ADDR_DOOR_FADE]),
            "spawn_pos": spawn_pos,
            "forbidden_door_spots": tuple(local_bad_spots),
            "forbidden_rooms": tuple(visited),
            "visited_zones": tuple(visited_zones or ()),
            "start_lives": cur_lives,
            "min_hp_raw": min_hp_raw,
            "direction": direction,
            "stop_on_room_change": True,
            "stop_on_warp_star": True,
            "stop_on_door_fade": True,
            "stop_on_boss": allow_midboss and not midboss_done,
            "stop_on_submode_change": False,
            "prefer_high": prefer_high,
        }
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
            user_ctx=ctx_leg,
            early_check_every=5,
            dedup_addrs=room_dedup,
            stall_steps=28,
            max_wall_s=25.0,
            log_every=0,
        )
        if res.final_state is None or (not res.found and res.frames <= chunk):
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
                user_ctx=ctx_leg,
                early_check_every=5,
                dedup_scope="layer",
                stall_steps=25,
                max_wall_s=20.0,
                log_every=0,
            )
        if res.final_state is None:
            env.em.set_state(cur_state)
            env.em.run_masks(np.zeros(chunk, dtype=np.uint16), chunk)
            rm_dbg = env.get_ram()
            print(
                f"  [room 0x{cur_room:02X}] leg={leg} dead! (after {chunk}f idle: "
                f"room=0x{room_id(rm_dbg):02X} df=0x{rm_dbg[ADDR_DOOR_FADE]:02X} "
                f"hp={rm_dbg[ADDR_HP]} lives={rm_dbg[ADDR_LIVES]} "
                f"pos=({kirby_x(rm_dbg)},{kirby_y(rm_dbg)}) ws={rm_dbg[ADDR_WARP_STAR]})",
                flush=True,
            )
            env.em.set_state(cur_state)
            break

        env.em.set_state(res.final_state)
        rm_end = env.get_ram().copy()
        end_room = room_id(rm_end)
        end_sub = int(rm_end[ADDR_GAME_SUBMODE])
        end_wx = kirby_x(rm_end)
        end_wy = kirby_y(rm_end)
        end_ws = int(rm_end[ADDR_WARP_STAR])
        end_bhp = int(rm_end[ADDR_BOSS_HP])
        end_bbar = int(rm_end[ADDR_BOSS_BAR_MAX])
        print(
            f"  [room 0x{cur_room:02X}] leg={leg} ({direction}) found={res.found} "
            f"f={res.frames} pos=({cur_wx},{cur_wy})->({end_wx},{end_wy}) "
            f"hp={rm_end[ADDR_HP]} room=0x{end_room:02X} ws={end_ws} bhp={end_bhp} dt={res.elapsed_s:.2f}s",
            flush=True,
        )
        rejected_down = False
        if not res.found:
            def _survives_14f(st_chk: bytes) -> bool:
                for chk_mask in (16, 80, 144, 0):  # U, L+U, R+U, idle
                    env.em.set_state(st_chk)
                    env.em.run_masks(np.full(14, chk_mask, dtype=np.uint16), 14)
                    rm_safe = env.get_ram()
                    if (
                        int(rm_safe[ADDR_HP]) > 0
                        and int(rm_safe[ADDR_HP]) < 0xF0
                        and int(rm_safe[ADDR_LIVES]) >= cur_lives
                    ):
                        return True
                return False

            if not _survives_14f(res.final_state):
                print(f"  [room 0x{cur_room:02X}] leg={leg} ({direction}) rejected pit-plunge state; retrying safe!", flush=True)
                ctx_safe = dict(ctx_leg)
                if direction in ("right", "left"):
                    ctx_safe["prefer_high"] = 2.0
                res_s = beam_search(
                    cur_state,
                    factory,
                    eval_traverse_room,
                    chords,
                    system="nes",
                    chunk=chunk,
                    width=width + 4,
                    max_steps=45 if direction in ("right", "left") else 30,
                    max_per_bucket=1,
                    jobs=jobs,
                    user_ctx=ctx_safe,
                    early_check_every=5,
                    dedup_scope="layer",
                    max_wall_s=15.0,
                    log_every=0,
                )
                if res_s.final_state is not None and _survives_14f(res_s.final_state):
                    res = res_s
                    env.em.set_state(res.final_state)
                    rm_end = env.get_ram().copy()
                    end_room = room_id(rm_end)
                    end_sub = int(rm_end[ADDR_GAME_SUBMODE])
                    end_wx = kirby_x(rm_end)
                    end_wy = kirby_y(rm_end)
                    end_ws = int(rm_end[ADDR_WARP_STAR])
                    end_bhp = int(rm_end[ADDR_BOSS_HP])
                    end_bbar = int(rm_end[ADDR_BOSS_BAR_MAX])
                    print(
                        f"  [room 0x{cur_room:02X}] leg={leg} ({direction}, short) found={res.found} "
                        f"f={res.frames} pos=({cur_wx},{cur_wy})->({end_wx},{end_wy}) "
                        f"hp={rm_end[ADDR_HP]} room=0x{end_room:02X} dt={res.elapsed_s:.2f}s",
                        flush=True,
                    )
                else:
                    # Keep cur_state safe and fall through to horizontal detour (left/right)!
                    rejected_down = True
                    env.em.set_state(cur_state)
                    rm_end = env.get_ram().copy()
                    end_wx, end_wy = cur_wx, cur_wy
                    print(
                        f"  [room 0x{cur_room:02X}] leg={leg} ({direction}) staying safe at ({cur_wx},{cur_wy}) for detour!",
                        flush=True,
                    )
        if not rejected_down:
            chunks.append(res.actions)
            cur_state = res.final_state

        if res.found:
            if (
                end_room == cur_room
                and end_ws != 4
                and int(rm_end[ADDR_DOOR_FADE]) != 0x03
                and end_bbar != 0xFF
                and end_bhp > 0
            ):
                ok_b, b_acts, cur_state = solve_boss_fight(
                    env, factory, cur_state, label=f"midboss_0x{cur_room:02X}", jobs=jobs, min_hp_raw=min_hp_raw
                )
                chunks.append(b_acts)
                midboss_done = True
                spawn_pos = None
                visited_zones = None
                if not ok_b:
                    break
                continue
            return True, np.concatenate(chunks, axis=0), cur_state, end_room, end_sub

        # If leg ended mid-door-fade (0x03), finish the 33f fade to check destination room!
        if not rejected_down and int(rm_end[ADDR_DOOR_FADE]) == 0x03:
            near_bad_end = any(abs(end_wx - sx) + abs(end_wy - sy) < 44 for sx, sy in local_bad_spots)
            if not near_bad_end:
                env.em.set_state(cur_state)
                _fade_a = step_frames(env, "-", 42)
                rm_fd = env.get_ram().copy()
                fd_room = room_id(rm_fd)
                fd_zone = (fd_room, kirby_x(rm_fd) // 48, kirby_y(rm_fd) // 48)
                env.em.set_state(cur_state)  # Keep cur_state at door spot (end_wx,end_wy) so exit_pos & wait_settle work!
                if fd_room != cur_room and fd_room not in visited and not (visited_zones and fd_zone in visited_zones):
                    return True, np.concatenate(chunks, axis=0), cur_state, fd_room, int(rm_fd[ADDR_GAME_SUBMODE])

        made_prog = (
            (direction == "right" and end_wx > cur_wx + 35)
            or (direction == "left" and end_wx < cur_wx - 35)
            or (direction == "up" and end_wy < cur_wy - 35)
            or (direction == "down" and end_wy > cur_wy + 35)
        )
        if made_prog:
            detours_without_prog = 0
        if not made_prog:
            # Block-breaker fallback (e.g. Star Block checkerboards / destructible walls):
            # Use BOMB_SWEEP_CHORDS + full-RAM dedup=True + tile_sum0 bonus so breaking
            # Star Blocks is rewarded and never pruned against unbroken states!
            tile_sum0 = int(np.frombuffer(rm_end, dtype=np.uint8, offset=0x1000).sum())
            ctx_bb = dict(ctx_leg)
            ctx_bb["tile_sum0"] = tile_sum0
            bb_res = beam_search(
                cur_state,
                factory,
                eval_traverse_room,
                BOMB_SWEEP_CHORDS,
                system="nes",
                chunk=12,
                width=18,
                max_steps=85,
                max_per_bucket=1,
                jobs=jobs,
                user_ctx=ctx_bb,
                early_check_every=5,
                dedup=True,
                dedup_scope="layer",
                stall_steps=35,
                max_wall_s=20.0,
                log_every=0,
            )
            if bb_res.final_state is not None:
                env.em.set_state(bb_res.final_state)
                rm_bb = env.get_ram().copy()
                bb_wx, bb_wy = kirby_x(rm_bb), kirby_y(rm_bb)
                bb_room = room_id(rm_bb)
                bb_sub = int(rm_bb[ADDR_GAME_SUBMODE])
                bb_delta = abs(int(np.frombuffer(rm_bb, dtype=np.uint8, offset=0x1000).sum()) - tile_sum0)
                print(
                    f"  [room 0x{cur_room:02X}] block_break ({direction}) found={bb_res.found} "
                    f"f={bb_res.frames} pos=({end_wx},{end_wy})->({bb_wx},{bb_wy}) "
                    f"tile_d={bb_delta} room=0x{bb_room:02X} dt={bb_res.elapsed_s:.2f}s",
                    flush=True,
                )
                bb_prog = (
                    (direction == "right" and bb_wx > end_wx + 24)
                    or (direction == "left" and bb_wx < end_wx - 24)
                    or (direction == "up" and bb_wy < end_wy - 24)
                    or (direction == "down" and bb_wy > end_wy + 24)
                )
                if bb_res.found:
                    chunks.append(bb_res.actions)
                    return True, np.concatenate(chunks, axis=0), bb_res.final_state, bb_room, bb_sub
                if bb_prog and _survives_14f(bb_res.final_state):
                    chunks.append(bb_res.actions)
                    cur_state = bb_res.final_state
                    continue

            # Serpentine / switchback detour for BOTH vertical towers (up/down -> left/right)
            # AND horizontal U-turn / ladder rooms (right/left -> down/up, e.g. 3-3 Room 0xD3)!
            # For vertical shafts (up/down), allow trying BOTH horizontal sides (cap=2, swapping order on 2nd);
            # for horizontal rooms, cap=1 so we never oscillate up/down at a right wall.
            detour_cap = (
                4
                if max_legs >= 12
                else (
                    1
                    if (direction in ("right", "left") or (spawn_pos is not None and abs(end_wx - spawn_pos[0]) >= 220))
                    else 2
                )
            )
            if leg < max_legs - 1 and detours_without_prog < detour_cap:
                if direction in ("up", "down"):
                    detour_order = ("left", "right") if end_wx >= 220 else ("right", "left")
                    if detours_without_prog == 1:
                        detour_order = (detour_order[1], detour_order[0])
                else:
                    detour_order = ("down", "up") if end_wy <= 160 else ("up", "down")
                    if detours_without_prog % 2 == 1:
                        detour_order = (detour_order[1], detour_order[0])
                detoured = False
                for det_d in detour_order:
                    for _det_try in range(2):
                        ctx_det = dict(ctx_leg)
                        ctx_det["direction"] = det_d
                        ctx_det["tile_sum0"] = tile_sum0
                        ctx_det["forbidden_door_spots"] = tuple(local_bad_spots)
                        if direction in ("up", "down"):
                            ctx_det["prefer_high"] = 2.0 if direction == "up" else -2.0
                            if direction == "up" and end_wy > 84:
                                ctx_det["goal_wy_lt"] = end_wy - 48
                            elif direction == "down":
                                ctx_det["goal_wy_gt"] = end_wy + 48
                        else:
                            ctx_det["prefer_high"] = 0.0
                            if cur_room == 0x6E:
                                ctx_det["no_float_bonus"] = True
                        det_res = beam_search(
                            cur_state,
                            factory,
                            eval_traverse_room,
                            TRAV_CHORDS,
                            system="nes",
                            chunk=12,
                            width=14,
                            max_steps=75,
                            max_per_bucket=1,
                            jobs=jobs,
                            user_ctx=ctx_det,
                            early_check_every=5,
                            dedup_addrs=room_dedup,
                            stall_steps=35,
                            max_wall_s=20.0,
                            log_every=0,
                        )
                        if det_res.final_state is None:
                            break
                        env.em.set_state(det_res.final_state)
                        rm_det = env.get_ram().copy()
                        det_wx, det_wy = kirby_x(rm_det), kirby_y(rm_det)
                        det_room = room_id(rm_det)
                        det_sub = int(rm_det[ADDR_GAME_SUBMODE])
                        print(
                            f"  [room 0x{cur_room:02X}] detour ({direction}->{det_d}) found={det_res.found} "
                            f"f={det_res.frames} pos=({end_wx},{end_wy})->({det_wx},{det_wy}) "
                            f"room=0x{det_room:02X} dt={det_res.elapsed_s:.2f}s",
                            flush=True,
                        )
                        if det_res.found:
                            # If found was a goal_wy waypoint (same room, not warp/boss), accept as detour progress!
                            if (
                                det_room == cur_room
                                and int(rm_det[ADDR_WARP_STAR]) != 4
                                and not (
                                    allow_midboss
                                    and not midboss_done
                                    and int(rm_det[ADDR_BOSS_BAR_MAX]) != 0xFF
                                    and int(rm_det[ADDR_BOSS_HP]) > 0
                                )
                            ):
                                chunks.append(det_res.actions)
                                cur_state = det_res.final_state
                                detoured = True
                                detours_without_prog = 0
                                break
                            chunks.append(det_res.actions)
                            return True, np.concatenate(chunks, axis=0), det_res.final_state, det_room, det_sub
                        # Check if detour ended mid-door-fade!
                        if (int(rm_det[ADDR_DOOR_A]), int(rm_det[ADDR_DOOR_B])) != start_door:
                            env.em.set_state(det_res.final_state)
                            fade_acts = step_frames(env, "-", 42)
                            rm_fd = env.get_ram().copy()
                            fd_room = room_id(rm_fd)
                            if fd_room in visited or (visited_zones and (fd_room, kirby_x(rm_fd) // 48, kirby_y(rm_fd) // 48) in visited_zones):
                                print(
                                    f"  [room 0x{cur_room:02X}] Skipping detour mid-fade into forbidden 0x{fd_room:02X} at ({det_wx},{det_wy})",
                                    flush=True,
                                )
                                local_bad_spots.append((det_wx, det_wy))
                                continue
                            if fd_room != cur_room:
                                chunks.append(det_res.actions)
                                env.em.set_state(det_res.final_state)
                                return True, np.concatenate(chunks, axis=0), det_res.final_state, fd_room, int(rm_fd[ADDR_GAME_SUBMODE])
                        moved_ortho = (
                            (direction in ("up", "down") and abs(det_wx - end_wx) >= 48)
                            or (
                                direction in ("right", "left")
                                and abs(det_wy - end_wy) >= (30 if max_legs >= 12 else 70)
                            )
                        )
                        moved_primary = (
                            (direction == "up" and det_wy < end_wy - 35)
                            or (direction == "down" and det_wy > end_wy + 35)
                            or (direction == "right" and det_wx > end_wx + 35)
                            or (direction == "left" and det_wx < end_wx - 35)
                        )
                        if moved_ortho or moved_primary:
                            # Guard against down-detours that end mid-plunge into a bottomless pit!
                            if det_d == "down":
                                survived_det = False
                                for chk_mask in (16, 80, 144, 0):
                                    env.em.set_state(det_res.final_state)
                                    env.em.run_masks(np.full(14, chk_mask, dtype=np.uint16), 14)
                                    rm_chk = env.get_ram()
                                    if (
                                        int(rm_chk[ADDR_HP]) > 0
                                        and int(rm_chk[ADDR_HP]) < 0xF0
                                        and int(rm_chk[ADDR_LIVES]) >= cur_lives
                                    ):
                                        survived_det = True
                                        break
                                if not survived_det:
                                    break
                            chunks.append(det_res.actions)
                            cur_state = det_res.final_state
                            detoured = True
                            detours_without_prog += 1
                            break
                        break
                    if detoured:
                        break
                if detoured:
                    continue
            break

    # L-turn / top-bottom sweep from end of primary leg!
    env.em.set_state(cur_state)
    rm_d = env.get_ram().copy()
    end_wx = kirby_x(rm_d)
    end_wy = kirby_y(rm_d)

    turn_dirs: tuple[str, ...] = ()
    if direction in ("up", "down"):
        turn_dirs = ("right", "left")
    elif direction == "right" and (spawn_pos is None or abs(end_wx - spawn_pos[0]) >= 120):
        turn_dirs = ("down", "up", "left")
    elif direction == "left" and (spawn_pos is None or abs(end_wx - spawn_pos[0]) >= 120):
        turn_dirs = ("down", "up", "right")

    for t_dir in turn_dirs:
        env.em.set_state(cur_state)
        rm_h = env.get_ram().copy()
        is_reverse = (direction == "right" and t_dir == "left") or (
            direction == "left" and t_dir == "right"
        )
        hres = beam_search(
            cur_state,
            factory,
            eval_traverse_room,
            DOOR_CHORDS if is_reverse else TRAV_CHORDS,
            system="nes",
            chunk=10 if is_reverse else 12,
            width=16 if is_reverse else 12,
            max_steps=110 if is_reverse else 65,
            max_per_bucket=1,
            jobs=jobs,
            user_ctx={
                "start_room": cur_room,
                "start_submode": cur_sub,
                "start_door": start_door,
                "start_door_fade": int(rm_h[ADDR_DOOR_FADE]),
                "spawn_pos": spawn_pos,
                "forbidden_door_spots": forbidden_door_spots,
                "forbidden_rooms": tuple(visited),
                "visited_zones": tuple(visited_zones or ()),
                "start_lives": int(rm_h[ADDR_LIVES]),
                "min_hp_raw": min_hp_raw,
                "direction": t_dir,
                "stop_on_room_change": True,
                "stop_on_warp_star": True,
                "stop_on_door_fade": True,
                "stop_on_submode_change": False,
                "prefer_high": (
                    -1.2
                    if is_reverse
                    else (0.25 if direction == "up" else -0.25)
                ),
            },
            early_check_every=5,
            stall_steps=40 if is_reverse else 28,
            max_wall_s=25.0,
            log_every=0,
        )
        if hres.found and hres.final_state is not None:
            env.em.set_state(hres.final_state)
            rm_hf = env.get_ram().copy()
            print(
                f"  [room 0x{cur_room:02X}] {direction}->{t_dir} found=True f={hres.frames} "
                f"pos=({kirby_x(rm_hf)},{kirby_y(rm_hf)}) room=0x{room_id(rm_hf):02X} dt={hres.elapsed_s:.2f}s",
                flush=True,
            )
            chunks.append(hres.actions)
            return (
                True,
                np.concatenate(chunks, axis=0),
                hres.final_state,
                room_id(rm_hf),
                int(rm_hf[ADDR_GAME_SUBMODE]),
            )

    # If a mid-boss/ambush was just defeated in a multi-tier arena, the exit door often
    # spawns at the bottom-center (e.g. Meta-Knight ambushes)! Chain down -> left -> right!
    if midboss_done:
        for post_d in ("down", "left", "right"):
            env.em.set_state(cur_state)
            rm_p = env.get_ram().copy()
            pres = beam_search(
                cur_state,
                factory,
                eval_traverse_room,
                DOOR_CHORDS,
                system="nes",
                chunk=10,
                width=16,
                max_steps=65,
                max_per_bucket=1,
                jobs=jobs,
                user_ctx={
                    "start_room": cur_room,
                    "start_submode": cur_sub,
                    "start_door": start_door,
                    "start_door_fade": int(rm_p[ADDR_DOOR_FADE]),
                    "spawn_pos": spawn_pos,
                    "forbidden_rooms": tuple(visited),
                    "visited_zones": tuple(visited_zones or ()),
                    "start_lives": int(rm_p[ADDR_LIVES]),
                    "min_hp_raw": min_hp_raw,
                    "direction": post_d,
                    "prefer_high": -1.5,
                    "stop_on_room_change": True,
                    "stop_on_warp_star": True,
                    "stop_on_door_fade": True,
                    "stop_on_submode_change": False,
                },
                early_check_every=5,
                log_every=0,
            )
            if pres.found and pres.final_state is not None:
                env.em.set_state(pres.final_state)
                rm_pf = env.get_ram().copy()
                print(
                    f"  [room 0x{cur_room:02X}] post-boss->{post_d} found=True f={pres.frames} "
                    f"pos=({kirby_x(rm_pf)},{kirby_y(rm_pf)}) room=0x{room_id(rm_pf):02X} dt={pres.elapsed_s:.2f}s",
                    flush=True,
                )
                chunks.append(pres.actions)
                return (
                    True,
                    np.concatenate(chunks, axis=0),
                    pres.final_state,
                    room_id(rm_pf),
                    int(rm_pf[ADDR_GAME_SUBMODE]),
                )
            if pres.final_state is not None:
                chunks.append(pres.actions)
                cur_state = pres.final_state
                env.em.set_state(cur_state)
                rm_d = env.get_ram().copy()
                end_wx, end_wy = kirby_x(rm_d), kirby_y(rm_d)
                print(
                    f"  [room 0x{cur_room:02X}] post-boss->{post_d} pos=({end_wx},{end_wy}) dt={pres.elapsed_s:.2f}s",
                    flush=True,
                )

    # U-turn continuation for U-shaped rooms (e.g. descend left -> cross bottom -> ascend right in 4-2 0xF4!)
    if (
        uturn_depth > 0
        and spawn_pos is not None
        and direction in ("down", "up")
        and abs(end_wy - spawn_pos[1]) >= 120
        and abs(end_wx - spawn_pos[0]) >= 120
    ):
        opp_dir = "up" if direction == "down" else "down"
        print(
            f"  [room 0x{cur_room:02X}] U-turn continuation ({direction}->{opp_dir}) from ({end_wx},{end_wy})",
            flush=True,
        )
        ok_u, u_acts, u_st, u_r, u_sub = solve_single_room(
            env,
            factory,
            cur_state,
            visited=visited,
            visited_zones=visited_zones,
            direction=opp_dir,
            max_legs=4,
            jobs=jobs,
            min_hp_raw=min_hp_raw,
            allow_midboss=allow_midboss,
            bomb_depth=bomb_depth,
            uturn_depth=uturn_depth - 1,
            forbidden_door_spots=forbidden_door_spots,
        )
        if ok_u:
            chunks.append(u_acts)
            return True, np.concatenate(chunks, axis=0), u_st, u_r, u_sub

    # Multi-height door / Warp Star / Bomb Block sweep near the end position!
    bomb_addrs = (
        tuple(i for i in range(0x1000, len(rm_d)) if int(rm_d[i]) in (0xEA, 0xFA, 0xCA, 0xDA))
        if bomb_depth > 0
        else ()
    )
    bomb_vals = tuple(int(rm_d[i]) for i in bomb_addrs)
    sweep_dir = "door_sweep_y" if direction in ("up", "down") else "door_sweep"
    dres = beam_search(
        cur_state,
        factory,
        eval_traverse_room,
        BOMB_SWEEP_CHORDS if bomb_addrs else DOOR_CHORDS,
        system="nes",
        chunk=10,
        width=24 if bomb_addrs else 20,
        max_steps=85 if bomb_addrs else 55,
        max_per_bucket=1,
        jobs=jobs,
        user_ctx={
            "start_room": cur_room,
            "start_submode": cur_sub,
            "start_door": start_door,
            "start_door_fade": int(rm_d[ADDR_DOOR_FADE]),
            "spawn_pos": spawn_pos,
            "forbidden_door_spots": forbidden_door_spots,
            "forbidden_rooms": tuple(visited),
            "visited_zones": tuple(visited_zones or ()),
            "start_lives": int(rm_d[ADDR_LIVES]),
            "min_hp_raw": min_hp_raw,
            "direction": sweep_dir,
            "target_x": end_wx,
            "target_y": end_wy,
            "sweep_w": sweep_w,
            "sweep_sign": 1 if direction == "left" else -1,
            "sweep_h": 150 if bomb_addrs else 80,
            "bomb_addrs": bomb_addrs,
            "bomb_vals": bomb_vals,
            "stop_on_bomb_break": bool(bomb_addrs),
            "stop_on_room_change": True,
            "stop_on_warp_star": True,
            "stop_on_door_fade": True,
            "stop_on_submode_change": False,
        },
        dedup_addrs=(ADDR_KIRBY_X_LO, ADDR_KIRBY_X_HI, ADDR_KIRBY_Y_LO, ADDR_KIRBY_Y_HI, ADDR_KIRBY_ACTION),
        dedup_scope="layer",
        early_check_every=5,
        stall_steps=40 if bomb_addrs else 25,
        max_wall_s=22.0,
        log_every=0,
    )
    if dres.final_state is None:
        dres = beam_search(
            cur_state,
            factory,
            eval_traverse_room,
            BOMB_SWEEP_CHORDS if bomb_addrs else DOOR_CHORDS,
            system="nes",
            chunk=10,
            width=16,
            max_steps=45,
            max_per_bucket=1,
            jobs=jobs,
            user_ctx={
                "start_room": cur_room,
                "start_submode": cur_sub,
                "start_door": start_door,
                "start_door_fade": int(rm_d[ADDR_DOOR_FADE]),
                "spawn_pos": spawn_pos,
                "forbidden_door_spots": forbidden_door_spots,
                "forbidden_rooms": tuple(visited),
                "visited_zones": tuple(visited_zones or ()),
                "start_lives": int(rm_d[ADDR_LIVES]),
                "min_hp_raw": min_hp_raw,
                "direction": sweep_dir,
                "target_x": end_wx,
                "target_y": end_wy,
                "sweep_w": sweep_w,
                "sweep_sign": 1 if direction == "left" else -1,
                "sweep_h": 160,
                "bomb_addrs": bomb_addrs,
                "bomb_vals": bomb_vals,
                "stop_on_bomb_break": bool(bomb_addrs),
                "stop_on_room_change": True,
                "stop_on_warp_star": True,
                "stop_on_door_fade": True,
                "stop_on_submode_change": False,
            },
            early_check_every=5,
            log_every=0,
        )
    if dres.final_state is not None:
        env.em.set_state(dres.final_state)
        rm_f = env.get_ram().copy()
        broke_bomb = any(int(rm_f[a]) != v for a, v in zip(bomb_addrs, bomb_vals))
        print(
            f"  [room 0x{cur_room:02X}] {sweep_dir} found={dres.found} f={dres.frames} "
            f"pos=({kirby_x(rm_f)},{kirby_y(rm_f)}) room=0x{room_id(rm_f):02X} "
            f"ws={rm_f[ADDR_WARP_STAR]} bomb={broke_bomb} dt={dres.elapsed_s:.2f}s",
            flush=True,
        )
        if dres.found:
            chunks.append(dres.actions)
            if broke_bomb and room_id(rm_f) == cur_room and int(rm_f[ADDR_DOOR_FADE]) != 0x03:
                # Wait for Bomb Block chain reaction to clear rocks, then traverse out!
                wait_b = step_frames(env, "-", 95)
                chunks.append(wait_b)
                post_b_state = env.em.get_state()
                for next_d in ("up", "right", "left", "down"):
                    ok_nb, nb_acts, nb_st, nb_r, nb_sub = solve_single_room(
                        env,
                        factory,
                        post_b_state,
                        visited=visited,
                        visited_zones=visited_zones,
                        direction=next_d,
                        max_legs=3,
                        jobs=jobs,
                        min_hp_raw=min_hp_raw,
                        allow_midboss=allow_midboss,
                        bomb_depth=bomb_depth - 1,
                        forbidden_door_spots=forbidden_door_spots,
                    )
                    if ok_nb:
                        chunks.append(nb_acts)
                        return True, np.concatenate(chunks, axis=0), nb_st, nb_r, nb_sub
                return False, np.concatenate(chunks, axis=0), post_b_state, cur_room, cur_sub
            return (
                True,
                np.concatenate(chunks, axis=0),
                dres.final_state,
                room_id(rm_f),
                int(rm_f[ADDR_GAME_SUBMODE]),
            )

    all_acts = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 9), dtype=np.int8)
    env.em.set_state(cur_state)
    rm_x = env.get_ram()
    return False, all_acts, cur_state, room_id(rm_x), int(rm_x[ADDR_GAME_SUBMODE])


def enter_hub_door(
    env: Any,
    factory: Any,
    hub_state: bytes,
    *,
    hub_room: int,
    forbidden_rooms: set[int],
    forbidden_door_spots: set[tuple[int, int]] | None = None,
    direction: str = "right",
    second_dir: str | None = None,
    prefer_high: float = 0.5,
    max_steps: int = 85,
    width: int = 14,
    chunk: int = 10,
    jobs: int = 2,
) -> tuple[bool, np.ndarray, bytes, int, tuple[int, int]]:
    """Navigate inside a World Hub (1 or 2 legs) and enter an unvisited door."""
    cur_state = hub_state
    chunks: list[np.ndarray] = []
    env.em.set_state(cur_state)
    rm0 = env.get_ram().copy()
    spawn_pos = (kirby_x(rm0), kirby_y(rm0))
    start_door = (int(rm0[ADDR_DOOR_A]), int(rm0[ADDR_DOOR_B]))
    f_rooms = set(forbidden_rooms) | HUB_ROOMS
    f_spots = tuple(forbidden_door_spots or ())

    leg_dirs = [] if direction in ("local", "local_y") else [direction] + ([second_dir] if second_dir else [direction])
    last_dir = direction
    for d_leg in leg_dirs:
        last_dir = d_leg
        env.em.set_state(cur_state)
        rm = env.get_ram().copy()
        ctx: dict[str, Any] = {
            "start_room": hub_room,
            "start_door": start_door,
            "spawn_pos": spawn_pos,
            "forbidden_rooms": tuple(f_rooms),
            "forbidden_doors": (),
            "forbidden_door_spots": f_spots,
            "start_lives": int(rm[ADDR_LIVES]),
            "direction": d_leg,
            "stop_on_room_change": True,
            "allow_warp_star": False,
            "stop_on_warp_star": False,
            "stop_on_door_fade": False,
            "prefer_high": prefer_high,
        }
        res = beam_search(
            cur_state,
            factory,
            eval_traverse_room,
            DOOR_CHORDS,
            system="nes",
            chunk=chunk,
            width=width,
            max_steps=max_steps,
            max_per_bucket=1,
            jobs=jobs,
            user_ctx=ctx,
            early_check_every=5,
            stall_steps=25,
            max_wall_s=20.0,
            log_every=0,
        )
        if res.final_state is None:
            break
        chunks.append(res.actions)
        cur_state = res.final_state
        if res.found:
            env.em.set_state(cur_state)
            rm2 = env.get_ram().copy()
            door_spot = (kirby_x(rm2), kirby_y(rm2))
            idle_acts, settled = wait_settle(env, cur_state, start_room=hub_room, max_frames=300)
            env.em.set_state(settled)
            new_room = room_id(env.get_ram())
            return (
                True,
                np.concatenate(chunks + [idle_acts], axis=0),
                settled,
                new_room,
                door_spot,
            )

    # Deflate & sweep all platforms/heights around the destination corner (catches elevated Boss/Stage doors!)
    env.em.set_state(cur_state)
    rm_d = env.get_ram().copy()
    is_local = direction in ("local", "local_y")
    dres = beam_search(
        cur_state,
        factory,
        eval_traverse_room,
        DOOR_CHORDS,
        system="nes",
        chunk=10,
        width=22 if is_local else 18,
        max_steps=65 if is_local else 50,
        max_per_bucket=1,
        jobs=jobs,
        user_ctx={
            "start_room": hub_room,
            "start_door": start_door,
            "spawn_pos": spawn_pos,
            "forbidden_rooms": tuple(f_rooms),
            "forbidden_doors": (),
            "forbidden_door_spots": f_spots,
            "start_lives": int(rm_d[ADDR_LIVES]),
            "direction": "door_sweep_y" if direction == "local_y" else "door_sweep",
            "target_x": kirby_x(rm_d),
            "target_y": kirby_y(rm_d),
            "sweep_w": 240 if is_local else 180,
            "sweep_h": 160,
            "sweep_sign": 1 if last_dir in ("left", "local") else -1,
            "stop_on_room_change": True,
            "allow_warp_star": False,
            "stop_on_warp_star": False,
            "stop_on_door_fade": False,
        },
        dedup_addrs=(ADDR_KIRBY_X_LO, ADDR_KIRBY_X_HI, ADDR_KIRBY_Y_LO, ADDR_KIRBY_Y_HI, ADDR_KIRBY_ACTION),
        dedup_scope="layer",
        early_check_every=5,
        max_wall_s=20.0,
        log_every=0,
    )
    if dres.found and dres.final_state is not None:
        chunks.append(dres.actions)
        cur_state = dres.final_state
        env.em.set_state(cur_state)
        rm2 = env.get_ram().copy()
        door_spot = (kirby_x(rm2), kirby_y(rm2))
        idle_acts, settled = wait_settle(env, cur_state, start_room=hub_room, max_frames=300)
        env.em.set_state(settled)
        new_room = room_id(env.get_ram())
        return (
            True,
            np.concatenate(chunks + [idle_acts], axis=0),
            settled,
            new_room,
            door_spot,
        )

    return False, np.zeros((0, 9), dtype=np.int8), hub_state, hub_room, spawn_pos


def find_hub_target(
    env: Any,
    factory: Any,
    hub_state: bytes,
    *,
    hub_room: int,
    label: str,
    want_boss: bool,
    cleared_entries: set[int],
    forbidden_door_spots: set[tuple[int, int]],
    jobs: int = 2,
) -> tuple[bool, np.ndarray, bytes, int, tuple[int, int]]:
    """Search a World Hub across 1- and 2-leg directions to enter the next stage or Boss Door."""
    search_plan: list[tuple[str, float, str | None]] = [
        ("local", 0.5, None),
        ("local_y", 0.5, None),
        ("right", 0.5, "up"),
        ("up", 0.5, "right"),
        ("right", 0.5, "right"),
        ("up", 0.5, "up"),
        ("right", 2.5, "up"),
        ("right", -2.5, "down"),
        ("up", 0.5, "left"),
        ("left", 0.5, "up"),
        ("left", 0.5, "left"),
        ("down", 0.5, "right"),
        ("down", 0.5, "left"),
        ("down", 0.5, "down"),
        ("left", -2.0, "down"),
    ]
    for h_dir, p_hi, s_dir in search_plan:
        for attempt in range(6):
            ok, enter_acts, stg_state, entry_r, door_spot = enter_hub_door(
                env,
                factory,
                hub_state,
                hub_room=hub_room,
                forbidden_rooms=cleared_entries,
                forbidden_door_spots=forbidden_door_spots,
                direction=h_dir,
                second_dir=s_dir,
                prefer_high=p_hi,
                max_steps=85,
                width=14,
                chunk=10,
                jobs=jobs,
            )
            env.em.set_state(stg_state)
            rm_e = env.get_ram().copy()
            print(
                f"  Hub->{label} ({h_dir}->{s_dir}, ph={p_hi}, try {attempt}): ok={ok} "
                f"room=0x{entry_r:02X} sub=0x{rm_e[ADDR_GAME_SUBMODE]:02X} spot={door_spot}",
                flush=True,
            )
            if not ok:
                break
            if entry_r in cleared_entries or entry_r in HUB_ROOMS:
                print(f"    Skipping already-cleared/hub room 0x{entry_r:02X} at {door_spot}", flush=True)
                forbidden_door_spots.add(door_spot)
                continue
            if want_boss:
                # World Boss rooms are 0x08..0x15, OR a boss lobby corridor >= 0x2B (e.g., W6 Meta Knight 0x6C!)
                # Reject optional rooms 0x16..0x29 (Museums, Arenas, Warp Stars, Sub-games)
                is_boss_room = (0x08 <= entry_r <= 0x15) or (entry_r >= 0x2B)
                if not is_boss_room:
                    print(f"    Skipping non-boss room 0x{entry_r:02X} at {door_spot}", flush=True)
                    cleared_entries.add(entry_r)
                    forbidden_door_spots.add(door_spot)
                    continue
                return True, enter_acts, stg_state, entry_r, door_spot
            else:
                # Mandatory regular stages always start at room_id >= 0x2B
                if entry_r < 0x2B:
                    print(f"    Skipping optional room 0x{entry_r:02X} at {door_spot}", flush=True)
                    cleared_entries.add(entry_r)
                    forbidden_door_spots.add(door_spot)
                    continue
                return True, enter_acts, stg_state, entry_r, door_spot
    return False, np.zeros((0, 9), dtype=np.int8), hub_state, hub_room, (0, 0)


def solve_regular_stage(
    env: Any,
    factory: Any,
    start_state: bytes,
    *,
    stage_name: str,
    hub_room: int,
    max_rooms: int = 24,
    jobs: int = 2,
) -> tuple[bool, np.ndarray, bytes, set[int]]:
    """Solve all rooms of a regular stage (with zone-aware teleport maze & dead-end backtracking!)."""
    cur_state = start_state
    parts: list[np.ndarray] = []
    visited: set[int] = set(HUB_ROOMS)
    visited_zones: set[tuple[int, int, int]] = set()
    dead_zones: set[tuple[int, int, int]] = set()
    bad_spots: dict[tuple[int, int, int], list[tuple[int, int]]] = {}
    # Stack of (pre_room_state, len_parts, room_id, spawn_zone, exit_pos) for backtracking!
    history: list[tuple[bytes, int, int, tuple[int, int, int], tuple[int, int]]] = []
    dead_ends: set[int] = set(KNOWN_DEAD_ENDS)

    for r_idx in range(max_rooms):
        env.em.set_state(cur_state)
        rm = env.get_ram().copy()
        cur_room = room_id(rm)
        cur_sub = int(rm[ADDR_GAME_SUBMODE])
        cur_zone = (cur_room, kirby_x(rm) // 48, kirby_y(rm) // 48)
        print(
            f"=== [{stage_name}] Room {r_idx}: id=0x{cur_room:02X} sub=0x{cur_sub:02X} df=0x{rm[ADDR_DOOR_FADE]:02X} "
            f"pos=({kirby_x(rm)},{kirby_y(rm)}) zone={cur_zone} hp={rm[ADDR_HP]} lives={rm[ADDR_LIVES]} ===",
            flush=True,
        )
        if cur_room == ROOM_GOAL_BONUS:
            ok_b, b_acts, cur_state = finish_bonus_jump(env, cur_state, hub_room)
            parts.append(b_acts)
            return ok_b, np.concatenate(parts, axis=0), cur_state, visited

        if cur_room == hub_room and r_idx > 0:
            env.em.set_state(cur_state)
            idle_h = step_frames(env, "-", 260)
            rm_h2 = env.get_ram().copy()
            r_h2 = room_id(rm_h2)
            print(
                f"  [{stage_name}] Entered hub_room 0x{hub_room:02X}! After 260f idle: "
                f"room=0x{r_h2:02X} sub=0x{rm_h2[ADDR_GAME_SUBMODE]:02X} pos=({kirby_x(rm_h2)},{kirby_y(rm_h2)}) "
                f"hp={rm_h2[ADDR_HP]} lives={rm_h2[ADDR_LIVES]}",
                flush=True,
            )
            cur_state = env.em.get_state()
            parts.append(idle_h)
            snap_screen(env, cur_state, f"/tmp/kb_{stage_name}_hubcheck_0x{r_h2:02X}.png")
            if r_h2 == hub_room:
                return True, np.concatenate(parts, axis=0), cur_state, visited
            if r_h2 == ROOM_GOAL_BONUS:
                ok_b, b_acts, cur_state = finish_bonus_jump(env, cur_state, hub_room)
                parts.append(b_acts)
                return ok_b, np.concatenate(parts, axis=0), cur_state, visited
            continue

        if (cur_room in dead_ends or cur_zone in dead_zones or cur_zone in visited_zones) and history:
            prev_st, prev_len, prev_room, prev_zone, prev_exit = history.pop()
            visited_zones.discard(prev_zone)
            bad_spots.setdefault(prev_zone, []).append(prev_exit)
            if cur_room in dead_ends:
                dead_zones.add(cur_zone)
            parts = parts[:prev_len]
            cur_state = prev_st
            print(
                f"  <<< [{stage_name}] Loop/dead-end 0x{cur_room:02X} zone={cur_zone}! "
                f"Backtracking to 0x{prev_room:02X} zone={prev_zone} avoiding door {prev_exit}",
                flush=True,
            )
            continue

        # Optional waypoint preamble for intricate puzzle rooms (e.g. underwater Bomb Block basins)
        if cur_room in ROOM_WAYPOINTS:
            wp_state = cur_state
            wp_chunks: list[np.ndarray] = []
            wp_exited = False
            for wp_d, wp_tx, wp_ty, wp_bomb in ROOM_WAYPOINTS[cur_room]:
                env.em.set_state(wp_state)
                rm_w = env.get_ram().copy()
                is_bomb_wp = wp_bomb is True
                is_tile_wp = wp_bomb == "tile"
                tile0_w = int(np.frombuffer(rm_w, dtype=np.uint8, offset=0x1000).sum()) if (is_bomb_wp or is_tile_wp) else None
                use_bomb_stop = is_bomb_wp and wp_ty is not None and wp_ty > 100
                b_addrs_w = (
                    tuple(i for i in range(0x1000, 0x2000) if int(rm_w[i]) in (0xEA, 0xFA, 0xCA, 0xDA))
                    if use_bomb_stop
                    else ()
                )
                b_vals_w = tuple(int(rm_w[i]) for i in b_addrs_w)
                wres = beam_search(
                    wp_state,
                    factory,
                    eval_traverse_room,
                    BOMB_SWEEP_CHORDS if is_bomb_wp else TRAV_CHORDS,
                    system="nes",
                    chunk=10 if is_bomb_wp else 12,
                    width=22 if is_bomb_wp else 16,
                    max_steps=85,
                    max_per_bucket=1,
                    jobs=jobs,
                    user_ctx={
                        "start_room": cur_room,
                        "start_submode": cur_sub,
                        "spawn_pos": (kirby_x(rm), kirby_y(rm)),
                        "forbidden_rooms": tuple(visited | HUB_ROOMS | dead_ends),
                        "visited_zones": tuple(visited_zones | dead_zones),
                        "start_lives": int(rm_w[ADDR_LIVES]),
                        "direction": "left" if wp_d == "drop_left" else ("right" if wp_d == "drop" else wp_d),
                        "target_x": None if wp_d in ("drop", "drop_left") else wp_tx,
                        "target_y": None if wp_d in ("drop", "drop_left") else wp_ty,
                        "goal_wy_gt": wp_ty if (wp_d in ("drop", "drop_left") or (wp_d == "down" and wp_ty is not None)) else None,
                        "stop_on_pos": (wp_d == "pos" and not is_bomb_wp),
                        "tile_sum0": None if use_bomb_stop else tile0_w,
                        "bomb_addrs": b_addrs_w,
                        "bomb_vals": b_vals_w,
                        "stop_on_bomb_break": bool(b_addrs_w),
                        "prefer_high": -1.0,
                        "forbidden_door_spots": ((168, 56),) if cur_room == 0xA1 else (),
                        "stop_on_room_change": (wp_d != "pos" or (cur_room == 0xA1 and wp_ty is not None and wp_ty <= 110)),
                        "stop_on_warp_star": True,
                    },
                    dedup=True if (is_bomb_wp or wp_d == "down") else False,
                    dedup_addrs=(
                        (ADDR_KIRBY_X_LO, ADDR_KIRBY_X_HI, ADDR_KIRBY_Y_LO, ADDR_KIRBY_Y_HI, ADDR_KIRBY_ACTION)
                        if (wp_d == "down" and not is_bomb_wp)
                        else None
                    ),
                    dedup_scope="global" if (wp_d == "down" and not is_bomb_wp) else "layer",
                    stall_steps=35 if wp_d == "down" else 30,
                    max_wall_s=22.0,
                    log_every=0,
                )
                if wres.final_state is not None:
                    wp_chunks.append(wres.actions)
                    wp_state = wres.final_state
                    env.em.set_state(wp_state)
                    rm_w2 = env.get_ram().copy()
                    tile_d = abs(int(np.frombuffer(rm_w2, dtype=np.uint8, offset=0x1000).sum()) - tile0_w) if tile0_w is not None else 0
                    broke_b = any(int(rm_w2[a]) != v for a, v in zip(b_addrs_w, b_vals_w))
                    print(
                        f"  [room 0x{cur_room:02X}] wp ({wp_d} {wp_tx},{wp_ty} bomb={wp_bomb}) "
                        f"found={wres.found} pos=({kirby_x(rm_w2)},{kirby_y(rm_w2)}) "
                        f"room=0x{room_id(rm_w2):02X} tile_d={tile_d} broke={broke_b} dt={wres.elapsed_s:.2f}s",
                        flush=True,
                    )
                    if is_bomb_wp and (tile_d > 0 or broke_b) and room_id(rm_w2) == cur_room:
                        wait_f = (
                            150
                            if (broke_b and cur_room == 0x10B)
                            else (95 if (broke_b and wp_tx == 176) else (25 if (broke_b and wp_tx == 34) else (12 if broke_b else 65)))
                        )
                        wp_chunks.append(step_frames(env, "-", wait_f))
                        wp_state = env.em.get_state()
                    elif room_id(rm_w2) != cur_room:
                        wp_exited = True
                        break
            if wp_chunks:
                parts.extend(wp_chunks)
                cur_state = wp_state
                snap_screen(env, cur_state, f"/tmp/kb_{stage_name}_postwp_0x{cur_room:02X}.png")
                if wp_exited:
                    visited.add(cur_room)
                    visited_zones.add(cur_zone)
                    idle_acts, cur_state = wait_settle(env, cur_state, start_room=cur_room, max_frames=360)
                    parts.append(idle_acts)
                    continue

        primary_dir = ROOM_DIR_HINTS.get(cur_room, "right")
        if primary_dir == "right":
            dir_plan = [
                ("right", 0.25),
                ("right", 1.5),
                ("right", -2.5),
                ("up", 0.25),
                ("down", 0.25),
                ("left", 0.25),
            ]
        elif primary_dir == "right_low":
            dir_plan = [
                ("right", -2.5),
                ("right", 0.25),
                ("right", 1.5),
                ("up", 0.25),
                ("down", 0.25),
                ("left", 0.25),
            ]
        else:
            dir_plan = [(primary_dir, 0.25)] + [
                (d, 0.25) for d in ("right", "up", "down", "left") if d != primary_dir
            ]

        entered = False
        skip_more_right = False
        for d_idx, (d_try, p_high) in enumerate(dir_plan):
            if skip_more_right and d_try == "right":
                continue
            ok, r_acts, nxt_state, nxt_room, nxt_sub = solve_single_room(
                env,
                factory,
                cur_state,
                visited=HUB_ROOMS | dead_ends,
                visited_zones=visited_zones | dead_zones,
                direction=d_try,
                prefer_high=p_high,
                max_legs=14 if cur_room == 0x6E else (9 if d_try in ("up", "down") else (6 if d_idx == 0 else (4 if d_idx < 3 else 3))),
                jobs=jobs,
                forbidden_door_spots=tuple(bad_spots.get(cur_zone, ())),
            )
            if ok:
                env.em.set_state(nxt_state)
                rm_ex = env.get_ram()
                exit_pos = (kirby_x(rm_ex), kirby_y(rm_ex))
                history.append((cur_state, len(parts), cur_room, cur_zone, exit_pos))
                parts.append(r_acts)
                cur_state = nxt_state
                entered = True
                break
            if d_idx == 0 or d_try in ("up", "down"):
                snap_screen(env, nxt_state, f"/tmp/kb_{stage_name}_stuck_0x{cur_room:02X}_{d_try}.png")
            if d_idx == 0 and d_try == "right":
                env.em.set_state(nxt_state)
                rm_chk = env.get_ram()
                if kirby_x(rm_chk) <= 255 and kirby_y(rm) > 220:
                    skip_more_right = True
            if d_idx == 0 and int(rm[ADDR_BOSS_BAR_MAX]) != 0xFF and int(rm[ADDR_BOSS_HP]) > 0:
                break

        if not entered:
            if history:
                prev_st, prev_len, prev_room, prev_zone, prev_exit = history.pop()
                dead_zones.add(cur_zone)
                visited_zones.discard(prev_zone)
                bad_spots.setdefault(prev_zone, []).append(prev_exit)
                parts = parts[:prev_len]
                cur_state = prev_st
                print(
                    f"  <<< [{stage_name}] Dead-end zone 0x{cur_room:02X} {cur_zone}! "
                    f"Backtracking to 0x{prev_room:02X} {prev_zone} avoiding door {prev_exit}",
                    flush=True,
                )
                continue
            print(f"!!! [{stage_name}] STUCK in room 0x{cur_room:02X}!", flush=True)
            return False, np.concatenate(parts, axis=0) if parts else np.zeros((0, 9), dtype=np.int8), cur_state, visited

        visited.add(cur_room)
        visited_zones.add(cur_zone)
        env.em.set_state(cur_state)
        if room_id(env.get_ram()) == ROOM_GOAL_BONUS:
            print(f"  [{stage_name}] REACHED GOAL ROOM 0x2A!", flush=True)
            ok_b, b_acts, cur_state = finish_bonus_jump(env, cur_state, hub_room)
            parts.append(b_acts)
            return ok_b, np.concatenate(parts, axis=0), cur_state, visited

        idle_acts, cur_state = wait_settle(env, cur_state, start_room=cur_room, max_frames=360)
        parts.append(idle_acts)
        env.em.set_state(cur_state)
        if room_id(env.get_ram()) == ROOM_GOAL_BONUS:
            print(f"  [{stage_name}] REACHED GOAL ROOM 0x2A after settle!", flush=True)
            ok_b, b_acts, cur_state = finish_bonus_jump(env, cur_state, hub_room)
            parts.append(b_acts)
            return ok_b, np.concatenate(parts, axis=0), cur_state, visited

    return False, np.concatenate(parts, axis=0), cur_state, visited


def solve_world_boss(
    env: Any,
    factory: Any,
    boss_entry_state: bytes,
    *,
    world_num: int,
    hub_room: int,
    next_hub_room: int,
    boss_name: str,
    boss_dirs: tuple[str, ...],
    jobs: int = 2,
) -> tuple[bool, np.ndarray, bytes]:
    """Approach World Boss, defeat it, grab Star Rod piece, and land in ``next_hub_room``."""
    cur_state = boss_entry_state
    parts: list[np.ndarray] = []
    env.em.set_state(cur_state)
    rm0 = env.get_ram().copy()
    print(
        f"=== [W{world_num} BOSS: {boss_name}] Entry room=0x{room_id(rm0):02X} "
        f"pos=({kirby_x(rm0)},{kirby_y(rm0)}) hp={rm0[ADDR_HP]} bhp={rm0[ADDR_BOSS_HP]} "
        f"bbar={rm0[ADDR_BOSS_BAR_MAX]} ===",
        flush=True,
    )
    snap_screen(env, cur_state, f"/tmp/kb_w{world_num}_boss_entry.png")

    # World 4 (Kracko): inhale & swallow the Starman right at entry for Hi-Jump (ab=14)!
    if world_num == 4 and int(rm0[ADDR_ABILITY]) == 0xFF:
        env.em.set_state(cur_state)
        for btn_h, cnt_h in (("R", 20), ("B", 35), ("D", 20), ("-", 70)):
            parts.append(step_frames(env, btn_h, cnt_h))
        cur_state = env.em.get_state()
        rm0 = env.get_ram().copy()
        print(
            f"  [W4 BOSS] Grabbed entry ability ab={rm0[ADDR_ABILITY]} hp={rm0[ADDR_HP]}",
            flush=True,
        )

    # Step 1: Traverse boss lobby/approach until boss spawns (ADDR_BOSS_BAR_MAX != 0xFF and ADDR_BOSS_HP > 0)
    boss_spawned = int(rm0[ADDR_BOSS_BAR_MAX]) != 0xFF and int(rm0[ADDR_BOSS_HP]) > 0
    if not boss_spawned and world_num != 4:
        # Wait up to 60f in case boss spawns automatically on entry
        env.em.set_state(cur_state)
        for _ in range(60):
            parts.append(step_frames(env, "-", 1))
            rmc = env.get_ram()
            if int(rmc[ADDR_BOSS_BAR_MAX]) != 0xFF and int(rmc[ADDR_BOSS_HP]) > 0:
                boss_spawned = True
                break
        cur_state = env.em.get_state()

    if not boss_spawned:
        for b_dir in boss_dirs:
            leg_state = cur_state
            leg_parts: list[np.ndarray] = []
            for app_leg in range(8):
                env.em.set_state(leg_state)
                rm = env.get_ram().copy()
                sx0, sy0 = kirby_x(rm), kirby_y(rm)
                r_app = beam_search(
                    leg_state,
                    factory,
                    eval_traverse_room,
                    TRAV_CHORDS,
                    system="nes",
                    chunk=14,
                    width=14,
                    max_steps=95,
                    max_per_bucket=1,
                    jobs=jobs,
                    user_ctx={
                        "start_room": room_id(rm),
                        "start_submode": int(rm[ADDR_GAME_SUBMODE]),
                        "start_door": (int(rm[ADDR_DOOR_A]), int(rm[ADDR_DOOR_B])),
                        "spawn_pos": (sx0, sy0),
                        "forbidden_rooms": tuple(HUB_ROOMS),
                        "start_lives": int(rm[ADDR_LIVES]),
                        "min_hp_raw": int(rm[ADDR_HP]) if world_num == 4 else 7,
                        "direction": b_dir,
                        "stop_on_room_change": True,
                        "stop_on_door_fade": True,
                        "stop_on_boss": True,
                    },
                    dedup_addrs=(ADDR_KIRBY_X_LO, ADDR_KIRBY_X_HI, ADDR_KIRBY_Y_LO, ADDR_KIRBY_Y_HI, ADDR_KIRBY_ACTION),
                    dedup_scope="layer",
                    early_check_every=5,
                    stall_steps=30,
                    max_wall_s=22.0,
                    log_every=0,
                )
                if r_app.final_state is None:
                    break
                leg_parts.append(r_app.actions)
                leg_state = r_app.final_state
                env.em.set_state(leg_state)
                rma = env.get_ram().copy()
                ex, ey = kirby_x(rma), kirby_y(rma)
                print(
                    f"  [W{world_num} BOSS] approach {b_dir} leg={app_leg} found={r_app.found} "
                    f"pos=({sx0},{sy0})->({ex},{ey}) room=0x{room_id(rma):02X} "
                    f"bhp={rma[ADDR_BOSS_HP]} bbar={rma[ADDR_BOSS_BAR_MAX]} dt={r_app.elapsed_s:.2f}s",
                    flush=True,
                )
                if r_app.found:
                    parts.extend(leg_parts)
                    cur_state = leg_state
                    if int(rma[ADDR_BOSS_BAR_MAX]) != 0xFF and int(rma[ADDR_BOSS_HP]) > 0:
                        boss_spawned = True
                        break
                    # Entered an intermediate lobby door -> settle and re-check!
                    idle_a, cur_state = wait_settle(env, cur_state, start_room=room_id(rm), max_frames=200)
                    parts.append(idle_a)
                    env.em.set_state(cur_state)
                    for _ in range(90):
                        rmc = env.get_ram()
                        if int(rmc[ADDR_BOSS_BAR_MAX]) != 0xFF and int(rmc[ADDR_BOSS_HP]) > 0:
                            boss_spawned = True
                            break
                        parts.append(step_frames(env, "-", 1))
                    cur_state = env.em.get_state()
                    if boss_spawned:
                        break
                    # Still in a new lobby/pre-fight room (e.g. Meta Knight's Sword pickup!):
                    # continue approaching in the new room!
                    leg_state = cur_state
                    leg_parts = []
                    continue
                moved = (
                    (b_dir == "up" and ey < sy0 - 40)
                    or (b_dir == "down" and ey > sy0 + 40)
                    or (b_dir == "right" and ex > sx0 + 40)
                    or (b_dir == "left" and ex < sx0 - 40)
                )
                if not moved:
                    break
            if boss_spawned:
                break
            # Check if boss spawned during idle at the end of a long climb (e.g. top of Kracko's tower!)
            if leg_parts:
                env.em.set_state(leg_state)
                wait_chk: list[np.ndarray] = []
                for _ in range(120):
                    rmc = env.get_ram()
                    if int(rmc[ADDR_BOSS_BAR_MAX]) != 0xFF and int(rmc[ADDR_BOSS_HP]) > 0:
                        boss_spawned = True
                        break
                    wait_chk.append(step_frames(env, "-", 1))
                if boss_spawned:
                    parts.extend(leg_parts)
                    parts.extend(wait_chk)
                    cur_state = env.em.get_state()
                    break

    if not boss_spawned:
        print(f"!!! [W{world_num} BOSS] Could not trigger boss spawn!", flush=True)
        snap_screen(env, cur_state, f"/tmp/kb_w{world_num}_boss_nospawn.png")
        return False, np.concatenate(parts, axis=0) if parts else np.zeros((0, 9), dtype=np.int8), cur_state

    # Step 2: Fight the World Boss!
    ok_b, fight_acts, cur_state = solve_boss_fight(
        env, factory, cur_state, label=f"w{world_num}_{boss_name}", max_hits=35, leg_steps=115, width=18, jobs=jobs
    )
    parts.append(fight_acts)
    if not ok_b:
        snap_screen(env, cur_state, f"/tmp/kb_w{world_num}_boss_failed.png")
        return False, np.concatenate(parts, axis=0), cur_state

    # Step 3: Wait for Star Rod piece to descend and grab it (ADDR_WARP_STAR == 1)!
    env.em.set_state(cur_state)
    parts.append(step_frames(env, "-", 110))
    cur_state = env.em.get_state()
    rm_rod = env.get_ram().copy()
    if int(rm_rod[ADDR_WARP_STAR]) != 1:
        # Sweep the current screen arena center to touch the floating Star Rod piece
        wx0, wy0 = kirby_x(rm_rod), kirby_y(rm_rod)
        arena_cx = (wx0 // 256) * 256 + 128
        r_rod = beam_search(
            cur_state,
            factory,
            eval_traverse_room,
            TRAV_CHORDS,
            system="nes",
            chunk=8,
            width=14,
            max_steps=60,
            max_per_bucket=1,
            jobs=jobs,
            user_ctx={
                "start_room": room_id(rm_rod),
                "start_submode": int(rm_rod[ADDR_GAME_SUBMODE]),
                "start_door": None,
                "forbidden_rooms": (),
                "start_lives": int(rm_rod[ADDR_LIVES]),
                "direction": "door_sweep",
                "target_x": arena_cx,
                "sweep_w": 115,
                "sweep_sign": -1 if wx0 > arena_cx else 1,
                "stop_on_room_change": True,
                "stop_on_star_rod": True,
            },
            dedup_scope="layer",
            early_check_every=4,
            max_wall_s=20.0,
            log_every=0,
        )
        if r_rod.final_state is not None:
            parts.append(r_rod.actions)
            cur_state = r_rod.final_state
            print(
                f"  [W{world_num} BOSS] Star Rod grab found={r_rod.found} f={r_rod.frames} "
                f"ws={env.get_ram()[ADDR_WARP_STAR]}",
                flush=True,
            )

    # Step 4: Wait through Kirby Dance + Fountain cutscene -> Next World Hub!
    env.em.set_state(cur_state)
    reached_next = False
    for k in range(40):
        parts.append(step_frames(env, "-", 45))
        parts.append(step_frames(env, "START", 4))
        parts.append(step_frames(env, "-", 11))
        rmk = env.get_ram()
        if room_id(rmk) == next_hub_room and int(rmk[ADDR_KIRBY_ACTION]) == 0 and k >= 6:
            reached_next = True
            break
    cur_state = env.em.get_state()
    snap_screen(env, cur_state, f"/tmp/kb_after_w{world_num}_boss.png")
    return reached_next, np.concatenate(parts, axis=0), cur_state


def run_fountain_of_dreams(
    env: Any,
    factory: Any,
    full_tape: np.ndarray,
    state: bytes,
    *,
    hub_room: int,
    cleared_entries: set[int],
    forbidden_door_spots: set[tuple[int, int]],
    jobs: int = 2,
) -> bool:
    """Solve World 7 Finale: King Dedede -> Nightmare Orb -> Nightmare Wizard -> Staff Credits."""
    # Phase A: King Dedede + Star Rod + Fountain cutscene -> Nightmare Orb spawn!
    ck_dd = load_ckpt("w7_dedede")
    if ck_dd is not None:
        full_tape, _, meta_dd = ck_dd
        state = replay_tape_to_state(env, full_tape)
        print(f"Loaded checkpoint w7_dedede: {meta_dd}", flush=True)
    else:
        env.em.set_state(state)
        rm = env.get_ram().copy()
        print(
            f"\n>>> Hub before W7 BOSS (King Dedede / Fountain of Dreams): "
            f"room=0x{room_id(rm):02X} pos=({kirby_x(rm)},{kirby_y(rm)}) hp={rm[ADDR_HP]} lives={rm[ADDR_LIVES]}",
            flush=True,
        )
        ok_bd, b_enter, boss_st, boss_r, boss_spot = find_hub_target(
            env,
            factory,
            state,
            hub_room=hub_room,
            label="W7-BOSS",
            want_boss=True,
            cleared_entries=cleared_entries,
            forbidden_door_spots=forbidden_door_spots,
            jobs=jobs,
        )
        if not ok_bd:
            print("!!! Failed to enter W7 Boss Door (Fountain of Dreams)!", flush=True)
            return False

        parts: list[np.ndarray] = [b_enter]
        cur_state = boss_st
        env.em.set_state(cur_state)
        rm0 = env.get_ram().copy()
        print(
            f"=== [W7 BOSS: King Dedede] Entry room=0x{room_id(rm0):02X} "
            f"pos=({kirby_x(rm0)},{kirby_y(rm0)}) hp={rm0[ADDR_HP]} bhp={rm0[ADDR_BOSS_HP]} "
            f"bbar={rm0[ADDR_BOSS_BAR_MAX]} ===",
            flush=True,
        )
        snap_screen(env, cur_state, "/tmp/kb_w7_dedede_entry.png")

        # Wait up to 90f in case Dedede spawns automatically
        boss_spawned = int(rm0[ADDR_BOSS_BAR_MAX]) != 0xFF and int(rm0[ADDR_BOSS_HP]) > 0
        if not boss_spawned:
            env.em.set_state(cur_state)
            for _ in range(90):
                parts.append(step_frames(env, "-", 1))
                rmc = env.get_ram()
                if int(rmc[ADDR_BOSS_BAR_MAX]) != 0xFF and int(rmc[ADDR_BOSS_HP]) > 0:
                    boss_spawned = True
                    break
            cur_state = env.em.get_state()

        if not boss_spawned:
            for b_dir in ("right", "up", "down"):
                leg_state = cur_state
                leg_parts: list[np.ndarray] = []
                for app_leg in range(8):
                    env.em.set_state(leg_state)
                    rm_l = env.get_ram().copy()
                    sx0, sy0 = kirby_x(rm_l), kirby_y(rm_l)
                    r_app = beam_search(
                        leg_state,
                        factory,
                        eval_traverse_room,
                        TRAV_CHORDS,
                        system="nes",
                        chunk=14,
                        width=14,
                        max_steps=95,
                        max_per_bucket=1,
                        jobs=jobs,
                        user_ctx={
                            "start_room": room_id(rm_l),
                            "start_submode": int(rm_l[ADDR_GAME_SUBMODE]),
                            "start_door": (int(rm_l[ADDR_DOOR_A]), int(rm_l[ADDR_DOOR_B])),
                            "spawn_pos": (sx0, sy0),
                            "forbidden_rooms": tuple(HUB_ROOMS),
                            "start_lives": int(rm_l[ADDR_LIVES]),
                            "min_hp_raw": 1,
                            "direction": b_dir,
                            "stop_on_room_change": True,
                            "stop_on_door_fade": True,
                            "stop_on_boss": True,
                        },
                        dedup_addrs=(ADDR_KIRBY_X_LO, ADDR_KIRBY_X_HI, ADDR_KIRBY_Y_LO, ADDR_KIRBY_Y_HI, ADDR_KIRBY_ACTION),
                        dedup_scope="layer",
                        early_check_every=5,
                        stall_steps=30,
                        max_wall_s=22.0,
                        log_every=0,
                    )
                    if r_app.final_state is None:
                        break
                    leg_parts.append(r_app.actions)
                    leg_state = r_app.final_state
                    env.em.set_state(leg_state)
                    rma = env.get_ram().copy()
                    ex, ey = kirby_x(rma), kirby_y(rma)
                    print(
                        f"  [W7 Dedede] approach {b_dir} leg={app_leg} found={r_app.found} "
                        f"pos=({sx0},{sy0})->({ex},{ey}) room=0x{room_id(rma):02X} "
                        f"bhp={rma[ADDR_BOSS_HP]} bbar={rma[ADDR_BOSS_BAR_MAX]} dt={r_app.elapsed_s:.2f}s",
                        flush=True,
                    )
                    if r_app.found:
                        parts.extend(leg_parts)
                        cur_state = leg_state
                        if int(rma[ADDR_BOSS_BAR_MAX]) != 0xFF and int(rma[ADDR_BOSS_HP]) > 0:
                            boss_spawned = True
                            break
                        idle_a, cur_state = wait_settle(env, cur_state, start_room=room_id(rm_l), max_frames=200)
                        parts.append(idle_a)
                        env.em.set_state(cur_state)
                        for _ in range(90):
                            rmc = env.get_ram()
                            if int(rmc[ADDR_BOSS_BAR_MAX]) != 0xFF and int(rmc[ADDR_BOSS_HP]) > 0:
                                boss_spawned = True
                                break
                            parts.append(step_frames(env, "-", 1))
                        cur_state = env.em.get_state()
                        if boss_spawned:
                            break
                        leg_state = cur_state
                        leg_parts = []
                        continue
                    moved = (
                        (b_dir == "up" and ey < sy0 - 40)
                        or (b_dir == "down" and ey > sy0 + 40)
                        or (b_dir == "right" and ex > sx0 + 40)
                    )
                    if not moved:
                        break
                if boss_spawned:
                    break

        if not boss_spawned:
            print("!!! [W7 Dedede] Could not trigger King Dedede spawn!", flush=True)
            snap_screen(env, cur_state, "/tmp/kb_w7_dedede_nospawn.png")
            return False

        env.em.set_state(cur_state)
        dedede_room = room_id(env.get_ram())
        ok_dd, fight_acts, cur_state = solve_boss_fight(
            env, factory, cur_state, label="w7_King_Dedede", max_hits=35, leg_steps=115, width=18, jobs=jobs, min_hp_raw=1
        )
        parts.append(fight_acts)
        if not ok_dd:
            snap_screen(env, cur_state, "/tmp/kb_w7_dedede_failed.png")
            return False

        # Grab Star Rod after King Dedede!
        env.em.set_state(cur_state)
        parts.append(step_frames(env, "-", 110))
        cur_state = env.em.get_state()
        rm_rod = env.get_ram().copy()
        if int(rm_rod[ADDR_WARP_STAR]) != 1 and room_id(rm_rod) == dedede_room:
            wx0 = kirby_x(rm_rod)
            arena_cx = (wx0 // 256) * 256 + 128
            r_rod = beam_search(
                cur_state,
                factory,
                eval_traverse_room,
                TRAV_CHORDS,
                system="nes",
                chunk=8,
                width=14,
                max_steps=60,
                max_per_bucket=1,
                jobs=jobs,
                user_ctx={
                    "start_room": room_id(rm_rod),
                    "start_submode": int(rm_rod[ADDR_GAME_SUBMODE]),
                    "start_door": None,
                    "forbidden_rooms": (),
                    "start_lives": int(rm_rod[ADDR_LIVES]),
                    "min_hp_raw": 1,
                    "direction": "door_sweep",
                    "target_x": arena_cx,
                    "sweep_w": 115,
                    "sweep_sign": -1 if wx0 > arena_cx else 1,
                    "stop_on_room_change": True,
                    "stop_on_star_rod": True,
                },
                dedup_scope="layer",
                early_check_every=4,
                max_wall_s=20.0,
                log_every=0,
            )
            if r_rod.final_state is not None:
                parts.append(r_rod.actions)
                cur_state = r_rod.final_state
                print(f"  [W7 Dedede] Star Rod grab found={r_rod.found} f={r_rod.frames}", flush=True)

        # Advance through Star Rod / Fountain / Nightmare escape cutscene until Nightmare Orb spawns!
        env.em.set_state(cur_state)
        for k in range(45):
            parts.append(step_frames(env, "-", 60))
            rmk = env.get_ram()
            rk = room_id(rmk)
            bhpk = int(rmk[ADDR_BOSS_HP])
            bbark = int(rmk[ADDR_BOSS_BAR_MAX])
            print(
                f"  [W7 Cutscene k={k}] room=0x{rk:02X} sub=0x{rmk[ADDR_GAME_SUBMODE]:02X} "
                f"pos=({kirby_x(rmk)},{kirby_y(rmk)}) hp={rmk[ADDR_HP]} bhp={bhpk} bbar={bbark} "
                f"ab={rmk[ADDR_ABILITY]} ws={rmk[ADDR_WARP_STAR]}",
                flush=True,
            )
            if k % 5 == 0 or (k >= 3 and rk != dedede_room and bbark != 0xFF and bhpk > 0):
                snap_screen(env, env.em.get_state(), f"/tmp/kb_w7_cut_{k:02d}.png")
            if k >= 3 and rk != dedede_room and bbark != 0xFF and bhpk > 0:
                print(f"  >>> NIGHTMARE ORB SPAWNED at k={k}! room=0x{rk:02X} bhp={bhpk} bbar={bbark}", flush=True)
                break
        cur_state = env.em.get_state()
        full_tape = np.concatenate([full_tape] + parts, axis=0)
        state = cur_state
        env.em.set_state(state)
        rm_dd = env.get_ram().copy()
        save_ckpt(
            "w7_dedede",
            full_tape,
            state,
            {
                "stage": "7-dedede",
                "frames": int(len(full_tape)),
                "room": room_id(rm_dd),
                "hp": int(rm_dd[ADDR_HP]),
                "bhp": int(rm_dd[ADDR_BOSS_HP]),
                "bbar": int(rm_dd[ADDR_BOSS_BAR_MAX]),
                "ab": int(rm_dd[ADDR_ABILITY]),
                "lives": int(rm_dd[ADDR_LIVES]),
            },
        )
        snap_screen(env, state, "/tmp/kb_w7_nightmare_start.png")
        print(f"SAVED w7_dedede ({len(full_tape)}f) room=0x{room_id(rm_dd):02X} bhp={rm_dd[ADDR_BOSS_HP]}", flush=True)

    # Phase B: Nightmare Orb (shmup phase, room 0x0F, Star Rod ab=24)!
    ck_orb = load_ckpt("w7_nightmare_orb")
    if ck_orb is not None:
        full_tape, _, meta_orb = ck_orb
        state = replay_tape_to_state(env, full_tape)
        print(f"Loaded checkpoint w7_nightmare_orb: {meta_orb}", flush=True)
    else:
        env.em.set_state(state)
        orb_room = room_id(env.get_ram())
        print(f"\n=== [FINAL PHASE 1: Nightmare Orb] room=0x{orb_room:02X} ===", flush=True)
        ok_orb, orb_acts, cur_state = solve_boss_fight(
            env,
            factory,
            state,
            label="w7_Nightmare_Orb",
            max_hits=90,
            leg_steps=95,
            width=18,
            chunk=8,
            jobs=jobs,
            min_hp_raw=7,
            chords=NIGHTMARE_ORB_CHORDS,
        )
        if not ok_orb:
            snap_screen(env, cur_state, "/tmp/kb_w7_nightmare_orb_failed.png")
            print("!!! Failed Nightmare Orb!", flush=True)
            return False

        # Grab the floating Star portal after Nightmare Orb dies before hitting Dream Land!
        parts_orb: list[np.ndarray] = [orb_acts]
        env.em.set_state(cur_state)
        rm_st = env.get_ram().copy()
        if room_id(rm_st) == orb_room:
            r_star = beam_search(
                cur_state,
                factory,
                eval_traverse_room,
                NIGHTMARE_ORB_CHORDS,
                system="nes",
                chunk=6,
                width=16,
                max_steps=80,
                max_per_bucket=1,
                jobs=jobs,
                user_ctx={
                    "start_room": orb_room,
                    "start_submode": int(rm_st[ADDR_GAME_SUBMODE]),
                    "start_door": None,
                    "forbidden_rooms": (),
                    "start_lives": int(rm_st[ADDR_LIVES]),
                    "min_hp_raw": 1,
                    "direction": "pos",
                    "target_x": 185,
                    "target_y": 100,
                    "stop_on_pos": False,
                    "stop_on_room_change": True,
                    "stop_on_star_rod": True,
                    "stop_on_warp_star": True,
                },
                dedup_scope="layer",
                early_check_every=3,
                max_wall_s=20.0,
                log_every=0,
            )
            if r_star.final_state is not None:
                parts_orb.append(r_star.actions)
                cur_state = r_star.final_state
                env.em.set_state(cur_state)
                rm_s2 = env.get_ram()
                print(
                    f"  [Orb Star Grab] found={r_star.found} f={r_star.frames} "
                    f"room=0x{room_id(rm_s2):02X} pos=({kirby_x(rm_s2)},{kirby_y(rm_s2)}) "
                    f"ws={rm_s2[ADDR_WARP_STAR]} dt={r_star.elapsed_s:.2f}s",
                    flush=True,
                )

        # Wait through Moon landing transition until Nightmare Wizard spawns!
        env.em.set_state(cur_state)
        for k in range(30):
            parts_orb.append(step_frames(env, "-", 60))
            rmk = env.get_ram()
            rk = room_id(rmk)
            bhpk = int(rmk[ADDR_BOSS_HP])
            bbark = int(rmk[ADDR_BOSS_BAR_MAX])
            print(
                f"  [Orb->Wizard k={k}] room=0x{rk:02X} sub=0x{rmk[ADDR_GAME_SUBMODE]:02X} "
                f"pos=({kirby_x(rmk)},{kirby_y(rmk)}) hp={rmk[ADDR_HP]} bhp={bhpk} bbar={bbark} ab={rmk[ADDR_ABILITY]}",
                flush=True,
            )
            if k % 4 == 0 or (rk != orb_room and bbark != 0xFF and bhpk > 0):
                snap_screen(env, env.em.get_state(), f"/tmp/kb_w7_wiz_wait_{k:02d}.png")
            if rk != orb_room and bbark != 0xFF and bhpk > 0:
                print(f"  >>> NIGHTMARE WIZARD SPAWNED at k={k}! room=0x{rk:02X} bhp={bhpk} bbar={bbark}", flush=True)
                break
        state = env.em.get_state()
        full_tape = np.concatenate([full_tape] + parts_orb, axis=0)
        rm_orb = env.get_ram().copy()
        save_ckpt(
            "w7_nightmare_orb",
            full_tape,
            state,
            {
                "stage": "7-nightmare-orb",
                "frames": int(len(full_tape)),
                "room": room_id(rm_orb),
                "hp": int(rm_orb[ADDR_HP]),
                "bhp": int(rm_orb[ADDR_BOSS_HP]),
                "bbar": int(rm_orb[ADDR_BOSS_BAR_MAX]),
                "ab": int(rm_orb[ADDR_ABILITY]),
                "lives": int(rm_orb[ADDR_LIVES]),
            },
        )
        snap_screen(env, state, "/tmp/kb_w7_wizard_start.png")
        print(f"SAVED w7_nightmare_orb ({len(full_tape)}f) room=0x{room_id(rm_orb):02X} bhp={rm_orb[ADDR_BOSS_HP]}", flush=True)

    # Phase C: Nightmare Wizard (final boss on the Moon!)
    ck_wiz = load_ckpt("w7_nightmare_wizard")
    if ck_wiz is not None:
        full_tape, _, meta_wiz = ck_wiz
        state = replay_tape_to_state(env, full_tape)
        print(f"Loaded checkpoint w7_nightmare_wizard: {meta_wiz}", flush=True)
    else:
        env.em.set_state(state)
        wiz_room = room_id(env.get_ram())
        rm_w0 = env.get_ram().copy()
        print(
            f"\n=== [FINAL PHASE 2: Nightmare Wizard] room=0x{wiz_room:02X} "
            f"hp={rm_w0[ADDR_HP]} ab={rm_w0[ADDR_ABILITY]} pos=({kirby_x(rm_w0)},{kirby_y(rm_w0)}) ===",
            flush=True,
        )
        ok_wiz, wiz_acts, cur_state = solve_nightmare_wizard(
            env,
            state,
            intro_wait=320,
            max_hits=15,
        )
        if not ok_wiz:
            print("!!! Failed Nightmare Wizard!", flush=True)
            return False

        state = cur_state
        full_tape = np.concatenate([full_tape, wiz_acts], axis=0)
        env.em.set_state(state)
        rm_w = env.get_ram().copy()
        save_ckpt(
            "w7_nightmare_wizard",
            full_tape,
            state,
            {
                "stage": "7-nightmare-wizard",
                "frames": int(len(full_tape)),
                "room": room_id(rm_w),
                "hp": int(rm_w[ADDR_HP]),
                "bhp": int(rm_w[ADDR_BOSS_HP]),
                "lives": int(rm_w[ADDR_LIVES]),
            },
        )
        print(f"SAVED w7_nightmare_wizard ({len(full_tape)}f)!", flush=True)

    # Phase D: Advance cleanly through Ending Cutscene + Staff Credits!
    env.em.set_state(state)
    end_dir = RECORDINGS_DIR / "debug_ending"
    end_dir.mkdir(parents=True, exist_ok=True)
    end_parts: list[np.ndarray] = []
    for k in range(145):
        end_parts.append(step_frames(env, "-", 120))
        rmk = env.get_ram()
        if k % 5 == 0 or k == 144:
            print(
                f"  [Ending k={k:03d} (+{(k+1)*120}f)] room=0x{room_id(rmk):04X} "
                f"sub=0x{rmk[ADDR_GAME_SUBMODE]:02X} hp={rmk[ADDR_HP]} lives={rmk[ADDR_LIVES]} "
                f"ws={rmk[ADDR_WARP_STAR]} ab={rmk[ADDR_ABILITY]}",
                flush=True,
            )
            snap_screen(env, env.em.get_state(), str(end_dir / f"kb_ending_{k:03d}.png"))
    state = env.em.get_state()
    full_tape = np.concatenate([full_tape] + end_parts, axis=0)
    save_ckpt(
        "w7_boss",
        full_tape,
        state,
        {
            "stage": "7-boss",
            "boss": "King Dedede & Nightmare",
            "frames": int(len(full_tape)),
            "ending_frames_added": int(sum(len(p) for p in end_parts)),
            "room": room_id(env.get_ram()),
        },
    )
    print(f"SAVED w7_boss ({len(full_tape)}f) — FULL GAME COMPLETED TO ENDING/CREDITS!", flush=True)
    return True


def run_world(world_num: int, jobs: int = 2) -> bool:
    """Solve all stages + boss of ``world_num`` (resuming from checkpoints)."""
    wcfg = WORLDS[world_num]
    hub_room: int = wcfg["hub"]
    num_stages: int = wcfg["stages"]
    boss_name: str = wcfg["boss"]
    boss_dirs: tuple[str, ...] = wcfg["boss_dirs"]
    next_hub: int = hub_room + 1

    factory = make_kirby_factory()
    env = make_kirby_fast_env()
    env.reset()

    try:
        # Check if this whole world is already done!
        ck_done = load_ckpt(f"w{world_num}_boss")
        if ck_done is not None:
            print(f"World {world_num} ({wcfg['name']}) already cleared: {ck_done[2]}", flush=True)
            return True

        # Find starting checkpoint (previous world boss, or w1_s1 for world 1)
        prev_ckpt = f"w{world_num - 1}_boss" if world_num > 1 else "w1_s1"
        ck0 = load_ckpt(prev_ckpt)
        assert ck0 is not None, f"Missing prerequisite checkpoint {prev_ckpt}"
        full_tape, _, meta0 = ck0
        state: bytes | None = None
        print(
            f"\n================ WORLD {world_num}: {wcfg['name']} "
            f"(hub=0x{hub_room:02X}, stages={num_stages}, start={len(full_tape)}f) ================",
            flush=True,
        )

        cleared_entries: set[int] = set()
        forbidden_door_spots: set[tuple[int, int]] = set()
        if world_num == 1:
            cleared_entries.add(0x2B)

        for s_idx in range(1, num_stages + 1):
            ck_name = f"w{world_num}_s{s_idx}"
            stg_num = f"{world_num}-{s_idx}"
            ck_s = load_ckpt(ck_name)
            if ck_s is not None:
                full_tape, _, meta_s = ck_s
                state = None
                if "entry_room" in meta_s:
                    cleared_entries.add(int(meta_s["entry_room"]))
                if "hub_pos" in meta_s:
                    forbidden_door_spots.add((int(meta_s["hub_pos"][0]), int(meta_s["hub_pos"][1])))
                if "door_spot" in meta_s:
                    forbidden_door_spots.add((int(meta_s["door_spot"][0]), int(meta_s["door_spot"][1])))
                print(f"Loaded checkpoint {ck_name}: {meta_s}", flush=True)
                continue

            if state is None:
                state = replay_tape_to_state(env, full_tape)
            env.em.set_state(state)
            rm = env.get_ram().copy()
            print(
                f"\n>>> Hub before {stg_num}: room=0x{room_id(rm):02X} "
                f"pos=({kirby_x(rm)},{kirby_y(rm)}) lives={rm[ADDR_LIVES]} hp={rm[ADDR_HP]}",
                flush=True,
            )
            snap_screen(env, state, f"/tmp/kb_hub_before_{stg_num}.png")

            ok, enter_acts, stg_state, entry_r, door_spot = find_hub_target(
                env,
                factory,
                state,
                hub_room=hub_room,
                label=stg_num,
                want_boss=False,
                cleared_entries=cleared_entries,
                forbidden_door_spots=forbidden_door_spots,
                jobs=jobs,
            )
            if not ok:
                print(f"!!! Failed to enter stage {stg_num} from Hub 0x{hub_room:02X}!", flush=True)
                return False

            snap_screen(env, stg_state, f"/tmp/kb_enter_{stg_num}_0x{entry_r:02X}.png")
            ok_s, stg_acts, state, _vis = solve_regular_stage(
                env, factory, stg_state, stage_name=stg_num, hub_room=hub_room, jobs=jobs
            )
            if not ok_s:
                print(f"!!! Stopped during {stg_num} (entry_room=0x{entry_r:02X})", flush=True)
                return False

            full_tape = np.concatenate([full_tape, enter_acts, stg_acts], axis=0)
            cleared_entries.add(entry_r)
            forbidden_door_spots.add(door_spot)
            env.em.set_state(state)
            rm = env.get_ram().copy()
            save_ckpt(
                ck_name,
                full_tape,
                state,
                {
                    "stage": stg_num,
                    "entry_room": entry_r,
                    "door_spot": list(door_spot),
                    "frames": int(len(full_tape)),
                    "hub_pos": [kirby_x(rm), kirby_y(rm)],
                    "hp": int(rm[ADDR_HP]),
                    "lives": int(rm[ADDR_LIVES]),
                },
            )
            snap_screen(env, state, f"/tmp/kb_w{world_num}_after_{stg_num}.png")
            print(
                f"SAVED {ck_name} ({len(full_tape)}f) hub_pos=({kirby_x(rm)},{kirby_y(rm)}) "
                f"hp={rm[ADDR_HP]} lives={rm[ADDR_LIVES]}",
                flush=True,
            )

        # Now enter World Boss Door!
        if state is None:
            state = replay_tape_to_state(env, full_tape)
        if world_num == 7:
            return run_fountain_of_dreams(
                env,
                factory,
                full_tape,
                state,
                hub_room=hub_room,
                cleared_entries=cleared_entries,
                forbidden_door_spots=forbidden_door_spots,
                jobs=jobs,
            )

        env.em.set_state(state)
        rm = env.get_ram().copy()
        print(
            f"\n>>> Hub before W{world_num} BOSS ({boss_name}): room=0x{room_id(rm):02X} "
            f"pos=({kirby_x(rm)},{kirby_y(rm)}) hp={rm[ADDR_HP]} lives={rm[ADDR_LIVES]}",
            flush=True,
        )
        ok_bd, b_enter, boss_st, boss_r, boss_spot = find_hub_target(
            env,
            factory,
            state,
            hub_room=hub_room,
            label=f"W{world_num}-BOSS",
            want_boss=True,
            cleared_entries=cleared_entries,
            forbidden_door_spots=forbidden_door_spots,
            jobs=jobs,
        )
        if not ok_bd:
            print(f"!!! Failed to enter W{world_num} Boss Door!", flush=True)
            return False

        ok_wb, wb_acts, state = solve_world_boss(
            env,
            factory,
            boss_st,
            world_num=world_num,
            hub_room=hub_room,
            next_hub_room=next_hub,
            boss_name=boss_name,
            boss_dirs=boss_dirs,
            jobs=jobs,
        )
        if not ok_wb:
            print(f"!!! Failed W{world_num} Boss ({boss_name})!", flush=True)
            return False

        full_tape = np.concatenate([full_tape, b_enter, wb_acts], axis=0)
        env.em.set_state(state)
        rm_f = env.get_ram().copy()
        save_ckpt(
            f"w{world_num}_boss",
            full_tape,
            state,
            {
                "stage": f"{world_num}-boss",
                "boss": boss_name,
                "boss_room": boss_r,
                "frames": int(len(full_tape)),
                "next_hub_room": room_id(rm_f),
                "hub_pos": [kirby_x(rm_f), kirby_y(rm_f)],
                "hp": int(rm_f[ADDR_HP]),
                "lives": int(rm_f[ADDR_LIVES]),
            },
        )
        print(
            f"SAVED w{world_num}_boss ({len(full_tape)}f) -> next_hub=0x{room_id(rm_f):02X} "
            f"hp={rm_f[ADDR_HP]} lives={rm_f[ADDR_LIVES]}",
            flush=True,
        )
        return True
    finally:
        env.close()


def finalize_m7(jobs: int = 2, max_frames: int = 388200) -> dict[str, Any]:
    """Verify full cold power-on tape via finalize_nes_m7 (dual-core parity, ending PNGs, manifest)."""
    ck_final = load_ckpt("w7_boss")
    if ck_final is None:
        raise FileNotFoundError("Missing w7_boss checkpoint; run --world 7 first.")
    full_tape, _, _ = ck_final
    if max_frames > 0 and len(full_tape) > max_frames:
        full_tape = np.ascontiguousarray(full_tape[:max_frames], dtype=np.int8)

    split_specs: list[tuple[str, str]] = [
        ("Stage 1-1 Clear", "w1_s1"),
        ("World 1 Clear (Whispy Woods)", "w1_boss"),
        ("World 2 Clear (Paint Roller)", "w2_boss"),
        ("World 3 Clear (Mr. Shine & Mr. Bright)", "w3_boss"),
        ("World 4 Clear (Kracko)", "w4_boss"),
        ("World 5 Clear (Heavy Mole)", "w5_boss"),
        ("World 6 Clear (Meta Knight)", "w6_boss"),
        ("World 7 Stages Clear (7-1..7-6)", "w7_s6"),
        ("King Dedede Defeated", "w7_dedede"),
        ("Nightmare Orb Defeated", "w7_nightmare_orb"),
        ("Nightmare Wizard Defeated", "w7_nightmare_wizard"),
    ]
    splits: list[dict[str, Any]] = []
    for label, ck_name in split_specs:
        js = CKPT_DIR / f"{ck_name}.json"
        if js.exists():
            m = json.loads(js.read_text(encoding="utf-8"))
            f_idx = int(m["frames"])
            splits.append(
                {
                    "name": label,
                    "checkpoint": ck_name,
                    "frame": f_idx,
                    "duration_s": round(f_idx / 60.0, 2),
                }
            )
    splits.append(
        {
            "name": "Ending / Staff Credits / THE END",
            "checkpoint": "w7_boss",
            "frame": int(len(full_tape)),
            "duration_s": round(len(full_tape) / 60.0, 2),
        }
    )

    def _ending_summary(ram: bytes) -> dict[str, Any]:
        return {
            "room": room_id(ram),
            "submode": int(ram[ADDR_GAME_SUBMODE]),
            "hp": int(ram[ADDR_HP]),
            "lives": int(ram[ADDR_LIVES]),
            "ability": int(ram[ADDR_ABILITY]),
            "warp_star": int(ram[ADDR_WARP_STAR]),
            "ending_complete": is_ending_complete(ram),
        }

    wiz_frame = 375158
    js_wiz = CKPT_DIR / "w7_nightmare_wizard.json"
    if js_wiz.exists():
        wiz_frame = int(json.loads(js_wiz.read_text(encoding="utf-8"))["frames"])

    manifest = finalize_nes_m7(
        game_slug="kirby_adventure",
        game_id=GAME,
        game_dir=GAME_DIR,
        actions=full_tape,
        ending_predicate=is_ending_complete,
        splits=splits,
        ending_summary_fn=_ending_summary,
        screenshot_frames={"staff_credits.png": wiz_frame + 7320},
        extra_manifest={
            "route": (
                "Full Any% Worlds 1-7 (Vegetable Valley -> Ice Cream Island -> "
                "Butter Building -> Grape Garden -> Yogurt Yard -> Orange Ocean -> "
                "Rainbow Resort -> Fountain of Dreams: King Dedede, Nightmare Orb, "
                "Nightmare Wizard -> Staff Credits & THE END)"
            ),
            "worlds_cleared": 7,
            "final_boss_cleared": "King Dedede -> Nightmare Orb -> Nightmare Wizard",
        },
        verify_dual_core=True,
        replay_jobs=max(1, min(2, int(jobs))),
    )
    print(json.dumps(manifest, indent=2), flush=True)
    return manifest


def main() -> None:
    global CKPT_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument("--world", type=int, default=0, help="Run a specific world 1..7")
    parser.add_argument("--all", action="store_true", help="Run Worlds 1..7 sequentially")
    parser.add_argument("--finalize", action="store_true", help="Finalize verified M7 tape, manifest, PNGs & dual-core replay")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--ckpt-dir", type=Path, default=CKPT_DIR)
    args = parser.parse_args()
    CKPT_DIR = args.ckpt_dir
    if args.all:
        for w in range(1, 8):
            if not run_world(w, jobs=args.jobs):
                break
    elif args.world > 0:
        run_world(args.world, jobs=args.jobs)
    if args.finalize:
        finalize_m7(jobs=args.jobs)


if __name__ == "__main__":
    main()
