"""Clean cold power-on campaign solver for Teenage Mutant Ninja Turtles (NES).

Synthesizes a 100% legal 9-button NES controller tape from cold power-on
(``retro.State.NONE``; 0 RAM writes, 0 mid-run loads) using our reactive
``tmnt_i.policy`` + ``retro_harness.search.policy_beam_search`` with
checkpointing after every major split.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Sequence

os.environ.setdefault("PYGLET_HEADLESS", "1")

import numpy as np

from retro_harness.fastcore.nes import make_nes_env
from retro_harness.nes import nes_action, nes_idle_action
from retro_harness.nes_campaign import dump_stall_png, finalize_nes_m7
from retro_harness.search import (
    NesFastFactory,
    _row_to_mask,
    policy_beam_search,
)
from tmnt_i.menus import boot_to_level1_script
from tmnt_i.paths import GAME_DIR, INTEGRATION, RECORDINGS_DIR
from tmnt_i.policy import (
    BOSS_CHORDS,
    LADDER_CHORDS,
    OVERWORLD_CHORDS,
    ROPE_CHORDS,
    SIDESCROLL_CHORDS,
    SWIM_CHORDS,
    VAN_CHORDS,
    dedup_key,
    eval_segment,
    reactive_policy,
)
from tmnt_i.routes import (
    A3_BLDG_A_SEGS,
    A3_BLDG_J_SEGS,
    A3_BLDG_L_SEGS,
    A3_VAN_LEGS,
)
from tmnt_i.routes_late import (
    A4_END_SEGS,
    A4_MID_SEGS,
    A4_R250_POST,
    A4_R250_SEGS,
)
from tmnt_i.routes_final import A5_TO_R183_SEGS
from tmnt_i.ram import (
    ADDR_AREA,
    ADDR_BOSS_HP,
    ADDR_DAM_BOMBS,
    ADDR_IN_VAN,
    ADDR_MISSILES,
    ADDR_MODE_59,
    ADDR_PAUSE_FLAG,
    ADDR_PLAYER_X,
    ADDR_PLAYER_Y,
    ADDR_ROOM,
    ADDR_ROPES,
    TURTLE_DON,
    TURTLE_LEO,
    TURTLE_MIKE,
    TURTLE_RAPH,
    active_turtle,
    dam_bombs_defused,
    ending_summary,
    is_ending_or_credits,
    is_paused,
    read_world_pos,
    total_hp,
    turtle_hps,
)

ROM_PATH = GAME_DIR / "custom_integrations" / INTEGRATION / "rom.nes"
CHECKPOINT_DIR = RECORDINGS_DIR / "checkpoints"

_CHORDS_BY_MODE: dict[str, tuple[str, ...]] = {
    "overworld": OVERWORLD_CHORDS,
    "van": VAN_CHORDS,
    "sidescroll": SIDESCROLL_CHORDS,
    "ladder": LADDER_CHORDS,
    "swim": SWIM_CHORDS,
    "boss": BOSS_CHORDS,
}


def _row(btn: str | None = None) -> np.ndarray:
    if not btn or btn == "-":
        return np.asarray(nes_idle_action(), dtype=np.int8)
    return np.asarray(nes_action(*btn.split("+")), dtype=np.int8)


def _step_rows(env: Any, rows: Sequence[np.ndarray]) -> np.ndarray:
    if not rows:
        return np.zeros((0, 9), dtype=np.int8)
    arr = np.asarray(rows, dtype=np.int8)
    masks = np.array([_row_to_mask(r) for r in arr], dtype=np.uint16)
    env.em.run_masks(masks, len(masks))
    return arr


def _status_str(ram: bytes | memoryview) -> str:
    wx, wy = read_world_pos(ram)
    return (
        f"A{int(ram[ADDR_AREA])+1} R{int(ram[ADDR_ROOM])} m59={int(ram[ADDR_MODE_59])} "
        f"w=({wx},{wy}) p=({int(ram[ADDR_PLAYER_X])},{int(ram[ADDR_PLAYER_Y])}) "
        f"t={active_turtle(ram)} hp={list(turtle_hps(ram))} b5={int(ram[ADDR_BOSS_HP])} "
        f"bombs={dam_bombs_defused(ram)} mis={int(ram[ADDR_MISSILES])} rope={int(ram[ADDR_ROPES])}"
    )


def save_checkpoint(name: str, state: bytes, actions: np.ndarray, ram: bytes | memoryview) -> None:
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    (CHECKPOINT_DIR / f"{name}.state").write_bytes(state)
    np.savez_compressed(CHECKPOINT_DIR / f"{name}.npz", actions=np.asarray(actions, dtype=np.int8))
    meta = {
        "name": name,
        "frames": int(len(actions)),
        "area": int(ram[ADDR_AREA]),
        "room": int(ram[ADDR_ROOM]),
        "world_pos": list(read_world_pos(ram)),
        "active_turtle": active_turtle(ram),
        "turtle_hps": list(turtle_hps(ram)),
        "dam_bombs": dam_bombs_defused(ram),
        "missiles": int(ram[ADDR_MISSILES]),
        "ropes": int(ram[ADDR_ROPES]),
    }
    (CHECKPOINT_DIR / f"{name}.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[ckpt] saved {name} @ f={len(actions)} | {_status_str(ram)}", flush=True)


def load_checkpoint(name: str) -> tuple[bytes, np.ndarray] | None:
    st_p = CHECKPOINT_DIR / f"{name}.state"
    npz_p = CHECKPOINT_DIR / f"{name}.npz"
    if not (st_p.is_file() and npz_p.is_file()):
        return None
    state = st_p.read_bytes()
    actions = np.asarray(np.load(npz_p)["actions"], dtype=np.int8)
    print(f"[ckpt] loaded {name} @ f={len(actions)}", flush=True)
    return state, actions


def settle_state(
    state: bytes,
    *,
    max_frames: int = 240,
    min_frames: int = 4,
    stop_fn: Callable[[bytes | memoryview], bool] | None = None,
) -> tuple[bytes, np.ndarray, bytes]:
    """Step idle frames through room/area fade transitions until controllable."""
    env = make_nes_env(ROM_PATH, render=False, audio=False)
    try:
        env.em.set_state(state)
        idle = _row("-")
        rows: list[np.ndarray] = []
        for i in range(max_frames):
            env.em.step_mask(0)
            rows.append(idle)
            ram = env.read_ram()
            if i + 1 < min_frames:
                continue
            if stop_fn is not None:
                if stop_fn(ram):
                    break
            else:
                m59 = int(ram[ADDR_MODE_59])
                px = int(ram[ADDR_PLAYER_X])
                py = int(ram[ADDR_PLAYER_Y])
                if m59 in (2, 4, 6) and (px != 0 or py != 0) and not is_paused(ram):
                    break
        out_state = env.em.get_state()
        out_ram = bytes(env.read_ram())
        return out_state, np.asarray(rows, dtype=np.int8), out_ram
    finally:
        env.close()


def switch_turtle_clean(state: bytes, target: int) -> tuple[bytes, np.ndarray, bytes]:
    """Deterministically switch active turtle via the legal START pause menu."""
    env = make_nes_env(ROM_PATH, render=False, audio=False)
    try:
        env.em.set_state(state)
        ram = env.read_ram()
        if active_turtle(ram) == target:
            return state, np.zeros((0, 9), dtype=np.int8), bytes(ram)
        if int(ram[0x0077 + target]) <= 0:
            raise RuntimeError(f"switch_turtle_clean: target turtle {target} has 0 HP")

        rows: list[np.ndarray] = []
        idle = _row("-")
        start_row = _row("START")
        down_row = _row("DOWN")
        up_row = _row("UP")

        def step(r: np.ndarray, n: int = 1) -> bytes | memoryview:
            m = _row_to_mask(r)
            for _ in range(n):
                env.em.step_mask(m)
                rows.append(r)
            return env.read_ram()

        # Open pause menu (retry START pulse if needed)
        for _attempt in range(4):
            step(idle, 4)
            step(start_row, 2)
            for _ in range(55):
                ram = step(idle, 1)
                if is_paused(ram):
                    break
            if is_paused(ram):
                break
        if not is_paused(ram):
            raise RuntimeError(f"switch_turtle_clean: failed to open pause menu ({_status_str(ram)})")

        # Move cursor with DOWN (or UP) until active_turtle == target
        step(idle, 8)
        for _ in range(10):
            cur = active_turtle(ram)
            if cur == target:
                break
            btn = up_row if ((cur - target) % 4 == 1) else down_row
            step(btn, 2)
            ram = step(idle, 10)

        if active_turtle(ram) != target:
            raise RuntimeError(
                f"switch_turtle_clean: could not select turtle {target}, got {active_turtle(ram)}"
            )

        # Exit pause menu with START and settle back to gameplay
        for _exit_try in range(3):
            step(start_row, 2)
            for _ in range(60):
                ram = step(idle, 1)
                if not is_paused(ram):
                    break
            if not is_paused(ram):
                break
        if is_paused(ram):
            raise RuntimeError(f"switch_turtle_clean: failed to exit pause menu ({_status_str(ram)})")
        step(idle, 16)
        return env.em.get_state(), np.asarray(rows, dtype=np.int8), bytes(env.read_ram())
    finally:
        env.close()


def boot_cold_power_on() -> tuple[bytes, np.ndarray, bytes]:
    """Cold power-on boot from ``env.reset()`` to controllable Area 1 overworld."""
    env = make_nes_env(ROM_PATH, render=False, audio=False)
    try:
        env.reset()
        rows: list[np.ndarray] = []
        for fa in boot_to_level1_script():
            r = np.asarray(fa.action, dtype=np.int8)
            env.em.step_mask(_row_to_mask(r))
            rows.append(r)
            ram = env.read_ram()
            if (
                int(ram[ADDR_AREA]) == 0
                and int(ram[ADDR_ROOM]) == 16
                and int(ram[0x0077]) == 128
                and int(ram[ADDR_MODE_59]) == 2
            ):
                break
        # Let Area 1 intro fade complete (~45 frames) until START/movement is live
        idle = _row("-")
        for _ in range(45):
            env.em.step_mask(0)
            rows.append(idle)
        return env.em.get_state(), np.asarray(rows, dtype=np.int8), bytes(env.read_ram())
    finally:
        env.close()


def run_segment(
    state: bytes,
    name: str,
    ctx: dict[str, Any],
    *,
    width: int = 10,
    chunk: int = 8,
    max_steps: int = 120,
    max_wall_s: float = 45.0,
    stall_steps: int = 40,
    chords: Sequence[str] | None = None,
    jobs: int = 1,
) -> tuple[bytes, np.ndarray, bytes]:
    """Run ``policy_beam_search`` on one segment; dump a stall PNG on failure."""
    mode = ctx.get("mode", "sidescroll")
    if chords is not None:
        override_chords = tuple(chords)
    elif ctx.get("use_rope"):
        override_chords = ROPE_CHORDS
    else:
        override_chords = _CHORDS_BY_MODE[mode]
    factory = NesFastFactory(rom_path=str(ROM_PATH), render=False, audio=False)

    t0 = time.monotonic()
    res = policy_beam_search(
        state,
        factory,
        reactive_policy,
        eval_segment,
        override_chords,
        system="nes",
        chunk=chunk,
        width=width,
        max_steps=max_steps,
        jobs=max(1, int(jobs)),
        user_ctx=ctx,
        early_check_every=2,
        stop_on_first=True,
        max_per_bucket=2,
        max_wall_s=max_wall_s,
        stall_steps=stall_steps,
        log_every=15,
        dedup_fn=dedup_key,
        dedup_scope="layer",
    )

    best_st = res.final_state if res.final_state is not None else state
    env = make_nes_env(ROM_PATH, render=False, audio=False)
    try:
        env.em.set_state(best_st)
        ram = bytes(env.read_ram())
    finally:
        env.close()

    print(
        f"[seg:{name}] found={res.found} reason={res.stop_reason} f={res.frames} "
        f"steps={res.steps_run} sim={res.total_frames_simulated} dt={time.monotonic()-t0:.1f}s | {_status_str(ram)}",
        flush=True,
    )
    if not res.found:
        png = RECORDINGS_DIR / f"debug_{name}.png"
        (RECORDINGS_DIR / f"debug_{name}.state").write_bytes(best_st)
        dump_stall_png(ROM_PATH, best_st, png)
        raise RuntimeError(f"Segment '{name}' failed ({res.stop_reason}); stall PNG saved to {png}")

    return best_st, np.asarray(res.actions, dtype=np.int8), ram


def _append(actions: np.ndarray, chunk_arr: np.ndarray) -> np.ndarray:
    if len(chunk_arr) == 0:
        return actions
    if len(actions) == 0:
        return chunk_arr.copy()
    return np.concatenate([actions, chunk_arr], axis=0)


# ---------------------------------------------------------------------------
# Campaign Splits (Areas 1..6)
# ---------------------------------------------------------------------------

def solve_area1(jobs: int = 1) -> tuple[bytes, np.ndarray]:
    from tmnt_i.solve_a1 import solve_area1 as _impl
    return _impl(jobs=jobs)


def solve_area2(state: bytes, actions: np.ndarray, jobs: int = 1) -> tuple[bytes, np.ndarray]:
    from tmnt_i.solve_a2 import solve_area2 as _impl
    return _impl(state, actions, jobs=jobs)


def run_chain(
    state: bytes,
    actions: np.ndarray,
    segs: Sequence[tuple[str, dict[str, Any], dict[str, Any]]],
    *,
    jobs: int = 1,
    settle_rooms: bool = True,
) -> tuple[bytes, np.ndarray, bytes]:
    """Execute a declarative sequence of ``(name, ctx, kwargs)`` segments."""
    ram = b""
    for name, ctx, kw in segs:
        if "switch_turtle" in ctx:
            state, sw, ram = switch_turtle_clean(state, int(ctx["switch_turtle"]))
            actions = _append(actions, sw)
        state, act, ram = run_segment(state, name, ctx, jobs=jobs, **kw)
        actions = _append(actions, act)
        if ctx.get("wait_5e_zero"):
            state, w_act, ram = settle_state(
                state,
                max_frames=240,
                min_frames=4,
                stop_fn=lambda r: int(r[0x005E]) == 0 and int(r[0x00B0]) == 0,
            )
            actions = _append(actions, w_act)
        if settle_rooms and ctx.get("goal_type") == "room":
            state, s_act, ram = settle_state(state)
            actions = _append(actions, s_act)
    return state, actions, ram


def solve_area3(state: bytes, actions: np.ndarray, jobs: int = 1) -> tuple[bytes, np.ndarray]:
    """Area 3 (NYC / Party Wagon): Missiles -> Van barricades -> Building J/K -> Building L -> Mecha Turtle -> Area 4."""
    # Split 7: Settle post-Dam cutscene -> Donatello -> Building A (Missiles) -> R26
    ckpt = load_checkpoint("a3_missiles")
    if ckpt is not None:
        state, actions = ckpt
    else:
        state, act, ram = settle_state(
            state,
            max_frames=4600,
            stop_fn=lambda r: int(r[ADDR_AREA]) == 2 and int(r[ADDR_ROOM]) == 26 and int(r[ADDR_MODE_59]) == 2,
        )
        actions = _append(actions, act)
        state, act2, ram = settle_state(state, max_frames=35, min_frames=20)
        actions = _append(actions, act2)
        state, sw, ram = switch_turtle_clean(state, TURTLE_DON)
        actions = _append(actions, sw)
        state, actions, ram = run_chain(state, actions, A3_BLDG_A_SEGS, jobs=jobs)
        save_checkpoint("a3_missiles", state, actions, ram)

    # Split 8a: Party Wagon drive across NYC blasting barricades -> enter Building J (R228)
    ckpt = load_checkpoint("a3_van_j")
    if ckpt is not None:
        state, actions = ckpt
    else:
        state, actions, ram = run_chain(state, actions, A3_VAN_LEGS, jobs=jobs)
        save_checkpoint("a3_van_j", state, actions, ram)

    # Split 8b: Building J / Sewer (R228) -> Overworld R26 (use Raph 32 HP to keep Don safe)
    ckpt = load_checkpoint("a3_j_k")
    if ckpt is not None:
        state, actions = ckpt
    else:
        state, sw, ram = switch_turtle_clean(state, TURTLE_RAPH)
        actions = _append(actions, sw)
        state, actions, ram = run_chain(state, actions, A3_BLDG_J_SEGS, jobs=jobs)
        save_checkpoint("a3_j_k", state, actions, ram)

    # Split 9: Building L (R242) -> Mecha Turtle (2 phases) -> Splinter -> Area 4
    ckpt = load_checkpoint("a3_mecha")
    if ckpt is not None:
        state, actions = ckpt
    else:
        b_ckpt = load_checkpoint("a3_r242_boss")
        if b_ckpt is not None:
            state, actions = b_ckpt
        else:
            state, actions, ram = run_chain(state, actions, A3_BLDG_L_SEGS, jobs=jobs)
            save_checkpoint("a3_r242_boss", state, actions, ram)

        # Mecha Turtle Phase 1 + Phase 2 (wait for Phase 2 spawn if b5 drops to 0 then refills)
        for phase in range(2):
            state, act, ram = run_segment(
                state,
                f"a3_boss_mecha_p{phase + 1}",
                {
                    "mode": "boss",
                    "goal_type": "boss_kill",
                    "boss_zero_wins": True,
                    "allowed_area": 2,
                    "allowed_room": 242,
                    "init_boss_hp": 96,
                    "ideal_dist": 38,
                    "min_alive": 4,
                    "min_don_hp": 1,
                    "hp_weight": 4.0 if phase == 0 else 10.0,
                },
                width=12,
                chunk=6,
                max_steps=160,
                jobs=jobs,
            )
            actions = _append(actions, act)
            if phase == 0:
                state, act, ram = settle_state(
                    state, max_frames=90, min_frames=20, stop_fn=lambda r: int(r[ADDR_BOSS_HP]) >= 32
                )
                actions = _append(actions, act)
                if int(ram[ADDR_BOSS_HP]) < 16:
                    break

        # Settle through automatic Splinter rescue cutscene into Area 4 Overworld (area==3, room==53)
        state, act, ram = settle_state(
            state,
            max_frames=2000,
            stop_fn=lambda r: int(r[ADDR_AREA]) == 3 and int(r[ADDR_ROOM]) == 53 and int(r[ADDR_MODE_59]) == 2,
        )
        actions = _append(actions, act)
        state, act2, ram = settle_state(state, max_frames=35, min_frames=20)
        actions = _append(actions, act2)
        save_checkpoint("a3_mecha", state, actions, ram)

    return state, actions


def solve_area4(state: bytes, actions: np.ndarray, jobs: int = 1) -> tuple[bytes, np.ndarray]:
    """Area 4 (JFK Airport): Underpass #1 (Ropes) -> Underpasses -> Giant Mouser -> Area 5."""
    ckpt = load_checkpoint("a4_r250")
    if ckpt is not None:
        state, actions = ckpt
    else:
        g_ckpt = load_checkpoint("a4_r250_gap1")
        if g_ckpt is not None:
            state, actions = g_ckpt
        else:
            state, actions, ram = run_chain(state, actions, A4_R250_SEGS, jobs=jobs)
            save_checkpoint("a4_r250_gap1", state, actions, ram)
        state, actions, ram = run_chain(state, actions, A4_R250_POST, jobs=jobs)
        save_checkpoint("a4_r250", state, actions, ram)

    ckpt = load_checkpoint("a4_mid")
    if ckpt is not None:
        state, actions = ckpt
    else:
        state, actions, ram = run_chain(state, actions, A4_MID_SEGS, jobs=jobs)
        save_checkpoint("a4_mid", state, actions, ram)

    ckpt = load_checkpoint("a4_mouser")
    if ckpt is not None:
        state, actions = ckpt
    else:
        m_ckpt = load_checkpoint("a4_mouser_room")
        if m_ckpt is not None:
            state, actions = m_ckpt
        else:
            state, actions, ram = run_chain(state, actions, A4_END_SEGS, jobs=jobs)
            save_checkpoint("a4_mouser_room", state, actions, ram)

        # Giant Mouser (R99, b5=144): switch to Mike (melee, no boomerang override),
        # settle onto floor and position under the bulb (x~115), then jump-attack mouth core.
        state, sw, ram = switch_turtle_clean(state, TURTLE_MIKE)
        actions = _append(actions, sw)
        state, act, ram = settle_state(
            state,
            max_frames=140,
            min_frames=90,
            stop_fn=lambda r: int(r[ADDR_BOSS_HP]) >= 100 and int(r[ADDR_PLAYER_Y]) >= 156,
        )
        actions = _append(actions, act)
        state, act, ram = run_segment(
            state,
            "a4_mouser_pos",
            {
                "mode": "sidescroll",
                "goal_type": "pos",
                "allowed_area": 3,
                "allowed_room": 99,
                "goal_pos": (116, 156),
                "tol_x": 4,
                "tol_y": 8,
                "attack_enemies": False,
                "min_alive": 4,
                "min_don_hp": 1,
                "hp_weight": 8.0,
                "wps": [(28, 156), (116, 156)],
            },
            width=4,
            chunk=8,
            max_steps=30,
            max_wall_s=20.0,
            chords=("R", "L", "-"),
            jobs=jobs,
        )
        actions = _append(actions, act)
        state, act, ram = run_segment(
            state,
            "a4_boss_mouser",
            {
                "mode": "boss",
                "goal_type": "boss_kill",
                "boss_zero_wins": True,
                "allowed_area": 3,
                "allowed_room": 99,
                "init_boss_hp": 144,
                "perch": (116, 110),
                "min_alive": 4,
                "min_don_hp": 1,
                "hp_weight": 8.0,
            },
            width=28,
            chunk=6,
            max_steps=460,
            max_wall_s=45.0,
            stall_steps=200,
            chords=("A", "A+B/A/A", "A/A/B", "R", "L", "R+A", "L+A", "B/-", "-"),
            jobs=jobs,
        )
        actions = _append(actions, act)
        # Giant Mouser leaves a mini-mouser in slot 6; $5E/$B0 stay locked until slot 6 is defeated too.
        state, act, ram = run_segment(
            state,
            "a4_mouser_cleanup",
            {
                "mode": "sidescroll",
                "goal_type": "boss_slots_zero",
                "boss_slots": (5, 6, 7, 8),
                "allowed_area": 3,
                "allowed_room": 99,
                "init_boss_hp": 16,
                "min_alive": 4,
                "min_don_hp": 1,
                "hp_weight": 8.0,
            },
            width=12,
            chunk=8,
            max_steps=80,
            max_wall_s=30.0,
            chords=("R+A", "L+A", "R+B/R", "L+B/L", "R", "L", "B/-", "-"),
            jobs=jobs,
        )
        actions = _append(actions, act)
        state, act, ram = settle_state(
            state,
            max_frames=240,
            min_frames=4,
            stop_fn=lambda r: int(r[0x005E]) == 0 and int(r[0x00B0]) == 0,
        )
        actions = _append(actions, act)
        state, act, ram = settle_state(
            state,
            max_frames=2600,
            stop_fn=lambda r: int(r[ADDR_AREA]) == 4 and int(r[ADDR_ROOM]) == 71 and int(r[ADDR_MODE_59]) == 2,
        )
        actions = _append(actions, act)
        state, act2, ram = settle_state(state, max_frames=35, min_frames=20)
        actions = _append(actions, act2)
        if int(ram[ADDR_AREA]) != 4 or int(ram[ADDR_ROOM]) != 71:
            raise RuntimeError(f"Expected Area 5 R71 after Giant Mouser, got {_status_str(ram)}")
        save_checkpoint("a4_mouser", state, actions, ram)

    return state, actions


def solve_area5(state: bytes, actions: np.ndarray, jobs: int = 1) -> tuple[bytes, np.ndarray]:
    """Area 5 (Night Base): SW tunnel (m5d=4) -> Technodrome Exterior (R183) -> Area 6 R186."""
    ckpt = load_checkpoint("a5_technodrome")
    if ckpt is not None:
        return ckpt

    r_ckpt = load_checkpoint("a5_r183_boss")
    if r_ckpt is not None:
        state, actions = r_ckpt
    else:
        state, actions, ram = run_chain(state, actions, A5_TO_R183_SEGS, jobs=jobs)
        state, act, ram = settle_state(
            state,
            max_frames=160,
            min_frames=100,
            stop_fn=lambda r: int(r[ADDR_BOSS_HP]) >= 100 and int(r[ADDR_PLAYER_Y]) >= 156,
        )
        actions = _append(actions, act)
        save_checkpoint("a5_r183_boss", state, actions, ram)

    state, act, ram = run_segment(
        state,
        "a5_r183_approach",
        {
            "mode": "sidescroll",
            "goal_type": "pos",
            "allowed_area": 4,
            "allowed_room": 183,
            "goal_pos": (320, 68),
            "tol_x": 36,
            "tol_y": 36,
            "min_alive": 4,
            "min_don_hp": 1,
            "hp_weight": 6.0,
            "wps": [(171, 156), (224, 156), (262, 156), (284, 125), (300, 90), (322, 61)],
        },
        width=28,
        chunk=6,
        max_steps=200,
        max_wall_s=30.0,
        jobs=jobs,
    )
    actions = _append(actions, act)
    state, act, ram = run_segment(
        state,
        "a5_r183_eye_pos",
        {
            "mode": "sidescroll",
            "goal_type": "pos",
            "allowed_area": 4,
            "allowed_room": 183,
            "goal_pos": (390, 70),
            "tol_x": 32,
            "tol_y": 32,
            "min_alive": 4,
            "min_don_hp": 1,
            "hp_weight": 6.0,
            "wps": [(329, 95), (349, 70), (390, 70)],
        },
        width=24,
        chunk=6,
        max_steps=120,
        max_wall_s=25.0,
        jobs=jobs,
    )
    actions = _append(actions, act)
    state, act, ram = run_segment(
        state,
        "a5_boss_eye",
        {
            "mode": "boss",
            "goal_type": "boss_kill",
            "boss_zero_wins": True,
            "allowed_area": 4,
            "allowed_room": 183,
            "target_area": 5,
            "init_boss_hp": 128,
            "min_alive": 4,
            "min_don_hp": 1,
            "hp_weight": 8.0,
        },
        width=20,
        chunk=6,
        max_steps=420,
        max_wall_s=45.0,
        stall_steps=160,
        chords=("R", "L", "A", "A+B/A/A", "R+A", "L+A", "R+B/R", "L+B/L", "B/-", "-"),
        jobs=jobs,
    )
    actions = _append(actions, act)
    # Settle through automatic Technodrome explosion + April cutscene into Area 6 R186.
    state, act, ram = settle_state(
        state,
        max_frames=2200,
        stop_fn=lambda r: int(r[ADDR_AREA]) == 5 and int(r[ADDR_ROOM]) == 186 and int(r[ADDR_MODE_59]) in (4, 6),
    )
    actions = _append(actions, act)
    state, act2, ram = settle_state(state, max_frames=35, min_frames=20)
    actions = _append(actions, act2)
    if int(ram[ADDR_AREA]) != 5 or int(ram[ADDR_ROOM]) != 186:
        raise RuntimeError(f"Expected Area 6 R186 after Technodrome, got {_status_str(ram)}")
    save_checkpoint("a5_technodrome", state, actions, ram)
    return state, actions


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean cold power-on TMNT (NES) solver")
    parser.add_argument("--jobs", type=int, default=1, help="Worker processes (default 1)")
    parser.add_argument("--up-to", type=str, default="a1", choices=("a1", "a2", "a3", "a4", "a5", "a6", "all"))
    args = parser.parse_args()
    jobs = max(1, int(args.jobs))

    state, actions = solve_area1(jobs=jobs)
    if args.up_to in ("a2", "a3", "a4", "a5", "a6", "all"):
        state, actions = solve_area2(state, actions, jobs=jobs)
    if args.up_to in ("a3", "a4", "a5", "a6", "all"):
        state, actions = solve_area3(state, actions, jobs=jobs)
    if args.up_to in ("a4", "a5", "a6", "all"):
        state, actions = solve_area4(state, actions, jobs=jobs)
    if args.up_to in ("a5", "a6", "all"):
        state, actions = solve_area5(state, actions, jobs=jobs)
    print(f"Reached end of requested stage '{args.up_to}' @ f={len(actions)}", flush=True)


if __name__ == "__main__":
    main()
