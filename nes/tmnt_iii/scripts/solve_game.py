"""Full-game Clean cold power-on solver for TMNT III: The Manhattan Project (NES).

Chains verified checkpoints from cold power-on (``retro.State.NONE``, 0 RAM
writes, 0 mid-run state loads in the final tape, no Konami Option Menu code)
across all 15 internal scenes (0..14) through Super Shredder into the Ending
Cutscene & Staff Credits.

Usage:
    RETRO_MAX_JOBS=2 QT_QPA_PLATFORM=offscreen PYGLET_HEADLESS=1 \\
      uv run python nes/tmnt_iii/scripts/solve_game.py --through 14 --jobs 2 --verify
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYGLET_HEADLESS", "1")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from retro_harness.nes_campaign import dump_stall_png, finalize_nes_m7
from tmnt_iii.paths import GAME, GAME_DIR, RECORDINGS_DIR
from tmnt_iii.policy import reactive_policy
from tmnt_iii.ram import (
    ADDR_GAME_MODE,
    ADDR_SCENE,
    SCENE_NAMES,
    find_boss,
    is_ending_cutscene,
    is_ending_or_credits,
    is_player_dying,
    read_boss_hp,
    read_entities,
    snap_ram,
)
from tmnt_iii.solver import (
    BOSS_OVERRIDES,
    SURF_OVERRIDES,
    WAVE_OVERRIDES,
    advance_idle,
    build_boot_tape,
    eval_boss,
    eval_stage,
    load_checkpoint,
    make_tmnt3_factory,
    make_tmnt3_fast_env,
    rom_path,
    run_segment,
    save_checkpoint,
)

CKPT_DIR = RECORDINGS_DIR / "checkpoints"
STALL_DIR = RECORDINGS_DIR / "stalls"

# Scene specifications: (scene_id, ckpt_name, style)
# Styles:
#   "wave_boss"      -> scroll/waves until boss spawns (slot 8) -> defeat boss -> next scene
#   "two_boss"       -> scroll -> mid-boss -> scroll -> end-boss -> next scene (e.g., Bridge Slash+Bebop)
#   "wave"           -> scroll/waves until scene advances (no slot-8 boss)
#   "surf"           -> Scene 1 Ocean Surfboard auto-scroller
#   "elevator"       -> Scene 10 Skyscraper vertical auto-scroller
#   "boss_only"      -> arena scene (Shredder, etc.)
#   "final_boss"     -> Scene 14 Super Shredder -> Ending Cutscene -> Staff Credits
SCENE_SPECS: list[tuple[int, str, str]] = [
    (0, "s00_beach_rocksteady", "wave_boss"),
    (1, "s01_ocean_surf", "surf"),
    (2, "s02_battleship_groundchuck", "wave_boss"),
    (3, "s03_bridge_slash_bebop", "two_boss"),
    (4, "s04_manhattan_ruins", "wave"),
    (5, "s05_underground_dirtbag", "wave_boss"),
    (6, "s06_sewer1_mother_mouser", "wave_boss"),
    (7, "s07_sewer2_leatherhead", "wave_boss"),
    (8, "s08_techno1_rahzar", "wave_boss"),
    (9, "s09_techno2_shredder", "boss_only"),
    (10, "s10_elevator", "elevator"),
    (11, "s11_rooftop_tokka", "wave_boss"),
    (12, "s12_ship1_mother_mouser2", "wave_boss"),
    (13, "s13_ship2_krang", "two_boss"),
    (14, "s14_final_super_shredder", "final_boss"),
]


def apply_actions(
    env: Any, start_state: bytes, actions: np.ndarray
) -> tuple[bytes, dict[str, int]]:
    """Replay ``actions`` from ``start_state`` on ``env`` and return ``(end_state, snap)``."""
    if env.em.set_state(start_state) is False:
        raise RuntimeError("apply_actions: set_state failed")
    for row in actions:
        env.step(row)
    return env.em.get_state(), snap_ram(env.get_ram())


def _concat(parts: list[np.ndarray]) -> np.ndarray:
    non_empty = [p for p in parts if len(p) > 0]
    if not non_empty:
        return np.zeros((0, 9), dtype=np.int8)
    return np.concatenate(non_empty, axis=0).astype(np.int8)


def _step_respawn_if_dying(
    env: Any, cur_state: bytes, scene_id: int
) -> tuple[np.ndarray, bytes, dict[str, int]]:
    """If player died on a fallback leg, step idle until fresh respawn (mode 14, alive)."""
    env.em.set_state(cur_state)
    if not is_player_dying(env.get_ram()):
        return np.zeros((0, 9), dtype=np.int8), cur_state, snap_ram(env.get_ram())
    idle = np.zeros(9, dtype=np.int8)
    start = np.zeros(9, dtype=np.int8)
    start[3] = 1
    rows: list[np.ndarray] = []
    for k in range(360):
        ram = env.get_ram()
        if int(ram[ADDR_SCENE]) > scene_id or (int(ram[ADDR_GAME_MODE]) == 14 and not is_player_dying(ram)):
            break
        # Pulse START on Continue screen or after death SELECT prompt (>90f)
        want_pulse = (int(ram[ADDR_GAME_MODE]) not in (14, 16, 17) or k >= 90) and (k % 30) in (10, 11)
        act = start if want_pulse else idle
        env.step(act)
        rows.append(act)
    act_arr = np.stack(rows).astype(np.int8) if rows else np.zeros((0, 9), dtype=np.int8)
    return act_arr, env.em.get_state(), snap_ram(env.get_ram())


def solve_scroll_to_goal(
    env: Any,
    factory: Any,
    start_state: bytes,
    *,
    scene_id: int,
    goal_type: str,
    overrides: tuple[str, ...],
    jobs: int,
    width: int = 6,
    chunk: int = 16,
    leg_steps: int = 260,
    max_legs: int = 28,
    allow_deaths_fallback: int = 1,
    min_boss_scx: int = 0,
) -> tuple[np.ndarray, bytes, dict[str, int], bool]:
    """Advance a scrolling/auto-scroll scene in chained legs until ``goal_type`` holds."""
    parts: list[np.ndarray] = []
    cur_state = start_state
    env.em.set_state(cur_state)
    cur_info = snap_ram(env.get_ram())
    consec_stalls = 0

    for leg in range(max_legs):
        if cur_info["scene"] > scene_id or (cur_info["scene"] == scene_id and cur_info["mode"] in (16, 17)):
            return _concat(parts), cur_state, cur_info, True
        if goal_type == "boss_spawn" and cur_info["boss_hp"] >= 24 and cur_info["scroll_x"] >= min_boss_scx:
            return _concat(parts), cur_state, cur_info, True

        # Wait out respawn if previous fallback leg lost a life
        resp, cur_state, cur_info = _step_respawn_if_dying(env, cur_state, scene_id)
        if len(resp) > 0:
            parts.append(resp)
            if cur_info["scene"] > scene_id:
                return _concat(parts), cur_state, cur_info, True

        env.em.set_state(cur_state)
        start_ehp = sum(min(e.hp, 20) for e in read_entities(env.get_ram()))
        attempts = [
            (0, width),
            (0, max(width + 4, 10)),
            (allow_deaths_fallback, max(width + 4, 10)),
        ]
        res = None
        progressed = False
        for idx_a, (allow_d, w) in enumerate(attempts):
            ctx = {
                "start_scene": scene_id,
                "start_lives": cur_info["lives"],
                "allow_deaths": allow_d,
                "goal_type": goal_type,
                "want_scene": scene_id + 1,
                "min_boss_scx": min_boss_scx,
                "start_lock": cur_info["lock"],
                "start_enemy_hp": start_ehp,
                "start_scy": cur_info["scroll_y"],
            }
            res = run_segment(
                cur_state,
                factory,
                ctx=ctx,
                eval_fn=eval_stage,
                overrides=overrides,
                chunk=chunk,
                width=w,
                max_steps=leg_steps,
                jobs=jobs,
                early_check_every=4,
                stall_steps=40,
                max_wall_s=25.0,
                log_every=40,
                use_dedup=(idx_a == 0),
                dedup_scope="layer",
            )
            if res.frames > 0:
                next_state, next_info = apply_actions(env, cur_state, res.actions)
                made_progress = (
                    res.found
                    or next_info["scene"] > scene_id
                    or next_info["mode"] in (16, 17)
                    or next_info["scroll_x"] > cur_info["scroll_x"]
                    or next_info["scroll_y"] != cur_info["scroll_y"]
                    or next_info["score"] > cur_info["score"]
                    or (scene_id in (1, 10) and next_info["timer"] < cur_info["timer"])
                )
                if made_progress or idx_a == len(attempts) - 1:
                    parts.append(res.actions)
                    cur_state, cur_info = next_state, next_info
                    progressed = made_progress
                    print(
                        f"  [sc {scene_id:2d} leg {leg:2d}] found={res.found} "
                        f"d={allow_d} w={w} f={res.frames} dt={res.elapsed_s:.1f}s "
                        f"scx={cur_info['scroll_x']} t={cur_info['timer']} "
                        f"sc={cur_info['score']} hp={cur_info['hp']} "
                        f"liv={cur_info['lives']} bhp={cur_info['boss_hp']} m={cur_info['mode']}",
                        flush=True,
                    )
                    break

        if res is not None and res.found:
            return _concat(parts), cur_state, cur_info, True

        if progressed:
            consec_stalls = 0
        else:
            consec_stalls += 1
            if consec_stalls >= 6:
                print(f"  [sc {scene_id:2d}] Aborting early after {consec_stalls} consecutive stalled legs", flush=True)
                break

        # Small reactive nudge if micro-leg stalled at a spawn boundary
        if not progressed and cur_info["scene"] == scene_id and cur_info["mode"] == 14:
            env.em.set_state(cur_state)
            nudge_rows = []
            for k in range(60):
                m = reactive_policy(env.get_ram(), k, None)
                row = np.array([(m >> b) & 1 for b in range(9)], dtype=np.int8)
                env.step(row)
                nudge_rows.append(row)
                r = env.get_ram()
                if int(r[ADDR_SCENE]) > scene_id or int(r[ADDR_GAME_MODE]) in (16, 17):
                    break
            nudge = np.stack(nudge_rows).astype(np.int8)
            parts.append(nudge)
            cur_state = env.em.get_state()
            cur_info = snap_ram(env.get_ram())
            print(
                f"  [sc {scene_id:2d} leg {leg:2d} nudge] +{len(nudge)}f -> "
                f"scx={cur_info['scroll_x']} hp={cur_info['hp']} px={cur_info['px']} py={cur_info['py']}",
                flush=True,
            )

    ok = (
        cur_info["scene"] > scene_id
        or (cur_info["scene"] == scene_id and cur_info["mode"] in (16, 17))
        or (goal_type == "boss_spawn" and cur_info["boss_hp"] >= 24)
    )
    return _concat(parts), cur_state, cur_info, ok


def solve_boss_fight(
    env: Any,
    factory: Any,
    start_state: bytes,
    *,
    scene_id: int,
    jobs: int,
    stop_on_boss_zero: bool = True,
    width: int = 8,
    chunk: int = 12,
    leg_steps: int = 320,
    max_legs: int = 20,
    allow_deaths_fallback: int = 1,
) -> tuple[np.ndarray, bytes, dict[str, int], bool]:
    """Defeat the active slot-8 boss in chained legs (0 deaths preferred)."""
    parts: list[np.ndarray] = []
    cur_state = start_state
    env.em.set_state(cur_state)
    cur_info = snap_ram(env.get_ram())
    consec_stalls = 0

    for leg in range(max_legs):
        if cur_info["scene"] > scene_id or (cur_info["scene"] == scene_id and cur_info["mode"] in (16, 17)):
            return _concat(parts), cur_state, cur_info, True

        resp, cur_state, cur_info = _step_respawn_if_dying(env, cur_state, scene_id)
        if len(resp) > 0:
            parts.append(resp)
            if cur_info["scene"] > scene_id or cur_info["mode"] in (16, 17):
                return _concat(parts), cur_state, cur_info, True

        env.em.set_state(cur_state)
        cur_bhp = read_boss_hp(env.get_ram())
        if stop_on_boss_zero and cur_bhp == 0:
            return _concat(parts), cur_state, cur_info, True

        # Wait out off-screen boss entrance / burrow animations with safe reactive weaving
        boss_now = find_boss(env.get_ram(), min_hp=1)
        if boss_now is not None and (boss_now.x < 8 or boss_now.x > 248):
            wait_rows = []
            for k in range(240):
                r = env.get_ram()
                b = find_boss(r, min_hp=1)
                if int(r[ADDR_SCENE]) > scene_id or int(r[ADDR_GAME_MODE]) in (16, 17):
                    break
                if b is None or (8 <= b.x <= 248):
                    break
                m = reactive_policy(r, k, {"in_boss_fight": True})
                row = np.array([(m >> bit) & 1 for bit in range(9)], dtype=np.int8)
                env.step(row)
                wait_rows.append(row)
            if wait_rows:
                parts.append(np.stack(wait_rows).astype(np.int8))
                cur_state = env.em.get_state()
                cur_info = snap_ram(env.get_ram())
                cur_bhp = read_boss_hp(env.get_ram())
                print(
                    f"  [boss sc={scene_id:2d} leg {leg:2d} wait_enter] +{len(wait_rows)}f -> "
                    f"bx={cur_info['boss_x']} by={cur_info['boss_y']} bhp={cur_bhp} hp={cur_info['hp']}",
                    flush=True,
                )
                if cur_info["scene"] > scene_id or cur_info["mode"] in (16, 17) or (stop_on_boss_zero and cur_bhp == 0):
                    return _concat(parts), cur_state, cur_info, True

        res = None
        progressed = False
        for idx_a, (allow_d, w) in enumerate(
            [(0, width), (0, max(width + 4, 12)), (allow_deaths_fallback, max(width + 4, 12))]
        ):
            ctx = {
                "start_scene": scene_id,
                "start_lives": cur_info["lives"],
                "allow_deaths": allow_d,
                "init_boss_hp": max(cur_bhp, 1),
                "stop_on_boss_zero": stop_on_boss_zero,
                "in_boss_fight": True,
            }
            res = run_segment(
                cur_state,
                factory,
                ctx=ctx,
                eval_fn=eval_boss,
                overrides=BOSS_OVERRIDES,
                chunk=chunk,
                width=w,
                max_steps=leg_steps,
                jobs=jobs,
                early_check_every=4,
                stall_steps=40,
                max_wall_s=25.0,
                log_every=40,
                use_dedup=(idx_a == 0),
                dedup_scope="layer",
            )
            if res.frames > 0:
                next_state, next_info = apply_actions(env, cur_state, res.actions)
                made_progress = (
                    res.found
                    or next_info["scene"] > scene_id
                    or next_info["mode"] in (16, 17)
                    or next_info["boss_hp"] < cur_bhp
                )
                if made_progress or idx_a == 2:
                    parts.append(res.actions)
                    cur_state, cur_info = next_state, next_info
                    progressed = made_progress
                    print(
                        f"  [boss sc={scene_id:2d} leg {leg:2d}] found={res.found} "
                        f"d={allow_d} w={w} f={res.frames} dt={res.elapsed_s:.1f}s "
                        f"bhp={cur_bhp}->{cur_info['boss_hp']} "
                        f"hp={cur_info['hp']} liv={cur_info['lives']} m={cur_info['mode']}",
                        flush=True,
                    )
                    break
        if res is not None and res.found:
            return _concat(parts), cur_state, cur_info, True

        if progressed:
            consec_stalls = 0
        else:
            consec_stalls += 1
            if consec_stalls >= 8:
                print(f"  [boss sc={scene_id:2d}] Aborting early after {consec_stalls} consecutive stalled legs", flush=True)
                break
            # Nudge 90 frames with reactive_policy through boss invuln/burrow/warp phases
            if cur_info["scene"] == scene_id and cur_info["mode"] == 14:
                env.em.set_state(cur_state)
                nudge_rows = []
                for k in range(90):
                    r = env.get_ram()
                    if int(r[ADDR_SCENE]) > scene_id or int(r[ADDR_GAME_MODE]) in (16, 17):
                        break
                    m = reactive_policy(r, k, {"in_boss_fight": True})
                    row = np.array([(m >> bit) & 1 for bit in range(9)], dtype=np.int8)
                    env.step(row)
                    nudge_rows.append(row)
                if nudge_rows:
                    parts.append(np.stack(nudge_rows).astype(np.int8))
                    cur_state = env.em.get_state()
                    cur_info = snap_ram(env.get_ram())
                    print(
                        f"  [boss sc={scene_id:2d} leg {leg:2d} nudge] +{len(nudge_rows)}f -> "
                        f"bx={cur_info['boss_x']} by={cur_info['boss_y']} bhp={cur_info['boss_hp']} hp={cur_info['hp']}",
                        flush=True,
                    )

    env.em.set_state(cur_state)
    ok = (
        cur_info["scene"] > scene_id
        or (cur_info["scene"] == scene_id and cur_info["mode"] in (16, 17))
        or (stop_on_boss_zero and read_boss_hp(env.get_ram()) == 0)
    )
    return _concat(parts), cur_state, cur_info, ok


def _finish_transition_to_next_scene(
    env: Any, cur_state: bytes, scene_id: int
) -> tuple[np.ndarray, bytes, dict[str, int]]:
    """Step idle/START through stage-clear cutscene until ``scene > scene_id``.

    If still in active gameplay (mode 14, e.g., after a mid-boss like Mother Mouser
    or Rahzar), wait at most 260 idle frames for a cutscene before returning control
    to scrolling instead of burning 2000 frames idle.
    """
    env.em.set_state(cur_state)
    idle = np.zeros(9, dtype=np.int8)
    wait_rows: list[np.ndarray] = []
    if int(env.get_ram()[ADDR_GAME_MODE]) == 14:
        for _ in range(260):
            r = env.get_ram()
            if int(r[ADDR_SCENE]) > scene_id or int(r[ADDR_GAME_MODE]) != 14:
                break
            env.step(idle)
            wait_rows.append(idle)
        cur_state = env.em.get_state()
        if int(env.get_ram()[ADDR_GAME_MODE]) == 14 and int(env.get_ram()[ADDR_SCENE]) == scene_id:
            arr = np.stack(wait_rows).astype(np.int8) if wait_rows else np.zeros((0, 9), dtype=np.int8)
            return arr, cur_state, snap_ram(env.get_ram())
    tr, st, info = advance_idle(
        env,
        cur_state,
        max_frames=2000,
        stop_scene=scene_id + 1,
        stop_when_playable=False,
        press_start_every=90,
    )
    parts = [np.stack(wait_rows).astype(np.int8)] if wait_rows else []
    if len(tr) > 0:
        parts.append(tr)
    return _concat(parts), st, info


def solve_single_scene(
    env: Any,
    factory: Any,
    start_state: bytes,
    spec: tuple[int, str, str],
    *,
    jobs: int,
) -> tuple[np.ndarray, bytes, dict[str, int]]:
    """Solve one complete internal scene (0..14), dumping a stall PNG on failure."""
    scene_id, name, style = spec
    parts: list[np.ndarray] = []
    cur_state = start_state

    # Wait for scene to become actively playable (mode 14, alive)
    tr, cur_state, cur_info = advance_idle(
        env,
        cur_state,
        max_frames=1800,
        stop_scene=scene_id,
        stop_when_playable=True,
        press_start_every=90,
    )
    if len(tr) > 0:
        parts.append(tr)
    print(f"=== {name} (scene {scene_id}, style={style}) start: {cur_info} ===", flush=True)

    def _fail(msg: str) -> None:
        png = STALL_DIR / f"stall_{name}.png"
        dump_stall_png(rom_path(), cur_state, png)
        raise RuntimeError(f"{msg} (stall PNG saved to {png}; info={cur_info})")

    if style in ("wave", "surf", "elevator"):
        overrides = SURF_OVERRIDES if style == "surf" else WAVE_OVERRIDES
        act, cur_state, cur_info, ok = solve_scroll_to_goal(
            env,
            factory,
            cur_state,
            scene_id=scene_id,
            goal_type="scene_advance",
            overrides=overrides,
            jobs=jobs,
            max_legs=32,
        )
        parts.append(act)
        if cur_info["scene"] <= scene_id:
            tr2, cur_state, cur_info = _finish_transition_to_next_scene(env, cur_state, scene_id)
            if len(tr2) > 0:
                parts.append(tr2)
        if cur_info["scene"] <= scene_id:
            _fail(f"Failed to clear {name}")
        return _concat(parts), cur_state, cur_info

    if style in ("wave_boss", "boss_only"):
        if style == "wave_boss":
            act_sp, cur_state, cur_info, ok_sp = solve_scroll_to_goal(
                env,
                factory,
                cur_state,
                scene_id=scene_id,
                goal_type="boss_spawn",
                overrides=WAVE_OVERRIDES,
                jobs=jobs,
                max_legs=32,
            )
            parts.append(act_sp)
            if not ok_sp:
                _fail(f"Boss never spawned in {name}")
        else:
            # Arena boss: wait up to 400f for boss to appear if not already spawned
            env.em.set_state(cur_state)
            idle = np.zeros(9, dtype=np.int8)
            wait_rows = []
            for _ in range(400):
                if read_boss_hp(env.get_ram()) >= 24:
                    break
                env.step(idle)
                wait_rows.append(idle)
            if wait_rows:
                parts.append(np.stack(wait_rows).astype(np.int8))
            cur_state = env.em.get_state()
            cur_info = snap_ram(env.get_ram())

        if cur_info["scene"] == scene_id and cur_info["mode"] == 14 and cur_info["boss_hp"] > 0:
            act_b, cur_state, cur_info, ok_b = solve_boss_fight(
                env,
                factory,
                cur_state,
                scene_id=scene_id,
                jobs=jobs,
                stop_on_boss_zero=True,
                max_legs=24,
            )
            parts.append(act_b)
            if not ok_b:
                _fail(f"Failed to defeat boss in {name}")

        if cur_info["scene"] <= scene_id:
            tr2, cur_state, cur_info = _finish_transition_to_next_scene(env, cur_state, scene_id)
            if len(tr2) > 0:
                parts.append(tr2)
            # Some mid-bosses (like Rahzar in sc=8 or Mother Mouser) still have a short walk after dying!
            if cur_info["scene"] <= scene_id and cur_info["mode"] == 14:
                act_post, cur_state, cur_info, _ = solve_scroll_to_goal(
                    env,
                    factory,
                    cur_state,
                    scene_id=scene_id,
                    goal_type="scene_advance",
                    overrides=WAVE_OVERRIDES,
                    jobs=jobs,
                    max_legs=16,
                )
                parts.append(act_post)
                if cur_info["scene"] <= scene_id:
                    tr3, cur_state, cur_info = _finish_transition_to_next_scene(env, cur_state, scene_id)
                    if len(tr3) > 0:
                        parts.append(tr3)
        if cur_info["scene"] <= scene_id:
            _fail(f"Scene did not advance after boss in {name}")
        return _concat(parts), cur_state, cur_info

    if style == "two_boss":
        # Multi-boss / multi-phase scenes:
        # - Scene 3 (Brooklyn Bridge): Slash -> scroll -> Bebop
        # - Scene 13 (Spaceship 2): Krang Form 1 -> Krang Form 2+3
        for b_idx in range(2):
            if cur_info["scene"] > scene_id or cur_info["mode"] in (16, 17):
                break
            if b_idx == 0 or scene_id != 13:
                act_sp, cur_state, cur_info, ok_sp = solve_scroll_to_goal(
                    env,
                    factory,
                    cur_state,
                    scene_id=scene_id,
                    goal_type="boss_spawn",
                    overrides=WAVE_OVERRIDES,
                    jobs=jobs,
                    max_legs=28,
                )
                parts.append(act_sp)
                if not ok_sp:
                    _fail(f"Boss #{b_idx+1} never spawned in {name}")
            else:
                # Krang Form 2+3 spawns in-place right after Form 1 explodes!
                env.em.set_state(cur_state)
                idle = np.zeros(9, dtype=np.int8)
                wait_rows = []
                for _ in range(360):
                    r = env.get_ram()
                    if int(r[ADDR_SCENE]) > scene_id or int(r[ADDR_GAME_MODE]) in (16, 17):
                        break
                    if read_boss_hp(r) >= 24:
                        break
                    env.step(idle)
                    wait_rows.append(idle)
                if wait_rows:
                    parts.append(np.stack(wait_rows).astype(np.int8))
                cur_state = env.em.get_state()
                cur_info = snap_ram(env.get_ram())
                print(f"  [sc {scene_id}] Boss #2 active: {cur_info}", flush=True)

            if cur_info["scene"] == scene_id and cur_info["mode"] == 14 and cur_info["boss_hp"] > 0:
                is_krang_final = scene_id == 13 and b_idx == 1
                act_b, cur_state, cur_info, ok_b = solve_boss_fight(
                    env,
                    factory,
                    cur_state,
                    scene_id=scene_id,
                    jobs=jobs,
                    stop_on_boss_zero=not is_krang_final,
                    width=10 if is_krang_final else 8,
                    max_legs=36 if is_krang_final else 20,
                    allow_deaths_fallback=2 if is_krang_final else 1,
                )
                parts.append(act_b)
                if not ok_b:
                    _fail(f"Failed to defeat boss #{b_idx+1} in {name}")
            # Wait ~120f after first boss explosion before resuming scroll / phase 2
            if b_idx == 0 and cur_info["scene"] == scene_id and cur_info["mode"] == 14:
                settle = np.zeros((120, 9), dtype=np.int8)
                cur_state, cur_info = apply_actions(env, cur_state, settle)
                parts.append(settle)
        if cur_info["scene"] <= scene_id:
            tr2, cur_state, cur_info = _finish_transition_to_next_scene(env, cur_state, scene_id)
            if len(tr2) > 0:
                parts.append(tr2)
        if cur_info["scene"] <= scene_id:
            _fail(f"Failed to advance scene after two bosses in {name}")
        return _concat(parts), cur_state, cur_info

    if style == "final_boss":
        # Scene 14: Super Shredder (448 HP) -> Ending Cutscene -> Staff Credits (sc=14, mode=18)!
        env.em.set_state(cur_state)
        idle = np.zeros(9, dtype=np.int8)
        wait_rows = []
        for _ in range(400):
            if read_boss_hp(env.get_ram()) > 0:
                break
            env.step(idle)
            wait_rows.append(idle)
        if wait_rows:
            parts.append(np.stack(wait_rows).astype(np.int8))
        cur_state = env.em.get_state()
        cur_info = snap_ram(env.get_ram())
        print(f"  [sc 14] Super Shredder active: {cur_info}", flush=True)

        act_ss, cur_state, cur_info, ok_ss = solve_boss_fight(
            env,
            factory,
            cur_state,
            scene_id=14,
            jobs=jobs,
            stop_on_boss_zero=False,
            width=10,
            max_legs=40,
            allow_deaths_fallback=2,
        )
        parts.append(act_ss)
        if not ok_ss:
            _fail("Failed to defeat Super Shredder")
        print(f"  [sc 14] SUPER SHREDDER DEFEATED! {cur_info}", flush=True)

        # Wait for ending cutscene (mode 16) then ride through Staff Credits to sc=14, mode=18!
        tr_cut, cur_state, cur_info = advance_idle(
            env, cur_state, max_frames=1200, stop_on_ending_cutscene=True
        )
        parts.append(tr_cut)
        if not is_ending_cutscene(env.get_ram()):
            _fail("Did not enter post-Super-Shredder ending cutscene")
        print(f"  [ENDING CUTSCENE STARTED] {cur_info}", flush=True)

        tr_cred, cur_state, cur_info = advance_idle(
            env, cur_state, max_frames=7500, stop_on_credits=True
        )
        parts.append(tr_cred)
        if not is_ending_or_credits(env.get_ram()):
            _fail("Did not reach Staff Credits / THE END (sc=14, mode=18)")

        # Hold idle 1440 frames (~24s) into the rolling Konami Staff Credits so
        # ending_credits.png captures unmistakable staff credit text!
        settle = np.zeros((1440, 9), dtype=np.int8)
        cur_state, cur_info = apply_actions(env, cur_state, settle)
        parts.append(settle)
        print(f"  [STAFF CREDITS / THE END REACHED!] {cur_info}", flush=True)
        return _concat(parts), cur_state, cur_info

    raise ValueError(f"Unknown scene style: {style}")


def main() -> None:
    parser = argparse.ArgumentParser(description="TMNT III (NES) Clean power-on solver")
    parser.add_argument("--through", type=int, default=14, help="Solve through scene ID (0..14)")
    parser.add_argument("--jobs", type=int, default=2, help="Parallel worker count (strictly max 2)")
    parser.add_argument("--turtle", type=int, default=3, help="1P Turtle ID (0=Leo, 1=Raph, 2=Mike, 3=Don)")
    parser.add_argument("--force", action="store_true", help="Re-solve existing checkpoints")
    parser.add_argument("--from-scene", type=int, default=-1, help="Force re-solving starting at this scene ID")
    parser.add_argument("--verify", action="store_true", help="Verify full cold power-on replay + save M7 bundle")
    parser.add_argument("--ckpt-dir", type=Path, default=CKPT_DIR, help="Checkpoint directory")
    args = parser.parse_args()
    max_jobs = int(os.environ.get("RETRO_MAX_JOBS", "8"))
    args.jobs = max(1, min(args.jobs, max_jobs))
    ckpt_dir: Path = args.ckpt_dir

    t_start = time.monotonic()
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    factory = make_tmnt3_factory()

    # 1. Boot checkpoint (cold power-on -> Scene 0 playable)
    boot_name = "s00_boot"
    if not args.force and args.from_scene != -2 and (ckpt_dir / f"{boot_name}.npz").exists():
        boot_act, cur_state, boot_info = load_checkpoint(ckpt_dir, boot_name)
        print(f"[load] {boot_name}: frames={len(boot_act)} info={boot_info}", flush=True)
    else:
        boot_act, cur_state, boot_info = build_boot_tape(turtle_id=args.turtle)
        save_checkpoint(ckpt_dir, boot_name, boot_act, cur_state, boot_info)
        print(f"[save] {boot_name}: frames={len(boot_act)} info={boot_info}", flush=True)

    env = make_tmnt3_fast_env(render=False)
    env.reset()

    all_tapes: list[np.ndarray] = [boot_act]
    splits: list[dict[str, Any]] = [
        {
            "name": boot_name,
            "scene": 0,
            "frames": int(len(boot_act)),
            "cum_frames": int(len(boot_act)),
            "hp": int(boot_info["hp"]),
            "lives": int(boot_info["lives"]),
            "score": int(boot_info["score"]),
            "turtle": int(boot_info["turtle"]),
        }
    ]
    cum_frames = len(boot_act)

    try:
        for spec in SCENE_SPECS:
            scene_id, name, _style = spec
            if scene_id > args.through:
                break
            must_solve = args.force or (args.from_scene >= 0 and scene_id >= args.from_scene)
            if not must_solve and (ckpt_dir / f"{name}.npz").exists():
                seg_act, cur_state, seg_info = load_checkpoint(ckpt_dir, name)
                print(
                    f"[load] {name}: frames={len(seg_act)} cum={cum_frames + len(seg_act)} "
                    f"hp={seg_info['hp']} lives={seg_info['lives']} sc={seg_info['score']}",
                    flush=True,
                )
            else:
                seg_act, cur_state, seg_info = solve_single_scene(
                    env, factory, cur_state, spec, jobs=args.jobs
                )
                save_checkpoint(ckpt_dir, name, seg_act, cur_state, seg_info)
                print(
                    f"[save] {name}: frames={len(seg_act)} cum={cum_frames + len(seg_act)} "
                    f"info={seg_info}",
                    flush=True,
                )

            all_tapes.append(seg_act)
            cum_frames += len(seg_act)
            splits.append(
                {
                    "name": name,
                    "scene": scene_id,
                    "scene_label": SCENE_NAMES.get(scene_id, f"Scene {scene_id}"),
                    "frames": int(len(seg_act)),
                    "cum_frames": int(cum_frames),
                    "end_scene": int(seg_info["scene"]),
                    "hp": int(seg_info["hp"]),
                    "lives": int(seg_info["lives"]),
                    "score": int(seg_info["score"]),
                }
            )
    finally:
        env.close()

    full_actions = _concat(all_tapes)
    print(
        f"\nTOTAL CHAINED FRAMES: {len(full_actions)} ({len(full_actions)/60.0:.2f}s) "
        f"wall={time.monotonic() - t_start:.1f}s",
        flush=True,
    )

    if args.verify:
        n = len(full_actions)
        manifest = finalize_nes_m7(
            game_slug="tmnt_iii",
            game_id=GAME,
            game_dir=GAME_DIR,
            actions=full_actions,
            ending_predicate=is_ending_or_credits,
            splits=splits,
            ending_summary_fn=snap_ram,
            screenshot_frames={
                "ending_cutscene.png": max(1, n - 6400),
                "ending_credits_mid.png": max(1, n - 3600),
            },
            extra_manifest={
                "title": "Teenage Mutant Ninja Turtles III: The Manhattan Project",
                "turtle_id": args.turtle,
                "option_cheat_used": False,
            },
            verify_dual_core=True,
            replay_jobs=args.jobs,
        )
        print(
            f"FINALIZED M7: frames={manifest['frames']} "
            f"tape_sha256={manifest['tape_sha256']} "
            f"final_ram_sha256={manifest['final_ram_sha256']} "
            f"ending_verified={manifest['ending_verified']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
