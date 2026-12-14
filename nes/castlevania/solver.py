"""Parallel beam-search solver for Castlevania (NES).

Uses ``retro_harness.search.beam_search`` with ``RetroGameFactory`` (capped at
``jobs=4``) to synthesize pure 9-button NES controller tapes from cold power-on
(0 state loads, 0 RAM writes during final replay).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("PYGLET_HEADLESS", "1")

import numpy as np
import stable_retro as retro

from castlevania.paths import GAME, GAME_DIR
from castlevania.ram import (
    ADDR_BOSS_HP,
    ADDR_GAME_MODE,
    ADDR_HEALTH,
    ADDR_HEARTS,
    ADDR_INVULN,
    ADDR_LIVES,
    ADDR_MULTISHOT,
    ADDR_ON_STAIRS,
    ADDR_PLAYER_X_HI,
    ADDR_PLAYER_X_LO,
    ADDR_PLAYER_Y,
    ADDR_STAGE,
    ADDR_SUB_MODE,
    ADDR_SUBROOM,
    ADDR_SUBWEAPON,
    ADDR_WHIP_LEVEL,
    is_playable,
    read_score,
    read_timer,
    read_world_x,
)
from retro_harness.env import add_custom_integrations, make_env
from retro_harness.search import (
    RetroGameFactory,
    SearchResult,
    beam_search,
    chord,
)

# NES Castlevania chord palettes (9-button fceumm layout)
# Note: B must be released >=1 frame to re-whip; jump-whipping (R+A+B/R+A) keeps full
# horizontal speed while smashing candles & enemies! U+B throws subweapon.
RIGHT_CHORDS: tuple[str, ...] = (
    "R",
    "R+A",
    "R+B/R/R/R",
    "R+A+B/R+A",
    "U+R",
    "B/-",
    "R/U+B/-/-",
    "L",
    "D",
    "-",
)

LEFT_CHORDS: tuple[str, ...] = (
    "L",
    "L+A",
    "L+B/L/L/L",
    "L+A+B/L+A",
    "U+L",
    "B/-",
    "L/U+B/-/-",
    "R",
    "D",
    "-",
)

STAIR_CHORDS: tuple[str, ...] = (
    "U+R",
    "U+L",
    "D+R",
    "D+L",
    "R",
    "L",
    "R+A",
    "L+A",
    "R+A+B/R+A",
    "L+A+B/L+A",
    "B/-",
    "U+B/-",
)

BOSS_CHORDS: tuple[str, ...] = (
    "R/U+B/-/-",
    "L/U+B/-/-",
    "R+A/R+A/R+A/R+A/B/B",
    "L+A/L+A/L+A/L+A/B/B",
    "A/A/A/A/B/B",
    "B/-",
    "R",
    "L",
    "R+A",
    "L+A",
    "A",
    "-",
)


def make_castlevania_factory() -> RetroGameFactory:
    """Create a picklable RetroGameFactory for Castlevania-Nes."""
    return RetroGameFactory(GAME, game_dir=GAME_DIR, state=None)


def make_castlevania_env(*, state: Any = None) -> Any:
    """Create a single Castlevania-Nes stable-retro environment."""
    add_custom_integrations(GAME_DIR)
    st = retro.State.NONE if state is None else state
    return make_env(game=GAME, state=st, game_dir=GAME_DIR, render_mode=None)


def snap_ram(ram: bytes | np.ndarray) -> dict[str, int]:
    """Return a compact dictionary of verified RAM fields for logging."""
    return {
        "mode": int(ram[ADDR_GAME_MODE]),
        "sub": int(ram[ADDR_SUB_MODE]),
        "stage": int(ram[ADDR_STAGE]),
        "room": int(ram[ADDR_SUBROOM]),
        "wx": read_world_x(ram),
        "y": int(ram[ADDR_PLAYER_Y]),
        "hp": int(ram[ADDR_HEALTH]),
        "lives": int(ram[ADDR_LIVES]),
        "whip": int(ram[ADDR_WHIP_LEVEL]),
        "hearts": int(ram[ADDR_HEARTS]),
        "subw": int(ram[ADDR_SUBWEAPON]),
        "multi": int(ram[ADDR_MULTISHOT]),
        "boss_hp": int(ram[ADDR_BOSS_HP]),
        "stairs": int(ram[ADDR_ON_STAIRS]),
        "timer": read_timer(ram),
        "score": read_score(ram),
    }


def build_boot_tape() -> tuple[np.ndarray, bytes, dict[str, int]]:
    """Run cold power-on to the first controllable Stage 1 Courtyard frame."""
    env = make_castlevania_env(state=None)
    try:
        env.reset()
        rows: list[np.ndarray] = []

        def push(btn: str, count: int) -> None:
            a = chord(btn, system="nes")
            for _ in range(count):
                env.step(a)
                rows.append(a)

        push("-", 40)
        push("START", 4)

        idle = chord("-", system="nes")
        for _ in range(800):
            env.step(idle)
            rows.append(idle)
            env.data.update_ram()
            ram = env.get_ram()
            if is_playable(ram):
                break
        else:
            raise RuntimeError("Cold boot did not reach Stage 1 active gameplay")

        ram = env.get_ram()
        state_bytes = env.em.get_state()
        info = snap_ram(ram)
        info["frames"] = len(rows)
        return np.stack(rows).astype(np.int8), state_bytes, info
    finally:
        env.close()


def advance_cutscene(
    env: Any,
    start_state: bytes,
    *,
    max_frames: int = 1200,
    stop_on_ending: bool = False,
) -> tuple[np.ndarray, bytes, dict[str, int]]:
    """Step idle through non-playable door/stair/stage-clear/map cutscenes."""
    if env.em.set_state(start_state) is False:
        raise RuntimeError("advance_cutscene: set_state failed")
    env.data.update_ram()
    idle = chord("-", system="nes")
    rows: list[np.ndarray] = []
    for _ in range(max_frames):
        ram = env.get_ram()
        if is_playable(ram):
            break
        if stop_on_ending and int(ram[ADDR_GAME_MODE]) in (0x09, 0x0F):
            break
        env.em.set_button_mask(idle)
        env.em.step()
        rows.append(idle)
        env.data.update_ram()
    ram = env.get_ram()
    actions = (
        np.stack(rows).astype(np.int8)
        if rows
        else np.zeros((0, 9), dtype=np.int8)
    )
    return actions, env.em.get_state(), snap_ram(ram)


def finish_stairs(
    env: Any,
    start_state: bytes,
    *,
    btn: str = "U+R",
    max_frames: int = 80,
) -> tuple[np.ndarray, bytes, dict[str, int]]:
    """Step along a stair direction until Simon steps off the staircase."""
    if env.em.set_state(start_state) is False:
        raise RuntimeError("finish_stairs: set_state failed")
    env.data.update_ram()
    a = chord(btn, system="nes")
    rows: list[np.ndarray] = []
    for _ in range(max_frames):
        ram = env.get_ram()
        if int(ram[ADDR_ON_STAIRS]) == 0 or not is_playable(ram):
            break
        env.em.set_button_mask(a)
        env.em.step()
        rows.append(a)
        env.data.update_ram()
    actions = (
        np.stack(rows).astype(np.int8)
        if rows
        else np.zeros((0, 9), dtype=np.int8)
    )
    return actions, env.em.get_state(), snap_ram(env.get_ram())


def auto_finish_stairs(
    env: Any,
    start_state: bytes,
    *,
    max_frames: int = 160,
) -> tuple[np.ndarray, bytes, dict[str, int]]:
    """Automatically detect stair direction (up-left/up-right/down-left/down-right) and step off."""
    if env.em.set_state(start_state) is False:
        raise RuntimeError("auto_finish_stairs: set_state failed")
    env.data.update_ram()
    r0 = env.get_ram()
    if int(r0[ADDR_ON_STAIRS]) == 0:
        return np.zeros((0, 9), dtype=np.int8), start_state, snap_ram(r0)
    y0 = int(r0[ADDR_PLAYER_Y])
    # Entering from bottom (y>150) -> continue UP; entering from top (y<100) -> continue DOWN
    candidates = ("U+R", "U+L") if y0 > 128 else ("D+R", "D+L")
    best_btn = candidates[0]
    best_dy = -1
    for btn in candidates:
        env.em.set_state(start_state)
        a = chord(btn, system="nes")
        for _ in range(12):
            env.em.set_button_mask(a)
            env.em.step()
        env.data.update_ram()
        r1 = env.get_ram()
        if int(r1[ADDR_SUBROOM]) != int(r0[ADDR_SUBROOM]) or int(r1[ADDR_STAGE]) != int(r0[ADDR_STAGE]):
            continue
        dy = (y0 - int(r1[ADDR_PLAYER_Y])) if y0 > 128 else (int(r1[ADDR_PLAYER_Y]) - y0)
        if dy > best_dy:
            best_dy = dy
            best_btn = btn
    return finish_stairs(env, start_state, btn=best_btn, max_frames=max_frames)


def _subweapon_score(subw: int, ctx: dict[str, Any]) -> float:
    pref: dict[int, float] | None = ctx.get("sub_bonuses")
    if pref is not None:
        return float(pref.get(subw, 0.0))
    # Default Castlevania tier list (Holy Water & Cross are elite)
    if subw == 0x0B:  # Holy Water (S-tier for every boss including Death & Dracula!)
        return 3500.0
    if subw == 0x0D:  # Cross
        return 900.0
    if subw == 0x09:  # Axe
        return 450.0
    if subw == 0x08:  # Dagger
        return 200.0
    return 0.0


def eval_room(
    ram: bytes, frame: int, ctx: dict[str, Any]
) -> tuple[float, Any, bool, bool]:
    """Generic room / waypoint / door / stair evaluator for Castlevania NES."""
    start_stage: int = ctx["start_stage"]
    start_room: int = ctx["start_room"]
    start_lives: int = ctx["start_lives"]
    allow_deaths: int = ctx.get("allow_deaths", 0)
    goal_type: str = ctx.get("goal_type", "next_room")

    mode = ram[ADDR_GAME_MODE]
    sub_mode = ram[ADDR_SUB_MODE]
    stage = ram[ADDR_STAGE]
    room = ram[ADDR_SUBROOM]
    lives = ram[ADDR_LIVES]
    hp = ram[ADDR_HEALTH]
    wx = (ram[ADDR_PLAYER_X_HI] << 8) | ram[ADDR_PLAYER_X_LO]
    y = ram[ADDR_PLAYER_Y]
    whip = ram[ADDR_WHIP_LEVEL]
    hearts = ram[ADDR_HEARTS]
    subw = ram[ADDR_SUBWEAPON]
    multi = ram[ADDR_MULTISHOT]
    stairs = 1 if (ram[ADDR_ON_STAIRS] & 0x80) else 0
    invuln = ram[ADDR_INVULN]
    score_pts = read_score(ram)

    # Death / game over checks (hp > 64 means signed underflow on lethal overkill!)
    dead_hp = hp == 0 or hp > 64
    deaths = max(0, start_lives - lives)
    if mode in (0x00, 0x01, 0x06) or lives == 0 or lives > 30:
        return -1e9, None, False, True
    if allow_deaths == 0:
        if deaths > 0 or dead_hp:
            return -1e9, None, False, True
    else:
        if deaths > allow_deaths or (deaths == allow_deaths and dead_hp):
            return -1e9, None, False, True

    # Minimum HP guard (optional)
    min_hp: int = ctx.get("min_hp", 1)
    if hp < min_hp and mode == 0x05 and sub_mode == 0x06:
        return -1e9, None, False, True

    # Forbid backtracking into specific (stage, room) pairs
    forbid_rooms = ctx.get("forbid_rooms", ())
    if (stage, room) in forbid_rooms:
        return -1e9, None, False, True

    # Check goal conditions
    if goal_type == "next_room":
        want_stage = ctx.get("goal_stage")
        want_room = ctx.get("goal_room")
        accept_door = ctx.get("accept_door", True)
        hit = False
        if want_stage is not None and want_room is not None:
            hit = (stage == want_stage and room == want_room)
        elif want_stage is not None:
            hit = (stage == want_stage)
        elif want_room is not None:
            hit = (stage == start_stage and room == want_room)
        else:
            hit = (
                stage != start_stage
                or room != start_room
                or (accept_door and mode in (0x08, 0x0A))
            )
        if hit:
            min_whip = ctx.get("min_whip", 0)
            req_sub = ctx.get("req_sub")
            if whip >= min_whip and (req_sub is None or subw == req_sub):
                bon = (
                    200000.0
                    + hp * 80.0
                    + whip * 2000.0
                    + _subweapon_score(subw, ctx)
                    + multi * 500.0
                    + min(hearts, 40) * 20.0
                    - deaths * 20000.0
                    - frame * 0.2
                )
                return bon, None, True, False
            return -1e9, None, False, True
    elif goal_type == "waypoint":
        gx: int | None = ctx.get("goal_x")
        gy: int | None = ctx.get("goal_y")
        tol_x: int = ctx.get("tol_x", 24)
        tol_y: int = ctx.get("tol_y", 24)
        dir_sign: int = ctx.get("goal_x_dir", 0)  # +1: wx >= gx, -1: wx <= gx, 0: abs
        ok_x = True
        if gx is not None:
            if dir_sign > 0:
                ok_x = wx >= gx
            elif dir_sign < 0:
                ok_x = wx <= gx
            else:
                ok_x = abs(wx - gx) <= tol_x
        ok_y = True if gy is None else abs(y - gy) <= tol_y
        req_whip = ctx.get("min_whip", 0)
        req_sub = ctx.get("req_sub")
        req_stairs = ctx.get("req_stairs")
        ok_stairs = True if req_stairs is None else (stairs == req_stairs)
        if (
            stage == start_stage
            and room == start_room
            and mode == 0x05
            and sub_mode == 0x06
            and ok_x
            and ok_y
            and whip >= req_whip
            and (req_sub is None or subw == req_sub)
            and ok_stairs
        ):
            bon = (
                150000.0
                + hp * 80.0
                + whip * 2000.0
                + _subweapon_score(subw, ctx)
                + multi * 500.0
                + min(hearts, 40) * 20.0
                - frame * 0.2
            )
            return bon, None, True, False
        # Accidentally leaving the room during a waypoint leg is pruned unless allowed
        if (stage != start_stage or room != start_room) and not ctx.get("allow_room_exit", False):
            return -1e9, None, False, True

    # Progress shaping
    dir_x: float = float(ctx.get("dir_x", 1.0))
    target_x: int | None = ctx.get("target_x", ctx.get("goal_x"))
    target_y: int | None = ctx.get("target_y", ctx.get("goal_y"))
    y_weight: float = float(ctx.get("y_weight", 0.0))
    hp_weight: float = float(ctx.get("hp_weight", 18.0))
    whip_weight: float = float(ctx.get("whip_weight", 600.0))
    heart_weight: float = float(ctx.get("heart_weight", 3.0))
    score_weight: float = float(ctx.get("score_weight", 0.25))
    stairs_bonus: float = float(ctx.get("stairs_bonus", 0.0))

    if target_x is not None:
        prog_x = -abs(wx - target_x) * 5.0
    else:
        prog_x = wx * 5.0 * dir_x

    prog_y = 0.0
    if target_y is not None:
        prog_y = -abs(y - target_y) * (y_weight if y_weight != 0.0 else 3.0)
    elif y_weight != 0.0:
        prog_y = (224 - y) * y_weight

    # Pit fall danger guard (y > 228 is usually lethal pit)
    pit_pen = -2000.0 if y > 224 else 0.0
    # Slight penalty while flashing from a recent hit
    hit_pen = -60.0 if invuln > 0 else 0.0

    score = (
        prog_x
        + prog_y
        + hp * hp_weight
        + whip * whip_weight
        + _subweapon_score(subw, ctx)
        + multi * 350.0
        + min(hearts, 40) * heart_weight
        + stairs * stairs_bonus
        + score_pts * score_weight
        + pit_pen
        + hit_pen
        - deaths * 15000.0
        - frame * 0.1
    )
    bucket = (stage, room, wx // 20, y // 24, stairs, whip, subw)
    return score, bucket, False, False


def eval_boss(
    ram: bytes, frame: int, ctx: dict[str, Any]
) -> tuple[float, Any, bool, bool]:
    """Evaluator for Castlevania boss fights + Magic Crystal collection."""
    start_stage: int = ctx["start_stage"]
    start_room: int = ctx["start_room"]
    start_lives: int = ctx["start_lives"]
    allow_deaths: int = ctx.get("allow_deaths", 0)
    stop_on_boss_zero: bool = ctx.get("stop_on_boss_zero", False)
    dracula_phase2: bool = ctx.get("dracula_phase2", False)

    mode = ram[ADDR_GAME_MODE]
    sub_mode = ram[ADDR_SUB_MODE]
    stage = ram[ADDR_STAGE]
    room = ram[ADDR_SUBROOM]
    lives = ram[ADDR_LIVES]
    hp = ram[ADDR_HEALTH]
    boss_hp_raw = ram[ADDR_BOSS_HP]
    boss_hp = 0 if boss_hp_raw > 64 else boss_hp_raw
    wx = (ram[ADDR_PLAYER_X_HI] << 8) | ram[ADDR_PLAYER_X_LO]
    y = ram[ADDR_PLAYER_Y]
    whip = ram[ADDR_WHIP_LEVEL]
    hearts = ram[ADDR_HEARTS]
    subw = ram[ADDR_SUBWEAPON]
    invuln = ram[ADDR_INVULN]
    score_pts = read_score(ram)
    alive_hp = 0 < hp <= 64

    # Check stage clear / victory FIRST!
    if dracula_phase2:
        # Dracula final defeat triggers ending / credits mode or boss_hp == 0 with non-play mode
        if mode not in (0x05,) or (boss_hp == 0 and sub_mode != 0x06):
            if mode not in (0x00, 0x01, 0x06) and alive_hp:
                return 500000.0 + hp * 100.0 - frame * 0.1, None, True, False
    else:
        # Normal stage boss clear: stage advances or mode leaves 0x05 (stage clear / crystal grabbed)
        if stage > start_stage or (mode not in (0x00, 0x01, 0x05, 0x06) and boss_hp == 0 and alive_hp):
            return 300000.0 + hp * 100.0 + whip * 1000.0 - frame * 0.1, None, True, False
        if stop_on_boss_zero and boss_hp == 0 and alive_hp and mode == 0x05:
            return 250000.0 + hp * 100.0 - frame * 0.1, None, True, False

    # Death checks (hp > 64 is unsigned underflow on lethal overkill!)
    dead_hp = hp == 0 or hp > 64
    deaths = max(0, start_lives - lives)
    if mode in (0x00, 0x01, 0x06) or lives == 0 or lives > 30:
        return -1e9, None, False, True
    if allow_deaths == 0:
        if deaths > 0 or dead_hp:
            return -1e9, None, False, True
    else:
        if deaths > allow_deaths or (deaths == allow_deaths and dead_hp):
            return -1e9, None, False, True

    # Don't accidentally leave boss room backwards
    if stage < start_stage or (stage == start_stage and room != start_room):
        return -1e9, None, False, True

    # Optional minimum X to trigger boss fight first
    engage_x: int | None = ctx.get("engage_x")
    arena_center_x: int | None = ctx.get("arena_center_x")
    if engage_x is not None and boss_hp == 64 and wx < engage_x:
        score = wx * 10.0 + hp * 25.0 - frame * 0.2
        bucket = (wx // 20, y // 24, hp // 8, boss_hp // 4)
        return score, bucket, False, False

    # Boss fight scoring: damaging boss is overwhelmingly highest priority!
    # Once boss_hp == 0, Magic Crystal always drops at screen X == 128 (wx % 256 == 128)!
    if boss_hp == 0:
        cx = (wx & ~0xFF) + 128
        crystal_pull = -abs(wx - cx) * 15.0 + (224 - y) * 2.0
        score = 180000.0 + crystal_pull + hp * 50.0 + score_pts * 0.1 - frame * 0.5
        bucket = (wx // 12, y // 20, 0, hp // 16)
        return score, bucket, False, False

    center_bias = 0.0
    if ctx.get("track_boss_x", False):
        bx = ram[0x0393]
        ideal_dist = int(ctx.get("ideal_boss_dist", 72))
        sx = wx & 0xFF
        if 8 <= bx <= 248:
            # Prefer the open side of the arena so Dracula cannot corner Simon!
            tx = min(212, bx + ideal_dist) if bx < 128 else max(44, bx - ideal_dist)
            center_bias = -abs(sx - tx) * 3.0
        if sx < 36:
            center_bias -= (36 - sx) * 8.0
        elif sx > 220:
            center_bias -= (sx - 220) * 8.0
    elif arena_center_x is not None:
        center_bias = -abs(wx - arena_center_x) * 1.2

    # Conserve hearts when tracking Dracula P2 so Triple-Shot Holy Water isn't spammed on i-frames;
    # otherwise mildly incentivize initial throws so projectiles reach the boss.
    if ctx.get("track_boss_x", False):
        heart_bonus = min(hearts, 20) * 50.0
    else:
        start_hearts: int = ctx.get("start_hearts", hearts)
        heart_bonus = min(8, max(0, start_hearts - hearts)) * 12.0 if subw != 0 else 0.0

    score = (
        50000.0
        + (64 - boss_hp) * 2200.0
        + hp * 35.0
        + heart_bonus
        + center_bias
        - (40.0 if invuln > 0 else 0.0)
        - deaths * 20000.0
        - frame * 0.2
    )
    bucket = (wx // 24, y // 28, boss_hp // 4, hp // 8)
    return score, bucket, False, False


def run_room(
    start_state: bytes,
    factory: RetroGameFactory,
    *,
    ctx: dict[str, Any],
    chords: Sequence[str] = RIGHT_CHORDS,
    eval_fn: Any = eval_room,
    chunk: int = 10,
    width: int = 10,
    max_steps: int = 240,
    jobs: int = 4,
    early_check_every: int = 0,
    max_per_bucket: int = 2,
    log_every: int = 20,
) -> SearchResult:
    """Run parallel beam_search for one Castlevania room/waypoint/boss segment."""
    return beam_search(
        start_state,
        factory,
        eval_fn,
        chords,
        system="nes",
        chunk=chunk,
        width=width,
        max_steps=max_steps,
        jobs=min(4, max(1, int(jobs))),
        user_ctx=ctx,
        early_check_every=early_check_every,
        stop_on_first=True,
        max_per_bucket=max_per_bucket,
        log_every=log_every,
    )


def save_checkpoint(
    seg_dir: Path,
    name: str,
    actions: np.ndarray,
    state_bytes: bytes,
    info: dict[str, Any],
) -> None:
    """Persist a verified segment tape + end state + metadata for incremental chaining."""
    seg_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(seg_dir / f"{name}.npz", actions=actions.astype(np.int8))
    (seg_dir / f"{name}.state").write_bytes(state_bytes)
    (seg_dir / f"{name}.json").write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf-8"
    )


def load_checkpoint(seg_dir: Path, name: str) -> tuple[np.ndarray, bytes, dict[str, Any]]:
    """Load a previously saved segment tape + end state + metadata."""
    actions = np.load(seg_dir / f"{name}.npz")["actions"].astype(np.int8)
    state_bytes = (seg_dir / f"{name}.state").read_bytes()
    info = json.loads((seg_dir / f"{name}.json").read_text(encoding="utf-8"))
    return actions, state_bytes, info


def replay_from_power_on(
    actions: np.ndarray,
    *,
    capture_frames: Sequence[int] = (),
) -> tuple[dict[str, int], str, dict[int, np.ndarray]]:
    """Replay an entire action tape from cold power-on (retro.State.NONE) with 0 state loads."""
    env = make_castlevania_env(state=None)
    capture_set = set(capture_frames)
    captured: dict[int, np.ndarray] = {}
    try:
        env.reset()
        arr = np.asarray(actions, dtype=np.int8)
        for i in range(len(arr)):
            obs, _, _, _, _ = env.step(arr[i])
            if i in capture_set:
                captured[i] = obs.copy()
        env.data.update_ram()
        ram = env.get_ram()
        ram_sha = hashlib.sha256(ram.tobytes()).hexdigest()
        return snap_ram(ram), ram_sha, captured
    finally:
        env.close()
