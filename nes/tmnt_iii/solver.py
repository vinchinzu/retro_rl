"""Policy-guided parallel beam-search solver for TMNT III: The Manhattan Project (NES).

Uses ``retro_harness.search.policy_beam_search`` with ``NesFastFactory``
(``fceumm_fast_libretro.so``) to synthesize 100% pure 9-button NES controller
tapes from cold power-on (``retro.State.NONE``; 0 RAM writes, 0 mid-run loads,
no Konami Option Menu cheat code).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("PYGLET_HEADLESS", "1")

import numpy as np

from retro_harness.fastcore.nes import make_nes_env
from retro_harness.search import (
    NesFastFactory,
    SearchResult,
    chord,
    policy_beam_search,
)
from tmnt_iii.paths import GAME, GAME_DIR, ROMS_DIR
from tmnt_iii.policy import reactive_policy
from tmnt_iii.ram import (
    ADDR_BOSS_HP,
    ADDR_BOSS_HP_HI,
    ADDR_BOSS_X,
    ADDR_CONTINUES,
    ADDR_GAME_MODE,
    ADDR_HEALTH,
    ADDR_LIVES,
    ADDR_P1_IFRAMES,
    ADDR_PLAYER_X,
    ADDR_PLAYER_Y,
    ADDR_PLAYER_Z,
    ADDR_SCENE,
    ADDR_SCORE,
    ADDR_SCORE_LO,
    ADDR_SCREEN_LOCK,
    ADDR_SCROLL_X_HI,
    ADDR_SCROLL_X_LO,
    ADDR_SCROLL_Y_HI,
    ADDR_SCROLL_Y_LO,
    ADDR_STAGE_TIMER,
    ENEMY_HP_BASE,
    SCENE_SAFE_Y,
    find_boss,
    is_ending_cutscene,
    is_ending_or_credits,
    is_player_dying,
    read_boss_hp,
    read_entities,
    read_lives,
    read_player_hp,
    read_score,
    read_scroll_x,
    read_scroll_y,
    snap_ram,
)

# Override chord palettes for policy_beam_search (Branch 0 is reactive_policy).
# Includes Down+B instant-kill throw, A->A+B special (full iframes, free at hp_raw==0),
# jump-over-pit chords (R+A), and vertical evasion.
WAVE_OVERRIDES: tuple[str, ...] = (
    "R",
    "L",
    "R+A",
    "U+R",
    "D+R",
    "R/R/D+B/D+B/D+B/-/-",
    "L/L/D+B/D+B/D+B/-/-",
    "R/R/B/B/B/-/-",
    "L/L/B/B/B/-/-",
    "R+A/R+A/R+A/R+B/R+B/R/R",
    "L+A/L+A/L+A/L+B/L+B/L/L",
    "R+A/R+A/R+A+B/R+A+B/R+A+B/-/-",
)

BOSS_OVERRIDES: tuple[str, ...] = (
    "U",
    "D",
    "U+L",
    "U+R",
    "D+L",
    "D+R",
    "R/R/B/B/B/-/-",
    "L/L/B/B/B/-/-",
    "R+A/R+A/R+A+B/R+A+B/R+A+B/-/-",
    "L+A/L+A/L+A+B/L+A+B/L+A+B/-/-",
)

SURF_OVERRIDES: tuple[str, ...] = (
    "U",
    "D",
    "L",
    "R",
    "A/A/A/A/-/-",
    "U+A/U+A/U+A/-/-",
    "D+A/D+A/D+A/-/-",
    "R/R/B/B/B/-/-",
    "L/L/B/B/B/-/-",
)

# Sharp state-dedup RAM addresses for NesFastFactory.
TMNT3_DEDUP_ADDRS: tuple[int, ...] = (
    ADDR_SCENE,
    ADDR_GAME_MODE,
    ADDR_SCROLL_X_HI,
    ADDR_SCROLL_X_LO,
    ADDR_SCROLL_Y_HI,
    ADDR_SCROLL_Y_LO,
    ADDR_SCREEN_LOCK,
    ADDR_PLAYER_X,
    ADDR_PLAYER_Y,
    ADDR_PLAYER_Z,
    ADDR_HEALTH,
    ADDR_LIVES,
    ADDR_SCORE,
    ADDR_SCORE_LO,
    ADDR_BOSS_HP,
    ADDR_BOSS_HP_HI,
    ADDR_BOSS_X,
    ENEMY_HP_BASE + 5,
    ENEMY_HP_BASE + 6,
    ENEMY_HP_BASE + 7,
)


def rom_path() -> Path:
    """Return the local TMNT III .nes ROM path."""
    roms = sorted(ROMS_DIR.glob("*.nes"))
    if not roms:
        raise FileNotFoundError(f"No .nes ROM found in {ROMS_DIR}")
    return roms[0]


def make_tmnt3_factory() -> NesFastFactory:
    """Create a picklable NesFastFactory for TeenageMutantNinjaTurtlesIII-Nes."""
    return NesFastFactory(GAME, game_dir=GAME_DIR)


def make_tmnt3_fast_env(*, render: bool = False) -> Any:
    """Create a single cold-bootable fast Libretro NES environment."""
    return make_nes_env(rom_path(), render=render, audio=False)


def build_boot_tape(*, turtle_id: int = 3) -> tuple[np.ndarray, bytes, dict[str, int]]:
    """Run cold power-on (1P Normal, no option cheat code) to Scene 0 playable.

    ``turtle_id`` selects the 1P turtle on the official Player Select screen:
    ``0`` = Leonardo, ``1`` = Raphael, ``2`` = Michelangelo, ``3`` = Donatello.
    """
    if not (0 <= turtle_id <= 3):
        raise ValueError(f"turtle_id must be 0..3, got {turtle_id}")
    env = make_tmnt3_fast_env(render=False)
    try:
        env.reset()
        rows: list[np.ndarray] = []
        idle = chord("-", system="nes")
        start = chord("START", system="nes")
        right = chord("R", system="nes")

        sel_f0: int | None = None
        selected = False

        for f in range(2400):
            ram = env.get_ram()
            mode = int(ram[ADDR_GAME_MODE])
            if mode == 14 and read_lives(ram) > 0 and not is_player_dying(ram):
                # Settle 10 idle frames so P1 is fully controllable
                for _ in range(10):
                    env.step(idle)
                    rows.append(idle)
                break

            if mode == 0:
                # Title screen -> 1P default Normal
                act = start if (f % 80) in (20, 21, 22) else idle
            elif mode == 1:
                # Turtle Select screen: wait 35f for fade-in, tap RIGHT until 0x0068 == turtle_id
                if sel_f0 is None:
                    sel_f0 = f
                dt = f - sel_f0
                cur_t = int(ram[0x0068])
                if dt < 35:
                    act = idle
                elif not selected and cur_t != turtle_id:
                    act = right if ((dt - 35) % 14) in (0, 1) else idle
                else:
                    selected = True
                    act = start if ((dt - 35) % 30) in (8, 9, 10) else idle
            else:
                # Cutscene / Stage 1 intro card -> pulse START cleanly
                act = start if (f % 60) in (10, 11) else idle

            env.step(act)
            rows.append(act)
        else:
            raise RuntimeError("Cold boot did not reach Scene 0 active gameplay (mode 14)")

        ram = env.get_ram()
        if int(ram[0x0068]) != turtle_id:
            raise RuntimeError(f"Expected turtle_id={turtle_id}, got {int(ram[0x0068])}")
        state_bytes = env.em.get_state()
        info = snap_ram(ram)
        info["frames"] = len(rows)
        return np.stack(rows).astype(np.int8), state_bytes, info
    finally:
        env.close()


def advance_idle(
    env: Any,
    start_state: bytes,
    *,
    max_frames: int = 1800,
    stop_scene: int | None = None,
    stop_when_playable: bool = False,
    stop_on_ending_cutscene: bool = False,
    stop_on_credits: bool = False,
    press_start_every: int = 0,
) -> tuple[np.ndarray, bytes, dict[str, int]]:
    """Step idle (optionally pulsing START on cutscenes) until a target condition holds."""
    if env.em.set_state(start_state) is False:
        raise RuntimeError("advance_idle: set_state failed")
    idle = chord("-", system="nes")
    start = chord("START", system="nes")
    rows: list[np.ndarray] = []
    for f in range(max_frames):
        ram = env.get_ram()
        sc = int(ram[ADDR_SCENE])
        mode = int(ram[ADDR_GAME_MODE])
        if stop_on_credits and is_ending_or_credits(ram):
            break
        if stop_on_ending_cutscene and is_ending_cutscene(ram):
            break
        if stop_scene is not None and sc == stop_scene:
            if not stop_when_playable or (mode == 14 and not is_player_dying(ram)):
                break
        elif stop_scene is None and stop_when_playable and mode == 14 and not is_player_dying(ram):
            break
        # NEVER press START during active gameplay (mode == 14) or we pause the game!
        want_start = (
            press_start_every > 0
            and mode != 14
            and (f % press_start_every) in (10, 11)
        )
        act = start if want_start else idle
        env.step(act)
        rows.append(act)
    ram = env.get_ram()
    actions = np.stack(rows).astype(np.int8) if rows else np.zeros((0, 9), dtype=np.int8)
    return actions, env.em.get_state(), snap_ram(ram)


def eval_stage(
    ram: bytes, frame: int, ctx: dict[str, Any]
) -> tuple[float, Any, bool, bool]:
    """Evaluator for scrolling/wave/surfing/elevator segments across Scenes 0..13."""
    start_scene: int = ctx["start_scene"]
    start_lives: int = ctx["start_lives"]
    allow_deaths: int = ctx.get("allow_deaths", 0)
    goal_type: str = ctx.get("goal_type", "scene_advance")
    want_scene: int = ctx.get("want_scene", start_scene + 1)

    scene = int(ram[ADDR_SCENE])
    mode = int(ram[ADDR_GAME_MODE])
    hp = read_player_hp(ram)  # 0=dead, 1=free-special bar, 128=full
    lives = read_lives(ram)
    dying = is_player_dying(ram)
    continues = int(ram[ADDR_CONTINUES])
    scx = read_scroll_x(ram)
    scy = read_scroll_y(ram)
    px = int(ram[ADDR_PLAYER_X])
    py = int(ram[ADDR_PLAYER_Y])
    lock = int(ram[ADDR_SCREEN_LOCK])
    iframes = int(ram[ADDR_P1_IFRAMES])
    pts = read_score(ram)
    timer = int(ram[ADDR_STAGE_TIMER])

    # 1. Check scene advance / stage-clear transition FIRST!
    if goal_type == "scene_advance":
        if scene >= want_scene and continues <= 10:
            bon = 350000.0 + hp * 150.0 + lives * 25000.0 + pts * 8.0 - frame * 0.2
            return bon, None, True, False
        # Stage-clear / exit-door transition (mode 16 or 17)
        if scene == start_scene and mode in (16, 17) and not dying and (scx > 0 or pts > 0 or start_scene in (1, 10)):
            bon = 320000.0 + hp * 150.0 + lives * 25000.0 + pts * 8.0 - frame * 0.2
            return bon, None, True, False

    # 2. Death / game-over check (careful: 0x006A sets 0xC0 while dying before decrementing!)
    if mode in (0, 1) or continues > 10:
        return -1e9, None, False, True
    eff_deaths = max(0, start_lives - lives) + (1 if dying else 0)
    if eff_deaths > allow_deaths:
        return -1e9, None, False, True

    # 3. Other goal types (boss_spawn or scroll_x)
    if goal_type == "boss_spawn":
        boss = find_boss(ram, min_hp=24)
        min_scx = int(ctx.get("min_boss_scx", 0))
        if scene >= want_scene or (scene == start_scene and mode in (16, 17)):
            bon = 320000.0 + hp * 150.0 + lives * 25000.0 - frame * 0.2
            return bon, None, True, False
        if scene == start_scene and boss is not None and scx >= min_scx:
            bon = 280000.0 + hp * 180.0 + lives * 25000.0 - frame * 0.2
            return bon, None, True, False
    elif goal_type == "scroll_x":
        goal_scx: int = ctx["goal_scroll_x"]
        if scene >= want_scene or (scene == start_scene and scx >= goal_scx):
            bon = 260000.0 + hp * 150.0 + scx * 10.0 + pts * 10.0 - frame * 0.2
            return bon, None, True, False

    # 4. Monotonic shaping score (NO wave-spawn cliff: tiny enemy_hp & unconditional px nudge!)
    entities = read_entities(ram)
    enemy_hp_sum = sum(min(e.hp, 20) for e in entities)
    hit_pen = -30.0 if (0 < iframes < 120) else 0.0  # 255 = special iframes (good!)
    hp_weight = float(ctx.get("hp_weight", 35.0))
    scroll_weight = float(ctx.get("scroll_weight", 60.0))
    score_weight = float(ctx.get("score_weight", 260.0))

    # Auto-scrollers (Scene 1 Surfing, Scene 10 Elevator): reward KILLS + steady time/frame progress
    # so quiet elevator/ocean intervals between waves never stall at f=16!
    if start_scene in (1, 10):
        time_prog = max(0, 200 - timer) * 120.0
        val = (
            pts * 420.0
            + time_prog
            + frame * 1.5
            - enemy_hp_sum * 40.0
            + hp * (hp_weight * 1.4)
            + lives * 25000.0
            - eff_deaths * 50000.0
            + hit_pen
        )
        bucket = (scene, pts // 4, timer // 4, px // 32, py // 24)
        return val, bucket, False, False

    start_scy = int(ctx.get("start_scy", scy))
    scroll_prog = scx + abs(scy - start_scy) * 0.25
    x_nudge = px * 0.15
    # When a leg starts inside a locked wave (bit 7 = 0x80), reward damaging/clearing enemies strongly
    # without ever creating a wave-spawn cliff on legs that start unlocked!
    start_lock = int(ctx.get("start_lock", 0)) & 0x80
    cur_lock = lock & 0x80
    start_ehp = int(ctx.get("start_enemy_hp", 0))
    lock_bonus = 0.0
    if start_lock != 0:
        if cur_lock == 0:
            lock_bonus = 6000.0
        elif start_ehp > enemy_hp_sum:
            lock_bonus = (start_ehp - enemy_hp_sum) * 180.0

    val = (
        scroll_prog * scroll_weight
        + x_nudge
        + pts * score_weight
        + lock_bonus
        - enemy_hp_sum * 0.5
        + hp * hp_weight
        + lives * 25000.0
        - eff_deaths * 50000.0
        + hit_pen
        - frame * 0.35
    )
    bucket = (scene, int(scroll_prog) // 24, cur_lock, px // 32, py // 32, pts // 4)
    return val, bucket, False, False


def eval_boss(
    ram: bytes, frame: int, ctx: dict[str, Any]
) -> tuple[float, Any, bool, bool]:
    """Evaluator for all TMNT III mid-boss & end-boss fights (slot 8, incl. >255 HP)."""
    start_scene: int = ctx["start_scene"]
    start_lives: int = ctx["start_lives"]
    allow_deaths: int = ctx.get("allow_deaths", 0)
    init_boss_hp: int = ctx.get("init_boss_hp", 100)
    stop_on_boss_zero: bool = ctx.get("stop_on_boss_zero", True)

    scene = int(ram[ADDR_SCENE])
    mode = int(ram[ADDR_GAME_MODE])
    hp = read_player_hp(ram)
    lives = read_lives(ram)
    dying = is_player_dying(ram)
    px = int(ram[ADDR_PLAYER_X])
    py = int(ram[ADDR_PLAYER_Y])
    iframes = int(ram[ADDR_P1_IFRAMES])
    pts = read_score(ram)
    boss_hp = read_boss_hp(ram)

    # 1. Victory check FIRST!
    if scene > start_scene or (scene == start_scene and mode in (16, 17)):
        bon = 550000.0 + hp * 180.0 + lives * 30000.0 - frame * 0.1
        return bon, None, True, False
    if stop_on_boss_zero and scene == start_scene and mode == 14 and boss_hp == 0 and not dying:
        bon = 500000.0 + hp * 180.0 + lives * 30000.0 - frame * 0.1
        return bon, None, True, False

    # 2. Death check
    if mode in (0, 1):
        return -1e9, None, False, True
    eff_deaths = max(0, start_lives - lives) + (1 if dying else 0)
    if eff_deaths > allow_deaths:
        return -1e9, None, False, True

    # 3. Shaping: boss damage dealt + HP preservation (NOTE: hp==1 is alive free-special state!)
    minions = [e for e in read_entities(ram) if e.slot != 8]
    minion_pen = -sum(e.hp for e in minions) * 20.0
    y_min, y_max = SCENE_SAFE_Y.get(scene, (112, 184))
    wall_pen = -350.0 if (scene == 11 and py < 114) else 0.0
    # 0 < iframes < 120 means hurt hitstun; 255 means A->A+B special invulnerability (do NOT penalize!)
    hit_pen = -150.0 if (0 < iframes < 120) else 0.0
    hp_weight = float(ctx.get("hp_weight", 320.0))

    dmg_dealt = max(0, init_boss_hp - boss_hp)
    val = (
        dmg_dealt * 2400.0
        + hp * hp_weight
        + lives * 30000.0
        + pts * 5.0
        + minion_pen
        + wall_pen
        + hit_pen
        - eff_deaths * 55000.0
        - frame * 0.25
    )
    bucket = (boss_hp // 8, hp // 8, px // 24, py // 24, len(minions))
    return val, bucket, False, False


def run_segment(
    start_state: bytes,
    factory: NesFastFactory,
    *,
    ctx: dict[str, Any],
    eval_fn: Any = eval_stage,
    overrides: Sequence[str] = WAVE_OVERRIDES,
    chunk: int = 14,
    width: int = 6,
    max_steps: int = 280,
    jobs: int = 2,
    early_check_every: int = 4,
    max_per_bucket: int = 2,
    max_wall_s: float = 25.0,
    stall_steps: int = 40,
    log_every: int = 40,
    use_dedup: bool = True,
    dedup_scope: str = "layer",
) -> SearchResult:
    """Run policy-guided parallel beam search for one TMNT III segment (strictly <=2 cores)."""
    max_jobs = int(os.environ.get("RETRO_MAX_JOBS", "2"))
    clamped_jobs = max(1, min(jobs, max_jobs, 2))
    return policy_beam_search(
        start_state,
        factory,
        reactive_policy,
        eval_fn,
        overrides,
        system="nes",
        chunk=chunk,
        width=width,
        max_steps=max_steps,
        jobs=clamped_jobs,
        user_ctx=ctx,
        early_check_every=early_check_every,
        stop_on_first=True,
        max_per_bucket=max_per_bucket,
        max_wall_s=max_wall_s,
        stall_steps=stall_steps,
        log_every=log_every,
        dedup=use_dedup,
        dedup_addrs=TMNT3_DEDUP_ADDRS if use_dedup else None,
        dedup_scope=dedup_scope,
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
    render: bool = False,
    capture_frames: Sequence[int] = (),
) -> tuple[dict[str, int], str, dict[int, np.ndarray]]:
    """Replay a full action tape from cold power-on with 0 state loads and 0 RAM writes."""
    env = make_tmnt3_fast_env(render=render)
    capture_set = set(capture_frames)
    captured: dict[int, np.ndarray] = {}
    try:
        env.reset()
        arr = np.asarray(actions, dtype=np.int8)
        for i in range(len(arr)):
            obs, _, _, _, _ = env.step(arr[i])
            if i in capture_set and obs is not None:
                captured[i] = obs.copy()
        ram = env.get_ram()
        ram_sha = hashlib.sha256(ram.tobytes()).hexdigest()
        return snap_ram(ram), ram_sha, captured
    finally:
        env.close()
