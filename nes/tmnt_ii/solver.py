"""Policy-guided parallel beam-search solver for TMNT II: The Arcade Game (NES).

Uses ``retro_harness.search.policy_beam_search`` with ``NesFastFactory``
(``fceumm_fast_libretro.so``) to synthesize 100% pure 9-button NES controller
tapes from cold power-on (``retro.State.NONE``; 0 RAM writes, 0 mid-run loads).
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
from tmnt_ii.paths import GAME, GAME_DIR, ROMS_DIR
from tmnt_ii.policy import reactive_policy
from tmnt_ii.ram import (
    ADDR_BOSS_HP,
    ADDR_CONTINUES,
    ADDR_ENDING_PHASE,
    ADDR_FLY_BAXTER_HP,
    ADDR_HEALTH,
    ADDR_LIVES,
    ADDR_P1_IFRAMES,
    ADDR_PLAYER_VIS_Y,
    ADDR_PLAYER_X,
    ADDR_PLAYER_Y,
    ADDR_SCORE,
    ADDR_SCREEN_LOCK,
    ADDR_SHREDDER_CLONE_HP,
    ADDR_STAGE,
    ADDR_SCROLL_X_HI,
    ADDR_SCROLL_X_LO,
    ENTITY_HP_BASE,
    ENTITY_X_BASE,
    STAGE_SAFE_Y,
    find_boss,
    is_ending_or_credits,
    is_level1_ready,
    read_entities,
    read_score,
    read_scroll_x,
    snap_ram,
)

# Override chord palettes for policy_beam_search (Branch 0 is reactive_policy).
# Note: TMNT II NES 4-HP 0-cost special requires A 1-3 frames before A+B.
WAVE_OVERRIDES: tuple[str, ...] = (
    "R",
    "L",
    "R+A",
    "U+R",
    "D+R",
    "R+A/R+A/R+A+B/R+A+B/-/-",
    "L+A/L+A/L+A+B/L+A+B/-/-",
    "R+A/R+A/R+A/R+A/R+B/R+B/R/R",
    "L+A/L+A/L+A/L+A/L+B/L+B/L/L",
)

BOSS_OVERRIDES: tuple[str, ...] = (
    "U",
    "D",
    "U+L",
    "U+R",
    "D+L",
    "D+R",
    "R+A/R+A/R+A+B/R+A+B/-/-",
    "L+A/L+A/L+A+B/L+A+B/-/-",
    "R+A/R+A/R+A/R+A/R+B/R+B/R/R",
    "L+A/L+A/L+A/L+A/L+B/L+B/L/L",
)

SKATE_OVERRIDES: tuple[str, ...] = (
    "U",
    "D",
    "L",
    "R",
    "A/A/A/A/-/-",
    "R+A/R+A/R+A+B/R+A+B/-/-",
    "L+A/L+A/L+A+B/L+A+B/-/-",
)

# Sharp state-dedup RAM addresses for NesFastFactory.
TMNT_DEDUP_ADDRS: tuple[int, ...] = (
    ADDR_STAGE,
    ADDR_SCROLL_X_HI,
    ADDR_SCROLL_X_LO,
    ADDR_SCREEN_LOCK,
    ADDR_PLAYER_X,
    ADDR_PLAYER_Y,
    ADDR_PLAYER_VIS_Y,
    ADDR_HEALTH,
    ADDR_LIVES,
    ADDR_SCORE,
    ADDR_BOSS_HP,
    ADDR_FLY_BAXTER_HP,
    ENTITY_HP_BASE + 11,
    ENTITY_HP_BASE + 13,
    ENTITY_X_BASE + 7,
    ENTITY_X_BASE + 9,
)


def rom_path() -> Path:
    """Return the local TMNT II .nes ROM path."""
    roms = sorted(ROMS_DIR.glob("*.nes"))
    if not roms:
        raise FileNotFoundError(f"No .nes ROM found in {ROMS_DIR}")
    return roms[0]


def make_tmnt_factory() -> NesFastFactory:
    """Create a picklable NesFastFactory for TeenageMutantNinjaTurtlesII-Nes."""
    return NesFastFactory(GAME, game_dir=GAME_DIR)


def make_tmnt_fast_env(*, render: bool = False) -> Any:
    """Create a single cold-bootable fast Libretro NES environment."""
    return make_nes_env(rom_path(), render=render, audio=False)


def build_boot_tape() -> tuple[np.ndarray, bytes, dict[str, int]]:
    """Run cold power-on (default 1P Leonardo, no title codes) to Stage 0 frame 1."""
    env = make_tmnt_fast_env(render=False)
    try:
        env.reset()
        rows: list[np.ndarray] = []
        idle = chord("-", system="nes")
        start = chord("START", system="nes")
        a_btn = chord("A", system="nes")

        # Clean deterministic title -> 1P -> Leonardo confirm pulses
        for f in range(2000):
            phase = f % 90
            if 20 <= phase < 25:
                act = start
            elif 55 <= phase < 60:
                act = a_btn
            else:
                act = idle
            env.step(act)
            rows.append(act)
            ram = env.get_ram()
            if is_level1_ready(ram) and int(ram[ADDR_PLAYER_X]) > 0:
                # Settle 10 idle frames so player is fully controllable
                for _ in range(10):
                    env.step(idle)
                    rows.append(idle)
                break
        else:
            raise RuntimeError("Cold boot did not reach Stage 0 active gameplay")

        ram = env.get_ram()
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
    max_frames: int = 1200,
    stop_stage: int | None = None,
    stop_when_playable: bool = False,
    stop_on_ending: bool = False,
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
        st = int(ram[ADDR_STAGE])
        hp = int(ram[ADDR_HEALTH])
        px = int(ram[ADDR_PLAYER_X])
        if stop_on_ending and is_ending_or_credits(ram):
            break
        if stop_stage is not None and st == stop_stage:
            if not stop_when_playable or (hp > 0 and px > 0):
                break
        elif stop_stage is None and stop_when_playable and hp > 0 and px > 0:
            break
        # Only pulse START during non-playable cutscene/transition frames (never pause live play!)
        act = (
            start
            if (press_start_every > 0 and hp == 0 and (f % press_start_every) in (6, 7))
            else idle
        )
        env.step(act)
        rows.append(act)
    ram = env.get_ram()
    actions = np.stack(rows).astype(np.int8) if rows else np.zeros((0, 9), dtype=np.int8)
    return actions, env.em.get_state(), snap_ram(ram)


def eval_stage(
    ram: bytes, frame: int, ctx: dict[str, Any]
) -> tuple[float, Any, bool, bool]:
    """Evaluator for scrolling/wave segments across Stages 0..10."""
    start_stage: int = ctx["start_stage"]
    start_lives: int = ctx["start_lives"]
    allow_deaths: int = ctx.get("allow_deaths", 0)
    min_hp: int = ctx.get("min_hp", 1)
    goal_type: str = ctx.get("goal_type", "stage_advance")

    stage = int(ram[ADDR_STAGE])
    hp = int(ram[ADDR_HEALTH])
    lives = int(ram[ADDR_LIVES])
    continues = int(ram[ADDR_CONTINUES])
    scx = read_scroll_x(ram)
    px = int(ram[ADDR_PLAYER_X])
    py = int(ram[ADDR_PLAYER_Y])
    lock = int(ram[ADDR_SCREEN_LOCK])
    iframes = int(ram[ADDR_P1_IFRAMES])
    pts = read_score(ram)

    # Check stage advance FIRST (during stage transitions HP/px/py briefly clear to 0!)
    if goal_type == "stage_advance":
        want_stage = ctx.get("want_stage", start_stage + 1)
        if stage >= want_stage and lives < 200:
            bon = 300000.0 + hp * 200.0 + lives * 25000.0 + pts * 10.0 - frame * 2.5
            return bon, None, True, False
        # Door-entry / stage-clear fade-out clears px, py, hp to 0 without losing a life!
        if (
            stage == start_stage
            and px == 0
            and py == 0
            and hp == 0
            and lives >= start_lives
            and lives < 200
            and (scx >= 256 or pts >= 10)
        ):
            bon = 285000.0 + lives * 25000.0 + pts * 10.0 - frame * 2.5
            return bon, None, True, False

    # Game over / death check (do NOT prune solely on hp==0 because stage-clear
    # fade-outs clear 0x0568 to 0 before 0x0042 increments!).
    if lives >= 200 or continues > 10:
        return -1e9, None, False, True
    deaths = max(0, start_lives - lives)
    if deaths > allow_deaths:
        return -1e9, None, False, True
    if hp < min_hp and stage == start_stage and hp > 0:
        return -1e9, None, False, True

    # Other goal types
    if goal_type == "scroll_x":
        goal_scx: int = ctx["goal_scroll_x"]
        if stage > start_stage or (stage == start_stage and scx >= goal_scx and hp >= min_hp):
            bon = 250000.0 + hp * 200.0 + scx * 10.0 + pts * 15.0 - frame * 0.2
            return bon, None, True, False
    elif goal_type == "boss_spawn":
        boss = find_boss(ram)
        if stage > start_stage or (stage == start_stage and boss is not None):
            bon = 250000.0 + hp * 220.0 + lives * 25000.0 - frame * 0.2
            return bon, None, True, False

    # Shaping score: monotonic scroll progress + kills + HP preservation.
    # Keep enemy_hp penalty tiny so spawning a new wave never creates a score cliff!
    entities = read_entities(ram)
    enemy_hp_sum = sum(min(e.hp, 20) for e in entities)
    hit_pen = -30.0 if iframes > 0 else 0.0
    hp_weight = float(ctx.get("hp_weight", 40.0))
    scroll_weight = float(ctx.get("scroll_weight", 45.0))
    score_weight = float(ctx.get("score_weight", 550.0))

    # In scroll-free sections, also nudge player X rightwards (and Y downwards on diagonal streets)
    x_nudge = (px * 2.0) if lock == 0 else 0.0
    if lock == 0 and (int(ram[0x0043]) & 0x80) != 0:
        x_nudge += py * 2.0

    val = (
        scx * scroll_weight
        + x_nudge
        + pts * score_weight
        - enemy_hp_sum * 2.0
        + hp * hp_weight
        + lives * 20000.0
        - deaths * 40000.0
        + hit_pen
        - frame * 0.6
    )
    bucket = (stage, scx // 24, lock, px // 32, py // 32, pts // 2)
    return val, bucket, False, False


def eval_boss(
    ram: bytes, frame: int, ctx: dict[str, Any]
) -> tuple[float, Any, bool, bool]:
    """Evaluator for all 10 mandatory TMNT II boss fights (including Krang & Shredder)."""
    start_stage: int = ctx["start_stage"]
    start_lives: int = ctx["start_lives"]
    allow_deaths: int = ctx.get("allow_deaths", 0)
    min_hp: int = ctx.get("min_hp", 1)
    boss_slot: int = ctx.get("boss_slot", 7)
    boss_type: int = ctx.get("boss_type", 0)
    init_boss_hp: int = ctx.get("init_boss_hp", 100)
    stop_on_boss_zero: bool = ctx.get("stop_on_boss_zero", False)
    require_next_stage: bool = ctx.get("require_next_stage", False)

    stage = int(ram[ADDR_STAGE])
    hp = int(ram[ADDR_HEALTH])
    lives = int(ram[ADDR_LIVES])
    px = int(ram[ADDR_PLAYER_X])
    py = int(ram[ADDR_PLAYER_Y])
    iframes = int(ram[ADDR_P1_IFRAMES])
    pts = read_score(ram)

    # Dynamically locate the target boss across slots (7, 9) so Fly Baxter / 1P slot shifts never false-trigger!
    boss_alive = False
    boss_hp = 0
    for s in (boss_slot, 7, 9):
        t = int(ram[0x424 + s])
        h = int(ram[ENTITY_HP_BASE + s])
        if (boss_type == 0 or t == boss_type) and 0 < h <= 230:
            boss_alive = True
            boss_hp = h
            boss_slot = s
            break

    # Victory check FIRST (stage advance or boss HP == 0)
    if stage > start_stage and lives < 200:
        bon = 500000.0 + hp * 250.0 + lives * 30000.0 - frame * 3.0
        return bon, None, True, False
    if stop_on_boss_zero and not require_next_stage and not boss_alive and hp > 0 and stage == start_stage:
        # For Krang -> Shredder (or Shredder -> Ending): boss slot HP hit 0!
        bon = 450000.0 + hp * 250.0 + lives * 30000.0 - frame * 3.0
        return bon, None, True, False

    # Death / game-over checks (do NOT prune solely on hp==0 during boss-clear fade-out!).
    if lives >= 200:
        return -1e9, None, False, True
    deaths = max(0, start_lives - lives)
    if deaths > allow_deaths:
        return -1e9, None, False, True
    if hp < min_hp and hp > 0:
        return -1e9, None, False, True

    # Shredder clone penalty: NEVER kill clone in slot 10 (causes fresh helmeted clone respawn!)
    clone_pen = 0.0
    if stage == 11 and boss_type == 109:
        clone_hp = int(ram[ADDR_SHREDDER_CLONE_HP])
        if int(ram[0x424 + 10]) == 109 and clone_hp < 12:
            clone_pen = -6000.0

    # Minion pressure penalty (e.g., Baxter's Mousers)
    minions = [e for e in read_entities(ram) if e.slot != boss_slot]
    minion_pen = -sum(e.hp for e in minions) * 25.0

    y_min, y_max = STAGE_SAFE_Y.get(stage, (136, 212))
    fire_pen = -400.0 if py > y_max else 0.0
    hit_pen = -200.0 if iframes > 0 else 0.0
    low_hp_pen = -12000.0 if 0 < hp <= 12 else 0.0
    hp_weight = float(ctx.get("hp_weight", 650.0))

    dmg_dealt = max(0, init_boss_hp - boss_hp)
    val = (
        dmg_dealt * 2200.0
        + hp * hp_weight
        + lives * 25000.0
        + pts * 5.0
        + minion_pen
        + clone_pen
        + fire_pen
        + hit_pen
        + low_hp_pen
        - deaths * 45000.0
        - frame * 0.25
    )
    bucket = (boss_hp // 4, hp // 4, px // 24, py // 24, len(minions))
    return val, bucket, False, False


def run_segment(
    start_state: bytes,
    factory: NesFastFactory,
    *,
    ctx: dict[str, Any],
    eval_fn: Any = eval_stage,
    overrides: Sequence[str] = WAVE_OVERRIDES,
    chunk: int = 12,
    width: int = 8,
    max_steps: int = 400,
    jobs: int = 0,
    early_check_every: int = 4,
    max_per_bucket: int = 2,
    max_wall_s: float = 25.0,
    stall_steps: int = 40,
    log_every: int = 25,
    use_dedup: bool = True,
    dedup_scope: str = "layer",
) -> SearchResult:
    """Run policy-guided parallel beam search for one TMNT II segment."""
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
        jobs=jobs,
        user_ctx=ctx,
        early_check_every=early_check_every,
        stop_on_first=True,
        max_per_bucket=max_per_bucket,
        max_wall_s=max_wall_s,
        stall_steps=stall_steps,
        log_every=log_every,
        dedup=use_dedup,
        dedup_addrs=TMNT_DEDUP_ADDRS if use_dedup else None,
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
    env = make_tmnt_fast_env(render=render)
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
