"""Fast pure-WRAM combat & navigation policy for Super Double Dragon.

Operates directly on ``FastEnv.wram`` (zero RAM writes, pure controller inputs)
so parallel ``race_trials`` workers can evaluate combat/navigation variants at
~1,500+ FPS per core and emit exact ``(N, 12)`` int8 action tapes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from super_double_dragon.ram import (
    ADDR_CREDITS,
    ADDR_FLOOR,
    ADDR_LIVES,
    ADDR_PLAYER_PAGE,
    ADDR_SCENE_LOCK,
    ADDR_SCENE_SUB,
    ADDR_STAGE,
    MAX_GAMEPLAY_AREA,
    MIN_GAMEPLAY_AREA,
    OFF_FACING,
    OFF_HP,
    OFF_KIND,
    OFF_STATUS,
    OFF_WORLD_X,
    OFF_Y,
    OFF_Z,
)

# SNES button bitmasks matching retro_harness.search.SNES_BUTTONS:
# ("B", "Y", "SELECT", "START", "UP", "DOWN", "LEFT", "RIGHT", "A", "X", "L", "R")
M_IDLE = 0
M_B = 1 << 0
M_Y = 1 << 1
M_SEL = 1 << 2
M_ST = 1 << 3
M_U = 1 << 4
M_D = 1 << 5
M_L = 1 << 6
M_R = 1 << 7
M_A = 1 << 8
M_X = 1 << 9
M_LB = 1 << 10
M_RB = 1 << 11

_BITS_12 = 1 << np.arange(12, dtype=np.uint16)


def masks_to_actions(masks: list[int] | np.ndarray) -> np.ndarray:
    """Convert uint16 button bitmasks into an ``(N, 12)`` int8 action tape."""
    arr = np.asarray(masks, dtype=np.uint16)
    if arr.size == 0:
        return np.zeros((0, 12), dtype=np.int8)
    return ((arr[:, None] & _BITS_12[None, :]) != 0).astype(np.int8)


def s16(w: Any, addr: int) -> int:
    """Read a signed 16-bit little-endian integer from WRAM."""
    v = int(w[addr]) | (int(w[addr + 1]) << 8)
    return v - 65536 if v >= 32768 else v


def read_snapshot(w: Any) -> dict[str, Any]:
    """Read compact diagnostics from WRAM without heavy allocations."""
    stage = int(w[ADDR_STAGE])
    pp = int(w[ADDR_PLAYER_PAGE])
    pb = (pp << 8) if 2 <= pp < 0x18 else 0x1200
    hp = int(w[pb + OFF_HP])
    pwx = s16(w, pb + OFF_WORLD_X)
    py = 255 - int(w[pb + OFF_Y])
    pz = s16(w, pb + OFF_Z)
    enemies = []
    for p in range(2, 0x18):
        if p == pp:
            continue
        b = p << 8
        if w[b + OFF_STATUS] == 3 and w[b + OFF_KIND] != 0xFF:
            enemies.append(
                (
                    b,
                    int(w[b + OFF_KIND]),
                    s16(w, b + OFF_WORLD_X),
                    255 - int(w[b + OFF_Y]),
                    s16(w, b + OFF_Z),
                    int(w[b + OFF_HP]),
                )
            )
    return {
        "stage": stage,
        "pp": pp,
        "hp": hp,
        "lives": int(w[ADDR_LIVES]),
        "credits": int(w[ADDR_CREDITS]),
        "pwx": pwx,
        "py": py,
        "pz": pz,
        "scene_lock": int(w[ADDR_SCENE_LOCK]),
        "scene_sub": int(w[ADDR_SCENE_SUB]),
        "floor": int(w[ADDR_FLOOR]),
        "enemies": enemies,
    }


@dataclass(frozen=True)
class CombatConfig:
    """Tunable parameters for one trial of :func:`run_segment`."""

    name: str = "default"
    # block_catch | block_combo | fast_combo | jump_kick | kite_block | y_combo
    style: str = "block_catch"
    attack_range: int = 40
    y_tol: int = 6
    block_frames: int = 16
    init_delay: int = 0
    use_jump_approach: bool = False
    step_cadence: int = 2
    max_frames: int = 4500
    stall_limit: int = 2400
    allow_continue: bool = True
    chasm_jump_x: int | None = None
    nav_phase_offset: int = 0


@dataclass(frozen=True)
class SegmentTrialResult:
    """Result returned by a parallel worker for one :class:`CombatConfig`."""

    config_name: str
    reached_target: bool
    ended_game_over: bool
    stalled: bool
    frames: int
    end_stage: int
    end_hp: int
    end_lives: int
    end_credits: int
    end_pwx: int
    end_py: int
    end_pz: int
    min_hp_seen: int
    lives_lost: int
    credits_used: int
    damage_dealt: int
    kills: int
    enemies_left: int
    score: float
    masks: list[int]
    final_state: bytes | None


def _combat_action(
    cfg: CombatConfig,
    f: int,
    dx: int,
    dy: int,
    facing_left: bool,
    stall: int,
    sandwiched: bool,
    sand_escape_dir: int,
) -> int:
    """Choose a SNES bitmask when fighting an enemy on the same elevation."""
    wrong_facing = (dx < -1 and not facing_left) or (dx > 1 and facing_left)
    dir_to = M_R if dx >= 0 else M_L
    dir_away = M_L if dx >= 0 else M_R

    # 1. Obstacle / edge / offscreen lure when stalled at distance
    if abs(dx) > cfg.attack_range and stall > 44:
        ph = ((stall - 44) // 48) % 5
        if ph == 0:
            return M_D | dir_to
        if ph == 1:
            return M_U | dir_to
        if ph == 2:
            return (M_X | dir_to) if (f % 16) < 6 else dir_to
        if ph == 3:
            return dir_away
        return M_D

    # 2. Bear-hug / stalemate / corner-trap breaker (only after long stall so we
    # never interrupt a winning block-catch or y_combo exchange on bosses!)
    if stall > 140 and (stall % 48) < 20:
        c = stall % 20
        if c < 6:
            return dir_away
        if c < 10:
            return M_X | dir_to
        if c < 16:
            return M_A | dir_to
        return M_Y

    # 3. Crowd-kite anti-sandwich escape
    if cfg.style == "kite_block" and sandwiched and (f % 60) < 22:
        c = f % 22
        if c < 6:
            return M_X | sand_escape_dir
        if c < 16:
            return M_A | sand_escape_dir
        return sand_escape_dir

    # 4. Vertical lane alignment
    if abs(dy) > cfg.y_tol:
        vert = M_U if dy < 0 else M_D
        if abs(dx) > cfg.attack_range + 20:
            return vert | dir_to
        return vert

    # 5. Mid-range flying jump-kick approach
    if (
        (cfg.use_jump_approach or cfg.style == "jump_kick")
        and cfg.attack_range + 8 <= abs(dx) <= 95
        and abs(dy) <= cfg.y_tol + 4
    ):
        c = f % 28
        if c < 4:
            return M_X | dir_to
        if 4 <= c < 16:
            return M_A | dir_to
        if c < 22:
            return dir_to
        return M_B

    # 6. Horizontal approach
    if abs(dx) > cfg.attack_range:
        return dir_to

    # 7. Turn to face target before attacking/blocking
    if wrong_facing:
        return M_L if dx < 0 else M_R

    # 8. Close-quarters combat cadence by style
    if cfg.style == "block_catch":
        # Heavy guard (catches enemy punches/kicks -> counter-throw/beatdown!)
        bf = max(10, cfg.block_frames)
        cycle = bf + 10
        c = f % cycle
        if c < bf:
            return M_B
        rem = c - bf
        if rem < 4:
            return M_A
        if rem < 8:
            return M_Y
        return M_IDLE

    if cfg.style == "y_combo":
        bf = max(2, cfg.block_frames)
        cycle = 4 + bf + 2
        c = f % cycle
        if c < 4:
            return M_Y
        if c < 4 + bf:
            return M_B
        return M_IDLE

    if cfg.style == "fast_combo":
        c = f % 16
        if c < 4:
            return M_Y
        if c < 6:
            return M_IDLE
        if c < 10:
            return M_A
        if c < 12:
            return M_IDLE
        return M_B if cfg.block_frames > 0 else M_Y

    if cfg.style == "jump_kick":
        c = f % 30
        if c < 10:
            return M_B
        if c < 14:
            return M_Y
        if c < 16:
            return M_IDLE
        if c < 20:
            return M_X | dir_to
        if c < 28:
            return M_A | dir_to
        return M_IDLE

    # Default: block_combo / kite_block
    bf = max(0, cfg.block_frames)
    cycle = bf + 14
    c = f % cycle
    if c < bf:
        return M_B
    rem = c - bf
    if rem < 5:
        return M_Y
    if rem < 7:
        return M_IDLE
    if rem < 12:
        return M_A
    return M_IDLE


def _nav_action(
    stage: int,
    pwx: int,
    py: int,
    pz: int,
    f: int,
    stall: int,
    nav_state: list[int],
    cfg: CombatConfig,
) -> int:
    """Choose navigation bitmask when no reachable enemy is on the same floor."""
    # Mission 1 top floor scrolls left
    if stage == 0x13:
        if stall < 100:
            return M_L
        ph = ((stall - 100) // 80) % 3
        return (M_U | M_L, M_D | M_L, M_L)[ph]

    # Mission 2 airport spiral walkway (long holds required)
    if stage == 0x15:
        phase = (nav_state[0] + cfg.nav_phase_offset) % 2200
        nav_state[0] += cfg.step_cadence
        if phase < 800:
            return M_L
        if phase < 1200:
            return M_D
        if phase < 1800:
            return M_R
        return M_D

    # Mission 2 runway
    if stage == 0x16:
        return M_D | M_R

    # Mission 3 gym floor 1 stairs (0x18): stairs start around pwx~290 and climb UP-RIGHT
    if stage == 0x18:
        if stall > 60 or nav_state[1] != 0:
            phase = (nav_state[0] + cfg.nav_phase_offset) % 700
            nav_state[0] += cfg.step_cadence
            nav_state[1] = 1
            if phase < 260:
                return M_L
            if phase < 320:
                return M_U
            return M_U | M_R
        return M_R

    # Mission 3 gym stairs (climb up-left)
    if stage == 0x19:
        phase = (nav_state[0] + cfg.nav_phase_offset) % 1600
        nav_state[0] += cfg.step_cadence
        if phase < 500:
            return M_L
        if phase < 1100:
            return M_U | M_L
        return M_U

    # Mission 5 fire escape climb (pwx >= 1000 in 0x1d)
    if stage == 0x1D and pwx >= 1000:
        if stall > 0:
            nav_state[2] += cfg.step_cadence
        else:
            nav_state[2] = 0
        if nav_state[2] > 64:
            nav_state[1] ^= 1
            nav_state[2] = 0
        return (M_L | M_U) if nav_state[1] == 0 else M_R

    # Mission 5 fire escape descent (0x1e)
    if stage == 0x1E:
        if stall > 0:
            nav_state[2] += cfg.step_cadence
        else:
            nav_state[2] = 0
        if nav_state[2] > 64:
            nav_state[1] ^= 1
            nav_state[2] = 0
        return (M_R | M_D) if nav_state[1] == 0 else (M_L | M_D)

    # Mission 6 rope bridge hopper (deterministic pwx-triggered jumps, 0 falls!)
    if stage == 0x1F and pwx >= 920:
        if py > 234:
            return M_U | M_R
        if py < 222:
            return M_D | M_R
        if pwx >= 980 and pz == 48 and ((pwx - 984) % 65) <= 6:
            return M_X | M_R
        return M_R

    # Default rightward progression with automatic obstacle dodge
    if stall < 64:
        return M_R
    ph = ((stall - 64) // 64) % 7
    if ph == 0:
        return M_D | M_R
    if ph == 1:
        return M_U | M_R
    if ph == 2:
        return (M_X | M_R) if (f % 16) < 6 else M_R
    if ph == 3:
        return M_D
    if ph == 4:
        return M_U
    if ph == 5:
        return M_L | M_U
    return M_L


def run_segment(
    env: Any,
    target_stages: set[int] | frozenset[int],
    cfg: CombatConfig,
    *,
    stop_at_pwx: int | None = None,
    stop_on_non_gameplay: bool = False,
) -> SegmentTrialResult:
    """Run ``cfg`` on ``env`` for up to ``cfg.max_frames`` or until target reached."""
    w = env.wram
    init_snap = read_snapshot(w)
    start_stage = init_snap["stage"]
    start_credits = init_snap["credits"]
    start_pwx = init_snap["pwx"]
    start_pz = init_snap["pz"]

    # Track true live player stats (avoids transition cutscene pp==0xFF artifacts)
    first_live_seen = False
    last_live_hp = 0
    last_live_lives = init_snap["lives"]
    last_live_pwx = start_pwx
    last_live_py = init_snap["py"]
    last_live_pz = start_pz
    lives_lost = 0
    prev_live_lives: int | None = None
    prev_live_credits = start_credits

    # Track enemy damage & kills accurately across the chunk
    prev_enemies: dict[int, int] = {}
    damage_dealt = 0
    kills = 0
    max_pwx_seen = start_pwx
    min_pwx_seen = start_pwx
    max_pz_seen = start_pz
    min_pz_seen = start_pz

    masks: list[int] = []
    cadence = max(1, int(cfg.step_cadence))

    for _ in range(cfg.init_delay):
        env.em.step_mask(M_IDLE)
        masks.append(M_IDLE)

    stall = 0
    last_pos = (start_pwx, start_pz)
    last_sig: tuple[int, ...] | None = None
    sig_same = 0
    nav_state = [0, 0, 0]
    min_hp = 88
    dead_frames = 0
    entered_gameplay = MIN_GAMEPLAY_AREA <= start_stage <= MAX_GAMEPLAY_AREA

    reached = False
    game_over = False
    stalled = False

    f = len(masks)
    while f < cfg.max_frames:
        stage = int(w[ADDR_STAGE])
        pp = int(w[ADDR_PLAYER_PAGE])
        lives = int(w[ADDR_LIVES])
        credits = int(w[ADDR_CREDITS])

        if MIN_GAMEPLAY_AREA <= stage <= MAX_GAMEPLAY_AREA:
            entered_gameplay = True

        if stage in target_stages and stage != start_stage:
            reached = True
            break
        if (
            stop_on_non_gameplay
            and entered_gameplay
            and (stage < MIN_GAMEPLAY_AREA or stage > MAX_GAMEPLAY_AREA)
        ):
            reached = True
            break

        if entered_gameplay and stage in (0x00, 0x01, 0x04, 0x05) and not stop_on_non_gameplay:
            game_over = True
            break

        # Detect continue usage
        if credits < prev_live_credits:
            lives_lost += (prev_live_credits - credits) * 3
            prev_live_credits = credits
            prev_live_lives = None

        if not (MIN_GAMEPLAY_AREA <= stage <= MAX_GAMEPLAY_AREA) or not (2 <= pp < 0x18):
            m = M_IDLE
            dead_frames += cadence
            # Only pulse START when player actor is unallocated (pp==0xFF) on Continue screen
            if (
                cfg.allow_continue
                and pp == 0xFF
                and lives == 0
                and dead_frames > 220
                and credits > 0
                and (f % 40) < 6
            ):
                m = M_ST
            for _ in range(cadence):
                env.em.step_mask(m)
                masks.append(m)
            f += cadence
            continue

        pb = pp << 8
        hp = int(w[pb + OFF_HP])
        p_st = int(w[pb + OFF_STATUS])
        # Note: p_st == 3 with hp == 0 means Billy is still standing on his last
        # pixel of health (same as enemies at HP0); keep fighting and NEVER press START!
        if p_st != 3:
            dead_frames += cadence
            m = M_IDLE
            for _ in range(cadence):
                env.em.step_mask(m)
                masks.append(m)
            f += cadence
            continue

        # Live playable frame!
        dead_frames = 0
        if not first_live_seen:
            first_live_seen = True
            prev_live_lives = lives
            start_pwx = s16(w, pb + OFF_WORLD_X)
            start_pz = s16(w, pb + OFF_Z)
            max_pwx_seen = min_pwx_seen = start_pwx
            max_pz_seen = min_pz_seen = start_pz
        else:
            if prev_live_lives is not None and lives < prev_live_lives:
                lives_lost += prev_live_lives - lives
            prev_live_lives = lives

        last_live_hp = hp
        last_live_lives = lives
        if hp < min_hp:
            min_hp = hp

        pwx = s16(w, pb + OFF_WORLD_X)
        py = 255 - int(w[pb + OFF_Y])
        pz = s16(w, pb + OFF_Z)
        last_live_pwx, last_live_py, last_live_pz = pwx, py, pz
        if pwx > max_pwx_seen:
            max_pwx_seen = pwx
        if pwx < min_pwx_seen:
            min_pwx_seen = pwx
        if pz > max_pz_seen:
            max_pz_seen = pz
        if pz < min_pz_seen:
            min_pz_seen = pz

        facing_left = (int(w[pb + OFF_FACING]) & 0x80) != 0

        if stop_at_pwx is not None and pwx >= stop_at_pwx:
            reached = True
            break

        if abs(pwx - last_pos[0]) <= 1 and abs(pz - last_pos[1]) <= 1:
            stall += cadence
        else:
            stall = 0
            last_pos = (pwx, pz)

        # Scan active enemies and accumulate damage_dealt / kills
        best = None
        best_d = 999999
        diff_elev = False
        has_left = False
        has_right = False
        cur_enemies: dict[int, int] = {}
        for p in range(2, 0x18):
            if p == pp:
                continue
            b = p << 8
            if w[b + OFF_STATUS] == 3 and w[b + OFF_KIND] != 0xFF:
                ehp = int(w[b + OFF_HP])
                cur_enemies[b] = ehp
                if b in prev_enemies and ehp < prev_enemies[b]:
                    damage_dealt += prev_enemies[b] - ehp
                ewx = s16(w, b + OFF_WORLD_X)
                ey = 255 - int(w[b + OFF_Y])
                ez = s16(w, b + OFF_Z)
                dz = abs(ez - pz)
                if dz <= 30:
                    if ewx < pwx - 15:
                        has_left = True
                    elif ewx > pwx + 15:
                        has_right = True
                d = abs(ewx - pwx) + 2 * abs(ey - py) + (2000 if dz > 30 else 0)
                if d < best_d:
                    best_d = d
                    best = (b, int(w[b + OFF_KIND]), ewx, ey, ez, ehp)
                    diff_elev = dz > 30
        for old_b in prev_enemies:
            if old_b not in cur_enemies:
                kills += 1
        prev_enemies = cur_enemies

        # Periodic stall detection
        if (f % 400) < cadence:
            sig = (stage, pwx // 4, py // 4, pz // 4, best[0] if best else 0, best[5] if best else 0)
            if sig == last_sig:
                sig_same += 1
                if sig_same * 400 >= cfg.stall_limit:
                    stalled = True
                    break
            else:
                last_sig = sig
                sig_same = 0

        # Mission 6 bottom-cliff pit guard
        if stage == 0x1F and py > 234 and pwx > 620:
            m = M_U
        elif best is None or diff_elev:
            m = _nav_action(stage, pwx, py, pz, f, stall, nav_state, cfg)
        else:
            nav_state[0] = 0
            _, _, ewx, ey, _, _ = best
            dx = ewx - pwx
            dy = ey - py
            sandwiched = has_left and has_right
            sand_escape = M_L if pwx > 160 else M_R
            m = _combat_action(cfg, f, dx, dy, facing_left, stall, sandwiched, sand_escape)

        for _ in range(cadence):
            env.em.step_mask(m)
            masks.append(m)
        f += cadence

    end_snap = read_snapshot(w)
    credits_used = max(0, start_credits - end_snap["credits"])

    # Spatial progress tailored to area direction
    cur_st = start_stage if reached else end_snap["stage"]
    if cur_st in (0x13, 0x19):
        spatial = max(0, start_pwx - min_pwx_seen) * 12.0 + max(0, max_pz_seen - start_pz) * 20.0
    elif cur_st == 0x18:
        spatial = max(0, max_pwx_seen - start_pwx) * 10.0 + max(0, max_pz_seen - start_pz) * 40.0
    elif cur_st == 0x1D and last_live_pwx >= 950:
        spatial = max(0, max_pz_seen - start_pz) * 40.0 + max(0, max_pwx_seen - start_pwx) * 10.0
    elif cur_st == 0x1E:
        spatial = max(0, start_pz - min_pz_seen) * 40.0
    else:
        spatial = max(0, max_pwx_seen - start_pwx) * 15.0

    # Unified monotonic score:
    # 1. Reaching target stage dominates (+1,000,000)
    # 2. Avoid game over (-500,000), credits used (-50,000), lives lost (-8,000)
    # 3. Preserve HP (+80/HP) while aggressively dealing damage (+60/dmg, +2500/kill) & advancing
    score = 0.0
    if reached:
        score += 1_000_000.0
    if game_over:
        score -= 500_000.0
    if stalled:
        score -= 20_000.0
    # Never accept a Mission 6 chunk ending mid-fall into a pit/chasm!
    if cur_st == 0x1F and not reached and last_live_pz < 25:
        score -= 60_000.0
    score -= credits_used * 50_000.0
    score -= lives_lost * 8_000.0
    score += last_live_hp * 80.0
    score += damage_dealt * 60.0
    score += kills * 2_500.0
    score += spatial
    score -= len(masks) * 0.1

    final_state = env.em.get_state() if (reached or not game_over) else None
    return SegmentTrialResult(
        config_name=cfg.name,
        reached_target=reached,
        ended_game_over=game_over,
        stalled=stalled,
        frames=len(masks),
        end_stage=end_snap["stage"],
        end_hp=last_live_hp,
        end_lives=last_live_lives,
        end_credits=end_snap["credits"],
        end_pwx=last_live_pwx,
        end_py=last_live_py,
        end_pz=last_live_pz,
        min_hp_seen=min_hp,
        lives_lost=lives_lost,
        credits_used=credits_used,
        damage_dealt=damage_dealt,
        kills=kills,
        enemies_left=len(end_snap["enemies"]),
        score=score,
        masks=masks,
        final_state=final_state,
    )


def default_trial_configs(
    *,
    max_frames: int = 3000,
    stall_limit: int = 2400,
    allow_continue: bool = True,
    chasm_jump_x: int | None = None,
) -> list[CombatConfig]:
    """Return 8 proven high-survival combat/timing configs for 4-worker racing."""
    return [
        CombatConfig("y_b4_c0", "y_combo", 38, 6, 4, 0, False, 2, max_frames, stall_limit, allow_continue, chasm_jump_x, 0),
        CombatConfig("y_b6_c5", "y_combo", 40, 6, 6, 5, False, 2, max_frames, stall_limit, allow_continue, chasm_jump_x, 300),
        CombatConfig("y_b8_c11", "y_combo", 42, 6, 8, 11, False, 2, max_frames, stall_limit, allow_continue, chasm_jump_x, 600),
        CombatConfig("catch_12", "block_catch", 38, 6, 12, 0, False, 2, max_frames, stall_limit, allow_continue, chasm_jump_x, 900),
        CombatConfig("catch_16", "block_catch", 40, 6, 16, 3, False, 2, max_frames, stall_limit, allow_continue, chasm_jump_x, 200),
        CombatConfig("catch_20", "block_catch", 42, 7, 20, 7, False, 2, max_frames, stall_limit, allow_continue, chasm_jump_x, 500),
        CombatConfig("block_c0", "block_combo", 40, 6, 10, 0, False, 2, max_frames, stall_limit, allow_continue, chasm_jump_x, 800),
        CombatConfig("fast_c7", "fast_combo", 42, 6, 4, 7, False, 2, max_frames, stall_limit, allow_continue, chasm_jump_x, 1100),
    ]


def extended_trial_configs(
    *,
    max_frames: int = 3000,
    stall_limit: int = 2400,
    allow_continue: bool = True,
    chasm_jump_x: int | None = None,
) -> list[CombatConfig]:
    """Return 12 extra defensive/phase-shifted configs used when pass 1 loses a life."""
    return [
        CombatConfig("y_b4_c2", "y_combo", 36, 5, 4, 2, False, 2, max_frames, stall_limit, allow_continue, chasm_jump_x, 100),
        CombatConfig("y_b6_c9", "y_combo", 40, 5, 6, 9, False, 2, max_frames, stall_limit, allow_continue, chasm_jump_x, 400),
        CombatConfig("y_b10_c14", "y_combo", 42, 6, 10, 14, False, 2, max_frames, stall_limit, allow_continue, chasm_jump_x, 700),
        CombatConfig("y_b12_c19", "y_combo", 44, 7, 12, 19, False, 2, max_frames, stall_limit, allow_continue, chasm_jump_x, 1000),
        CombatConfig("catch_14_c1", "block_catch", 36, 5, 14, 1, False, 2, max_frames, stall_limit, allow_continue, chasm_jump_x, 150),
        CombatConfig("catch_18_c8", "block_catch", 40, 6, 18, 8, False, 2, max_frames, stall_limit, allow_continue, chasm_jump_x, 450),
        CombatConfig("catch_24_c13", "block_catch", 42, 6, 24, 13, False, 2, max_frames, stall_limit, allow_continue, chasm_jump_x, 750),
        CombatConfig("catch_28_c21", "block_catch", 44, 7, 28, 21, False, 2, max_frames, stall_limit, allow_continue, chasm_jump_x, 1050),
        CombatConfig("kite_b12", "kite_block", 40, 6, 12, 4, True, 2, max_frames, stall_limit, allow_continue, chasm_jump_x, 250),
        CombatConfig("kite_b16", "kite_block", 42, 6, 16, 10, True, 2, max_frames, stall_limit, allow_continue, chasm_jump_x, 550),
        CombatConfig("jump_b10", "jump_kick", 42, 6, 10, 6, True, 2, max_frames, stall_limit, allow_continue, chasm_jump_x, 850),
        CombatConfig("block_c15", "block_combo", 38, 5, 14, 15, False, 2, max_frames, stall_limit, allow_continue, chasm_jump_x, 1150),
    ]


def trial_worker(
    env: Any, job: tuple[frozenset[int], CombatConfig, int | None, bool]
) -> SegmentTrialResult:
    """Picklable worker entry point for :func:`retro_harness.search.race_trials`."""
    target_stages, cfg, stop_at_pwx, stop_on_non_gameplay = job
    return run_segment(
        env,
        target_stages,
        cfg,
        stop_at_pwx=stop_at_pwx,
        stop_on_non_gameplay=stop_on_non_gameplay,
    )
