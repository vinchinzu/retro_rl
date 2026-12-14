"""Fast parallel receding-horizon beam search solver for Final Fight (SNES).

Uses ``retro_harness.fastcore`` (``SnesFastFactory``, ``StateSlots``, C++
``run_cycle``) with 100% bit-exact WRAM parity against ``stable-retro`` from
cold power-on (``retro.State.NONE``). Zero RAM writes, zero mid-run state loads
during replay.
"""

from __future__ import annotations

import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from retro_harness.fastcore import StateSlots, available as fastcore_available, make_fast_env
from retro_harness.fastcore.pool import SearchContext, get_pool, make_state_slots, worker_ctx, worker_env
from retro_harness.search import SNES_BUTTONS, SnesFastFactory, chord_cycle

# ---------------------------------------------------------------------------
# True Final Fight (SNES, USA) WRAM layout (verified on ROM)
# ---------------------------------------------------------------------------
ADDR_GAME_STATUS = 0x0CA0
ADDR_ROUND = 0x0CB0
ADDR_AREA = 0x0CB1
ADDR_ROUNDS_CLEARED = 0x0CB2
ADDR_LEVEL_END = 0x0CD0
ADDR_BOSS_DEAD_FLAG = 0x0CD2
ADDR_GO_FLASHING = 0x0CD7
ADDR_CAMERA_X = 0x0E07

PLAYER_BASE = 0x0D00
# Uniform 0xA0 stride: 3 regular enemy slots + 1 boss slot.
ENEMY_BASES: tuple[int, ...] = (0x1000, 0x10A0, 0x1140)
BOSS_BASE = 0x11E0
ALL_FOE_BASES: tuple[int, ...] = (0x1000, 0x10A0, 0x1140, 0x11E0)
# Object / barrel / item / food slots start at 0x1280 (stride 0xA0).
OBJ_BASES: tuple[int, ...] = (0x1280, 0x1320, 0x13C0, 0x1460)

OFF_STATUS = 0x00
OFF_X = 0x07
OFF_JUMP_Y = 0x0A
OFF_Y = 0x0D
OFF_HP = 0x14      # signed 16-bit (<h)
OFF_DISP_HP = 0x16 # signed 16-bit (<h)
OFF_MAX_HP = 0x18  # unsigned 16-bit (<H)
OFF_LIVES = 0x6E

_BITS = 1 << np.arange(12, dtype=np.uint16)


def chord_to_masks(text: str) -> np.ndarray:
    """Convert a chord cycle string into a contiguous uint16 button-bitmask array."""
    cyc = chord_cycle(text, system="snes")
    masks = np.zeros(len(cyc), dtype=np.uint16)
    for i, row in enumerate(cyc):
        masks[i] = int(_BITS[row != 0].sum())
    return np.ascontiguousarray(masks, dtype=np.uint16)


def expand_chords_snes(chords: Sequence[str], chunk: int) -> np.ndarray:
    """Expand chord strings played for ``chunk`` frames each into ``(N, 12)`` int8."""
    if not chords:
        return np.zeros((0, 12), dtype=np.int8)
    rows: list[np.ndarray] = []
    for text in chords:
        cyc = chord_cycle(text, system="snes")
        clen = len(cyc)
        if clen == 1:
            rows.append(np.repeat(cyc, chunk, axis=0))
        else:
            rows.append(cyc[np.arange(chunk) % clen])
    return np.concatenate(rows, axis=0).astype(np.int8, copy=False)


# ---------------------------------------------------------------------------
# Snapshot parsing (true signed 16-bit HP and 0xA0 entity stride)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FoeSnap:
    slot: int
    base: int
    status: int
    x: int
    y: int
    hp: int
    max_hp: int
    is_boss: bool

    @property
    def alive(self) -> bool:
        # In Final Fight SNES, hp == 0 is STILL ALIVE (1 pixel left); enemies
        # die when signed 16-bit hp drops < 0. Checking 0 < max_hp < 2000 also
        # excludes unspawned boss slots (max_hp == 0) and non-fighter objects.
        return self.status in (0x01, 0x03) and self.hp >= 0 and 0 < self.max_hp < 2000

    @property
    def eff_hp(self) -> int:
        return (self.hp + 1) if self.alive else 0


@dataclass(frozen=True)
class FFSnap:
    game_status: int
    round_id: int
    area: int
    rounds_cleared: int
    level_end: int
    boss_dead: int
    go_flashing: int
    camera_x: int
    p_status: int
    px: int
    py: int
    p_hp: int
    p_max_hp: int
    lives: int
    foes: tuple[FoeSnap, ...]

    @property
    def living_foes(self) -> tuple[FoeSnap, ...]:
        return tuple(f for f in self.foes if f.alive)

    @property
    def total_foe_hp(self) -> int:
        return sum(f.eff_hp for f in self.foes if f.alive)

    @property
    def boss(self) -> FoeSnap | None:
        b = self.foes[-1]
        return b if b.alive else None

    @property
    def player_dead(self) -> bool:
        return self.lives == 0 and (self.p_hp <= 0 or self.p_status == 0)


def read_snap(wram: bytes | bytearray | memoryview) -> FFSnap:
    """Fast direct WRAM parse using true signed 16-bit HP and 0xA0 entity stride."""
    gs = wram[ADDR_GAME_STATUS]
    rd = wram[ADDR_ROUND]
    ar = wram[ADDR_AREA]
    rc = wram[ADDR_ROUNDS_CLEARED]
    le = wram[ADDR_LEVEL_END]
    bd = wram[ADDR_BOSS_DEAD_FLAG]
    go = wram[ADDR_GO_FLASHING]
    cam = struct.unpack_from("<H", wram, ADDR_CAMERA_X)[0]

    pst = wram[PLAYER_BASE + OFF_STATUS]
    px = struct.unpack_from("<H", wram, PLAYER_BASE + OFF_X)[0]
    py = struct.unpack_from("<H", wram, PLAYER_BASE + OFF_Y)[0]
    php = struct.unpack_from("<h", wram, PLAYER_BASE + OFF_HP)[0]
    pmhp = struct.unpack_from("<H", wram, PLAYER_BASE + OFF_MAX_HP)[0]
    lives = wram[PLAYER_BASE + OFF_LIVES]

    foes: list[FoeSnap] = []
    for idx, base in enumerate(ALL_FOE_BASES):
        st = wram[base + OFF_STATUS]
        fx = struct.unpack_from("<H", wram, base + OFF_X)[0]
        fy = struct.unpack_from("<H", wram, base + OFF_Y)[0]
        fhp = struct.unpack_from("<h", wram, base + OFF_HP)[0]
        fmhp = struct.unpack_from("<H", wram, base + OFF_MAX_HP)[0]
        foes.append(
            FoeSnap(
                slot=idx,
                base=base,
                status=st,
                x=fx,
                y=fy,
                hp=fhp,
                max_hp=fmhp,
                is_boss=(base == BOSS_BASE),
            )
        )
    return FFSnap(
        game_status=gs,
        round_id=rd,
        area=ar,
        rounds_cleared=rc,
        level_end=le,
        boss_dead=bd,
        go_flashing=go,
        camera_x=cam,
        p_status=pst,
        px=px,
        py=py,
        p_hp=php,
        p_max_hp=pmhp,
        lives=lives,
        foes=tuple(foes),
    )


# ---------------------------------------------------------------------------
# Cold boot script (Options -> Easy 01/01, 9 lives -> Cody -> Stage 1)
# ---------------------------------------------------------------------------
def _btn_row(*names: str) -> np.ndarray:
    row = np.zeros(12, dtype=np.int8)
    for nm in names:
        row[SNES_BUTTONS.index(nm)] = 1
    return row


def build_cold_boot_easy_tape(
    rom_path: str | Path,
    cold_state: bytes,
    *,
    character: str = "cody",
) -> tuple[np.ndarray, bytes, FFSnap]:
    """Generate a clean cold power-on tape into Stage 1 on Easy (01/01, 9 lives).

    Uses Final Fight SNES's built-in Option Mode (L + START at Title Screen).
    Runs with ``skip_dsp=False`` for 100% bit-exact parity with ``stable-retro``.
    """
    env = make_fast_env(rom_path, skip_dsp=False)
    if not env.em.set_state(cold_state):
        raise RuntimeError("Failed to restore cold_state")

    idle = _btn_row()
    B = _btn_row("B")
    X = _btn_row("X")
    D = _btn_row("DOWN")
    R = _btn_row("RIGHT")
    ST = _btn_row("START")
    LSH = _btn_row("L")
    L_ST = _btn_row("L", "START")

    actions: list[np.ndarray] = []

    def run(act: np.ndarray, n: int) -> None:
        for _ in range(n):
            actions.append(act)
            env.step(act)

    def tap(act: np.ndarray, hold: int = 3, wait: int = 6) -> None:
        run(act, hold)
        run(idle, wait)

    # 1. Skip intro to Title Screen
    run(idle, 310)
    tap(ST, 4, 180)
    # 2. Enter Option Mode via L + START
    run(LSH, 8)
    tap(L_ST, 6, 110)
    # 3. DIFFICULTY..a: 04 -> 01
    for _ in range(3):
        tap(B)
    # 4. DIFFICULTY..b: 02 -> 01
    tap(D)
    tap(B)
    # 5. PLAYER: 06 -> 09 (9 lives)
    tap(D)
    for _ in range(3):
        tap(X)
    # 6. Keep EXTEND at 200000 EVERY; move down to EXIT (6 downs)
    for _ in range(6):
        tap(D)
    # 7. Exit Option Mode
    tap(ST, 4, 40)

    # 8. Advance back through title screen -> character select -> Stage 1
    #    Wait until title screen appears (~250f) then press START, then select char
    picked_char = False
    for _ in range(45):
        tap(ST, 4, 25)
        snap = read_snap(env.wram)
        if snap.game_status in (0x02, 0x04, 0x06):
            picked_char = True
            break
    if not picked_char:
        raise RuntimeError("Cold boot did not reach Stage 1 opening")

    # Wait until ACTIVE_GAMEPLAY (0x06) and walk right slightly to enter Stage 1
    for _ in range(360):
        snap = read_snap(env.wram)
        if snap.game_status == 0x06 and snap.p_status == 0x03 and snap.p_hp > 0:
            break
        run(idle, 1)

    # Walk right until first camera scroll / ready
    for _ in range(60):
        run(R, 1)

    snap = read_snap(env.wram)
    if snap.game_status != 0x06 or snap.lives < 8:
        raise RuntimeError(f"Unexpected post-boot state: {snap}")
    tape = np.asarray(actions, dtype=np.int8)
    return tape, env.em.get_state(), snap


# ---------------------------------------------------------------------------
# Fast Parallel Beam Search (C++ run_cycle + /dev/shm StateSlots)
# ---------------------------------------------------------------------------
COMBAT_CHORDS: tuple[str, ...] = (
    # Movement (6 core directions + 2 retreats)
    "R",
    "L",
    "U",
    "D",
    "R+U",
    "R+D",
    "L+U",
    "L+D",
    # Punch / combo / grab-knee / throw / pickup (3)
    "Y/Y/-/-",
    "R+Y/R+Y/R/R",
    "L+Y/L+Y/L/L",
    # Jump kicks & invincible escape (3)
    "B+R/B+R/R/R/R/R+Y/R+Y/R+Y/R+Y/R/R/R",
    "B+L/B+L/L/L/L/L+Y/L+Y/L+Y/L+Y/L/L/L",
    "B+Y/B+Y/-/-",
)


@dataclass(frozen=True)
class BeamResult:
    found: bool
    frames: int
    chords: tuple[str, ...]
    actions: np.ndarray
    best_score: float
    final_state: bytes | None
    elapsed_s: float
    steps_run: int
    prefix_state: bytes | None = None
    prefix_frames: int = 0
    prefix_chords: tuple[str, ...] = ()


def _build_ff_worker_ctx(payload: dict[str, Any]) -> dict[str, Any]:
    slots = StateSlots(
        payload["slots_path"],
        payload["slot_size"],
        payload["slot_count"],
        create=False,
        seed_size=payload["seed_size"],
    )
    masks_list = [chord_to_masks(c) for c in payload["chords"]]
    return {
        "slots": slots,
        "masks": masks_list,
        "chunk": int(payload["chunk"]),
        "eval_fn": payload["eval_fn"],
        "user_ctx": payload["user_ctx"],
    }


def _ff_expand_worker(
    task: tuple[int, int, int, int, tuple[int, str]],
) -> list[tuple[int, int, float, Any, bool, bool, int]]:
    parent_idx, src_slot, dst_base, start_frame, ctx_info = task
    env = worker_env()
    ctx = worker_ctx(ctx_info[0], ctx_info[1], _build_ff_worker_ctx)
    slots: StateSlots = ctx["slots"]
    masks_list: list[np.ndarray] = ctx["masks"]
    chunk: int = ctx["chunk"]
    eval_fn = ctx["eval_fn"]
    user_ctx = ctx["user_ctx"]
    em = env.em
    wram = env.wram

    out: list[tuple[int, int, float, Any, bool, bool, int]] = []
    for c_idx, m_arr in enumerate(masks_list):
        slots.load(env, src_slot)
        em.run_cycle(m_arr.ctypes.data, len(m_arr), chunk)
        score, bucket, done, dead = eval_fn(wram, start_frame + chunk, user_ctx)
        if not dead:
            slots.save(env, dst_base + c_idx)
        out.append((parent_idx, c_idx, float(score), bucket, bool(done), bool(dead), chunk))
    return out


def ff_beam_search(
    start_state: bytes,
    factory: SnesFastFactory,
    eval_fn: Callable[[Any, int, Any], tuple[float, Any, bool, bool]],
    chords: Sequence[str] = COMBAT_CHORDS,
    *,
    chunk: int = 12,
    width: int = 10,
    max_steps: int = 10,
    jobs: int = 4,
    user_ctx: Any = None,
    stop_on_first: bool = True,
    max_per_bucket: int = 2,
) -> BeamResult:
    """Fast parallel beam search using ``StateSlots.slot()`` and C++ ``run_cycle``."""
    t0 = time.monotonic()
    chords_tuple = tuple(chords)
    n_chords = len(chords_tuple)
    jobs = min(max(1, int(jobs)), 4)  # hard cap at 4 workers

    pool_key = factory.pool_key()
    pool, owned = get_pool(pool_key, jobs, factory)
    max_children = max(width * n_chords, width)
    slots, root_slot = make_state_slots(start_state, max_children, pool=pool)

    # Node: (slot_idx, chord_indices_tuple, frames_run, score)
    frontier: list[tuple[int, tuple[int, ...], int, float]] = [(root_slot, (), 0, float("-inf"))]
    best_node = frontier[0]
    best_state_bytes: bytes | None = None
    found = False
    steps_run = 0

    payload = {
        "slots_path": slots.path,
        "slot_size": slots.size,
        "slot_count": slots.count,
        "seed_size": slots.seed_size,
        "chords": chords_tuple,
        "chunk": int(chunk),
        "eval_fn": eval_fn,
        "user_ctx": user_ctx,
    }

    try:
        with SearchContext(payload) as ctx_info:
            for step_i in range(max_steps):
                steps_run = step_i + 1
                write_bank = (step_i + 1) % 2
                tasks = [
                    (p_idx, node[0], slots.slot(write_bank, p_idx * n_chords), node[2], ctx_info)
                    for p_idx, node in enumerate(frontier)
                ]
                batches = pool.map(_ff_expand_worker, tasks, chunksize=1)
                candidates: list[tuple[float, Any, int, tuple[int, ...], int, bool]] = []
                winner: tuple[float, int, tuple[int, ...], int] | None = None
                for batch in batches:
                    for parent_idx, c_idx, score, bucket, done, dead, ran in batch:
                        if dead:
                            continue
                        _, p_path, p_frames, _ = frontier[parent_idx]
                        child_slot = slots.slot(write_bank, parent_idx * n_chords + c_idx)
                        child_path = p_path + (c_idx,)
                        child_frames = p_frames + ran
                        if done:
                            if winner is None or score > winner[0]:
                                winner = (score, child_slot, child_path, child_frames)
                        candidates.append((score, bucket, child_slot, child_path, child_frames, done))

                if winner is not None:
                    w_score, w_slot, w_path, w_frames = winner
                    found = True
                    best_node = (w_slot, w_path, w_frames, w_score)
                    best_state_bytes = bytes(slots.mm[w_slot * slots.stride : w_slot * slots.stride + slots.size])
                    if stop_on_first:
                        break

                if not candidates:
                    break

                candidates.sort(key=lambda item: item[0], reverse=True)
                next_frontier: list[tuple[int, tuple[int, ...], int, float]] = []
                bucket_counts: dict[Any, int] = {}
                for score, bucket, c_slot, c_path, c_frames, _ in candidates:
                    if bucket is not None:
                        cnt = bucket_counts.get(bucket, 0)
                        if cnt >= max_per_bucket:
                            continue
                        bucket_counts[bucket] = cnt + 1
                    next_frontier.append((c_slot, c_path, c_frames, score))
                    if len(next_frontier) >= width:
                        break
                if not next_frontier:
                    top = candidates[0]
                    next_frontier.append((top[2], top[3], top[4], top[0]))

                frontier = next_frontier

        # When no early-exit winner was found, ALWAYS select the best node at
        # the full search horizon (`frontier[0]`) so receding-horizon commitment
        # uses full lookahead instead of a shallow layer with smaller time penalty.
        if not found and frontier:
            best_node = frontier[0]
            bslot = best_node[0]
            best_state_bytes = bytes(slots.mm[bslot * slots.stride : bslot * slots.stride + slots.size])
    finally:
        slots.close()
        if owned:
            pool.close()
            pool.join()

    chosen_chords = tuple(chords_tuple[i] for i in best_node[1])
    actions = expand_chords_snes(chosen_chords, chunk)
    return BeamResult(
        found=found,
        frames=len(actions),
        chords=chosen_chords,
        actions=actions,
        best_score=best_node[3],
        final_state=best_state_bytes,
        elapsed_s=time.monotonic() - t0,
        steps_run=steps_run,
    )


# ---------------------------------------------------------------------------
# Combat / Stage Progress Evaluator (picklable module-level function)
# ---------------------------------------------------------------------------
def eval_combat_wave(wram: Any, frame: int, ctx: dict[str, Any]) -> tuple[float, Any, bool, bool]:
    """Evaluate a Final Fight state during combat/progression receding-horizon search.

    ``ctx`` keys:
      - start_round, start_area, start_rounds_cleared
      - start_cam, start_lives, start_hp
      - start_foe_hp, start_foe_count, start_boss_hp
      - start_slot_hp: tuple of 4 ints (initial hp per slot)
      - goal_mode: 'wave' | 'boss' | 'bonus' | 'advance'
    """
    snap = read_snap(wram)

    # Hard death / game over check
    if snap.player_dead:
        return -1e9, None, False, True

    start_round = ctx["start_round"]
    start_area = ctx["start_area"]
    start_rc = ctx["start_rounds_cleared"]
    start_cam = ctx["start_cam"]
    start_lives = ctx["start_lives"]
    start_hp = ctx["start_hp"]
    start_slot_hp: tuple[int, ...] = ctx["start_slot_hp"]
    goal_mode: str = ctx.get("goal_mode", "wave")

    # Detect stage / area / round clear!
    round_progressed = (
        snap.rounds_cleared > start_rc
        or snap.round_id != start_round
        or snap.game_status in (0x08, 0x0A)
        or (snap.area > start_area and snap.round_id == start_round)
        or (snap.boss_dead == 1 and ctx.get("had_boss", False))
    )
    if round_progressed:
        life_bonus = (snap.lives - start_lives) * 5000.0 + snap.p_hp * 25.0
        return 100000.0 + life_bonus - frame * 0.5, ("clear", snap.round_id, snap.area), True, False

    # If we are in non-gameplay cutscene (e.g. stage open / clear), wait or finish
    if snap.game_status not in (0x06, 0x0E):
        return 50000.0 + snap.lives * 1000.0 + snap.p_hp * 10.0, ("status", snap.game_status), True, False

    # Compute damage dealt & kills relative to initial living foes (using eff_hp = hp + 1)
    living = snap.living_foes
    cur_foe_hp = sum(f.eff_hp for f in living)
    dmg_dealt = 0.0
    kills = 0
    for i, f in enumerate(snap.foes):
        init_hp = start_slot_hp[i]
        cur_hp = f.eff_hp
        if init_hp > 0:
            if cur_hp < init_hp:
                dmg_dealt += (init_hp - cur_hp)
            if cur_hp == 0:
                kills += 1
        elif cur_hp > 0:
            # Newly spawned foe during this window: reward damaging it relative to its max_hp+1
            if 0 < f.max_hp < 2000 and cur_hp < (f.max_hp + 1):
                dmg_dealt += ((f.max_hp + 1) - cur_hp)

    # Life & HP preservation (strongly prefer taking zero damage, and reward eating food!)
    life_diff = snap.lives - start_lives
    # Effective HP accounts for life loss (each life = 80 HP)
    hp_diff = (snap.p_hp - start_hp) + life_diff * 80
    # Penalize HP loss heavily, reward HP gain (food!) strongly
    hp_score = hp_diff * 18.0 if hp_diff < 0 else hp_diff * 22.0
    if life_diff < 0:
        hp_score += life_diff * 3500.0

    # Camera progress
    cam_gain = max(0, snap.camera_x - start_cam)
    cam_score = cam_gain * 4.0

    # Bonus round mode (Break Car / Break Glass): maximize score / damage / time
    if goal_mode == "bonus":
        # Score is BCD or u32 around WRAM; also check car/object HP in slots!
        # Let's reward pressing Y near center / damaging objects + time
        obj_dmg = 0.0
        for base in OBJ_BASES:
            st = wram[base]
            ohp = struct.unpack_from("<h", wram, base + OFF_HP)[0]
            omhp = struct.unpack_from("<H", wram, base + OFF_MAX_HP)[0]
            if st != 0 and 0 < omhp < 1000 and ohp < omhp:
                obj_dmg += max(0, omhp - max(0, ohp))
        score = obj_dmg * 30.0 + dmg_dealt * 25.0 + cam_score
        bucket = (snap.px // 24, snap.py // 16)
        return score, bucket, False, False

    # Distance shaping to nearest living foe (small tie-breaker so we engage instead of running away)
    dist_penalty = 0.0
    if living:
        nearest = min(living, key=lambda f: abs(f.x - snap.px) + abs(f.y - snap.py) * 2)
        dx = abs(nearest.x - snap.px)
        dy = abs(nearest.y - snap.py)
        # Ideal engagement zone is dx ~ 25..40, dy <= 8
        dist_penalty = max(0, dx - 32) * 0.45 + max(0, dy - 6) * 1.1
        # Small bonus for staying inside screen (not stuck on far left/right gutter)
        sx = snap.px - snap.camera_x
        if sx < 28 or sx > 224:
            dist_penalty += 15.0
    else:
        # No living foes! Reward moving right to trigger next wave / scroll!
        cam_score += (snap.px - start_cam) * 1.5
        if snap.go_flashing:
            cam_score += 200.0

    boss_bonus = 0.0
    if ctx.get("had_boss", False):
        boss_f = snap.foes[-1]
        init_bhp = start_slot_hp[-1]
        cur_bhp = boss_f.eff_hp
        boss_dmg = max(0, init_bhp - cur_bhp)
        boss_bonus = boss_dmg * 25.0
        if cur_bhp == 0 and init_bhp > 0:
            boss_bonus += 5000.0

    score = (
        dmg_dealt * 35.0
        + kills * 450.0
        + boss_bonus
        + hp_score
        + cam_score
        - dist_penalty
        - frame * 0.15
    )

    # Done conditions for fast wave commits
    done = False
    if goal_mode == "wave" and ctx["start_foe_count"] > 0 and len(living) == 0 and dmg_dealt > 0:
        done = True
    elif goal_mode == "advance" and cam_gain >= 140 and len(living) == 0:
        done = True
    elif goal_mode == "boss" and ctx.get("had_boss", False) and snap.boss is None:
        done = True

    bucket = (
        snap.camera_x // 32,
        snap.px // 24,
        snap.py // 16,
        cur_foe_hp // 20,
        snap.p_hp // 10,
    )
    return score, bucket, done, False


# ---------------------------------------------------------------------------
# Fast Parallel Tactical Policy Race (16 beat-'em-up tactics on 4 fastcore workers)
# ---------------------------------------------------------------------------
# Bitmask constants matching SNES_BUTTONS = (B, Y, SEL, ST, U, D, L, R, A, X, LSH, RSH)
_M_B = 1 << 0
_M_Y = 1 << 1
_M_U = 1 << 4
_M_D = 1 << 5
_M_L = 1 << 6
_M_R = 1 << 7

TACTIC_SPECS: tuple[dict[str, Any], ...] = (
    {"name": "punch_near", "mode": "punch", "flank": 0, "atk_x": 38, "y_tol": 8, "jk": False},
    {"name": "boss_punch", "mode": "punch", "target": "boss", "flank": 0, "atk_x": 38, "y_tol": 8},
    {"name": "boss_jumpkick", "mode": "jumpkick", "target": "boss", "jk_lo": 42, "jk_hi": 135, "y_tol": 12},
    {"name": "grab_throw_L", "mode": "throw", "throw_dir": -1, "atk_x": 20, "y_tol": 7},
    {"name": "grab_throw_R", "mode": "throw", "throw_dir": 1, "atk_x": 20, "y_tol": 7},
    {"name": "jumpkick_aggro", "mode": "jumpkick", "flank": 0, "jk_lo": 42, "jk_hi": 120, "y_tol": 12},
    {"name": "jumpkick_kite", "mode": "jk_kite", "jk_lo": 48, "jk_hi": 130, "y_tol": 12},
    {"name": "kite_up_punch", "mode": "kite", "lane": 74, "atk_x": 38, "y_tol": 8},
    {"name": "kite_down_punch", "mode": "kite", "lane": 34, "atk_x": 38, "y_tol": 8},
    {"name": "weak_focus", "mode": "punch", "target": "weak", "flank": 0, "atk_x": 38, "y_tol": 8},
    {"name": "far_jumpkick", "mode": "jumpkick", "target": "far", "jk_lo": 40, "jk_hi": 150, "y_tol": 12},
    {"name": "hurricane_open", "mode": "punch", "open": "hurricane", "open_f": 10, "atk_x": 36, "y_tol": 8},
    {"name": "retreat_L_open", "mode": "jumpkick", "open": "left", "open_f": 26, "jk_lo": 44, "jk_hi": 120, "y_tol": 10},
    {"name": "retreat_R_open", "mode": "jumpkick", "open": "right", "open_f": 26, "jk_lo": 44, "jk_hi": 120, "y_tol": 10},
    {"name": "bait_wait_punch", "mode": "punch", "open": "wait", "open_f": 20, "atk_x": 38, "y_tol": 8},
    {"name": "food_or_push", "mode": "food_push", "atk_x": 38, "y_tol": 8},
)


def _mask_to_row(mask: int) -> np.ndarray:
    row = np.zeros(12, dtype=np.int8)
    for b in range(12):
        if (mask >> b) & 1:
            row[b] = 1
    return row


def _choose_tactic_mask(
    snap: FFSnap,
    wram: Any,
    spec: dict[str, Any],
    f: int,
    state_bag: dict[str, int],
) -> int:
    """One-frame reactive Final Fight SNES combat policy returning a uint16 SNES mask."""
    # Local Y offset within current floor (e.g. Up Town A1 has y_base=2048).
    y_base = (snap.py // 256) * 256
    local_y = snap.py - y_base

    # Opening maneuver (escape corner, hurricane kick, bait wait)
    open_kind = spec.get("open")
    open_f = int(spec.get("open_f", 0))
    if open_kind and f < open_f:
        if open_kind == "hurricane":
            return (_M_B | _M_Y) if (f % 4 < 2) else 0
        if open_kind == "left":
            return _M_L | (_M_U if local_y < 54 else _M_D)
        if open_kind == "right":
            return _M_R | (_M_U if local_y < 54 else _M_D)
        if open_kind == "wait":
            return 0

    # Bonus round (Break Car / Break Glass): move toward object/center and smash Y!
    if snap.game_status == 0x0E:
        target_x = snap.camera_x + 128
        target_y = 56
        # Look for active object in OBJ_BASES
        for base in OBJ_BASES:
            if wram[base] in (0x01, 0x03):
                ox = int(wram[base + OFF_X]) | (int(wram[base + OFF_X + 1]) << 8)
                oy = int(wram[base + OFF_Y]) | (int(wram[base + OFF_Y + 1]) << 8)
                if snap.camera_x <= ox <= snap.camera_x + 256:
                    target_x, target_y = ox, oy
                    break
        dx = target_x - snap.px
        dy = target_y - snap.py
        if abs(dy) > 10:
            return _M_U if dy > 0 else _M_D
        if abs(dx) > 36:
            return _M_R if dx > 0 else _M_L
        return _M_Y if (f % 4 < 2) else (_M_R if dx >= 0 else _M_L)

    # Continue jump-kick animation if already launched
    jk_rem = state_bag.get("jk_rem", 0)
    if jk_rem > 0:
        state_bag["jk_rem"] = jk_rem - 1
        jk_dir = state_bag.get("jk_dir", _M_R)
        # Frames 1..3 after jump: just hold direction; frames 4..12: hold dir + Y!
        if jk_rem <= 9:
            return jk_dir | _M_Y
        return jk_dir

    # Food / barrel seek when hurt
    if spec.get("mode") == "food_push" and snap.p_hp < 72:
        best_obj = None
        best_d = 9999
        for base in OBJ_BASES:
            if wram[base] in (0x01, 0x03):
                ox = int(wram[base + OFF_X]) | (int(wram[base + OFF_X + 1]) << 8)
                oy = int(wram[base + OFF_Y]) | (int(wram[base + OFF_Y + 1]) << 8)
                local_oy = oy - y_base
                if snap.camera_x - 16 <= ox <= snap.camera_x + 260 and 16 <= local_oy <= 120:
                    d = abs(ox - snap.px) + abs(oy - snap.py) * 2
                    if d < best_d:
                        best_d = d
                        best_obj = (ox, oy)
        if best_obj is not None and best_d < 160:
            ox, oy = best_obj
            dx, dy = ox - snap.px, oy - snap.py
            if abs(dy) > 10:
                return (_M_U if dy > 0 else _M_D) | (_M_R if dx > 16 else (_M_L if dx < -16 else 0))
            if abs(dx) > 32:
                return _M_R if dx > 0 else _M_L
            return _M_Y if (f % 4 < 2) else 0

    living = snap.living_foes
    if not living:
        # Walk right centered on local lane y=56
        if local_y < 44:
            return _M_R | _M_U
        if local_y > 72:
            return _M_R | _M_D
        return _M_R

    # Select target foe
    target_mode = spec.get("target", "near")
    if target_mode == "boss" and snap.boss is not None:
        foe = snap.boss
    elif target_mode == "weak":
        foe = min(living, key=lambda e: (e.eff_hp, abs(e.x - snap.px)))
    elif target_mode == "far":
        foe = max(living, key=lambda e: abs(e.x - snap.px))
    else:
        foe = min(living, key=lambda e: abs(e.x - snap.px) + abs(e.y - snap.py) * 2)

    dx = foe.x - snap.px
    dy = foe.y - snap.py
    adx = abs(dx)
    ady = abs(dy)
    toward = _M_R if dx >= 0 else _M_L
    away = _M_L if dx >= 0 else _M_R
    vert = _M_U if dy > 0 else _M_D

    mode = spec.get("mode", "punch")
    y_tol = int(spec.get("y_tol", 8))
    atk_x = int(spec.get("atk_x", 38))

    # Kiting mode: first desync Y lane when enemy is at mid kick distance (45..95)
    if mode == "kite" and 45 <= adx <= 95 and ady < 14:
        lane = int(spec.get("lane", 56))
        if abs(local_y - lane) > 6:
            return (_M_U if lane > local_y else _M_D) | toward

    # Jump-kick launch when in jump-kick range
    if mode in ("jumpkick", "jk_kite"):
        jk_lo = int(spec.get("jk_lo", 42))
        jk_hi = int(spec.get("jk_hi", 120))
        if jk_lo <= adx <= jk_hi and ady <= y_tol + 6:
            state_bag["jk_rem"] = 12
            state_bag["jk_dir"] = toward
            return _M_B | toward
        if mode == "jk_kite" and adx < jk_lo and ady <= 12 and (f % 24 >= 14):
            # Step away vertically & horizontally after landing to reset jump-kick!
            return away | (_M_U if local_y < 56 else _M_D)

    # Grab & throw mode
    if mode == "throw":
        throw_dir = _M_L if spec.get("throw_dir", -1) < 0 else _M_R
        if adx <= 22 and ady <= y_tol:
            cyc = f % 10
            if cyc in (0, 1, 4, 5):
                return _M_Y  # knee x2
            if cyc in (8, 9):
                return throw_dir | _M_Y  # throw!
            return 0
        if ady > y_tol:
            return vert | (toward if adx > 26 else 0)
        return toward

    # Standard punch / flank / combo mode
    # If flanking, move slightly to desired side when far
    flank = int(spec.get("flank", 0))
    if flank != 0 and adx > 55:
        desired_x = foe.x + flank * 34
        move_x = _M_R if desired_x > snap.px else _M_L
        if ady > y_tol:
            return move_x | vert
        return move_x

    # In punch / grab range!
    if adx <= atk_x and ady <= y_tol:
        # Face the foe for 1 frame every 8 frames, otherwise rapid punch/throw
        cyc = f % 8
        if cyc == 0:
            return toward
        if cyc in (1, 2, 4, 5):
            return _M_Y
        if cyc == 6 and adx <= 20:
            # Throw toward center of screen or away from wall
            sx = snap.px - snap.camera_x
            tdir = _M_L if sx > 128 else _M_R
            return tdir | _M_Y
        return 0

    # Align vertically & close horizontally
    if ady > y_tol:
        return vert | (toward if adx > atk_x else 0)
    return toward


@dataclass(frozen=True)
class TacticResult:
    name: str
    score: float
    found: bool
    dead: bool
    frames: int
    actions: np.ndarray
    hp_diff: int
    dmg_dealt: float
    elapsed_s: float


def _tactic_race_worker(task: tuple[int, tuple[int, str]]) -> tuple[int, str, float, bool, bool, np.ndarray, int, float]:
    idx, ctx_info = task
    env = worker_env()
    ctx = worker_ctx(ctx_info[0], ctx_info[1])
    start_state: bytes = ctx["start_state"]
    spec: dict[str, Any] = ctx["specs"][idx]
    rollout_frames: int = ctx["rollout_frames"]
    eval_ctx: dict[str, Any] = ctx["eval_ctx"]

    if env.em.set_state(start_state) is False:
        raise RuntimeError("tactic_race: restore failed")

    em = env.em
    wram = env.wram
    masks_used = np.zeros(rollout_frames, dtype=np.uint16)
    state_bag: dict[str, int] = {}
    ran = 0
    done = False
    dead = False
    best_score = float("-inf")
    best_frame = rollout_frames

    for f in range(rollout_frames):
        snap = read_snap(wram)
        m = _choose_tactic_mask(snap, wram, spec, f, state_bag)
        masks_used[f] = m
        em.step_mask(m)
        ran = f + 1
        if (ran % 6 == 0) or (ran == rollout_frames):
            sc, _, is_done, is_dead = eval_combat_wave(wram, ran, eval_ctx)
            if is_dead:
                dead = True
                best_score = -1e9
                break
            if is_done:
                done = True
                best_score = sc
                best_frame = ran
                break
            if ran == rollout_frames:
                best_score = sc
                best_frame = ran

    # Convert masks_used[:best_frame] to (N, 12) int8 action array
    used = masks_used[:best_frame]
    actions = ((used[:, None] >> np.arange(12, dtype=np.uint16)[None, :]) & 1).astype(np.int8)
    end_snap = read_snap(wram)
    hp_diff = (end_snap.p_hp - eval_ctx["start_hp"]) + (end_snap.lives - eval_ctx["start_lives"]) * 80
    dmg = max(0.0, float(eval_ctx["start_foe_hp"] - end_snap.total_foe_hp))
    return idx, str(spec["name"]), float(best_score), bool(done), bool(dead), actions, int(hp_diff), float(dmg)


def race_tactics(
    start_state: bytes,
    factory: SnesFastFactory,
    eval_ctx: dict[str, Any],
    *,
    specs: Sequence[dict[str, Any]] = TACTIC_SPECS,
    rollout_frames: int = 144,
    jobs: int = 4,
) -> TacticResult:
    """Race 16 parameterized beat-'em-up tactics in parallel over ``fastcore`` workers."""
    t0 = time.monotonic()
    jobs = min(max(1, int(jobs)), 4)
    pool, owned = get_pool(factory.pool_key(), jobs, factory)
    payload = {
        "start_state": start_state,
        "specs": tuple(specs),
        "rollout_frames": int(rollout_frames),
        "eval_ctx": eval_ctx,
    }
    try:
        with SearchContext(payload) as ctx_info:
            results = pool.map(_tactic_race_worker, [(i, ctx_info) for i in range(len(specs))], chunksize=1)
    finally:
        if owned:
            pool.close()
            pool.join()

    # Prefer winning (done=True) runs with highest score; else highest score non-dead run
    winners = [r for r in results if r[3] and not r[4]]
    if winners:
        best = max(winners, key=lambda r: r[2])
    else:
        alive_runs = [r for r in results if not r[4]]
        best = max(alive_runs, key=lambda r: r[2]) if alive_runs else results[0]

    _, name, score, done, dead, actions, hp_diff, dmg = best
    return TacticResult(
        name=name,
        score=score,
        found=done,
        dead=dead,
        frames=len(actions),
        actions=actions,
        hp_diff=hp_diff,
        dmg_dealt=dmg,
        elapsed_s=time.monotonic() - t0,
    )

