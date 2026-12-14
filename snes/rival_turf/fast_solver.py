"""Fast parallel hybrid beat-'em-up solver for Rival Turf! (SNES).

Uses ``retro_harness.fastcore`` (``StateSlots``, C++ ``run_cycle`` /
``step_mask``, ``skip_dsp=False``, ``smp_idle_skip=True``) with 100% bit-exact
WRAM parity against ``stable-retro`` from cold power-on (``retro.State.NONE``).
Zero RAM writes, zero mid-run state loads during replay.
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
from retro_harness.search import SNES_BUTTONS, chord_cycle

# ---------------------------------------------------------------------------
# Verified Rival Turf! (SNES, USA) WRAM layout
# ---------------------------------------------------------------------------
ADDR_GAME_MODE = 0x00AA   # 0x09 = active stage gameplay; changes on map/clear/ending
ADDR_RUN_STATE = 0x00AB   # 0x01 = gameplay, 0x04 = stage/area transition, 0x00 = hitstop/menu
ADDR_STAGE_ID = 0x0120    # 0=Stage1(Alley), 1=Stage2(Stadium), 2=Stage3(Bus), 3=Stage4, 4=Stage5, 5=Stage6
ADDR_AREA_ID = 0x0136     # sub-area counter within stage
ADDR_CAMERA_X = 0x10EA    # u16 BG1 scroll / camera X
ADDR_CONTINUES = 0x10F5   # u8 continues remaining (starts at 5)
ADDR_ANGRY_OPT = 0x12F0   # u8 Option Mode ANGRY MODE (0x00=OFF, 0xFF=ON)

PLAYER_BASE = 0x0200
ENTITY_STRIDE = 0xD0
# Slots 2..5 (stride 0xD0): enemies & bosses (Slot 0 = P1, Slot 1 = P2 @ 0x02D0)
FOE_BASES: tuple[int, ...] = (0x03A0, 0x0470, 0x0540, 0x0610)
# Pickups / items / food slots (stride 0x80)
OBJ_BASES: tuple[int, ...] = (0x06E0, 0x0760, 0x07E0, 0x0860)

OFF_ACTIVE = 0x00     # u8 (1 = active)
OFF_FACING = 0x01     # u8 (0x80 = right, 0x00 = left)
OFF_X = 0x02          # u16 world X
OFF_Y = 0x05          # u8 ground Y (walkable lane ~95..175)
OFF_Z = 0x06          # s16 vertical height
OFF_HP = 0x17         # s16 current HP (dies when < 0; bosses can have >127 HP!)
OFF_DISP_HP = 0x19    # s16 displayed HP
OFF_MAX_HP = 0x1B     # s16 max HP (player = 63)
OFF_LIVES = 0x3F      # u8 spare lives (4->3->2->1->0, 0xFF when credit exhausted)
OFF_NAME = 0x88       # 8-byte ASCII fighter name

BOSS_NAMES: frozenset[str] = frozenset(
    {"BUTCH", "GENIE", "ARNOLD", "SLEDGE", "ICEMAN", "KATO", "BIG AL", "BIGAL", "SLASH", "OZZIE"}
)

_BITS = 1 << np.arange(12, dtype=np.uint16)

# Bitmask constants matching SNES_BUTTONS = (B, Y, SEL, ST, U, D, L, R, A, X, LSH, RSH)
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
M_LSH = 1 << 10
M_RSH = 1 << 11


class RivalTurfFastFactory:
    """Picklable worker factory ensuring ``skip_dsp=False`` and ``smp_idle_skip=True``."""

    def __init__(self, rom_path: str | Path, *, skip_dsp: bool = False) -> None:
        self.rom_path = str(Path(rom_path).resolve())
        self.skip_dsp = bool(skip_dsp)

    def pool_key(self) -> tuple[Any, ...]:
        return ("rt_snes_fast", self.rom_path, self.skip_dsp, True)

    def __call__(self) -> Any:
        if not fastcore_available():
            raise RuntimeError("fastcore library is not available")
        env = make_fast_env(self.rom_path, skip_dsp=self.skip_dsp, render=False)
        env.em.set_smp_idle_skip(True)
        return env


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


def _btn_row(*names: str) -> np.ndarray:
    row = np.zeros(12, dtype=np.int8)
    for nm in names:
        row[SNES_BUTTONS.index(nm)] = 1
    return row


# ---------------------------------------------------------------------------
# Snapshot parsing
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FoeSnap:
    slot: int
    base: int
    active: int
    x: int
    y: int
    hp: int
    name: str

    @property
    def alive(self) -> bool:
        return (
            self.active != 0
            and 0 <= self.hp < 1000
            and self.x < 5000
            and 20 <= self.y <= 235
            and len(self.name) > 0
        )

    @property
    def eff_hp(self) -> int:
        return (self.hp + 1) if self.alive else 0

    @property
    def is_boss(self) -> bool:
        return self.alive and (self.name in BOSS_NAMES or self.hp >= 75)


@dataclass(frozen=True)
class RTSnap:
    game_mode: int
    run_state: int
    stage_id: int
    area_id: int
    camera_x: int
    continues: int
    p_active: int
    px: int
    py: int
    p_hp: int
    p_max_hp: int
    lives: int
    p_name: str
    foes: tuple[FoeSnap, ...]

    @property
    def living_foes(self) -> tuple[FoeSnap, ...]:
        return tuple(f for f in self.foes if f.alive)

    @property
    def total_foe_hp(self) -> int:
        return sum(f.eff_hp for f in self.foes if f.alive)

    @property
    def boss(self) -> FoeSnap | None:
        bosses = [f for f in self.foes if f.is_boss]
        if not bosses:
            return None
        return max(bosses, key=lambda f: f.hp)

    @property
    def credit_over(self) -> bool:
        return self.lives == 0xFF

    @property
    def true_game_over(self) -> bool:
        return self.lives == 0xFF and self.continues == 0

    @property
    def in_gameplay(self) -> bool:
        return (
            self.game_mode == 0x09
            and self.run_state in (0x00, 0x01)
            and self.p_active != 0
            and self.lives != 0xFF
            and self.p_hp >= 0
        )


def read_snap(wram: bytes | bytearray | memoryview) -> RTSnap:
    """Fast direct WRAM parse for Rival Turf! (16-bit signed HP, 0xD0 stride)."""
    gm = wram[ADDR_GAME_MODE]
    rs = wram[ADDR_RUN_STATE]
    st = wram[ADDR_STAGE_ID]
    ar = wram[ADDR_AREA_ID]
    cam = struct.unpack_from("<H", wram, ADDR_CAMERA_X)[0]
    cont = wram[ADDR_CONTINUES]

    pact = wram[PLAYER_BASE + OFF_ACTIVE]
    px = struct.unpack_from("<H", wram, PLAYER_BASE + OFF_X)[0]
    py = wram[PLAYER_BASE + OFF_Y]
    php = struct.unpack_from("<h", wram, PLAYER_BASE + OFF_HP)[0]
    pmhp = struct.unpack_from("<h", wram, PLAYER_BASE + OFF_MAX_HP)[0]
    lives = wram[PLAYER_BASE + OFF_LIVES]
    pname = bytes(wram[PLAYER_BASE + OFF_NAME : PLAYER_BASE + OFF_NAME + 8]).decode("ascii", errors="ignore").strip()

    foes: list[FoeSnap] = []
    for idx, base in enumerate(FOE_BASES):
        act = wram[base + OFF_ACTIVE]
        if act == 0:
            foes.append(FoeSnap(slot=idx, base=base, active=0, x=0, y=0, hp=-1, name=""))
            continue
        fx = struct.unpack_from("<H", wram, base + OFF_X)[0]
        fy = wram[base + OFF_Y]
        fhp = struct.unpack_from("<h", wram, base + OFF_HP)[0]
        raw_nm = bytes(wram[base + OFF_NAME : base + OFF_NAME + 8])
        nm = "".join(chr(c) for c in raw_nm if 32 <= c < 127).strip()
        foes.append(FoeSnap(slot=idx, base=base, active=act, x=fx, y=fy, hp=fhp, name=nm))

    return RTSnap(
        game_mode=gm,
        run_state=rs,
        stage_id=st,
        area_id=ar,
        camera_x=cam,
        continues=cont,
        p_active=pact,
        px=px,
        py=py,
        p_hp=php,
        p_max_hp=pmhp,
        lives=lives,
        p_name=pname,
        foes=tuple(foes),
    )


# ---------------------------------------------------------------------------
# Cold boot script (Power-on -> 1 PLAYER -> Oozie / Jack -> Stage 1)
# ---------------------------------------------------------------------------
def build_cold_boot_tape(
    rom_path: str | Path,
    cold_state: bytes,
    *,
    character: str = "oozie",
) -> tuple[np.ndarray, bytes, RTSnap]:
    """Generate a deterministic cold power-on tape into Stage 1 opening."""
    env = make_fast_env(rom_path, skip_dsp=False, render=False)
    env.em.set_smp_idle_skip(True)
    if not env.em.set_state(cold_state):
        raise RuntimeError("Failed to restore cold_state")

    idle = _btn_row()
    ST = _btn_row("START")
    R = _btn_row("RIGHT")
    actions: list[np.ndarray] = []

    def run(act: np.ndarray, n: int) -> None:
        for _ in range(n):
            actions.append(act)
            env.step(act)

    def tap(act: np.ndarray, hold: int = 6, wait: int = 60) -> None:
        run(act, hold)
        run(idle, wait)

    # 1. Jaleco logo -> Title screen -> PUSH START BUTTON
    run(idle, 500)
    tap(ST, 6, 440)
    # 2. Enter Mode Select (1 PLAYER is default)
    tap(ST, 6, 60)
    # 3. Confirm 1 PLAYER -> Character Select
    tap(ST, 6, 90)
    # 4. Pick character (Jack = default left, Oozie = RIGHT)
    if character.lower() == "oozie":
        tap(R, 6, 20)
    tap(ST, 6, 60)

    # 5. Advance through Stage 1 map / intro until active gameplay
    reached = False
    for f in range(900):
        snap = read_snap(env.wram)
        if snap.in_gameplay and snap.p_hp == 63:
            reached = True
            break
        run(ST if (f % 60 == 20) else idle, 1)

    if not reached:
        raise RuntimeError(f"Cold boot did not reach Stage 1 gameplay: {read_snap(env.wram)}")

    snap = read_snap(env.wram)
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
    # Punch / grapple combo (3)
    "Y/Y/-/-",
    "R+Y/R+Y/R/R",
    "L+Y/L+Y/L/L",
    # Running tackles (l shoulder + direction + Y) (2)
    "l+R/l+R/l+R/l+R/l+R/l+R/l+R+Y/l+R+Y/l+R+Y/R/R/R",
    "l+L/l+L/l+L/l+L/l+L/l+L/l+L+Y/l+L+Y/l+L+Y/L/L/L",
    # Jump kicks & Special (3)
    "B+R/B+R/R/R/R/R+Y/R+Y/R+Y/R+Y/R/R/R",
    "B+L/B+L/L/L/L/L+Y/L+Y/L+Y/L+Y/L/L/L",
    "A/A/-/-",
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


def _build_rt_worker_ctx(payload: dict[str, Any]) -> dict[str, Any]:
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


def _rt_expand_worker(
    task: tuple[int, int, int, int, tuple[int, str]],
) -> list[tuple[int, int, float, Any, bool, bool, int]]:
    parent_idx, src_slot, dst_base, start_frame, ctx_info = task
    env = worker_env()
    ctx = worker_ctx(ctx_info[0], ctx_info[1], _build_rt_worker_ctx)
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


def rt_beam_search(
    start_state: bytes,
    factory: RivalTurfFastFactory,
    eval_fn: Callable[[Any, int, Any], tuple[float, Any, bool, bool]],
    chords: Sequence[str] = COMBAT_CHORDS,
    *,
    chunk: int = 12,
    width: int = 8,
    max_steps: int = 8,
    jobs: int = 4,
    user_ctx: Any = None,
    stop_on_first: bool = True,
    max_per_bucket: int = 2,
) -> BeamResult:
    """Fast parallel beam search using ``StateSlots`` and C++ ``run_cycle``."""
    t0 = time.monotonic()
    chords_tuple = tuple(chords)
    n_chords = len(chords_tuple)
    jobs = min(max(1, int(jobs)), 4)

    pool_key = factory.pool_key()
    pool, owned = get_pool(pool_key, jobs, factory)
    max_children = max(width * n_chords, width)
    slots, root_slot = make_state_slots(start_state, max_children, pool=pool)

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
                batches = pool.map(_rt_expand_worker, tasks, chunksize=1)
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
def _effective_lives(lives: int, continues: int) -> int:
    # lives is 4..0 per credit (0xFF when credit ended)
    lv = -1 if lives == 0xFF else int(lives)
    return int(continues) * 5 + lv


def eval_combat_wave(wram: Any, frame: int, ctx: dict[str, Any]) -> tuple[float, Any, bool, bool]:
    """Evaluate a Rival Turf! state during combat/progression search."""
    snap = read_snap(wram)

    if snap.true_game_over:
        return -1e9, None, False, True

    start_stage = ctx["start_stage"]
    start_area = ctx["start_area"]
    start_px = ctx["start_px"]
    start_cam = ctx["start_cam"]
    start_lives = ctx["start_lives"]
    start_cont = ctx["start_continues"]
    start_hp = ctx["start_hp"]
    start_slot_hp: tuple[int, ...] = ctx["start_slot_hp"]
    goal_mode: str = ctx.get("goal_mode", "wave")

    # Detect stage / area transition or ending!
    stage_progressed = (
        snap.stage_id > start_stage
        or (snap.run_state == 0x04)
        or (snap.game_mode != 0x09)
        or (start_px > 350 and snap.px < 140 and snap.p_active != 0 and snap.p_hp >= 0)
        or (snap.area_id != start_area and snap.stage_id == start_stage)
    )
    if stage_progressed:
        lv_diff = _effective_lives(snap.lives, snap.continues) - _effective_lives(start_lives, start_cont)
        life_bonus = lv_diff * 6000.0 + max(0, snap.p_hp) * 30.0
        return 120000.0 + life_bonus - frame * 0.5, ("clear", snap.stage_id, snap.area_id), True, False

    # Compute damage dealt & kills relative to initial living foes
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

    # Life & HP preservation (strongly prefer 0 damage taken & 0 lives lost!)
    lv_diff = _effective_lives(snap.lives, snap.continues) - _effective_lives(start_lives, start_cont)
    cur_hp_clamped = max(0, snap.p_hp)
    hp_diff = (cur_hp_clamped - start_hp) + lv_diff * 63
    hp_score = hp_diff * 24.0 if hp_diff < 0 else hp_diff * 28.0
    if lv_diff < 0:
        hp_score += lv_diff * 4500.0
    if snap.credit_over:
        hp_score -= 25000.0

    # Forward progress (only when no living foes, so we never hug a wall against an offscreen boss!)
    cam_gain = max(0, snap.camera_x - start_cam)
    px_gain = max(0, snap.px - start_px)
    prog_score = 0.0 if living else (cam_gain * 3.5 + px_gain * 4.0)

    # Engagement shaping (small tie-breaker)
    dist_penalty = 0.0
    if living:
        nearest = min(living, key=lambda f: abs(f.x - snap.px) + abs(f.y - snap.py) * 2)
        dx = abs(nearest.x - snap.px)
        dy = abs(nearest.y - snap.py)
        dist_penalty = max(0, dx - 30) * 0.45 + max(0, dy - 6) * 1.1

    boss_bonus = 0.0
    if ctx.get("had_boss", False):
        # Reward boss damage extra heavily
        for i, f in enumerate(snap.foes):
            if start_slot_hp[i] >= 50:
                bdmg = max(0, start_slot_hp[i] - f.eff_hp)
                boss_bonus += bdmg * 28.0
                if f.eff_hp == 0:
                    boss_bonus += 5500.0

    score = (
        dmg_dealt * 38.0
        + kills * 500.0
        + boss_bonus
        + hp_score
        + prog_score
        - dist_penalty
        - frame * 0.15
    )

    done = False
    if goal_mode == "wave" and ctx["start_foe_count"] > 0 and len(living) == 0 and dmg_dealt > 0:
        done = True
    elif goal_mode == "advance" and (cam_gain >= 140 or px_gain >= 140) and len(living) == 0:
        done = True
    elif goal_mode == "boss" and ctx.get("had_boss", False) and snap.boss is None and len(living) == 0:
        done = True

    bucket = (
        snap.camera_x // 32,
        snap.px // 24,
        snap.py // 16,
        cur_foe_hp // 16,
        cur_hp_clamped // 10,
    )
    return score, bucket, done, False


# ---------------------------------------------------------------------------
# Fast Parallel Tactical Policy Race (16 Rival Turf! tactics on 4 workers)
# ---------------------------------------------------------------------------
TACTIC_SPECS: tuple[dict[str, Any], ...] = (
    {"name": "punch_near", "mode": "punch", "atk_x": 34, "y_tol": 8},
    {"name": "boss_punch", "mode": "punch", "target": "boss", "atk_x": 34, "y_tol": 8},
    {"name": "run_tackle", "mode": "run_tackle", "atk_x": 36, "y_tol": 9},
    {"name": "boss_tackle", "mode": "run_tackle", "target": "boss", "atk_x": 36, "y_tol": 9},
    {"name": "grab_throw_L", "mode": "throw", "throw_dir": -1, "atk_x": 22, "y_tol": 7},
    {"name": "grab_throw_R", "mode": "throw", "throw_dir": 1, "atk_x": 22, "y_tol": 7},
    {"name": "jumpkick_aggro", "mode": "jumpkick", "jk_lo": 42, "jk_hi": 120, "y_tol": 12},
    {"name": "jumpkick_kite", "mode": "jk_kite", "jk_lo": 48, "jk_hi": 130, "y_tol": 12},
    {"name": "special_open", "mode": "punch", "open": "special", "open_f": 10, "atk_x": 34, "y_tol": 8},
    {"name": "kite_up_punch", "mode": "kite", "lane": 112, "atk_x": 34, "y_tol": 8},
    {"name": "kite_dn_punch", "mode": "kite", "lane": 158, "atk_x": 34, "y_tol": 8},
    {"name": "weak_focus", "mode": "punch", "target": "weak", "atk_x": 34, "y_tol": 8},
    {"name": "far_tackle", "mode": "run_tackle", "target": "far", "atk_x": 36, "y_tol": 9},
    {"name": "retreat_L_open", "mode": "run_tackle", "open": "left", "open_f": 60, "atk_x": 36, "y_tol": 9},
    {"name": "retreat_R_open", "mode": "run_tackle", "open": "right", "open_f": 60, "atk_x": 36, "y_tol": 9},
    {"name": "food_or_bait", "mode": "food_bait", "open": "wait", "open_f": 16, "atk_x": 34, "y_tol": 8},
)


def _choose_tactic_mask(
    snap: RTSnap,
    wram: Any,
    spec: dict[str, Any],
    f: int,
    state_bag: dict[str, int],
) -> int:
    """One-frame reactive Rival Turf! combat policy returning a uint16 SNES mask."""
    # If dead/respawning or non-gameplay, don't press START during normal combat
    if snap.p_active == 0 or snap.p_hp < 0:
        return 0

    open_kind = spec.get("open")
    open_f = int(spec.get("open_f", 0))
    if open_kind and f < open_f:
        if open_kind == "special":
            return M_A if (f % 4 < 2) else 0
        if open_kind == "left":
            return M_L | M_LSH | (M_U if snap.py > 135 else M_D)
        if open_kind == "right":
            return M_R | M_LSH | (M_U if snap.py > 135 else M_D)
        if open_kind == "wait":
            return 0

    # Continue active jump-kick animation
    jk_rem = state_bag.get("jk_rem", 0)
    if jk_rem > 0:
        state_bag["jk_rem"] = jk_rem - 1
        jk_dir = state_bag.get("jk_dir", M_R)
        if jk_rem <= 9:
            return jk_dir | M_Y
        return jk_dir

    # Food / pickup seek when hurt
    if spec.get("mode") == "food_bait" and snap.p_hp < 54:
        best_obj = None
        best_d = 9999
        for base in OBJ_BASES:
            if wram[base + OFF_ACTIVE] != 0:
                ox = int(wram[base + OFF_X]) | (int(wram[base + OFF_X + 1]) << 8)
                oy = int(wram[base + OFF_Y])
                if ox < 5000 and 80 <= oy <= 200:
                    d = abs(ox - snap.px) + abs(oy - snap.py) * 2
                    if d < best_d:
                        best_d = d
                        best_obj = (ox, oy)
        if best_obj is not None and best_d < 150:
            ox, oy = best_obj
            dx, dy = ox - snap.px, oy - snap.py
            if abs(dy) > 8:
                return (M_D if dy > 0 else M_U) | (M_R if dx > 14 else (M_L if dx < -14 else 0))
            if abs(dx) > 22:
                return (M_R if dx > 0 else M_L) | M_LSH
            return M_Y if (f % 4 < 2) else 0

    living = snap.living_foes
    if not living:
        # Run right centered on y=138
        if snap.py > 152:
            return M_R | M_LSH | M_U
        if snap.py < 126:
            return M_R | M_LSH | M_D
        return M_R | M_LSH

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
    toward = M_R if dx >= 0 else M_L
    away = M_L if dx >= 0 else M_R
    vert = M_D if dy > 0 else M_U

    mode = spec.get("mode", "punch")
    y_tol = int(spec.get("y_tol", 8))
    atk_x = int(spec.get("atk_x", 34))

    # Kiting mode: desync Y lane at mid range
    if mode == "kite" and 44 <= adx <= 95 and ady < 14:
        lane = int(spec.get("lane", 136))
        if abs(snap.py - lane) > 6:
            return (M_D if lane > snap.py else M_U) | toward

    # Jump-kick launch
    if mode in ("jumpkick", "jk_kite"):
        jk_lo = int(spec.get("jk_lo", 42))
        jk_hi = int(spec.get("jk_hi", 120))
        if jk_lo <= adx <= jk_hi and ady <= y_tol + 6:
            state_bag["jk_rem"] = 12
            state_bag["jk_dir"] = toward
            return M_B | toward
        if mode == "jk_kite" and adx < jk_lo and ady <= 12 and (f % 24 >= 14):
            return away | (M_U if snap.py > 138 else M_D)

    # Running tackle / shoulder charge mode (L + toward + Y!)
    if mode == "run_tackle":
        if ady > y_tol:
            return vert | (toward if adx > 40 else 0)
        if 42 <= adx <= 120:
            # Build sprint speed then slam Y!
            return (M_LSH | toward | M_Y) if (f % 10 in (7, 8, 9)) else (M_LSH | toward)
        if adx > 120:
            return M_LSH | toward
        # Inside close range: punch/grapple combo!
        cyc = f % 6
        if cyc in (0, 1, 3, 4):
            return M_Y
        if cyc == 2:
            return toward
        return 0

    # Grab & throw mode (Oozie's suplex / piledriver!)
    if mode == "throw":
        throw_dir = M_L if spec.get("throw_dir", -1) < 0 else M_R
        if adx <= 22 and ady <= y_tol:
            cyc = f % 10
            if cyc in (0, 1, 4, 5):
                return M_Y
            if cyc in (8, 9):
                return throw_dir | M_Y
            return 0
        if ady > y_tol:
            return vert | (toward if adx > 26 else 0)
        return toward | (M_LSH if adx > 64 else 0)

    # Standard punch / combo / grapple mode
    if adx <= atk_x and ady <= y_tol:
        cyc = f % 8
        if cyc == 0:
            return toward
        if cyc in (1, 2, 4, 5):
            return M_Y
        if cyc == 6 and adx <= 20:
            sx = snap.px - snap.camera_x
            tdir = M_L if sx > 128 else M_R
            return tdir | M_Y
        return 0

    if ady > y_tol:
        return vert | (toward if adx > atk_x else 0)
    return toward | (M_LSH if adx > 64 else 0)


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


def _tactic_race_worker(
    task: tuple[int, tuple[int, str]],
) -> tuple[int, str, float, bool, bool, np.ndarray, int, float]:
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

    used = masks_used[:best_frame]
    actions = ((used[:, None] >> np.arange(12, dtype=np.uint16)[None, :]) & 1).astype(np.int8)
    end_snap = read_snap(wram)
    lv_diff = _effective_lives(end_snap.lives, end_snap.continues) - _effective_lives(
        eval_ctx["start_lives"], eval_ctx["start_continues"]
    )
    hp_diff = (max(0, end_snap.p_hp) - eval_ctx["start_hp"]) + lv_diff * 63
    dmg = max(0.0, float(eval_ctx["start_foe_hp"] - end_snap.total_foe_hp))
    return idx, str(spec["name"]), float(best_score), bool(done), bool(dead), actions, int(hp_diff), float(dmg)


def race_tactics(
    start_state: bytes,
    factory: RivalTurfFastFactory,
    eval_ctx: dict[str, Any],
    *,
    specs: Sequence[dict[str, Any]] = TACTIC_SPECS,
    rollout_frames: int = 144,
    jobs: int = 4,
) -> TacticResult:
    """Race 16 parameterized Rival Turf! combat tactics in parallel over ``fastcore`` workers."""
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
