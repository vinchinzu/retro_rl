"""Parallel guide-steered beam search over held-button chords for ALttP.

Workers run spawned ``Zelda3-Snes`` emulators and read live WRAM directly from
``env.data.memory.blocks[0x7E0000]`` without writing RAM. ``play_beam`` replays
the winning button sequence through the caller's :class:`ControllerSession` and
optionally settles through ALttP room/screen transitions until control returns.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import multiprocessing
from typing import Any, Callable, Sequence

import numpy as np

from alttp.ram import ROOM_FLAG_CHEST, SAVE_ROOM_COUNT
from alttp.routes.runtime import ControllerSession, make_alttp_env, rollout_jobs

# SNES-12 button order shared by every tape in retro_rl.
_NAMES = ("B", "Y", "SELECT", "START", "UP", "DOWN", "LEFT", "RIGHT", "A", "X", "L", "R")
_SHORT = {
    "U": "UP",
    "D": "DOWN",
    "L": "LEFT",
    "R": "RIGHT",
    "SE": "SELECT",
    "ST": "START",
    "l": "L",
    "r": "R",
}

WALK_CHORDS: tuple[str, ...] = (
    "-", "U", "D", "L", "R", "U+L", "U+R", "D+L", "D+R",
)
COMBAT_CHORDS: tuple[str, ...] = WALK_CHORDS + (
    "B", "U+B", "D+B", "L+B", "R+B", "A", "U+A", "D+A", "L+A", "R+A",
)
DASH_CHORDS: tuple[str, ...] = WALK_CHORDS + (
    "A", "U+A", "D+A", "L+A", "R+A", "Y", "U+Y", "D+Y", "L+Y", "R+Y",
)

_TRANSITION_MODES = frozenset({0x06, 0x08, 0x0B, 0x0F, 0x10})
_EXIT_GOALS = frozenset({"room_exit", "screen_exit", "enter_indoor", "exit_outdoor"})
_PICKUP_GOALS = frozenset({"key", "big_key", "chest", "pendant", "crystal", "item"})


def chord(text: str) -> np.ndarray:
    """Parse ``"U+L+B"`` into a SNES-12 ``int8`` row; ``"-"``/``""`` is idle.

    Short aliases: ``U, D, L, R`` (d-pad), ``SE`` (SELECT), ``ST`` (START),
    ``l``/``r`` (L/R shoulders).
    """
    row = np.zeros(12, dtype=np.int8)
    cleaned = text.strip()
    if cleaned in ("", "-"):
        return row
    for part in cleaned.split("+"):
        token = part.strip()
        if not token:
            continue
        name = _SHORT.get(token, token)
        if name not in _NAMES:
            raise ValueError(f"unknown SNES button token {token!r} in chord {text!r}")
        row[_NAMES.index(name)] = 1
    return row


@dataclass(frozen=True)
class BeamSpec:
    """Configuration for one ALttP guide-steered beam search leg."""

    indoors: bool = True
    room: int = 0
    screen: int = 0
    guide: tuple[tuple[int, int], ...] = ()
    chords: tuple[str, ...] = WALK_CHORDS
    # Supported goals: "region", "room_exit", "screen_exit", "enter_indoor",
    # "exit_outdoor", "key", "big_key", "chest", "pendant", "crystal", "item".
    goal: str = "region"
    goal_x: tuple[int, int] = (0, 65535)
    goal_y: tuple[int, int] = (0, 65535)
    goal_room: int | None = None
    goal_screen: int | None = None
    goal_layer: int | None = None
    goal_mask: int = 0
    # (addr, mask, wanted): byte check when mask <= 0xFF (exact when mask==0),
    # u16 check when mask > 0xFF.
    goal_words: tuple[tuple[int, int, int], ...] = ()
    chunk: int = 4
    width: int = 160
    per_cell: int = 12
    cell_size: int = 16
    tube: float = 96.0
    hp_weight: float = 40.0
    enemy_weight: float = 0.0
    no_damage: bool = False
    max_damage: int = 0
    max_frames: int = 900
    extra_frames: int = 8
    jobs: int = 0
    # (addr, mask) extra state signature dimensions.
    watch: tuple[tuple[int, int], ...] = ()
    # (addr, mask, wanted, points) score bonuses.
    reward: tuple[tuple[int, int, int, float], ...] = ()
    # (addr, mask, wanted) liveness preconditions (at least one must hold).
    need: tuple[tuple[int, int, int], ...] = ()
    smooth: bool = True
    settle_transition: bool = True
    settle_max_frames: int = 480


@dataclass(frozen=True)
class BeamHit:
    """One goal-reaching button sequence returned by :func:`beam_search`."""

    frames: int
    actions: np.ndarray
    hp: int
    features: dict[str, Any]


# ---------------------------------------------------------------- WRAM helpers
def _u16(ram: bytes | bytearray, addr: int) -> int:
    return int(ram[addr]) | (int(ram[addr + 1]) << 8)


def _read_masked(ram: bytes | bytearray, addr: int, mask: int) -> int:
    if mask <= 0:
        return int(ram[addr])
    if mask <= 0xFF:
        return int(ram[addr]) & mask
    return _u16(ram, addr) & mask


def _match_word(ram: bytes | bytearray, addr: int, mask: int, wanted: int) -> bool:
    return _read_masked(ram, addr, mask) == wanted


def _features(env: Any) -> dict[str, Any]:
    """Fast direct live WRAM feature read from ``$7E0000`` (read-only)."""
    ram = env.data.memory.blocks[0x7E0000]
    room = _u16(ram, 0x00A0)
    rflags = _u16(ram, 0xF000 + 2 * room) if 0 <= room < SAVE_ROOM_COUNT else 0
    enemies = 0
    enemy_hp = 0
    for slot in range(16):
        if ram[0x0DD0 + slot]:
            enemies += 1
            enemy_hp += int(ram[0x0E50 + slot])
    return {
        "mode": int(ram[0x0010]),
        "sub": int(ram[0x0011]),
        "indoors": int(ram[0x001B]),
        "room": room,
        "screen": int(ram[0x008A]),
        "layer": int(ram[0x00EE]),
        "x": _u16(ram, 0x0022) + int(ram[0x002B]) / 256.0,
        "y": _u16(ram, 0x0020) + int(ram[0x002A]) / 256.0,
        "dir": int(ram[0x002F]),
        "state": int(ram[0x005D]),
        "hp": int(ram[0xF36D]),
        "iframes": int(ram[0x031F]),
        "knockback": int(ram[0x0046]),
        "keys": int(ram[0xF36F]),
        "big_key": _u16(ram, 0xF366),
        "pendants": int(ram[0xF374]),
        "crystals": int(ram[0xF37A]),
        "room_flags": rflags,
        "carry": int(ram[0x0308]),
        "shutter": int(ram[0x0468]),
        "sword_swing": int(ram[0x003C]),
        "enemies": enemies,
        "enemy_hp": enemy_hp,
    }


def _norm_keys(val: int) -> int:
    return 0 if val == 0xFF else int(val)


def is_goal(
    spec: BeamSpec,
    f: dict[str, Any],
    *,
    entry: dict[str, Any] | None = None,
) -> bool:
    """Return True when feature snapshot ``f`` satisfies ``spec.goal``."""
    goal = spec.goal
    in_box = (
        spec.goal_x[0] <= f["x"] <= spec.goal_x[1]
        and spec.goal_y[0] <= f["y"] <= spec.goal_y[1]
    )
    layer_ok = spec.goal_layer is None or f["layer"] == spec.goal_layer
    has_control = f["mode"] in (0x07, 0x09) and f["sub"] == 0

    if goal == "region":
        same_loc = (f["room"] == spec.room) if spec.indoors else (f["screen"] == spec.screen)
        return has_control and bool(f["indoors"]) == spec.indoors and same_loc and in_box and layer_ok
    if goal == "room_exit":
        return (
            bool(f["indoors"])
            and f["mode"] in (0x06, 0x07)
            and f["room"] != spec.room
            and (spec.goal_room is None or f["room"] == spec.goal_room)
        )
    if goal == "screen_exit":
        return (
            not f["indoors"]
            and f["mode"] in (0x08, 0x09, 0x0B)
            and f["screen"] != spec.screen
            and (spec.goal_screen is None or f["screen"] == spec.goal_screen)
        )
    if goal == "enter_indoor":
        return (
            bool(f["indoors"])
            and f["mode"] in (0x06, 0x07)
            and (spec.goal_room is None or f["room"] == spec.goal_room)
        )
    if goal == "exit_outdoor":
        return (
            not f["indoors"]
            and f["mode"] in (0x08, 0x09, 0x0B, 0x10)
            and (spec.goal_screen is None or f["screen"] == spec.goal_screen)
        )
    if goal == "key":
        base = _norm_keys(entry["keys"]) if entry is not None else 0
        return _norm_keys(f["keys"]) > base
    if goal == "big_key":
        if spec.goal_mask:
            return (f["big_key"] & spec.goal_mask) == spec.goal_mask
        base = int(entry["big_key"]) if entry is not None else 0
        return int(f["big_key"]) > base
    if goal == "chest":
        mask = spec.goal_mask or ROOM_FLAG_CHEST
        return (f["room_flags"] & mask) == mask
    if goal == "pendant":
        if spec.goal_mask:
            return (f["pendants"] & spec.goal_mask) == spec.goal_mask
        base = int(entry["pendants"]) if entry is not None else 0
        return int(f["pendants"]) > base
    if goal == "crystal":
        if spec.goal_mask:
            return (f["crystals"] & spec.goal_mask) == spec.goal_mask
        base = int(entry["crystals"]) if entry is not None else 0
        return int(f["crystals"]) > base
    if goal == "item":
        return bool(spec.goal_words)
    raise ValueError(f"unknown ALttP beam goal {goal!r}")


def _words_hold(env: Any, spec: BeamSpec) -> bool:
    if not spec.goal_words:
        return True
    ram = env.data.memory.blocks[0x7E0000]
    return all(_match_word(ram, addr, mask, want) for addr, mask, want in spec.goal_words)


def _is_alive(spec: BeamSpec, f: dict[str, Any]) -> bool:
    """Return False when a node died or left its valid domain without winning."""
    mode = f["mode"]
    if mode == 0x12 or f["hp"] <= 0:
        return False
    if spec.indoors:
        if mode == 0x07:
            return bool(f["indoors"]) and f["room"] == spec.room
        if mode in _TRANSITION_MODES:
            return spec.goal in _EXIT_GOALS
        if mode == 0x0E:
            return spec.goal in _PICKUP_GOALS
        return False
    if mode == 0x09:
        return (not f["indoors"]) and (spec.screen < 0 or f["screen"] == spec.screen)
    if mode in _TRANSITION_MODES:
        return spec.goal in _EXIT_GOALS
    if mode == 0x0E:
        return spec.goal in _PICKUP_GOALS
    return False


def _step(env: Any, action: np.ndarray) -> dict[str, Any]:
    env.em.set_button_mask(action, 0)
    env.em.step()
    return _features(env)


# ---------------------------------------------------------------- worker side
_WORKER: dict[str, Any] = {}


def _init(spec: BeamSpec) -> None:
    env = make_alttp_env("NONE")
    env.reset()
    _WORKER["env"] = env
    _WORKER["spec"] = spec
    _WORKER["chords"] = [chord(c) for c in spec.chords]


def _look(blob: bytes) -> dict[str, Any]:
    env = _WORKER["env"]
    env.em.set_state(blob)
    return _features(env)


def _expand(
    job: tuple[int, bytes, int | None, dict[str, Any]],
) -> tuple[int, bytes, list[tuple[int, int | None, dict[str, Any]]]]:
    """Advance parent by its last chord, then evaluate every chord for ``chunk`` frames."""
    key, blob, last, entry = job
    env, spec, chords = _WORKER["env"], _WORKER["spec"], _WORKER["chords"]
    em = env.em
    em.set_state(blob)
    if last is not None:
        for _ in range(spec.chunk):
            _step(env, chords[last])
        blob = bytes(em.get_state())
    entry_hp = int(env.data.memory.blocks[0x7E0000][0xF36D]) if spec.no_damage else 0
    children: list[tuple[int, int | None, dict[str, Any]]] = []
    for idx, act in enumerate(chords):
        em.set_state(blob)
        hit: int | None = None
        feat: dict[str, Any] = {}
        hp_prev = entry_hp
        for n in range(spec.chunk):
            feat = _step(env, act)
            if spec.no_damage:
                if feat["hp"] < hp_prev:
                    feat["mode"] = -1
                    break
                hp_prev = int(feat["hp"])
            if is_goal(spec, feat, entry=entry) and _words_hold(env, spec):
                hit = n + 1
                break
            if not _is_alive(spec, feat):
                feat["mode"] = -1
                break
        if feat.get("mode", -1) != -1 and (spec.watch or spec.reward or spec.need):
            ram = env.data.memory.blocks[0x7E0000]
            if spec.watch:
                feat["watch"] = tuple(_read_masked(ram, addr, mask) for addr, mask in spec.watch)
            if spec.reward:
                feat["reward"] = sum(
                    pts for addr, mask, want, pts in spec.reward if _match_word(ram, addr, mask, want)
                )
            if spec.need and not any(_match_word(ram, addr, mask, want) for addr, mask, want in spec.need):
                feat["mode"] = -1
        children.append((idx, hit, feat))
    return key, blob, children


# ---------------------------------------------------------------- guide scoring
def guide_cum_lengths(guide: Sequence[tuple[int, ...]]) -> list[float]:
    cum = [0.0]
    for a, b in zip(guide, guide[1:]):
        cum.append(cum[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
    return cum


def _seg_proj(
    a: tuple[int, ...],
    b: tuple[int, ...],
    x: float,
    y: float,
    cum_j: float,
) -> tuple[float, float, float]:
    dx, dy = b[0] - a[0], b[1] - a[1]
    ln = math.hypot(dx, dy) or 1.0
    t = max(0.0, min(1.0, ((x - a[0]) * dx + (y - a[1]) * dy) / (ln * ln)))
    dist = math.hypot(x - a[0] - t * dx, y - a[1] - t * dy)
    return cum_j + t * ln, t, dist


def _progress(
    spec: BeamSpec,
    cum: list[float],
    seg: int,
    x: float,
    y: float,
    layer: int | None = None,
) -> tuple[float, int, float]:
    """Project ``(x, y)`` onto ``spec.guide`` with monotonic segment advance.

    Advances at most one segment per expansion once Link approaches the corner
    ``guide[seg + 1]``, preventing switchbacks or multi-layer stairs from
    short-circuiting onto a later overlapping segment. Optional 3-tuples
    ``(x, y, layer)`` also gate segment advancement on ``layer``.
    """
    n = len(spec.guide)
    if n == 0:
        return 0.0, 0, 0.0
    if n == 1:
        g0 = spec.guide[0]
        dist = math.hypot(x - g0[0], y - g0[1])
        return -dist, 0, dist

    seg = max(0, min(seg, n - 2))
    a, b = spec.guide[seg], spec.guide[seg + 1]
    along0, t0, dist0 = _seg_proj(a, b, x, y, cum[seg])
    best_along, best_seg, best_dist = along0, seg, dist0
    in_tube = dist0 <= spec.tube

    # Allow stepping back one segment if Link moved slightly backwards inside tube.
    if seg > 0:
        ap, bp = spec.guide[seg - 1], spec.guide[seg]
        along_p, _, dist_p = _seg_proj(ap, bp, x, y, cum[seg - 1])
        if dist_p <= spec.tube and (not in_tube or along_p - dist_p > best_along - best_dist):
            best_along, best_seg, best_dist = along_p, seg - 1, dist_p
            in_tube = True

    # Advance to seg + 1 only after approaching corner b (and matching optional layer).
    if seg + 1 < n - 1:
        an, bn = spec.guide[seg + 1], spec.guide[seg + 2]
        corner_dist = math.hypot(x - b[0], y - b[1])
        corner_gate = min(spec.tube, 32.0)
        layer_ok = (
            layer is None
            or len(an) < 3
            or an[2] == layer
        )
        if layer_ok and (corner_dist <= corner_gate or (t0 >= 0.8 and dist0 <= spec.tube)):
            along_n, _, dist_n = _seg_proj(an, bn, x, y, cum[seg + 1])
            if dist_n <= spec.tube and (not in_tube or along_n - dist_n > best_along - best_dist):
                best_along, best_seg, best_dist = along_n, seg + 1, dist_n
                in_tube = True

    if not in_tube:
        return along0 - 200.0 - dist0, seg, dist0
    return best_along, best_seg, best_dist


def beam_search(
    blob: bytes,
    spec: BeamSpec,
    *,
    keep: int = 8,
    log: Callable[[str], None] | None = None,
) -> list[BeamHit]:
    """Parallel beam search from ``blob``, returning fastest goal hits first."""
    cum = guide_cum_lengths(spec.guide)
    k = max(1, int(spec.chunk))
    jobs = rollout_jobs(spec.jobs)
    # frontier node: (parent blob, last chord idx, chord path, guide seg)
    frontier: list[tuple[bytes, int | None, tuple[int, ...], int]] = []
    hits: list[tuple[int, tuple[int, ...], int, dict[str, Any]]] = []
    first_hit: int | None = None
    depth = 0
    cell_sz = max(1, int(spec.cell_size))

    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(jobs, initializer=_init, initargs=(spec,)) as pool:
        entry = pool.apply(_look, (blob,))
        hp0 = int(entry["hp"])
        hp_floor = hp0 - spec.max_damage if spec.max_damage > 0 else 0
        enemy_hp0 = int(entry["enemy_hp"])
        frontier.append((blob, None, (), 0))

        while frontier and depth * k < spec.max_frames:
            batch = [(i, node[0], node[1], entry) for i, node in enumerate(frontier)]
            cs = max(1, (len(batch) + jobs - 1) // jobs)
            results = pool.map(_expand, batch, chunksize=cs)
            cands: list[tuple[float, tuple[Any, ...], bytes, int, tuple[int, ...], int, tuple[Any, ...]]] = []
            for i, parent_blob, children in results:
                path, seg = frontier[i][2], frontier[i][3]
                for idx, hit, f in children:
                    if f.get("mode", -1) == -1:
                        continue
                    hp_now = int(f["hp"])
                    if hp_now < hp_floor:
                        continue
                    newpath = path + (idx,)
                    if hit is not None:
                        frames = len(path) * k + hit
                        hits.append((frames, newpath, hp_now, f))
                        first_hit = frames if first_hit is None else min(first_hit, frames)
                        continue
                    if not _is_alive(spec, f):
                        continue
                    along, j, dist = _progress(spec, cum, seg, f["x"], f["y"], f["layer"])
                    hp_pen = spec.hp_weight * max(0, hp0 - hp_now)
                    enemy_bonus = spec.enemy_weight * max(0, enemy_hp0 - int(f["enemy_hp"]))
                    score = along - 0.35 * dist - hp_pen + enemy_bonus + float(f.get("reward", 0.0))
                    dedup_key = (
                        int(f["x"] // 3), int(f["y"] // 3), f["layer"], f["dir"], f["state"],
                        f["mode"], f["sub"], hp_now, f["keys"], f["room_flags"], f["carry"],
                        f["shutter"], int(f["sword_swing"] > 0), f["enemies"], f["enemy_hp"],
                        j, f.get("watch"),
                    )
                    cell = (
                        int(f["x"] // cell_sz), int(f["y"] // cell_sz), f["layer"],
                        f["carry"], f["shutter"], f["enemies"], j,
                    )
                    cands.append((score, dedup_key, parent_blob, idx, newpath, j, cell))

            depth += 1
            if first_hit is not None and depth * k >= first_hit + spec.extra_frames:
                break
            cands.sort(key=lambda c: -c[0])
            frontier = []
            cells: dict[tuple[Any, ...], int] = {}
            used: set[tuple[Any, ...]] = set()
            for score, dedup_key, parent_blob, idx, newpath, j, cell in cands:
                if len(frontier) >= spec.width:
                    break
                if dedup_key in used:
                    continue
                if cells.get(cell, 0) >= spec.per_cell:
                    continue
                used.add(dedup_key)
                cells[cell] = cells.get(cell, 0) + 1
                frontier.append((parent_blob, idx, newpath, j))
            if log and depth % 20 == 0 and cands:
                top = cands[0]
                log(
                    f"  beam depth {depth} f={depth * k} width={len(frontier)} "
                    f"best={top[0]:.1f} xy=({top[1][0] * 3},{top[1][1] * 3}) "
                    f"layer={top[1][2]} seg={top[5]}"
                )

    hits.sort(key=lambda h: (h[0], -h[2]))
    table = [chord(c) for c in spec.chords]
    out: list[BeamHit] = []
    for frames, path, hp_val, f in hits[:keep]:
        actions = np.concatenate([np.repeat(table[i][None], k, axis=0) for i in path])[:frames]
        out.append(BeamHit(frames, actions, hp_val, f))
    if log:
        log(f"  beam: {len(hits)} goal hits, first at {out[0].frames if out else None}f, depth {depth}")
    return out


def smooth_actions(
    blob: bytes,
    actions: np.ndarray,
    spec: BeamSpec,
    *,
    env: Any | None = None,
    max_run: int = 12,
) -> np.ndarray:
    """Fold short chord twitches into neighbours/idle without losing frames or HP."""
    owns_env = env is None
    if owns_env:
        env = make_alttp_env("NONE")
        env.reset()
    em = env.em
    try:
        em.set_state(blob)
        entry = _features(env)
        hp_floor = int(entry["hp"]) - spec.max_damage if spec.max_damage > 0 else 0

        def finish(state_blob: bytes, tail: np.ndarray) -> tuple[int, int] | None:
            em.set_state(state_blob)
            hp_prev = int(env.data.memory.blocks[0x7E0000][0xF36D]) if spec.no_damage else 0
            for n, action in enumerate(tail, start=1):
                feat = _step(env, action)
                if spec.no_damage:
                    if feat["hp"] < hp_prev:
                        return None
                    hp_prev = int(feat["hp"])
                if int(feat["hp"]) < hp_floor:
                    return None
                if is_goal(spec, feat, entry=entry) and _words_hold(env, spec):
                    return n, int(feat["hp"])
                if not _is_alive(spec, feat):
                    return None
            return None

        seq = np.asarray(actions, dtype=np.int8).copy()
        base = finish(blob, seq)
        if base is None:
            em.set_state(blob)
            return seq
        seq, best_hp = seq[: base[0]], base[1]
        cur_blob, i = blob, 0
        idle = np.zeros(12, dtype=np.int8)
        while i < len(seq):
            j = i + 1
            while j < len(seq) and np.array_equal(seq[j], seq[i]):
                j += 1
            if j - i <= max_run:
                offers: list[np.ndarray] = []
                if i > 0:
                    offers.append(seq[i - 1])
                if j < len(seq):
                    offers.append(seq[j])
                offers.append(idle)
                for offer in offers:
                    if np.array_equal(offer, seq[i]):
                        continue
                    trial = seq.copy()
                    trial[i:j] = offer
                    got = finish(cur_blob, trial[i:])
                    if got is not None and got[0] <= len(seq) - i and got[1] >= best_hp:
                        seq = trial[: i + got[0]]
                        best_hp = got[1]
                        break
            em.set_state(cur_blob)
            j = min(j, len(seq))
            for action in seq[i:j]:
                _step(env, action)
            cur_blob, i = bytes(em.get_state()), j
        em.set_state(blob)
        return seq
    finally:
        if owns_env:
            env.close()


def _settle_transition(
    session: ControllerSession,
    spec: BeamSpec,
    label: str,
) -> int:
    """Advance idle (or A on item text) until control returns after a transition."""
    idle = chord("-")
    confirm = chord("A")
    frames = 0
    for step_idx in range(spec.settle_max_frames):
        feat = _features(session.env)
        has_ctrl = feat["mode"] in (0x07, 0x09) and feat["sub"] == 0 and feat["state"] != 21
        dest_ok = True
        if spec.goal in ("room_exit", "enter_indoor") and spec.goal_room is not None:
            dest_ok = bool(feat["indoors"]) and feat["room"] == spec.goal_room
        elif spec.goal in ("screen_exit", "exit_outdoor") and spec.goal_screen is not None:
            dest_ok = (not feat["indoors"]) and feat["screen"] == spec.goal_screen
        if has_ctrl and dest_ok:
            return frames
        if feat["mode"] == 0x12 or feat["hp"] <= 0:
            raise RuntimeError(f"{label}: Link died during transition settle")
        act = confirm if (feat["mode"] == 0x0E and step_idx % 8 == 0) else idle
        session.step(act, reason=f"{label}_settle")
        frames += 1
    raise TimeoutError(
        f"{label}: transition did not settle within {spec.settle_max_frames}f: {session.snapshot()}"
    )


def play_beam(
    session: ControllerSession,
    spec: BeamSpec,
    *,
    label: str = "beam",
    log: Callable[[str], None] | None = None,
) -> BeamHit:
    """Search from ``session``'s live snapshot, replay winner, and settle."""
    start = session.save_state()
    entry = _features(session.env)
    hits = beam_search(start, spec, keep=1, log=log)
    if not hits:
        raise TimeoutError(
            f"{label}: beam found no goal within {spec.max_frames}f from {session.snapshot()}"
        )
    actions = hits[0].actions
    if spec.smooth:
        actions = smooth_actions(start, actions, spec, env=session.env)
        session.load_state(start)
    before_idx = session.frame_count
    session.step_actions(actions, reason=label)
    if spec.settle_transition:
        _settle_transition(session, spec, label)
    final_feat = _features(session.env)
    if not (is_goal(spec, final_feat, entry=entry) and _words_hold(session.env, spec)):
        raise RuntimeError(f"{label}: live replay missed goal {spec.goal!r}: {session.snapshot()}")
    played = session.recorded_actions()[before_idx:]
    return BeamHit(
        frames=len(played),
        actions=played,
        hp=int(final_feat["hp"]),
        features=final_feat,
    )


__all__ = [
    "BeamHit", "BeamSpec", "COMBAT_CHORDS", "DASH_CHORDS", "WALK_CHORDS",
    "beam_search", "chord", "guide_cum_lengths", "is_goal", "play_beam", "smooth_actions",
]
