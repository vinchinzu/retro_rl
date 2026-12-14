"""C5 Clean Route: Hera Exit -> Master Sword -> Castle Tower -> Agahnim 1 -> DW 0x5B.

Chains continuously from the power-on verified C4 Hera exit checkpoint
(``snes/alttp/recordings/c4_hera/hera_done_ow03.state``, OW 0x03 ``(2288, 123)``,
all 3 pendants, 7/7 hearts) through:
- Phase 1 (13 legs): Death Mountain descent -> Lost Woods -> Master Sword
  (``$F359 == 2``) -> USA Master Sword / Sahasrahla / Zelda dialogue ->
  Hyrule Castle upper balcony -> barrier slash -> ``IN 0x00E0``.
- Phase 2 (7 legs): Natural-entry ``CASTLE_TOWER_LEGS`` from
  ``alttp.routes.castle_tower.legs`` -> Agahnim 1 defeat -> Dark World Pyramid
  (``OW 0x5B``, ``dark_world=True``, ``progress >= 3``).

Zero RAM writes; zero state loads in published replay. Every callable accepts
both ``ControllerSession`` and ``_LegSession``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from alttp.paths import GAME_DIR
from alttp.primitives import active_sprites
from alttp.routes.castle_tower.legs import (
    CASTLE_TOWER_LEGS, _make_guard, _settle_stairs_and_text, _towards_button,
    _try_sword_strike, load_state_file, play_ct_01_e0_to_d0, save_state_file,
)
from alttp.routes.light_world.tas_runner import solve_tas_slice
from alttp.routes.runtime import ControllerSession, make_alttp_env
from alttp.routes.skills.beam import BeamSpec, WALK_CHORDS, _features, chord, play_beam
from alttp.splice.assemble import guard_clean_replay, read_ram_summary

SLICE_DIR = GAME_DIR / "tas" / "slices" / "fmp_nmg"
RECORDING_DIR = GAME_DIR / "recordings" / "c5_master_sword_agahnim"
START_STATE = GAME_DIR / "recordings" / "c4_hera" / "hera_done_ow03.state"
DEFAULT_JOBS = 12  # capped <= 14 for shared 32-core box

# Exact Phase 1 slice sequence (no superspeed glitches; direct-replay verified).
PHASE1_SLICES: tuple[str, ...] = (
    "cal_statue_100/145_ow_lw_s03.json", "fmp_nmg/120_in_lw_r00e7.json",
    "fmp_nmg/121_in_lw_r00e6.json", "cal_statue_100/148_ow_lw_s0a.json",
    "cal_statue_100/149_ow_lw_s02.json", "fmp_nmg/124_ow_lw_s00.json",
    "fmp_nmg/125_ow_lw_s11.json", "fmp_nmg/126_ow_lw_s12.json",
    "fmp_nmg/127_ow_lw_s1a.json", "fmp_nmg/128_ow_lw_s1b.json",
    "fmp_nmg/129_in_lw_r0061.json", "fmp_nmg/130_in_lw_r0060.json",
    "fmp_nmg/131_ow_lw_s1b.json",
)


# ---------------------------------------------------------------- session glue
class _SessionCompat:
    """Adapter ensuring ``_LegSession`` exposes ``ControllerSession`` methods."""

    def __init__(self, session: Any) -> None:
        self._s = session

    def recorded_actions(self) -> np.ndarray:
        fn = getattr(self._s, "recorded_actions", None)
        if callable(fn):
            return fn()
        acts = getattr(self._s, "actions", ())
        if isinstance(acts, np.ndarray):
            return acts
        return np.zeros((0, 12), dtype=np.int8) if not acts else np.stack(acts, axis=0).astype(np.int8, copy=True)

    @property
    def frame_count(self) -> int:
        fc = getattr(self._s, "frame_count", None)
        return int(fc) if fc is not None else int(len(self.recorded_actions()))

    def wram(self) -> bytes | bytearray:
        fn = getattr(self._s, "wram", None)
        return fn() if callable(fn) else self._s.env.data.memory.blocks[0x7E0000]

    def save_state(self) -> bytes:
        fn = getattr(self._s, "save_state", None)
        return fn() if callable(fn) else bytes(self._s.env.em.get_state())

    def load_state(self, blob: bytes) -> None:
        fn = getattr(self._s, "load_state", None)
        fn(blob) if callable(fn) else self._s.env.em.set_state(blob)

    def step_actions(self, actions: Any, *, reason: str = "replay") -> None:
        fn = getattr(self._s, "step_actions", None)
        if callable(fn):
            fn(actions, reason=reason)
            return
        for row in np.asarray(actions, dtype=np.int8):
            self._s.step(row, reason=reason)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._s, name)


def _compat(session: Any) -> Any:
    if hasattr(session, "recorded_actions") and hasattr(session, "wram") and hasattr(session, "step_actions"):
        return session
    return _SessionCompat(session)


def _cap_jobs(jobs: int) -> int:
    return max(1, min(int(jobs), 14))


def _resolve_slice(slice_rel: str) -> Path:
    p = Path(slice_rel)
    return p if p.is_absolute() else (GAME_DIR / "tas" / "slices" / slice_rel)


def _leg_entry(leg: str, strategy: str, frames: int, sm: dict[str, Any], hp_start: int | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "leg": leg, "strategy": strategy, "frames": int(frames),
        "hp_end": int(sm["hp"]), "indoors": bool(sm["indoors"]),
        "room": f"0x{int(sm['room_id']):04X}", "screen": f"0x{int(sm['screen_id']):02X}",
        "x": int(sm["x"]), "y": int(sm["y"]), "sword": int(sm["sword"]),
    }
    if hp_start is not None:
        out["hp_start"] = int(hp_start)
    return out


def _ow_walk(
    session: Any,
    wps: Sequence[tuple[int, int]],
    *,
    stop_fn: Callable[[dict[str, Any]], bool] | None = None,
    max_frames: int = 2400,
    tol: int = 2,
    use_guard: bool = False,
    defend_enemies: bool = False,
    slash_stuck: bool = True,
    reason: str = "ow_walk",
) -> None:
    """Walk through overworld/grove ``(x, y)`` waypoints cleanly."""
    env = session.env
    holder, guard = _make_guard(env) if (use_guard or defend_enemies) else (None, None)
    wi, prev_xy, stuck = 0, None, 0
    for k in range(max_frames):
        f = _features(env)
        if f["hp"] <= 0 or f["mode"] == 0x12:
            raise RuntimeError(f"{reason}: Link died at step {k}")
        if stop_fn is not None and stop_fn(f):
            return
        if f["mode"] == 0x0E:
            session.step(chord("A" if k % 4 == 0 else ("B" if k % 4 == 2 else "-")), reason=f"{reason}_txt")
            continue
        if f["mode"] not in (0x09, 0x0B) or f["sub"] != 0:
            session.step(chord("-"), reason=f"{reason}_wait")
            continue
        wx, wy = wps[min(wi, len(wps) - 1)]
        dx, dy = wx - f["x"], wy - f["y"]
        if abs(dx) <= tol and abs(dy) <= tol:
            if wi < len(wps) - 1:
                wi += 1
                wx, wy = wps[wi]
                dx, dy = wx - f["x"], wy - f["y"]
                stuck = 0
            elif stop_fn is None:
                return
        cur_xy = (int(f["x"]), int(f["y"]))
        stuck = stuck + 1 if cur_xy == prev_xy else 0
        prev_xy = cur_xy
        if defend_enemies and guard is not None and holder is not None:
            near = [
                e for e in active_sprites(env)
                if 0 < int(e.hp) < 200 and max(abs(int(e.x) - int(f["x"])), abs(int(e.y) - int(f["y"]))) <= 48
            ]
            if near:
                t = min(near, key=lambda e: abs(int(e.x) - int(f["x"])) + abs(int(e.y) - int(f["y"])))
                tdx, tdy = int(t.x) - int(f["x"]), int(t.y) - int(f["y"])
                if max(abs(tdx), abs(tdy)) <= 34 and _try_sword_strike(session, env, t, tdx, tdy, f"{reason}_def"):
                    continue
                holder.button = _towards_button(dx, dy)
                session.step(guard.step(session.snapshot(refresh=True)).action, reason=f"{reason}_guard")
                continue
        if slash_stuck and stuck == 8:
            session.step(chord("B"), reason=f"{reason}_slash")
            continue
        if slash_stuck and stuck >= 20:
            session.step(chord("A" if stuck < 24 else ("D" if abs(dx) > abs(dy) else "R")), reason=f"{reason}_unstuck")
            stuck = 0 if stuck >= 30 else stuck
            continue
        if use_guard and guard is not None and holder is not None:
            holder.button = _towards_button(dx, dy)
            session.step(guard.step(session.snapshot(refresh=True)).action, reason=reason)
        else:
            btn = ("D" if dy > 0 else "U") if abs(dy) > 1 else ""
            if abs(dx) > 1:
                btn += ("+" if btn else "") + ("R" if dx > 0 else "L")
            session.step(chord(btn or "-"), reason=reason)
    raise TimeoutError(f"{reason}: timed out at wp {wi}/{len(wps)} ({_features(env)})")


# ---------------------------------------------------------------- Phase 1 legs
def play_phase1_slice(
    session: Any,
    slice_rel: str,
    *,
    jobs: int = DEFAULT_JOBS,
    max_frames: int | None = None,
    allow_damage: bool = True,
) -> dict[str, Any]:
    """Solve one Phase 1 slice via ``solve_tas_slice``."""
    s = _compat(session)
    res = solve_tas_slice(
        s, _resolve_slice(slice_rel), jobs=_cap_jobs(jobs),
        extra_chords=("U+A", "D+A", "L+A", "R+A"), max_frames=max_frames, allow_damage=allow_damage,
    )
    return _leg_entry(Path(slice_rel).stem, res.strategy, res.frames, res.summary, res.hp_start)


def play_c5_124_master_sword(session: Any, *, jobs: int = DEFAULT_JOBS) -> dict[str, Any]:
    """Leg 124: Lost Woods -> Master Sword (``$F359 == 2``) -> USA dialogue -> OW 0x11."""
    s, env = _compat(session), session.env
    hp0, start_f = int(_features(env)["hp"]), s.frame_count

    # Stage A: OW 0x00 east entry -> Master Sword Grove (mode == 0x0B)
    _ow_walk(
        s,
        (
            (992, 125), (672, 125), (672, 480), (624, 480), (624, 304), (592, 304),
            (576, 320), (576, 360), (496, 360), (496, 104), (336, 104), (336, 272),
            (224, 272), (204, 245), (176, 232), (176, 208), (160, 208), (160, 155),
        ),
        stop_fn=lambda f: f["mode"] == 0x0B and f["sub"] == 0,
        max_frames=2400, tol=2, defend_enemies=True, reason="124a_to_grove",
    )

    # Stage B1-B2: Walk to pedestal (115, 112), face down, press A, advance USA cutscene + dialogue
    _ow_walk(s, ((136, 455), (136, 112), (115, 112)), max_frames=800, tol=1, slash_stuck=False, reason="124b_pedestal")
    s.step(chord("D"), reason="124b_face_down")
    s.step(chord("A"), reason="124b_pull")
    pulled = False
    for k in range(5000):
        f = _features(env)
        if f["hp"] <= 0 or f["mode"] == 0x12:
            raise RuntimeError("124b: Link died during Master Sword cutscene")
        if int(s.wram()[0xF359]) >= 2 and f["mode"] == 0x0B and f["sub"] == 0 and f["state"] == 0:
            pulled = True
            break
        s.step(chord("A" if k % 4 == 0 else ("B" if k % 4 == 2 else "-")) if f["mode"] == 0x0E else chord("-"), reason="124b_ms")
    if not pulled:
        raise TimeoutError(f"124b: Master Sword pull did not complete ({_features(env)})")

    # Stage B3-B4: Exit Grove south, trigger and clear Zelda telepathy dialogue
    _ow_walk(
        s, ((136, 112), (136, 440), (128, 440), (128, 495)),
        stop_fn=lambda f: f["mode"] == 0x09 and f["sub"] == 0,
        max_frames=1200, tol=2, slash_stuck=False, reason="124b_grove_exit",
    )
    saw_zelda = False
    for k in range(2500):
        f = _features(env)
        if f["mode"] == 0x0E:
            saw_zelda = True
            s.step(chord("A" if k % 4 == 0 else ("B" if k % 4 == 2 else "-")), reason="124b_zelda_txt")
        elif saw_zelda and f["mode"] == 0x09 and f["sub"] == 0:
            break
        else:
            s.step(chord("D" if (f["mode"] == 0x09 and f["sub"] == 0) else "-"), reason="124b_zelda")
    if not saw_zelda:
        raise TimeoutError(f"124b: Zelda telepathy did not trigger ({_features(env)})")

    # Stage C: Walk south out of Lost Woods to OW 0x11 (904, 1032)
    _ow_walk(
        s,
        (
            (176, 208), (176, 232), (204, 245), (224, 272), (336, 272), (336, 104),
            (496, 104), (496, 360), (576, 360), (576, 320), (592, 304), (624, 304),
            (624, 640), (756, 640), (756, 688), (892, 688), (892, 696), (904, 696), (904, 1020),
        ),
        stop_fn=lambda f: f["screen"] == 0x11 and f["mode"] == 0x09 and f["sub"] == 0,
        max_frames=3600, tol=2, defend_enemies=True, reason="124c_to_s11",
    )
    return _leg_entry("124_ow_lw_s00", "master_sword_skill", s.frame_count - start_f, read_ram_summary(env.get_ram()), hp0)


def play_c5_128_castle_courtyard(session: Any, *, jobs: int = DEFAULT_JOBS) -> dict[str, Any]:
    """Leg 128: Hyrule Castle Grounds ``OW 0x1B -> IN 0x0061`` (0-damage beam search)."""
    s, env = _compat(session), session.env
    hp0, start_f = int(_features(env)["hp"]), s.frame_count
    play_beam(
        s,
        BeamSpec(
            indoors=False, screen=0x1B,
            guide=(
                (1552, 1832), (1624, 1880), (1624, 2220), (1648, 2248),
                (1848, 2248), (2024, 2248), (2024, 2048), (2032, 1860), (2040, 1780),
            ),
            chords=WALK_CHORDS + ("B",), goal="enter_indoor", goal_room=0x0061,
            chunk=8, width=44, per_cell=4, max_frames=1200,
            hp_weight=25.0, no_damage=True, jobs=_cap_jobs(jobs), smooth=False,
        ),
        label="128_courtyard",
    )
    return _leg_entry("128_ow_lw_s1b", "courtyard_beam", s.frame_count - start_f, read_ram_summary(env.get_ram()), hp0)


def _make_phase1_fn(slice_rel: str) -> Callable[..., Any]:
    stem = Path(slice_rel).stem
    if stem == "124_ow_lw_s00":
        return play_c5_124_master_sword
    if stem == "128_ow_lw_s1b":
        return play_c5_128_castle_courtyard

    def _fn(session: Any, *, jobs: int = DEFAULT_JOBS) -> dict[str, Any]:
        return play_phase1_slice(session, slice_rel, jobs=jobs)

    _fn.__name__ = f"play_c5_{stem}"
    return _fn


def play_c5_ct_01_e0_to_d0(session: Any, *, jobs: int = DEFAULT_JOBS) -> None:
    """Leg 14 (CT 01): Natural-entry ``0x00E0 -> 0x00D0`` via ``play_ct_01_e0_to_d0``."""
    s = _compat(session)
    for _ in range(12):
        s.step(chord("-"), reason="ct01_align")
    try:
        play_ct_01_e0_to_d0(s, jobs=_cap_jobs(jobs))
    except TimeoutError:
        f = _features(s.env)
        if f["indoors"] and f["room"] == 0x00D0:
            _settle_stairs_and_text(s, min_idle=1, max_frames=200, reason="ct01_d0_settle")
        else:
            raise


PHASE1_LEGS: tuple[tuple[str, Callable[..., Any]], ...] = tuple(
    (Path(rel).stem, _make_phase1_fn(rel)) for rel in PHASE1_SLICES
)
PHASE2_LEGS: tuple[tuple[str, Callable[..., Any]], ...] = (
    ("ct_01_e0_to_d0", play_c5_ct_01_e0_to_d0),
    *((f"ct_{name}", fn) for name, fn in CASTLE_TOWER_LEGS[1:]),
)
C5_LEGS: tuple[tuple[str, Callable[..., Any]], ...] = PHASE1_LEGS + PHASE2_LEGS


def play_c5_phase1(session: Any, *, jobs: int = DEFAULT_JOBS) -> None:
    """Run all 13 Phase 1 legs: Hera exit (OW 0x03) -> Master Sword -> CT Lobby (0x00E0)."""
    s, w = _compat(session), _cap_jobs(jobs)
    for _name, fn in PHASE1_LEGS:
        fn(s, jobs=w)


def play_c5_phase2(session: Any, *, jobs: int = DEFAULT_JOBS) -> None:
    """Run all 7 Phase 2 Castle Tower + Agahnim 1 legs: 0x00E0 -> OW 0x5B."""
    s, w = _compat(session), _cap_jobs(jobs)
    for _name, fn in PHASE2_LEGS:
        fn(s, jobs=w)


def play_c5_full(session: Any, *, jobs: int = DEFAULT_JOBS) -> None:
    """Run complete C5 route: Hera exit (OW 0x03) -> Master Sword -> Agahnim 1 -> DW 0x5B."""
    play_c5_phase1(session, jobs=jobs)
    play_c5_phase2(session, jobs=jobs)


# ---------------------------------------------------------------- verification
def verify_c5_replay(
    actions: np.ndarray,
    *,
    start_state: Path = START_STATE,
    save_final_state: Path | None = None,
) -> dict[str, Any]:
    """Replay complete C5 tape from untouched ``hera_done_ow03.state`` cleanly."""
    env = make_alttp_env("NONE")
    env.reset()
    env.em.set_state(load_state_file(start_state))
    counters, deaths, min_hp = {"state_loads": 0, "ram_writes": 0}, 0, 255
    restore = guard_clean_replay(env, counters)
    try:
        for row in np.asarray(actions, dtype=np.int8):
            env.step(row)
            ram = env.data.memory.blocks[0x7E0000]
            hp = int(ram[0xF36D])
            min_hp = min(min_hp, hp)
            if int(ram[0x0010]) == 0x12 or hp <= 0:
                deaths += 1
        wram = env.data.memory.blocks[0x7E0000]
        summary = read_ram_summary(env.get_ram())
        summary["progress"], summary["dark_world"] = int(wram[0xF3C5]), bool(wram[0xF3CA])
        if save_final_state is not None:
            save_state_file(save_final_state, bytes(env.em.get_state()))
    finally:
        restore()
        env.close()

    checks = {
        "zero_state_loads": counters["state_loads"] == 0,
        "zero_ram_writes": counters["ram_writes"] == 0,
        "zero_deaths": deaths == 0,
        "outdoors": bool(summary["indoors"]) is False,
        "dark_world": bool(summary["dark_world"]) is True,
        "screen_0x5B": int(summary["screen_id"]) == 0x5B,
        "progress_ge_3": int(summary["progress"]) >= 3,
        "master_sword": int(summary["sword"]) >= 2,
        "all_pendants": int(summary["pendants"]) == 0x07,
        "moon_pearl": int(summary["pearl"]) >= 1,
        "has_control": bool(summary["has_control"]) is True,
        "hp_gt_0": int(summary["hp"]) > 0,
    }
    return {
        "ok": all(checks.values()), "checks": checks, "frames": int(len(actions)),
        "min_hp": int(min_hp), "deaths": deaths, "counters": counters, "final": summary,
    }


# ---------------------------------------------------------------- CLI runner
def _record_legs(
    legs: tuple[tuple[str, Callable[..., Any]], ...],
    *,
    start_state: Path,
    out_dir: Path,
    jobs: int,
    resume: bool = False,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    env = make_alttp_env("NONE")
    env.reset()
    all_chunks, stats, cur_state_path = [], [], start_state

    try:
        for idx, (name, fn) in enumerate(legs, start=1):
            npz_path, st_path = out_dir / f"{name}.npz", out_dir / f"{name}.state"
            if resume and npz_path.exists() and st_path.exists():
                acts = np.asarray(np.load(npz_path)["actions"], dtype=np.int8)
                all_chunks.append(acts)
                cur_state_path = st_path
                env.em.set_state(load_state_file(st_path))
                sm = read_ram_summary(env.get_ram())
                stats.append(_leg_entry(name, "cached", len(acts), sm))
                print(f"SKIP {idx:02d}/{len(legs)} {name}: cached {len(acts)}f hp={sm['hp']}", flush=True)
                continue

            env.em.set_state(load_state_file(cur_state_path))
            session, t0 = ControllerSession(env), time.time()
            meta = fn(session, jobs=_cap_jobs(jobs))
            dt, acts = time.time() - t0, session.recorded_actions()
            np.savez_compressed(npz_path, actions=acts)
            save_state_file(st_path, bytes(env.em.get_state()))
            cur_state_path = st_path
            all_chunks.append(acts)

            sm = read_ram_summary(env.get_ram())
            entry = meta if isinstance(meta, dict) else _leg_entry(name, "skill", len(acts), sm)
            entry["elapsed_s"] = round(dt, 2)
            stats.append(entry)
            print(
                f"OK {idx:02d}/{len(legs)} {name}: {entry.get('strategy', 'skill')} {len(acts)}f ({dt:.1f}s) "
                f"| hp={sm['hp']}/{sm['max_hp']} ind={sm['indoors']} rm={int(sm['room_id']):#06x} "
                f"scr={int(sm['screen_id']):#04x} xy=({sm['x']},{sm['y']}) sw={sm['sword']}",
                flush=True,
            )
    finally:
        env.close()
    return (np.concatenate(all_chunks, axis=0) if all_chunks else np.zeros((0, 12), dtype=np.int8)), stats


def _run_cli() -> None:
    parser = argparse.ArgumentParser(description="Build & verify C5 Master Sword + Agahnim 1 clean chain")
    parser.add_argument("--phase1", action="store_true", help="Run Phase 1 (119..131 -> 0x00E0)")
    parser.add_argument("--phase2", action="store_true", help="Run Phase 2 (CT 01..07 from 131 state)")
    parser.add_argument("--all", action="store_true", help="Run Phase 1 + Phase 2 + full clean replay verification")
    parser.add_argument("--verify", action="store_true", help="Verify saved c5_full.npz from hera_done_ow03.state")
    parser.add_argument("--resume", action="store_true", help="Reuse already-recorded per-leg .npz/.state files")
    parser.add_argument("--jobs", type=int, default=DEFAULT_JOBS, help="Parallel worker count (capped at 14)")
    args = parser.parse_args()

    if args.verify:
        acts = np.asarray(np.load(RECORDING_DIR / "c5_full.npz")["actions"], dtype=np.int8)
        res = verify_c5_replay(acts, start_state=START_STATE, save_final_state=RECORDING_DIR / "dark_world_pyramid.state")
        print(json.dumps(res, indent=2), flush=True)
        if not res["ok"]:
            raise SystemExit(1)
    elif args.phase1:
        _record_legs(PHASE1_LEGS, start_state=START_STATE, out_dir=RECORDING_DIR, jobs=args.jobs, resume=args.resume)
    elif args.phase2:
        p1_end = RECORDING_DIR / f"{PHASE1_LEGS[-1][0]}.state"
        _record_legs(PHASE2_LEGS, start_state=p1_end, out_dir=RECORDING_DIR, jobs=args.jobs, resume=args.resume)
    elif args.all:
        full_acts, stats = _record_legs(C5_LEGS, start_state=START_STATE, out_dir=RECORDING_DIR, jobs=args.jobs, resume=args.resume)
        np.savez_compressed(RECORDING_DIR / "c5_full.npz", actions=full_acts)
        res = verify_c5_replay(full_acts, start_state=START_STATE, save_final_state=RECORDING_DIR / "dark_world_pyramid.state")
        res["legs"] = stats
        (RECORDING_DIR / "summary.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print("VERIFY:", json.dumps(res, indent=2), flush=True)
        if not res["ok"]:
            raise SystemExit(1)


__all__ = [
    "C5_LEGS", "DEFAULT_JOBS", "PHASE1_LEGS", "PHASE1_SLICES", "PHASE2_LEGS",
    "RECORDING_DIR", "SLICE_DIR", "START_STATE",
    "play_c5_124_master_sword", "play_c5_128_castle_courtyard", "play_c5_ct_01_e0_to_d0",
    "play_c5_full", "play_c5_phase1", "play_c5_phase2", "play_phase1_slice", "verify_c5_replay",
]

if __name__ == "__main__":
    _run_cli()
