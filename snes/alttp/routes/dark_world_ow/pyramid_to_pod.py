"""C6 Clean Route: Dark World Pyramid (OW 0x5B) -> Kiki -> Palace of Darkness (IN 0x004A).

Chains continuously from ``dark_world_pyramid.state`` (OW 0x5B ``(2032, 1628)``,
173 rupees, Master Sword, Moon Pearl, Pegasus Boots) through:
- ``dw_01_5b_to_65``: Pyramid East stairs descent ``OW 0x5B -> OW 0x65``
- ``dw_02_65_to_6d``: ``OW 0x65 -> OW 0x6D`` (align + ``140_ow_dw_s65``)
- ``dw_03_6d_to_6e``: ``OW 0x6D -> OW 0x6E`` (``141_ow_dw_s6d``)
- ``dw_04_6e_to_5e``: ``OW 0x6E -> OW 0x5E`` (``142_ow_dw_s6e``)
- ``dw_05_5e_kiki_to_pod``: ``OW 0x5E`` -> Kiki (10r, USA YES) -> 0-damage hedge
  maze escort -> Kiki (100r, USA YES) -> roof cutscene -> ``IN 0x004A``.

Zero RAM writes; zero state loads in published replay. Every leg callable
accepts both ``ControllerSession`` and ``_LegSession``.
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from alttp.paths import GAME_DIR
from alttp.routes.light_world.tas_runner import load_slice_bundle, solve_tas_slice
from alttp.routes.runtime import ControllerSession, make_alttp_env
from alttp.routes.skills.beam import BeamSpec, WALK_CHORDS, _features, chord, play_beam
from alttp.splice.assemble import guard_clean_replay, read_ram_summary

SLICE_DIR = GAME_DIR / "tas" / "slices" / "fmp_nmg"
RECORDING_DIR = GAME_DIR / "recordings" / "c6_pyramid_to_pod"
START_STATE = GAME_DIR / "recordings" / "c5_master_sword_agahnim" / "dark_world_pyramid.state"
DEFAULT_JOBS = 12

# Real non-glitched Pyramid East stairs descent (OW 0x5B -> OW 0x65).
_PYRAMID_5B_WPS: tuple[tuple[int, int], ...] = (
    (2032, 1888), (2220, 1888), (2220, 1999),
    (2352, 1999), (2352, 2184), (2574, 2184),
)

# Clean 0-damage hedge maze escort path from Kiki (3448, 1760) to PoD gate (3920, 1632).
_KIKI_ESCORT_WPS: tuple[tuple[int, int], ...] = (
    (3448, 1744), (3592, 1744), (3608, 1776), (3664, 1776),
    (3673, 1743), (3688, 1696), (3752, 1696), (3752, 1760),
    (3920, 1760), (3920, 1630),
)


class _SessionCompat:
    """Adapter ensuring ``_LegSession`` exposes ``ControllerSession`` methods."""

    def __init__(self, session: Any) -> None:
        self._s = session

    def recorded_actions(self) -> np.ndarray:
        fn = getattr(self._s, "recorded_actions", None)
        if callable(fn):
            return fn()
        acts = getattr(self._s, "actions", ())
        return acts if isinstance(acts, np.ndarray) else (np.zeros((0, 12), dtype=np.int8) if not acts else np.stack(acts, axis=0).astype(np.int8, copy=True))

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
        else:
            for row in np.asarray(actions, dtype=np.int8):
                self._s.step(row, reason=reason)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._s, name)


def _compat(session: Any) -> Any:
    return session if (hasattr(session, "recorded_actions") and hasattr(session, "wram") and hasattr(session, "step_actions")) else _SessionCompat(session)

def _cap_jobs(jobs: int) -> int:
    return max(1, min(int(jobs), DEFAULT_JOBS))

def load_state_file(path: Path | str) -> bytes:
    """Read a raw or gzip-compressed ``stable-retro`` ``.state`` checkpoint."""
    raw = Path(path).read_bytes()
    return gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw

def save_state_file(path: Path | str, blob: bytes) -> None:
    """Write a gzip-compressed ``stable-retro`` ``.state`` checkpoint."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(gzip.compress(blob, compresslevel=6))

def _u16(ram: bytes | bytearray, addr: int) -> int:
    return int(ram[addr]) | (int(ram[addr + 1]) << 8)


def _leg_entry(leg: str, strategy: str, frames: int, sm: dict[str, Any], hp_start: int) -> dict[str, Any]:
    return {
        "leg": leg, "strategy": strategy, "frames": int(frames),
        "hp_start": int(hp_start), "hp_end": int(sm["hp"]),
        "indoors": bool(sm["indoors"]), "room": f"0x{int(sm['room_id']):04X}",
        "screen": f"0x{int(sm['screen_id']):02X}", "x": int(sm["x"]),
        "y": int(sm["y"]), "rupees": int(sm["rupees"]),
    }


def _ow_walk(
    session: Any, wps: Sequence[tuple[int, int]], *,
    stop_fn: Callable[[dict[str, Any]], bool] | None = None,
    max_frames: int = 1600, tol: int = 3, reason: str = "dw_walk",
) -> None:
    """Walk cleanly through Dark World overworld ``(x, y)`` waypoints."""
    env, wi = session.env, 0
    for k in range(max_frames):
        f = _features(env)
        if f["hp"] <= 0 or f["mode"] == 0x12:
            raise RuntimeError(f"{reason}: Link died at step {k}")
        if stop_fn is not None and stop_fn(f):
            return
        if f["mode"] != 0x09 or f["sub"] != 0:
            session.step(chord("-"), reason=f"{reason}_wait")
            continue
        wx, wy = wps[min(wi, len(wps) - 1)]
        dx, dy = wx - f["x"], wy - f["y"]
        if abs(dx) <= tol and abs(dy) <= tol:
            if wi < len(wps) - 1:
                wi += 1
                wx, wy = wps[wi]
                dx, dy = wx - f["x"], wy - f["y"]
            elif stop_fn is None:
                return
        btn = ("D" if dy > 0 else "U") if abs(dy) > 1 else ""
        if abs(dx) > 1:
            btn += ("+" if btn else "") + ("R" if dx > 0 else "L")
        session.step(chord(btn or "-"), reason=reason)
    raise TimeoutError(f"{reason}: timed out at wp {wi}/{len(wps)} ({_features(env)})")


def _advance_kiki_yes_dialogue(
    session: Any, *, expected_cost: int, clear_frames: int = 1, max_frames: int = 750, reason: str = "kiki_dialogue",
) -> None:
    """Advance Kiki's USA Yes/No dialogue ensuring YES (``$1CE8 == 0``) and rupee deduction."""
    s = _compat(session)
    rup0 = _u16(s.wram(), 0xF360)
    target_rup, saw_text, clear_streak = rup0 - expected_cost, False, 0
    tap_a, tap_u, idle = chord("A"), chord("U"), chord("-")
    for i in range(max_frames):
        ram = s.wram()
        mode, sub, hp = int(ram[0x0010]), int(ram[0x0011]), int(ram[0xF36D])
        if mode == 0x12 or hp <= 0:
            raise RuntimeError(f"{reason}: Link died during Kiki dialogue")
        if mode == 0x0E:
            saw_text, clear_streak = True, 0
            s.step((tap_u if i % 4 == 0 else idle) if int(ram[0x1CE8]) != 0 else (tap_a if i % 4 == 0 else idle), reason=reason)
        elif saw_text and _u16(ram, 0xF360) <= target_rup and mode == 0x09 and sub == 0:
            clear_streak += 1
            if clear_streak >= clear_frames:
                return
            s.step(idle, reason=f"{reason}_settle")
        else:
            clear_streak = 0
            s.step(idle, reason=f"{reason}_wait")
    raise TimeoutError(f"{reason}: Kiki payment ({expected_cost}r) failed (rup {rup0}->{_u16(s.wram(), 0xF360)})")


def play_dw_01_5b_to_65(session: Any, *, jobs: int = DEFAULT_JOBS) -> dict[str, Any]:
    """Leg 1: Pyramid East stairs descent ``OW 0x5B -> OW 0x65`` (0 damage)."""
    del jobs
    s, env = _compat(session), session.env
    hp0, start_f = int(_features(env)["hp"]), s.frame_count
    _ow_walk(s, _PYRAMID_5B_WPS, stop_fn=lambda f: f["screen"] == 0x65 and f["mode"] == 0x09 and f["sub"] == 0, reason="dw_01_5b_to_65")
    return _leg_entry("dw_01_5b_to_65", "ow_walk", s.frame_count - start_f, read_ram_summary(env.get_ram()), hp0)


def play_dw_02_65_to_6d(session: Any, *, jobs: int = DEFAULT_JOBS) -> dict[str, Any]:
    """Leg 2: Align to ``(2576, 2216)`` on ``OW 0x65`` and cross ``OW 0x65 -> OW 0x6D``."""
    s, env = _compat(session), session.env
    hp0, start_f = int(_features(env)["hp"]), s.frame_count
    _ow_walk(s, ((2576, 2216),), max_frames=200, tol=3, reason="dw_02_align")
    res = solve_tas_slice(s, SLICE_DIR / "140_ow_dw_s65.json", jobs=_cap_jobs(jobs), allow_damage=False)
    return _leg_entry("dw_02_65_to_6d", res.strategy, s.frame_count - start_f, res.summary, hp0)


def play_dw_03_6d_to_6e(session: Any, *, jobs: int = DEFAULT_JOBS) -> dict[str, Any]:
    """Leg 3: ``OW 0x6D -> OW 0x6E`` via ``141_ow_dw_s6d.json``."""
    res = solve_tas_slice(_compat(session), SLICE_DIR / "141_ow_dw_s6d.json", jobs=_cap_jobs(jobs), allow_damage=False)
    return _leg_entry("dw_03_6d_to_6e", res.strategy, res.frames, res.summary, res.hp_start)


def play_dw_04_6e_to_5e(session: Any, *, jobs: int = DEFAULT_JOBS) -> dict[str, Any]:
    """Leg 4: ``OW 0x6E -> OW 0x5E`` via ``142_ow_dw_s6e.json``."""
    res = solve_tas_slice(_compat(session), SLICE_DIR / "142_ow_dw_s6e.json", jobs=_cap_jobs(jobs), allow_damage=False)
    return _leg_entry("dw_04_6e_to_5e", res.strategy, res.frames, res.summary, res.hp_start)


def play_dw_05_5e_kiki_to_pod(session: Any, *, jobs: int = DEFAULT_JOBS) -> dict[str, Any]:
    """Leg 5: ``OW 0x5E`` -> Kiki (10r) -> 0-dmg escort -> Kiki (100r) -> PoD ``IN 0x004A``."""
    s, env, w = _compat(session), session.env, _cap_jobs(jobs)
    hp0, start_f = int(_features(env)["hp"]), s.frame_count
    b143 = load_slice_bundle(SLICE_DIR / "143_ow_dw_s5e.json")

    # Stage A: South entry (3184, 2528) -> meet Kiki at (3448, 1760) until mode == 0x0E.
    pre_blob, pre_acts, hit_kiki = s.save_state(), [], False
    for r in b143.rows[:980]:
        ram = env.data.memory.blocks[0x7E0000]
        if int(ram[0x0010]) == 0x12 or int(ram[0xF36D]) <= 0:
            break
        if int(ram[0x0010]) == 0x0E:
            hit_kiki = True
            break
        act = np.asarray(r["pad"], dtype=np.int8)
        env.step(act)
        pre_acts.append(act)
    s.load_state(pre_blob)
    if hit_kiki:
        s.step_actions(np.stack(pre_acts, axis=0), reason="dw_05a_tas_to_kiki")
    else:
        guide_a = tuple((int(r["x"]), int(r["y"])) for r in b143.rows[:965:35]) + ((3448, 1760),)
        play_beam(
            s,
            BeamSpec(
                indoors=False, screen=0x5E, guide=guide_a,
                chords=(*WALK_CHORDS, "A", "B", "U+B", "D+B", "L+B", "R+B"),
                goal="item", goal_words=((0x0010, 0, 0x0E),),
                chunk=8, width=64, per_cell=6, max_frames=1400,
                hp_weight=10.0, jobs=w, smooth=False, settle_transition=False,
            ),
            label="dw_05a_beam_to_kiki",
        )

    # Stage B-D: Pay Kiki 10r -> 0-damage hedge maze escort -> pay Kiki 100r.
    _advance_kiki_yes_dialogue(s, expected_cost=10, clear_frames=1, max_frames=700, reason="dw_05b_kiki_10r")
    _ow_walk(s, _KIKI_ESCORT_WPS, stop_fn=lambda f: f["mode"] == 0x0E, max_frames=1000, tol=3, reason="dw_05c_escort_kiki")
    _advance_kiki_yes_dialogue(s, expected_cost=100, clear_frames=8, max_frames=700, reason="dw_05d_kiki_100r")

    # Stage E: Wait for roof cutscene ($02E4 == 0), walk UP into Palace of Darkness 0x004A.
    up, idle = chord("U"), chord("-")
    for k in range(1200):
        ram = s.wram()
        mode, sub, hp = int(ram[0x0010]), int(ram[0x0011]), int(ram[0xF36D])
        if mode == 0x12 or hp <= 0:
            raise RuntimeError("dw_05e: Link died entering Palace of Darkness")
        if bool(ram[0x001B]) and _u16(ram, 0x00A0) == 0x004A and mode == 0x07 and sub == 0:
            return _leg_entry("dw_05_5e_kiki_to_pod", "kiki_clean_escort", s.frame_count - start_f, read_ram_summary(env.get_ram()), hp0)
        if mode == 0x0E:
            s.step(chord("A") if k % 4 == 0 else idle, reason="dw_05e_txt")
        elif (not bool(ram[0x001B])) and mode == 0x09 and sub == 0 and int(ram[0x02E4]) == 0:
            lx = _u16(ram, 0x0022)
            s.step(chord("U+R") if lx < 3918 else (chord("U+L") if lx > 3922 else up), reason="dw_05e_enter")
        else:
            s.step(idle, reason="dw_05e_cutscene")
    raise TimeoutError(f"dw_05e: failed to enter Palace of Darkness 0x004A ({read_ram_summary(env.get_ram())})")


PYRAMID_TO_POD_LEGS: tuple[tuple[str, Callable[..., Any]], ...] = (
    ("dw_01_5b_to_65", play_dw_01_5b_to_65),
    ("dw_02_65_to_6d", play_dw_02_65_to_6d),
    ("dw_03_6d_to_6e", play_dw_03_6d_to_6e),
    ("dw_04_6e_to_5e", play_dw_04_6e_to_5e),
    ("dw_05_5e_kiki_to_pod", play_dw_05_5e_kiki_to_pod),
)


def play_pyramid_to_pod(session: Any, *, jobs: int = DEFAULT_JOBS) -> None:
    """Run complete C6 overworld route: DW Pyramid (OW 0x5B) -> Kiki -> PoD Lobby (0x004A)."""
    s, w = _compat(session), _cap_jobs(jobs)
    for _name, fn in PYRAMID_TO_POD_LEGS:
        fn(s, jobs=w)


def verify_pyramid_to_pod_replay(
    actions: np.ndarray,
    *,
    start_state: Path = START_STATE,
    save_final_state: Path | None = None,
) -> dict[str, Any]:
    """Replay complete tape from untouched ``dark_world_pyramid.state`` under ``guard_clean_replay``."""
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
        "indoors": bool(summary["indoors"]) is True,
        "dark_world": bool(summary["dark_world"]) is True,
        "room_0x004A": int(summary["room_id"]) == 0x004A,
        "has_control": bool(summary["has_control"]) is True,
        "hp_ge_32": int(summary["hp"]) >= 32,
        "sword_eq_2": int(summary["sword"]) == 2,
        "progress_eq_3": int(summary["progress"]) == 3,
    }
    return {
        "ok": all(checks.values()), "checks": checks, "frames": int(len(actions)),
        "min_hp": int(min_hp), "deaths": deaths, "counters": counters, "final": summary,
    }


def _record_all(*, start_state: Path, out_dir: Path, jobs: int, resume: bool = False) -> tuple[np.ndarray, list[dict[str, Any]]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    env = make_alttp_env("NONE")
    env.reset()
    all_chunks, stats, cur_state_path = [], [], start_state
    try:
        for idx, (name, fn) in enumerate(PYRAMID_TO_POD_LEGS, start=1):
            npz_path, st_path = out_dir / f"{name}.npz", out_dir / f"{name}.state"
            if resume and npz_path.exists() and st_path.exists():
                acts = np.asarray(np.load(npz_path)["actions"], dtype=np.int8)
                all_chunks.append(acts)
                cur_state_path = st_path
                env.em.set_state(load_state_file(st_path))
                sm = read_ram_summary(env.get_ram())
                stats.append(_leg_entry(name, "cached", len(acts), sm, int(sm["hp"])))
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
            stats.append(meta if isinstance(meta, dict) else _leg_entry(name, "skill", len(acts), sm, int(sm["hp"])))
            print(f"OK {idx}/{len(PYRAMID_TO_POD_LEGS)} {name}: {len(acts)}f ({dt:.1f}s) hp={sm['hp']} ind={sm['indoors']} scr=0x{sm['screen_id']:02X} rm=0x{sm['room_id']:04X} xy=({sm['x']},{sm['y']}) rup={sm['rupees']}", flush=True)
    finally:
        env.close()
    return (np.concatenate(all_chunks, axis=0) if all_chunks else np.zeros((0, 12), dtype=np.int8)), stats


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Record & verify C6 Dark World Pyramid -> Kiki -> PoD 0x004A.")
    ap.add_argument("--start-state", type=Path, default=START_STATE)
    ap.add_argument("--out", type=Path, default=RECORDING_DIR)
    ap.add_argument("--jobs", type=int, default=DEFAULT_JOBS)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args(argv)

    full_npz, pod_state, summary_json = args.out / "pyramid_to_pod_full.npz", args.out / "pod_entry_0x4a.state", args.out / "summary.json"
    if args.verify_only:
        full_actions, stats = np.asarray(np.load(full_npz)["actions"], dtype=np.int8), []
    else:
        full_actions, stats = _record_all(start_state=args.start_state, out_dir=args.out, jobs=_cap_jobs(args.jobs), resume=args.resume)
        np.savez_compressed(full_npz, actions=full_actions)

    report = verify_pyramid_to_pod_replay(full_actions, start_state=args.start_state, save_final_state=pod_state)
    summary_json.write_text(
        json.dumps({"start_state": str(args.start_state), "tape": str(full_npz), "final_state": str(pod_state), "legs": stats, "replay": report}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"VERIFY ok={report['ok']} frames={report['frames']} min_hp={report['min_hp']} checks={report['checks']}", flush=True)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
