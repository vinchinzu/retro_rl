"""C10 Clean Bridge: Skull Woods Exit (OW 0x40) -> Ice Palace Lobby (IN 0x000E).

Chains continuously from any natural Skull Woods exit at ``OW 0x40 (152, 203)``
(defaults to ``snes/alttp/recordings/skull_woods_c9_dev/skull_woods_done_ow40.state``;
parameterized via ``--start-state`` / ``--out`` for real power-on chaining):
1. ``s2i_01_40_mirror_to_2c``: Magic Mirror on ``OW 0x40`` -> ``LW 0x00 -> 0x10 -> 0x18 ->
   0x29 -> 0x2A -> 0x32 -> 0x33 -> 0x2B -> 0x2C`` + Link's House heal (``80/80`` HP)
2. ``s2i_02_2c_to_35_island``: ``OW 0x2C -> 0x2D -> 0x35`` -> swim Lake Hylia to middle island
3. ``s2i_03_35_portal_to_000e``: lift Titan's Mitt rock on Lake Hylia island -> DW Portal ->
   ``DW 0x75`` -> enter Ice Palace Lobby (``IN 0x000E``).

Zero RAM writes; zero state loads in replay; zero deaths; 100% NMG glitchless.
Accepts both ``ControllerSession`` and ``_LegSession``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from alttp.paths import GAME_DIR
from alttp.routes.dark_world_ow.pod_to_swamp import (
    DEFAULT_JOBS,
    _cap_jobs,
    _compat,
    _exit_indoor_south,
    _heal_at_links_house,
    _leg_entry,
    _ow_cross,
    _ow_wps,
    _pick_best_hp,
    _save_and_quit,
    _step_n,
    _u16,
    _use_mirror_to_lw,
    _walk_indoor,
    load_state_file,
    save_state_file,
)
from alttp.routes.runtime import ControllerSession, make_alttp_env
from alttp.routes.skills.beam import chord
from alttp.splice.assemble import guard_clean_replay, read_ram_summary

RECORDING_DIR = GAME_DIR / "recordings" / "c10_skull_to_ice_dev"
START_STATE = GAME_DIR / "recordings" / "skull_woods_c9_dev" / "skull_woods_done_ow40.state"

_00_TO_2C_HOPS: tuple[tuple[int, tuple[int, int], str], ...] = (
    (0x10, (88, 996), "D"),
    (0x18, (144, 1508), "D"),
    (0x29, (904, 2532), "D"),
    (0x2A, (996, 2967), "R"),
    (0x32, (1123, 3044), "D"),
    (0x33, (1508, 3257), "R"),
    (0x2B, (1711, 3076), "U"),
    (0x2C, (2020, 2937), "R"),
)

_LAKE_HYLIA_TO_ISLAND_WPS: tuple[tuple[int, int], ...] = (
    (2864, 3180),
    (2880, 3200),
    (2904, 3200),
    (2904, 3240),
    (2923, 3268),
    (2989, 3301),
    (3043, 3356),
    (3096, 3423),
    (3096, 3535),
    (3132, 3637),
    (3172, 3650),
    (3220, 3650),
    (3248, 3623),
    (3256, 3590),
    (3251, 3568),
)


def play_s2i_01_40_mirror_to_2c(session: Any, *, jobs: int = DEFAULT_JOBS) -> dict[str, Any]:
    """Leg 1: Magic Mirror ``OW 0x40 -> LW 0x00`` -> Save & Quit Link's House (grab 3 heart pots -> ``OW 0x2C``)."""
    del jobs
    s = _compat(session)
    hp0, f0 = int(s.wram()[0xF36D]), s.frame_count
    _use_mirror_to_lw(s, want_screen=0x00, reason="s2i_01_mirror_00")
    _save_and_quit(s, choice=0, exit_door=False, reason="s2i_01_sq_lh")
    # Grab the 3 heart pots (+24 HP -> ~80/88 HP) inside Link's House before exiting south to OW 0x2C.
    _walk_indoor(s, 2344, 8588, tol=1, reason="s2i_01_pots_pos")
    for k in range(210):
        ram = s.wram()
        if int(ram[0x10]) == 7 and int(ram[0x11]) == 0 and _u16(ram, 0x20) <= 8526:
            break
        lx = _u16(ram, 0x22)
        mv = "U+R" if lx < 2343 else ("U+L" if lx > 2345 else "U")
        s.step(chord(f"{mv}+A") if (k % 22 in (6, 7)) else chord(mv), reason="s2i_01_pots")
    _step_n(s, "U", 16, "s2i_01_grab3")
    for xy in ((2344, 8588), (2424, 8588), (2424, 8656)):
        _walk_indoor(s, xy[0], xy[1], tol=2, reason="s2i_01_out")
    _exit_indoor_south(s, door_x=2424, want_screen=0x2C, min_y=2808, reason="s2i_01_exit")
    return _leg_entry("s2i_01_40_mirror_to_2c", "mirror_sq_lh_pots", s.frame_count - f0, read_ram_summary(s.env.get_ram()), s.wram(), hp0)


def play_s2i_02_2c_to_35_island(session: Any, *, jobs: int = DEFAULT_JOBS) -> dict[str, Any]:
    """Leg 2: ``OW 0x2C -> 0x2D -> 0x35`` -> swim Lake Hylia to middle island ``(3251, 3568)``."""
    del jobs
    s = _compat(session)
    hp0, f0 = int(s.wram()[0xF36D]), s.frame_count
    _ow_cross(s, 0x2D, (2535, 2911), "R", reason="s2i_02_to_2d")
    _ow_cross(s, 0x35, (2864, 3040), "D", reason="s2i_02_to_35")

    def _swim_island(sess: Any, wait_f: int) -> None:
        if wait_f > 0:
            _step_n(sess, "-", wait_f, "s2i_02_swim_w")
        _ow_wps(
            sess,
            _LAKE_HYLIA_TO_ISLAND_WPS,
            swim_boost=True,
            tol=8,
            max_frames=2600,
            reason="s2i_02_swim_island",
        )

    _pick_best_hp(s, _swim_island, (0, 20, 45), int(s.wram()[0xF36D]), "s2i_02_swim_island")
    return _leg_entry("s2i_02_2c_to_35_island", "lake_hylia_swim", s.frame_count - f0, read_ram_summary(s.env.get_ram()), s.wram(), hp0)


def play_s2i_03_35_portal_to_000e(session: Any, *, jobs: int = DEFAULT_JOBS) -> dict[str, Any]:
    """Leg 3: Lift Titan's Mitt rock on Lake Hylia island -> DW Portal ``0x75`` -> Ice Palace ``IN 0x000E``."""
    del jobs
    s = _compat(session)
    hp0, f0 = int(s.wram()[0xF36D]), s.frame_count

    # Step up off the island stairs (y=3576 -> y<=3564), center on the heavy rock (x=3250), then lift & warp!
    for _ in range(30):
        if _u16(s.wram(), 0x20) <= 3564:
            break
        s.step(chord("U"), reason="s2i_03_off_stairs")
    for _ in range(30):
        lx = _u16(s.wram(), 0x22)
        if abs(lx - 3250) <= 1:
            break
        s.step(chord("L" if lx > 3250 else "R"), reason="s2i_03_align_rock")
    for _ in range(20):
        if _u16(s.wram(), 0x20) <= 3561:
            break
        s.step(chord("U"), reason="s2i_03_touch_rock")

    on_75 = lambda r: bool(r[0xF3CA]) and int(r[0x8A]) == 0x75 and int(r[0x10]) == 9 and int(r[0x11]) == 0
    for _attempt in range(3):
        if on_75(s.wram()):
            break
        _step_n(s, "U", 4, "s2i_03_face_rock")
        _step_n(s, "A", 4, "s2i_03_grab_rock")
        _step_n(s, "-", 30, "s2i_03_lift_rock")
        _step_n(s, "A", 4, "s2i_03_throw_rock")
        _step_n(s, "-", 8, "s2i_03_throw_settle")
        for _ in range(360):
            ram = s.wram()
            if int(ram[0x10]) == 0x12 or int(ram[0xF36D]) <= 0:
                raise RuntimeError("s2i_03: Link died entering Lake Hylia DW Portal")
            if on_75(ram):
                break
            if not bool(ram[0xF3CA]) and int(ram[0x10]) == 9 and int(ram[0x11]) == 0:
                lx = _u16(ram, 0x22)
                s.step(chord("U+R" if lx < 3249 else ("U+L" if lx > 3251 else "U")), reason="s2i_03_portal_walk")
            else:
                s.step(chord("-"), reason="s2i_03_portal_wait")
    if not on_75(s.wram()):
        raise RuntimeError(f"s2i_03: failed reaching DW 0x75 ({read_ram_summary(s.env.get_ram())})")

    # Walk north into Ice Palace Lobby (IN 0x000E) at (3256, 3522).
    arrived = lambda r: bool(r[0x1B]) and bool(r[0xF3CA]) and _u16(r, 0xA0) == 0x000E and int(r[0x10]) == 7 and int(r[0x11]) == 0
    for _ in range(280):
        ram = s.wram()
        if int(ram[0x10]) == 0x12 or int(ram[0xF36D]) <= 0:
            raise RuntimeError("s2i_03: Link died entering Ice Palace")
        if arrived(ram):
            return _leg_entry("s2i_03_35_portal_to_000e", "portal_to_ice_000e", s.frame_count - f0, read_ram_summary(s.env.get_ram()), s.wram(), hp0)
        if not bool(ram[0x1B]) and int(ram[0x10]) == 9 and int(ram[0x11]) == 0:
            lx = _u16(ram, 0x22)
            s.step(chord("U+R" if lx < 3254 else ("U+L" if lx > 3258 else "U")), reason="s2i_03_enter_000e")
        else:
            s.step(chord("-"), reason="s2i_03_enter_wait")
    raise TimeoutError(f"s2i_03: failed entering Ice Palace 0x000E ({read_ram_summary(s.env.get_ram())})")


SKULL_TO_ICE_LEGS: tuple[tuple[str, Callable[..., Any]], ...] = (
    ("s2i_01_40_mirror_to_2c", play_s2i_01_40_mirror_to_2c),
    ("s2i_02_2c_to_35_island", play_s2i_02_2c_to_35_island),
    ("s2i_03_35_portal_to_000e", play_s2i_03_35_portal_to_000e),
)


def play_skull_to_ice(session: Any, *, jobs: int = DEFAULT_JOBS) -> None:
    """Run complete C10 overworld bridge: Skull Woods Exit (OW 0x40) -> Ice Palace Lobby (IN 0x000E)."""
    s, w = _compat(session), _cap_jobs(jobs)
    for _name, fn in SKULL_TO_ICE_LEGS:
        fn(s, jobs=w)


def verify_skull_to_ice_replay(
    actions: np.ndarray, *, start_state: Path = START_STATE, save_final_state: Path | None = None,
) -> dict[str, Any]:
    """Replay complete tape from untouched ``start_state`` under ``guard_clean_replay``."""
    env = make_alttp_env("NONE")
    env.reset()
    env.em.set_state(load_state_file(start_state))
    counters, deaths, min_hp = {"state_loads": 0, "ram_writes": 0}, 0, 255
    restore = guard_clean_replay(env, counters)
    try:
        for row in np.asarray(actions, dtype=np.int8):
            env.step(row)
            ram = env.data.memory.blocks[0x7E0000]
            mode, hp = int(ram[0x0010]), int(ram[0xF36D])
            if mode in (0x07, 0x09):
                min_hp = min(min_hp, hp)
            if mode == 0x12 or (mode in (0x07, 0x09) and hp <= 0):
                deaths += 1
        wram, summary = env.data.memory.blocks[0x7E0000], read_ram_summary(env.get_ram())
        summary.update({
            "dark_world": bool(wram[0xF3CA]),
            "fire_rod": int(wram[0xF345]),
            "ice_rod": int(wram[0xF346]),
            "hookshot": int(wram[0xF342]),
            "hammer": int(wram[0xF34B]),
            "bombs": int(wram[0xF343]),
            "magic": int(wram[0xF36E]),
            "gloves": int(wram[0xF354]),
            "flippers": int(wram[0xF356]),
            "crystals": int(wram[0xF37A]),
            "y_item": int(wram[0x0202]),
        })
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
        "room_0x000E": int(summary["room_id"]) == 0x000E,
        "has_control": bool(summary["has_control"]) is True,
        "bombs_ge_6": int(summary["bombs"]) >= 6,
        "magic_ge_32": int(summary["magic"]) >= 32,
        "hp_ge_72": int(summary["hp"]) >= 72,
        "fire_rod_ge_1": int(summary["fire_rod"]) >= 1,
        "hookshot_ge_1": int(summary["hookshot"]) >= 1,
        "hammer_ge_1": int(summary["hammer"]) >= 1,
    }
    return {
        "ok": all(checks.values()),
        "checks": checks,
        "frames": int(len(actions)),
        "min_hp": int(min_hp),
        "deaths": deaths,
        "counters": counters,
        "final": summary,
    }


def chain_verify_ice_palace(ice_entry_state: Path, out_dir: Path, *, jobs: int = DEFAULT_JOBS) -> dict[str, Any]:
    """Run ``play_ice_palace`` from ``ice_entry_state`` and verify clean replay to ``OW 0x75``."""
    from alttp.routes.ice_palace.legs import ICE_SPECS, _run_spec, verify_ice_palace_replay

    out_dir.mkdir(parents=True, exist_ok=True)
    env = make_alttp_env("NONE")
    env.reset()
    env.em.set_state(load_state_file(ice_entry_state))
    session, w, t0 = ControllerSession(env), _cap_jobs(jobs), time.time()
    try:
        for idx, spec in enumerate(ICE_SPECS, start=1):
            before, hp0 = session.frame_count, int(session.wram()[0xF36D])
            strat, _ = _run_spec(session, spec, jobs=w)
            print(
                f"  [ice {idx:02d}/{len(ICE_SPECS)}] {spec.name}: {strat} "
                f"{session.frame_count - before}f hp={hp0}->{int(session.wram()[0xF36D])}",
                flush=True,
            )
        acts = session.recorded_actions()
    finally:
        env.close()
    done_state = out_dir / "ice_natural_done_ow75.state"
    np.savez_compressed(out_dir / "ice_chain_full.npz", actions=acts)
    res = verify_ice_palace_replay(acts, start_state=ice_entry_state, save_final_state=done_state)
    res.update({"elapsed_s": round(time.time() - t0, 1), "entry_state": str(ice_entry_state), "final_state": str(done_state)})
    (out_dir / "ice_chain_summary.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"ICE_CHAIN ok={res['ok']} frames={res['frames']} min_hp={res['min_hp']} checks={res['checks']}", flush=True)
    return res


def _record_all(
    *, start_state: Path, out_dir: Path, jobs: int, resume: bool = False, start: int = 1, end: int = len(SKULL_TO_ICE_LEGS),
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    env = make_alttp_env("NONE")
    env.reset()
    all_chunks, stats, cur_state_path = [], [], start_state
    try:
        for idx, (name, fn) in enumerate(SKULL_TO_ICE_LEGS, start=1):
            npz_path, st_path = out_dir / f"{name}.npz", out_dir / f"{name}.state"
            if (idx < start or (resume and idx <= end)) and npz_path.exists() and st_path.exists():
                acts = np.asarray(np.load(npz_path)["actions"], dtype=np.int8)
                all_chunks.append(acts)
                cur_state_path = st_path
                env.em.set_state(load_state_file(st_path))
                sm, wr = read_ram_summary(env.get_ram()), env.data.memory.blocks[0x7E0000]
                stats.append(_leg_entry(name, "cached", len(acts), sm, wr, int(sm["hp"])))
                continue
            if idx > end:
                break
            env.em.set_state(load_state_file(cur_state_path))
            session, t0 = ControllerSession(env), time.time()
            meta = fn(session, jobs=_cap_jobs(jobs))
            dt, acts = time.time() - t0, session.recorded_actions()
            np.savez_compressed(npz_path, actions=acts)
            save_state_file(st_path, bytes(env.em.get_state()))
            cur_state_path = st_path
            all_chunks.append(acts)
            sm, wr = read_ram_summary(env.get_ram()), env.data.memory.blocks[0x7E0000]
            stats.append(meta if isinstance(meta, dict) else _leg_entry(name, "skill", len(acts), sm, wr, int(sm["hp"])))
            loc = f"IN 0x{sm['room_id']:04X}" if sm["indoors"] else f"OW 0x{sm['screen_id']:02X}"
            print(
                f"OK {idx}/{len(SKULL_TO_ICE_LEGS)} {name}: {len(acts)}f ({dt:.1f}s) "
                f"hp={sm['hp']}/{sm['max_hp']} {loc} xy=({sm['x']},{sm['y']}) b={wr[0xF343]} mag={wr[0xF36E]}",
                flush=True,
            )
    finally:
        env.close()
    return (np.concatenate(all_chunks, axis=0) if all_chunks else np.zeros((0, 12), dtype=np.int8)), stats


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Record & verify C10 Skull Woods Exit (OW 0x40) -> Ice Palace Lobby (IN 0x000E).")
    ap.add_argument("--start-state", type=Path, default=START_STATE)
    ap.add_argument("--out", "--out-dir", dest="out", type=Path, default=RECORDING_DIR)
    ap.add_argument("--jobs", type=int, default=DEFAULT_JOBS)
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--end", type=int, default=len(SKULL_TO_ICE_LEGS))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--chain-ice", action="store_true", help="Chain-verify Ice Palace from ice_entry_0x0e.state")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    full_npz = args.out / "skull_to_ice_full.npz"
    entry_state = args.out / "ice_entry_0x0e.state"
    summary_json = args.out / "summary.json"
    if args.chain_ice and args.verify_only:
        return 0 if chain_verify_ice_palace(entry_state, args.out, jobs=_cap_jobs(args.jobs))["ok"] else 1
    if args.verify_only:
        full_actions, stats = np.asarray(np.load(full_npz)["actions"], dtype=np.int8), []
    else:
        full_actions, stats = _record_all(
            start_state=args.start_state,
            out_dir=args.out,
            jobs=_cap_jobs(args.jobs),
            resume=args.resume,
            start=args.start,
            end=args.end,
        )
        if args.end < len(SKULL_TO_ICE_LEGS):
            return 0
        np.savez_compressed(full_npz, actions=full_actions)
    report = verify_skull_to_ice_replay(full_actions, start_state=args.start_state, save_final_state=entry_state)
    summary_json.write_text(
        json.dumps({"start_state": str(args.start_state), "tape": str(full_npz), "final_state": str(entry_state), "legs": stats, "replay": report}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"VERIFY ok={report['ok']} frames={report['frames']} min_hp={report['min_hp']} checks={report['checks']}", flush=True)
    if not report["ok"]:
        return 1
    return 0 if (not args.chain_ice or chain_verify_ice_palace(entry_state, args.out, jobs=_cap_jobs(args.jobs))["ok"]) else 1


__all__ = [
    "DEFAULT_JOBS",
    "RECORDING_DIR",
    "SKULL_TO_ICE_LEGS",
    "START_STATE",
    "chain_verify_ice_palace",
    "play_skull_to_ice",
    "verify_skull_to_ice_replay",
]

if __name__ == "__main__":
    raise SystemExit(main())
