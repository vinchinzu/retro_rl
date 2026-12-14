"""C8 Clean Bridge: Swamp Palace Exit (OW 0x7B) -> Thieves' Town Lobby (IN 0x00DB).

Chains continuously from any natural Swamp Palace exit at ``OW 0x7B (1912, 3819)``
(defaults to the natural ``v7 -> pod_to_swamp -> play_swamp_palace`` exit state;
parameterized via ``--start-state``):
1. ``s2t_01_7b_to_58``: Magic Mirror on ``OW 0x7B`` -> ``OW 0x3B -> 0x33 -> 0x32 ->
   0x2A -> 0x29 -> 0x18 -> 0x10 -> 0x00 -> 0x10e`` -> NW Portal (``0x50 -> 0x58``)
2. ``s2t_02_58_gargoyle_to_00db``: walk to Gargoyle statue ``(517, 1992)``, pull fork
   (``D+A``), wait for statue slide cutscene, enter Thieves' Town Lobby (``IN 0x00DB``).

Zero RAM writes; zero state loads in replay. Accepts ``ControllerSession`` and ``_LegSession``.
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
    ITEM_HAMMER,
    _cap_jobs,
    _compat,
    _direct_tas,
    _equip_item,
    _leg_entry,
    _lift_2x2_rock,
    _ow_bfs_to,
    _ow_cross,
    _ow_wps,
    _pick_best_hp,
    _step_n,
    _u16,
    _use_mirror_to_lw,
    load_state_file,
    save_state_file,
)
from alttp.routes.runtime import ControllerSession, make_alttp_env
from alttp.routes.skills.beam import chord
from alttp.splice.assemble import guard_clean_replay, read_ram_summary

RECORDING_DIR = GAME_DIR / "recordings" / "c8_swamp_to_thieves_dev"
START_STATE = GAME_DIR / "recordings" / "c7_pod_to_swamp_dev" / "swamp_natural_done_ow7b.state"

_73_TO_69_HOPS: tuple[tuple[int, tuple[int, int], str], ...] = (
    (0x72, (1540, 3312), "L"),
    (0x6A, (1075, 3076), "U"),
    (0x69, (1028, 2976), "L"),
)
_29_TO_10E_HOPS: tuple[tuple[int, tuple[int, int], str], ...] = (
    (0x18, (904, 2564), "U"),
    (0x10, (144, 1540), "U"),
    (0x00, (88, 1028), "U"),
    (0x10, (376, 996), "D"),
)


def play_s2t_01_7b_to_58(session: Any, *, jobs: int = DEFAULT_JOBS) -> dict[str, Any]:
    """Leg 1: ``OW 0x7B -> 0x73`` (lift rock) ``-> 0x69`` -> Mirror ``0x29 -> 0x18 -> 0x10`` -> NW Portal -> ``0x58``."""
    del jobs
    s = _compat(session)
    hp0, f0 = int(s.wram()[0xF36D]), s.frame_count

    def _7b_to_73(sess: Any, w: int) -> None:
        if w > 0: _step_n(sess, "-", w, "s2t_01_7bw")
        _ow_cross(sess, 0x73, (1712, 3588), "U", reason="s2t_01_7b_to_73")
    _pick_best_hp(s, _7b_to_73, (0, 20, 45, 75), 68, "s2t_01_7b_to_73")
    _ow_bfs_to(s, (1704, 3464), tol=4, max_frames=900, reason="s2t_01_73_approach")
    for _ in range(45):
        ram = s.wram()
        if int(ram[0x10]) == 9 and int(ram[0x11]) == 0 and _u16(ram, 0x20) <= 3440:
            break
        lx = _u16(ram, 0x22)
        s.step(chord("U+R" if lx < 1702 else ("U+L" if lx > 1706 else "U")), reason="s2t_01_73_touch")
    _step_n(s, "U", 4, "s2t_01_73_face")
    _lift_2x2_rock(s, "U", "s2t_01_73_rock")
    for _ in range(55):
        if _u16(s.wram(), 0x20) <= 3376:
            break
        s.step(chord("U"), reason="s2t_01_73_past")

    for tgt, xy, d in _73_TO_69_HOPS:
        _ow_cross(s, tgt, xy, d, reason=f"s2t_01_to_{tgt:02x}")
    # Mirror from DW 0x69 -> LW 0x29 (1 screen south of Kakariko 0x18!), then NW Portal -> DW 0x50 -> 0x58!
    _use_mirror_to_lw(s, want_screen=0x29, reason="s2t_01_mirror_29")
    for tgt, xy, d in _29_TO_10E_HOPS:
        _ow_cross(s, tgt, xy, d, reason=f"s2t_01_to_{tgt:02x}")
    _equip_item(s, ITEM_HAMMER, reason="s2t_01_equip_hammer")
    if not _direct_tas(s, "306_ow_lw_s10.json", shifts=(0, 1, -1, 2, -2, 4), max_frames=850, reason="s2t_01_306"):
        raise RuntimeError(f"s2t_01: 306_ow_lw_s10 NW portal failed ({read_ram_summary(s.env.get_ram())})")
    if not _direct_tas(s, "307_ow_dw_s50.json", shifts=(0, 1, -1, 2, -2, 4, 15, 30, 45), max_frames=700, reason="s2t_01_307"):
        _step_n(s, "U+L", 12, "s2t_01_50_bush_pos")
        _step_n(s, "B", 4, "s2t_01_50_bush_cut")
        _step_n(s, "-", 14, "s2t_01_50_bush_wait")
        _ow_wps(s, ((352, 1328), (344, 1256)), tol=1, max_frames=400, reason="s2t_01_50_align")
        for k in range(360):
            ram = s.wram()
            if int(ram[0x10]) == 9 and int(ram[0x11]) == 0 and _u16(ram, 0x22) <= 132:
                break
            ly = _u16(ram, 0x20)
            mv = "U+L" if ly > 1258 else ("D+L" if ly < 1254 else "L")
            s.step(chord(f"{mv}+B" if k % 22 == 10 else mv), reason="s2t_01_50_west")
        _ow_cross(s, 0x58, (128, 1508), "D", reason="s2t_01_50_to_58")
    return _leg_entry("s2t_01_7b_to_58", "dw_to_69_mirror_nw_portal_58", s.frame_count - f0, read_ram_summary(s.env.get_ram()), s.wram(), hp0)


def play_s2t_02_58_gargoyle_to_00db(session: Any, *, jobs: int = DEFAULT_JOBS) -> dict[str, Any]:
    """Leg 2: ``OW 0x58`` -> pull Gargoyle fork at ``(517, 1992)`` -> Thieves' Town Lobby (``IN 0x00DB``)."""
    del jobs
    s = _compat(session)
    hp0, f0 = int(s.wram()[0xF36D]), s.frame_count

    # Walk to front of Gargoyle fork at (517, 1996), nudge up into (517, 1992), pull fork (D+A)!
    _ow_bfs_to(s, (517, 2004), tol=4, max_frames=1800, reason="s2t_02_to_gargoyle")
    for _ in range(40):
        ram = s.wram()
        lx, ly = _u16(ram, 0x22), _u16(ram, 0x20)
        if abs(lx - 517) <= 2 and ly <= 1994:
            break
        btn = ("R" if lx < 516 else ("L" if lx > 518 else "")) + ("+U" if ly > 1992 else "")
        s.step(chord(btn.lstrip("+") or "U"), reason="s2t_02_align_fork")

    # Pull fork: face UP, press D+A to pull (triggers statue slide cutscene; sets OW 0x58 bit 0x20).
    for _attempt in range(3):
        if (int(s.wram()[0xF280 + 0x58]) & 0x20) != 0:
            break
        _step_n(s, "U", 6, "s2t_02_face_fork")
        _step_n(s, "D+A", 6, "s2t_02_pull_fork")
        for _ in range(130):
            ram = s.wram()
            if int(ram[0x10]) == 0x12 or int(ram[0xF36D]) <= 0:
                raise RuntimeError("s2t_02: Link died pulling Gargoyle fork")
            if (int(ram[0xF280 + 0x58]) & 0x20) != 0 and int(ram[0x10]) == 9 and int(ram[0x11]) == 0 and int(ram[0x5D]) == 0:
                break
            s.step(chord("-"), reason="s2t_02_fork_cutscene")
    if (int(s.wram()[0xF280 + 0x58]) & 0x20) == 0:
        raise RuntimeError(f"s2t_02: Gargoyle entrance did not open (ow58=0x{s.wram()[0xF280+0x58]:02X} xy=({_u16(s.wram(),0x22)},{_u16(s.wram(),0x20)}))")

    # Walk north into Thieves' Town Lobby (IN 0x00DB) at (504, 1970)!
    arrived = lambda r: bool(r[0x1B]) and _u16(r, 0xA0) == 0x00DB and int(r[0x10]) == 7 and int(r[0x11]) == 0
    for _ in range(260):
        ram = s.wram()
        if int(ram[0x10]) == 0x12 or int(ram[0xF36D]) <= 0:
            raise RuntimeError("s2t_02: Link died entering Thieves' Town")
        if arrived(ram):
            return _leg_entry("s2t_02_58_gargoyle_to_00db", "gargoyle_to_00db", s.frame_count - f0, read_ram_summary(s.env.get_ram()), s.wram(), hp0)
        if not bool(ram[0x1B]) and int(ram[0x10]) == 9 and int(ram[0x11]) == 0:
            lx = _u16(ram, 0x22)
            s.step(chord("U+R" if lx < 502 else ("U+L" if lx > 506 else "U")), reason="s2t_02_enter_00db")
        else:
            s.step(chord("-"), reason="s2t_02_enter_wait")
    raise TimeoutError(f"s2t_02: failed entering Thieves' Town 0x00DB ({read_ram_summary(s.env.get_ram())})")


SWAMP_TO_THIEVES_LEGS: tuple[tuple[str, Callable[..., Any]], ...] = (
    ("s2t_01_7b_to_58", play_s2t_01_7b_to_58),
    ("s2t_02_58_gargoyle_to_00db", play_s2t_02_58_gargoyle_to_00db),
)


def play_swamp_to_thieves(session: Any, *, jobs: int = DEFAULT_JOBS) -> None:
    """Run complete C8 overworld bridge: Swamp Exit (OW 0x7B) -> Thieves' Town Lobby (IN 0x00DB)."""
    s, w = _compat(session), _cap_jobs(jobs)
    for _name, fn in SWAMP_TO_THIEVES_LEGS:
        fn(s, jobs=w)


def verify_swamp_to_thieves_replay(
    actions: np.ndarray, *, start_state: Path = START_STATE, save_final_state: Path | None = None,
) -> dict[str, Any]:
    """Replay complete tape from untouched ``start_state`` under ``guard_clean_replay``."""
    env = make_alttp_env("NONE"); env.reset(); env.em.set_state(load_state_file(start_state))
    counters, deaths, min_hp = {"state_loads": 0, "ram_writes": 0}, 0, 255
    restore = guard_clean_replay(env, counters)
    try:
        for row in np.asarray(actions, dtype=np.int8):
            env.step(row)
            ram = env.data.memory.blocks[0x7E0000]
            hp = int(ram[0xF36D]); min_hp = min(min_hp, hp)
            if int(ram[0x0010]) == 0x12 or hp <= 0:
                deaths += 1
        wram, summary = env.data.memory.blocks[0x7E0000], read_ram_summary(env.get_ram())
        summary.update({
            "dark_world": bool(wram[0xF3CA]), "hammer": int(wram[0xF34B]), "hookshot": int(wram[0xF342]),
            "bombs": int(wram[0xF343]), "flippers": int(wram[0xF356]), "crystals": int(wram[0xF37A]),
            "ow_58": int(wram[0xF280 + 0x58]), "y_item": int(wram[0x0202]),
        })
        if save_final_state is not None:
            save_state_file(save_final_state, bytes(env.em.get_state()))
    finally:
        restore(); env.close()
    checks = {
        "zero_state_loads": counters["state_loads"] == 0, "zero_ram_writes": counters["ram_writes"] == 0,
        "zero_deaths": deaths == 0, "indoors": bool(summary["indoors"]) is True,
        "dark_world": bool(summary["dark_world"]) is True, "room_0x00DB": int(summary["room_id"]) == 0x00DB,
        "has_control": bool(summary["has_control"]) is True, "hammer_ge_1": int(summary["hammer"]) >= 1,
        "bombs_ge_4": int(summary["bombs"]) >= 4, "hp_ge_48": int(summary["hp"]) >= 48,
    }
    return {"ok": all(checks.values()), "checks": checks, "frames": int(len(actions)), "min_hp": int(min_hp), "deaths": deaths, "counters": counters, "final": summary}


def chain_verify_thieves_town(thieves_entry_state: Path, out_dir: Path, *, jobs: int = DEFAULT_JOBS) -> dict[str, Any]:
    """Run ``play_thieves_town`` from ``thieves_entry_state`` and verify clean replay to ``OW 0x58``."""
    from alttp.routes.thieves_town.legs import THIEVES_SPECS, _run_spec, verify_thieves_replay

    out_dir.mkdir(parents=True, exist_ok=True)
    env = make_alttp_env("NONE"); env.reset(); env.em.set_state(load_state_file(thieves_entry_state))
    session, w, t0 = ControllerSession(env), _cap_jobs(jobs), time.time()
    try:
        for idx, spec in enumerate(THIEVES_SPECS, start=1):
            before, hp0 = session.frame_count, int(session.wram()[0xF36D])
            strat, _ = _run_spec(session, spec, jobs=w)
            print(f"  [thieves {idx:02d}/{len(THIEVES_SPECS)}] {spec.name}: {strat} {session.frame_count - before}f hp={hp0}->{int(session.wram()[0xF36D])}", flush=True)
        acts = session.recorded_actions()
    finally:
        env.close()
    done_state = out_dir / "thieves_natural_done_ow58.state"
    np.savez_compressed(out_dir / "thieves_chain_full.npz", actions=acts)
    res = verify_thieves_replay(acts, start_state=thieves_entry_state, save_final_state=done_state)
    res.update({"elapsed_s": round(time.time() - t0, 1), "entry_state": str(thieves_entry_state), "final_state": str(done_state)})
    (out_dir / "thieves_chain_summary.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"THIEVES_CHAIN ok={res['ok']} frames={res['frames']} min_hp={res['min_hp']} checks={res['checks']}", flush=True)
    return res


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Record & verify C8 Swamp Exit (OW 0x7B) -> Thieves' Town Lobby (IN 0x00DB).")
    ap.add_argument("--start-state", type=Path, default=START_STATE)
    ap.add_argument("--out", type=Path, default=RECORDING_DIR)
    ap.add_argument("--jobs", type=int, default=DEFAULT_JOBS)
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--chain-thieves", action="store_true", help="Chain-verify Thieves' Town from thieves_entry_0xdb.state")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    full_npz, entry_state, summary_json = args.out / "swamp_to_thieves_full.npz", args.out / "thieves_entry_0xdb.state", args.out / "summary.json"
    if args.chain_thieves and args.verify_only:
        return 0 if chain_verify_thieves_town(entry_state, args.out, jobs=_cap_jobs(args.jobs))["ok"] else 1
    if args.verify_only:
        full_actions, stats = np.asarray(np.load(full_npz)["actions"], dtype=np.int8), []
    else:
        env = make_alttp_env("NONE"); env.reset(); env.em.set_state(load_state_file(args.start_state))
        session, stats, chunks = ControllerSession(env), [], []
        try:
            for idx, (name, fn) in enumerate(SWAMP_TO_THIEVES_LEGS, start=1):
                before, t0 = session.frame_count, time.time()
                meta = fn(session, jobs=_cap_jobs(args.jobs))
                acts = session.recorded_actions()[before:]
                chunks.append(acts); stats.append(meta)
                np.savez_compressed(args.out / f"{name}.npz", actions=acts)
                save_state_file(args.out / f"{name}.state", bytes(env.em.get_state()))
                print(f"OK {idx}/{len(SWAMP_TO_THIEVES_LEGS)} {name}: {len(acts)}f ({time.time()-t0:.1f}s) hp={meta['hp_end']} {'IN '+meta['room'] if meta['indoors'] else 'OW '+meta['screen']} xy=({meta['x']},{meta['y']})", flush=True)
        finally:
            env.close()
        full_actions = np.concatenate(chunks, axis=0)
        np.savez_compressed(full_npz, actions=full_actions)
    report = verify_swamp_to_thieves_replay(full_actions, start_state=args.start_state, save_final_state=entry_state)
    summary_json.write_text(json.dumps({"start_state": str(args.start_state), "tape": str(full_npz), "final_state": str(entry_state), "legs": stats, "replay": report}, indent=2) + "\n", encoding="utf-8")
    print(f"VERIFY ok={report['ok']} frames={report['frames']} min_hp={report['min_hp']} checks={report['checks']}", flush=True)
    if not report["ok"]:
        return 1
    return 0 if (not args.chain_thieves or chain_verify_thieves_town(entry_state, args.out, jobs=_cap_jobs(args.jobs))["ok"]) else 1


__all__ = [
    "DEFAULT_JOBS", "RECORDING_DIR", "START_STATE", "SWAMP_TO_THIEVES_LEGS",
    "chain_verify_thieves_town", "play_swamp_to_thieves", "verify_swamp_to_thieves_replay",
]

if __name__ == "__main__":
    raise SystemExit(main())
