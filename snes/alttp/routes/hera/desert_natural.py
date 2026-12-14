"""Natural-entry Desert Palace (C3) runner from the power-on audited entry state.

Starts from ``recordings/review/v2_desert_entry_clean/leg_c3_ow_06_desert_tablet_entry_leave.state``,
clears legs ``086..102`` (Power Glove, Big Key, Lanmolas, Pendant of Power),
saves per-leg ``.npz``/``.state`` checkpoints plus ``desert_natural_full.npz``,
``desert_done_ow30.state``, and ``summary.json``, and verifies a clean single-tape
replay with zero state loads, zero RAM writes, and zero deaths.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np

from alttp.dungeon.bosses import lanmolas
from alttp.paths import GAME_DIR
from alttp.ram import read_snapshot
from alttp.routes.light_world.desert_legs import (
    ALL_DESERT_SLICES,
    DESERT_BOSS_SLICE,
    DESERT_SLICE_DIR,
    PENDANT_POWER_MASK,
    _arrow_will_hit,
    _equip_menu_item,
    play_desert_torch_room,
)
from alttp.routes.light_world.tas_runner import (
    MAX_WORKERS,
    SliceResult,
    advance_dialogue,
    save_checkpoint_state,
    solve_tas_slice,
)
from alttp.routes.runtime import ControllerSession, make_alttp_env
from alttp.routes.skills.beam import BeamSpec, WALK_CHORDS, chord, play_beam
from alttp.splice.assemble import guard_clean_replay, read_ram_summary

DEFAULT_START_STATE = (
    GAME_DIR
    / "recordings"
    / "review"
    / "v2_desert_entry_clean"
    / "leg_c3_ow_06_desert_tablet_entry_leave.state"
)
DEFAULT_OUT_DIR = GAME_DIR / "recordings" / "c3_desert_natural"


def _step_safe(env: Any, act: np.ndarray, *, steps: int = 6) -> bool:
    """Planning lookahead: True if holding ``act`` takes no damage for ``steps`` frames."""
    snap0 = bytes(env.em.get_state())
    hp0 = int(env.data.memory.blocks[0x7E0000][0xF36D])
    try:
        for _ in range(steps):
            env.em.set_button_mask(act, 0)
            env.em.step()
            ram = env.data.memory.blocks[0x7E0000]
            if int(ram[0x0010]) == 0x12 or int(ram[0xF36D]) < hp0:
                return False
        return True
    finally:
        env.em.set_state(snap0)


def _sword_will_hit(env: Any, face_dir: str, need_turn: bool, slots: list[int]) -> bool:
    """Planning lookahead: True if swinging Fighter Sword hits a worm safely."""
    snap0 = bytes(env.em.get_state())
    ram0 = env.data.memory.blocks[0x7E0000]
    hp0 = int(ram0[0xF36D])
    whp0 = sum(int(ram0[0x0E50 + sl]) for sl in slots if ram0[0x0DD0 + sl])
    hit = False
    try:
        if need_turn:
            for _ in range(2):
                env.em.set_button_mask(chord(face_dir[0]), 0)
                env.em.step()
        for _ in range(2):
            env.em.set_button_mask(chord("B"), 0)
            env.em.step()
        for _ in range(14):
            env.em.set_button_mask(chord("-"), 0)
            env.em.step()
            ram = env.data.memory.blocks[0x7E0000]
            if int(ram[0x0010]) == 0x12 or int(ram[0xF36D]) < hp0:
                return False
            if sum(int(ram[0x0E50 + sl]) for sl in slots if ram[0x0DD0 + sl]) < whp0:
                hit = True
        return hit
    finally:
        env.em.set_state(snap0)


def _fight_lanmolas_hybrid(session: ControllerSession, *, max_frames: int = 9000) -> bool:
    """Rollout-guarded Bow + Sword controller for Lanmolas (zero-damage priority)."""
    env = session.env
    if int(session.wram()[0xF340]) >= 1 and int(session.wram()[0xF377]) > 0:
        _equip_menu_item(session, 1, "lanmolas_menu")
    max0 = int(session.wram()[0xF36C])
    cd = 0
    for f in range(max_frames):
        ram = session.wram()
        if int(ram[0x0010]) == 0x12 or int(ram[0xF36D]) <= 0:
            return False
        if int(ram[0xF36C]) > max0:
            return True
        snap = read_snapshot(env.get_ram())
        if not snap.has_control or int(snap.knockback):
            session.step(chord("-"), reason="lanmolas_wait")
            continue
        if cd > 0:
            cd -= 1
        link = (int(snap.link_x), int(snap.link_y))
        worms = lanmolas._worms(env)
        rocks = lanmolas._rocks(env)
        heart = lanmolas._nearest(env, lanmolas.HEART, link)
        if not worms and heart is not None:
            face = lanmolas._toward(heart[0] - link[0], heart[1] - link[1])
            btn = lanmolas._move(link, face, rocks, worms)
            session.step(chord("-" if btn in (None, "NONE") else btn[0]), reason="lanmolas_heart")
            continue

        slots = [w["slot"] for w in worms]
        arrows = int(ram[0xF377]) if int(ram[0xF340]) >= 1 else 0
        fired = False
        if cd == 0 and arrows > 0:
            cands = [
                w for w in worms
                if (w["ai"] in (2, 3) and w["z"] <= 36) or (w["ai"] == 1 and w["delay"] <= 22)
            ]
            for w in cands:
                wz = 0 if w["ai"] == 1 else w["z"]
                dx, dy = w["x"] - link[0], (w["y"] - wz) - link[1]
                cand_dir = None
                if abs(dx) <= 22 and 16 <= abs(dy) <= 155:
                    cand_dir = "DOWN" if dy > 0 else "UP"
                elif abs(dy) <= 22 and 16 <= abs(dx) <= 155:
                    cand_dir = "RIGHT" if dx > 0 else "LEFT"
                if cand_dir is not None:
                    need_turn = int(snap.link_direction) != lanmolas._FACE[cand_dir]
                    if _arrow_will_hit(env, cand_dir, need_turn, slots, allow_hit=False):
                        if need_turn:
                            session.step(chord(cand_dir[0]), reason="lanmolas_aim")
                            session.step(chord(cand_dir[0]), reason="lanmolas_aim")
                        session.step(chord("Y"), reason="lanmolas_bow")
                        session.step(chord("Y"), reason="lanmolas_bow")
                        cd = 12
                        fired = True
                        break
        if fired:
            continue

        if cd == 0:
            for w in worms:
                if w["ai"] in (2, 3) and w["z"] <= 16:
                    dx, dy = w["x"] - link[0], w["y"] - link[1]
                    if max(abs(dx), abs(dy)) <= 36:
                        cand_dir = lanmolas._toward(dx, dy)
                        need_turn = int(snap.link_direction) != lanmolas._FACE[cand_dir]
                        if _sword_will_hit(env, cand_dir, need_turn, slots):
                            if need_turn:
                                session.step(chord(cand_dir[0]), reason="lanmolas_saim")
                                session.step(chord(cand_dir[0]), reason="lanmolas_saim")
                            session.step(chord("B"), reason="lanmolas_sword")
                            session.step(chord("B"), reason="lanmolas_sword")
                            cd = 10
                            fired = True
                            break
        if fired:
            continue

        emerged = [w for w in worms if w["ai"] in (2, 3) and w["z"] <= 28]
        rising = [w for w in worms if w["ai"] == 1]
        tgt = (
            min(emerged, key=lambda w: w["hp"] * 100 + abs(w["x"] - link[0]) + abs(w["y"] - link[1]))
            if emerged
            else (min(rising, key=lambda w: abs(w["x"] - link[0]) + abs(w["y"] - link[1])) if rising else None)
        )
        face = lanmolas._recover(link)
        if face is None and tgt is not None:
            wz = 0 if tgt["ai"] == 1 else tgt["z"]
            dx, dy = tgt["x"] - link[0], (tgt["y"] - wz) - link[1]
            dist = max(abs(dx), abs(dy))
            if arrows > 0:
                if dist < 28:
                    face = lanmolas._toward(-dx, -dy)
                elif abs(dx) <= abs(dy):
                    face = ("RIGHT" if dx > 0 else "LEFT") if abs(dx) > 3 else (lanmolas._toward(dx, dy) if dist > 64 else None)
                else:
                    face = ("DOWN" if dy > 0 else "UP") if abs(dy) > 3 else (lanmolas._toward(dx, dy) if dist > 64 else None)
            else:
                if dist < 20:
                    face = lanmolas._toward(-dx, -dy)
                elif dist > 26:
                    face = lanmolas._toward(dx, dy)
        elif face is None:
            face = None if max(abs(1664 - link[0]), abs(1960 - link[1])) <= 6 else lanmolas._toward(1664 - link[0], 1960 - link[1])
        btn = lanmolas._move(link, face, rocks, worms)
        pref = "-" if btn in (None, "NONE") else btn[0]
        near_threat = bool(rocks) or any(
            w["ai"] in (2, 3) and max(abs(w["x"] - link[0]), abs(w["y"] - link[1])) <= 48
            for w in worms
        )
        chosen = pref
        if near_threat and not _step_safe(env, chord(pref), steps=7):
            for alt in ("-", "U", "D", "L", "R", "U+L", "U+R", "D+L", "D+R"):
                if alt != pref and _step_safe(env, chord(alt), steps=7):
                    chosen = alt
                    break
        session.step(chord(chosen), reason="lanmolas_move")
    return False


def play_desert_boss_natural(
    session: ControllerSession,
    *,
    jobs: int = MAX_WORKERS,
) -> SliceResult:
    """Clear room ``0x0033`` (Lanmolas + Heart Container + Pendant of Power -> ``OW 0x30``)."""
    slice_path = DESERT_SLICE_DIR / DESERT_BOSS_SLICE
    hp0 = int(session.wram()[0xF36D])
    before = session.frame_count
    if not _fight_lanmolas_hybrid(session):
        raise RuntimeError(f"lanmolas hybrid fight failed: {session.snapshot()}")

    advance_dialogue(session, max_frames=360, wait_for_text=90, reason="lanmolas_heart_text")
    for _ in range(200):
        if int(session.wram()[0xF374]) & PENDANT_POWER_MASK:
            break
        ram = session.wram()
        lx = int(ram[0x0022]) | (int(ram[0x0023]) << 8)
        ly = int(ram[0x0020]) | (int(ram[0x0021]) << 8)
        dx, dy = 1664 - lx, 1938 - ly
        if abs(dx) > 4:
            session.step(chord("R" if dx > 0 else "L"), reason="desert_pendant_walk")
        elif abs(dy) > 4:
            session.step(chord("D" if dy > 0 else "U"), reason="desert_pendant_walk")
        else:
            session.step(chord("-"), reason="desert_pendant_wait")

    if not (int(session.wram()[0xF374]) & PENDANT_POWER_MASK):
        spec = BeamSpec(
            indoors=True,
            room=0x0033,
            guide=((1664, 1960), (1664, 1938), (1664, 1912)),
            chords=WALK_CHORDS,
            goal="pendant",
            goal_mask=PENDANT_POWER_MASK,
            chunk=4,
            width=96,
            per_cell=8,
            max_frames=480,
            jobs=min(jobs, MAX_WORKERS),
            smooth=False,
            settle_transition=False,
        )
        play_beam(session, spec, label="desert_pendant_pickup")

    idle, tap_a = chord("-"), chord("A")
    for k in range(1200):
        ram = session.wram()
        mode, sub, indoors = int(ram[0x0010]), int(ram[0x0011]), bool(ram[0x001B])
        if mode == 0x12 or int(ram[0xF36D]) <= 0:
            raise RuntimeError("Link died during Desert Palace pendant exit")
        if not indoors and mode == 0x09 and sub == 0 and int(ram[0x008A]) == 0x30:
            break
        act = tap_a if (mode == 0x0E and sub == 2 and k % 4 == 0) else idle
        session.step(act, reason="desert_pendant_exit")

    summary = read_ram_summary(session.env.get_ram())
    if not (int(summary["pendants"]) & PENDANT_POWER_MASK):
        raise RuntimeError(f"Desert Palace boss ended without Pendant of Power: {summary}")
    played = session.recorded_actions()[before:]
    return SliceResult(
        slice_path=str(slice_path),
        leg_index=102,
        strategy="lanmolas_hybrid",
        frames=int(len(played)),
        hp_start=hp0,
        hp_end=int(summary["hp"]),
        room_end=int(summary["room_id"]),
        screen_end=int(summary["screen_id"]),
        indoors_end=bool(summary["indoors"]),
        actions=played,
        summary=summary,
    )


def verify_clean_state_replay(
    start_state: Path,
    actions: np.ndarray,
    *,
    save_end_state: Path | None = None,
) -> dict[str, Any]:
    """Replay ``actions`` continuously from ``start_state`` with zero loads/writes."""
    env = make_alttp_env("DesertPalaceEntry")
    env.reset()
    env.em.set_state(gzip.decompress(start_state.read_bytes()))
    counters = {"state_loads": 0, "ram_writes": 0}
    restore = guard_clean_replay(env, counters)
    deaths = 0
    try:
        arr = np.asarray(actions, dtype=np.int8)
        for row in arr:
            env.step(row)
            wram = env.data.memory.blocks[0x7E0000]
            if int(wram[0x0010]) == 0x12 or int(wram[0xF36D]) <= 0:
                deaths += 1
        summary = read_ram_summary(env.get_ram())
        if save_end_state is not None:
            save_end_state.parent.mkdir(parents=True, exist_ok=True)
            save_end_state.write_bytes(gzip.compress(bytes(env.em.get_state())))
    finally:
        restore()
        env.close()

    contract_ok = (
        counters["state_loads"] == 0
        and counters["ram_writes"] == 0
        and deaths == 0
        and (not bool(summary["indoors"]))
        and int(summary["screen_id"]) == 0x30
        and bool(summary["has_control"])
        and int(summary["gloves"]) >= 1
        and (int(summary["pendants"]) & 0x06) == 0x06
        and int(summary["max_hp"]) >= 48
        and int(summary["hp"]) > 0
    )
    return {
        "ok": contract_ok,
        "frames": int(len(actions)),
        "state_loads": counters["state_loads"],
        "ram_writes": counters["ram_writes"],
        "deaths": deaths,
        "summary": summary,
    }


def _collect_existing_tapes(out_dir: Path, end_leg: int) -> tuple[list[np.ndarray], list[str]]:
    tapes: list[np.ndarray] = []
    missing: list[str] = []
    for name in ALL_DESERT_SLICES:
        leg_num = int(name.split("_", 1)[0])
        if leg_num > end_leg:
            continue
        npz_path = out_dir / f"{Path(name).stem}.npz"
        if not npz_path.exists():
            missing.append(name)
            continue
        with np.load(npz_path) as data:
            tapes.append(np.asarray(data["actions"], dtype=np.int8))
    return tapes, missing


def run_desert_natural(
    *,
    start_state: Path = DEFAULT_START_STATE,
    resume_state: Path | None = None,
    out_dir: Path = DEFAULT_OUT_DIR,
    jobs: int = MAX_WORKERS,
    start_leg: int = 86,
    end_leg: int = 102,
) -> dict[str, Any]:
    """Run Desert Palace legs ``start_leg..end_leg`` from the natural entry state."""
    out_dir.mkdir(parents=True, exist_ok=True)
    workers = max(1, min(int(jobs), MAX_WORKERS))
    load_path = resume_state if resume_state is not None else start_state
    if not load_path.exists():
        raise FileNotFoundError(f"Starting state not found: {load_path}")

    env = make_alttp_env("DesertPalaceEntry")
    env.reset()
    session = ControllerSession(env)
    session.load_state(gzip.decompress(load_path.read_bytes()))

    summary_path = out_dir / "summary.json"
    existing_legs: dict[int, dict[str, Any]] = {}
    if summary_path.exists():
        try:
            prev = json.loads(summary_path.read_text(encoding="utf-8"))
            for item in prev.get("legs", []):
                existing_legs[int(item["leg_index"])] = item
        except Exception:
            pass

    stopped_error: str | None = None
    try:
        for name in ALL_DESERT_SLICES:
            leg_num = int(name.split("_", 1)[0])
            if leg_num < start_leg or leg_num > end_leg:
                continue
            slice_path = DESERT_SLICE_DIR / name
            print(f"[desert_natural] leg {leg_num:03d} ({name}) ...", flush=True)
            try:
                if leg_num == 102:
                    res = play_desert_boss_natural(session, jobs=workers)
                elif leg_num == 101:
                    res = play_desert_torch_room(session, jobs=workers)
                else:
                    res = solve_tas_slice(
                        session,
                        slice_path,
                        jobs=workers,
                        allow_damage=True,
                    )
            except Exception as exc:
                stopped_error = f"leg {leg_num:03d} ({name}): {exc}"
                print(f"  FAIL {stopped_error}", flush=True)
                break

            stem = Path(name).stem
            np.savez_compressed(out_dir / f"{stem}.npz", actions=res.actions)
            save_checkpoint_state(session, out_dir / f"{stem}.state")
            rec = {
                "leg_index": res.leg_index,
                "slice": stem,
                "strategy": res.strategy,
                "frames": res.frames,
                "hp": f"{res.hp_start}->{res.hp_end}",
                "max_hp": res.summary["max_hp"],
                "indoors_end": res.indoors_end,
                "room_end": f"0x{res.room_end:04X}",
                "screen_end": f"0x{res.screen_end:02X}",
                "x": res.summary["x"],
                "y": res.summary["y"],
                "keys": res.summary["keys"],
                "big_key": f"0x{res.summary['big_key']:04X}",
                "gloves": res.summary["gloves"],
                "pendants": f"0x{res.summary['pendants']:02X}",
            }
            existing_legs[leg_num] = rec
            print(
                f"  OK {stem}: {res.strategy} {res.frames}f hp={rec['hp']} "
                f"end={'IN ' + rec['room_end'] if res.indoors_end else 'OW ' + rec['screen_end']} "
                f"xy=({rec['x']},{rec['y']}) keys={rec['keys']} bk={rec['big_key']} "
                f"gloves={rec['gloves']} pend={rec['pendants']}",
                flush=True,
            )
            ordered = [existing_legs[k] for k in sorted(existing_legs)]
            summary_path.write_text(
                json.dumps(
                    {
                        "start_state": str(start_state),
                        "legs_cleared": len(ordered),
                        "legs": ordered,
                        "stopped_error": stopped_error,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
    finally:
        env.close()

    ordered = [existing_legs[k] for k in sorted(existing_legs)]
    replay_report: dict[str, Any] | None = None
    tapes, missing = _collect_existing_tapes(out_dir, 102)
    if not missing and len(tapes) == len(ALL_DESERT_SLICES):
        combined = np.concatenate(tapes, axis=0)
        full_npz = out_dir / "desert_natural_full.npz"
        done_state = out_dir / "desert_done_ow30.state"
        np.savez_compressed(full_npz, actions=combined)
        replay_report = verify_clean_state_replay(
            start_state,
            combined,
            save_end_state=done_state,
        )
        print(
            f"[desert_natural] clean replay: ok={replay_report['ok']} "
            f"frames={replay_report['frames']} loads={replay_report['state_loads']} "
            f"writes={replay_report['ram_writes']} deaths={replay_report['deaths']} "
            f"end={'IN' if replay_report['summary']['indoors'] else 'OW'} "
            f"0x{replay_report['summary']['screen_id']:02X} "
            f"xy=({replay_report['summary']['x']},{replay_report['summary']['y']}) "
            f"hp={replay_report['summary']['hp']}/{replay_report['summary']['max_hp']} "
            f"gloves={replay_report['summary']['gloves']} "
            f"pend=0x{replay_report['summary']['pendants']:02X}",
            flush=True,
        )

    report = {
        "start_state": str(start_state),
        "legs_cleared": len(ordered),
        "legs": ordered,
        "stopped_error": stopped_error,
        "clean_replay": replay_report,
    }
    summary_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Run natural-entry Desert Palace (C3) legs 086..102."
    )
    parser.add_argument("--start-state", type=Path, default=DEFAULT_START_STATE)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--jobs", type=int, default=MAX_WORKERS)
    parser.add_argument("--start-leg", type=int, default=86)
    parser.add_argument("--end-leg", type=int, default=102)
    args = parser.parse_args()
    run_desert_natural(
        start_state=args.start_state,
        resume_state=args.resume,
        out_dir=args.out_dir,
        jobs=min(args.jobs, MAX_WORKERS),
        start_leg=args.start_leg,
        end_leg=args.end_leg,
    )


if __name__ == "__main__":
    _main()
