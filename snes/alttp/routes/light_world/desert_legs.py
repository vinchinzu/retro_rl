"""Desert Palace (C3) runner wrapping ``tas_runner`` + ``lanmolas`` boss skill.

Runs legs ``086..102`` of ``cal_statue_100`` from ``DesertPalaceEntry.state``
through Power Glove (``$F354 >= 1``), Big Key (``$F366 & 0x1000``), Lanmolas,
and Pendant of Power (``$F374 & 0x02``), saving per-leg ``.npz``/``.state``
checkpoints and verifying a single clean continuous forward replay.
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
from alttp.routes.light_world.tas_runner import (
    MAX_WORKERS,
    SliceResult,
    advance_dialogue,
    contract_satisfied,
    load_slice_bundle,
    save_checkpoint_state,
    solve_tas_slice,
)
from alttp.routes.runtime import ControllerSession, make_alttp_env
from alttp.routes.skills.beam import BeamSpec, COMBAT_CHORDS, WALK_CHORDS, chord, play_beam
from alttp.splice.assemble import guard_clean_replay, read_ram_summary

DESERT_SLICE_DIR = GAME_DIR / "tas" / "slices" / "cal_statue_100"
DEFAULT_OUT_DIR = GAME_DIR / "recordings" / "light_world_dev" / "desert"

DESERT_NON_BOSS_SLICES: tuple[str, ...] = (
    "086_in_lw_r0084.json",
    "087_in_lw_r0074.json",
    "088_in_lw_r0073.json",
    "089_in_lw_r0074.json",
    "090_in_lw_r0075.json",
    "091_in_lw_r0085.json",
    "092_in_lw_r0075.json",
    "093_in_lw_r0085.json",
    "094_in_lw_r0075.json",
    "095_in_lw_r0074.json",
    "096_in_lw_r0073.json",
    "097_in_lw_r0083.json",
    "098_ow_lw_s30.json",
    "099_in_lw_r0063.json",
    "100_in_lw_r0053.json",
    "101_in_lw_r0043.json",
)
DESERT_BOSS_SLICE = "102_in_lw_r0033.json"
ALL_DESERT_SLICES: tuple[str, ...] = DESERT_NON_BOSS_SLICES + (DESERT_BOSS_SLICE,)
PENDANT_POWER_MASK = 0x02


class _RecordingEnvProxy:
    """Forwards ``env.step`` through ``ControllerSession`` so boss fights record tapes."""

    def __init__(self, session: ControllerSession, reason: str = "lanmolas") -> None:
        self._session = session
        self._reason = reason

    def step(self, action: Any) -> tuple[Any, ...]:
        arr = np.asarray(action, dtype=np.int8)
        self._session.step(arr, reason=self._reason)
        return (None, 0.0, False, False, {})

    def __getattr__(self, name: str) -> Any:
        return getattr(self._session.env, name)


def _equip_menu_item(session: ControllerSession, item_id: int, reason: str) -> None:
    """Open Start menu, cycle right to ``item_id`` ($0202), and close menu."""
    if int(session.wram()[0x0202]) == item_id:
        return
    for _ in range(2):
        session.step(chord("ST"), reason=reason)
    for _ in range(45):
        session.step(chord("-"), reason=reason)
    for _ in range(16):
        if int(session.wram()[0x0202]) == item_id:
            break
        for _ in range(2):
            session.step(chord("R"), reason=reason)
        for _ in range(6):
            session.step(chord("-"), reason=reason)
    for _ in range(2):
        session.step(chord("ST"), reason=reason)
    for _ in range(50):
        session.step(chord("-"), reason=reason)
        if int(session.wram()[0x0010]) == 7 and int(session.wram()[0x0011]) == 0:
            break


def play_desert_torch_room(session: ControllerSession, *, jobs: int = MAX_WORKERS) -> SliceResult:
    """Clear room ``0x0043`` (leg 101): pots -> full HP + magic -> Lamp -> 4 torches -> ``0x0033``."""
    slice_path = DESERT_SLICE_DIR / "101_in_lw_r0043.json"
    bundle = load_slice_bundle(slice_path)
    if int(session.wram()[0xF36E]) >= 16:
        try:
            return solve_tas_slice(session, slice_path, jobs=jobs, extra_chords=("Y",), allow_damage=True)
        except Exception:
            pass

    hp0, before = int(session.wram()[0xF36D]), session.frame_count
    for i in range(395):
        session.step(np.asarray(bundle.rows[i]["pad"], dtype=np.int8), reason="desert101_prefix")

    def _lift_throw(dir_ch: str, walk_f: int, after_f: int) -> None:
        for _ in range(walk_f):
            session.step(chord(dir_ch), reason="desert101_pot")
        for _ in range(24):
            session.step(chord("A"), reason="desert101_pot")
            if int(session.wram()[0x0308]) != 0:
                break
        for ch, n in (("-", 24), ("A", 4), ("-", 12), (dir_ch, after_f)):
            for _ in range(n):
                session.step(chord(ch), reason="desert101_pot")

    _lift_throw("D", 14, 14)
    for _ in range(80):
        if (int(session.wram()[0x0020]) | (int(session.wram()[0x0021]) << 8)) <= 2120:
            break
        session.step(chord("U"), reason="desert101_pot")
    _lift_throw("U", 2, 22)
    for _ in range(60):
        session.step(chord("-"), reason="desert101_magic_fill")
    _equip_menu_item(session, 11, "desert101_menu")

    def _walk_to(tx: int, ty: int, max_f: int = 180) -> None:
        for _ in range(max_f):
            ram = session.wram()
            if int(ram[0x0010]) == 0x12 or int(ram[0xF36D]) <= 0:
                return
            lx = int(ram[0x0022]) | (int(ram[0x0023]) << 8)
            ly = int(ram[0x0020]) | (int(ram[0x0021]) << 8)
            if abs(lx - tx) <= 2 and abs(ly - ty) <= 2:
                return
            if abs(ly - ty) > 2 and lx > 1790:
                session.step(chord("D" if ly < ty else "U"), reason="desert101_walk")
            elif abs(lx - tx) > 2:
                session.step(chord("R" if lx < tx else "L"), reason="desert101_walk")
            else:
                session.step(chord("D" if ly < ty else "U"), reason="desert101_walk")

    _walk_to(1760, 2152)
    for tx, ty, face in ((1748, 2176, "D"), (1750, 2113, "U"), (1706, 2112, "U"), (1706, 2176, "D")):
        _walk_to(tx, ty)
        for ch, n in ((face, 3), ("Y", 4), ("-", 16)):
            for _ in range(n):
                session.step(chord(ch), reason="desert101_torch")

    _walk_to(1704, 2112, 80)
    for k in range(840):
        ram = session.wram()
        if int(ram[0x0010]) == 0x12 or int(ram[0xF36D]) <= 0:
            raise RuntimeError("Link died in room 0x0043 waiting for boss wall")
        if contract_satisfied(ram, bundle.contract):
            break
        lx = int(ram[0x0022]) | (int(ram[0x0023]) << 8)
        ly = int(ram[0x0020]) | (int(ram[0x0021]) << 8)
        act = chord("-") if k < 520 else (chord("U+L" if ly > 2096 else "L") if lx > 1658 else chord("U"))
        session.step(act, reason="desert101_boss_door")
    else:
        raise TimeoutError(f"leg 101 failed to enter boss room 0x0033: {session.snapshot()}")

    sm = read_ram_summary(session.env.get_ram())
    played = session.recorded_actions()[before:]
    return SliceResult(
        str(slice_path), 101, "torch_puzzle_controller", int(len(played)),
        hp0, int(sm["hp"]), int(sm["room_id"]), int(sm["screen_id"]), bool(sm["indoors"]), played, sm,
    )


def _worm_hp_sum(ram: bytes | bytearray, slots: list[int]) -> int:
    return sum(int(ram[0x0E50 + sl]) for sl in slots if ram[0x0DD0 + sl])


def _arrow_will_hit(env: Any, shot_dir: str, need_turn: bool, slots: list[int], *, allow_hit: bool = False) -> bool:
    """Planning lookahead: return True only if an arrow hits a worm safely."""
    snap0 = bytes(env.em.get_state())
    ram0 = env.data.memory.blocks[0x7E0000]
    hp0, whp0 = int(ram0[0xF36D]), _worm_hp_sum(ram0, slots)
    hit = False
    try:
        if need_turn:
            for _ in range(2):
                env.em.set_button_mask(chord(shot_dir[0]), 0)
                env.em.step()
        for _ in range(2):
            env.em.set_button_mask(chord("Y"), 0)
            env.em.step()
        for k in range(28):
            env.em.set_button_mask(chord("-"), 0)
            env.em.step()
            ram = env.data.memory.blocks[0x7E0000]
            hp_now = int(ram[0xF36D])
            if hp_now <= 0 or (k < 8 and not allow_hit and hp_now < hp0):
                hit = False
                break
            if _worm_hp_sum(ram, slots) < whp0:
                hit = True
                break
    finally:
        env.em.set_state(snap0)
    return hit


def _fight_lanmolas_bow(session: ControllerSession, *, max_frames: int = 10000) -> bool:
    """Defeat all 3 Lanmolas worms with Bow arrows (4 dmg/hit) and grab Heart Container."""
    env = session.env
    _equip_menu_item(session, 1, "lanmolas_menu")

    from alttp.ram import read_snapshot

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
        emerged = [w for w in worms if w["ai"] in (2, 3) and w["z"] <= 24]
        rising = [w for w in worms if w["ai"] == 1]
        tgt = (
            min(emerged, key=lambda w: w["hp"] * 100 + abs(w["x"] - link[0]) + abs(w["y"] - link[1]))
            if emerged
            else (min(rising, key=lambda w: abs(w["x"] - link[0]) + abs(w["y"] - link[1])) if rising else None)
        )
        fired = False
        if cd == 0 and f % 2 == 0 and int(ram[0xF377]) > 0:
            cands = [w for w in worms if (w["ai"] in (2, 3) and w["z"] <= 34) or (w["ai"] == 1 and w["delay"] <= 18)]
            for w in cands:
                wz = 0 if w["ai"] == 1 else w["z"]
                dx, dy = w["x"] - link[0], (w["y"] - wz) - link[1]
                cand_dir = None
                if abs(dx) <= 18 and 18 <= abs(dy) <= 150:
                    cand_dir = "DOWN" if dy > 0 else "UP"
                elif abs(dy) <= 18 and 18 <= abs(dx) <= 150:
                    cand_dir = "RIGHT" if dx > 0 else "LEFT"
                if cand_dir is not None:
                    need_turn = int(snap.link_direction) != lanmolas._FACE[cand_dir]
                    if _arrow_will_hit(env, cand_dir, need_turn, slots, allow_hit=False):
                        if need_turn:
                            session.step(chord(cand_dir[0]), reason="lanmolas_aim")
                            session.step(chord(cand_dir[0]), reason="lanmolas_aim")
                        session.step(chord("Y"), reason="lanmolas_bow")
                        session.step(chord("Y"), reason="lanmolas_bow")
                        cd = 16
                        fired = True
                        break
        if fired:
            continue

        # Dodge ALL 8 rock trajectories (both diagonal and Phase-2 cardinal rocks!).
        if rocks and lanmolas._rock_eta(rocks, link[0], link[1], 20, margin=3) <= 18:
            best_d, best_sc = None, -1
            for cand_d in ("UP", "DOWN", "LEFT", "RIGHT", None):
                nx, ny = lanmolas._nudge(link[0], link[1], cand_d, 10)
                if not lanmolas._toward_floor(link[0], link[1], cand_d):
                    continue
                if lanmolas._body_sep(worms, nx, ny) < 20:
                    continue
                sc = lanmolas._rock_eta(rocks, nx, ny, 24, margin=2)
                if sc > best_sc:
                    best_sc, best_d = sc, cand_d
            session.step(chord("-" if best_d is None else best_d[0]), reason="lanmolas_rock_dodge")
            continue

        face = lanmolas._recover(link)
        if face is None and tgt is not None:
            wz = 0 if tgt["ai"] == 1 else tgt["z"]
            dx, dy = tgt["x"] - link[0], (tgt["y"] - wz) - link[1]
            dist = max(abs(dx), abs(dy))
            if dist < 32:
                face = lanmolas._toward(-dx, -dy)
            elif abs(dx) <= abs(dy):
                face = ("RIGHT" if dx > 0 else "LEFT") if abs(dx) > 3 else (lanmolas._toward(dx, dy) if dist > 72 else None)
            else:
                face = ("DOWN" if dy > 0 else "UP") if abs(dy) > 3 else (lanmolas._toward(dx, dy) if dist > 72 else None)
        elif face is None:
            face = None if max(abs(1664 - link[0]), abs(1960 - link[1])) <= 6 else lanmolas._toward(1664 - link[0], 1960 - link[1])
        btn = lanmolas._move(link, face, rocks, worms)
        session.step(chord("-" if btn in (None, "NONE") else btn[0]), reason="lanmolas_move")
    return False


def play_desert_boss(
    session: ControllerSession,
    *,
    jobs: int = MAX_WORKERS,
    try_tas_first: bool = True,
) -> SliceResult:
    """Clear room ``0x0033`` (Lanmolas + Pendant of Power -> ``OW 0x30``)."""
    slice_path = DESERT_SLICE_DIR / DESERT_BOSS_SLICE
    if try_tas_first:
        try:
            return solve_tas_slice(session, slice_path, jobs=jobs, allow_damage=True)
        except Exception as exc:
            print(f"  [boss] tas_runner fallback to lanmolas controller: {exc}", flush=True)

    hp0 = int(session.wram()[0xF36D])
    before = session.frame_count
    strategy = "lanmolas_bow"
    if not (int(session.wram()[0xF340]) >= 1 and int(session.wram()[0xF377]) >= 12 and _fight_lanmolas_bow(session)):
        strategy = "lanmolas_sword"
        proxy = _RecordingEnvProxy(session, reason="lanmolas_boss")
        fight_res = lanmolas.fight(proxy)
        if not fight_res.ok:
            raise RuntimeError(
                f"lanmolas fight failed after {fight_res.frames}f "
                f"(strikes={fight_res.strikes}, blocker={fight_res.blocker})"
            )

    # Wait for Pendant of Power drop and Heart Container dialogue, then collect Pendant ($F374 & 0x02).
    advance_dialogue(session, max_frames=360, wait_for_text=90, reason="lanmolas_heart_text")
    for _ in range(180):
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

    # Settle pendant fanfare + dialogue + warp out to Overworld 0x30.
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
        strategy=strategy,
        frames=int(len(played)),
        hp_start=hp0,
        hp_end=int(summary["hp"]),
        room_end=int(summary["room_id"]),
        screen_end=int(summary["screen_id"]),
        indoors_end=bool(summary["indoors"]),
        actions=played,
        summary=summary,
    )


def verify_clean_desert_replay(
    state_name: str,
    actions: np.ndarray,
    *,
    expect_room: int | None = None,
    expect_screen: int | None = None,
    expect_indoors: bool | None = None,
) -> dict[str, Any]:
    """Replay ``actions`` continuously from ``state_name`` with zero loads/writes."""
    env = make_alttp_env(state_name)
    env.reset()
    counters = {"state_loads": 0, "ram_writes": 0}
    restore = guard_clean_replay(env, counters)
    deaths = 0
    try:
        for row in np.asarray(actions, dtype=np.int8):
            env.step(row)
            ram = env.get_ram()
            if int(ram[0x0010]) == 0x12 or int(ram[0xF36D]) <= 0:
                deaths += 1
        summary = read_ram_summary(env.get_ram())
    finally:
        restore()
        env.close()

    ok = counters["state_loads"] == 0 and counters["ram_writes"] == 0 and deaths == 0
    if expect_indoors is not None and bool(summary["indoors"]) != expect_indoors:
        ok = False
    if expect_room is not None and bool(summary["indoors"]) and int(summary["room_id"]) != expect_room:
        ok = False
    if expect_screen is not None and (not summary["indoors"]) and int(summary["screen_id"]) != expect_screen:
        ok = False
    return {
        "ok": ok,
        "frames": int(len(actions)),
        "state_loads": counters["state_loads"],
        "ram_writes": counters["ram_writes"],
        "deaths": deaths,
        "summary": summary,
    }


def run_desert_palace(
    *,
    state_name: str = "DesertPalaceEntry",
    resume_state: Path | None = None,
    out_dir: Path = DEFAULT_OUT_DIR,
    jobs: int = MAX_WORKERS,
    start_leg: int = 86,
    end_leg: int = 102,
) -> dict[str, Any]:
    """Run Desert Palace legs ``start_leg..end_leg`` live, saving checkpoints."""
    out_dir.mkdir(parents=True, exist_ok=True)
    env = make_alttp_env(state_name)
    env.reset()
    session = ControllerSession(env)
    if resume_state is not None:
        blob = gzip.decompress(resume_state.read_bytes())
        session.env.em.set_state(blob)
        session._cache = None

    results: list[dict[str, Any]] = []
    all_actions: list[np.ndarray] = []
    stopped_error: str | None = None

    try:
        for name in ALL_DESERT_SLICES:
            leg_num = int(name.split("_", 1)[0])
            if leg_num < start_leg or leg_num > end_leg:
                continue
            slice_path = DESERT_SLICE_DIR / name
            print(f"[desert] leg {leg_num:03d} ({name}) ...", flush=True)
            try:
                if leg_num == 102:
                    res = play_desert_boss(session, jobs=jobs, try_tas_first=False)
                elif leg_num == 101:
                    res = play_desert_torch_room(session, jobs=jobs)
                else:
                    res = solve_tas_slice(
                        session,
                        slice_path,
                        jobs=jobs,
                        allow_damage=True,
                    )
            except Exception as exc:
                stopped_error = f"leg {leg_num:03d} ({name}): {exc}"
                print(f"  FAIL {stopped_error}", flush=True)
                break

            stem = Path(name).stem
            np.savez_compressed(out_dir / f"{stem}.npz", actions=res.actions)
            save_checkpoint_state(session, out_dir / f"{stem}.state")
            all_actions.append(res.actions)
            rec = {
                "leg_index": res.leg_index,
                "slice": stem,
                "strategy": res.strategy,
                "frames": res.frames,
                "hp": f"{res.hp_start}->{res.hp_end}",
                "indoors_end": res.indoors_end,
                "room_end": f"0x{res.room_end:04X}",
                "screen_end": f"0x{res.screen_end:02X}",
                "keys": res.summary["keys"],
                "big_key": f"0x{res.summary['big_key']:04X}",
                "gloves": res.summary["gloves"],
                "pendants": f"0x{res.summary['pendants']:02X}",
            }
            results.append(rec)
            print(
                f"  OK {stem}: {res.strategy} {res.frames}f hp={rec['hp']} "
                f"end={'IN ' + rec['room_end'] if res.indoors_end else 'OW ' + rec['screen_end']} "
                f"keys={rec['keys']} bk={rec['big_key']} gloves={rec['gloves']} pend={rec['pendants']}",
                flush=True,
            )
            (out_dir / "progress.json").write_text(
                json.dumps({"legs": results, "stopped_error": stopped_error}, indent=2) + "\n",
                encoding="utf-8",
            )
    finally:
        env.close()

    replay_report: dict[str, Any] | None = None
    if all_actions and resume_state is None:
        combined = np.concatenate(all_actions, axis=0)
        np.savez_compressed(out_dir / "desert_combined.npz", actions=combined)
        last = results[-1]
        replay_report = verify_clean_desert_replay(
            state_name,
            combined,
            expect_indoors=bool(last["indoors_end"]),
            expect_room=int(last["room_end"], 16) if last["indoors_end"] else None,
            expect_screen=int(last["screen_end"], 16) if not last["indoors_end"] else None,
        )
        print(
            f"[desert] clean replay: ok={replay_report['ok']} frames={replay_report['frames']} "
            f"loads={replay_report['state_loads']} writes={replay_report['ram_writes']} "
            f"deaths={replay_report['deaths']}",
            flush=True,
        )

    report = {
        "state": state_name,
        "legs_cleared": len(results),
        "legs": results,
        "stopped_error": stopped_error,
        "clean_replay": replay_report,
    }
    (out_dir / "progress.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def _main() -> None:
    parser = argparse.ArgumentParser(description="Run ALttP Desert Palace (C3) legs live.")
    parser.add_argument("--state", default="DesertPalaceEntry")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--jobs", type=int, default=MAX_WORKERS)
    parser.add_argument("--start-leg", type=int, default=86)
    parser.add_argument("--end-leg", type=int, default=102)
    args = parser.parse_args()
    run_desert_palace(
        state_name=args.state,
        resume_state=args.resume,
        out_dir=args.out_dir,
        jobs=min(args.jobs, MAX_WORKERS),
        start_leg=args.start_leg,
        end_leg=args.end_leg,
    )


if __name__ == "__main__":
    _main()
