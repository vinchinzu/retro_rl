"""Death Mountain ascent + Magic Mirror + Tower of Hera entry runner (C4 Part 1).

Starts from ``recordings/c3_desert_natural/desert_done_ow30.state`` (``OW 0x30``),
runs overworld legs ``103..112`` to ``OW 0x14``, takes the direct overworld path
``OW 0x14 -> 0x13 -> 0x12 -> 0x0A`` (skipping the 100% Sanctuary/Bonk Rocks detour),
then clears Old Man Cave, receives Magic Mirror (``$F353 == 1``), climbs Spectacle
Rock Cave, warps via Magic Mirror from ``DW 0x43`` onto Spectacle Rock, and enters
Tower of Hera (``IN 0x0077``).
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np

from alttp.paths import GAME_DIR
from alttp.primitives import select_y_item
from alttp.routes.light_world.desert_legs import DESERT_SLICE_DIR, _RecordingEnvProxy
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
from alttp.routes.skills.beam import BeamSpec, WALK_CHORDS, chord, play_beam
from alttp.splice.assemble import read_ram_summary

DEFAULT_START_STATE = GAME_DIR / "recordings" / "c3_desert_natural" / "desert_done_ow30.state"
DEFAULT_OUT_DIR = GAME_DIR / "recordings" / "c4_hera"
FMP_SLICE_DIR = GAME_DIR / "tas" / "slices" / "fmp_nmg"

OW_TO_GRAVEYARD_SLICES: tuple[str, ...] = (
    "103_ow_lw_s30.json", "104_ow_lw_s3a.json", "105_ow_lw_s3b.json",
    "106_ow_lw_s33.json", "107_ow_lw_s34.json", "108_ow_lw_s2c.json",
    "109_ow_lw_s2d.json", "110_ow_lw_s25.json", "111_ow_lw_s1d.json",
    "112_ow_lw_s15.json",
)

DEATH_MOUNTAIN_FMP_SLICES: tuple[tuple[int, str, str], ...] = (
    (124, "124_in_lw_r00f0", "105_in_lw_r00f0.json"),
    (125, "125_in_lw_r00f1", "106_in_lw_r00f1.json"),
    (126, "126_ow_lw_s03_to_dw43", "107_ow_lw_s03.json"),
    (132, "132_ow_dw_s43", "108_ow_dw_s43.json"),
    (133, "133_ow_lw_s03_to_hera", "109_ow_lw_s03.json"),
)


def _make_slice_result(
    session: ControllerSession, *, name: str, leg_index: int, strategy: str, before: int, hp0: int,
) -> SliceResult:
    sm = read_ram_summary(session.env.get_ram())
    played = session.recorded_actions()[before:]
    return SliceResult(
        name, leg_index, strategy, int(len(played)), hp0, int(sm["hp"]),
        int(sm["room_id"]), int(sm["screen_id"]), bool(sm["indoors"]), played, sm,
    )


def play_ow14_to_ow0a(session: ControllerSession, *, jobs: int = MAX_WORKERS) -> list[tuple[str, SliceResult]]:
    """Direct overworld path ``OW 0x14 -> 0x13 -> 0x12 -> 0x0A`` skipping 100% detours."""
    workers = max(1, min(int(jobs), MAX_WORKERS))
    hops = (
        ("113s_ow_lw_s14_to_s13", 113, 0x14, 0x13, ((2528, 1392), (2320, 1408), (2140, 1408), (2020, 1408)), 420),
        ("114s_ow_lw_s13_to_s12", 114, 0x13, 0x12, ((2020, 1408), (1860, 1408), (1700, 1384), (1506, 1384)), 480),
        ("115s_ow_lw_s12_to_s0a", 115, 0x12, 0x0A, ((1504, 1384), (1440, 1280), (1423, 1140), (1423, 994)), 480),
    )
    out: list[tuple[str, SliceResult]] = []
    for stem, leg_idx, scr, dst, guide, max_f in hops:
        hp0, before = int(session.wram()[0xF36D]), session.frame_count
        spec = BeamSpec(
            indoors=False, screen=scr, guide=guide, chords=WALK_CHORDS,
            goal="screen_exit", goal_screen=dst, chunk=6, width=64, per_cell=6,
            max_frames=max_f, jobs=workers, smooth=False,
        )
        play_beam(session, spec, label=stem)
        out.append((stem, _make_slice_result(session, name=stem, leg_index=leg_idx, strategy="ow_beam_shortcut", before=before, hp0=hp0)))
    return out


def play_ow0a_old_man_cave(session: ControllerSession, *, jobs: int = MAX_WORKERS) -> SliceResult:
    """Leg 123: climb ``OW 0x0A`` stairs, lift the white rock at (1392, 729), enter ``IN 0x00F0``."""
    workers = max(1, min(int(jobs), MAX_WORKERS))
    hp0, before = int(session.wram()[0xF36D]), session.frame_count
    spec1 = BeamSpec(
        indoors=False,
        screen=0x0A,
        guide=(
            (1422, 992),
            (1400, 850),
            (1382, 799),
            (1226, 797),
            (1226, 680),
            (1322, 690),
            (1392, 729),
        ),
        chords=WALK_CHORDS,
        goal="region",
        goal_x=(1380, 1404),
        goal_y=(718, 740),
        chunk=6,
        width=64,
        per_cell=6,
        max_frames=600,
        jobs=workers,
        smooth=False,
    )
    play_beam(session, spec1, label="ow0a_to_rock")
    # Walk flush against the white rock on the right, tap R+A (do NOT hold A or Boots dash!).
    for _ in range(16):
        session.step(chord("R"), reason="ow0a_face_rock")
    for _ in range(2):
        session.step(chord("R+A"), reason="ow0a_lift_rock")
    for _ in range(100):
        session.step(chord("-"), reason="ow0a_lift_anim")
    for _ in range(10):
        session.step(chord("R"), reason="ow0a_ready_throw")
    for _ in range(2):
        session.step(chord("R+A"), reason="ow0a_throw_rock")
    for _ in range(42):
        session.step(chord("R"), reason="ow0a_walk_past_rock")
    for _ in range(120):
        ram = session.wram()
        if bool(ram[0x001B]) and (int(ram[0x00A0]) | (int(ram[0x00A1]) << 8)) == 0x00F0 and int(ram[0x0010]) == 7 and int(ram[0x0011]) == 0:
            break
        session.step(chord("U"), reason="ow0a_enter_f0")
    else:
        spec2 = BeamSpec(
            indoors=False,
            screen=0x0A,
            guide=((1408, 729), (1448, 729), (1448, 704)),
            chords=WALK_CHORDS,
            goal="enter_indoor",
            goal_room=0x00F0,
            chunk=4,
            width=64,
            per_cell=6,
            max_frames=200,
            jobs=workers,
            smooth=False,
        )
        play_beam(session, spec2, label="ow0a_enter_f0")
    return _make_slice_result(
        session,
        name="123_ow_lw_s0a",
        leg_index=123,
        strategy="ow0a_beam_lift",
        before=before,
        hp0=hp0,
    )


def _replay_until_or_dialogue(
    session: ControllerSession,
    rows: Any,
    *,
    start_idx: int = 0,
    end_idx: int | None = None,
    reason: str = "tas_sync",
) -> int:
    """Replay TAS rows, automatically clearing any USA ``mode == 0x0E`` dialogue."""
    limit = len(rows) if end_idx is None else min(len(rows), end_idx)
    idx = start_idx
    tick = 0
    while idx < limit:
        w = session.wram()
        mode, sub = int(w[0x0010]), int(w[0x0011])
        if mode == 0x12 or int(w[0xF36D]) <= 0:
            raise RuntimeError(f"Link died during {reason} at idx={idx}")
        if mode == 0x0E and sub == 2:
            session.step(chord("A") if tick % 4 == 0 else chord("-"), reason=f"{reason}_txt")
            tick += 1
            continue
        tick = 0
        if int(rows[idx]["mode"]) == 0x0E and int(rows[idx].get("sub", 0)) == 2:
            idx += 1
            continue
        session.step(np.asarray(rows[idx]["pad"], dtype=np.int8), reason=reason)
        idx += 1
    return idx


def play_old_man_f0(session: ControllerSession) -> SliceResult:
    """Leg 124: ``IN 0x00F0`` meet Old Man (``follower == 4``) -> ``IN 0x00F1``."""
    slice_path = FMP_SLICE_DIR / "105_in_lw_r00f0.json"
    bundle = load_slice_bundle(slice_path)
    hp0, before = int(session.wram()[0xF36D]), session.frame_count
    # Replay prefix up to Old Man at (411, 7936), trigger dialogue with A, then replay exit.
    _replay_until_or_dialogue(session, bundle.rows, start_idx=0, end_idx=315, reason="f0_pre")
    for k in range(60):
        w = session.wram()
        if int(w[0x0010]) == 0x0E and int(w[0x0011]) == 2:
            break
        session.step(chord("A") if k % 4 == 0 else chord("R"), reason="f0_talk")
    advance_dialogue(session, max_frames=600, wait_for_text=20, reason="f0_oldman_txt")
    _replay_until_or_dialogue(session, bundle.rows, start_idx=380, reason="f0_post")
    for _ in range(180):
        if contract_satisfied(session.wram(), bundle.contract):
            break
        session.step(chord("R"), reason="f0_exit")
    if not contract_satisfied(session.wram(), bundle.contract) or int(session.wram()[0xF3CC]) != 4:
        raise RuntimeError(f"Leg 124 failed to reach 0x00F1 with Old Man: {session.snapshot()}")
    return _make_slice_result(session, name=str(slice_path), leg_index=124, strategy="oldman_f0", before=before, hp0=hp0)


def play_old_man_f1(session: ControllerSession, *, jobs: int = MAX_WORKERS) -> SliceResult:
    """Leg 125: escort Old Man through dark room ``0x00F1`` -> ``OW 0x03``."""
    slice_path = FMP_SLICE_DIR / "106_in_lw_r00f1.json"
    bundle = load_slice_bundle(slice_path)
    workers = max(1, min(int(jobs), MAX_WORKERS))
    hp0, before = int(session.wram()[0xF36D]), session.frame_count

    # Trigger and clear the first Old Man auto-dialogue near (621, 7934).
    for k in range(160):
        w = session.wram()
        if int(w[0x0010]) == 0x0E and int(w[0x0011]) == 2:
            break
        session.step(chord("R") if k < 90 else chord("D"), reason="f1_walk1")
    advance_dialogue(session, max_frames=600, wait_for_text=10, reason="f1_txt1")

    # Walk east to (895, 7864), then walk right past x=925 to trigger Old Man's 2nd dialogue!
    spec1 = BeamSpec(
        indoors=True, room=0x00F1,
        guide=((624, 7934), (720, 7948), (780, 7890), (895, 7864)),
        chords=(*WALK_CHORDS, "R+B", "U+B"),
        goal="region", goal_x=(890, 935), goal_y=(7845, 7885),
        chunk=6, width=64, per_cell=6, max_frames=480, jobs=workers,
        smooth=False, settle_transition=False,
    )
    play_beam(session, spec1, label="f1_to_txt2")
    for _ in range(90):
        w = session.wram()
        if int(w[0x0010]) == 0x0E and int(w[0x0011]) == 2:
            break
        session.step(chord("R"), reason="f1_trigger_txt2")
    advance_dialogue(session, max_frames=600, wait_for_text=20, reason="f1_txt2")

    # Walk south from (925, 7863) via TAS tail (rows[851:]) -> exit to OW 0x03 (1656, 759).
    _replay_until_or_dialogue(session, bundle.rows, start_idx=851, reason="f1_exit_tas")
    for _ in range(300):
        w = session.wram()
        if not bool(w[0x001B]) and int(w[0x008A]) == 0x03 and int(w[0x0010]) == 0x09 and int(w[0x0011]) == 0:
            break
        session.step(chord("D") if bool(w[0x001B]) else chord("-"), reason="f1_exit_settle")
    if bool(session.wram()[0x001B]) or int(session.wram()[0x008A]) != 0x03:
        raise RuntimeError(f"Leg 125 failed to exit to OW 0x03: {session.snapshot()}")
    return _make_slice_result(session, name=str(slice_path), leg_index=125, strategy="oldman_f1_beam", before=before, hp0=hp0)


def play_dm_mirror_and_warp_tile(session: ControllerSession, *, jobs: int = MAX_WORKERS) -> SliceResult:
    """Leg 126: deliver Old Man -> Magic Mirror (``$F353 == 2``) -> climb to ``DW 0x43`` warp tile."""
    slice_path = FMP_SLICE_DIR / "107_ow_lw_s03.json"
    workers = max(1, min(int(jobs), MAX_WORKERS))
    hp0, before = int(session.wram()[0xF36D]), session.frame_count

    # Stage 1: walk from cave exit (1656, 763) to Old Man's house (1814, 960) avoiding boulders!
    spec0 = BeamSpec(
        indoors=False, screen=0x03,
        guide=((1656, 763), (1698, 869), (1782, 953), (1808, 960)),
        chords=WALK_CHORDS, goal="region",
        goal_x=(1796, 1812), goal_y=(950, 968),
        chunk=6, width=64, per_cell=6, max_frames=360, hp_weight=16.0,
        jobs=workers, smooth=False, settle_transition=False,
    )
    play_beam(session, spec0, label="dm_to_oldman_house")
    for k in range(240):
        w = session.wram()
        if int(w[0xF353]) >= 1 and int(w[0x0010]) == 0x09 and int(w[0x0011]) == 0 and int(w[0xF3CC]) == 0:
            break
        if int(w[0x0010]) == 0x0E and int(w[0x0011]) == 2:
            advance_dialogue(session, max_frames=600, wait_for_text=0, reason="dm_mirror_txt")
            continue
        lx = int(w[0x0022]) | (int(w[0x0023]) << 8)
        ly = int(w[0x0020]) | (int(w[0x0021]) << 8)
        if lx < 1824:
            session.step(chord("R"), reason="dm_house_walk")
        elif ly < 964:
            session.step(chord("D"), reason="dm_house_walk")
        else:
            session.step(chord("L") if k % 8 < 4 else chord("R"), reason="dm_house_nudge")
    advance_dialogue(session, max_frames=600, wait_for_text=20, reason="dm_mirror_txt2")
    if int(session.wram()[0xF353]) < 1:
        raise RuntimeError(f"Did not receive Magic Mirror from Old Man: {session.snapshot()}")
    for _ in range(240):
        w = session.wram()
        if int(w[0x0010]) == 0x0E and int(w[0x0011]) == 2:
            advance_dialogue(session, max_frames=600, wait_for_text=0, reason="dm_mirror_txt3")
            continue
        if int(w[0x02E4]) == 0 and int(w[0x0010]) == 0x09 and int(w[0x0011]) == 0:
            break
        session.step(chord("-"), reason="dm_cutscene_wait")
    print(f"  [126] after mirror: hp={session.wram()[0xF36D]}/{session.wram()[0xF36C]} mirror={session.wram()[0xF353]}", flush=True)

    # Stage 2: climb Death Mountain ladders to warp tile (2304, 364) -> DW 0x43!
    spec1a = BeamSpec(
        indoors=False, screen=0x03,
        guide=((1814, 960), (1926, 961), (2024, 935), (2024, 855), (2075, 792), (2170, 744), (2130, 693), (2013, 698)),
        chords=WALK_CHORDS, goal="region",
        goal_x=(1980, 2040), goal_y=(680, 720),
        chunk=6, width=72, per_cell=6, max_frames=600, hp_weight=12.0, jobs=workers, smooth=False,
    )
    play_beam(session, spec1a, label="dm_ladder1_cliff")
    spec1b = BeamSpec(
        indoors=False, screen=0x03,
        guide=((2039, 696), (1893, 698), (1778, 687), (1699, 608), (1640, 565)),
        chords=WALK_CHORDS, goal="region",
        goal_x=(1632, 1652), goal_y=(550, 576),
        chunk=6, width=72, per_cell=6, max_frames=480, hp_weight=12.0, jobs=workers, smooth=False,
    )
    play_beam(session, spec1b, label="dm_to_ladder2")
    print(f"  [126] at ladder2 foot: {session.snapshot()}", flush=True)

    # 2c: Climb Ladder 2 straight up (1640, 565 -> 360) with a clean trial lookahead!
    foot_blob = session.save_state()
    best_climb: tuple[int, np.ndarray] | None = None
    for wait_f in (0, 20, 40, 60, 80, 100, 120):
        trial = ControllerSession(session.env)
        trial.load_state(foot_blob)
        for _ in range(wait_f):
            trial.step(chord("-"), reason="dm_ladder2_wait")
        for step_i in range(360):
            w = trial.wram()
            if int(w[0x0010]) == 0x12 or int(w[0xF36D]) <= 0:
                break
            lx = int(w[0x0022]) | (int(w[0x0023]) << 8)
            ly = int(w[0x0020]) | (int(w[0x0021]) << 8)
            if ly <= 362 and int(w[0x0010]) == 0x09 and int(w[0x0011]) == 0:
                hp_now = int(w[0xF36D])
                if best_climb is None or hp_now > best_climb[0]:
                    best_climb = (hp_now, trial.recorded_actions())
                break
            if ly > 560 and lx > 1641:
                act = chord("L")
            elif ly > 560 and lx < 1639:
                act = chord("R")
            else:
                act = chord("U+R") if (ly <= 370 and lx <= 1644) else chord("U")
            trial.step(act, reason="dm_climb_ladder2")
        w = trial.wram()
        print(f"    [ladder2 wait={wait_f}] end xy=({int(w[0x22])|(int(w[0x23])<<8)},{int(w[0x20])|(int(w[0x21])<<8)}) hp={w[0xF36D]}", flush=True)
    session.load_state(foot_blob)
    if best_climb is None:
        raise RuntimeError(f"Failed to climb Ladder 2: {session.snapshot()}")
    session.step_actions(best_climb[1], reason="dm_climb_ladder2")
    print(f"  [126] top of ladder2: {session.snapshot()}", flush=True)

    # 2d: Walk east across summit -> Spectacle Rock warp tile (2304, 364) -> DW 0x43!
    spec2 = BeamSpec(
        indoors=False, screen=0x03,
        guide=((1640, 355), (1695, 359), (1774, 438), (1876, 472), (1996, 472), (2105, 451), (2214, 430), (2304, 364)),
        chords=WALK_CHORDS, goal="screen_exit", goal_screen=0x43,
        chunk=6, width=72, per_cell=6, max_frames=660, hp_weight=12.0, jobs=workers, smooth=False,
    )
    play_beam(session, spec2, label="dm_summit_to_dw43")
    return _make_slice_result(session, name=str(slice_path), leg_index=126, strategy="dm_mirror_beam", before=before, hp0=hp0)


def play_dw43_mirror_warp(session: ControllerSession, *, jobs: int = MAX_WORKERS) -> SliceResult:
    """Leg 132: equip Magic Mirror, walk on ``DW 0x43`` to Spectacle Rock, warp to ``OW 0x03``."""
    slice_path = FMP_SLICE_DIR / "108_ow_dw_s43.json"
    hp0, before = int(session.wram()[0xF36D]), session.frame_count

    if int(session.wram()[0xF353]) < 1:
        raise RuntimeError("Missing Magic Mirror ($F353 == 0) at DW 0x43")

    if int(session.wram()[0x0202]) != 0x14:
        proxy = _RecordingEnvProxy(session, reason="equip_mirror")
        sel = select_y_item(proxy, "mirror")
        if not sel.ok:
            raise RuntimeError(f"Failed to equip Magic Mirror: {sel}")

    try:
        solve_tas_slice(
            session,
            slice_path,
            jobs=jobs,
            extra_chords=("Y",),
            allow_damage=True,
        )
        return _make_slice_result(
            session,
            name=str(slice_path),
            leg_index=132,
            strategy="mirror_tas",
            before=before,
            hp0=hp0,
        )
    except Exception as exc:
        print(f"  [132] tas fallback to explicit mirror warp: {exc}", flush=True)

    spec = BeamSpec(
        indoors=False,
        screen=0x43,
        guide=((2306, 361), (2200, 340), (2074, 312)),
        chords=WALK_CHORDS,
        goal="region",
        goal_x=(2062, 2096),
        goal_y=(304, 328),
        chunk=4,
        width=64,
        per_cell=6,
        max_frames=360,
        jobs=min(jobs, MAX_WORKERS),
        smooth=False,
        settle_transition=False,
    )
    play_beam(session, spec, label="dw43_mirror_spot")
    for _ in range(4):
        session.step(chord("Y"), reason="dw43_mirror_press")
    for _ in range(360):
        ram = session.wram()
        if int(ram[0x0010]) == 0x12 or int(ram[0xF36D]) <= 0:
            raise RuntimeError("Link died during Magic Mirror warp")
        if (
            not bool(ram[0x001B])
            and not bool(ram[0xF3CA])
            and int(ram[0x008A]) == 0x03
            and int(ram[0x0010]) == 0x09
            and int(ram[0x0011]) == 0
        ):
            break
        session.step(chord("-"), reason="dw43_mirror_settle")
    else:
        raise TimeoutError(f"Magic Mirror warp did not land on OW 0x03: {session.snapshot()}")

    return _make_slice_result(
        session,
        name=str(slice_path),
        leg_index=132,
        strategy="mirror_explicit",
        before=before,
        hp0=hp0,
    )


def _save_leg(
    session: ControllerSession,
    out_dir: Path,
    stem: str,
    res: SliceResult,
    records: dict[str, dict[str, Any]],
) -> None:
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
        "dark_world": res.summary["dark_world"],
        "x": res.summary["x"],
        "y": res.summary["y"],
        "mirror": res.summary["mirror"],
        "follower": res.summary["follower"],
        "pendants": f"0x{res.summary['pendants']:02X}",
    }
    records[stem] = rec
    loc = f"IN {rec['room_end']}" if res.indoors_end else f"{'DW' if rec['dark_world'] else 'OW'} {rec['screen_end']}"
    print(
        f"  OK {stem}: {res.strategy} {res.frames}f hp={rec['hp']}/{rec['max_hp']} "
        f"end={loc} xy=({rec['x']},{rec['y']}) mirror={rec['mirror']} fol={rec['follower']}",
        flush=True,
    )


def run_death_mountain(
    *,
    start_state: Path = DEFAULT_START_STATE,
    resume_state: Path | None = None,
    out_dir: Path = DEFAULT_OUT_DIR,
    jobs: int = MAX_WORKERS,
    start_leg: int = 103,
    end_leg: int = 133,
) -> dict[str, Any]:
    """Run Death Mountain + Magic Mirror + Hera entry legs ``start_leg..end_leg``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    workers = max(1, min(int(jobs), MAX_WORKERS))
    load_path = resume_state if resume_state is not None else start_state
    if not load_path.exists():
        raise FileNotFoundError(f"State not found: {load_path}")

    env = make_alttp_env("DesertPalaceEntry")
    env.reset()
    session = ControllerSession(env)
    session.load_state(gzip.decompress(load_path.read_bytes()))

    prog_path = out_dir / "dm_progress.json"
    records: dict[str, dict[str, Any]] = {}
    if prog_path.exists():
        try:
            for item in json.loads(prog_path.read_text(encoding="utf-8")).get("legs", []):
                records[item["slice"]] = item
        except Exception:
            pass

    stopped_error: str | None = None
    try:
        # Part A: OW 0x30 -> OW 0x14 (legs 103..112)
        for name in OW_TO_GRAVEYARD_SLICES:
            leg_num = int(name.split("_", 1)[0])
            if leg_num < start_leg or leg_num > end_leg:
                continue
            print(f"[dm] leg {leg_num:03d} ({name}) ...", flush=True)
            try:
                res = solve_tas_slice(
                    session,
                    DESERT_SLICE_DIR / name,
                    jobs=workers,
                    allow_damage=True,
                )
            except Exception as exc:
                stopped_error = f"leg {leg_num:03d} ({name}): {exc}"
                print(f"  FAIL {stopped_error}", flush=True)
                break
            _save_leg(session, out_dir, Path(name).stem, res, records)

        # Part B: Direct shortcut OW 0x14 -> 0x13 -> 0x12 -> 0x0A (legs 113..115)
        if stopped_error is None and start_leg <= 115 and end_leg >= 113:
            if not (int(session.wram()[0x008A]) == 0x0A and not bool(session.wram()[0x001B])):
                print("[dm] shortcut OW 0x14 -> 0x13 -> 0x12 -> 0x0A ...", flush=True)
                try:
                    for stem, res in play_ow14_to_ow0a(session, jobs=workers):
                        _save_leg(session, out_dir, stem, res, records)
                except Exception as exc:
                    stopped_error = f"shortcut 0x14->0x0A: {exc}"
                    print(f"  FAIL {stopped_error}", flush=True)

        # Part C: Old Man Cave -> Magic Mirror -> Spectacle Rock -> Hera entry (legs 123..133)
        if stopped_error is None and start_leg <= 123 <= end_leg:
            print("[dm] leg 123 (ow0a -> IN 0x00F0) ...", flush=True)
            try:
                res = play_ow0a_old_man_cave(session, jobs=workers)
                _save_leg(session, out_dir, "123_ow_lw_s0a", res, records)
            except Exception as exc:
                stopped_error = f"leg 123 (ow0a -> 0x00F0): {exc}"
                print(f"  FAIL {stopped_error}", flush=True)

        if stopped_error is None:
            for leg_num, out_stem, fmp_name in DEATH_MOUNTAIN_FMP_SLICES:
                if leg_num < start_leg or leg_num > end_leg:
                    continue
                print(f"[dm] leg {leg_num:03d} ({out_stem} via fmp/{fmp_name}) ...", flush=True)
                try:
                    if leg_num == 124:
                        res = play_old_man_f0(session)
                    elif leg_num == 125:
                        res = play_old_man_f1(session, jobs=workers)
                    elif leg_num == 126:
                        res = play_dm_mirror_and_warp_tile(session, jobs=workers)
                    elif leg_num == 132:
                        res = play_dw43_mirror_warp(session, jobs=workers)
                    else:
                        res = solve_tas_slice(
                            session,
                            FMP_SLICE_DIR / fmp_name,
                            jobs=workers,
                            allow_damage=True,
                        )
                except Exception as exc:
                    stopped_error = f"leg {leg_num:03d} ({out_stem}): {exc}"
                    print(f"  FAIL {stopped_error}", flush=True)
                    break
                _save_leg(session, out_dir, out_stem, res, records)
                ordered = sorted(records.values(), key=lambda r: (int(r["leg_index"]), r["slice"]))
                prog_path.write_text(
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

    ordered = sorted(records.values(), key=lambda r: (int(r["leg_index"]), r["slice"]))
    report = {
        "start_state": str(start_state),
        "legs_cleared": len(ordered),
        "legs": ordered,
        "stopped_error": stopped_error,
    }
    prog_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _main() -> None:
    parser = argparse.ArgumentParser(description="Run Death Mountain + Magic Mirror -> Hera entry.")
    parser.add_argument("--start-state", type=Path, default=DEFAULT_START_STATE)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--jobs", type=int, default=MAX_WORKERS)
    parser.add_argument("--start-leg", type=int, default=103)
    parser.add_argument("--end-leg", type=int, default=133)
    args = parser.parse_args()
    run_death_mountain(
        start_state=args.start_state,
        resume_state=args.resume,
        out_dir=args.out_dir,
        jobs=min(args.jobs, MAX_WORKERS),
        start_leg=args.start_leg,
        end_leg=args.end_leg,
    )


if __name__ == "__main__":
    _main()
