"""Tower of Hera (C4 Part 2) runner: Small Key -> Big Key -> Moon Pearl -> Moldorm -> Pendant of Wisdom.

Starts from ``recordings/c4_hera/133_ow_lw_s03_to_hera.state`` (``IN 0x0077``),
clears all Tower of Hera legs, verifies full C4 clean single-tape replay from
``desert_done_ow30.state`` -> ``hera_done_ow03.state`` with zero loads, zero writes,
and zero deaths, and confirms Moon Pearl (``$F357 == 1``), Magic Mirror (``$F353 >= 1``),
and ALL 3 Pendants (``$F374 == 0x07``).
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np

from alttp.dungeon.bosses import moldorm
from alttp.paths import GAME_DIR
from alttp.primitives import select_y_item
from alttp.routes.hera.death_mountain_legs import FMP_SLICE_DIR, _make_slice_result
from alttp.routes.light_world.desert_legs import DESERT_SLICE_DIR, _RecordingEnvProxy
from alttp.routes.light_world.tas_runner import (
    MAX_WORKERS,
    SliceResult,
    advance_dialogue,
    load_slice_bundle,
    save_checkpoint_state,
    solve_tas_slice,
)
from alttp.routes.runtime import ControllerSession, make_alttp_env
from alttp.routes.skills.beam import BeamSpec, COMBAT_CHORDS, WALK_CHORDS, chord, play_beam
from alttp.splice.assemble import guard_clean_replay, read_ram_summary

DEFAULT_DM_START_STATE = GAME_DIR / "recordings" / "c3_desert_natural" / "desert_done_ow30.state"
DEFAULT_HERA_START_STATE = GAME_DIR / "recordings" / "c4_hera" / "133_ow_lw_s03_to_hera.state"
DEFAULT_OUT_DIR = GAME_DIR / "recordings" / "c4_hera"

HERA_BIG_KEY_MASK = 0x0020
PENDANT_WISDOM_MASK = 0x01

UPPER_HERA_SLICES: tuple[str, ...] = (
    "138_in_lw_r0077.json",
    "139_in_lw_r0031.json",
    "140_in_lw_r0027.json",
    "141_in_lw_r0017.json",
    "142_in_lw_r0027.json",
    "143_in_lw_r0017.json",
)

C4_ORDERED_STEMS: tuple[str, ...] = (
    "103_ow_lw_s30", "104_ow_lw_s3a", "105_ow_lw_s3b", "106_ow_lw_s33",
    "107_ow_lw_s34", "108_ow_lw_s2c", "109_ow_lw_s2d", "110_ow_lw_s25",
    "111_ow_lw_s1d", "112_ow_lw_s15",
    "113s_ow_lw_s14_to_s13", "114s_ow_lw_s13_to_s12", "115s_ow_lw_s12_to_s0a",
    "123_ow_lw_s0a", "124_in_lw_r00f0", "125_in_lw_r00f1",
    "126_ow_lw_s03_to_dw43", "132_ow_dw_s43", "133_ow_lw_s03_to_hera",
    "134_in_lw_r0077", "135_in_lw_r0087", "136_in_lw_r0077", "137_in_lw_r0087",
    "138_in_lw_r0077", "139_in_lw_r0031", "140_in_lw_r0027", "141_in_lw_r0017",
    "142_in_lw_r0027", "143_in_lw_r0017", "144_in_lw_r0007",
)


class _CleanMoldormProxy(_RecordingEnvProxy):
    """Recording proxy with ``data = None`` so ``moldorm._wake_head`` performs ZERO RAM writes."""

    data = None


def _equip_item(session: ControllerSession, item_name: str, expected_id: int) -> None:
    if int(session.wram()[0x0202]) == expected_id:
        return
    res = select_y_item(_RecordingEnvProxy(session, reason=f"equip_{item_name}"), item_name)
    if not res.ok or int(session.wram()[0x0202]) != expected_id:
        raise RuntimeError(f"Failed to equip {item_name} (want {expected_id}, got {session.wram()[0x0202]}): {res}")


def _walk_to_xy(session: ControllerSession, tx: int, ty: int, *, max_frames: int = 180, reason: str = "walk") -> None:
    for _ in range(max_frames):
        w = session.wram()
        if int(w[0x0010]) == 0x12 or int(w[0xF36D]) <= 0:
            raise RuntimeError(f"Link died during {reason}")
        lx = int(w[0x0022]) | (int(w[0x0023]) << 8)
        ly = int(w[0x0020]) | (int(w[0x0021]) << 8)
        dx, dy = tx - lx, ty - ly
        if abs(dx) <= 2 and abs(dy) <= 2:
            return
        if abs(dx) > 2 and abs(dy) > 2:
            h = "R" if dx > 0 else "L"
            v = "D" if dy > 0 else "U"
            session.step(chord(f"{v}+{h}"), reason=reason)
        elif abs(dx) > 2:
            session.step(chord("R" if dx > 0 else "L"), reason=reason)
        else:
            session.step(chord("D" if dy > 0 else "U"), reason=reason)


def play_hera_lobby_to_basement_nw(session: ControllerSession, *, jobs: int = MAX_WORKERS) -> SliceResult:
    """Leg 136: ``IN 0x0077 (3832, 4032)`` -> flip switch (Sword + Bow) -> unlock NW door -> ``IN 0x0087 (3705, 4152)``."""
    workers = max(1, min(int(jobs), MAX_WORKERS))
    hp0, before = int(session.wram()[0xF36D]), session.frame_count
    # 1. Hit crystal switch from south with Sword (lowers orange pegs at y=3944).
    for _ in range(40):
        session.step(chord("U"), reason="hera136_to_switch")
    for _ in range(3):
        session.step(chord("B"), reason="hera136_hit_switch1")
    for _ in range(30):
        session.step(chord("-"), reason="hera136_peg_anim1")
    # 2. Walk north between orange and blue pegs, then shoot switch south with Bow (lowers blue pegs at y=3872).
    for _ in range(28):
        session.step(chord("L"), reason="hera136_left1")
    for _ in range(60):
        session.step(chord("U"), reason="hera136_mid_up")
    for _ in range(28):
        session.step(chord("R"), reason="hera136_align_switch")
    _equip_item(session, "bow", 0x01)
    for _ in range(2):
        session.step(chord("D"), reason="hera136_face_switch")
    for _ in range(3):
        session.step(chord("Y"), reason="hera136_hit_switch2")
    for _ in range(45):
        session.step(chord("-"), reason="hera136_peg_anim2")
    for _ in range(32):
        session.step(chord("L"), reason="hera136_left2")
    for _ in range(70):
        session.step(chord("U"), reason="hera136_past_blue")
    # 3. Walk to NW key door at (3704, 3656), unlock it (keys 1->0), descend stairs to 0x0087 (3705, 4152).
    spec = BeamSpec(
        indoors=True, room=0x0077,
        guide=((3809, 3816), (3792, 3744), (3730, 3700), (3704, 3656), (3704, 3634)),
        chords=WALK_CHORDS, goal="room_exit", goal_room=0x0087,
        goal_words=((0xF36F, 0xFF, 0),),
        chunk=4, width=80, per_cell=6, max_frames=360, jobs=workers, smooth=False,
    )
    play_beam(session, spec, label="hera136_nw_stairs")
    return _make_slice_result(session, name="136_in_lw_r0077", leg_index=136, strategy="hera_lobby_nw", before=before, hp0=hp0)


def play_hera_basement_big_key(session: ControllerSession, *, jobs: int = MAX_WORKERS) -> SliceResult:
    """Leg 137: ``0x0087 (3705, 4152)`` -> tiles -> sw4 -> 4 torches (Lamp) -> Big Key -> Mirror -> ``0x0077``."""
    slice_path = DESERT_SLICE_DIR / "137_in_lw_r0087.json"
    bundle = load_slice_bundle(slice_path)
    workers = max(1, min(int(jobs), MAX_WORKERS))
    hp0, before = int(session.wram()[0xF36D]), session.frame_count

    # Stage 1: survive flying tiles room + enter east hallway (rows[0:2540]).
    for i in range(2540):
        w = session.wram()
        if int(w[0x0010]) == 0x12 or int(w[0xF36D]) <= 0:
            raise RuntimeError(f"Link died in Hera tile/hallway at f={i}")
        session.step(np.asarray(bundle.rows[i]["pad"], dtype=np.int8), reason="hera137_tiles_hall")

    # Stage 2: flip NE crystal switch (3952, 4160) with Sword to lower pegs, then walk south to 4-torch room!
    _walk_to_xy(session, 3952, 4184, max_frames=120, reason="hera137_to_sw4")
    for _ in range(4):
        session.step(chord("U"), reason="hera137_face_sw4")
    for _ in range(3):
        session.step(chord("B"), reason="hera137_hit_sw4")
    for _ in range(35):
        session.step(chord("-"), reason="hera137_peg_anim")
    _walk_to_xy(session, 3960, 4240, max_frames=120, reason="hera137_align_door")
    for _ in range(180):
        session.step(chord("D"), reason="hera137_enter_torches")
        w = session.wram()
        if (int(w[0x0020]) | (int(w[0x0021]) << 8)) >= 4420:
            break

    # Stage 3: equip Lamp (0x0B) and light all 4 torches (C0, C2, C3, C1) along clean y=4496..4504 lane!
    _equip_item(session, "lamp", 0x0B)
    torch_spots = (
        (3904, 4496, "U"),
        (3904, 4504, "D"),
        (4016, 4504, "D"),
        (4016, 4496, "U"),
    )
    for tx, ty, face in torch_spots:
        _walk_to_xy(session, tx, ty, max_frames=140, reason="hera137_torch_walk")
        for ch, n in ((face, 4), ("Y", 4), ("-", 10)):
            for _ in range(n):
                session.step(chord(ch), reason="hera137_torch_light")
    for _ in range(45):
        session.step(chord("-"), reason="hera137_chest_spawn")

    # Stage 4: grab Big Key ($F366 & 0x0020) at (3968, 4520)!
    _walk_to_xy(session, 3968, 4520, max_frames=140, reason="hera137_bk_walk")
    for _ in range(4):
        session.step(chord("U"), reason="hera137_bk_face")
    for _ in range(4):
        session.step(chord("A"), reason="hera137_bk_open")
    advance_dialogue(session, max_frames=420, wait_for_text=60, reason="hera137_bk_txt")
    w = session.wram()
    if ((int(w[0xF366]) | (int(w[0xF367]) << 8)) & HERA_BIG_KEY_MASK) == 0:
        spec_bk = BeamSpec(
            indoors=True, room=0x0087,
            guide=((3960, 4504), (3968, 4520), (3968, 4504)),
            chords=(*WALK_CHORDS, "A", "U+A"),
            goal="big_key", goal_mask=HERA_BIG_KEY_MASK,
            goal_words=((0xF366, HERA_BIG_KEY_MASK, HERA_BIG_KEY_MASK),),
            chunk=4, width=64, per_cell=6, max_frames=320, jobs=workers, smooth=False,
            settle_transition=False,
        )
        play_beam(session, spec_bk, label="hera137_big_key")
        advance_dialogue(session, max_frames=420, wait_for_text=60, reason="hera137_bk_txt2")

    # Stage 5: equip Magic Mirror (0x14) and warp straight back to entrance IN 0x0077 (3832, 4032)!
    _equip_item(session, "mirror", 0x14)
    for _ in range(4):
        session.step(chord("Y"), reason="hera137_mirror")
    for _ in range(360):
        w = session.wram()
        if int(w[0x0010]) == 0x12 or int(w[0xF36D]) <= 0:
            raise RuntimeError("Link died during Hera Big Key Mirror warp")
        rid = int(w[0x00A0]) | (int(w[0x00A1]) << 8)
        if bool(w[0x001B]) and rid == 0x0077 and int(w[0x0010]) == 7 and int(w[0x0011]) == 0:
            break
        session.step(chord("-"), reason="hera137_mirror_settle")
    else:
        raise TimeoutError(f"Hera Mirror warp did not return to 0x0077: {session.snapshot()}")

    return _make_slice_result(session, name=str(slice_path), leg_index=137, strategy="hera_basement_bk", before=before, hp0=hp0)


def play_hera_2f_0031(session: ControllerSession, *, jobs: int = MAX_WORKERS) -> SliceResult:
    """Leg 139: ``IN 0x0031`` clear 3 SE Hardhat Beetles -> flip sw0 -> pixel-exact fmp115 tail -> ``IN 0x0027``."""
    _ = jobs
    hp0, before = int(session.wram()[0xF36D]), session.frame_count
    bundle = load_slice_bundle(FMP_SLICE_DIR / "115_in_lw_r0031.json")
    # 1. Knock beetle 10 into pit, flip sw0 to pass y=1960, clear beetles 7 & 8 (sh=0!).
    for i in range(105):
        session.step(np.asarray(bundle.rows[i]["pad"], dtype=np.int8), reason="hera139_pre")
    for _ in range(3):
        session.step(chord("L"), reason="hera139_face_sw")
    for _ in range(3):
        session.step(chord("B"), reason="hera139_flip_sw")
    for _ in range(35):
        session.step(chord("-"), reason="hera139_peg_anim")
    for i in range(105, 255):
        session.step(np.asarray(bundle.rows[i]["pad"], dtype=np.int8), reason="hera139_clear_se")
    # 2. With 0 SE enemies left, flip sw0 once more so SW pegs (x=640) are lowered, then enter SW at (728, 1912).
    _walk_to_xy(session, 808, 1962, max_frames=60, reason="hera139_back1")
    _walk_to_xy(session, 880, 1962, max_frames=80, reason="hera139_back2")
    for _ in range(3):
        session.step(chord("R"), reason="hera139_face_sw3")
    for _ in range(3):
        session.step(chord("B"), reason="hera139_flip_sw3")
    for _ in range(35):
        session.step(chord("-"), reason="hera139_peg_anim3")
    _walk_to_xy(session, 808, 1962, max_frames=80, reason="hera139_door1")
    _walk_to_xy(session, 808, 1912, max_frames=60, reason="hera139_door2")
    for _ in range(120):
        w = session.wram()
        if (int(w[0x0022]) | (int(w[0x0023]) << 8)) <= 730 and int(w[0x0011]) == 0:
            break
        session.step(chord("L"), reason="hera139_enter_sw")
    # 3. Replay fmp115[357:] pixel-exact through SW -> NW -> NE -> stairs into IN 0x0027 (4024, 1156)!
    for i in range(357, len(bundle.rows)):
        session.step(np.asarray(bundle.rows[i]["pad"], dtype=np.int8), reason="hera139_tail")
    for _ in range(60):
        w = session.wram()
        if (int(w[0x00A0]) | (int(w[0x00A1]) << 8)) == 0x0027 and int(w[0x0010]) == 7 and int(w[0x0011]) == 0:
            break
        session.step(chord("-"), reason="hera139_settle")
    w = session.wram()
    if (int(w[0x00A0]) | (int(w[0x00A1]) << 8)) != 0x0027:
        raise RuntimeError(f"Leg 139 did not enter 0x0027: {session.snapshot()}")
    return _make_slice_result(session, name="139_in_lw_r0031", leg_index=139, strategy="hera_2f_exact", before=before, hp0=hp0)


def play_hera_3f_0027(session: ControllerSession, *, jobs: int = MAX_WORKERS) -> SliceResult:
    """Leg 140: ``IN 0x0027 (4024, 1156)`` shatter pot 72 -> lift pot 76 -> NW stairs ``IN 0x0017``."""
    workers = max(1, min(int(jobs), MAX_WORKERS))
    hp0, before = int(session.wram()[0xF36D]), session.frame_count
    b140 = load_slice_bundle(DESERT_SLICE_DIR / "140_in_lw_r0027.json")
    # 1. Replay cal140[0:180] (dashes through pot 72 cleanly to (3961, 1352) with 0 damage!).
    for i in range(180):
        session.step(np.asarray(b140.rows[i]["pad"], dtype=np.int8), reason="hera140_pot72")
    # 2. Align to (3946, 1359) and replay cal140[190:240] (lifts pot 76 and carries past to (3912, 1373)!).
    for _ in range(15):
        w = session.wram()
        if (int(w[0x0020]) | (int(w[0x0021]) << 8)) >= 1359:
            break
        session.step(chord("D"), reason="hera140_align_y")
    for _ in range(15):
        w = session.wram()
        if (int(w[0x0022]) | (int(w[0x0023]) << 8)) <= 3946:
            break
        session.step(chord("L"), reason="hera140_align_x")
    for i in range(190, 240):
        session.step(np.asarray(b140.rows[i]["pad"], dtype=np.int8), reason="hera140_lift76")
    # 3. Walk west/north around room (avoiding beetles/firebars) to NW stairs (3640, 1136) -> IN 0x0017!
    spec1 = BeamSpec(
        indoors=True, room=0x0027,
        guide=((3912, 1373), (3835, 1377), (3719, 1377), (3715, 1235), (3641, 1233), (3640, 1136)),
        chords=WALK_CHORDS, goal="room_exit", goal_room=0x0017,
        chunk=4, width=72, per_cell=6, max_frames=540, hp_weight=20.0, jobs=workers, smooth=False,
    )
    play_beam(session, spec1, label="hera140_nw_stairs")
    return _make_slice_result(session, name="140_in_lw_r0027", leg_index=140, strategy="hera_3f_pots_beam", before=before, hp0=hp0)


def play_hera_moldorm_boss(session: ControllerSession, *, jobs: int = MAX_WORKERS) -> SliceResult:
    """Leg 144: beat Moldorm (``0x0007``) cleanly (0 RAM writes!) -> Heart Container -> Pendant of Wisdom -> ``OW 0x03``."""
    slice_path = DESERT_SLICE_DIR / "144_in_lw_r0007.json"
    b144 = load_slice_bundle(slice_path)
    hp0, before = int(session.wram()[0xF36D]), session.frame_count

    # Walk from top-right stairs (4008, 132) onto the Moldorm arena center (3847, 308).
    for i in range(255):
        session.step(np.asarray(b144.rows[i]["pad"], dtype=np.int8), reason="moldorm_enter_arena")
    arena_blob = session.save_state()

    # Run clean Moldorm fight via trial lookahead across wait offsets (0 RAM writes via _CleanMoldormProxy!).
    won_actions: np.ndarray | None = None
    for wait_f in (8, 0, 2, 4, 6, 12, 16, 20, 24):
        trial = ControllerSession(session.env)
        trial.load_state(arena_blob)
        for _ in range(wait_f):
            trial.step(chord("-"), reason="moldorm_wait")
        res = moldorm.fight(_CleanMoldormProxy(trial, reason="moldorm"))
        print(f"  [moldorm wait={wait_f}] ok={res.ok} f={res.frames} strikes={res.strikes} blocker={res.blocker}", flush=True)
        if res.ok:
            won_actions = trial.recorded_actions()
            break

    session.load_state(arena_blob)
    if won_actions is None:
        raise RuntimeError(f"Moldorm fight failed across all wait offsets from {session.snapshot()}")
    session.step_actions(won_actions, reason="moldorm_fight")

    # Clear Heart Container dialogue, pick up Pendant of Wisdom ($F374 & 0x01), wait for warp to OW 0x03!
    advance_dialogue(session, max_frames=420, wait_for_text=90, reason="moldorm_heart_txt")
    if not (int(session.wram()[0xF374]) & PENDANT_WISDOM_MASK):
        spec = BeamSpec(
            indoors=True, room=0x0007,
            guide=((3840, 280), (3840, 260), (3840, 240)),
            chords=WALK_CHORDS, goal="pendant", goal_mask=PENDANT_WISDOM_MASK,
            chunk=4, width=80, per_cell=8, max_frames=480,
            jobs=min(jobs, MAX_WORKERS), smooth=False, settle_transition=False,
        )
        play_beam(session, spec, label="hera_pendant_pickup")

    idle, tap_a = chord("-"), chord("A")
    for k in range(1400):
        w = session.wram()
        mode, sub, indoors = int(w[0x0010]), int(w[0x0011]), bool(w[0x001B])
        if mode == 0x12 or int(w[0xF36D]) <= 0:
            raise RuntimeError("Link died during Tower of Hera pendant exit")
        if not indoors and mode == 0x09 and sub == 0 and int(w[0x008A]) == 0x03:
            break
        session.step(tap_a if (mode == 0x0E and sub == 2 and k % 4 == 0) else idle, reason="hera_pendant_exit")

    sm = read_ram_summary(session.env.get_ram())
    if (int(sm["pendants"]) & 0x07) != 0x07:
        raise RuntimeError(f"Tower of Hera ended without all 3 pendants: {sm}")
    return _make_slice_result(session, name=str(slice_path), leg_index=144, strategy="moldorm_clean", before=before, hp0=hp0)


def verify_c4_clean_replay(
    start_state: Path,
    actions: np.ndarray,
    *,
    save_end_state: Path | None = None,
) -> dict[str, Any]:
    """Replay full C4 tape from ``desert_done_ow30.state`` -> ``hera_done_ow03.state`` with 0L/0W/0D."""
    env = make_alttp_env("DesertPalaceEntry")
    env.reset()
    env.em.set_state(gzip.decompress(start_state.read_bytes()))
    counters = {"state_loads": 0, "ram_writes": 0}
    restore = guard_clean_replay(env, counters)
    deaths = 0
    try:
        for row in np.asarray(actions, dtype=np.int8):
            env.step(row)
            w = env.data.memory.blocks[0x7E0000]
            if int(w[0x0010]) == 0x12 or int(w[0xF36D]) <= 0:
                deaths += 1
        summary = read_ram_summary(env.get_ram())
        if save_end_state is not None:
            save_end_state.parent.mkdir(parents=True, exist_ok=True)
            save_end_state.write_bytes(gzip.compress(bytes(env.em.get_state())))
    finally:
        restore()
        env.close()

    ok = (
        counters["state_loads"] == 0
        and counters["ram_writes"] == 0
        and deaths == 0
        and (not bool(summary["indoors"]))
        and int(summary["screen_id"]) == 0x03
        and bool(summary["has_control"])
        and int(summary["mirror"]) >= 1
        and int(summary["pearl"]) >= 1
        and (int(summary["pendants"]) & 0x07) == 0x07
        and int(summary["max_hp"]) >= 56
        and int(summary["hp"]) > 0
    )
    return {
        "ok": ok,
        "frames": int(len(actions)),
        "state_loads": counters["state_loads"],
        "ram_writes": counters["ram_writes"],
        "deaths": deaths,
        "summary": summary,
    }


def _save_hera_leg(session: ControllerSession, out_dir: Path, stem: str, res: SliceResult, records: dict[str, dict[str, Any]]) -> None:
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
        "pearl": res.summary["pearl"],
        "mirror": res.summary["mirror"],
        "pendants": f"0x{res.summary['pendants']:02X}",
    }
    records[stem] = rec
    loc = f"IN {rec['room_end']}" if res.indoors_end else f"OW {rec['screen_end']}"
    print(
        f"  OK {stem}: {res.strategy} {res.frames}f hp={rec['hp']}/{rec['max_hp']} end={loc} "
        f"xy=({rec['x']},{rec['y']}) keys={rec['keys']} bk={rec['big_key']} "
        f"pearl={rec['pearl']} pend={rec['pendants']}",
        flush=True,
    )


def run_hera(
    *,
    start_state: Path = DEFAULT_HERA_START_STATE,
    dm_start_state: Path = DEFAULT_DM_START_STATE,
    resume_state: Path | None = None,
    out_dir: Path = DEFAULT_OUT_DIR,
    jobs: int = MAX_WORKERS,
    start_leg: int = 134,
    end_leg: int = 144,
) -> dict[str, Any]:
    """Run Tower of Hera legs ``start_leg..end_leg``, assemble ``c4_full.npz``, verify clean replay."""
    out_dir.mkdir(parents=True, exist_ok=True)
    workers = max(1, min(int(jobs), MAX_WORKERS))
    load_path = resume_state if resume_state is not None else start_state
    if not load_path.exists():
        raise FileNotFoundError(f"State not found: {load_path}")

    env = make_alttp_env("DesertPalaceEntry")
    env.reset()
    session = ControllerSession(env)
    session.load_state(gzip.decompress(load_path.read_bytes()))

    summary_path = out_dir / "summary.json"
    records: dict[str, dict[str, Any]] = {}
    for src_json in (out_dir / "dm_progress.json", summary_path):
        if src_json.exists():
            try:
                for item in json.loads(src_json.read_text(encoding="utf-8")).get("legs", []):
                    records[item["slice"]] = item
            except Exception:
                pass

    stopped_error: str | None = None
    try:
        # Legs 134..135: Lobby -> Basement -> Small Key -> Mirror back to Lobby (fmp 110..111)
        for leg_num, out_stem, fmp_name in (
            (134, "134_in_lw_r0077", "110_in_lw_r0077.json"),
            (135, "135_in_lw_r0087", "111_in_lw_r0087.json"),
        ):
            if leg_num < start_leg or leg_num > end_leg:
                continue
            print(f"[hera] leg {leg_num:03d} ({out_stem} via fmp/{fmp_name}) ...", flush=True)
            try:
                res = solve_tas_slice(session, FMP_SLICE_DIR / fmp_name, jobs=workers, allow_damage=True)
                _save_hera_leg(session, out_dir, out_stem, res, records)
            except Exception as exc:
                stopped_error = f"leg {leg_num:03d} ({out_stem}): {exc}"
                print(f"  FAIL {stopped_error}", flush=True)
                break

        # Leg 136: Lobby -> NW locked door -> Basement 0x0087 (3705, 4152)
        if stopped_error is None and start_leg <= 136 <= end_leg:
            print("[hera] leg 136 (136_in_lw_r0077 -> NW basement) ...", flush=True)
            try:
                res = play_hera_lobby_to_basement_nw(session, jobs=workers)
                _save_hera_leg(session, out_dir, "136_in_lw_r0077", res, records)
            except Exception as exc:
                stopped_error = f"leg 136 (136_in_lw_r0077): {exc}"
                print(f"  FAIL {stopped_error}", flush=True)

        # Leg 137: Basement tiles -> 4 torches (Lamp) -> Big Key -> Mirror -> Lobby 0x0077
        if stopped_error is None and start_leg <= 137 <= end_leg:
            print("[hera] leg 137 (137_in_lw_r0087 Big Key + Mirror) ...", flush=True)
            try:
                res = play_hera_basement_big_key(session, jobs=workers)
                _save_hera_leg(session, out_dir, "137_in_lw_r0087", res, records)
            except Exception as exc:
                stopped_error = f"leg 137 (137_in_lw_r0087): {exc}"
                print(f"  FAIL {stopped_error}", flush=True)

        # Legs 138..143: Upper Tower of Hera + Big Chest (Moon Pearl!) -> Boss Room 0x0007
        if stopped_error is None:
            for name in UPPER_HERA_SLICES:
                leg_num = int(name.split("_", 1)[0])
                if leg_num < start_leg or leg_num > end_leg:
                    continue
                stem = Path(name).stem
                print(f"[hera] leg {leg_num:03d} ({name}) ...", flush=True)
                try:
                    if leg_num == 139:
                        res = play_hera_2f_0031(session, jobs=workers)
                    elif leg_num == 140:
                        res = play_hera_3f_0027(session, jobs=workers)
                    else:
                        res = solve_tas_slice(session, DESERT_SLICE_DIR / name, jobs=workers, allow_damage=True)
                    _save_hera_leg(session, out_dir, stem, res, records)
                except Exception as exc:
                    stopped_error = f"leg {leg_num:03d} ({name}): {exc}"
                    print(f"  FAIL {stopped_error}", flush=True)
                    break

        # Leg 144: Moldorm + Heart Container + Pendant of Wisdom -> OW 0x03!
        if stopped_error is None and start_leg <= 144 <= end_leg:
            print("[hera] leg 144 (144_in_lw_r0007 Moldorm -> Pendant of Wisdom) ...", flush=True)
            try:
                res = play_hera_moldorm_boss(session, jobs=workers)
                _save_hera_leg(session, out_dir, "144_in_lw_r0007", res, records)
            except Exception as exc:
                stopped_error = f"leg 144 (144_in_lw_r0007): {exc}"
                print(f"  FAIL {stopped_error}", flush=True)
    finally:
        env.close()

    # Assemble full C4 tape if all legs are present and verify clean single-tape replay!
    replay_report: dict[str, Any] | None = None
    tapes: list[np.ndarray] = []
    missing = [st for st in C4_ORDERED_STEMS if not (out_dir / f"{st}.npz").exists()]
    if not missing:
        for st in C4_ORDERED_STEMS:
            with np.load(out_dir / f"{st}.npz") as data:
                tapes.append(np.asarray(data["actions"], dtype=np.int8))
        combined = np.concatenate(tapes, axis=0)
        np.savez_compressed(out_dir / "c4_full.npz", actions=combined)
        replay_report = verify_c4_clean_replay(
            dm_start_state,
            combined,
            save_end_state=out_dir / "hera_done_ow03.state",
        )
        sm = replay_report["summary"]
        print(
            f"[c4_hera] FULL CLEAN REPLAY: ok={replay_report['ok']} frames={replay_report['frames']} "
            f"loads={replay_report['state_loads']} writes={replay_report['ram_writes']} deaths={replay_report['deaths']} "
            f"end={'IN' if sm['indoors'] else 'OW'} 0x{sm['screen_id']:02X} xy=({sm['x']},{sm['y']}) "
            f"hp={sm['hp']}/{sm['max_hp']} mirror={sm['mirror']} pearl={sm['pearl']} pend=0x{sm['pendants']:02X}",
            flush=True,
        )

    ordered = [records[st] for st in C4_ORDERED_STEMS if st in records]
    report = {
        "start_state": str(dm_start_state),
        "legs_cleared": len(ordered),
        "missing_stems": missing,
        "legs": ordered,
        "stopped_error": stopped_error,
        "clean_replay": replay_report,
    }
    summary_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _main() -> None:
    parser = argparse.ArgumentParser(description="Run Tower of Hera (C4 Part 2) legs 134..144.")
    parser.add_argument("--start-state", type=Path, default=DEFAULT_HERA_START_STATE)
    parser.add_argument("--dm-start-state", type=Path, default=DEFAULT_DM_START_STATE)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--jobs", type=int, default=MAX_WORKERS)
    parser.add_argument("--start-leg", type=int, default=134)
    parser.add_argument("--end-leg", type=int, default=144)
    args = parser.parse_args()
    run_hera(
        start_state=args.start_state,
        dm_start_state=args.dm_start_state,
        resume_state=args.resume,
        out_dir=args.out_dir,
        jobs=min(args.jobs, MAX_WORKERS),
        start_leg=args.start_leg,
        end_leg=args.end_leg,
    )


if __name__ == "__main__":
    _main()
