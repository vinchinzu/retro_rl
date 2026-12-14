"""Overworld C2 -> Pegasus Boots -> Book of Mudora -> Desert Palace Entry.

Chains cleanly from the audited Eastern Palace exit checkpoint (``OW 0x1E``,
``(3920, 1579)``, Pendant of Courage) through:
1. ``play_ow_to_sahasrahla``: ``OW 0x1E -> IN 0x0105`` (Sahasrahla's Hut)
2. ``play_sahasrahla_boots``: Talk to Sahasrahla -> Pegasus Boots -> ``OW 0x1E``
3. ``play_sahasrahla_to_library``: ``OW 0x1E .. 0x29 -> IN 0x0107`` (Library)
4. ``play_library_book``: Dash-bonk shelf -> Book of Mudora -> ``OW 0x29``
5. ``play_library_to_desert``: ``OW 0x29 -> 0x2A -> .. -> 0x30`` (Desert)
6. ``play_desert_tablet_entry``: Equip Book -> pray at tablet -> ``IN 0x0084``

Zero RAM writes; all search lookahead restores stay inside planning helpers.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from alttp.paths import GAME_DIR
from alttp.primitives import select_y_item
from alttp.ram import ABILITY_DASH, LINK_ABILITY
from alttp.routes.light_world.tas_runner import save_checkpoint_state, solve_tas_slice
from alttp.routes.runtime import ControllerSession, make_alttp_env
from alttp.routes.skills.beam import BeamSpec, DASH_CHORDS, _features, chord, play_beam
from alttp.splice.assemble import guard_clean_replay, read_ram_summary

SLICE_DIR = GAME_DIR / "tas" / "slices" / "cal_statue_100"
RECORDING_DIR = GAME_DIR / "recordings" / "c2_to_desert"
START_STATE = GAME_DIR / "recordings" / "review" / "v1_c2_eastern_clean" / "leg_c2_ep_16_c8_armos_to_ow1e_leave.state"
DEFAULT_JOBS = 12  # capped <= 14 for shared 32-core box

ADDR_BOOTS = 0xF355
ADDR_BOOK = 0xF34E
ADDR_PENDANTS = 0xF374
ADDR_HP = 0xF36D
ADDR_HUD_ITEM = 0x0202

SAHASRAHLA_TO_LIBRARY_SLICES: tuple[str, ...] = (
    "061_ow_lw_s1e.json", "062_ow_lw_s2e.json", "063_ow_lw_s2d.json",
    "064_ow_lw_s2c.json", "065_ow_lw_s2b.json", "066_ow_lw_s33.json",
    "067_ow_lw_s32.json", "068_ow_lw_s2a.json", "069_ow_lw_s29.json",
)
LIBRARY_TO_DESERT_TAIL_SLICES: tuple[str, ...] = (
    "076_ow_lw_s2a.json", "077_ow_lw_s32.json", "078_ow_lw_s33.json",
    "079_ow_lw_s2b.json", "080_ow_lw_s2c.json", "081_ow_lw_s34.json",
    "082_ow_lw_s33.json", "083_ow_lw_s3b.json", "084_ow_lw_s3a.json",
)

_LIB_EXIT_TO_2A_GUIDE: tuple[tuple[int, int], ...] = (
    (632, 2682), (616, 2708), (616, 2757), (624, 2780), (624, 2900),
    (640, 2920), (688, 2926), (688, 2950), (704, 2968), (1038, 2975),
)
_DASH_EXTRA_CHORDS: tuple[str, ...] = ("U+A", "D+A", "L+A", "R+A")


# ---------------------------------------------------------------- session glue
class _SessionCompat:
    """Adapter ensuring ``_LegSession`` exposes ``recorded_actions()``."""

    def __init__(self, session: Any) -> None:
        self._s = session

    def recorded_actions(self) -> np.ndarray:
        fn = getattr(self._s, "recorded_actions", None)
        if callable(fn):
            return fn()
        acts = getattr(self._s, "actions", ())
        if isinstance(acts, np.ndarray):
            return acts
        if not acts:
            return np.zeros((0, 12), dtype=np.int8)
        return np.stack(acts, axis=0).astype(np.int8, copy=True)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._s, name)


class _SessionEnvProxy:
    """Proxy forwarding ``env.step()`` to ``session.step()`` for primitives."""

    def __init__(self, session: Any, reason: str = "c2_to_desert") -> None:
        self._session = session
        self._env = session.env
        self._reason = reason

    def step(self, action: Any) -> Any:
        return self._session.step(action, reason=self._reason)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._env, name)


def _compat(session: Any) -> Any:
    return session if hasattr(session, "recorded_actions") else _SessionCompat(session)


def load_state_file(path: Path | str) -> bytes:
    """Read a raw or gzip-compressed ``stable-retro`` ``.state`` checkpoint."""
    raw = Path(path).read_bytes()
    return gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw


def _hold(session: Any, text: str, count: int, reason: str) -> None:
    act = chord(text)
    for _ in range(count):
        session.step(act, reason=reason)


def _walk_to(
    session: Any,
    tx: int,
    ty: int,
    *,
    mode: int = 0x07,
    tol: int = 2,
    max_frames: int = 240,
    reason: str = "walk",
) -> None:
    for _ in range(max_frames):
        f = _features(session.env)
        if f["mode"] == 0x12 or f["hp"] <= 0:
            raise RuntimeError(f"{reason}: Link died")
        if f["mode"] != mode or f["sub"] != 0:
            session.step(chord("-"), reason=f"{reason}_wait")
            continue
        dx, dy = tx - f["x"], ty - f["y"]
        if abs(dx) <= tol and abs(dy) <= tol:
            return
        btn = ("D" if dy > 0 else "U") if abs(dy) > tol else ""
        if abs(dx) > tol:
            btn += ("+" if btn else "") + ("R" if dx > 0 else "L")
        session.step(chord(btn or "-"), reason=reason)


def _exit_indoor_south(
    session: Any,
    door_x: int,
    want_screen: int,
    *,
    max_frames: int = 480,
    reason: str = "exit_south",
) -> None:
    """Align to ``door_x``, walk south out the doorway, and settle on ``want_screen``."""
    idle = chord("-")
    for _ in range(max_frames):
        f = _features(session.env)
        if f["mode"] == 0x12 or f["hp"] <= 0:
            raise RuntimeError(f"{reason}: Link died")
        if not f["indoors"] and f["mode"] == 0x09 and f["sub"] == 0 and f["screen"] == want_screen:
            return
        if f["indoors"] and f["mode"] == 0x07 and f["sub"] == 0:
            dx = door_x - f["x"]
            if abs(dx) > 4:
                btn = "D+R" if dx > 0 else "D+L"
            else:
                btn = "D"
            session.step(chord(btn), reason=reason)
        else:
            session.step(idle, reason=f"{reason}_trans")
    raise TimeoutError(f"{reason}: did not reach OW screen 0x{want_screen:02X}")


def _settle_dialogue_until(
    session: Any,
    predicate: Any,
    *,
    max_frames: int = 2400,
    reason: str = "dialogue",
) -> None:
    """Advance USA/JP dialogue boxes (``mode == 0x0E``) until ``predicate(ram)`` holds."""
    tap_a, tap_b, idle = chord("A"), chord("B"), chord("-")
    for k in range(max_frames):
        ram = session.wram()
        mode, sub, hp = int(ram[0x0010]), int(ram[0x0011]), int(ram[ADDR_HP])
        if mode == 0x12 or hp <= 0:
            raise RuntimeError(f"{reason}: Link died during dialogue")
        if predicate(ram):
            return
        if mode == 0x0E and sub == 2:
            act = tap_a if k % 4 == 0 else (tap_b if k % 4 == 2 else idle)
        else:
            act = idle
        session.step(act, reason=reason)
    raise TimeoutError(f"{reason}: dialogue did not complete in {max_frames}f")


# ---------------------------------------------------------------- section 1..6
def play_ow_to_sahasrahla(
    session: Any,
    *,
    jobs: int = DEFAULT_JOBS,
) -> None:
    """Section 1: ``OW 0x1E (3920, 1579) -> IN 0x0105`` (Sahasrahla's Hut)."""
    s = _compat(session)
    solve_tas_slice(
        s,
        SLICE_DIR / "059_ow_lw_s1e.json",
        jobs=min(jobs, DEFAULT_JOBS),
        allow_damage=False,
    )
    f = _features(s.env)
    if not (f["indoors"] and f["room"] == 0x0105 and f["mode"] == 0x07 and f["sub"] == 0):
        raise RuntimeError(f"play_ow_to_sahasrahla ended at unexpected state: {f}")


def play_sahasrahla_boots(session: Any) -> None:
    """Section 2: Inside ``IN 0x0105`` -> talk to Sahasrahla -> Pegasus Boots -> ``OW 0x1E``."""
    s = _compat(session)
    # Walk up from door (2680, 8664) to Sahasrahla's interaction point (~2688, 8591).
    _walk_to(s, 2688, 8594, tol=3, max_frames=120, reason="sahasrahla_approach")
    # Press U+A to initiate conversation (retry briefly until mode == 0x0E).
    for k in range(60):
        f = _features(s.env)
        if f["mode"] == 0x0E:
            break
        s.step(chord("U+A") if k % 6 < 2 else chord("U"), reason="sahasrahla_talk")
    else:
        raise RuntimeError(f"Failed to start Sahasrahla dialogue at {_features(s.env)}")

    # Advance through all USA dialogue + Boots hold-up fanfare + follow-up text
    # until Pegasus Boots are granted AND gameplay control cleanly returns.
    def _got_boots_and_ready(ram: bytes) -> bool:
        return (
            int(ram[ADDR_BOOTS]) >= 1
            and (int(ram[LINK_ABILITY]) & ABILITY_DASH) != 0
            and int(ram[0x0010]) == 0x07
            and int(ram[0x0011]) == 0
            and int(ram[0x005D]) == 0
        )

    _settle_dialogue_until(s, _got_boots_and_ready, max_frames=3600, reason="sahasrahla_boots_text")

    # Walk straight south out Sahasrahla's front door to OW 0x1E (3312, 1851).
    _exit_indoor_south(s, door_x=2680, want_screen=0x1E, max_frames=360, reason="sahasrahla_exit")


def play_sahasrahla_to_library(
    session: Any,
    *,
    jobs: int = DEFAULT_JOBS,
    save_dir: Path | None = None,
) -> None:
    """Section 3: ``OW 0x1E -> .. -> OW 0x29 -> IN 0x0107`` (Kakariko Library)."""
    s = _compat(session)
    for slice_name in SAHASRAHLA_TO_LIBRARY_SLICES:
        res = solve_tas_slice(
            s,
            SLICE_DIR / slice_name,
            jobs=min(jobs, DEFAULT_JOBS),
            extra_chords=_DASH_EXTRA_CHORDS,
            allow_damage=True,
        )
        if save_dir is not None:
            stem = Path(slice_name).stem
            np.savez_compressed(save_dir / f"sub_{stem}.npz", actions=res.actions)
            save_checkpoint_state(s, save_dir / f"sub_{stem}.state")
    f = _features(s.env)
    if not (f["indoors"] and f["room"] == 0x0107 and f["mode"] == 0x07 and f["sub"] == 0):
        raise RuntimeError(f"play_sahasrahla_to_library ended at unexpected state: {f}")


def play_library_book(session: Any) -> None:
    """Section 4: Inside ``IN 0x0107`` -> dash-bonk shelf -> Book of Mudora -> ``OW 0x29``."""
    s = _compat(session)
    # 1. Line up directly below the bookshelf (x=3656, y=8636), face UP, and dash-bonk it.
    _walk_to(s, 3656, 8636, tol=2, max_frames=120, reason="library_lineup")
    _hold(s, "U", 4, "library_face_shelf")
    bonked = False
    for _ in range(120):
        f = _features(s.env)
        if f["state"] == 2:  # bonk recoil -> Book of Mudora falls from shelf
            bonked = True
            break
        s.step(chord("A"), reason="library_dash_bonk")
    if not bonked:
        raise RuntimeError(f"Library bookshelf bonk did not trigger at {_features(s.env)}")
    for _ in range(60):
        if _features(s.env)["state"] == 0:
            break
        s.step(chord("-"), reason="library_bonk_recover")

    # 2. Walk around the right side of the shelf and grab the fallen Book at (3636, 8504).
    _walk_to(s, 3672, 8616, tol=3, max_frames=60, reason="library_aisle")
    _walk_to(s, 3672, 8504, tol=3, max_frames=180, reason="library_north")
    _walk_to(s, 3636, 8504, tol=4, max_frames=120, reason="library_grab")

    def _got_book_and_ready(ram: bytes) -> bool:
        return (
            int(ram[ADDR_BOOK]) >= 1
            and int(ram[0x0010]) == 0x07
            and int(ram[0x0011]) == 0
            and int(ram[0x005D]) == 0
        )

    _settle_dialogue_until(s, _got_book_and_ready, max_frames=600, reason="library_book_text")

    # 3. Walk back around the shelf and south out the Library door to OW 0x29.
    _walk_to(s, 3674, 8504, tol=4, max_frames=120, reason="library_out_1")
    _walk_to(s, 3674, 8640, tol=4, max_frames=180, reason="library_out_2")
    _walk_to(s, 3704, 8656, tol=4, max_frames=120, reason="library_out_3")
    _exit_indoor_south(s, door_x=3704, want_screen=0x29, max_frames=360, reason="library_exit")


def play_library_to_desert(
    session: Any,
    *,
    jobs: int = DEFAULT_JOBS,
    save_dir: Path | None = None,
) -> None:
    """Section 5: ``OW 0x29 (632, 2682) -> 0x2A -> .. -> OW 0x30`` (Desert of Mystery)."""
    s = _compat(session)
    w = min(jobs, DEFAULT_JOBS)
    # Skip 100% Kakariko Cave detour (071..074): go directly east OW 0x29 -> OW 0x2A!
    spec_29 = BeamSpec(
        indoors=False,
        screen=0x29,
        guide=_LIB_EXIT_TO_2A_GUIDE,
        chords=DASH_CHORDS,
        goal="screen_exit",
        goal_screen=0x2A,
        chunk=6,
        width=96,
        per_cell=8,
        tube=112.0,
        hp_weight=25.0,
        max_frames=600,
        jobs=w,
        smooth=False,
    )
    play_beam(s, spec_29, label="ow_29_to_2a")
    if save_dir is not None:
        save_checkpoint_state(s, save_dir / "sub_ow29_to_2a.state")

    for slice_name in LIBRARY_TO_DESERT_TAIL_SLICES:
        res = solve_tas_slice(
            s,
            SLICE_DIR / slice_name,
            jobs=w,
            extra_chords=_DASH_EXTRA_CHORDS,
            allow_damage=True,
        )
        if save_dir is not None:
            stem = Path(slice_name).stem
            np.savez_compressed(save_dir / f"sub_{stem}.npz", actions=res.actions)
            save_checkpoint_state(s, save_dir / f"sub_{stem}.state")

    f = _features(s.env)
    if not ((not f["indoors"]) and f["screen"] == 0x30 and f["mode"] == 0x09 and f["sub"] == 0):
        raise RuntimeError(f"play_library_to_desert ended at unexpected state: {f}")


def play_desert_tablet_entry(
    session: Any,
    *,
    jobs: int = DEFAULT_JOBS,
) -> None:
    """Section 6: ``OW 0x30`` -> tablet -> Book prayer -> Desert Palace ``IN 0x0084``."""
    _ = jobs
    s = _compat(session)

    # 1. Cross Desert of Mystery cleanly via Pegasus dashes along the TAS lane:
    #    (992, 3977) -> west to (280, 3977) -> north to (272, 3596) -> stairs to (288, 3480).
    for _ in range(30):
        if _features(s.env)["y"] >= 3976:
            break
        s.step(chord("D"), reason="desert_lane_y")
    _hold(s, "L", 3, "desert_face_west")
    for _ in range(300):
        f = _features(s.env)
        if f["x"] <= 280 or f["state"] == 2:
            break
        s.step(chord("A"), reason="desert_dash_west")
    for _ in range(40):
        dx = 272 - _features(s.env)["x"]
        if abs(dx) <= 2:
            break
        s.step(chord("R" if dx > 0 else "L"), reason="desert_lane_x")
    _hold(s, "U", 3, "desert_face_north")
    for _ in range(240):
        f = _features(s.env)
        if f["y"] <= 3596 or f["state"] == 2:
            break
        s.step(chord("A"), reason="desert_dash_north")
    _walk_to(s, 288, 3571, mode=0x09, tol=2, max_frames=180, reason="desert_stairs_1")
    _walk_to(s, 288, 3480, mode=0x09, tol=2, max_frames=180, reason="desert_stairs_2")

    # 2. Face UP at the Mudora tablet and equip Book of Mudora on Y cleanly.
    _hold(s, "U", 4, "desert_face_tablet")
    _hold(s, "-", 2, "desert_settle_before_menu")
    if int(s.wram()[ADDR_HUD_ITEM]) != 0x0F:
        res = select_y_item(_SessionEnvProxy(s, reason="equip_book"), "book")
        if not res.ok:
            raise RuntimeError(f"Failed to equip Book of Mudora: {res.reason}")

    # 3. Press Y facing UP at the tablet to read & start the prayer!
    for k in range(40):
        if _features(s.env)["mode"] == 0x0E:
            break
        s.step(chord("U+Y") if k % 6 < 2 else chord("U"), reason="desert_pray_trigger")
    else:
        raise RuntimeError(f"Book prayer did not trigger at {_features(s.env)}")

    # 4. Advance USA dialogue (sub=2) and Hylian tablet translation box (sub=5),
    #    wait for the 3 statues to part, then slip around the left edge of the
    #    tablet (x=280) and walk north along x=296 into Desert Palace Lobby 0x0084.
    tap_a, tap_b, idle = chord("A"), chord("B"), chord("-")
    saw_prayer = False
    for k in range(1800):
        ram = s.wram()
        mode, sub, hp = int(ram[0x0010]), int(ram[0x0011]), int(ram[ADDR_HP])
        indoors = bool(ram[0x001B])
        room = int(ram[0x00A0]) | (int(ram[0x00A1]) << 8)
        if mode == 0x12 or hp <= 0:
            raise RuntimeError("Link died during Desert Palace statue opening")
        if indoors and room == 0x0084 and mode == 0x07 and sub == 0:
            return
        if mode == 0x0E and sub in (2, 5):
            if sub == 5:
                saw_prayer = True
            act = tap_a if k % 4 == 0 else (tap_b if k % 4 == 2 else idle)
        elif not indoors and mode == 0x09 and sub == 0 and saw_prayer:
            f = _features(s.env)
            target_x = 280 if f["y"] > 3430 else 296
            dx = target_x - f["x"]
            act = chord("U+R" if dx > 0 else "U+L") if abs(dx) > 3 else chord("U")
        else:
            act = idle
        s.step(act, reason="desert_statues_enter")

    raise TimeoutError(f"Did not enter Desert Palace 0x0084; ended at {_features(s.env)}")


# ---------------------------------------------------------------- runner/verify
def verify_c2_to_desert_replay(
    actions: np.ndarray,
    *,
    start_state: Path = START_STATE,
    save_final_state: Path | None = None,
) -> dict[str, Any]:
    """Replay full tape from ``start_state`` under ``guard_clean_replay``."""
    env = make_alttp_env("NONE")
    env.reset()
    env.em.set_state(load_state_file(start_state))
    counters = {"state_loads": 0, "ram_writes": 0}
    restore = guard_clean_replay(env, counters)
    deaths = 0
    min_hp = 255
    try:
        for row in np.asarray(actions, dtype=np.int8):
            env.step(row)
            ram = env.data.memory.blocks[0x7E0000]
            hp = int(ram[ADDR_HP])
            if hp < min_hp:
                min_hp = hp
            if int(ram[0x0010]) == 0x12 or hp <= 0:
                deaths += 1
        final_ram = env.get_ram()
        wram = env.data.memory.blocks[0x7E0000]
        summary = read_ram_summary(final_ram)
        summary["book"] = int(wram[ADDR_BOOK])
        summary["boots"] = int(wram[ADDR_BOOTS])
        summary["ability"] = int(wram[LINK_ABILITY])
        if save_final_state is not None:
            save_final_state.parent.mkdir(parents=True, exist_ok=True)
            save_final_state.write_bytes(gzip.compress(bytes(env.em.get_state()), compresslevel=6))
    finally:
        restore()
        env.close()

    checks = {
        "zero_state_loads": counters["state_loads"] == 0,
        "zero_ram_writes": counters["ram_writes"] == 0,
        "zero_deaths": deaths == 0,
        "indoors": bool(summary["indoors"]) is True,
        "room_0x0084": int(summary["room_id"]) == 0x0084,
        "has_control": bool(summary["has_control"]) is True,
        "boots_ge_1": int(summary["boots"]) >= 1,
        "ability_dash": (int(summary["ability"]) & ABILITY_DASH) != 0,
        "book_ge_1": int(summary["book"]) >= 1,
        "pendants_0x04": int(summary["pendants"]) == 0x04,
        "hp_ge_24": int(summary["hp"]) >= 24,
    }
    return {
        "ok": all(checks.values()), "checks": checks, "frames": int(len(actions)),
        "min_hp": int(min_hp), "state_loads": counters["state_loads"],
        "ram_writes": counters["ram_writes"], "deaths": deaths, "summary": summary,
    }


def run_c2_to_desert(
    *,
    out_dir: Path = RECORDING_DIR,
    start_state: Path = START_STATE,
    jobs: int = DEFAULT_JOBS,
    resume: bool = False,
) -> dict[str, Any]:
    """Execute all 6 sections, save per-section tapes/states, and verify full clean replay."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sections: tuple[tuple[str, Any], ...] = (
        ("01_ow1e_to_sahasrahla", lambda s: play_ow_to_sahasrahla(s, jobs=jobs)),
        ("02_sahasrahla_boots", play_sahasrahla_boots),
        ("03_sahasrahla_to_library", lambda s: play_sahasrahla_to_library(s, jobs=jobs, save_dir=out_dir)),
        ("04_library_book", play_library_book),
        ("05_library_to_desert", lambda s: play_library_to_desert(s, jobs=jobs, save_dir=out_dir)),
        ("06_desert_tablet_entry", lambda s: play_desert_tablet_entry(s, jobs=jobs)),
    )

    env = make_alttp_env("NONE")
    env.reset()
    session = ControllerSession(env)
    session.load_state(load_state_file(start_state))

    tapes: list[np.ndarray] = []
    leg_reports: list[dict[str, Any]] = []
    try:
        for name, fn in sections:
            npz_path = out_dir / f"{name}.npz"
            st_path = out_dir / f"{name}.state"
            if resume and npz_path.is_file() and st_path.is_file():
                acts = np.asarray(np.load(npz_path)["actions"], dtype=np.int8)
                session.load_state(load_state_file(st_path))
                print(f"[resume] {name}: {len(acts)}f", flush=True)
            else:
                before = session.frame_count
                print(f"[run]    {name} ...", flush=True)
                fn(session)
                acts = session.recorded_actions()[before:]
                np.savez_compressed(npz_path, actions=acts)
                save_checkpoint_state(session, st_path)
            wram = session.wram()
            rep = {
                "section": name, "frames": int(len(acts)), "indoors": bool(wram[0x001B]),
                "room_id": f"0x{(int(wram[0x00A0]) | (int(wram[0x00A1]) << 8)):04X}",
                "screen_id": f"0x{int(wram[0x008A]):02X}",
                "x": int(wram[0x0022]) | (int(wram[0x0023]) << 8),
                "y": int(wram[0x0020]) | (int(wram[0x0021]) << 8),
                "hp": int(wram[ADDR_HP]), "boots": int(wram[ADDR_BOOTS]),
                "book": int(wram[ADDR_BOOK]), "pendants": f"0x{int(wram[ADDR_PENDANTS]):02X}",
            }
            leg_reports.append(rep)
            tapes.append(acts)
            print(f"[done]   {name}: {rep}", flush=True)
    finally:
        env.close()

    full_actions = np.concatenate(tapes, axis=0) if tapes else np.zeros((0, 12), dtype=np.int8)
    full_npz = out_dir / "c2_to_desert_full.npz"
    final_state = out_dir / "desert_entry_0x84.state"
    np.savez_compressed(full_npz, actions=full_actions)

    print(f"[verify] Clean replay of {full_npz} ({len(full_actions)}f)...", flush=True)
    verification = verify_c2_to_desert_replay(full_actions, start_state=start_state, save_final_state=final_state)
    report = {
        "start_state": str(start_state), "full_npz": str(full_npz), "final_state": str(final_state),
        "total_frames": int(len(full_actions)), "sections": leg_reports, "verification": verification,
    }
    (out_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[verify] ok={verification['ok']} checks={verification['checks']}", flush=True)
    if not verification["ok"]:
        raise RuntimeError(f"Clean replay verification failed: {verification}")
    return report


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Run Clean C2 -> Boots -> Book -> Desert Palace Entry.")
    p.add_argument("--jobs", type=int, default=DEFAULT_JOBS, help="Parallel rollout workers (<=14).")
    p.add_argument("--resume", action="store_true", help="Reuse already-saved section checkpoints.")
    p.add_argument("--verify-only", action="store_true", help="Verify existing c2_to_desert_full.npz.")
    args = p.parse_args(argv)
    if args.verify_only:
        actions = np.asarray(np.load(RECORDING_DIR / "c2_to_desert_full.npz")["actions"], dtype=np.int8)
        res = verify_c2_to_desert_replay(actions, save_final_state=RECORDING_DIR / "desert_entry_0x84.state")
        print(json.dumps(res, indent=2))
        if not res["ok"]:
            raise SystemExit(1)
        return
    run_c2_to_desert(jobs=min(args.jobs, 14), resume=args.resume)


if __name__ == "__main__":
    main()
