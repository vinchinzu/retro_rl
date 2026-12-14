"""Eastern Palace (C2) Clean route skills (0xC9 -> Armos Knights -> OW 0x1E).

All skills operate strictly via SNES-12 inputs and read-only WRAM inspection
(zero RAM writes). Planning lookahead restores are confined to planning calls
(``play_beam``, ``PolicyGuard``, ``strike_if_safe``, arrow hit-check) and never
appear in the final concatenated button tape.

Every ``play_eastern_*`` callable accepts either
:class:`alttp.routes.runtime.ControllerSession` or
:class:`alttp.splice.route_policy._LegSession`.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from alttp.dungeon.bosses import armos_knights
from alttp.paths import GAME_DIR
from alttp.primitives import active_ancillae, active_sprites, select_y_item
from alttp.rollout import PlannedPress, PolicyGuard, strike_if_safe
from alttp.routes.skills.beam import BeamSpec, WALK_CHORDS, _features, chord, play_beam
from alttp.routes.skills.tas_follow import TasLeg, pad_action

SLICE_DIR = GAME_DIR / "tas" / "slices" / "cal_statue_100"
RECORDING_DIR = GAME_DIR / "recordings" / "eastern_c2"
DEFAULT_JOBS = 14


# ---------------------------------------------------------------- helpers
class _SessionCompat:
    """Adapter ensuring ``_LegSession`` exposes ``recorded_actions()`` for ``play_beam``."""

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
    """Proxy forwarding ``env.step()`` to ``session.step()`` while keeping ``em`` direct.

    Used with :func:`alttp.primitives.select_y_item` and
    :func:`alttp.dungeon.bosses.armos_knights.finish_palace` so live steps are
    recorded cleanly while ``PolicyGuard`` / ``strike_if_safe`` lookaheads via
    ``em.step()`` are never recorded.
    """

    def __init__(self, session: Any, reason: str = "eastern") -> None:
        self._session, self._env, self._reason = session, session.env, reason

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


def save_state_file(path: Path | str, blob: bytes) -> None:
    """Write a gzip-compressed ``stable-retro`` ``.state`` checkpoint."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(gzip.compress(blob, compresslevel=6))


def load_slice_pads(slice_name: str, *, slice_dir: Path = SLICE_DIR) -> list[np.ndarray]:
    """Decode LSB-12 joypad words from a ``cal_statue_100`` slice into SNES-12 rows."""
    data = json.loads((slice_dir / slice_name).read_text(encoding="utf-8"))
    pi = data["fields"].index("pad")
    return [pad_action(tuple((int(fr[pi]) >> i) & 1 for i in range(12))) for fr in data["frames"]]


def load_cal_tas_leg(slice_name: str, *, slice_dir: Path = SLICE_DIR) -> TasLeg:
    """Load a ``cal_statue_100`` JSON slice into :class:`TasLeg` with LSB-12 pad decoding."""
    data = json.loads((slice_dir / slice_name).read_text(encoding="utf-8"))
    fields, pi = list(data["fields"]), data["fields"].index("pad")
    rows = [{**dict(zip(fields, fr)), "pad": tuple((int(fr[pi]) >> i) & 1 for i in range(12))} for fr in data["frames"]]
    return TasLeg.from_rows(rows, indoors=data.get("indoors"), room_id=data.get("room_id"), screen_id=data.get("screen_id"))


def _make_guard(env: Any, *, horizon: int = 10, reach: int = 28) -> tuple[PlannedPress, PolicyGuard]:
    holder = PlannedPress()
    guard = PolicyGuard(holder, horizon=horizon, detours=(4, 8), directions=("UP", "DOWN", "LEFT", "RIGHT"), reach=reach)
    guard.bind_env(env)
    return holder, guard


def _hold(session: Any, text: str, count: int, reason: str) -> None:
    act = chord(text)
    for _ in range(count):
        session.step(act, reason=reason)


def _settle_room(session: Any, want_room: int, *, max_frames: int = 120, reason: str = "settle") -> None:
    idle = chord("-")
    for _ in range(max_frames):
        f = _features(session.env)
        if f["room"] == want_room and f["mode"] == 0x07 and f["sub"] == 0:
            return
        session.step(idle, reason=reason)


def _towards_button(dx: float, dy: float) -> str:
    return ("RIGHT" if dx > 0 else "LEFT") if abs(dx) >= abs(dy) else ("DOWN" if dy > 0 else "UP")


def _try_sword_strike(session: Any, env: Any, target: Any, dx: int, dy: int, reason: str) -> bool:
    if max(abs(dx), abs(dy)) <= 32 and (int(target.hit_timer) & 0x80) == 0:
        face = ("R" if dx > 0 else "L") if abs(dx) >= abs(dy) else ("D" if dy > 0 else "U")
        session.step(chord(face), reason=f"{reason}_face")
        script = strike_if_safe(env, int(target.slot))
        if script:
            for act in script:
                session.step(act.action, reason=f"{reason}_strike")
            return True
    return False


def _play_slice_until_room(
    session: Any, slice_name: str, want_room: int, reason: str,
    *, wait_frames: int = 0, settle_frames: int = 90,
) -> None:
    if wait_frames > 0:
        _hold(session, "-", wait_frames, f"{reason}_wait")
    for act in load_slice_pads(slice_name):
        session.step(act, reason=reason)
        f = _features(session.env)
        if f["room"] == want_room and f["mode"] == 0x07 and f["sub"] == 0:
            return
    _settle_room(session, want_room, max_frames=settle_frames, reason=f"{reason}_settle")


def _walk_to(
    session: Any, tx: int, ty: int, *, limit: int = 160, tol: int = 3,
    guard: PolicyGuard | None = None, holder: PlannedPress | None = None,
    stop_room: int | None = None, reason: str = "walk",
) -> None:
    for _ in range(limit):
        f = _features(session.env)
        if stop_room is not None and f["room"] == stop_room and f["mode"] == 0x07 and f["sub"] == 0:
            return
        if f["mode"] != 0x07 or f["sub"] != 0:
            session.step(chord("-"), reason=f"{reason}_t")
            continue
        dx, dy = tx - f["x"], ty - f["y"]
        if abs(dx) <= tol and abs(dy) <= tol:
            return
        if guard is not None and holder is not None:
            holder.button = _towards_button(dx, dy)
            session.step(guard.step(session.snapshot(refresh=True)).action, reason=reason)
        else:
            btn = ("D" if dy > 0 else "U") if abs(dy) > 1 else ""
            if abs(dx) > 1:
                btn += ("+" if btn else "") + ("R" if dx > 0 else "L")
            session.step(chord(btn or "-"), reason=reason)


def _walk_waypoints(
    session: Any, wps: Sequence[tuple[int, int]], *, want_room: int,
    max_frames: int = 700, pot_clear_before_wp: int = 0, reason: str = "wps",
) -> None:
    wi, stuck, prev_xy = 0, 0, (0, 0)
    for _ in range(max_frames):
        f = _features(session.env)
        if f["room"] == want_room and f["mode"] == 0x07 and f["sub"] == 0:
            return
        if f["mode"] != 0x07 or f["sub"] != 0:
            session.step(chord("-"), reason=f"{reason}_trans")
            continue
        cur_xy = (round(f["x"]), round(f["y"]))
        stuck = stuck + 1 if cur_xy == prev_xy else 0
        prev_xy = cur_xy
        if stuck >= 12 and wi < pot_clear_before_wp:
            for b, n in (("A", 4), ("-", 18), ("A", 4)):
                _hold(session, b, n, f"{reason}_pot")
            stuck = 0
            continue
        wx, wy = wps[min(wi, len(wps) - 1)]
        dx, dy = wx - f["x"], wy - f["y"]
        if abs(dx) <= 6 and abs(dy) <= 6 and wi < len(wps) - 1:
            wi += 1
            wx, wy = wps[wi]
            dx, dy = wx - f["x"], wy - f["y"]
        btn = ("D" if dy > 0 else "U") if abs(dy) > 3 else ""
        if abs(dx) > 3:
            btn += ("+" if btn else "") + ("R" if dx > 0 else "L")
        session.step(chord(btn or "U"), reason=reason)


def _mash_chest_text(session: Any, *, min_frames: int = 80, max_frames: int = 320, reason: str = "text") -> None:
    for k in range(max_frames):
        f = _features(session.env)
        if k > min_frames and f["mode"] == 0x07 and f["sub"] == 0 and f["state"] == 0:
            return
        act = chord("A") if (f["mode"] == 0x0E and k % 6 == 0) else chord("-")
        session.step(act, reason=reason)


def _arrow_will_hit(env: Any, slot: int, face: str, horizon: int = 28) -> bool:
    """Short planning rollout verifying an arrow damages ``slot`` before shooting."""
    blob = bytes(env.em.get_state())
    r0 = env.data.memory.blocks[0x7E0000]
    hp0 = int(r0[0x0E50 + slot])
    lhp0 = int(r0[0xF36D])
    try:
        env.em.set_button_mask(chord(face), 0); env.em.step()
        env.em.set_button_mask(chord("Y"), 0); env.em.step()
        for k in range(horizon):
            env.em.set_button_mask(chord("-"), 0); env.em.step()
            r = env.data.memory.blocks[0x7E0000]
            if int(r[0xF36D]) < lhp0 and k < 10:
                return False
            if int(r[0x0DD0 + slot]) == 0 or int(r[0x0E50 + slot]) < hp0:
                return True
        return False
    finally:
        env.em.set_state(blob)


# ---------------------------------------------------------------- legs 01..16
def play_eastern_01_c9_to_b9(session: Any) -> None:
    """Leg 01: Eastern Palace lobby ``0xC9 -> 0xB9`` (floor switch + north door)."""
    _play_slice_until_room(session, "041_in_lw_r00c9.json", 0x00B9, "01_c9_to_b9")


def play_eastern_02_b9_to_a9(session: Any, *, jobs: int = DEFAULT_JOBS) -> None:
    """Leg 02: Cannonball Hall ``0xB9 -> 0xA9`` (pull wall switch + exit north)."""
    s = _compat(session)
    play_beam(s, BeamSpec(
        indoors=True, room=0x00B9,
        guide=((4856, 6104, 0), (4846, 6009, 0), (4872, 5960, 1), (4872, 5785, 1),
               (4710, 5768, 1), (4688, 5880, 1), (4688, 5944, 0), (5008, 5944, 0), (5008, 5928, 0)),
        chords=WALK_CHORDS, goal="region", goal_x=(5004, 5012), goal_y=(5926, 5932), goal_layer=0,
        chunk=6, width=110, per_cell=10, no_damage=True, max_frames=950, jobs=jobs, smooth=False, settle_transition=False,
    ), label="02a_b9_to_switch")
    _hold(s, "U", 8, "02_switch_face"); _hold(s, "A", 4, "02_switch_press"); _hold(s, "-", 56, "02_switch_wait")
    play_beam(s, BeamSpec(
        indoors=True, room=0x00B9,
        guide=((5008, 5928, 0), (4700, 5944, 0), (4688, 5880, 1), (4688, 5768, 1),
               (4808, 5765, 1), (4808, 5691, 0), (4856, 5691, 0), (4856, 5650, 0)),
        chords=WALK_CHORDS, goal="room_exit", goal_room=0x00A9,
        chunk=6, width=110, per_cell=10, no_damage=True, max_frames=900, jobs=jobs, smooth=False,
    ), label="02b_b9_exit")


def play_eastern_03_a9_to_a8(session: Any) -> None:
    """Leg 03: Main Hub ``0xA9 -> 0xA8`` (hit east pot switch, skip optional Map room)."""
    for act in load_slice_pads("043_in_lw_r00a9.json")[:335]:
        session.step(act, reason="03a_a9_switch")
    for btn, count in (("L", 35), ("D", 32), ("L", 215), ("U", 45), ("L", 35), ("U", 16), ("L", 60)):
        act = chord(btn)
        for _ in range(count):
            session.step(act, reason="03b_a9_west")
            f = _features(session.env)
            if f["room"] == 0x00A8 and f["mode"] == 0x07 and f["sub"] == 0:
                return
    if not (f["room"] == 0x00A8 and f["mode"] == 0x07 and f["sub"] == 0):
        _settle_room(session, 0x00A8, max_frames=120, reason="03_settle")


def play_eastern_04_a8_to_a9_l1(session: Any, *, jobs: int = DEFAULT_JOBS) -> None:
    """Leg 04: West Room ``0xA8 -> 0xA9 L1`` (clear SW Stalfos, skip optional Compass)."""
    s = _compat(session)
    env = s.env
    play_beam(
        s,
        BeamSpec(
            indoors=True, room=0x00A8,
            guide=((4568, 5368, 0), (4552, 5410, 0), (4416, 5432, 0), (4408, 5479, 0), (4390, 5496, 0), (4290, 5496, 0)),
            chords=WALK_CHORDS, goal="region", goal_x=(4270, 4315), goal_y=(5484, 5508), goal_layer=0,
            chunk=6, width=110, per_cell=10, no_damage=True, max_frames=500, jobs=jobs,
            smooth=False, settle_transition=False,
        ),
        label="04a_a8_enter_sw",
    )
    for _ in range(55):
        s.step(chord("L"), reason="04_spawn_sw")
        if _features(env)["enemy_hp"] >= 28 and _features(env)["x"] <= 4236:
            break

    holder, guard = _make_guard(env)
    for _ in range(900):
        f = _features(env)
        if f["shutter"] == 0:
            break
        snap = s.snapshot(refresh=True)
        if not snap.has_control:
            s.step(chord("-"), reason="04_wait")
            continue
        enemies = [e for e in active_sprites(env) if e.x < 4330 and e.y > 5410 and e.hp > 0 and e.sprite_type == 0xA7]
        if not enemies:
            s.step(chord("-"), reason="04_wait_en")
            continue
        target = min(enemies, key=lambda e: abs(e.x - snap.link_x) + abs(e.y - snap.link_y))
        dx, dy = int(target.x) - int(snap.link_x), int(target.y) - int(snap.link_y)
        if _try_sword_strike(s, env, target, dx, dy, "04"):
            continue
        holder.button = _towards_button(dx, dy)
        s.step(guard.step(snap).action, reason="04_chase")

    for _ in range(40):
        if _features(env)["sub"] == 0:
            break
        s.step(chord("-"), reason="04_shutter_wait")

    _walk_waypoints(
        s,
        (
            (4280, 5523), (4280, 5440), (4216, 5440),
            (4216, 5198), (4176, 5198), (4176, 5265),
            (4250, 5263), (4265, 5240), (4600, 5240),
        ),
        want_room=0x00A9, max_frames=1400, pot_clear_before_wp=3, reason="04_exit",
    )
    _settle_room(s, 0x00A9, max_frames=180, reason="04_settle")


def play_eastern_05_a9l1_to_aal1(session: Any) -> None:
    """Leg 05: Main Hub upper bridge ``0xA9 L1 -> 0xAA L1`` (+5 arrows pot)."""
    _play_slice_until_room(session, "047_in_lw_r00a9.json", 0x00AA, "05_a9l1_to_aal1")


def play_eastern_06_aal1_to_ba(session: Any) -> None:
    """Leg 06: East upper bridge ``0xAA L1 -> 0xBA L0`` (Dark Key Room entry)."""
    _play_slice_until_room(session, "048_in_lw_r00aa.json", 0x00BA, "06_aal1_to_ba")


def play_eastern_07_ba_to_b9(session: Any, *, jobs: int = DEFAULT_JOBS) -> None:
    """Leg 07: Dark Key Room ``0xBA -> 0xB9`` (pot Small Key + unlock west door)."""
    s = _compat(session)
    for act in load_slice_pads("049_in_lw_r00ba.json")[:400]:
        s.step(act, reason="07a_ba_in")
    play_beam(
        s,
        BeamSpec(
            indoors=True, room=0x00BA,
            guide=((5438, 5741, 0), (5466, 5729, 0), (5556, 5719, 0)),
            chords=WALK_CHORDS + ("A", "R+A", "U+A"),
            goal="key",
            chunk=6, width=100, per_cell=10, no_damage=True, max_frames=300, jobs=jobs,
            smooth=False, settle_transition=False,
        ),
        label="07b_ba_key",
    )
    play_beam(
        s,
        BeamSpec(
            indoors=True, room=0x00BA,
            guide=(
                (5556, 5719, 0), (5464, 5726, 0), (5424, 5751, 0), (5320, 5752, 0),
                (5304, 5808, 0), (5163, 5808, 0), (5160, 5760, 0), (5129, 5752, 0),
            ),
            chords=WALK_CHORDS,
            goal="room_exit", goal_room=0x00B9,
            chunk=6, width=100, per_cell=10, no_damage=True, max_frames=750, jobs=jobs,
            smooth=False,
        ),
        label="07c_ba_exit",
    )


def play_eastern_08_b9_to_b8(session: Any) -> None:
    """Leg 08: Cannonball Hall upper balcony ``0xB9 -> 0xB8`` (Big Key Room entry)."""
    _play_slice_until_room(session, "050_in_lw_r00b9.json", 0x00B8, "08_b9_to_b8")


def play_eastern_09_b8_to_a8(session: Any) -> None:
    """Leg 09: Big Key Room ``0xB8 -> 0xA8`` (heart pot, center switch, Big Key chest, north door)."""
    env = session.env
    for act in load_slice_pads("051_in_lw_r00b8.json")[:95]:
        session.step(act, reason="09_in")
    for btn, count in (("D", 45), ("A", 4), ("-", 22), ("D", 25), ("A", 4), ("-", 10), ("U", 60), ("L", 22)):
        _hold(session, btn, count, "09_heart")
    # Brief anti-fairy iframe window to complete 18f center-pot lift cleanly
    for _ in range(30):
        f = _features(env)
        if f["iframes"] > 20 and f["knockback"] == 0:
            break
        session.step(chord("D" if f["iframes"] == 0 else "-"), reason="09_ifr")
    _walk_to(session, 4479, 5816, limit=25, tol=2, reason="09_pos")
    for btn, count in (("D", 2), ("A", 4), ("-", 22), ("D", 14), ("A", 4), ("-", 8), ("D", 6)):
        _hold(session, btn, count, "09_switch")
    for step in range(95):
        f = _features(env)
        if f["big_key"] & 0x2000:
            break
        if f["knockback"] > 0:
            session.step(chord("-"), reason="09_kb")
            continue
        dx = 4474 - f["x"]
        if abs(dx) <= 6 and f["y"] <= 5772:
            session.step(chord("U+A" if step % 2 == 0 else "U"), reason="09_open")
        else:
            session.step(chord("U" + ("+R" if dx > 3 else "+L" if dx < -3 else "")), reason="09_to_chest")
    _mash_chest_text(session, min_frames=80, max_frames=240, reason="09_text")
    _walk_waypoints(
        session,
        ((4472, 5808), (4416, 5808), (4416, 5682), (4472, 5682), (4472, 5630)),
        want_room=0x00A8, max_frames=450, reason="09_exit",
    )


def play_eastern_10_a8_to_a9l1(session: Any) -> None:
    """Leg 10: West Room south-to-upper stairs ``0xA8 -> 0xA9 L1``."""
    _play_slice_until_room(session, "052_in_lw_r00a8.json", 0x00A9, "10_a8_to_a9l1")


def play_eastern_11_a9l1_bow_to_99(session: Any, *, jobs: int = DEFAULT_JOBS) -> None:
    """Leg 11: Main Hub ``0xA9 L1 -> 0x99`` (Big Chest Bow, equip Bow on Y, north Big Key door)."""
    s = _compat(session)
    play_beam(
        s,
        BeamSpec(
            indoors=True, room=0x00A9,
            guide=((4656, 5240, 1), (4747, 5240, 1), (4752, 5386, 1), (4846, 5386, 1), (4846, 5344, 1)),
            chords=WALK_CHORDS + ("A", "U+A"),
            goal="item", goal_words=((0xF340, 0x03, 1),),
            chunk=6, width=100, per_cell=10, no_damage=True, max_frames=450, jobs=jobs,
            smooth=False, settle_transition=False,
        ),
        label="11a_bow_chest",
    )
    _mash_chest_text(s, min_frames=100, max_frames=360, reason="11a_bow_text")
    picked = select_y_item(_SessionEnvProxy(s, "11_equip"), "bow")
    if not picked.ok:
        raise RuntimeError(f"11_equip: failed to equip bow ({picked.reason})")
    play_beam(
        s,
        BeamSpec(
            indoors=True, room=0x00A9,
            guide=(
                (4846, 5344, 1), (4840, 5392, 1), (4774, 5388, 1),
                (4774, 5263, 1), (4856, 5263, 1), (4856, 5210, 0), (4856, 5138, 0),
            ),
            chords=WALK_CHORDS,
            goal="room_exit", goal_room=0x0099,
            chunk=6, width=100, per_cell=10, no_damage=True, max_frames=550, jobs=jobs,
            smooth=False,
        ),
        label="11c_a9_to_99",
    )


def play_eastern_12_99_to_da(session: Any) -> None:
    """Leg 12: Dark Eyegore Room ``0x99 -> 0xDA`` (1-arrow Eyegore, Small Key, stairs to 2F)."""
    for act in load_slice_pads("054_in_lw_r0099.json")[:238]:
        session.step(act, reason="12_key")
    for btn, count in (("D", 3), ("L", 8), ("A", 4), ("-", 22), ("A", 4), ("-", 8), ("L", 40), ("U", 55)):
        act = chord(btn)
        for _ in range(count):
            session.step(act, reason="12_exit")
            f = _features(session.env)
            if f["room"] == 0x00DA and f["mode"] == 0x07 and f["sub"] == 0:
                return
    _settle_room(session, 0x00DA, max_frames=320, reason="12_settle")


def play_eastern_13_da_to_d9(session: Any) -> None:
    """Leg 13: 2F East Pot Room ``0xDA -> 0xD9`` (+10 arrows, +1 heart, floor switch)."""
    env = session.env
    holder, guard = _make_guard(env)
    for pos, face, pickup in (
        ((5248, 7016), "R", (5264, 7016)),
        ((5248, 7048), "R", (5264, 7048)),
        ((5232, 7016), "L", (5216, 7016)),
        ((5232, 7048), "L", (5216, 7048)),
    ):
        _walk_to(session, pos[0], pos[1], limit=160, tol=4, guard=guard, holder=holder, reason="13_walk")
        for _ in range(40):
            f = _features(env)
            near = min(
                (max(abs(e.x - f["x"]), abs(e.y - f["y"])) for e in active_sprites(env) if e.sprite_type == 0x82),
                default=99,
            )
            if near >= 28:
                break
            holder.button = "NONE"
            session.step(guard.step(session.snapshot(refresh=True)).action, reason="13_safe")
        _walk_to(session, pos[0], pos[1], limit=40, tol=4, guard=guard, holder=holder, reason="13_walk")
        for btn, count in ((face, 4), ("A", 4), ("-", 20), ("A", 4), ("-", 8)):
            _hold(session, btn, count, "13_pot")
        _walk_to(session, pickup[0], pickup[1], limit=60, tol=4, guard=guard, holder=holder, reason="13_pick")

    _walk_to(session, 5176, 7032, limit=80, tol=4, guard=guard, holder=holder, reason="13_walk")
    for _ in range(220):
        f = _features(env)
        if f["room"] == 0x00D9 and f["mode"] == 0x07 and f["sub"] == 0:
            return
        if f["room"] == 0x00DA and f["sub"] == 0:
            holder.button = "LEFT"
            session.step(guard.step(session.snapshot(refresh=True)).action, reason="13_exit")
        else:
            session.step(chord("-"), reason="13_settle")


def play_eastern_14_d9_to_d8(session: Any) -> None:
    """Leg 14: 2F Center Cannonball Hall ``0xD9 -> 0xD8`` (2f phase alignment, 0 damage)."""
    _play_slice_until_room(session, "056_in_lw_r00d9.json", 0x00D8, "14_d9_to_d8", wait_frames=2, settle_frames=60)


def play_eastern_15_d8_to_c8(session: Any) -> None:
    """Leg 15: 2F West Red Eyegores ``0xD8 -> 0xC8`` (verified bow shots + 8 refill pots)."""
    env = session.env
    holder, guard = _make_guard(env)

    def clear_section(y_min: int, y_max: int, box: tuple[int, int, int, int], max_steps: int, label: str) -> None:
        draw_cd = 0
        for step in range(max_steps):
            f = _features(env)
            if f["hp"] <= 0:
                raise RuntimeError(f"{label}: Link died at step {step}")
            if f["shutter"] == 0:
                return
            snap = session.snapshot(refresh=True)
            if not snap.has_control:
                session.step(chord("-"), reason=f"{label}_wait")
                continue
            enemies = [
                e for e in active_sprites(env)
                if y_min <= int(e.y) <= y_max and int(e.hp) > 0 and int(e.sprite_type) in (0x84, 0xA7, 0x4E, 0x4F)
            ]
            if not enemies:
                session.step(chord("-"), reason=f"{label}_wait_en")
                continue
            target = min(enemies, key=lambda e: (1 if e.sprite_type == 0x84 else 0, abs(e.x - snap.link_x) + abs(e.y - snap.link_y)))
            dx, dy = int(target.x) - int(snap.link_x), int(target.y) - int(snap.link_y)
            if int(target.sprite_type) == 0x84:
                flying = any(int(a.ancilla_type) == 0x09 for a in active_ancillae(env))
                if not flying and step >= draw_cd and env.data.memory.blocks[0x7E0000][0xF377] > 0:
                    fired = False
                    for e in enemies:
                        if int(e.sprite_type) != 0x84 or (int(e.hit_timer) & 0x80):
                            continue
                        edx, edy = int(e.x) - int(snap.link_x), int(e.y) - int(snap.link_y)
                        face = None
                        if abs(edx) <= 12 and 20 <= abs(edy) <= 105:
                            face = "U" if edy < 0 else "D"
                        elif abs(edy) <= 12 and 20 <= abs(edx) <= 105:
                            face = "L" if edx < 0 else "R"
                        if face and _arrow_will_hit(env, int(e.slot), face):
                            session.step(chord(face), reason=f"{label}_aim")
                            session.step(chord("Y"), reason=f"{label}_shoot")
                            draw_cd = step + 18
                            fired = True
                            break
                    if fired:
                        continue
                nearest = min(enemies, key=lambda e: max(abs(int(e.x) - int(snap.link_x)), abs(int(e.y) - int(snap.link_y))))
                nd = max(abs(int(nearest.x) - int(snap.link_x)), abs(int(nearest.y) - int(snap.link_y)))
                if nd < 26:
                    cx, cy = (box[0] + box[1]) // 2, (box[2] + box[3]) // 2
                    best_b, best_k = "NONE", None
                    for b, sx, sy in (("UP", 0, -14), ("DOWN", 0, 14), ("LEFT", -14, 0), ("RIGHT", 14, 0)):
                        nx, ny = int(snap.link_x) + sx, int(snap.link_y) + sy
                        if not (box[0] <= nx <= box[1] and box[2] <= ny <= box[3]):
                            continue
                        d2 = max(abs(nx - int(nearest.x)), abs(ny - int(nearest.y)))
                        if d2 < nd:
                            continue
                        k = (max(abs(nx - cx), abs(ny - cy)), -d2)
                        if best_k is None or k < best_k:
                            best_k, best_b = k, b
                    holder.button = best_b
                    session.step(guard.step(snap).action, reason=f"{label}_dodge")
                    continue
                if abs(dx) <= abs(dy):
                    holder.button = ("RIGHT" if dx > 0 else "LEFT") if abs(dx) > 4 else ("DOWN" if dy > 0 else "UP")
                else:
                    holder.button = ("DOWN" if dy > 0 else "UP") if abs(dy) > 4 else ("RIGHT" if dx > 0 else "LEFT")
                session.step(guard.step(snap).action, reason=f"{label}_align")
            else:
                if _try_sword_strike(session, env, target, dx, dy, label):
                    continue
                holder.button = _towards_button(dx, dy)
                session.step(guard.step(snap).action, reason=f"{label}_chase")
        raise TimeoutError(f"{label}: timed out waiting for shutter")

    def loot_pot(ax: int, ay: int, face: str, px: int, py: int) -> None:
        _walk_to(session, ax, ay, limit=180, tol=3, stop_room=0x00C8, reason="15_pot_walk")
        _hold(session, face, 16, "15_pot_push")
        for btn, count in (("A", 4), ("-", 20), ("A", 4), ("-", 8)):
            _hold(session, btn, count, "15_pot_lift")
        _walk_to(session, px, py, limit=45, tol=3, stop_room=0x00C8, reason="15_pot_pick")

    _hold(session, "L", 35, "15_in")
    clear_section(6900, 7120, (4408, 4544, 6945, 7095), 1400, "15_south")
    for _ in range(45):
        if _features(env)["sub"] == 0:
            break
        session.step(chord("-"), reason="15_sh1_wait")
    loot_pot(4464, 7016, "D", 4464, 7032)
    loot_pot(4480, 7016, "D", 4480, 7032)
    _walk_to(session, 4472, 6970, limit=120, tol=3, stop_room=0x00C8, reason="15_mid")
    _walk_to(session, 4472, 6850, limit=160, tol=3, stop_room=0x00C8, reason="15_north_in")

    clear_section(6680, 6890, (4416, 4540, 6720, 6868), 2000, "15_north")
    for _ in range(45):
        if _features(env)["sub"] == 0:
            break
        session.step(chord("-"), reason="15_sh2_wait")
    for ax, ay, face, px, py in (
        (4424, 6856, "L", 4400, 6856), (4424, 6824, "L", 4400, 6824), (4424, 6792, "L", 4400, 6792),
        (4536, 6792, "R", 4552, 6792), (4536, 6824, "R", 4552, 6824), (4536, 6856, "R", 4552, 6856),
    ):
        loot_pot(ax, ay, face, px, py)

    _walk_to(session, 4472, 6740, limit=140, tol=3, stop_room=0x00C8, reason="15_to_boss")
    for _ in range(200):
        f = _features(env)
        if f["room"] == 0x00C8 and f["mode"] == 0x07 and f["sub"] == 0:
            return
        session.step(chord("U" if f["room"] == 0x00D8 and f["sub"] == 0 else "-"), reason="15_boss_door")


def play_eastern_16_c8_armos_to_ow1e(session: Any) -> None:
    """Leg 16: Boss ``0xC8`` Armos Knights + Heart Container + Pendant of Courage -> OW ``0x1E``."""
    res = armos_knights.finish_palace(_SessionEnvProxy(session, "16_armos"))
    if not res.ok:
        raise RuntimeError(f"16_armos: finish_palace failed ({res.blocker})")
    for k in range(2400):
        snap = session.snapshot(refresh=True)
        if (not snap.indoors) and snap.screen_id == 0x1E and snap.has_control:
            return
        act = chord("A") if (snap.is_text_mode and k % 2 == 0) else chord("-")
        session.step(act, reason="16_ow_settle")
    raise TimeoutError("16_armos: timed out waiting for overworld 0x1E control")


EASTERN_LEGS: tuple[tuple[str, Callable[[Any], None]], ...] = (
    ("01_c9_to_b9", play_eastern_01_c9_to_b9),
    ("02_b9_to_a9", play_eastern_02_b9_to_a9),
    ("03_a9_to_a8", play_eastern_03_a9_to_a8),
    ("04_a8_to_a9_l1", play_eastern_04_a8_to_a9_l1),
    ("05_a9l1_to_aal1", play_eastern_05_a9l1_to_aal1),
    ("06_aal1_to_ba", play_eastern_06_aal1_to_ba),
    ("07_ba_to_b9", play_eastern_07_ba_to_b9),
    ("08_b9_to_b8", play_eastern_08_b9_to_b8),
    ("09_b8_to_a8", play_eastern_09_b8_to_a8),
    ("10_a8_to_a9l1", play_eastern_10_a8_to_a9l1),
    ("11_a9l1_bow_to_99", play_eastern_11_a9l1_bow_to_99),
    ("12_99_to_da", play_eastern_12_99_to_da),
    ("13_da_to_d9", play_eastern_13_da_to_d9),
    ("14_d9_to_d8", play_eastern_14_d9_to_d8),
    ("15_d8_to_c8", play_eastern_15_d8_to_c8),
    ("16_c8_armos_to_ow1e", play_eastern_16_c8_armos_to_ow1e),
)


def play_eastern_palace(session: Any) -> None:
    """Clear all of Eastern Palace continuously from lobby ``0xC9`` to OW ``0x1E``."""
    for _name, fn in EASTERN_LEGS:
        fn(session)


__all__ = [
    "DEFAULT_JOBS", "EASTERN_LEGS", "RECORDING_DIR", "SLICE_DIR",
    "load_cal_tas_leg", "load_slice_pads", "load_state_file", "save_state_file",
    "play_eastern_palace",
    *[f"play_eastern_{name}" for name, _ in EASTERN_LEGS],
]
