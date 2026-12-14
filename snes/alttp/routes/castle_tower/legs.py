"""Hyrule Castle Tower & Agahnim 1 (C5) Clean route skills (0x00E0 -> OW 0x5B).

All skills operate strictly via SNES-12 inputs and read-only WRAM inspection
(zero RAM writes). Planning lookahead restores are confined to planning calls
(``play_beam``, ``PolicyGuard``, ``strike_if_safe``, sword/reflect lookaheads)
and never appear in the final concatenated button tape.

Every ``play_ct_*`` callable accepts either
:class:`alttp.routes.runtime.ControllerSession` or
:class:`alttp.splice.route_policy._LegSession`.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from alttp.paths import GAME_DIR
from alttp.primitives import active_sprites
from alttp.rollout import PlannedPress, PolicyGuard, strike_if_safe
from alttp.routes.runtime import ControllerSession, make_alttp_env
from alttp.routes.skills.beam import BeamSpec, WALK_CHORDS, _features, chord, play_beam
from alttp.splice.assemble import guard_clean_replay, read_ram_summary

SLICE_DIR = GAME_DIR / "tas" / "slices" / "cal_statue_100"
RECORDING_DIR = GAME_DIR / "recordings" / "castle_tower_dev"
START_STATE = RECORDING_DIR / "castle_tower_dev_entry.state"
DEFAULT_JOBS = 12
_CT_ENEMIES = frozenset({0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4A, 0x6A, 0x6F, 0x9B})


# ---------------------------------------------------------------- helpers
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
        return np.zeros((0, 12), dtype=np.int8) if not acts else np.stack(acts, axis=0).astype(np.int8, copy=True)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._s, name)


def _compat(session: Any) -> Any:
    return session if hasattr(session, "recorded_actions") else _SessionCompat(session)

def load_state_file(path: Path | str) -> bytes:
    """Read a raw or gzip-compressed ``stable-retro`` ``.state`` checkpoint."""
    raw = Path(path).read_bytes()
    return gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw

def save_state_file(path: Path | str, blob: bytes) -> None:
    """Write a gzip-compressed ``stable-retro`` ``.state`` checkpoint."""
    out = Path(path); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(gzip.compress(blob, compresslevel=6))

def _s8(val: int) -> int:
    v = int(val) & 0xFF
    return v - 256 if v >= 128 else v

def _make_guard(env: Any, *, horizon: int = 10, detours: tuple[int, ...] = (4, 8), reach: int = 28) -> tuple[PlannedPress, PolicyGuard]:
    holder = PlannedPress()
    guard = PolicyGuard(holder, horizon=horizon, detours=detours, directions=("UP", "DOWN", "LEFT", "RIGHT"), reach=reach)
    guard.bind_env(env)
    return holder, guard

def _hold(session: Any, text: str, count: int, reason: str) -> None:
    act = chord(text)
    for _ in range(count):
        session.step(act, reason=reason)

def _towards_button(dx: float, dy: float) -> str:
    return ("RIGHT" if dx > 0 else "LEFT") if abs(dx) >= abs(dy) else ("DOWN" if dy > 0 else "UP")

def _settle_stairs_and_text(session: Any, *, min_idle: int = 4, max_frames: int = 240, reason: str = "settle") -> None:
    """Wait through stair animations, hold-ups, and text boxes until normal control."""
    env = session.env
    for k in range(max_frames):
        f = _features(env)
        if k >= min_idle and f["mode"] == 0x07 and f["sub"] == 0 and f["state"] == 0:
            return
        session.step(chord("A" if (f["mode"] == 0x0E and k % 4 == 0) else "-"), reason=reason)


def _sword_attack_safe(env: Any, slot: int, face: str, *, horizon: int = 24) -> bool:
    """Planning rollout verifying ``face + B`` damages ``slot`` with 0 HP loss."""
    blob = bytes(env.em.get_state())
    r0 = env.data.memory.blocks[0x7E0000]
    hp0, ehp0 = int(r0[0xF36D]), int(r0[0x0E50 + slot])
    try:
        for act in (chord(face), chord("B")):
            env.em.set_button_mask(act, 0); env.em.step()
            if int(env.data.memory.blocks[0x7E0000][0xF36D]) < hp0:
                return False
        hit = False
        for k in range(horizon):
            env.em.set_button_mask(chord("-"), 0); env.em.step()
            r = env.data.memory.blocks[0x7E0000]
            if int(r[0xF36D]) < hp0:
                return False
            if int(r[0x0DD0 + slot]) == 0 or int(r[0x0E50 + slot]) < ehp0:
                hit = True
                if k >= 12:
                    return True
        return hit
    finally:
        env.em.set_state(blob)


def _try_sword_strike(session: Any, env: Any, target: Any, dx: int, dy: int, reason: str) -> bool:
    if (int(target.hit_timer) & 0x80) != 0:
        return False
    ram = env.data.memory.blocks[0x7E0000]
    full_hp = int(ram[0xF36D]) >= int(ram[0xF36C]) and int(ram[0xF359]) >= 2
    dist = max(abs(dx), abs(dy))
    if full_hp and 20 <= dist <= 130:
        face = ("D" if dy > 0 else "U") if abs(dx) <= 10 else (("R" if dx > 0 else "L") if abs(dy) <= 10 else None)
        if face and _sword_attack_safe(env, int(target.slot), face, horizon=28):
            session.step(chord(face), reason=f"{reason}_beam_face"); session.step(chord("B"), reason=f"{reason}_beam")
            _hold(session, "-", 12, f"{reason}_beam_cd")
            return True
    if dist <= 34:
        face = ("R" if dx > 0 else "L") if abs(dx) >= abs(dy) else ("D" if dy > 0 else "U")
        if _sword_attack_safe(env, int(target.slot), face, horizon=16):
            session.step(chord(face), reason=f"{reason}_face"); session.step(chord("B"), reason=f"{reason}_strike")
            _hold(session, "-", 10, f"{reason}_cd")
            return True
        script = strike_if_safe(env, int(target.slot))
        if script:
            for act in script:
                session.step(act.action, reason=f"{reason}_strike")
            return True
    return False


def _clear_enemies(
    session: Any, predicate: Callable[[Any], bool], *,
    stop_on_shutter: bool = False, stop_on_key_rise: bool = False,
    max_steps: int = 1600, reason: str = "combat",
) -> None:
    """Safely clear matching enemies with ``PolicyGuard`` + Master Sword beams/melee."""
    env = session.env
    holder, guard = _make_guard(env)
    start_keys, done = _features(env)["keys"], False
    for step in range(max_steps):
        f = _features(env)
        if f["hp"] <= 0:
            raise RuntimeError(f"{reason}: Link died at step {step}")
        if (stop_on_shutter and f["shutter"] == 0) or (stop_on_key_rise and f["keys"] > start_keys and f["keys"] != 0xFF):
            done = True
            break
        if f["mode"] == 0x0E:
            session.step(chord("A" if step % 4 == 0 else "-"), reason=f"{reason}_text")
            continue
        snap = session.snapshot(refresh=True)
        if not snap.has_control:
            session.step(chord("-"), reason=f"{reason}_wait")
            continue
        enemies = [e for e in active_sprites(env) if int(e.hp) > 0 and predicate(e)]
        if not enemies and not stop_on_shutter and not stop_on_key_rise:
            done = True
            break
        ram = env.data.memory.blocks[0x7E0000]
        full_hp = int(ram[0xF36D]) >= int(ram[0xF36C]) and int(ram[0xF359]) >= 2
        pickups = [e for e in active_sprites(env) if int(e.sprite_type) in ((0xE4,) if full_hp else (0xE4, 0xD8))]
        if pickups:
            pk = min(pickups, key=lambda e: abs(int(e.x) - int(snap.link_x)) + abs(int(e.y) - int(snap.link_y)))
            holder.button = _towards_button(int(pk.x) - int(snap.link_x), int(pk.y) - int(snap.link_y))
            session.step(guard.step(snap).action, reason=f"{reason}_pick")
            continue
        if not enemies:
            session.step(chord("-"), reason=f"{reason}_wait_en")
            continue
        target = min(enemies, key=lambda e: abs(int(e.x) - int(snap.link_x)) + abs(int(e.y) - int(snap.link_y)))
        dx, dy = int(target.x) - int(snap.link_x), int(target.y) - int(snap.link_y)
        if _try_sword_strike(session, env, target, dx, dy, reason):
            continue
        if full_hp and max(abs(dx), abs(dy)) > 34:
            if abs(dx) <= abs(dy):
                holder.button = ("RIGHT" if dx > 0 else "LEFT") if abs(dx) > 4 else ("DOWN" if dy > 0 else "UP")
            else:
                holder.button = ("DOWN" if dy > 0 else "UP") if abs(dy) > 4 else ("RIGHT" if dx > 0 else "LEFT")
        else:
            holder.button = _towards_button(dx, dy)
        session.step(guard.step(snap).action, reason=f"{reason}_chase")
    if not done:
        raise TimeoutError(f"{reason}: did not clear within {max_steps} steps ({_features(env)})")
    for _ in range(60):
        f = _features(env)
        if f["sub"] == 0 and f["mode"] == 0x07:
            return
        session.step(chord("-"), reason=f"{reason}_settle")


def _walk_waypoints(
    session: Any, wps: Sequence[tuple[int, int]], *,
    want_room: int | None = None, use_guard: bool = False, attack_blocking: bool = False,
    tol: int = 5, max_frames: int = 1200, reason: str = "wps",
) -> None:
    """Walk through ``(x, y)`` waypoints, optionally exiting into ``want_room``."""
    env = session.env
    holder, guard = _make_guard(env) if use_guard else (None, None)
    wi = 0
    for step_idx in range(max_frames):
        f = _features(env)
        if f["hp"] <= 0:
            raise RuntimeError(f"{reason}: Link died")
        if want_room is not None and f["room"] == want_room and f["mode"] == 0x07 and f["sub"] == 0:
            return
        if f["mode"] == 0x0E:
            session.step(chord("A" if step_idx % 4 == 0 else "-"), reason=f"{reason}_text")
            continue
        if f["mode"] != 0x07 or f["sub"] != 0:
            session.step(chord("-"), reason=f"{reason}_trans")
            continue
        wx, wy = wps[min(wi, len(wps) - 1)]
        dx, dy = wx - f["x"], wy - f["y"]
        if abs(dx) <= tol and abs(dy) <= tol:
            if wi < len(wps) - 1:
                wi += 1
                wx, wy = wps[wi]
                dx, dy = wx - f["x"], wy - f["y"]
            elif want_room is None:
                return
        if attack_blocking:
            enemies = [
                e for e in active_sprites(env)
                if int(e.hp) > 0 and max(abs(int(e.x) - int(f["x"])), abs(int(e.y) - int(f["y"]))) <= 36
            ]
            if enemies:
                t = min(enemies, key=lambda e: abs(int(e.x) - int(f["x"])) + abs(int(e.y) - int(f["y"])))
                if _try_sword_strike(session, env, t, int(t.x) - int(f["x"]), int(t.y) - int(f["y"]), f"{reason}_atk"):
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


def _lift_pot(session: Any, face: str, *, reason: str = "pot") -> None:
    """Clear any text box, lift a pot in direction ``face``, and throw it."""
    env = session.env
    _settle_stairs_and_text(session, min_idle=1, max_frames=240, reason=f"{reason}_pre")
    _hold(session, face, 6, f"{reason}_face")
    for k in range(260):
        f = _features(env)
        if f["mode"] == 0x0E:
            session.step(chord("A" if k % 4 == 0 else "-"), reason=f"{reason}_text")
            continue
        if f["carry"] != 0:
            break
        session.step(chord(f"{face}+A" if k % 6 < 2 else face), reason=f"{reason}_grab")
    _hold(session, "-", 26, f"{reason}_hold")
    for k in range(120):
        f = _features(env)
        if f["mode"] == 0x0E:
            session.step(chord("A" if k % 4 == 0 else "-"), reason=f"{reason}_ttext")
            continue
        if f["carry"] == 0:
            break
        session.step(chord("A" if k % 6 < 2 else "-"), reason=f"{reason}_throw")
    _settle_stairs_and_text(session, min_idle=8, max_frames=160, reason=f"{reason}_done")


def _open_chest_for_key(
    session: Any, tx: int, ty: int, *, face: str = "U", max_frames: int = 240, reason: str = "chest",
) -> None:
    """Walk to chest edge ``(tx, ty)``, open it with ``A``, and clear text until ``keys`` rises."""
    env = session.env
    start_keys = _features(env)["keys"]
    _walk_waypoints(session, ((tx, ty),), tol=4, max_frames=max_frames, reason=f"{reason}_walk")
    for k in range(max_frames):
        f = _features(env)
        if f["keys"] > start_keys and f["keys"] != 0xFF and f["mode"] == 0x07 and f["sub"] == 0 and f["state"] == 0:
            return
        if f["mode"] == 0x0E:
            session.step(chord("A" if k % 4 == 0 else "-"), reason=f"{reason}_text")
        elif f["keys"] > start_keys and f["keys"] != 0xFF:
            session.step(chord("-"), reason=f"{reason}_wait")
        else:
            session.step(chord(f"{face}+A" if k % 4 < 2 else face), reason=f"{reason}_open")
    raise TimeoutError(f"{reason}: chest did not grant key ({_features(env)})")


def _reflect_agahnim_ball(env: Any, ball_slot: int, boss_slot: int, faces: Sequence[str]) -> list[np.ndarray] | None:
    """Planning lookahead finding a 0-damage sword swing that reflects ``ball_slot``."""
    blob = bytes(env.em.get_state())
    r0 = env.data.memory.blocks[0x7E0000]
    hp0, bhp0 = int(r0[0xF36D]), int(r0[0x0E50 + boss_slot])
    vx0, vy0 = _s8(r0[0x0D50 + ball_slot]), _s8(r0[0x0D40 + ball_slot])
    fallback: list[np.ndarray] | None = None
    try:
        for seq in ([chord("B")], *([chord(f), chord("B")] for f in faces)):
            env.em.set_state(blob)
            ok = True
            for act in seq:
                env.em.set_button_mask(act, 0); env.em.step()
                if int(env.data.memory.blocks[0x7E0000][0xF36D]) < hp0:
                    ok = False; break
            if not ok:
                continue
            reversed_ok = False
            for k in range(72):
                env.em.set_button_mask(chord("-"), 0); env.em.step()
                r = env.data.memory.blocks[0x7E0000]
                if int(r[0xF36D]) < hp0:
                    ok = False; break
                if int(r[0x0E50 + boss_slot]) < bhp0:
                    return list(seq)
                if k == 8 and int(r[0x0DD0 + ball_slot]) != 0 and int(r[0x0E20 + ball_slot]) == 0x7B:
                    if _s8(r[0x0D50 + ball_slot]) * vx0 + _s8(r[0x0D40 + ball_slot]) * vy0 < -200:
                        reversed_ok = True
            if ok and reversed_ok and fallback is None:
                fallback = list(seq)
        return fallback
    finally:
        env.em.set_state(blob)


# ---------------------------------------------------------------- legs 01..07
def play_ct_01_e0_to_d0(session: Any, *, jobs: int = DEFAULT_JOBS) -> None:
    """Leg 01: Castle Tower 1F ``0x00E0 -> 0x00D0`` (NW knights shutter, NE chest key, north door)."""
    s = _compat(session)
    env = s.env
    for _ in range(260):
        f = _features(env)
        if f["y"] <= 7360 and f["mode"] == 0x07 and f["sub"] == 0:
            break
        s.step(chord("U"), reason="01a_walk_nw")
    _clear_enemies(s, lambda e: int(e.x) < 256 and int(e.sprite_type) == 0x6A, stop_on_shutter=True, reason="01b_nw")
    f = _features(env)
    wps_ne = ((165, 7341), (165, 7296), (224, 7288), (320, 7288)) if f["y"] > 7312 else ((165, 7296), (224, 7288), (320, 7288))
    _walk_waypoints(s, wps_ne, tol=6, max_frames=360, reason="01c_to_ne")
    _clear_enemies(s, lambda e: int(e.x) >= 256 and int(e.sprite_type) in _CT_ENEMIES, max_steps=1200, reason="01d_ne")
    _walk_waypoints(s, ((404, 7360), (432, 7360)), tol=3, max_frames=240, reason="01e_chest_wp")
    _open_chest_for_key(s, 432, 7348, face="U", max_frames=240, reason="01e_ne_chest")
    _walk_waypoints(
        s, ((432, 7360), (376, 7360), (376, 7220), (376, 7180)),
        want_room=0x00D0, tol=6, max_frames=400, reason="01f_e0_exit",
    )


def play_ct_02_d0_to_c0(session: Any, *, jobs: int = DEFAULT_JOBS) -> None:
    """Leg 02: Castle Tower 2F dark maze ``0x00D0 -> 0x00C0`` (chest key + east door + stairs)."""
    s = _compat(session)
    _settle_stairs_and_text(s, min_idle=4, max_frames=200, reason="02_stairs")
    _walk_waypoints(
        s,
        ((376, 6712), (355, 6720), (304, 6776), (200, 6776), (199, 6880),
         (120, 6880), (120, 6832), (96, 6832), (96, 6928), (48, 6928), (48, 6880)),
        use_guard=True, attack_blocking=True, tol=6, max_frames=1400, reason="02a_d0_to_chest",
    )
    _open_chest_for_key(s, 48, 6872, face="U", max_frames=240, reason="02b_d0_chest")
    _walk_waypoints(
        s,
        ((48, 6928), (96, 6928), (96, 6832), (120, 6832), (120, 6880), (168, 6880),
         (168, 6904), (120, 6904), (120, 7000), (168, 7000), (168, 7048), (211, 7032),
         (320, 7032), (368, 6992), (408, 6968), (408, 6936)),
        want_room=0x00C0, use_guard=True, attack_blocking=True, tol=6, max_frames=2200, reason="02c_d0_exit",
    )


def play_ct_03_c0_to_b0(session: Any, *, jobs: int = DEFAULT_JOBS) -> None:
    """Leg 03: Castle Tower 3F dark bridge ``0x00C0 -> 0x00B0`` (key soldier + north door)."""
    s = _compat(session)
    play_beam(
        s,
        BeamSpec(
            indoors=True, room=0x00C0,
            guide=(
                (408, 6452), (407, 6499), (393, 6520), (200, 6520), (174, 6511),
                (78, 6511), (70, 6488), (70, 6368), (80, 6344), (80, 6272), (105, 6264), (296, 6264),
            ),
            chords=WALK_CHORDS, goal="region", goal_x=(284, 320), goal_y=(6248, 6280),
            chunk=6, width=60, per_cell=6, no_damage=True, max_frames=850, jobs=jobs,
            smooth=False, settle_transition=False,
        ),
        label="03a_c0_bridge",
    )
    _clear_enemies(
        s, lambda e: int(e.x) >= 256 and int(e.y) <= 6380 and int(e.sprite_type) in _CT_ENEMIES,
        stop_on_key_rise=True, max_steps=1200, reason="03b_c0_key_guard",
    )
    _walk_waypoints(
        s, ((376, 6276), (376, 6168)),
        want_room=0x00B0, use_guard=True, attack_blocking=True, tol=6, max_frames=600, reason="03c_c0_exit",
    )


def play_ct_04_b0_to_40(session: Any, *, jobs: int = DEFAULT_JOBS) -> None:
    """Leg 04: Castle Tower 4F ``0x00B0 -> 0x0040`` (NE/NW shutters, SW pot-ring key, SE stairs)."""
    s = _compat(session)
    _settle_stairs_and_text(s, min_idle=2, max_frames=160, reason="04_stairs")
    _clear_enemies(s, lambda e: int(e.x) >= 256 and int(e.y) < 5888 and int(e.sprite_type) in _CT_ENEMIES, stop_on_shutter=True, reason="04a_ne")
    _walk_waypoints(s, ((330, 5752), (200, 5752)), use_guard=True, tol=6, max_frames=400, reason="04b_to_nw")
    _clear_enemies(s, lambda e: int(e.x) < 256 and int(e.y) < 5888 and int(e.sprite_type) in _CT_ENEMIES, stop_on_shutter=True, reason="04c_nw")
    f = _features(s.env)
    x_mid = 144 if f["x"] >= 120 else 96
    _walk_waypoints(
        s, ((x_mid, 5809), (120, 5809), (120, 5944), (192, 5944), (192, 5992)),
        use_guard=True, attack_blocking=True, tol=3, max_frames=600, reason="04d_to_sw",
    )
    _lift_pot(s, "L", reason="04e_pot1")
    _walk_waypoints(s, ((160, 5992),), use_guard=True, attack_blocking=True, tol=4, max_frames=400, reason="04e_ring")
    _clear_enemies(s, lambda e: 64 <= int(e.x) <= 210 and 5952 <= int(e.y) <= 6072 and int(e.sprite_type) == 0x43, max_steps=900, reason="04e_sw")
    if _features(s.env)["keys"] == 0:
        _walk_waypoints(s, ((160, 6008),), use_guard=True, tol=2, max_frames=400, reason="04e_to_pot2")
        _lift_pot(s, "L", reason="04e_pot2")
        _walk_waypoints(s, ((116, 6008),), use_guard=True, tol=4, max_frames=400, reason="04e_grab_key")
        _walk_waypoints(s, ((160, 6008), (160, 5992)), use_guard=True, tol=4, max_frames=400, reason="04e_out")
    _walk_waypoints(
        s, ((164, 5992), (196, 5992), (196, 6008), (280, 6008), (408, 6008), (408, 5916)),
        want_room=0x0040, use_guard=True, attack_blocking=True, tol=3, max_frames=1600, reason="04f_se_exit",
    )


def play_ct_05_40_to_30(session: Any, *, jobs: int = DEFAULT_JOBS) -> None:
    """Leg 05: Castle Tower 5F ``0x0040 -> 0x0030`` (corridor + bridge to altar room)."""
    s = _compat(session)
    _settle_stairs_and_text(s, min_idle=2, max_frames=180, reason="05_stairs")
    play_beam(
        s,
        BeamSpec(
            indoors=True, room=0x0040,
            guide=(
                (408, 2379), (384, 2384), (380, 2408), (362, 2424), (144, 2424),
                (127, 2407), (119, 2384), (136, 2339), (136, 2315), (119, 2269), (120, 2085),
            ),
            chords=WALK_CHORDS + ("B",), goal="room_exit", goal_room=0x0030,
            chunk=6, width=70, per_cell=6, no_damage=True, max_frames=900, jobs=jobs, smooth=False,
        ),
        label="05_40_to_30",
    )


def play_ct_06_30_to_20(session: Any, *, jobs: int = DEFAULT_JOBS) -> None:
    """Leg 06: Castle Tower 6F ``0x0030 -> 0x0020`` (Agahnim/Zelda cutscene + slash curtain)."""
    s, env = _compat(session), session.env
    _walk_waypoints(s, ((120, 1728), (64, 1724)), tol=6, max_frames=450, reason="06a_trigger")
    saw_cutscene, ctrl_streak = False, 0
    for k in range(2200):
        f = _features(env)
        if f["mode"] == 0x0E:
            saw_cutscene, ctrl_streak = True, 0
            s.step(chord("A" if k % 4 == 0 else "-"), reason="06b_text")
        elif f["mode"] == 0x07 and f["sub"] == 0:
            if saw_cutscene:
                ctrl_streak += 1
                if ctrl_streak > 40:
                    y0 = f["y"]
                    s.step(chord("U"), reason="06b_probe")
                    if _features(env)["y"] < y0 - 0.1:
                        break
                    ctrl_streak = 20
                    continue
            s.step(chord("-"), reason="06b_wait")
        else:
            saw_cutscene, ctrl_streak = True, 0
            s.step(chord("-"), reason="06b_sub")
    _walk_waypoints(s, ((56, 1708), (56, 1588), (120, 1588)), tol=4, max_frames=500, reason="06c_curtain")
    for btn, cnt, tag in (("U", 6, "06d_face"), ("B", 2, "06d_slash"), ("-", 20, "06d_cd")):
        _hold(s, btn, cnt, tag)
    _walk_waypoints(s, ((120, 1550),), want_room=0x0020, tol=6, max_frames=300, reason="06e_enter_20")


def play_ct_07_20_agahnim_to_dw5b(session: Any, *, jobs: int = DEFAULT_JOBS) -> None:
    """Leg 07: Boss ``0x0020`` Agahnim 1 -> Dark World Pyramid ``OW 0x5B`` (``progress >= 3``)."""
    s, env = _compat(session), session.env
    holder, guard = _make_guard(env, horizon=14, detours=(4, 8, 12), reach=40)
    for k in range(160):
        f = _features(env)
        if f["mode"] == 0x0E:
            s.step(chord("A" if k % 4 == 0 else "-"), reason="07_intro_text")
        elif f["y"] > 1418 and f["mode"] == 0x07 and f["sub"] == 0:
            s.step(chord("U"), reason="07_enter")
        else:
            break
    lock = 0
    for step in range(15000):
        wram, f = env.data.memory.blocks[0x7E0000], _features(env)
        if f["hp"] <= 0 or f["mode"] == 0x12:
            raise RuntimeError(f"07_agahnim: Link died at step {step}")
        if (not f["indoors"]) and bool(wram[0xF3CA]) and f["screen"] == 0x5B and f["mode"] == 0x09 and f["sub"] == 0 and int(wram[0xF3C5]) >= 3:
            return
        if f["mode"] == 0x0E:
            s.step(chord("A" if step % 4 == 0 else "-"), reason="07_text"); continue
        if f["mode"] != 0x07 or f["sub"] != 0 or not f["indoors"]:
            s.step(chord("A" if (f["mode"] == 0x15 and step % 16 == 0) else "-"), reason="07_warp"); continue
        if lock > 0 or f["sword_swing"] != 0:
            lock = max(0, lock - 1); s.step(chord("-"), reason="07_cd"); continue
        sprs = active_sprites(env)
        bosses = [e for e in sprs if int(e.sprite_type) == 0x7A]
        boss = bosses[0] if bosses else None
        if boss is None or int(boss.hp) <= 0:
            s.step(chord("-"), reason="07_post_kill"); continue
        lx, ly = int(f["x"]), int(f["y"])
        balls = [e for e in sprs if int(e.sprite_type) == 0x7B and int(e.ai_state) == 0]
        if balls:
            ball = min(balls, key=lambda b: max(abs(int(b.x) - lx), abs(int(b.y) - ly)))
            bdx, bdy = int(ball.x) - lx, int(ball.y) - ly
            if max(abs(bdx), abs(bdy)) <= 36:
                pref = ("R" if bdx > 0 else "L") if abs(bdx) >= abs(bdy) else ("D" if bdy > 0 else "U")
                swing = _reflect_agahnim_ball(env, int(ball.slot), int(boss.slot), tuple(dict.fromkeys((pref, "U", "L", "R", "D"))))
                if swing is not None:
                    for act in swing:
                        s.step(act, reason="07_reflect")
                    lock = 16; continue
        bx, by = int(boss.x), int(boss.y)
        if abs(bx - 120) <= 18 and by <= 1368:
            tx, ty = (56 if lx <= 120 else 184), 1412
        elif by <= 1388:
            tx, ty = max(56, min(184, bx)), min(1456, by + 58)
        else:
            tx, ty = max(56, min(184, bx)), max(1332, by - 58)
        threats = [
            e for e in sprs if int(e.sprite_type) in (0x55, 0xBF)
            or (int(e.sprite_type) == 0x7B and int(e.ai_state) == 0 and max(abs(int(e.x) - lx), abs(int(e.y) - ly)) <= 32)
        ]
        if threats:
            th = min(threats, key=lambda e: abs(int(e.x) - lx) + abs(int(e.y) - ly))
            if int(th.sprite_type) == 0x7B:
                vx, vy = _s8(wram[0x0D50 + int(th.slot)]), _s8(wram[0x0D40 + int(th.slot)])
                holder.button = ("UP" if ly >= 1400 else "DOWN") if abs(vx) >= abs(vy) else ("LEFT" if lx >= 120 else "RIGHT")
            else:
                tdx, tdy = lx - int(th.x), ly - int(th.y)
                holder.button = _towards_button(tdx, tdy) if (tdx or tdy) else ("LEFT" if lx > 120 else "RIGHT")
        else:
            dx, dy = tx - lx, ty - ly
            holder.button = "NONE" if max(abs(dx), abs(dy)) <= 4 else _towards_button(dx, dy)
        s.step(guard.step(s.snapshot(refresh=True)).action, reason="07_pos")
    raise TimeoutError(f"07_agahnim: timed out before OW 0x5B control ({_features(env)})")


CASTLE_TOWER_LEGS: tuple[tuple[str, Callable[[Any], None]], ...] = (
    ("01_e0_to_d0", play_ct_01_e0_to_d0),
    ("02_d0_to_c0", play_ct_02_d0_to_c0),
    ("03_c0_to_b0", play_ct_03_c0_to_b0),
    ("04_b0_to_40", play_ct_04_b0_to_40),
    ("05_40_to_30", play_ct_05_40_to_30),
    ("06_30_to_20", play_ct_06_30_to_20),
    ("07_20_agahnim_to_dw5b", play_ct_07_20_agahnim_to_dw5b),
)


def play_castle_tower(session: Any) -> None:
    """Clear all 7 rooms of Hyrule Castle Tower continuously from ``0x00E0`` to OW ``0x5B``."""
    for _name, fn in CASTLE_TOWER_LEGS:
        fn(session)


def verify_castle_tower_replay(
    actions: np.ndarray, *, start_state: Path = START_STATE, save_final_state: Path | None = None,
) -> dict[str, Any]:
    """Replay full tape from ``start_state`` under ``guard_clean_replay``."""
    env = make_alttp_env("NONE"); env.reset(); env.em.set_state(load_state_file(start_state))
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
        restore(); env.close()
    checks = {
        "zero_state_loads": counters["state_loads"] == 0, "zero_ram_writes": counters["ram_writes"] == 0,
        "zero_deaths": deaths == 0, "outdoors": bool(summary["indoors"]) is False,
        "dark_world": bool(summary["dark_world"]) is True, "screen_0x5B": int(summary["screen_id"]) == 0x5B,
        "progress_ge_3": int(summary["progress"]) >= 3, "has_control": bool(summary["has_control"]) is True,
        "hp_gt_0": int(summary["hp"]) > 0,
    }
    return {
        "ok": all(checks.values()), "checks": checks, "frames": int(len(actions)),
        "min_hp": int(min_hp), "deaths": deaths, "counters": counters, "final": summary,
    }


def _run_cli() -> None:
    parser = argparse.ArgumentParser(description="Build/run Castle Tower clean legs")
    parser.add_argument("--leg", type=int, default=0, help="1-indexed leg to run from predecessor state")
    parser.add_argument("--all", action="store_true", help="Run all legs continuously and verify")
    args = parser.parse_args()
    RECORDING_DIR.mkdir(parents=True, exist_ok=True)
    if args.leg > 0:
        idx = args.leg - 1
        name, fn = CASTLE_TOWER_LEGS[idx]
        prev = START_STATE if idx == 0 else (RECORDING_DIR / f"leg_{idx:02d}.state")
        env = make_alttp_env("NONE"); env.reset(); env.em.set_state(load_state_file(prev))
        session = ControllerSession(env); fn(session)
        acts = session.recorded_actions()
        np.savez_compressed(RECORDING_DIR / f"leg_{args.leg:02d}.npz", actions=acts)
        save_state_file(RECORDING_DIR / f"leg_{args.leg:02d}.state", bytes(env.em.get_state()))
        f = _features(env)
        print(f"OK {name}: {len(acts)}f | room={f['room']:#06x} ind={f['indoors']} scr={f['screen']:#04x} xy=({f['x']:.0f},{f['y']:.0f}) hp={f['hp']} keys={f['keys']}")
        env.close(); return
    if args.all:
        env = make_alttp_env("NONE"); env.reset(); env.em.set_state(load_state_file(START_STATE))
        session, leg_stats = ControllerSession(env), []
        for idx, (name, fn) in enumerate(CASTLE_TOWER_LEGS, start=1):
            before = session.frame_count; fn(session)
            acts = session.recorded_actions()[before:]
            np.savez_compressed(RECORDING_DIR / f"leg_{idx:02d}.npz", actions=acts)
            save_state_file(RECORDING_DIR / f"leg_{idx:02d}.state", bytes(env.em.get_state()))
            f = _features(env)
            leg_stats.append({"leg": name, "frames": len(acts), "room": f["room"], "hp": f["hp"], "keys": f["keys"]})
            print(f"OK {name}: {len(acts)}f | room={f['room']:#06x} ind={f['indoors']} scr={f['screen']:#04x} xy=({f['x']:.0f},{f['y']:.0f}) hp={f['hp']} keys={f['keys']}", flush=True)
        full_acts = session.recorded_actions(); env.close()
        np.savez_compressed(RECORDING_DIR / "castle_tower_full.npz", actions=full_acts)
        res = verify_castle_tower_replay(full_acts, start_state=START_STATE, save_final_state=RECORDING_DIR / "dark_world_pyramid.state")
        res["legs"] = leg_stats
        (RECORDING_DIR / "summary.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print("VERIFY:", json.dumps(res, indent=2), flush=True)
        if not res["ok"]:
            raise SystemExit(1)


__all__ = [
    "CASTLE_TOWER_LEGS", "DEFAULT_JOBS", "RECORDING_DIR", "SLICE_DIR", "START_STATE",
    "load_state_file", "save_state_file", "play_castle_tower", "verify_castle_tower_replay",
    *[f"play_ct_{name}" for name, _ in CASTLE_TOWER_LEGS],
]

if __name__ == "__main__":
    _run_cli()
