"""Kraid: searched quick kill, older scripted fights, and the Varia pickup.

The route skill is :func:`play_kraid_adaptive_kill`: no fixed shot timings and
no entry delay. :func:`play_kraid_quick_kill_no_hijump` is the fixed-timing V10
skill, kept so V10 rebuilds; it only clears a few entry frames. The Super-spray
:func:`play_kraid_fight` serves the assisted boss closeout.
"""

from __future__ import annotations

import multiprocessing
from dataclasses import dataclass
from itertools import product
from typing import Any

from retro_harness.actions import buttons
from super_metroid.combat.features import kraid_catalog
from super_metroid.combat.primitives import (
    ensure_weapon,
    lane_hold_action,
    settle_standing,
    spray_action,
)
from super_metroid.ram import (
    GameplayPhase,
    SuperMetroidState,
    parse_env_state,
    read_bank7e_wram,
    read_wram_u16,
)
from super_metroid.routes.controller_common import select_weapon, unmorph
from super_metroid.routes.runtime import ControllerSession, hold
from super_metroid.routes.skills.beam import sweep_drops

ROOM_KRAID = 0xA59F
ROOM_VARIA = 0xA6E2
VARIA_MASK = 0x0001
# Brinstar boss bits live at $7E:D829; bit 0 = Kraid defeated.
ADDR_BRINSTAR_BOSS_BITS = 0xD829
KRAID_BOSS_BIT = 0x01
# Selected item index for Super Missiles / beams.
WEAPON_SUPERS = 2
WEAPON_BEAM = 0
KRAID_FUNCTION = 0x0FA8
KRAID_ANIMATION = 0x0FAA
KRAID_ANIMATION_TIMER = 0x0FAC
KRAID_PHASE_ONE_THINKING = 0xAEA4
KRAID_HALF_OPEN_MOUTH = 0x96F4


@dataclass(frozen=True)
class KraidStrategy:
    """Tunable left-lane Super spray parameters."""

    min_x: int = 50
    max_x: int = 260
    jump_hold_frames: int = 10
    jump_period: int = 50
    fire_hold_frames: int = 6
    fire_period: int = 12
    max_fight_frames: int = 15_000
    # After body HP 0, wait this many frames for the boss bit (death anim).
    boss_bit_grace_frames: int = 1_200


@dataclass(frozen=True)
class KraidEvidence:
    start_frame: int
    body_zero_frame: int | None
    boss_bit_frame: int | None
    end_frame: int
    peak_body_hp: int
    min_body_hp: int
    action_frames: int
    final_body_hp: int
    boss_bit_set: bool
    outcome: str

    def to_dict(self) -> dict[str, object]:
        return {
            "start_frame": self.start_frame,
            "body_zero_frame": self.body_zero_frame,
            "boss_bit_frame": self.boss_bit_frame,
            "end_frame": self.end_frame,
            "peak_body_hp": self.peak_body_hp,
            "min_body_hp": self.min_body_hp,
            "action_frames": self.action_frames,
            "final_body_hp": self.final_body_hp,
            "boss_bit_set": self.boss_bit_set,
            "outcome": self.outcome,
        }


def brinstar_boss_bits(env: Any) -> int:
    """Read Brinstar boss flags ($7E:D829) via bank-$7E WRAM."""
    return int(read_bank7e_wram(env)[ADDR_BRINSTAR_BOSS_BITS])


def kraid_defeated(env: Any) -> bool:
    """True when Brinstar boss bit 0 is set (Kraid)."""
    return bool(brinstar_boss_bits(env) & KRAID_BOSS_BIT)


def body_hp(state: SuperMetroidState) -> int:
    """Kraid body HP from enemy0 (live probes pin body to slot 0)."""
    return int(state.enemy0_hp)


def fight_kraid_action(
    state: SuperMetroidState,
    frame_index: int,
    strategy: KraidStrategy = KraidStrategy(),
    *,
    body_dead: bool = False,
) -> tuple[str, ...]:
    """One-frame button names for the Super-spray Kraid policy.

    ``body_dead`` is True after body HP has hit 0 (death animation / exit
    prep). Returns button name tuples suitable for ``hold(session, 1, *names)``.

    Measured clear: doorway entry (``eye_hj_kraid_entry``) body-zero ~1321f,
    boss bit ~1520f, zero energy restored under unlimited-assist contract.
    """
    x = state.samus_x
    # Off-map / wall wrap: idle and let the runner re-place if needed.
    if x > 60_000:
        return ()

    if body_dead:
        # Death animation: keep some motion so the camera unlocks.
        if state.pose in (137, 138):  # knockback / spin variants
            if (frame_index // 30) % 2 == 0:
                return ("LEFT",)
            return ("RIGHT", "A", "B")
        return ("RIGHT", "B", "A")

    # Lane: stay left-mid so Supers hit the rising body without walking into it.
    if x > strategy.max_x or x < strategy.min_x:
        return lane_hold_action(
            x,
            min_x=strategy.min_x,
            max_x=strategy.max_x,
            face="RIGHT",
            dash=True,
        )

    return spray_action(
        frame_index,
        face="RIGHT",
        fire_period=strategy.fire_period,
        fire_hold_frames=strategy.fire_hold_frames,
        jump_period=strategy.jump_period,
        jump_hold_frames=strategy.jump_hold_frames,
        dash_when_not_jumping=True,
    )


# ---------------------------------------------------------------- adaptive kill
# No fixed shot timings and no entry delay: from whatever frame the room is
# entered, the ROM is asked which volley lands soonest (save, try, restore).
KRAID_EYE_HIT = 0xB6D7
KRAID_MOUTH_ATTACK = 0xAEE4
KRAID_BODY_HP = 1000
_SHOT_DAMAGE = {1: 100, 2: 300}  # selected item -> damage in the mouth
_EYE_LEAD = 44  # the eye can already be hit this long before the phase-one cue


@dataclass(frozen=True)
class Volley:
    """``wait`` frames, then a jump and a shot ``fire`` frames later.

    ``weapon`` 0 is the eye shot: the held charge is released at that frame.
    """

    weapon: int
    wait: int
    jump: int
    fire: int


@dataclass(frozen=True)
class KraidKill:
    actions: tuple[Any, ...]
    cue_frame: int  # ROM phase-one cue, counted from the search start
    kill_frame: int
    shots: tuple[tuple[int, Volley], ...]  # (landing frame, volley)
    rollouts: int


def _volley_step(env: Any, ram: Any, frame: int, volley: Volley) -> tuple[Any, Any]:
    """Play frame ``frame`` of a volley; return ``(action, ram after it)``."""
    shot = volley.wait + volley.fire
    keys = ["A"] if volley.wait <= frame < volley.wait + volley.jump else []
    selected = int(ram[0x09D2])
    # Lag frames swallow taps, so selection is closed-loop.
    if selected != volley.weapon and frame < shot and frame % 4 < 2:
        keys.append("Y" if selected > volley.weapon else "SELECT")
    if (frame < shot) if volley.weapon == 0 else (frame == shot):
        keys.append("X")
    action = buttons(*keys)
    env.em.set_button_mask(action, 0)
    env.em.step()
    return action, _restored_ram(env)


def _restored_ram(env: Any) -> Any:
    env.data.update_ram()
    return env.get_ram()


def _ram_u16(ram: Any, address: int) -> int:
    return int(ram[address]) | int(ram[address + 1]) << 8


_VOLLEY_ENV: dict[str, Any] = {}


def _volley_worker(backend: str) -> None:
    from super_metroid.dev.common import make_dev_env

    env = make_dev_env(backend=backend)
    env.reset()
    _VOLLEY_ENV["env"] = env


def _try_volleys(
    job: tuple[bytes, int, list[tuple[tuple[int, int, int], list[int]]]],
) -> list[tuple[int, bool, int, int, Volley]]:
    """``(energy lost, mouth let go, landing, shot frame, volley)`` for volleys that land.

    Shots sharing a run-up ``(weapon, wait, jump)`` branch off one simulation of
    it. A hit in a narrow window snaps the mouth back to half-open with a fresh
    timer, leaving room for the next shot; any other hit lets it close.
    """
    blob, target_hp, groups = job
    env = _VOLLEY_ENV["env"]
    landed = []
    for (weapon, wait, jump), fires in groups:
        env.em.set_state(blob)
        ram = _restored_ram(env)
        energy = _ram_u16(ram, 0x09C2)
        ammo_at = {1: 0x09C6, 2: 0x09CA}.get(weapon)
        loaded = _ram_u16(ram, ammo_at) if ammo_at else 0
        trunk, frame = Volley(weapon, wait, jump, 1 << 20), 0
        for fire in sorted(fires):
            volley, shot = Volley(weapon, wait, jump, fire), wait + fire
            while frame < shot:
                _action, ram = _volley_step(env, ram, frame, trunk)
                frame += 1
            fork, after = env.em.get_state(), ram
            for f in range(shot, shot + 45):
                _action, after = _volley_step(env, after, f, volley)
                if _ram_u16(after, 0x09C2) == 0 or (
                    ammo_at and f == shot + 4 and _ram_u16(after, ammo_at) >= loaded
                ):
                    break  # dead, or the shot never left the cannon
                if (
                    _ram_u16(after, KRAID_FUNCTION) == KRAID_EYE_HIT
                    if weapon == 0
                    else _ram_u16(after, 0x0F8C) <= target_hp
                ):
                    held = (
                        _ram_u16(after, KRAID_ANIMATION) == KRAID_HALF_OPEN_MOUTH
                        and _ram_u16(after, KRAID_ANIMATION_TIMER) >= 60
                    )
                    lost = energy - _ram_u16(after, 0x09C2)
                    landed.append((lost, not held, f + 1, shot, volley))
                    break
            env.em.set_state(fork)
            ram = _restored_ram(env)
    return landed


def search_kraid_kill(env: Any, *, width: int = 4, jobs: int = 0) -> KraidKill:
    """Beam search over volleys from a held charge on the ledge to HP zero.

    Each level keeps ``width`` volleys that remove health without damage,
    preferring ones that hold the mouth open and then the soonest; a node
    resumes right after its shot leaves, so shots may overlap. Leaves the
    emulator where it started.
    """
    from super_metroid.dev.common import rollout_jobs, state_backend

    start = env.em.get_state()
    charge = buttons("X")
    for cue in range(1, 2400):
        env.step(charge)
        if read_wram_u16(env, KRAID_FUNCTION) == KRAID_PHASE_ONE_THINKING:
            break
    else:
        raise RuntimeError("kraid: phase-one cue never came")
    env.em.set_state(start)
    lead = [charge] * max(0, cue - _EYE_LEAD)
    for action in lead:
        env.step(action)
    backend = state_backend(start)
    jobs = rollout_jobs(backend, jobs)
    rollouts = 0

    def advance(blob: bytes, volley: Volley, frames: int) -> tuple[bytes, list[Any]]:
        env.em.set_state(blob)
        ram, actions = _restored_ram(env), []
        for frame in range(frames):
            action, ram = _volley_step(env, ram, frame, volley)
            actions.append(action)
        return env.em.get_state(), actions

    def mouth_opens_in(blob: bytes) -> int:
        env.em.set_state(blob)
        for frame in range(1, 151):
            env.step(buttons())
            if read_wram_u16(env, KRAID_FUNCTION) == KRAID_MOUTH_ATTACK:
                return frame
        return 0

    # node: (blob, actions, hp left once shots in flight land, energy lost, shots)
    root = (env.em.get_state(), lead, KRAID_BODY_HP, 0, ())
    best: tuple | None = None  # (energy lost, kill frame, actions, shots)
    with multiprocessing.get_context("spawn").Pool(jobs, initializer=_volley_worker, initargs=(backend,)) as pool:

        def run(blob: bytes, target: int, volleys: list[Volley]) -> list[tuple]:
            nonlocal rollouts
            rollouts += len(volleys)
            run_ups: dict[tuple[int, int, int], list[int]] = {}
            for v in volleys:
                run_ups.setdefault((v.weapon, v.wait, v.jump), []).append(v.fire)
            groups = list(run_ups.items())
            chunks = [groups[i :: jobs * 3] for i in range(jobs * 3)]
            parts = pool.map(_try_volleys, [(blob, target, c) for c in chunks if c], chunksize=1)
            return sorted(
                (hit for part in parts for hit in part),
                key=lambda h: (*h[:4], h[4].weapon, h[4].wait, h[4].jump),
            )

        def eye_shots(node: tuple, waits: range, keep: int) -> list[tuple]:
            blob, actions, hp, lost, shots = node
            grid = product(waits, (12, 16, 20, 24), range(2, 36, 2))
            volleys = [Volley(0, w, j, r) for w, j, r in grid]
            opened: list[tuple] = []
            for hurt, _closing, frame, _shot, volley in run(blob, 0, volleys):
                if any(abs(len(n[1]) - len(actions) - frame) < 6 for n in opened):
                    continue
                after, played = advance(blob, volley, frame)
                landing = len(actions) + frame
                opened.append((after, actions + played, hp, lost + hurt, shots + ((landing, volley),)))
                if len(opened) >= keep:
                    break
            return opened

        nodes = eye_shots(root, range(0, 70, 3), 2)
        for _depth in range(12):
            children: list[tuple] = []
            bound = best[1] if best else 1 << 20  # no volley after a known kill
            for node in nodes:
                blob, actions, hp, lost, _shots = node
                env.em.set_state(blob)
                ammo = {1: read_wram_u16(env, 0x09C6), 2: read_wram_u16(env, 0x09CA)}
                opens = mouth_opens_in(blob)
                first = range(max(0, opens - 48), opens + 31, 3) if opens else range(0, 31, 2)
                found: list[tuple] = []
                for waits in (first, range(0, 150, 3)):
                    waits = [w for w in waits if len(actions) + w < bound]
                    for weapon in (2, 1):
                        # Missiles only finish him, or fill in for missing Supers.
                        if not ammo[weapon] or (weapon == 1 and hp > 100 and 300 * ammo[2] >= hp):
                            continue
                        grid = product(waits, (0, 8, 12, 16, 22), range(1, 29, 3))
                        volleys = [Volley(weapon, w, j, k) for w, j, k in grid]
                        at = len(actions)
                        found += [
                            (lost + hurt, closing, at + frame, at + shot, volley, frame, shot)
                            for hurt, closing, frame, shot, volley
                            in run(blob, hp - _SHOT_DAMAGE[weapon], volleys)
                        ]
                    # The first hit must also hold the mouth open.
                    if any(f[0] == lost and (hp < KRAID_BODY_HP or not f[1]) for f in found):
                        break
                found.sort(key=lambda f: f[:4])
                picked: set[tuple] = set()
                for total, closing, landing, fired, volley, frame, shot in found:
                    key = (closing, volley.weapon, landing // 4)
                    if key not in picked and len(picked) < 2 * width:
                        picked.add(key)
                        left = hp - _SHOT_DAMAGE[volley.weapon]
                        if left <= 0 and total == lost:
                            bound = min(bound, landing)
                        children.append((total, left, closing, landing, fired, node, volley, frame, shot))
            if not children:
                break
            children.sort(key=lambda c: c[:5])
            for total, left, _closing, landing, _fired, node, volley, frame, _shot in children:
                if left <= 0 and (best is None or (total, landing) < best[:2]):
                    _, played = advance(node[0], volley, frame)
                    best = (total, landing, node[1] + played, node[4] + ((landing, volley),))
            nodes, seen = [], set()
            for total, left, closing, landing, fired, node, volley, _frame, shot in children:
                key = (left, closing, landing // 3, fired // 3)
                if left <= 0 or key in seen or (best is not None and fired + 12 >= best[1]):
                    continue
                seen.add(key)
                after, played = advance(node[0], volley, shot + 1)
                nodes.append((after, node[1] + played, left, total, node[4] + ((landing, volley),)))
                if len(nodes) >= width:
                    break
            if not nodes:
                break
    env.em.set_state(start)
    if best is None:
        raise RuntimeError(f"kraid: no volley sequence kills him ({rollouts} rollouts)")
    return KraidKill(tuple(best[2]), cue, best[1], best[3], rollouts)


def _leave_over_rear_lip(session: ControllerSession, label: str) -> SuperMetroidState:
    """Rear ledge base, jump the lip, shoot the door with the beam, settle in Varia."""
    for _ in range(250):
        st = hold(session, 1, "RIGHT", "B", reason=f"{label}_rear_run")
        if st.samus_x >= 427 and st.velocity_y == 0 and st.vertical_direction == 0:
            break
    jump_from = 0
    for f in range(350):
        st = session.state
        if st.room_id == ROOM_VARIA and st.game_state == 8 and not st.door_transition:
            return st
        if st.room_id == ROOM_VARIA or st.door_transition:
            hold(session, 1, reason=f"{label}_rear_settle")
        elif f - jump_from == 8 and st.vertical_direction == 0:
            # A was already down on arrival, so no jump started: press it again.
            hold(session, 1, "RIGHT", "B", reason=f"{label}_rear_repress")
            jump_from = f + 1
        elif f - jump_from < 40:
            hold(session, 1, "RIGHT", "B", "A", reason=f"{label}_rear_jump")
        else:
            hold(session, 1, "RIGHT", "X" if f % 6 == 0 else "B", reason=f"{label}_rear_door")
    raise RuntimeError(f"{label}: Varia room did not settle: {session.state}")


def play_kraid_adaptive_kill(session: ControllerSession) -> SuperMetroidState:
    """Kill Kraid from any left-door entry, take his drops, and reach Varia.

    Phase-one quick kill found by :func:`search_kraid_kill`; then
    :func:`~super_metroid.routes.skills.beam.sweep_drops` fills the tanks while
    the death animation holds the door shut. Needs Charge and 1000 damage of
    Missiles (100) and Supers (300).
    """
    label = "kraid_adaptive"
    state = session.state
    if state.room_id != ROOM_KRAID:
        raise RuntimeError(f"{label}: expected room 0x{ROOM_KRAID:04X}, got 0x{state.room_id:04X}")
    if 100 * state.missiles + 300 * state.super_missiles < KRAID_BODY_HP:
        raise RuntimeError(
            f"{label}: not enough ammo for a kill, M={state.missiles} S={state.super_missiles}"
        )
    if state.selected_item != WEAPON_BEAM:
        hold(session, 1, "Y", reason=f"{label}_beam")
    # Charge on the way to the blue-block ledge.
    for _ in range(60):
        if session.state.samus_x >= 62:
            break
        hold(session, 1, "RIGHT", "X", reason=f"{label}_ledge")
    entered = session.frame
    kill = search_kraid_kill(session.env)
    for action in kill.actions:
        session.step(action, f"{label}_kill")
    if body_hp(session.state) != 0:
        raise RuntimeError(f"{label}: replay left Kraid at HP={body_hp(session.state)}")
    swept = sweep_drops(session, label=label, exit_x=427)
    for waited in range(KraidStrategy().boss_bit_grace_frames):
        if kraid_defeated(session.env):
            break
        hold(session, 1, reason=f"{label}_boss_bit")
    else:
        raise RuntimeError(f"{label}: Kraid boss bit did not set")
    st = session.state
    print(
        f"[{label}] from frame {entered}: phase-one cue +{kill.cue_frame}f, kill +{kill.kill_frame}f; "
        f"shots (landing, weapon, chosen wait) {[(f, v.weapon, v.wait) for f, v in kill.shots]}; "
        f"{kill.rollouts} rollouts; drop sweep {swept}f, then {waited}f idle for the boss bit; "
        f"E={st.health} M={st.missiles} S={st.super_missiles}",
        flush=True,
    )
    if session.state.selected_item != WEAPON_BEAM:
        hold(session, 1, "Y", reason=f"{label}_rear_beam")
    return _leave_over_rear_lip(session, label)


def play_kraid_quick_kill_no_hijump(session: ControllerSession) -> SuperMetroidState:
    """Restore-free Phase-1 Kraid quick kill and Varia exit without Hi-Jump.

    Uses Charge+Spazer to open Kraid's mouth for zero ammo, then three Supers
    and one Missile (or a fourth Super if Missiles are empty) during the
    extended half-open mouth window, leaving a spare Super when entering with
    4 Supers and 1 Missile.
    """
    label = "kraid_qk_no_hj"
    st = session.state
    if st.room_id != ROOM_KRAID:
        raise RuntimeError(f"{label}: expected room 0x{ROOM_KRAID:04X}, got 0x{st.room_id:04X}")
    if st.super_missiles < 3 or (st.super_missiles < 4 and st.missiles < 1):
        raise RuntimeError(
            f"{label}: need >=3 Supers + 1 Missile (or 4 Supers), got M={st.missiles} S={st.super_missiles}"
        )

    if st.selected_item != WEAPON_BEAM:
        hold(session, 1, "Y", reason=f"{label}_beam")

    has_spazer = bool(st.collected_beams & 0x0004)
    # Step onto the blue-block entry ledge while pre-charging Charge (or Charge+Spazer).
    if has_spazer:
        for _ in range(35):
            if session.state.samus_x >= 59:
                break
            hold(session, 1, "RIGHT", "X", reason=f"{label}_ledge")
    else:
        for _ in range(45):
            cur = session.state
            if 59 <= cur.samus_x <= 70 and cur.velocity_x == 0 and cur.vertical_direction == 0:
                break
            if cur.samus_x < 59:
                hold(session, 1, "RIGHT", "X", reason=f"{label}_ledge")
            elif cur.samus_x > 70:
                hold(session, 1, "LEFT", "X", reason=f"{label}_ledge")
            else:
                hold(session, 1, "X", reason=f"{label}_ledge")
        if not session.state.facing_right:
            hold(session, 1, "RIGHT", "X", reason=f"{label}_face")
    for _ in range(1500):
        if read_wram_u16(session.env, KRAID_FUNCTION) == KRAID_PHASE_ONE_THINKING:
            break
        hold(session, 1, "X", reason=f"{label}_rise_charge")
    else:
        raise RuntimeError(f"{label}: Kraid never reached phase one")

    # Hit Kraid's eye with Charged beam (0 ammo) and switch to Supers while mouth opens.
    # Narrow Charge-only beam needs +2f release height vs Charge+Spazer's 3-beam spread.
    eye_rel = 14 if has_spazer else 16
    eye_jump = 16 if has_spazer else 18
    hold(session, 14, "X", reason=f"{label}_eye_delay")
    need_two_selects = session.state.missiles > 0
    for f in range(105):
        keys: list[str] = []
        if f < eye_jump:
            keys.append("A")
        if f < eye_rel:
            keys.append("X")
        if f == eye_rel + 6 or (need_two_selects and f == eye_rel + 10):
            keys.append("SELECT")
        hold(session, 1, *keys, reason=f"{label}_eye_open")

    def _hop_shot(delay: int, jump: int, shot: int, *, to_missile: bool = False) -> None:
        if delay:
            hold(session, delay, reason=f"{label}_hop_wait")
        for f in range(16):
            keys = []
            if f < jump:
                keys.append("A")
            if f == shot:
                keys.append("X")
            if to_missile and f == shot + 2:
                keys.append("Y")
            if to_missile and f == shot + 4:
                keys.append("SELECT")
            hold(session, 1, *keys, reason=f"{label}_volley")

    use_missile_finish = session.state.missiles >= 1
    _hop_shot(0, jump=8, shot=4)
    _hop_shot(6, jump=10, shot=5)
    _hop_shot(8, jump=10, shot=5, to_missile=use_missile_finish)

    # Finishing 100-damage Missile (or 4th Super) into the extended mouth window.
    hold(session, 6, reason=f"{label}_finish_wait")
    for f in range(35):
        keys = []
        if f < (4 if use_missile_finish else 10):
            keys.append("A")
        if f == (3 if use_missile_finish else 5):
            keys.append("X")
        hold(session, 1, *keys, reason=f"{label}_finish_shot")
        if body_hp(session.state) == 0:
            break
    if body_hp(session.state) != 0:
        raise RuntimeError(f"{label}: Kraid survived volley with HP={body_hp(session.state)}")

    for _ in range(KraidStrategy().boss_bit_grace_frames):
        if kraid_defeated(session.env):
            break
        hold(session, 1, "RIGHT", "B", reason=f"{label}_boss_bit")
    else:
        raise RuntimeError(f"{label}: Kraid boss bit did not set")

    # Switch to beam, reach the rear ledge base, and clear the lip without Hi-Jump.
    hold(session, 1, "Y", reason=f"{label}_rear_beam")
    return _leave_over_rear_lip(session, label)


def play_kraid_fight(
    session: ControllerSession,
    *,
    strategy: KraidStrategy = KraidStrategy(),
    require_boss_bit: bool = True,
) -> KraidEvidence:
    """Fight Kraid from the current doorway/arena entry until body dies.

    Expects ``session`` already in room ``0xA59F``. Does not door-warp or
    place Samus — start from a natural (or doorway-natural) entry state.
    """
    catalog = kraid_catalog()
    start = session.frame
    if session.state.room_id != ROOM_KRAID:
        raise RuntimeError(
            f"Kraid fight expected room 0x{ROOM_KRAID:04X}, "
            f"got 0x{session.state.room_id:04X}"
        )

    if session.state.max_super_missiles > 0:
        ensure_weapon(session, WEAPON_SUPERS)

    # Composed doorway entries often load mid-air (pose 81). Idle until the
    # floor so the spray starts from a stable standing distribution. Settled
    # saves (y≥390, not falling) skip immediately.
    settle_standing(
        session,
        min_y=390,
        bad_poses=frozenset({81, 164}),
        max_frames=60,
        reason="fight_kraid_land",
    )

    peak_hp = 0
    min_hp = catalog.max_hp
    body_zero_frame: int | None = None
    boss_bit_frame: int | None = None
    prev_hp = body_hp(session.state)
    if 0 < prev_hp <= catalog.max_hp:
        peak_hp = prev_hp
        min_hp = prev_hp

    for index in range(strategy.max_fight_frames):
        state = session.state
        if state.room_id != ROOM_KRAID:
            break

        body_dead = body_zero_frame is not None
        names = fight_kraid_action(state, index, strategy, body_dead=body_dead)
        if names:
            hold(session, 1, *names, reason="fight_kraid")
        else:
            hold(session, 1, reason="fight_kraid_idle")

        post = session.state
        hp = body_hp(post)
        if 0 <= hp <= catalog.max_hp:
            peak_hp = max(peak_hp, hp)
            min_hp = min(min_hp, hp)

        if body_zero_frame is None and hp == 0 and prev_hp > 0:
            body_zero_frame = session.frame
            min_hp = 0
        if boss_bit_frame is None and kraid_defeated(session.env):
            boss_bit_frame = session.frame

        if require_boss_bit:
            if boss_bit_frame is not None:
                break
            if (
                body_zero_frame is not None
                and session.frame - body_zero_frame > strategy.boss_bit_grace_frames
            ):
                break
        elif body_zero_frame is not None:
            break

        prev_hp = hp

    final_hp = body_hp(session.state)
    boss_set = kraid_defeated(session.env)
    if boss_set:
        outcome = "kraid_defeated"
    elif body_zero_frame is not None:
        outcome = "kraid_body_zero_no_boss_bit"
    elif session.state.room_id != ROOM_KRAID:
        outcome = "left_room"
    else:
        outcome = "timeout"

    return KraidEvidence(
        start_frame=start,
        body_zero_frame=body_zero_frame,
        boss_bit_frame=boss_bit_frame,
        end_frame=session.frame,
        peak_body_hp=peak_hp,
        min_body_hp=min_hp,
        action_frames=session.frame - start,
        final_body_hp=final_hp,
        boss_bit_set=boss_set,
        outcome=outcome,
    )


@dataclass(frozen=True)
class VariaEvidence:
    """Rear-door exit + real Varia PLM collect after Kraid is defeated."""

    start_frame: int
    varia_room_frame: int | None
    collect_frame: int | None
    end_frame: int
    final_items: int
    final_room_id: int
    samus_x: int
    samus_y: int
    outcome: str

    def to_dict(self) -> dict[str, object]:
        return {
            "start_frame": self.start_frame,
            "varia_room_frame": self.varia_room_frame,
            "collect_frame": self.collect_frame,
            "end_frame": self.end_frame,
            "final_items": self.final_items,
            "final_items_hex": f"0x{self.final_items:04X}",
            "final_room_id": self.final_room_id,
            "final_room_id_hex": f"0x{self.final_room_id:04X}",
            "samus_x": self.samus_x,
            "samus_y": self.samus_y,
            "outcome": self.outcome,
        }


@dataclass(frozen=True)
class KraidVariaEvidence:
    """Boss-only closeout: fight + rear door + Varia PLM."""

    fight: KraidEvidence
    varia: VariaEvidence

    def to_dict(self) -> dict[str, object]:
        return {
            "fight": self.fight.to_dict(),
            "varia": self.varia.to_dict(),
            "success": (
                self.fight.outcome == "kraid_defeated"
                and self.varia.outcome == "varia_collected"
            ),
        }


def play_kraid_rear_exit(
    session: ControllerSession,
    *,
    max_frames: int = 1_200,
) -> SuperMetroidState:
    """Exit Kraid's Room through the rear (right) door into Varia Suit Room.

    Expects Kraid already defeated (boss bit 0). Works from the mid-air
    post-death pose (~x=475) and from a grounded right-wall pin: hold right,
    pulse jump + beam shots so the blue door opens and the transition fires.
    """
    if session.state.room_id == ROOM_VARIA:
        return session.state
    if session.state.room_id != ROOM_KRAID:
        raise RuntimeError(
            f"kraid rear exit expected 0x{ROOM_KRAID:04X} or 0x{ROOM_VARIA:04X}, "
            f"got 0x{session.state.room_id:04X}"
        )
    if not kraid_defeated(session.env):
        raise RuntimeError("kraid rear exit: Brinstar boss bit 0 not set")

    # Beams open the blue door; Supers are fine too but beam is the default.
    if session.state.selected_item != WEAPON_BEAM:
        try:
            select_weapon(session, WEAPON_BEAM)
        except RuntimeError:
            pass

    for index in range(max_frames):
        state = session.state
        if state.room_id == ROOM_VARIA:
            break
        if state.room_id != ROOM_KRAID:
            break

        # Mid-air death-anim pose: keep drifting right into the door zone.
        if state.samus_y < 360 and state.pose in (81, 19, 20, 25, 26, 27, 28):
            hold(session, 1, "RIGHT", reason="kraid_rear_fall")
            continue

        if state.pose in (137, 138):
            # Knockback near the right wall — keep pushing through rather than
            # idling forever on residual nails.
            hold(session, 1, "RIGHT", "B", "A", reason="kraid_rear_knockback")
            continue

        if state.samus_x < 400:
            hold(session, 1, "RIGHT", "B", reason="kraid_rear_run")
            continue

        phase = index % 24
        if phase < 3:
            hold(session, 1, "RIGHT", reason="kraid_rear_face")
        elif phase < 6:
            hold(session, 1, "X", reason="kraid_rear_shot")
        elif phase < 14:
            hold(session, 1, "RIGHT", "A", "B", reason="kraid_rear_jump")
        else:
            hold(session, 1, "RIGHT", "B", reason="kraid_rear_push")
    else:
        raise TimeoutError(
            f"kraid rear exit: door failed @ frame {session.frame}: {session.state}"
        )

    if session.state.room_id != ROOM_VARIA:
        raise RuntimeError(
            f"kraid rear exit: expected Varia 0x{ROOM_VARIA:04X}, "
            f"got 0x{session.state.room_id:04X}"
        )

    # Door transition lands with Kraid-room x during ROOM_TRANSITION; wait for
    # ordinary gameplay in the 1-screen Varia room.
    for frame in range(400):
        state = hold(session, 1, reason="kraid_rear_settle")
        if (
            state.room_id == ROOM_VARIA
            and state.phase is GameplayPhase.ORDINARY_GAMEPLAY
            and state.game_state == 8
            and state.door_transition == 0
            and frame > 10
        ):
            break
    for _ in range(30):
        st = session.state
        if st.samus_y >= 130 and st.pose not in (81,):
            break
        hold(session, 1, reason="kraid_rear_land")
    return session.state


def play_varia_collect(
    session: ControllerSession,
    *,
    max_frames: int = 1_200,
    fanfare_frames: int = 480,
) -> int:
    """Shoot the Varia Chozo and collect the real PLM (item bit ``0x0001``).

    Expects ordinary gameplay in Varia Suit Room ``0xA6E2``. Chozo items need
    a shot to open the hand (same pattern as Hi-Jump); then walk into the orb
    near block (7, 9) ≈ pixel (112, 144).

    Returns the frame when the Varia bit first set.
    """
    if session.state.room_id != ROOM_VARIA:
        raise RuntimeError(
            f"varia collect expected room 0x{ROOM_VARIA:04X}, "
            f"got 0x{session.state.room_id:04X}"
        )
    if session.state.collected_items & VARIA_MASK:
        return session.frame

    unmorph(session)
    if session.state.selected_item != WEAPON_BEAM:
        try:
            select_weapon(session, WEAPON_BEAM)
        except RuntimeError:
            pass

    collect_frame: int | None = None
    for index in range(max_frames):
        state = session.state
        if state.collected_items & VARIA_MASK:
            collect_frame = session.frame
            break
        if state.room_id != ROOM_VARIA:
            break

        # Pose 137/138 is knockback (and some fall recoveries). Idling never
        # leaves it — pulse direction + jump to stand, then resume the cycle.
        if state.pose in (137, 138, 9, 10):
            if index % 20 < 8:
                hold(session, 1, "UP", reason="varia_recover")
            elif index % 20 < 14:
                hold(session, 1, "A", reason="varia_recover")
            else:
                hold(session, 1, "LEFT" if state.samus_x > 90 else "RIGHT", reason="varia_recover")
            continue

        x = state.samus_x
        if x < 45:
            hold(session, 1, "RIGHT", "B", reason="varia_approach")
            continue
        if x > 150:
            hold(session, 1, "LEFT", "B", reason="varia_backoff")
            continue

        phase = index % 50
        if phase < 3:
            hold(session, 1, "RIGHT", reason="varia_face")
        elif phase < 5:
            hold(session, 1, reason="varia_face_release")
        elif phase < 8:
            # Standing beam shot opens the Chozo hand (Hi-Jump pattern).
            hold(session, 1, "X", reason="varia_statue_shot")
        elif phase < 16:
            hold(session, 1, "A", reason="varia_jump")
        elif phase < 20:
            hold(session, 1, "RIGHT", "X", reason="varia_air_shot")
        elif phase < 38:
            # Touch band: Chozo orb ~block (7,9) ≈ x=112.
            if x < 112:
                hold(session, 1, "RIGHT", "B", reason="varia_touch")
            elif x > 125:
                hold(session, 1, "LEFT", reason="varia_touch")
            else:
                hold(session, 1, "RIGHT", reason="varia_touch")
        else:
            hold(session, 1, reason="varia_wait")

        if session.state.collected_items & VARIA_MASK:
            collect_frame = session.frame
            break
    else:
        raise TimeoutError(
            f"varia collect: PLM not collected @ frame {session.frame}: {session.state}"
        )

    if collect_frame is None or not (session.state.collected_items & VARIA_MASK):
        raise RuntimeError(
            f"varia collect: left room or failed; items=0x{session.state.collected_items:04X}"
        )

    # Item fanfare locks controls substantially longer than the pickup flash.
    for _ in range(fanfare_frames):
        hold(session, 1, reason="varia_fanfare")
    return collect_frame


def play_varia_collect_state(session: ControllerSession) -> SuperMetroidState:
    """Collect Varia Suit PLM in 0xA6E2 and return the post-fanfare state."""
    play_varia_collect(session)
    return session.state


def play_kraid_to_varia(
    session: ControllerSession,
    *,
    max_exit_frames: int = 1_200,
    max_collect_frames: int = 1_200,
) -> VariaEvidence:
    """From defeated Kraid, rear-door exit and collect Varia (no fight)."""
    start = session.frame
    if session.state.collected_items & VARIA_MASK:
        return VariaEvidence(
            start_frame=start,
            varia_room_frame=start if session.state.room_id == ROOM_VARIA else None,
            collect_frame=start,
            end_frame=session.frame,
            final_items=session.state.collected_items,
            final_room_id=session.state.room_id,
            samus_x=session.state.samus_x,
            samus_y=session.state.samus_y,
            outcome="varia_collected",
        )

    varia_room_frame: int | None = None
    if session.state.room_id != ROOM_VARIA:
        play_kraid_rear_exit(session, max_frames=max_exit_frames)
    if session.state.room_id == ROOM_VARIA and varia_room_frame is None:
        varia_room_frame = session.frame

    collect_frame: int | None = None
    if session.state.room_id == ROOM_VARIA and not (
        session.state.collected_items & VARIA_MASK
    ):
        collect_frame = play_varia_collect(
            session, max_frames=max_collect_frames
        )

    if session.state.collected_items & VARIA_MASK:
        outcome = "varia_collected"
    elif session.state.room_id == ROOM_VARIA:
        outcome = "varia_room_no_item"
    else:
        outcome = "no_varia_room"

    return VariaEvidence(
        start_frame=start,
        varia_room_frame=varia_room_frame,
        collect_frame=collect_frame,
        end_frame=session.frame,
        final_items=session.state.collected_items,
        final_room_id=session.state.room_id,
        samus_x=session.state.samus_x,
        samus_y=session.state.samus_y,
        outcome=outcome,
    )


def play_kraid_fight_to_varia(
    session: ControllerSession,
    *,
    strategy: KraidStrategy = KraidStrategy(),
    require_boss_bit: bool = True,
) -> KraidVariaEvidence:
    """Boss-only closeout: Super-spray fight, rear door, Varia PLM.

    Expects doorway entry into Kraid's Room (``0xA59F``). Does not door-warp
    or place Samus. Not continuous evidence until composed on the power-on
    KPDR prefix after ``play_eye_to_kraid``.
    """
    fight = play_kraid_fight(
        session, strategy=strategy, require_boss_bit=require_boss_bit
    )
    if fight.outcome != "kraid_defeated":
        return KraidVariaEvidence(
            fight=fight,
            varia=VariaEvidence(
                start_frame=session.frame,
                varia_room_frame=None,
                collect_frame=None,
                end_frame=session.frame,
                final_items=session.state.collected_items,
                final_room_id=session.state.room_id,
                samus_x=session.state.samus_x,
                samus_y=session.state.samus_y,
                outcome="skipped_fight_failed",
            ),
        )
    varia = play_kraid_to_varia(session)
    return KraidVariaEvidence(fight=fight, varia=varia)
