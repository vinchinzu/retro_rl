"""PRKD Lower Norfair Ridley (``0xB32E -> 0xB37A``): no-Plasma, no-Space-Jump solver.

Handles the PRKD loadout (Charge+Wave+Ice+Spazer ``0x1007``, Hi-Jump Boots,
Gravity Suit, Speed Booster, Morph/Bombs, ~242-299 HP, 15-20 Missiles, 10 Supers,
5 Power Bombs — no Plasma, no Space Jump, no Screw Attack, no Varia):

1. Cleanly equips all collected beams up to ``0x1007`` via the Pause Equipment
   screen (zero RAM writes) so Charge shots deal 300 dmg instead of 150.
2. Runs a deterministic 5-Super opener during Ridley's spawn window
   (``0xA455..0xB2F3``) for 3,000 free damage.
3. Plans the remaining no-Plasma fight via a parallel macro-beam search
   (default ``width=8``, ``chunk=20f``, ``jobs<=4``) over 12 combat/dodge
   macros (Charge UP/DIAG/H, Super/Missile aim-first, run+charge, sprint,
   Hi-Jump spin dodge, hop+shoot, crouch+charge), then replays the winning
   action sequence cleanly forward through the caller's session.
4. Accepts the 0-damage Ridley death grab (``0xC538``), sweeps death drops on
   the floor (Hi-Jump pit-safe), and climbs the right wall via 2 Hi-Jump
   wall jumps + midair blue-door shot to exit east back into ``0xB37A``
   (Lower Norfair Farming Room), skipping the Ridley E-Tank room.

Strictly Clean: zero RAM writes; produces a replay-verified action stream with
zero state loads on replay.
"""

from __future__ import annotations

import multiprocessing
import time
from typing import Any

from retro_harness.actions import snes_action
from super_metroid.combat.ridley import (
    AI_DEATH,
    AI_GRAB_CHAIN,
    AI_INTRO_MAX,
    AI_OPENER,
    DIAG_UP_POSES,
    FLOOR_HI,
    FLOOR_LO,
    GRABBED_POSES,
    MV_SPIN,
    ROOM_RIDLEY,
    UP_POSES,
    observe_ridley,
    ridley_bit_set,
    ridley_drops,
)
from super_metroid.dev import common
from super_metroid.ram import SuperMetroidState, read_wram_u16
from super_metroid.routes.controller_common import (
    beam_door_exit,
    ensure_beam_ready,
    hold,
    require_room,
    wait_ordinary_room,
)
from super_metroid.routes.runtime import ControllerSession

ROOM_LN_FARMING = 0xB37A
PRKD_BEAM_TARGET = 0x1007  # Wave (0x1) | Ice (0x2) | Spazer (0x4) | Charge (0x1000)

_BEAM_MENU_ROWS: tuple[tuple[int, int], ...] = (
    (0, 0x1000),  # Charge
    (1, 0x0002),  # Ice
    (2, 0x0001),  # Wave
    (3, 0x0004),  # Spazer
    (4, 0x0008),  # Plasma
)

_ACT_CACHE: dict[tuple[str, ...], Any] = {}


def _act(*btns: str) -> Any:
    if btns not in _ACT_CACHE:
        _ACT_CACHE[btns] = snes_action(*btns)
    return _ACT_CACHE[btns]


def _u16(ram: Any, addr: int) -> int:
    return int(ram[addr]) | (int(ram[addr + 1]) << 8)


def _read_obs(env: Any) -> tuple[int, ...]:
    r = env.get_ram()
    return (
        _u16(r, 0x0AF6),  # 0: sx
        _u16(r, 0x0AFA),  # 1: sy
        _u16(r, 0x09C2),  # 2: hp
        _u16(r, 0x09C6),  # 3: missiles
        _u16(r, 0x09CA),  # 4: supers
        _u16(r, 0x09CE),  # 5: pbs
        int(r[0x09D2]),   # 6: selected
        _u16(r, 0x0A1C),  # 7: pose
        _u16(r, 0x0A1E),  # 8: facing (4=left, 8=right)
        int(r[0x0B36]),   # 9: vd (0=ground, 1=up, 2=down)
        _u16(r, 0x0CD0),  # 10: chg
        _u16(r, 0x0CCC),  # 11: cd
        _u16(r, 0x0F8C),  # 12: rhp
        _u16(r, 0x0FA8),  # 13: rai
        _u16(r, 0x0F7A),  # 14: rx
        _u16(r, 0x0F7E),  # 15: ry
        _u16(r, 0x0998),  # 16: game_state
    )


def ensure_beams_equipped(session: ControllerSession, target_mask: int = PRKD_BEAM_TARGET) -> int:
    """Cleanly equip collected beams matching ``target_mask`` via Pause Equipment screen."""
    env = session.env
    collected = read_wram_u16(env, 0x09A8)
    desired = collected & target_mask
    equipped = read_wram_u16(env, 0x09A6)
    if (equipped & desired) == desired:
        return 0

    start = session.frame

    def step(*btns: str) -> SuperMetroidState:
        return hold(session, 1, *btns, reason="prkd_ridley:equip_beams")

    for _ in range(90):
        if session.state.game_state == 15:
            break
        step("START")
    for _ in range(10):
        step()
    for _ in range(80):
        if read_wram_u16(env, 0x0727) == 1:
            break
        step("R")
    for _ in range(12):
        step()
    for _ in range(40):
        col = read_wram_u16(env, 0x0755) & 0xFF
        if col == 1:
            break
        for _ in range(4):
            step("RIGHT" if col < 1 else "LEFT")
        for _ in range(4):
            step()
    for row_idx, bit in _BEAM_MENU_ROWS:
        if not (desired & bit):
            continue
        if read_wram_u16(env, 0x09A6) & bit:
            continue
        for _ in range(40):
            row = read_wram_u16(env, 0x0756) & 0xFF
            if row == row_idx:
                break
            for _ in range(4):
                step("DOWN" if row < row_idx else "UP")
            for _ in range(4):
                step()
        for _ in range(16):
            if read_wram_u16(env, 0x09A6) & bit:
                break
            step("A")
        for _ in range(6):
            step()
    for _ in range(30):
        if session.state.game_state != 15:
            break
        step("START")
    for _ in range(120):
        if session.state.game_state == 8:
            break
        step()
    return session.frame - start


def _run_macro(
    env: Any,
    macro_id: int,
    n_frames: int,
    *,
    super_floor: int = 0,
    missile_floor: int = 0,
) -> tuple[list[tuple[str, ...]], bool, bool]:
    """Execute one combat macro for ``n_frames``; returns ``(actions, alive, killed)``."""
    seq: list[tuple[str, ...]] = []
    prev_x = False
    fired_chg = False
    for k in range(n_frames):
        r = env.get_ram()
        hp = _u16(r, 0x09C2)
        if hp <= 0 or int(r[0x0998]) in (0x13, 0x14, 0x15, 0x16):
            return seq, False, False
        rhp = _u16(r, 0x0F8C)
        rai = _u16(r, 0x0FA8)
        if rai in AI_DEATH:
            return seq, True, True

        sx, sy = _u16(r, 0x0AF6), _u16(r, 0x0AFA)
        rx, ry = _u16(r, 0x0F7A), _u16(r, 0x0F7E)
        sel = int(r[0x09D2])
        pose = _u16(r, 0x0A1C)
        facing_left = _u16(r, 0x0A1E) == 4
        vd = int(r[0x0B36])
        chg, cd = _u16(r, 0x0CD0), _u16(r, 0x0CCC)
        supers, missiles = _u16(r, 0x09CA), _u16(r, 0x09C6)
        want_left = rx < sx
        face = -1 if facing_left else 1
        dx = rx - sx
        dy_diag = (sy - 22) - ry
        dy_h = (sy - 12) - ry

        if abs(dx) <= 24 and ry < sy - 10:
            aim: str | None = "UP"
        elif dy_diag > 6 and (dx * face) > 6 and abs(abs(dx) - dy_diag) <= 30:
            aim = "DIAG"
        elif (dx * face) > 8 and abs(dy_h) <= 26:
            aim = "H"
        else:
            aim = None

        btns: tuple[str, ...]
        if macro_id == 0:  # Charge + fire UP
            if sel != 0:
                btns = ("Y",)
            elif not fired_chg and chg >= 60:
                if pose in UP_POSES:
                    btns = ("UP",)
                    fired_chg = True
                else:
                    btns = ("UP", "X")
            else:
                btns = ("UP", "X")
        elif macro_id == 1:  # Charge + fire DIAG toward Ridley
            if sel != 0:
                btns = ("Y",)
            elif not fired_chg and chg >= 60:
                if want_left == facing_left and pose in DIAG_UP_POSES:
                    btns = ("R",)
                    fired_chg = True
                elif want_left == facing_left:
                    btns = ("R", "X")
                else:
                    btns = ("LEFT",) if want_left else ("RIGHT",)
                    fired_chg = True
            elif chg < 6 and want_left != facing_left:
                btns = ("LEFT",) if want_left else ("RIGHT",)
            else:
                btns = ("R", "X")
        elif macro_id == 2:  # Charge + fire H / auto-aim toward Ridley
            if sel != 0:
                btns = ("Y",)
            elif not fired_chg and chg >= 60 and aim is not None:
                if aim == "UP":
                    btns = ("UP",) if pose in UP_POSES else ("UP", "X")
                    if pose in UP_POSES:
                        fired_chg = True
                elif aim == "DIAG":
                    btns = ("R",) if pose in DIAG_UP_POSES else ("R", "X")
                    if pose in DIAG_UP_POSES:
                        fired_chg = True
                else:
                    btns = ()
                    fired_chg = True
            elif chg < 6 and want_left != facing_left:
                btns = ("LEFT",) if want_left else ("RIGHT",)
            else:
                btns = ("UP", "X") if abs(dx) < 28 else ("R", "X")
        elif macro_id == 3:  # Run LEFT + charge (auto-fire if aimed & charged)
            if sel != 0:
                btns = ("Y", "LEFT")
            elif not fired_chg and chg >= 60 and aim == "UP" and pose in UP_POSES:
                btns = ("UP",)
                fired_chg = True
            elif not fired_chg and chg >= 60 and aim == "DIAG" and pose in DIAG_UP_POSES:
                btns = ("R",)
                fired_chg = True
            else:
                btns = ("LEFT", "B", "X") if sx > 80 else ("RIGHT", "X")
        elif macro_id == 4:  # Run RIGHT + charge (auto-fire if aimed & charged)
            if sel != 0:
                btns = ("Y", "RIGHT")
            elif not fired_chg and chg >= 60 and aim == "UP" and pose in UP_POSES:
                btns = ("UP",)
                fired_chg = True
            elif not fired_chg and chg >= 60 and aim == "DIAG" and pose in DIAG_UP_POSES:
                btns = ("R",)
                fired_chg = True
            else:
                btns = ("RIGHT", "B", "X") if sx < 196 else ("LEFT", "X")
        elif macro_id == 5:  # Fast sprint LEFT (drops charge to turn fast)
            btns = ("LEFT", "B") if sx > 74 else ("RIGHT", "B")
        elif macro_id == 6:  # Fast sprint RIGHT
            btns = ("RIGHT", "B") if sx < 202 else ("LEFT", "B")
        elif macro_id == 7:  # Hi-Jump spin LEFT (holds X if beam selected)
            hx = ("X",) if sel == 0 else ()
            if vd == 0 and k < 4:
                btns = ("LEFT", "B", "A") + hx
            elif vd == 1 and k < 14:
                btns = ("LEFT", "A") + hx
            else:
                btns = (("LEFT",) if sx > 80 else ("RIGHT",)) + hx
        elif macro_id == 8:  # Hi-Jump spin RIGHT
            hx = ("X",) if sel == 0 else ()
            if vd == 0 and k < 4:
                btns = ("RIGHT", "B", "A") + hx
            elif vd == 1 and k < 14:
                btns = ("RIGHT", "A") + hx
            else:
                btns = (("RIGHT",) if sx < 196 else ("LEFT",)) + hx
        elif macro_id == 9:  # Short hop + UP shoot/charge (or acid pit jump out)
            if sy > 413:
                d = "RIGHT" if sx < 136 else "LEFT"
                btns = (d, "A") if (vd != 2 and k < 14) else (d,)
            elif sel != 0:
                btns = ("Y", "A") if k < 4 else ("Y",)
            elif not fired_chg and chg >= 60 and k < 2:
                btns = ("UP", "A")
                fired_chg = True
            elif vd == 0 and k < 4:
                btns = ("UP", "A", "X")
            elif vd == 1 and k < 10:
                btns = ("UP", "A", "X")
            else:
                btns = ("UP", "X")
        elif macro_id == 10:  # Crouch + charge
            btns = ("DOWN", "X") if sel == 0 else ("Y", "DOWN")
        else:  # macro_id == 11: Aim-first Super or Missile spam!
            want_w = 2 if supers > super_floor else (1 if missiles > missile_floor else 0)
            if want_w == 0:
                btns = ("Y",) if sel != 0 else ("R", "X")
            elif sel != want_w:
                btns = ("SELECT",) if k % 2 == 0 else ()
                prev_x = False
            elif aim == "UP":
                if pose not in UP_POSES:
                    btns = ("UP",)
                    prev_x = False
                elif cd == 0 and not prev_x:
                    btns = ("UP", "X")
                    prev_x = True
                else:
                    btns = ("UP",)
                    prev_x = False
            elif want_left != facing_left:
                btns = ("LEFT",) if want_left else ("RIGHT",)
                prev_x = False
            elif aim == "DIAG":
                if pose not in DIAG_UP_POSES:
                    btns = ("R",)
                    prev_x = False
                elif cd == 0 and not prev_x:
                    btns = ("R", "X")
                    prev_x = True
                else:
                    btns = ("R",)
                    prev_x = False
            elif aim == "H":
                if cd == 0 and not prev_x:
                    btns = ("X",)
                    prev_x = True
                else:
                    btns = ()
                    prev_x = False
            else:
                btns = ("LEFT",) if (dx < -24 and sx > 80) else (("RIGHT",) if (dx > 24 and sx < 196) else ("R",))
                prev_x = False

        env.em.set_button_mask(_act(*btns), 0)
        env.em.step()
        seq.append(btns)

    r = env.get_ram()
    hp = _u16(r, 0x09C2)
    alive = hp > 0 and int(r[0x0998]) not in (0x13, 0x14, 0x15, 0x16)
    killed = alive and _u16(r, 0x0FA8) in AI_DEATH
    return seq, alive, killed


def _eval_obs(obs: tuple[int, ...]) -> float:
    sx, sy, hp, m, s, _, _, pose, _, _, chg, _, rhp, rai, rx, ry, _ = obs
    if hp <= 0:
        return -1e9
    if rai in AI_DEATH:
        return 1e7 + hp * 80.0 + s * 400.0
    acid_pen = 900.0 if sy > 415 else 0.0
    grab_pen = 1600.0 if (pose in GRABBED_POSES or (rai in AI_GRAB_CHAIN and sy < 395)) else 0.0
    edge_pen = 140.0 if (sx < 78 or sx > 198) else 0.0
    dist = abs(rx - sx) + abs(ry - sy)
    prox_pen = (80 - dist) * 4.0 if dist < 80 else 0.0
    kill_bonus = 200_000.0 if (rhp == 0 and rai >= AI_INTRO_MAX) else 0.0
    return (
        kill_bonus
        + (18000 - rhp) * 2.5
        + hp * 28.0
        + s * 240.0
        + m * 55.0
        + min(chg, 60) * 1.5
        - acid_pen - grab_pen - edge_pen - prox_pen
    )


_WORKER_ENV: Any = None


def _worker_init() -> None:
    global _WORKER_ENV
    _WORKER_ENV = common.make_dev_env()


def _worker_expand(task: tuple[int, bytes, int, int, int, int]) -> list[tuple[int, int, list[tuple[str, ...]], bytes, tuple[int, ...], bool]]:
    """Expand one beam node across all 12 combat macros inside a worker process."""
    node_idx, state_bytes, chunk, super_floor, missile_floor, n_macros = task
    env = _WORKER_ENV
    out = []
    for mid in range(n_macros):
        env.em.set_state(state_bytes)
        seq, alive, killed = _run_macro(
            env, mid, chunk, super_floor=super_floor, missile_floor=missile_floor,
        )
        if not alive:
            continue
        obs = _read_obs(env)
        out.append((node_idx, mid, seq, env.em.get_state(), obs, killed))
    return out


def _plan_prkd_ridley_fight(
    env: Any,
    *,
    super_floor: int = 0,
    missile_floor: int = 0,
    width: int = 8,
    chunk: int = 20,
    max_chunks: int = 300,
    jobs: int = 3,
) -> list[tuple[str, ...]]:
    """Parallel macro-beam search from post-opener state to Ridley HP == 0."""
    t0 = time.time()
    n_jobs = max(1, min(jobs, common.rollout_jobs("prkd_ridley", jobs)))
    start_state = env.em.get_state()
    start_obs = _read_obs(env)
    # Beam entry: (score, state_bytes, action_chunks_list, obs)
    beam: list[tuple[float, bytes, list[list[tuple[str, ...]]], tuple[int, ...]]] = [
        (_eval_obs(start_obs), start_state, [], start_obs),
    ]
    n_macros = 12
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(processes=n_jobs, initializer=_worker_init) as pool:
        for step_idx in range(1, max_chunks + 1):
            tasks = [
                (idx, st_bytes, chunk, super_floor, missile_floor, n_macros)
                for idx, (_, st_bytes, _, _) in enumerate(beam)
            ]
            results = pool.map(_worker_expand, tasks)
            cands = []
            best_win = None
            for node_res in results:
                for node_idx, _, seq, new_state, obs, killed in node_res:
                    sc = _eval_obs(obs)
                    new_hist = beam[node_idx][2] + [seq]
                    if killed:
                        if best_win is None or sc > best_win[0]:
                            best_win = (sc, new_hist, obs)
                    else:
                        cands.append((sc, new_state, new_hist, obs))
            if best_win is not None:
                _, win_hist, wobs = best_win
                flat = [b for ch in win_hist for b in ch]
                print(
                    f"[prkd_ridley] KILL planned at chunk {step_idx} ({len(flat)}f, {time.time()-t0:.1f}s): "
                    f"E={wobs[2]} S={wobs[4]} M={wobs[3]} PB={wobs[5]}",
                    flush=True,
                )
                return flat
            if not cands:
                raise RuntimeError(f"prkd_ridley: all beam branches died at chunk {step_idx}")
            cands.sort(key=lambda x: x[0], reverse=True)
            next_beam = []
            seen: dict[tuple[int, int, int], int] = {}
            for item in cands:
                obs = item[3]
                key = (obs[0] // 28, obs[12] // 300, obs[2] // 30)
                if seen.get(key, 0) < 2:
                    seen[key] = seen.get(key, 0) + 1
                    next_beam.append(item)
                    if len(next_beam) >= width:
                        break
            beam = next_beam
            if step_idx % 20 == 0:
                b = beam[0][3]
                print(
                    f"[prkd_ridley] chunk {step_idx:3d} ({step_idx*chunk:4d}f, {time.time()-t0:4.1f}s): "
                    f"rHP={b[12]:5d} E={b[2]:3d} S={b[4]:2d} M={b[3]:2d} pos=({b[0]},{b[1]})",
                    flush=True,
                )
    b = beam[0][3]
    raise TimeoutError(f"prkd_ridley: beam did not kill Ridley in {max_chunks*chunk}f (best rHP={b[12]}, E={b[2]})")


def _hi_jump_pit_escape(st: SuperMetroidState) -> tuple[str, ...]:
    sx, vd = st.samus_x, st.vertical_direction
    d = "RIGHT" if sx < 136 else "LEFT"
    if vd == 0:
        if sx < 52:
            return ("RIGHT",)
        if sx > 220:
            return ("LEFT",)
        return (d, "A")
    return (d, "A") if vd == 1 else (d,)


def _death_and_drops_prkd(
    session: ControllerSession,
    *,
    target_supers: int = 3,
    target_pbs: int = 4,
    target_energy: int = 120,
    sweep_budget: int = 360,
) -> SuperMetroidState:
    """Wait out Ridley death grab (``0xC538``) and sweep drops without Space Jump."""
    env = session.env
    sweep_start: int | None = None
    for _ in range(1800):
        st = session.state
        o = observe_ridley(env)
        bit = ridley_bit_set(env)
        drops = ridley_drops(env)
        need = {
            6: st.power_bombs < target_pbs,
            10: st.super_missiles < target_supers,
            2: st.health < target_energy,
            4: st.health < target_energy,
        }
        want = [d for d in drops if need.get(d[0], False)]
        if bit and (not want or (sweep_start is not None and session.frame - sweep_start > sweep_budget)):
            return st
        if st.samus_y > 413:
            hold(session, 1, *_hi_jump_pit_escape(st), reason="prkd_ridley:pit_out")
            continue
        if o.ai == 0xC538:
            d = "LEFT" if st.samus_x > o.rx + 4 else ("RIGHT" if st.samus_x < o.rx - 4 else None)
            hold(session, 1, *((d,) if d and st.vertical_direction == 0 else ()), reason="prkd_ridley:death_grab")
        elif o.ai in AI_DEATH[1:5]:
            hold(session, 1, reason="prkd_ridley:death_wait")
        elif o.ai in AI_DEATH[5:] or bit:
            if sweep_start is None:
                sweep_start = session.frame
            if not want:
                if st.samus_x < 180 and st.vertical_direction == 0:
                    hold(session, 1, "RIGHT", "B", reason="prkd_ridley:stage_east")
                else:
                    hold(session, 1, reason="prkd_ridley:wait_drops")
            else:
                prio = {6: 0, 10: 1}
                _, tx, ty = min(want, key=lambda d: (prio.get(d[0], 2), abs(d[1] - st.samus_x)))
                tx = max(FLOOR_LO, min(FLOOR_HI, tx))
                dx = tx - st.samus_x
                if abs(dx) > 10:
                    d = "RIGHT" if dx > 0 else "LEFT"
                    hold(session, 1, d, *(("B",) if st.vertical_direction == 0 else ()), reason="prkd_ridley:sweep_x")
                elif ty < st.samus_y - 12:
                    if st.vertical_direction == 0:
                        hold(session, 1, "A", reason="prkd_ridley:sweep_jump")
                    else:
                        d = "RIGHT" if dx > 3 else ("LEFT" if dx < -3 else None)
                        hold(session, 1, *((d,) if d else ()), *(("A",) if st.vertical_direction == 1 else ()), reason="prkd_ridley:sweep_air")
                else:
                    d = "RIGHT" if dx > 2 else ("LEFT" if dx < -2 else None)
                    hold(session, 1, *((d,) if d else ()), reason="prkd_ridley:sweep_fine")
        else:
            sx = st.samus_x
            if abs(sx - o.rx) < 40:
                d = "LEFT" if sx < 136 else "RIGHT"
                if sx < 84:
                    d = "RIGHT"
                elif sx > 192:
                    d = "LEFT"
                hold(session, 1, d, "B", reason="prkd_ridley:post_kill_dodge")
            else:
                hold(session, 1, reason="prkd_ridley:post_kill_wait")
    raise TimeoutError(f"prkd_ridley: death/drops timed out at {session.state}")


def exit_ridley_east_walljump(session: ControllerSession) -> SuperMetroidState:
    """Climb Ridley's Room (``0xB32E``) right wall via 2 Hi-Jump wall jumps and exit east to ``0xB37A``."""
    label = "prkd_ridley_exit_east"
    require_room(session, ROOM_RIDLEY, label)
    ensure_beam_ready(session, label=label)

    for _ in range(4):
        for _ in range(120):
            st = session.state
            if st.room_id == ROOM_LN_FARMING or st.game_state != 8 or st.door_transition:
                return wait_ordinary_room(session, ROOM_LN_FARMING, settle_frames=300, label=label)
            if st.samus_y <= 146 and st.samus_x >= 216 and st.vertical_direction == 0:
                break
            if st.samus_y <= 412 and st.vertical_direction == 0:
                break
            if st.samus_y > 413:
                hold(session, 1, *_hi_jump_pit_escape(st), reason=f"{label}_pit")
            else:
                hold(session, 1, "LEFT" if st.samus_x > 190 else "RIGHT", reason=f"{label}_land")

        st = session.state
        if st.samus_y <= 146 and st.samus_x >= 216 and st.vertical_direction == 0:
            break

        for _ in range(140):
            st = session.state
            if st.vertical_direction != 0:
                break
            if st.samus_x < 180:
                hold(session, 1, "RIGHT", "B", reason=f"{label}_runup")
            elif st.samus_x > 198:
                hold(session, 1, "LEFT", reason=f"{label}_align")
            else:
                hold(session, 1, "RIGHT", "B", "A", reason=f"{label}_launch")
                break

        for _ in range(40):
            st = session.state
            if st.samus_x >= 235 or st.vertical_direction == 0:
                break
            hold(session, 1, "RIGHT", "A", "B", reason=f"{label}_to_wall1")

        if session.state.samus_x < 235 or session.state.movement_type != MV_SPIN:
            continue

        for _ in range(4):
            st = session.state
            if st.samus_x < 235 or st.movement_type != MV_SPIN:
                break
            if st.samus_y <= 280:
                hold(session, 2, "LEFT", reason=f"{label}_wj_top_pre")
                hold(session, 15, "LEFT", "A", "B", reason=f"{label}_wj_top_kick")
                shot = False
                for _ in range(70):
                    st = session.state
                    if st.room_id == ROOM_LN_FARMING or st.game_state != 8 or st.door_transition:
                        return wait_ordinary_room(session, ROOM_LN_FARMING, settle_frames=300, label=label)
                    if st.samus_y <= 146 and st.samus_x >= 216 and st.vertical_direction == 0:
                        break
                    if st.vertical_direction == 0 and st.samus_y > 200:
                        break
                    if not shot and st.samus_y <= 125 and st.samus_x >= 205:
                        hold(session, 1, "RIGHT", "X", reason=f"{label}_wj_top_shot")
                        shot = True
                    elif not shot:
                        hold(session, 1, "RIGHT", "A", "B", reason=f"{label}_wj_top_in")
                    else:
                        hold(session, 1, "RIGHT", "B", reason=f"{label}_wj_top_enter")
                break
            hold(session, 2, "LEFT", reason=f"{label}_wj_mid_pre")
            hold(session, 11, "LEFT", "A", "B", reason=f"{label}_wj_mid_kick")
            for _ in range(32):
                st = session.state
                if st.samus_x >= 235 or st.vertical_direction == 0:
                    break
                if st.samus_y > 250:
                    hold(session, 1, "RIGHT", "A", "B", reason=f"{label}_wj_mid_arc")
                else:
                    hold(session, 1, "RIGHT", "B", reason=f"{label}_wj_mid_arc_low")

        st = session.state
        if st.room_id == ROOM_LN_FARMING or st.game_state != 8 or st.door_transition:
            return wait_ordinary_room(session, ROOM_LN_FARMING, settle_frames=300, label=label)
        if st.samus_y <= 146 and st.samus_x >= 216 and st.vertical_direction == 0:
            break
    else:
        raise TimeoutError(f"{label}: failed to reach east door sill: {session.state}")

    return beam_door_exit(
        session,
        ROOM_LN_FARMING,
        "RIGHT",
        label=label,
        shoot_y=(96, 152),
        keep_y=139,
        allowed_rooms=(ROOM_RIDLEY, ROOM_LN_FARMING),
    )


def play_prkd_ridley(
    session: ControllerSession,
    *,
    super_floor: int = 0,
    missile_floor: int = 0,
    width: int = 8,
    chunk: int = 20,
    max_chunks: int = 300,
    jobs: int = 3,
) -> SuperMetroidState:
    """PRKD leg 121 (``0xB32E -> 0xB37A``): equip 0x1007, kill Ridley, sweep drops, exit east."""
    label = "prkd_ridley"
    env = session.env
    require_room(session, ROOM_RIDLEY, label)

    for _ in range(240):
        if session.state.game_state == 8 and not session.state.door_transition:
            break
        hold(session, 1, reason=f"{label}_settle")

    if ridley_bit_set(env):
        return exit_ridley_east_walljump(session)

    # 1. Cleanly equip Wave+Ice+Spazer+Charge (0x1007) via Pause menu (300 dmg charge shots!)
    ensure_beams_equipped(session, PRKD_BEAM_TARGET)

    # 2. Deterministic opener: land at x=168, face left, dump Supers during AI_OPENER (0xA455..0xB2F3)
    prev_x = False
    for f in range(420):
        r = env.get_ram()
        rai = _u16(r, 0x0FA8)
        ry = _u16(r, 0x0F7E)
        if rai >= AI_INTRO_MAX and ry < 280:
            break
        sx = _u16(r, 0x0AF6)
        vd = int(r[0x0B36])
        facing_left = _u16(r, 0x0A1E) == 4
        sel = _u16(r, 0x09D2)
        pose = _u16(r, 0x0A1C)
        cd = _u16(r, 0x0CCC)
        supers = _u16(r, 0x09CA)

        if vd != 0:
            btns: tuple[str, ...] = ("LEFT",) if sx > 168 else ()
        elif abs(sx - 168) > 3:
            btns = ("LEFT",) if sx > 168 else ("RIGHT",)
        elif not facing_left:
            btns = ("LEFT",)
        elif supers > super_floor and sel != 2:
            btns = ("SELECT",) if f % 2 == 0 else ()
        elif rai not in AI_OPENER:
            btns = ("X",) if sel == 0 else ()
        elif supers > super_floor and sel == 2:
            aim = "H" if ry >= 365 else "DIAG"
            if aim == "DIAG" and pose not in DIAG_UP_POSES:
                btns = ("R",)
                prev_x = False
            elif cd == 0 and not prev_x:
                btns = ("R", "X") if aim == "DIAG" else ("X",)
                prev_x = True
            else:
                btns = ("R",) if aim == "DIAG" else ()
                prev_x = False
        else:
            btns = ("X",) if sel == 0 else ("Y",)
        hold(session, 1, *btns, reason=f"{label}_opener")

    # 3. Parallel macro-beam search to Ridley HP == 0, then replay forward through session!
    fight_actions = _plan_prkd_ridley_fight(
        env,
        super_floor=super_floor,
        missile_floor=missile_floor,
        width=width,
        chunk=chunk,
        max_chunks=max_chunks,
        jobs=jobs,
    )
    for btns in fight_actions:
        hold(session, 1, *btns, reason=f"{label}_fight")

    # 4. Death grab + drops sweep + Hi-Jump right-wall-jump east exit to 0xB37A!
    _death_and_drops_prkd(session)
    return exit_ridley_east_walljump(session)


__all__ = [
    "PRKD_BEAM_TARGET",
    "ROOM_LN_FARMING",
    "ensure_beams_equipped",
    "exit_ridley_east_walljump",
    "play_prkd_ridley",
]
