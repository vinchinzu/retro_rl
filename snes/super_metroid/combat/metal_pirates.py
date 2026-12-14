"""Metal Pirates Room (0xB62B -> 0xB482): restore-free Charged Plasma clear and door exit.

Measured on the ROM (V8 r267 arrival, E149/M19/S8/PB0, Super selected):

* Two Metal Pirates (id 0xF593, 1800 HP). A shot only hurts one while its fire animation
  shows the raised-arm sprite (a 2-frame window) or while it walks/jumps; otherwise the
  shot is deflected. Charged Plasma+Wave+Ice does 900 (uncharged 300).
* The east pirate fires two lasers per animation (two windows 33f apart) and repeats about
  every 126f. The west pirate fires one laser, leaps over Samus, then patrols between its
  home (x231) and x425 and is open in every walk/jump state.
* Windows are timed from the pirate's animation pointer (+0x1A) and instruction timer
  (+0x1C). The shot flight to a standing target is about 6 + 0.186 * (distance - 63) frames.
* Facing the west pirate while it guards x425 stalls it; it attacks once Samus is 75+ px
  away. Turning on the ground needs X released (moonwalk is on), so the fight never turns:
  Samus stays facing west and lets the leaping pirate pass.
* The exit is the upper-left alcove. PLM 0xC848 gates it and a beam shot opens it.

No RAM writes, restores or ammo use.
"""

from __future__ import annotations

from super_metroid.ram import SuperMetroidState, read_wram_u16
from super_metroid.routes.controller_common import require_room
from super_metroid.routes.runtime import ControllerSession, hold

ROOM_METAL_PIRATES = 0xB62B
ROOM_PLOWERHOUSE = 0xB482
PIRATE_ID = 0xF593
REQUIRED_BEAMS = 0x100B  # Charge + Plasma + Ice + Wave

_ENEMY_BASE = 0x0F78
_ENEMY_STRIDE = 0x40
_ADDR_CHARGE = 0x0CD0
_ADDR_BEAMS = 0x09A6
_ADDR_EPROJ_ID = 0x1997
_ADDR_EPROJ_X = 0x1A4B
_EPROJ_DROP = 0xF337
_ADDR_PLM_ID = 0x1C37
_PLM_GATE = 0xC848
_CHARGE_READY = 60

# (animation pointer, frames shown, open to shots). The east pirate runs the first chain
# (two raised-arm windows), the west pirate the second (one window).
_CHAINS = (
    ((0xF352, 5, 0), (0xF356, 5, 0), (0xF35A, 5, 0), (0xF35E, 5, 0), (0xF362, 5, 0), (0xF366, 2, 0),
     (0xF376, 2, 0), (0xF37A, 2, 1), (0xF37E, 2, 0), (0xF382, 5, 0), (0xF386, 5, 0), (0xF38A, 5, 0),
     (0xF38E, 5, 0), (0xF392, 5, 0), (0xF396, 2, 0), (0xF3A2, 2, 0), (0xF3AA, 2, 1), (0xF3AE, 2, 0)),
    ((0xF3BA, 5, 0), (0xF3BE, 5, 0), (0xF3C2, 5, 0), (0xF3C6, 5, 0), (0xF3CA, 5, 0), (0xF3CE, 2, 0),
     (0xF3DE, 2, 0), (0xF3E2, 2, 1), (0xF3E6, 2, 0)),
)
_CHAIN_INDEX = {ptr: (c, i) for c, chain in enumerate(_CHAINS) for i, (ptr, _, _) in enumerate(chain)}
# Guard and idle loops deflect shots; every other animation (walk, jump arcs) is open.
_GUARD = (
    set(range(0xF4D4, 0xF4E5, 4)) | set(range(0xF50A, 0xF517, 4)) | set(range(0xF428, 0xF435, 4))
    | set(range(0xF2E2, 0xF2F3, 4)) | set(ptr for chain in _CHAINS for ptr, _, _ in chain)
    | {0xF3F0, 0xF3F4, 0xF3F8}
)


def _pirates(env: object) -> list[dict[str, int]]:
    """Alive Metal Pirates as dicts (slot, x, y, hp, ai pointer, instruction timer)."""
    out = []
    for slot in range(4):
        base = _ENEMY_BASE + slot * _ENEMY_STRIDE
        if read_wram_u16(env, base) != PIRATE_ID:
            continue
        hp = read_wram_u16(env, base + 0x14)
        if hp > 0:
            out.append({
                "slot": slot, "x": read_wram_u16(env, base + 2), "y": read_wram_u16(env, base + 6),
                "hp": hp, "ai": read_wram_u16(env, base + 0x1A), "timer": read_wram_u16(env, base + 0x1C),
            })
    return out


def _window_times(pirate: dict[str, int]) -> list[int]:
    """Frames until each upcoming open-window start of this pirate's fire animation."""
    if pirate["ai"] not in _CHAIN_INDEX:
        return []
    c, i = _CHAIN_INDEX[pirate["ai"]]
    chain = _CHAINS[c]
    out, t = [], pirate["timer"]
    for j in range(i + 1, len(chain)):
        if chain[j][2]:
            out.append(t)
        t += chain[j][1]
    return out


def _shot_flight(distance: int) -> int:
    """Frames a charged Plasma shot takes to reach a pirate ``distance`` px away."""
    return int(6 + (abs(distance) - 63) * 0.186 + 0.35)


def _drops(env: object) -> list[tuple[int, int]]:
    out = []
    for slot in range(18):
        if read_wram_u16(env, _ADDR_EPROJ_ID + slot * 2) == _EPROJ_DROP:
            out.append((read_wram_u16(env, _ADDR_EPROJ_X + slot * 2), 0))
    return out


def _gate_closed(env: object) -> bool:
    return any(read_wram_u16(env, _ADDR_PLM_ID + 2 * i) == _PLM_GATE for i in range(40))


def play_metal_pirates_clean_room(
    session: ControllerSession,
    *,
    stand_distance: int = 125,
    max_fight_frames: int = 3000,
    max_exit_frames: int = 700,
) -> SuperMetroidState:
    """Kill both Metal Pirates with timed Charged Plasma shots and settle in 0xB482."""
    label = "metal_pirates_clean"
    require_room(session, ROOM_METAL_PIRATES, label)
    env = session.env
    state = session.state
    if state.game_state != 8 or state.health <= 0:
        raise RuntimeError(f"{label}: expected alive ordinary gameplay, got {state}")
    beams = read_wram_u16(env, _ADDR_BEAMS)
    if beams & REQUIRED_BEAMS != REQUIRED_BEAMS:
        raise RuntimeError(f"{label}: needs Charge+Plasma+Ice+Wave 0x{REQUIRED_BEAMS:04X}, got 0x{beams:04X}")

    def step(*names: str, tag: str = label) -> SuperMetroidState:
        hold(session, 1, *names, reason=tag)
        return session.state

    if session.state.selected_item != 0:
        step("Y", tag=f"{label}_beam")

    # Fight: stand west-facing 125px from the east-most pirate, hold X (charge), and release for
    # one frame when a shot will arrive in an open window or the target is in an open state.
    for _ in range(max_fight_frames):
        pirates = _pirates(env)
        if not pirates:
            break
        st = session.state
        target = max(pirates, key=lambda p: p["x"])
        dx = target["x"] - st.samus_x
        dist = abs(dx)
        charge = read_wram_u16(env, _ADDR_CHARGE)
        guarded = target["ai"] in _GUARD
        front = st.facing_left and dx < 0
        if dx < 0 and dist > stand_distance + 62:
            step("LEFT", "B", "X", tag=f"{label}_approach")
        elif st.pose not in (1, 2):
            step("X", tag=f"{label}_coast")
        elif front and charge >= _CHARGE_READY and not guarded and target["y"] > 100 and 24 <= dist <= 175:
            step(tag=f"{label}_fire_open")
        elif dx < 0 and guarded and dist > stand_distance + 14:
            step("LEFT", "X", tag=f"{label}_close")
        elif dx < 0 and guarded and dist < stand_distance - 30:
            step("RIGHT", "X", tag=f"{label}_back_off")
        elif dx > 0 and guarded and dist < 75:
            step("LEFT", "X", tag=f"{label}_clear_guard")
        elif dx > 0 and guarded and dist > 115:
            step("RIGHT", "X", tag=f"{label}_moonwalk_back")
        elif front and charge >= _CHARGE_READY and any(
            t == _shot_flight(dist) - 1 for t in _window_times(target)
        ):
            step(tag=f"{label}_fire_window")
        else:
            step("X", tag=f"{label}_charge")
    else:
        raise TimeoutError(f"{label}: pirates alive after {max_fight_frames}f: {_pirates(env)}")

    # Death drops: walk over them (energy, Supers).
    for _ in range(240):
        drops = _drops(env)
        if not drops:
            break
        target_x = min((x for x, _ in drops), key=lambda x: abs(x - session.state.samus_x))
        if abs(target_x - session.state.samus_x) <= 6:
            step(tag=f"{label}_drop_wait")
        else:
            step("LEFT" if target_x < session.state.samus_x else "RIGHT", "B", tag=f"{label}_drop_sweep")

    # Exit: floor run to the x69 wall, jump to the x37 ledge, shoot the PLM gate while climbing,
    # release A at the apex so the alcove at y~118 takes Samus left into the door.
    phase, a_held = "run", False
    for _ in range(max_exit_frames):
        st = session.state
        if st.room_id == ROOM_PLOWERHOUSE:
            break
        if phase == "run":
            if st.samus_x > 70:
                step("LEFT", "B", tag=f"{label}_exit_run")
                continue
            phase = "ledge"
        if phase == "ledge":
            if not (st.samus_y >= 168 and st.samus_x <= 40 and st.vertical_direction == 0):
                if st.vertical_direction == 0 and a_held:
                    a_held = False
                    step("LEFT", "B", tag=f"{label}_exit_ledge_rel")
                else:
                    a_held = True
                    step("LEFT", "B", "A", tag=f"{label}_exit_ledge")
                continue
            phase = "wall"
        if phase == "wall":
            if st.samus_x <= 26:
                phase = "door"
            elif st.samus_y <= 126 and st.vertical_direction != 0:
                step("LEFT", tag=f"{label}_exit_alcove")
                continue
            else:
                tap = _gate_closed(env) and session.frame % 2 == 0
                shoot = ("X",) if tap else ()
                if st.vertical_direction == 0 and st.samus_y >= 168 and a_held:
                    a_held = False
                    step("LEFT", *shoot, tag=f"{label}_exit_wall_release")
                else:
                    a_held = True
                    step("LEFT", "A", *shoot, tag=f"{label}_exit_wall")
                continue
        step("LEFT", tag=f"{label}_exit_door")
    else:
        raise TimeoutError(f"{label}: door not reached: {session.state}")

    for _ in range(400):
        st = session.state
        if st.room_id == ROOM_PLOWERHOUSE and st.game_state == 8 and not st.door_transition:
            return st
        step(tag=f"{label}_door_settle")
    raise TimeoutError(f"{label}: 0xB482 did not settle: {session.state}")
