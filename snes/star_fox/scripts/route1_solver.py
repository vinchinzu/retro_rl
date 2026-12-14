"""Parallel race + beam-search Route 1 completion solver for Star Fox (SNES USA Rev 2).

Uses ``RetroGameFactory`` (bit-exact ``stable-retro`` parity with Super FX) and
``retro_harness.search.race_trials`` / ``beam_search`` (capped at ``jobs=4``)
to build pure controller-only stage tapes chained from cold power-on
(``retro.State.NONE``).
"""

from __future__ import annotations

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
import math
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from retro_harness.segment_runner import configure_headless

configure_headless()

import retro  # noqa: E402
from retro_harness.env import add_custom_integrations, make_env, save_state  # noqa: E402
from retro_harness.search import (  # noqa: E402
    RetroGameFactory,
    beam_search,
    race_trials,
    read_ram,
    replay_and_record,
)

GAME = "StarFox-Snes"
GAME_DIR = Path(__file__).resolve().parent.parent
ROUTE_DIR = GAME_DIR / "recordings" / "route1"
WRAM_OFFSET = 147456  # Offset of 0x7E0000 inside stable-retro env.get_ram()

# Verified WRAM (0x7E0000) addresses for Star Fox USA Rev 2
ADDR_OBJ_BASE = 0x0336
OBJ_STRIDE = 0x36
OBJ_SLOTS = 64
ADDR_PLAYER_BASE = 0x036C  # slot 1
ADDR_PLAYER_X = 0x0378     # s16 world X
ADDR_PLAYER_Y = 0x037A     # s16 world Y (negative = higher)
ADDR_PLAYER_Z = 0x037C     # u16 world Z (rail progress)
ADDR_PLAYER_HP = 0x0396    # i8 shield HP (max 40)
ADDR_WING_L_HP = 0x03CC    # u8 left wing HP
ADDR_WING_R_HP = 0x0402    # u8 right wing HP
ADDR_KILLS = 0x14D9        # u8 kills counter
ADDR_BOMBS = 0x15AD        # u8 nova bombs
ADDR_STAGE_Z = 0x164B      # u16 monotonic stage scroll progress
ADDR_LIVES = 0x16EC        # u8 lives (3 at game start)
ADDR_BOSS_PTR = 0x16F7     # u16 pointer into WRAM alien table for active boss
ADDR_BOSS_HUD = 0x18A9     # u8 1 while boss ENEMY HP meter is active, 0 otherwise

SNES_IDX = {
    b: i
    for i, b in enumerate(
        ("B", "Y", "SELECT", "START", "UP", "DOWN", "LEFT", "RIGHT", "A", "X", "L", "R")
    )
}


def _s8(buf: bytes, off: int) -> int:
    v = buf[off]
    return v - 256 if v >= 128 else v


def boss_bar_visible(env: Any) -> bool:
    """Universal boss detector: white border at rows 17 & 22 AND red/pink fill in rows 19-20."""
    obs = env.em.get_screen()
    top = obs[17, 155:240]
    bot = obs[22, 155:240]
    w_top = int(((top[:, 0] > 230) & (top[:, 1] > 230) & (top[:, 2] > 230)).sum())
    w_bot = int(((bot[:, 0] > 230) & (bot[:, 1] > 230) & (bot[:, 2] > 230)).sum())
    if w_top < 65 or w_bot < 65:
        return False
    mid = obs[19:21, 160:236].astype(np.int16)
    colored = int(((mid[:, :, 0] >= 200) & ((mid[:, :, 0] - mid[:, :, 1]) >= 70)).sum())
    return colored >= 20


def read_wram(env: Any) -> Any:
    env.data.update_ram()
    return env.data.memory.blocks[0x7E0000]


def parse_wram(w: Any) -> dict[str, Any]:
    """Parse verified Star Fox WRAM (0x7E0000, 128KB)."""
    px, py = struct.unpack_from("<hh", w, ADDR_PLAYER_X)
    pz = struct.unpack_from("<H", w, ADDR_PLAYER_Z)[0]
    stage_z = struct.unpack_from("<H", w, ADDR_STAGE_Z)[0]
    hp = _s8(w, ADDR_PLAYER_HP)
    wing_l = w[ADDR_WING_L_HP]
    wing_r = w[ADDR_WING_R_HP]
    kills = w[ADDR_KILLS]
    bombs = w[ADDR_BOMBS]
    lives = w[ADDR_LIVES]
    boss_ptr = struct.unpack_from("<H", w, ADDR_BOSS_PTR)[0]
    boss_hud = w[ADDR_BOSS_HUD]

    # A boss is active when 0x16F7 points to a live alien slot AND either HUD flag is set
    # or the slot itself is still linked with non-zero HP (0x18A9 can flicker 1 frame on hit).
    slot_valid = (
        ADDR_OBJ_BASE <= boss_ptr < 0x1600
        and ((boss_ptr - ADDR_OBJ_BASE) % OBJ_STRIDE == 0)
    )
    slot_linked = False
    if slot_valid:
        snxt, sprv = struct.unpack_from("<HH", w, boss_ptr)
        slot_linked = (snxt != 0 or sprv != 0)
    boss_active = slot_valid and slot_linked and (boss_hud != 0 or w[boss_ptr + 0x2A] in range(1, 240))
    boss_hp = 0
    boss_x = 0
    boss_y = 0
    boss_z = 0
    parts: list[tuple[int, int, int, int, int]] = []
    if boss_active:
        boss_hp = w[boss_ptr + 0x2A]
        if boss_hp >= 240:
            boss_hp = 0
        boss_x, boss_y = struct.unpack_from("<hh", w, boss_ptr + 0x0C)
        boss_z = struct.unpack_from("<H", w, boss_ptr + 0x10)[0]
        for k in range(4, OBJ_SLOTS):
            b = ADDR_OBJ_BASE + k * OBJ_STRIDE
            if b == boss_ptr or b + OBJ_STRIDE > 0x1800:
                continue
            nxt, prv = struct.unpack_from("<HH", w, b)
            if nxt == 0 and prv == 0:
                continue
            parent = struct.unpack_from("<H", w, b + 0x06)[0]
            php = w[b + 0x2A]
            if parent == boss_ptr and 0 < php < 200:
                ox, oy = struct.unpack_from("<hh", w, b + 0x0C)
                oz = struct.unpack_from("<H", w, b + 0x10)[0]
                parts.append((b, ox, oy, oz, php))

    parts_hp = sum(p[4] for p in parts)
    return {
        "px": px,
        "py": py,
        "pz": pz,
        "stage_z": stage_z,
        "hp": hp,
        "wing_l": wing_l,
        "wing_r": wing_r,
        "kills": kills,
        "bombs": bombs,
        "lives": lives,
        "boss_ptr": boss_ptr,
        "boss_active": boss_active,
        "boss_hp": boss_hp,
        "boss_parts": parts,
        "boss_parts_hp": parts_hp,
        "boss_total_hp": boss_hp + parts_hp,
        "boss_x": boss_x,
        "boss_y": boss_y,
        "boss_z": boss_z,
    }


def _avoid_vector(w: bytes, px: int, py: int, pz: int, lookahead: int) -> tuple[float, float]:
    """Compute repulsive (dx, dy) away from nearby obstacles ahead of the Arwing."""
    rx = 0.0
    ry = 0.0
    for k in range(4, OBJ_SLOTS):
        b = ADDR_OBJ_BASE + k * OBJ_STRIDE
        if b + OBJ_STRIDE > 0x1800:
            break
        nxt, prv = struct.unpack_from("<HH", w, b)
        if nxt == 0 and prv == 0:
            continue
        oz = struct.unpack_from("<H", w, b + 0x10)[0]
        dz = (oz - pz) & 0xFFFF
        if dz < 50 or dz > lookahead:
            continue
        ox, oy = struct.unpack_from("<hh", w, b + 0x0C)
        dx = px - ox
        dy = py - oy
        if abs(dx) > 220 or abs(dy) > 180:
            continue
        ohp = w[b + 0x2A]
        weight = (2.5 if ohp >= 200 else 1.0) * (1.0 - dz / float(lookahead))
        rx += (weight if dx >= 0 else -weight) * max(0.0, 220.0 - abs(dx))
        ry += (weight if dy >= 0 else -weight) * max(0.0, 180.0 - abs(dy))
    return rx, ry


def _flight_trial_worker(env: Any, cfg: dict[str, Any]) -> dict[str, Any]:
    """Run one parameterized flight trial until boss spawn, death, or max_frames."""
    max_frames = int(cfg["max_frames"])
    min_boss_frame = int(cfg.get("min_boss_frame", 800))
    stop_on_boss = bool(cfg.get("stop_on_boss", True))
    target_dz = int(cfg.get("target_dz", 0))
    base_x = float(cfg.get("base_x", 0.0))
    base_y = float(cfg.get("base_y", -160.0))
    amp_x = float(cfg.get("amp_x", 160.0))
    amp_y = float(cfg.get("amp_y", 60.0))
    period_x = float(cfg.get("period_x", 240.0))
    period_y = float(cfg.get("period_y", 310.0))
    phase = float(cfg.get("phase", 0.0))
    roll_period = int(cfg.get("roll_period", 80))
    avoid_gain = float(cfg.get("avoid_gain", 0.35))
    lookahead = int(cfg.get("lookahead", 1600))
    boost_duty = float(cfg.get("boost_duty", 0.0))
    y_min = int(cfg.get("y_min", -280))
    y_max = int(cfg.get("y_max", -60))
    x_lim = int(cfg.get("x_lim", 260))
    fire_mod = int(cfg.get("fire_mod", 6))
    emergency_bomb_hp = int(cfg.get("emergency_bomb_hp", 0))

    w0 = read_wram(env)
    st0 = parse_wram(w0)
    start_lives = st0["lives"]
    start_z = st0["pz"]
    min_hp = st0["hp"]
    last_bomb_f = -999

    actions = np.zeros((max_frames, 12), dtype=np.int8)
    reached_boss = False
    died = False
    frames_run = 0
    total_dz = 0
    prev_z = start_z

    for f in range(max_frames):
        w = read_wram(env)
        st = parse_wram(w)
        if st["lives"] < start_lives or st["hp"] <= 0:
            died = True
            frames_run = f
            break
        if st["hp"] < min_hp:
            min_hp = st["hp"]

        dz_step = (st["pz"] - prev_z) & 0xFFFF
        if dz_step < 10000:
            total_dz += dz_step
        prev_z = st["pz"]

        if stop_on_boss and f >= min_boss_frame and (f % 30 == 0) and boss_bar_visible(env):
            reached_boss = True
            frames_run = f
            break
        if target_dz > 0 and total_dz >= target_dz:
            reached_boss = True
            frames_run = f
            break

        # Target point from smooth Lissajous weave + obstacle avoidance
        tx = base_x + amp_x * math.sin(2.0 * math.pi * f / period_x + phase)
        ty = base_y + amp_y * math.cos(2.0 * math.pi * f / period_y + phase * 0.7)
        if avoid_gain > 0:
            rx, ry = _avoid_vector(w, st["px"], st["py"], st["pz"], lookahead)
            tx += max(-220.0, min(220.0, rx * avoid_gain))
            ty += max(-120.0, min(120.0, ry * avoid_gain))
        tx = max(-x_lim, min(x_lim, tx))
        ty = max(y_min, min(y_max, ty))

        act = actions[f]
        if f % fire_mod < (fire_mod // 2):
            act[SNES_IDX["Y"]] = 1
        if st["px"] < tx - 12:
            act[SNES_IDX["RIGHT"]] = 1
        elif st["px"] > tx + 12:
            act[SNES_IDX["LEFT"]] = 1
        if st["py"] < ty - 12:
            act[SNES_IDX["UP"]] = 1
        elif st["py"] > ty + 12:
            act[SNES_IDX["DOWN"]] = 1
        if roll_period > 0:
            rm = f % roll_period
            # True Star Fox double-tap barrel roll (4f on, 4f off, 4f on) deflects enemy lasers!
            if (0 <= rm < 4) or (8 <= rm < 12):
                side = "L" if ((f // roll_period) % 2 == 0) else "R"
                act[SNES_IDX[side]] = 1
        if boost_duty > 0 and ((f % 120) < int(120 * boost_duty)):
            act[SNES_IDX["X"]] = 1
        if emergency_bomb_hp > 0 and st["hp"] <= emergency_bomb_hp and st["bombs"] > 0 and f - last_bomb_f > 300:
            act[SNES_IDX["A"]] = 1
            last_bomb_f = f

        env.em.set_button_mask(act)
        env.em.step()
        frames_run = f + 1

    st_end = parse_wram(read_wram(env))
    wings = (1 if st_end["wing_l"] > 0 else 0) + (1 if st_end["wing_r"] > 0 else 0)
    score = (
        (1_000_000.0 if reached_boss else 0.0)
        - (500_000.0 if died else 0.0)
        + total_dz * 1.5
        + st_end["hp"] * 800.0
        + min_hp * 200.0
        + wings * 3000.0
        + st_end["bombs"] * 1200.0
        + st_end["kills"] * 80.0
        - frames_run * 0.5
    )
    return {
        "cfg": cfg,
        "reached_boss": reached_boss,
        "died": died,
        "frames": frames_run,
        "total_dz": total_dz,
        "hp": st_end["hp"],
        "min_hp": min_hp,
        "lives": st_end["lives"],
        "bombs": st_end["bombs"],
        "wings": wings,
        "kills": st_end["kills"],
        "boss_ptr": st_end["boss_ptr"],
        "boss_hp": st_end["boss_hp"],
        "boss_parts_hp": st_end["boss_parts_hp"],
        "score": score,
        "actions": actions[:frames_run].copy(),
    }


def _boss_trial_worker(env: Any, cfg: dict[str, Any]) -> dict[str, Any]:
    """Run one parameterized 3D-tracking boss fight trial until boss dies, player dies, or max_frames."""
    max_frames = int(cfg["max_frames"])
    intro_frames = int(cfg.get("intro_frames", 180))
    intro_x = float(cfg.get("intro_x", 0.0))
    intro_y = float(cfg.get("intro_y", -90.0))
    y_off = float(cfg.get("y_off", 160.0))
    x_scale = float(cfg.get("x_scale", 0.9))
    x_bias = float(cfg.get("x_bias", 0.0))
    weave_x = float(cfg.get("weave_x", 25.0))
    weave_y = float(cfg.get("weave_y", 20.0))
    weave_period = float(cfg.get("weave_period", 150.0))
    roll_period = int(cfg.get("roll_period", 65))
    bomb_start = int(cfg.get("bomb_start", 260))
    bomb_gap = int(cfg.get("bomb_gap", 200))
    bomb_max = int(cfg.get("bomb_max", 3))
    target_mode = str(cfg.get("target_mode", "max_hp_part"))
    fire_mod = int(cfg.get("fire_mod", 6))
    y_min = int(cfg.get("y_min", -290))
    y_max = int(cfg.get("y_max", -60))
    x_lim = int(cfg.get("x_lim", 280))
    min_clear_frame = int(cfg.get("min_clear_frame", 250))

    w0 = read_wram(env)
    st0 = parse_wram(w0)
    start_lives = st0["lives"]
    seen_boss = bool(st0["boss_active"])
    min_boss_hp = st0["boss_hp"] if seen_boss else 999
    min_parts_hp = st0["boss_parts_hp"] if seen_boss else 999
    bombs_used = 0
    last_bomb_f = -999

    actions = np.zeros((max_frames, 12), dtype=np.int8)
    killed = False
    died = False
    frames_run = 0
    boss_gone_streak = 0
    prev_bx = st0["boss_x"]
    prev_by = st0["boss_y"]
    lead = float(cfg.get("lead", 0.0))

    for f in range(max_frames):
        w = read_wram(env)
        st = parse_wram(w)
        if st["lives"] < start_lives or st["hp"] <= 0:
            died = True
            frames_run = f
            break

        if st["boss_active"]:
            seen_boss = True
            if st["boss_hp"] < min_boss_hp:
                min_boss_hp = st["boss_hp"]
            if st["boss_parts_hp"] < min_parts_hp:
                min_parts_hp = st["boss_parts_hp"]

        if seen_boss and f >= min_clear_frame and (not st["boss_active"] or (st["boss_hp"] == 0 and st["boss_parts_hp"] == 0)):
            boss_gone_streak += 1
            if boss_gone_streak >= 45:
                killed = True
                frames_run = f
                break
        else:
            boss_gone_streak = 0

        act = actions[f]
        if f % fire_mod < (fire_mod // 2):
            act[SNES_IDX["Y"]] = 1

        if f < intro_frames:
            tx, ty = intro_x, intro_y
        else:
            tx, ty = 0.0, -150.0
            parts = st["boss_parts"]
            if target_mode == "max_hp_part" and parts:
                parts_s = sorted(parts, key=lambda p: (-p[4], p[0]))
                _, ox, oy, _, _ = parts_s[0]
                tx, ty = ox * x_scale + x_bias, oy + y_off
            elif target_mode == "min_hp_part" and parts:
                parts_s = sorted(parts, key=lambda p: (p[4], p[0]))
                _, ox, oy, _, _ = parts_s[0]
                tx, ty = ox * x_scale + x_bias, oy + y_off
            elif target_mode == "cycle_parts" and parts:
                p = parts[(f // 180) % len(parts)]
                tx, ty = p[1] * x_scale + x_bias, p[2] + y_off
            elif target_mode == "any_enemy":
                # Track closest/highest-HP non-player active enemy object
                best_obj = None
                for k in range(4, OBJ_SLOTS):
                    b = ADDR_OBJ_BASE + k * OBJ_STRIDE
                    if b + OBJ_STRIDE > 0x1800:
                        break
                    nxt, prv = struct.unpack_from("<HH", w, b)
                    if nxt == 0 and prv == 0:
                        continue
                    ehp = w[b + 0x2A]
                    if 2 <= ehp < 200:
                        ox, oy = struct.unpack_from("<hh", w, b + 0x0C)
                        if best_obj is None or ehp > best_obj[0]:
                            best_obj = (ehp, ox, oy)
                if best_obj is not None:
                    tx, ty = best_obj[1] * x_scale + x_bias, best_obj[2] + y_off
                elif st["boss_active"]:
                    tx, ty = st["boss_x"] * x_scale + x_bias, st["boss_y"] + y_off
            elif target_mode == "dancing_insector":
                if parts:
                    leg_shp = struct.unpack_from("<H", w, parts[0][0] + 4)[0]
                    if leg_shp == 0xBC28:
                        # Spinning blades: stay high/safe at -258!
                        tx = st["boss_x"] * x_scale + x_bias
                        ty = -258.0
                    else:
                        # Track lowest-HP leg X (or boss X if bias=0) at high altitude!
                        if cfg.get("track_min_leg", False):
                            lp = min(parts, key=lambda p: (p[4], p[0]))
                            tx = lp[1] * x_scale + x_bias
                        else:
                            tx = st["boss_x"] * x_scale + x_bias
                        ty = max(-260.0, min(-180.0, st["boss_y"] + y_off))
                elif st["boss_active"]:
                    tx = st["boss_x"] * x_scale + x_bias
                    ty = max(-260.0, min(-95.0, st["boss_y"] + y_off))
            elif target_mode == "dodge_boss" and st["boss_active"]:
                tx = st["boss_x"] * x_scale + x_bias
                ty = st["boss_y"] + y_off
                # Repel ONLY away from actual enemy projectiles/lasers ahead!
                for k in range(4, OBJ_SLOTS):
                    b = ADDR_OBJ_BASE + k * OBJ_STRIDE
                    if b == st["boss_ptr"] or b + OBJ_STRIDE > 0x1800:
                        continue
                    nxt, prv = struct.unpack_from("<HH", w, b)
                    if nxt == 0 and prv == 0:
                        continue
                    shp = struct.unpack_from("<H", w, b + 4)[0]
                    if shp not in (0xBABC, 0xB219, 0xB34D, 0xB369):
                        continue
                    oz = struct.unpack_from("<H", w, b + 0x10)[0]
                    dz = (oz - st["pz"]) & 0xFFFF
                    if 30 < dz < 700:
                        ox, oy = struct.unpack_from("<hh", w, b + 0x0C)
                        if abs(ox - st["px"]) < 95 and abs(oy - st["py"]) < 85:
                            tx = st["px"] + (180.0 if st["px"] >= ox else -180.0)
                            break
            elif target_mode == "lead_boss" and st["boss_active"]:
                vx = max(-60, min(60, st["boss_x"] - prev_bx))
                vy = max(-60, min(60, st["boss_y"] - prev_by))
                tx = (st["boss_x"] + lead * vx) * x_scale + x_bias
                ty = st["boss_y"] + lead * vy * 0.5 + y_off
            elif st["boss_active"]:
                tx, ty = st["boss_x"] * x_scale + x_bias, st["boss_y"] + y_off
            prev_bx = st["boss_x"]
            prev_by = st["boss_y"]

            cur_weave_x = weave_x
            if not parts and cfg.get("phase2_weave_x", 0) > 0:
                cur_weave_x = float(cfg["phase2_weave_x"])
            if cur_weave_x > 0:
                tx += cur_weave_x * math.sin(2.0 * math.pi * f / weave_period)
            if weave_y > 0:
                ty += weave_y * math.cos(2.0 * math.pi * f / (weave_period * 1.3))
            tx = max(-x_lim, min(x_lim, tx))
            ty = max(y_min, min(y_max, ty))

        if st["px"] < tx - 10:
            act[SNES_IDX["RIGHT"]] = 1
        elif st["px"] > tx + 10:
            act[SNES_IDX["LEFT"]] = 1
        if st["py"] < ty - 10:
            act[SNES_IDX["UP"]] = 1
        elif st["py"] > ty + 10:
            act[SNES_IDX["DOWN"]] = 1

        if roll_period > 0:
            rm = f % roll_period
            if cfg.get("double_tap_roll", True):
                if (0 <= rm < 4) or (8 <= rm < 12):
                    side = "L" if ((f // roll_period) % 2 == 0) else "R"
                    act[SNES_IDX[side]] = 1
            elif rm < 10:
                side = "L" if ((f // roll_period) % 2 == 0) else "R"
                act[SNES_IDX[side]] = 1

        reserve = int(cfg.get("reserve_bombs_phase2", 0))
        det_delay = int(cfg.get("bomb_det_delay", 32))
        can_bomb = (st["bombs"] > reserve) or (not st["boss_parts"])
        if last_bomb_f >= 0 and (
            (0 <= (f - last_bomb_f) < 6)
            or (det_delay > 0 and det_delay <= (f - last_bomb_f) < det_delay + 6)
        ):
            act[SNES_IDX["A"]] = 1
        elif (
            can_bomb
            and f >= bomb_start
            and st["bombs"] > 0
            and (f - last_bomb_f) >= bomb_gap
            and abs(st["px"] - tx) < 140
        ):
            act[SNES_IDX["A"]] = 1
            last_bomb_f = f

        env.em.set_button_mask(act)
        env.em.step()
        frames_run = f + 1

    st_end = parse_wram(read_wram(env))
    score = (
        (2_000_000.0 if killed else 0.0)
        - (500_000.0 if died else 0.0)
        - (min_boss_hp if not killed else 0) * 10000.0
        - (min_parts_hp if not killed else 0) * 5000.0
        + st_end["hp"] * 800.0
        + st_end["bombs"] * 500.0
        + st_end["kills"] * 40.0
        - frames_run * 1.5
    )
    return {
        "cfg": cfg,
        "killed": killed,
        "died": died,
        "frames": frames_run,
        "hp": st_end["hp"],
        "lives": st_end["lives"],
        "bombs": st_end["bombs"],
        "kills": st_end["kills"],
        "min_boss_hp": min_boss_hp,
        "min_parts_hp": min_parts_hp,
        "end_boss_hp": st_end["boss_hp"],
        "end_parts_hp": st_end["boss_parts_hp"],
        "score": score,
        "actions": actions[:frames_run].copy(),
    }


_WORKER_ENV: Any = None
_WORKER_STATE: str = ""


def _run_trial_safe(payload: tuple[str, str, dict[str, Any]]) -> dict[str, Any]:
    """Run one flight or boss trial inside a persistent worker using clean env.reset()."""
    global _WORKER_ENV, _WORKER_STATE
    kind, state_name, cfg = payload
    if _WORKER_ENV is None or _WORKER_STATE != state_name:
        if _WORKER_ENV is not None:
            _WORKER_ENV.close()
        add_custom_integrations(GAME_DIR)
        _WORKER_ENV = make_env(game=GAME, state=state_name, game_dir=GAME_DIR, render_mode=None)
        _WORKER_STATE = state_name
    _WORKER_ENV.reset()
    if kind == "flight":
        return _flight_trial_worker(_WORKER_ENV, cfg)
    return _boss_trial_worker(_WORKER_ENV, cfg)


def run_parallel_trials(
    kind: str,
    state_name: str,
    configs: list[dict[str, Any]],
    *,
    jobs: int = 4,
) -> list[dict[str, Any]]:
    n_workers = max(1, min(4, int(jobs)))
    payloads = [(kind, state_name, cfg) for cfg in configs]
    if n_workers == 1:
        res = [_run_trial_safe(p) for p in payloads]
        global _WORKER_ENV, _WORKER_STATE
        if _WORKER_ENV is not None:
            _WORKER_ENV.close()
            _WORKER_ENV = None
            _WORKER_STATE = ""
        return res
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("spawn")) as ex:
        return list(ex.map(_run_trial_safe, payloads))


def load_state_bytes(state_name: str) -> bytes:
    add_custom_integrations(GAME_DIR)
    env = make_env(game=GAME, state=state_name, game_dir=GAME_DIR, render_mode=None)
    env.reset()
    st = env.em.get_state()
    env.close()
    return st


def replay_and_save_end(
    state_name: str,
    actions: np.ndarray,
    out_npz: Path,
    save_next_state: str | None = None,
    screenshot_path: Path | None = None,
) -> dict[str, Any]:
    add_custom_integrations(GAME_DIR)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, actions=actions.astype(np.int8))
    env = make_env(game=GAME, state=state_name, game_dir=GAME_DIR, render_mode=None)
    env.reset()
    for a in actions:
        env.em.set_button_mask(a)
        env.em.step()
    st = parse_wram(read_wram(env))
    if screenshot_path is not None:
        screenshot_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(env.em.get_screen()).save(screenshot_path)
    if save_next_state:
        save_state(env, GAME_DIR, GAME, save_next_state)
    env.close()
    return st


def cmd_race_flight(args: argparse.Namespace) -> int:
    configs: list[dict[str, Any]] = []
    # Diverse 16-trial grid over altitude, weave amplitude, obstacle avoidance, roll period, boost
    mid_y = (args.y_min + args.y_max) / 2.0
    span_y = (args.y_max - args.y_min) / 6.0
    y_vals = [mid_y - span_y, mid_y, mid_y + span_y, mid_y]
    avoid_vals = [0.0, 0.35, 0.7, 0.25]
    for i in range(args.trials):
        configs.append(
            {
                "id": i,
                "max_frames": args.max_frames,
                "min_boss_frame": args.min_boss_frame,
                "stop_on_boss": not args.no_boss_stop,
                "target_dz": args.target_dz,
                "base_x": (-60, 0, 60, 0)[i % 4] * min(1.0, args.x_lim / 180.0),
                "base_y": y_vals[i % len(y_vals)],
                "amp_x": (120, 180, 220, 80)[(i // 4) % 4] * min(1.0, args.x_lim / 200.0),
                "amp_y": (45, 75, 30, 90)[(i // 2) % 4] * min(1.0, (args.y_max - args.y_min) / 220.0),
                "period_x": (200, 280, 360, 160)[i % 4],
                "period_y": (250, 330, 190, 410)[(i // 3) % 4],
                "phase": (i * 0.85) % 6.28,
                "roll_period": (60, 90, 120, 45)[i % 4],
                "avoid_gain": avoid_vals[(i // 4) % len(avoid_vals)],
                "lookahead": 1600,
                "boost_duty": 0.25 if (i % 5 == 0) else 0.0,
                "fire_mod": 6,
                "y_min": args.y_min,
                "y_max": args.y_max,
                "x_lim": args.x_lim,
            }
        )

    t0 = time.monotonic()
    results = run_parallel_trials("flight", args.state, configs, jobs=min(4, args.jobs))
    results.sort(key=lambda r: r["score"], reverse=True)
    print(f"Flight race done in {time.monotonic() - t0:.1f}s ({len(results)} trials):", flush=True)
    for r in results[:6]:
        print(
            f"  id={r['cfg']['id']:2d} boss={r['reached_boss']} died={r['died']} f={r['frames']:5d} "
            f"dz={r['total_dz']:5d} hp={r['hp']:2d}(min={r['min_hp']:2d}) w={r['wings']} "
            f"bombs={r['bombs']} kills={r['kills']:2d} b_hp={r['boss_hp']}+{r['boss_parts_hp']} score={r['score']:.0f}",
            flush=True,
        )
    best = results[0]
    out_npz = ROUTE_DIR / f"{args.out}.npz"
    shot = ROUTE_DIR / f"{args.out}.png"
    st_end = replay_and_save_end(
        args.state,
        best["actions"],
        out_npz,
        save_next_state=args.save_state or None,
        screenshot_path=shot,
    )
    print(f"Saved {out_npz} ({len(best['actions'])}f) -> {st_end}", flush=True)
    return 0 if best["reached_boss"] else 1


def cmd_race_boss(args: argparse.Namespace) -> int:
    configs: list[dict[str, Any]] = []
    y_offs = [args.y_off - 40, args.y_off, args.y_off + 40, args.y_off - 80]
    modes = ["boss_body", "min_hp_part", "max_hp_part", "cycle_parts"]
    for i in range(args.trials):
        configs.append(
            {
                "id": i,
                "max_frames": args.max_frames,
                "intro_frames": args.intro_frames,
                "intro_x": (-220.0, 220.0, -220.0, 220.0)[i % 4] if args.intro_frames > 0 else 0.0,
                "intro_y": max(args.y_min, min(args.y_max, (-180.0, -180.0, -80.0, -80.0)[i % 4])) if args.intro_frames > 0 else -90.0,
                "y_off": y_offs[i % len(y_offs)],
                "x_scale": (0.85, 0.90, 0.95, 0.80)[i % 4] if args.target_mode in ("dancing_insector", "dodge_boss") else ((0.45, 0.60, 0.30, 0.75)[i % 4] if args.target_mode == "lead_boss" else (0.75, 0.85, 0.65, 0.90)[i % 4]),
                "lead": (10.0, 14.0, 18.0, 6.0)[(i // 2) % 4] if args.target_mode == "lead_boss" else 0.0,
                "x_bias": (0, -15, 15, 0)[i % 4],
                "weave_x": (90, 45, 120, 60)[i % 4] * args.weave_scale,
                "weave_y": (90, 35, 110, 60)[i % 4] * args.weave_scale,
                "phase2_weave_x": (80, 100, 60, 110)[i % 4],
                "weave_period": (110, 140, 90, 160)[i % 4],
                "roll_period": (50, 60, 45, 70)[i % 4] if args.target_mode in ("dancing_insector", "lead_boss", "dodge_boss") else (85, 70, 100, 60)[i % 4],
                "double_tap_roll": True if args.target_mode in ("dancing_insector", "lead_boss", "dodge_boss") else (i % 2 == 1),
                "track_min_leg": (i % 2 == 1),
                "bomb_start": args.bomb_start + (i % 4) * 40,
                "bomb_gap": args.bomb_gap,
                "bomb_det_delay": (26, 34, 42, 0)[i % 4],
                "bomb_max": args.bomb_max,
                "reserve_bombs_phase2": 1 if (i % 2 == 1) else 0,
                "target_mode": args.target_mode if args.target_mode else modes[i % len(modes)],
                "fire_mod": 4 if (args.target_mode in ("dancing_insector", "lead_boss", "dodge_boss") and i >= 4) else (6 if (i % 3 != 0) else 4),
                "min_clear_frame": args.min_clear_frame,
                "y_min": args.y_min,
                "y_max": args.y_max,
                "x_lim": args.x_lim,
            }
        )

    t0 = time.monotonic()
    results = run_parallel_trials("boss", args.state, configs, jobs=min(4, args.jobs))
    results.sort(key=lambda r: r["score"], reverse=True)
    print(f"Boss race done in {time.monotonic() - t0:.1f}s ({len(results)} trials):", flush=True)
    for r in results[:6]:
        print(
            f"  id={r['cfg']['id']:2d} killed={r['killed']} died={r['died']} f={r['frames']:4d} "
            f"hp={r['hp']:2d} lives={r['lives']} bombs={r['bombs']} "
            f"min_b={r['min_boss_hp']:2d}+{r['min_parts_hp']:2d} end_b={r['end_boss_hp']:2d}+{r['end_parts_hp']:2d} "
            f"mode={r['cfg']['target_mode']} y_off={r['cfg']['y_off']:.0f} score={r['score']:.0f}",
            flush=True,
        )
    best = results[0]
    out_npz = ROUTE_DIR / f"{args.out}.npz"
    shot = ROUTE_DIR / f"{args.out}.png"
    st_end = replay_and_save_end(
        args.state,
        best["actions"],
        out_npz,
        save_next_state=args.save_state or None,
        screenshot_path=shot,
    )
    print(f"Saved {out_npz} ({len(best['actions'])}f) -> {st_end}", flush=True)
    return 0 if best["killed"] else 1


def _step_lane(env: Any, tx: float, ty: float, frames: int, fire_mod: int = 6, brake: bool = False) -> tuple[np.ndarray, bool, bool]:
    """Fly smoothly toward (tx, ty) for `frames`, returning (actions, hit_boss, died)."""
    acts = np.zeros((frames, 12), dtype=np.int8)
    w0 = read_wram(env)
    st0 = parse_wram(w0)
    start_lives = st0["lives"]
    for f in range(frames):
        w = read_wram(env)
        st = parse_wram(w)
        if st["lives"] < start_lives or st["hp"] <= 0:
            return acts[:f], False, True
        if f > 0 and (f % 30 == 0) and boss_bar_visible(env):
            return acts[:f], True, False
        act = acts[f]
        if f % fire_mod < (fire_mod // 2):
            act[SNES_IDX["Y"]] = 1
        if brake:
            act[SNES_IDX["B"]] = 1
        if st["px"] < tx - 8:
            act[SNES_IDX["RIGHT"]] = 1
        elif st["px"] > tx + 8:
            act[SNES_IDX["LEFT"]] = 1
        if st["py"] < ty - 8:
            act[SNES_IDX["UP"]] = 1
        elif st["py"] > ty + 8:
            act[SNES_IDX["DOWN"]] = 1
        env.em.set_button_mask(act)
        env.em.step()
    return acts, False, False


def cmd_solve_corridor(args: argparse.Namespace) -> int:
    """Fast beam-lane corridor solver (high/mid/low/left/right/brake lanes) for zero-damage tunnels."""
    add_custom_integrations(GAME_DIR)
    env = make_env(game=GAME, state=args.state, game_dir=GAME_DIR, render_mode=None)
    env.reset()
    lanes = [
        (0.0, float(args.y_high), False),
        (0.0, float(args.y_mid), False),
        (0.0, float(args.y_low), False),
        (-float(args.x_side), float(args.y_mid), False),
        (float(args.x_side), float(args.y_mid), False),
        (-float(args.x_side), float(args.y_low), False),
        (float(args.x_side), float(args.y_low), False),
        (-float(args.x_side), float(args.y_high), False),
        (float(args.x_side), float(args.y_high), False),
    ]
    chunk = int(args.chunk)
    width = int(args.width)
    max_chunks = int(args.max_frames // chunk)
    min_boss_frame = int(args.min_boss_frame)

    # Frontier item: (score, state_bytes, actions_list, total_frames, hp, done)
    st0 = parse_wram(read_wram(env))
    frontier: list[tuple[float, bytes, list[np.ndarray], int, int, bool]] = [
        (float(st0["hp"] * 100), env.em.get_state(), [], 0, st0["hp"], False)
    ]
    winner = None
    t0 = time.monotonic()

    for step_i in range(max_chunks):
        cands: list[tuple[float, bytes, list[np.ndarray], int, int, bool]] = []
        for _, s_bytes, act_list, cur_f, _, _ in frontier:
            for tx, ty, brk in lanes:
                env.em.set_state(s_bytes)
                chunk_acts, hit_boss, died = _step_lane(env, tx, ty, chunk, brake=brk)
                if died:
                    continue
                st = parse_wram(read_wram(env))
                nf = cur_f + len(chunk_acts)
                done = bool(hit_boss and nf >= min_boss_frame)
                wings = (1 if st["wing_l"] > 0 else 0) + (1 if st["wing_r"] > 0 else 0)
                sc = (100000.0 if done else 0.0) + st["hp"] * 500.0 + wings * 300.0 + st["kills"] * 20.0 + nf * 0.1
                ns = env.em.get_state()
                cands.append((sc, ns, act_list + [chunk_acts], nf, st["hp"], done))
                if done and winner is None:
                    winner = cands[-1]
        if winner is not None:
            print(f"[corridor] BOSS REACHED at step={step_i+1} f={winner[3]} hp={winner[4]} dt={time.monotonic()-t0:.1f}s", flush=True)
            break
        if not cands:
            print(f"[corridor] ALL DIED at step={step_i+1}", flush=True)
            break
        # Deduplicate slightly by (hp, lane_bucket) and keep top `width`
        cands.sort(key=lambda c: c[0], reverse=True)
        frontier = cands[:width]
        if (step_i + 1) % 3 == 0:
            print(f"[corridor] step={step_i+1}/{max_chunks} f={frontier[0][3]} best_hp={frontier[0][4]} dt={time.monotonic()-t0:.1f}s", flush=True)

    best = winner if winner is not None else frontier[0]
    full_acts = np.concatenate(best[2], axis=0) if best[2] else np.zeros((0, 12), dtype=np.int8)
    env.close()
    out_npz = ROUTE_DIR / f"{args.out}.npz"
    st_end = replay_and_save_end(
        args.state,
        full_acts,
        out_npz,
        save_next_state=args.save_state or None,
        screenshot_path=ROUTE_DIR / f"{args.out}.png",
    )
    print(f"Saved {out_npz} ({len(full_acts)}f) -> {st_end}", flush=True)
    return 0 if winner is not None else 1


def cmd_advance_stage(args: argparse.Namespace) -> int:
    """Advance from boss defeat through clear tally, map, and next-stage launch until controllable."""
    add_custom_integrations(GAME_DIR)
    env = make_env(game=GAME, state=args.state, game_dir=GAME_DIR, render_mode="rgb_array")
    obs, _ = env.reset()
    zero = np.zeros(12, dtype=np.int8)
    btn_start = np.zeros(12, dtype=np.int8)
    btn_start[SNES_IDX["START"]] = 1
    btn_r = np.zeros(12, dtype=np.int8)
    btn_r[SNES_IDX["RIGHT"]] = 1

    actions: list[np.ndarray] = []
    out_dir = ROUTE_DIR / f"{args.out}_frames"
    out_dir.mkdir(parents=True, exist_ok=True)
    found_ctrl = False

    # Wait initial clear animation before pressing START
    for f in range(1, args.max_frames + 1):
        act = btn_start if (f >= args.press_start_after and (f % args.start_every) < 6) else zero
        obs, _, _, _, _ = env.step(act)
        actions.append(act.copy())
        if f % 300 == 0:
            st = parse_wram(read_wram(env))
            Image.fromarray(obs).save(out_dir / f"f_{f:05d}.png")
            print(
                f"  adv f={f:5d} mean={obs.mean():5.1f} hp={st['hp']:2d} lives={st['lives']} "
                f"bombs={st['bombs']} px={st['px']:4d} py={st['py']:4d} z={st['stage_z']}",
                flush=True,
            )
        # After min_wait, check every 60 frames whether RIGHT actually changes player_x!
        if f >= args.min_wait and f % 60 == 0:
            st_chk = env.em.get_state()
            for _ in range(15):
                env.em.set_button_mask(zero)
                env.em.step()
            px0 = parse_wram(read_wram(env))["px"]
            env.em.set_state(st_chk)
            for _ in range(15):
                env.em.set_button_mask(btn_r)
                env.em.step()
            st1 = parse_wram(read_wram(env))
            px1 = st1["px"]
            env.em.set_state(st_chk)
            if abs(px1 - px0) >= 8 and st1["hp"] > 0:
                print(f"*** CONTROL ACTIVE IN NEXT STAGE at f={f}! px0={px0} -> px1={px1} ***", flush=True)
                Image.fromarray(obs).save(ROUTE_DIR / f"{args.out}.png")
                found_ctrl = True
                break

    arr = np.array(actions, dtype=np.int8)
    out_npz = ROUTE_DIR / f"{args.out}.npz"
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, actions=arr)
    if args.save_state:
        save_state(env, GAME_DIR, GAME, args.save_state)
        print(f"Saved state {args.save_state} and {out_npz} ({len(arr)}f)", flush=True)
    env.close()
    return 0 if found_ctrl else 1


def main() -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    pf = sub.add_parser("race-flight")
    pf.add_argument("--state", required=True)
    pf.add_argument("--out", required=True)
    pf.add_argument("--save-state", default="")
    pf.add_argument("--max-frames", type=int, default=8000)
    pf.add_argument("--min-boss-frame", type=int, default=800)
    pf.add_argument("--no-boss-stop", action="store_true")
    pf.add_argument("--target-dz", type=int, default=0)
    pf.add_argument("--trials", type=int, default=16)
    pf.add_argument("--jobs", type=int, default=4)
    pf.add_argument("--y-min", type=int, default=-280)
    pf.add_argument("--y-max", type=int, default=-60)
    pf.add_argument("--x-lim", type=int, default=260)

    pb = sub.add_parser("race-boss")
    pb.add_argument("--state", required=True)
    pb.add_argument("--out", required=True)
    pb.add_argument("--save-state", default="")
    pb.add_argument("--max-frames", type=int, default=5500)
    pb.add_argument("--intro-frames", type=int, default=180)
    pb.add_argument("--y-off", type=float, default=160.0)
    pb.add_argument("--bomb-start", type=int, default=260)
    pb.add_argument("--bomb-gap", type=int, default=140)
    pb.add_argument("--bomb-max", type=int, default=3)
    pb.add_argument("--target-mode", default="")
    pb.add_argument("--weave-scale", type=float, default=1.0)
    pb.add_argument("--min-clear-frame", type=int, default=250)
    pb.add_argument("--trials", type=int, default=16)
    pb.add_argument("--jobs", type=int, default=4)
    pb.add_argument("--y-min", type=int, default=-290)
    pb.add_argument("--y-max", type=int, default=-60)
    pb.add_argument("--x-lim", type=int, default=280)

    pa = sub.add_parser("advance-stage")
    pa.add_argument("--state", required=True)
    pa.add_argument("--out", required=True)
    pa.add_argument("--save-state", default="")
    pa.add_argument("--max-frames", type=int, default=4500)
    pa.add_argument("--min-wait", type=int, default=600)
    pa.add_argument("--press-start-after", type=int, default=700)
    pa.add_argument("--start-every", type=int, default=140)

    pc = sub.add_parser("solve-corridor")
    pc.add_argument("--state", required=True)
    pc.add_argument("--out", required=True)
    pc.add_argument("--save-state", default="")
    pc.add_argument("--max-frames", type=int, default=2800)
    pc.add_argument("--min-boss-frame", type=int, default=400)
    pc.add_argument("--chunk", type=int, default=120)
    pc.add_argument("--width", type=int, default=2)
    pc.add_argument("--y-high", type=float, default=-120.0)
    pc.add_argument("--y-mid", type=float, default=-60.0)
    pc.add_argument("--y-low", type=float, default=-15.0)
    pc.add_argument("--x-side", type=float, default=65.0)

    args = p.parse_args()
    if args.cmd == "race-flight":
        return cmd_race_flight(args)
    if args.cmd == "race-boss":
        return cmd_race_boss(args)
    if args.cmd == "advance-stage":
        return cmd_advance_stage(args)
    if args.cmd == "solve-corridor":
        return cmd_solve_corridor(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
