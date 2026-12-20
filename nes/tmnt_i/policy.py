"""Picklable reactive policies and scoring helpers for Teenage Mutant Ninja Turtles (NES).

All functions are top-level and picklable for ``retro_harness.search.policy_beam_search``.
Produces 100% legal 9-button NES controller actions (no opposing D-pad).
"""

from __future__ import annotations

import math
from typing import Any, Sequence

from tmnt_i.ram import (
    ADDR_ACTIVE_TURTLE,
    ADDR_AREA,
    ADDR_BOSS_HP,
    ADDR_DAM_BOMBS,
    ADDR_ENT_FLAGS,
    ADDR_ENT_HP,
    ADDR_ENT_TYPE,
    ADDR_ENT_X,
    ADDR_ENT_Y,
    ADDR_GAMEOVER,
    ADDR_HEALTH_BASE,
    ADDR_IN_VAN,
    ADDR_MISSILES,
    ADDR_MODE_59,
    ADDR_PLAYER_IFRAMES,
    ADDR_PLAYER_X,
    ADDR_PLAYER_Y,
    ADDR_ROOM,
    ADDR_ROPES,
    active_turtle,
    alive_turtles,
    dam_bombs_defused,
    is_overworld,
    player_facing_left,
    read_scroll_y,
    read_world_pos,
    total_hp,
    turtle_hps,
)

# Override chord palettes for policy_beam_search (Branch 0 is reactive policy).
OVERWORLD_CHORDS: tuple[str, ...] = (
    "R",
    "L",
    "U",
    "D",
    "U+R",
    "D+R",
    "U+L",
    "D+L",
    "B/-",
    "-",
)

VAN_CHORDS: tuple[str, ...] = (
    "R",
    "L",
    "U",
    "D",
    "R/R/R+B/R",
    "L/L/L+B/L",
    "U/U/U+B/U",
    "D/D/D+B/D",
    "B/-",
    "R+A/R",
    "L+A/L",
    "SELECT/-/-/-",
    "-",
)

SIDESCROLL_CHORDS: tuple[str, ...] = (
    "R",
    "L",
    "U",
    "D",
    "R+A",
    "L+A",
    "A",
    "R+A/R+A/R/R",
    "L+A/L+A/L/L",
    "R+B/R",
    "L+B/L",
    "D+R",
    "D+L",
    "B/-",
    "-",
)

ROPE_CHORDS: tuple[str, ...] = SIDESCROLL_CHORDS + ("SELECT/-/-/-",)

SWIM_CHORDS: tuple[str, ...] = (
    "R+A/R",
    "L+A/L",
    "U+A/U",
    "D+A/D",
    "U+R+A/U+R",
    "D+R+A/D+R",
    "U+L+A/U+L",
    "D+L+A/D+L",
    "R",
    "L",
    "U",
    "D",
    "A/-",
    "-",
)

LADDER_CHORDS: tuple[str, ...] = (
    "U",
    "D",
    "R",
    "L",
    "R/R/U/U/U/U/U/U",
    "L/L/U/U/U/U/U/U",
    "R/R/R/R/U/U/U/U",
    "L/L/L/L/U/U/U/U",
    "B/-",
    "-",
)

BOSS_CHORDS: tuple[str, ...] = (
    "R",
    "L",
    "R+A",
    "L+A",
    "A",
    "B/-",
    "R+B/R",
    "L+B/L",
    "R+A+B/R+A",
    "L+A+B/L+A",
    "A+B/A/-/-",
    "D+B/D",
    "-",
)


def polyline_metrics(
    wx: int, wy: int, wps: Sequence[tuple[int, int]]
) -> tuple[float, float, tuple[float, float]]:
    """Return ``(progress_px, cross_track_dist, lookahead_xy)`` along ``wps``."""
    n = len(wps)
    if n == 0:
        return 0.0, 0.0, (float(wx), float(wy))
    if n == 1:
        tx, ty = float(wps[0][0]), float(wps[0][1])
        return 0.0, math.hypot(wx - tx, wy - ty), (tx, ty)

    best_dist = float("inf")
    best_prog = 0.0
    best_seg = 0
    best_t = 0.0
    cum = 0.0
    cum_lens = [0.0]

    for i in range(n - 1):
        x0, y0 = wps[i]
        x1, y1 = wps[i + 1]
        dx = float(x1 - x0)
        dy = float(y1 - y0)
        seg_len = math.hypot(dx, dy)
        if seg_len < 1e-6:
            t = 0.0
            px, py = float(x0), float(y0)
        else:
            t = ((wx - x0) * dx + (wy - y0) * dy) / (seg_len * seg_len)
            t = max(0.0, min(1.0, t))
            px = x0 + t * dx
            py = y0 + t * dy
        dist = math.hypot(wx - px, wy - py)
        if dist < best_dist:
            best_dist = dist
            best_prog = cum + t * seg_len
            best_seg = i
            best_t = t
        cum += seg_len
        cum_lens.append(cum)

    # Lookahead point ~42 px ahead along the polyline.
    target_s = min(cum, best_prog + 42.0)
    lx, ly = float(wps[-1][0]), float(wps[-1][1])
    for i in range(best_seg, n - 1):
        if cum_lens[i + 1] >= target_s - 1e-6:
            seg_len = cum_lens[i + 1] - cum_lens[i]
            frac = (target_s - cum_lens[i]) / seg_len if seg_len > 1e-6 else 1.0
            frac = max(0.0, min(1.0, frac))
            lx = wps[i][0] + frac * (wps[i + 1][0] - wps[i][0])
            ly = wps[i][1] + frac * (wps[i + 1][1] - wps[i][1])
            break

    return best_prog, best_dist, (lx, ly)


def _nearest_enemy(ram: bytes | memoryview) -> tuple[int, int, int, int] | None:
    """Return ``(slot, dx, dy, hp)`` of the closest active enemy in slots 5..15."""
    px = int(ram[ADDR_PLAYER_X])
    py = int(ram[ADDR_PLAYER_Y])
    best: tuple[int, int, int, int] | None = None
    best_d = 9999
    for slot in range(5, 16):
        et = int(ram[ADDR_ENT_TYPE + slot])
        hp = int(ram[ADDR_ENT_HP + slot])
        if et == 0 and hp == 0:
            continue
        ex = int(ram[ADDR_ENT_X + slot])
        ey = int(ram[ADDR_ENT_Y + slot])
        if ex == 0 and ey == 0:
            continue
        dx = ex - px
        dy = ey - py
        d = abs(dx) + abs(dy)
        if d < best_d:
            best_d = d
            best = (slot, dx, dy, hp)
    return best


def reactive_policy(ram: bytes | memoryview, frame_idx: int, ctx: dict[str, Any]) -> str:
    """Mode-aware reactive policy for TMNT (NES) — Branch 0 of ``policy_beam_search``."""
    mode = ctx.get("mode", "sidescroll")
    wps: Sequence[tuple[int, int]] = ctx.get("wps", ())
    wx, wy = read_world_pos(ram)

    if mode == "overworld" or mode == "van":
        # Van entry/exit toggle if requested
        want_van = ctx.get("want_van")
        if want_van is not None and int(ram[ADDR_IN_VAN]) != int(want_van):
            return "SELECT" if (frame_idx % 8 < 2) else "-"

        _, _, (tx, ty) = polyline_metrics(wx, wy, wps)
        dx = tx - wx
        dy = ty - wy
        # Axis-aligned road movement
        move = "-"
        if abs(dx) >= abs(dy):
            if dx > 2:
                move = "R"
            elif dx < -2:
                move = "L"
        elif dy > 2:
            move = "D"
        elif dy < -2:
            move = "U"

        # Optional missile fire near barricade(s) with exact ammo floor
        fire_spec = ctx.get("fire_missile_near")
        if fire_spec is not None and int(ram[ADDR_MISSILES]) > 0:
            shots = fire_spec if isinstance(fire_spec, list) else [(fire_spec[0], fire_spec[1], int(ctx.get("min_missiles", 0)))]
            cur_m = int(ram[ADDR_MISSILES])
            for fx, fy, m_after in shots:
                if cur_m > m_after and abs(wx - fx) <= 28 and abs(wy - fy) <= 28:
                    if frame_idx % 8 in (4, 5):
                        return f"{move}+B" if move != "-" else "B"
        return move

    if mode == "ladder":
        _, _, (tx, ty) = polyline_metrics(wx, wy, wps)
        dx = tx - wx
        dy = ty - wy
        if abs(dx) > 2:
            return "R" if dx > 0 else "L"
        return "U" if dy <= 0 else "D"

    if mode == "swim":
        _, _, (tx, ty) = polyline_metrics(wx, wy, wps)
        dx = tx - wx
        dy = ty - wy
        parts: list[str] = []
        if dy < -6:
            parts.append("U")
        elif dy > 6:
            parts.append("D")
        if dx > 6:
            parts.append("R")
        elif dx < -6:
            parts.append("L")
        if frame_idx % 4 < 2:
            parts.append("A")
        return "+".join(parts) if parts else "A"

    if mode == "boss":
        slots = ctx.get("boss_slots", (5,))
        bx, by = 0, 0
        for s in slots:
            if int(ram[ADDR_ENT_HP + s]) > 0 and int(ram[ADDR_ENT_HP + s]) < 240:
                bx = int(ram[ADDR_ENT_X + s])
                by = int(ram[ADDR_ENT_Y + s])
                if bx or by:
                    break
        if bx == 0 and by == 0:
            bx = int(ram[ADDR_ENT_X + 5])
            by = int(ram[ADDR_ENT_Y + 5])
        px = int(ram[ADDR_PLAYER_X])
        py = int(ram[ADDR_PLAYER_Y])
        perch = ctx.get("perch")
        if perch is not None:
            tx, ty = perch
            if abs(wx - tx) > 10 or abs(wy - ty) > 18:
                dx = tx - wx
                dy = ty - wy
                if dy < -14:
                    if dx > 6:
                        return "R+A" if (frame_idx % 12 < 8) else "R"
                    if dx < -6:
                        return "L+A" if (frame_idx % 12 < 8) else "L"
                    return "A" if (frame_idx % 12 < 8) else "-"
                if dx > 6:
                    return "R"
                if dx < -6:
                    return "L"
            # On perch: face boss & rhythm-tap B
            want_left = bx < px
            facing_left = player_facing_left(ram)
            if bx > 0 and want_left != facing_left:
                return "L" if want_left else "R"
            return "B" if (frame_idx % 4 < 2) else "-"

        # Default Donatello Bo spacing against boss / ceiling enemies
        ideal_dist = int(ctx.get("ideal_dist", 36))
        if bx == 0 and by == 0:
            return "B" if (frame_idx % 6 < 2) else "-"
        dx = bx - px
        dy = by - py
        if dy < -28 and abs(dx) <= 44:
            return "A+B" if (frame_idx % 10 < 5) else "A"
        if abs(dx) > ideal_dist + 10:
            return "R" if dx > 0 else "L"
        if abs(dx) < max(12, ideal_dist - 14):
            return "L" if dx > 0 else "R"
        want_left = dx < 0
        if want_left != player_facing_left(ram):
            return "L" if want_left else "R"
        return "B" if (frame_idx % 4 < 2) else "-"

    # Default: side-scrolling platforming & combat
    if ctx.get("use_rope_near") is not None and int(ram[ADDR_ROPES]) > 0:
        rx, ry = ctx["use_rope_near"]
        if abs(wx - rx) <= 20 and abs(wy - ry) <= 24:
            if frame_idx % 6 < 2:
                return "SELECT"

    _, _, (tx, ty) = polyline_metrics(wx, wy, wps)
    dx = tx - wx
    dy = ty - wy

    # Attack close enemies in front of turtle (rising-edge B)
    if ctx.get("attack_enemies", True):
        ene = _nearest_enemy(ram)
        if ene is not None:
            _, edx, edy, ehp = ene
            if ehp > 0 and abs(edx) <= 40 and abs(edy) <= 24:
                if (edx >= 0 and not player_facing_left(ram)) or (edx < 0 and player_facing_left(ram)):
                    if frame_idx % 4 < 2:
                        return "B"

    # Ladder climb / drop when horizontally aligned
    if abs(dx) <= 14 and dy < -14:
        return "U"
    if abs(dx) <= 14 and dy > 18:
        return "D"

    # Horizontal traversal with jump if target is higher
    horiz = "R" if dx > 4 else ("L" if dx < -4 else "")
    if dy < -10:
        if frame_idx % 14 < 9:
            return f"{horiz}+A" if horiz else "A"
    return horiz if horiz else "-"


def eval_segment(
    ram: bytes | memoryview, frames: int, ctx: dict[str, Any]
) -> tuple[float, Any, bool, bool]:
    """Unified, picklable evaluator for ``policy_beam_search`` across all TMNT segments."""
    area = int(ram[ADDR_AREA])
    room = int(ram[ADDR_ROOM])
    m59 = int(ram[ADDR_MODE_59])
    go = int(ram[ADDR_GAMEOVER])

    # Hard death / fail checks
    if go != 0:
        return -1e9, None, False, True
    min_alive = int(ctx.get("min_alive", 1))
    if alive_turtles(ram) < min_alive:
        return -1e9, None, False, True
    min_don_hp = int(ctx.get("min_don_hp", 0))
    if min_don_hp > 0 and int(ram[ADDR_HEALTH_BASE + 3]) < min_don_hp:
        return -1e9, None, False, True

    # Fail if we accidentally left the allowed area/room (unless it's the target!)
    target_area = ctx.get("target_area")
    target_room = ctx.get("target_room")
    allowed_area = ctx.get("allowed_area")
    allowed_room = ctx.get("allowed_room")

    # Goal check!
    goal_type = ctx.get("goal_type", "pos")
    min_frames = int(ctx.get("min_frames", 0))
    done = False
    if frames < min_frames:
        done = False
    elif goal_type == "room":
        if (target_area is None or area == target_area) and room == target_room:
            wx_now, wy_now = read_world_pos(ram)
            rx = ctx.get("target_wx_range")
            ry = ctx.get("target_wy_range")
            ok_x = rx is None or (rx[0] <= wx_now <= rx[1])
            ok_y = ry is None or (ry[0] <= wy_now <= ry[1])
            if ok_x and ok_y:
                done = True
            else:
                return -1e9, None, False, True
    elif goal_type == "area":
        if area == target_area:
            done = True
    elif goal_type == "scroll_y":
        if (allowed_area is None or area == allowed_area) and (allowed_room is None or room == allowed_room):
            if read_scroll_y(ram) <= int(ctx["target_sy"]) and int(ram[ADDR_PLAYER_Y]) <= int(ctx.get("target_py", 180)):
                done = True
    elif goal_type == "scroll_y_down":
        if (allowed_area is None or area == allowed_area) and (allowed_room is None or room == allowed_room):
            if read_scroll_y(ram) >= int(ctx["target_sy"]) and int(ram[ADDR_PLAYER_Y]) >= 16:
                done = True
    elif goal_type == "pos":
        if (allowed_area is None or area == allowed_area) and (allowed_room is None or room == allowed_room):
            wx, wy = read_world_pos(ram)
            gx, gy = ctx["goal_pos"]
            tol_x = int(ctx.get("tol_x", 20))
            tol_y = int(ctx.get("tol_y", 24))
            if abs(wx - gx) <= tol_x and abs(wy - gy) <= tol_y:
                done = True
    elif goal_type == "boss_spawn":
        min_bhp = int(ctx.get("min_boss_hp", 40))
        if (allowed_area is None or area == allowed_area) and (allowed_room is None or room == allowed_room):
            if int(ram[ADDR_BOSS_HP]) >= min_bhp and int(ram[ADDR_BOSS_HP]) != 255:
                done = True
    elif goal_type == "boss_kill":
        boss_hp = int(ram[ADDR_BOSS_HP])
        cur_hp = int(ram[ADDR_HEALTH_BASE + active_turtle(ram)])
        if (allowed_area is not None and area != allowed_area) or (
            target_area is not None and area == target_area
        ):
            done = True
        elif boss_hp == 0 and m59 == 5 and cur_hp > 0:
            done = True
        elif ctx.get("boss_zero_wins", False) and boss_hp == 0 and cur_hp > 0 and frames >= 24:
            done = True
    elif goal_type == "boss_slots_zero":
        slots = ctx.get("boss_slots", (5,))
        cur_hp = int(ram[ADDR_HEALTH_BASE + active_turtle(ram)])
        if (target_area is not None and area == target_area) or (
            cur_hp > 0 and all(int(ram[ADDR_ENT_HP + s]) == 0 for s in slots)
        ):
            if frames >= 24:
                done = True
    elif goal_type == "dam_bombs":
        target_bombs = int(ctx["target_bombs"])
        if area == 2 or dam_bombs_defused(ram) >= target_bombs:
            done = True
    elif goal_type == "missiles":
        if int(ram[ADDR_MISSILES]) >= int(ctx.get("target_missiles", 10)):
            done = True
    elif goal_type == "ropes":
        if int(ram[ADDR_ROPES]) >= int(ctx.get("target_ropes", 1)):
            done = True
    elif goal_type == "in_van":
        want = int(ctx.get("target_van", 1))
        in_van_now = (m59 == 6) if (area == 2 and room == 26) else (int(ram[ADDR_IN_VAN]) != 0)
        if int(in_van_now) == want:
            done = True

    if done:
        return 100000.0 + total_hp(ram) * 20.0 - frames * 0.1, ("DONE",), True, False

    # Reject accidental room exits (e.g., walking back out of a building/manhole)
    if allowed_area is not None and area != allowed_area:
        return -1e9, None, False, True
    if allowed_room is not None and room != allowed_room:
        # Allow if it's an expected transition room
        extra_rooms = ctx.get("extra_allowed_rooms", ())
        if room not in extra_rooms:
            return -1e9, None, False, True

    wx, wy = read_world_pos(ram)
    if ctx.get("min_wx") is not None and wx < int(ctx["min_wx"]):
        return -1e9, None, False, True
    if ctx.get("max_wy") is not None and wy > int(ctx["max_wy"]):
        return -1e9, None, False, True
    if ctx.get("require_van") and area == 2 and room == 26 and m59 != 6:
        return -1e9, None, False, True
    if ctx.get("min_missiles") is not None and int(ram[ADDR_MISSILES]) < int(ctx["min_missiles"]):
        return -1e9, None, False, True
    hp_sum = total_hp(ram)
    hp_w = float(ctx.get("hp_weight", 1.5))

    if goal_type in ("boss_kill", "boss_slots_zero"):
        slots = ctx.get("boss_slots", (5,))
        rem_hp = sum(int(ram[ADDR_ENT_HP + s]) for s in slots)
        init_hp = int(ctx.get("init_boss_hp", 160))
        dmg = max(0, init_hp - rem_hp)
        perch_bonus = 0.0
        perch = ctx.get("perch")
        if perch is not None:
            perch_bonus = -0.3 * math.hypot(wx - perch[0], wy - perch[1])
        score = dmg * 120.0 + hp_sum * hp_w + perch_bonus - frames * 0.05
        bucket = (rem_hp // 8, wx // 24, wy // 24)
        return score, bucket, False, False

    wps = ctx.get("wps", ())
    prog, dist, (lx, ly) = polyline_metrics(wx, wy, wps)
    dist_w = float(ctx.get("dist_weight", 1.4))
    score = prog * 2.5 - dist * dist_w + hp_sum * hp_w - frames * 0.05

    if ctx.get("kill_enemies_weight"):
        kw = float(ctx["kill_enemies_weight"])
        e_hp = sum(int(ram[ADDR_ENT_HP + s]) for s in range(5, 16) if int(ram[ADDR_ENT_HP + s]) < 240)
        score -= e_hp * kw
    if goal_type == "scroll_y":
        score -= read_scroll_y(ram) * 3.0
    if goal_type == "scroll_y_down":
        score += read_scroll_y(ram) * 3.0
    if goal_type == "dam_bombs":
        score += dam_bombs_defused(ram) * 5000.0
    if ctx.get("bonus_missiles"):
        score += int(ram[ADDR_MISSILES]) * 6.0
    if ctx.get("bonus_ropes"):
        score += int(ram[ADDR_ROPES]) * 300.0
    if ctx.get("want_van") is not None and int(ram[ADDR_IN_VAN]) == int(ctx["want_van"]):
        score += 400.0

    # Extra reward for minimizing Euclidean distance to final waypoint when close
    if wps:
        gx, gy = wps[-1]
        d_end = math.hypot(wx - gx, wy - gy)
        score -= d_end * 0.4
        if goal_type == "room" and ctx.get("exit_door_up") and d_end <= 28 and m59 == 6:
            score += 400.0

    if ctx.get("mode") == "sidescroll" and int(ram[ADDR_ENT_TYPE]) in (8, 9, 10):
        score += 3.0
    if ctx.get("prefer_ladder") and int(ram[ADDR_ENT_TYPE]) in (7, 23):
        if abs(lx - wx) <= 20 and abs(ly - wy) > 14:
            score += 30.0

    extra_b = dam_bombs_defused(ram) if area == 1 else (int(ram[ADDR_MISSILES]) if ctx.get("bonus_missiles") else 0)
    b_step = 8 if ctx.get("mode") == "van" else 20
    bucket = (room, wx // b_step, wy // b_step, extra_b)
    return score, bucket, False, False


def dedup_key(ram: bytes | memoryview, frames: int, ctx: dict[str, Any]) -> tuple[int, ...]:
    """Compact layer-dedup state key for ``policy_beam_search``."""
    wx, wy = read_world_pos(ram)
    anim = int(ram[ADDR_ENT_TYPE]) if ctx.get("mode") in ("sidescroll", "ladder") else 0
    return (
        int(ram[ADDR_AREA]),
        int(ram[ADDR_ROOM]),
        wx // 4,
        wy // 4,
        read_scroll_y(ram) // 8,
        anim,
        int(ram[ADDR_ACTIVE_TURTLE]),
        int(ram[ADDR_HEALTH_BASE + active_turtle(ram)]) // 4,
        int(ram[ADDR_BOSS_HP]) // 4,
        int(ram[ADDR_DAM_BOMBS]),
        int(ram[ADDR_IN_VAN]),
        int(ram[ADDR_MISSILES]),
        int(ram[ADDR_ROPES]),
    )
