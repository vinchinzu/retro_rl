"""Parallel beam-search solver for Kirby's Adventure (NES).

Uses ``retro_harness.search.beam_search`` with ``NesFastFactory`` (the
fceumm search core) to synthesize pure 9-button NES controller tapes from cold power-on
(0 state loads, 0 RAM writes during final replay).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

os.environ.setdefault("PYGLET_HEADLESS", "1")

import numpy as np
import stable_retro as retro

from kirby_adventure.paths import GAME, GAME_DIR
from kirby_adventure.ram import (
    ADDR_ABILITY,
    ADDR_BOSS_BAR_MAX,
    ADDR_BOSS_HP,
    ADDR_BOSS_MAX_HP,
    ADDR_DOOR_A,
    ADDR_DOOR_B,
    ADDR_DOOR_FADE,
    ADDR_ENTITY_HP_BASE,
    ADDR_GAME_SUBMODE,
    ADDR_HP,
    ADDR_KIRBY_ACTION,
    ADDR_KIRBY_X_HI,
    ADDR_KIRBY_X_LO,
    ADDR_KIRBY_Y_HI,
    ADDR_KIRBY_Y_LO,
    ADDR_LIVES,
    ADDR_MOUTH_FULL,
    ADDR_ROOM_ID,
    ADDR_ROOM_ID_HI,
    ADDR_SCORE_LO,
    ADDR_SCROLL_X_HI,
    ADDR_SCROLL_X_LO,
    ADDR_SCROLL_Y_HI,
    ADDR_SCROLL_Y_LO,
    ADDR_TRANSITION_TIMER,
    ADDR_WARP_STAR,
    hp_bars,
    kirby_x,
    kirby_y,
    scroll_x,
    scroll_y,
    world_x,
)
from retro_harness.env import add_custom_integrations, make_env
from retro_harness.fastcore.nes import make_nes_env
from retro_harness.search import (
    NesFastFactory,
    SearchResult,
    beam_search,
    chord,
)

# General platforming/flying chord palette for Kirby's Adventure (NES)
# Notes:
# - Pressing U inflates Kirby & flaps upward; B exhales puff (so Kirby can land & enter doors!)
# - Holding B inhales enemies or fires copy ability; D swallows or crouches; D+A slides.
TRAV_CHORDS: tuple[str, ...] = (
    "R",
    "R+A",
    "R+U/R+U/R/R",
    "R+D",
    "R+B",
    "L",
    "L+A",
    "L+U/L+U/L/L",
    "L+D",
    "L+B",
    "U",
    "U+A",
    "B",
    "D",
    "D+A",
    "-",
)

# Super-fast 6-chord right traversal palette (~2.5x faster than full palette)
FAST_RIGHT_CHORDS: tuple[str, ...] = (
    "R",
    "R+A",
    "R+U/R+U/R/R",
    "U/U/-/-",
    "B",
    "U",
)

# Compact fast right-biased traversal chords (great for standard & underwater side-scrolling rooms)
RIGHT_CHORDS: tuple[str, ...] = (
    "R",
    "R+A",
    "R+U/R+U/R/R",
    "R+D",
    "U/U/-/-",
    "R+B",
    "L",
    "B",
    "U",
)

# Bomb-block / secret-sweep chords (includes turn+flap+puff combos for Bomb Blocks!)
BOMB_SWEEP_CHORDS: tuple[str, ...] = (
    "U",
    "U+A",
    "R",
    "L",
    "L+A",
    "B",
    "L+B",
    "R+B",
    "R+U/R+U/R/R",
    "L+U/L+U/L/L",
    "L+U/L+U/L+U/B/B/-/-/-",
    "R+U/R+U/R+U/B/B/-/-/-",
    "D+A",
    "R+D",
    "L+D",
    "D",
)
# Door-hunting / local navigation chords (precise alignment + exhale + press U)
DOOR_CHORDS: tuple[str, ...] = (
    "U",
    "U/U/-/-",
    "R",
    "L",
    "B",
    "R+U/R+U/R/R",
    "L+U/L+U/L/L",
    "R+A",
    "L+A",
    "D",
    "-",
)

# Boss-fight chords (dodge, fly, inhale stars/projectiles, jump+spit/attack, slide, swallow)
BOSS_CHORDS: tuple[str, ...] = (
    "B",
    "-/-/B/B/-/-/-/-/-/-/-/-",
    "A/A/A/A/A/A/B/B/-/-/-/-",
    "R+B",
    "L+B",
    "R",
    "L",
    "R+U/R+U/R/R",
    "L+U/L+U/L/L",
    "U/U/-/-",
    "A",
    "R+A",
    "L+A",
    "D+A",
    "D",
    "-",
)

# Nightmare Orb shmup chords (8-way Star Rod rapid fire + clean dodging)
NIGHTMARE_ORB_CHORDS: tuple[str, ...] = (
    "B/B/-/-",
    "U+B/U+B/U/U",
    "D+B/D+B/D/D",
    "L+B/L+B/L/L",
    "R+B/R+B/R/R",
    "U+L+B/U+L+B/U+L/U+L",
    "D+L+B/D+L+B/D+L/D+L",
    "U+R+B/U+R+B/U+R/U+R",
    "D+R+B/D+R+B/D+R/D+R",
    "U",
    "D",
    "L",
    "R",
    "-",
)

# Nightmare Wizard Moon-duel chords (8f chunk: high jumps, float, clean exhale->Star Rod fire!)
NIGHTMARE_WIZARD_CHORDS: tuple[str, ...] = (
    "B/B/-/-/-/-/-/-",
    "R+B/R+B/R/R/R/R/R/R",
    "L+B/L+B/L/L/L/L/L/L",
    "A/A/A/A/A/A/A/A",
    "R+A/R+A/R+A/R+A/R+A/R+A/R+A/R+A",
    "L+A/L+A/L+A/L+A/L+A/L+A/L+A/L+A",
    "U/U/-/-/U/U/-/-",
    "R+U/R+U/R/R/R+U/R+U/R/R",
    "L+U/L+U/L/L/L+U/L+U/L/L",
    "R",
    "L",
    "-",
)


def make_kirby_factory() -> NesFastFactory:
    """Create a picklable NesFastFactory for KirbysAdventure-Nes."""
    return NesFastFactory(GAME, game_dir=GAME_DIR)


def make_kirby_fast_env(*, render: bool = False, audio: bool = False) -> Any:
    """Create a fast fceumm_fast LibretroEnv for KirbysAdventure-Nes (matches stable-retro)."""
    rom_path = Path(GAME_DIR) / "custom_integrations" / GAME / "rom.nes"
    return make_nes_env(rom_path, render=render, audio=audio)


def make_kirby_env(*, state: Any = None) -> Any:
    """Create a single KirbysAdventure-Nes stable-retro environment."""
    add_custom_integrations(GAME_DIR)
    st = retro.State.NONE if state is None else state
    return make_env(game=GAME, state=st, game_dir=GAME_DIR, render_mode=None)


def build_boot_tape() -> tuple[np.ndarray, bytes, dict[str, int]]:
    """Run cold power-on -> File 1 -> Vegetable Valley hub controllable.

    100% pure 9-button NES controller input from ``retro.State.NONE``.
    """
    env = make_kirby_env(state=None)
    try:
        env.reset()
        rows: list[np.ndarray] = []

        def push(btn: str, count: int) -> None:
            act = chord(btn, system="nes")
            for _ in range(count):
                env.step(act)
                rows.append(act)

        # Boot -> skip intro -> title -> File 1 -> skip Level 1 title card -> hub landing
        push("-", 100)
        push("START", 4)
        push("-", 60)
        push("START", 4)
        push("-", 60)
        push("A", 4)
        push("-", 60)
        push("A", 4)
        push("-", 120)
        push("A", 4)
        push("-", 180)
        push("START", 4)
        push("-", 220)

        ram = env.get_ram()
        state_bytes = env.em.get_state()
        info = {
            "frames": len(rows),
            "room_id": int(ram[ADDR_ROOM_ID]) | (int(ram[ADDR_ROOM_ID_HI]) << 8),
            "submode": int(ram[ADDR_GAME_SUBMODE]),
            "lives": int(ram[ADDR_LIVES]),
            "hp": int(ram[ADDR_HP]),
            "wx": kirby_x(ram),
            "wy": kirby_y(ram),
        }
        if info["lives"] != 4 or info["room_id"] != 0:
            raise RuntimeError(f"Unexpected boot state: {info}")
        return np.stack(rows).astype(np.int8), state_bytes, info
    finally:
        env.close()


def wait_transition_idle(
    env: Any,
    cur_state: bytes,
    max_frames: int = 180,
) -> tuple[np.ndarray, bytes]:
    """Advance idle frames until room/stage transition and landing animation finish."""
    env.em.set_state(cur_state)
    idle = chord("-", system="nes")
    rows: list[np.ndarray] = []
    for i in range(max_frames):
        env.em.set_button_mask(idle)
        env.em.step()
        rows.append(idle)
        if i >= 120:
            env.data.update_ram()
            ram = env.get_ram()
            act = int(ram[ADDR_KIRBY_ACTION])
            if act == 0 and i >= 135:
                break
    return np.stack(rows).astype(np.int8), env.em.get_state()


def eval_traverse_room(
    ram: bytes, frame: int, ctx: dict[str, Any]
) -> tuple[float, Any, bool, bool]:
    """Eval function to traverse a Kirby's Adventure room and enter its exit door."""
    start_room: int = ctx["start_room"]
    forbidden_rooms: tuple[int, ...] = ctx.get("forbidden_rooms", ())
    visited_zones: tuple[tuple[int, int, int], ...] = ctx.get("visited_zones", ())
    target_rooms: tuple[int, ...] = ctx.get("target_rooms", ())
    start_lives: int = ctx["start_lives"]
    min_hp_raw: int = ctx.get("min_hp_raw", 7)
    direction: str = ctx.get("direction", "right")  # right, left, up, down, pos
    target_x: int | None = ctx.get("target_x")
    target_y: int | None = ctx.get("target_y")
    goal_wx: int | None = ctx.get("goal_wx")
    stop_on_room_change: bool = ctx.get("stop_on_room_change", True)
    prefer_high: float = ctx.get("prefer_high", 0.15)

    room = ram[ADDR_ROOM_ID] | (ram[ADDR_ROOM_ID_HI] << 8)
    submode = ram[ADDR_GAME_SUBMODE]
    lives = ram[ADDR_LIVES]
    hp = ram[ADDR_HP]
    wx = ram[ADDR_KIRBY_X_LO] | (ram[ADDR_KIRBY_X_HI] << 8)
    wy = ram[ADDR_KIRBY_Y_LO] | (ram[ADDR_KIRBY_Y_HI] << 8)
    scr_y = ram[ADDR_SCROLL_Y_LO] | (ram[ADDR_SCROLL_Y_HI] << 8)
    py = max(0, min(240, wy - (scr_y if wy >= scr_y else 0)))
    action = ram[ADDR_KIRBY_ACTION]

    # Death / life loss check
    if lives < start_lives or lives > 99 or hp == 0 or hp >= 0xF0:
        return -1e9, None, False, True
    if hp < min_hp_raw:
        return -1e9, None, False, True

    forbidden_spots: tuple[tuple[int, int], ...] = ctx.get("forbidden_door_spots", ())
    near_bad_door = any(abs(wx - sx) + abs(wy - sy) < 44 for sx, sy in forbidden_spots)

    # Room exit detection!
    if room != start_room:
        if room >= 0xFF00 or room in forbidden_rooms or near_bad_door:
            return -1e9, None, False, True
        if visited_zones and (room, wx // 48, wy // 48) in visited_zones:
            return -1e9, None, False, True
        if stop_on_room_change:
            if target_rooms and room not in target_rooms:
                if ctx.get("strict_target_rooms", False):
                    return -1e9, None, False, True
            return 500000.0 + hp * 50.0 - frame * 0.1, None, True, False
        return -1e9, None, False, True

    # Goal-door / bonus-game detection (submode changes away from normal gameplay!)
    start_submode = ctx.get("start_submode", submode)
    if ctx.get("stop_on_submode_change", False) and submode != start_submode:
        return 600000.0 + hp * 50.0 - frame * 0.1, None, True, False

    # Instant Star Rod piece grab detection after World Bosses: ADDR_WARP_STAR == 1!
    if ctx.get("stop_on_star_rod", False) and ram[ADDR_WARP_STAR] == 1:
        return 550000.0 + hp * 50.0 - frame * 0.1, None, True, False

    # Instant Bomb Block break detection (tilemap SRAM $6800-$7FFF flips bit 3: 0xEA -> 0xE2)
    bomb_addrs: tuple[int, ...] = ctx.get("bomb_addrs", ())
    if bomb_addrs and ctx.get("stop_on_bomb_break", False) and room == start_room:
        bomb_vals: tuple[int, ...] = ctx["bomb_vals"]
        for idx_b in range(len(bomb_addrs)):
            if ram[bomb_addrs[idx_b]] != bomb_vals[idx_b]:
                return 420000.0 + hp * 50.0 - frame * 0.1, None, True, False

    # Instant Warp Star ride detection: ram[ADDR_WARP_STAR] flips to 4 on frame 0
    # of touching a Warp Star (117f ride animation before ADDR_ROOM_ID switches).
    if ctx.get("allow_warp_star", True) and ram[ADDR_WARP_STAR] == 4:
        if ctx.get("stop_on_warp_star", True):
            return 450000.0 + hp * 50.0 - frame * 0.1, None, True, False
        return 90000.0 + hp * 30.0 - frame * 0.1, ("warp", ram[ADDR_TRANSITION_TIMER] // 16), False, False

    # Optional mid-boss encounter trigger (hand off cleanly to eval_boss!)
    if (
        ctx.get("stop_on_boss", False)
        and ram[ADDR_BOSS_BAR_MAX] != 0xFF
        and ram[ADDR_BOSS_HP] > 0
    ):
        return 350000.0 + hp * 50.0 - frame * 0.1, None, True, False

    # Door-entry shaping: ADDR_DOOR_FADE (0x0604) becomes 0x03 during the 33f fade
    # before ADDR_ROOM_ID switches, BUT some rooms (e.g. 3-2 Room 0xD0) also set
    # 0x0604 == 0x03 during normal gameplay. Therefore never return dead=True or
    # done=True on 0x0604 alone; instead give a mild score bonus and let the exact
    # `room != start_room` check (33f later) confirm entry and reject forbidden_rooms!
    start_door = ctx.get("start_door")
    door_fade = ram[ADDR_DOOR_FADE]
    cur_door = (ram[ADDR_DOOR_A], ram[ADDR_DOOR_B])
    forbidden_doors: tuple[tuple[int, int], ...] = ctx.get("forbidden_doors", ())
    spawn_pos = ctx.get("spawn_pos")
    near_spawn = (
        spawn_pos is not None
        and abs(wx - spawn_pos[0]) + abs(wy - spawn_pos[1]) < 36
    )
    forbidden_spots: tuple[tuple[int, int], ...] = ctx.get("forbidden_door_spots", ())
    near_bad_door = any(abs(wx - sx) + abs(wy - sy) < 44 for sx, sy in forbidden_spots)
    door_bonus = 0.0
    if door_fade == 0x03 and not near_spawn and not near_bad_door and cur_door not in forbidden_doors:
        door_bonus = 450.0
    if start_door is not None and cur_door != start_door and (door_fade == 0x03 or start_room <= 7):
        if cur_door in forbidden_doors or near_spawn or near_bad_door:
            return -1e9, None, False, True
        return 80000.0 + hp * 30.0 - frame * 0.1, ("door", cur_door), False, False

    # Optional intermediate waypoint goal
    if goal_wx is not None:
        if direction == "right" and wx >= goal_wx:
            return 100000.0 + wx + hp * 20.0 - frame * 0.1, None, True, False
        if direction == "left" and wx <= goal_wx:
            return 100000.0 - wx + hp * 20.0 - frame * 0.1, None, True, False
    goal_wy_lt: int | None = ctx.get("goal_wy_lt")
    if goal_wy_lt is not None and wy <= goal_wy_lt:
        return 100000.0 + (4096 - wy) + hp * 20.0 - frame * 0.1, None, True, False
    goal_wy_gt: int | None = ctx.get("goal_wy_gt")
    if goal_wy_gt is not None and wy >= goal_wy_gt:
        return 100000.0 + wy + hp * 20.0 - frame * 0.1, None, True, False

    # Directional progress shaping
    if direction == "right":
        prog = wx * 4.0 + (180 - py) * prefer_high
        if target_x is not None and abs(wx - target_x) < 48:
            prog += (48 - abs(wx - target_x)) * 12.0
            if action == 0:
                prog += 150.0
        bucket = (wx // 24, wy // 24, 1 if action == 4 else 0)
    elif direction == "left":
        prog = (4096 - wx) * 4.0 + (180 - py) * prefer_high
        bucket = (wx // 24, wy // 24, 1 if action == 4 else 0)
    elif direction == "up":
        prog = (4096 - wy) * 4.0
        bucket = (wx // 24, wy // 16, 1 if action == 4 else 0)
    elif direction == "down":
        if ctx.get("no_float_bonus", False):
            prog = wy * 4.0
        else:
            # Strongly prefer floating/controlled descent (action==4) over free-fall (action==5)
            # so Kirby never plunges uncontrollably onto floor spikes or bottomless pits!
            fall_pen = 600.0 if action == 5 else 0.0
            float_bonus = 240.0 if action == 4 else 0.0
            prog = wy * 4.0 - fall_pen + float_bonus
        bucket = (wx // 24, wy // 16, 1 if action == 4 else 0)
    elif direction == "pos" and target_x is not None:
        dx = abs(wx - target_x)
        dy = abs(wy - target_y) if target_y is not None else 0
        if ctx.get("stop_on_pos", False) and dx <= 12 and dy <= 12:
            return 120000.0 + hp * 20.0 - frame * 0.1, None, True, False
        prog = 20000.0 - dx * 12.0 - dy * 8.0 + (120.0 if (dx < 20 and action == 0) else 0.0)
        bucket = (wx // 12, wy // 20, 1 if action == 4 else 0)
    elif direction == "door_sweep" and target_x is not None:
        # Explore ALL heights and X positions in [lo_x .. hi_x] via spatial buckets so
        # Kirby exhales, lands on every ledge/floor, touches Warp Stars, and presses UP!
        sweep_w: int = ctx.get("sweep_w", 200)
        sweep_dir: int = ctx.get("sweep_sign", -1)
        lo_x = target_x - sweep_w if sweep_dir < 0 else target_x - 32
        hi_x = target_x + 32 if sweep_dir < 0 else target_x + sweep_w
        in_band = lo_x <= wx <= hi_x
        dist = 0 if in_band else min(abs(wx - lo_x), abs(wx - hi_x))
        # Mildly favor deflated/grounded states for doors, but NOT when hunting Bomb Blocks
        # (so flying states at mid-air Bomb Blocks are never evicted by grounded floor cells!)
        if ctx.get("stop_on_bomb_break", False):
            deflated_bonus = 0.0
        else:
            deflated_bonus = 35.0 if action == 0 else (20.0 if action not in (3, 4) else 0.0)
        # Gentle gradient across the sweep band so beam covers the full screen width
        sweep_prog = (
            max(0, hi_x - wx) * 2.5 if sweep_dir < 0 else max(0, wx - lo_x) * 2.5
        )
        prog = 15000.0 - dist * 12.0 + sweep_prog + deflated_bonus + door_bonus
        bucket = (wx // 12, wy // 14, 1 if action in (3, 4) else 0)
        hp_pen = (47 - hp) * 15.0
        return prog - hp_pen, bucket, False, False
    elif direction == "door_sweep_y" and target_y is not None:
        sweep_h: int = ctx.get("sweep_h", 80)
        in_band = (target_y - sweep_h) <= wy <= (target_y + sweep_h)
        dist = 0 if in_band else min(abs(wy - (target_y - sweep_h)), abs(wy - (target_y + sweep_h)))
        if ctx.get("stop_on_bomb_break", False):
            deflated_bonus = 0.0
        else:
            deflated_bonus = 35.0 if action == 0 else (20.0 if action not in (3, 4) else 0.0)
        start_x: int | None = ctx.get("target_x")
        if ctx.get("stop_on_bomb_break", False):
            # When hunting Bomb Blocks above/below (e.g. 4-6 0x10B), favor climbing upward
            # into upper basins without fleeing away from start_x!
            spread_bonus = max(0, target_y - wy) * 2.5
        else:
            spread_bonus = abs(wx - start_x) * 3.0 if start_x is not None else 0.0
        prog = 15000.0 - dist * 12.0 + spread_bonus + deflated_bonus + door_bonus
        bucket = (wx // 16, wy // 16, 1 if action in (3, 4) else 0)
        hp_pen = (47 - hp) * 15.0
        return prog - hp_pen, bucket, False, False
    else:
        prog = wx * 3.0
        bucket = (wx // 20, wy // 24, 1 if action == 4 else 0)

    hp_pen = (47 - hp) * 45.0
    tile_sum0: int | None = ctx.get("tile_sum0")
    if tile_sum0 is not None:
        tile_delta = abs(int(np.frombuffer(ram, dtype=np.uint8, offset=0x1000).sum()) - tile_sum0)
        prog += min(900.0, tile_delta * 12.0)
        bucket = (*bucket, min(5, tile_delta // 8))
    score = prog + door_bonus - hp_pen - frame * 0.08
    return score, bucket, False, False


def eval_boss(
    ram: bytes, frame: int, ctx: dict[str, Any]
) -> tuple[float, Any, bool, bool]:
    """Eval function for mid-bosses and world bosses (including Dedede & Nightmare).

    Tracks ``ADDR_BOSS_HP`` (0x059A) decreasing toward 0 / 0xFF (defeated),
    rewards inhaling stars/projectiles (``ADDR_MOUTH_FULL != 0xFF``),
    and preserves Kirby's HP & lives.
    """
    start_room: int = ctx["start_room"]
    start_lives: int = ctx["start_lives"]
    start_boss_hp: int = ctx["start_boss_hp"]
    min_hp_raw: int = ctx.get("min_hp_raw", 7)
    is_midboss: bool = ctx.get("is_midboss", False)
    want_ability: bool = ctx.get("want_ability", False)

    room = ram[ADDR_ROOM_ID] | (ram[ADDR_ROOM_ID_HI] << 8)
    lives = ram[ADDR_LIVES]
    hp = ram[ADDR_HP]
    boss_hp_addr: int = ctx.get("boss_hp_addr", ADDR_BOSS_HP)
    boss_hp = ram[boss_hp_addr]
    wx = ram[ADDR_KIRBY_X_LO] | (ram[ADDR_KIRBY_X_HI] << 8)
    wy = ram[ADDR_KIRBY_Y_LO] | (ram[ADDR_KIRBY_Y_HI] << 8)
    scr_x = ram[ADDR_SCROLL_X_LO] | (ram[ADDR_SCROLL_X_HI] << 8)
    scr_y = ram[ADDR_SCROLL_Y_LO] | (ram[ADDR_SCROLL_Y_HI] << 8)
    px = max(0, min(255, wx - (scr_x if wx >= scr_x else 0)))
    if room == 0x10:
        # Nightmare Wizard Moon arena: floor is wy=361 while scr_y is a parallax sentinel (0xC8EE)
        py = max(0, min(240, wy - 208))
    else:
        py = max(0, min(240, wy - (scr_y if wy >= scr_y else 0)))
    action = ram[ADDR_KIRBY_ACTION]
    mouth = ram[ADDR_MOUTH_FULL]
    ability = ram[ADDR_ABILITY]
    warp_mode = ram[ADDR_WARP_STAR]

    # Death / life loss check
    if lives < start_lives or lives > 99 or hp == 0 or hp >= 0xF0:
        return -1e9, None, False, True
    if hp < min_hp_raw:
        return -1e9, None, False, True

    # Optional stunned-midboss ability grab mode (inhale & swallow defeated mid-boss!)
    if ctx.get("stop_on_ability", False):
        if ability != 0xFF:
            return 550000.0 + hp * 80.0 - frame * 0.2, None, True, False
        mouth_b = 600.0 if mouth > 0 else 0.0
        center_b = max(0.0, 128.0 - abs(wx - 128)) * 1.5
        return mouth_b + center_b + hp * 20.0 - frame * 0.1, (1 if mouth > 0 else 0, wx // 20, wy // 24), False, False

    # Victory detection!
    if room != start_room and not ctx.get("ignore_room_change", False):
        return 600000.0 + hp * 50.0 - frame * 0.1, None, True, False
    if boss_hp == 0 or boss_hp == 0xFF:
        return 500000.0 + hp * 80.0 - frame * 0.2, None, True, False

    dmg = max(0, start_boss_hp - boss_hp)
    if ctx.get("stop_on_any_dmg", False) and dmg > 0:
        return 400000.0 + dmg * 10000.0 + hp * 80.0 - frame * 0.2, None, True, False

    mouth_bonus = 400.0 if mouth > 0 else 0.0
    ability_bonus = 480.0 if ability != 0xFF else 0.0
    hp_weight: float = ctx.get("hp_weight", 40.0)
    hp_score = hp * hp_weight
    target_y: int | None = ctx.get("target_y")
    y_bonus = max(0.0, 200.0 - abs(py - target_y)) * 1.8 if target_y is not None else 0.0
    chase_w: float = ctx.get("chase_weight", 0.45 if ctx.get("chase_right", False) else 0.0)
    chase_bonus = wx * chase_w if chase_w > 0.0 else 0.0
    atk_bonus = 0.0
    if room == 0x10:
        # Nightmare Wizard (entity slot 9) position in Moon arena
        bx = ram[ADDR_KIRBY_X_LO + 9] | (ram[ADDR_KIRBY_X_HI + 9] << 8)
        by = ram[ADDR_KIRBY_Y_LO + 9] | (ram[ADDR_KIRBY_Y_HI + 9] << 8)
        # Prefer mid-range horizontal firing line (32..96px from boss) & aligning with boss belly (by + 40)
        dx = abs(wx - bx)
        dy_boss = abs(wy - (by + 40))
        range_bonus = max(0.0, 120.0 - abs(dx - 64)) * 1.4
        align_bonus = max(0.0, 140.0 - dy_boss) * 1.6
        # Reward firing Star Rod (action==12) and non-floating readiness (action!=4)
        atk_bonus = range_bonus + align_bonus + (160.0 if action == 12 else (40.0 if action != 4 else 0.0))
    score = dmg * 10000.0 + hp_score + mouth_bonus + ability_bonus + y_bonus + chase_bonus + atk_bonus - frame * 0.05
    if mouth > 0:
        # Coarse spatial buckets while mouth-full so Kirby can jump/aim onto upper platforms!
        bucket = (boss_hp, "full", wx // 24, wy // 24)
    elif room == 0x10:
        # Separate floating (1), non-floating (0), and Star Rod firing (2) so floaters never evict shooters!
        act_cls = 2 if action == 12 else (1 if action == 4 else 0)
        bucket = (boss_hp, "wiz", wx // 24, wy // 20, act_cls)
    else:
        # World-coord buckets never clamp past x=255 (critical for scrolling Heavy Mole!)
        bucket = (boss_hp, "empty", 1 if ability != 0xFF else 0, wx // 24, wy // 20)
    return score, bucket, False, False


def _mask_to_nes_row(mask: int) -> np.ndarray:
    return np.array([(mask >> b) & 1 for b in range(9)], dtype=np.int8)


def solve_nightmare_wizard(
    env: Any,
    start_state: bytes,
    *,
    intro_wait: int = 320,
    max_hits: int = 15,
) -> tuple[bool, np.ndarray, bytes]:
    """Defeat Nightmare Wizard (Room 0x10) hit-by-hit via compact reactive float-sweep.

    Uses Nightmare Wizard's entity slot 9 coordinates (``0x008C``/``0x00C2``) and
    floats above his cloak, exhales, and fires Star Rod stars while descending,
    selecting the highest-HP / fastest hit variant at each 10-HP damage step.
    Returns ``(ok, actions_Nx9, final_state)`` with 0 RAM writes.
    """
    env.em.set_state(start_state)
    all_masks: list[int] = []
    if intro_wait > 0:
        env.em.run_masks(np.zeros(intro_wait, dtype=np.uint16), intro_wait)
        all_masks.extend([0] * intro_wait)
    cur_state = env.em.get_state()

    btn_masks = {
        k: int(((chord(k, system="nes") != 0) << np.arange(9)).sum())
        for k in (
            "-",
            "L",
            "R",
            "U",
            "A",
            "B",
            "L+B",
            "R+B",
            "L+A",
            "R+A",
            "L+U",
            "R+U",
        )
    }

    def rollout_hit(
        state: bytes,
        target_bhp: int,
        start_lives: int,
        float_top: int,
        climb_floor: int,
        min_dx: int,
        max_dx: int,
        dodge_dy: int,
        sp: int,
        init_climb: bool,
        init_wait: int,
        max_f: int = 1100,
    ) -> tuple[int, int, int, list[int], bytes] | None:
        env.em.set_state(state)
        masks: list[int] = []
        climbing = init_climb
        for f in range(max_f):
            rm = env.get_ram()
            hp = int(rm[ADDR_HP])
            lives = int(rm[ADDR_LIVES])
            bhp = int(rm[ADDR_BOSS_HP])
            cur_room = int(rm[ADDR_ROOM_ID]) | (int(rm[ADDR_ROOM_ID_HI]) << 8)
            if hp == 0 or hp >= 0xF0 or lives < start_lives:
                return None
            if bhp == 0 or bhp == 0xFF or cur_room != 0x10:
                return (0, hp, len(masks), masks, env.em.get_state())
            if bhp < target_bhp:
                return (bhp, hp, len(masks), masks, env.em.get_state())

            wx, wy = kirby_x(rm), kirby_y(rm)
            act = int(rm[ADDR_KIRBY_ACTION])
            bx = int(rm[ADDR_KIRBY_X_LO + 9]) | (int(rm[ADDR_KIRBY_X_HI + 9]) << 8)
            by = int(rm[ADDR_KIRBY_Y_LO + 9]) | (int(rm[ADDR_KIRBY_Y_HI + 9]) << 8)
            dx = bx - wx
            adx = abs(dx)
            face = "R" if dx >= 0 else "L"
            away = "L" if dx >= 0 else "R"

            if f < init_wait:
                if adx < min_dx and abs(wy - by) < dodge_dy:
                    mk = btn_masks[f"{away}+U"] if (wy > 315 and f % 4 < 2) else btn_masks[away]
                else:
                    mk = btn_masks[away] if adx < min_dx else btn_masks["-"]
            else:
                if wy >= climb_floor and act not in (10, 13):
                    climbing = True
                if wy <= min(335, by + float_top):
                    climbing = False
                if adx < min_dx and abs(wy - by) < dodge_dy:
                    if wy > 310:
                        mk = btn_masks[f"{away}+U"] if (f % 4 < 2) else btn_masks[away]
                    else:
                        mk = btn_masks[away]
                elif climbing:
                    hdir = away if adx < min_dx else (face if adx > max_dx else "")
                    btn = f"{hdir}+U" if hdir else "U"
                    mk = btn_masks[btn] if (f % 4 < 2) else (btn_masks[hdir] if hdir else btn_masks["-"])
                elif act in (10, 13):
                    mk = btn_masks["B"] if (f % 4 < 2) else btn_masks[face]
                else:
                    if f % sp < 2:
                        mk = btn_masks[f"{face}+B"]
                    elif adx > max_dx:
                        mk = btn_masks[face]
                    elif adx < min_dx:
                        mk = btn_masks[away]
                    else:
                        mk = btn_masks[face] if (f % sp == 2) else btn_masks["-"]
            env.em.step_mask(mk)
            masks.append(mk)
        return None

    for hit in range(max_hits):
        env.em.set_state(cur_state)
        rm = env.get_ram()
        cur_bhp = int(rm[ADDR_BOSS_HP])
        cur_hp = int(rm[ADDR_HP])
        cur_lives = int(rm[ADDR_LIVES])
        cur_room = int(rm[ADDR_ROOM_ID]) | (int(rm[ADDR_ROOM_ID_HI]) << 8)
        if cur_bhp == 0 or cur_bhp == 0xFF or cur_room != 0x10:
            arr = np.stack([_mask_to_nes_row(m) for m in all_masks]).astype(np.int8)
            return True, arr, cur_state

        best: tuple[tuple[int, int, int], tuple[int, int, int, list[int], bytes]] | None = None
        for init_wait in (0, 20, 50, 90):
            for ft in (10, 30, 55, 80):
                for min_dx in (45, 75):
                    for max_dx in (120, 180):
                        for init_climb in (True, False):
                            r = rollout_hit(
                                cur_state,
                                cur_bhp,
                                cur_lives,
                                ft,
                                356,
                                min_dx,
                                max_dx,
                                85,
                                6,
                                init_climb,
                                init_wait,
                            )
                            if r is None:
                                continue
                            nbhp, nhp, nlen, _nmasks, _nst = r
                            key = (nhp, cur_bhp - nbhp, -nlen)
                            if best is None or key > best[0]:
                                best = (key, r)
                            if nhp == cur_hp and (cur_bhp - nbhp) >= 10 and nlen < 300:
                                break
                        if best and best[1][1] == cur_hp and (cur_bhp - best[1][0]) >= 10 and best[1][2] < 300:
                            break
                    if best and best[1][1] == cur_hp and (cur_bhp - best[1][0]) >= 10 and best[1][2] < 300:
                        break
                if best and best[1][1] == cur_hp and (cur_bhp - best[1][0]) >= 10 and best[1][2] < 300:
                    break
            if best and best[1][1] == cur_hp and (cur_bhp - best[1][0]) >= 10 and best[1][2] < 300:
                break

        if best is None:
            print(f"  [w7_Nightmare_Wizard] reactive sweep stalled at hit={hit} bhp={cur_bhp}", flush=True)
            arr = (
                np.stack([_mask_to_nes_row(m) for m in all_masks]).astype(np.int8)
                if all_masks
                else np.zeros((0, 9), dtype=np.int8)
            )
            return False, arr, cur_state

        nbhp, nhp, nlen, nmasks, nst = best[1]
        all_masks.extend(nmasks)
        cur_state = nst
        print(
            f"  [w7_Nightmare_Wizard] hit={hit} bhp={cur_bhp}->{nbhp} "
            f"hp={cur_hp}->{nhp} +{nlen}f total={len(all_masks)}f",
            flush=True,
        )

    env.em.set_state(cur_state)
    rm_end = env.get_ram()
    ok = int(rm_end[ADDR_BOSS_HP]) in (0, 0xFF)
    arr = np.stack([_mask_to_nes_row(m) for m in all_masks]).astype(np.int8)
    return ok, arr, cur_state
