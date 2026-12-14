"""Parallel beam-search solver for DuckTales (NES).

Uses ``retro_harness.search.beam_search`` with ``RetroGameFactory`` (capped at
``jobs=4``) to synthesize pure 9-button NES controller tapes from cold power-on
(0 state loads, 0 RAM writes during final replay).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

os.environ.setdefault("PYGLET_HEADLESS", "1")

import numpy as np
import stable_retro as retro

from ducktales.paths import GAME, GAME_DIR
from retro_harness.env import add_custom_integrations, make_env
from retro_harness.search import (
    RetroGameFactory,
    SearchResult,
    beam_search,
    chord,
)

# Verified DuckTales (NES) RAM addresses
ADDR_SCROLL_X = 0x0025  # Horizontal camera scroll pixel
ADDR_MAP_H = 0x002A  # Stage grid height (rows: 6..8)
ADDR_MAP_W = 0x002B  # Stage grid width (columns: 8)
ADDR_SCROLL_COL = 0x002C  # Camera screen column index
ADDR_ROOM_ID = 0x002D  # Grid room index = row * 8 + col
ADDR_DAMAGE = 0x005F  # Damage taken (0 = full HP; 6 = dead on 3-orb Easy)
ADDR_INVULN = 0x007D  # Post-hit invulnerability countdown timer
ADDR_DEATH_TIMER = 0x007E  # Non-zero immediately on pit death or 0-HP death
ADDR_TREASURES = 0x00A0  # 5-bit mask: 0x01=Amz 0x02=Trn 0x04=Min 0x08=Him 0x10=Moon
ADDR_MINES_KEY = 0x00A3  # 0x02 once African Mines Key is collected
ADDR_BOSS_HP = 0x00B1  # Active boss hit points (starts at 5, 0 = defeated)
ADDR_STAGE_ALT = 0x00C5  # Current stage copy (0..4)
ADDR_ROOM_ROW = 0x00F1  # Current stage grid row (0..height-1)
ADDR_STAGE = 0x00F6  # Land Select cursor & active stage ID (0..4)
ADDR_DIFFICULTY = 0x00F9  # 0=EASY, 1=NORMAL, 2=DIFFICULT
ADDR_LIVES = 0x0361  # Reserve lives (starts at 2 -> HUD "P. 2")

# Object table (16 slots: 0 = Scrooge, 1..15 = enemies/items/bosses)
ADDR_OBJ_FLAGS = 0x0600  # 0x00 = inactive/dead
ADDR_OBJ_STATE = 0x0620  # Scrooge: 1=walk, 2=jump, 5=hurt, 6=pogo, 8=idle
ADDR_OBJ_Y = 0x0640  # Object screen Y (0..255)
ADDR_OBJ_X = 0x0720  # Object screen X within 256px column (0..255)
ADDR_OBJ_COL = 0x0730  # Object grid column (0..7); world_x = col*256 + x

# Stage indices on Land Select
LAND_AMAZON = 0
LAND_TRANSYLVANIA = 1
LAND_MINES = 2
LAND_HIMALAYAS = 3
LAND_MOON = 4

LAND_NAMES = {
    LAND_AMAZON: "amazon",
    LAND_TRANSYLVANIA: "transylvania",
    LAND_MINES: "african_mines",
    LAND_HIMALAYAS: "himalayas",
    LAND_MOON: "moon",
}

# Core DuckTales NES chord palettes
TRAV_CHORDS: tuple[str, ...] = (
    "R+D+B+A",
    "R+D+B",
    "R+A",
    "R",
    "R+B/R",
    "L+D+B+A",
    "L+D+B",
    "L+A",
    "L",
    "L+B/L",
    "U",
    "D",
    "-",
)

RIGHT_CHORDS: tuple[str, ...] = (
    "R+D+B+A",
    "R+D+B",
    "R+A",
    "R",
    "R+B/R",
    "D+B+A",
    "U",
    "D",
    "L+A",
    "L",
    "-",
)

LEFT_CHORDS: tuple[str, ...] = (
    "L+D+B+A",
    "L+D+B",
    "L+A",
    "L",
    "L+B/L",
    "D+B+A",
    "U",
    "D",
    "R+A",
    "R",
    "-",
)

CLIMB_CHORDS: tuple[str, ...] = (
    "U",
    "D",
    "R+U",
    "L+U",
    "R+D",
    "L+D",
    "R+D+B+A",
    "L+D+B+A",
    "D+B+A",
    "R+A",
    "L+A",
    "R",
    "L",
    "-",
)

BOSS_CHORDS: tuple[str, ...] = (
    "R+D+B+A",
    "R+D+B",
    "L+D+B+A",
    "L+D+B",
    "D+B+A",
    "D+B",
    "R+A",
    "L+A",
    "R",
    "L",
    "-",
)


def make_ducktales_factory() -> RetroGameFactory:
    """Create a picklable RetroGameFactory for DuckTales-Nes."""
    return RetroGameFactory(GAME, game_dir=GAME_DIR, state=None)


def make_ducktales_env(*, state: Any = None) -> Any:
    """Create a single DuckTales-Nes stable-retro environment."""
    add_custom_integrations(GAME_DIR)
    st = retro.State.NONE if state is None else state
    return make_env(game=GAME, state=st, game_dir=GAME_DIR, render_mode=None)


def build_boot_tape() -> tuple[np.ndarray, bytes, dict[str, int]]:
    """Cold power-on (retro.State.NONE) -> EASY difficulty -> Land Select ready."""
    env = make_ducktales_env(state=None)
    try:
        env.reset()
        rows: list[np.ndarray] = []

        def push(btn: str, count: int) -> None:
            a = chord(btn, system="nes")
            for _ in range(count):
                env.step(a)
                rows.append(a)

        # Wait for title screen to finish fade-in
        push("-", 90)
        # Select EASY (cursor defaults to NORMAL -> press LEFT)
        push("L", 4)
        push("-", 10)
        # Confirm EASY -> transition to Land Select computer screen
        push("START", 4)
        push("-", 50)

        ram = env.get_ram()
        if int(ram[ADDR_DIFFICULTY]) != 0:
            raise RuntimeError(f"Expected EASY (0), got difficulty={int(ram[ADDR_DIFFICULTY])}")

        state_bytes = env.em.get_state()
        info = {
            "frames": len(rows),
            "difficulty": int(ram[ADDR_DIFFICULTY]),
            "stage_cursor": int(ram[ADDR_STAGE]),
            "lives": int(ram[ADDR_LIVES]),
        }
        return np.stack(rows).astype(np.int8), state_bytes, info
    finally:
        env.close()


def build_enter_land_tape(
    land_select_state: bytes, land_idx: int
) -> tuple[np.ndarray, bytes, dict[str, int]]:
    """From Land Select, move cursor to ``land_idx`` and enter active gameplay."""
    env = make_ducktales_env(state=None)
    try:
        env.reset()
        env.em.set_state(land_select_state)
        env.data.update_ram()
        rows: list[np.ndarray] = []

        def push(btn: str, count: int) -> None:
            a = chord(btn, system="nes")
            for _ in range(count):
                env.em.set_button_mask(a)
                env.em.step()
                rows.append(a)
            env.data.update_ram()

        # Wait if Land Select cursor isn't responsive yet, then step to land_idx
        for _ in range(10):
            cur = int(env.get_ram()[ADDR_STAGE])
            if cur == land_idx:
                break
            diff = (land_idx - cur) % 5
            if diff <= 2:
                push("D", 4)
            else:
                push("U", 4)
            push("-", 8)
        cur = int(env.get_ram()[ADDR_STAGE])
        if cur != land_idx:
            raise RuntimeError(f"Failed to move Land Select cursor to {land_idx}, at {cur}")

        # Press A to select land, then wait until Scrooge is active & controllable
        push("A", 4)
        idle = chord("-", system="nes")
        for f in range(300):
            env.em.set_button_mask(idle)
            env.em.step()
            rows.append(idle)
            if f >= 80:
                env.data.update_ram()
                ram = env.get_ram()
                if (
                    int(ram[ADDR_STAGE]) == land_idx
                    and int(ram[ADDR_OBJ_FLAGS]) != 0
                    and int(ram[ADDR_OBJ_STATE]) in (1, 2, 8)
                    and int(ram[ADDR_MAP_W]) == 8
                ):
                    # Wait 10 extra frames for landing/control settle
                    push("-", 10)
                    break
        else:
            raise RuntimeError(f"Land {land_idx} did not reach controllable gameplay")

        ram = env.get_ram()
        info = {
            "frames": len(rows),
            "stage": int(ram[ADDR_STAGE]),
            "row": int(ram[ADDR_ROOM_ROW]),
            "col": int(ram[ADDR_OBJ_COL]),
            "room_id": int(ram[ADDR_ROOM_ID]),
            "x": int(ram[ADDR_OBJ_X]),
            "y": int(ram[ADDR_OBJ_Y]),
            "damage": int(ram[ADDR_DAMAGE]),
            "lives": int(ram[ADDR_LIVES]),
        }
        return np.stack(rows).astype(np.int8), env.em.get_state(), info
    finally:
        env.close()


def eval_waypoint(
    ram: bytes, frame: int, ctx: dict[str, Any]
) -> tuple[float, Any, bool, bool]:
    """General 2D grid waypoint evaluator for DuckTales NES.

    ``ctx`` keys:
      - ``start_lives`` (int): lives at leg start
      - ``max_damage`` (int): max allowed ``ADDR_DAMAGE`` (default 5 on Easy)
      - ``target_row`` (int): desired grid row (``ADDR_ROOM_ROW``)
      - ``target_col`` (int): desired grid col (``ADDR_OBJ_COL``)
      - ``target_x`` (int, optional): desired screen X in ``target_col`` (default 128)
      - ``target_y`` (int, optional): desired screen Y (default 140)
      - ``x_tol`` (int, optional): goal tolerance in X pixels (default 24)
      - ``y_tol`` (int, optional): goal tolerance in Y pixels (default 24)
      - ``done_on_room`` (bool, optional): finish immediately upon entering
        ``(target_row, target_col)`` (default False)
      - ``done_on_row`` (bool, optional): finish immediately upon reaching
        ``target_row`` (default False)
      - ``done_ram_eq`` (tuple[int, int], optional): finish when ``ram[addr] == val``
      - ``done_ram_ne`` (tuple[int, int], optional): finish when ``ram[addr] != val``
      - ``done_ram_bit`` (tuple[int, int], optional): finish when ``ram[addr] & mask``
      - ``avoid_rows`` (tuple[int, ...], optional): penalize/reject rows
      - ``x_weight`` / ``y_weight`` (float): distance shaping weights
      - ``prefer_y`` (int, optional): vertical elevation hint while traversing
      - ``pogo_bonus`` (float, optional): small bonus for staying in pogo
    """
    start_lives: int = ctx["start_lives"]
    max_damage: int = ctx.get("max_damage", 5)

    lives = ram[ADDR_LIVES]
    dmg = ram[ADDR_DAMAGE]
    obj_flags = ram[ADDR_OBJ_FLAGS]
    obj_state = ram[ADDR_OBJ_STATE]
    row = ram[ADDR_ROOM_ROW]
    col = ram[ADDR_OBJ_COL]
    px = ram[ADDR_OBJ_X]
    py = ram[ADDR_OBJ_Y]

    # Death / life-loss rejection (including instant pit death via ADDR_DEATH_TIMER)
    if lives < start_lives or lives > 20 or dmg > max_damage:
        return -1e9, None, False, True
    if ram[ADDR_DEATH_TIMER] != 0 or obj_flags == 0:
        return -1e9, None, False, True
    if ctx.get("forbid_rows") and row in ctx["forbid_rows"]:
        return -1e9, None, False, True
    pit_y: int | None = ctx.get("pit_y")
    if pit_y is not None and py >= pit_y:
        return -1e9, None, False, True
    min_y: int | None = ctx.get("min_y")
    if min_y is not None and py < min_y:
        return -1e9, None, False, True

    # Custom RAM goal checks FIRST
    ram_eq = ctx.get("done_ram_eq")
    if ram_eq is not None and ram[ram_eq[0]] == ram_eq[1]:
        return 200000.0 - dmg * 500.0 - frame * 0.2, None, True, False
    ram_ne = ctx.get("done_ram_ne")
    if ram_ne is not None and ram[ram_ne[0]] != ram_ne[1]:
        return 200000.0 - dmg * 500.0 - frame * 0.2, None, True, False
    ram_bit = ctx.get("done_ram_bit")
    if ram_bit is not None and (ram[ram_bit[0]] & ram_bit[1]):
        return 200000.0 - dmg * 500.0 - frame * 0.2, None, True, False

    t_row: int = ctx["target_row"]
    t_col: int = ctx["target_col"]
    t_x: int = ctx.get("target_x", 128)
    t_y: int = ctx.get("target_y", 140)
    x_tol: int = ctx.get("x_tol", 24)
    y_tol: int = ctx.get("y_tol", 24)

    world_x = col * 256 + px
    target_wx = t_col * 256 + t_x
    dx = abs(world_x - target_wx)
    dy = abs(py - t_y)

    # Room / coordinate goal checks
    if ctx.get("done_on_row") and row == t_row:
        return 150000.0 - dx * 0.5 - dmg * 500.0 - frame * 0.2, None, True, False
    if ctx.get("done_on_room") and row == t_row and col == t_col:
        return 150000.0 - dx * 0.5 - dy * 0.5 - dmg * 500.0 - frame * 0.2, None, True, False
    if row == t_row and dx <= x_tol and dy <= y_tol:
        return 150000.0 - dmg * 500.0 - frame * 0.2, None, True, False

    x_weight: float = ctx.get("x_weight", 2.0)
    y_weight: float = ctx.get("y_weight", 1.0)
    dmg_weight: float = ctx.get("dmg_weight", 250.0)
    row_pen: float = abs(row - t_row) * ctx.get("row_weight", 4000.0)

    score = -row_pen - dx * x_weight - dmg * dmg_weight - frame * 0.08
    if row == t_row:
        if dx <= 160 or ctx.get("always_y", False):
            score -= dy * y_weight
        elif "prefer_y" in ctx:
            score -= abs(py - ctx["prefer_y"]) * 0.5
    else:
        # Moving vertically toward target_row: reward moving toward edge of screen!
        if t_row < row:
            score += (240 - py) * y_weight
        else:
            score += py * y_weight

    if obj_state == 6 and ctx.get("pogo_bonus", 0.0) != 0.0:
        score += ctx["pogo_bonus"]

    # Bonus for collecting money/items if requested
    if ctx.get("reward_ram_nz"):
        for addr, bonus in ctx["reward_ram_nz"]:
            if ram[addr] != 0:
                score += bonus

    bucket = (row, col, px // 16, py // 20, dmg)
    return score, bucket, False, False


def eval_boss(
    ram: bytes, frame: int, ctx: dict[str, Any]
) -> tuple[float, Any, bool, bool]:
    """Boss-fight evaluator for DuckTales NES (all 5 land bosses + Dracula Duck)."""
    start_lives: int = ctx["start_lives"]
    max_damage: int = ctx.get("max_damage", 5)
    boss_slot: int = ctx.get("boss_slot", 15)

    lives = ram[ADDR_LIVES]
    dmg = ram[ADDR_DAMAGE]
    obj_flags = ram[ADDR_OBJ_FLAGS]
    obj_state = ram[ADDR_OBJ_STATE]
    boss_hp = ram[ADDR_BOSS_HP]
    px = ram[ADDR_OBJ_X]
    py = ram[ADDR_OBJ_Y]
    bx = ram[ADDR_OBJ_X + boss_slot]
    by = ram[ADDR_OBJ_Y + boss_slot]

    if lives < start_lives or lives > 20 or dmg > max_damage:
        return -1e9, None, False, True
    if ram[ADDR_DEATH_TIMER] != 0 or obj_flags == 0:
        return -1e9, None, False, True

    # Boss defeated! (Wait until boss_hp == 0 and we've actually fought >= 20f)
    if boss_hp == 0 and frame >= 20:
        return 250000.0 - dmg * 800.0 - frame * 0.2, None, True, False

    dx = abs(px - bx)
    pogo = 1 if obj_state == 6 else 0
    score = (
        (10 - boss_hp) * 12000.0
        - dmg * ctx.get("dmg_weight", 600.0)
        - dx * 1.5
        + pogo * 80.0
        - frame * 0.1
    )
    bucket = (boss_hp, px // 20, py // 24, dmg, pogo)
    return score, bucket, False, False


def save_ckpt(
    ckpt_dir: Path, name: str, actions: np.ndarray, state_bytes: bytes
) -> None:
    """Save a checkpoint tape (.npz) and emulator state (.state)."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ckpt_dir / f"{name}.npz", actions=actions.astype(np.int8))
    (ckpt_dir / f"{name}.state").write_bytes(state_bytes)


def load_ckpt(ckpt_dir: Path, name: str) -> tuple[np.ndarray, bytes]:
    """Load a checkpoint tape (.npz) and emulator state (.state)."""
    actions = np.load(ckpt_dir / f"{name}.npz")["actions"].astype(np.int8)
    state_bytes = (ckpt_dir / f"{name}.state").read_bytes()
    return actions, state_bytes
