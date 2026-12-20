"""Area 1 Clean campaign solver split for Teenage Mutant Ninja Turtles (NES)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    pass


def solve_area1(jobs: int = 1) -> tuple[bytes, np.ndarray]:
    """Area 1: Cold boot -> Donatello -> Manhole D (Bebop) -> G->H -> Building I (Rocksteady + April) -> Area 2."""
    from tmnt_i.solve_game import (
        ADDR_AREA, ADDR_BOSS_HP, ADDR_ROOM, TURTLE_DON,
        _append, boot_cold_power_on, load_checkpoint, run_segment,
        save_checkpoint, settle_state, switch_turtle_clean,
    )
    # Split 1: Boot + Switch to Donatello
    ckpt = load_checkpoint("a1_boot")
    if ckpt is not None:
        state, actions = ckpt
    else:
        state, actions, ram = boot_cold_power_on()
        state, sw_act, ram = switch_turtle_clean(state, TURTLE_DON)
        actions = _append(actions, sw_act)
        save_checkpoint("a1_boot", state, actions, ram)

    # Split 2: Overworld -> Manhole D (R88) -> Bebop -> Exit to Overworld (R16)
    ckpt = load_checkpoint("a1_bebop")
    if ckpt is not None:
        state, actions = ckpt
    else:
        # 2a. Overworld R16 -> enter Manhole D (R88)
        state, act, _ = run_segment(
            state,
            "a1_to_manhole_d",
            {
                "mode": "overworld",
                "goal_type": "room",
                "allowed_area": 0,
                "allowed_room": 16,
                "target_area": 0,
                "target_room": 88,
                "min_don_hp": 112,
                "wps": [(160, 296), (64, 312), (64, 414), (314, 414)],
            },
            width=10,
            chunk=8,
            max_steps=90,
            jobs=jobs,
        )
        actions = _append(actions, act)
        state, act, _ = settle_state(state)
        actions = _append(actions, act)

        # 2b. Manhole D (R88) -> reach Bebop arena until Bebop spawns (b5 >= 48)
        state, act, _ = run_segment(
            state,
            "a1_r88_to_bebop",
            {
                "mode": "sidescroll",
                "goal_type": "boss_spawn",
                "min_boss_hp": 48,
                "allowed_area": 0,
                "allowed_room": 88,
                "min_don_hp": 80,
                "wps": [
                    (40, 24),
                    (114, 44),
                    (143, 76),
                    (260, 76),
                    (314, 145),
                    (356, 72),
                    (449, 156),
                    (572, 156),
                    (660, 156),
                ],
            },
            width=12,
            chunk=8,
            max_steps=160,
            jobs=jobs,
        )
        actions = _append(actions, act)

        # 2c. Defeat Bebop (boss slot 5 HP -> 0)
        state, act, _ = run_segment(
            state,
            "a1_boss_bebop",
            {
                "mode": "boss",
                "goal_type": "boss_kill",
                "boss_zero_wins": True,
                "allowed_area": 0,
                "allowed_room": 88,
                "init_boss_hp": 64,
                "ideal_dist": 36,
                "min_don_hp": 48,
                "hp_weight": 5.0,
            },
            width=12,
            chunk=6,
            max_steps=100,
            jobs=jobs,
        )
        actions = _append(actions, act)

        # 2d. Climb out of Manhole D (R88) -> Overworld (R16)
        state, act, _ = run_segment(
            state,
            "a1_r88_exit",
            {
                "mode": "sidescroll",
                "goal_type": "room",
                "allowed_area": 0,
                "allowed_room": 88,
                "target_area": 0,
                "target_room": 16,
                "min_don_hp": 48,
                "wps": [(653, 156), (726, 156), (726, 111), (726, 63), (683, 60)],
            },
            width=10,
            chunk=8,
            max_steps=80,
            jobs=jobs,
        )
        actions = _append(actions, act)
        state, act, ram = settle_state(state)
        actions = _append(actions, act)
        save_checkpoint("a1_bebop", state, actions, ram)

    # Split 3: Overworld -> Manhole G -> Sewer R99 -> Exit H -> Overworld
    ckpt = load_checkpoint("a1_gh")
    if ckpt is not None:
        state, actions = ckpt
    else:
        state, act, _ = run_segment(
            state,
            "a1_to_manhole_g",
            {
                "mode": "overworld",
                "goal_type": "room",
                "allowed_area": 0,
                "allowed_room": 16,
                "target_area": 0,
                "target_room": 99,
                "min_don_hp": 48,
                "wps": [(344, 320), (368, 232), (364, 124), (294, 124)],
            },
            width=10,
            chunk=8,
            max_steps=80,
            jobs=jobs,
        )
        actions = _append(actions, act)
        state, act, _ = settle_state(state)
        actions = _append(actions, act)

        # 3a. Traverse R99 to the screen-lock room (sx <= 253)
        state, act, _ = run_segment(
            state,
            "a1_r99_to_arena",
            {
                "mode": "sidescroll",
                "goal_type": "pos",
                "allowed_area": 0,
                "allowed_room": 99,
                "goal_pos": (310, 124),
                "tol_x": 24,
                "tol_y": 24,
                "min_frames": 200,
                "min_don_hp": 32,
                "wps": [
                    (712, 24),
                    (644, 70),
                    (622, 111),
                    (583, 33),
                    (494, 60),
                    (413, 158),
                    (335, 156),
                    (310, 124),
                ],
            },
            width=12,
            chunk=8,
            max_steps=120,
            jobs=jobs,
        )
        actions = _append(actions, act)

        # 3b. Clear Wave 1 enemy in locked room
        state, act, _ = run_segment(
            state,
            "a1_r99_wave1",
            {
                "mode": "boss",
                "goal_type": "boss_slots_zero",
                "boss_slots": tuple(range(5, 16)),
                "allowed_area": 0,
                "allowed_room": 99,
                "init_boss_hp": 48,
                "ideal_dist": 32,
                "min_don_hp": 32,
                "hp_weight": 5.0,
            },
            width=12,
            chunk=6,
            max_steps=100,
            jobs=jobs,
        )
        actions = _append(actions, act)

        # 3c. Trigger Wave 2 (Chainsaw Mini-Boss, b5 == 32)
        state, act, _ = run_segment(
            state,
            "a1_r99_wave2_spawn",
            {
                "mode": "sidescroll",
                "goal_type": "boss_spawn",
                "min_boss_hp": 32,
                "allowed_area": 0,
                "allowed_room": 99,
                "min_don_hp": 32,
                "wps": [(350, 156), (271, 124)],
            },
            width=8,
            chunk=8,
            max_steps=40,
            jobs=jobs,
        )
        actions = _append(actions, act)

        # 3d. Defeat Chainsaw Mini-Boss (unlocks left scroll in R99)
        state, act, _ = run_segment(
            state,
            "a1_r99_kill_chainsaw",
            {
                "mode": "boss",
                "goal_type": "boss_kill",
                "boss_zero_wins": True,
                "allowed_area": 0,
                "allowed_room": 99,
                "init_boss_hp": 32,
                "ideal_dist": 36,
                "min_don_hp": 32,
                "hp_weight": 5.0,
            },
            width=12,
            chunk=6,
            max_steps=100,
            jobs=jobs,
        )
        actions = _append(actions, act)

        # 3e. Continue left through unlocked R99 to exit Manhole H (wx < 150)
        state, act, _ = run_segment(
            state,
            "a1_r99_exit",
            {
                "mode": "sidescroll",
                "goal_type": "room",
                "allowed_area": 0,
                "allowed_room": 99,
                "target_area": 0,
                "target_room": 16,
                "target_wx_range": (0, 150),
                "min_don_hp": 32,
                "prefer_ladder": True,
                "wps": [
                    (333, 156),
                    (271, 124),
                    (192, 124),
                    (125, 111),
                    (105, 72),
                    (60, 60),
                    (46, 60),
                    (46, 0),
                ],
            },
            width=12,
            chunk=8,
            max_steps=140,
            jobs=jobs,
        )
        actions = _append(actions, act)
        state, act, ram = settle_state(state)
        actions = _append(actions, act)
        save_checkpoint("a1_gh", state, actions, ram)

    # Split 4: Overworld -> Building I (R108) -> Rocksteady -> April -> Area 2
    ckpt = load_checkpoint("a1_rocksteady")
    if ckpt is not None:
        state, actions = ckpt
    else:
        state, act, _ = run_segment(
            state,
            "a1_to_bldg_i",
            {
                "mode": "overworld",
                "goal_type": "room",
                "allowed_area": 0,
                "allowed_room": 16,
                "target_area": 0,
                "target_room": 108,
                "min_don_hp": 32,
                "wps": [(52, 116), (66, 158), (128, 158)],
            },
            width=10,
            chunk=8,
            max_steps=60,
            jobs=jobs,
        )
        actions = _append(actions, act)
        state, act, _ = settle_state(state)
        actions = _append(actions, act)

        # Building I lower floor (conveyor belts at y~260) -> climb ladder at x=448 -> upper floor
        state, act, _ = run_segment(
            state,
            "a1_r108_climb",
            {
                "mode": "sidescroll",
                "goal_type": "pos",
                "allowed_area": 0,
                "allowed_room": 108,
                "goal_pos": (448, 140),
                "tol_x": 28,
                "tol_y": 28,
                "min_don_hp": 32,
                "dist_weight": 2.4,
                "prefer_ladder": True,
                "wps": [
                    (48, 348),
                    (66, 303),
                    (86, 263),
                    (135, 251),
                    (183, 260),
                    (218, 237),
                    (251, 264),
                    (303, 268),
                    (359, 268),
                    (387, 239),
                    (436, 249),
                    (448, 205),
                    (448, 140),
                ],
            },
            width=12,
            chunk=8,
            max_steps=140,
            jobs=jobs,
        )
        actions = _append(actions, act)

        state, act, _ = run_segment(
            state,
            "a1_r108_to_rocksteady",
            {
                "mode": "sidescroll",
                "goal_type": "boss_spawn",
                "min_boss_hp": 64,
                "allowed_area": 0,
                "allowed_room": 108,
                "min_don_hp": 24,
                "wps": [
                    (448, 140),
                    (409, 62),
                    (325, 44),
                    (230, 33),
                    (192, 111),
                    (165, 140),
                    (110, 140),
                ],
            },
            width=12,
            chunk=8,
            max_steps=140,
            jobs=jobs,
        )
        actions = _append(actions, act)

        # Defeat Rocksteady (crate perch or Bo spacing)
        state, act, _ = run_segment(
            state,
            "a1_boss_rocksteady",
            {
                "mode": "boss",
                "goal_type": "boss_kill",
                "boss_zero_wins": True,
                "allowed_area": 0,
                "allowed_room": 108,
                "init_boss_hp": 80,
                "perch": (104, 110),
                "ideal_dist": 36,
                "min_don_hp": 16,
                "hp_weight": 5.0,
            },
            width=12,
            chunk=6,
            max_steps=140,
            jobs=jobs,
        )
        actions = _append(actions, act)

        # Walk left to touch/untie April -> settle through cutscene -> Area 2 overworld
        state, act, _ = run_segment(
            state,
            "a1_untie_april",
            {
                "mode": "sidescroll",
                "goal_type": "pos",
                "allowed_area": 0,
                "allowed_room": 108,
                "goal_pos": (52, 140),
                "tol_x": 16,
                "tol_y": 24,
                "min_don_hp": 16,
                "wps": [(132, 112), (90, 140), (52, 140)],
            },
            width=10,
            chunk=8,
            max_steps=60,
            jobs=jobs,
        )
        actions = _append(actions, act)
        state, act, ram = settle_state(
            state,
            max_frames=1000,
            stop_fn=lambda r: int(r[ADDR_AREA]) == 1 and int(r[ADDR_ROOM]) == 22 and int(r[ADDR_MODE_59]) == 2,
        )
        actions = _append(actions, act)
        # Let Area 2 intro finish (~20 frames)
        state, act2, ram = settle_state(state, max_frames=30, min_frames=20)
        actions = _append(actions, act2)
        save_checkpoint("a1_rocksteady", state, actions, ram)

    return state, actions


