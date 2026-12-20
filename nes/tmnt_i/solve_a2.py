"""Area 2 (The Dam) Clean campaign solver split for Teenage Mutant Ninja Turtles (NES)."""

from __future__ import annotations

import numpy as np

from retro_harness.fastcore.nes import make_nes_env
from tmnt_i.ram import (
    ADDR_AREA, ADDR_BOSS_HP, ADDR_DAM_BOMBS, ADDR_MODE_59, ADDR_ROOM,
    TURTLE_DON, TURTLE_LEO, TURTLE_MIKE, TURTLE_RAPH,
    active_turtle, dam_bombs_defused, turtle_hps,
)


def _ensure_sponge_turtle(state: bytes, actions: np.ndarray) -> tuple[bytes, np.ndarray]:
    """Keep a healthy non-Donatello sponge turtle active during Area 2 Dam swim."""
    from tmnt_i.solve_game import ROM_PATH, _append, switch_turtle_clean
    env = make_nes_env(ROM_PATH, render=False, audio=False)
    try:
        env.em.set_state(state)
        ram = env.read_ram()
        cur = active_turtle(ram)
        hps = turtle_hps(ram)
    finally:
        env.close()
    if cur != TURTLE_DON and hps[cur] >= 80:
        return state, actions
    # Pick healthiest non-Don turtle
    best_t = max((TURTLE_LEO, TURTLE_MIKE, TURTLE_RAPH), key=lambda t: hps[t])
    if best_t != cur and hps[best_t] > 0:
        state, sw, _ = switch_turtle_clean(state, best_t)
        actions = _append(actions, sw)
    return state, actions


def solve_area2(state: bytes, actions: np.ndarray, jobs: int = 1) -> tuple[bytes, np.ndarray]:
    """Area 2 (The Dam): Building A -> top of Dam -> Underwater 8-bomb swim -> Area 3."""
    from tmnt_i.solve_game import _append, load_checkpoint, run_segment, save_checkpoint, settle_state, switch_turtle_clean
    # Split 5a: Overworld R22 -> Building A Floor 1 -> Floor 2
    ckpt_f1 = load_checkpoint("a2_r114_f1")
    ckpt_ba = load_checkpoint("a2_bldg_a")
    if ckpt_ba is not None:
        state, actions = ckpt_ba
    else:
        if ckpt_f1 is not None:
            state, actions = ckpt_f1
        else:
            state, act, _ = run_segment(
                state,
                "a2_to_bldg_a",
                {
                    "mode": "overworld",
                    "goal_type": "room",
                    "allowed_area": 1,
                    "allowed_room": 22,
                    "target_area": 1,
                    "target_room": 114,
                    "min_don_hp": 16,
                    "wps": [(128, 136), (144, 130), (160, 128)],
                },
                width=8,
                chunk=8,
                max_steps=40,
                jobs=jobs,
            )
            actions = _append(actions, act)
            state, act, _ = settle_state(state)
            actions = _append(actions, act)

            state, act, _ = run_segment(
                state,
                "a2_r114_f1a",
                {
                    "mode": "sidescroll",
                    "goal_type": "pos",
                    "allowed_area": 1,
                    "allowed_room": 114,
                    "goal_pos": (136, 428),
                    "tol_x": 28,
                    "tol_y": 10,
                    "min_don_hp": 16,
                    "dist_weight": 2.4,
                    "prefer_ladder": True,
                    "wps": [(40, 540), (136, 540), (136, 428)],
                },
                width=10,
                chunk=8,
                max_steps=80,
                jobs=jobs,
            )
            actions = _append(actions, act)

            state, act, ram = run_segment(
                state,
                "a2_r114_f1b",
                {
                    "mode": "sidescroll",
                    "goal_type": "pos",
                    "allowed_area": 1,
                    "allowed_room": 114,
                    "goal_pos": (705, 540),
                    "tol_x": 10,
                    "tol_y": 24,
                    "min_don_hp": 16,
                    "dist_weight": 2.0,
                    "wps": [
                        (139, 437),
                        (237, 460),
                        (300, 495),
                        (361, 534),
                        (404, 540),
                        (503, 509),
                        (570, 540),
                        (638, 456),
                        (656, 540),
                        (705, 540),
                    ],
                },
                width=12,
                chunk=8,
                max_steps=140,
                max_wall_s=25.0,
                jobs=jobs,
            )
            actions = _append(actions, act)

            for _wave in range(3):
                state, act, ram = settle_state(
                    state,
                    max_frames=35,
                    min_frames=25,
                    stop_fn=lambda r: any(0 < int(r[0x0560 + s]) < 240 for s in range(5, 16)),
                )
                actions = _append(actions, act)
                if not any(0 < int(ram[0x0560 + s]) < 240 for s in range(5, 16)):
                    break
                state, act, _ = run_segment(
                    state,
                    f"a2_r114_f1_guard_{_wave}",
                    {
                        "mode": "boss",
                        "goal_type": "boss_slots_zero",
                        "boss_slots": tuple(range(5, 16)),
                        "allowed_area": 1,
                        "allowed_room": 114,
                        "init_boss_hp": 48,
                        "ideal_dist": 34,
                        "min_wx": 670,
                        "min_don_hp": 16,
                        "hp_weight": 5.0,
                    },
                    width=10,
                    chunk=6,
                    max_steps=80,
                    jobs=jobs,
                )
                actions = _append(actions, act)

            state, act, ram = run_segment(
                state,
                "a2_r114_f1_climb",
                {
                    "mode": "ladder",
                    "goal_type": "scroll_y",
                    "target_sy": 192,
                    "allowed_area": 1,
                    "allowed_room": 114,
                    "min_don_hp": 16,
                    "prefer_ladder": True,
                    "wps": [(644, 540), (705, 540), (705, 443), (705, 348)],
                },
                width=8,
                chunk=8,
                max_steps=80,
                jobs=jobs,
            )
            actions = _append(actions, act)
            save_checkpoint("a2_r114_f1", state, actions, ram)

        # Building A Floor 3: load f3_start checkpoint if already solved
        ckpt_f3 = load_checkpoint("a2_r114_f3_start")
        if ckpt_f3 is not None:
            state, actions = ckpt_f3
        else:
            ckpt_f2b = load_checkpoint("a2_r114_f2b")
            if ckpt_f2b is not None:
                state, actions = ckpt_f2b
            else:
                state, act, _ = run_segment(
                    state,
                    "a2_r114_f2a1",
                    {
                        "mode": "sidescroll",
                        "goal_type": "pos",
                        "allowed_area": 1,
                        "allowed_room": 114,
                        "goal_pos": (456, 255),
                        "tol_x": 32,
                        "tol_y": 28,
                        "min_don_hp": 16,
                        "dist_weight": 2.2,
                        "wps": [(703, 348), (658, 291), (611, 344), (550, 253), (456, 255)],
                    },
                    width=10,
                    chunk=8,
                    max_steps=90,
                    max_wall_s=45.0,
                    jobs=jobs,
                )
                actions = _append(actions, act)

                state, act, _ = run_segment(
                    state,
                    "a2_r114_f2a2",
                    {
                        "mode": "sidescroll",
                        "goal_type": "pos",
                        "allowed_area": 1,
                        "allowed_room": 114,
                        "goal_pos": (185, 252),
                        "tol_x": 24,
                        "tol_y": 24,
                        "min_don_hp": 16,
                        "dist_weight": 2.2,
                        "wps": [(456, 255), (386, 256), (325, 348), (258, 270), (185, 252)],
                    },
                    width=10,
                    chunk=8,
                    max_steps=90,
                    max_wall_s=45.0,
                    jobs=jobs,
                )
                actions = _append(actions, act)

                state, act, ram = run_segment(
                    state,
                    "a2_r114_f2b",
                    {
                        "mode": "sidescroll",
                        "goal_type": "pos",
                        "allowed_area": 1,
                        "allowed_room": 114,
                        "goal_pos": (60, 236),
                        "tol_x": 24,
                        "tol_y": 16,
                        "max_wy": 268,
                        "min_don_hp": 16,
                        "dist_weight": 2.4,
                        "wps": [(185, 252), (157, 223), (121, 236), (73, 236), (60, 236)],
                    },
                    width=10,
                    chunk=8,
                    max_steps=60,
                    jobs=jobs,
                )
                actions = _append(actions, act)
                save_checkpoint("a2_r114_f2b", state, actions, ram)

            state, act, ram = settle_state(
                state,
                max_frames=35,
                min_frames=20,
                stop_fn=lambda r: any(0 < int(r[0x0560 + s]) < 240 for s in range(5, 16)),
            )
            actions = _append(actions, act)
            if any(0 < int(ram[0x0560 + s]) < 240 for s in range(5, 16)):
                state, act, ram = run_segment(
                    state,
                    "a2_r114_f2_guard",
                    {
                        "mode": "boss",
                        "goal_type": "boss_slots_zero",
                        "boss_slots": tuple(range(5, 16)),
                        "allowed_area": 1,
                        "allowed_room": 114,
                        "init_boss_hp": 48,
                        "ideal_dist": 30,
                        "min_don_hp": 16,
                        "hp_weight": 5.0,
                    },
                    width=12,
                    chunk=6,
                    max_steps=110,
                    jobs=jobs,
                )
                actions = _append(actions, act)
                _, cur_wy = read_world_pos(ram)
                if cur_wy > 260:
                    state, act, _ = run_segment(
                        state,
                        "a2_r114_f2_return",
                        {
                            "mode": "sidescroll",
                            "goal_type": "pos",
                            "allowed_area": 1,
                            "allowed_room": 114,
                            "goal_pos": (60, 236),
                            "tol_x": 24,
                            "tol_y": 16,
                            "min_don_hp": 16,
                            "dist_weight": 2.4,
                            "wps": [(210, 348), (275, 348), (258, 270), (185, 252), (157, 223), (121, 236), (60, 236)],
                        },
                        width=12,
                        chunk=8,
                        max_steps=110,
                        jobs=jobs,
                    )
                    actions = _append(actions, act)

            state, act, ram = run_segment(
                state,
                "a2_r114_f2_climb",
                {
                    "mode": "ladder",
                    "goal_type": "scroll_y",
                    "target_sy": 0,
                    "allowed_area": 1,
                    "allowed_room": 114,
                    "min_don_hp": 16,
                    "prefer_ladder": True,
                    "wps": [(60, 236), (46, 236), (46, 156)],
                },
                width=8,
                chunk=8,
                max_steps=80,
                jobs=jobs,
            )
            actions = _append(actions, act)
            save_checkpoint("a2_r114_f3_start", state, actions, ram)

        # Building A Floor 3a: left-to-right (46,156) -> upper deck (514,44)
        ckpt_f3a = load_checkpoint("a2_r114_f3a")
        if ckpt_f3a is not None:
            state, actions = ckpt_f3a
        else:
            state, act, ram = run_segment(
                state,
                "a2_r114_f3a",
                {
                    "mode": "sidescroll",
                    "goal_type": "pos",
                    "allowed_area": 1,
                    "allowed_room": 114,
                    "goal_pos": (480, 56),
                    "tol_x": 36,
                    "tol_y": 24,
                    "min_don_hp": 16,
                    "hp_weight": 0.3,
                    "prefer_ladder": True,
                    "wps": [
                        (46, 156),
                        (73, 131),
                        (112, 144),
                        (148, 156),
                        (242, 99),
                        (289, 152),
                        (383, 156),
                        (480, 156),
                        (525, 150),
                        (544, 72),
                        (523, 44),
                        (480, 56),
                    ],
                },
                width=12,
                chunk=8,
                max_steps=150,
                jobs=jobs,
            )
            actions = _append(actions, act)
            save_checkpoint("a2_r114_f3a", state, actions, ram)

        # Building A Floor 3b: upper deck right-to-left (514,44) -> jump edge (134,44)
        state, act, _ = run_segment(
            state,
            "a2_r114_f3_top",
            {
                "mode": "sidescroll",
                "goal_type": "pos",
                "allowed_area": 1,
                "allowed_room": 114,
                "goal_pos": (134, 44),
                "tol_x": 16,
                "tol_y": 20,
                "max_wy": 100,
                "min_don_hp": 16,
                "wps": [(514, 44), (454, 76), (341, 35), (251, 44), (168, 30), (134, 44)],
            },
            width=12,
            chunk=8,
            max_steps=110,
            jobs=jobs,
        )
        actions = _append(actions, act)

        # Building A Floor 3c: jump over blue pillar from (134,44) into exit door (42,92) -> R22
        state, act, _ = run_segment(
            state,
            "a2_r114_exit",
            {
                "mode": "sidescroll",
                "goal_type": "room",
                "allowed_area": 1,
                "allowed_room": 114,
                "target_area": 1,
                "target_room": 22,
                "target_wy_range": (0, 115),
                "max_wy": 106,
                "min_don_hp": 16,
                "wps": [(134, 44), (89, 32), (58, 57), (42, 92), (32, 92)],
            },
            width=14,
            chunk=6,
            max_steps=60,
            jobs=jobs,
        )
        actions = _append(actions, act)
        state, act, ram = settle_state(state)
        actions = _append(actions, act)
        save_checkpoint("a2_bldg_a", state, actions, ram)

    # Split 6: Top of Dam -> switch to sponge turtle -> Underwater Dam 8 bombs -> Area 3
    ckpt = load_checkpoint("a2_dam")
    if ckpt is not None:
        state, actions = ckpt
    else:
        ckpt_b5 = load_checkpoint("a2_dam_b5")
        if ckpt_b5 is not None:
            state, actions = ckpt_b5
        else:
            state, actions = _ensure_sponge_turtle(state, actions)
            state, act, _ = run_segment(
                state,
                "a2_to_dam_dive",
                {
                    "mode": "overworld",
                    "goal_type": "room",
                    "allowed_area": 1,
                    "allowed_room": 22,
                    "target_area": 1,
                    "target_room": 125,
                    "wps": [(88, 88), (174, 78), (318, 78), (366, 78), (368, 40)],
                },
                width=10,
                chunk=8,
                max_steps=80,
                jobs=jobs,
            )
            actions = _append(actions, act)
            state, act, _ = settle_state(state)
            actions = _append(actions, act)

            dam_legs: list[tuple[str, int, list[tuple[int, int]]]] = [
                ("a2_bomb1", 1, [(96, 480), (148, 466), (210, 465)]),
                (
                    "a2_bomb2",
                    2,
                    [(210, 465), (336, 468), (452, 529), (540, 484), (604, 420), (622, 372), (604, 260), (590, 247)],
                ),
                (
                    "a2_bomb3",
                    3,
                    [(590, 247), (642, 325), (668, 427), (736, 492), (844, 512), (926, 535)],
                ),
                (
                    "a2_bomb4",
                    4,
                    [(926, 535), (986, 467), (1082, 434), (1196, 435), (1228, 403), (1226, 339), (1150, 263)],
                ),
                ("a2_bomb5", 5, [(1150, 263), (1226, 316), (1334, 295), (1450, 290), (1478, 295)]),
            ]
            for b_name, b_count, b_wps in dam_legs:
                state, actions = _ensure_sponge_turtle(state, actions)
                state, act, ram = run_segment(
                    state,
                    b_name,
                    {
                        "mode": "swim",
                        "goal_type": "dam_bombs",
                        "target_bombs": b_count,
                        "allowed_area": 1,
                        "allowed_room": 125,
                        "min_alive": 4,
                        "hp_weight": 2.5,
                        "dist_weight": 2.0,
                        "wps": b_wps,
                    },
                    width=12,
                    chunk=8,
                    max_steps=160,
                    max_wall_s=45.0,
                    jobs=jobs,
                )
                actions = _append(actions, act)
            save_checkpoint("a2_dam_b5", state, actions, ram)

        dam_legs_post5: list[tuple[str, int, list[tuple[int, int]]]] = [
            (
                "a2_bomb6",
                6,
                [(1510, 124), (1596, 123), (1644, 139), (1738, 102), (1764, 64), (1874, 63), (1962, 79)],
            ),
            (
                "a2_bomb7",
                7,
                [(1962, 79), (1850, 85), (1864, 137), (1908, 223), (1964, 300), (1970, 306)],
            ),
            (
                "a2_bomb8",
                8,
                [
                    (1970, 306),
                    (1892, 424),
                    (1858, 454),
                    (1868, 510),
                    (1978, 529),
                    (2086, 514),
                    (2196, 501),
                    (2238, 490),
                    (2238, 430),
                    (2186, 425),
                    (2075, 427),
                ],
            ),
        ]

        # Mid-leg before Bomb 6 electric gate + fresh sponge turtle swap
        state, actions = _ensure_sponge_turtle(state, actions)
        state, act, _ = run_segment(
            state,
            "a2_bomb6_approach",
            {
                "mode": "swim",
                "goal_type": "pos",
                "allowed_area": 1,
                "allowed_room": 125,
                "goal_pos": (1510, 124),
                "tol_x": 28,
                "tol_y": 24,
                "min_alive": 4,
                "hp_weight": 2.0,
                "dist_weight": 2.0,
                "wps": [(1478, 295), (1414, 230), (1382, 120), (1402, 76), (1458, 68), (1510, 124)],
            },
            width=12,
            chunk=8,
            max_steps=140,
            max_wall_s=45.0,
            jobs=jobs,
        )
        actions = _append(actions, act)

        for b_name, b_count, b_wps in dam_legs_post5:
            state, actions = _ensure_sponge_turtle(state, actions)
            state, act, _ = run_segment(
                state,
                b_name,
                {
                    "mode": "swim",
                    "goal_type": "dam_bombs",
                    "target_bombs": b_count,
                    "allowed_area": 1,
                    "allowed_room": 125,
                    "min_alive": 4,
                    "hp_weight": 2.0,
                    "dist_weight": 2.0,
                    "wps": b_wps,
                },
                width=12,
                chunk=8,
                max_steps=180,
                max_wall_s=45.0,
                jobs=jobs,
            )
            actions = _append(actions, act)

        # Wait through Dam-cleared cutscene into Area 3 Overworld (area==2, room==26)
        state, act, ram = settle_state(
            state,
            max_frames=1000,
            stop_fn=lambda r: int(r[ADDR_AREA]) == 2 and int(r[ADDR_ROOM]) == 26 and int(r[ADDR_MODE_59]) == 2,
        )
        actions = _append(actions, act)
        state, act2, ram = settle_state(state, max_frames=30, min_frames=20)
        actions = _append(actions, act2)
        save_checkpoint("a2_dam", state, actions, ram)

    return state, actions


