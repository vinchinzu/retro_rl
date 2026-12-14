"""Segment runner & Clean natural-entry verifier for Toys: Let the Toy Wars Begin! (SNES).

Uses ``retro_harness.segments`` (``SegmentStore``, ``run_policy``) to build, chain,
and verify Clean segments from cold power-on (``retro.State.NONE``) through complete
Camera 1 destruction (``cams_destroyed == 1``, ``cam_status[0] == 3``):

1. ``00_boot`` — Cold power-on to settled unpaused Level 1 (``Stage1``).
2. ``01_cam1_approach`` — WRAM tilemap A* navigation to Camera 1 lower corridor perimeter.
3. ``02_cam1_lower_guards`` — Clear all 3 outer Jeep guards in Camera 1's lower corridor.
4. ``03_cam1_upper_nav`` — WRAM A* wrap around the glass wall into Camera 1's safe upper bay.
5. ``04_cam1_upper_guards`` — ``BaySniperPolicy`` clears the 2 upper-bay Jeeps (``cam_status: 0 -> 1``).
6. ``05_cam1_tanks`` — ``TankKitePolicy`` destroys all 3 inner green tanks (``cam_status: 1 -> 2``).
7. ``06_cam1_minigame`` — ``WaterSprayPolicy`` disables Camera 1 and returns to Level 1 (``cams_destroyed == 1``).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from retro_harness.repo import ensure_import_paths

ensure_import_paths()

import numpy as np
import stable_retro as retro

from retro_harness.env import add_custom_integrations, make_env, reset_obs
from retro_harness.segment_runner import configure_headless, save_rgb_png
from retro_harness.segments import SegmentStore, run_policy
from toys.flight import ADDR_FLIGHT_COMPLETE, LEVEL4_MAP_PTR
from toys.menus import boot_to_stage1_script
from toys.paths import GAME, GAME_DIR, RECORDINGS_DIR, ROMS_DIR
from toys.policy import (
    BaySniperParams,
    BaySniperPolicy,
    CombatParams,
    DefenderCombatPolicy,
    GuideNavPolicy,
    NavParams,
    TankKiteParams,
    TankKitePolicy,
    WaterSprayPolicy,
    snapshot_dict,
)
from toys.ram import (
    ADDR_MAP_PTR_BANK,
    ADDR_MAP_PTR_LO,
    HDL_TANK_GUARD,
    LEVEL1_CAMERA_PERIMETERS,
    build_camera_hazard_grid_16,
    extract_solid_grid_16,
    get_wram,
    load_rom_bytes,
    plan_path,
    read_minigame_snapshot,
    read_snapshot,
    scan_entities,
    u8,
    u16,
)

CAM1_SEGMENTS: tuple[str, ...] = (
    "00_boot",
    "01_cam1_approach",
    "02_cam1_lower_guards",
    "03_cam1_upper_nav",
    "04_cam1_upper_guards",
    "05_cam1_tanks",
    "06_cam1_minigame",
)

LEVEL1_SEGMENTS: tuple[str, ...] = (
    *CAM1_SEGMENTS,
    "07_cam3_refill",
    "08_cam3_approach",
    "09_cam3_lower_guards",
    "10_cam3_bay_nav",
    "11_cam3_bay_guards",
    "12_cam3_tanks",
    "13_cam3_minigame",
    "14_cam5_refill",
    "15_cam5_approach",
    "16_cam5_lower_guards",
    "17_cam5_bay_nav",
    "18_cam5_bay_guards",
    "19_cam5_tanks",
    "20_cam5_minigame",
    "21_cam2_approach",
    "21b_cam2_refill",
    "21c_cam2_pos",
    "22_cam2_lower_guards",
    "24_cam2_bay_guards",
    "25_cam2_tanks",
    "26_cam2_minigame",
    "27_cam4_approach",
    "28_cam4_upper_guards",
    "29_cam4_bay_guards",
    "30_cam4_tanks",
    "31_cam4_minigame",
    "32_cam6_refill",
    "33_cam6_upper_guards",
    "34_cam6_bay_guards",
    "35_cam6_tanks",
    "36_cam6_minigame",
    "37_level1_exit",
)

LEVEL2_MAP_PTR: tuple[int, int] = (0x9D, 0xC472)

LEVEL2_SEGMENTS: tuple[str, ...] = (
    *LEVEL1_SEGMENTS,
    "38_l2_c0_approach",
    "39_l2_c0_guards",
    "40a_l2_c0_tanks_r",
    "40b_l2_c0_nav_l",
    "40c_l2_c0_tanks_l",
    "41_l2_c0_minigame",
    "42_l2_c1_approach",
    "43a_l2_c1_heli",
    "43b1_l2_c1_left_pt",
    "43b1b_l2_1up1",
    "43b1c_l2_ret_c1",
    "43b2a_l2_c1_top_jeep",
    "43c_l2_c1_1up2",
    "43d1_l2_c1_right_pt",
    "43d2_l2_c1_bot_jeep",
    "44a_l2_c1_tank_1",
    "44b_l2_c1_nav_2",
    "44c_l2_c1_tank_2",
    "45_l2_c1_minigame",
    "46_l2_c2_approach",
    "46b_l2_c2_refill",
    "47a_l2_c2_left_pt",
    "47b_l2_c2_heli",
    "47c_l2_c2_nav_r",
    "47d_l2_c2_right_pt",
    "47d2_l2_c2_hp",
    "47d3_l2_c2_back",
    "47e1_l2_c2_pogo",
    "47e2a_l2_c2_jeep1",
    "47e2b1_l2_c2_nav_l",
    "47e2b2_l2_c2_jeep2",
    "48a_l2_c2_tank_1",
    "48b_l2_c2_nav_2",
    "48c_l2_c2_tank_2",
    "49_l2_c2_minigame",
    "50_l2_c3_refill",
    "51a_l2_c3_left_pt",
    "51b1_l2_c3_left_pogo",
    "51b2_l2_c3_heli",
    "51b3_l2_c3_right_pogo",
    "51b4_l2_c3_jeep1",
    "51b5_l2_c3_jeep2",
    "52a_l2_c3_tank_l",
    "52b_l2_c3_tank_c",
    "52c_l2_c3_tank_r",
    "53_l2_c3_minigame",
    "53b_l2_1up3",
    "54_l2_exit",
)

LEVEL3_MAP_PTR: tuple[int, int] = (0x82, 0xDC19)
ENDING_MAP_PTR: tuple[int, int] = (0x80, 0xD344)

LEVEL3_SEGMENTS: tuple[str, ...] = (
    *LEVEL2_SEGMENTS,
    "55a_l3_c0_left",
    "55b_l3_c0_nav_r",
    "55c1_l3_c0_heli",
    "55c2a_l3_c0_pogo",
    "55c2b_l3_c0_bay_r",
    "55c2c_l3_c0_gunner",
    "55d_l3_c0_tanks",
    "55e_l3_c0_minigame",
    "56a1_l3_hp_top",
    "56a2_l3_c1_approach",
    "56b1_l3_c1_gunner",
    "56b2a_l3_c1_nav_low",
    "56b2b_l3_c1_left",
    "56b3a_l3_c1_jeep",
    "56b3c0_l3_c1_nav_mid",
    "56b3c1_l3_c1_wbomb",
    "56b3c2_l3_c1_pogo_bal",
    "56b4_l3_c1_ptanks",
    "56c1_l3_c1_nav_l",
    "56c2a_l3_c1_tanks_l",
    "56c2b_l3_c1_nav_r",
    "56c2c_l3_c1_tank_r",
    "56d_l3_c1_minigame",
    "57a_l3_c1_post_hp",
    "57b_l3_to_corridor",
    "57c1_l3_corr_a",
    "57c2_l3_corr_b",
    "57c3a_l3_corr_c",
    "57c3b_l3_corr_d",
    "58a_l3_c2_approach",
    "58b1_l3_c2_gunner",
    "58b2_l3_c2_hp",
    "58c0_l3_c2_nav_l",
    "58c1a_l3_c2_jeep",
    "58c1b1_l3_c2_bal",
    "58c2a_l3_c2_pack1",
    "58c2b0_l3_c2_pull_l",
    "58c2b_l3_c2_heli",
    "58c2c_l3_c2_jeep",
    "58c2d_l3_c2_bot",
    "58d1_l3_c2_nav_pole",
    "58d2_l3_c2_minigame",
    "59a0_l3_c2_exit",
    "59a_l3_1up1",
    "59b1_l3_c3_hp1",
    "59b2_l3_c3_hp",
    "59b3_l3_c3_approach",
    "59c1a_l3_c3_r_wb",
    "59c1b_l3_c3_bot2",
    "59c1c0_l3_c3_nav_l",
    "59c1c_l3_c3_l_wb",
    "59c2a_l3_c3_d1",
    "59c2b_l3_c3_outer",
    "59d_l3_c3_tanks",
    "59e_l3_c3_minigame",
    "59f_l3_c3_hp",
    "60a1_l3_c4_approach",
    "60a2_l3_c4_gunner",
    "60b1_l3_c4_nav_l",
    "60b2a_l3_c4_left4",
    "60b2b_l3_c4_ptank",
    "60c1_l3_c4_nav_r",
    "60c2a1_l3_c4_bot1",
    "60c2a2_l3_c4_bot2",
    "60c2b_l3_c4_jeeps",
    "60d_l3_c4_tanks",
    "60e_l3_c4_minigame",
    "60f_l3_c4_pickups",
    "61a_l3_c5_approach",
    "61a2_l3_c5_refill",
    "61b1_l3_c5_gunner",
    "61b2_l3_c5_left",
    "61b3a_l3_c5_nav_rt",
    "61b3b1_l3_c5_rt_bot1",
    "61b3b2_l3_c5_up",
    "61b3b3_l3_c5_tk_air",
    "61b3b4_l3_c5_dcp42",
    "61b3b5_l3_c5_tk_gnd",
    "61b3b6_l3_c5_tk_gnd",
    "61b3b7_l3_c5_tk_gnd",
    "61b3b8_l3_c5_tk_gnd",
    "61b3b9_l3_c5_tk_gnd",
    "61b3b10_l3_c5_tk_gnd",
    "61b3b11_l3_c5_tk_gnd",
    "61b3b12_l3_c5_dcp42",
    "61c1_l3_c5_nav_l",
    "61c2_l3_c5_tanks",
    "61d_l3_c5_minigame",
    "61e_l3_exit",
)

FULL_GAME_SEGMENTS: tuple[str, ...] = (
    *LEVEL3_SEGMENTS,
    "62a_l4_leg1",
    "62b_l4_leg2",
    "62c_l4_leg3",
    "62d_l4_leg4",
    "62e_l4_leg5",
    "62f_l4_leg6",
    "62g_l4_leg7",
    "62h_l4_leg8",
    "62i_l4_finish",
    "63_ending",
)


def _find_rom() -> Path:
    candidates = sorted(ROMS_DIR.glob("*.smc")) + sorted(ROMS_DIR.glob("*.sfc"))
    if not candidates:
        raise FileNotFoundError(f"No ROM found under {ROMS_DIR}; run scripts/setup_rom.py first")
    return candidates[0]


def _make_retro_env() -> Any:
    add_custom_integrations(GAME_DIR)
    env = make_env(game=GAME, state=retro.State.NONE, game_dir=GAME_DIR, render_mode=None)
    reset_obs(env)
    return env


def run_boot_segment(env: Any, store: SegmentStore) -> tuple[bytes, dict[str, Any]]:
    """Run Clean cold power-on boot to Level 1 from a fresh single-reset env."""
    actions = np.stack([np.asarray(fa.action, dtype=np.int8) for fa in boot_to_stage1_script()])
    for row in actions:
        env.em.set_button_mask(row)
        env.em.step()
    end_state = env.em.get_state()
    snap = read_snapshot(get_wram(env))
    assert snap.in_gameplay, f"Boot did not enter gameplay: {snap}"
    meta = {"stage": "Level 1: The Toy Factory", "snapshot": snapshot_dict(get_wram(env))}
    store.save("00_boot", actions, end_state, meta=meta)
    return end_state, meta


def run_nav_segment(
    env: Any,
    store: SegmentStore,
    seg_name: str,
    start_state: bytes,
    walk_grid: np.ndarray,
    goal: tuple[int, int],
    *,
    nav_params: NavParams,
    goal_tol: float = 48.0,
    max_frames: int = 2200,
    stall_frames: int = 300,
) -> tuple[bool, bytes]:
    """Run WRAM A* waypoint navigation from ``start_state`` to ``goal``."""
    env.em.set_state(start_state)
    snap0 = read_snapshot(get_wram(env))
    guide = plan_path(walk_grid, (snap0.x, snap0.y), goal)
    if guide is None:
        raise RuntimeError(f"A* failed to find path from {(snap0.x, snap0.y)} to {goal}")

    policy = GuideNavPolicy(guide, nav_params, solid_grid=walk_grid)
    init_lives = snap0.lives

    def eval_fn(ram: bytes, frame: int, ctx: Any) -> tuple[float, bool, bool]:
        s = read_snapshot(ram)
        if s.lives < init_lives or s.power == 0:
            return -1e6, False, True
        dist_goal = float(abs(s.x - goal[0]) + abs(s.y - goal[1]))
        prog = guide.progress_score(float(s.x), float(s.y))
        return prog - 0.05 * dist_goal, dist_goal <= goal_tol, False

    res = run_policy(
        env,
        start_state,
        policy,
        eval_fn,
        max_frames=max_frames,
        stall_frames=stall_frames,
        failure_pack_dir=RECORDINGS_DIR / "failure_packs" / seg_name,
        snapshot_fn=snapshot_dict,
        capture_rgb=True,
    )
    snap_end = snapshot_dict(get_wram(env))
    print(f"[{seg_name}] done={res.done} reason={res.reason} frames={res.frames} snap={snap_end}")
    if res.done:
        store.save(seg_name, res.actions, res.end_state, meta={"goal": list(goal), "snapshot": snap_end})
        save_rgb_png(env.em.get_screen(), RECORDINGS_DIR / f"seg_{seg_name}.png")
    return res.done, res.end_state


def run_cam1_lower_guards(
    env: Any,
    store: SegmentStore,
    start_state: bytes,
    solid_grid: np.ndarray,
    *,
    target_defenders: int = 5,
) -> tuple[bool, bytes]:
    """Clear all 3 outer Jeep guards patrolling Camera 1's lower corridor (``def0: 8 -> 5``)."""
    env.em.set_state(start_state)
    snap0 = read_snapshot(get_wram(env))
    init_lives = snap0.lives
    init_def = snap0.cam_defenders[0]
    haz = build_camera_hazard_grid_16(solid_grid.shape, cam_status=snap0.cam_status, diamond_radius=216)

    policy = DefenderCombatPolicy(
        cam_index=0,
        patrol_anchor=LEVEL1_CAMERA_PERIMETERS[0],
        params=CombatParams(
            aim_y_offset=16, min_dx=58, max_dx=98, y_tol=8, lead_frames=12.0,
            dodge_dist=44, bomb_dodge_dist=52, fire_period=5,
        ),
        solid_grid=solid_grid,
        hazard_grid=haz,
        patrol_anchors=((1900, 320), (2180, 320)),
    )

    def eval_fn(ram: bytes, frame: int, ctx: Any) -> tuple[float, bool, bool]:
        s = read_snapshot(ram)
        if s.lives < init_lives or s.power == 0:
            return -1e6, False, True
        kills = init_def - s.cam_defenders[0]
        dmg = max((max(0, 10 - e.hp) for e in scan_entities(ram) if e.is_camera_defender and e.cam_index == 0), default=0)
        return float(kills * 1000) + float(dmg * 10), (s.cam_defenders[0] <= target_defenders), False

    res = run_policy(
        env,
        start_state,
        policy,
        eval_fn,
        max_frames=4000,
        stall_frames=1200,
        failure_pack_dir=RECORDINGS_DIR / "failure_packs" / "02_cam1_lower_guards",
        snapshot_fn=snapshot_dict,
        capture_rgb=True,
    )
    snap_end = snapshot_dict(get_wram(env))
    print(f"[02_cam1_lower_guards] done={res.done} reason={res.reason} frames={res.frames} snap={snap_end}")
    if res.done:
        store.save("02_cam1_lower_guards", res.actions, res.end_state, meta={"snapshot": snap_end})
        save_rgb_png(env.em.get_screen(), RECORDINGS_DIR / "seg_02_cam1_lower_guards.png")
    return res.done, res.end_state


def run_cam1_upper_guards(env: Any, store: SegmentStore, start_state: bytes) -> tuple[bool, bytes]:
    """Snipe the 2 upper-bay outer Jeep guards until Camera 1's inner tanks wake (``cam_status: 0 -> 1``)."""
    env.em.set_state(start_state)
    snap0 = read_snapshot(get_wram(env))
    init_lives = snap0.lives
    init_def = snap0.cam_defenders[0]
    policy = BaySniperPolicy(cam_index=0, params=BaySniperParams())

    def eval_fn(ram: bytes, frame: int, ctx: Any) -> tuple[float, bool, bool]:
        s = read_snapshot(ram)
        if s.lives < init_lives or s.power == 0:
            return -1e6, False, True
        kills = init_def - s.cam_defenders[0]
        dmg = max((max(0, 10 - e.hp) for e in scan_entities(ram) if e.is_camera_defender and e.cam_index == 0), default=0)
        return float(kills * 1000) + float(dmg * 10), (s.cam_status[0] >= 1), False

    res = run_policy(
        env,
        start_state,
        policy,
        eval_fn,
        max_frames=2500,
        stall_frames=1200,
        failure_pack_dir=RECORDINGS_DIR / "failure_packs" / "04_cam1_upper_guards",
        snapshot_fn=snapshot_dict,
        capture_rgb=True,
    )
    snap_end = snapshot_dict(get_wram(env))
    print(f"[04_cam1_upper_guards] done={res.done} reason={res.reason} frames={res.frames} snap={snap_end}")
    if res.done:
        store.save("04_cam1_upper_guards", res.actions, res.end_state, meta={"snapshot": snap_end})
        save_rgb_png(env.em.get_screen(), RECORDINGS_DIR / "seg_04_cam1_upper_guards.png")
    return res.done, res.end_state


def run_cam1_tanks(env: Any, store: SegmentStore, start_state: bytes) -> tuple[bool, bytes]:
    """Kite and destroy all 3 activated inner green tanks (``def0: 3 -> 0``, ``cam_status: 1 -> 2``)."""
    env.em.set_state(start_state)
    snap0 = read_snapshot(get_wram(env))
    init_lives = snap0.lives
    init_def = snap0.cam_defenders[0]
    policy = TankKitePolicy(cam_index=0, params=TankKiteParams())

    def eval_fn(ram: bytes, frame: int, ctx: Any) -> tuple[float, bool, bool]:
        s = read_snapshot(ram)
        if s.lives < init_lives or s.power == 0:
            return -1e6, False, True
        kills = init_def - s.cam_defenders[0]
        dmg = max(
            (max(0, 10 - e.hp) for e in scan_entities(ram) if e.handler == HDL_TANK_GUARD and e.cam_index == 0),
            default=0,
        )
        return float(kills * 1000) + float(dmg * 10), (s.cam_defenders[0] == 0 and s.cam_status[0] >= 2), False

    res = run_policy(
        env,
        start_state,
        policy,
        eval_fn,
        max_frames=3500,
        stall_frames=1000,
        failure_pack_dir=RECORDINGS_DIR / "failure_packs" / "05_cam1_tanks",
        snapshot_fn=snapshot_dict,
        capture_rgb=True,
    )
    snap_end = snapshot_dict(get_wram(env))
    print(f"[05_cam1_tanks] done={res.done} reason={res.reason} frames={res.frames} snap={snap_end}")
    if res.done:
        store.save("05_cam1_tanks", res.actions, res.end_state, meta={"snapshot": snap_end})
        save_rgb_png(env.em.get_screen(), RECORDINGS_DIR / "seg_05_cam1_tanks.png")
    return res.done, res.end_state


def run_cam1_minigame(env: Any, store: SegmentStore, start_state: bytes) -> tuple[bool, bytes]:
    """Walk into Camera 1 pole, complete water-spray confrontation, and settle back in Level 1."""
    env.em.set_state(start_state)
    snap0 = read_snapshot(get_wram(env))
    init_lives = snap0.lives
    policy = WaterSprayPolicy(cam_index=0)
    post_win_frames = [0]

    def eval_fn(ram: bytes, frame: int, ctx: Any) -> tuple[float, bool, bool]:
        s = read_snapshot(ram)
        mg = read_minigame_snapshot(ram)
        if s.lives < init_lives or s.power == 0:
            return -1e6, False, True
        if s.cams_destroyed >= 1 and s.cam_status[0] == 3 and not mg.active:
            post_win_frames[0] += 1
            return 10000.0 + float(post_win_frames[0]), post_win_frames[0] >= 40, False
        if mg.active:
            prog = 2000.0 + float(144 - mg.camera_alive) * 20.0 + float(3 - mg.shutter) * 50.0
            return prog, False, False
        dist = float(abs(s.x - policy.pole_target[0]) + abs(s.y - policy.pole_target[1]))
        return max(0.0, 500.0 - dist), False, False

    res = run_policy(
        env,
        start_state,
        policy,
        eval_fn,
        max_frames=1000,
        stall_frames=400,
        failure_pack_dir=RECORDINGS_DIR / "failure_packs" / "06_cam1_minigame",
        snapshot_fn=snapshot_dict,
        capture_rgb=True,
    )
    snap_end = snapshot_dict(get_wram(env))
    print(f"[06_cam1_minigame] done={res.done} reason={res.reason} frames={res.frames} snap={snap_end}")
    if res.done:
        store.save("06_cam1_minigame", res.actions, res.end_state, meta={"snapshot": snap_end})
        save_rgb_png(env.em.get_screen(), RECORDINGS_DIR / "seg_06_cam1_minigame.png")
    return res.done, res.end_state


def verify_chained_from_cold_reset(store: SegmentStore, seg_names: list[str]) -> dict[str, Any]:
    """Replay concatenated segment actions from cold power-on (M5/M6 Clean verification)."""
    tape = store.chain_actions(seg_names)
    env = _make_retro_env()
    try:
        for row in tape:
            env.em.set_button_mask(row)
            env.em.step()
        wram = get_wram(env)
        snap = snapshot_dict(wram)
        snap["map_ptr"] = [u8(wram, ADDR_MAP_PTR_BANK), u16(wram, ADDR_MAP_PTR_LO)]
        snap["flight_complete"] = u16(wram, ADDR_FLIGHT_COMPLETE)
        save_rgb_png(env.em.get_screen(), RECORDINGS_DIR / "chained_verify.png")
        print(f"[CHAINED CLEAN VERIFY] segments={len(seg_names)} frames={len(tape)} final={snap}")
        return snap
    finally:
        env.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Build & verify Clean segments for Toys (SNES).")
    parser.add_argument(
        "--kills",
        type=int,
        default=8,
        help="Target Camera 1 kills (1..3=lower guards only, 8=full Camera 1 + water-spray minigame, default: 8)",
    )
    parser.add_argument("--build-dir", type=Path, default=RECORDINGS_DIR / "segments", help="SegmentStore directory")
    parser.add_argument("--skip-verify", action="store_true", help="Skip cold-reset chained replay verification")
    parser.add_argument(
        "--verify-level1",
        action="store_true",
        help="Verify full 39-segment Clean cold-boot Level 1 -> Level 2 replay from existing SegmentStore",
    )
    parser.add_argument(
        "--verify-level2",
        action="store_true",
        help="Verify full 87-segment Clean cold-boot Level 1 + Level 2 -> Level 3 replay from existing SegmentStore",
    )
    parser.add_argument(
        "--verify-level3",
        action="store_true",
        help="Verify full 176-segment Clean cold-boot Levels 1-3 -> Level 4 (Manhattan Model) live replay",
    )
    parser.add_argument(
        "--verify-full",
        action="store_true",
        help="Verify full 186-segment Clean cold-boot playthrough (Levels 1-4 -> Ending/Credits, M8)",
    )
    args = parser.parse_args()

    configure_headless()
    store = SegmentStore(args.build_dir)
    if args.verify_level1:
        final = verify_chained_from_cold_reset(store, list(LEVEL1_SEGMENTS))
        mp = tuple(final["map_ptr"])
        if mp != LEVEL2_MAP_PTR or final["cams_total"] != 4 or final["paused"] or final["lives"] < 1:
            print(f"ERROR: chained Level 1 -> Level 2 replay failed! final={final}")
            return 1
        print("VERIFIED: Clean cold-boot Level 1 clear -> Level 2 (The Cafeteria) live!")
        return 0
    if args.verify_level2:
        final = verify_chained_from_cold_reset(store, list(LEVEL2_SEGMENTS))
        mp = tuple(final["map_ptr"])
        if mp != LEVEL3_MAP_PTR or final["cams_total"] != 6 or final["paused"] or final["lives"] < 1 or final["power"] < 1:
            print(f"ERROR: chained Level 1 + Level 2 -> Level 3 replay failed! final={final}")
            return 1
        print("VERIFIED: Clean cold-boot Level 1 + Level 2 clear -> Level 3 (The Warehouse) live!")
        return 0
    if args.verify_level3:
        final = verify_chained_from_cold_reset(store, list(LEVEL3_SEGMENTS))
        mp = tuple(final["map_ptr"])
        if mp != LEVEL4_MAP_PTR or final["paused"] or final["lives"] < 1 or final["power"] < 1:
            print(f"ERROR: chained Levels 1-3 -> Level 4 replay failed! final={final}")
            return 1
        print("VERIFIED: Clean cold-boot Levels 1-3 clear -> Level 4 (The Manhattan Model) live!")
        return 0
    if args.verify_full:
        final = verify_chained_from_cold_reset(store, list(FULL_GAME_SEGMENTS))
        mp = tuple(final["map_ptr"])
        if mp != ENDING_MAP_PTR or final["flight_complete"] < 14 or final["lives"] < 1:
            print(f"ERROR: chained full-game cold-boot replay failed! final={final}")
            return 1
        print("VERIFIED: Clean cold-boot FULL GAME CLEAR (Levels 1-4 -> Command Center Shutdown & Ending, M8)!")
        return 0

    rom_bytes = load_rom_bytes(_find_rom())
    env = _make_retro_env()
    built: list[str] = []
    try:
        st_boot, _ = run_boot_segment(env, store)
        built.append("00_boot")
        env.em.set_state(st_boot)
        solid_grid = extract_solid_grid_16(get_wram(env), rom_bytes)
        snap0 = read_snapshot(get_wram(env))

        ok, st_cam1 = run_nav_segment(
            env, store, "01_cam1_approach", st_boot, solid_grid, LEVEL1_CAMERA_PERIMETERS[0],
            nav_params=NavParams(waypoint_tol=18.0, deadzone=6.0, dodge_radius=36.0, bomb_dodge_radius=52.0, goal_bias=0.55),
            goal_tol=48.0, max_frames=2000, stall_frames=300,
        )
        if not ok:
            return 1
        built.append("01_cam1_approach")

        low_target = max(5, 8 - args.kills)
        ok, st_low = run_cam1_lower_guards(env, store, st_cam1, solid_grid, target_defenders=low_target)
        if not ok:
            return 1
        built.append("02_cam1_lower_guards")

        if args.kills > 3:
            haz_low = build_camera_hazard_grid_16(solid_grid.shape, cam_status=snap0.cam_status, diamond_radius=216)
            ok, st_up = run_nav_segment(
                env, store, "03_cam1_upper_nav", st_low, solid_grid | haz_low, (1890, 168),
                nav_params=NavParams(waypoint_tol=18.0, deadzone=6.0, dodge_radius=36.0, bomb_dodge_radius=50.0, goal_bias=0.65),
                goal_tol=32.0, max_frames=1500, stall_frames=300,
            )
            if not ok:
                return 1
            built.append("03_cam1_upper_nav")

            ok, st_tanks = run_cam1_upper_guards(env, store, st_up)
            if not ok:
                return 1
            built.append("04_cam1_upper_guards")

            ok, st_unlocked = run_cam1_tanks(env, store, st_tanks)
            if not ok:
                return 1
            built.append("05_cam1_tanks")

            ok, _ = run_cam1_minigame(env, store, st_unlocked)
            if not ok:
                return 1
            built.append("06_cam1_minigame")
    finally:
        env.close()

    if not args.skip_verify:
        final = verify_chained_from_cold_reset(store, built)
        if args.kills >= 8:
            if final["cams_destroyed"] < 1 or final["cam_status"][0] != 3:
                print("ERROR: chained replay did not destroy Camera 1!")
                return 1
        elif final["cam_defenders"][0] > 8 - args.kills:
            print("ERROR: chained replay diverged from kill target!")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
