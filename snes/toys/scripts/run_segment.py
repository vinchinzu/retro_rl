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
    """Replay concatenated segment actions from cold power-on (M5 Clean verification)."""
    tape = store.chain_actions(seg_names)
    env = _make_retro_env()
    try:
        for row in tape:
            env.em.set_button_mask(row)
            env.em.step()
        snap = snapshot_dict(get_wram(env))
        save_rgb_png(env.em.get_screen(), RECORDINGS_DIR / "chained_verify.png")
        print(f"[CHAINED CLEAN VERIFY] segments={seg_names} frames={len(tape)} final={snap}")
        return snap
    finally:
        env.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Build & verify Clean Level 1 segments for Toys (SNES).")
    parser.add_argument(
        "--kills",
        type=int,
        default=8,
        help="Target Camera 1 kills (1..3=lower guards only, 8=full Camera 1 + water-spray minigame, default: 8)",
    )
    parser.add_argument("--build-dir", type=Path, default=RECORDINGS_DIR / "segments", help="SegmentStore directory")
    parser.add_argument("--skip-verify", action="store_true", help="Skip cold-reset chained replay verification")
    args = parser.parse_args()

    configure_headless()
    rom_bytes = load_rom_bytes(_find_rom())
    store = SegmentStore(args.build_dir)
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
