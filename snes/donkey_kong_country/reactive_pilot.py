"""Token-first reactive pilot for Donkey Kong Country (SNES, World 3-2 Tree Top Town).

Demonstrates ``retro_harness.segments`` (``SegmentStore``, ``run_policy``, ``FailurePack``)
and ``retro_harness.search`` (``SnesFastFactory``, ``race_params``, ``policy_beam_search``)
with a compact WRAM-reactive policy instead of blind chord-only beam search.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from donkey_kong_country.route_builder import (
    BUILD_DIR,
    GAME,
    ROM_PATH,
    ROOT,
    dkc_snapshot,
    list_objects,
    record_ow_move_and_enter,
    record_wait_overworld,
    s16,
    u16,
)
from retro_harness.search import SnesFastFactory, chord, policy_beam_search, race_params
from retro_harness.segments import SegmentStore, run_policy

# Verified WRAM addresses (bank $7E, USA v1.0)
ADDR_LEVEL_ID = 0x003E
ADDR_EXIT_TARGET = 0x0040
ADDR_CAM_X = 0x00BE
ADDR_STAGE_CLEARED = 0x0527
ADDR_ACTIVE_KONG = 0x056F
ADDR_LIVES = 0x0575
ADDR_PARTNER = 0x0579
ADDR_OBJ_X = 0x0B19
ADDR_OBJ_Y = 0x0BC1
ADDR_OBJ_TYPE = 0x0D45
ADDR_OBJ_VX = 0x0E89
ADDR_OBJ_VY = 0x0EF1
ADDR_OBJ_ACT = 0x10D1
ADDR_BONUS_TIMER = 0x13F3

GROUNDED_VY = -768  # 0xFD00 (-3.0 px/f floor snap, verified for DK & Diddy)
TYPE_TIRE = 31
TYPE_BARREL_CANNON = 56
TYPE_NECKY = 79


def _kong_state(ram: bytes | memoryview) -> tuple[int, int, int, int, int, int]:
    slot = 2 if int(ram[ADDR_ACTIVE_KONG]) == 2 else 1
    off = 2 * slot
    return (
        u16(ram, ADDR_OBJ_X + off),
        u16(ram, ADDR_OBJ_Y + off),
        s16(ram, ADDR_OBJ_VX + off),
        s16(ram, ADDR_OBJ_VY + off),
        int(ram[ADDR_OBJ_ACT + off]),
        int(ram[ADDR_PARTNER]),
    )


def dkc_runner_policy(ram: bytes | memoryview, frame: int, ctx: dict[str, Any] | None = None) -> str:
    """Compact WRAM-reactive DKC horizontal runner + barrel/warp helper."""
    cfg = ctx or {}
    px, py, vx, vy, _act, partner = _kong_state(ram)
    grounded = vy == GROUNDED_VY

    # Optional W3-2 start warp-barrel maneuver at x=480 (Necky -> hidden tire -> warp barrel)
    if cfg.get("warp_mode") and u16(ram, ADDR_CAM_X) < 1000 and px < 560:
        jump_x = int(cfg.get("warp_jump_x", 340))
        steer_x = int(cfg.get("warp_steer_x", 480))
        tire_y = int(cfg.get("tire_press_y", 292))
        if frame < 22:
            return "R+Y"
        if frame < 42:
            return "R+Y+B"
        if py > 245:
            # Above hidden tire (480, 272): release B while rising, fresh-press B on descent for super-bounce!
            want_b = (vy < 0 and py <= tire_y) or (vy > 1200)
            b_str = "+B" if want_b else ""
            if px < steer_x - 3:
                return f"R{b_str}"
            if px > steer_x + 3:
                return f"L{b_str}"
            return "B" if want_b else "-"
        if py > 170:
            if px < steer_x - 3:
                return "R+B"
            if px > steer_x + 3:
                return "L+B"
            return "B"
        if px >= jump_x:
            return "R+Y+B"
        return "R+Y"

    # Scan active SoA object slots (3..23) for barrels, tires, and hostile sprites ahead
    near_barrel = False
    near_hazard = False
    enemy_jump_dx = int(cfg.get("enemy_jump_dx", 62))
    for i in range(3, 24):
        t = u16(ram, ADDR_OBJ_TYPE + 2 * i)
        if t == 0:
            continue
        ox = u16(ram, ADDR_OBJ_X + 2 * i)
        oy = u16(ram, ADDR_OBJ_Y + 2 * i)
        dx = ox - px
        dy = oy - py
        if t == TYPE_BARREL_CANNON and abs(dx) <= 12 and abs(dy) <= 12:
            near_barrel = True
            break
        if t not in (TYPE_BARREL_CANNON, TYPE_TIRE) and 8 <= dx <= enemy_jump_dx and -24 <= dy <= 44:
            near_hazard = True

    # Stationary inside a barrel cannon (note: partner bit 8 stays set during cannon flight,
    # so only fire when nearly stationary inside the barrel; steer right during flight!)
    in_barrel = near_barrel and abs(vx) < 64 and abs(vy) < 64
    if in_barrel:
        period = int(cfg.get("barrel_period", 10))
        return "B" if (frame % period) < 2 else "-"
    if (partner & 8) != 0:
        return "R+Y"

    # Trigger jump over enemy ahead or unexpected ledge drop (coyote roll-jump)
    if grounded and near_hazard:
        return "R+Y+B"
    if not grounded and vy > 0:
        return "R+Y+B"
    if not grounded and vy < -950 and py < int(cfg.get("drop_jump_y", 92)):
        return "R+Y+B"
    return "R+Y"


def _dkc_eval_core(ram: bytes | memoryview, frame: int, ctx: dict[str, Any]) -> tuple[float, Any, bool, bool]:
    lid = int(ram[ADDR_LEVEL_ID])
    exit_tgt = int(ram[ADDR_EXIT_TARGET])
    lives = int(ram[ADDR_LIVES])
    partner = int(ram[ADDR_PARTNER])
    cam_x = u16(ram, ADDR_CAM_X)
    px, py, _vx, _vy, act, _ = _kong_state(ram)

    if lives < ctx["start_lives"] or partner == 2 or (partner == 0 and act == 0x10):
        return -1e9, None, False, True
    if py > 60000:  # Fell off bottom of level (u16 wrap)
        return -1e9, None, False, True

    target_lid = ctx["level_id"]
    if int(ram[ADDR_BONUS_TIMER]) != 0:
        return -1e9, None, False, True
    if int(ram[ADDR_STAGE_CLEARED]) != 0:
        if exit_tgt != 0:
            return 1e7 - frame, ("DONE",), True, False
        return -1e9, None, False, True

    # Warp room reached (different level_id, stage not cleared, not a timed bonus room)
    warp_bonus = 0.0
    if lid != target_lid:
        if not ctx.get("allow_warp", True):
            return -1e9, None, False, True
        warp_bonus = 6000.0

    score = float(cam_x) + warp_bonus + (120.0 if partner >= 1 else 0.0) - frame * 0.02
    if ctx.get("warp_mode") and lid == target_lid and cam_x < 1000:
        # Guide toward Necky -> Tire -> Warp Barrel stack at (480, 448)
        score += float(py) * 3.0 - abs(px - 480) * 0.5
    bucket = (lid, cam_x // 40, py // 40, 1 if partner >= 1 else 0)
    return score, bucket, False, False


def eval_w3_2_policy(ram: bytes, frame: int, ctx: dict[str, Any]) -> tuple[float, bool, bool]:
    score, _bucket, done, dead = _dkc_eval_core(ram, frame, ctx)
    return score, done, dead


def eval_w3_2_beam(ram: bytes, frame: int, ctx: dict[str, Any]) -> tuple[float, Any, bool, bool]:
    return _dkc_eval_core(ram, frame, ctx)


def _make_render_fn():
    """Lazy stable-retro renderer for FailurePack PNG capture."""
    os.environ.setdefault("PYGLET_HEADLESS", "1")
    cache: dict[str, Any] = {}

    def _render(state_bytes: bytes) -> np.ndarray | None:
        if "env" not in cache:
            import stable_retro as retro
            from retro_harness.env import make_env

            env_r = make_env(game=GAME, state=retro.State.NONE, game_dir=ROOT, render_mode="rgb_array")
            env_r.reset()
            cache["env"] = env_r
        env_r = cache["env"]
        if not env_r.em.set_state(state_bytes):
            return None
        frame = env_r.em.get_screen()
        if frame is None or frame.max() == 0:
            env_r.step(np.zeros(12, dtype=np.int8))
            frame = env_r.em.get_screen()
        return frame

    def _close() -> None:
        if "env" in cache:
            cache["env"].close()
            cache.clear()

    return _render, _close


def _warp_trial_rollout(env: Any, param: dict[str, Any]) -> dict[str, Any]:
    """Single race_params trial testing Tree Top Town warp-stack entry parameters."""
    ctx = dict(param)
    max_f = int(ctx.get("max_frames", 240))
    best_y, best_cam, warped = 0, 0, False
    for f in range(1, max_f + 1):
        act = chord(dkc_runner_policy(env.wram, f - 1, ctx), system="snes")
        env.step(act)
        w = env.wram
        lid = int(w[ADDR_LEVEL_ID])
        cam_x = u16(w, ADDR_CAM_X)
        px, py, *_ = _kong_state(w)
        if py < 60000 and py > best_y:
            best_y = py
        if cam_x > best_cam:
            best_cam = cam_x
        if lid != ctx["level_id"] or cam_x > 4000:
            warped = True
            return {"passed": True, "score": 10000.0 + cam_x, "frames": f, "lid": lid, "cam_x": cam_x, "best_y": best_y}
        if int(w[ADDR_LIVES]) < ctx["start_lives"] or int(w[ADDR_PARTNER]) == 2 or py > 60000:
            break
    return {"passed": warped, "score": float(best_y * 3 + best_cam), "frames": max_f, "lid": int(env.wram[ADDR_LEVEL_ID]), "cam_x": best_cam, "best_y": best_y}


def main() -> None:
    t_all = time.monotonic()
    store = SegmentStore(BUILD_DIR)
    factory = SnesFastFactory(ROM_PATH, skip_dsp=True, idle_loop=0)

    # 1. Load verified checkpoint 13_w3_1_vulture_culture & enter W3-2 Tree Top Town (0xA4)
    _, prev_st, _ = store.load("13_w3_1_vulture_culture")
    env = factory()
    env.em.set_state(prev_st)
    enter_acts = record_ow_move_and_enter(env, (), enter=True)
    stage_st = env.em.get_state()
    snap0 = dkc_snapshot(env.wram)
    print(f"[pilot] Entered W3-2 ({len(enter_acts)}f): lid=0x{snap0['level_id']:02X} pos=({snap0['px']},{snap0['py']}) lives={snap0['lives']} kong={snap0['active_kong']}")

    base_ctx = {
        "level_id": snap0["level_id"],
        "start_lives": snap0["lives"],
        "allow_warp": True,
        "warp_mode": False,
        "enemy_jump_dx": 62,
        "barrel_period": 12,
        "drop_jump_y": 92,
    }

    # 2. Pure closed-loop reactive policy run with real FailurePack PNG capture
    render_fn, close_render = _make_render_fn()
    fp_dir = ROOT / "logs" / "pilot_w3_2_failure_pack"
    t0 = time.monotonic()
    pol_res = run_policy(
        env,
        stage_st,
        dkc_runner_policy,
        eval_w3_2_policy,
        max_frames=1800,
        stall_frames=180,
        system="snes",
        user_ctx=base_ctx,
        failure_pack_dir=fp_dir,
        snapshot_fn=dkc_snapshot,
        render_fn=render_fn,
    )
    close_render()
    print(
        f"[run_policy] done={pol_res.done} reason={pol_res.reason} frames={pol_res.frames} "
        f"best_score={pol_res.best_score:.1f} dt={time.monotonic() - t0:.2f}s"
    )
    if pol_res.failure_pack is not None:
        fp = pol_res.failure_pack
        print(
            f"[FailurePack] dir={fp.out_dir} images={list(fp.images.keys())} "
            f"fail_pos=({fp.snapshot_fail.get('px')},{fp.snapshot_fail.get('py')}) "
            f"cam_x={fp.snapshot_fail.get('cam_x')} top_ram={fp.top_changed_ram_offsets[:4]}"
        )

    # 3. Quick race_params sweep (<1s) for W3-2 Tree Top Town start Warp Barrel at x=480
    t1 = time.monotonic()
    warp_grid = [
        {**base_ctx, "warp_mode": True, "warp_jump_x": jx, "warp_steer_x": 480, "tire_press_y": ty, "max_frames": 300}
        for jx in (335, 340, 348, 356)
        for ty in (282, 292, 304)
    ]
    best_p, best_r, _ = race_params(stage_st, factory, _warp_trial_rollout, warp_grid, jobs=4)
    print(f"[race_params warp] dt={time.monotonic() - t1:.2f}s best_param=({best_p['warp_jump_x']},{best_p['tire_press_y']}) best_res={best_r}")

    # 4. Tightly-capped policy_beam_search (reactive branch 0 + 4 surgical overrides, max 15s)
    beam_ctx = {**base_ctx, "warp_mode": bool(best_r and best_r.get("passed"))}
    if best_p and beam_ctx["warp_mode"]:
        beam_ctx["warp_jump_x"] = best_p["warp_jump_x"]
        beam_ctx["tire_press_y"] = best_p["tire_press_y"]
    t2 = time.monotonic()
    beam_res = policy_beam_search(
        stage_st,
        factory,
        dkc_runner_policy,
        eval_w3_2_beam,
        override_chords=("R+Y+B", "R+Y", "B", "-"),
        system="snes",
        chunk=8,
        width=16,
        max_steps=260,
        jobs=4,
        user_ctx=beam_ctx,
        early_check_every=4,
        max_per_bucket=2,
        max_wall_s=15.0,
        stall_steps=20,
        log_every=25,
    )
    print(
        f"[policy_beam_search] found={beam_res.found} stop_reason={beam_res.stop_reason} "
        f"frames={beam_res.frames} sim_frames={beam_res.total_frames_simulated} "
        f"best_score={beam_res.best_score:.1f} steps={beam_res.steps_run} dt={beam_res.elapsed_s:.2f}s"
    )

    if beam_res.found and beam_res.final_state is not None:
        env.em.set_state(beam_res.final_state)
        snap_clr = dkc_snapshot(env.wram)
        ow_acts = record_wait_overworld(env, cleared_lid=snap0["level_id"])
        full_acts = np.concatenate([enter_acts, beam_res.actions, ow_acts], axis=0)
        end_st = env.em.get_state()
        snap_end = dkc_snapshot(env.wram)
        store.save(
            "14_w3_2_tree_top_town",
            full_acts,
            end_st,
            {
                "prev_seg": "13_w3_1_vulture_culture",
                "stage_level_id": snap0["level_id"],
                "clear_snap": snap_clr,
                "end_snap": snap_end,
                "elapsed_s": round(beam_res.elapsed_s, 2),
                "solver": "reactive_pilot",
            },
        )
        print(f"[pilot] CLEARED & SAVED 14_w3_2_tree_top_town! total={len(full_acts)}f -> OW lid=0x{snap_end['level_id']:02X} lives={snap_end['lives']}")

    print(f"[pilot] Total wall time: {time.monotonic() - t_all:.2f}s")


if __name__ == "__main__":
    main()
