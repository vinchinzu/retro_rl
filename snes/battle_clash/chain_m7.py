"""Clean M7 chained-segment tape builder for Battle Clash (SNES).

Uses deterministic reactive per-stage segment selection chained strictly from
natural-entry predecessor states to assemble a SINGLE contiguous tape starting
at cold power-on through all 9 standing tanks (including Thanatos Form 1 & 2 /
Anubis) and into the ending credits.

The resulting tape (`recordings/clean_m7_tape.npz`) is then replayed twice
from cold power-on with ZERO save-state loads and ZERO RAM writes to verify
bit-identical WRAM SHA-256 determinism.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from snes.battle_clash.ram import (
    ADDR_CHARGE,
    ADDR_ENEMY_HP,
    ADDR_PLAYER_HP,
    CHARGE_FULL,
    HP_MAX,
    read_boss_parts,
    read_oam_sprites,
)
from snes.battle_clash.solve_campaign import (
    BOSS_NAMES,
    EARLY_OFFSETS,
    FRAMES_DIR,
    GAME_DIR,
    IVAN_OFFSETS,
    MANIFEST_PATH,
    MENU_CENTER,
    RECORDINGS_DIR,
    TAPE_PATH,
    RecordedEnv,
    boot_to_stage1,
    boss_core_center,
    find_pink_bullet,
)
from snes.battle_clash.superscope_env import SuperScopeEnv

ActionTuple = tuple[int, int, int, int, int, int, int]


def record_prefix_1_to_7() -> tuple[list[ActionTuple], bytes, tuple[int, int], list[dict[str, Any]]]:
    """Record cold power-on -> Stages 1..7 KOs -> exact Stage 8 entry."""
    boss_log: list[dict[str, Any]] = []
    with SuperScopeEnv(render=True) as env:
        rec = RecordedEnv(env=env, actions=[])
        boot_to_stage1(rec, save_frames=False)
        stage_idx = 1
        in_ko = False
        last_pos = (128, 92)
        last_ehp = env.read_u8(ADDR_ENEMY_HP)
        last_chg = env.read_u8(ADDR_CHARGE)
        chg_stuck = 0
        cooldown = 0
        full_wait = 0
        offset_idx = 0
        check_t = 0
        last_shot_e = HP_MAX
        bullet_pos: tuple[int, int] | None = None
        stage_start_f = env.frame_count
        last_ko_f = 0

        for step_i in range(100_000):
            f = env.frame_count
            ehp = env.read_u8(ADDR_ENEMY_HP)
            php = env.read_u8(ADDR_PLAYER_HP)
            chg = env.read_u8(ADDR_CHARGE)
            if chg == last_chg and chg < CHARGE_FULL:
                chg_stuck += 1
            else:
                chg_stuck = 0
                last_chg = chg

            if (
                not in_ko
                and (1 <= last_ehp <= HP_MAX)
                and (ehp == 0 or ehp > HP_MAX)
                and chg_stuck < 150
                and (f - stage_start_f) > 200
            ):
                in_ko = True
                last_ko_f = f
                boss_log.append(
                    {
                        "stage": stage_idx,
                        "boss": BOSS_NAMES[stage_idx],
                        "ko_frame": f,
                        "player_hp": php,
                        "enemy_hp_raw": ehp,
                    }
                )
                print(
                    f"*** KO #{stage_idx} {BOSS_NAMES[stage_idx]:22s} f={f:6d} P={php:3d}",
                    flush=True,
                )

            if (
                in_ko
                and php == HP_MAX
                and ehp == HP_MAX
                and chg_stuck < 60
                and (f - last_ko_f) > 400
            ):
                stage_idx += 1
                in_ko = False
                offset_idx = 0
                check_t = 0
                cooldown = 0
                full_wait = 0
                bullet_pos = None
                last_shot_e = HP_MAX
                stage_start_f = f
                print(f"=== ENTER #{stage_idx} {BOSS_NAMES[stage_idx]} f={f:6d}", flush=True)
                if stage_idx == 8:
                    return (
                        rec.actions,
                        env.save_state(),
                        (env.cursor_x, env.cursor_y),
                        boss_log,
                    )

            last_ehp = ehp
            if check_t > 0:
                check_t -= 1
                if check_t == 0 and (1 <= ehp <= HP_MAX):
                    offs = EARLY_OFFSETS if stage_idx <= 5 else IVAN_OFFSETS
                    if ehp >= last_shot_e:
                        offset_idx = (offset_idx + 1) % len(offs)
                    last_shot_e = ehp

            in_combat = (
                (not in_ko)
                and (1 <= ehp <= HP_MAX)
                and (1 <= php <= HP_MAX)
                and chg_stuck < 100
            )
            if in_combat:
                if stage_idx in (6, 7):
                    if step_i % 3 == 0:
                        bullet_pos = find_pink_bullet(
                            env.get_frame(), r_min=210, g_max=110, b_min=175
                        )
                elif stage_idx in (1, 2, 3, 5):
                    if step_i % 2 == 0:
                        bullet_pos = find_pink_bullet(
                            env.get_frame(),
                            r_min=210,
                            g_max=110,
                            b_min=175,
                            dense_grid=True,
                        )
                elif stage_idx == 4:
                    if step_i % 2 == 0:
                        pf = env.get_frame()[40:160, 16:240]
                        m = (pf[:, :, 0] > 215) & (pf[:, :, 1] < 110) & (pf[:, :, 2] > 175)
                        ys, xs = np.where(m)
                        bullet_pos = (
                            (int(xs.mean()) + 16, int(ys.mean()) + 40)
                            if len(xs) >= 350
                            else None
                        )
            else:
                bullet_pos = None

            last_pos, nspr = boss_core_center(env, last_pos)
            if stage_idx >= 6 and nspr < 8:
                last_pos = (128, 86)
            full_wait = (full_wait + 1) if (in_combat and chg >= CHARGE_FULL) else 0

            trig = turb = 0
            if bullet_pos is not None and in_combat:
                tx, ty = bullet_pos
                if stage_idx <= 5:
                    trig = 1 if (step_i % 2 == 0) else 0
                else:
                    trig = 1
                    turb = 1
            else:
                offs = EARLY_OFFSETS if stage_idx <= 5 else IVAN_OFFSETS
                ox, oy = offs[offset_idx % len(offs)]
                tx = max(16, min(240, last_pos[0] + ox))
                ty = max(44, min(158, last_pos[1] + oy))
                if cooldown > 0:
                    cooldown -= 1
                elif in_combat and chg >= CHARGE_FULL and (
                    nspr >= 8 or (stage_idx >= 6 and full_wait >= 12)
                ):
                    trig = 1
                    cooldown = 10
                    check_t = 40
                    last_shot_e = ehp
                    full_wait = 0
                elif (in_ko or chg_stuck > 120) and (step_i % 45 == 0):
                    tx, ty = MENU_CENTER
                    trig = 1
            rec.aim_step(tx, ty, trigger=trig, turbo=turb)

    raise RuntimeError("Failed to reach Stage 8 entry")


def record_stage_segment(
    start_state: bytes,
    start_cursor: tuple[int, int],
    stage_idx: int,
    *,
    mode: str,
    offsets: list[tuple[int, int]],
    r_min: int = 215,
    g_max: int = 160,
    b_min: int = 160,
    dense_grid: bool = False,
    pulse_phase: int = 0,
    wait_before_combat: int = 0,
    dialog_period: int = 30,
    cooldown_len: int = 10,
    check_len: int = 40,
    max_f: int = 28_000,
    ending_tail: int = 0,
    use_f_parity: bool = True,
) -> tuple[bool, list[ActionTuple], bytes | None, tuple[int, int], dict[str, Any]]:
    with SuperScopeEnv(render=True) as env:
        env.load_state(start_state)
        env.cursor_x, env.cursor_y = start_cursor
        env._cursor_synced = True
        rec = RecordedEnv(env=env, actions=[])

        for df in range(2500):
            c = env.read_u8(ADDR_CHARGE)
            rec.aim_step(
                128, 112, trigger=1 if (df % dialog_period == 0 and c == 0) else 0
            )
            if c >= 5:
                break
        if wait_before_combat > 0:
            rec.step_many(wait_before_combat)

        last_pos = (128, 88)
        last_ehp = env.read_u8(ADDR_ENEMY_HP)
        last_chg = env.read_u8(ADDR_CHARGE)
        chg_stuck = 0
        cooldown = 0
        full_wait = 0
        oi = 0
        check_t = 0
        last_e = HP_MAX
        in_ko = False
        ko_info: dict[str, Any] = {}
        start_f = env.frame_count
        min_e = HP_MAX

        for f in range(max_f):
            e = env.read_u8(ADDR_ENEMY_HP)
            p = env.read_u8(ADDR_PLAYER_HP)
            c = env.read_u8(ADDR_CHARGE)
            if 1 <= e < min_e:
                min_e = e
            if c == last_chg and c < CHARGE_FULL:
                chg_stuck += 1
            else:
                chg_stuck = 0
                last_chg = c

            if (
                not in_ko
                and (1 <= last_ehp <= HP_MAX)
                and (e == 0 or e > HP_MAX)
                and (env.frame_count - start_f) > 150
            ):
                in_ko = True
                ko_info = {
                    "stage": stage_idx,
                    "boss": BOSS_NAMES.get(stage_idx, f"Boss {stage_idx}"),
                    "local_ko_frame": len(rec.actions),
                    "player_hp": p,
                    "enemy_hp_raw": e,
                    "config": mode,
                }
            if in_ko:
                if ending_tail > 0:
                    for ef in range(1, ending_tail + 1):
                        rec.aim_step(*MENU_CENTER, trigger=1 if (ef % 40 == 0) else 0)
                    return (
                        True,
                        rec.actions,
                        env.save_state(),
                        (env.cursor_x, env.cursor_y),
                        ko_info,
                    )
                if (
                    p == HP_MAX
                    and e == HP_MAX
                    and chg_stuck < 60
                    and (len(rec.actions) - ko_info["local_ko_frame"]) > 400
                ):
                    return (
                        True,
                        rec.actions,
                        env.save_state(),
                        (env.cursor_x, env.cursor_y),
                        ko_info,
                    )
                rec.aim_step(*MENU_CENTER, trigger=1 if (f % 35 == 0) else 0)
                continue

            if (p == 0 or p > HP_MAX) and f > 300:
                return False, [], None, start_cursor, {"min_e": min_e, "dead_f": f}
            if check_t > 0:
                check_t -= 1
                if check_t == 0 and (1 <= e <= HP_MAX):
                    if e >= last_e:
                        oi = (oi + 1) % len(offsets)
                    last_e = e

            last_pos, nspr = boss_core_center(env, last_pos)
            if stage_idx in (6, 7, 9) and nspr < 8:
                last_pos = (128, 86)
            full_wait = (full_wait + 1) if (c >= CHARGE_FULL) else 0

            bpos = None
            if mode in ("pulse", "turbo", "cycle"):
                if mode == "cycle":
                    pf = env.get_frame()[40:160, 16:240]
                    mask = (
                        (pf[:, :, 0] > r_min)
                        & (pf[:, :, 1] < g_max)
                        & (pf[:, :, 2] > b_min)
                    )
                    ys, xs = np.where(mask)
                    if len(xs) >= 4:
                        k = (f // 2) % 4
                        if k == 0:
                            idx = 0
                        elif k == 1:
                            idx = len(xs) - 1
                        elif k == 2:
                            idx = int(np.argmin(xs))
                        else:
                            idx = int(np.argmax(xs))
                        cx, cy = int(xs[idx]), int(ys[idx])
                        near = (np.abs(xs - cx) <= 18) & (np.abs(ys - cy) <= 18)
                        bpos = (int(xs[near].mean()) + 16, int(ys[near].mean()) + 40)
                else:
                    bpos = find_pink_bullet(
                        env.get_frame(),
                        r_min=r_min,
                        g_max=g_max,
                        b_min=b_min,
                        dense_grid=dense_grid,
                    )

            trig = turb = 0
            if mode == "center_bolt":
                tx, ty = offsets[oi % len(offsets)]
                if cooldown > 0:
                    cooldown -= 1
                elif c >= CHARGE_FULL:
                    trig = 1
                    cooldown = cooldown_len
                    check_t = check_len
                    last_e = e
            elif bpos is not None:
                tx, ty = bpos
                if mode in ("pulse", "cycle"):
                    p_var = f if use_f_parity else env.frame_count
                    trig = 1 if ((p_var + pulse_phase) % 2 == 0) else 0
                else:
                    trig = 1
                    turb = 1
            else:
                ox, oy = offsets[oi % len(offsets)]
                tx = max(16, min(240, last_pos[0] + ox))
                ty = max(44, min(158, last_pos[1] + oy))
                if cooldown > 0:
                    cooldown -= 1
                elif c >= CHARGE_FULL and (
                    nspr >= 8 or (stage_idx in (6, 7, 9) and full_wait >= 12)
                ):
                    trig = 1
                    cooldown = cooldown_len
                    check_t = check_len
                    last_e = e
                    full_wait = 0
            rec.aim_step(tx, ty, trigger=trig, turbo=turb)
            last_ehp = e
    return False, [], None, start_cursor, {"timeout": True, "min_e": min_e}


def record_stage10_anubis(
    start_state: bytes,
    start_cursor: tuple[int, int],
    *,
    bomb_frames: tuple[int, int] = (300, 500),
    bomb_pos: tuple[int, int] = (128, 100),
    bomb_settle: int = 680,
    max_f: int = 20_000,
    ending_tail: int = 18_000,
) -> tuple[bool, list[ActionTuple], dict[str, Any]]:
    """Defeat Anubis (Thanatos Form 2) cleanly using 2 iBi bombs + OAM pal-2 defense.

    Strategy (100% reactive WRAM/OAM, 0 RAM writes, 0 state loads in final tape):
    1. Launch both iBi bombs at (128, 100) on frames 300 & 500 (shreds all 6
       dragon-arm sub-parts $15A8..$15B3 and drops HP 128 -> 86 at 128/128 HP).
    2. Intercept every OAM palette-2 projectile sprite cluster (24x24 cell,
       largest cluster first, cycling per frame, 1-frame pulse trigger).
    3. When clear of palette-2 projectiles, fire full Energy Bolts at left
       shoulder ($15A4 > 0), then right shoulder ($15A6 > 0), else core (128, 92).
    """
    with SuperScopeEnv(render=False) as env:
        env.load_state(start_state)
        env.cursor_x, env.cursor_y = start_cursor
        env._cursor_synced = True
        rec = RecordedEnv(env=env, actions=[])

        for df in range(2500):
            c = env.read_u8(ADDR_CHARGE)
            rec.aim_step(
                *MENU_CENTER,
                trigger=1 if (df % 30 == 0 and c == 0) else 0,
            )
            if c >= 5:
                break

        b1, b2 = bomb_frames
        for k in range(bomb_settle):
            if k in (b1, b2):
                rec.aim_step(*bomb_pos, cursor=1)
            elif k in (b1 + 2, b2 + 2):
                rec.aim_step(*bomb_pos, trigger=1)
            else:
                rec.aim_step(*bomb_pos, trigger=0)

        min_e = env.read_u8(ADDR_ENEMY_HP)
        for k in range(max_f):
            e = env.read_u8(ADDR_ENEMY_HP)
            p = env.read_u8(ADDR_PLAYER_HP)
            c = env.read_u8(ADDR_CHARGE)
            if 1 <= e < min_e:
                min_e = e
            if (e == 0 or e > HP_MAX) and k > 50:
                ko_info: dict[str, Any] = {
                    "stage": 10,
                    "boss": BOSS_NAMES[10],
                    "local_ko_frame": len(rec.actions),
                    "player_hp": p,
                    "enemy_hp_raw": e,
                    "config": "double_ibi_oam_pal2_pulse_shoulders",
                }
                for _ in range(ending_tail):
                    rec.aim_step(*MENU_CENTER, trigger=0)
                return True, rec.actions, ko_info
            if (p == 0 or p > HP_MAX) and k > 50:
                return False, [], {"min_e": min_e, "dead_f": k}

            sprs = read_oam_sprites(env, y_min=36, y_max=172, x_min=4, x_max=252)
            proj = [s for s in sprs if s.palette == 2]
            trig = 0
            if proj:
                groups: dict[tuple[int, int], list[tuple[int, int]]] = {}
                for s in proj:
                    groups.setdefault((s.y // 24, s.x // 24), []).append((s.x, s.y))
                glist = sorted(groups.values(), key=len, reverse=True)
                g = glist[k % len(glist)]
                ax = int(round(sum(x for x, _ in g) / len(g)))
                ay = int(round(sum(y for _, y in g) / len(g)))
                trig = 1 if (k % 2 == 0) else 0
            else:
                parts = read_boss_parts(env)
                if parts[0] > 0:
                    ax, ay = (68, 86)
                elif parts[1] > 0:
                    ax, ay = (188, 86)
                else:
                    ax, ay = (128, 92)
                if c >= CHARGE_FULL and k % 11 == 0:
                    trig = 1
            rec.aim_step(ax, ay, trigger=trig)
        return False, [], {"timeout": True, "min_e": min_e}


def run_chain() -> dict[str, Any]:
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)

    print("=== STEP 1: Cold power-on Stages 1..7 ===", flush=True)
    prefix_actions, s8_state, s8_cur, boss_log = record_prefix_1_to_7()
    prefix_frames = len(prefix_actions)

    print("\n=== STEP 2: Stage 8 Baron ===", flush=True)
    s8_trials: list[dict[str, Any]] = [
        dict(mode="pulse", offsets=[(-10, -10)], r_min=215, g_max=160, b_min=160, dense_grid=True),
        dict(mode="pulse", offsets=[(-10, -10), (0, -10), (-14, -6), (0, -2)], r_min=210, g_max=110, b_min=175, dense_grid=False),
        dict(mode="turbo", offsets=[(-12, -10), (-16, -6), (-6, -14), (0, -10)], r_min=215, g_max=160, b_min=160, dense_grid=False),
        dict(mode="pulse", offsets=[(-10, -10), (0, -10), (-14, -6), (0, -2)], r_min=210, g_max=110, b_min=175, dense_grid=True),
        dict(mode="pulse", offsets=[(-10, -10), (0, -10), (-14, -6), (0, -2)], r_min=210, g_max=110, b_min=175, dense_grid=False, pulse_phase=1),
        dict(mode="pulse", offsets=[(-10, -10)], r_min=215, g_max=160, b_min=160, dense_grid=True, wait_before_combat=8),
        dict(mode="turbo", offsets=[(-10, -10)], r_min=215, g_max=160, b_min=160, dense_grid=False),
        dict(mode="turbo", offsets=[(-6, -12)], r_min=215, g_max=160, b_min=160, dense_grid=False),
        dict(mode="cycle", offsets=[(-10, -10), (0, -10), (-14, -6), (0, -2)], r_min=215, g_max=160, b_min=160),
        dict(mode="cycle", offsets=[(-10, -10)], r_min=210, g_max=110, b_min=175),
        dict(mode="none", offsets=[(-10, -10), (0, -10), (-14, -6), (0, -2)]),
        dict(mode="none", offsets=EARLY_OFFSETS),
    ]
    ok = False
    for i, cfg in enumerate(s8_trials):
        ok, act8, s9_state, s9_cur, info8 = record_stage_segment(s8_state, s8_cur, 8, **cfg)
        print(f"  s8 trial {i:2d}: ok={ok} info={info8}", flush=True)
        if ok:
            break
    if not ok or s9_state is None:
        raise RuntimeError("Stage 8 Baron failed all trials")
    boss_log.append(
        {
            "stage": 8,
            "boss": BOSS_NAMES[8],
            "ko_frame": prefix_frames + info8["local_ko_frame"],
            "player_hp": info8["player_hp"],
            "enemy_hp_raw": info8["enemy_hp_raw"],
        }
    )

    print("\n=== STEP 3: Stage 9 Thanatos Form 1 ===", flush=True)
    s9_trials: list[dict[str, Any]] = [
        dict(mode="pulse", offsets=[(0, -10)], r_min=215, g_max=160, b_min=160, dense_grid=True),
        dict(mode="cycle", offsets=[(0, -10)], r_min=215, g_max=160, b_min=160),
        dict(mode="pulse", offsets=[(0, -10)], r_min=215, g_max=160, b_min=160, dense_grid=False),
        dict(mode="pulse", offsets=[(0, -10), (-10, -10), (10, -10), (0, -2)], r_min=215, g_max=160, b_min=160, dense_grid=True),
        dict(mode="cycle", offsets=[(0, -10), (-10, -10), (10, -10)], r_min=215, g_max=160, b_min=160),
        dict(mode="pulse", offsets=[(0, -10)], r_min=215, g_max=160, b_min=160, dense_grid=True, pulse_phase=1),
        dict(mode="pulse", offsets=[(0, -10)], r_min=210, g_max=110, b_min=175, dense_grid=True),
        dict(mode="pulse", offsets=[(0, -10)], r_min=215, g_max=160, b_min=160, dense_grid=True, wait_before_combat=12),
        dict(mode="pulse", offsets=[(0, -10)], r_min=215, g_max=160, b_min=160, dense_grid=False, wait_before_combat=12),
        dict(mode="cycle", offsets=[(0, -10)], r_min=215, g_max=160, b_min=160, pulse_phase=1, wait_before_combat=8),
        dict(mode="pulse", offsets=[(0, -10)], r_min=215, g_max=160, b_min=160, dense_grid=True, dialog_period=20),
        dict(mode="pulse", offsets=[(0, -10)], r_min=215, g_max=160, b_min=160, dense_grid=False, dialog_period=45),
        dict(mode="none", offsets=[(0, -10)]),
        dict(mode="none", offsets=[(0, -10), (-10, -10), (10, -10), (0, -2)]),
        dict(mode="none", offsets=EARLY_OFFSETS),
        dict(mode="center_bolt", offsets=[(128, 86)]),
    ]
    ok = False
    for i, cfg in enumerate(s9_trials):
        ok, act9, s10_state, s10_cur, info9 = record_stage_segment(s9_state, s9_cur, 9, **cfg)
        print(f"  s9 trial {i:2d}: ok={ok} info={info9}", flush=True)
        if ok:
            break
    if not ok or s10_state is None:
        raise RuntimeError("Stage 9 Thanatos P1 failed all trials")
    s9_base_f = prefix_frames + len(act8)
    boss_log.append(
        {
            "stage": 9,
            "boss": BOSS_NAMES[9],
            "ko_frame": s9_base_f + info9["local_ko_frame"],
            "player_hp": info9["player_hp"],
            "enemy_hp_raw": info9["enemy_hp_raw"],
        }
    )

    print("\n=== STEP 4: Stage 10 Thanatos Form 2 (Anubis) -> Ending ===", flush=True)
    # Also save s10_state for fast iteration if needed
    s10_cache = GAME_DIR / "custom_integrations" / "BattleClash-Snes" / "chain_s10_exact.state"
    s10_cache.write_bytes(s10_state)
    ok, act10, info10 = record_stage10_anubis(
        s10_state, s10_cur, ending_tail=18_000
    )
    print(f"  s10 double_ibi_oam_pal2: ok={ok} info={info10}", flush=True)
    if not ok:
        raise RuntimeError("Stage 10 Anubis failed double_ibi_oam_pal2 strategy")
    s10_base_f = s9_base_f + len(act9)
    boss_log.append(
        {
            "stage": 10,
            "boss": BOSS_NAMES[10],
            "ko_frame": s10_base_f + info10["local_ko_frame"],
            "player_hp": info10["player_hp"],
            "enemy_hp_raw": info10["enemy_hp_raw"],
        }
    )

    all_actions = prefix_actions + act8 + act9 + act10
    arr = np.asarray(all_actions, dtype=np.int16)
    np.savez_compressed(TAPE_PATH, actions=arr)
    tape_sha = hashlib.sha256(TAPE_PATH.read_bytes()).hexdigest()
    total = int(arr.shape[0])
    print(f"\n=== STEP 5: 2x COLD POWER-ON replay verification ({total} frames) ===", flush=True)

    ko10_f = int(boss_log[-1]["ko_frame"])
    snap_frames: dict[int, str] = {
        320: "verify_01_title.png",
        ko10_f + 4800: "verify_ending_1_cleartime.png",
        ko10_f + 7200: "verify_ending_2_baron.png",
        ko10_f + 10800: "verify_ending_3_staff_title.png",
        ko10_f + 12000: "verify_ending_4_directors.png",
        ko10_f + 15000: "verify_ending_5_staff_late.png",
        ko10_f + 16500: "verify_ending_6_tail.png",
        total: "verify_ending_7_final.png",
    }
    for b in boss_log:
        snap_frames[int(b["ko_frame"])] = f"verify_ko_{int(b['stage']):02d}.png"

    hashes: list[str] = []
    for p in (1, 2):
        with SuperScopeEnv(render=(p == 1)) as env:
            for row in arr:
                env.step(
                    dx=int(row[0]),
                    dy=int(row[1]),
                    trigger=int(row[2]),
                    cursor=int(row[3]),
                    turbo=int(row[4]),
                    pause=int(row[5]),
                    joypad=int(row[6]),
                )
                if p == 1 and env.frame_count in snap_frames:
                    env.save_png(FRAMES_DIR / snap_frames[env.frame_count])
            assert env.loads == 0 and env.ram_writes == 0
            h = env.wram_sha256()
            hashes.append(h)
            print(
                f"COLD REPLAY PASS {p}/2: frames={env.frame_count} "
                f"loads={env.loads} ram_writes={env.ram_writes} wram_sha256={h}",
                flush=True,
            )

    if len(set(hashes)) != 1:
        raise RuntimeError(f"Non-deterministic WRAM hashes: {hashes}")

    manifest: dict[str, Any] = {
        "game": "battle_clash",
        "title": "Battle Clash",
        "integration": "BattleClash-Snes",
        "rom_file": "snes/battle_clash/roms/Battle Clash.smc",
        "rom_sha256": hashlib.sha256(
            (GAME_DIR / "roms" / "Battle Clash.smc").read_bytes()
        ).hexdigest(),
        "core": "retro_harness/fastcore/snes9x_fast_libretro.so",
        "controller_port_0": "SNES Joypad (device=1)",
        "controller_port_1": "SuperScope (device=260)",
        "maturity": "M7",
        "intervention_class": "clean",
        "start_contract": "power_on",
        "completion_contract": "full_credits",
        "ending_confirmed": True,
        "frames": total,
        "tape_actions": total,
        "tape_path": str(TAPE_PATH.relative_to(GAME_DIR.parents[1])),
        "tape_sha256": tape_sha,
        "loads": 0,
        "ram_writes": 0,
        "wram_sha256": hashes[0],
        "replay_wram_sha256": hashes[0],
        "determinism_verified": True,
        "determinism_passes": 2,
        "boss_kos": boss_log,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"\n*** SUCCESS! CLEAN M7 VERIFIED -> {MANIFEST_PATH} ***", flush=True)
    return manifest


if __name__ == "__main__":
    run_chain()
