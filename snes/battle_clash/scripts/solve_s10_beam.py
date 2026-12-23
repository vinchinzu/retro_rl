"""Surgical reactive-arm beam search for Stage 10 (Anubis Form 2).

Chains strictly from the natural-entry cold-run predecessor state
(`custom_integrations/BattleClash-Snes/chain_s10_exact.state`), starting with
a legal `dx=-500, dy=-500` cursor sync so the recorded action stream composes
bit-identically onto the cold M7 prefix (`record_prefix_1_to_7` + `act8` + `act9`).

Every frame emits a legal `ScopeAction` (`0` RAM writes, `0` state loads in the
final tape). Saves winning actions + ending tail to `recordings/s10_actions.npz`.
"""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from snes.battle_clash.ram import (
    ADDR_CHARGE,
    ADDR_ENEMY_HP,
    ADDR_PLAYER_HP,
    CHARGE_FULL,
    HP_MAX,
)
from snes.battle_clash.solve_campaign import GAME_DIR, MENU_CENTER, RECORDINGS_DIR, boss_core_center
from snes.battle_clash.superscope_env import SuperScopeEnv

S10_STATE_PATH = GAME_DIR / "custom_integrations" / "BattleClash-Snes" / "chain_s10_exact.state"
OUT_NPZ = RECORDINGS_DIR / "s10_actions.npz"
OUT_DIR = RECORDINGS_DIR / "probe_s10"

# (name, mode, use_cyan, use_yellow, p_mod, ox, oy, use_core, bolt_at_full, use_bomb)
ARMS: list[dict[str, Any]] = [
    dict(name="cy_p2", mode="pulse", use_cyan=True, use_yellow=True, p_mod=2, ox=0, oy=-10, use_core=True, bolt_at_full=False),
    dict(name="cy_p3", mode="pulse", use_cyan=True, use_yellow=True, p_mod=3, ox=0, oy=-10, use_core=True, bolt_at_full=False),
    dict(name="cy_p4", mode="pulse", use_cyan=True, use_yellow=True, p_mod=4, ox=0, oy=-10, use_core=True, bolt_at_full=False),
    dict(name="cy_turbo", mode="turbo", use_cyan=True, use_yellow=True, p_mod=2, ox=0, oy=-10, use_core=True, bolt_at_full=False),
    dict(name="pink_p2_core_m10", mode="pulse", use_cyan=False, use_yellow=False, p_mod=2, ox=0, oy=-10, use_core=True, bolt_at_full=False),
    dict(name="pink_p3_core_m10", mode="pulse", use_cyan=False, use_yellow=False, p_mod=3, ox=0, oy=-10, use_core=True, bolt_at_full=False),
    dict(name="pink_p2_core_m20", mode="pulse", use_cyan=False, use_yellow=False, p_mod=2, ox=0, oy=-20, use_core=True, bolt_at_full=False),
    dict(name="pink_p2_core_0", mode="pulse", use_cyan=False, use_yellow=False, p_mod=2, ox=0, oy=0, use_core=True, bolt_at_full=False),
    dict(name="pink_p2_core_12", mode="pulse", use_cyan=False, use_yellow=False, p_mod=2, ox=0, oy=12, use_core=True, bolt_at_full=False),
    dict(name="cy_p2_bolt_core", mode="pulse", use_cyan=True, use_yellow=True, p_mod=2, ox=0, oy=-10, use_core=True, bolt_at_full=True),
]


def _eval_arm(args: tuple[bytes, tuple[int, int], int, int, dict[str, Any], int]) -> dict[str, Any]:
    state, cur, base_f, win_len, arm, min_e_seen = args
    acts: list[tuple[int, int, int, int, int, int, int]] = []
    with SuperScopeEnv(render=True) as env:
        env.load_state(state)
        env.cursor_x, env.cursor_y = cur
        env._cursor_synced = True
        lp = (128, 86)
        cd = 0
        min_e = min_e_seen
        won = False
        ko_offset = -1
        for k in range(win_len):
            f = base_f + k
            e = env.read_u8(ADDR_ENEMY_HP)
            p = env.read_u8(ADDR_PLAYER_HP)
            c = env.read_u8(ADDR_CHARGE)
            if 1 <= e < min_e:
                min_e = e
            if (e == 0 or e > HP_MAX) and f > 200:
                won = True
                ko_offset = k
                break
            if (p == 0 or p > HP_MAX) and f > 300:
                return dict(alive=False, won=False, p=0, e=e, min_e=min_e, name=arm["name"], ko_offset=-1)
            frame = env.get_frame()
            pf = frame[42:172, 12:244]
            mp = (pf[:, :, 0] > 190) & (pf[:, :, 1] < 150) & (pf[:, :, 2] > 150)
            mc = (
                (pf[:, :, 0] < 60) & (pf[:, :, 1] > 200) & (pf[:, :, 2] > 230)
                if arm["use_cyan"]
                else np.zeros(pf.shape[:2], bool)
            )
            my = (
                (pf[:, :, 0] > 235) & (pf[:, :, 1] > 180) & (pf[:, :, 2] < 90)
                if arm["use_yellow"]
                else np.zeros(pf.shape[:2], bool)
            )
            ys_p, xs_p = np.where(mp)
            ys_c, xs_c = np.where(mc | my)
            trig = turb = 0
            if len(xs_p) >= 4:
                bins = (ys_p // 16) * 16 + (xs_p // 16)
                best = int(np.bincount(bins).argmax())
                sel = bins == best
                ax, ay = int(xs_p[sel].mean()) + 12, int(ys_p[sel].mean()) + 42
                if arm["mode"] == "turbo":
                    trig, turb = 1, 1
                else:
                    trig = 1 if (f % arm["p_mod"] == 0) else 0
            elif arm["bolt_at_full"] and c >= CHARGE_FULL:
                if arm["use_core"]:
                    lp, nspr = boss_core_center(env, lp)
                    if nspr < 8:
                        lp = (128, 86)
                    ax = max(16, min(240, lp[0] + arm["ox"]))
                    ay = max(44, min(160, lp[1] + arm["oy"]))
                else:
                    ax, ay = 128 + arm["ox"], 86 + arm["oy"]
                trig = 1
            elif len(xs_c) >= 4:
                bins = (ys_c // 16) * 16 + (xs_c // 16)
                best = int(np.bincount(bins).argmax())
                sel = bins == best
                ax, ay = int(xs_c[sel].mean()) + 12, int(ys_c[sel].mean()) + 42
                if arm["mode"] == "turbo":
                    trig, turb = 1, 1
                else:
                    trig = 1 if (f % arm["p_mod"] == 0) else 0
            else:
                if arm["use_core"]:
                    lp, nspr = boss_core_center(env, lp)
                    if nspr < 8:
                        lp = (128, 86)
                    ax = max(16, min(240, lp[0] + arm["ox"]))
                    ay = max(44, min(160, lp[1] + arm["oy"]))
                else:
                    ax, ay = 128 + arm["ox"], 86 + arm["oy"]
                if cd > 0:
                    cd -= 1
                elif c >= CHARGE_FULL:
                    trig = 1
                    cd = 10
            dx, dy = env.aim_delta(ax, ay)
            env.step(dx=dx, dy=dy, trigger=trig, turbo=turb)
            acts.append((dx, dy, trig, 0, turb, 0, 0))
        e = env.read_u8(ADDR_ENEMY_HP)
        p = env.read_u8(ADDR_PLAYER_HP)
        return dict(
            alive=True,
            won=won,
            p=p,
            e=e,
            min_e=min_e,
            name=arm["name"],
            ko_offset=ko_offset,
            state=env.save_state(),
            cur=(env.cursor_x, env.cursor_y),
            acts=acts,
        )


def solve_s10(win_len: int = 400, beam_w: int = 6, max_windows: int = 60, ending_tail: int = 3600) -> bool:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    init_state = S10_STATE_PATH.read_bytes()
    init_acts: list[tuple[int, int, int, int, int, int, int]] = []
    with SuperScopeEnv(render=True) as env:
        env.load_state(init_state)
        # Legal 1-frame cursor sync so composition onto s9 is 100% cursor-independent
        env.step(dx=-500, dy=-500)
        env.cursor_x = 0
        env.cursor_y = 0
        env._cursor_synced = True
        init_acts.append((-500, -500, 0, 0, 0, 0, 0))
        for df in range(200):
            c = env.read_u8(ADDR_CHARGE)
            trig = 1 if (df % 30 == 0 and c == 0) else 0
            dx, dy = env.aim_delta(128, 112)
            env.step(dx=dx, dy=dy, trigger=trig)
            init_acts.append((dx, dy, trig, 0, 0, 0, 0))
            if c >= 5:
                break
        beam = [
            dict(
                state=env.save_state(),
                cur=(env.cursor_x, env.cursor_y),
                acts=init_acts,
                p=env.read_u8(ADDR_PLAYER_HP),
                e=env.read_u8(ADDR_ENEMY_HP),
                min_e=env.read_u8(ADDR_ENEMY_HP),
                hist=[],
            )
        ]

    with ProcessPoolExecutor(max_workers=3) as pool:
        for wi in range(max_windows):
            base_f = wi * win_len
            jobs = []
            meta = []
            for bi, node in enumerate(beam):
                for arm in ARMS:
                    jobs.append((node["state"], node["cur"], base_f, win_len, arm, node["min_e"]))
                    meta.append(bi)
            results = list(pool.map(_eval_arm, jobs))
            candidates = []
            for bi, r in zip(meta, results):
                if not r["alive"]:
                    continue
                parent = beam[bi]
                if r["won"]:
                    ko_acts = parent["acts"] + r["acts"]
                    ko_frame = len(ko_acts)
                    # Record ending credits tail cleanly
                    with SuperScopeEnv(render=True) as env:
                        env.load_state(r["state"])
                        env.cursor_x, env.cursor_y = r["cur"]
                        env._cursor_synced = True
                        env.save_png(OUT_DIR / f"BEAM_ANUBIS_KO_f{ko_frame}_P{r['p']}.png")
                        for ef in range(1, ending_tail + 1):
                            trig = 1 if (ef % 40 == 0) else 0
                            dx, dy = env.aim_delta(*MENU_CENTER)
                            env.step(dx=dx, dy=dy, trigger=trig)
                            ko_acts.append((dx, dy, trig, 0, 0, 0, 0))
                            if ef in (1200, 2400, 3600):
                                env.save_png(OUT_DIR / f"BEAM_ending_{ef}.png")
                    arr = np.asarray(ko_acts, dtype=np.int16)
                    np.savez_compressed(OUT_NPZ, actions=arr, ko_frame=np.int64(ko_frame), player_hp=np.int64(r["p"]))
                    print(
                        f"*** ANUBIS KO! win={wi} arm={r['name']} ko_f={ko_frame} P={r['p']} "
                        f"total_s10={len(arr)} dt={time.time()-t0:.1f}s -> {OUT_NPZ}",
                        flush=True,
                    )
                    return True
                # Strongly preserve HP while steadily draining enemy HP!
                score = r["p"] * 3.0 + (128 - r["e"]) * 1.8
                candidates.append((score, bi, r))
            if not candidates:
                print(f"!!! BEAM WIPED at win={wi} dt={time.time()-t0:.1f}s", flush=True)
                return False
            # Pareto beam: keep top HP, top damage, and top balanced states
            by_bal = sorted(candidates, key=lambda x: x[2]["p"] * 1.3 + (128 - x[2]["e"]) * 2.2, reverse=True)
            by_hp = sorted(candidates, key=lambda x: (x[2]["p"], -x[2]["e"]), reverse=True)
            by_dmg = sorted(candidates, key=lambda x: (-x[2]["e"], x[2]["p"]), reverse=True)
            new_beam = []
            seen = set()
            for grp, quota in ((by_dmg, 2), (by_hp, 2), (by_bal, 2)):
                added = 0
                for score, bi, r in grp:
                    key = (r["e"], r["p"])
                    if key in seen:
                        continue
                    seen.add(key)
                    parent = beam[bi]
                    new_beam.append(
                        dict(
                            state=r["state"],
                            cur=r["cur"],
                            acts=parent["acts"] + r["acts"],
                            p=r["p"],
                            e=r["e"],
                            min_e=r["min_e"],
                            hist=parent["hist"] + [r["name"]],
                        )
                    )
                    added += 1
                    if added >= quota or len(new_beam) >= beam_w:
                        break
            beam = new_beam
            top = beam[0]
            print(
                f"w={wi:2d} f={base_f+win_len:5d} top: P={top['p']:3d} E={top['e']:3d} "
                f"hist={top['hist'][-3:]} beam={[(b['p'], b['e']) for b in beam]} dt={time.time()-t0:.1f}s",
                flush=True,
            )
    print("!!! MAX WINDOWS REACHED", flush=True)
    return False


if __name__ == "__main__":
    solve_s10()
