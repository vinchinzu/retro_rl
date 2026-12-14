"""Defeat Bowser (all 3 phases, 6 hits) -> Princess Peach Rescue -> Full Credits -> The End!"""

from __future__ import annotations

import sys
import numpy as np

from SMW.route_builder import (
    BUILD_DIR,
    chord,
    dump_screenshot,
    list_sprites,
    load_segment,
    make_smw_fast_env,
    save_segment,
    smw_beam_search,
    smw_snapshot,
    u16,
    s8,
)

# Chords tuned for Bowser arena: run/jump, pick up Mechakoopa (Y), toss UP (U / U+R / U+L release Y!), dodge steelies/fire
FIGHT_CHORDS = (
    "R+Y",
    "R+Y+B",
    "R+Y/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B/R+Y+B",
    "L+Y",
    "L+Y+B",
    "L+Y/L+Y+B/L+Y+B/L+Y+B/L+Y+B/L+Y+B/L+Y+B/L+Y+B",
    "U",
    "U+R",
    "U+L",
    "U+B",
    "R",
    "L",
    "B",
    "-",
)

DODGE_CHORDS = (
    "R+Y",
    "R+Y+B",
    "L+Y",
    "L+Y+B",
    "R",
    "L",
    "B",
    "-",
)


def _has_seg(name: str) -> bool:
    return (BUILD_DIR / name / "end.state").is_file()


def _bowser_info(ram: memoryview) -> tuple[int, int, int, int, int, int]:
    """Return (slot, bx, by_s, state_151c, hp_187b, hurt_14b5)."""
    hurt = int(ram[0x14B5])
    for i in range(12):
        if ram[0x14C8 + i] != 0 and ram[0x009E + i] == 0xA0:
            bx = int(ram[0x00E4 + i]) | (int(ram[0x14E0 + i]) << 8)
            by = int(ram[0x00D8 + i]) | (int(ram[0x14D4 + i]) << 8)
            by_s = by - 65536 if by >= 32768 else by
            return i, bx, by_s, int(ram[0x151C + i]), int(ram[0x187B + i]), hurt
    return -1, 128, 80, -1, 0, hurt


def eval_bowser_one_hit(ram: memoryview, frame: int, ctx: dict) -> tuple[float, Any, bool, bool]:
    """Land ONE Mechakoopa hit on Bowser (BowserHurtState becomes > 0 after starting at 0, OR state_151c becomes 4/1)!"""
    mode = ram[0x0100]
    anim = ram[0x0071]
    lives = s8(ram, 0x0DBE)
    if lives < ctx["lives0"] or anim == 9 or mode != 0x14:
        return -1e9, None, False, True

    slot, bx, by_s, st151c, hp, hurt = _bowser_info(ram)
    # Success: Bowser just got hurt (hurt > 0 when we started with hurt == 0) OR entered defeat state 4!
    if hurt > 0 or st151c == 4:
        return 2e6 - frame, ("bowser_hit",), True, False

    x = u16(ram, 0x0094)
    y = u16(ram, 0x0096)
    y_s = y - 65536 if y >= 32768 else y
    if y_s > 240:
        return -1e9, None, False, True
    power = ram[0x0019]
    on_ground = ram[0x13EF]

    # Scan Mechakoopas (0xA2: status 8=walking, 9=stunned/carryable, 10=thrown/kicked, 11=carried!)
    mecha_carry = False
    mecha_stun_dist = 999
    mecha_walk_dist = 999
    thrown_score = 0.0
    for i in range(12):
        st = ram[0x14C8 + i]
        if st != 0 and ram[0x009E + i] == 0xA2:
            sx = ram[0x00E4 + i] | (ram[0x14E0 + i] << 8)
            sy = ram[0x00D8 + i] | (ram[0x14D4 + i] << 8)
            sy_s = sy - 65536 if sy >= 32768 else sy
            if st == 0x0B:
                mecha_carry = True
            elif st == 0x0A or (st == 0x09 and s8(ram, 0x00AA + i) < -10):
                # Thrown upward! Reward closeness to Bowser's head (bx, by_s)!
                dist_b = abs(sx - bx) + abs(sy_s - by_s)
                thrown_score = max(thrown_score, max(0.0, 25000.0 - dist_b * 120.0))
            elif st == 0x09:
                mecha_stun_dist = min(mecha_stun_dist, abs(x - sx) + abs(y_s - sy_s))
            elif st == 0x08:
                mecha_walk_dist = min(mecha_walk_dist, abs(x - sx) + abs(y_s - sy_s))

    if thrown_score > 1000.0:
        score = 50000.0 + thrown_score + 1200.0 * power - 0.1 * frame
        bucket = (4, x // 16, y_s // 16, power)
    elif mecha_carry:
        # Carrying stunned Mechakoopa! Align near Bowser horizontally (bx) to toss UP!
        dist_bx = abs(x - bx)
        score = 32000.0 - dist_bx * 15.0 + 1200.0 * power - 0.1 * frame
        bucket = (3, x // 16, y_s // 16, on_ground)
    elif mecha_stun_dist < 500:
        score = 18000.0 - mecha_stun_dist * 12.0 + 1200.0 * power - 0.1 * frame
        bucket = (2, x // 16, y_s // 16, on_ground)
    elif mecha_walk_dist < 500:
        score = 8000.0 - mecha_walk_dist * 8.0 + 1200.0 * power - 0.1 * frame
        bucket = (1, x // 16, y_s // 16, on_ground)
    else:
        # No Mechakoopa on screen yet: blanket the ENTIRE arena (x=0..256) and focus on pure survival + dodging Steelies!
        score = 2000.0 + 1500.0 * power + float(frame) * 5.0
        bucket = (0, x // 12, y_s // 24, on_ground)

    return score, bucket, False, False


def eval_survive_until_ready(ram: memoryview, frame: int, ctx: dict) -> tuple[float, Any, bool, bool]:
    """Survive hurt recovery / fire-rain flyaway (grabbing Peach's Mushroom!) until Bowser is ready for next hit!"""
    mode = ram[0x0100]
    anim = ram[0x0071]
    lives = s8(ram, 0x0DBE)
    if lives < ctx["lives0"] or anim == 9 or mode != 0x14:
        return -1e9, None, False, True

    slot, bx, by_s, st151c, hp, hurt = _bowser_info(ram)
    x = u16(ram, 0x0094)
    y = u16(ram, 0x0096)
    y_s = y - 65536 if y >= 32768 else y
    if y_s > 240:
        return -1e9, None, False, True

    power = ram[0x0019]
    mush_b = 0.0
    mush_alive = False
    for i in range(12):
        if ram[0x14C8 + i] != 0 and ram[0x009E + i] == 0x74:
            mush_alive = True
            mx = ram[0x00E4 + i] | (ram[0x14E0 + i] << 8)
            my = ram[0x00D8 + i] | (ram[0x14D4 + i] << 8)
            mush_b = max(mush_b, 8000.0 - (abs(x - mx) + abs(y_s - my)) * 12.0)

    # Done when hurt == 0 AND Bowser is back in active state (7/8/9) AND Peach's Mushroom (if any) has been grabbed/gone
    want_states = ctx["ready_states"]
    if hurt == 0 and st151c in want_states and frame >= ctx.get("min_frames", 10):
        if by_s > -10 and (power >= 1 or not mush_alive):
            return 2e6 - frame + 5000.0 * power - abs(x - 128) * 20.0, ("ready",), True, False

    score = 18000.0 * power + mush_b + float(frame) * 10.0
    bucket = (power, st151c, x // 12, ram[0x13EF])
    return score, bucket, False, False


def main() -> None:
    _, st_arena, _ = load_segment("12f_hallway_to_bowser")
    env = make_smw_fast_env(st_arena)

    # 13a: Wait through Bowser's intro descent until he is ready to fight (st151c != 0 and Mechakoopa or low y)
    all_parts: list[np.ndarray] = []
    if _has_seg("13a_bowser_intro"):
        a, st, _ = load_segment("13a_bowser_intro")
        all_parts.append(a)
        print(f"=== 13a_bowser_intro: CACHED ({len(a)}f) ===")
    else:
        nop = np.zeros(12, dtype=np.int8)
        acts = []
        for f in range(800):
            env.step(nop)
            acts.append(nop)
            _, bx, by_s, st151c, hp, hurt = _bowser_info(env.wram)
            if st151c != 0 and by_s >= 40:
                print(f"Bowser ready at f={f}: bx={bx} by={by_s} st151c={st151c} hp={hp}")
                break
        a = np.stack(acts)
        st = env.em.get_fast_state()
        save_segment("13a_bowser_intro", a, st, {"snap": smw_snapshot(env.wram)})
        all_parts.append(a)

    # Fight loop: up to 6 hits across 3 phases!
    # We keep hitting Bowser until st151c == 4 (DEFEATED!!)!
    for hit_num in range(1, 7):
        seg_hit = f"13_hit{hit_num}"
        if _has_seg(seg_hit):
            a, st, meta = load_segment(seg_hit)
            all_parts.append(a)
            env = make_smw_fast_env(st)
            _, bx, by_s, st151c, hp, hurt = _bowser_info(env.wram)
            print(f"=== {seg_hit}: CACHED ({len(a)}f) st151c={st151c} hp={hp} hurt={hurt} pwr={env.wram[0x19]} ===")
            if st151c == 4:
                break
            continue

        env = make_smw_fast_env(st)
        s0 = smw_snapshot(env.wram)
        _, bx, by_s, st151c, hp, hurt = _bowser_info(env.wram)
        print(f"=== {seg_hit}: START st151c={st151c} hp={hp} hurt={hurt} fly={env.wram[0x14B2]} x={s0['x']} pwr={s0['power']} ===")

        part_acts = []
        # If Bowser is currently hurt or flying away (st151c in (1,2,3,5,6) or hurt > 0), survive until active fight resumes!
        rec_seg = f"{seg_hit}_rec"
        if _has_seg(rec_seg):
            a_rec, st, _ = load_segment(rec_seg)
            part_acts.append(a_rec)
            print(f"  {rec_seg}: CACHED ({len(a_rec)}f)")
        elif hurt > 0 or st151c in (0, 1, 2, 3, 5, 6):
            print(f"  Surviving recovery / fire-rain (st151c={st151c}, hurt={hurt})...")
            res_s = smw_beam_search(
                st,
                eval_survive_until_ready,
                DODGE_CHORDS,
                chunk=10,
                width=24,
                max_steps=180,
                jobs=4,
                user_ctx={"lives0": s0["lives"], "ready_states": (7, 8, 9), "min_frames": 10},
                early_check_every=5,
                max_per_bucket=1,
                log_every=25,
            )
            e_s = make_smw_fast_env(res_s.final_state or st)
            _, bx, by_s, st151c, hp, hurt = _bowser_info(e_s.wram)
            print(f"  Recovery done: found={res_s.found} frames={res_s.frames} dt={res_s.elapsed_s:.1f}s st151c={st151c} hp={hp} pwr={e_s.wram[0x19]}")
            if not res_s.found or res_s.final_state is None:
                print("  Recovery FAIL sprites:", list_sprites(e_s.wram))
                dump_screenshot(res_s.final_state or st, BUILD_DIR / f"debug_{seg_hit}_rec_fail.png")
                sys.exit(1)
            part_acts.append(res_s.actions)
            st = res_s.final_state
            save_segment(rec_seg, res_s.actions, st, {"snap": smw_snapshot(e_s.wram)})

        # Now land ONE Mechakoopa hit on Bowser!
        e_pre = make_smw_fast_env(st)
        s_pre = smw_snapshot(e_pre.wram)
        _, bx, by_s, st151c, hp, hurt = _bowser_info(e_pre.wram)
        print(f"  Searching Hit #{hit_num} (st151c={st151c}, hp={hp}, x={s_pre['x']}, pwr={s_pre['power']})...")
        res_h = smw_beam_search(
            st,
            eval_bowser_one_hit,
            FIGHT_CHORDS,
            chunk=8,
            width=32,
            max_steps=320,
            jobs=4,
            user_ctx={"lives0": s_pre["lives"]},
            early_check_every=4,
            max_per_bucket=1,
            log_every=25,
        )
        e_h = make_smw_fast_env(res_h.final_state or st)
        _, bx, by_s, st151c, hp, hurt = _bowser_info(e_h.wram)
        print(f"  Hit #{hit_num} result: found={res_h.found} frames={res_h.frames} dt={res_h.elapsed_s:.1f}s st151c={st151c} hp={hp} hurt={hurt} pwr={e_h.wram[0x19]}")
        if not res_h.found or res_h.final_state is None:
            print("  Hit FAIL sprites:", list_sprites(e_h.wram))
            dump_screenshot(res_h.final_state or st, BUILD_DIR / f"debug_{seg_hit}_fail.png")
            sys.exit(1)
        part_acts.append(res_h.actions)
        st = res_h.final_state

        # Step through the ~60 frames of BowserHurtState so we see if Bowser transitioned to state 1 (flyaway) or 4 (DEFEATED!)
        e_post = make_smw_fast_env(st)
        # Keep Mario safe during hurt animation (just stand still or tiny survival if needed)
        hurt_acts = []
        nop = np.zeros(12, dtype=np.int8)
        for _ in range(90):
            if e_post.wram[0x14B5] == 0:
                break
            e_post.step(nop)
            hurt_acts.append(nop)
            if e_post.wram[0x71] == 9:
                # Oops, hit by something while idle during hurt anim — keep st right at hurt start and let next recovery dodge!
                e_post = make_smw_fast_env(st)
                hurt_acts = []
                break
        if hurt_acts:
            part_acts.append(np.stack(hurt_acts))
            st = e_post.em.get_fast_state()

        _, bx, by_s, st151c, hp, hurt = _bowser_info(e_post.wram)
        print(f"  After Hit #{hit_num}: st151c={st151c} hp={hp} hurt={hurt} fly={e_post.wram[0x14B2]} pwr={e_post.wram[0x19]}")
        seg_arr = np.concatenate(part_acts, axis=0)
        save_segment(seg_hit, seg_arr, st, {"snap": smw_snapshot(e_post.wram), "st151c": st151c, "hp": hp})
        all_parts.append(seg_arr)
        if st151c == 4:
            print("=== BOWSER DEFEATED (st151c == 4)!! ===")
            break

    # 13z: Watch Bowser fly away, Peach float down, walk to Peach -> FULL CREDITS -> THE END (mode == 0x27)!
    env = make_smw_fast_env(st)
    print("=== 13z: Princess Peach Rescue -> Credits -> THE END ===")
    end_acts = []
    nop = np.zeros(12, dtype=np.int8)
    r_btn = chord("R")
    l_btn = chord("L")
    prev_m = -1
    for f in range(32000):  # Credits + Thank You + Enemy List + The End (~7-8 min max, usually ~20,000 frames)
        m = int(env.wram[0x0100])
        if m != prev_m:
            print(f"  ending f={f:5d} mode={m:#04x} x={u16(env.wram, 0x94)} spr={[(hex(p['id']), p['x'], p['y']) for p in list_sprites(env.wram)]}")
            prev_m = m
        if m == 0x27:  # !GameMode_TheEnd = 39!
            # Hold 180 frames on "THE END" screen!
            for _ in range(180):
                env.step(nop)
                end_acts.append(nop)
            print(f"  REACHED THE END (GameMode 0x27) at ending frame {f}!")
            break
        # During Princess Peach rescue in mode 0x14, walk toward Princess Peach (sprite 0xA8 / 0x0F / check!)
        act = nop
        if m == 0x14:
            mx = u16(env.wram, 0x94)
            # Find Peach sprite (not Bowser 0xA0)
            for sp in list_sprites(env.wram):
                if sp["id"] in (0xA8, 0xAD, 0xAE, 0xAF, 0xB9, 0x2A, 0x7B) or (sp["id"] != 0xA0 and sp["y"] >= 120):
                    if sp["x"] > mx + 12:
                        act = r_btn
                    elif sp["x"] < mx - 12:
                        act = l_btn
                    break
        env.step(act)
        end_acts.append(act)

    e_arr = np.stack(end_acts)
    save_segment("13z_peach_and_credits", e_arr, env.em.get_fast_state(), {"snap": smw_snapshot(env.wram)})
    all_parts.append(e_arr)
    full_bowser = np.concatenate(all_parts, axis=0)
    save_segment("13_bowser_to_the_end", full_bowser, env.em.get_fast_state(), {"snap": smw_snapshot(env.wram)})
    print(f"=== BOWSER + PEACH + CREDITS COMPLETE! Final mode={env.wram[0x0100]:#04x} ===")


if __name__ == "__main__":
    main()
