"""Re-solve World 1-2 from cold power-on (after 1-1) finishing as Big/Raccoon Mario."""

from __future__ import annotations

import os

os.environ.setdefault("PYGLET_HEADLESS", "1")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np

from smb3.menus import boot_to_level1_script
from smb3.policy import STAGES, Level1Policy
from smb3.ram import (
    ADDR_MAP_MOVE,
    is_goal_auto,
    is_in_level,
    is_level1_ready,
    is_map_controllable,
    player_progress_x,
)
from smb3.route import ram_extra as rx
from smb3.route.pipeline import (
    SNAPS_DIR,
    factory,
    make_smb3_env,
    replay_from_power_on,
    save_segment,
)
from retro_harness.env import reset_obs
from retro_harness.nes import nes_action, nes_idle_action
from retro_harness.search import beam_search, chord
from retro_harness.segment_runner import save_rgb_png


def eval_1_2_power(ram: bytes, frame: int, ctx: dict) -> tuple[float, tuple, bool, bool]:
    lives0 = ctx["lives0"]
    want_suit = ctx["want_suit"]
    if rx.is_dead(ram, lives0):
        return -1e9, None, False, True
    if ram[rx.ADDR_X_HI] >= 0x18:
        return -1e9, None, False, True
    x = rx.player_x(ram)
    y = rx.player_y(ram)
    if y > 440:
        return -1e9, None, False, True
    suit = int(ram[rx.ADDR_SUIT])
    auto = int(ram[rx.ADDR_AUTO_CONTROL])
    if auto != 0 and x >= 1800:
        if suit >= want_suit:
            return 500000.0 + suit * 10000.0 - frame, None, True, False
        # Reached goal without suit — penalize so beam keeps powered branches!
        return float(x) - 500.0, (x // 48, y // 48, suit), False, False
    # Huge reward for grabbing Mushroom (suit=1) and Leaf (suit=3)!
    suit_bonus = 0.0
    if suit >= 1:
        suit_bonus += 900.0
    if suit >= 3:
        suit_bonus += 900.0
    score = float(x) + suit_bonus - frame * 0.12
    bucket = (x // 48, y // 48, min(suit, 3))
    return score, bucket, False, False


def main() -> None:
    # Step 1: Build clean cold power-on prefix up to 1-2 start!
    env = make_smb3_env(render_mode="rgb_array")
    obs, _ = reset_obs(env)
    acts = []

    def step(a):
        arr = np.asarray(a, dtype=np.int8)
        acts.append(arr)
        o, *_ = env.step(arr)
        return o

    stable = 0
    for s in boot_to_level1_script():
        obs = step(s.action)
        if len(acts) >= 400 and is_level1_ready(env.get_ram(), obs_mean=float(obs.mean())):
            stable += 1
        else:
            stable = 0
        if stable >= 40:
            break
    for _ in range(90):
        obs = step(nes_idle_action())

    for s in STAGES["1-1"].enter():
        obs = step(s.action)
    for _ in range(300):
        obs = step(nes_idle_action())
        if is_in_level(env.get_ram()) and float(obs.mean()) > 140:
            for _ in range(10):
                obs = step(nes_idle_action())
            break
    pol1 = Level1Policy.from_file(STAGES["1-1"].policy_file)
    max_p = 0.0
    for _ in range(len(pol1) + 50):
        obs = step(pol1.tick().action)
        r = env.get_ram()
        max_p = max(max_p, player_progress_x(r))
        if is_goal_auto(r) and max_p >= 1500:
            break
    for j in range(800):
        obs = step(nes_idle_action())
        r = env.get_ram()
        if j > 80 and 90 < float(obs.mean()) < 150 and r[0x0090] == 0:
            break
    for _ in range(250):
        obs = step(nes_idle_action())
        r = env.get_ram()
        if is_map_controllable(r) and r[ADDR_MAP_MOVE] == 0:
            break
    for s in STAGES["1-2"].enter():
        obs = step(s.action)
    for _ in range(300):
        obs = step(nes_idle_action())
        if is_in_level(env.get_ram()) and float(obs.mean()) > 140:
            for _ in range(10):
                obs = step(nes_idle_action())
            break

    st_1_2 = env.em.get_state()
    save_segment("00a_boot_to_1_2_start", np.stack(acts), st_1_2)
    print(f"Saved 00a_boot_to_1_2_start frames={len(acts)}")

    # Step 2: Beam search 1-2 finishing with suit >= 1 (ideally Raccoon suit=3!)
    res = beam_search(
        st_1_2,
        factory(),
        eval_1_2_power,
        ("R+B", "R+B+A", "R+A", "R", "L+B", "L+A", "A", "-"),
        system="nes",
        chunk=12,
        width=20,
        max_steps=160,
        jobs=4,
        user_ctx={"lives0": 4, "want_suit": 1},
        early_check_every=4,
        stop_on_first=True,
        max_per_bucket=2,
        log_every=15,
    )
    print(f"1-2 power clear: found={res.found} frames={res.frames} score={res.best_score:.1f} dt={res.elapsed_s:.1f}s")
    if res.found:
        env.em.set_state(res.final_state)
        c_i = chord("-", system="nes")
        post = []
        for f in range(900):
            env.em.set_button_mask(c_i)
            env.em.step()
            post.append(c_i)
            env.data.update_ram()
            r = env.get_ram()
            if f > 120 and rx.is_map_ready(r):
                print(
                    f"After 1-2 power clear on map! f={f+1} suit={r[rx.ADDR_SUIT]} "
                    f"form={r[rx.ADDR_MAP_FORM]} map_x={r[rx.ADDR_MAP_X]} map_y={r[rx.ADDR_MAP_Y]}"
                )
                save_rgb_png(env.em.get_screen(), SNAPS_DIR / "after_1_2_power.png")
                seg = np.concatenate([res.actions, np.stack(post)], axis=0)
                save_segment("00b_1_2_power_clear", seg, env.em.get_state())
                break
    env.close()


if __name__ == "__main__":
    main()
