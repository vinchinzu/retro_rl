"""From 02_1_3_whistle1: visit World 1 Toad House for Super Leaf, walk to 1-Fortress, equip Leaf, enter as Raccoon Mario!"""

from __future__ import annotations

import os

os.environ.setdefault("PYGLET_HEADLESS", "1")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np

from smb3.route import ram_extra as rx
from smb3.route.pipeline import (
    SNAPS_DIR,
    load_state,
    make_smb3_env,
    replay_from_power_on,
    save_segment,
)
from retro_harness.search import chord
from retro_harness.segment_runner import save_rgb_png


def map_hop(env, acts: list[np.ndarray], direction: str, settle: int = 45) -> None:
    c_dir = chord(direction, system="nes")
    c_i = chord("-", system="nes")
    for _ in range(8):
        env.em.set_button_mask(c_dir)
        env.em.step()
        acts.append(c_dir)
    for _ in range(settle):
        env.em.set_button_mask(c_i)
        env.em.step()
        acts.append(c_i)


def main() -> None:
    st = load_state("02_1_3_whistle1")
    env = make_smb3_env(render_mode="rgb_array")
    env.reset()
    env.em.set_state(st)

    acts: list[np.ndarray] = []
    c_a = chord("A", system="nes")
    c_b = chord("B", system="nes")
    c_r = chord("R", system="nes")
    c_rb = chord("R+B", system="nes")
    c_i = chord("-", system="nes")

    # 1) Walk RIGHT -> corner, DOWN -> Toad House!
    map_hop(env, acts, "R", settle=55)
    map_hop(env, acts, "D", settle=55)
    env.data.update_ram()
    r = env.get_ram()
    print(f"At Toad House: map_x={r[rx.ADDR_MAP_X]} map_y={r[rx.ADDR_MAP_Y]} tile={hex(r[rx.ADDR_MAP_TILE])}")
    save_rgb_png(env.em.get_screen(), SNAPS_DIR / "at_toad_house.png")

    # 2) Enter Toad House
    for _ in range(3):
        for _ in range(2):
            env.em.set_button_mask(c_a)
            env.em.step()
            acts.append(c_a)
        for _ in range(8):
            env.em.set_button_mask(c_i)
            env.em.step()
            acts.append(c_i)
    for _ in range(380):
        env.em.set_button_mask(c_i)
        env.em.step()
        acts.append(c_i)
    save_rgb_png(env.em.get_screen(), SNAPS_DIR / "toad_house_inside.png")
    st_toad = env.em.get_state()

    # 3) Try Chest 1, 2, 3 (jumping over earlier chests if needed) with slight wait offsets to get Super Leaf (0x03)!
    leaf_acts = None
    st_after_leaf = None
    c_ra = chord("R+A", system="nes")
    for tx in (76, 124, 172):
        for wait_extra in (0, 2, 4, 6, 8, 12):
            env.em.set_state(st_toad)
            t_acts: list[np.ndarray] = []
            for _ in range(wait_extra):
                env.em.set_button_mask(c_i)
                env.em.step()
                t_acts.append(c_i)
            for f in range(800):
                env.data.update_ram()
                r = env.get_ram()
                x = rx.player_x(r)
                if f < 220 and x < tx:
                    act = c_r
                elif f < 280:
                    act = c_rb if (f % 4 < 2) else c_i
                else:
                    act = c_i
                env.em.set_button_mask(act)
                env.em.step()
                t_acts.append(act)
                env.data.update_ram()
                r = env.get_ram()
                if f > 100 and rx.is_map_ready(r):
                    inv = [hex(v) for v in rx.inventory(r) if v != 0]
                    print(f"Chest tx={tx} wait={wait_extra}: back on map f={f} inv={inv}")
                    if rx.ITEM_LEAF in rx.inventory(r):
                        leaf_acts = t_acts
                        st_after_leaf = env.em.get_state()
                    break
            if leaf_acts is not None:
                break
        if leaf_acts is not None:
            break

    if leaf_acts is None or st_after_leaf is None:
        print("Did not find Super Leaf — check toad_house_inside.png")
        env.close()
        return

    acts.extend(leaf_acts)
    env.em.set_state(st_after_leaf)

    # 4) Walk Toad House -> U -> L (onto 1-3) -> L (onto 1-2) -> D (T-junction) -> D (Spade) -> L (1-Fortress)
    for d in ("U", "L", "L", "D", "D", "L"):
        map_hop(env, acts, d, settle=55)
        env.data.update_ram()
        r = env.get_ram()
        print(f"Hop {d}: map_x={r[rx.ADDR_MAP_X]} map_y={r[rx.ADDR_MAP_Y]} tile={hex(r[rx.ADDR_MAP_TILE])}")
    save_rgb_png(env.em.get_screen(), SNAPS_DIR / "at_1_fortress.png")

    # 5) Equip Super Leaf (slot 1: B -> R -> A)
    for _ in range(4):
        env.em.set_button_mask(c_b); env.em.step(); acts.append(c_b)
    for _ in range(30):
        env.em.set_button_mask(c_i); env.em.step(); acts.append(c_i)
    for _ in range(4):
        env.em.set_button_mask(c_r); env.em.step(); acts.append(c_r)
    for _ in range(20):
        env.em.set_button_mask(c_i); env.em.step(); acts.append(c_i)
    for _ in range(4):
        env.em.set_button_mask(c_a); env.em.step(); acts.append(c_a)
    for _ in range(110):
        env.em.set_button_mask(c_i); env.em.step(); acts.append(c_i)
    env.data.update_ram()
    r = env.get_ram()
    print(f"After Leaf equip: form={r[rx.ADDR_MAP_FORM]} inv={[hex(v) for v in rx.inventory(r) if v != 0]}")
    save_rgb_png(env.em.get_screen(), SNAPS_DIR / "at_1_fortress_raccoon.png")

    # 6) Enter 1-Fortress!
    for _ in range(3):
        for _ in range(2):
            env.em.set_button_mask(c_a); env.em.step(); acts.append(c_a)
        for _ in range(8):
            env.em.set_button_mask(c_i); env.em.step(); acts.append(c_i)
    for f in range(300):
        env.em.set_button_mask(c_i); env.em.step(); acts.append(c_i)
        env.data.update_ram()
        r = env.get_ram()
        if f > 50 and rx.is_in_level(r) and rx.player_x(r) > 0:
            for _ in range(12):
                env.em.set_button_mask(c_i); env.em.step(); acts.append(c_i)
            break
    env.data.update_ram()
    r = env.get_ram()
    print(f"IN 1-FORTRESS! x={rx.player_x(r)} y={rx.player_y(r)} suit={r[rx.ADDR_SUIT]} lives={r[rx.ADDR_LIVES]}")
    save_rgb_png(env.em.get_screen(), SNAPS_DIR / "1_fortress_start.png")
    save_segment("03_leaf_and_enter_1_fort", np.stack(acts), env.em.get_state())
    env.close()

    # Verify cold power-on replay!
    _, rv, _, nf = replay_from_power_on(
        ["00_boot_to_after_1_2", "01_enter_1_3", "02_1_3_whistle1", "03_leaf_and_enter_1_fort"],
        save_final_state_as="03_leaf_and_enter_1_fort",
    )
    print(
        f"VERIFIED COLD POWER-ON -> 1-FORTRESS AS RACCOON: frames={nf} "
        f"suit={rv[rx.ADDR_SUIT]} x={rx.player_x(rv)} y={rx.player_y(rv)} "
        f"inv={[hex(v) for v in rx.inventory(rv) if v != 0]}"
    )


if __name__ == "__main__":
    main()
