"""Replay the Factory TAS from cold power-on through the selected level."""

import argparse
import hashlib

import numpy as np

from retro_harness.repo import ensure_import_paths

ensure_import_paths()

from toys.flight import read_flight_snapshot
from toys.paths import GAME_DIR
from toys.ram import (
    ADDR_LIVES, ADDR_MAP_PTR_BANK, ADDR_MAP_PTR_LO, ADDR_POWER,
    get_wram, read_score, read_snapshot, u8, u16,
)
from toys.scripts.run_segment import ENDING_MAP_PTR, LEVEL2_MAP_PTR, LEVEL3_MAP_PTR, _make_retro_env


def _actions(filename: str) -> np.ndarray:
    runs = np.loadtxt(GAME_DIR / "routes" / filename, dtype=int, ndmin=2)
    durations, masks = runs.T
    if np.any(durations <= 0) or np.any((masks < 0) | (masks >= 4096)):
        raise ValueError("Invalid duration or SNES button mask")
    rows = ((masks[:, None] >> np.arange(12)) & 1).astype(np.int8)
    return np.repeat(rows, durations, axis=0)


def factory_actions() -> np.ndarray:
    return _actions("factory.txt")


def cafeteria_actions() -> np.ndarray:
    """Only the inputs following the verified Factory handoff."""
    return _actions("cafeteria.txt")


def warehouse_actions() -> np.ndarray:
    """Only the inputs following the verified Cafeteria handoff."""
    return _actions("warehouse.txt")


def manhattan_actions() -> np.ndarray:
    """Flight and shutdown after the Warehouse elevator."""
    return _actions("manhattan.txt")


def verify_ending(env, offset: int) -> None:
    actions = manhattan_actions()
    entry = read_snapshot(get_wram(env))
    lives, power = entry.lives, entry.power
    hits = deaths = flight_frames = 0
    settled = 0
    for frame, row in enumerate(actions, 1):
        env.em.set_button_mask(row)
        env.em.step()
        wram = get_wram(env)
        flight = read_flight_snapshot(wram)
        if not flight_frames and flight.in_flight_map:
            new_lives, new_power = u16(wram, ADDR_LIVES), u16(wram, ADDR_POWER)
            hits += new_power < power
            deaths += max(0, lives - new_lives)
            lives, power = new_lives, new_power
            if flight.complete_flag == 1:
                flight_frames = frame
        # The terminal cycles through 14 several times while printing.
        if flight.map_ptr == ENDING_MAP_PTR and flight.complete_flag == 14:
            settled += 1
        else:
            settled = 0
    snap = read_snapshot(wram)
    if not flight_frames or settled < 60 or snap.lives < 1:
        raise SystemExit(f"Shutdown mismatch ({settled} stable frames): {flight}, {snap}")
    print(f"Flight took {flight_frames} frames with {hits} hits and {deaths} deaths.")
    print(f"{offset + len(actions)} frames from power-on, {len(actions)} in Manhattan, "
          f"{settled} stable ending frames, score={read_score(wram)}, "
          f"lives={snap.lives}, power={snap.power}, {flight}")
    print(f"Final WRAM SHA-256 {hashlib.sha256(wram).hexdigest()}")


def play_until_clear(env, actions: np.ndarray, cameras: int) -> None:
    cleared = False
    for frame, row in enumerate(actions, 1):
        env.em.set_button_mask(row)
        env.em.step()
        if not cleared and frame % 30 == 0:
            snap = read_snapshot(get_wram(env))
            cleared = snap.cams_destroyed == cameras and snap.cam_status == (3,) * cameras
    if not cleared:
        raise SystemExit(f"Did not observe all {cameras} cameras destroyed")


def verify_split(env, actions, cameras, target, position, resources, offset):
    play_until_clear(env, actions, cameras)
    wram = get_wram(env)
    snap = read_snapshot(wram)
    level = u8(wram, ADDR_MAP_PTR_BANK), u16(wram, ADDR_MAP_PTR_LO)
    balls = u16(wram, 0x187A)
    print(f"{offset + len(actions)} frames from power-on, {balls} bowling balls, {snap}")
    if not (
        level == target and snap.in_gameplay
        and snap.cam_status == (0,) * (4 if target == LEVEL2_MAP_PTR else 6)
        and (snap.x, snap.y) == position
        and (snap.lives, snap.power, balls) == resources
    ):
        raise SystemExit(f"Camera clear or handoff mismatch at frame {offset + len(actions)}")
    print(f"Verified all {cameras} cameras and live entry into the next level.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cafeteria", action="store_true", help="Continue to Warehouse entry")
    parser.add_argument("--warehouse", action="store_true", help="Continue through Warehouse to flight")
    parser.add_argument("--full", action="store_true", help="Verify all four levels and shutdown")
    args = parser.parse_args()
    factory = factory_actions()
    env = _make_retro_env()
    try:
        verify_split(env, factory, 6, LEVEL2_MAP_PTR, (158, 398), (3, 5, 36), 0)
        if args.cafeteria or args.warehouse or args.full:
            cafe = cafeteria_actions()
            verify_split(env, cafe, 4, LEVEL3_MAP_PTR, (130, 398),
                         (4, 5, 9), len(factory))
        if args.warehouse or args.full:
            warehouse = warehouse_actions()
            play_until_clear(env, warehouse, 6)
            wram = get_wram(env)
            snap = read_snapshot(wram)
            flight = read_flight_snapshot(wram)
            frames = len(factory) + len(cafe) + len(warehouse)
            print(f"{frames} frames from power-on, {flight}, {snap}")
            if not (
                flight.in_flight_map and not flight.stalled and not snap.paused
                and (flight.x, flight.y) == (404, 194)
                and (snap.lives, snap.power, flight.fuel) == (6, 5, 16)
                and flight.complete_flag == 0
            ):
                raise SystemExit("Flight entry mismatch")
            print("Verified all six Warehouse cameras and live flight entry.")
            if args.full:
                verify_ending(env, frames)
    finally:
        env.close()


if __name__ == "__main__":
    main()
