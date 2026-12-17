"""Author a controller-only Manhattan Model tape using headless Snes9x."""

from __future__ import annotations

import argparse
from math import ceil
from collections import deque
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np

from retro_harness.env import read_state_bytes
from retro_harness.repo import ensure_import_paths
from retro_harness.search import SnesFastFactory

ensure_import_paths()

from toys.flight import extract_l4_skyline
from toys.paths import INTEGRATION_DIR, RECORDINGS_DIR
from toys.ram import load_rom_bytes

A, B, UP, DOWN = 256, 1, 16, 32
COILS = (2696, 6792, 8328, 11144, 14472, 18056, 21896, 25736)
COMMAND_CENTER_X = 28624
ENDING_MAP = b"\x44\xd3\x80"


@dataclass(frozen=True)
class Checkpoint:
    frame: int
    x: int
    state: bytes
    actions: tuple[int, ...]


class Flight:
    def __init__(self, env, rom: Path, *, quick: bool = False, protect: int = 0, lookahead: int = 80) -> None:
        self.em = env.em
        self.ram = env.wram
        self.words = np.frombuffer(self.ram, dtype="<u2")
        self.skyline = extract_l4_skyline(self.ram, load_rom_bytes(rom))
        self.tape: list[int] = []
        self.quick = quick
        self.protect = protect
        self.lookahead = lookahead

    @property
    def x(self) -> int:
        return int(self.words[0x1110 // 2])

    @property
    def y(self) -> int:
        return int(self.words[0x1138 // 2])

    @property
    def fuel(self) -> int:
        return int(self.words[0x188E // 2])

    @property
    def power(self) -> int:
        return int(self.words[0x168E // 2])

    @property
    def lives(self) -> int:
        return int(self.words[0x168C // 2])

    @property
    def completion(self) -> int:
        return int.from_bytes(self.ram[0x1AA9:0x1AAB], "little")

    def checkpoint(self) -> Checkpoint:
        return Checkpoint(len(self.tape), self.x, self.em.get_fast_state(), tuple(self.tape))

    def restore(self, checkpoint: Checkpoint) -> None:
        if not self.em.set_state(checkpoint.state):
            raise RuntimeError("Could not restore flight search checkpoint")
        self.tape[:] = checkpoint.actions

    def step(self, mask: int) -> None:
        self.em.step_mask(mask)
        self.tape.append(mask)

    def toward(self, altitude: int, throttle: int) -> int:
        delta = altitude - self.y
        if delta < -1:
            return UP | throttle
        if delta > 1:
            return DOWN | throttle
        return throttle

    def report(self, label: str) -> None:
        print(
            f"{len(self.tape):5}f {label:>16} x={self.x:5} y={self.y:3} "
            f"fuel={self.fuel:2} power={self.power} lives={self.lives}",
            flush=True,
        )

    def steer_through(
        self, history: deque[Checkpoint], strike_x: int, target_x: int, health: int
    ) -> None:
        """Search inputs around a hit and keep the first full-speed clean pass."""
        viable = [c for c in history if c.x <= strike_x - 100]
        if not viable:
            viable = [history[0]]
        # A short detour needs less replay and leaves cruise at a predictable altitude.
        long_approach = viable[:-3][-1:-8:-2]
        viable = viable[-5:][::-1]
        finish_x = min(target_x, strike_x + self.lookahead)
        for checkpoint in viable[::2]:
            for altitude in (70, 93, 114, 135, 165, 55, 82, 104):
                for climb_after in (strike_x + 23, finish_x):
                    self.restore(checkpoint)
                    for _ in range(140):
                        if self.x >= finish_x:
                            self.report("clean maneuver")
                            return
                        self.step(self.toward(altitude if self.x < climb_after else 38, A))
                        if self.power < health:
                            break

        if self.quick and health > self.protect:
            self.accept_damage(viable[0], finish_x, health)
            return

        # Adjacent helicopters may require a turn between interceptions. Keep a
        # small set of distinct altitudes and vertical velocities every 8 frames.
        checkpoint = viable[-1]
        self.restore(checkpoint)
        frontier = [(checkpoint.state, (), 0)]
        for _ in range(27):
            candidates = {}
            for state, actions, vertical in frontier:
                if not self.em.set_state(state):
                    raise RuntimeError("Could not restore maneuver state")
                for direction in (UP, DOWN, 0):
                    if not self.em.set_state(state):
                        raise RuntimeError("Could not restore maneuver state")
                    for _ in range(8):
                        self.em.step_mask(A | direction)
                        if self.power < health:
                            break
                        if self.x >= finish_x:
                            self.restore(checkpoint)
                            for mask in actions:
                                self.step(mask)
                            while self.x < finish_x:
                                self.step(A | direction)
                            self.report("clean weave")
                            return
                    else:
                        key = (self.y // 5, direction)
                        if key not in candidates:
                            score = vertical + (self.y - 38) // 18
                            candidates[key] = (
                                self.em.get_fast_state(),
                                actions + (A | direction,) * 8,
                                score,
                            )
            frontier = sorted(candidates.values(), key=lambda node: node[2])[:18]
            if not frontier:
                break
        if self.quick:
            return self.accept_damage(viable[0], finish_x, health)
        # Braking shifts a stacked enemy encounter when full throttle
        # cannot line up the vertical gaps.
        for checkpoint in (*viable[1:], *long_approach):
            for brake_frames in (30, 60, 90, 120, 150, 180, 215, 250):
                for altitude in (38, 70, 92, 110, 133, 156, 54, 82, 122):
                    self.restore(checkpoint)
                    for frame in range(370):
                        if self.x >= finish_x:
                            self.report("clean brake")
                            return
                        self.step(self.toward(altitude if self.x < strike_x + 20 else 38,
                                              B if frame < brake_frames else A))
                        if self.power < health or not self.fuel:
                            break

        self.accept_damage(viable[0], finish_x, health)

    def accept_damage(self, checkpoint: Checkpoint, finish_x: int, health: int) -> None:
        self.restore(checkpoint)
        while self.power == health and self.x < finish_x:
            self.step(A | UP)
        self.report("accepted damage")

    def recover(self, lives: int) -> None:
        for _ in range(430):
            if 0 < self.lives < lives and self.power and self.fuel and self.y < 216:
                self.report("respawn")
                return
            self.step(A | UP)
        raise RuntimeError(f"Plane failed to respawn at x={self.x}")

    def cruise(self, target_x: int, *, stop_at_completion: bool = False) -> None:
        health, lives = self.power, self.lives
        history: deque[Checkpoint] = deque([self.checkpoint()], maxlen=16)
        for _ in range(6000):
            if self.x >= target_x or (stop_at_completion and self.completion):
                return
            if len(self.tape) - history[-1].frame >= 16:
                history.append(self.checkpoint())
            self.step(A | UP)
            if self.power < health:
                self.steer_through(history, self.x, target_x, health)
                health = self.power
                history.clear()
                history.append(self.checkpoint())
            if self.lives < lives or not self.power or not self.fuel:
                self.recover(lives)
                health, lives = self.power, self.lives
                history.clear()
                history.append(self.checkpoint())
        raise RuntimeError(f"Cruise failed to reach x={target_x}")

    def coil(
        self,
        coil_x: int,
        target_fuel: int = 16,
    ) -> None:
        """Try a bounded set of throttle and altitude transitions at one coil."""
        checkpoint = self.checkpoint()
        health, lives = self.power, self.lives
        best: list[int] | None = None
        diagnostics = []
        for dive_at, brake_at, clearance, lift_at in product(
            (-240, -200, -160, -280),
            (-219, -230, -207, -242, -196),
            (22, 28, 16),
            (20, -17),
        ):
            self.restore(checkpoint)
            charged = False
            limit = len(best) if best is not None else 520
            for _ in range(limit):
                offset = self.x - coil_x
                if offset >= 95 and charged:
                    best = self.tape[checkpoint.frame:]
                    break
                if offset > 37 and not charged:
                    break
                if offset >= -37 and self.fuel >= target_fuel:
                    charged = True
                throttle = A if offset < brake_at or charged else B
                if offset < dive_at or charged and offset >= lift_at:
                    altitude = 38
                elif offset >= -105:
                    altitude = 176
                else:
                    start = max(0, (self.x - 4) // 8)
                    end = (self.x + 20) // 8 + 1
                    altitude = min(176, int(min(self.skyline[start:end])) - clearance)
                self.step(self.toward(altitude, throttle))
                if self.power < health or self.lives < lives or not self.fuel:
                    break
            diagnostics.append((charged, self.fuel, self.x, self.y, len(self.tape) - checkpoint.frame, dive_at, brake_at, clearance, lift_at, self.power))
            if best is not None:
                break
        self.restore(checkpoint)
        if best is None:
            print(sorted(diagnostics, reverse=True)[:12], flush=True)
            raise RuntimeError(f"No clean recharge approach found at x={coil_x}")
        for mask in best:
            self.step(mask)
        self.report(f"coil {coil_x}")

    def finish(self) -> None:
        # Staying at the ceiling crashes into the Command Center. Line up
        # with the opening and hold the approach until the cutscene starts.
        self.cruise(27600)
        for _ in range(600):
            if self.completion == 1:
                break
            self.step(self.toward(131 if self.x > 28300 else 38, A))
        else:
            raise RuntimeError("Missed the Command Center entrance")
        self.report("command center")
        # Match the original ending duration. The text animation briefly
        # visits 14 several times before the score actually settles.
        for _ in range(2400):
            self.step(0)
        if bytes(self.ram[0x48:0x4B]) != ENDING_MAP or self.completion != 14 or not self.lives:
            raise RuntimeError("The ending did not settle")
        self.report("ending")

    def actions(self) -> np.ndarray:
        return ((np.asarray(self.tape)[:, None] >> np.arange(12)) & 1).astype(np.uint8)


def generate(env, rom: Path, coils: tuple[int, ...] = COILS, *, quick: bool = False, protect: int = 0) -> Flight:
    flight = Flight(env, rom, quick=quick, protect=protect)
    flight.report("entry")
    for coil_x, next_x in zip(coils, (*coils[1:], COMMAND_CENTER_X)):
        flight.cruise(coil_x - 350)
        refill = min(16, ceil(((next_x - coil_x) / 3.5 + 230) / 92))
        flight.coil(coil_x, refill)
    flight.finish()
    return flight


def warehouse_route(env, rom: Path) -> Flight:
    """Author from the TAS elevator handoff with the verified coil schedule."""
    flight = Flight(env, rom, quick=True)
    # Shorten the dodge horizon in midtown, then protect health earlier
    # as helicopter formations get denser toward the end.
    for lookahead, protect, stops in (
        (80, 0, ((2696, 6792), (6792, 8328), (8328, 11144))),
        (60, 3, ((11144, 14472), (14472, 18056), (18056, 20104), (20104, 21896))),
        (160, 5, ((21896, 23432), (23432, 24456))),
        (155, 5, ((24456, 25736), (25736, COMMAND_CENTER_X))),
    ):
        flight.lookahead, flight.protect = lookahead, protect
        for coil, next_stop in stops:
            flight.cruise(coil - (270 if coil in (21896, 24456, 25736) else 350))
            flight.coil(coil, min(16, ceil(((next_stop - coil) / 3.5 + 230) / 92)))
    flight.lookahead = 150
    flight.finish()
    return flight


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=INTEGRATION_DIR / "Stage4.state")
    parser.add_argument("--rom", type=Path, default=INTEGRATION_DIR / "rom.sfc")
    parser.add_argument("--output", type=Path, default=RECORDINGS_DIR / "tas" / "flight.npy")
    parser.add_argument("--coils", nargs="+", type=int, default=COILS)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--protect", type=int, default=0)
    parser.add_argument("--warehouse", action="store_true", help="Use TAS entry and tuned flight settings")
    args = parser.parse_args()
    if args.warehouse:
        args.state = INTEGRATION_DIR / "Wflightentry.state"
    env = SnesFastFactory(args.rom, skip_dsp=False)()
    if not env.em.set_state(read_state_bytes(args.state)):
        raise RuntimeError(f"Could not load {args.state}")
    result = warehouse_route(env, args.rom) if args.warehouse else generate(env, args.rom, tuple(args.coils), quick=args.quick, protect=args.protect)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, result.actions())


if __name__ == "__main__":
    main()
