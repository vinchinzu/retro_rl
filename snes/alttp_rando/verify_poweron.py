"""Independent power-on verifier for ALTTP Randomizer banked ``.npz`` tapes.

Replays a tape from power-on through an ``InputOnly`` wrapper exposing only
``reset``, ``step``, and read-only RAM access (zero state loads, zero RAM writes).
Tracks checks, items, pendants, crystals, Ganon defeat, Triforce, and Credits
strictly from read-only WRAM/SRAM.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import json
from pathlib import Path
import sys
from typing import Any

from alttp_rando.tape import (
    RouteTape,
    compute_file_sha256,
    opposing_dpad_frames,
    read_env_wram_bytes,
)

# ALTTP / ALTTPR v31 read-only WRAM/SRAM offsets
_ADDR_GAME_MODE = 0x0010
_ADDR_SUBMODULE = 0x0011
_ADDR_INDOORS = 0x001B
_ADDR_SCREEN_ID = 0x008A
_ADDR_ROOM_ID = 0x00A0
_ADDR_DUNGEON_ID = 0x040C
_ADDR_DARK_WORLD = 0x0FFF

_ADDR_ROOM_FLAGS_START = 0xF000
_ADDR_ROOM_FLAGS_END = 0xF280
_ADDR_OW_FLAGS_START = 0xF280
_ADDR_OW_FLAGS_END = 0xF300

_ADDR_INV_START = 0xF340
_ADDR_SWORD = 0xF359
_ADDR_SHIELD = 0xF35A
_ADDR_ARMOR = 0xF35B
_ADDR_MAX_HP = 0xF36C
_ADDR_HP = 0xF36D
_ADDR_PENDANTS = 0xF374
_ADDR_CRYSTALS = 0xF37A
_ADDR_SPLIT_ITEMS = 0xF38C
_ADDR_SPLIT_BOW = 0xF38E

_MODE_DUNGEON = 0x07
_MODE_OVERWORLD = 0x09
_MODE_TRIFORCE = 0x19
_MODE_CREDITS = 0x1A

_GANON_ROOM_ID = 0x0000
_ROOM_BOSS_DEAD_BIT = 0x0800
_ROOM_CHECK_MASK = 0x07F0  # chests 0-3 (0x0010..0x0080), chest4/standing (0x0100/0x0200), key/item (0x0400)
_OW_ITEM_BIT = 0x40

# Named core SRAM progression slots for fallback read-only tracking when state.py is unavailable
_CORE_ITEM_OFFSETS: tuple[tuple[str, int], ...] = (
    ("Bow", 0xF340),
    ("Boomerang", 0xF341),
    ("Hookshot", 0xF342),
    ("Bombs", 0xF343),
    ("Mushroom/Powder", 0xF344),
    ("Fire Rod", 0xF345),
    ("Ice Rod", 0xF346),
    ("Bombos", 0xF347),
    ("Ether", 0xF348),
    ("Quake", 0xF349),
    ("Lamp", 0xF34A),
    ("Hammer", 0xF34B),
    ("Shovel/Flute", 0xF34C),
    ("Bug Net", 0xF34D),
    ("Book of Mudora", 0xF34E),
    ("Cane of Somaria", 0xF350),
    ("Cane of Byrna", 0xF351),
    ("Magic Cape", 0xF352),
    ("Magic Mirror", 0xF353),
    ("Gloves", 0xF354),
    ("Pegasus Boots", 0xF355),
    ("Flippers", 0xF356),
    ("Moon Pearl", 0xF357),
    ("Sword", _ADDR_SWORD),
    ("Shield", _ADDR_SHIELD),
    ("Armor", _ADDR_ARMOR),
)


class InputOnly:
    """Strict input-only emulator facade exposing only ``reset``, ``step``, and read-only RAM."""

    __slots__ = ("_get_ram", "_read_wram", "reset", "step")

    def __init__(self, env: Any) -> None:
        self.reset = env.reset
        self.step = env.step
        self._get_ram = env.get_ram
        self._read_wram: Callable[[], bytes] = lambda: read_env_wram_bytes(env)

    def get_ram(self) -> Any:
        raw = self._get_ram()
        if hasattr(raw, "copy"):
            arr = raw.copy()
            if hasattr(arr, "setflags"):
                arr.setflags(write=False)
            return arr
        return bytes(raw)

    @property
    def wram(self) -> bytes:
        return self._read_wram()


def _default_make_env(rom_path: Path) -> Any:
    from alttp_rando.env import make_rando_env

    return make_rando_env(rom_path, render=False, skip_dsp=True)


def _try_read_perception(wram: bytes, frame: int) -> Any | None:
    try:
        from alttp_rando.state import read_perception
    except ImportError:
        return None
    try:
        return read_perception(wram, frame=frame)
    except Exception:
        return None


def _read_u16(wram: bytes, addr: int) -> int:
    return wram[addr] | (wram[addr + 1] << 8)


def _count_raw_sram_checks(wram: bytes) -> int:
    """Count set chest/standing-item bits across room flags ($F000-$F27F) and OW ($F280-$F2FF)."""
    if len(wram) <= _ADDR_OW_FLAGS_END:
        return 0
    total = 0
    for off in range(_ADDR_ROOM_FLAGS_START, _ADDR_ROOM_FLAGS_END, 2):
        val = (wram[off] | (wram[off + 1] << 8)) & _ROOM_CHECK_MASK
        if val:
            total += val.bit_count()
    for off in range(_ADDR_OW_FLAGS_START, _ADDR_OW_FLAGS_END):
        if wram[off] & _OW_ITEM_BIT:
            total += 1
    return total


def _snapshot_core_items(wram: bytes) -> dict[str, int]:
    if len(wram) <= _ADDR_SPLIT_BOW:
        return {}
    out: dict[str, int] = {}
    for name, off in _CORE_ITEM_OFFSETS:
        val = int(wram[off])
        if off == _ADDR_SWORD and val == 0xFF:
            continue
        if val > 0:
            out[name] = val
    return out


class _AlttpMilestoneTracker:
    """Observe checks, items, pendants, crystals, Ganon, Triforce, and Credits from read-only WRAM."""

    def __init__(self) -> None:
        self.gameplay_started: bool = False
        self.gameplay_start_frame: int | None = None
        self.collected_checks: list[str] = []
        self._collected_set: set[str] = set()
        self.check_frames: dict[str, int] = {}
        self.raw_sram_checks_max: int = 0

        self.items_gained: list[dict[str, Any]] = []
        self._seen_item_levels: dict[str, int] = {}

        self.pendants_mask: int = 0
        self.pendant_frames: dict[int, int] = {}
        self.crystals_mask: int = 0
        self.crystal_frames: dict[int, int] = {}

        self.ganon_defeated_frame: int | None = None
        self.triforce_frame: int | None = None
        self.credits_frame: int | None = None

        self.last_game_mode: int = 0
        self.last_room_id: int = 0
        self.last_screen_id: int = 0
        self.last_hp: int = 0
        self.last_max_hp: int = 0
        self.last_region: str = ""

    def observe_wram(self, frame: int, wram: bytes) -> None:
        if len(wram) <= _ADDR_SPLIT_BOW:
            return
        game_mode = int(wram[_ADDR_GAME_MODE])
        room_id = _read_u16(wram, _ADDR_ROOM_ID)
        screen_id = int(wram[_ADDR_SCREEN_ID])
        hp = int(wram[_ADDR_HP])
        max_hp = int(wram[_ADDR_MAX_HP])

        # Ignore pre-boot uninitialized WRAM until live gameplay starts (3+ hearts = >=24).
        if not self.gameplay_started:
            if game_mode in (_MODE_DUNGEON, _MODE_OVERWORLD) and max_hp >= 24:
                self.gameplay_started = True
                self.gameplay_start_frame = int(frame)
                self._seen_item_levels = _snapshot_core_items(wram)
                perc0 = _try_read_perception(wram, frame)
                if perc0 is not None:
                    for chk in sorted(getattr(perc0, "collected_checks", ())):
                        self._collected_set.add(str(chk))
                        self.collected_checks.append(str(chk))
            else:
                return

        self.last_game_mode = game_mode
        self.last_room_id = room_id
        self.last_screen_id = screen_id
        self.last_hp = hp
        self.last_max_hp = max_hp

        perc = _try_read_perception(wram, frame)
        if perc is not None:
            self.last_region = str(getattr(perc, "current_region", "") or "")
            for chk in sorted(getattr(perc, "collected_checks", ())):
                chk_s = str(chk)
                if chk_s not in self._collected_set:
                    self._collected_set.add(chk_s)
                    self.collected_checks.append(chk_s)
                    self.check_frames[chk_s] = int(frame)

        raw_cnt = _count_raw_sram_checks(wram)
        if raw_cnt > self.raw_sram_checks_max:
            self.raw_sram_checks_max = raw_cnt

        cur_items = _snapshot_core_items(wram)
        for name, level in cur_items.items():
            prev = self._seen_item_levels.get(name, 0)
            if level > prev:
                self._seen_item_levels[name] = level
                self.items_gained.append({"item": name, "level": level, "frame": int(frame)})

        pendants = int(wram[_ADDR_PENDANTS]) & 0x07
        if pendants != self.pendants_mask:
            for bit in range(3):
                mask = 1 << bit
                if (pendants & mask) and bit not in self.pendant_frames:
                    self.pendant_frames[bit] = int(frame)
            self.pendants_mask |= pendants

        crystals = int(wram[_ADDR_CRYSTALS]) & 0x7F
        if crystals != self.crystals_mask:
            for bit in range(7):
                mask = 1 << bit
                if (crystals & mask) and bit not in self.crystal_frames:
                    self.crystal_frames[bit] = int(frame)
            self.crystals_mask |= crystals

        if self.ganon_defeated_frame is None:
            ganon_room_flags = _read_u16(wram, _ADDR_ROOM_FLAGS_START + 2 * _GANON_ROOM_ID)
            if (ganon_room_flags & _ROOM_BOSS_DEAD_BIT) or game_mode in (_MODE_TRIFORCE, _MODE_CREDITS):
                self.ganon_defeated_frame = int(frame)

        if self.triforce_frame is None and game_mode == _MODE_TRIFORCE:
            self.triforce_frame = int(frame)

        if self.credits_frame is None and game_mode == _MODE_CREDITS:
            self.credits_frame = int(frame)

    def observe_env(self, frame: int, env: Any) -> None:
        self.observe_wram(frame, read_env_wram_bytes(env))


def verify_poweron_tape(
    rom: Path | str,
    tape_path: Path | str,
    *,
    require_clear: bool = False,
    env_factory: Callable[[Path], Any] | None = None,
) -> dict[str, Any]:
    """Replay ``tape_path`` from power-on via ``InputOnly`` and verify all Clean invariants."""
    rom_path = Path(rom)
    path = Path(tape_path)

    tape = RouteTape(path, rom_path)
    tape.load(verify_rom=True)

    opposing = opposing_dpad_frames(tape.frames)
    if opposing:
        raise ValueError(f"{opposing} frames contain opposing D-pad inputs")

    tracker = _AlttpMilestoneTracker()
    make_env = env_factory if env_factory is not None else _default_make_env
    env = make_env(rom_path)
    try:
        input_only = InputOnly(env)
        tape.replay(input_only, on_frame=lambda f, io_env: tracker.observe_env(f, io_env))

        # Final frame observation ensures even a 0-step boot-only tape is read.
        tracker.observe_env(len(tape.frames), input_only)

        checkpoint = tape.checkpoint
        steps = list(checkpoint.get("steps", ()))
        if steps:
            last = steps[-1]
            if last.get("hp_after") is not None and tracker.gameplay_started:
                expected_hp = int(last["hp_after"])
                if tracker.last_hp != expected_hp:
                    raise ValueError(
                        f"Final HP mismatch: replay={tracker.last_hp}, checkpoint={expected_hp}"
                    )

        pendants_count = int(tracker.pendants_mask).bit_count()
        crystals_count = int(tracker.crystals_mask).bit_count()
        ganon_defeated = tracker.ganon_defeated_frame is not None
        triforce_reached = tracker.triforce_frame is not None
        credits_reached = tracker.credits_frame is not None
        clear_verified = bool(ganon_defeated and (credits_reached or triforce_reached))

        checks_count = max(len(tracker.collected_checks), tracker.raw_sram_checks_max)
        summary: dict[str, Any] = {
            "ok": True,
            "tape": str(path),
            "tape_sha256": tape.tape_sha256,
            "tape_file_sha256": compute_file_sha256(path),
            "rom_sha256": tape.rom_sha256,
            "seed_id": tape.seed_id,
            "mode": tape.mode,
            "boot_frames": tape.boot_frames,
            "power_on_frames": len(tape.frames),
            "matched_boundaries": len(tape.boundaries),
            "state_loads": 0,
            "ram_writes": 0,
            "opposing_dpad_frames": opposing,
            "gameplay_started": tracker.gameplay_started,
            "gameplay_start_frame": tracker.gameplay_start_frame,
            "step_attempts": len(steps),
            "step_successes": sum(1 for s in steps if isinstance(s, dict) and s.get("success")),
            "checks_count": checks_count,
            "collected_checks": list(tracker.collected_checks),
            "check_frames": dict(tracker.check_frames),
            "raw_sram_checks": tracker.raw_sram_checks_max,
            "items_gained": list(tracker.items_gained),
            "pendants_mask": tracker.pendants_mask,
            "pendants_count": pendants_count,
            "pendant_frames": {str(k): v for k, v in tracker.pendant_frames.items()},
            "crystals_mask": tracker.crystals_mask,
            "crystals_count": crystals_count,
            "crystal_frames": {str(k): v for k, v in tracker.crystal_frames.items()},
            "ganon_defeated": ganon_defeated,
            "ganon_defeated_frame": tracker.ganon_defeated_frame,
            "triforce_reached": triforce_reached,
            "triforce_frame": tracker.triforce_frame,
            "credits_reached": credits_reached,
            "credits_frame": tracker.credits_frame,
            "clear_verified": clear_verified,
            "final_game_mode": f"0x{tracker.last_game_mode:02X}",
            "final_room_id": f"0x{tracker.last_room_id:04X}",
            "final_screen_id": f"0x{tracker.last_screen_id:02X}",
            "final_region": tracker.last_region,
            "final_hp": tracker.last_hp,
            "max_hp": tracker.last_max_hp,
        }
        if require_clear and not clear_verified:
            missing = [
                name
                for name, ok in (
                    ("ganon_defeated", ganon_defeated),
                    ("triforce_or_credits", credits_reached or triforce_reached),
                )
                if not ok
            ]
            raise ValueError(f"Power-on clear verification failed; missing milestones: {missing}")
        return summary
    finally:
        close_fn = getattr(env, "close", None)
        if callable(close_fn):
            close_fn()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m alttp_rando.verify_poweron",
        description="Verify an ALTTP Rando .npz tape from power-on using InputOnly replay.",
    )
    parser.add_argument("rom", type=Path, help="Seed .sfc ROM path")
    parser.add_argument("tape", type=Path, help="Banked .npz tape path")
    parser.add_argument(
        "--require-clear",
        action="store_true",
        help="Exit non-zero unless Ganon defeat and Triforce/Credits occurred",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    report = verify_poweron_tape(args.rom, args.tape, require_clear=args.require_clear)
    print(json.dumps(report, indent=2))
    return 0


__all__ = [
    "InputOnly",
    "build_parser",
    "main",
    "verify_poweron_tape",
]


if __name__ == "__main__":
    sys.exit(main())
