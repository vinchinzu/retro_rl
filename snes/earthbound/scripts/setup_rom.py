#!/usr/bin/env python3
"""Validate and link a legally supplied EarthBound (USA v1.0) ROM into snes/earthbound/."""

from __future__ import annotations

import hashlib
import sys
import zipfile
from pathlib import Path

from retro_harness.env import GameSpec, link_rom_into_integration

GAME_DIR = Path(__file__).resolve().parents[1]
GAME = GameSpec("EarthBound-Snes", GAME_DIR)
ROM_SHA1 = "d67a8ef36ef616bc39306aa1b486e1bd3047815a"
ROM_SIZE = 3 * 1024 * 1024
ROM_DEST = GAME_DIR / "roms" / "EarthBound.sfc"


def checked_rom(raw: bytes) -> bytes:
    if len(raw) == ROM_SIZE + 512:
        raw = raw[512:]
    if len(raw) != ROM_SIZE:
        raise ValueError(f"expected {ROM_SIZE} bytes (unheadered 3 MiB), got {len(raw)}")
    sha1 = hashlib.sha1(raw).hexdigest()
    if sha1 != ROM_SHA1:
        raise ValueError(f"unexpected ROM SHA-1 {sha1} (expected US v1.0 {ROM_SHA1})")
    return raw


def setup_rom(source: Path) -> Path:
    if source.suffix.lower() == ".zip":
        with zipfile.ZipFile(source) as zf:
            members = [n for n in zf.namelist() if Path(n).suffix.lower() in {".sfc", ".smc"}]
            if len(members) != 1:
                raise ValueError(f"archive must contain exactly one SNES ROM, found {members}")
            data = zf.read(members[0])
    else:
        data = source.read_bytes()
    data = checked_rom(data)
    ROM_DEST.parent.mkdir(parents=True, exist_ok=True)
    ROM_DEST.write_bytes(data)
    link_rom_into_integration(ROM_DEST, GAME.states_dir)
    print(f"ROM ready: {ROM_DEST.relative_to(GAME_DIR)} (SHA-1 {ROM_SHA1})")
    return ROM_DEST


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if args:
        src = Path(args[0])
    else:
        src = GAME_DIR.parents[1] / "roms" / "EarthBound.smc"
    setup_rom(src)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
