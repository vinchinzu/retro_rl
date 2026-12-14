"""ROM bootstrap helpers: locate, link, and verify the UWNH ROM."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
from typing import Iterable


from .paths import (
    CANONICAL_ROM_NAME,
    DEFAULT_STATE,
    GAME_DIR,
    GAME_ID,
    INTEGRATION_DIR,
    PROJECT_DIR,
    REPO_ROOT,
    REQUIRED_STATES,
    ROMS_DIR,
)

ROOT_DIR = REPO_ROOT
ROM_DIR = ROMS_DIR


def _state_path(state: str) -> Path:
    return INTEGRATION_DIR / f"{state}.state"


def _canonical_rom_path() -> Path:
    return ROM_DIR / CANONICAL_ROM_NAME


def _integration_rom_path() -> Path:
    return INTEGRATION_DIR / "rom.sfc"


def _integration_sha_path() -> Path:
    return INTEGRATION_DIR / "rom.sha"


def _format_paths(paths: Iterable[Path]) -> str:
    return "\n".join(f"  - {path}" for path in paths)


def _sha1(path: Path) -> str:
    digest = hashlib.sha1()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _replace_symlink(link_path: Path, target: Path) -> None:
    if link_path.exists() or link_path.is_symlink():
        if link_path.is_dir() and not link_path.is_symlink():
            raise RuntimeError(f"refusing to replace directory: {link_path}")
        link_path.unlink()
    relative_target = Path(os.path.relpath(target, start=link_path.parent))
    link_path.symlink_to(relative_target)


def available_states() -> list[str]:
    if not INTEGRATION_DIR.exists():
        return []
    return sorted(path.stem for path in INTEGRATION_DIR.glob("*.state"))


def list_candidate_roms(rom_dir: Path = ROM_DIR) -> list[Path]:
    candidates: list[Path] = []
    if not rom_dir.exists():
        return candidates

    for path in sorted(rom_dir.iterdir()):
        if not path.is_file():
            continue
        if path.suffix.lower() not in {".sfc", ".smc"}:
            continue
        name = path.name.lower()
        if "uwnh" in name or ("uncharted" in name and "waters" in name):
            candidates.append(path)
    return candidates


def resolve_rom_path(explicit_rom: str | None) -> Path:
    if explicit_rom:
        rom_path = Path(explicit_rom).expanduser().resolve()
        if not rom_path.exists():
            raise FileNotFoundError(f"ROM path does not exist: {rom_path}")
        return rom_path

    canonical = _canonical_rom_path()
    if canonical.exists():
        return canonical.resolve()

    candidates = list_candidate_roms()
    if len(candidates) == 1:
        return candidates[0].resolve()
    if len(candidates) > 1:
        raise FileNotFoundError(
            "Found multiple possible UWNH ROMs. Re-run with --rom.\n"
            f"{_format_paths(candidates)}"
        )

    known_roms = [
        path for path in sorted(ROM_DIR.iterdir())
        if path.is_file() and path.suffix.lower() in {".sfc", ".smc"}
    ] if ROM_DIR.exists() else []
    extra = f"\nAvailable ROM-like files:\n{_format_paths(known_roms)}" if known_roms else ""
    raise FileNotFoundError(
        "No UWNH ROM found under ../roms. Place a headerless US ROM there or pass --rom."
        f"{extra}"
    )


def bootstrap_rom(explicit_rom: str | None, force: bool = False) -> tuple[Path, str]:
    rom_path = resolve_rom_path(explicit_rom)
    canonical_rom = _canonical_rom_path()
    integration_rom = _integration_rom_path()

    ROM_DIR.mkdir(parents=True, exist_ok=True)
    INTEGRATION_DIR.mkdir(parents=True, exist_ok=True)

    if canonical_rom.exists() and canonical_rom.resolve() != rom_path and not force:
        raise RuntimeError(
            f"Canonical ROM already points to a different file: {canonical_rom.resolve()}\n"
            "Re-run with --force to replace it."
        )

    if canonical_rom.resolve() != rom_path if canonical_rom.exists() else True:
        _replace_symlink(canonical_rom, rom_path)

    _replace_symlink(integration_rom, canonical_rom)
    rom_sha = _sha1(canonical_rom.resolve())
    _integration_sha_path().write_text(f"{rom_sha}\n", encoding="ascii")
    return canonical_rom.resolve(), rom_sha


def integration_ready() -> bool:
    return _integration_rom_path().exists() and _integration_sha_path().exists()


def cmd_bootstrap_rom(args: argparse.Namespace) -> int:
    rom_path, rom_sha = bootstrap_rom(args.rom, force=args.force)
    print(f"[ROM] {rom_path}")
    print(f"[SHA1] {rom_sha}")
    print(f"[LINK] {_integration_rom_path()} -> {os.readlink(_integration_rom_path())}")
    return 0


def cmd_list_states(_args: argparse.Namespace) -> int:
    states = set(available_states())
    if not states:
        print("No published states found.")
    for state in REQUIRED_STATES:
        status = "present" if state in states else "missing"
        print(f"{status:7s} {state}")
    extras = sorted(states.difference(REQUIRED_STATES))
    for state in extras:
        print(f"extra   {state}")
    return 0
