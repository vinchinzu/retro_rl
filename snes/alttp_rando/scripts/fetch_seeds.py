#!/usr/bin/env python3
"""Fetch, patch, and boot-verify a multi-seed ALTTPR corpus into ``roms/alttp_rando/``.

Generates real ALTTPR v31 seeds via ``alttpr.com`` (using ``pyz3r`` +
``python-bps-continued``), caches the base BPS patch under
``roms/alttp_rando/base/``, applies per-seed patches to the verified JP 1.0
base ROM (``roms/zelda3_jp.sfc``), writes ``spoiler.json`` + ``seed_data.json``
+ patched ``.sfc``, optionally captures ``boot_first_play.state`` +
``boot_tape.npy`` in an isolated subprocess, and updates
``roms/alttp_rando/manifest.json``.

Usage::

    uv run python -m alttp_rando.scripts.fetch_seeds --count 5
    uv run python -m alttp_rando.scripts.fetch_seeds --count 5 --mode open --goal ganon
    uv run python -m alttp_rando.scripts.fetch_seeds --repatch
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from alttp_rando.env import compute_file_sha256
from alttp_rando.paths import (
    BASE_BPS_DIR,
    CORPUS_DIR,
    MANIFEST_PATH,
    SHARED_Z3_JP_ROM,
)
from alttp_rando.scripts.setup_rom import validate_z3_jp
from alttp_rando.seed import SeedEntry, load_manifest, parse_spoiler, save_manifest


def build_alttpr_settings(
    *,
    mode: str = "open",
    goal: str = "ganon",
    glitches: str = "none",
    weapons: str = "randomized",
    item_placement: str = "basic",
    dungeon_items: str = "standard",
    accessibility: str = "items",
    crystals_tower: str = "7",
    crystals_ganon: str = "7",
    spoilers: str = "on",
) -> dict[str, Any]:
    """Build an ``alttpr.com`` POST ``/api/randomizer`` settings payload."""
    return {
        "glitches": glitches,
        "item_placement": item_placement,
        "dungeon_items": dungeon_items,
        "accessibility": accessibility,
        "goal": goal,
        "crystals": {
            "ganon": str(crystals_ganon),
            "tower": str(crystals_tower),
        },
        "mode": mode,
        "entrances": "none",
        "hints": "on",
        "weapons": weapons,
        "item": {
            "pool": "normal",
            "functionality": "normal",
        },
        "tournament": False,
        "spoilers": spoilers,
        "lang": "en",
        "enemizer": {
            "boss_shuffle": "none",
            "enemy_shuffle": "none",
            "enemy_damage": "default",
            "enemy_health": "default",
            "pot_shuffle": "off",
        },
        "allow_quickswap": True,
    }


def _patch_rom_offline(
    base_rom_path: Path,
    bps_bytes: bytes,
    seed_data: dict[str, Any],
    output_rom_path: Path,
    *,
    menu_speed: str = "fast",
    heart_speed: str = "off",
    quickswap: bool = True,
) -> Path:
    """Apply cached base BPS + per-seed dict patch + QoL + checksum offline."""
    from pyz3r.rom import Rom

    rom = Rom(str(base_rom_path))
    rom.apply_bps_patch(patch=bps_bytes)
    size_mb = int(seed_data.get("size", 2) or 2)
    if size_mb > 2:
        rom.expand(newlenmb=size_mb)
    rom.apply_dict_patches(patches=seed_data["patch"])
    rom.heart_speed(heart_speed)
    rom.heart_color("red")
    rom.menu_speed(menu_speed)
    rom.quickswap(quickswap)
    rom.music(music=True)
    rom.msu1_resume(enable=True)
    rom.checksum()
    output_rom_path.parent.mkdir(parents=True, exist_ok=True)
    rom.write_to_file(str(output_rom_path))
    return output_rom_path


async def _fetch_base_bps(seed_obj: Any, base_bps_dir: Path) -> tuple[str, Path, bytes]:
    """Fetch (or read cached) ALTTPR base BPS into ``roms/alttp_rando/base/``."""
    import aiohttp

    base_bps_dir.mkdir(parents=True, exist_ok=True)
    async with aiohttp.request(
        method="get",
        url=seed_obj.uri("/api/h/" + seed_obj.hash),
        auth=seed_obj.auth,
        raise_for_status=True,
    ) as resp:
        info = await resp.json()

    bps_md5 = str(info["md5"])
    bps_path = base_bps_dir / f"{bps_md5}.bps"
    if bps_path.is_file() and bps_path.stat().st_size > 0:
        return bps_md5, bps_path, bps_path.read_bytes()

    bps_loc = str(info["bpsLocation"])
    url = bps_loc if bps_loc.startswith("http") else (seed_obj.baseurl + bps_loc)
    async with aiohttp.request(
        method="get",
        url=url,
        auth=seed_obj.auth,
        raise_for_status=True,
    ) as resp:
        bps_bytes = await resp.read()
    bps_path.write_bytes(bps_bytes)
    return bps_md5, bps_path, bps_bytes


async def fetch_one_seed(
    *,
    idx: int,
    base_rom_path: Path,
    corpus_dir: Path,
    settings: dict[str, Any],
    existing_hash: str | None = None,
) -> SeedEntry:
    """Generate (or retrieve) one ALTTPR seed and patch its ``.sfc`` ROM."""
    from pyz3r.alttpr import ALTTPR

    seed_dir = corpus_dir / f"seed_{idx}"
    seed_dir.mkdir(parents=True, exist_ok=True)

    if existing_hash:
        seed_obj = await ALTTPR.retrieve(existing_hash)
    else:
        seed_obj = await ALTTPR.generate(settings=settings)

    bps_md5, bps_path, bps_bytes = await _fetch_base_bps(seed_obj, corpus_dir / "base")
    mode = str(settings.get("mode", "open"))
    goal = str(settings.get("goal", "ganon"))
    weapons = str(settings.get("weapons", "randomized"))
    rom_path = seed_dir / f"alttpr_{mode}_seed{idx}.sfc"

    _patch_rom_offline(base_rom_path, bps_bytes, seed_obj.data, rom_path)

    spoiler_raw = seed_obj.data.get("spoiler") or {}
    spoiler_path = seed_dir / "spoiler.json"
    spoiler_path.write_text(json.dumps(spoiler_raw, indent=2) + "\n", encoding="utf-8")

    seed_data_record = {
        "idx": idx,
        "hash": seed_obj.hash,
        "url": seed_obj.url,
        "code": list(seed_obj.code),
        "bps_md5": bps_md5,
        "bps_file": bps_path.name,
        "size": seed_obj.data.get("size", 2),
        "logic": seed_obj.data.get("logic"),
        "generated": seed_obj.data.get("generated"),
        "settings": settings,
        "patch": seed_obj.data.get("patch", []),
    }
    (seed_dir / "seed_data.json").write_text(
        json.dumps(seed_data_record, indent=2) + "\n", encoding="utf-8"
    )

    # Sanity-parse spoiler to fail fast if format is unexpected.
    parsed = parse_spoiler(spoiler_path)
    actual_mode = str(parsed.settings.get("mode", mode))
    actual_goal = str(parsed.settings.get("goal", goal))
    actual_weapons = str(parsed.settings.get("weapons", weapons))

    return SeedEntry(
        idx=idx,
        seed_id=f"seed_{idx}",
        seed_hash=str(seed_obj.hash),
        rom_path=rom_path.resolve(),
        spoiler_path=spoiler_path.resolve(),
        state_path=None,
        mode=actual_mode,
        goal=actual_goal,
        weapons=actual_weapons,
        rom_sha256=compute_file_sha256(rom_path),
        seed_url=str(seed_obj.url),
        settings={
            **dict(parsed.settings),
            "code": list(seed_obj.code),
            "bps_md5": bps_md5,
        },
    )


def repatch_seed_dir(
    *,
    seed_dir: Path,
    base_rom_path: Path,
    base_bps_dir: Path = BASE_BPS_DIR,
) -> SeedEntry:
    """Re-patch one seed directory offline from ``seed_data.json`` + cached ``.bps``."""
    sd = json.loads((seed_dir / "seed_data.json").read_text(encoding="utf-8"))
    idx = int(sd["idx"])
    bps_path = base_bps_dir / str(sd["bps_file"])
    if not bps_path.is_file():
        raise FileNotFoundError(f"Missing cached base BPS: {bps_path}")
    settings = dict(sd.get("settings") or {})
    mode = str(settings.get("mode", "open"))
    rom_path = seed_dir / f"alttpr_{mode}_seed{idx}.sfc"
    _patch_rom_offline(base_rom_path, bps_path.read_bytes(), sd, rom_path)

    spoiler_path = seed_dir / "spoiler.json"
    parsed = parse_spoiler(spoiler_path) if spoiler_path.is_file() else None
    state_cand = seed_dir / "boot_first_play.state"
    return SeedEntry(
        idx=idx,
        seed_id=f"seed_{idx}",
        seed_hash=str(sd.get("hash", "")),
        rom_path=rom_path.resolve(),
        spoiler_path=spoiler_path.resolve() if spoiler_path.is_file() else None,
        state_path=state_cand.resolve() if state_cand.is_file() else None,
        mode=str(parsed.settings.get("mode", mode) if parsed else mode),
        goal=str(parsed.settings.get("goal", settings.get("goal", "ganon")) if parsed else settings.get("goal", "ganon")),
        weapons=str(parsed.settings.get("weapons", settings.get("weapons", "randomized")) if parsed else settings.get("weapons", "randomized")),
        rom_sha256=compute_file_sha256(rom_path),
        seed_url=str(sd.get("url", "")),
        settings={
            **(dict(parsed.settings) if parsed else settings),
            "code": list(sd.get("code") or []),
            "bps_md5": str(sd.get("bps_md5", "")),
        },
    )


def boot_seed_subprocess(rom_path: Path, *, mode: str, max_frames: int = 3600) -> dict[str, Any]:
    """Boot a patched ROM in an isolated subprocess and save ``boot_first_play.state``."""
    code = "\n".join(
        [
            "import json, sys",
            "from pathlib import Path",
            "import numpy as np",
            "from retro_harness.env import write_state_bytes",
            "from alttp_rando.env import make_rando_env",
            "from alttp_rando.boot import boot_alttpr_poweron",
            "rom = Path(sys.argv[1])",
            "mode = sys.argv[2]",
            "max_f = int(sys.argv[3])",
            "env = make_rando_env(rom, render=False, skip_dsp=True)",
            "res = boot_alttpr_poweron(env, mode=mode, max_frames=max_f)",
            "state_path = rom.parent / 'boot_first_play.state'",
            "tape_path = rom.parent / 'boot_tape.npy'",
            "if res.ok:",
            "    write_state_bytes(state_path, env.em.get_state())",
            "    np.save(tape_path, res.actions)",
            "snap = res.snapshot",
            "print(json.dumps({",
            "    'ok': res.ok, 'frames': res.frames, 'mode': res.mode, 'error': res.error,",
            "    'state_path': str(state_path) if res.ok else None,",
            "    'game_mode': snap.game_mode, 'submodule': snap.submodule,",
            "    'indoors': snap.indoors, 'room_id': snap.room_id, 'room_base_id': snap.room_base_id,",
            "    'screen_id': snap.screen_id, 'link_x': snap.link_x, 'link_y': snap.link_y,",
            "    'has_control': snap.has_control,",
            "}))",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-c", code, str(rom_path), mode, str(max_frames)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Boot subprocess failed for {rom_path} (rc={proc.returncode}): "
            f"{proc.stderr.strip() or proc.stdout.strip()}"
        )
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    return json.loads(lines[-1])


def _load_existing_manifest(manifest_path: Path) -> dict[int, SeedEntry]:
    if not manifest_path.is_file():
        return {}
    return {e.idx: e for e in load_manifest(manifest_path)}


async def _run_fetch(args: argparse.Namespace) -> int:
    if not SHARED_Z3_JP_ROM.is_file():
        raise FileNotFoundError(f"Missing JP 1.0 base ROM: {SHARED_Z3_JP_ROM}")
    validate_z3_jp(SHARED_Z3_JP_ROM.read_bytes(), path=SHARED_Z3_JP_ROM)

    corpus_dir: Path = args.corpus_dir
    manifest_path = corpus_dir / "manifest.json"
    entries_by_idx = _load_existing_manifest(manifest_path)

    if args.repatch:
        for seed_dir in sorted(corpus_dir.glob("seed_*")):
            if not (seed_dir / "seed_data.json").is_file():
                continue
            entry = repatch_seed_dir(
                seed_dir=seed_dir,
                base_rom_path=SHARED_Z3_JP_ROM,
                base_bps_dir=corpus_dir / "base",
            )
            entries_by_idx[entry.idx] = entry
            print(f"[repatch] {entry.seed_id}: {entry.rom_path.name} sha256={entry.rom_sha256[:12]}")
    else:
        settings = build_alttpr_settings(
            mode=args.mode,
            goal=args.goal,
            glitches=args.glitches,
            weapons=args.weapons,
            item_placement=args.item_placement,
            spoilers="on",
        )
        hashes = list(args.hashes or [])
        count = len(hashes) if hashes else args.count
        for offset in range(count):
            idx = args.start_idx + offset
            existing_hash = hashes[offset] if offset < len(hashes) else None
            entry = await fetch_one_seed(
                idx=idx,
                base_rom_path=SHARED_Z3_JP_ROM,
                corpus_dir=corpus_dir,
                settings=settings,
                existing_hash=existing_hash,
            )
            entries_by_idx[idx] = entry
            print(
                f"[fetched] {entry.seed_id}: hash={entry.seed_hash} "
                f"mode={entry.mode} rom={entry.rom_path.name} "
                f"sha256={entry.rom_sha256[:12]}"
            )

    if not args.skip_boot:
        for idx in sorted(entries_by_idx):
            entry = entries_by_idx[idx]
            if not args.force_boot and entry.state_path and entry.state_path.is_file():
                continue
            info = boot_seed_subprocess(
                entry.rom_path, mode=entry.mode, max_frames=args.boot_max_frames
            )
            if not info.get("ok"):
                raise RuntimeError(
                    f"Power-on boot failed for {entry.seed_id}: {info}"
                )
            state_path = Path(info["state_path"]).resolve()
            entries_by_idx[idx] = SeedEntry(
                idx=entry.idx,
                seed_id=entry.seed_id,
                seed_hash=entry.seed_hash,
                rom_path=entry.rom_path,
                spoiler_path=entry.spoiler_path,
                state_path=state_path,
                mode=entry.mode,
                goal=entry.goal,
                weapons=entry.weapons,
                rom_sha256=entry.rom_sha256,
                seed_url=entry.seed_url,
                settings=entry.settings,
            )
            print(
                f"[booted]  {entry.seed_id}: frames={info['frames']} "
                f"room=0x{info['room_base_id']:02X} xy=({info['link_x']},{info['link_y']}) "
                f"state={state_path.name}"
            )

    save_manifest(list(entries_by_idx.values()), manifest_path)
    print(f"Wrote manifest ({len(entries_by_idx)} seeds): {manifest_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=5, help="Number of seeds to fetch")
    parser.add_argument("--start-idx", type=int, default=1, help="First seed index")
    parser.add_argument("--mode", default="open", choices=("open", "standard"))
    parser.add_argument("--goal", default="ganon")
    parser.add_argument("--glitches", default="none")
    parser.add_argument("--weapons", default="randomized")
    parser.add_argument("--item-placement", default="basic")
    parser.add_argument("--hashes", nargs="*", help="Existing ALTTPR hashes to retrieve instead of generating")
    parser.add_argument("--corpus-dir", type=Path, default=CORPUS_DIR)
    parser.add_argument("--repatch", action="store_true", help="Offline re-patch from saved seed_data.json")
    parser.add_argument("--skip-boot", action="store_true", help="Skip power-on boot state generation")
    parser.add_argument("--force-boot", action="store_true", help="Rebuild boot_first_play.state even if present")
    parser.add_argument("--boot-max-frames", type=int, default=3600)
    args = parser.parse_args(argv)
    return asyncio.run(_run_fetch(args))


if __name__ == "__main__":
    raise SystemExit(main())
