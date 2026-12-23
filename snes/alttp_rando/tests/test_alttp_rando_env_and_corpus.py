"""Tests for ALTTPR env, corpus manifest, spoiler parser, and Clean power-on boot."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from alttp_rando.boot import PowerOnBootResult, boot_alttpr_poweron
from alttp_rando.env import (
    WRAM_SIZE,
    compute_file_sha256,
    read_env_snapshot,
    read_snapshot_from_wram,
    read_wram,
)
from alttp_rando.paths import CORPUS_DIR, MANIFEST_PATH
from alttp_rando.seed import (
    SeedEntry,
    SpoilerData,
    discover_seeds,
    load_manifest,
    parse_seed_spec,
    parse_spoiler,
    save_manifest,
)


class _FakeWramEnv:
    """Minimal synthetic env for testing Clean WRAM reads and power-on boot."""

    def __init__(self, script: list[tuple[int, int, bool, int, int, int, int]]) -> None:
        self.wram = bytearray(WRAM_SIZE)
        self._script = script
        self._idx = 0
        self.actions: list[np.ndarray] = []
        self._apply(0)

    def _apply(self, idx: int) -> None:
        gm, sub, ind, room, action, prog, hp = self._script[min(idx, len(self._script) - 1)]
        self.wram[0x10] = gm
        self.wram[0x11] = sub
        self.wram[0x1B] = 1 if ind else 0
        self.wram[0xA0] = room & 0xFF
        self.wram[0xA1] = (room >> 8) & 0xFF
        self.wram[0x5D] = action
        self.wram[0x22] = 2424 & 0xFF
        self.wram[0x23] = (2424 >> 8) & 0xFF
        self.wram[0x20] = 8568 & 0xFF
        self.wram[0x21] = (8568 >> 8) & 0xFF
        self.wram[0xF3C5] = prog
        self.wram[0xF36D] = hp
        self.wram[0xF36C] = hp

    def step(self, action: Any) -> tuple:
        self.actions.append(np.asarray(action, dtype=np.uint8))
        self._idx += 1
        self._apply(self._idx)
        return None, 0.0, False, False, {}


def test_read_wram_prefers_direct_wram_and_handles_expanded_sram() -> None:
    # Simulate stable-retro get_ram() with 32 KiB SRAM (0x2000 mirror + 0x8000 SRAM + 0x20000 WRAM).
    class _ExpandedSramEnv:
        def get_ram(self) -> np.ndarray:
            arr = np.zeros(0x2000 + 0x8000 + WRAM_SIZE, dtype=np.uint8)
            base = 0x2000 + 0x8000
            arr[base + 0x10] = 0x07
            arr[base + 0x1B] = 0x01
            arr[base + 0xA0] = 0x04
            arr[base + 0xA1] = 0x01
            arr[base + 0xF36D] = 24
            arr[base + 0xF36C] = 24
            return arr

    wram = read_wram(_ExpandedSramEnv())
    assert len(wram) == WRAM_SIZE
    snap = read_snapshot_from_wram(wram)
    assert snap.game_mode == 0x07
    assert snap.indoors is True
    assert snap.room_id == 0x0104
    assert snap.hp == 24
    assert snap.has_control is True


def test_compute_file_sha256(tmp_path: Path) -> None:
    p = tmp_path / "sample.bin"
    p.write_bytes(b"alttp_rando_test")
    digest = compute_file_sha256(p)
    assert len(digest) == 64
    assert digest == compute_file_sha256(str(p))


def test_parse_spoiler_extracts_locations_spheres_prizes_medallions(tmp_path: Path) -> None:
    raw = {
        "Light World": {
            "Link's House:1": "PieceOfHeart:1",
            "Chicken House:1": "ProgressiveGlove:1",
        },
        "Hyrule Castle": {
            "Link's Uncle:1": "MoonPearl:1",
            "Secret Passage:1": "MagicMirror:1",
        },
        "Eastern Palace": {
            "Eastern Palace - Map Chest:1": "BigKeyP1:1",
            "Eastern Palace - Prize:1": "Crystal7:1",
        },
        "Special": {
            "Turtle Rock Medallion:1": "Quake:1",
            "Misery Mire Medallion:1": "Bombos:1",
            "DiggingGameDigs": 12,
        },
        "playthrough": {
            "0": {"Light World": {"Link's House:1": "PieceOfHeart:1"}},
            "1": {"Hyrule Castle": {"Link's Uncle:1": "MoonPearl:1"}},
        },
        "meta": {
            "mode": "open",
            "goal": "ganon",
            "weapons": "randomized",
            "logic": "NoGlitches",
            "accessibility": "items",
        },
    }
    sp_path = tmp_path / "spoiler.json"
    sp_path.write_text(json.dumps(raw), encoding="utf-8")

    parsed = parse_spoiler(sp_path)
    assert isinstance(parsed, SpoilerData)
    assert parsed.locations["Link's House"] == "PieceOfHeart"
    assert parsed.locations["Link's Uncle"] == "MoonPearl"
    assert parsed.locations["Eastern Palace - Map Chest"] == "BigKeyP1"
    assert "Eastern Palace - Prize" not in parsed.locations
    assert parsed.prizes == {"Eastern Palace": "Crystal7"}
    assert parsed.medallions == {
        "Turtle Rock Medallion": "Quake",
        "Misery Mire Medallion": "Bombos",
    }
    assert len(parsed.spheres) == 2
    assert parsed.spheres[0] == {"Link's House": "PieceOfHeart"}
    assert parsed.spheres[1] == {"Link's Uncle": "MoonPearl"}
    assert parsed.settings["mode"] == "open"
    assert parsed.settings["goal"] == "ganon"


def test_manifest_roundtrip_and_discover_seeds(tmp_path: Path) -> None:
    s1 = tmp_path / "seed_1"
    s2 = tmp_path / "seed_2"
    s1.mkdir()
    s2.mkdir()
    rom1 = s1 / "alttpr_open_seed1.sfc"
    rom2 = s2 / "alttpr_open_seed2.sfc"
    rom1.write_bytes(b"\x00" * 16)
    rom2.write_bytes(b"\x01" * 16)
    sp1 = s1 / "spoiler.json"
    sp1.write_text(json.dumps({"meta": {"mode": "open", "goal": "ganon"}}), encoding="utf-8")

    entries = [
        SeedEntry(
            idx=2,
            seed_id="seed_2",
            seed_hash="HASH2",
            rom_path=rom2,
            rom_sha256="bbb",
        ),
        SeedEntry(
            idx=1,
            seed_id="seed_1",
            seed_hash="HASH1",
            rom_path=rom1,
            spoiler_path=sp1,
            rom_sha256="aaa",
        ),
    ]
    manifest = tmp_path / "manifest.json"
    save_manifest(entries, manifest, relative_to=tmp_path)

    loaded = load_manifest(manifest)
    assert [e.idx for e in loaded] == [1, 2]
    assert loaded[0].seed_hash == "HASH1"
    assert loaded[0].rom_path == rom1.resolve()

    filtered = discover_seeds(manifest_path=manifest, seed_spec="2,1")
    assert [e.idx for e in filtered] == [2, 1]

    by_rom = discover_seeds(roms=[rom1])
    assert len(by_rom) == 1
    assert by_rom[0].seed_id == "seed_1"
    assert by_rom[0].spoiler_path == sp1.resolve()

    assert parse_seed_spec("1,3-5,3") == [1, 3, 4, 5]


def test_boot_alttpr_poweron_synthetic_open_sequence() -> None:
    script = (
        [(0x55, 0x55, True, 0x55, 0, 0x55, 0)] * 50
        + [(0x00, 0x04, False, 0x00, 0, 0x00, 0)] * 50
        + [(0x01, 0x04, False, 0x00, 0, 0x00, 0)] * 25
        + [(0x04, 0x02, False, 0x00, 0, 0x00, 0)] * 35
        + [(0x01, 0x04, False, 0x00, 0, 0x00, 0)] * 20
        + [(0x1B, 0x02, False, 0x00, 0, 0x02, 0)] * 20
        + [(0x05, 0x00, True, 0x0104, 0, 0x02, 24)] * 10
        + [(0x07, 0x00, True, 0x0104, 0, 0x02, 24)] * 30
    )
    env = _FakeWramEnv(script)
    res = boot_alttpr_poweron(env, mode="open", max_frames=500, settle_frames=8)
    assert isinstance(res, PowerOnBootResult)
    assert res.ok is True
    assert res.mode == "open"
    assert res.actions.shape == (res.frames, 12)
    assert res.snapshot.has_control is True
    assert res.snapshot.room_base_id == 0x04
    # Verify zero opposing D-pad frames (SNES: UP=4, DOWN=5, LEFT=6, RIGHT=7).
    assert not np.any((res.actions[:, 4] > 0) & (res.actions[:, 5] > 0))
    assert not np.any((res.actions[:, 6] > 0) & (res.actions[:, 7] > 0))
    # Verify read_env_snapshot agrees.
    assert read_env_snapshot(env).room_id == 0x0104


def test_setup_rom_link_is_relative(tmp_path: Path) -> None:
    from alttp_rando.scripts import setup_rom

    shared = tmp_path / "shared" / "zelda3_jp.sfc"
    shared.parent.mkdir(parents=True)
    shared.write_bytes(b"dummy")
    local = tmp_path / "pkg" / "roms" / "zelda3_jp.sfc"
    orig = setup_rom.ROMS_DIR
    try:
        setup_rom.ROMS_DIR = local.parent
        setup_rom._link(shared, local)
    finally:
        setup_rom.ROMS_DIR = orig

    assert local.is_symlink()
    assert not os.readlink(local).startswith("/")
    assert local.resolve() == shared.resolve()


def test_play_cli_resolves_seed_and_rom(tmp_path: Path) -> None:
    from alttp_rando.scripts.play import build_parser, resolve_play_seed

    s1 = tmp_path / "seed_1"
    s1.mkdir()
    rom1 = s1 / "alttpr_open_seed1.sfc"
    rom1.write_bytes(b"\x00" * 16)
    manifest = tmp_path / "manifest.json"
    save_manifest(
        [
            SeedEntry(
                idx=1,
                seed_id="seed_1",
                seed_hash="ABC123XYZ",
                rom_path=rom1,
                mode="open",
            )
        ],
        manifest,
        relative_to=tmp_path,
    )

    # Index, seed_N, hash, and direct --rom all resolve to the patched seed.
    assert resolve_play_seed(seed="1", manifest_path=manifest).rom_path == rom1.resolve()  # type: ignore[union-attr]
    assert resolve_play_seed(seed="seed_1", manifest_path=manifest).rom_path == rom1.resolve()  # type: ignore[union-attr]
    assert resolve_play_seed(seed="ABC123XYZ", manifest_path=manifest).seed_id == "seed_1"  # type: ignore[union-attr]
    assert resolve_play_seed(rom=rom1, manifest_path=manifest).rom_path == rom1.resolve()  # type: ignore[union-attr]
    # Freeform label falls back to None (legacy JP vanilla flow).
    assert resolve_play_seed(seed="custom_label", manifest_path=manifest) is None

    parser = build_parser()
    parsed = parser.parse_args(["--seed", "1", "--rom", str(rom1), "--no-record", "--vanilla"])
    assert parsed.seed == "1"
    assert parsed.rom == rom1
    assert parsed.no_record is True
    assert parsed.vanilla is True


@pytest.mark.rom
def test_corpus_manifest_and_poweron_boot_seed1() -> None:
    if not MANIFEST_PATH.is_file():
        pytest.skip(f"ALTTPR corpus not fetched at {CORPUS_DIR}")
    entries = load_manifest(MANIFEST_PATH)
    assert len(entries) >= 1
    first = entries[0]
    assert first.rom_path.is_file()
    assert first.spoiler_path is not None and first.spoiler_path.is_file()
    sp = parse_spoiler(first.spoiler_path)
    assert len(sp.locations) >= 200
    assert len(sp.prizes) == 10

    # Run power-on boot in an isolated subprocess (one snes9x ROM per process).
    code = (
        "import json, sys; from pathlib import Path; "
        "from alttp_rando.env import make_rando_env; "
        "from alttp_rando.boot import boot_alttpr_poweron; "
        "env = make_rando_env(Path(sys.argv[1]), render=False, skip_dsp=True); "
        "res = boot_alttpr_poweron(env, mode=sys.argv[2], max_frames=3600); "
        "print(json.dumps(res.to_dict()))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code, str(first.rom_path), first.mode],
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(proc.stdout.strip().splitlines()[-1])
    assert info["ok"] is True
    assert info["in_links_house"] is True
    assert info["has_control"] is True
    assert info["frames"] < 1500
