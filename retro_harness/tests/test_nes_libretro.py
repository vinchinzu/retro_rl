"""Unit and integration tests for NES libretro fast-core support (Mesen, Nestopia, FCEUmm)."""

from __future__ import annotations

import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from retro_harness.cores import (
    NTSC_NES_FPS,
    PAL_NES_FPS,
    CoreSpec,
    core_ids,
    detect_state_backend,
    get_core,
    inspect_cores,
    list_cores,
    registered_cores,
    tag_state,
    unwrap_state,
)
from retro_harness.fastcore import StateSlots
from retro_harness.fastcore.nes import BUILT_LIB, verify
from retro_harness.fastcore.pool import make_state_slots
from retro_harness.libretro import (
    NES_JOYPAD_MASK,
    NES_NUM_BUTTONS,
    NES_RAM_SIZE,
    buttons_to_joypad_mask,
    core_extension,
    find_libretro_core,
    list_libretro_cores,
    make_libretro_env,
)
from retro_harness.search import NES_BUTTONS, SNES_BUTTONS, chord

REPO_ROOT = Path(__file__).resolve().parents[2]


def _find_nes_rom() -> Path | None:
    candidates = [
        REPO_ROOT / "nes" / "smb" / "roms" / "Super Mario Bros..nes",
        REPO_ROOT / "nes" / "kirby_adventure" / "roms" / "Kirby's Adventure.nes",
        REPO_ROOT / "roms" / "Super Mario Bros..nes",
    ]
    for path in candidates:
        if path.is_file():
            return path
    for base in (
        REPO_ROOT / "nes" / "smb" / "roms",
        REPO_ROOT / "nes" / "kirby_adventure" / "roms",
        REPO_ROOT / "roms" / "Nintendo" / "NES",
    ):
        if base.is_dir():
            for rom in sorted(base.glob("*.nes")):
                if rom.is_file():
                    return rom
    return None


def test_nes_rational_fps_constants() -> None:
    assert NTSC_NES_FPS == Fraction(39375000, 655171)
    assert PAL_NES_FPS == Fraction(53203425, 1063920)
    assert pytest.approx(float(NTSC_NES_FPS), rel=1e-9) == 60.098813897440515
    assert pytest.approx(float(PAL_NES_FPS), rel=1e-9) == 50.00697890818858


def test_nes_cores_registered_and_backward_compatible() -> None:
    # Default CoreSpec.system stays "snes" for backward compatibility.
    default_spec = CoreSpec(id="tmp_snes", display_name="Tmp", kind="libretro")
    assert default_spec.system == "snes"
    assert get_core("bsnes").system == "snes"
    assert get_core("snes9x").system == "snes"

    for backend, expected_name, raw_magic in (
        ("mesen", "mesen", b"MST\x00\x01"),
        ("nestopia", "nestopia", b"NST\x1a\x18"),
        ("fceumm", "fceumm", b"FCS\x00\x01"),
    ):
        spec = get_core(backend)
        assert spec.system == "nes"
        assert spec.kind == "libretro"
        assert expected_name in spec.core_names
        assert spec.native_fps == NTSC_NES_FPS
        assert spec.supports_state_slots is True
        # fceumm is stable-retro's own core: its states must load there as they are.
        assert spec.tag_states is (backend != "fceumm")
        assert detect_state_backend(raw_magic) == backend
        tagged = tag_state(backend, raw_magic)
        assert detect_state_backend(tagged) == backend
        ident, raw = unwrap_state(tagged)
        assert ident == backend
        assert raw == raw_magic

    nes_ids = core_ids(system="nes")
    assert {"mesen", "nestopia", "fceumm"}.issubset(set(nes_ids))
    assert "bsnes" not in nes_ids

    snes_ids = core_ids(system="snes")
    assert "bsnes" in snes_ids
    assert "mesen" not in snes_ids

    assert [s.id for s in list_cores(system="nes")] == list(nes_ids)
    assert set(registered_cores(system="nes")) == set(nes_ids)

    inspected = inspect_cores(system="nes")
    assert all(row["system"] == "nes" for row in inspected)
    assert {"mesen", "nestopia", "fceumm"}.issubset({row["id"] for row in inspected})


def test_nes_9button_joypad_mask_conversion() -> None:
    # Exact RETRO_DEVICE_ID_JOYPAD_* bit positions matching search.NES_BUTTONS:
    # B=0, NULL=1 (ignored), SELECT=2, START=3, UP=4, DOWN=5, LEFT=6, RIGHT=7, A=8
    expected_bits = {
        "B": 1 << 0,
        "SELECT": 1 << 2,
        "START": 1 << 3,
        "UP": 1 << 4,
        "DOWN": 1 << 5,
        "LEFT": 1 << 6,
        "RIGHT": 1 << 7,
        "A": 1 << 8,
    }
    assert len(NES_BUTTONS) == NES_NUM_BUTTONS == 9
    for idx, name in enumerate(NES_BUTTONS):
        row = np.zeros(NES_NUM_BUTTONS, dtype=np.int8)
        row[idx] = 1
        mask = buttons_to_joypad_mask(row, system="nes")
        if name == "NULL":
            assert mask == 0
        else:
            assert mask == expected_bits[name]
            assert buttons_to_joypad_mask(chord(name, system="nes"), system="nes") == expected_bits[name]

    # Combined chord (RIGHT + B + A)
    combo = chord("R+B+A", system="nes")
    assert buttons_to_joypad_mask(combo, system="nes") == (1 << 7) | (1 << 0) | (1 << 8)

    # All-ones 12-button row passed to NES clears bit 1 (NULL) and bits >= 9.
    assert buttons_to_joypad_mask(np.ones(12, dtype=np.int8), system="nes") == NES_JOYPAD_MASK

    # SNES 12-button row preserves all 12 bits 0..11.
    assert len(SNES_BUTTONS) == 12
    assert buttons_to_joypad_mask(np.ones(12, dtype=np.int8), system="snes") == 0x0FFF
    assert buttons_to_joypad_mask(chord("R+Y+X+l+r", system="snes"), system="snes") == (
        (1 << 7) | (1 << 1) | (1 << 9) | (1 << 10) | (1 << 11)
    )


def test_list_and_find_nes_libretro_cores_discovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ext = core_extension()
    for name in ("mesen", "nestopia", "fceumm", "snes9x"):
        (tmp_path / f"{name}_libretro{ext}").write_bytes(b"stub")

    monkeypatch.setenv("RETRO_CORES_DIR", str(tmp_path))
    monkeypatch.delenv("RETRO_LIBRETRO_CORE", raising=False)
    monkeypatch.delenv("SMEDIT_LIBRETRO_CORE", raising=False)

    for name in ("mesen", "nestopia", "fceumm"):
        found = find_libretro_core((name,), include_smedit=False)
        assert found == (tmp_path / f"{name}_libretro{ext}").resolve()

    all_found = {name for name, _ in list_libretro_cores()}
    assert {"mesen", "nestopia", "fceumm", "snes9x"}.issubset(all_found)

    nes_found = {name for name, _ in list_libretro_cores(system="nes")}
    assert {"mesen", "nestopia", "fceumm"}.issubset(nes_found)
    assert "snes9x" not in nes_found

    snes_found = {name for name, _ in list_libretro_cores(system="snes")}
    assert "snes9x" in snes_found
    assert "mesen" not in snes_found
    assert "nestopia" not in snes_found


@pytest.mark.parametrize("backend", ["mesen", "nestopia", "fceumm"])
def test_nes_libretro_real_rom_integration(backend: str) -> None:
    rom = _find_nes_rom()
    if rom is None:
        pytest.skip("no local .nes ROM found")

    spec = get_core(backend)
    core_so = find_libretro_core(spec.core_names, env_var=spec.env_var, include_smedit=False)
    if core_so is None:
        pytest.skip(f"libretro core {backend!r} not installed")

    env = make_libretro_env(rom, backend=backend, render=False, audio=False)
    try:
        assert env.system == "nes"
        assert env.num_buttons == NES_NUM_BUTTONS
        assert len(env.wram) == NES_RAM_SIZE
        assert 0x0000 in env.data.memory.blocks
        assert 0x7E0000 not in env.data.memory.blocks
        assert len(env.data.memory.blocks[0x0000]) == NES_RAM_SIZE

        obs, info = env.reset()
        assert obs is None
        assert info == {}

        idle = np.zeros(NES_NUM_BUTTONS, dtype=np.int8)
        for _ in range(120):
            env.step(idle)

        ram_120 = env.get_ram()
        assert ram_120.dtype == np.uint8
        assert len(ram_120) >= NES_RAM_SIZE
        assert ram_120[:NES_RAM_SIZE].tobytes() == bytes(env.wram)
        assert ram_120[:NES_RAM_SIZE].tobytes() == env.data.memory.blocks[0x0000]

        # Live RAM write via data.memory.assign works on NES block 0x0000.
        orig_byte = int(env.wram[0x00FF])
        env.data.memory.assign(0x00FF, "|u1", (orig_byte ^ 0x5A) & 0xFF)
        assert int(env.wram[0x00FF]) == ((orig_byte ^ 0x5A) & 0xFF)
        env.data.memory.assign(0x00FF, "|u1", orig_byte)

        # Save/restore determinism via get_state/set_state with RHST tag.
        snap = env.em.get_state()
        assert detect_state_backend(snap) == backend
        start_act = chord("ST", system="nes")
        for _ in range(10):
            env.step(start_act)
        for _ in range(20):
            env.step(idle)
        ram_a = bytes(env.wram)

        assert env.em.set_state(snap) is True
        for _ in range(10):
            env.step(start_act)
        for _ in range(20):
            env.step(idle)
        ram_b = bytes(env.wram)
        assert ram_a == ram_b

        # StateSlots save_into / restore_from compatibility (including SEED path).
        slots, root_slot = make_state_slots(snap, 4, env=env)
        try:
            assert isinstance(slots, StateSlots)
            slots.load(env, root_slot)
            for _ in range(10):
                env.step(start_act)
            slots.save(env, 0)
            for _ in range(20):
                env.step(idle)
            ram_slot_a = bytes(env.wram)
            assert ram_slot_a == ram_a

            slots.load(env, 0)
            for _ in range(20):
                env.step(idle)
            ram_slot_b = bytes(env.wram)
            assert ram_slot_b == ram_a
        finally:
            slots.close()

        # Throughput benchmark over 600 headless frames.
        t0 = time.perf_counter()
        for _ in range(600):
            env.step(idle)
        dt = time.perf_counter() - t0
        fps = 600.0 / dt
        assert fps > 60.0, f"{backend} headless FPS unexpectedly low: {fps:.1f}"
    finally:
        env.close()


def _game_roms() -> list[Path]:
    return [p for p in sorted(REPO_ROOT.glob("nes/*/custom_integrations/*-Nes/rom.nes")) if p.is_file()]


@pytest.mark.skipif(not BUILT_LIB.is_file(), reason="run retro_harness/fastcore/build_nes.sh")
def test_fast_core_equals_stable_retro_core() -> None:
    """Whole save state after every frame, every ROM here, from power-on."""
    roms = [str(rom) for rom in _game_roms()]
    if not roms:
        pytest.skip("no NES ROMs")
    assert verify(roms, frames=600, seed=11, jobs=8) == 0


_POWER_ON = """
import hashlib, os, sys
import numpy as np
junk = [os.urandom(8192) for _ in range(int(sys.argv[3]))]
del junk  # leave dirty blocks for malloc to hand out
from pathlib import Path
from retro_harness.fastcore.nes import make_nes_env, nreg_offset
rom = Path(sys.argv[2])
if sys.argv[1] == "stock":
    import stable_retro
    from retro_harness.env import make_env
    env = make_env(rom.parent.name, stable_retro.State.NONE, rom.parents[2], render_mode=None)
else:
    env = make_nes_env(rom)
env.reset()
state = bytearray(env.em.get_state())
at = nreg_offset(bytes(state))
state[at:at + 2] = bytes(2)
for _ in range(120):
    env.em.step()
env.data.update_ram()
print(hashlib.sha256(bytes(state) + env.get_ram().tobytes()).hexdigest())
"""


@pytest.mark.parametrize("game", ["KirbysAdventure-Nes", "ZeldaII-Nes"])
def test_power_on_is_the_same_in_every_process_and_on_both_cores(game: str) -> None:
    """Battery RAM used to be whatever malloc returned, so these two never booted twice alike."""
    rom = next((p for p in _game_roms() if p.parent.name == game), None)
    if rom is None:
        pytest.skip(f"no {game} ROM")
    runs = [
        subprocess.Popen([sys.executable, "-c", _POWER_ON, core, str(rom), junk], stdout=subprocess.PIPE, text=True, cwd=REPO_ROOT)
        for core, junk in (("stock", "0"), ("stock", "900"), ("fast", "0"), ("fast", "900"))
    ]
    digests = {run.communicate()[0].strip() for run in runs}
    assert all(run.returncode == 0 for run in runs)
    assert len(digests) == 1


def test_cores_cli_lists_nes_cores() -> None:
    res = subprocess.run(
        [sys.executable, "-m", "retro_harness.cores", "--system", "nes"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "mesen" in res.stdout
    assert "nestopia" in res.stdout
    assert "fceumm" in res.stdout


def _eval_nes_smoke(ram: bytes, frame: int, _ctx: object) -> tuple[float, object, bool, bool]:
    return float(frame + ram[0x10]), (ram[0x10] // 8,), False, False


@pytest.mark.skipif(not BUILT_LIB.is_file(), reason="run retro_harness/fastcore/build_nes.sh")
def test_fast_nes_raw_snapshot_c_hash_and_beam_fcs_output() -> None:
    """Flat !FNRAW01 snapshots, C RAM hashing, and canonical FCS SearchResult.final_state."""
    import ctypes
    import stable_retro
    from retro_harness.fastcore.nes import make_nes_env
    from retro_harness.fastcore.pool import shutdown_pools
    from retro_harness.search import NesFastFactory, beam_search

    rom = _find_nes_rom()
    if rom is None:
        pytest.skip("no local .nes ROM found")

    env = make_nes_env(rom)
    try:
        env.reset()
        masks = np.array([0, 128, 128 | 256], dtype=np.uint16)
        env.em.run_masks(masks, 120)

        assert env.em.fast_state_size < env.em.state_size
        raw_fast = env.em.get_fast_state()
        assert raw_fast.startswith(b"!FNRAW01")
        fcs_before = env.em.get_state()
        assert fcs_before.startswith(b"FCS")

        buf = (ctypes.c_uint8 * env.em.fast_state_size)()
        addr = ctypes.addressof(buf)
        env.em.save_into(addr, env.em.fast_state_size)
        env.em.run_masks(masks, 24)
        env.em.restore_from(addr, env.em.fast_state_size)
        assert env.em.get_state() == fcs_before

        # C-level RAM hashing: detects watched byte changes, ignores unwatched bytes.
        addrs = np.array([0x0010, 0x0011, 0x0012], dtype=np.uint32)
        h_all_0 = env.em.hash_ram()
        h_sel_0 = env.em.hash_ram(addrs)
        assert h_all_0 != 0 and h_sel_0 != 0

        orig_unwatched = int(env.wram[0x0050])
        env.data.memory.assign(0x0050, "|u1", (orig_unwatched ^ 0xFF) & 0xFF)
        assert env.em.hash_ram(addrs) == h_sel_0
        assert env.em.hash_ram() != h_all_0
        env.data.memory.assign(0x0050, "|u1", orig_unwatched)

        orig_watched = int(env.wram[0x0011])
        env.data.memory.assign(0x0011, "|u1", (orig_watched ^ 0x55) & 0xFF)
        assert env.em.hash_ram(addrs) != h_sel_0
        env.data.memory.assign(0x0011, "|u1", orig_watched)
    finally:
        env.close()

    # Beam search with dedup=True must return a canonical FCS final_state loadable by stable-retro.
    try:
        res = beam_search(
            fcs_before,
            NesFastFactory(rom_path=rom),
            _eval_nes_smoke,
            ("-", "R", "ST", "A"),
            system="nes",
            chunk=4,
            width=4,
            max_steps=4,
            jobs=2,
            dedup=True,
        )
        assert res.final_state is not None
        assert res.final_state.startswith(b"FCS")
        stock = stable_retro.RetroEmulator(str(rom))
        stock.set_state(res.final_state)
        stock.step()
    finally:
        shutdown_pools()
