"""NES movies: formats, catalog, and replay against FCEUX and stable-retro."""

from __future__ import annotations

import base64
import gzip
import io
import struct
import zipfile
from pathlib import Path

import numpy as np
import pytest

from retro_harness.controls import NES_A, NES_LEFT, NES_RIGHT, NES_SELECT, NES_START
from retro_harness.nes_tas import catalog
from retro_harness.nes_tas.movie import (
    CMD_POWER,
    CMD_RESET,
    headerless_hashes,
    masks_to_rows,
    parse_movie,
    rows_to_masks,
    write_movie,
)
from retro_harness.nes_tas.reference import available, run_fceux
from retro_harness.nes_tas.replay import (
    Trace,
    change_frames,
    first_difference,
    fresh_pool,
    replay,
    retime,
    save_pins,
)

FM2 = """version 3
emuVersion 22020
rerecordCount 7
palFlag 0
romFilename Some Game
romChecksum base64:{md5}
comment author Ann
comment a later comment
|1|........|........||
|0|....T...|........||
|0|RL......|.......A||
|2|R....S.A|........||
"""


@pytest.fixture
def rom(tmp_path: Path) -> Path:
    path = tmp_path / "game.nes"
    path.write_bytes(b"NES\x1a" + bytes(12) + b"program" * 100)
    return path


@pytest.fixture
def fm2(tmp_path: Path, rom: Path) -> Path:
    path = tmp_path / "x.fm2"
    path.write_text(FM2.format(md5=base64.b64encode(bytes.fromhex(headerless_hashes(rom)[0])).decode()))
    return path


def test_fm2_fields(fm2: Path, rom: Path) -> None:
    movie = parse_movie(fm2)
    assert (movie.num_frames, movie.author, movie.is_pal) == (4, "Ann", False)
    assert movie.commands == [1, 0, 0, CMD_POWER]
    assert movie.mid_movie_commands == [(3, CMD_POWER)]
    assert [i for i, on in enumerate(movie.frames[1]) if on] == [NES_START]
    assert [i for i, on in enumerate(movie.frames[2]) if on] == [NES_LEFT, NES_RIGHT]
    assert [i for i, on in enumerate(movie.frames[3]) if on] == [NES_SELECT, NES_RIGHT, NES_A]
    assert movie.uses_p2 and movie.frames_p2[2][NES_A]
    assert catalog.made_for(movie, rom)
    assert masks_to_rows(movie.masks()).tolist() == movie.frames


@pytest.mark.parametrize("suffix", [".fm2", ".bk2"])
def test_written_movie_reads_back_the_same(fm2: Path, rom: Path, tmp_path: Path, suffix: str) -> None:
    movie = parse_movie(fm2)
    again = parse_movie(write_movie(movie, tmp_path / f"out{suffix}", rom=rom))
    assert (again.frames, again.frames_p2, again.commands) == (movie.frames, movie.frames_p2, movie.commands)
    assert (again.author, again.raw_p1 != []) == ("Ann", True)
    assert catalog.made_for(again, rom)


def test_bk2_columns_follow_the_logkey(tmp_path: Path) -> None:
    path = tmp_path / "x.bk2"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("Header.txt", "Author Bo\nSHA1 sha1:" + "AB" * 20 + "\n")
        zf.writestr("Input Log.txt", "[Input]\nLogKey:#Power|Reset|#P1 A|P1 Right|P1 Start|#P2 A|\n|P.|A..|.|\n|.r|.RS|A|\n")
    movie = parse_movie(path)
    assert movie.commands == [CMD_POWER, CMD_RESET]
    assert [i for i, on in enumerate(movie.frames[1]) if on] == [NES_START, NES_RIGHT]
    assert (movie.frames[0][NES_A], movie.frames_p2[1][NES_A]) == (1, 1)
    assert movie.rom_hashes == {"ab" * 20}


def test_fcm_deltas(tmp_path: Path) -> None:
    # After 2 frames press A on pad 1; after 1 more press Right on pad 2; after 300 more release A.
    stream = bytes([0x20, 2, 0x20 | 1 << 3 | 7, 1, 0x40]) + struct.pack("<H", 300)
    text = b"Game\0Cy\0"
    head = struct.pack("<4sIB3xIIIII", b"FCM\x1a", 2, 2, 310, 9, len(stream), 0, 0x34 + len(text))
    path = tmp_path / "x.fcm"
    path.write_bytes(head + bytes(16) + struct.pack("<I", 980) + text + stream)
    movie = parse_movie(path)
    assert (movie.num_frames, movie.author, movie.rom_filename) == (310, "Cy", "Game")
    held = [i for i, row in enumerate(movie.frames) if row[NES_A]]
    assert (held[0], held[-1]) == (2, 302)
    assert [i for i, row in enumerate(movie.frames_p2) if row[NES_RIGHT]][0] == 3


def test_wrappers_and_console_dumps(tmp_path: Path, fm2: Path) -> None:
    dump = tmp_path / "x.r08"
    dump.write_bytes(bytes([0x80, 0x00, 0x01, 0x10]))
    with pytest.raises(ValueError, match="no lag frames"):
        parse_movie(dump)
    plain = parse_movie(fm2).frames
    zipped, gz = tmp_path / "a.zip", tmp_path / "b.fm2"
    with zipfile.ZipFile(zipped, "w") as zf:
        zf.write(fm2, "inner.fm2")
    gz.write_bytes(gzip.compress(fm2.read_bytes()))
    assert parse_movie(zipped).frames == parse_movie(gz).frames == plain


def test_trace_helpers() -> None:
    ram = np.zeros((100, 2048), np.uint8)
    ram[20:60, 5], ram[60:64, 5], ram[64:, 5] = 1, 9, 2
    trace = Trace(ram, np.ones(100, bool))
    assert change_frames(trace, 5, hold=10) == [(0, 0), (20, 1), (64, 2)]
    other = Trace(ram.copy(), trace.polled.copy())
    assert first_difference(trace, other) is None
    other.polled[70] = False
    assert first_difference(trace, other) == 70
    other.ram[33, 1000] = 1
    assert first_difference(trace, other) == 33
    assert rows_to_masks([[0] * 8 + [1]]).tolist() == [256]


def test_catalog_fetch_checks_the_hash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(catalog, "NES_DIR", tmp_path)
    monkeypatch.setattr(catalog, "_open", lambda url: io.BytesIO(b"not the tape"))
    with pytest.raises(ValueError, match="not the one"):
        catalog.fetch(["punch_out"])
    assert not catalog.TAPES["punch_out"].path.exists()


def test_catalog_rows_are_complete() -> None:
    games = {tape.game for tape in catalog.TAPES.values()}
    assert games <= {path.name for path in catalog.NES_DIR.iterdir()}
    assert len({tape.path for tape in catalog.TAPES.values()}) == len(catalog.TAPES)
    for tape in catalog.TAPES.values():
        assert tape.source in catalog.DATA["sources"] and len(tape.sha256) == 64 and 0 <= tape.stock <= 1
    assert all("tasvideos.org" not in source["url"] for source in catalog.DATA["sources"].values())


def test_import_keeps_an_existing_movie(tmp_path: Path, fm2: Path, rom: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(catalog, "NES_DIR", tmp_path / "nes")
    (tmp_path / "nes/g/roms").mkdir(parents=True)
    (tmp_path / "nes/g/roms/g.nes").write_bytes(rom.read_bytes())
    out = catalog.import_file(fm2, "g")
    assert out == tmp_path / "nes/g/tas/ref/x.fm2" and catalog.resolve(str(out))[1] == "g"
    out.write_text("something else")
    with pytest.raises(FileExistsError):
        catalog.import_file(fm2, "g")


# ---------------------------------------------------------------- real ROMs


def _tape(key: str):
    tape = catalog.TAPES[key]
    if not tape.path.is_file():
        pytest.skip(f"run: python -m retro_harness.nes_tas fetch {key}")
    return parse_movie(tape.path), catalog.game_rom(tape.game)


def _cut(movie, frames: int):
    for name in ("frames", "frames_p2", "commands", "raw_p1"):
        setattr(movie, name, getattr(movie, name)[:frames])
    return movie


def _play_in_stable_retro(rom: Path, actions: np.ndarray, states: list[Path]) -> tuple[np.ndarray, list[np.ndarray]]:
    """RAM after the tape from power-on, then RAM right after loading each state."""
    from retro_harness.env import make_env

    integration = next((rom.parent.parent / "custom_integrations").iterdir()).name
    env = make_env(integration, None, rom.parent.parent, render_mode=None)
    env.reset()
    for action in actions:
        env.step(action)
    end = env.get_ram()[:2048].copy()
    loaded = []
    for state in states:
        env.em.set_state(gzip.decompress(state.read_bytes()))
        env.data.update_ram()
        loaded.append(env.get_ram()[:2048].copy())
    env.close()
    return end, loaded


@pytest.mark.rom
@pytest.mark.skipif(not available(), reason="needs fceux and Xvfb")
@pytest.mark.parametrize("key", ["ducktales", "metroid_any", "tmnt_ii"])
def test_replay_is_fceux_to_the_byte(key: str) -> None:
    movie, rom = _tape(key)
    movie = _cut(movie, 4000)
    with fresh_pool(2) as pool:
        ours, theirs = pool.submit(replay, movie, rom), pool.submit(run_fceux, movie, rom)
        assert first_difference(ours.result(), theirs.result()) is None


@pytest.mark.rom
def test_tape_and_states_work_in_stable_retro(tmp_path: Path) -> None:
    movie, rom = _tape("ducktales")
    movie = _cut(movie, 7000)
    with fresh_pool(2) as pool:
        trace = pool.submit(replay, movie, rom).result()
        tape = pool.submit(retime, movie, rom, trace)
        pins = pool.submit(save_pins, movie, rom, change_frames(trace, 0xF6, hold=300), tmp_path, stem="dt").result()
        tape = tape.result()
        assert tape.left_at is None
        end, loaded = pool.submit(_play_in_stable_retro, rom, tape.actions, [pin.path for pin in pins]).result()
    assert (end == trace.ram[tape.frame_of_poll[-1]]).mean() > 0.99
    assert [pin.stage for pin in pins] == [0, 1] and all(pin.playable for pin in pins)
    for pin, ram in zip(pins, loaded):
        assert np.array_equal(ram, trace.ram[pin.frame])
