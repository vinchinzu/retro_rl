"""NES movie files: read ``.fm2`` ``.bk2`` ``.fcm``, write ``.fm2`` ``.bk2``.

Frames are NES-9 rows ``[B, null, SELECT, START, UP, DOWN, LEFT, RIGHT, A]``, the
stable-retro layout. Left+Right and Up+Down are kept: movies use them, so never
pass these frames through ``sanitize_action``.

* fm2: https://fceux.com/web/FM2.html  (port order ``RLDUTSBA``, T = Start, S = Select)
* fcm: FCEU 0.98 binary, button toggles with frame deltas
* bk2: BizHawk zip; buttons are read by the ``LogKey`` names

Console dumps (r08, r16m) are not read: they leave out lag frames, so they can be
neither replayed frame by frame nor converted.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import io
import re
import struct
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np

from retro_harness.controls import (
    NES_A,
    NES_ACTION_SIZE,
    NES_B,
    NES_DOWN,
    NES_LEFT,
    NES_RIGHT,
    NES_SELECT,
    NES_START,
    NES_UP,
)

CMD_RESET, CMD_POWER = 1, 2
SUFFIXES = (".fm2", ".bk2", ".fcm")

_FM2_TO_NES = (NES_RIGHT, NES_LEFT, NES_DOWN, NES_UP, NES_START, NES_SELECT, NES_B, NES_A)
_FM2_LETTERS = "RLDUTSBA"
# Controller shift-register order, bit 0 first (fcm).
_PAD_TO_NES = (NES_A, NES_B, NES_SELECT, NES_START, NES_UP, NES_DOWN, NES_LEFT, NES_RIGHT)
_BK2_BUTTONS = (
    ("Up", "U", NES_UP), ("Down", "D", NES_DOWN), ("Left", "L", NES_LEFT), ("Right", "R", NES_RIGHT),
    ("Start", "S", NES_START), ("Select", "s", NES_SELECT), ("B", "B", NES_B), ("A", "A", NES_A),
)
_BK2_NAMES = {name.lower(): index for name, _, index in _BK2_BUTTONS}

BK2_LOGKEY = "LogKey:#Reset|Power|" + "".join(
    f"{'#' if i == 0 else ''}P{port} {name}|" for port in (1, 2) for i, (name, _, _) in enumerate(_BK2_BUTTONS)
)
# The NesHawk sync blob BizHawk 2.11 writes for a standard two-pad game.
NESHAWK_SYNC_SETTINGS = (
    '{"o":{"$type":"BizHawk.Emulation.Cores.Nintendo.NES.NES+NESSyncSettings, '
    'BizHawk.Emulation.Cores","BoardProperties":{},"RegionOverride":0,'
    '"Controls":{"Famicom":false,"NesLeftPort":"ControllerNES",'
    '"NesRightPort":"ControllerNES","FamicomExpPort":"UnpluggedFam"},'
    '"VSDipswitches":{"Dip_Switch_1":false,"Dip_Switch_2":false,'
    '"Dip_Switch_3":false,"Dip_Switch_4":false,"Dip_Switch_5":false,'
    '"Dip_Switch_6":false,"Dip_Switch_7":false,"Dip_Switch_8":false},'
    '"InitialWRamStatePattern":[]}}'
)


@dataclass
class NesMovie:
    """One movie: header fields plus a NES-9 row and a command byte per frame."""

    path: Path
    header: dict[str, str] = field(default_factory=dict)
    frames: list[list[int]] = field(default_factory=list)
    commands: list[int] = field(default_factory=list)
    raw_p1: list[str] = field(default_factory=list)
    frames_p2: list[list[int]] = field(default_factory=list)

    @property
    def num_frames(self) -> int:
        return len(self.frames)

    @property
    def author(self) -> str | None:
        for key in ("comment author", "author", "Author"):
            if key in self.header:
                return self.header[key].strip()
        comment = self.header.get("comment")
        if comment and comment.lower().startswith("author"):
            return comment[6:].strip()
        return comment

    @property
    def rom_filename(self) -> str | None:
        return self.header.get("romFilename") or self.header.get("GameName")

    @property
    def rom_hashes(self) -> set[str]:
        """Lower-case hex MD5/SHA1 of the headerless ROM the movie was made on."""
        found = set()
        checksum = self.header.get("romChecksum", "")
        if checksum.startswith("base64:"):
            found.add(base64.b64decode(checksum[7:]).hex())
        for key in ("MD5", "SHA1"):
            value = self.header.get(key, "").split(":")[-1].strip().lower()
            if len(value) in (32, 40):
                found.add(value)
        return found

    @property
    def is_pal(self) -> bool:
        return self.header.get("palFlag", self.header.get("PAL", "0")).strip().lower() in ("1", "true")

    @property
    def uses_p2(self) -> bool:
        return any(any(row) for row in self.frames_p2)

    @property
    def mid_movie_commands(self) -> list[tuple[int, int]]:
        """``(frame, command)`` for resets after the first frame (our cores replay one power-on only)."""
        return [(i, c) for i, c in enumerate(self.commands) if c and i > 0]

    @property
    def lr_frames(self) -> int:
        return sum(1 for row in self.frames if row[NES_LEFT] and row[NES_RIGHT])

    def masks(self) -> np.ndarray:
        """``uint16`` pad mask per frame, the form ``env.em.step_mask`` takes."""
        rows = np.asarray(self.frames, dtype=np.uint16)
        return (rows << np.arange(NES_ACTION_SIZE, dtype=np.uint16)).sum(axis=1).astype(np.uint16)

    def summary(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "num_frames": self.num_frames,
            "author": self.author,
            "rom_filename": self.rom_filename,
            "rerecord_count": self.header.get("rerecordCount"),
            "pal_flag": self.header.get("palFlag"),
            "lr_frames": self.lr_frames,
            "first_nonzero_frame": next((i for i, row in enumerate(self.frames) if any(row)), None),
        }


def rows_to_masks(rows: Sequence[Sequence[int]] | np.ndarray) -> np.ndarray:
    arr = (np.asarray(rows) != 0).astype(np.uint16)
    return (arr << np.arange(arr.shape[1], dtype=np.uint16)).sum(axis=1).astype(np.uint16)


def masks_to_rows(masks: Sequence[int] | np.ndarray) -> np.ndarray:
    return ((np.asarray(masks, dtype=np.uint16)[:, None] >> np.arange(NES_ACTION_SIZE)) & 1).astype(np.int8)


# ---------------------------------------------------------------- reading


def unwrap(data: bytes) -> bytes:
    """Undo the gzip/zip around a downloaded movie. A bk2 is left alone."""
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    if data[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            names = zf.namelist()
            if "Input Log.txt" not in names:
                inner = [n for n in names if n.lower().endswith(SUFFIXES)]
                if len(inner) != 1:
                    raise ValueError(f"expected one movie in the zip, found {inner or names}")
                return zf.read(inner[0])
    return data


def parse_movie(path: Path | str) -> NesMovie:
    """Parse any supported movie; the format comes from the content, not the name."""
    path = Path(path)
    data = unwrap(path.read_bytes())
    if data[:2] == b"PK":
        movie = _parse_bk2(data)
    elif data[:4] == b"FCM\x1a":
        movie = _parse_fcm(data)
    elif path.suffix.lower() in (".r08", ".r16m"):
        raise ValueError("console dumps have no lag frames and cannot be replayed")
    else:
        movie = _parse_fm2(data.decode("utf-8", errors="replace"))
    movie.path = path
    if not movie.frames:
        raise ValueError(f"no input frames in {path}")
    return movie


def _row(active: Iterator[int] | Sequence[int]) -> list[int]:
    row = [0] * NES_ACTION_SIZE
    for index in active:
        row[index] = 1
    return row


def _fm2_row(text: str) -> list[int]:
    return _row(_FM2_TO_NES[i] for i, ch in enumerate(text[:8]) if ch not in ". ")


def _parse_fm2(text: str) -> NesMovie:
    movie = NesMovie(Path())
    for line in text.splitlines():
        if not line.startswith("|"):
            key, _, value = line.partition(" ")
            if key:
                # Several comment lines share one key: the author line comes first and wins.
                movie.header.setdefault(key, value)
            continue
        parts = line.split("|")
        if len(parts) < 3 or not parts[1].isdigit():
            continue
        p1 = parts[2][:8].ljust(8, ".")
        movie.commands.append(int(parts[1]))
        movie.raw_p1.append(p1)
        movie.frames.append(_fm2_row(p1))
        movie.frames_p2.append(_fm2_row(parts[3]) if len(parts) > 3 else _row(()))
    return movie


def _parse_bk2(data: bytes) -> NesMovie:
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        header = zf.read("Header.txt").decode("utf-8", errors="replace")
        log = zf.read("Input Log.txt").decode("utf-8", errors="replace")
    movie = NesMovie(Path())
    for line in header.splitlines():
        key, _, value = line.strip().partition(" ")
        if key:
            movie.header[key] = value
    movie.header.setdefault("author", movie.header.get("Author", ""))
    movie.header.setdefault("romFilename", movie.header.get("GameName", ""))
    movie.header.setdefault("palFlag", movie.header.get("PAL", "0"))
    layout = BK2_LOGKEY
    for line in log.splitlines():
        if line.startswith("LogKey:"):
            layout = line
            columns = None
            continue
        if not line.startswith("|"):
            continue
        if not movie.frames:
            columns = _bk2_columns(layout)
        chars = line.replace("|", "")
        pads: dict[int, list[int]] = {1: [], 2: []}
        command = 0
        for ch, (port, button) in zip(chars, columns):
            if ch == ".":
                continue
            if port in pads and button >= 0:
                pads[port].append(button)
            elif port == 0:
                command |= -button
        movie.frames.append(_row(pads[1]))
        movie.frames_p2.append(_row(pads[2]))
        movie.commands.append(command)
        movie.raw_p1.append("".join(sym if i in pads[1] else "." for _, sym, i in _BK2_BUTTONS))
    return movie


def _bk2_columns(logkey: str) -> list[tuple[int, int]]:
    """Each log character as ``(port, NES index)``; port 0 carries ``-command``, port -1 is ignored."""
    columns = []
    for name in re.split(r"[#|]+", logkey.partition(":")[2].strip("#|")):
        pad = re.fullmatch(r"P(\d) (\w+)", name)
        if name in ("Reset", "Power"):
            columns.append((0, -(CMD_RESET if name == "Reset" else CMD_POWER)))
        elif pad and pad[2].lower() in _BK2_NAMES:
            columns.append((int(pad[1]), _BK2_NAMES[pad[2].lower()]))
        else:
            columns.append((-1, 0))
    return columns


def _parse_fcm(data: bytes) -> NesMovie:
    version, flags, length, rerecords, size, _state, start = struct.unpack_from("<IB3xIIIII", data, 4)
    if version != 2:
        raise ValueError(f"unsupported fcm version {version}")
    if not flags & 2:
        raise ValueError("this fcm starts from a save state, not from power-on")
    rom_name, _, rest = data[0x34:].partition(b"\0")
    movie = NesMovie(Path(), header={
        "romFilename": rom_name.decode("utf-8", errors="replace"),
        "romChecksum": "base64:" + base64.b64encode(data[0x20:0x30]).decode(),
        "emuVersion": str(struct.unpack_from("<I", data, 0x30)[0]),
        "rerecordCount": str(rerecords),
        "palFlag": "1" if flags & 4 else "0",
        "author": rest.partition(b"\0")[0].decode("utf-8", errors="replace"),
    })
    pads = [0, 0, 0, 0]
    command = CMD_RESET if flags & 2 else 0
    at, end, left = start, start + size, 0
    update: int | None = None

    def apply(byte: int) -> int:
        if byte & 0x80:
            return {1: CMD_RESET, 2: CMD_POWER}.get(byte & 0x1F, 0)
        pads[(byte >> 3) & 3] ^= 1 << (byte & 7)
        return 0

    for _ in range(length):
        while True:
            if update is not None:
                if left:
                    break
                command = apply(update) or command
                update = None
            if at >= end:
                break
            update = data[at]
            count = (update >> 5) & 3
            left = int.from_bytes(data[at + 1 : at + 1 + count], "little")
            at += 1 + count
        left = max(0, left - 1)
        movie.commands.append(command)
        command = 0
        for port, out in ((0, movie.frames), (1, movie.frames_p2)):
            out.append(_row(_PAD_TO_NES[b] for b in range(8) if pads[port] >> b & 1))
    movie.raw_p1 = [_fm2_text(row) for row in movie.frames]
    return movie


# ---------------------------------------------------------------- writing


def headerless_hashes(rom: Path | str) -> tuple[str, str]:
    """``(md5, SHA1)`` of the ROM without its iNES header, as movie files record it."""
    data = Path(rom).read_bytes()
    body = data[16:] if data[:4] == b"NES\x1a" else data
    return hashlib.md5(body).hexdigest(), hashlib.sha1(body).hexdigest().upper()


def _fm2_text(row: Sequence[int]) -> str:
    return "".join(ch if row[i] else "." for ch, i in zip(_FM2_LETTERS, _FM2_TO_NES))


def _bk2_text(row: Sequence[int]) -> str:
    return "".join(sym if row[i] else "." for _, sym, i in _BK2_BUTTONS)


def _columns(movie: NesMovie) -> Iterator[tuple[int, list[int], list[int]]]:
    idle = [0] * NES_ACTION_SIZE
    for i, row in enumerate(movie.frames):
        yield (
            movie.commands[i] if i < len(movie.commands) else 0,
            row,
            movie.frames_p2[i] if i < len(movie.frames_p2) else idle,
        )


def write_fm2(movie: NesMovie, out: Path | str, *, rom: Path | str) -> Path:
    """Write an FCEUX movie that starts from power-on."""
    md5, _ = headerless_hashes(rom)
    lines = [
        "version 3", "emuVersion 22020", f"rerecordCount {movie.header.get('rerecordCount', '0')}",
        f"palFlag {int(movie.is_pal)}", f"romFilename {Path(rom).stem}",
        f"romChecksum base64:{base64.b64encode(bytes.fromhex(md5)).decode()}",
        "guid 00000000-0000-0000-0000-000000000000", "fourscore 0", "microphone 0",
        "port0 1", "port1 1", "port2 0", "FDS 0", "NewPPU 0", f"comment author {movie.author or 'retro_harness'}",
    ]
    lines += [f"|{cmd}|{_fm2_text(p1)}|{_fm2_text(p2)}||" for cmd, p1, p2 in _columns(movie)]
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def write_bk2(movie: NesMovie, out: Path | str, *, rom: Path | str | None = None, md5: str = "", sha1: str = "") -> Path:
    """Write a BizHawk NesHawk movie that starts from power-on."""
    if rom is not None:
        md5, sha1 = headerless_hashes(rom)
    header = [
        "MovieVersion BizHawk v2.0.0", "Core NesHawk", "Platform NES",
        f"rerecordCount {movie.header.get('rerecordCount', '0')}", f"PAL {movie.header.get('palFlag', '0')}",
        f"GameName {movie.rom_filename or ''}", f"MD5 {md5}", f"Author {(movie.author or '').strip()}",
        f"SHA1 {sha1}", "OriginalEmuVersion ", "emuVersion Version 2.11",
    ]
    log = ["[Input]", BK2_LOGKEY]
    for cmd, p1, p2 in _columns(movie):
        log.append(f"|{'r' if cmd & 1 else '.'}{'P' if cmd & 2 else '.'}|{_bk2_text(p1)}|{_bk2_text(p2)}|")
    log.append("[/Input]")
    origin = f"MovieOrigin .fm2 version {movie.header.get('version', '3')}\n"
    if movie.header.get("emuVersion"):
        origin += f"emuOrigin FCEUX version {movie.header['emuVersion']}\n"
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w") as zf:
        for name, text in (
            ("BizState 1.0", "3\n"), ("BizVersion.txt", "Version 2.11\n"), ("Header.txt", "\n".join(header) + "\n"),
            ("Comments.txt", origin + "\n"), ("Subtitles.txt", "\n"),
            ("SyncSettings.json", NESHAWK_SYNC_SETTINGS), ("Input Log.txt", "\n".join(log) + "\n"),
        ):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, text.encode())
    return out


def write_movie(movie: NesMovie, out: Path | str, *, rom: Path | str) -> Path:
    suffix = Path(out).suffix.lower()
    if suffix not in (".fm2", ".bk2"):
        raise ValueError(f"cannot write {suffix!r}; use .fm2 or .bk2")
    return (write_fm2 if suffix == ".fm2" else write_bk2)(movie, out, rom=rom)
