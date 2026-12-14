#!/usr/bin/env python3
"""Convert a BizHawk SNES ``.bk2`` movie into a native ``lsnes-rr1`` ``.lsmv``.

Parses ``Input Log.txt`` (dynamic ``LogKey:``) and ``Header.txt``, remaps P1 to
exact lsnes SNES-12 order (``BYsSudlrAXLR``), preserves Reset/Power flags, and
emits a native ``lsnes-rr1`` zip (``bsnes v085 (Compatibility core)``).
"""

from __future__ import annotations

import argparse
import hashlib
import zipfile
from dataclasses import dataclass
from pathlib import Path

from retro_harness.bk2 import LEGACY_BK2_TO_ENV, parse_logkey_p1_to_env

LSNES_BUTTONS = "BYsSudlrAXLR"
BLANK_LINE = "F. 0 0|............"

# Known ALttP ROM metadata keyed by uppercase SHA-1 from BizHawk Header.txt.
KNOWN_ROMS_BY_SHA1: dict[str, tuple[str, str, str]] = {
    "E7E852F0159CE612E3911164878A9B08B3CB9060": (
        "794e040b02c7591b59ad8843b51e7c619b88f87cddc6083a8e7a4027b96a2271",
        "Zelda no Densetsu - Kamigami no Triforce (Japan)",
        "Zelda no Densetsu - Kamigami no Triforce",
    ),
    "6D4F10A8B10E10DBE624CB23CF03B88BB8252973": (
        "66871d66be19ad2c34c927d6b14cd8eb6fc3181965b6e517cb361f7316009cfb",
        "Legend of Zelda, The - A Link to the Past (USA)",
        "The Legend of Zelda - A Link to the Past",
    ),
}


@dataclass(frozen=True)
class ConvertStats:
    bk2_path: Path
    lsmv_path: Path
    num_frames: int
    reset_frames: int
    frame_offset: int
    rom_sha256: str
    gamename: str
    author: str


def _parse_header(text: str) -> dict[str, str]:
    header: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if line:
            k, sep, v = line.partition(" ")
            header[k] = v.strip() if sep else ""
    return header


def _parse_logkey_groups(logkey_line: str) -> tuple[int | None, int, list[int]]:
    sections = [s for s in logkey_line.split(":", 1)[-1].split("#") if s.strip()]
    sys_idx, p1_idx = None, 1
    for i, sec in enumerate(sections):
        low = sec.lower()
        if "reset" in low or "power" in low:
            sys_idx = i
        elif "p1 " in low:
            p1_idx = i
    return sys_idx, p1_idx, parse_logkey_p1_to_env(logkey_line) or list(LEGACY_BK2_TO_ENV)


def _format_lsmv_frame(p1_raw: str, p1_to_lsnes: list[int], is_reset: bool) -> str:
    chars = ["."] * 12
    for bk_i, ch in enumerate(p1_raw[:12]):
        if ch not in (".", " "):
            ls_i = p1_to_lsnes[bk_i]
            chars[ls_i] = LSNES_BUTTONS[ls_i]
    return f"F{'R' if is_reset else '.'} 0 0|{''.join(chars)}"


def _resolve_rom_meta(
    header: dict[str, str], *, rom_path: Path | None = None, rom_sha256: str | None = None
) -> tuple[str, str, str]:
    known = KNOWN_ROMS_BY_SHA1.get(header.get("SHA1", "").strip().upper())
    sha256 = (rom_sha256 or "").strip().lower()
    if not sha256 and rom_path is not None:
        sha256 = hashlib.sha256(rom_path.read_bytes()).hexdigest()
    if not sha256 and known is not None:
        sha256 = known[0]
    hint = known[1] if known else header.get("GameName", "SNES ROM")
    gamename = known[2] if known else header.get("GameName", "SNES")
    return sha256, hint, gamename


def convert_bk2_to_lsmv(
    bk2_path: Path | str,
    lsmv_path: Path | str,
    *,
    rom_path: Path | None = None,
    rom_sha256: str | None = None,
    frame_offset: int = 0,
    gametype: str = "snes_ntsc",
) -> ConvertStats:
    """Convert ``bk2_path`` into a native ``lsnes-rr1`` archive at ``lsmv_path``."""
    bk2, out = Path(bk2_path), Path(lsmv_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bk2, "r") as zf:
        names = set(zf.namelist())
        header = _parse_header(zf.read("Header.txt").decode("utf-8", errors="replace")) if "Header.txt" in names else {}
        if "Input Log.txt" not in names:
            raise ValueError(f"BK2 missing Input Log.txt: {bk2}")
        log_lines = zf.read("Input Log.txt").decode("utf-8", errors="replace").splitlines()

    sys_idx, p1_idx, p1_to_lsnes = 0, 1, list(LEGACY_BK2_TO_ENV)
    frames: list[str] = []
    reset_count = 0
    for raw in log_lines:
        line = raw.strip()
        if line.startswith("LogKey:"):
            sys_idx, p1_idx, p1_to_lsnes = _parse_logkey_groups(line)
        elif line.startswith("|"):
            groups = line.split("|")[1:-1]
            if p1_idx >= len(groups) or len(groups[p1_idx]) < 12:
                continue
            is_reset = sys_idx is not None and sys_idx < len(groups) and any(c not in (".", " ") for c in groups[sys_idx])
            reset_count += int(is_reset)
            frames.append(_format_lsmv_frame(groups[p1_idx], p1_to_lsnes, is_reset))

    if not frames:
        raise ValueError(f"no input frames parsed from {bk2}")
    frames = [BLANK_LINE] * frame_offset + frames if frame_offset > 0 else frames[-frame_offset:]

    sha256, rom_hint, gamename = _resolve_rom_meta(header, rom_path=rom_path, rom_sha256=rom_sha256)
    author = header.get("Author", "unknown").strip() or "unknown"
    rerecords = header.get("rerecordCount", "0").strip() or "0"
    project_id = hashlib.sha1(f"{bk2.name}:{sha256}:{len(frames)}".encode()).hexdigest()

    members: dict[str, bytes] = {
        "systemid": b"lsnes-rr1\n",
        "controlsversion": b"0\n",
        "coreversion": b"bsnes v085 (Compatibility core)\n",
        "gametype": f"{gametype}\n".encode(),
        "gamename": f"{gamename}\n".encode(),
        "authors": f"{author}\n".encode(),
        "rerecords": f"{rerecords}\n".encode(),
        "projectid": f"{project_id}\n".encode(),
        "rom.hint": f"{rom_hint}\n".encode(),
        "starttime.second": b"1000000000\n",
        "starttime.subsecond": b"0\n",
        "branchname.0": b"\n",
        "subtitles": b"",
        "rrdata": b"",
        "input": ("\n".join(frames) + "\n").encode(),
    }
    if sha256:
        members["rom.sha256"] = f"{sha256}\n".encode()

    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for name, data in members.items():
            zout.writestr(name, data)

    return ConvertStats(bk2, out, len(frames), reset_count, frame_offset, sha256, gamename, author)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bk2", type=Path, help="Input BizHawk .bk2 path")
    parser.add_argument("lsmv", type=Path, help="Output lsnes .lsmv path")
    parser.add_argument("--rom", type=Path, default=None, help="Optional ROM file to compute rom.sha256")
    parser.add_argument("--sha256", default=None, help="Optional explicit rom.sha256 hex override")
    parser.add_argument("--offset", type=int, default=0, help="Frame offset (>0 prepend blanks, <0 drop leading)")
    args = parser.parse_args(argv)
    st = convert_bk2_to_lsmv(args.bk2, args.lsmv, rom_path=args.rom, rom_sha256=args.sha256, frame_offset=args.offset)
    print(f"Converted {st.bk2_path.name} -> {st.lsmv_path} ({st.num_frames}f, resets={st.reset_frames}, offset={st.frame_offset})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
