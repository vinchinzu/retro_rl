"""Which NES tapes we use, where they come from, and where they are kept.

``tapes.json`` lists tapes that were checked on our ROMs, with a pinned public
source and a hash. Files go to ``nes/<game>/tas/ref/``, which git ignores.

tasvideos.org asks automated clients not to download from it, so nothing here
does. For a movie that only exists there, download it in a browser and run
``python -m retro_harness.nes_tas import FILE --game GAME``.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryFile
from typing import Any, Iterable

from retro_harness.nes_tas.movie import NesMovie, headerless_hashes, parse_movie

NES_DIR = Path(__file__).resolve().parents[2] / "nes"
DATA: dict[str, Any] = json.loads(Path(__file__).with_name("tapes.json").read_text())


@dataclass(frozen=True)
class Tape:
    key: str
    game: str
    source: str
    member: str
    sha256: str
    frames: int
    ends: str  # what the tape reaches on our ROM in movie timing
    stock: float  # share of the tape that stable-retro's timing follows
    note: str = ""

    @property
    def path(self) -> Path:
        return ref_dir(self.game) / Path(self.member).name


TAPES: dict[str, Tape] = {row["key"]: Tape(**row) for row in DATA["tapes"]}


def ref_dir(game: str) -> Path:
    return NES_DIR / game / "tas" / "ref"


def game_rom(game: str) -> Path:
    roms = sorted((NES_DIR / game / "roms").glob("*.nes"))
    if not roms:
        raise FileNotFoundError(f"no .nes file in {NES_DIR / game / 'roms'}")
    return roms[0]


def made_for(movie: NesMovie, rom: Path | str) -> bool | None:
    """Whether the movie names this ROM's hash; None if it names none."""
    if not movie.rom_hashes:
        return None
    return bool(movie.rom_hashes & {h.lower() for h in headerless_hashes(rom)})


def resolve(name: str, game: str | None = None) -> tuple[NesMovie, str]:
    """A catalog key, or a movie file with its game (guessed from ``nes/<game>/``)."""
    if name in TAPES:
        tape = TAPES[name]
        if not tape.path.is_file():
            raise FileNotFoundError(f"{tape.path} is missing; run: python -m retro_harness.nes_tas fetch {name}")
        return parse_movie(tape.path), tape.game
    path = Path(name).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{name!r} is neither a catalog key ({', '.join(TAPES)}) nor a file")
    if game is None:
        if not path.is_relative_to(NES_DIR):
            raise ValueError("say which game this movie is for with --game")
        game = path.relative_to(NES_DIR).parts[0]
    return parse_movie(path), game


def _ok(tape: Tape) -> bool:
    return tape.path.is_file() and hashlib.sha256(tape.path.read_bytes()).hexdigest() == tape.sha256


def _store(tape: Tape, data: bytes) -> Path:
    if hashlib.sha256(data).hexdigest() != tape.sha256:
        raise ValueError(f"{tape.key}: the downloaded file is not the one in tapes.json")
    tape.path.parent.mkdir(parents=True, exist_ok=True)
    tape.path.write_bytes(data)
    return tape.path


def _open(url: str) -> Any:
    request = urllib.request.Request(url, headers={"User-Agent": "nes-tas-fetch/1.0"})
    return urllib.request.urlopen(request, timeout=60)


def fetch(keys: Iterable[str] = ()) -> list[Path]:
    """Download the missing tapes (all by default) and check each one's hash."""
    wanted = [TAPES[key] for key in keys] or list(TAPES.values())
    missing = [tape for tape in wanted if not _ok(tape)]
    for name, source in DATA["sources"].items():
        tapes = [tape for tape in missing if tape.source == name]
        if not tapes:
            continue
        if source.get("zip"):
            with TemporaryFile() as tmp:
                with _open(source["url"]) as response:
                    shutil.copyfileobj(response, tmp)
                with zipfile.ZipFile(tmp) as archive:
                    for tape in tapes:
                        _store(tape, archive.read(tape.member))
        else:
            for tape in tapes:
                with _open(source["url"] + urllib.parse.quote(tape.member)) as response:
                    _store(tape, response.read())
    return [tape.path for tape in wanted]


def import_file(path: Path | str, game: str) -> Path:
    """Copy a movie downloaded by hand into the game's reference folder."""
    path = Path(path)
    parse_movie(path)
    game_rom(game)
    out = ref_dir(game) / path.name
    if out.exists() and out.read_bytes() != path.read_bytes():
        raise FileExistsError(f"{out} already holds a different movie")
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, out)
    return out
