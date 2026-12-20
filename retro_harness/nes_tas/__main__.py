"""``python -m retro_harness.nes_tas``: fetch, check and use NES movies. See the package docstring."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from retro_harness.nes_tas import catalog
from retro_harness.nes_tas.reference import available, run_fceux
from retro_harness.nes_tas.replay import change_frames, film, first_difference, fresh_pool, replay, retime, save_pins


def _out_dir(game: str, movie_path: Path) -> Path:
    return catalog.NES_DIR / game / "recordings" / "tas" / movie_path.stem


def _check(name: str, game: str | None, fceux: bool) -> dict[str, Any]:
    movie, game = catalog.resolve(name, game)
    rom = catalog.game_rom(game)
    out = _out_dir(game, movie.path)
    report: dict[str, Any] = {
        "tape": name, "game": game, "frames": movie.num_frames, "author": movie.author,
        "names_our_rom": catalog.made_for(movie, rom), "two_pads": movie.uses_p2,
    }
    if movie.is_pal:
        return {**report, "error": "PAL movie; our cores run NTSC"}
    if movie.mid_movie_commands:
        report["resets_in_movie"] = len(movie.mid_movie_commands)
    with fresh_pool(3) as pool:
        ours = pool.submit(replay, movie, rom)
        sheet = pool.submit(film, movie, rom, out / "sheet.png")
        theirs = pool.submit(run_fceux, movie, rom) if fceux else None
        trace = ours.result()
        tape = pool.submit(retime, movie, rom, trace).result()
        report["stock_share"] = round(tape.share, 3)
        report["stock_leaves_at"] = tape.left_at
        report["sheet"] = str(sheet.result())
        if theirs:
            difference = first_difference(trace, theirs.result())
            report["fceux"] = "identical" if difference is None else f"differs from frame {difference}"
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def _export(name: str, game: str | None, address: int | None, hold: int | None) -> dict[str, Any]:
    movie, game = catalog.resolve(name, game)
    rom = catalog.game_rom(game)
    out = _out_dir(game, movie.path)
    known = catalog.DATA["stages"].get(game, {})
    if address is None:
        if not known:
            raise ValueError(f"no stage byte on record for {game}; pass --stage ADDRESS")
        address = int(known["address"], 16)
    hold = hold or known.get("hold", 60)
    with fresh_pool(2) as pool:
        trace = pool.submit(replay, movie, rom).result()
        retimed = pool.submit(retime, movie, rom, trace)
        stages = change_frames(trace, address, hold=hold)
        for old in (out / "pins").glob("*.state"):
            old.unlink()
        pins = pool.submit(save_pins, movie, rom, stages, out / "pins", stem=movie.path.stem).result()
        sheet = pool.submit(film, movie, rom, out / "pins.png", at=[pin.frame for pin in pins]).result()
        tape = retimed.result()
    info: dict[str, Any] = {
        "origin": "published TAS replayed in FCEUX timing; a reference, not a run of ours",
        "tape": movie.path.name, "author": movie.author, "stage_address": f"0x{address:04X}",
        "pins": [{**asdict(pin), "path": pin.path.name} for pin in pins],
    }
    if tape.left_at is None:
        np.savez_compressed(out / "stock_tape.npz", p1=tape.actions, p2=tape.actions_p2)
        info["stock_tape"] = "stock_tape.npz"
    (out / "pins.json").write_text(json.dumps(info, indent=2) + "\n")
    return {
        "tape": name, "pins": len(pins), "playable": sum(pin.playable for pin in pins),
        "sheet": str(sheet), "stock_tape": tape.left_at is None, "folder": str(out),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m retro_harness.nes_tas", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="tapes on record and whether they are on disk")
    p = sub.add_parser("fetch", help="download tapes from the pinned mirrors")
    p.add_argument("keys", nargs="*", choices=[*catalog.TAPES, []], metavar="KEY")
    p = sub.add_parser("import", help="add a movie downloaded by hand")
    p.add_argument("file", type=Path)
    p.add_argument("--game", required=True)
    p = sub.add_parser("check", help="replay a tape: FCEUX match, stable-retro match, contact sheet")
    p.add_argument("tape", help="catalog key or movie file")
    p.add_argument("--game")
    p.add_argument("--no-fceux", action="store_true", help="skip the run in FCEUX")
    p = sub.add_parser("export", help="write a playable save state for every stage, and the stable-retro tape if it holds")
    p.add_argument("tape", help="catalog key or movie file")
    p.add_argument("--game")
    p.add_argument("--stage", type=lambda text: int(text, 0), help="RAM address of the stage byte")
    p.add_argument("--hold", type=int, help="frames a stage value must last to count")
    args = parser.parse_args(argv)
    if args.command == "list":
        for tape in catalog.TAPES.values():
            have = "on disk" if tape.path.is_file() else "not fetched"
            print(f"{tape.key:16} {tape.game:16} {tape.frames:7}f  stable-retro follows {tape.stock:4.0%}  {have:12} {tape.note}")
        for row in catalog.DATA["wrong_rom"]:
            print(f"{'(wrong ROM)':16} {row['game']:16} {row['member']}: {row['why']}")
    elif args.command == "fetch":
        for path in catalog.fetch(args.keys):
            print(path)
    elif args.command == "import":
        print(catalog.import_file(args.file, args.game))
    elif args.command == "check":
        fceux = not args.no_fceux
        if fceux and not available():
            parser.error("the FCEUX check needs fceux and Xvfb on PATH; or pass --no-fceux")
        print(json.dumps(_check(args.tape, args.game, fceux), indent=2))
    else:
        print(json.dumps(_export(args.tape, args.game, args.stage, args.hold), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
