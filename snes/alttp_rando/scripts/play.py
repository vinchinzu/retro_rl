#!/usr/bin/env python3
"""Interactive play + record for ALTTP Rando (JP 1.0 or patched corpus seeds).

Defaults to JP 1.0 ``FirstPlay``; pass ``--seed <idx|seed_N|hash>`` or
``--rom <path.sfc>`` to play any patched ALTTPR seed directly.

```bash
./play
./play --seed 1
uv run python -m alttp_rando.scripts.play --rom roms/alttp_rando/seed_1/alttpr_open_seed1.sfc
uv run python -m alttp_rando.scripts.play --no-record
uv run python -m alttp_rando.scripts.play --rebuild-boot
uv run python -m alttp_rando.scripts.play --vanilla
```

F5 saves into ``custom_integrations/ALTTPRando-Snes/``.
Recordings (MP4 + JSON) go under ``recordings/``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from alttp_rando.paths import MANIFEST_PATH
from alttp_rando.seed import SeedEntry, discover_seeds


def resolve_play_seed(
    *,
    seed: str | None = None,
    rom: Path | str | None = None,
    manifest_path: Path = MANIFEST_PATH,
) -> SeedEntry | None:
    """Resolve ``--rom`` or ``--seed`` to a patched corpus :class:`SeedEntry`, or ``None``.

    When ``--rom`` is given, returns a :class:`SeedEntry` for that ROM.
    When ``--seed`` is an integer index (``"1"``), ``"seed_1"``, or a manifest
    seed hash, resolves it from ``manifest_path``. Freeform labels (when not
    present in the manifest) return ``None`` so legacy JP vanilla ``--seed <label>``
    remains backward-compatible.
    """
    if rom is not None:
        return discover_seeds(manifest_path=manifest_path, roms=[Path(rom)])[0]

    if not seed:
        return None

    token = seed.strip()
    if token.isdigit():
        return discover_seeds(manifest_path=manifest_path, seed_spec=token)[0]

    m = re.fullmatch(r"seed_(\d+)", token, flags=re.IGNORECASE)
    if m:
        return discover_seeds(manifest_path=manifest_path, seed_spec=m.group(1))[0]

    if manifest_path.is_file():
        for entry in discover_seeds(manifest_path=manifest_path):
            if entry.seed_id == token or (entry.seed_hash and entry.seed_hash == token):
                return entry
    return None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ALTTP Rando play / record")
    parser.add_argument(
        "--rom",
        type=Path,
        default=None,
        help="Path to a patched ALTTPR .sfc ROM to play directly",
    )
    parser.add_argument(
        "--seed",
        default=None,
        help="Corpus seed index/id/hash (e.g. 1, seed_1) or manifest label",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=MANIFEST_PATH,
        help="Path to ALTTPR corpus manifest.json",
    )
    parser.add_argument(
        "--state",
        default=None,
        help="Save state name/path (NONE for power-on; default: boot_first_play or FirstPlay)",
    )
    parser.add_argument("--scale", type=int, default=3)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--no-record",
        action="store_true",
        help="Skip MP4 recording (JSON manifest still written)",
    )
    parser.add_argument(
        "--rebuild-boot",
        action="store_true",
        help="Force recreate boot state before play",
    )
    parser.add_argument(
        "--vanilla",
        action="store_true",
        help="Play vanilla ALTTP (USA) skills under this package spine",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=30,
        help="Recorded video FPS (stride applied from 60Hz)",
    )
    return parser


def _resolve_seed_state_path(entry: SeedEntry, state_arg: str | None) -> Path | None:
    """Resolve optional start state file for a patched corpus seed."""
    if state_arg is not None:
        if state_arg.upper() == "NONE":
            return None
        direct = Path(state_arg)
        if direct.is_file():
            return direct.resolve()
        filename = state_arg if state_arg.endswith(".state") else f"{state_arg}.state"
        sib = entry.rom_path.parent / filename
        if sib.is_file():
            return sib.resolve()
        raise FileNotFoundError(f"State not found for {entry.seed_id}: {state_arg}")
    if entry.state_path is not None and entry.state_path.is_file():
        return entry.state_path
    sib = entry.rom_path.parent / "boot_first_play.state"
    return sib if sib.is_file() else None


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    from alttp_rando.paths import (
        FIRST_PLAY_STATE,
        GAME,
        GAME_DIR,
        INTEGRATION_DIR,
        RECORDINGS_DIR,
    )
    from alttp_rando.play import vanilla_skill_play
    from retro_harness.env import read_state_bytes, write_state_bytes
    from retro_harness.play_session import PlaySession
    from retro_harness.video import FrameVideoWriter

    if args.vanilla:
        state = args.state or "LinksHouseWake"
        manifest = vanilla_skill_play(
            state=state,
            seed=args.seed or "vanilla",
            scale=args.scale,
            headless=True if args.headless else None,
        )
        path = manifest.meta.get("manifest_path")
        print(f"outcome={manifest.outcome} frames={manifest.frames} manifest={path}")
        return 0

    try:
        seed_entry = resolve_play_seed(
            seed=args.seed, rom=args.rom, manifest_path=args.manifest
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"seed lookup failed: {exc}", file=sys.stderr)
        return 1

    env_factory: Any = None
    if seed_entry is not None:
        from alttp_rando.boot import boot_alttpr_poweron
        from alttp_rando.env import make_rando_env

        if not seed_entry.rom_path.is_file():
            print(f"Missing ROM: {seed_entry.rom_path}", file=sys.stderr)
            return 1
        try:
            seed_state_path = _resolve_seed_state_path(seed_entry, args.state)
        except FileNotFoundError as exc:
            print(str(exc), file=sys.stderr)
            return 1

        state = (
            "NONE"
            if (args.state and args.state.upper() == "NONE")
            else (seed_state_path.stem if seed_state_path else "power_on_boot")
        )
        seed_label = seed_entry.seed_id
        window_title = f"ALTTP Rando · {seed_entry.seed_id} ({seed_entry.mode})"
        hud_extra = [
            f"F5 save · {seed_entry.mode}/{seed_entry.goal}",
            f"hash {seed_entry.seed_hash or seed_entry.rom_path.stem}",
        ]

        def _make_seed_env() -> Any:
            env = make_rando_env(seed_entry.rom_path, render=True, skip_dsp=False)
            env.reset()
            if args.state and args.state.upper() == "NONE":
                return env
            if seed_state_path is not None and not args.rebuild_boot:
                env.em.set_state(read_state_bytes(seed_state_path))
                return env
            res = boot_alttpr_poweron(env, mode=seed_entry.mode)
            if not res.ok:
                env.close()
                raise RuntimeError(f"power-on boot failed: {res.error}")
            out_state = seed_entry.rom_path.parent / "boot_first_play.state"
            write_state_bytes(out_state, env.em.get_state())
            return env

        env_factory = _make_seed_env
    else:
        # Legacy default: JP 1.0 vanilla FirstPlay via ALTTPRando-Snes integration.
        from alttp_rando.scripts.setup_rom import main as setup_main

        rc = setup_main()
        if rc != 0:
            return rc

        from alttp_rando.boot import ensure_first_play_state

        try:
            ensure_first_play_state(rebuild=args.rebuild_boot)
        except RuntimeError as exc:
            print(f"boot failed: {exc}", file=sys.stderr)
            return 1

        state = args.state or FIRST_PLAY_STATE
        state_file = INTEGRATION_DIR / f"{state}.state"
        if not state_file.is_file():
            print(f"Missing state: {state_file}", file=sys.stderr)
            return 1
        seed_label = args.seed or "jp_vanilla"
        window_title = f"ALTTP Rando · {state}"
        hud_extra = ["F5 save · JP 1.0"]

    RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    video_path = RECORDINGS_DIR / f"play_{seed_label}_{stamp}.mp4"
    json_path = RECORDINGS_DIR / f"play_{seed_label}_{stamp}.json"

    writer: FrameVideoWriter | None = None
    frames_written = 0
    frame_stride = max(1, 60 // max(1, args.fps))
    session_frames = {"n": 0}

    def _session_factory(env: Any, **kwargs: Any) -> PlaySession:
        nonlocal writer, frames_written
        session = PlaySession(env, **kwargs)

        if not args.no_record:
            try:
                obs = env.render()
                dims = (
                    (int(np.asarray(obs).shape[0]), int(np.asarray(obs).shape[1]))
                    if obs is not None
                    else None
                )
            except Exception:
                dims = None

            if dims is not None:
                h, w = dims
                writer = FrameVideoWriter(
                    video_path,
                    width=w,
                    height=h,
                    fps=args.fps,
                    scale=max(1, args.scale),
                )

            original_step = session.on_step

            def _on_step(obs: Any, reward: float, done: bool, info: dict) -> None:
                nonlocal writer, frames_written
                session_frames["n"] = session.frame_count
                if callable(original_step):
                    try:
                        original_step(obs, reward, done, info)
                    except TypeError:
                        pass
                if args.no_record:
                    return
                rgb = np.asarray(obs)
                if rgb.ndim != 3 or rgb.shape[-1] != 3:
                    rendered = env.render()
                    if rendered is None:
                        return
                    rgb = np.asarray(rendered)
                if writer is None:
                    writer = FrameVideoWriter(
                        video_path,
                        width=int(rgb.shape[1]),
                        height=int(rgb.shape[0]),
                        fps=args.fps,
                        scale=max(1, args.scale),
                    )
                if session.frame_count % frame_stride == 0:
                    writer.write(rgb)
                    frames_written = writer.frames_written

            session.on_step = _on_step  # type: ignore[method-assign]

            original_close = session.on_close

            def _on_close() -> None:
                nonlocal writer
                if callable(original_close):
                    original_close()
                if writer is not None:
                    writer.close()
                    writer = None

            session.on_close = _on_close  # type: ignore[method-assign]

        return session

    from retro_harness.play_spine import (
        RunManifest,
        configure_display,
        default_manifest_path,
        fun_hud_lines,
        utc_now_iso,
    )
    from retro_harness.live_play import play_game

    is_headless = args.headless or (
        os.environ.get("HEADLESS", "").lower() in ("1", "true", "yes")
    )
    configure_display(headless=is_headless)

    manifest = RunManifest(
        game=GAME,
        package="alttp_rando",
        started_at=utc_now_iso(),
        seed=seed_label,
        start_state=state,
        mode="play",
        meta={
            "title": window_title,
            "jp_rom": seed_entry is None,
            "rom_path": str(seed_entry.rom_path) if seed_entry else None,
            "seed_hash": seed_entry.seed_hash if seed_entry else None,
        },
    )
    manifest.add_milestone("first_play")

    def _hud(info: dict) -> list[str]:
        frame = int(info.get("frame", 0) or 0)
        manifest.frames = max(manifest.frames, frame)
        return fun_hud_lines(
            package="alttp_rando",
            seed=seed_label,
            frame=frame,
            milestone=state,
            extra=hud_extra,
        )

    try:
        play_game(
            game=GAME,
            state=state,
            game_dir=GAME_DIR,
            title=window_title,
            scale=args.scale,
            on_hud=_hud,
            env_factory=env_factory,
            session_factory=_session_factory,
            headless=is_headless,
        )
        manifest.outcome = "session_end"
    except SystemExit:
        manifest.outcome = "exit"
        raise
    except Exception as exc:  # noqa: BLE001
        manifest.outcome = "error"
        manifest.notes.append(f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if writer is not None:
            frames_written = writer.frames_written
            writer.close()
            writer = None
        manifest.frames = max(manifest.frames, session_frames["n"])
        if not args.no_record and video_path.is_file():
            manifest.video_path = str(video_path)
            manifest.mode = "record"
        report = manifest.to_dict()
        report["video_frames"] = frames_written
        report["integration_dir"] = str(INTEGRATION_DIR)
        json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        spine = default_manifest_path(
            RECORDINGS_DIR, package="alttp_rando", seed=seed_label
        )
        manifest.meta["manifest_path"] = str(json_path)
        manifest.meta["spine_path"] = str(spine)
        manifest.write(spine)
        print(f"manifest={json_path}")
        if not args.no_record and video_path.is_file():
            print(f"video={video_path} frames={frames_written}")

    print(f"outcome={manifest.outcome} frames={manifest.frames}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
