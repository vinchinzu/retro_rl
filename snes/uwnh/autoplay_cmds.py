"""Automation command handlers: story campaigns, trade loops, live autoplay."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from .cli_utils import apply_requested_cheats, ensure_root_on_path, missing_state_message
from .paths import RECORDINGS_DIR
from .rom_manager import GAME_ID, PROJECT_DIR, _state_path


@contextmanager
def _session(state: str):
    """Yield ``(env, obs, info)`` from power-on, a named state, or a ``.state`` file."""
    ensure_root_on_path()
    from retro_harness.env import make_env, read_state_bytes

    from .nav_primitives import IDLE

    path = Path(state)
    from_file = path.suffix == ".state"
    if from_file and not path.exists():
        raise SystemExit(f"No such state file: {path}")
    if not from_file and state != "NONE" and not _state_path(state).exists():
        raise SystemExit(missing_state_message(state))
    env = make_env(game=GAME_ID, state="NONE" if from_file else state, game_dir=PROJECT_DIR, render_mode="rgb_array")
    try:
        obs, info = env.reset()
        if from_file:
            env.em.set_state(read_state_bytes(path))
            env.data.update_ram()
            obs, _reward, _term, _trunc, info = env.step(IDLE)
        yield env, obs, info
    finally:
        env.close()


def _print_beat(result) -> None:
    status = "ok  " if result.ok else "FAIL"
    print(f"{status} {result.beat.id:28s} {result.frames:6d}f total={result.total_frames:7d} | {result.summary}", flush=True)
    if not result.ok:
        print(f"     {result.reason}", flush=True)


def cmd_campaign(args: argparse.Namespace) -> int:
    """Run a protagonist's story segments, from power-on or a checkpoint."""
    ensure_root_on_path()
    from retro_harness.env import write_state_bytes

    from .campaign import run_beats, story_point
    from .characters import CHARACTERS

    if args.character not in CHARACTERS:
        raise SystemExit(f"No campaign for {args.character!r}; available: {', '.join(CHARACTERS)}")
    character = CHARACTERS[args.character]
    if args.list:
        for seg in character.segments:
            entry = "any" if seg.entry is None else f"{seg.entry[0]}.{seg.entry[1]}"
            print(f"{seg.id:14s} from {entry:5s} {'verified ' if seg.verified else 'UNPROVEN '} {seg.description}")
            if args.verbose:
                for beat in seg.build():
                    print(f"    {beat.id:28s} {beat.description}")
        return 0

    try:
        segments = character.slice(args.first, args.last)
    except (KeyError, ValueError) as exc:
        raise SystemExit(str(exc.args[0]))
    if args.state == "NONE" and segments[0] is not character.segments[0]:
        raise SystemExit(f"Segment {segments[0].id!r} needs --state; power-on starts at {character.segments[0].id!r}.")

    pins = RECORDINGS_DIR / "checkpoints" / character.id
    frame = 0
    started = time.monotonic()
    seg_records: list[dict[str, object]] = []
    with _session(args.state) as (env, obs, info):
        from .uwnh_state import read_cutscene_text, read_dialog_text, read_flagship_crew, read_state

        def on_beat(result) -> None:
            _print_beat(result)
            if args.checkpoints and result.ok:
                write_state_bytes(pins / f"{result.beat.id}.state", env.em.get_state())

        for seg in segments:
            point = story_point(env.get_ram())
            if seg.entry is not None and point != seg.entry:
                print(f"FAIL segment {seg.id}: starts at story {seg.entry}, game is at {point}")
                return 1
            print(f"== {seg.id}: {seg.description}", flush=True)
            beats = seg.build()
            if args.start_beat:
                ids = [b.id for b in beats]
                if args.start_beat not in ids:
                    raise SystemExit(f"{seg.id} has no beat {args.start_beat!r}; known: {ids}")
                beats = beats[ids.index(args.start_beat) :]
                args.start_beat = None
            seg_start = frame
            results = run_beats(env, obs, info, beats, on_beat=on_beat, start_frame=frame)
            frame = results[-1].total_frames
            ram = env.get_ram()
            st = read_state(ram)
            seg_records.append(
                {
                    "id": seg.id,
                    "ok": results[-1].ok,
                    "frames": frame - seg_start,
                    "total_frames": frame,
                    "beats_run": len(results),
                    "story": list(story_point(ram)),
                    "adventure_fame": st.adventure_fame,
                    "gold": st.gold,
                    "crew": read_flagship_crew(ram),
                }
            )
            if not results[-1].ok:
                return 1
        final_ram = env.get_ram()
        final_st = read_state(final_ram)
        final_dialog = read_dialog_text(final_ram)
        final_cutscene = read_cutscene_text(final_ram).strip()
        final_crew = read_flagship_crew(final_ram)
    elapsed = round(time.monotonic() - started, 2)
    if getattr(args, "manifest", None):
        manifest_path = Path(args.manifest)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "game": "uwnh",
            "integration": GAME_ID,
            "character": character.id,
            "maturity": "M7" if args.state == "NONE" and segments == character.segments else "partial",
            "intervention_class": "clean",
            "start_contract": "power_on_new_game" if args.state == "NONE" else str(args.state),
            "completion_contract": f"{character.id}_story_credits",
            "ram_writes": 0,
            "mid_run_state_loads": 0,
            "verified_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "total_frames": frame,
            "elapsed_seconds": elapsed,
            "final_state": {
                "story": list(story_point(final_ram)),
                "year": final_st.year,
                "month": final_st.month,
                "day": final_st.day,
                "adventure_fame": final_st.adventure_fame,
                "gold": final_st.gold,
                "crew": final_crew,
                "dialog": final_dialog,
                "cutscene_text": final_cutscene,
            },
            "segments": seg_records,
        }
        manifest_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"WROTE manifest {manifest_path}", flush=True)
    print(f"DONE {segments[0].id}..{segments[-1].id} in {frame} frames")
    return 0


def cmd_trade_loop(args: argparse.Namespace) -> int:
    """Run a two-port trade loop from a state docked in the first port."""
    ensure_root_on_path()
    from .campaign import run_beats, trade_loop
    from .uwnh_state import read_state

    parts = [p.strip() for p in args.loop.split(":")]
    if len(parts) != 4:
        raise SystemExit("loop must be PORT_A:GOOD_A:PORT_B:GOOD_B")
    with _session(args.state) as (env, obs, info):
        start = read_state(env.get_ram()).gold or 0
        results = run_beats(env, obs, info, trade_loop(*parts, cycles=args.cycles, buy_quantity=args.buy_qty), on_beat=_print_beat)
        end = read_state(env.get_ram()).gold or 0
    print(f"gold {start} -> {end} ({end - start:+d}) in {results[-1].total_frames} frames")
    return 0 if results[-1].ok else 1


def cmd_autoplay(args: argparse.Namespace) -> int:
    """Depart and sail in a window, with live human takeover."""
    ensure_root_on_path()
    from retro_harness.bot_runner import TaskSequencer
    from retro_harness.mission_control import MissionSnapshot
    from retro_harness.play_session import PlaySession
    from retro_harness.protocol import TaskStatus, WorldState

    from .campaign import summarize
    from .harbor_entry import HarborDepartTask
    from .sea_nav_tasks import WorldMapRouteTask

    tasks = [HarborDepartTask()]  # already at sea: succeeds on its first frame
    if args.target_port:
        tasks.append(WorldMapRouteTask(args.target_port, dock_on_arrival=args.dock, require_port_entry=args.dock))
    task = TaskSequencer(tasks)

    with _session(args.state) as (env, _obs, _info):
        applied = apply_requested_cheats(env, args.cheat)

        class Bot:
            frame = 0
            result = None

            def __call__(self, obs, info):
                world = WorldState(frame=self.frame, ram=env.get_ram(), info=info, obs=obs, meta={})
                if self.frame == 0:
                    task.reset(world)
                self.frame += 1
                res = task.step(world)
                if res.status != TaskStatus.RUNNING:
                    self.result = res
                    return None
                return res.action.action

            def mission_status(self):
                return MissionSnapshot(mission_id="autoplay", phase=getattr(task.current_task, "name", "?"), objective=f"frame={self.frame}")

            def on_human_takeover(self) -> None:
                return None

            def on_autopilot_resume(self) -> None:
                return None

        bot = Bot()
        session = PlaySession(
            env, game_dir=str(PROJECT_DIR), game=GAME_ID, scale=args.scale, title=f"{GAME_ID}: autoplay", bot=bot, headless=args.headless
        )
        session._turbo = args.headless

        def on_step(_obs, _reward, _done, _info) -> None:
            if bot.result is not None:
                print(f"[AUTOPLAY] {bot.result.status.name}: {bot.result.reason}")
                session.running = False

        def on_hud(_info: dict) -> list[str]:
            return [
                f"{args.state} -> {args.target_port or 'open sea'}",
                "Hot-swap: ` keyboard | controller L+R+SELECT",
                summarize(env.get_ram()),
                *(f"Cheat: {preset.name}" for preset in applied),
            ]

        session.on_step = on_step
        session.on_hud = on_hud
        session.run()
    return 0 if bot.result is None or bot.result.status == TaskStatus.SUCCESS else 1
