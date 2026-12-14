#!/usr/bin/env python3
"""Playback and interactive play command handlers."""

from __future__ import annotations

import argparse

from .cli_utils import ensure_root_on_path, missing_state_message, apply_requested_cheats
from .rom_manager import GAME_ID, PROJECT_DIR, _state_path


def cmd_play(args: argparse.Namespace) -> int:
    ensure_root_on_path()
    from retro_harness import play_game
    from .uwnh_cheats import cheat_hud_lines

    if args.state != "NONE" and not _state_path(args.state).exists():
        raise SystemExit(missing_state_message(args.state))

    applied_holder = []

    def env_factory():
        from retro_harness.env import make_env

        env = make_env(
            game=GAME_ID,
            state=args.state,
            game_dir=PROJECT_DIR,
            render_mode="rgb_array",
        )
        applied_holder[:] = apply_requested_cheats(env, args.cheat)
        return env

    play_game(
        game=GAME_ID,
        state=args.state,
        game_dir=PROJECT_DIR,
        title=f"{GAME_ID}: {args.state}",
        scale=args.scale,
        headless=args.headless,
        env_factory=env_factory,
        on_hud=lambda _info: cheat_hud_lines(applied_holder),
    )
    return 0


def cmd_capture_state(args: argparse.Namespace) -> int:
    ensure_root_on_path()
    from retro_harness.env import make_env
    from retro_harness.play_session import PlaySession

    if args.from_state != "NONE" and not _state_path(args.from_state).exists():
        raise SystemExit(missing_state_message(args.from_state))

    env = make_env(
        game=GAME_ID,
        state=args.from_state,
        game_dir=PROJECT_DIR,
        render_mode="rgb_array",
    )
    applied = apply_requested_cheats(env, args.cheat)
    session = PlaySession(
        env,
        game_dir=str(PROJECT_DIR),
        game=GAME_ID,
        scale=args.scale,
        title=f"{GAME_ID}: capture {args.save}",
        headless=args.headless,
    )
    session.on_trigger_load = lambda _slot: None
    session.on_trigger_save = lambda _slot: None

    def on_hud(_info: dict) -> list[str]:
        lines = [
            f"Capture target: {args.save}",
            f"Source state: {args.from_state}",
            "F6 save named state",
            "F5 disabled here | F7/F8 load disabled | TAB turbo",
        ]
        lines.extend([f"Cheats: {', '.join(preset.name for preset in applied)}"] if applied else [])
        if args.note:
            lines.append(args.note)
        return lines

    def on_key_down(key: int) -> bool:
        import pygame

        if key == pygame.K_F6:
            session.save_state(args.save)
            return True
        if key in (pygame.K_F5, pygame.K_F7, pygame.K_F8):
            print("[CAPTURE] F5/F7/F8 disabled here; use F6 for the named save target.")
            return True
        return False

    session.on_hud = on_hud
    session.on_key_down = on_key_down
    session.run()
    return 0


def cmd_probe_controller(args: argparse.Namespace) -> int:
    ensure_root_on_path()
    from retro_harness import controller_debug_snapshot, describe_controller
    from retro_harness.env import make_env
    from retro_harness.play_session import PlaySession

    if args.state != "NONE" and not _state_path(args.state).exists():
        raise SystemExit(missing_state_message(args.state))

    env = make_env(
        game=GAME_ID,
        state=args.state,
        game_dir=PROJECT_DIR,
        render_mode="rgb_array",
    )
    applied = apply_requested_cheats(env, args.cheat)
    session = PlaySession(
        env,
        game_dir=str(PROJECT_DIR),
        game=GAME_ID,
        scale=args.scale,
        title=f"{GAME_ID}: controller probe",
        headless=args.headless,
    )
    session.on_trigger_load = lambda _slot: None
    session.on_trigger_save = lambda _slot: None
    last_snapshot: dict[str, object] | None = None
    announced = False

    def on_step(_obs, _reward, _done, _info) -> None:
        nonlocal last_snapshot, announced
        if session._joystick is None:
            if not announced:
                print("[INPUT] no controller detected")
                announced = True
            return
        if not announced:
            print(f"[INPUT] controller: {describe_controller(session._joystick)}")
            print("[INPUT] env overrides:")
            announced = True
        snap = controller_debug_snapshot(env)
        if snap != last_snapshot:
            for k, v in sorted(snap.items()):
                disp = v if isinstance(v, (int, float, str)) else str(v)
                print(f"  {k}: {disp}")
            print("-" * 20)
            last_snapshot = snap

    def on_hud(_info: dict) -> list[str]:
        lines = ["Controller probe mode", "Press buttons to see mappings"]
        if applied:
            lines.append(f"Cheats: {', '.join(preset.name for preset in applied)}")
        return lines

    session.on_step = on_step
    session.on_hud = on_hud
    session.run()
    return 0


def cmd_replay_task(args: argparse.Namespace) -> int:
    """Replay a recorded task JSON headlessly and verify the final RAM snapshot."""
    ensure_root_on_path()
    import hashlib

    from retro_harness.env import make_env
    from .task_routes import load_recorded_task, replay_recorded_task
    from .uwnh_screens import detect_screen
    from .uwnh_state import read_state

    task = load_recorded_task(args.task)
    from_state = args.from_state or task.from_state

    if from_state != "NONE" and not _state_path(from_state).exists():
        raise SystemExit(missing_state_message(from_state))

    print(f"[REPLAY-TASK] {task.action}")
    print(f"  state:  {from_state}")
    print(f"  frames: {task.total_frames}")
    print(f"  segs:   {len(task.inputs)}")

    env = make_env(
        game=GAME_ID,
        state=from_state,
        game_dir=PROJECT_DIR,
        render_mode="rgb_array",
    )
    try:
        env.reset()
        replay_recorded_task(env, task)

        ram = env.get_ram()
        actual_hash = hashlib.sha256(bytes(ram)).hexdigest()
        actual_state = read_state(ram)
        actual_screen = detect_screen(actual_state).value

        expected = task.raw.get("final_snapshot") or {}
        expected_hash = expected.get("ram_sha256")
        expected_screen = expected.get("screen")

        hash_ok = (expected_hash is None) or (actual_hash == expected_hash)
        screen_ok = (expected_screen is None) or (actual_screen == expected_screen)

        print(f"\n  screen:   {actual_screen}" + (f"  (expected {expected_screen})" if expected_screen and not screen_ok else ""))
        print(f"  ram_sha:  {actual_hash[:16]}..." + (f"  (expected {str(expected_hash)[:16]}...)" if expected_hash and not hash_ok else ""))

        if args.save_state:
            env.save_state(args.save_state)
            print(f"  saved:    {args.save_state}")

        if hash_ok and screen_ok:
            print("\n[REPLAY-TASK] PASS")
            return 0
        else:
            if not screen_ok:
                print(f"\n[REPLAY-TASK] FAIL  screen mismatch: got {actual_screen}, expected {expected_screen}")
            if not hash_ok:
                print(f"\n[REPLAY-TASK] FAIL  RAM hash mismatch")
            return 1
    finally:
        env.close()


def cmd_replay(args: argparse.Namespace) -> int:
    """Load a state and play with a live RAM HUD overlay."""
    ensure_root_on_path()
    from retro_harness import play_game
    from retro_harness.env import make_env

    from .map_config import nearest_port, PORT_BY_INDEX
    from .uwnh_state import read_state

    if args.state != "NONE" and not _state_path(args.state).exists():
        raise SystemExit(missing_state_message(args.state))

    env_holder: list = []

    def env_factory():
        env = make_env(
            game=GAME_ID,
            state=args.state,
            game_dir=PROJECT_DIR,
            render_mode="rgb_array",
        )
        apply_requested_cheats(env, args.cheat)
        env_holder[:] = [env]
        return env

    def on_hud(_info: dict) -> list[str]:
        if not env_holder:
            return [f"State: {args.state}"]
        state = read_state(env_holder[0].get_ram())
        lines: list[str] = []

        # Port identification
        rom_idx = state.port_rom_index
        if rom_idx is not None and rom_idx in PORT_BY_INDEX:
            name, _, _ = PORT_BY_INDEX[rom_idx]
            lines.append(f"Port: {name} ({rom_idx})")
        elif rom_idx == 255:
            lines.append("At Sea")
        else:
            lines.append(f"Port: ? ({rom_idx})")

        # World position + nearest
        if state.world_x is not None and state.world_y is not None:
            nearby = nearest_port(state.world_x, state.world_y, limit=3)
            nearest_str = nearby[0][1] if nearby else "?"
            lines.append(f"Pos: ({state.world_x},{state.world_y}) near {nearest_str}")

        # Resources
        lines.append(
            f"Gold:{state.gold} Crew:{state.crew_count} Adv:{state.adventure_fame}"
        )
        if state.supplies_food is not None:
            lines.append(
                f"F:{state.supplies_food // 10} W:{state.supplies_water // 10} "
                f"L:{state.supplies_lumber // 10} S:{state.supplies_shot // 10}"
            )
        if state.market_rate_display_percent is not None and state.market_rate_subindices is not None:
            raw_rates = ",".join(str(value) for value in state.market_rate_subindices)
            lines.append(f"Market:{state.market_rate_display_percent}% Rates:[{raw_rates}]")

        # Time
        if state.time_hour is not None:
            lines.append(f"Time:{state.time_hour:02d}:00 Day:{state.time_day}")

        # Mode
        mode_names = {0x40: "town", 0x90: "menu", 0x00: "indoor", 0x1A: "sea"}
        mode_str = mode_names.get(state.game_mode, f"0x{state.game_mode:02X}") if state.game_mode is not None else "?"
        lines.append(f"Mode:{mode_str} Depth:{state.menu_depth}")

        return lines

    play_game(
        game=GAME_ID,
        state=args.state,
        game_dir=PROJECT_DIR,
        title=f"{GAME_ID}: {args.state} (replay)",
        scale=args.scale,
        headless=False,
        env_factory=env_factory,
        on_hud=on_hud,
    )
    return 0
